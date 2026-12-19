/* Mistral 5 streamed MoE. A layer whose experts run in groups, each
 * group's routes masked to slot -1 in the others, must give the routed
 * output of one full-layer call bit for bit when the slots match.
 * Releasing a batch's scratch must give its VRAM back, so a graph sized
 * for a smaller batch sees it free.
 *
 *   test_cuda_m5_moe */
#include "ds4_gpu.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static const uint32_t MXFP4 = 39;

static uint32_t state = 4711;
static uint32_t next() { return state = state * 1664525u + 1013904223u; }
static float uniform() { return (float)(next() >> 8) / 16777216.0f; }
static float normal() {
    float s = 0;
    for (int i = 0; i < 4; i++) s += uniform();
    return (s - 2.0f) * 1.7320508f;
}

/* MXFP4 rows: per 32 values one E8M0 scale byte and 16 bytes of nibbles.
 * Scales near 2^0 keep the products finite. */
static ds4_gpu_tensor *mxfp4_pool(uint32_t slots, uint32_t rows, uint32_t cols) {
    const uint64_t bytes = (uint64_t)slots * rows * (cols / 32) * 17;
    std::vector<uint8_t> h(bytes);
    for (uint64_t i = 0; i < bytes; i += 17) {
        h[i] = (uint8_t)(122 + next() % 6);
        for (int j = 1; j < 17; j++) h[i + j] = (uint8_t)(next() >> 24);
    }
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    CHECK(t && ds4_gpu_tensor_write(t, 0, h.data(), bytes));
    return t;
}

static ds4_gpu_tensor *upload(const void *data, uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    CHECK(t && ds4_gpu_tensor_write(t, 0, data, bytes));
    return t;
}

/* T tokens route to top_k of `experts` experts; expert e sits in slot
 * slot_of[e]. groups splits the experts into that many contiguous runs. */
static void check_groups(uint32_t T, uint32_t top_k, uint32_t experts, uint32_t slots,
                         uint32_t latent, uint32_t ff, uint32_t groups) {
    std::vector<int32_t> slot_of(experts);
    for (uint32_t e = 0; e < experts; e++) slot_of[e] = (int32_t)((e * 7u + 3u) % slots);
    const uint32_t routes = T * top_k;
    std::vector<int32_t> expert(routes), slot(routes);
    std::vector<float> w(routes), x((size_t)T * latent);
    std::vector<uint32_t> rows(slots, 0);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t e;
            bool dup;
            do {
                e = next() % experts;
                dup = false;
                for (uint32_t j = 0; j < k; j++) dup |= expert[t * top_k + j] == (int32_t)e;
            } while (dup);
            expert[t * top_k + k] = (int32_t)e;
            slot[t * top_k + k] = slot_of[e];
            w[t * top_k + k] = uniform();
            rows[slot_of[e]]++;
        }
    }
    for (float &v : x) v = normal();
    uint32_t max_rows = 1;
    for (uint32_t r : rows) max_rows = r > max_rows ? r : max_rows;

    ds4_gpu_tensor *up = mxfp4_pool(slots, ff, latent), *dn = mxfp4_pool(slots, latent, ff);
    ds4_gpu_tensor *dx = upload(x.data(), x.size() * 4);
    ds4_gpu_tensor *dw = upload(w.data(), routes * 4);
    ds4_gpu_tensor *dexp = upload(expert.data(), routes * 4);
    ds4_gpu_tensor *dslot = upload(slot.data(), routes * 4);
    ds4_gpu_tensor *h = ds4_gpu_tensor_alloc((uint64_t)routes * ff * 4);
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc((uint64_t)T * latent * 4);
    ds4_gpu_tensor *got = ds4_gpu_tensor_alloc((uint64_t)T * latent * 4);
    ds4_gpu_tensor *dgroup = ds4_gpu_tensor_alloc((uint64_t)routes * 4);
    CHECK(h && ref && got && dgroup);

    CHECK(ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(h, dx, dslot, up, MXFP4,
            T, slots, top_k, max_rows, latent, ff, 8.0f));
    CHECK(ds4_gpu_m5_moe_experts_down_accum_buf_tensor(ref, h, dslot, dw, dn, MXFP4,
            T, slots, top_k, max_rows, ff, latent));

    /* The groups share the down products' scratch with the full call. Fill
     * every route's row of it, and every activation, with other values
     * first, so a row no group rewrites shows in the sum. */
    std::vector<float> junk((size_t)routes * ff);
    for (float &v : junk) v = 4.0f * uniform();
    CHECK(ds4_gpu_tensor_write(h, 0, junk.data(), junk.size() * 4));
    CHECK(ds4_gpu_m5_moe_experts_down_accum_buf_tensor(got, h, dslot, dw, dn, MXFP4,
            T, slots, top_k, max_rows, ff, latent));

    const uint32_t min_tokens = ds4_gpu_m5_moe_expert_groups_min_tokens(latent, ff);
    CHECK(min_tokens && T >= min_tokens);
    std::vector<int32_t> masked(routes);
    for (uint32_t gi = 0; gi < groups; gi++) {
        for (uint32_t r = 0; r < routes; r++)
            masked[r] = (uint32_t)expert[r] * groups / experts == gi ? slot[r] : -1;
        CHECK(ds4_gpu_tensor_write(dgroup, 0, masked.data(), routes * 4));
        CHECK(ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(h, dx, dgroup, up, MXFP4,
                T, slots, top_k, max_rows, latent, ff, 8.0f));
        CHECK(ds4_gpu_m5_moe_experts_down_group_tensor(h, dgroup, dn, MXFP4,
                T, slots, top_k, max_rows, ff, latent));
    }
    CHECK(ds4_gpu_m5_moe_experts_down_groups_sum_tensor(got, dexp, dw, T, top_k, latent));
    CHECK(ds4_gpu_synchronize());

    std::vector<float> a((size_t)T * latent), b((size_t)T * latent);
    CHECK(ds4_gpu_tensor_read(ref, 0, a.data(), a.size() * 4));
    CHECK(ds4_gpu_tensor_read(got, 0, b.data(), b.size() * 4));
    size_t nonzero = 0;
    for (float v : a) nonzero += v != 0.0f;
    CHECK(nonzero > a.size() / 2);
    if (memcmp(a.data(), b.data(), a.size() * 4)) {
        size_t i = 0;
        while (!memcmp(&a[i], &b[i], 4)) i++;
        fprintf(stderr, "T=%u groups=%u: element %zu is %.9g in groups, %.9g in one call\n",
                T, groups, i, b[i], a[i]);
        exit(1);
    }
    printf("T=%-5u top_k=%u experts=%u slots=%u groups=%u: identical\n", T, top_k, experts, slots, groups);

    for (ds4_gpu_tensor *t : {up, dn, dx, dw, dexp, dslot, h, ref, got, dgroup}) ds4_gpu_tensor_free(t);
}

/* A release frees the routed down projection's buffer outright and lets
 * the pool trim to its threshold before the first reserve, so a smaller
 * batch reserved next costs less than the larger one held. Without the
 * release both stay at the larger batch's size. */
static void check_release(void) {
    const uint32_t K = 10, NE = 512, LD = 1024, FE = 1536, DENSE = 4096;
    const uint64_t down = 4096ull * K * LD * sizeof(float);
    CHECK(ds4_gpu_synchronize());
    const uint64_t before = ds4_gpu_tier_free_vram(0);
    CHECK(ds4_gpu_m5_reserve_batch_scratch(4096, K, NE, LD, FE, DENSE));
    const uint64_t held = ds4_gpu_tier_free_vram(0);
    ds4_gpu_m5_release_batch_scratch();
    const uint64_t after = ds4_gpu_tier_free_vram(0);
    CHECK(ds4_gpu_m5_reserve_batch_scratch(2048, K, NE, LD, FE, DENSE));
    const uint64_t smaller = ds4_gpu_tier_free_vram(0);
    ds4_gpu_m5_release_batch_scratch();
    CHECK(before > held && after > held && before > smaller);
    printf("batch scratch: 4096 tokens take %.1f MiB, a release gives back %.1f MiB, "
           "2048 tokens then take %.1f MiB\n", (before - held) / 1048576.0,
           (after - held) / 1048576.0, (before - smaller) / 1048576.0);
    CHECK(after - held >= down);
    CHECK(before - smaller < before - held);
}

int main(void) {
    CHECK(ds4_gpu_init());
    ds4_gpu_set_quality(false);
    check_groups(64, 4, 48, 48, 256, 512, 1);
    check_groups(64, 4, 48, 48, 256, 512, 3);
    check_groups(97, 10, 128, 128, 512, 512, 2);
    check_groups(512, 10, 512, 512, 1024, 1536, 4);
    check_groups(512, 10, 512, 300, 1024, 1536, 5);
    check_release();
    return 0;
}
