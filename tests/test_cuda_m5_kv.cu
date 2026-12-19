/* Mistral 5 Q8 attention caches: the store must quantize each 32-value
 * group of K and V exactly as the host rule does (scale amax / 127, values
 * rounded to nearest even and clamped to 127), and attention over a Q8
 * cache must match, bit for bit, attention over an FP32 cache holding the
 * dequantized values, dense and sparse, at decode, MTP and prefill widths. */
#include "ds4_gpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static uint32_t state = 2027;
static float uniform() {
    state = state * 1664525u + 1013904223u;
    return (float)(state >> 8) / 16777216.0f;
}
static float normal() {
    float s = 0;
    for (int i = 0; i < 4; i++) s += uniform();
    return (s - 2.0f) * 1.7320508f;
}

static void quantize(const float *x, uint8_t *dst, size_t n) {
    for (size_t g = 0; g < n / 32; g++, x += 32, dst += 36) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[i]));
        const float d = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            float q = d > 0.0f ? rintf(x[i] / d) : 0.0f;
            q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
            dst[i] = (uint8_t)(int8_t)q;
        }
        memcpy(dst + 32, &d, sizeof(d));
    }
}

static void dequantize(const uint8_t *src, float *x, size_t n) {
    for (size_t g = 0; g < n / 32; g++, x += 32, src += 36) {
        float d;
        memcpy(&d, src + 32, sizeof(d));
        for (int i = 0; i < 32; i++) x[i] = (float)(int8_t)src[i] * d;
    }
}

/* Rows of K or V with a different magnitude per row, and groups that are
 * all zero, tiny, or hold their maximum more than once. */
static std::vector<float> make_rows(uint32_t rows, uint32_t dim) {
    std::vector<float> x((size_t)rows * dim);
    for (uint32_t r = 0; r < rows; r++) {
        const float scale = powf(10.0f, -3.0f + 4.5f * uniform());
        for (uint32_t d = 0; d < dim; d++) x[(size_t)r * dim + d] = normal() * scale;
    }
    for (uint32_t r = 3; r < rows; r += 17) {
        float *g = &x[(size_t)r * dim + 32 * (r % (dim / 32))];
        switch (r % 3) {
        case 0: for (int i = 0; i < 32; i++) g[i] = 0.0f; break;
        case 1: for (int i = 0; i < 32; i++) g[i] *= 1e-30f; break;
        default: g[5] = 7.0f; g[9] = -7.0f; g[30] = 7.0f; break;
        }
    }
    return x;
}

static ds4_gpu_tensor *upload(const void *p, size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    CHECK(t && ds4_gpu_tensor_write(t, 0, p, bytes));
    return t;
}

static void check_case(uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                       uint32_t rows, uint32_t T, uint32_t top_k) {
    const uint32_t kv_dim = n_kv_heads * head_dim, pos0 = rows - T;
    const std::vector<float> k = make_rows(rows, kv_dim), v = make_rows(rows, kv_dim);
    const size_t n = (size_t)rows * kv_dim, q8_bytes = n / 32 * 36;

    /* Store in three calls, as prefill batches and decode tokens do. */
    ds4_gpu_tensor *kq = ds4_gpu_tensor_alloc(q8_bytes), *vq = ds4_gpu_tensor_alloc(q8_bytes);
    CHECK(kq && vq);
    const uint32_t cuts[4] = {0, 1, rows / 3, rows};
    for (int c = 0; c < 3; c++) {
        const uint32_t a = cuts[c], m = cuts[c + 1] - a;
        ds4_gpu_tensor *ki = upload(&k[(size_t)a * kv_dim], (size_t)m * kv_dim * sizeof(float));
        ds4_gpu_tensor *vi = upload(&v[(size_t)a * kv_dim], (size_t)m * kv_dim * sizeof(float));
        CHECK(ds4_gpu_m5_kv_store_tensor(kq, vq, ki, vi, m, kv_dim, a, DS4_GPU_M5_CACHE_Q8));
        CHECK(ds4_gpu_synchronize());
        ds4_gpu_tensor_free(ki);
        ds4_gpu_tensor_free(vi);
    }
    std::vector<uint8_t> want(q8_bytes), got(q8_bytes);
    for (int which = 0; which < 2; which++) {
        quantize(which ? v.data() : k.data(), want.data(), n);
        CHECK(ds4_gpu_tensor_read(which ? vq : kq, 0, got.data(), q8_bytes));
        if (memcmp(want.data(), got.data(), q8_bytes)) {
            size_t i = 0;
            while (want[i] == got[i]) i++;
            fprintf(stderr, "%s byte %zu (group %zu): want %d, stored %d\n",
                    which ? "V" : "K", i, i / 36, (int8_t)want[i], (int8_t)got[i]);
            exit(1);
        }
    }

    /* FP32 caches holding exactly the values the Q8 caches stand for. */
    std::vector<float> kd(n), vd(n);
    quantize(k.data(), want.data(), n);
    dequantize(want.data(), kd.data(), n);
    quantize(v.data(), want.data(), n);
    dequantize(want.data(), vd.data(), n);
    ds4_gpu_tensor *kf = upload(kd.data(), n * sizeof(float)), *vf = upload(vd.data(), n * sizeof(float));

    std::vector<float> q((size_t)T * n_heads * head_dim);
    for (float &x : q) x = normal();
    ds4_gpu_tensor *qt = upload(q.data(), q.size() * sizeof(float));
    std::vector<int32_t> sel((size_t)T * (top_k ? top_k : 1));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t j = 0; j < top_k; j++)
            sel[(size_t)t * top_k + j] = (int32_t)(uniform() * (float)(pos0 + t + 1));
    ds4_gpu_tensor *st = top_k ? upload(sel.data(), sel.size() * sizeof(int32_t)) : NULL;
    const size_t out_bytes = (size_t)T * n_heads * head_dim * sizeof(float);
    ds4_gpu_tensor *scratch = ds4_gpu_tensor_alloc((size_t)T * n_heads * 8 * 258 * sizeof(float));
    ds4_gpu_tensor *o8 = ds4_gpu_tensor_alloc(out_bytes), *o32 = ds4_gpu_tensor_alloc(out_bytes);
    CHECK(scratch && o8 && o32);
    CHECK(ds4_gpu_m5_attn_nope_mqa_tensor(o8, scratch, qt, kq, vq, st, T, pos0, n_heads, n_kv_heads,
                                          head_dim, top_k, DS4_GPU_M5_CACHE_Q8));
    CHECK(ds4_gpu_synchronize());
    CHECK(ds4_gpu_m5_attn_nope_mqa_tensor(o32, scratch, qt, kf, vf, st, T, pos0, n_heads, n_kv_heads,
                                          head_dim, top_k, DS4_GPU_M5_CACHE_F32));
    CHECK(ds4_gpu_synchronize());
    std::vector<float> a(out_bytes / sizeof(float)), b(a.size());
    CHECK(ds4_gpu_tensor_read(o8, 0, a.data(), out_bytes));
    CHECK(ds4_gpu_tensor_read(o32, 0, b.data(), out_bytes));
    if (memcmp(a.data(), b.data(), out_bytes)) {
        size_t i = 0;
        while (!memcmp(&a[i], &b[i], sizeof(float))) i++;
        fprintf(stderr, "heads %u/%u dim %u rows %u T %u top_k %u: output %zu is %.9g from Q8, %.9g from FP32\n",
                n_heads, n_kv_heads, head_dim, rows, T, top_k, i, a[i], b[i]);
        exit(1);
    }
    for (ds4_gpu_tensor *t : {kq, vq, kf, vf, qt, st, scratch, o8, o32})
        if (t) ds4_gpu_tensor_free(t);
    printf("heads %u/%u dim %u rows %u T %u top_k %u: identical\n",
           n_heads, n_kv_heads, head_dim, rows, T, top_k);
}

int main() {
    CHECK(ds4_gpu_init());
    ds4_gpu_set_quality(false);
    ds4_gpu_m5_set_decode_pos_tensor(NULL);
    /* Nano's shape: 32 query heads over one 256-wide KV head. */
    check_case(32, 1, 256, 300, 1, 0);      /* decode, split across blocks */
    check_case(32, 1, 256, 300, 2, 0);      /* MTP verify width */
    check_case(32, 1, 256, 300, 64, 0);     /* prefill, paired heads */
    check_case(32, 1, 256, 3000, 1, 2048);  /* decode over DSA selections */
    check_case(32, 1, 256, 3000, 40, 2048); /* prefill over DSA selections */
    check_case(16, 1, 256, 200, 1, 0);
    /* The general path: narrower heads, two KV heads. */
    check_case(8, 2, 128, 250, 1, 0);
    check_case(8, 2, 128, 250, 33, 64);
    return 0;
}
