/* Mistral 5 DSA selection: the decode and tiled prefill scorers and the wide
 * top-k must reproduce the earlier scorers and the one-block top-k exactly,
 * scores bit for bit and selected positions in the same order, including
 * ties at the threshold, chunk and tile edges, the dense-window boundary
 * and captured-graph positions.
 *
 *   test_cuda_m5_dsa                              run the checks
 *   test_cuda_m5_dsa --time [--rows N] [keys...]  time both kernel sets */
#include "ds4_gpu.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static const uint32_t DIM = 128, TOP_K = 2048;
static const uint64_t SCORE_BYTES = 128ull << 20; /* the graph's score workspace */

static uint32_t state = 4711;
static float uniform() {
    state = state * 1664525u + 1013904223u;
    return (float)(state >> 8) / 16777216.0f;
}
static float normal() {
    float s = 0;
    for (int i = 0; i < 4; i++) s += uniform();
    return (s - 2.0f) * 1.7320508f;
}

enum pattern { RANDOM, POOL, ZEROS, SPARSE, SPECIAL };

struct inputs {
    ds4_gpu_tensor *q, *w, *k;
    uint32_t heads, rows, cap;
    bool half_keys;
};

/* POOL draws every key from five rows, so most scores tie; ZEROS makes every
 * third key zero, so its score is exactly 0; SPARSE keeps one key in 50, so
 * short rows select at a threshold of 0; SPECIAL adds infinite keys and a
 * NaN head weight. */
static inputs make_inputs(uint32_t heads, uint32_t rows, uint32_t cap, bool half_keys, pattern p) {
    std::vector<float> q((size_t)rows * heads * DIM), w((size_t)rows * heads), k((size_t)cap * DIM);
    for (float &v : q) v = normal();
    for (float &v : w) v = normal() * 0.25f;
    std::vector<float> pool(5 * DIM);
    for (float &v : pool) v = normal();
    for (uint32_t j = 0; j < cap; j++) {
        for (uint32_t d = 0; d < DIM; d++) {
            float v = normal();
            if (p == POOL) v = pool[(j % 5) * DIM + d];
            if (p == ZEROS && j % 3 == 0) v = 0.0f;
            if (p == SPARSE && j % 50 != 0) v = 0.0f;
            if (p == SPECIAL && j % 97 == 5 && d == 7) v = j % 2 ? INFINITY : -INFINITY;
            k[(size_t)j * DIM + d] = v;
        }
    }
    if (p == SPECIAL) w[1] = NAN;
    inputs in = {ds4_gpu_tensor_alloc(q.size() * sizeof(float)), ds4_gpu_tensor_alloc(w.size() * sizeof(float)),
                 ds4_gpu_tensor_alloc(k.size() * (half_keys ? sizeof(__half) : sizeof(float))),
                 heads, rows, cap, half_keys};
    CHECK(in.q && in.w && in.k);
    CHECK(ds4_gpu_tensor_write(in.q, 0, q.data(), q.size() * sizeof(float)));
    CHECK(ds4_gpu_tensor_write(in.w, 0, w.data(), w.size() * sizeof(float)));
    if (half_keys) {
        std::vector<__half> h(k.size());
        for (size_t i = 0; i < k.size(); i++) h[i] = __float2half(k[i]);
        CHECK(ds4_gpu_tensor_write(in.k, 0, h.data(), h.size() * sizeof(__half)));
    } else {
        CHECK(ds4_gpu_tensor_write(in.k, 0, k.data(), k.size() * sizeof(float)));
    }
    return in;
}

static void free_inputs(inputs &in) {
    ds4_gpu_tensor_free(in.k); ds4_gpu_tensor_free(in.w); ds4_gpu_tensor_free(in.q);
}

struct result { std::vector<float> scores; std::vector<int32_t> sel; };

/* `fresh` refills the buffers first; without it the call runs over what
 * the previous one left, as the next layer does. */
static result select(const inputs &in, ds4_gpu_tensor *scores, ds4_gpu_tensor *sel,
                     uint32_t pos0, bool reference, bool fresh = true) {
    CHECK(setenv("DS4_M5_DSA_REFERENCE", reference ? "1" : "0", 1) == 0);
    if (fresh) {
        CHECK(ds4_gpu_tensor_fill_f32(scores, -7.0f, ds4_gpu_tensor_bytes(scores) / sizeof(float)));
        CHECK(ds4_gpu_tensor_fill_f32(sel, -7.0f, ds4_gpu_tensor_bytes(sel) / sizeof(float)));
    }
    CHECK(ds4_gpu_m5_dsa_select_tensor(sel, scores, in.q, in.w, in.k, in.rows, pos0, in.heads, DIM, TOP_K,
                                       in.half_keys ? DS4_GPU_M5_CACHE_F16 : DS4_GPU_M5_CACHE_F32));
    const uint32_t stride = (uint32_t)(ds4_gpu_tensor_bytes(scores) / (sizeof(float) * in.rows));
    result r;
    r.sel.resize((size_t)in.rows * TOP_K);
    CHECK(ds4_gpu_tensor_read(sel, 0, r.sel.data(), r.sel.size() * sizeof(int32_t)));
    for (uint32_t t = 0; t < in.rows; t++) {
        const uint32_t seq = pos0 + t + 1;
        std::vector<float> row(seq);
        CHECK(ds4_gpu_tensor_read(scores, (uint64_t)t * stride * sizeof(float), row.data(), seq * sizeof(float)));
        r.scores.insert(r.scores.end(), row.begin(), row.end());
    }
    return r;
}

static unsigned checks;

static void compare(const inputs &in, uint32_t pos0, uint64_t score_bytes, ds4_gpu_tensor *d_pos0) {
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(score_bytes);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)in.rows * TOP_K * sizeof(int32_t));
    CHECK(scores && sel);
    if (d_pos0) {
        CHECK(ds4_gpu_tensor_write(d_pos0, 0, &pos0, sizeof(pos0)));
        ds4_gpu_m5_set_decode_pos_tensor(d_pos0);
    }
    const result ref = select(in, scores, sel, pos0, true);
    (void)select(in, scores, sel, pos0, false);
    const result got = select(in, scores, sel, pos0, false, false);
    if (d_pos0) ds4_gpu_m5_set_decode_pos_tensor(NULL);
    CHECK(ref.scores.size() == got.scores.size());
    CHECK(!memcmp(ref.scores.data(), got.scores.data(), ref.scores.size() * sizeof(float)));
    for (uint32_t t = 0; t < in.rows; t++) {
        const uint32_t seq = pos0 + t + 1;
        if (seq <= TOP_K) continue;
        const int32_t *a = ref.sel.data() + (size_t)t * TOP_K, *b = got.sel.data() + (size_t)t * TOP_K;
        if (memcmp(a, b, TOP_K * sizeof(int32_t))) {
            uint32_t i = 0;
            while (a[i] == b[i]) i++;
            fprintf(stderr, "selection differs: seq=%u row=%u at %u: %d vs %d\n", seq, t, i, a[i], b[i]);
            exit(1);
        }
        for (uint32_t i = 0; i < TOP_K; i++) CHECK(a[i] >= 0 && (uint32_t)a[i] < seq);
    }
    checks++;
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(scores);
}

static void run_checks() {
    ds4_gpu_tensor *d_pos0 = ds4_gpu_tensor_alloc(sizeof(uint32_t));
    CHECK(d_pos0);
    /* Lengths around the dense window, the wide threshold and the 2048-key
     * chunks, and two long rows. */
    const uint32_t lengths[] = {2049, 2050, 2100, 4095, 4096, 4097, 8191, 8192, 8193,
                                10240, 10241, 16385, 40001, 131072};
    for (pattern p : {RANDOM, POOL, ZEROS, SPARSE, SPECIAL}) {
        for (bool half : {true, false}) {
            for (uint32_t heads : {4u, 8u}) {
                if (heads == 8 && p != RANDOM) continue;
                inputs in1 = make_inputs(heads, 1, 131072, half, p);
                inputs in2 = make_inputs(heads, 2, 131072, half, p);
                for (uint32_t seq : lengths) {
                    compare(in1, seq - 1, SCORE_BYTES, NULL);
                    compare(in2, seq - 2, SCORE_BYTES, NULL);
                }
                /* A captured decode graph sizes its grids from the cache. */
                for (uint32_t seq : {2049u, 9000u, 70001u}) {
                    compare(in1, seq - 1, SCORE_BYTES, d_pos0);
                    compare(in2, seq - 2, SCORE_BYTES, d_pos0);
                }
                /* No room after the row for the scratch: one block per row. */
                compare(in1, 40000, 40001 * sizeof(float), NULL);
                compare(in1, 40000, 40001 * sizeof(float), d_pos0);
                free_inputs(in2);
                free_inputs(in1);
                if (heads != 4) continue;
                /* Prefill tiles, across the dense window and partial tiles. */
                for (uint32_t rows : {8u, 33u, 97u}) {
                    inputs in = make_inputs(4, rows, 131072, half, p);
                    for (uint32_t pos0 : {2040u, 6000u, 40000u}) compare(in, pos0, SCORE_BYTES, NULL);
                    free_inputs(in);
                }
            }
        }
    }
    ds4_gpu_tensor_free(d_pos0);
    printf("test_cuda_m5_dsa: %u comparisons identical\n", checks);
}

/* `rows` query rows per call (1 for decode), cycling eight index caches as
 * the eight attention layers do, and evicting L2 before each call. */
static void run_timing(std::vector<uint32_t> lengths, uint32_t rows) {
    if (lengths.empty()) lengths = {4096, 8192, 16384, 32768, 65536, 131072, 262144, 344064};
    const uint32_t cap = *std::max_element(lengths.begin(), lengths.end()), layers = 8, reps = 24;
    CHECK(cap > TOP_K && rows > 0);
    std::vector<inputs> in;
    for (uint32_t l = 0; l < layers; l++) in.push_back(make_inputs(4, rows, cap, true, RANDOM));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(SCORE_BYTES);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)rows * TOP_K * sizeof(int32_t));
    ds4_gpu_tensor *flush = ds4_gpu_tensor_alloc(64ull << 20);
    CHECK(scores && sel && flush);
    printf("rows=%u\n%8s %12s %12s %8s\n", rows, "keys", "reference_us", "current_us", "speedup");
    for (uint32_t seq : lengths) {
        double us[2];
        for (int arm = 0; arm < 2; arm++) {
            CHECK(setenv("DS4_M5_DSA_REFERENCE", arm ? "0" : "1", 1) == 0);
            std::vector<double> v;
            for (uint32_t r = 0; r < reps; r++) {
                const inputs &x = in[r % layers];
                CHECK(ds4_gpu_tensor_fill_f32(flush, (float)r, (64ull << 20) / sizeof(float)));
                CHECK(ds4_gpu_synchronize());
                const auto t0 = std::chrono::steady_clock::now();
                CHECK(ds4_gpu_m5_dsa_select_tensor(sel, scores, x.q, x.w, x.k, rows, seq - rows, 4, DIM,
                                                   TOP_K, DS4_GPU_M5_CACHE_F16));
                CHECK(ds4_gpu_synchronize());
                v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(v.begin(), v.end());
            us[arm] = v[v.size() / 2];
        }
        printf("%8u %12.1f %12.1f %7.1fx\n", seq, us[0], us[1], us[0] / us[1]);
    }
    ds4_gpu_tensor_free(flush); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(scores);
    for (inputs &x : in) free_inputs(x);
}

int main(int argc, char **argv) {
    CHECK(ds4_gpu_init());
    ds4_gpu_set_quality(false);
    if (argc > 1 && !strcmp(argv[1], "--time")) {
        std::vector<uint32_t> lengths;
        uint32_t rows = 1;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--rows") && i + 1 < argc) rows = (uint32_t)strtoul(argv[++i], NULL, 10);
            else lengths.push_back((uint32_t)strtoul(argv[i], NULL, 10));
        }
        run_timing(lengths, rows);
    } else {
        run_checks();
    }
    CHECK(unsetenv("DS4_M5_DSA_REFERENCE") == 0);
    return 0;
}
