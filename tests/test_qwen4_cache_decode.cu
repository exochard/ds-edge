/* Check CUDA Q4_K expert cache dispatch with known weights and outputs. */
#include "ds4_gpu.h"
#include "ds4_qwen4_cuda.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } \
} while (0)

static constexpr unsigned experts = 256, routes = 8, max_rows = 3;
static constexpr unsigned input_dim = 512, output_dim = 2048, q4_block_bytes = 144;
static constexpr size_t matrix_bytes = experts * output_dim * (input_dim / 256 * q4_block_bytes);
static constexpr size_t gate_offset = matrix_bytes, up_offset = 2 * matrix_bytes;
static constexpr size_t shared_offset = 3 * matrix_bytes;
static constexpr size_t shared_bytes = input_dim * output_dim * sizeof(uint16_t);
static constexpr size_t model_bytes = shared_offset + shared_bytes;

struct fixture {
    const void *model;
    ds4_gpu_tensor *input, *selected, *output;
    ds4_decode_graph_key graph;
};

enum class graph_mode { eager = -2, warm = -1, capture = 0, replay = 1 };

static float routed_value(unsigned expert, unsigned row) {
    return expert < experts ? 256 + expert + 512 * (row & 1u) : 0;
}

static void init_projection(uint8_t *weights, unsigned k, unsigned m, bool gate) {
    const unsigned row_bytes = k / 256 * q4_block_bytes;
    for (unsigned expert = 0; expert < experts; ++expert) {
        for (unsigned row = 0; row < m; ++row) {
            uint8_t *block = weights + (expert * m + row) * row_bytes;
            block[1] = 0x3c;  // fp16 d = 1
            block[4] = 1;     // group 0 scale
            if (gate) {
                block[16] = 1;
            } else {
                /* The first Q4_K group encodes the expert ID and row parity. */
                block[16] = expert >> 4;
                block[17] = expert & 15;
                block[18] = 1;
                block[19] = row & 1;
            }
        }
    }
}

static void write_input(ds4_gpu_tensor *input, unsigned k, unsigned pairs) {
    std::vector<float> data(pairs * k);
    for (unsigned pair = 0; pair < pairs; ++pair) {
        float *x = data.data() + pair * k;
        x[0] = 16; x[1] = 1; x[2] = 256; x[3] = 512;
    }
    CHECK(ds4_gpu_tensor_write(input, 0, data.data(), data.size() * sizeof(float)));
}

static void check_routes(const fixture &f, const int *selected, unsigned rows, graph_mode mode) {
    const unsigned count = rows * routes;
    CHECK(ds4_gpu_tensor_write(f.selected, 0, selected, count * sizeof(*selected)));
    if (mode != graph_mode::eager) CHECK(ds4_gpu_decode_graph_begin(&f.graph) == (int)mode);
    if (mode != graph_mode::replay) {
        CHECK(ds4_gpu_qwen4_moe_down_tensor(f.output, f.input, f.selected,
              f.model, model_bytes, 0, 12, experts, rows, routes, input_dim, output_dim, shared_offset, 30));
        if (mode == graph_mode::capture) CHECK(ds4_gpu_decode_graph_end(&f.graph) == 0);
    }
    CHECK(ds4_gpu_synchronize());
    constexpr unsigned stride = routes + 1;
    std::vector<float> output(rows * stride * output_dim);
    CHECK(ds4_gpu_tensor_read(f.output, 0, output.data(), output.size() * sizeof(float)));
    for (unsigned token = 0; token < rows; ++token) {
        for (unsigned slot = 0; slot < stride; ++slot) {
            for (unsigned row = 0; row < output_dim; ++row) {
                const float expected = slot == routes ? 32 : routed_value(selected[token * routes + slot], row);
                CHECK(output[(token * stride + slot) * output_dim + row] == expected);
            }
        }
    }
}

static void check_paired_mid(const fixture &f, const int *selected) {
    ds4_gpu_tensor *input = ds4_gpu_tensor_alloc(output_dim * sizeof(float));
    CHECK(input);
    write_input(input, output_dim, 1);
    int reversed[routes];
    for (unsigned slot = 0; slot < routes; ++slot) reversed[slot] = selected[routes - 1 - slot];
    /* Warm the gate alone, so the two caches start the paired launch with different slots. */
    for (uint64_t up : {gate_offset, up_offset}) {
        const int *ids = up == gate_offset ? reversed : selected;
        CHECK(ds4_gpu_tensor_write(f.selected, 0, ids, routes * sizeof(int)));
        CHECK(ds4_gpu_qwen4_moe_mid_tensor(f.output, input, f.selected, f.model, model_bytes,
              gate_offset, up, 12, experts, 1, routes, output_dim, input_dim, 0, 0, UINT32_MAX));
        CHECK(ds4_gpu_synchronize());
        std::vector<float> output(routes * input_dim);
        CHECK(ds4_gpu_tensor_read(f.output, 0, output.data(), output.size() * sizeof(float)));
        const float gate = 16.0f / (1.0f + std::exp(-16.0f));
        for (unsigned slot = 0; slot < routes; ++slot) {
            for (unsigned row = 0; row < input_dim; ++row) {
                const float expected = gate * (up == gate_offset ? 16 : routed_value(selected[slot], row));
                CHECK(std::fabs(output[slot * input_dim + row] - expected) <= 1e-6f * expected);
            }
        }
    }
    ds4_gpu_tensor_free(input);
}

static void check_prefill(const fixture &f) {
    constexpr unsigned tokens = 32, pairs = tokens * routes;
    ds4_gpu_tensor *input = ds4_gpu_tensor_alloc(pairs * input_dim * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(pairs * sizeof(int));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(experts * sizeof(int));
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc(experts * tokens * sizeof(int));
    ds4_gpu_tensor *output = ds4_gpu_tensor_alloc(pairs * output_dim * sizeof(float));
    CHECK(input && selected && counts && lists && output);
    write_input(input, input_dim, pairs);
    std::vector<float> result(pairs * output_dim);
    for (int first : {0, 64}) {
        int ids[pairs];
        for (unsigned pair = 0; pair < pairs; ++pair) ids[pair] = (pair + first) % 192;
        CHECK(ds4_gpu_tensor_write(selected, 0, ids, sizeof(ids)));
        CHECK(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, selected, tokens, routes, experts, tokens));
        CHECK(ds4_gpu_qwen4_moe_mm_down_tensor(output, input, lists, counts, f.model, model_bytes,
              0, 12, experts, tokens, routes, routes, input_dim, output_dim, tokens));
        CHECK(ds4_gpu_synchronize());
        CHECK(ds4_gpu_tensor_read(output, 0, result.data(), result.size() * sizeof(float)));
        for (unsigned pair = 0; pair < pairs; ++pair) {
            for (unsigned row = 0; row < output_dim; ++row)
                CHECK(result[pair * output_dim + row] == routed_value(ids[pair], row));
        }
    }
    /* Exercise paired prefill DMA/cache reconciliation with gate and up caches. */
    ds4_gpu_tensor *mid_in = ds4_gpu_tensor_alloc(tokens * output_dim * sizeof(float));
    ds4_gpu_tensor *mid_out = ds4_gpu_tensor_alloc(pairs * input_dim * sizeof(float));
    CHECK(mid_in && mid_out);
    write_input(mid_in, output_dim, tokens);
    CHECK(ds4_gpu_qwen4_moe_mm_mid_tensor(mid_out, mid_in, lists, counts, f.model, model_bytes,
          gate_offset, up_offset, 12, experts, tokens, routes, routes, output_dim, input_dim, tokens));
    CHECK(ds4_gpu_synchronize());
    std::vector<float> mid_res(pairs * input_dim);
    CHECK(ds4_gpu_tensor_read(mid_out, 0, mid_res.data(), mid_res.size() * sizeof(float)));
    const float gate_val = 16.0f / (1.0f + std::exp(-16.0f));
    for (unsigned pair = 0; pair < pairs; ++pair) {
        const unsigned expert = (pair + 64) % 192;
        for (unsigned row = 0; row < input_dim; ++row) {
            const float expected = gate_val * routed_value(expert, row);
            CHECK(std::fabs(mid_res[pair * input_dim + row] - expected) <= 1e-4f * expected);
        }
    }
    ds4_gpu_tensor_free(mid_out);
    ds4_gpu_tensor_free(mid_in);
    ds4_gpu_tensor_free(output);
    ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(input);
}

int main() {
    CHECK(setenv("DS4_CUDA_DECODE_GRAPHS", "1", 1) == 0);
    CHECK(setenv("DS4_CUDA_QWEN4_EXPERT_CACHE_MIB", "123", 1) == 0);
    CHECK(ds4_gpu_init());

    std::vector<uint8_t> weights(model_bytes);
    init_projection(weights.data(), input_dim, output_dim, false);
    init_projection(weights.data() + gate_offset, output_dim, input_dim, true);
    init_projection(weights.data() + up_offset, output_dim, input_dim, false);
    for (unsigned row = 0; row < output_dim; ++row)
        weights[shared_offset + 2 * input_dim * row + 1] = 0x40;  // BF16 2

    /* Use the graph reservation to spill three 144 MiB tensors. Each keeps
     * 41 MiB of cache, enough for 72 expert slots. */
    size_t free_bytes, total_bytes;
    constexpr size_t reserve = (2ull << 30) + (200ull << 20);
    CHECK(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes > reserve);
    const ds4_gpu_qwen4_weight_span spans[] = {{0, matrix_bytes, true, true},
        {gate_offset, matrix_bytes, true, true}, {up_offset, matrix_bytes, true, true},
        {shared_offset, shared_bytes, false, false}};
    CHECK(ds4_gpu_qwen4_place_weights(weights.data(), model_bytes, spans, 4, free_bytes - reserve) == 1);

    constexpr unsigned max_routes = max_rows * routes;
    constexpr unsigned max_pairs = max_rows * (routes + 1);
    fixture f = {weights.data(), ds4_gpu_tensor_alloc(max_pairs * input_dim * sizeof(float)),
                 ds4_gpu_tensor_alloc(max_routes * sizeof(int)),
                 ds4_gpu_tensor_alloc(max_pairs * output_dim * sizeof(float)), {}};
    CHECK(f.input && f.selected && f.output);
    f.graph.cur_hc = f.input;
    write_input(f.input, input_dim, max_pairs);

    const int first[routes] = {0, 63, 64, 127, 128, 191, 192, 255};
    const int second[routes] = {255, 254, 193, 191, 130, 64, 62, 1};
    check_routes(f, first, 1, graph_mode::warm);
    check_routes(f, second, 1, graph_mode::capture);  // Hits and fills.
    check_routes(f, first, 1, graph_mode::replay);     // All hits, different route IDs.

    int batch[max_routes];
    for (int start : {2, 26, 65, 89}) {
        for (unsigned route = 0; route < max_routes; ++route) batch[route] = start + route;
        check_routes(f, batch, max_rows, graph_mode::eager);
    }
    const int mixed[max_routes] = {
        112, 201, 202, 203, 204, 205, 206, 194,
        111, 63, 208, 192, 210, 211, 212, 213,
        255, 214, 215, 112, 216, 217, -1, 256,
    };
    // Full cache, duplicates and invalid route IDs.
    check_routes(f, mixed, max_rows, graph_mode::eager);
    check_routes(f, mixed, max_rows, graph_mode::eager);
    check_routes(f, second, 1, graph_mode::replay);    // Replay after eager eviction.
    check_paired_mid(f, first);
    check_prefill(f);

    ds4_gpu_decode_graphs_invalidate();
    ds4_gpu_tensor_free(f.output);
    ds4_gpu_tensor_free(f.selected);
    ds4_gpu_tensor_free(f.input);
    ds4_gpu_cleanup();
    std::puts("Qwen4 CUDA expert cache decode and prefill passed");
}
