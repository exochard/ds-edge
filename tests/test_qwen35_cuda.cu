#include "ds4_gpu.h"
#include "cuda/mmq/ds4_mmq.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

namespace {

constexpr uint32_t kKeyHeads = 2;
constexpr uint32_t kValueHeads = 4;
constexpr uint32_t kKeyDim = 8;
constexpr uint32_t kValueDim = 8;
constexpr uint32_t kConvKernel = 3;
constexpr float kEps = 1.0e-6f;

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float silu(float x) {
    return x * sigmoid(x);
}

void reference_step(std::vector<float> &out,
                    std::vector<float> &conv_state,
                    std::vector<float> &ssm_state,
                    std::vector<float> qkv,
                    const std::vector<float> &z,
                    const std::vector<float> &beta,
                    const std::vector<float> &alpha,
                    const std::vector<float> &conv_weight,
                    const std::vector<float> &dt_bias,
                    const std::vector<float> &a_log,
                    const std::vector<float> &norm_weight) {
    const uint32_t key_dim = kKeyHeads * kKeyDim;
    const uint32_t value_dim = kValueHeads * kValueDim;
    const uint32_t conv_dim = 2u * key_dim + value_dim;
    const uint32_t state_len = kConvKernel - 1u;

    for (uint32_t c = 0; c < conv_dim; c++) {
        float acc = qkv[c] * conv_weight[(uint64_t)c * kConvKernel + state_len];
        for (uint32_t j = 0; j < state_len; j++) {
            acc += conv_state[(uint64_t)c * state_len + j] *
                   conv_weight[(uint64_t)c * kConvKernel + j];
        }
        for (uint32_t j = 0; j + 1u < state_len; j++) {
            conv_state[(uint64_t)c * state_len + j] =
                conv_state[(uint64_t)c * state_len + j + 1u];
        }
        conv_state[(uint64_t)c * state_len + state_len - 1u] = qkv[c];
        qkv[c] = silu(acc);
    }

    out.assign(value_dim, 0.0f);
    for (uint32_t vh = 0; vh < kValueHeads; vh++) {
        const uint32_t kh = vh % kKeyHeads;
        const uint64_t key_base = (uint64_t)kh * kKeyDim;
        const uint64_t value_base = (uint64_t)2u * key_dim +
                                    (uint64_t)vh * kValueDim;
        float q[kKeyDim];
        float k[kKeyDim];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint32_t lane = 0; lane < kKeyDim; lane++) {
            q[lane] = qkv[key_base + lane];
            k[lane] = qkv[key_dim + key_base + lane];
            q_sq += q[lane] * q[lane];
            k_sq += k[lane] * k[lane];
        }
        const float q_scale = 1.0f / std::sqrt(q_sq + kEps);
        const float k_scale = 1.0f / std::sqrt(k_sq + kEps);
        for (uint32_t lane = 0; lane < kKeyDim; lane++) {
            q[lane] *= q_scale;
            k[lane] *= k_scale;
        }

        const float a = alpha[vh] + dt_bias[vh];
        const float softplus = a > 20.0f ? a : std::log1p(std::exp(a));
        const float decay = std::exp(a_log[vh] * softplus);
        const float b = sigmoid(beta[vh]);
        float result[kValueDim];
        for (uint32_t lane = 0; lane < kValueDim; lane++) {
            float memory = 0.0f;
            for (uint32_t key = 0; key < kKeyDim; key++) {
                float &cell = ssm_state[((uint64_t)vh * kKeyDim + key) * kValueDim + lane];
                cell *= decay;
                memory += cell * k[key];
            }
            const float delta = (qkv[value_base + lane] - memory) * b;
            result[lane] = 0.0f;
            for (uint32_t key = 0; key < kKeyDim; key++) {
                float &cell = ssm_state[((uint64_t)vh * kKeyDim + key) * kValueDim + lane];
                cell += k[key] * delta;
                result[lane] += cell * q[key];
            }
        }
        const float gdn_scale = 1.0f / std::sqrt((float)kValueDim);
        float result_sq = 0.0f;
        for (float &value : result) value *= gdn_scale;
        for (float value : result) result_sq += value * value;
        const float norm = 1.0f / std::sqrt(result_sq / kValueDim + kEps);
        for (uint32_t lane = 0; lane < kValueDim; lane++) {
            out[(uint64_t)vh * kValueDim + lane] =
                result[lane] * norm * norm_weight[lane] *
                silu(z[(uint64_t)vh * kValueDim + lane]);
        }
    }
}

bool close(const std::vector<float> &got,
           const std::vector<float> &expected,
           const char *label) {
    float worst = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); i++) {
        const float diff = std::fabs(got[i] - expected[i]);
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
        if (!std::isfinite(got[i]) || diff > 2.0e-4f + 2.0e-4f * std::fabs(expected[i])) {
            std::fprintf(stderr, "%s mismatch at %zu: got=%g expected=%g diff=%g\n",
                         label, i, got[i], expected[i], diff);
            return false;
        }
    }
    std::fprintf(stderr, "%s max_abs=%g at=%zu PASS\n", label, worst, worst_i);
    return true;
}

bool test_gdn() {
    const uint32_t key_dim = kKeyHeads * kKeyDim;
    const uint32_t value_dim = kValueHeads * kValueDim;
    const uint32_t conv_dim = 2u * key_dim + value_dim;
    const uint64_t state_elems = (uint64_t)kValueHeads * kKeyDim * kValueDim;
    const uint64_t conv_state_elems = (uint64_t)conv_dim * (kConvKernel - 1u);

    std::vector<float> conv_weight((uint64_t)conv_dim * kConvKernel);
    std::vector<float> dt_bias(kValueHeads), a_log(kValueHeads), norm_weight(kValueDim, 1.0f);
    for (size_t i = 0; i < conv_weight.size(); i++) conv_weight[i] = 0.01f * (float)((i % 17) - 8);
    for (uint32_t i = 0; i < kValueHeads; i++) {
        dt_bias[i] = -0.2f + 0.1f * (float)i;
        a_log[i] = -1.0f + 0.05f * (float)i;
    }

    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)value_dim * sizeof(float));
    ds4_gpu_tensor *conv_state = ds4_gpu_tensor_alloc(conv_state_elems * sizeof(float));
    ds4_gpu_tensor *ssm_state = ds4_gpu_tensor_alloc(state_elems * sizeof(float));
    ds4_gpu_tensor *qkv = ds4_gpu_tensor_alloc((uint64_t)conv_dim * sizeof(float));
    ds4_gpu_tensor *z = ds4_gpu_tensor_alloc((uint64_t)value_dim * sizeof(float));
    ds4_gpu_tensor *beta = ds4_gpu_tensor_alloc((uint64_t)kValueHeads * sizeof(float));
    ds4_gpu_tensor *alpha = ds4_gpu_tensor_alloc((uint64_t)kValueHeads * sizeof(float));
    ds4_gpu_tensor *conv_w = ds4_gpu_tensor_alloc(conv_weight.size() * sizeof(float));
    ds4_gpu_tensor *dt = ds4_gpu_tensor_alloc(dt_bias.size() * sizeof(float));
    ds4_gpu_tensor *a = ds4_gpu_tensor_alloc(a_log.size() * sizeof(float));
    ds4_gpu_tensor *norm = ds4_gpu_tensor_alloc(norm_weight.size() * sizeof(float));
    const bool allocated = out && conv_state && ssm_state && qkv && z && beta && alpha &&
                           conv_w && dt && a && norm;
    if (!allocated) return false;

    std::vector<float> zero_conv(conv_state_elems, 0.0f);
    std::vector<float> zero_state(state_elems, 0.0f);
    bool ok = ds4_gpu_tensor_write(conv_state, 0, zero_conv.data(), zero_conv.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(ssm_state, 0, zero_state.data(), zero_state.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(conv_w, 0, conv_weight.data(), conv_weight.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(dt, 0, dt_bias.data(), dt_bias.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(a, 0, a_log.data(), a_log.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(norm, 0, norm_weight.data(), norm_weight.size() * sizeof(float));

    std::vector<float> conv_ref = zero_conv;
    std::vector<float> state_ref = zero_state;
    for (int step = 0; ok && step < 2; step++) {
        std::vector<float> qkv_host(conv_dim), z_host(value_dim), beta_host(kValueHeads), alpha_host(kValueHeads);
        for (uint32_t i = 0; i < conv_dim; i++) qkv_host[i] = 0.03f * (float)((i + 3u * step) % 23u - 11);
        for (uint32_t i = 0; i < value_dim; i++) z_host[i] = -0.4f + 0.02f * (float)((i + step) % 19u);
        for (uint32_t i = 0; i < kValueHeads; i++) {
            beta_host[i] = -0.3f + 0.07f * (float)(i + step);
            alpha_host[i] = 0.1f * (float)(i + 1u) - 0.04f * (float)step;
        }
        std::vector<float> expected;
        reference_step(expected, conv_ref, state_ref, qkv_host, z_host, beta_host,
                       alpha_host, conv_weight, dt_bias, a_log, norm_weight);
        ok = ok && ds4_gpu_tensor_write(qkv, 0, qkv_host.data(), qkv_host.size() * sizeof(float)) &&
             ds4_gpu_tensor_write(z, 0, z_host.data(), z_host.size() * sizeof(float)) &&
             ds4_gpu_tensor_write(beta, 0, beta_host.data(), beta_host.size() * sizeof(float)) &&
             ds4_gpu_tensor_write(alpha, 0, alpha_host.data(), alpha_host.size() * sizeof(float)) &&
             ds4_gpu_qwen35_gdn_decode_tensor(out, conv_state, ssm_state, qkv, z, beta,
                                              alpha, conv_w, dt, a, norm,
                                              kKeyHeads, kValueHeads, kKeyDim,
                                              kValueDim, kConvKernel, kEps) &&
             ds4_gpu_synchronize();
        std::vector<float> got(value_dim);
        ok = ok && ds4_gpu_tensor_read(out, 0, got.data(), got.size() * sizeof(float));
        if (ok) ok = close(got, expected, step == 0 ? "Qwen3.5 GDN step0" : "Qwen3.5 GDN step1");
    }

    ds4_gpu_tensor_free(norm); ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(dt);
    ds4_gpu_tensor_free(conv_w); ds4_gpu_tensor_free(alpha); ds4_gpu_tensor_free(beta);
    ds4_gpu_tensor_free(z); ds4_gpu_tensor_free(qkv); ds4_gpu_tensor_free(ssm_state);
    ds4_gpu_tensor_free(conv_state); ds4_gpu_tensor_free(out);
    return ok;
}

bool test_gdn_decode2_rollback() {
    const uint32_t key_dim = kKeyHeads * kKeyDim;
    const uint32_t value_dim = kValueHeads * kValueDim;
    const uint32_t conv_dim = 2u * key_dim + value_dim;
    const uint64_t state_elems = (uint64_t)kValueHeads * kKeyDim * kValueDim;
    const uint64_t conv_state_elems = (uint64_t)conv_dim * (kConvKernel - 1u);

    std::vector<float> conv_weight((uint64_t)conv_dim * kConvKernel);
    std::vector<float> dt_bias(kValueHeads), a_log(kValueHeads);
    std::vector<float> norm_weight(kValueDim, 1.0f);
    for (size_t i = 0; i < conv_weight.size(); i++) {
        conv_weight[i] = 0.015f * (float)((int)(i % 13u) - 6);
    }
    for (uint32_t i = 0; i < kValueHeads; i++) {
        dt_bias[i] = -0.3f + 0.08f * (float)i;
        a_log[i] = -0.9f + 0.04f * (float)i;
    }
    std::vector<float> conv_initial(conv_state_elems);
    std::vector<float> state_initial(state_elems);
    for (size_t i = 0; i < conv_initial.size(); i++) {
        conv_initial[i] = 0.02f * (float)((int)(i % 11u) - 5);
    }
    for (size_t i = 0; i < state_initial.size(); i++) {
        state_initial[i] = 0.003f * (float)((int)(i % 17u) - 8);
    }
    std::vector<float> qkv_host(2ull * conv_dim);
    std::vector<float> z_host(2ull * value_dim);
    std::vector<float> beta_host(2ull * kValueHeads);
    std::vector<float> alpha_host(2ull * kValueHeads);
    for (size_t i = 0; i < qkv_host.size(); i++) {
        qkv_host[i] = 0.025f * (float)((int)((i * 5u) % 29u) - 14);
    }
    for (size_t i = 0; i < z_host.size(); i++) {
        z_host[i] = -0.35f + 0.018f * (float)(i % 23u);
    }
    for (size_t i = 0; i < beta_host.size(); i++) {
        beta_host[i] = -0.25f + 0.06f * (float)i;
        alpha_host[i] = 0.12f + 0.035f * (float)i;
    }

    std::vector<float> conv_ref = conv_initial;
    std::vector<float> state_ref = state_initial;
    std::vector<float> expected0, expected1;
    std::vector<float> qkv0(qkv_host.begin(), qkv_host.begin() + conv_dim);
    std::vector<float> qkv1(qkv_host.begin() + conv_dim, qkv_host.end());
    std::vector<float> z0(z_host.begin(), z_host.begin() + value_dim);
    std::vector<float> z1(z_host.begin() + value_dim, z_host.end());
    std::vector<float> beta0(beta_host.begin(), beta_host.begin() + kValueHeads);
    std::vector<float> beta1(beta_host.begin() + kValueHeads, beta_host.end());
    std::vector<float> alpha0(alpha_host.begin(), alpha_host.begin() + kValueHeads);
    std::vector<float> alpha1(alpha_host.begin() + kValueHeads, alpha_host.end());
    reference_step(expected0, conv_ref, state_ref, qkv0, z0, beta0, alpha0,
                   conv_weight, dt_bias, a_log, norm_weight);
    const std::vector<float> conv_after1 = conv_ref;
    const std::vector<float> state_after1 = state_ref;
    reference_step(expected1, conv_ref, state_ref, qkv1, z1, beta1, alpha1,
                   conv_weight, dt_bias, a_log, norm_weight);
    std::vector<float> expected = expected0;
    expected.insert(expected.end(), expected1.begin(), expected1.end());

    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(2ull * value_dim * sizeof(float));
    ds4_gpu_tensor *conv_state = ds4_gpu_tensor_alloc(conv_state_elems * sizeof(float));
    ds4_gpu_tensor *ssm_state = ds4_gpu_tensor_alloc(state_elems * sizeof(float));
    ds4_gpu_tensor *qkv = ds4_gpu_tensor_alloc(qkv_host.size() * sizeof(float));
    ds4_gpu_tensor *z = ds4_gpu_tensor_alloc(z_host.size() * sizeof(float));
    ds4_gpu_tensor *beta = ds4_gpu_tensor_alloc(beta_host.size() * sizeof(float));
    ds4_gpu_tensor *alpha = ds4_gpu_tensor_alloc(alpha_host.size() * sizeof(float));
    ds4_gpu_tensor *conv_w = ds4_gpu_tensor_alloc(conv_weight.size() * sizeof(float));
    ds4_gpu_tensor *dt = ds4_gpu_tensor_alloc(dt_bias.size() * sizeof(float));
    ds4_gpu_tensor *a = ds4_gpu_tensor_alloc(a_log.size() * sizeof(float));
    ds4_gpu_tensor *norm = ds4_gpu_tensor_alloc(norm_weight.size() * sizeof(float));
    ds4_gpu_tensor *saved_oldest = ds4_gpu_tensor_alloc(conv_dim * sizeof(float));
    ds4_gpu_tensor *saved_k = ds4_gpu_tensor_alloc(key_dim * sizeof(float));
    ds4_gpu_tensor *saved_delta = ds4_gpu_tensor_alloc(value_dim * sizeof(float));
    ds4_gpu_tensor *saved_decay = ds4_gpu_tensor_alloc(kValueHeads * sizeof(float));
    bool ok = out && conv_state && ssm_state && qkv && z && beta && alpha &&
              conv_w && dt && a && norm && saved_oldest && saved_k &&
              saved_delta && saved_decay;
    ok = ok && ds4_gpu_tensor_write(conv_state, 0, conv_initial.data(),
                                    conv_initial.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(ssm_state, 0, state_initial.data(),
                              state_initial.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(qkv, 0, qkv_host.data(), qkv_host.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(z, 0, z_host.data(), z_host.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(beta, 0, beta_host.data(), beta_host.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(alpha, 0, alpha_host.data(), alpha_host.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(conv_w, 0, conv_weight.data(), conv_weight.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(dt, 0, dt_bias.data(), dt_bias.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(a, 0, a_log.data(), a_log.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(norm, 0, norm_weight.data(), norm_weight.size() * sizeof(float));
    ok = ok && ds4_gpu_qwen35_gdn_decode2_tensor(
        out, conv_state, ssm_state, qkv, z, beta, alpha, conv_w, dt, a, norm,
        saved_oldest, saved_k, saved_delta, saved_decay, 0u,
        kKeyHeads, kValueHeads, kKeyDim, kValueDim, kConvKernel, kEps) &&
        ds4_gpu_synchronize();
    std::vector<float> got(expected.size());
    ok = ok && ds4_gpu_tensor_read(out, 0, got.data(), got.size() * sizeof(float));
    if (ok) ok = close(got, expected, "Qwen3.5 GDN decode2");

    ok = ok && ds4_gpu_qwen35_gdn_rollback_second_tensor(
        conv_state, ssm_state, saved_oldest, saved_k, saved_delta, saved_decay,
        0u, kKeyHeads, kValueHeads, kKeyDim, kValueDim,
        conv_dim, kConvKernel) && ds4_gpu_synchronize();
    std::vector<float> conv_got(conv_after1.size()), state_got(state_after1.size());
    ok = ok && ds4_gpu_tensor_read(conv_state, 0, conv_got.data(),
                                   conv_got.size() * sizeof(float)) &&
         ds4_gpu_tensor_read(ssm_state, 0, state_got.data(),
                             state_got.size() * sizeof(float));
    if (ok) ok = close(conv_got, conv_after1, "Qwen3.5 GDN conv rollback");
    if (ok) ok = close(state_got, state_after1, "Qwen3.5 GDN state rollback");

    ds4_gpu_tensor_free(saved_decay); ds4_gpu_tensor_free(saved_delta);
    ds4_gpu_tensor_free(saved_k); ds4_gpu_tensor_free(saved_oldest);
    ds4_gpu_tensor_free(norm); ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(dt);
    ds4_gpu_tensor_free(conv_w); ds4_gpu_tensor_free(alpha); ds4_gpu_tensor_free(beta);
    ds4_gpu_tensor_free(z); ds4_gpu_tensor_free(qkv); ds4_gpu_tensor_free(ssm_state);
    ds4_gpu_tensor_free(conv_state); ds4_gpu_tensor_free(out);
    return ok;
}

bool test_router() {
    constexpr uint32_t n_expert = 256;
    constexpr uint32_t n_used = 8;
    std::vector<float> logits_host(n_expert);
    for (uint32_t i = 0; i < n_expert; i++) {
        logits_host[i] = 0.03125f * (float)((i * 73u) % 97u) - 1.25f;
    }
    logits_host[17] = 8.0f;
    logits_host[23] = 8.0f;
    logits_host[211] = 7.5f;
    ds4_gpu_tensor *logits = ds4_gpu_tensor_alloc(n_expert * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(n_used * sizeof(int32_t));
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(n_used * sizeof(float));
    if (!logits || !selected || !weights) return false;
    bool ok = ds4_gpu_tensor_write(logits, 0, logits_host.data(),
                                   logits_host.size() * sizeof(float));
    std::vector<uint32_t> order(n_expert);
    for (uint32_t i = 0; i < n_expert; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return logits_host[a] > logits_host[b];
    });
    float expected_weights[n_used] = {};
    float expected_sum = 0.0f;
    for (uint32_t k = 0; k < n_used; k++) {
        expected_weights[k] = std::exp(logits_host[order[k]] - logits_host[order[0]]);
        expected_sum += expected_weights[k];
    }
    for (float &weight : expected_weights) weight /= expected_sum;

    int32_t scalar_selected[n_used] = {};
    float scalar_weights[n_used] = {};
    int32_t warp_selected[n_used] = {};
    float warp_weights[n_used] = {};
    auto run = [&](bool scalar, int32_t *got_selected, float *got_weights) {
        if (scalar) (void)setenv("DS4_CUDA_QWEN35_DISABLE_WARP_ROUTER", "1", 1);
        else (void)unsetenv("DS4_CUDA_QWEN35_DISABLE_WARP_ROUTER");
        return ds4_gpu_qwen35_router_select_tensor(selected, weights, logits,
                                                   n_expert, n_used) &&
               ds4_gpu_synchronize() &&
               ds4_gpu_tensor_read(selected, 0, got_selected,
                                   n_used * sizeof(int32_t)) &&
               ds4_gpu_tensor_read(weights, 0, got_weights,
                                   n_used * sizeof(float));
    };
    ok = ok && run(true, scalar_selected, scalar_weights) &&
         run(false, warp_selected, warp_weights);
    for (uint32_t k = 0; ok && k < n_used; k++) {
        if (scalar_selected[k] != (int32_t)order[k] ||
            warp_selected[k] != (int32_t)order[k] ||
            std::fabs(scalar_weights[k] - expected_weights[k]) > 1.0e-6f ||
            std::fabs(warp_weights[k] - expected_weights[k]) > 1.0e-6f) {
            ok = false;
        }
    }

    constexpr uint32_t iterations = 50000;
    auto benchmark = [&](bool scalar) {
        if (scalar) (void)setenv("DS4_CUDA_QWEN35_DISABLE_WARP_ROUTER", "1", 1);
        else (void)unsetenv("DS4_CUDA_QWEN35_DISABLE_WARP_ROUTER");
        for (uint32_t i = 0; i < 100u; i++) {
            ok = ok && ds4_gpu_qwen35_router_select_tensor(
                           selected, weights, logits, n_expert, n_used);
        }
        ok = ok && ds4_gpu_synchronize();
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < iterations; i++) {
            ok = ok && ds4_gpu_qwen35_router_select_tensor(
                           selected, weights, logits, n_expert, n_used);
        }
        ok = ok && ds4_gpu_synchronize();
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(end - start).count() /
               (double)iterations;
    };
    const double scalar_us = benchmark(true);
    const double warp_us = benchmark(false);
    (void)unsetenv("DS4_CUDA_QWEN35_DISABLE_WARP_ROUTER");
    ok = ok && warp_us < scalar_us;
    std::fprintf(stderr,
                 "Qwen3.5 router top-%u: %s scalar=%.3f us warp=%.3f us speedup=%.2fx\n",
                 n_used, ok ? "PASS" : "FAIL", scalar_us, warp_us,
                 scalar_us / warp_us);
    ds4_gpu_tensor_free(weights); ds4_gpu_tensor_free(selected); ds4_gpu_tensor_free(logits);
    return ok;
}

bool test_q4_vec_parity() {
    constexpr int out_rows = 257;
    constexpr int tokens = 2;
    constexpr int cols = 512;
    constexpr size_t block_bytes = 144;
    const size_t blocks_per_row = (size_t)cols / 256u;
    std::vector<uint8_t> weights((size_t)out_rows * blocks_per_row * block_bytes, 0u);
    for (size_t block = 0; block < (size_t)out_rows * blocks_per_row; block++) {
        uint8_t *p = weights.data() + block * block_bytes;
        /* d and dmin = 1.0 in IEEE-754 half; the remaining fields form a
         * finite, non-degenerate Q4_K oracle with both low/high scales used. */
        p[0] = 0x00; p[1] = 0x3c;
        p[2] = 0x00; p[3] = 0x3c;
        for (size_t i = 0; i < 12; i++) p[4 + i] = (uint8_t)(3u + 11u * i + block);
        for (size_t i = 16; i < block_bytes; i++) {
            p[i] = (uint8_t)(17u * i + 5u * block);
        }
    }
    std::vector<float> x_host((size_t)tokens * cols);
    for (int i = 0; i < tokens * cols; i++) {
        x_host[i] = 0.013f * (float)((i * 7) % 31 - 15);
    }

    void *d_weights = nullptr;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)tokens * cols * sizeof(float));
    ds4_gpu_tensor *dense = ds4_gpu_tensor_alloc((uint64_t)tokens * out_rows * sizeof(float));
    ds4_gpu_tensor *vec = ds4_gpu_tensor_alloc((uint64_t)tokens * out_rows * sizeof(float));
    bool ok = x && dense && vec &&
              cudaMalloc(&d_weights, weights.size()) == cudaSuccess &&
              cudaMemcpy(d_weights, weights.data(), weights.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              ds4_gpu_tensor_write(x, 0, x_host.data(), x_host.size() * sizeof(float));
    if (ok) {
        ok = ds4_mmq_q4_K_dense(
                 d_weights, (const float *)ds4_gpu_tensor_contents(x),
                 (float *)ds4_gpu_tensor_contents(dense), out_rows, tokens, cols, 0) == 0 &&
             ds4_mmq_q4_K_dense_vec(
                 d_weights, (const float *)ds4_gpu_tensor_contents(x),
                 (float *)ds4_gpu_tensor_contents(vec), out_rows, tokens, cols, 0) == 0 &&
             cudaDeviceSynchronize() == cudaSuccess;
    }
    std::vector<float> dense_host((size_t)tokens * out_rows);
    std::vector<float> vec_host((size_t)tokens * out_rows);
    if (ok) {
        ok = ds4_gpu_tensor_read(dense, 0, dense_host.data(),
                                 dense_host.size() * sizeof(float)) &&
             ds4_gpu_tensor_read(vec, 0, vec_host.data(),
                                 vec_host.size() * sizeof(float));
    }
    float worst = 0.0f;
    size_t worst_i = 0;
    bool finite = ok;
    for (size_t i = 0; i < dense_host.size(); i++) {
        const float diff = std::fabs(dense_host[i] - vec_host[i]);
        if (!std::isfinite(vec_host[i])) finite = false;
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
    }
    ok = ok && finite && worst <= 0.1f;
    std::fprintf(stderr, "Qwen3.5 Q4_K MMVQ N=2 bounded parity: %s max_abs=%g at=%zu\n",
                 ok ? "PASS" : "FAIL", worst, worst_i);
    if (!ok) {
        std::fprintf(stderr, "Qwen3.5 Q4_K MMVQ detail: dense=%g vec=%g\n",
                     dense_host[worst_i], vec_host[worst_i]);
    }
    if (d_weights) cudaFree(d_weights);
    ds4_gpu_tensor_free(vec);
    ds4_gpu_tensor_free(dense);
    ds4_gpu_tensor_free(x);
    return ok;
}

bool test_q6_vec_parity() {
    constexpr int out_rows = 257;
    constexpr int tokens = 8;
    constexpr int cols = 512;
    constexpr size_t block_bytes = 210;
    const size_t blocks_per_row = (size_t)cols / 256u;
    std::vector<uint8_t> weights((size_t)out_rows * blocks_per_row * block_bytes, 0u);
    for (size_t block = 0; block < weights.size() / block_bytes; block++) {
        uint8_t *p = weights.data() + block * block_bytes;
        for (size_t i = 0; i < 192; i++) {
            p[i] = (uint8_t)(17u * i + 3u * block);
        }
        for (size_t i = 192; i < 208; i++) {
            p[i] = (uint8_t)(1u + (i + block) % 11u);
        }
        p[208] = 0x00;
        p[209] = 0x3c; /* Q6_K super-block scale = 1. */
    }
    std::vector<float> x_host((size_t)tokens * cols);
    for (size_t i = 0; i < x_host.size(); i++) {
        x_host[i] = 0.009f * (float)((int)((i * 7u) % 43u) - 21);
    }

    void *d_weights = nullptr;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)tokens * cols * sizeof(float));
    ds4_gpu_tensor *dense = ds4_gpu_tensor_alloc((uint64_t)tokens * out_rows * sizeof(float));
    ds4_gpu_tensor *vec = ds4_gpu_tensor_alloc((uint64_t)tokens * out_rows * sizeof(float));
    bool ok = x && dense && vec &&
              cudaMalloc(&d_weights, weights.size()) == cudaSuccess &&
              cudaMemcpy(d_weights, weights.data(), weights.size(),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              ds4_gpu_tensor_write(x, 0, x_host.data(), x_host.size() * sizeof(float));
    if (ok) {
        ok = ds4_mmq_q6_K_dense(
                 d_weights, (const float *)ds4_gpu_tensor_contents(x),
                 (float *)ds4_gpu_tensor_contents(dense), out_rows, tokens, cols, 0) == 0 &&
             ds4_mmq_q6_K_dense_vec(
                 d_weights, (const float *)ds4_gpu_tensor_contents(x),
                 (float *)ds4_gpu_tensor_contents(vec), out_rows, tokens, cols, 0) == 0 &&
             cudaDeviceSynchronize() == cudaSuccess;
    }
    std::vector<float> dense_host((size_t)tokens * out_rows);
    std::vector<float> vec_host((size_t)tokens * out_rows);
    if (ok) {
        ok = ds4_gpu_tensor_read(dense, 0, dense_host.data(),
                                 dense_host.size() * sizeof(float)) &&
             ds4_gpu_tensor_read(vec, 0, vec_host.data(),
                                 vec_host.size() * sizeof(float));
    }
    float worst = 0.0f;
    float peak = 0.0f;
    size_t worst_i = 0;
    double sum_squared_error = 0.0;
    double dot = 0.0;
    double dense_norm = 0.0;
    double vec_norm = 0.0;
    for (size_t i = 0; ok && i < dense_host.size(); i++) {
        const float reference = dense_host[i];
        const float got = vec_host[i];
        const float diff = std::fabs(reference - got);
        if (!std::isfinite(reference) || !std::isfinite(got)) ok = false;
        sum_squared_error += (double)diff * diff;
        dot += (double)reference * got;
        dense_norm += (double)reference * reference;
        vec_norm += (double)got * got;
        peak = std::max(peak, std::fabs(reference));
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
    }
    const double rmse = std::sqrt(sum_squared_error / dense_host.size());
    const double cosine = dot / std::sqrt(dense_norm * vec_norm);
    /* MMQ and MMVQ use different Q8_1 activation quantizers and reduction
     * orders. Compare the whole projection so near-cancelled elements do not
     * turn harmless accumulation differences into unbounded relative error. */
    ok = ok && peak > 1.0e-6f &&
         worst <= 5.0e-4f * peak &&
         rmse <= 1.0e-4 * peak &&
         cosine >= 0.999999;
    std::fprintf(stderr,
                 "Qwen3.5 Q6_K MMVQ N=8 bounded parity: %s max_abs=%g "
                 "peak=%g rmse=%g cosine=%.9f at=%zu\n",
                 ok ? "PASS" : "FAIL", worst, peak, rmse, cosine, worst_i);
    if (!ok && worst_i < dense_host.size()) {
        std::fprintf(stderr, "Qwen3.5 Q6_K MMVQ detail: dense=%g vec=%g\n",
                     dense_host[worst_i], vec_host[worst_i]);
    }
    if (d_weights) cudaFree(d_weights);
    ds4_gpu_tensor_free(vec);
    ds4_gpu_tensor_free(dense);
    ds4_gpu_tensor_free(x);
    return ok;
}

bool test_q8_pair_parity() {
    constexpr uint32_t in_dim = 512;
    constexpr uint32_t out0_dim = 257;
    constexpr uint32_t out1_dim = 193;
    constexpr uint32_t blocks = in_dim / 32u;
    constexpr uint32_t block_bytes = 34u;
    const uint64_t out0_bytes = (uint64_t)out0_dim * blocks * block_bytes;
    const uint64_t out1_offset = out0_bytes;
    const uint64_t model_size = out0_bytes +
                                (uint64_t)out1_dim * blocks * block_bytes;
    std::vector<uint8_t> model((size_t)model_size, 0u);
    for (uint64_t row = 0; row < out0_dim + out1_dim; row++) {
        const uint64_t base = row < out0_dim
            ? row * blocks * block_bytes
            : out1_offset + (row - out0_dim) * blocks * block_bytes;
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *p = model.data() + base + (uint64_t)block * block_bytes;
            p[0] = 0x00; p[1] = 0x3c; /* Q8_0 scale = 1 */
            for (uint32_t i = 0; i < 32u; i++) {
                p[2u + i] = (uint8_t)(3u + 11u * i + 7u * block + row);
            }
        }
    }
    std::vector<float> x_host(in_dim);
    for (uint32_t i = 0; i < in_dim; i++) {
        x_host[i] = 0.017f * (float)((int)((i * 13u) % 41u) - 20);
    }

    ds4_gpu_set_qwen35_model(true);
    ds4_gpu_set_ssd_streaming(false);
    (void)setenv("DS4_CUDA_COPY_MODEL", "1", 1);
    const bool mapped = ds4_gpu_set_model_map(model.data(), model.size()) != 0;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    ds4_gpu_tensor *pair0 = ds4_gpu_tensor_alloc((uint64_t)out0_dim * sizeof(float));
    ds4_gpu_tensor *pair1 = ds4_gpu_tensor_alloc((uint64_t)out1_dim * sizeof(float));
    ds4_gpu_tensor *ref0 = ds4_gpu_tensor_alloc((uint64_t)out0_dim * sizeof(float));
    ds4_gpu_tensor *ref1 = ds4_gpu_tensor_alloc((uint64_t)out1_dim * sizeof(float));
    bool ok = mapped && x && pair0 && pair1 && ref0 && ref1 &&
              ds4_gpu_tensor_write(x, 0, x_host.data(),
                                   x_host.size() * sizeof(float));
    if (ok) {
        ok = ds4_gpu_matmul_q8_0_pair_tensor(
                 pair0, pair1, model.data(), model.size(),
                 0, out1_offset, in_dim, out0_dim, out1_dim, x, 1) != 0 &&
             ds4_gpu_matmul_quant_tensor(
                 ref0, model.data(), model.size(), 0, 8u,
                 in_dim, out0_dim, x, 1) != 0 &&
             ds4_gpu_matmul_quant_tensor(
                 ref1, model.data(), model.size(), out1_offset, 8u,
                 in_dim, out1_dim, x, 1) != 0 &&
             ds4_gpu_synchronize();
    }
    std::vector<float> got0(out0_dim), got1(out1_dim), expected0(out0_dim), expected1(out1_dim);
    if (ok) {
        ok = ds4_gpu_tensor_read(pair0, 0, got0.data(), got0.size() * sizeof(float)) &&
             ds4_gpu_tensor_read(pair1, 0, got1.data(), got1.size() * sizeof(float)) &&
             ds4_gpu_tensor_read(ref0, 0, expected0.data(), expected0.size() * sizeof(float)) &&
             ds4_gpu_tensor_read(ref1, 0, expected1.data(), expected1.size() * sizeof(float));
    }
    float worst = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; ok && i < got0.size(); i++) {
        const float diff = std::fabs(got0[i] - expected0[i]);
        if (!std::isfinite(got0[i]) || !std::isfinite(expected0[i]) || diff > worst) {
            worst = diff;
            worst_i = i;
        }
    }
    for (size_t i = 0; ok && i < got1.size(); i++) {
        const float diff = std::fabs(got1[i] - expected1[i]);
        if (!std::isfinite(got1[i]) || !std::isfinite(expected1[i]) || diff > worst) {
            worst = diff;
            worst_i = out0_dim + i;
        }
    }
    ok = ok && worst <= 1.0e-6f;
    std::fprintf(stderr, "Qwen3.5 Q8_0 pair decode parity: %s max_abs=%g at=%zu\n",
                 ok ? "PASS" : "FAIL", worst, worst_i);
    ds4_gpu_tensor_free(ref1); ds4_gpu_tensor_free(ref0);
    ds4_gpu_tensor_free(pair1); ds4_gpu_tensor_free(pair0); ds4_gpu_tensor_free(x);
    return ok;
}

bool test_q_gate_split_and_sigmoid() {
    constexpr uint32_t n_head = 3;
    constexpr uint32_t head_dim = 4;
    constexpr uint32_t n = n_head * head_dim;
    std::vector<float> mixed(2u * n);
    std::vector<float> x(n);
    std::vector<float> expected_q(n);
    std::vector<float> expected_out(n);
    std::vector<float> expected_scaled(n);
    const float scale_gate = -0.75f;
    for (uint32_t head = 0; head < n_head; head++) {
        for (uint32_t lane = 0; lane < head_dim; lane++) {
            const uint32_t i = head * head_dim + lane;
            const uint32_t src = head * 2u * head_dim + lane;
            expected_q[i] = 10.0f * (float)head + (float)lane + 0.25f;
            const float gate = (float)((int)i - 5) * 0.375f;
            x[i] = 0.5f + 0.125f * (float)i;
            mixed[src] = expected_q[i];
            mixed[src + head_dim] = gate;
            expected_out[i] = x[i] * sigmoid(gate);
            expected_scaled[i] = x[i] * sigmoid(scale_gate);
        }
    }

    ds4_gpu_tensor *d_mixed = ds4_gpu_tensor_alloc(mixed.size() * sizeof(float));
    ds4_gpu_tensor *d_q = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *d_gate = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *d_x = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *d_out = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *d_scale_gate = ds4_gpu_tensor_alloc(sizeof(float));
    ds4_gpu_tensor *d_scaled = ds4_gpu_tensor_alloc(n * sizeof(float));
    bool ok = d_mixed && d_q && d_gate && d_x && d_out && d_scale_gate && d_scaled;
    ok = ok && ds4_gpu_tensor_write(d_mixed, 0, mixed.data(),
                                     mixed.size() * sizeof(float));
    ok = ok && ds4_gpu_tensor_write(d_x, 0, x.data(), x.size() * sizeof(float));
    ok = ok && ds4_gpu_tensor_write(d_scale_gate, 0, &scale_gate, sizeof(scale_gate));
    ok = ok && ds4_gpu_qwen35_split_q_gate_tensor(
                   d_q, d_gate, d_mixed, n_head, head_dim);
    ok = ok && ds4_gpu_sigmoid_mul_tensor(d_out, d_x, d_gate, n);
    ok = ok && ds4_gpu_sigmoid_scale_tensor(d_scaled, d_x, d_scale_gate, n);

    std::vector<float> got_q(n);
    std::vector<float> got_out(n);
    std::vector<float> got_scaled(n);
    ok = ok && ds4_gpu_tensor_read(d_q, 0, got_q.data(), n * sizeof(float));
    ok = ok && ds4_gpu_tensor_read(d_out, 0, got_out.data(), n * sizeof(float));
    ok = ok && ds4_gpu_tensor_read(d_scaled, 0, got_scaled.data(), n * sizeof(float));
    ok = ok && close(got_q, expected_q, "Qwen3.5 Q/gate split") &&
         close(got_out, expected_out, "Qwen3.5 sigmoid gate") &&
         close(got_scaled, expected_scaled, "Qwen3.5 shared sigmoid gate");
    std::fprintf(stderr, "Qwen3.5 interleaved Q/gate + sigmoid gates: %s\n",
                 ok ? "PASS" : "FAIL");
    ds4_gpu_tensor_free(d_scaled); ds4_gpu_tensor_free(d_scale_gate);
    ds4_gpu_tensor_free(d_out); ds4_gpu_tensor_free(d_x);
    ds4_gpu_tensor_free(d_gate); ds4_gpu_tensor_free(d_q);
    ds4_gpu_tensor_free(d_mixed);
    return ok;
}

bool test_qwen_mrope_layout() {
    constexpr uint32_t n_head = 2;
    constexpr uint32_t n_head_kv = 1;
    constexpr uint32_t head_dim = 8;
    constexpr uint32_t n_rot = 4;
    constexpr uint32_t ctx = 4;
    constexpr uint32_t pos = 3;
    constexpr float freq_base = 10000.0f;
    std::vector<float> q(n_head * head_dim);
    std::vector<float> k(n_head_kv * head_dim);
    std::vector<float> v(n_head_kv * head_dim, 0.25f);
    for (uint32_t i = 0; i < q.size(); i++) q[i] = 0.125f * (float)(i + 1u);
    for (uint32_t i = 0; i < k.size(); i++) k[i] = -0.2f * (float)(i + 1u);
    std::vector<float> expected_q = q;
    std::vector<float> expected_k = k;
    const float rope_freqs[n_rot / 2u] = {1.0f, 1.0f};

    auto rotate = [&](std::vector<float> &x, uint32_t heads) {
        for (uint32_t h = 0; h < heads; h++) {
            float *row = x.data() + (uint64_t)h * head_dim;
            for (uint32_t p = 0; p < n_rot / 2u; p++) {
                const float theta = (float)pos *
                    std::pow(freq_base, -2.0f * (float)p / (float)n_rot) /
                    rope_freqs[p];
                const float c = std::cos(theta);
                const float s = std::sin(theta);
                const float a = row[p];
                const float b = row[p + n_rot / 2u];
                row[p] = a * c - b * s;
                row[p + n_rot / 2u] = a * s + b * c;
            }
        }
    };
    rotate(expected_q, n_head);
    rotate(expected_k, n_head_kv);

    ds4_gpu_tensor *d_q = ds4_gpu_tensor_alloc(q.size() * sizeof(float));
    ds4_gpu_tensor *d_k = ds4_gpu_tensor_alloc(k.size() * sizeof(float));
    ds4_gpu_tensor *d_v = ds4_gpu_tensor_alloc(v.size() * sizeof(float));
    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(q.size() * sizeof(float));
    ds4_gpu_tensor *key_cache = ds4_gpu_tensor_alloc(
        (uint64_t)ctx * n_head_kv * head_dim * sizeof(float));
    ds4_gpu_tensor *value_cache = ds4_gpu_tensor_alloc(
        (uint64_t)ctx * n_head_kv * head_dim * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(
        (uint64_t)n_head * ctx * sizeof(float));
    ds4_gpu_tensor *freqs = ds4_gpu_tensor_alloc(sizeof(rope_freqs));
    bool ok = d_q && d_k && d_v && heads && key_cache && value_cache && scores && freqs;
    ok = ok && ds4_gpu_tensor_write(d_q, 0, q.data(), q.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(d_k, 0, k.data(), k.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(d_v, 0, v.data(), v.size() * sizeof(float)) &&
         ds4_gpu_tensor_write(freqs, 0, rope_freqs, sizeof(rope_freqs)) &&
         ds4_gpu_tensor_fill_f32(key_cache, 0.0f, (uint64_t)ctx * n_head_kv * head_dim) &&
         ds4_gpu_tensor_fill_f32(value_cache, 0.0f, (uint64_t)ctx * n_head_kv * head_dim) &&
         ds4_gpu_qwen35_attention_tensor(
             heads, d_q, d_k, d_v, key_cache, value_cache, scores, freqs,
             0u, pos, ctx, n_head, n_head_kv, head_dim, n_rot, freq_base) &&
         ds4_gpu_synchronize();
    std::vector<float> got_q(q.size());
    std::vector<float> got_k(k.size());
    ok = ok && ds4_gpu_tensor_read(d_q, 0, got_q.data(), got_q.size() * sizeof(float)) &&
         ds4_gpu_tensor_read(d_k, 0, got_k.data(), got_k.size() * sizeof(float)) &&
         close(got_q, expected_q, "Qwen3.5 MRoPE Q") &&
         close(got_k, expected_k, "Qwen3.5 MRoPE K");
    std::fprintf(stderr, "Qwen3.5 split-half MRoPE layout: %s\n", ok ? "PASS" : "FAIL");
    ds4_gpu_tensor_free(freqs); ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(value_cache); ds4_gpu_tensor_free(key_cache);
    ds4_gpu_tensor_free(heads); ds4_gpu_tensor_free(d_v);
    ds4_gpu_tensor_free(d_k); ds4_gpu_tensor_free(d_q);
    return ok;
}

bool test_qwen_attention_sequence() {
    constexpr uint32_t n_head = 4;
    constexpr uint32_t n_head_kv = 2;
    constexpr uint32_t head_dim = 8;
    constexpr uint32_t n_rot = 4;
    constexpr uint32_t ctx = 4;
    constexpr float freq_base = 10000.0f;
    const float rope_freqs[n_rot / 2u] = {1.0f, 1.0f};
    const uint32_t q_dim = n_head * head_dim;
    const uint32_t kv_dim = n_head_kv * head_dim;

    std::vector<float> key_ref((uint64_t)ctx * kv_dim, 0.0f);
    std::vector<float> value_ref((uint64_t)ctx * kv_dim, 0.0f);
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc((uint64_t)q_dim * sizeof(float));
    ds4_gpu_tensor *k = ds4_gpu_tensor_alloc((uint64_t)kv_dim * sizeof(float));
    ds4_gpu_tensor *v = ds4_gpu_tensor_alloc((uint64_t)kv_dim * sizeof(float));
    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc((uint64_t)q_dim * sizeof(float));
    ds4_gpu_tensor *key_cache = ds4_gpu_tensor_alloc(
        (uint64_t)ctx * kv_dim * sizeof(float));
    ds4_gpu_tensor *value_cache = ds4_gpu_tensor_alloc(
        (uint64_t)ctx * kv_dim * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(
        (uint64_t)n_head * ctx * sizeof(float));
    ds4_gpu_tensor *freqs = ds4_gpu_tensor_alloc(sizeof(rope_freqs));
    bool ok = q && k && v && heads && key_cache && value_cache && scores && freqs;
    ok = ok && ds4_gpu_tensor_fill_f32(key_cache, 0.0f, (uint64_t)ctx * kv_dim) &&
         ds4_gpu_tensor_fill_f32(value_cache, 0.0f, (uint64_t)ctx * kv_dim) &&
         ds4_gpu_tensor_write(freqs, 0, rope_freqs, sizeof(rope_freqs));
    float worst = 0.0f;
    size_t worst_i = 0;

    auto rotate = [&](std::vector<float> &x, uint32_t heads_count, uint32_t pos) {
        for (uint32_t h = 0; h < heads_count; h++) {
            float *row = x.data() + (uint64_t)h * head_dim;
            for (uint32_t p = 0; p < n_rot / 2u; p++) {
                const float theta = (float)pos *
                    std::pow(freq_base, -2.0f * (float)p / (float)n_rot);
                const float c = std::cos(theta);
                const float s = std::sin(theta);
                const float a = row[p];
                const float b = row[p + n_rot / 2u];
                row[p] = a * c - b * s;
                row[p + n_rot / 2u] = a * s + b * c;
            }
        }
    };

    for (uint32_t pos = 0; ok && pos < ctx; pos++) {
        std::vector<float> q_host(q_dim), k_host(kv_dim), v_host(kv_dim);
        for (uint32_t i = 0; i < q_dim; i++) {
            q_host[i] = 0.07f * (float)((int)((i * 11u + pos * 7u) % 31u) - 15);
        }
        for (uint32_t i = 0; i < kv_dim; i++) {
            k_host[i] = 0.05f * (float)((int)((i * 13u + pos * 5u) % 29u) - 14);
            v_host[i] = 0.03f * (float)((int)((i * 17u + pos * 3u) % 37u) - 18);
        }
        std::vector<float> q_expected = q_host;
        std::vector<float> k_expected = k_host;
        rotate(q_expected, n_head, pos);
        rotate(k_expected, n_head_kv, pos);
        std::copy(k_expected.begin(), k_expected.end(),
                  key_ref.begin() + (uint64_t)pos * kv_dim);
        std::copy(v_host.begin(), v_host.end(),
                  value_ref.begin() + (uint64_t)pos * kv_dim);

        std::vector<float> expected(q_dim, 0.0f);
        const uint32_t group = n_head / n_head_kv;
        for (uint32_t h = 0; h < n_head; h++) {
            const uint32_t kvh = h / group;
            float score[ctx] = {0.0f};
            float max_score = -INFINITY;
            for (uint32_t t = 0; t <= pos; t++) {
                for (uint32_t d = 0; d < head_dim; d++) {
                    score[t] += q_expected[(uint64_t)h * head_dim + d] *
                                key_ref[(uint64_t)t * kv_dim +
                                        (uint64_t)kvh * head_dim + d];
                }
                score[t] /= std::sqrt((float)head_dim);
                max_score = std::max(max_score, score[t]);
            }
            float denom = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) denom += std::exp(score[t] - max_score);
            for (uint32_t d = 0; d < head_dim; d++) {
                for (uint32_t t = 0; t <= pos; t++) {
                    expected[(uint64_t)h * head_dim + d] +=
                        std::exp(score[t] - max_score) / denom *
                        value_ref[(uint64_t)t * kv_dim +
                                  (uint64_t)kvh * head_dim + d];
                }
            }
        }

        ok = ds4_gpu_tensor_write(q, 0, q_host.data(), q_dim * sizeof(float)) &&
             ds4_gpu_tensor_write(k, 0, k_host.data(), kv_dim * sizeof(float)) &&
             ds4_gpu_tensor_write(v, 0, v_host.data(), kv_dim * sizeof(float)) &&
             ds4_gpu_qwen35_attention_tensor(
                 heads, q, k, v, key_cache, value_cache, scores, freqs,
                 0u, pos, ctx, n_head, n_head_kv, head_dim, n_rot, freq_base) &&
             ds4_gpu_synchronize();
        std::vector<float> got(q_dim);
        ok = ok && ds4_gpu_tensor_read(heads, 0, got.data(), q_dim * sizeof(float));
        for (size_t i = 0; ok && i < got.size(); i++) {
            const float diff = std::fabs(got[i] - expected[i]);
            if (diff > worst) {
                worst = diff;
                worst_i = (size_t)pos * q_dim + i;
            }
            if (!std::isfinite(got[i]) || diff > 2.0e-5f) ok = false;
        }
    }
    std::fprintf(stderr, "Qwen3.5 causal GQA sequence: %s max_abs=%g at=%zu\n",
                 ok ? "PASS" : "FAIL", worst, worst_i);
    ds4_gpu_tensor_free(freqs); ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(value_cache); ds4_gpu_tensor_free(key_cache);
    ds4_gpu_tensor_free(heads); ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(q);
    return ok;
}

bool test_q5_moe_vec_parity() {
    constexpr int rows = 257;
    constexpr int cols = 512;
    constexpr int n_expert = 8;
    constexpr size_t block_bytes = 176;
    const size_t blocks_per_row = (size_t)cols / 256u;
    const size_t expert_bytes = (size_t)rows * blocks_per_row * block_bytes;
    std::vector<uint8_t> weights((size_t)n_expert * expert_bytes, 0u);
    for (size_t block = 0; block < weights.size() / block_bytes; block++) {
        uint8_t *p = weights.data() + block * block_bytes;
        /* Q5_K block: finite d/dmin, populated scales, high bits, and codes. */
        p[0] = 0x00; p[1] = 0x3c;
        p[2] = 0x00; p[3] = 0x3c;
        for (size_t i = 0; i < 12; i++) p[4 + i] = (uint8_t)(5u + 13u * i + block);
        for (size_t i = 16; i < block_bytes; i++) {
            p[i] = (uint8_t)(19u * i + 7u * block);
        }
    }
    std::vector<float> x_host((size_t)n_expert * cols);
    for (size_t i = 0; i < x_host.size(); i++) {
        x_host[i] = 0.011f * (float)((int)((i * 5u) % 37u) - 18);
    }
    std::vector<int32_t> ids_host(n_expert);
    for (int i = 0; i < n_expert; i++) ids_host[i] = i;

    void *d_weights = nullptr;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(
        (uint64_t)x_host.size() * sizeof(float));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(
        (uint64_t)ids_host.size() * sizeof(int32_t));
    ds4_gpu_tensor *vec = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * rows * sizeof(float));
    ds4_gpu_tensor *reference_tensor = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * rows * sizeof(float));
    bool ok = x && ids && vec && reference_tensor &&
              cudaMalloc(&d_weights, weights.size()) == cudaSuccess &&
              cudaMemcpy(d_weights, weights.data(), weights.size(),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              ds4_gpu_tensor_write(x, 0, x_host.data(),
                                   x_host.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(ids, 0, ids_host.data(),
                                   ids_host.size() * sizeof(int32_t));
    std::vector<float> reference((size_t)n_expert * rows, 0.0f);
    if (ok) {
        for (int token = 0; token < n_expert; token++) {
            ok = ds4_mmq_q5_K_dense(
                     (const uint8_t *)d_weights + (size_t)token * expert_bytes,
                     (const float *)ds4_gpu_tensor_contents(x) +
                         (size_t)token * cols,
                     (float *)ds4_gpu_tensor_contents(reference_tensor) +
                         (size_t)token * rows,
                     rows, 1, cols, 0) == 0;
        }
        ok = ok && ds4_mmq_q5_K_moe(
                     d_weights,
                     (const float *)ds4_gpu_tensor_contents(x),
                     (const int32_t *)ds4_gpu_tensor_contents(ids),
                     (float *)ds4_gpu_tensor_contents(vec),
                     rows, cols, n_expert, n_expert, 1, 0) == 0 &&
             cudaDeviceSynchronize() == cudaSuccess;
    }
    std::vector<float> got((size_t)n_expert * rows, 0.0f);
    if (ok) {
        ok = ds4_gpu_tensor_read(vec, 0, got.data(),
                                 got.size() * sizeof(float)) &&
             ds4_gpu_tensor_read(reference_tensor, 0, reference.data(),
                                 reference.size() * sizeof(float));
    }
    float worst = 0.0f;
    size_t worst_i = 0;
    float peak = 0.0f;
    float worst_rel = 0.0f;
    size_t worst_rel_i = 0;
    size_t outliers = 0;
    bool bounded = true;
    for (size_t i = 0; ok && i < got.size(); i++) {
        const float diff = std::fabs(got[i] - reference[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(reference[i])) ok = false;
        peak = std::max(peak, std::fabs(got[i]));
        if (diff > 2.0e-4f + 2.0e-4f * std::fabs(reference[i])) {
            bounded = false;
            outliers++;
        }
        const float rel = diff / std::max(std::fabs(reference[i]), 1.0e-6f);
        if (rel > worst_rel) {
            worst_rel = rel;
            worst_rel_i = i;
        }
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
    }
    ok = ok && bounded && peak > 1.0e-6f;
    std::fprintf(stderr,
                 "Qwen3.5 Q5_K MMQ MoE bounded parity: %s max_abs=%g peak=%g "
                 "rel=%g outliers=%zu at=%zu/%zu\n",
                 ok ? "PASS" : "FAIL", worst, peak, worst_rel, outliers,
                 worst_i, worst_rel_i);
    if (d_weights) cudaFree(d_weights);
    ds4_gpu_tensor_free(reference_tensor);
    ds4_gpu_tensor_free(vec);
    ds4_gpu_tensor_free(ids);
    ds4_gpu_tensor_free(x);
    return ok;
}

bool test_q6_moe_vec_parity() {
    constexpr int rows = 257;
    constexpr int cols = 512;
    constexpr int n_expert = 8;
    constexpr size_t block_bytes = 210;
    const size_t blocks_per_row = (size_t)cols / 256u;
    const size_t expert_bytes = (size_t)rows * blocks_per_row * block_bytes;
    std::vector<uint8_t> weights((size_t)n_expert * expert_bytes, 0u);
    for (size_t block = 0; block < weights.size() / block_bytes; block++) {
        uint8_t *p = weights.data() + block * block_bytes;
        for (size_t i = 0; i < 192; i++) p[i] = (uint8_t)(17u * i + 3u * block);
        for (size_t i = 192; i < 208; i++) p[i] = (uint8_t)(1u + (i + block) % 11u);
        p[208] = 0x00; p[209] = 0x3c; /* Q6_K super-block scale = 1. */
    }
    std::vector<float> x_host((size_t)n_expert * cols);
    for (size_t i = 0; i < x_host.size(); i++) {
        x_host[i] = 0.009f * (float)((int)((i * 7u) % 43u) - 21);
    }
    std::vector<int32_t> ids_host(n_expert);
    for (int i = 0; i < n_expert; i++) ids_host[i] = i;

    void *d_weights = nullptr;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)x_host.size() * sizeof(float));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc((uint64_t)n_expert * sizeof(int32_t));
    ds4_gpu_tensor *moe = ds4_gpu_tensor_alloc((uint64_t)n_expert * rows * sizeof(float));
    ds4_gpu_tensor *dense = ds4_gpu_tensor_alloc((uint64_t)n_expert * rows * sizeof(float));
    bool ok = x && ids && moe && dense &&
              cudaMalloc(&d_weights, weights.size()) == cudaSuccess &&
              cudaMemcpy(d_weights, weights.data(), weights.size(),
                         cudaMemcpyHostToDevice) == cudaSuccess &&
              ds4_gpu_tensor_write(x, 0, x_host.data(), x_host.size() * sizeof(float)) &&
              ds4_gpu_tensor_write(ids, 0, ids_host.data(), ids_host.size() * sizeof(int32_t));
    if (ok) {
        for (int token = 0; token < n_expert; token++) {
            ok = ok && ds4_mmq_q6_K_dense(
                (const uint8_t *)d_weights + (size_t)token * expert_bytes,
                (const float *)ds4_gpu_tensor_contents(x) + (size_t)token * cols,
                (float *)ds4_gpu_tensor_contents(dense) + (size_t)token * rows,
                rows, 1, cols, 0) == 0;
        }
        ok = ok && ds4_mmq_q6_K_moe(
            d_weights, (const float *)ds4_gpu_tensor_contents(x),
            (const int32_t *)ds4_gpu_tensor_contents(ids),
            (float *)ds4_gpu_tensor_contents(moe), rows, cols,
            n_expert, n_expert, 1, 0) == 0 &&
            cudaDeviceSynchronize() == cudaSuccess;
    }
    std::vector<float> got((size_t)n_expert * rows);
    std::vector<float> expected((size_t)n_expert * rows);
    ok = ok && ds4_gpu_tensor_read(moe, 0, got.data(), got.size() * sizeof(float)) &&
         ds4_gpu_tensor_read(dense, 0, expected.data(), expected.size() * sizeof(float));
    float worst = 0.0f;
    float peak = 0.0f;
    size_t outliers = 0;
    for (size_t i = 0; ok && i < got.size(); i++) {
        const float diff = std::fabs(got[i] - expected[i]);
        peak = std::max(peak, std::fabs(expected[i]));
        if (!std::isfinite(got[i]) || !std::isfinite(expected[i])) ok = false;
        if (diff > 2.0e-4f + 2.0e-4f * std::fabs(expected[i])) outliers++;
        worst = std::max(worst, diff);
    }
    ok = ok && peak > 1.0e-6f && outliers == 0;
    std::fprintf(stderr,
                 "Qwen3.5 Q6_K MMQ MoE bounded parity: %s max_abs=%g peak=%g outliers=%zu\n",
                 ok ? "PASS" : "FAIL", worst, peak, outliers);
    if (d_weights) cudaFree(d_weights);
    ds4_gpu_tensor_free(dense); ds4_gpu_tensor_free(moe);
    ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(x);
    return ok;
}

bool test_q4_q5_top8_route() {
    constexpr uint32_t n_total_expert = 8;
    constexpr uint32_t n_expert = 8;
    constexpr uint32_t expert_in_dim = 3072;
    constexpr uint32_t expert_mid_dim = 1024;
    constexpr uint32_t out_dim = 3072;
    constexpr uint64_t q4_block_bytes = 144;
    constexpr uint64_t q5_block_bytes = 176;
    constexpr uint64_t gate_row_bytes =
        (expert_in_dim / 256u) * q4_block_bytes;
    constexpr uint64_t down_row_bytes =
        (expert_mid_dim / 256u) * q5_block_bytes;
    constexpr uint64_t gate_expert_bytes =
        (uint64_t)expert_mid_dim * gate_row_bytes;
    constexpr uint64_t down_expert_bytes =
        (uint64_t)out_dim * down_row_bytes;
    constexpr uint64_t gate_bytes =
        (uint64_t)n_total_expert * gate_expert_bytes;
    constexpr uint64_t down_bytes =
        (uint64_t)n_total_expert * down_expert_bytes;
    constexpr uint64_t up_offset = gate_bytes;
    constexpr uint64_t down_offset = gate_bytes + gate_bytes;
    constexpr uint64_t model_size = down_offset + down_bytes;

    /* This is the exact Qwen split tensor geometry. Use a small canonical
     * nonzero block pattern so the direct Q5_K/Q8_K path can be compared with
     * the quality-reference MMQ path below. */
    std::vector<uint8_t> model((size_t)model_size, 0u);
    auto fill_q4 = [](uint8_t *base, size_t bytes) {
        for (size_t off = 0; off < bytes; off += 144u) {
            uint8_t *p = base + off;
            p[0] = 0x00; p[1] = 0x3c;  /* d = 1 */
            p[2] = 0x00; p[3] = 0x00;  /* dmin = 0 */
            for (size_t i = 4; i < 16; i++) p[i] = 1u;
            for (size_t i = 16; i < 144; i++) p[i] = 0x11u;
        }
    };
    auto fill_q5 = [](uint8_t *base, size_t bytes) {
        for (size_t off = 0; off < bytes; off += 176u) {
            uint8_t *p = base + off;
            p[0] = 0x00; p[1] = 0x3c;  /* d = 1 */
            p[2] = 0x00; p[3] = 0x00;  /* dmin = 0 */
            for (size_t i = 4; i < 16; i++) p[i] = 1u;
            for (size_t i = 16; i < 48; i++) p[i] = 0x55u;
            for (size_t i = 48; i < 176; i++) p[i] = 0x11u;
        }
    };
    fill_q4(model.data(), (size_t)gate_bytes);
    fill_q4(model.data() + gate_bytes, (size_t)gate_bytes);
    fill_q5(model.data() + down_offset, (size_t)down_bytes);
    std::vector<float> x_host(expert_in_dim);
    std::vector<int32_t> selected_host(n_expert);
    std::vector<float> weights_host(n_expert, 1.0f / (float)n_expert);
    for (uint32_t i = 0; i < expert_in_dim; i++) {
        x_host[i] = 0.01f * (float)((int)(i % 29u) - 14);
    }
    for (uint32_t i = 0; i < n_expert; i++) selected_host[i] = (int32_t)i;

    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    ds4_gpu_set_qwen35_model(true);
    (void)setenv("DS4_CUDA_COPY_MODEL", "1", 1);
    bool ok = ds4_gpu_set_model_map(model.data(), model.size()) != 0;
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * expert_mid_dim * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * expert_mid_dim * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * expert_mid_dim * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * out_dim * sizeof(float));
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)expert_in_dim * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * sizeof(int32_t));
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * sizeof(float));
    ok = ok && out && gate && up && mid && down && x && selected && weights;
    ok = ok && ds4_gpu_tensor_write(x, 0, x_host.data(),
                                    x_host.size() * sizeof(float));
    ok = ok && ds4_gpu_tensor_write(selected, 0, selected_host.data(),
                                    selected_host.size() * sizeof(int32_t));
    ok = ok && ds4_gpu_tensor_write(weights, 0, weights_host.data(),
                                    weights_host.size() * sizeof(float));
    auto run_route = [&](std::vector<float> &output) {
        return ds4_gpu_tensor_fill_f32(out, 7.0f, out_dim) &&
               ds4_gpu_routed_moe_one_tensor(
                   out, gate, up, mid, down,
                   model.data(), model.size(),
                   0, up_offset, down_offset,
                   12u, 13u,
                   gate_expert_bytes, gate_row_bytes,
                   down_expert_bytes, down_row_bytes,
                   expert_in_dim, expert_mid_dim, out_dim,
                   selected, weights, n_total_expert, n_expert,
                   7.0f, x, NULL, 0u, false) &&
               ds4_gpu_synchronize() &&
               ds4_gpu_tensor_read(out, 0, output.data(),
                                   output.size() * sizeof(float));
    };
    std::vector<float> direct_output(out_dim), mmq_output(out_dim);
    if (ok) {
        (void)unsetenv("DS4_CUDA_QWEN35_DISABLE_Q5_DIRECT");
        const bool direct_ok = run_route(direct_output);
        (void)setenv("DS4_CUDA_QWEN35_DISABLE_Q5_DIRECT", "1", 1);
        const bool mmq_ok = run_route(mmq_output);
        (void)unsetenv("DS4_CUDA_QWEN35_DISABLE_Q5_DIRECT");
        ok = direct_ok && mmq_ok;
    }
    float worst = 0.0f;
    size_t worst_i = 0;
    float peak = 0.0f;
    bool bounded = true;
    for (size_t i = 0; ok && i < direct_output.size(); i++) {
        if (!std::isfinite(direct_output[i]) || !std::isfinite(mmq_output[i])) {
            ok = false;
        }
        const float diff = std::fabs(direct_output[i] - mmq_output[i]);
        peak = std::max(peak, std::fabs(mmq_output[i]));
        if (diff > worst) {
            worst = diff;
            worst_i = i;
        }
        if (diff > 2.0e-3f + 2.0e-3f * std::fabs(mmq_output[i])) {
            bounded = false;
        }
    }
    ok = ok && bounded && peak > 1.0e-6f;
    std::fprintf(stderr,
                 "Qwen3.5 Q4_K gate/Q5_K direct-vs-MMQ: %s max_abs=%g "
                 "peak=%g at=%zu\n",
                 ok ? "PASS" : "FAIL", worst, peak, worst_i);

    ds4_gpu_tensor_free(weights); ds4_gpu_tensor_free(selected); ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(up);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(out);
    return ok;
}

bool test_q4_top8_route() {
    constexpr uint32_t n_total_expert = 8;
    constexpr uint32_t n_expert = 8;
    constexpr uint32_t expert_in_dim = 3072;
    constexpr uint32_t expert_mid_dim = 1024;
    constexpr uint32_t out_dim = 3072;
    constexpr uint64_t q4_block_bytes = 144;
    constexpr uint64_t gate_row_bytes =
        (expert_in_dim / 256u) * q4_block_bytes;
    constexpr uint64_t down_row_bytes =
        (expert_mid_dim / 256u) * q4_block_bytes;
    constexpr uint64_t gate_expert_bytes =
        (uint64_t)expert_mid_dim * gate_row_bytes;
    constexpr uint64_t down_expert_bytes =
        (uint64_t)out_dim * down_row_bytes;
    constexpr uint64_t gate_bytes =
        (uint64_t)n_total_expert * gate_expert_bytes;
    constexpr uint64_t down_bytes =
        (uint64_t)n_total_expert * down_expert_bytes;
    constexpr uint64_t up_offset = gate_bytes;
    constexpr uint64_t down_offset = gate_bytes + gate_bytes;
    constexpr uint64_t model_size = down_offset + down_bytes;
    constexpr uint32_t q4_k_type = 12;

    /* Zero Q4_K blocks are a deterministic oracle: every expert product must
     * be zero, while the test still traverses Qwen's top-8 graph geometry,
     * Q4 quantization, gate/up, mid quantization, and down reduction. */
    std::vector<uint8_t> model((size_t)model_size, 0u);
    std::vector<float> x_host(expert_in_dim);
    std::vector<int32_t> selected_host(n_expert);
    std::vector<float> weights_host(n_expert, 1.0f / (float)n_expert);
    for (uint32_t i = 0; i < expert_in_dim; i++) {
        x_host[i] = 0.01f * (float)((i % 29u) - 14);
    }
    for (uint32_t i = 0; i < n_expert; i++) selected_host[i] = (int32_t)i;

    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    ds4_gpu_set_qwen35_model(true);
    (void)setenv("DS4_CUDA_COPY_MODEL", "1", 1);
    bool ok = ds4_gpu_set_model_map(model.data(), model.size()) != 0;

    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * expert_mid_dim * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * expert_mid_dim * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * expert_mid_dim * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * out_dim * sizeof(float));
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)expert_in_dim * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * sizeof(int32_t));
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(
        (uint64_t)n_expert * sizeof(float));
    ok = ok && out && gate && up && mid && down && x && selected && weights;
    ok = ok && ds4_gpu_tensor_write(x, 0, x_host.data(),
                                    x_host.size() * sizeof(float));
    ok = ok && ds4_gpu_tensor_write(selected, 0, selected_host.data(),
                                    selected_host.size() * sizeof(int32_t));
    ok = ok && ds4_gpu_tensor_write(weights, 0, weights_host.data(),
                                    weights_host.size() * sizeof(float));

    std::vector<float> output(out_dim);
    for (int pass = 0; ok && pass < 2; pass++) {
        ok = ds4_gpu_tensor_fill_f32(out, 7.0f, out_dim) &&
             ds4_gpu_routed_moe_one_tensor(
                 out, gate, up, mid, down,
                 model.data(), model.size(),
                 0, up_offset, down_offset,
                 q4_k_type, q4_k_type,
                 gate_expert_bytes, gate_row_bytes,
                 down_expert_bytes, down_row_bytes,
                 expert_in_dim, expert_mid_dim, out_dim,
                 selected, weights, n_total_expert, n_expert,
                 7.0f, x, NULL, 0u, true) &&
             ds4_gpu_synchronize() &&
             ds4_gpu_tensor_read(out, 0, output.data(),
                                 output.size() * sizeof(float));
        float worst = 0.0f;
        for (float value : output) {
            if (!std::isfinite(value)) ok = false;
            worst = std::max(worst, std::fabs(value));
        }
        if (ok && worst > 1.0e-6f) ok = false;
        if (!ok) {
            std::fprintf(stderr, "Qwen3.5 Q4 top-8 route pass%d: FAIL max_abs=%g\n",
                         pass, worst);
        } else if (pass == 1) {
            std::fprintf(stderr, "Qwen3.5 Q4 top-8 route graph replay: PASS\n");
        }
    }

    if (ok) {
        const uint64_t fused_gate_expert_bytes = 2u * gate_expert_bytes;
        const uint64_t fused_up_offset = gate_expert_bytes;
        float worst = 0.0f;
        ok = ds4_gpu_tensor_fill_f32(out, 7.0f, out_dim) &&
             ds4_gpu_routed_moe_one_tensor(
                 out, gate, up, mid, down,
                 model.data(), model.size(),
                 0, fused_up_offset, down_offset,
                 q4_k_type, q4_k_type,
                 fused_gate_expert_bytes, gate_row_bytes,
                 down_expert_bytes, down_row_bytes,
                 expert_in_dim, expert_mid_dim, out_dim,
                 selected, weights, n_total_expert, n_expert,
                 7.0f, x, NULL, 0u, true) &&
             ds4_gpu_synchronize() &&
             ds4_gpu_tensor_read(out, 0, output.data(),
                                 output.size() * sizeof(float));
        for (float value : output) {
            if (!std::isfinite(value)) ok = false;
            worst = std::max(worst, std::fabs(value));
        }
        if (ok && worst > 1.0e-6f) ok = false;
        std::fprintf(stderr, "Qwen3.5 fused Q4 gate/up top-8: %s max_abs=%g\n",
                     ok ? "PASS" : "FAIL", worst);
    }

    ds4_gpu_tensor_free(weights); ds4_gpu_tensor_free(selected); ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(up);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(out);
    return ok;
}

} // namespace

int main() {
    if (!ds4_gpu_init()) return 1;
    const bool ok = test_gdn() && test_gdn_decode2_rollback() &&
                    test_router() && test_q4_vec_parity() && test_q6_vec_parity() &&
                    test_q8_pair_parity() && test_q_gate_split_and_sigmoid() &&
                    test_qwen_mrope_layout() && test_qwen_attention_sequence() &&
                    test_q5_moe_vec_parity() && test_q6_moe_vec_parity() &&
                    test_q4_q5_top8_route() &&
                    test_q4_top8_route();
    ds4_gpu_cleanup();
    return ok ? 0 : 1;
}
