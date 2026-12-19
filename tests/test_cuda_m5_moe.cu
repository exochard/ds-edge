/* Mistral 5 streamed MoE: releasing a batch's scratch must give its VRAM
 * back, so a graph sized for a smaller batch sees it free.
 *
 *   test_cuda_m5_moe */
#include "ds4_gpu.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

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
    check_release();
    return 0;
}
