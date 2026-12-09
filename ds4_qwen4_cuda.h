#ifndef DS4_QWEN4_CUDA_H
#define DS4_QWEN4_CUDA_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t offset;
    uint64_t bytes;
    bool routed;
    bool q4_k;
} ds4_gpu_qwen4_weight_span;

/* Returns 1 for a split placement, 0 to use normal residency, or -1
 * when split placement is required and cannot fit. */
int ds4_gpu_qwen4_place_weights(const void *map, uint64_t size,
                               const ds4_gpu_qwen4_weight_span *spans,
                               uint32_t count, uint64_t graph_bytes);

#ifdef __cplusplus
}
#endif

#endif
