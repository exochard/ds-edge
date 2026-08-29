/* Achieved host-to-device bandwidth at the real expert record size.
 * Answers one question the in-tree upload-span counter cannot: is the
 * calibrated 950 us per expert genuine PCIe time, or issue overhead? */
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <stdlib.h>

#define SLOT_BYTES 6488064ull
#define ITERS 200

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void run(const char *label, void *host, void *dev, int split3) {
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    for (int w = 0; w < 10; w++) {
        cudaMemcpyAsync(dev, host, SLOT_BYTES, cudaMemcpyHostToDevice, s);
    }
    cudaStreamSynchronize(s);
    const double t0 = now_sec();
    for (int i = 0; i < ITERS; i++) {
        if (split3) {
            const size_t third = SLOT_BYTES / 3;
            cudaMemcpyAsync(dev, host, third, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync((char *)dev + third, (char *)host + third,
                            third, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync((char *)dev + 2 * third, (char *)host + 2 * third,
                            SLOT_BYTES - 2 * third, cudaMemcpyHostToDevice, s);
        } else {
            cudaMemcpyAsync(dev, host, SLOT_BYTES, cudaMemcpyHostToDevice, s);
        }
    }
    cudaStreamSynchronize(s);
    const double dt = now_sec() - t0;
    printf("%-28s %8.1f us/slot  %6.2f GB/s\n", label,
           dt / ITERS * 1e6, (double)SLOT_BYTES * ITERS / dt / 1e9);
    cudaStreamDestroy(s);
}

int main(void) {
    void *dev = NULL, *pinned = NULL;
    void *pageable = malloc(SLOT_BYTES);
    if (cudaMalloc(&dev, SLOT_BYTES) != cudaSuccess ||
        cudaMallocHost(&pinned, SLOT_BYTES) != cudaSuccess || !pageable) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    memset(pinned, 1, SLOT_BYTES);
    memset(pageable, 1, SLOT_BYTES);
    printf("record size %llu bytes\n", SLOT_BYTES);
    run("pinned, one copy", pinned, dev, 0);
    run("pinned, three copies", pinned, dev, 1);
    run("pageable, one copy", pageable, dev, 0);
    cudaFreeHost(pinned);
    cudaFree(dev);
    free(pageable);
    return 0;
}
