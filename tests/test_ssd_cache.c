#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <string.h>
#include "ds4_ssd.h"

typedef struct {
    ds4_ssd_rows *rows;
    uint64_t key;
} worker;

static void *exercise_collision(void *arg) {
    const worker *w = arg;
    uint64_t data[64], copy[64];
    for (size_t j = 0; j < 64; j++) data[j] = w->key + j;
    for (unsigned i = 0; i < 4096; i++) {
        ds4_ssd_rows_put(w->rows, w->key, data, sizeof(data));
        if (ds4_ssd_rows_get(w->rows, w->key, copy, sizeof(copy)))
            assert(memcmp(data, copy, sizeof(data)) == 0);
    }
    return NULL;
}

static void host_rows(void) {
    assert(!ds4_ssd_rows_new(0, 512));
    assert(!ds4_ssd_rows_new(1024, UINT64_MAX));
    ds4_ssd_rows *rows = ds4_ssd_rows_new(1024, 512); /* One slot forces collisions. */
    assert(rows);
    unsigned char src[] = {7, 0, 1, 2, 3}, dst[5] = {0};
    assert(!ds4_ssd_rows_get(rows, 0, dst, sizeof(dst)));
    ds4_ssd_rows_put(rows, 0, src, sizeof(src));
    assert(!ds4_ssd_rows_get(rows, 0, dst, sizeof(dst) - 1));
    assert(ds4_ssd_rows_get(rows, 0, dst, sizeof(dst)));
    assert(!memcmp(src, dst, sizeof(dst)));
    assert(ds4_ssd_rows_hit_bytes(rows) == sizeof(src));
    ds4_ssd_rows_put(rows, UINT64_C(1) << 34, src, sizeof(src));
    assert(!ds4_ssd_rows_get(rows, 0, dst, sizeof(dst)));
    worker a = {rows, 7}, b = {rows, 13};
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, exercise_collision, &a));
    exercise_collision(&b);
    assert(!pthread_join(thread, NULL));
    ds4_ssd_rows_free(rows);
}

int main(void) {
    host_rows();
    const uint64_t gib = 1ull << 30;
    ds4_ssd_cache_plan p;
    unsetenv("DS4_SSD_AUTO_CACHE_PCT");
    assert(ds4_ssd_live_cache_slots(100, 0, 8, 20, 10) == 10);
    assert(ds4_ssd_live_cache_slots(99, 0, 8, 20, 10) == 0);
    assert(ds4_ssd_live_cache_slots(1000, 0, 8, 20, 10) == 20);
    assert(ds4_ssd_live_cache_slots(1000, 0, 8, 9, 10) == 0);
    assert(ds4_ssd_live_cache_slots(1, 0, 8, 20, 1) == 0);
    assert(ds4_ssd_live_cache_slots(100, 0, 0, 20, 10) == 0);
    /* An explicit reserve stays free, whatever the share would have been. */
    assert(ds4_ssd_live_cache_slots(100, 36, 8, 20, 1) == 8);   /* the share gives 10 */
    assert(ds4_ssd_live_cache_slots(100, 4, 8, 20, 1) == 12);   /* the share gives 10 */
    assert(ds4_ssd_live_cache_slots(99, 20, 8, 20, 10) == 0);
    assert(ds4_ssd_live_cache_slots(1000, 20, 8, 20, 10) == 20);
    assert(ds4_ssd_live_cache_slots(27, 20, 8, 20, 1) == 0);    /* never a partial pair */
    assert(ds4_ssd_live_cache_slots(28, 20, 8, 20, 1) == 1);
    assert(ds4_ssd_live_cache_slots(20, 20, 8, 20, 1) == 0);
    assert(ds4_ssd_live_cache_slots(10, 20, 8, 20, 1) == 0);    /* reserve above free */
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 0, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 86 * gib && p.cache_experts == 76);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 80, 0, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 80 * gib && p.cache_experts == 70);
    /* A large context reduces the combined static/cache budget. */
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 65 * gib, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 65 * gib && p.cache_experts == 55);
    assert(p.effective_cache_bytes == 55 * gib);
    setenv("DS4_SSD_AUTO_CACHE_PCT", "95", 1);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 65 * gib, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 65 * gib && p.cache_experts == 55);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 65 * gib, 10 * gib, gib, 8, &p));
    assert(p.cache_experts == 8 && p.effective_cache_bytes == 8 * gib);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 5 * gib, 10 * gib, gib, 1000, &p));
    assert(p.cache_experts == 1);
    assert(!ds4_ssd_auto_cache_plan(0, 86, 0, 0, gib, 0, &p));
    assert(!ds4_ssd_auto_cache_plan(gib, 86, 0, 0, 0, 0, &p));
    assert(!ds4_ssd_auto_cache_plan(gib, 100, 0, 0, gib, 0, &p));
    unsetenv("DS4_SSD_AUTO_CACHE_PCT");
    puts("SSD cache sizing: PASS");
    return 0;
}
