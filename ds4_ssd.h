#ifndef DS4_SSD_H
#define DS4_SSD_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    void *ptr;
    uint64_t bytes;
} ds4_ssd_memory_lock;

/* Each cache belongs to one open, immutable model file. */
typedef struct ds4_ssd_rows ds4_ssd_rows;
ds4_ssd_rows *ds4_ssd_rows_new(uint64_t budget, uint64_t row_size);
bool ds4_ssd_rows_get(ds4_ssd_rows *rows, uint64_t offset, void *dst, uint64_t size);
void ds4_ssd_rows_put(ds4_ssd_rows *rows, uint64_t offset, const void *src, uint64_t size);
uint64_t ds4_ssd_rows_hit_bytes(const ds4_ssd_rows *rows);
void ds4_ssd_rows_free(ds4_ssd_rows *rows);

typedef struct {
    uint64_t model_target_bytes;
    uint64_t cache_bytes;
    uint64_t effective_cache_bytes;
    uint32_t cache_experts;
} ds4_ssd_cache_plan;

bool ds4_parse_gib_arg(const char *s, uint64_t *bytes);
bool ds4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes);

uint32_t ds4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes);
bool ds4_ssd_auto_cache_plan(uint64_t            recommended_bytes,
                             uint32_t            default_percent,
                             uint64_t            model_limit_bytes,
                             uint64_t            non_routed_bytes,
                             uint64_t            per_expert_bytes,
                             uint64_t            max_model_experts,
                             ds4_ssd_cache_plan *out);

/* Bound the automatic pool by live device memory after graph allocation.
 * A nonzero reserve stays free; zero keeps the default share of free memory
 * (20%, or 100 - DS4_SSD_AUTO_CACHE_PCT).
 * The existing cache ceiling still applies. Never round a partial pair up. */
uint32_t ds4_ssd_live_cache_slots(uint64_t free_bytes, uint64_t reserve_bytes,
                                  uint64_t pair_bytes, uint32_t ceiling, uint32_t routes);

bool ds4_ssd_memory_lock_acquire(ds4_ssd_memory_lock *lock,
                                 uint64_t             bytes);
void ds4_ssd_memory_lock_release(ds4_ssd_memory_lock *lock);

#endif
