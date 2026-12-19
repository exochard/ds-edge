#include "ds4_ssd.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static const uint64_t DS4_GIB = 1024ull * 1024ull * 1024ull;

typedef struct {
    uint64_t offset, size;
    unsigned char busy;
} ds4_ssd_row;

struct ds4_ssd_rows {
    uint64_t count, stride, hit_bytes;
    unsigned char *data;
    ds4_ssd_row slots[];
};

ds4_ssd_rows *ds4_ssd_rows_new(uint64_t budget, uint64_t row_size) {
    if (!row_size || budget > SIZE_MAX || budget <= sizeof(ds4_ssd_rows) ||
        row_size > SIZE_MAX - sizeof(ds4_ssd_row)) return NULL;
    const uint64_t count = (budget - sizeof(ds4_ssd_rows)) / (row_size + sizeof(ds4_ssd_row));
    if (!count) return NULL;
    ds4_ssd_rows *rows = calloc(1, sizeof(*rows) + count * sizeof(ds4_ssd_row));
    if (!rows) return NULL;
    rows->data = malloc(count * row_size);
    if (!rows->data) { free(rows); return NULL; }
    rows->count = count;
    rows->stride = row_size;
    return rows;
}

/* The offsets are strongly aligned. Mix the high bits before indexing.
 * A colliding reader can always use its own staging row and read the file. */
static ds4_ssd_row *ssd_row_try_lock(ds4_ssd_rows *rows, uint64_t offset, uint64_t size) {
    if (!rows || !size || size > rows->stride) return NULL;
    const uint64_t hash = offset * UINT64_C(0x9e3779b97f4a7c15);
    ds4_ssd_row *slot = &rows->slots[(hash ^ (hash >> 32)) % rows->count];
    return __atomic_test_and_set(&slot->busy, __ATOMIC_ACQUIRE) ? NULL : slot;
}

bool ds4_ssd_rows_get(ds4_ssd_rows *rows, uint64_t offset, void *dst, uint64_t size) {
    ds4_ssd_row *slot = ssd_row_try_lock(rows, offset, size);
    if (!slot) return false;
    const bool hit = slot->offset == offset && slot->size == size;
    if (hit) {
        memcpy(dst, rows->data + (slot - rows->slots) * rows->stride, size);
        __atomic_fetch_add(&rows->hit_bytes, size, __ATOMIC_RELAXED);
    }
    __atomic_clear(&slot->busy, __ATOMIC_RELEASE);
    return hit;
}

void ds4_ssd_rows_put(ds4_ssd_rows *rows, uint64_t offset, const void *src, uint64_t size) {
    ds4_ssd_row *slot = ssd_row_try_lock(rows, offset, size);
    if (!slot) return;
    memcpy(rows->data + (slot - rows->slots) * rows->stride, src, size);
    slot->size = size;
    slot->offset = offset;
    __atomic_clear(&slot->busy, __ATOMIC_RELEASE);
}

uint64_t ds4_ssd_rows_hit_bytes(const ds4_ssd_rows *rows) {
    return rows ? __atomic_load_n(&rows->hit_bytes, __ATOMIC_RELAXED) : 0;
}

void ds4_ssd_rows_free(ds4_ssd_rows *rows) {
    if (!rows) return;
    free(rows->data);
    free(rows);
}

bool ds4_parse_gib_arg(const char *s, uint64_t *bytes) {
    if (bytes) *bytes = 0;
    if (!s || !s[0] || !bytes) return false;

    size_t len = strlen(s);
    if (len > 2 &&
        (s[len - 2] == 'g' || s[len - 2] == 'G') &&
        (s[len - 1] == 'b' || s[len - 1] == 'B')) {
        len -= 2;
    }
    if (len == 0) return false;
    for (size_t i = 0; i < len; i++) {
        if (!isdigit((unsigned char)s[i])) return false;
    }

    char numbuf[32];
    if (len >= sizeof(numbuf)) return false;
    memcpy(numbuf, s, len);
    numbuf[len] = '\0';

    errno = 0;
    unsigned long long v = strtoull(numbuf, NULL, 10);
    if (errno != 0 || v == 0 || v > UINT64_MAX / DS4_GIB) return false;

    *bytes = (uint64_t)v * DS4_GIB;
    return true;
}

bool ds4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes) {
    if (experts) *experts = 0;
    if (bytes) *bytes = 0;
    if (!s || !s[0] || !experts || !bytes) return false;

    const size_t len = strlen(s);
    if (len > 2 &&
        (s[len - 2] == 'g' || s[len - 2] == 'G') &&
        (s[len - 1] == 'b' || s[len - 1] == 'B')) {
        return ds4_parse_gib_arg(s, bytes);
    }

    for (size_t i = 0; i < len; i++) {
        if (!isdigit((unsigned char)s[i])) return false;
    }

    errno = 0;
    unsigned long v = strtoul(s, NULL, 10);
    if (errno != 0 || v == 0 || v > UINT32_MAX) return false;

    *experts = (uint32_t)v;
    return true;
}

uint32_t ds4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes) {
    if (bytes == 0 || per_expert_bytes == 0) return 0;
    const uint64_t experts = bytes / per_expert_bytes;
    if (experts == 0 || experts > UINT32_MAX) return 0;
    return (uint32_t)experts;
}

static uint64_t ds4_ssd_auto_cache_percent(uint32_t default_percent) {
    const char *env = getenv("DS4_SSD_AUTO_CACHE_PCT");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && errno == 0 &&
            v >= 50 && v <= 95) {
            return (uint64_t)v;
        }
        fprintf(stderr,
                "ds4: invalid DS4_SSD_AUTO_CACHE_PCT=%s (want 50..95); "
                "using default\n",
                env);
    }
    /*
     * Decode on the ROCm streaming path is SSD-bandwidth bound: every routed
     * expert miss is a random NVMe read, so a larger resident expert cache is
     * the biggest decode-throughput lever.  BUT the expert cache lives in the
     * same physical RAM as the OS on a unified-memory APU, and transient
     * spikes (pinned read/upload staging, the prefill headroom, cache growth)
     * ride on top of the steady-state plan.  Pushing the split too high runs
     * the machine out of RAM and trips the Linux OOM killer.  80% was measured
     * safe here; opt into more only deliberately via DS4_SSD_AUTO_CACHE_PCT.
     */
    return default_percent;
}

bool ds4_ssd_auto_cache_plan(uint64_t            recommended_bytes,
                             uint32_t            default_percent,
                             uint64_t            model_limit_bytes,
                             uint64_t            non_routed_bytes,
                             uint64_t            per_expert_bytes,
                             uint64_t            max_model_experts,
                             ds4_ssd_cache_plan *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (recommended_bytes == 0 || per_expert_bytes == 0 ||
        default_percent < 50 || default_percent > 95) return false;

    const uint64_t pct = ds4_ssd_auto_cache_percent(default_percent);
    out->model_target_bytes =
        recommended_bytes > UINT64_MAX / pct ?
            UINT64_MAX : (recommended_bytes * pct) / 100ull;
    if (model_limit_bytes != 0 && out->model_target_bytes > model_limit_bytes)
        out->model_target_bytes = model_limit_bytes;
    if (out->model_target_bytes > non_routed_bytes) {
        out->cache_bytes = out->model_target_bytes - non_routed_bytes;
    }

    uint64_t cache_experts = out->cache_bytes / per_expert_bytes;
    if (cache_experts == 0) cache_experts = 1;
    if (max_model_experts != 0 && cache_experts > max_model_experts) {
        cache_experts = max_model_experts;
    }
    if (cache_experts > UINT32_MAX) cache_experts = UINT32_MAX;

    out->cache_experts = (uint32_t)cache_experts;
    out->effective_cache_bytes = cache_experts * per_expert_bytes;
    return out->cache_experts != 0;
}

uint32_t ds4_ssd_live_cache_slots(uint64_t free_bytes, uint64_t reserve_bytes,
                                  uint64_t pair_bytes, uint32_t ceiling, uint32_t routes) {
    if (!routes || !pair_bytes || ceiling < routes) return 0;
    uint64_t slots;
    if (reserve_bytes) {
        slots = free_bytes > reserve_bytes ? (free_bytes - reserve_bytes) / pair_bytes : 0;
    } else {
        ds4_ssd_cache_plan plan;
        if (!ds4_ssd_auto_cache_plan(free_bytes, 80, 0, 0, pair_bytes, ceiling, &plan) ||
            plan.effective_cache_bytes > plan.cache_bytes)
            return 0;
        slots = plan.cache_experts;
    }
    if (slots > ceiling) slots = ceiling;
    return slots < routes ? 0 : (uint32_t)slots;
}

bool ds4_ssd_memory_lock_acquire(ds4_ssd_memory_lock *lock,
                                 uint64_t             bytes) {
    if (!lock) return false;
    lock->ptr = NULL;
    lock->bytes = 0;
    if (bytes == 0) return true;
    if (bytes > (uint64_t)SIZE_MAX) {
        fprintf(stderr,
                "ds4: --simulate-used-memory is too large for this process\n");
        return false;
    }

    void *ptr = mmap(NULL,
                     (size_t)bytes,
                     PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS,
                     -1,
                     0);
    if (ptr == MAP_FAILED) {
        fprintf(stderr,
                "ds4: --simulate-used-memory mmap %.2f GiB failed: %s\n",
                (double)bytes / (double)DS4_GIB,
                strerror(errno));
        return false;
    }

    const long page_long = sysconf(_SC_PAGESIZE);
    const uint64_t page = page_long > 0 ? (uint64_t)page_long : 4096ull;
    const uint64_t chunk_bytes = 256ull * 1024ull * 1024ull;
    volatile unsigned char *p = (volatile unsigned char *)ptr;

    /*
     * Touch and lock in bounded chunks.  A single very large mlock() is harder
     * to diagnose when it fails and can create long uninterruptible VM work on
     * macOS; chunking mirrors the standalone diagnostic utility.
     */
    uint64_t locked = 0;
    for (uint64_t off = 0; off < bytes; off += chunk_bytes) {
        uint64_t len = bytes - off;
        if (len > chunk_bytes) len = chunk_bytes;

        for (uint64_t pos = off; pos < off + len; pos += page) {
            p[pos] = (unsigned char)(pos / page);
        }
        if (len != 0) p[off + len - 1u] = 1;

        if (mlock((void *)(p + off), (size_t)len) != 0) {
            fprintf(stderr,
                    "ds4: --simulate-used-memory mlock failed after %.2f/%.2f GiB: %s\n",
                    (double)locked / (double)DS4_GIB,
                    (double)bytes / (double)DS4_GIB,
                    strerror(errno));
            if (locked != 0) munlock(ptr, (size_t)locked);
            munmap(ptr, (size_t)bytes);
            return false;
        }
        locked += len;
    }

    lock->ptr = ptr;
    lock->bytes = bytes;
    fprintf(stderr,
            "ds4: simulated used memory: locked %.2f GiB before model load\n",
            (double)bytes / (double)DS4_GIB);
    return true;
}

void ds4_ssd_memory_lock_release(ds4_ssd_memory_lock *lock) {
    if (!lock || !lock->ptr || lock->bytes == 0) return;
    munlock(lock->ptr, (size_t)lock->bytes);
    munmap(lock->ptr, (size_t)lock->bytes);
    lock->ptr = NULL;
    lock->bytes = 0;
}
