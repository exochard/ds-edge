#define _POSIX_C_SOURCE 200809L

#include "ds4_expert_pack.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/fs.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && \
        (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#define DS4_PACK_HAVE_SSE42_CRC 1
#endif

#define PACK_MAX_LAYERS 128u
#define PACK_MAX_EXPERTS 1024u
#define PACK_GGUF_DEFAULT_ALIGNMENT 32u
#define PACK_HASH_BUFFER (8u * 1024u * 1024u)
#define SOURCE_CACHE_MAGIC "DS4_EXPERT_PACK_SOURCE_CACHE_V1"
#define SOURCE_CACHE_MAX_BYTES 512u

enum {
    GGUF_UINT8 = 0,
    GGUF_INT8 = 1,
    GGUF_UINT16 = 2,
    GGUF_INT16 = 3,
    GGUF_UINT32 = 4,
    GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL = 7,
    GGUF_STRING = 8,
    GGUF_ARRAY = 9,
    GGUF_UINT64 = 10,
    GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

enum {
    GGML_F32 = 0,
    GGML_F16 = 1,
    GGML_Q4_0 = 2,
    GGML_Q4_1 = 3,
    GGML_Q5_0 = 6,
    GGML_Q5_1 = 7,
    GGML_Q8_0 = 8,
    GGML_Q8_1 = 9,
    GGML_Q2_K = 10,
    GGML_Q3_K = 11,
    GGML_Q4_K = 12,
    GGML_Q5_K = 13,
    GGML_Q6_K = 14,
    GGML_Q8_K = 15,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S = 19,
    GGML_IQ4_NL = 20,
    GGML_IQ3_S = 21,
    GGML_IQ2_S = 22,
    GGML_IQ4_XS = 23,
    GGML_I8 = 24,
    GGML_I16 = 25,
    GGML_I32 = 26,
    GGML_I64 = 27,
    GGML_F64 = 28,
    GGML_IQ1_M = 29,
    GGML_BF16 = 30,
    GGML_TQ1_0 = 34,
    GGML_TQ2_0 = 35,
    GGML_MXFP4 = 39,
};

typedef struct {
    int fd;
    uint64_t size;
    uint64_t pos;
} file_cursor;

typedef struct {
    uint64_t relative_offset;
    uint64_t absolute_offset;
    uint64_t bytes;
    uint64_t expert_bytes;
    uint64_t ne[4];
    uint32_t n_dims;
    uint32_t type;
    int present;
} expert_span;

typedef struct {
    int fd;
    uint64_t file_size;
    struct stat file_stat;
    uint32_t gguf_version;
    uint32_t alignment;
    uint64_t data_offset;
    uint32_t layer_count;
    uint32_t routed_layer_count;
    uint32_t expert_count;
    expert_span spans[PACK_MAX_LAYERS][3];
} source_catalog;

typedef struct {
    uint32_t version;
    uint32_t alignment;
    uint64_t source_size;
    char source_sha256[65];
    uint32_t source_gguf_version;
    uint32_t source_alignment;
    uint64_t source_data_offset;
    uint64_t record_count;
    uint32_t record_alignment;
    uint32_t entry_bytes;
    uint64_t index_file_offset;
    uint64_t records_file_offset;
    uint64_t index_tensor_offset;
    uint64_t index_tensor_bytes;
    uint64_t records_tensor_offset;
    uint64_t records_tensor_bytes;
    uint64_t data_offset;
    uint64_t file_size;
    unsigned seen;
} pack_manifest;

enum {
    SEEN_ARCH = 1u << 0,
    SEEN_ALIGN = 1u << 1,
    SEEN_VERSION = 1u << 2,
    SEEN_SOURCE_SIZE = 1u << 3,
    SEEN_SOURCE_SHA = 1u << 4,
    SEEN_SOURCE_VERSION = 1u << 5,
    SEEN_SOURCE_ALIGN = 1u << 6,
    SEEN_SOURCE_DATA = 1u << 7,
    SEEN_RECORD_COUNT = 1u << 8,
    SEEN_RECORD_ALIGN = 1u << 9,
    SEEN_ENTRY_BYTES = 1u << 10,
    SEEN_INDEX_OFFSET = 1u << 11,
    SEEN_RECORDS_OFFSET = 1u << 12,
    SEEN_ORDER = 1u << 13,
};

#define REQUIRED_SEEN ((1u << 14) - 1u)

static void set_error(char *error, size_t error_size, const char *fmt, ...) {
    if (!error || error_size == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

static int checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int align_up_u64(uint64_t value, uint64_t alignment, uint64_t *out) {
    if (alignment == 0 || (alignment & (alignment - 1u)) != 0) return 0;
    uint64_t mask = alignment - 1u;
    if (value > UINT64_MAX - mask) return 0;
    *out = (value + mask) & ~mask;
    return 1;
}

static uint32_t load_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t load_u64(const uint8_t *p) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; i++) value |= (uint64_t)p[i] << (8u * i);
    return value;
}

static void store_u32(uint8_t *p, uint32_t value) {
    for (unsigned i = 0; i < 4; i++) p[i] = (uint8_t)(value >> (8u * i));
}

static void store_u64(uint8_t *p, uint64_t value) {
    for (unsigned i = 0; i < 8; i++) p[i] = (uint8_t)(value >> (8u * i));
}

static int pread_full(int fd, void *buffer, uint64_t bytes, uint64_t offset) {
    uint64_t done = 0;
    while (done < bytes) {
        size_t request = bytes - done > (uint64_t)SSIZE_MAX ?
                (size_t)SSIZE_MAX : (size_t)(bytes - done);
        ssize_t n = pread(fd, (char *)buffer + done, request,
                          (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        done += (uint64_t)n;
    }
    return 1;
}

static int write_full(int fd, const void *buffer, uint64_t bytes) {
    uint64_t done = 0;
    while (done < bytes) {
        size_t request = bytes - done > (uint64_t)SSIZE_MAX ?
                (size_t)SSIZE_MAX : (size_t)(bytes - done);
        ssize_t n = write(fd, (const char *)buffer + done, request);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        done += (uint64_t)n;
    }
    return 1;
}

static int cursor_read(file_cursor *cursor, void *out, uint64_t bytes) {
    uint64_t end;
    if (!checked_add_u64(cursor->pos, bytes, &end) || end > cursor->size) {
        return 0;
    }
    if (!pread_full(cursor->fd, out, bytes, cursor->pos)) return 0;
    cursor->pos = end;
    return 1;
}

static int cursor_skip(file_cursor *cursor, uint64_t bytes) {
    uint64_t end;
    if (!checked_add_u64(cursor->pos, bytes, &end) || end > cursor->size) {
        return 0;
    }
    cursor->pos = end;
    return 1;
}

static int cursor_u32(file_cursor *cursor, uint32_t *out) {
    uint8_t bytes[4];
    if (!cursor_read(cursor, bytes, sizeof(bytes))) return 0;
    *out = load_u32(bytes);
    return 1;
}

static int cursor_u64(file_cursor *cursor, uint64_t *out) {
    uint8_t bytes[8];
    if (!cursor_read(cursor, bytes, sizeof(bytes))) return 0;
    *out = load_u64(bytes);
    return 1;
}

static int cursor_string(file_cursor *cursor, char **out) {
    uint64_t bytes;
    if (!cursor_u64(cursor, &bytes) || bytes > SIZE_MAX - 1u ||
        bytes > cursor->size - cursor->pos) {
        return 0;
    }
    char *text = (char *)malloc((size_t)bytes + 1u);
    if (!text) return 0;
    if (!cursor_read(cursor, text, bytes)) {
        free(text);
        return 0;
    }
    text[bytes] = '\0';
    *out = text;
    return 1;
}

static size_t scalar_size(uint32_t type) {
    switch (type) {
    case GGUF_UINT8:
    case GGUF_INT8:
    case GGUF_BOOL: return 1;
    case GGUF_UINT16:
    case GGUF_INT16: return 2;
    case GGUF_UINT32:
    case GGUF_INT32:
    case GGUF_FLOAT32: return 4;
    case GGUF_UINT64:
    case GGUF_INT64:
    case GGUF_FLOAT64: return 8;
    default: return 0;
    }
}

static int cursor_skip_value(file_cursor *cursor, uint32_t type) {
    if (type == GGUF_STRING) {
        uint64_t bytes;
        return cursor_u64(cursor, &bytes) && cursor_skip(cursor, bytes);
    }
    if (type == GGUF_ARRAY) {
        uint32_t element_type;
        uint64_t count;
        if (!cursor_u32(cursor, &element_type) ||
            !cursor_u64(cursor, &count)) return 0;
        if (element_type == GGUF_STRING) {
            for (uint64_t i = 0; i < count; i++) {
                uint64_t bytes;
                if (!cursor_u64(cursor, &bytes) ||
                    !cursor_skip(cursor, bytes)) return 0;
            }
            return 1;
        }
        size_t bytes = scalar_size(element_type);
        uint64_t total;
        return bytes != 0 && checked_mul_u64(count, bytes, &total) &&
               cursor_skip(cursor, total);
    }
    size_t bytes = scalar_size(type);
    return bytes != 0 && cursor_skip(cursor, bytes);
}

static int parse_expert_name(const char *name, uint32_t *layer,
                             uint32_t *kind) {
    static const char *suffixes[3] = {
        ".ffn_gate_exps.weight",
        ".ffn_up_exps.weight",
        ".ffn_down_exps.weight",
    };
    if (strncmp(name, "blk.", 4) != 0) return 0;
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(name + 4, &end, 10);
    if (errno || end == name + 4 || value >= PACK_MAX_LAYERS) return 0;
    for (uint32_t i = 0; i < 3; i++) {
        if (strcmp(end, suffixes[i]) == 0) {
            *layer = (uint32_t)value;
            *kind = i;
            return 1;
        }
    }
    return 0;
}

static int type_layout(uint32_t type, uint64_t *block_values,
                       uint64_t *block_bytes) {
    switch (type) {
    case GGML_F32: *block_values = 1; *block_bytes = 4; return 1;
    case GGML_F16:
    case GGML_BF16:
    case GGML_I16: *block_values = 1; *block_bytes = 2; return 1;
    case GGML_I8: *block_values = 1; *block_bytes = 1; return 1;
    case GGML_I32: *block_values = 1; *block_bytes = 4; return 1;
    case GGML_I64:
    case GGML_F64: *block_values = 1; *block_bytes = 8; return 1;
    case GGML_Q4_0: *block_values = 32; *block_bytes = 18; return 1;
    case GGML_Q4_1: *block_values = 32; *block_bytes = 20; return 1;
    case GGML_Q5_0: *block_values = 32; *block_bytes = 22; return 1;
    case GGML_Q5_1: *block_values = 32; *block_bytes = 24; return 1;
    case GGML_Q8_0: *block_values = 32; *block_bytes = 34; return 1;
    case GGML_Q8_1: *block_values = 32; *block_bytes = 36; return 1;
    case GGML_Q2_K: *block_values = 256; *block_bytes = 84; return 1;
    case GGML_Q3_K: *block_values = 256; *block_bytes = 110; return 1;
    case GGML_Q4_K: *block_values = 256; *block_bytes = 144; return 1;
    case GGML_Q5_K: *block_values = 256; *block_bytes = 176; return 1;
    case GGML_Q6_K: *block_values = 256; *block_bytes = 210; return 1;
    case GGML_Q8_K: *block_values = 256; *block_bytes = 292; return 1;
    case GGML_IQ2_XXS: *block_values = 256; *block_bytes = 66; return 1;
    case GGML_MXFP4: *block_values = 32; *block_bytes = 17; return 1;
    default: return 0;
    }
}

static int tensor_bytes(uint32_t type, const uint64_t ne[4], uint32_t n_dims,
                        uint64_t *out) {
    uint64_t block_values, block_bytes;
    if (n_dims < 1 || n_dims > 4 ||
        !type_layout(type, &block_values, &block_bytes) ||
        ne[0] == 0 || ne[0] % block_values != 0) return 0;
    uint64_t bytes;
    if (!checked_mul_u64(ne[0] / block_values, block_bytes, &bytes)) return 0;
    for (uint32_t i = 1; i < n_dims; i++) {
        if (ne[i] == 0 || !checked_mul_u64(bytes, ne[i], &bytes)) return 0;
    }
    *out = bytes;
    return 1;
}

static int catalog_open(source_catalog *catalog, const char *path,
                        char *error, size_t error_size) {
    memset(catalog, 0, sizeof(*catalog));
    catalog->fd = -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_error(error, error_size, "open model %s: %s", path,
                  strerror(errno));
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        set_error(error, error_size, "stat model %s failed", path);
        close(fd);
        return 0;
    }
    file_cursor cursor = {fd, (uint64_t)st.st_size, 0};
    uint8_t magic[4];
    uint64_t tensor_count, kv_count;
    uint32_t version;
    if (!cursor_read(&cursor, magic, sizeof(magic)) ||
        memcmp(magic, "GGUF", 4) != 0 ||
        !cursor_u32(&cursor, &version) || version != 3 ||
        !cursor_u64(&cursor, &tensor_count) || tensor_count == 0 ||
        tensor_count > 1000000u ||
        !cursor_u64(&cursor, &kv_count) || kv_count > 1000000u) {
        set_error(error, error_size, "invalid GGUF header in %s", path);
        close(fd);
        return 0;
    }
    uint32_t alignment = PACK_GGUF_DEFAULT_ALIGNMENT;
    uint32_t metadata_experts = 0;
    for (uint64_t i = 0; i < kv_count; i++) {
        char *key = NULL;
        uint32_t type;
        if (!cursor_string(&cursor, &key) || !cursor_u32(&cursor, &type)) {
            free(key);
            set_error(error, error_size, "truncated GGUF metadata");
            close(fd);
            return 0;
        }
        int ok = 1;
        if (strcmp(key, "general.alignment") == 0 && type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &alignment);
        } else if (strcmp(key, "deepseek4.expert_count") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &metadata_experts);
        } else if (strcmp(key, "deepseek4.expert_count") == 0 &&
                   type == GGUF_UINT64) {
            uint64_t value;
            ok = cursor_u64(&cursor, &value) && value <= UINT32_MAX;
            metadata_experts = ok ? (uint32_t)value : 0;
        } else {
            ok = cursor_skip_value(&cursor, type);
        }
        free(key);
        if (!ok) {
            set_error(error, error_size, "invalid GGUF metadata value");
            close(fd);
            return 0;
        }
    }
    if (alignment == 0 || (alignment & (alignment - 1u)) != 0) {
        set_error(error, error_size, "invalid source GGUF alignment %u",
                  alignment);
        close(fd);
        return 0;
    }
    uint32_t max_layer = 0;
    int found_experts = 0;
    for (uint64_t i = 0; i < tensor_count; i++) {
        char *name = NULL;
        uint32_t n_dims, type;
        uint64_t ne[4] = {1, 1, 1, 1};
        uint64_t offset;
        if (!cursor_string(&cursor, &name) ||
            !cursor_u32(&cursor, &n_dims) || n_dims < 1 || n_dims > 4) {
            free(name);
            set_error(error, error_size, "invalid GGUF tensor directory");
            close(fd);
            return 0;
        }
        int ok = 1;
        for (uint32_t d = 0; d < n_dims; d++) {
            if (!cursor_u64(&cursor, &ne[d])) ok = 0;
        }
        if (!ok || !cursor_u32(&cursor, &type) ||
            !cursor_u64(&cursor, &offset)) {
            free(name);
            set_error(error, error_size, "truncated GGUF tensor directory");
            close(fd);
            return 0;
        }
        uint32_t layer, kind;
        if (parse_expert_name(name, &layer, &kind)) {
            expert_span *span = &catalog->spans[layer][kind];
            uint64_t bytes;
            if (span->present || n_dims != 3 || ne[2] == 0 ||
                ne[2] > PACK_MAX_EXPERTS ||
                !tensor_bytes(type, ne, n_dims, &bytes) ||
                bytes % ne[2] != 0) {
                free(name);
                set_error(error, error_size,
                          "invalid routed tensor layout at layer %u", layer);
                close(fd);
                return 0;
            }
            span->relative_offset = offset;
            span->bytes = bytes;
            span->expert_bytes = bytes / ne[2];
            memcpy(span->ne, ne, sizeof(ne));
            span->n_dims = n_dims;
            span->type = type;
            span->present = 1;
            if (!found_experts) {
                catalog->expert_count = (uint32_t)ne[2];
                found_experts = 1;
            } else if (catalog->expert_count != ne[2]) {
                free(name);
                set_error(error, error_size,
                          "routed expert count changes at layer %u", layer);
                close(fd);
                return 0;
            }
            if (layer > max_layer) max_layer = layer;
        }
        free(name);
    }
    uint64_t data_offset;
    if (!align_up_u64(cursor.pos, alignment, &data_offset) ||
        data_offset > cursor.size || !found_experts) {
        set_error(error, error_size, "invalid GGUF tensor data offset");
        close(fd);
        return 0;
    }
    catalog->layer_count = max_layer + 1u;
    if (metadata_experts != 0 && metadata_experts != catalog->expert_count) {
        set_error(error, error_size,
                  "expert-count metadata disagrees with routed tensors");
        close(fd);
        return 0;
    }
    for (uint32_t layer = 0; layer < catalog->layer_count; layer++) {
        unsigned present = 0;
        for (uint32_t kind = 0; kind < 3; kind++) {
            present += catalog->spans[layer][kind].present != 0;
        }
        if (present == 0) continue;
        if (present != 3) {
            set_error(error, error_size,
                      "incomplete routed tensor set at layer %u", layer);
            close(fd);
            return 0;
        }
        for (uint32_t kind = 0; kind < 3; kind++) {
            expert_span *span = &catalog->spans[layer][kind];
            uint64_t end;
            if (!span->present ||
                !checked_add_u64(data_offset, span->relative_offset,
                                 &span->absolute_offset) ||
                !checked_add_u64(span->absolute_offset, span->bytes, &end) ||
                end > cursor.size) {
                set_error(error, error_size,
                          "missing or out-of-range routed tensor layer %u kind %u",
                          layer, kind);
                close(fd);
                return 0;
            }
        }
        if (catalog->spans[layer][0].expert_bytes !=
            catalog->spans[layer][1].expert_bytes) {
            set_error(error, error_size,
                      "gate/up expert sizes differ at layer %u", layer);
            close(fd);
            return 0;
        }
        catalog->routed_layer_count++;
    }
    if (catalog->routed_layer_count == 0) {
        set_error(error, error_size, "source GGUF has no routed layers");
        close(fd);
        return 0;
    }
    catalog->fd = fd;
    catalog->file_size = cursor.size;
    catalog->file_stat = st;
    catalog->gguf_version = version;
    catalog->alignment = alignment;
    catalog->data_offset = data_offset;
    return 1;
}

static void catalog_close(source_catalog *catalog) {
    if (catalog->fd >= 0) close(catalog->fd);
    memset(catalog, 0, sizeof(*catalog));
    catalog->fd = -1;
}

/* Small SHA-256 implementation kept local so runtime sidecar identity does
 * not depend on OpenSSL or a shell utility. */
typedef struct {
    uint32_t state[8];
    uint64_t total;
    uint8_t block[64];
    size_t used;
} sha256_ctx;

static uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx *ctx, const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    };
    uint32_t w[64];
    for (unsigned i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4*i] << 24) |
               ((uint32_t)block[4*i+1] << 16) |
               ((uint32_t)block[4*i+2] << 8) | block[4*i+3];
    }
    for (unsigned i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^
                      (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^
                      (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=ctx->state[0], b=ctx->state[1], c=ctx->state[2], d=ctx->state[3];
    uint32_t e=ctx->state[4], f=ctx->state[5], g=ctx->state[6], h=ctx->state[7];
    for (unsigned i = 0; i < 64; i++) {
        uint32_t s1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=d;
    ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}

static void sha256_init(sha256_ctx *ctx) {
    static const uint32_t initial[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
    };
    memcpy(ctx->state, initial, sizeof(initial));
    ctx->total = 0;
    ctx->used = 0;
}

static void sha256_update(sha256_ctx *ctx, const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->total += bytes;
    while (bytes) {
        size_t take = sizeof(ctx->block) - ctx->used;
        if (take > bytes) take = bytes;
        memcpy(ctx->block + ctx->used, p, take);
        ctx->used += take;
        p += take;
        bytes -= take;
        if (ctx->used == sizeof(ctx->block)) {
            sha256_transform(ctx, ctx->block);
            ctx->used = 0;
        }
    }
}

static void sha256_final(sha256_ctx *ctx, uint8_t digest[32]) {
    uint64_t bits = ctx->total * 8u;
    ctx->block[ctx->used++] = 0x80;
    if (ctx->used > 56) {
        memset(ctx->block + ctx->used, 0, 64 - ctx->used);
        sha256_transform(ctx, ctx->block);
        ctx->used = 0;
    }
    memset(ctx->block + ctx->used, 0, 56 - ctx->used);
    for (unsigned i = 0; i < 8; i++) {
        ctx->block[63-i] = (uint8_t)(bits >> (8u*i));
    }
    sha256_transform(ctx, ctx->block);
    for (unsigned i = 0; i < 8; i++) {
        digest[4*i] = (uint8_t)(ctx->state[i] >> 24);
        digest[4*i+1] = (uint8_t)(ctx->state[i] >> 16);
        digest[4*i+2] = (uint8_t)(ctx->state[i] >> 8);
        digest[4*i+3] = (uint8_t)ctx->state[i];
    }
}

static void digest_hex(const uint8_t digest[32], char hex[65]) {
    static const char digits[] = "0123456789abcdef";
    for (unsigned i = 0; i < 32; i++) {
        hex[2*i] = digits[digest[i] >> 4];
        hex[2*i+1] = digits[digest[i] & 15];
    }
    hex[64] = '\0';
}

static int file_sha256(int fd, uint64_t size, char hex[65],
                       char *error, size_t error_size) {
    uint8_t *buffer = (uint8_t *)malloc(PACK_HASH_BUFFER);
    if (!buffer) {
        set_error(error, error_size, "allocate SHA-256 buffer failed");
        return 0;
    }
    sha256_ctx ctx;
    sha256_init(&ctx);
    uint64_t offset = 0;
    while (offset < size) {
        size_t bytes = size - offset > PACK_HASH_BUFFER ?
                PACK_HASH_BUFFER : (size_t)(size - offset);
        if (!pread_full(fd, buffer, bytes, offset)) {
            set_error(error, error_size, "SHA-256 read failed: %s",
                      strerror(errno));
            free(buffer);
            return 0;
        }
        sha256_update(&ctx, buffer, bytes);
        offset += bytes;
    }
    uint8_t digest[32];
    sha256_final(&ctx, digest);
    digest_hex(digest, hex);
#if defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(fd, 0, (off_t)size, POSIX_FADV_DONTNEED);
#endif
    free(buffer);
    return 1;
}

typedef struct {
    uintmax_t device;
    uintmax_t inode;
    uintmax_t size;
    intmax_t mtime;
    intmax_t mtime_nsec;
    intmax_t ctime;
    intmax_t ctime_nsec;
} source_cache_identity;

static intmax_t stat_mtime_nsec(const struct stat *st) {
#if defined(__APPLE__)
    return (intmax_t)st->st_mtimespec.tv_nsec;
#elif defined(__linux__)
    return (intmax_t)st->st_mtim.tv_nsec;
#else
    (void)st;
    return 0;
#endif
}

static intmax_t stat_ctime_nsec(const struct stat *st) {
#if defined(__APPLE__)
    return (intmax_t)st->st_ctimespec.tv_nsec;
#elif defined(__linux__)
    return (intmax_t)st->st_ctim.tv_nsec;
#else
    (void)st;
    return 0;
#endif
}

static void source_cache_identity_from_stat(
        const struct stat *st, source_cache_identity *identity) {
    identity->device = (uintmax_t)st->st_dev;
    identity->inode = (uintmax_t)st->st_ino;
    identity->size = (uintmax_t)st->st_size;
    identity->mtime = (intmax_t)st->st_mtime;
    identity->mtime_nsec = stat_mtime_nsec(st);
    identity->ctime = (intmax_t)st->st_ctime;
    identity->ctime_nsec = stat_ctime_nsec(st);
}

static int source_cache_identity_equal(
        const source_cache_identity *left,
        const source_cache_identity *right) {
    return left->device == right->device &&
           left->inode == right->inode &&
           left->size == right->size &&
           left->mtime == right->mtime &&
           left->mtime_nsec == right->mtime_nsec &&
           left->ctime == right->ctime &&
           left->ctime_nsec == right->ctime_nsec;
}

static int source_stat_equal(const struct stat *left,
                             const struct stat *right) {
    source_cache_identity left_identity, right_identity;
    source_cache_identity_from_stat(left, &left_identity);
    source_cache_identity_from_stat(right, &right_identity);
    return source_cache_identity_equal(&left_identity, &right_identity);
}

static void string_sha256(const char *text, char hex[65]) {
    sha256_ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, text, strlen(text));
    uint8_t digest[32];
    sha256_final(&ctx, digest);
    digest_hex(digest, hex);
}

static int source_cache_paths(const char *model_path,
                              char *directory, size_t directory_size,
                              char *filename, size_t filename_size) {
    if (!model_path || !model_path[0]) return 0;
    const char *cache_home = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    char base[PATH_MAX + 1u];
    int written;
    if (cache_home && cache_home[0] == '/') {
        written = snprintf(base, sizeof(base), "%s", cache_home);
    } else if (home && home[0] == '/') {
        written = snprintf(base, sizeof(base), "%s/.cache", home);
    } else {
        return 0;
    }
    if (written < 0 || (size_t)written >= sizeof(base)) return 0;
    written = snprintf(directory, directory_size, "%s/ds4", base);
    if (written < 0 || (size_t)written >= directory_size) return 0;
    char key[65];
    string_sha256(model_path, key);
    written = snprintf(filename, filename_size,
                       "source-v1-%s.cache", key);
    return written >= 0 && (size_t)written < filename_size;
}

static int source_cache_make_parent(const char *directory) {
    char parent[PATH_MAX + 1u];
    const size_t length = strlen(directory);
    if (length >= sizeof(parent)) return 0;
    memcpy(parent, directory, length + 1u);
    char *slash = strrchr(parent, '/');
    if (!slash) return 0;
    if (slash == parent) slash[1] = '\0';
    else *slash = '\0';
    if (mkdir(parent, 0700) != 0 && errno != EEXIST) return 0;
    return 1;
}

static int source_cache_dir_open(const char *directory, int create) {
    if (create && mkdir(directory, 0700) != 0) {
        if (errno != ENOENT || !source_cache_make_parent(directory) ||
            (mkdir(directory, 0700) != 0 && errno != EEXIST)) {
            if (errno != EEXIST) return -1;
        }
    }
    struct stat st;
    if (lstat(directory, &st) != 0 || !S_ISDIR(st.st_mode) ||
        st.st_uid != getuid() || (st.st_mode & 077u) != 0) {
        return -1;
    }
    int flags = O_RDONLY | O_CLOEXEC | O_DIRECTORY;
#if defined(O_NOFOLLOW)
    flags |= O_NOFOLLOW;
#endif
    int fd = open(directory, flags);
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode) ||
        st.st_uid != getuid() || (st.st_mode & 077u) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }
    return fd;
}

static int source_cache_file_open(int directory_fd, const char *filename) {
    int flags = O_RDONLY | O_CLOEXEC;
#if defined(O_NOFOLLOW)
    flags |= O_NOFOLLOW;
#endif
    int fd = openat(directory_fd, filename, flags);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_uid != getuid() || (st.st_mode & 077u) != 0 ||
        st.st_size <= 0 || (uintmax_t)st.st_size > SOURCE_CACHE_MAX_BYTES) {
        close(fd);
        return -1;
    }
    return fd;
}

static int source_cache_lookup(const char *model_path,
                               const struct stat *source_stat,
                               const char *expected_sha256,
                               char source_sha256[65]) {
    char directory[PATH_MAX + 1u], filename[128];
    if (!source_cache_paths(model_path, directory, sizeof(directory),
                            filename, sizeof(filename))) {
        return 0;
    }
    int directory_fd = source_cache_dir_open(directory, 0);
    if (directory_fd < 0) return 0;
    int fd = source_cache_file_open(directory_fd, filename);
    if (fd < 0) {
        close(directory_fd);
        return 0;
    }
    struct stat cache_stat;
    int hit = 0;
    if (fstat(fd, &cache_stat) == 0) {
        char record[SOURCE_CACHE_MAX_BYTES + 1u];
        if (pread_full(fd, record, (uint64_t)cache_stat.st_size, 0)) {
            record[cache_stat.st_size] = '\0';
            uintmax_t device, inode, size;
            intmax_t mtime, mtime_nsec, ctime, ctime_nsec;
            char cached_sha256[65] = {0};
            const int fields = sscanf(
                    record, SOURCE_CACHE_MAGIC "\n%" SCNuMAX
                    " %" SCNuMAX " %" SCNuMAX " %" SCNdMAX
                    " %" SCNdMAX " %" SCNdMAX " %" SCNdMAX " %64s",
                    &device, &inode, &size, &mtime, &mtime_nsec,
                    &ctime, &ctime_nsec, cached_sha256);
            if (fields == 8) {
                char canonical[SOURCE_CACHE_MAX_BYTES];
                const int written = snprintf(
                        canonical, sizeof(canonical),
                        SOURCE_CACHE_MAGIC "\n%" PRIuMAX
                        " %" PRIuMAX " %" PRIuMAX " %" PRIdMAX
                        " %" PRIdMAX " %" PRIdMAX " %" PRIdMAX
                        " %s\n",
                        device, inode, size, mtime, mtime_nsec,
                        ctime, ctime_nsec, cached_sha256);
                source_cache_identity cached_identity = {
                    device, inode, size, mtime, mtime_nsec,
                    ctime, ctime_nsec
                };
                source_cache_identity current_identity;
                source_cache_identity_from_stat(source_stat,
                                                &current_identity);
                hit = written > 0 && (size_t)written == (size_t)cache_stat.st_size &&
                      memcmp(record, canonical, (size_t)written) == 0 &&
                      source_cache_identity_equal(&cached_identity,
                                                  &current_identity) &&
                      strcmp(cached_sha256, expected_sha256) == 0;
                if (hit) memcpy(source_sha256, cached_sha256, 65);
            }
        }
    }
    close(fd);
    close(directory_fd);
    return hit;
}

static void source_cache_store(const char *model_path,
                               const struct stat *source_stat,
                               const char *source_sha256) {
    char directory[PATH_MAX + 1u], filename[128];
    if (!source_cache_paths(model_path, directory, sizeof(directory),
                            filename, sizeof(filename))) {
        return;
    }
    int directory_fd = source_cache_dir_open(directory, 1);
    if (directory_fd < 0) return;
    source_cache_identity identity;
    source_cache_identity_from_stat(source_stat, &identity);
    char record[SOURCE_CACHE_MAX_BYTES];
    const int written = snprintf(
            record, sizeof(record), SOURCE_CACHE_MAGIC "\n%" PRIuMAX
            " %" PRIuMAX " %" PRIuMAX " %" PRIdMAX " %" PRIdMAX
            " %" PRIdMAX " %" PRIdMAX " %s\n",
            identity.device, identity.inode, identity.size,
            identity.mtime, identity.mtime_nsec, identity.ctime,
            identity.ctime_nsec, source_sha256);
    if (written <= 0 || (size_t)written >= sizeof(record)) {
        close(directory_fd);
        return;
    }
    char temporary[96];
    int temporary_fd = -1;
    for (unsigned attempt = 0; attempt < 4; attempt++) {
        const int name_written = snprintf(
                temporary, sizeof(temporary), ".source-v1-%ld-%u.tmp",
                (long)getpid(), attempt);
        if (name_written <= 0 || (size_t)name_written >= sizeof(temporary))
            break;
        temporary_fd = openat(directory_fd, temporary,
                               O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                               0600);
        if (temporary_fd >= 0) break;
        if (errno != EEXIST) break;
    }
    if (temporary_fd < 0) {
        close(directory_fd);
        return;
    }
    int ok = write_full(temporary_fd, record, (uint64_t)written) &&
             fsync(temporary_fd) == 0;
    if (close(temporary_fd) != 0) ok = 0;
    if (!ok || renameat(directory_fd, temporary,
                        directory_fd, filename) != 0) {
        (void)unlinkat(directory_fd, temporary, 0);
    } else {
        (void)fsync(directory_fd);
    }
    close(directory_fd);
}

static int source_sha256_runtime(const source_catalog *source,
                                 const char *model_path,
                                 const char *expected_sha256,
                                 char source_sha256[65],
                                 int *cache_hit,
                                 char *error, size_t error_size) {
    if (cache_hit) *cache_hit = 0;
    struct stat current_stat;
    if (fstat(source->fd, &current_stat) != 0 ||
        !source_stat_equal(&source->file_stat, &current_stat)) {
        set_error(error, error_size,
                  "source GGUF changed while preparing expert-pack validation");
        return 0;
    }
    if (source_cache_lookup(model_path, &current_stat, expected_sha256,
                             source_sha256)) {
        struct stat final_stat;
        if (fstat(source->fd, &final_stat) != 0 ||
            !source_stat_equal(&source->file_stat, &final_stat)) {
            set_error(error, error_size,
                      "source GGUF changed while preparing expert-pack validation");
            return 0;
        }
        if (cache_hit) *cache_hit = 1;
        return 1;
    }
    if (!file_sha256(source->fd, source->file_size, source_sha256,
                     error, error_size)) {
        return 0;
    }
    struct stat final_stat;
    if (fstat(source->fd, &final_stat) != 0 ||
        !source_stat_equal(&source->file_stat, &final_stat)) {
        set_error(error, error_size,
                  "source GGUF changed while hashing expert-pack identity");
        return 0;
    }
    return 1;
}

static void *source_span_map(const source_catalog *source,
                             uint64_t offset, uint64_t bytes,
                             size_t *mapped_bytes, size_t *delta,
                             char *error, size_t error_size) {
    if (!source || bytes == 0 || offset > source->file_size ||
        bytes > source->file_size - offset) {
        set_error(error, error_size, "source span is out of range");
        return MAP_FAILED;
    }
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        set_error(error, error_size, "cannot determine source page size");
        return MAP_FAILED;
    }
    const uint64_t page = (uint64_t)page_size;
    const uint64_t aligned_offset = offset - offset % page;
    const uint64_t span_delta = offset - aligned_offset;
    if (span_delta > UINT64_MAX - bytes ||
        span_delta + bytes > SIZE_MAX || aligned_offset > INT64_MAX) {
        set_error(error, error_size, "source span mapping is too large");
        return MAP_FAILED;
    }
    const size_t length = (size_t)(span_delta + bytes);
    void *mapping = mmap(NULL, length, PROT_READ, MAP_PRIVATE,
                         source->fd, (off_t)aligned_offset);
    if (mapping == MAP_FAILED) {
        set_error(error, error_size, "mmap source span failed: %s",
                  strerror(errno));
        return MAP_FAILED;
    }
    if (mapped_bytes) *mapped_bytes = length;
    if (delta) *delta = (size_t)span_delta;
    return mapping;
}

static uint32_t crc_table[256];
static pthread_once_t crc_once = PTHREAD_ONCE_INIT;

static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (unsigned bit = 0; bit < 8; bit++) {
            c = (c >> 1) ^ (0x82f63b78u & (uint32_t)-(int32_t)(c & 1u));
        }
        crc_table[i] = c;
    }
}

#if defined(DS4_PACK_HAVE_SSE42_CRC)
__attribute__((target("sse4.2")))
static uint32_t crc_update_sse42(uint32_t crc, const void *data,
                                 size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
#if defined(__x86_64__)
    while (bytes >= sizeof(uint64_t)) {
        uint64_t value;
        memcpy(&value, p, sizeof(value));
        crc = (uint32_t)_mm_crc32_u64(crc, value);
        p += sizeof(value);
        bytes -= sizeof(value);
    }
#endif
    while (bytes >= sizeof(uint32_t)) {
        uint32_t value;
        memcpy(&value, p, sizeof(value));
        crc = _mm_crc32_u32(crc, value);
        p += sizeof(value);
        bytes -= sizeof(value);
    }
    while (bytes--) crc = _mm_crc32_u8(crc, *p++);
    return crc;
}

static int crc_sse42_available(void) {
    return __builtin_cpu_supports("sse4.2") != 0;
}
#endif

static uint32_t crc_update(uint32_t crc, const void *data, size_t bytes) {
#if defined(DS4_PACK_HAVE_SSE42_CRC)
    if (crc_sse42_available()) return crc_update_sse42(crc, data, bytes);
#endif
    pthread_once(&crc_once, crc_init);
    const uint8_t *p = (const uint8_t *)data;
    while (bytes--) crc = crc_table[(crc ^ *p++) & 0xffu] ^ (crc >> 8);
    return crc;
}

static int source_span_crc_update(const source_catalog *source,
                                  uint64_t offset, uint64_t bytes,
                                  uint32_t *crc, char *error,
                                  size_t error_size) {
    size_t mapped_bytes = 0, delta = 0;
    void *mapping = source_span_map(source, offset, bytes, &mapped_bytes,
                                    &delta, error, error_size);
    if (mapping == MAP_FAILED) return 0;
    *crc = crc_update(*crc, (const uint8_t *)mapping + delta,
                      (size_t)bytes);
    if (munmap(mapping, mapped_bytes) != 0) {
        set_error(error, error_size, "unmap source span failed: %s",
                  strerror(errno));
        return 0;
    }
    return 1;
}

static int source_span_write(int fd, const source_catalog *source,
                             uint64_t offset, uint64_t bytes,
                             char *error, size_t error_size) {
    size_t mapped_bytes = 0, delta = 0;
    void *mapping = source_span_map(source, offset, bytes, &mapped_bytes,
                                    &delta, error, error_size);
    if (mapping == MAP_FAILED) return 0;
    int ok = write_full(fd, (const uint8_t *)mapping + delta, bytes);
    int saved_errno = errno;
    if (munmap(mapping, mapped_bytes) != 0 && ok) {
        set_error(error, error_size, "unmap source span failed: %s",
                  strerror(errno));
        ok = 0;
    } else if (!ok) {
        set_error(error, error_size, "write source span failed: %s",
                  strerror(saved_errno));
    }
    return ok;
}

uint32_t ds4_expert_pack_crc32c(const void *data, size_t bytes) {
    return ~crc_update(~0u, data, bytes);
}

static int expect_string_value(file_cursor *cursor, uint32_t type,
                               const char *expected) {
    char *value = NULL;
    int ok = type == GGUF_STRING && cursor_string(cursor, &value) &&
             strcmp(value, expected) == 0;
    free(value);
    return ok;
}

static int manifest_open(pack_manifest *manifest, int fd, uint64_t file_size,
                         char *error, size_t error_size) {
    memset(manifest, 0, sizeof(*manifest));
    manifest->file_size = file_size;
    file_cursor cursor = {fd, file_size, 0};
    uint8_t magic[4];
    uint32_t gguf_version;
    uint64_t tensor_count, kv_count;
    if (!cursor_read(&cursor, magic, 4) || memcmp(magic, "GGUF", 4) != 0 ||
        !cursor_u32(&cursor, &gguf_version) || gguf_version != 3 ||
        !cursor_u64(&cursor, &tensor_count) || tensor_count != 2 ||
        !cursor_u64(&cursor, &kv_count) || kv_count > 128) {
        set_error(error, error_size, "invalid expert-pack GGUF header");
        return 0;
    }
    for (uint64_t i = 0; i < kv_count; i++) {
        char *key = NULL;
        uint32_t type;
        if (!cursor_string(&cursor, &key) || !cursor_u32(&cursor, &type)) {
            free(key);
            set_error(error, error_size, "truncated expert-pack metadata");
            return 0;
        }
        int ok = 1;
        if (strcmp(key, "general.architecture") == 0) {
            ok = expect_string_value(&cursor, type, "ds4_expert_pack");
            manifest->seen |= SEEN_ARCH;
        } else if (strcmp(key, "general.alignment") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &manifest->alignment);
            manifest->seen |= SEEN_ALIGN;
        } else if (strcmp(key, "ds4.expert_pack.version") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &manifest->version);
            manifest->seen |= SEEN_VERSION;
        } else if (strcmp(key, "ds4.expert_pack.source.size") == 0 &&
                   type == GGUF_UINT64) {
            ok = cursor_u64(&cursor, &manifest->source_size);
            manifest->seen |= SEEN_SOURCE_SIZE;
        } else if (strcmp(key, "ds4.expert_pack.source.sha256") == 0 &&
                   type == GGUF_STRING) {
            char *value = NULL;
            ok = cursor_string(&cursor, &value) && strlen(value) == 64;
            if (ok) memcpy(manifest->source_sha256, value, 65);
            free(value);
            manifest->seen |= SEEN_SOURCE_SHA;
        } else if (strcmp(key, "ds4.expert_pack.source.gguf_version") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &manifest->source_gguf_version);
            manifest->seen |= SEEN_SOURCE_VERSION;
        } else if (strcmp(key, "ds4.expert_pack.source.alignment") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &manifest->source_alignment);
            manifest->seen |= SEEN_SOURCE_ALIGN;
        } else if (strcmp(key, "ds4.expert_pack.source.tensor_data_offset") == 0 &&
                   type == GGUF_UINT64) {
            ok = cursor_u64(&cursor, &manifest->source_data_offset);
            manifest->seen |= SEEN_SOURCE_DATA;
        } else if (strcmp(key, "ds4.expert_pack.record_count") == 0 &&
                   type == GGUF_UINT64) {
            ok = cursor_u64(&cursor, &manifest->record_count);
            manifest->seen |= SEEN_RECORD_COUNT;
        } else if (strcmp(key, "ds4.expert_pack.record_alignment") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &manifest->record_alignment);
            manifest->seen |= SEEN_RECORD_ALIGN;
        } else if (strcmp(key, "ds4.expert_pack.index.entry_bytes") == 0 &&
                   type == GGUF_UINT32) {
            ok = cursor_u32(&cursor, &manifest->entry_bytes);
            manifest->seen |= SEEN_ENTRY_BYTES;
        } else if (strcmp(key, "ds4.expert_pack.index.file_offset") == 0 &&
                   type == GGUF_UINT64) {
            ok = cursor_u64(&cursor, &manifest->index_file_offset);
            manifest->seen |= SEEN_INDEX_OFFSET;
        } else if (strcmp(key, "ds4.expert_pack.records.file_offset") == 0 &&
                   type == GGUF_UINT64) {
            ok = cursor_u64(&cursor, &manifest->records_file_offset);
            manifest->seen |= SEEN_RECORDS_OFFSET;
        } else if (strcmp(key, "ds4.expert_pack.order") == 0) {
            ok = expect_string_value(&cursor, type, "layer,expert");
            manifest->seen |= SEEN_ORDER;
        } else {
            ok = cursor_skip_value(&cursor, type);
        }
        free(key);
        if (!ok) {
            set_error(error, error_size, "invalid expert-pack metadata value");
            return 0;
        }
    }
    if ((manifest->seen & REQUIRED_SEEN) != REQUIRED_SEEN ||
        manifest->version != DS4_EXPERT_PACK_VERSION ||
        manifest->alignment != DS4_EXPERT_PACK_ALIGNMENT ||
        manifest->record_alignment != DS4_EXPERT_PACK_ALIGNMENT ||
        manifest->entry_bytes != DS4_EXPERT_PACK_ENTRY_BYTES ||
        manifest->record_count == 0 ||
        manifest->record_count > (uint64_t)PACK_MAX_LAYERS * PACK_MAX_EXPERTS) {
        set_error(error, error_size, "unsupported or incomplete expert-pack manifest");
        return 0;
    }
    for (uint64_t i = 0; i < tensor_count; i++) {
        char *name = NULL;
        uint32_t n_dims, type;
        uint64_t length, offset;
        if (!cursor_string(&cursor, &name) || !cursor_u32(&cursor, &n_dims) ||
            n_dims != 1 || !cursor_u64(&cursor, &length) ||
            !cursor_u32(&cursor, &type) || type != GGML_I8 ||
            !cursor_u64(&cursor, &offset)) {
            free(name);
            set_error(error, error_size, "invalid expert-pack tensor directory");
            return 0;
        }
        if (strcmp(name, "ds4.expert_pack.index") == 0) {
            manifest->index_tensor_offset = offset;
            manifest->index_tensor_bytes = length;
        } else if (strcmp(name, "ds4.expert_pack.records") == 0) {
            manifest->records_tensor_offset = offset;
            manifest->records_tensor_bytes = length;
        } else {
            free(name);
            set_error(error, error_size, "unexpected expert-pack tensor");
            return 0;
        }
        free(name);
    }
    uint64_t expected_index_bytes, expected_index_offset;
    uint64_t expected_records_offset, index_end;
    if (!align_up_u64(cursor.pos, manifest->alignment,
                      &manifest->data_offset) ||
        !checked_mul_u64(manifest->record_count,
                         DS4_EXPERT_PACK_ENTRY_BYTES,
                         &expected_index_bytes) ||
        !checked_add_u64(manifest->data_offset,
                         manifest->index_tensor_offset,
                         &expected_index_offset) ||
        !checked_add_u64(manifest->data_offset,
                         manifest->records_tensor_offset,
                         &expected_records_offset) ||
        !checked_add_u64(manifest->index_file_offset,
                         manifest->index_tensor_bytes, &index_end) ||
        manifest->index_tensor_bytes != expected_index_bytes ||
        manifest->index_file_offset != expected_index_offset ||
        manifest->records_file_offset != expected_records_offset ||
        manifest->index_file_offset % manifest->alignment != 0 ||
        manifest->records_file_offset % manifest->alignment != 0 ||
        index_end > manifest->records_file_offset ||
        manifest->records_file_offset > file_size ||
        manifest->records_tensor_bytes >
                file_size - manifest->records_file_offset) {
        set_error(error, error_size, "expert-pack tensor extents are invalid");
        return 0;
    }
    return 1;
}

static void decode_entry(ds4_expert_pack_entry *entry, const uint8_t bytes[96]) {
    entry->layer = load_u32(bytes + 0);
    entry->expert = load_u32(bytes + 4);
    entry->record_file_offset = load_u64(bytes + 8);
    entry->record_bytes = load_u64(bytes + 16);
    entry->payload_bytes = load_u64(bytes + 24);
    entry->gate_source_offset = load_u64(bytes + 32);
    entry->gate_bytes = load_u64(bytes + 40);
    entry->up_source_offset = load_u64(bytes + 48);
    entry->up_bytes = load_u64(bytes + 56);
    entry->down_source_offset = load_u64(bytes + 64);
    entry->down_bytes = load_u64(bytes + 72);
    entry->payload_crc32c = load_u32(bytes + 80);
    entry->flags = load_u32(bytes + 84);
    entry->reserved = load_u64(bytes + 88);
}

static void encode_entry(uint8_t bytes[96], const ds4_expert_pack_entry *entry) {
    memset(bytes, 0, 96);
    store_u32(bytes + 0, entry->layer);
    store_u32(bytes + 4, entry->expert);
    store_u64(bytes + 8, entry->record_file_offset);
    store_u64(bytes + 16, entry->record_bytes);
    store_u64(bytes + 24, entry->payload_bytes);
    store_u64(bytes + 32, entry->gate_source_offset);
    store_u64(bytes + 40, entry->gate_bytes);
    store_u64(bytes + 48, entry->up_source_offset);
    store_u64(bytes + 56, entry->up_bytes);
    store_u64(bytes + 64, entry->down_source_offset);
    store_u64(bytes + 72, entry->down_bytes);
    store_u32(bytes + 80, entry->payload_crc32c);
    store_u32(bytes + 84, entry->flags);
    store_u64(bytes + 88, entry->reserved);
}

static int entries_load(const pack_manifest *manifest,
                        const source_catalog *source,
                        int fd, ds4_expert_pack_entry **entries_out,
                        char *error, size_t error_size) {
    size_t bytes = (size_t)manifest->record_count *
                   DS4_EXPERT_PACK_ENTRY_BYTES;
    uint8_t *raw = (uint8_t *)malloc(bytes);
    ds4_expert_pack_entry *entries = (ds4_expert_pack_entry *)calloc(
            (size_t)manifest->record_count, sizeof(*entries));
    if (!raw || !entries) {
        free(raw);
        free(entries);
        set_error(error, error_size, "allocate expert-pack index failed");
        return 0;
    }
    if (!pread_full(fd, raw, bytes, manifest->index_file_offset)) {
        free(raw);
        free(entries);
        set_error(error, error_size, "read expert-pack index failed");
        return 0;
    }
    uint64_t expected_count =
            (uint64_t)source->routed_layer_count * source->expert_count;
    if (manifest->record_count != expected_count) {
        free(raw);
        free(entries);
        set_error(error, error_size,
                  "expert-pack record count does not cover source model");
        return 0;
    }
    uint64_t previous_end = manifest->records_file_offset;
    uint64_t i = 0;
    for (uint32_t layer = 0; layer < source->layer_count; layer++) {
        if (!source->spans[layer][0].present) continue;
        for (uint32_t expert = 0; expert < source->expert_count; expert++, i++) {
        ds4_expert_pack_entry *entry = &entries[i];
        decode_entry(entry, raw + i * DS4_EXPERT_PACK_ENTRY_BYTES);
        const expert_span *gate = &source->spans[layer][0];
        const expert_span *up = &source->spans[layer][1];
        const expert_span *down = &source->spans[layer][2];
        uint64_t payload, record_end;
        if (entry->layer != layer || entry->expert != expert ||
            entry->flags != 0 || entry->reserved != 0 ||
            !checked_add_u64(entry->gate_bytes, entry->up_bytes, &payload) ||
            !checked_add_u64(payload, entry->down_bytes, &payload) ||
            payload != entry->payload_bytes ||
            entry->gate_bytes != gate->expert_bytes ||
            entry->up_bytes != up->expert_bytes ||
            entry->down_bytes != down->expert_bytes ||
            entry->gate_source_offset != gate->absolute_offset +
                    (uint64_t)expert * gate->expert_bytes ||
            entry->up_source_offset != up->absolute_offset +
                    (uint64_t)expert * up->expert_bytes ||
            entry->down_source_offset != down->absolute_offset +
                    (uint64_t)expert * down->expert_bytes ||
            entry->record_file_offset != previous_end ||
            entry->record_file_offset % manifest->alignment != 0 ||
            entry->record_bytes == 0 ||
            entry->record_bytes % manifest->alignment != 0 ||
            entry->payload_bytes > entry->record_bytes ||
            !checked_add_u64(entry->record_file_offset,
                             entry->record_bytes, &record_end) ||
            record_end > manifest->file_size) {
            free(raw);
            free(entries);
            set_error(error, error_size,
                      "invalid expert-pack index entry %" PRIu64, i);
            return 0;
        }
        previous_end = record_end;
        }
    }
    uint64_t records_end;
    if (i != manifest->record_count ||
        !checked_add_u64(manifest->records_file_offset,
                         manifest->records_tensor_bytes, &records_end) ||
        previous_end != records_end) {
        free(raw);
        free(entries);
        set_error(error, error_size, "expert-pack records extent mismatch");
        return 0;
    }
    free(raw);
    *entries_out = entries;
    return 1;
}

void ds4_expert_pack_close(ds4_expert_pack *pack) {
    if (!pack) return;
    if (pack->direct_fd >= 0) close(pack->direct_fd);
    if (pack->fd >= 0) close(pack->fd);
    free(pack->layer_base);
    free(pack->entries);
    free(pack->path);
    memset(pack, 0, sizeof(*pack));
    pack->fd = -1;
    pack->direct_fd = -1;
}

static int expert_pack_open_impl(ds4_expert_pack *pack,
                                 const char *model_path,
                                 const char *pack_path,
                                 int require_direct,
                                 int use_source_cache,
                                 char *error,
                                 size_t error_size) {
    if (!pack || !model_path || !pack_path) {
        set_error(error, error_size, "expert-pack open arguments are invalid");
        return 0;
    }
    memset(pack, 0, sizeof(*pack));
    pack->fd = -1;
    pack->direct_fd = -1;
    source_catalog source;
    if (!catalog_open(&source, model_path, error, error_size)) return 0;
    int fd = open(pack_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_error(error, error_size, "open expert pack %s: %s", pack_path,
                  strerror(errno));
        catalog_close(&source);
        return 0;
    }
    struct stat st;
    pack_manifest manifest;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 ||
        !manifest_open(&manifest, fd, (uint64_t)st.st_size,
                       error, error_size)) {
        close(fd);
        catalog_close(&source);
        return 0;
    }
    char source_sha[65];
    int source_cache_hit = 0;
    if (manifest.source_size != source.file_size ||
        manifest.source_gguf_version != source.gguf_version ||
        manifest.source_alignment != source.alignment ||
        manifest.source_data_offset != source.data_offset ||
        (use_source_cache ?
            !source_sha256_runtime(&source, model_path,
                                   manifest.source_sha256, source_sha,
                                   &source_cache_hit, error, error_size) :
            !file_sha256(source.fd, source.file_size, source_sha,
                         error, error_size)) ||
        strcmp(source_sha, manifest.source_sha256) != 0) {
        if (!error || !error[0]) {
            set_error(error, error_size,
                      "expert pack does not match the complete source GGUF");
        }
        close(fd);
        catalog_close(&source);
        return 0;
    }
    if (use_source_cache && !source_cache_hit) {
        source_cache_store(model_path, &source.file_stat, source_sha);
    }
    ds4_expert_pack_entry *entries = NULL;
    if (!entries_load(&manifest, &source, fd, &entries,
                      error, error_size)) {
        close(fd);
        catalog_close(&source);
        return 0;
    }
    uint32_t *layer_base = (uint32_t *)malloc(
            ((size_t)source.layer_count + 1u) * sizeof(*layer_base));
    char *path_copy = strdup(pack_path);
    if (!layer_base || !path_copy) {
        free(layer_base);
        free(path_copy);
        free(entries);
        close(fd);
        catalog_close(&source);
        set_error(error, error_size, "allocate expert-pack runtime metadata failed");
        return 0;
    }
    for (uint32_t layer = 0; layer <= source.layer_count; layer++) {
        layer_base[layer] = UINT32_MAX;
    }
    for (uint64_t i = 0; i < manifest.record_count; i++) {
        if (layer_base[entries[i].layer] == UINT32_MAX) {
            layer_base[entries[i].layer] = (uint32_t)i;
        }
    }
    int direct_fd = -1;
    if (require_direct) {
#if defined(__linux__) && defined(O_DIRECT)
        direct_fd = open(pack_path, O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (direct_fd < 0) {
            free(layer_base);
            free(path_copy);
            free(entries);
            close(fd);
            catalog_close(&source);
            set_error(error, error_size,
                      "expert pack O_DIRECT unavailable: %s",
                      strerror(errno));
            return 0;
        }
#else
        free(layer_base);
        free(path_copy);
        free(entries);
        close(fd);
        catalog_close(&source);
        set_error(error, error_size, "expert pack requires Linux O_DIRECT");
        return 0;
#endif
    }
    pack->fd = fd;
    pack->direct_fd = direct_fd;
    pack->file_size = manifest.file_size;
    pack->alignment = manifest.alignment;
    pack->record_count = manifest.record_count;
    pack->layer_count = source.layer_count;
    pack->expert_count = source.expert_count;
    pack->layer_base = layer_base;
    pack->entries = entries;
    pack->path = path_copy;
    memcpy(pack->source_sha256, manifest.source_sha256,
           sizeof(pack->source_sha256));
    pack->source_identity_cache_hit = source_cache_hit;
    catalog_close(&source);
    return 1;
}

int ds4_expert_pack_open(ds4_expert_pack *pack,
                         const char *model_path,
                         const char *pack_path,
                         char *error,
                         size_t error_size) {
    return expert_pack_open_impl(pack, model_path, pack_path, 1, 1,
                                 error, error_size);
}

const ds4_expert_pack_entry *ds4_expert_pack_lookup(
        const ds4_expert_pack *pack, uint32_t layer, uint32_t expert) {
    if (!pack || !pack->entries || !pack->layer_base ||
        layer >= pack->layer_count || expert >= pack->expert_count) return NULL;
    if (pack->layer_base[layer] == UINT32_MAX) return NULL;
    uint32_t index = pack->layer_base[layer] + expert;
    if (index >= pack->record_count) return NULL;
    return &pack->entries[index];
}

int ds4_expert_pack_read_record(const ds4_expert_pack *pack,
                                const ds4_expert_pack_entry *entry,
                                void *destination,
                                uint64_t destination_bytes,
                                int verify,
                                char *error,
                                size_t error_size) {
    if (!pack || pack->direct_fd < 0 || !entry || !destination ||
        pack->alignment == 0 ||
        (uintptr_t)destination % pack->alignment != 0 ||
        entry->record_file_offset % pack->alignment != 0 ||
        entry->record_bytes % pack->alignment != 0 ||
        destination_bytes < entry->record_bytes) {
        set_error(error, error_size, "expert-pack read alignment is invalid");
        return 0;
    }
    if (!pread_full(pack->direct_fd, destination, entry->record_bytes,
                    entry->record_file_offset)) {
        set_error(error, error_size, "expert-pack read failed: %s",
                  strerror(errno));
        return 0;
    }
    if (verify) {
        uint32_t crc = ds4_expert_pack_crc32c(destination,
                                              (size_t)entry->payload_bytes);
        if (crc != entry->payload_crc32c) {
            set_error(error, error_size,
                      "expert-pack CRC32C mismatch at layer %u expert %u",
                      entry->layer, entry->expert);
            return 0;
        }
    }
    return 1;
}

int ds4_expert_pack_read_span(const ds4_expert_pack *pack,
                              const ds4_expert_pack_entry *entry,
                              uint64_t payload_offset,
                              void *destination,
                              uint64_t destination_bytes,
                              char *error,
                              size_t error_size) {
    uint64_t file_offset;
    if (!pack || pack->fd < 0 || !entry || !destination ||
        payload_offset > entry->payload_bytes ||
        destination_bytes == 0 ||
        destination_bytes > entry->payload_bytes - payload_offset ||
        entry->record_file_offset > UINT64_MAX - payload_offset) {
        set_error(error, error_size, "expert-pack span is outside its payload");
        return 0;
    }
    file_offset = entry->record_file_offset + payload_offset;

    /* O_DIRECT has a stricter contract than the sidecar format: individual
     * tensors are contiguous but not guaranteed to be alignment-sized.  Keep
     * its fast path when possible, and otherwise read exactly this bounded
     * component through the normal descriptor instead of reconstructing the
     * old full-record dependency. */
    const int direct_ok = pack->direct_fd >= 0 && pack->alignment != 0 &&
        (uintptr_t)destination % pack->alignment == 0 &&
        file_offset % pack->alignment == 0 &&
        destination_bytes % pack->alignment == 0;
    const int fd = direct_ok ? pack->direct_fd : pack->fd;
    if (!pread_full(fd, destination, destination_bytes, file_offset)) {
        set_error(error, error_size, "expert-pack span read failed: %s",
                  strerror(errno));
        return 0;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!direct_ok) {
        (void)posix_fadvise(pack->fd, (off_t)file_offset,
                            (off_t)destination_bytes, POSIX_FADV_DONTNEED);
    }
#endif
    return 1;
}

static int verify_records(const char *model_path, const char *pack_path,
                          ds4_expert_pack_summary *summary,
                          char *error, size_t error_size) {
    ds4_expert_pack pack;
    if (!expert_pack_open_impl(&pack, model_path, pack_path, 0, 0,
                               error, error_size)) return 0;
    source_catalog source;
    if (!catalog_open(&source, model_path, error, error_size)) {
        ds4_expert_pack_close(&pack);
        return 0;
    }
    uint64_t largest = 0;
    for (uint64_t i = 0; i < pack.record_count; i++) {
        if (pack.entries[i].record_bytes > largest)
            largest = pack.entries[i].record_bytes;
    }
    void *record = NULL;
    if (posix_memalign(&record, pack.alignment, (size_t)largest) != 0) {
        catalog_close(&source);
        ds4_expert_pack_close(&pack);
        set_error(error, error_size, "allocate verification buffer failed");
        return 0;
    }
    uint64_t payload_total = 0, padding_total = 0;
    int ok = 1;
    for (uint64_t i = 0; i < pack.record_count && ok; i++) {
        const ds4_expert_pack_entry *entry = &pack.entries[i];
        if (!pread_full(pack.fd, record, entry->record_bytes,
                        entry->record_file_offset)) {
            set_error(error, error_size, "verification read failed at record %" PRIu64, i);
            ok = 0;
            break;
        }
        const uint8_t *p = (const uint8_t *)record;
        size_t gate_map_bytes = 0, gate_delta = 0;
        size_t up_map_bytes = 0, up_delta = 0;
        size_t down_map_bytes = 0, down_delta = 0;
        void *gate_map = source_span_map(
                &source, entry->gate_source_offset, entry->gate_bytes,
                &gate_map_bytes, &gate_delta, error, error_size);
        void *up_map = source_span_map(
                &source, entry->up_source_offset, entry->up_bytes,
                &up_map_bytes, &up_delta, error, error_size);
        void *down_map = source_span_map(
                &source, entry->down_source_offset, entry->down_bytes,
                &down_map_bytes, &down_delta, error, error_size);
        int payload_ok = gate_map != MAP_FAILED && up_map != MAP_FAILED &&
                down_map != MAP_FAILED;
        if (payload_ok) {
            payload_ok = memcmp(
                    p, (const uint8_t *)gate_map + gate_delta,
                    (size_t)entry->gate_bytes) == 0 &&
                memcmp(p + entry->gate_bytes,
                       (const uint8_t *)up_map + up_delta,
                       (size_t)entry->up_bytes) == 0 &&
                memcmp(p + entry->gate_bytes + entry->up_bytes,
                       (const uint8_t *)down_map + down_delta,
                       (size_t)entry->down_bytes) == 0 &&
                ds4_expert_pack_crc32c(p, (size_t)entry->payload_bytes) ==
                        entry->payload_crc32c;
        }
        if (gate_map != MAP_FAILED) munmap(gate_map, gate_map_bytes);
        if (up_map != MAP_FAILED) munmap(up_map, up_map_bytes);
        if (down_map != MAP_FAILED) munmap(down_map, down_map_bytes);
        if (!payload_ok) {
            set_error(error, error_size,
                      "expert-pack payload mismatch at layer %u expert %u",
                      entry->layer, entry->expert);
            ok = 0;
            break;
        }
        for (uint64_t j = entry->payload_bytes; j < entry->record_bytes; j++) {
            if (p[j] != 0) {
                set_error(error, error_size,
                          "nonzero expert-pack padding at layer %u expert %u",
                          entry->layer, entry->expert);
                ok = 0;
                break;
            }
        }
        payload_total += entry->payload_bytes;
        padding_total += entry->record_bytes - entry->payload_bytes;
    }
    if (ok && summary) {
        summary->record_count = pack.record_count;
        summary->payload_bytes = payload_total;
        summary->padding_bytes = padding_total;
        summary->artifact_bytes = pack.file_size;
        memcpy(summary->source_sha256, pack.source_sha256,
               sizeof(summary->source_sha256));
        if (!file_sha256(pack.fd, pack.file_size, summary->artifact_sha256,
                         error, error_size)) ok = 0;
    }
    free(record);
#if defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(pack.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    catalog_close(&source);
    ds4_expert_pack_close(&pack);
    return ok;
}

int ds4_expert_pack_verify(const char *model_path,
                           const char *pack_path,
                           ds4_expert_pack_summary *summary,
                           char *error,
                           size_t error_size) {
    if (summary) memset(summary, 0, sizeof(*summary));
    if (error && error_size) error[0] = '\0';
    return verify_records(model_path, pack_path, summary, error, error_size);
}

static uint64_t gguf_string_bytes(const char *value) {
    return 8u + strlen(value);
}

static uint64_t kv_string_bytes(const char *key, const char *value) {
    return gguf_string_bytes(key) + 4u + gguf_string_bytes(value);
}

static uint64_t kv_scalar_bytes(const char *key, uint64_t bytes) {
    return gguf_string_bytes(key) + 4u + bytes;
}

static int write_u32_fd(int fd, uint32_t value) {
    uint8_t bytes[4]; store_u32(bytes, value); return write_full(fd, bytes, 4);
}

static int write_u64_fd(int fd, uint64_t value) {
    uint8_t bytes[8]; store_u64(bytes, value); return write_full(fd, bytes, 8);
}

static int write_string_fd(int fd, const char *value) {
    return write_u64_fd(fd, strlen(value)) &&
           write_full(fd, value, strlen(value));
}

static int write_kv_u32(int fd, const char *key, uint32_t value) {
    return write_string_fd(fd, key) && write_u32_fd(fd, GGUF_UINT32) &&
           write_u32_fd(fd, value);
}

static int write_kv_u64(int fd, const char *key, uint64_t value) {
    return write_string_fd(fd, key) && write_u32_fd(fd, GGUF_UINT64) &&
           write_u64_fd(fd, value);
}

static int write_kv_string(int fd, const char *key, const char *value) {
    return write_string_fd(fd, key) && write_u32_fd(fd, GGUF_STRING) &&
           write_string_fd(fd, value);
}

static int write_zeros(int fd, uint64_t bytes) {
    static const uint8_t zeros[4096] = {0};
    while (bytes) {
        size_t chunk = bytes > sizeof(zeros) ? sizeof(zeros) : (size_t)bytes;
        if (!write_full(fd, zeros, chunk)) return 0;
        bytes -= chunk;
    }
    return 1;
}

static int fsync_parent(const char *path) {
    char *copy = strdup(path);
    if (!copy) return 0;
    char *slash = strrchr(copy, '/');
    const char *directory = ".";
    if (slash) {
        if (slash == copy) slash[1] = '\0';
        else *slash = '\0';
        directory = copy;
    }
    int fd = open(directory, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    int ok = fd >= 0 && fsync(fd) == 0;
    if (fd >= 0) close(fd);
    free(copy);
    return ok;
}

int ds4_expert_pack_build(const char *model_path,
                          const char *output_path,
                          uint32_t alignment,
                          int overwrite,
                          ds4_expert_pack_summary *summary,
                          char *error,
                          size_t error_size) {
    if (summary) memset(summary, 0, sizeof(*summary));
    if (error && error_size) error[0] = '\0';
    if (!model_path || !output_path || alignment != DS4_EXPERT_PACK_ALIGNMENT) {
        set_error(error, error_size, "version 1 requires 4096-byte alignment");
        return 0;
    }
    if (!overwrite && access(output_path, F_OK) == 0) {
        set_error(error, error_size, "output already exists: %s", output_path);
        return 0;
    }
    source_catalog source;
    if (!catalog_open(&source, model_path, error, error_size)) return 0;
    char source_sha[65];
    if (!file_sha256(source.fd, source.file_size, source_sha,
                     error, error_size)) {
        catalog_close(&source);
        return 0;
    }
    uint64_t record_count =
            (uint64_t)source.routed_layer_count * source.expert_count;
    ds4_expert_pack_entry *entries = (ds4_expert_pack_entry *)calloc(
            (size_t)record_count, sizeof(*entries));
    if (!entries) {
        catalog_close(&source);
        set_error(error, error_size, "allocate expert-pack index failed");
        return 0;
    }
    uint64_t index_bytes = record_count * DS4_EXPERT_PACK_ENTRY_BYTES;
    uint64_t records_relative;
    if (!align_up_u64(index_bytes, alignment, &records_relative)) {
        free(entries); catalog_close(&source); return 0;
    }
    const uint64_t kv_count = 14;
    uint64_t metadata_bytes = 4u + 4u + 8u + 8u;
    metadata_bytes += kv_string_bytes("general.architecture", "ds4_expert_pack");
    metadata_bytes += kv_scalar_bytes("general.alignment", 4);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.version", 4);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.source.size", 8);
    metadata_bytes += kv_string_bytes("ds4.expert_pack.source.sha256", source_sha);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.source.gguf_version", 4);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.source.alignment", 4);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.source.tensor_data_offset", 8);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.record_count", 8);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.record_alignment", 4);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.index.entry_bytes", 4);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.index.file_offset", 8);
    metadata_bytes += kv_scalar_bytes("ds4.expert_pack.records.file_offset", 8);
    metadata_bytes += kv_string_bytes("ds4.expert_pack.order", "layer,expert");
    metadata_bytes += gguf_string_bytes("ds4.expert_pack.index") + 4u + 8u + 4u + 8u;
    metadata_bytes += gguf_string_bytes("ds4.expert_pack.records") + 4u + 8u + 4u + 8u;
    uint64_t data_offset;
    if (!align_up_u64(metadata_bytes, alignment, &data_offset)) {
        free(entries); catalog_close(&source); return 0;
    }
    uint64_t records_file_offset;
    if (!checked_add_u64(data_offset, records_relative,
                         &records_file_offset)) {
        free(entries); catalog_close(&source); return 0;
    }
    uint64_t record_cursor = records_file_offset;
    uint64_t payload_total = 0, padding_total = 0;
    uint64_t record_index = 0;
    for (uint32_t layer = 0; layer < source.layer_count; layer++) {
        if (!source.spans[layer][0].present) continue;
        for (uint32_t expert = 0; expert < source.expert_count; expert++) {
            ds4_expert_pack_entry *entry = &entries[record_index++];
            const expert_span *gate = &source.spans[layer][0];
            const expert_span *up = &source.spans[layer][1];
            const expert_span *down = &source.spans[layer][2];
            entry->layer = layer;
            entry->expert = expert;
            entry->gate_source_offset = gate->absolute_offset +
                    (uint64_t)expert * gate->expert_bytes;
            entry->gate_bytes = gate->expert_bytes;
            entry->up_source_offset = up->absolute_offset +
                    (uint64_t)expert * up->expert_bytes;
            entry->up_bytes = up->expert_bytes;
            entry->down_source_offset = down->absolute_offset +
                    (uint64_t)expert * down->expert_bytes;
            entry->down_bytes = down->expert_bytes;
            if (!checked_add_u64(entry->gate_bytes, entry->up_bytes,
                                 &entry->payload_bytes) ||
                !checked_add_u64(entry->payload_bytes, entry->down_bytes,
                                 &entry->payload_bytes) ||
                !align_up_u64(entry->payload_bytes, alignment,
                              &entry->record_bytes)) {
                free(entries); catalog_close(&source); return 0;
            }
            entry->record_file_offset = record_cursor;
            uint32_t crc = ~0u;
            if (!source_span_crc_update(&source, entry->gate_source_offset,
                                        entry->gate_bytes, &crc,
                                        error, error_size) ||
                !source_span_crc_update(&source, entry->up_source_offset,
                                        entry->up_bytes, &crc,
                                        error, error_size) ||
                !source_span_crc_update(&source, entry->down_source_offset,
                                        entry->down_bytes, &crc,
                                        error, error_size)) {
                free(entries); catalog_close(&source); return 0;
            }
            entry->payload_crc32c = ~crc;
            if (!checked_add_u64(record_cursor, entry->record_bytes,
                                 &record_cursor) ||
                !checked_add_u64(payload_total, entry->payload_bytes,
                                 &payload_total) ||
                !checked_add_u64(padding_total,
                                 entry->record_bytes - entry->payload_bytes,
                                 &padding_total)) {
                free(entries); catalog_close(&source); return 0;
            }
        }
    }
    if (record_index != record_count) {
        free(entries);
        catalog_close(&source);
        set_error(error, error_size, "routed-layer catalog changed during build");
        return 0;
    }
    size_t temporary_bytes = strlen(output_path) + 64u;
    char *temporary = (char *)malloc(temporary_bytes);
    if (!temporary) {
        free(entries); catalog_close(&source); return 0;
    }
    snprintf(temporary, temporary_bytes, "%s.incomplete.%ld", output_path,
             (long)getpid());
    int out = open(temporary, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (out < 0) {
        set_error(error, error_size, "create %s: %s", temporary,
                  strerror(errno));
        free(temporary);
        free(entries); catalog_close(&source); return 0;
    }
    int ok = write_full(out, "GGUF", 4) && write_u32_fd(out, 3) &&
             write_u64_fd(out, 2) && write_u64_fd(out, kv_count) &&
             write_kv_string(out, "general.architecture", "ds4_expert_pack") &&
             write_kv_u32(out, "general.alignment", alignment) &&
             write_kv_u32(out, "ds4.expert_pack.version", DS4_EXPERT_PACK_VERSION) &&
             write_kv_u64(out, "ds4.expert_pack.source.size", source.file_size) &&
             write_kv_string(out, "ds4.expert_pack.source.sha256", source_sha) &&
             write_kv_u32(out, "ds4.expert_pack.source.gguf_version", source.gguf_version) &&
             write_kv_u32(out, "ds4.expert_pack.source.alignment", source.alignment) &&
             write_kv_u64(out, "ds4.expert_pack.source.tensor_data_offset", source.data_offset) &&
             write_kv_u64(out, "ds4.expert_pack.record_count", record_count) &&
             write_kv_u32(out, "ds4.expert_pack.record_alignment", alignment) &&
             write_kv_u32(out, "ds4.expert_pack.index.entry_bytes", DS4_EXPERT_PACK_ENTRY_BYTES) &&
             write_kv_u64(out, "ds4.expert_pack.index.file_offset", data_offset) &&
             write_kv_u64(out, "ds4.expert_pack.records.file_offset", records_file_offset) &&
             write_kv_string(out, "ds4.expert_pack.order", "layer,expert") &&
             write_string_fd(out, "ds4.expert_pack.index") &&
             write_u32_fd(out, 1) && write_u64_fd(out, index_bytes) &&
             write_u32_fd(out, GGML_I8) && write_u64_fd(out, 0) &&
             write_string_fd(out, "ds4.expert_pack.records") &&
             write_u32_fd(out, 1) &&
             write_u64_fd(out, record_cursor - records_file_offset) &&
             write_u32_fd(out, GGML_I8) &&
             write_u64_fd(out, records_relative);
    off_t position = lseek(out, 0, SEEK_CUR);
    if (position < 0 || (uint64_t)position > data_offset ||
        !write_zeros(out, data_offset - (uint64_t)position)) ok = 0;
    uint8_t encoded[DS4_EXPERT_PACK_ENTRY_BYTES];
    for (uint64_t i = 0; i < record_count && ok; i++) {
        encode_entry(encoded, &entries[i]);
        ok = write_full(out, encoded, sizeof(encoded));
    }
    position = lseek(out, 0, SEEK_CUR);
    if (position < 0 || (uint64_t)position > records_file_offset ||
        !write_zeros(out, records_file_offset - (uint64_t)position)) ok = 0;
    for (uint64_t i = 0; i < record_count && ok; i++) {
        const ds4_expert_pack_entry *entry = &entries[i];
        ok = source_span_write(out, &source, entry->gate_source_offset,
                               entry->gate_bytes, error, error_size) &&
             source_span_write(out, &source, entry->up_source_offset,
                               entry->up_bytes, error, error_size) &&
             source_span_write(out, &source, entry->down_source_offset,
                               entry->down_bytes, error, error_size) &&
             write_zeros(out, entry->record_bytes - entry->payload_bytes);
    }
    if (ok && fsync(out) != 0) ok = 0;
#if defined(POSIX_FADV_DONTNEED)
    if (ok) (void)posix_fadvise(out, 0, 0, POSIX_FADV_DONTNEED);
#endif
    if (close(out) != 0) ok = 0;
    free(entries);
    catalog_close(&source);
    if (!ok) {
        set_error(error, error_size, "write expert pack failed: %s",
                  strerror(errno));
        free(temporary);
        return 0;
    }
    ds4_expert_pack_summary verified;
    if (!ds4_expert_pack_verify(model_path, temporary, &verified,
                                error, error_size)) {
        free(temporary);
        return 0;
    }
    int installed = 0;
    if (overwrite) {
        installed = rename(temporary, output_path) == 0;
    } else if (link(temporary, output_path) == 0) {
        installed = 1;
        (void)unlink(temporary);
    }
    if (!installed || !fsync_parent(output_path)) {
        set_error(error, error_size, "install verified expert pack failed: %s",
                  strerror(errno));
        free(temporary);
        return 0;
    }
    free(temporary);
    verified.record_count = record_count;
    verified.payload_bytes = payload_total;
    verified.padding_bytes = padding_total;
    if (summary) *summary = verified;
    return 1;
}
