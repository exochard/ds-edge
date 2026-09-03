#ifndef DS4_EXPERT_PACK_H
#define DS4_EXPERT_PACK_H

#include <stddef.h>
#include <stdint.h>

#define DS4_EXPERT_PACK_VERSION 1u
#define DS4_EXPERT_PACK_ALIGNMENT 4096u
#define DS4_EXPERT_PACK_ENTRY_BYTES 96u

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint64_t record_file_offset;
    uint64_t record_bytes;
    uint64_t payload_bytes;
    uint64_t gate_source_offset;
    uint64_t gate_bytes;
    uint64_t up_source_offset;
    uint64_t up_bytes;
    uint64_t down_source_offset;
    uint64_t down_bytes;
    uint32_t payload_crc32c;
    uint32_t flags;
    uint64_t reserved;
} ds4_expert_pack_entry;

typedef struct {
    int fd;
    int direct_fd;
    uint64_t file_size;
    uint64_t alignment;
    uint64_t record_count;
    uint32_t layer_count;
    uint32_t expert_count;
    uint32_t *layer_base;
    ds4_expert_pack_entry *entries;
    char *path;
    char source_sha256[65];
    int source_identity_cache_hit;
} ds4_expert_pack;

typedef struct {
    uint64_t record_count;
    uint64_t payload_bytes;
    uint64_t padding_bytes;
    uint64_t artifact_bytes;
    char source_sha256[65];
    char artifact_sha256[65];
} ds4_expert_pack_summary;

#ifdef __cplusplus
extern "C" {
#endif

/* Build to an incomplete sibling, verify every source span, then atomically
 * rename. Existing outputs are replaced only when overwrite is nonzero. */
int ds4_expert_pack_build(const char *model_path,
                          const char *output_path,
                          uint32_t alignment,
                          int overwrite,
                          ds4_expert_pack_summary *summary,
                          char *error,
                          size_t error_size);

/* Verify an existing sidecar against the complete source GGUF. */
int ds4_expert_pack_verify(const char *model_path,
                           const char *pack_path,
                           ds4_expert_pack_summary *summary,
                           char *error,
                           size_t error_size);

/* Runtime activation validates the sidecar structure on every open and uses
 * a stat-keyed source digest cache when the source identity is unchanged.
 * Cache misses perform a complete source hash; offline verification always
 * performs that complete hash. */
int ds4_expert_pack_open(ds4_expert_pack *pack,
                         const char *model_path,
                         const char *pack_path,
                         char *error,
                         size_t error_size);

void ds4_expert_pack_close(ds4_expert_pack *pack);

const ds4_expert_pack_entry *ds4_expert_pack_lookup(
        const ds4_expert_pack *pack, uint32_t layer, uint32_t expert);

/* Destination and record length must satisfy the artifact alignment. The
 * complete aligned record is read once. A nonzero verify checks the unpadded
 * payload against the stored CRC32C, which costs 0.45 ms per 6.49 MB record
 * on a Zen 5 core and belongs off the streaming path: the build already
 * verified every record against the source, and the plain GGUF read this
 * replaces checks nothing at all. */
int ds4_expert_pack_read_record(const ds4_expert_pack *pack,
                                const ds4_expert_pack_entry *entry,
                                void *destination,
                                uint64_t destination_bytes,
                                int verify,
                                char *error,
                                size_t error_size);

/* Read one gate/up/down payload span from a verified record.  CUDA streaming
 * uses this experimental primitive to begin DMA before the rest of a packed
 * expert reaches host memory.  A direct read is used when the component is
 * aligned; otherwise the ordinary descriptor is deliberately used for this
 * one bounded span.  Per-record CRC validation remains a full-record
 * diagnostic, so callers must not combine this with verify=1 semantics. */
int ds4_expert_pack_read_span(const ds4_expert_pack *pack,
                              const ds4_expert_pack_entry *entry,
                              uint64_t payload_offset,
                              void *destination,
                              uint64_t destination_bytes,
                              char *error,
                              size_t error_size);

uint32_t ds4_expert_pack_crc32c(const void *data, size_t bytes);

#ifdef __cplusplus
}
#endif

#endif
