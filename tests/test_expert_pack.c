#define _POSIX_C_SOURCE 200809L

#include "ds4_expert_pack.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

enum { TEST_TENSORS = 6, TEST_EXPERTS = 3, TEST_TENSOR_BYTES = 24 };

static int write_all(int fd, const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    while (bytes) {
        ssize_t n = write(fd, p, bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        p += n;
        bytes -= (size_t)n;
    }
    return 1;
}

static int write_u32(int fd, uint32_t value) {
    uint8_t data[4];
    for (unsigned i = 0; i < 4; i++) data[i] = (uint8_t)(value >> (8u * i));
    return write_all(fd, data, sizeof(data));
}

static int write_u64(int fd, uint64_t value) {
    uint8_t data[8];
    for (unsigned i = 0; i < 8; i++) data[i] = (uint8_t)(value >> (8u * i));
    return write_all(fd, data, sizeof(data));
}

static int write_string(int fd, const char *text) {
    return write_u64(fd, strlen(text)) && write_all(fd, text, strlen(text));
}

static int pad_to(int fd, uint64_t alignment) {
    off_t position = lseek(fd, 0, SEEK_CUR);
    if (position < 0) return 0;
    uint64_t padding = (alignment - (uint64_t)position % alignment) % alignment;
    static const uint8_t zero[64] = {0};
    return padding == 0 || write_all(fd, zero, (size_t)padding);
}

static int create_source(const char *path, uint64_t *data_offset_out) {
    static const uint32_t layers[2] = {2, 4};
    static const char *kinds[3] = {
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"
    };
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return 0;
    int ok = write_all(fd, "GGUF", 4) && write_u32(fd, 3) &&
             write_u64(fd, TEST_TENSORS) && write_u64(fd, 2) &&
             write_string(fd, "general.alignment") && write_u32(fd, 4) &&
             write_u32(fd, 32) &&
             write_string(fd, "deepseek4.expert_count") && write_u32(fd, 4) &&
             write_u32(fd, TEST_EXPERTS);
    uint32_t tensor = 0;
    for (uint32_t li = 0; li < 2 && ok; li++) {
        for (uint32_t kind = 0; kind < 3 && ok; kind++, tensor++) {
            char name[96];
            snprintf(name, sizeof(name), "blk.%u.%s.weight",
                     layers[li], kinds[kind]);
            ok = write_string(fd, name) && write_u32(fd, 3) &&
                 write_u64(fd, 4) && write_u64(fd, 2) &&
                 write_u64(fd, TEST_EXPERTS) &&
                 write_u32(fd, 24) && write_u64(fd, (uint64_t)tensor * 32u);
        }
    }
    if (ok) ok = pad_to(fd, 32);
    off_t data_offset = lseek(fd, 0, SEEK_CUR);
    if (data_offset < 0) ok = 0;
    for (uint32_t t = 0; t < TEST_TENSORS && ok; t++) {
        uint8_t payload[TEST_TENSOR_BYTES];
        for (uint32_t i = 0; i < TEST_TENSOR_BYTES; i++) {
            payload[i] = (uint8_t)(t * 32u + i);
        }
        ok = write_all(fd, payload, sizeof(payload)) && pad_to(fd, 32);
    }
    if (close(fd) != 0) ok = 0;
    if (ok && data_offset_out) *data_offset_out = (uint64_t)data_offset;
    return ok;
}

static int flip_byte(const char *path, uint64_t offset, uint8_t *saved) {
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return 0;
    uint8_t value;
    int ok = pread(fd, &value, 1, (off_t)offset) == 1;
    if (ok) {
        *saved = value;
        value ^= 0x5a;
        ok = pwrite(fd, &value, 1, (off_t)offset) == 1 && fsync(fd) == 0;
    }
    close(fd);
    return ok;
}

static int restore_byte(const char *path, uint64_t offset, uint8_t value) {
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return 0;
    int ok = pwrite(fd, &value, 1, (off_t)offset) == 1 && fsync(fd) == 0;
    close(fd);
    return ok;
}

static int cache_file_path(const char *cache_root, char *path,
                           size_t path_size) {
    char cache_directory[512];
    int written = snprintf(cache_directory, sizeof(cache_directory),
                           "%s/ds4", cache_root);
    if (written < 0 || (size_t)written >= sizeof(cache_directory)) return 0;
    DIR *directory = opendir(cache_directory);
    if (!directory) return 0;
    int found = 0;
    struct dirent *entry;
    while ((entry = readdir(directory)) != NULL) {
        if (strncmp(entry->d_name, "source-v1-", 10) != 0) continue;
        written = snprintf(path, path_size, "%s/%s", cache_directory,
                           entry->d_name);
        if (written > 0 && (size_t)written < path_size) {
            found = 1;
            break;
        }
    }
    closedir(directory);
    return found;
}

static int corrupt_cache(const char *cache_root) {
    char path[512];
    if (!cache_file_path(cache_root, path, sizeof(path))) return 0;
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    const uint8_t marker = 'X';
    int ok = pwrite(fd, &marker, 1, 0) == 1 && fsync(fd) == 0;
    close(fd);
    return ok;
}

static void remove_cache_tree(const char *cache_root) {
    char cache_directory[512];
    int written = snprintf(cache_directory, sizeof(cache_directory),
                           "%s/ds4", cache_root);
    if (written > 0 && (size_t)written < sizeof(cache_directory)) {
        DIR *directory = opendir(cache_directory);
        if (directory) {
            struct dirent *entry;
            while ((entry = readdir(directory)) != NULL) {
                if (entry->d_name[0] == '.' &&
                    (entry->d_name[1] == '\0' ||
                     (entry->d_name[1] == '.' && entry->d_name[2] == '\0'))) {
                    continue;
                }
                char path[512];
                written = snprintf(path, sizeof(path), "%s/%s",
                                   cache_directory, entry->d_name);
                if (written > 0 && (size_t)written < sizeof(path))
                    (void)unlink(path);
            }
            closedir(directory);
            (void)rmdir(cache_directory);
        }
    }
    (void)rmdir(cache_root);
}

static int fail(const char *message, const char *detail) {
    fprintf(stderr, "test_expert_pack: %s%s%s\n", message,
            detail && detail[0] ? ": " : "", detail ? detail : "");
    return 1;
}

int main(void) {
    if (ds4_expert_pack_crc32c("123456789", 9) != 0xe3069283u) {
        return fail("CRC32C vector mismatch", NULL);
    }
    char directory[] = "/tmp/ds4-expert-pack-test.XXXXXX";
    if (!mkdtemp(directory)) return fail("mkdtemp failed", strerror(errno));
    char source[512], pack_path[512];
    snprintf(source, sizeof(source), "%s/source.gguf", directory);
    snprintf(pack_path, sizeof(pack_path), "%s/source.gguf.experts.ds4pack.gguf",
             directory);
    char cache_root[512] = {0};
    int cache_env_set = 0;
    uint64_t source_data_offset = 0;
    char error[512] = {0};
    ds4_expert_pack_summary summary;
    int result = 0;
    if (!create_source(source, &source_data_offset)) {
        result = fail("source fixture creation failed", strerror(errno));
        goto cleanup;
    }
    if (!ds4_expert_pack_build(source, pack_path,
                               DS4_EXPERT_PACK_ALIGNMENT, 0,
                               &summary, error, sizeof(error))) {
        result = fail("build failed", error);
        goto cleanup;
    }
    if (summary.record_count != 2u * TEST_EXPERTS ||
        summary.payload_bytes != 2u * TEST_EXPERTS * 24u ||
        summary.padding_bytes !=
                2u * TEST_EXPERTS * (DS4_EXPERT_PACK_ALIGNMENT - 24u)) {
        result = fail("summary mismatch", NULL);
        goto cleanup;
    }
    if (!ds4_expert_pack_verify(source, pack_path, &summary,
                                error, sizeof(error))) {
        result = fail("verification failed", error);
        goto cleanup;
    }
    if (ds4_expert_pack_build(source, pack_path,
                              DS4_EXPERT_PACK_ALIGNMENT, 0,
                              NULL, error, sizeof(error)) ||
        !ds4_expert_pack_build(source, pack_path,
                               DS4_EXPERT_PACK_ALIGNMENT, 1,
                               NULL, error, sizeof(error))) {
        result = fail("output replacement policy failed", error);
        goto cleanup;
    }

    uint64_t record_offset = 2u * DS4_EXPERT_PACK_ALIGNMENT;
#if defined(__linux__)
    ds4_expert_pack pack;
    int cache_written = snprintf(cache_root, sizeof(cache_root),
                                 "%s/cache", directory);
    if (cache_written <= 0 || (size_t)cache_written >= sizeof(cache_root) ||
        mkdir(cache_root, 0700) != 0 ||
        setenv("XDG_CACHE_HOME", cache_root, 1) != 0) {
        result = fail("source identity cache setup failed", strerror(errno));
        goto cleanup;
    }
    cache_env_set = 1;
    if (!ds4_expert_pack_open(&pack, source, pack_path,
                              error, sizeof(error))) {
        result = fail("runtime open failed", error);
        goto cleanup;
    }
    if (pack.source_identity_cache_hit) {
        result = fail("first runtime open unexpectedly used cache", NULL);
        ds4_expert_pack_close(&pack);
        goto cleanup;
    }
    if (ds4_expert_pack_lookup(&pack, 0, 0) != NULL ||
        ds4_expert_pack_lookup(&pack, 3, 0) != NULL) {
        result = fail("dense or absent layer unexpectedly indexed", NULL);
        ds4_expert_pack_close(&pack);
        goto cleanup;
    }
    const ds4_expert_pack_entry *entry =
            ds4_expert_pack_lookup(&pack, 2, 1);
    void *record = NULL;
    if (!entry || posix_memalign(&record, DS4_EXPERT_PACK_ALIGNMENT,
                                 (size_t)entry->record_bytes) != 0 ||
        !ds4_expert_pack_read_record(&pack, entry, record,
                                     entry->record_bytes, 1,
                                     error, sizeof(error))) {
        free(record);
        ds4_expert_pack_close(&pack);
        result = fail("runtime record read failed", error);
        goto cleanup;
    }
    const uint8_t *bytes = (const uint8_t *)record;
    if (bytes[0] != 8 || bytes[8] != 40 || bytes[16] != 72) {
        result = fail("packed gate/up/down order mismatch", NULL);
    }
    uint8_t component[TEST_TENSOR_BYTES] = {0};
    if (!result &&
        (!ds4_expert_pack_read_span(&pack, entry, 0, component,
                                    entry->gate_bytes, error, sizeof(error)) ||
         component[0] != 8 ||
         !ds4_expert_pack_read_span(&pack, entry, entry->gate_bytes,
                                    component, entry->up_bytes,
                                    error, sizeof(error)) ||
         component[0] != 40 ||
         !ds4_expert_pack_read_span(&pack, entry,
                                    entry->gate_bytes + entry->up_bytes,
                                    component, entry->down_bytes,
                                    error, sizeof(error)) ||
         component[0] != 72)) {
        result = fail("packed component read mismatch", error);
    }
    if (!result &&
        ds4_expert_pack_read_span(&pack, entry, entry->payload_bytes,
                                  component, 1, error, sizeof(error))) {
        result = fail("packed component read accepted payload overrun", NULL);
    }
    record_offset = entry->record_file_offset;
    free(record);
    ds4_expert_pack_close(&pack);
    if (result) goto cleanup;
    if (!ds4_expert_pack_open(&pack, source, pack_path,
                              error, sizeof(error))) {
        result = fail("cached runtime open failed", error);
        goto cleanup;
    }
    if (!pack.source_identity_cache_hit) {
        result = fail("unchanged runtime open missed source cache", NULL);
        ds4_expert_pack_close(&pack);
        goto cleanup;
    }
    ds4_expert_pack_close(&pack);
    if (!corrupt_cache(cache_root) ||
        !ds4_expert_pack_open(&pack, source, pack_path,
                              error, sizeof(error))) {
        result = fail("corrupted source cache was not recoverable", error);
        goto cleanup;
    }
    if (pack.source_identity_cache_hit) {
        result = fail("corrupted source cache was accepted", NULL);
        ds4_expert_pack_close(&pack);
        goto cleanup;
    }
    ds4_expert_pack_close(&pack);
#endif

    uint8_t saved;
    if (!flip_byte(pack_path, record_offset, &saved) ||
        ds4_expert_pack_verify(source, pack_path, NULL,
                               error, sizeof(error)) ||
        !restore_byte(pack_path, record_offset, saved)) {
        result = fail("record corruption was not rejected", error);
        goto cleanup;
    }
    if (!ds4_expert_pack_verify(source, pack_path, NULL,
                                error, sizeof(error))) {
        result = fail("restored artifact did not verify", error);
        goto cleanup;
    }

    /* The per-read CRC is a diagnostic, so a corrupt payload must be rejected
     * when it is asked for and served when it is not. */
    if (!flip_byte(pack_path, record_offset, &saved)) {
        result = fail("record byte flip failed", NULL);
        goto cleanup;
    }
    if (ds4_expert_pack_open(&pack, source, pack_path, error, sizeof(error))) {
        void *probe = NULL;
        const ds4_expert_pack_entry *probe_entry =
                ds4_expert_pack_lookup(&pack, 2, 1);
        if (!probe_entry ||
            posix_memalign(&probe, DS4_EXPERT_PACK_ALIGNMENT,
                           (size_t)probe_entry->record_bytes) != 0) {
            result = fail("probe allocation failed", NULL);
        } else if (ds4_expert_pack_read_record(&pack, probe_entry, probe,
                                               probe_entry->record_bytes, 1,
                                               error, sizeof(error))) {
            result = fail("verified read accepted a corrupt record", NULL);
        } else if (!ds4_expert_pack_read_record(&pack, probe_entry, probe,
                                                probe_entry->record_bytes, 0,
                                                error, sizeof(error))) {
            result = fail("unverified read rejected a readable record", error);
        }
        free(probe);
        ds4_expert_pack_close(&pack);
    } else {
        result = fail("open rejected a payload-only corruption", error);
    }
    if (!restore_byte(pack_path, record_offset, saved)) {
        result = fail("record byte restore failed", NULL);
    }
    if (result) goto cleanup;
    if (!flip_byte(pack_path, DS4_EXPERT_PACK_ALIGNMENT, &saved) ||
        ds4_expert_pack_verify(source, pack_path, NULL,
                               error, sizeof(error)) ||
        !restore_byte(pack_path, DS4_EXPERT_PACK_ALIGNMENT, saved)) {
        result = fail("index corruption was not rejected", error);
        goto cleanup;
    }
    struct stat pack_stat;
    int pack_fd = open(pack_path, O_RDWR | O_CLOEXEC);
    uint8_t last_byte = 0;
    if (pack_fd < 0 || fstat(pack_fd, &pack_stat) != 0 ||
        pack_stat.st_size < 2 ||
        pread(pack_fd, &last_byte, 1, pack_stat.st_size - 1) != 1 ||
        ftruncate(pack_fd, pack_stat.st_size - 1) != 0 ||
        fsync(pack_fd) != 0) {
        if (pack_fd >= 0) close(pack_fd);
        result = fail("artifact truncation setup failed", strerror(errno));
        goto cleanup;
    }
    close(pack_fd);
    if (ds4_expert_pack_verify(source, pack_path, NULL,
                               error, sizeof(error)) ||
        !restore_byte(pack_path, (uint64_t)pack_stat.st_size - 1u,
                      last_byte)) {
        result = fail("truncated artifact was not rejected", error);
        goto cleanup;
    }
    if (!flip_byte(source, source_data_offset, &saved) ||
        ds4_expert_pack_verify(source, pack_path, NULL,
                               error, sizeof(error)) ||
        !restore_byte(source, source_data_offset, saved)) {
        result = fail("source hash mismatch was not rejected", error);
        goto cleanup;
    }
    if (ds4_expert_pack_verify(source, "/tmp/ds4-pack-does-not-exist",
                               NULL, error, sizeof(error))) {
        result = fail("absent artifact was not rejected", NULL);
        goto cleanup;
    }

cleanup:
#if defined(__linux__)
    if (cache_env_set) {
        (void)unsetenv("XDG_CACHE_HOME");
        remove_cache_tree(cache_root);
    }
#endif
    (void)unlink(pack_path);
    (void)unlink(source);
    (void)rmdir(directory);
    if (!result) printf("test_expert_pack: ok\n");
    return result;
}
