#define _POSIX_C_SOURCE 200809L

#include "../ds4_expert_pack.h"

#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(FILE *stream, const char *program) {
    fprintf(stream,
            "Usage:\n"
            "  %s --model MODEL.gguf --out PACK.gguf [--overwrite]\n"
            "  %s --model MODEL.gguf --verify-only PACK.gguf\n"
            "\n"
            "Options:\n"
            "  --alignment BYTES  Record alignment; version 1 requires 4096\n"
            "  --overwrite        Atomically replace an existing verified output\n"
            "  --help             Show this help\n",
            program, program);
}

static int parse_alignment(const char *text, uint32_t *alignment) {
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || !text[0] || !end || *end || value > UINT32_MAX) return 0;
    *alignment = (uint32_t)value;
    return 1;
}

static double gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static void print_summary(const char *operation,
                          const ds4_expert_pack_summary *summary) {
    printf("expert pack %s: verified\n", operation);
    printf("records:          %" PRIu64 "\n", summary->record_count);
    printf("payload:          %" PRIu64 " bytes (%.3f GiB)\n",
           summary->payload_bytes, gib(summary->payload_bytes));
    printf("alignment padding:%" PRIu64 " bytes (%.3f GiB)\n",
           summary->padding_bytes, gib(summary->padding_bytes));
    printf("artifact:         %" PRIu64 " bytes (%.3f GiB)\n",
           summary->artifact_bytes, gib(summary->artifact_bytes));
    printf("source sha256:    %s\n", summary->source_sha256);
    printf("artifact sha256:  %s\n", summary->artifact_sha256);
}

int main(int argc, char **argv) {
    static const struct option options[] = {
        {"model", required_argument, NULL, 'm'},
        {"out", required_argument, NULL, 'o'},
        {"alignment", required_argument, NULL, 'a'},
        {"verify-only", required_argument, NULL, 'v'},
        {"overwrite", no_argument, NULL, 'f'},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0},
    };
    const char *model = NULL;
    const char *output = NULL;
    const char *verify = NULL;
    uint32_t alignment = DS4_EXPERT_PACK_ALIGNMENT;
    int overwrite = 0;
    int option;
    while ((option = getopt_long(argc, argv, "m:o:a:v:fh", options,
                                 NULL)) != -1) {
        switch (option) {
        case 'm': model = optarg; break;
        case 'o': output = optarg; break;
        case 'a':
            if (!parse_alignment(optarg, &alignment)) {
                fprintf(stderr, "error: invalid alignment: %s\n", optarg);
                return 2;
            }
            break;
        case 'v': verify = optarg; break;
        case 'f': overwrite = 1; break;
        case 'h': usage(stdout, argv[0]); return 0;
        default: usage(stderr, argv[0]); return 2;
        }
    }
    if (optind != argc || !model ||
        (verify && (output || overwrite)) || (!verify && !output)) {
        usage(stderr, argv[0]);
        return 2;
    }
    ds4_expert_pack_summary summary;
    char error[512] = {0};
    int ok;
    if (verify) {
        fprintf(stderr,
                "verifying expert pack (complete source hash and every record)...\n");
        ok = ds4_expert_pack_verify(model, verify, &summary,
                                    error, sizeof(error));
    } else {
        fprintf(stderr,
                "building expert pack, then re-reading every source span for verification...\n");
        ok = ds4_expert_pack_build(model, output, alignment, overwrite,
                                   &summary, error, sizeof(error));
    }
    if (!ok) {
        fprintf(stderr, "error: %s\n", error[0] ? error : "operation failed");
        return 1;
    }
    print_summary(verify ? "verification" : "build", &summary);
    return 0;
}
