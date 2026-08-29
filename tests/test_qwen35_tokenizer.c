#include "ds4.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void check_pieces(
        const char *name,
        const char *text,
        const uint32_t *expected,
        int expected_count) {
    uint32_t got[64] = {0};
    int count = ds4_test_qwen35_piece_lengths(text, got, 64);
    if (count != expected_count) {
        fprintf(stderr, "%s: expected %d pieces, got %d\n",
                name, expected_count, count);
        exit(1);
    }
    for (int i = 0; i < count; i++) {
        if (got[i] != expected[i]) {
            fprintf(stderr, "%s: piece %d expected %u bytes, got %u\n",
                    name, i, expected[i], got[i]);
            exit(1);
        }
    }
}

int main(void) {
    static const uint32_t prompt[] = {4, 3, 2, 8, 3, 2, 1};
    check_pieces("prompt", "What is a pointer in C?",
                 prompt, (int)(sizeof(prompt) / sizeof(prompt[0])));

    static const uint32_t unicode[] = {2, 3, 1, 1, 1, 1, 1, 2, 5, 4, 5};
    check_pieces("unicode",
                 "we'll 1234\n\nCaf\xc3\xa9 e\xcc\x81 \xf0\x9f\x99\x82",
                 unicode, (int)(sizeof(unicode) / sizeof(unicode[0])));

    static const uint32_t code[] = {3, 4, 2, 2, 1, 1, 1, 2};
    check_pieces("code", "    int x = 42;\n",
                 code, (int)(sizeof(code) / sizeof(code[0])));

    puts("Qwen3.5 pre-tokenizer spans: PASS");
    return 0;
}
