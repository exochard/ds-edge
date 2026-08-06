#include "ds4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int open_and_check(const char *model_path,
                          ds4_backend backend,
                          bool load_slice,
                          uint32_t layer_end) {
    ds4_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = backend;
    /* CPU non-inspect open exercises vocabulary loading and the normal Llama
     * engine-open path; CUDA inspect open validates the graph-side binding
     * without allocating a decode session. */
    opt.inspect_only = backend != DS4_BACKEND_CPU;
    opt.load_slice = load_slice;
    opt.load_layer_start = 0;
    opt.load_layer_end = layer_end;
    opt.load_output = !load_slice;

    ds4_engine *engine = NULL;
    const int rc = ds4_engine_open(&engine, &opt);
    if (rc != 0 || !engine) {
        fprintf(stderr, "test_llama_layout: %s inspect open failed (rc=%d)\n",
                ds4_backend_name(backend), rc);
        return 1;
    }

    int failed = 0;
    if (strcmp(ds4_engine_model_name(engine), "Llama 3.3 70B") != 0) {
        fprintf(stderr, "test_llama_layout: unexpected model shape: %s\n",
                ds4_engine_model_name(engine));
        failed = 1;
    }
    if (ds4_engine_layer_count(engine) != 80 ||
        ds4_engine_embd_dim(engine) != 8192 ||
        ds4_engine_is_glm_dsa(engine)) {
        fprintf(stderr, "test_llama_layout: bound shape dimensions are wrong\n");
        failed = 1;
    }
    if (backend == DS4_BACKEND_CPU && !load_slice) {
        ds4_tokens tokens = {0};
        ds4_encode_chat_prompt(engine, NULL, "Hello", DS4_THINK_NONE, &tokens);
        const int expected[] = {
            128000, 128006, 882, 128007, 271, 9906,
            128009, 128006, 78191, 128007, 271,
        };
        if (tokens.len != (int)(sizeof(expected) / sizeof(expected[0]))) {
            fprintf(stderr, "test_llama_layout: unexpected Llama chat token count: %d\n",
                    tokens.len);
            failed = 1;
        } else {
            for (int i = 0; i < tokens.len; i++) {
                if (tokens.v[i] != expected[i]) {
                    fprintf(stderr,
                            "test_llama_layout: chat token mismatch at %d: got %d want %d\n",
                            i, tokens.v[i], expected[i]);
                    failed = 1;
                    break;
                }
            }
        }
        ds4_tokens_free(&tokens);
    }
    ds4_engine_close(engine);
    return failed;
}

int main(void) {
    const char *model_path = getenv("DS4_LLAMA_TEST_MODEL");
    if (!model_path || !model_path[0]) {
        fprintf(stderr, "test_llama_layout: DS4_LLAMA_TEST_MODEL not set; skipping\n");
        return 0;
    }

    if (open_and_check(model_path, DS4_BACKEND_CPU, false, UINT32_MAX) != 0) {
        return 1;
    }
    if (open_and_check(model_path, DS4_BACKEND_CUDA, true, 0) != 0) {
        return 1;
    }
    fprintf(stderr, "test_llama_layout: CPU full binding and CUDA layer-0 binding passed\n");
    return 0;
}
