/* Run the real Linux SSD scheduler against memory-backed GPU destinations. */
#include "../ds4.c"
#include <assert.h>

static bool fail_write;

int ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t off, const void *src, uint64_t size) {
    if (fail_write) return 0;
    assert(off + size <= t->bytes);
    memcpy((unsigned char *)t->ptr + off, src, size);
    return 1;
}

void ds4_gpu_decode_graphs_invalidate(void) {}
void ds4_gpu_tensor_free(ds4_gpu_tensor *t) { (void)t; }
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *t, uint64_t off, uint64_t size) {
    (void)off; (void)size;
    return (ds4_gpu_tensor *)t;
}

int ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *idx,
        const ds4_gpu_tensor *pool, uint32_t type, uint32_t n, uint32_t slots,
        uint32_t k, uint32_t rows, uint32_t latent, uint32_t ff, float scale) {
    (void)out; (void)x; (void)idx; (void)pool; (void)type; (void)n;
    (void)slots; (void)k; (void)rows; (void)latent; (void)ff; (void)scale;
    return 1;
}

int main(void) {
    g_ds4_shape = DS4_SHAPE_MISTRAL5_NANO;
    unsigned char data[512];
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (unsigned char)(i * 13);
    FILE *f = tmpfile();
    assert(f && fwrite(data, 1, sizeof(data), f) == sizeof(data) && !fflush(f));
    unsigned char a[256], b[256], c[256];
    ds4_gpu_tensor up = {.ptr = a, .bytes = sizeof(a)}, down = {.ptr = b, .bytes = sizeof(b)};
    ds4_gpu_tensor ids = {.ptr = c, .bytes = sizeof(c)}, hidden = {0};
    ds4_tensor u = {.abs_offset = 7}, d = {.abs_offset = 257};
    ds4_layer_weights layer = {.ffn_up_exps = &u, .ffn_down_exps = &d};
    ds4_m5_gpu_graph g = {
        .ssd_streaming = true, .ssd_fd = fileno(f), .ssd_direct_fd = -1,
        .ssd_up_exp_bytes = 16, .ssd_dn_exp_bytes = 20,
        .ssd_up_pool = &up, .ssd_dn_pool = &down, .ssd_slots_gpu = &ids,
        .moe_h = &hidden, .ssd_n_slots = DS4_N_EXPERT_USED,
    };
    g.ssd_slots_host = calloc(g.ssd_n_slots, sizeof(int32_t));
    g.ssd_host = ds4_ssd_rows_new(65536, 20);
    assert(g.ssd_slots_host && g.ssd_host);
    m5_ssd_miss_job jobs[DS4_MAX_EXPERT_USED];
    for (uint32_t j = 0; j < g.ssd_n_slots; j++)
        jobs[j] = (m5_ssd_miss_job){.victim = j, .expert = j, .route = j};
    assert(m5_ssd_decode(&g, &layer, jobs, g.ssd_n_slots));
    m5_ssd_reader *first = g.ssd_readers[0][0];
    assert(first);
    memset(a, 0, sizeof(a));
    memset(b, 0, sizeof(b));
    assert(m5_ssd_decode(&g, &layer, jobs, g.ssd_n_slots));
    assert(ds4_ssd_rows_hit_bytes(g.ssd_host) > 0);
    assert(!memcmp(a, data + 7, 16 * g.ssd_n_slots));
    assert(!memcmp(b, data + 257, 20 * g.ssd_n_slots));

    /* A short down read and a rejected GPU submission must both drain
     * every outstanding job before the next layer reuses the buffer. */
    d.abs_offset = sizeof(data) - 1;
    assert(!m5_ssd_decode(&g, &layer, jobs, 1));
    assert(!ds4_ssd_rows_get(g.ssd_host, d.abs_offset, b, 20));
    d.abs_offset = 257;
    fail_write = true;
    assert(!m5_ssd_decode(&g, &layer, jobs, g.ssd_n_slots));
    fail_write = false;
    assert(m5_ssd_decode(&g, &layer, jobs, 1));
    assert(g.ssd_readers[0][0] == first);
    m5_graph_free(&g);
    fclose(f);
    puts("Mistral 5 SSD readers: PASS");
}
