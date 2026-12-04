/* Zero-copy mmap .cerno FP32/INT8 model loader (includes command_attention.inc.c). */

static void *aligned_alloc_32_checked(size_t sz) {
    size_t rounded = (sz + 31u) & ~(size_t)31u;
    void *p = aligned_alloc(32, rounded);
    if (!p) {
        fprintf(stderr, "aligned_alloc(%zu) failed\n", rounded);
        exit(1);
    }
    return p;
}

static void must_read(void *dst, size_t elem_sz, size_t count, FILE *f) {
    if (fread(dst, elem_sz, count, f) != count) {
        fprintf(stderr, "Unexpected EOF reading binary file\n");
        exit(1);
    }
}

typedef struct {
    const uint8_t *base;
    size_t size;
    size_t pos;
    int err;
    int fail_open;
} MmapCursor;

static const void *mmap_take(MmapCursor *cur, size_t nbytes) {
    if (cur->err || nbytes > cur->size || cur->pos > cur->size - nbytes) {
        cur->err = 1;
        if (!cur->fail_open) {
            fprintf(stderr, "Unexpected EOF in mmap .cerno at pos=%zu + %zu > %zu\n", cur->pos, nbytes, cur->size);
            exit(1);
        }
        return NULL;
    }
    const void *p = cur->base + cur->pos;
    cur->pos += nbytes;
    return p;
}

static void mmap_copy(void *dst, MmapCursor *cur, size_t nbytes) {
    const void *src = mmap_take(cur, nbytes);
    if (src) {
        memcpy(dst, src, nbytes);
    } else {
        memset(dst, 0, nbytes);
    }
}

static void load_linear_mmap(MmapCursor *cur, LinearWeight *lw, int rows, int cols, int is_int8) {
    lw->is_int8 = is_int8;
    lw->rows = rows;
    lw->cols = cols;
    lw->w_pack = NULL;
    if (!is_int8) {
        lw->w_fp32 = (float *)mmap_take(cur, (size_t)rows * cols * sizeof(float));
        lw->scales = NULL;
        lw->w_int8 = NULL;
    } else {
        lw->w_fp32 = NULL;
        lw->scales = (float *)mmap_take(cur, (size_t)rows * sizeof(float));
        lw->w_int8 = (int8_t *)mmap_take(cur, (size_t)rows * cols * sizeof(int8_t));
    }
}

#include "command_attention.inc.c"

static int cerno_parse_strict_f32(const char *s, float *out) {
    if (!s || !*s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char ch = *p;
        if (ch == 'x' || ch == 'X' || ch == 'p' || ch == 'P' ||
            ch == 'n' || ch == 'N' || ch == 'i' || ch == 'I') {
            return 0;
        }
        if (!((ch >= '0' && ch <= '9') || ch == '.' || ch == '+' || ch == '-' || ch == 'e' || ch == 'E')) {
            return 0;
        }
    }
    errno = 0;
    char *endp = NULL;
    float v = strtof(s, &endp);
    if (endp == s || !endp || *endp != '\0' || errno == ERANGE || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

static void cerno_load_model_cutoffs(const char *model_path, CernoCutoffs *c) {
    memset(c, 0, sizeof(*c));
    c->eof_thresh = 0.50f;
    c->sift_thresh = 0.50f;
    c->susp_thresh = 0.80f;
    c->susp_margin = 1.40f;
    c->conf_thresh = 0.99f;
    c->conf_margin = 4.60f;
    if (!model_path || !*model_path) return;
    char cpath[4096];
    int n = snprintf(cpath, sizeof(cpath), "%s.cutoffs", model_path);
    if (n <= 0 || (size_t)n >= sizeof(cpath)) return;
    int fd = open(cpath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 4096) {
        close(fd);
        return;
    }
    char raw_buf[4097];
    ssize_t nr = read(fd, raw_buf, (size_t)st.st_size);
    close(fd);
    if (nr <= 0 || nr != st.st_size || memchr(raw_buf, '\0', (size_t)nr) != NULL) return;
    char buf[4097];
    memcpy(buf, raw_buf, (size_t)nr);
    buf[nr] = '\0';

    CernoCutoffs tmp = *c;
    unsigned seen = 0u;
    int parsed_any = 0;
    char *p = buf;
    while (*p) {
        char *line = p;
        while (*p && *p != '\r' && *p != '\n') p++;
        if (*p) *p++ = '\0';
        while (*line == ' ' || *line == '\t') line++;
        char *end = line + strlen(line);
        while (end > line && (end[-1] == ' ' || end[-1] == '\t')) *--end = '\0';
        if (*line == '\0' || *line == '#') continue;
        char *eq = strchr(line, '=');
        if (!eq) return;
        *eq = '\0';
        char *key = line;
        char *kend = eq;
        while (kend > key && (kend[-1] == ' ' || kend[-1] == '\t')) *--kend = '\0';
        char *vstr = eq + 1;
        while (*vstr == ' ' || *vstr == '\t') vstr++;
        float val = 0.0f;
        if (!*key || !cerno_parse_strict_f32(vstr, &val)) return;
        unsigned bit = 0u;
        if (strcmp(key, "eof_threshold") == 0 && val > 0.0f && val < 1.0f) { bit = 1u << 0; tmp.eof_thresh = val; }
        else if (strcmp(key, "sift_threshold") == 0 && val > 0.0f && val < 1.0f) { bit = 1u << 1; tmp.sift_thresh = val; }
        else if (strcmp(key, "susp_thresh") == 0 && val > 0.0f && val <= 1.0f) { bit = 1u << 2; tmp.susp_thresh = val; }
        else if (strcmp(key, "susp_margin") == 0 && val >= 0.0f) { bit = 1u << 3; tmp.susp_margin = val; }
        else if (strcmp(key, "conf_thresh") == 0 && val > 0.0f && val <= 1.0f) { bit = 1u << 4; tmp.conf_thresh = val; }
        else if (strcmp(key, "conf_margin") == 0 && val >= 0.0f) { bit = 1u << 5; tmp.conf_margin = val; }
        else return;
        if (seen & bit) return;
        seen |= bit;
        parsed_any = 1;
    }
    if (parsed_any) {
        tmp.loaded_from_sidecar = 1;
        tmp.sidecar_len = (size_t)nr;
        memcpy(tmp.sidecar_raw, raw_buf, (size_t)nr);
        *c = tmp;
    }
}

static CernibundusModel *cerno_load_model_ex(const char *path, int fail_open) {
    if (!path || !*path) {
        if (fail_open) return NULL;
        fprintf(stderr, "Empty .cerno path\n");
        exit(1);
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (fail_open) return NULL;
        perror("open .cerno");
        exit(1);
    }
    struct stat st_buf;
    if (fstat(fd, &st_buf) < 0 || st_buf.st_size < 32) {
        close(fd);
        if (fail_open) return NULL;
        perror("fstat .cerno");
        exit(1);
    }
    size_t map_sz = (size_t)st_buf.st_size;
    void *map_base = mmap(NULL, map_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_base == MAP_FAILED) {
        if (fail_open) return NULL;
        perror("mmap .cerno");
        exit(1);
    }

    MmapCursor cur = {(const uint8_t *)map_base, map_sz, 0, 0, fail_open};
    uint32_t hdr[8];
    mmap_copy(hdr, &cur, 8 * sizeof(uint32_t));
    if (cur.err || hdr[0] != CERNO_MAGIC || (hdr[1] != 1 && hdr[1] != 2) ||
        hdr[2] != VOCAB_SIZE || hdr[3] != D_MODEL || hdr[4] != D_FF ||
        hdr[5] != NUM_LAYERS || hdr[6] != NUM_CERNOS ||
        (hdr[7] & ~(CERNO_FLAG_PREFOLDED_HEADS | CERNO_FLAG_COMMAND_ATTENTION)) != 0) {
        munmap(map_base, map_sz);
        if (fail_open) return NULL;
        fprintf(stderr, "Invalid or mismatched .cerno header in %s\n", path);
        exit(1);
    }
    int is_int8 = (hdr[1] == 2);
    int prefolded_heads = (hdr[7] & 1u) != 0;

    CernibundusModel *m = (CernibundusModel *)calloc(1, sizeof(CernibundusModel));
    if (!m) {
        munmap(map_base, map_sz);
        if (fail_open) return NULL;
        exit(1);
    }
    m->version = hdr[1];
    m->mmap_base = map_base;
    m->mmap_size = map_sz;
    m->ws = (CernibundusWorkspace *)aligned_alloc_32_checked(sizeof(CernibundusWorkspace));

    const uint32_t expected_dilations[NUM_LAYERS] = {1, 2, 4, 8};
    mmap_copy(m->embed, &cur, VOCAB_SIZE * D_MODEL * sizeof(float));
    for (int l = 0; l < NUM_LAYERS; ++l) {
        LayerWeights *lyr = &m->layers[l];
        mmap_copy(&lyr->dilation, &cur, sizeof(uint32_t));
        if (cur.err || lyr->dilation != expected_dilations[l]) {
            uint32_t bad_dil = lyr->dilation;
            munmap(map_base, map_sz);
            free(m->ws);
            free(m);
            if (fail_open) return NULL;
            fprintf(stderr, "Unexpected dilation %u at layer %d\n", bad_dil, l);
            exit(1);
        }
        mmap_copy(lyr->norm1_w, &cur, D_MODEL * sizeof(float));
        mmap_copy(lyr->conv_w, &cur, 4 * D_MODEL * sizeof(float));
        mmap_copy(lyr->conv_b, &cur, D_MODEL * sizeof(float));
        load_linear_mmap(&cur, &lyr->rec_proj, 3 * D_MODEL, D_MODEL, is_int8);
        mmap_copy(lyr->forget_b, &cur, D_MODEL * sizeof(float));
        load_linear_mmap(&cur, &lyr->o_proj, D_MODEL, D_MODEL, is_int8);
        mmap_copy(lyr->norm2_w, &cur, D_MODEL * sizeof(float));
        load_linear_mmap(&cur, &lyr->gate_up, 2 * D_FF, D_MODEL, is_int8);
        load_linear_mmap(&cur, &lyr->down, D_MODEL, D_FF, is_int8);
    }

    PoolerWeights *pl = &m->pooler;
    mmap_copy(pl->norm_in_w, &cur, D_MODEL * sizeof(float));
    load_linear_mmap(&cur, &pl->gv_proj, 2 * D_MODEL, D_MODEL, is_int8);
    mmap_copy(pl->retain_b, &cur, D_MODEL * sizeof(float));
    mmap_copy(pl->mix_norm_w, &cur, 2 * D_MODEL * sizeof(float));
    load_linear_mmap(&cur, &pl->mix_proj, D_MODEL, 2 * D_MODEL, is_int8);

    uint32_t total_cls = 0;
    for (int h = 0; h < NUM_CERNOS; ++h) {
        CernoWeights *cw = &m->cernos[h];
        mmap_copy(&cw->num_classes, &cur, sizeof(uint32_t));
        if (cur.err || cw->num_classes == 0 || cw->num_classes > MAX_CLASSES) {
            uint32_t bad_nc = cw->num_classes;
            munmap(map_base, map_sz);
            free(m->ws);
            free(m);
            if (fail_open) return NULL;
            fprintf(stderr, "Invalid num_classes %u at cerno %d\n", bad_nc, h);
            exit(1);
        }
        total_cls += cw->num_classes;
        mmap_copy(cw->norm_w, &cur, D_MODEL * sizeof(float));
        mmap_copy(cw->fc1_w, &cur, CERNO_HIDDEN * D_MODEL * sizeof(float));
        if (!prefolded_heads) {
            for (int r = 0; r < CERNO_HIDDEN; ++r) {
                for (int c = 0; c < D_MODEL; ++c) {
                    cw->fc1_w[r * D_MODEL + c] *= cw->norm_w[c];
                }
            }
        }
        mmap_copy(cw->fc2_w, &cur, cw->num_classes * CERNO_HIDDEN * sizeof(float));
        mmap_copy(cw->fc2_b, &cur, cw->num_classes * sizeof(float));
    }
    if (hdr[7] & CERNO_FLAG_COMMAND_ATTENTION) cmd_attn_load(&cur, &m->cmd_attn, is_int8);
    if (cur.err || total_cls != TOTAL_LOGITS || cur.pos != cur.size) {
        munmap(map_base, map_sz);
        free(m->ws);
        free(m);
        if (fail_open) return NULL;
        fprintf(stderr, "Invalid or truncated .cerno file (%zu != %zu, total_cls=%u)\n", cur.pos, cur.size, total_cls);
        exit(1);
    }
    if (cerno_pack_model_weights(m) != 0) {
        munmap(map_base, map_sz);
        free(m->ws);
        free(m);
        if (fail_open) return NULL;
        fprintf(stderr, "Out of memory packing .cerno weights\n");
        exit(1);
    }
    cerno_load_model_cutoffs(path, &m->cutoffs);
    return m;
}

CernibundusModel *cerno_load_model(const char *path) {
    return cerno_load_model_ex(path, 0);
}

void cerno_free_model(CernibundusModel *m) {
    if (!m) return;
    if (m->mmap_base && m->mmap_size > 0) {
        munmap(m->mmap_base, m->mmap_size);
    }
    free(m->packed_arena);
    free(m->ws);
    free(m);
}

