/*
 * Command attention (node 41): one attention sublayer that lets each output token read the command line.
 * Included by cernibundus_o1.c after load_linear_mmap. Reference: code/command_attention.py.
 *
 * Stream layout (positions are counted with CernibundusState.tokens_seen, from 0 after a reset):
 *   position 0         BOS
 *   position 1         channel token (STDOUT or STDERR)
 *   positions [2, 2+L) the L command tokens: each one WRITES memory slot (position - 2)
 *   positions >= 2+L   output tokens and the end marker: each one READS the L slots
 * L is set with cerno_set_command_length() right after a reset; L = 0 (the reset value) turns the
 * sublayer off. A model file without the section also turns it off.
 *
 * Applied to the hidden vector x after the FFN residual of block CMD_ATTN_AFTER_LAYER (index 2):
 *   writer:  h = RMSNorm(x; norm_w); [k | v] = kv(h); k_head = RMSNorm(k_head; k_norm_w); store k, v.
 *            x is not changed.
 *   reader:  h = RMSNorm(x; norm_w); q_head = RMSNorm(q(h)_head; q_norm_w);
 *            s_j = (q_head . k_j,head) * exp(scale[head]) / sqrt(head_dim), j < L;
 *            p = softmax(s); a_head = sum_j p_j v_j,head; x = x + o_proj(concat a_head).
 *   other positions (0, 1, and every position when L = 0): x is not changed.
 * All RMSNorms use eps 1e-6 and a weight, as python_source/models.py RMSNorm.
 *
 * The three forward paths:
 *   cerno_step_trunk_token  one token at position tokens_seen: write or read as above.
 *   cerno_step_trunk_chunk  all tokens of a sub-chunk go through blocks 0..2 first; then the sublayer
 *                           runs for each token in stream order (position tokens_seen + t), so the slots
 *                           of a sub-chunk are written before its first reader; then block 3. A chunk may
 *                           hold the frame, the command and output tokens. Same values as the token path.
 *   cerno_probe_token       the token that would come at position tokens_seen; reads only (x changes only
 *                           at a reader position), never writes memory or other state.
 * The memory of a reader is complete only when all L command tokens were fed before it; the caller
 * (code/emit_reset.c) sets L to the exact number of command tokens it feeds.
 *
 * File section (present when header word 7 has bit CERNO_FLAG_COMMAND_ATTENTION = 2), written after
 * the cerno heads, in this order (must match export_cerno_binary.py _write_command_attention):
 *   1. norm_w      float32[192]
 *   2. q           Linear [192 rows x 192 cols]
 *   3. kv          Linear [384 rows x 192 cols]  (rows 0..191 = K, rows 192..383 = V)
 *   4. q_norm_w    float32[48]
 *   5. k_norm_w    float32[48]
 *   6. scale       float32[4]   (trained value; exp is applied here at load)
 *   7. o_proj      Linear [192 rows x 192 cols]
 * A Linear is float32[rows*cols] in version 1 files, or float32 scales[rows] then int8[rows*cols]
 * (per-row symmetric) in version 2 files, as the other trunk linears.
 */
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

static void cmd_attn_load(MmapCursor *cur, CmdAttnWeights *w, int is_int8) {
    float raw_scale[CMD_ATTN_HEADS];
    mmap_copy(w->norm_w, cur, D_MODEL * sizeof(float));
    load_linear_mmap(cur, &w->q, D_MODEL, D_MODEL, is_int8);
    load_linear_mmap(cur, &w->kv, 2 * D_MODEL, D_MODEL, is_int8);
    mmap_copy(w->q_norm_w, cur, CMD_ATTN_HEAD_DIM * sizeof(float));
    mmap_copy(w->k_norm_w, cur, CMD_ATTN_HEAD_DIM * sizeof(float));
    mmap_copy(raw_scale, cur, CMD_ATTN_HEADS * sizeof(float));
    load_linear_mmap(cur, &w->o_proj, D_MODEL, D_MODEL, is_int8);
    for (int h = 0; h < CMD_ATTN_HEADS; ++h) {
        w->qk_scale[h] = expf(raw_scale[h]) / sqrtf((float)CMD_ATTN_HEAD_DIM);
        if (!isfinite(w->qk_scale[h])) cur->err = 1;   /* rejected by the loader's final check */
    }
    w->present = !cur->err;
}

/* Set the number of command tokens L. Call right after cerno_reset_state and before any token.
   Returns 0, or -1 (state unchanged) when L is out of [0, CERNO_MAX_COMMAND_TOKENS] or tokens were fed. */
int cerno_set_command_length(CernibundusState *st, int command_tokens) {
    if (command_tokens < 0 || command_tokens > CERNO_MAX_COMMAND_TOKENS || st->tokens_seen != 0) return -1;
    st->command_tokens = command_tokens;
    return 0;
}
static float cmd_attn_dot(const float *a, const float *b) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < CMD_ATTN_HEAD_DIM; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    return hsum256_ps(acc);
}

static void cmd_attn_write(const CmdAttnWeights *w, CernibundusState *st, const float *x, int slot) {
    float h[D_MODEL], kv[2 * D_MODEL];
    rmsnorm_f32(h, x, w->norm_w, D_MODEL);
    matvec_exec(kv, &w->kv, h);
    for (int head = 0; head < CMD_ATTN_HEADS; ++head) {
        const int at = head * CMD_ATTN_HEAD_DIM;
        rmsnorm_f32(st->cmd_k[slot] + at, kv + at, w->k_norm_w, CMD_ATTN_HEAD_DIM);
    }
    memcpy(st->cmd_v[slot], kv + D_MODEL, D_MODEL * sizeof(float));
}

static void cmd_attn_read_vec_scores(
    const CmdAttnWeights *w,
    const CernibundusState *st,
    const float *q_raw,
    float *mixed
) {
    const int count = st->command_tokens;
    float q[D_MODEL];
    float p[CERNO_MAX_COMMAND_TOKENS];
    for (int head = 0; head < CMD_ATTN_HEADS; ++head) {
        const int at = head * CMD_ATTN_HEAD_DIM;
        rmsnorm_f32(q + at, q_raw + at, w->q_norm_w, CMD_ATTN_HEAD_DIM);
        const float qks = w->qk_scale[head];
        float top = -INFINITY;
        int j = 0;
        const float *qh = q + at;
        __m256 q0 = _mm256_loadu_ps(qh + 0);
        __m256 q1 = _mm256_loadu_ps(qh + 8);
        __m256 q2 = _mm256_loadu_ps(qh + 16);
        __m256 q3 = _mm256_loadu_ps(qh + 24);
        __m256 q4 = _mm256_loadu_ps(qh + 32);
        __m256 q5 = _mm256_loadu_ps(qh + 40);
        for (; j + 3 < count; j += 4) {
            const float *k0 = st->cmd_k[j + 0] + at;
            const float *k1 = st->cmd_k[j + 1] + at;
            const float *k2 = st->cmd_k[j + 2] + at;
            const float *k3 = st->cmd_k[j + 3] + at;
            __m256 d0 = _mm256_mul_ps(q0, _mm256_loadu_ps(k0 + 0));
            __m256 d1 = _mm256_mul_ps(q0, _mm256_loadu_ps(k1 + 0));
            __m256 d2 = _mm256_mul_ps(q0, _mm256_loadu_ps(k2 + 0));
            __m256 d3 = _mm256_mul_ps(q0, _mm256_loadu_ps(k3 + 0));
            d0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k0 + 8), d0);
            d1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k1 + 8), d1);
            d2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k2 + 8), d2);
            d3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k3 + 8), d3);
            d0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(k0 + 16), d0);
            d1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(k1 + 16), d1);
            d2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(k2 + 16), d2);
            d3 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(k3 + 16), d3);
            d0 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(k0 + 24), d0);
            d1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(k1 + 24), d1);
            d2 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(k2 + 24), d2);
            d3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(k3 + 24), d3);
            d0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(k0 + 32), d0);
            d1 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(k1 + 32), d1);
            d2 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(k2 + 32), d2);
            d3 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(k3 + 32), d3);
            d0 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(k0 + 40), d0);
            d1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(k1 + 40), d1);
            d2 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(k2 + 40), d2);
            d3 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(k3 + 40), d3);
            float s0 = hsum256_ps(d0) * qks;
            float s1 = hsum256_ps(d1) * qks;
            float s2 = hsum256_ps(d2) * qks;
            float s3 = hsum256_ps(d3) * qks;
            p[j + 0] = s0; if (s0 > top) top = s0;
            p[j + 1] = s1; if (s1 > top) top = s1;
            p[j + 2] = s2; if (s2 > top) top = s2;
            p[j + 3] = s3; if (s3 > top) top = s3;
        }
        for (; j < count; ++j) {
            float s = cmd_attn_dot(qh, st->cmd_k[j] + at) * qks;
            p[j] = s;
            if (s > top) top = s;
        }
        __m256 top_v = _mm256_set1_ps(top);
        __m256 sum_v = _mm256_setzero_ps();
        j = 0;
        for (; j + 7 < count; j += 8) {
            __m256 ev = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(p + j), top_v));
            _mm256_storeu_ps(p + j, ev);
            sum_v = _mm256_add_ps(sum_v, ev);
        }
        float sum = hsum256_ps(sum_v);
        for (; j < count; ++j) {
            p[j] = expf(p[j] - top);
            sum += p[j];
        }
        const float inv_sum = 1.0f / sum;
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps(), m2 = _mm256_setzero_ps();
        __m256 m3 = _mm256_setzero_ps(), m4 = _mm256_setzero_ps(), m5 = _mm256_setzero_ps();
        for (j = 0; j < count; ++j) {
            __m256 wv = _mm256_set1_ps(p[j] * inv_sum);
            const float *v = st->cmd_v[j] + at;
            m0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + 0), m0);
            m1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + 8), m1);
            m2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + 16), m2);
            m3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + 24), m3);
            m4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + 32), m4);
            m5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + 40), m5);
        }
        _mm256_storeu_ps(mixed + at + 0, m0);
        _mm256_storeu_ps(mixed + at + 8, m1);
        _mm256_storeu_ps(mixed + at + 16, m2);
        _mm256_storeu_ps(mixed + at + 24, m3);
        _mm256_storeu_ps(mixed + at + 32, m4);
        _mm256_storeu_ps(mixed + at + 40, m5);
    }
}

static void cmd_attn_read(const CmdAttnWeights *w, const CernibundusState *st, float *x) {
    float h[D_MODEL], q_raw[D_MODEL], mixed[D_MODEL], out[D_MODEL];
    rmsnorm_f32(h, x, w->norm_w, D_MODEL);
    matvec_exec(q_raw, &w->q, h);
    cmd_attn_read_vec_scores(w, st, q_raw, mixed);
    matvec_exec(out, &w->o_proj, mixed);
    for (int i = 0; i < D_MODEL; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(out + i)));
    }
}

static void cmd_attn_chunk(
    const CernibundusModel *model,
    CernibundusState *st,
    float *x_chunk,
    int c_len,
    uint64_t base_pos
) {
    if (!model->cmd_attn.present || st->command_tokens <= 0 || c_len <= 0) return;
    const uint64_t read_start = CMD_ATTN_FRAME + (uint64_t)st->command_tokens;
    int t = 0;
    while (t < c_len && base_pos + (uint64_t)t < read_start) {
        cmd_attn_step(model, st, x_chunk + (size_t)t * D_MODEL, base_pos + (uint64_t)t);
        ++t;
    }
    const int n_read = c_len - t;
    if (n_read <= 0) return;
    if (n_read == 1) {
        cmd_attn_read(&model->cmd_attn, st, x_chunk + (size_t)t * D_MODEL);
        return;
    }
    const CmdAttnWeights *w = &model->cmd_attn;
    CernibundusWorkspace *ws = model->ws;
    float *xr = x_chunk + (size_t)t * D_MODEL;
    for (int k = 0; k < n_read; ++k) {
        rmsnorm_f32(ws->h_in + (size_t)k * D_MODEL, xr + (size_t)k * D_MODEL, w->norm_w, D_MODEL);
    }
    matchunk_exec(ws->h_conv, &w->q, ws->h_in, n_read);
    for (int k = 0; k < n_read; ++k) {
        cmd_attn_read_vec_scores(w, st, ws->h_conv + (size_t)k * D_MODEL, ws->gated + (size_t)k * D_MODEL);
    }
    matchunk_exec(ws->o_buf, &w->o_proj, ws->gated, n_read);
    for (int i = 0; i < n_read * D_MODEL; i += 8) {
        _mm256_storeu_ps(xr + i, _mm256_add_ps(_mm256_loadu_ps(xr + i), _mm256_loadu_ps(ws->o_buf + i)));
    }
}

/* Stepping paths (token and chunk): write a slot at a command position, read at an output position. */
static void cmd_attn_step(const CernibundusModel *model, CernibundusState *st, float *x, uint64_t position) {
    if (!model->cmd_attn.present || st->command_tokens <= 0 || position < CMD_ATTN_FRAME) return;
    const uint64_t end = CMD_ATTN_FRAME + (uint64_t)st->command_tokens;
    if (position < end) cmd_attn_write(&model->cmd_attn, st, x, (int)(position - CMD_ATTN_FRAME));
    else cmd_attn_read(&model->cmd_attn, st, x);
}

/* Probe path: reads only; never writes the memory. At a command position x is unchanged, as in a step. */
static void cmd_attn_probe(const CernibundusModel *model, const CernibundusState *st, float *x, uint64_t position) {
    if (!model->cmd_attn.present || st->command_tokens <= 0) return;
    if (position >= CMD_ATTN_FRAME + (uint64_t)st->command_tokens) cmd_attn_read(&model->cmd_attn, st, x);
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif
