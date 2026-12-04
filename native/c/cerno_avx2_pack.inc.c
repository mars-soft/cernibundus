/* Load-time N-packed FP32 linear weight expansion and 6x16 register-blocked AVX2 FMA kernel. */

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

static size_t cerno_linear_packed_floats(const LinearWeight *lw) {
    if (!lw || lw->rows <= 0 || lw->cols <= 0 || (lw->rows % 16) != 0) return 0;
    return (size_t)lw->rows * (size_t)lw->cols;
}

static float *cerno_pack_linear_into(LinearWeight *lw, float *dst) {
    if (!lw || !dst || lw->rows <= 0 || lw->cols <= 0 || (lw->rows % 16) != 0) {
        if (lw) lw->w_pack = NULL;
        return dst;
    }
    const int rows = lw->rows;
    const int cols = lw->cols;
    const int n_blocks = rows / 16;
    lw->w_pack = dst;
    for (int rb = 0; rb < n_blocks; ++rb) {
        const int r0 = rb * 16;
        float *blk = dst + (size_t)rb * (size_t)cols * 16u;
        if (!lw->is_int8) {
            for (int j = 0; j < 16; ++j) {
                const float *src = lw->w_fp32 + (size_t)(r0 + j) * (size_t)cols;
                for (int c = 0; c < cols; ++c) {
                    blk[(size_t)c * 16u + (size_t)j] = src[c];
                }
            }
        } else {
            for (int j = 0; j < 16; ++j) {
                const int8_t *src = lw->w_int8 + (size_t)(r0 + j) * (size_t)cols;
                const float sc = lw->scales[r0 + j];
                for (int c = 0; c < cols; ++c) {
                    blk[(size_t)c * 16u + (size_t)j] = (float)src[c] * sc;
                }
            }
        }
    }
    return dst + (size_t)rows * (size_t)cols;
}

static int cerno_pack_model_weights(CernibundusModel *m) {
    size_t total = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        total += cerno_linear_packed_floats(&m->layers[l].rec_proj);
        total += cerno_linear_packed_floats(&m->layers[l].o_proj);
        total += cerno_linear_packed_floats(&m->layers[l].gate_up);
        total += cerno_linear_packed_floats(&m->layers[l].down);
    }
    total += cerno_linear_packed_floats(&m->pooler.gv_proj);
    total += cerno_linear_packed_floats(&m->pooler.mix_proj);
    if (m->cmd_attn.present) {
        total += cerno_linear_packed_floats(&m->cmd_attn.q);
        total += cerno_linear_packed_floats(&m->cmd_attn.kv);
        total += cerno_linear_packed_floats(&m->cmd_attn.o_proj);
    }
    if (total == 0) return 0;
    size_t bytes = ((total * sizeof(float)) + 63u) & ~(size_t)63u;
    float *arena = (float *)aligned_alloc(64, bytes);
    if (!arena) return -1;
    m->packed_arena = arena;
    float *cur = arena;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        cur = cerno_pack_linear_into(&m->layers[l].rec_proj, cur);
        cur = cerno_pack_linear_into(&m->layers[l].o_proj, cur);
        cur = cerno_pack_linear_into(&m->layers[l].gate_up, cur);
        cur = cerno_pack_linear_into(&m->layers[l].down, cur);
    }
    cur = cerno_pack_linear_into(&m->pooler.gv_proj, cur);
    cur = cerno_pack_linear_into(&m->pooler.mix_proj, cur);
    if (m->cmd_attn.present) {
        cur = cerno_pack_linear_into(&m->cmd_attn.q, cur);
        cur = cerno_pack_linear_into(&m->cmd_attn.kv, cur);
        cur = cerno_pack_linear_into(&m->cmd_attn.o_proj, cur);
    }
    return 0;
}

static void matvec_exec_packed(float * restrict out, const LinearWeight * restrict lw, const float * restrict x) {
    const int rows = lw->rows;
    const int cols = lw->cols;
    const int n_blocks = rows / 16;
    const float * restrict wp_base = lw->w_pack;

    for (int rb = 0; rb < n_blocks; ++rb) {
        const float * restrict wp = wp_base + (size_t)rb * (size_t)cols * 16u;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        for (int c = 0; c < cols; ++c) {
            __m256 xv = _mm256_broadcast_ss(x + c);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(wp), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(wp + 8), xv, a1);
            wp += 16;
        }
        _mm256_storeu_ps(out + (size_t)rb * 16u, a0);
        _mm256_storeu_ps(out + (size_t)rb * 16u + 8u, a1);
    }
}

static void matchunk_exec_packed(
    float * restrict out,
    const LinearWeight * restrict lw,
    const float * restrict x,
    int seq_len
) {
    const int rows = lw->rows;
    const int cols = lw->cols;
    const int n_blocks = rows / 16;
    const float * restrict wp_base = lw->w_pack;

    for (int rb = 0; rb < n_blocks; ++rb) {
        const int r_base = rb * 16;
        const float * restrict wp_rb = wp_base + (size_t)rb * (size_t)cols * 16u;
        int t = 0;
        for (; t + 5 < seq_len; t += 6) {
            const float * restrict x0 = x + (size_t)(t + 0) * (size_t)cols;
            const float * restrict x1 = x + (size_t)(t + 1) * (size_t)cols;
            const float * restrict x2 = x + (size_t)(t + 2) * (size_t)cols;
            const float * restrict x3 = x + (size_t)(t + 3) * (size_t)cols;
            const float * restrict x4 = x + (size_t)(t + 4) * (size_t)cols;
            const float * restrict x5 = x + (size_t)(t + 5) * (size_t)cols;
            const float * restrict wp = wp_rb;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            __m256 a40 = _mm256_setzero_ps(), a41 = _mm256_setzero_ps();
            __m256 a50 = _mm256_setzero_ps(), a51 = _mm256_setzero_ps();
            for (int c = 0; c < cols; ++c) {
                __m256 w0 = _mm256_load_ps(wp);
                __m256 w1 = _mm256_load_ps(wp + 8);
                wp += 16;
                __m256 v0 = _mm256_broadcast_ss(x0 + c);
                a00 = _mm256_fmadd_ps(w0, v0, a00);
                a01 = _mm256_fmadd_ps(w1, v0, a01);
                __m256 v1 = _mm256_broadcast_ss(x1 + c);
                a10 = _mm256_fmadd_ps(w0, v1, a10);
                a11 = _mm256_fmadd_ps(w1, v1, a11);
                __m256 v2 = _mm256_broadcast_ss(x2 + c);
                a20 = _mm256_fmadd_ps(w0, v2, a20);
                a21 = _mm256_fmadd_ps(w1, v2, a21);
                __m256 v3 = _mm256_broadcast_ss(x3 + c);
                a30 = _mm256_fmadd_ps(w0, v3, a30);
                a31 = _mm256_fmadd_ps(w1, v3, a31);
                __m256 v4 = _mm256_broadcast_ss(x4 + c);
                a40 = _mm256_fmadd_ps(w0, v4, a40);
                a41 = _mm256_fmadd_ps(w1, v4, a41);
                __m256 v5 = _mm256_broadcast_ss(x5 + c);
                a50 = _mm256_fmadd_ps(w0, v5, a50);
                a51 = _mm256_fmadd_ps(w1, v5, a51);
            }
            _mm256_storeu_ps(out + (size_t)(t + 0) * (size_t)rows + r_base, a00);
            _mm256_storeu_ps(out + (size_t)(t + 0) * (size_t)rows + r_base + 8, a01);
            _mm256_storeu_ps(out + (size_t)(t + 1) * (size_t)rows + r_base, a10);
            _mm256_storeu_ps(out + (size_t)(t + 1) * (size_t)rows + r_base + 8, a11);
            _mm256_storeu_ps(out + (size_t)(t + 2) * (size_t)rows + r_base, a20);
            _mm256_storeu_ps(out + (size_t)(t + 2) * (size_t)rows + r_base + 8, a21);
            _mm256_storeu_ps(out + (size_t)(t + 3) * (size_t)rows + r_base, a30);
            _mm256_storeu_ps(out + (size_t)(t + 3) * (size_t)rows + r_base + 8, a31);
            _mm256_storeu_ps(out + (size_t)(t + 4) * (size_t)rows + r_base, a40);
            _mm256_storeu_ps(out + (size_t)(t + 4) * (size_t)rows + r_base + 8, a41);
            _mm256_storeu_ps(out + (size_t)(t + 5) * (size_t)rows + r_base, a50);
            _mm256_storeu_ps(out + (size_t)(t + 5) * (size_t)rows + r_base + 8, a51);
        }
        for (; t + 2 < seq_len; t += 3) {
            const float * restrict x0 = x + (size_t)(t + 0) * (size_t)cols;
            const float * restrict x1 = x + (size_t)(t + 1) * (size_t)cols;
            const float * restrict x2 = x + (size_t)(t + 2) * (size_t)cols;
            const float * restrict wp = wp_rb;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            for (int c = 0; c < cols; ++c) {
                __m256 w0 = _mm256_load_ps(wp);
                __m256 w1 = _mm256_load_ps(wp + 8);
                wp += 16;
                __m256 v0 = _mm256_broadcast_ss(x0 + c);
                a00 = _mm256_fmadd_ps(w0, v0, a00);
                a01 = _mm256_fmadd_ps(w1, v0, a01);
                __m256 v1 = _mm256_broadcast_ss(x1 + c);
                a10 = _mm256_fmadd_ps(w0, v1, a10);
                a11 = _mm256_fmadd_ps(w1, v1, a11);
                __m256 v2 = _mm256_broadcast_ss(x2 + c);
                a20 = _mm256_fmadd_ps(w0, v2, a20);
                a21 = _mm256_fmadd_ps(w1, v2, a21);
            }
            _mm256_storeu_ps(out + (size_t)(t + 0) * (size_t)rows + r_base, a00);
            _mm256_storeu_ps(out + (size_t)(t + 0) * (size_t)rows + r_base + 8, a01);
            _mm256_storeu_ps(out + (size_t)(t + 1) * (size_t)rows + r_base, a10);
            _mm256_storeu_ps(out + (size_t)(t + 1) * (size_t)rows + r_base + 8, a11);
            _mm256_storeu_ps(out + (size_t)(t + 2) * (size_t)rows + r_base, a20);
            _mm256_storeu_ps(out + (size_t)(t + 2) * (size_t)rows + r_base + 8, a21);
        }
        for (; t < seq_len; ++t) {
            const float * restrict xt = x + (size_t)t * (size_t)cols;
            const float * restrict wp = wp_rb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int c = 0; c < cols; ++c) {
                __m256 xv = _mm256_broadcast_ss(xt + c);
                a0 = _mm256_fmadd_ps(_mm256_load_ps(wp), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_load_ps(wp + 8), xv, a1);
                wp += 16;
            }
            _mm256_storeu_ps(out + (size_t)t * (size_t)rows + r_base, a0);
            _mm256_storeu_ps(out + (size_t)t * (size_t)rows + r_base + 8, a1);
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif
