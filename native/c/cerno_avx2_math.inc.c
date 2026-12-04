/* AVX2/FMA polynomial activations, RMSNorm, and L1-pinned INT8/FP32 GEMV/GEMM kernels. */

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

static inline __m256 exp256_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-87.336544750402f);
    x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693145751953125f);
    const __m256 c2 = _mm256_set1_ps(1.428606765330187045e-6f);

    __m256 z = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(z, c2, _mm256_fnmadd_ps(z, c1, x));

    const __m256 p6 = _mm256_set1_ps(1.0f / 720.0f);
    const __m256 p5 = _mm256_set1_ps(1.0f / 120.0f);
    const __m256 p4 = _mm256_set1_ps(1.0f / 24.0f);
    const __m256 p3 = _mm256_set1_ps(1.0f / 6.0f);
    const __m256 p2 = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 poly = _mm256_fmadd_ps(p6, r, p5);
    poly = _mm256_fmadd_ps(poly, r, p4);
    poly = _mm256_fmadd_ps(poly, r, p3);
    poly = _mm256_fmadd_ps(poly, r, p2);
    poly = _mm256_fmadd_ps(poly, r, one);
    poly = _mm256_fmadd_ps(poly, r, one);

    __m256i zi = _mm256_cvtps_epi32(z);
    __m256i pow2_bits = _mm256_slli_epi32(_mm256_add_epi32(zi, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(pow2_bits));
}

static inline __m256 sigmoid256_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    return _mm256_div_ps(one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(zero, x))));
}

static inline __m256 silu256_ps(__m256 x) {
    return _mm256_mul_ps(x, sigmoid256_ps(x));
}

static inline __m256 tanh256_ps(__m256 x) {
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_fmsub_ps(two, sigmoid256_ps(_mm256_mul_ps(two, x)), one);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

static inline void rmsnorm_f32(float * restrict out, const float * restrict x, const float * restrict w, int dim) {
    __m256 sum_v = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        sum_v = _mm256_fmadd_ps(xv, xv, sum_v);
    }
    float mean_sq = hsum256_ps(sum_v) / (float)dim;
    float inv_rms = 1.0f / sqrtf(mean_sq + 1e-6f);
    __m256 scale_v = _mm256_set1_ps(inv_rms);

    for (int i = 0; i < dim; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(xv, scale_v), wv));
    }
}

static inline void rmsnorm_unit_f32(float * restrict out, const float * restrict x, int dim) {
    __m256 sum_v = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        sum_v = _mm256_fmadd_ps(xv, xv, sum_v);
    }
    float mean_sq = hsum256_ps(sum_v) / (float)dim;
    float inv_rms = 1.0f / sqrtf(mean_sq + 1e-6f);
    __m256 scale_v = _mm256_set1_ps(inv_rms);
    for (int i = 0; i < dim; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), scale_v));
    }
}

static void matvec_exec(float * restrict out, const LinearWeight * restrict lw, const float * restrict x) {
    if (lw->w_pack) {
        matvec_exec_packed(out, lw, x);
        return;
    }
    const int rows = lw->rows;
    const int cols = lw->cols;

    if (!lw->is_int8) {
        const float * restrict w = lw->w_fp32;
        int r = 0;
        for (; r + 3 < rows; r += 4) {
            const float *w0 = w + (size_t)(r + 0) * cols;
            const float *w1 = w + (size_t)(r + 1) * cols;
            const float *w2 = w + (size_t)(r + 2) * cols;
            const float *w3 = w + (size_t)(r + 3) * cols;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (int c = 0; c < cols; c += 8) {
                __m256 xv = _mm256_loadu_ps(x + c);
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, acc3);
            }
            out[r + 0] = hsum256_ps(acc0);
            out[r + 1] = hsum256_ps(acc1);
            out[r + 2] = hsum256_ps(acc2);
            out[r + 3] = hsum256_ps(acc3);
        }
        for (; r < rows; ++r) {
            const float *wr = w + (size_t)r * cols;
            __m256 acc = _mm256_setzero_ps();
            for (int c = 0; c < cols; c += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), acc);
            }
            out[r] = hsum256_ps(acc);
        }
        return;
    }

    const int8_t * restrict wq = lw->w_int8;
    const float * restrict scales = lw->scales;
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        const int8_t *w0 = wq + (size_t)(r + 0) * cols;
        const int8_t *w1 = wq + (size_t)(r + 1) * cols;
        const int8_t *w2 = wq + (size_t)(r + 2) * cols;
        const int8_t *w3 = wq + (size_t)(r + 3) * cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int c = 0; c < cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x + c);
            __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w0 + c))));
            __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w1 + c))));
            __m256 wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w2 + c))));
            __m256 wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w3 + c))));
            acc0 = _mm256_fmadd_ps(wf0, xv, acc0);
            acc1 = _mm256_fmadd_ps(wf1, xv, acc1);
            acc2 = _mm256_fmadd_ps(wf2, xv, acc2);
            acc3 = _mm256_fmadd_ps(wf3, xv, acc3);
        }
        out[r + 0] = hsum256_ps(acc0) * scales[r + 0];
        out[r + 1] = hsum256_ps(acc1) * scales[r + 1];
        out[r + 2] = hsum256_ps(acc2) * scales[r + 2];
        out[r + 3] = hsum256_ps(acc3) * scales[r + 3];
    }
    for (; r < rows; ++r) {
        const int8_t *wr = wq + (size_t)r * cols;
        __m256 acc = _mm256_setzero_ps();
        for (int c = 0; c < cols; c += 8) {
            __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wr + c))));
            acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + c), acc);
        }
        out[r] = hsum256_ps(acc) * scales[r];
    }
}

static void matchunk_exec(
    float * restrict out,
    const LinearWeight * restrict lw,
    const float * restrict x,
    int seq_len
) {
    if (seq_len == 1) {
        matvec_exec(out, lw, x);
        return;
    }
    if (lw->w_pack) {
        matchunk_exec_packed(out, lw, x, seq_len);
        return;
    }
    const int rows = lw->rows;
    const int cols = lw->cols;

    float w_buf[3][2 * D_FF];

    int r = 0;
    for (; r + 2 < rows; r += 3) {
        const float *w0;
        const float *w1;
        const float *w2;
        float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f;

        if (!lw->is_int8) {
            w0 = lw->w_fp32 + (size_t)(r + 0) * cols;
            w1 = lw->w_fp32 + (size_t)(r + 1) * cols;
            w2 = lw->w_fp32 + (size_t)(r + 2) * cols;
        } else {
            s0 = lw->scales[r + 0];
            s1 = lw->scales[r + 1];
            s2 = lw->scales[r + 2];
            const int8_t *q0 = lw->w_int8 + (size_t)(r + 0) * cols;
            const int8_t *q1 = lw->w_int8 + (size_t)(r + 1) * cols;
            const int8_t *q2 = lw->w_int8 + (size_t)(r + 2) * cols;
            for (int c = 0; c < cols; c += 16) {
                __m128i rq0 = _mm_loadu_si128((const __m128i *)(q0 + c));
                _mm256_storeu_ps(w_buf[0] + c, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rq0)));
                _mm256_storeu_ps(w_buf[0] + c + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(rq0, 8))));

                __m128i rq1 = _mm_loadu_si128((const __m128i *)(q1 + c));
                _mm256_storeu_ps(w_buf[1] + c, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rq1)));
                _mm256_storeu_ps(w_buf[1] + c + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(rq1, 8))));

                __m128i rq2 = _mm_loadu_si128((const __m128i *)(q2 + c));
                _mm256_storeu_ps(w_buf[2] + c, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(rq2)));
                _mm256_storeu_ps(w_buf[2] + c + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(rq2, 8))));
            }
            w0 = w_buf[0];
            w1 = w_buf[1];
            w2 = w_buf[2];
        }

        int t = 0;
        for (; t + 3 < seq_len; t += 4) {
            const float *x0 = x + (size_t)(t + 0) * cols;
            const float *x1 = x + (size_t)(t + 1) * cols;
            const float *x2 = x + (size_t)(t + 2) * cols;
            const float *x3 = x + (size_t)(t + 3) * cols;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
            for (int c = 0; c < cols; c += 8) {
                __m256 wv0 = _mm256_loadu_ps(w0 + c);
                __m256 wv1 = _mm256_loadu_ps(w1 + c);
                __m256 wv2 = _mm256_loadu_ps(w2 + c);

                __m256 xv0 = _mm256_loadu_ps(x0 + c);
                a00 = _mm256_fmadd_ps(wv0, xv0, a00);
                a10 = _mm256_fmadd_ps(wv1, xv0, a10);
                a20 = _mm256_fmadd_ps(wv2, xv0, a20);

                __m256 xv1 = _mm256_loadu_ps(x1 + c);
                a01 = _mm256_fmadd_ps(wv0, xv1, a01);
                a11 = _mm256_fmadd_ps(wv1, xv1, a11);
                a21 = _mm256_fmadd_ps(wv2, xv1, a21);

                __m256 xv2 = _mm256_loadu_ps(x2 + c);
                a02 = _mm256_fmadd_ps(wv0, xv2, a02);
                a12 = _mm256_fmadd_ps(wv1, xv2, a12);
                a22 = _mm256_fmadd_ps(wv2, xv2, a22);

                __m256 xv3 = _mm256_loadu_ps(x3 + c);
                a03 = _mm256_fmadd_ps(wv0, xv3, a03);
                a13 = _mm256_fmadd_ps(wv1, xv3, a13);
                a23 = _mm256_fmadd_ps(wv2, xv3, a23);
            }
            out[(size_t)(t + 0) * rows + (r + 0)] = hsum256_ps(a00) * s0;
            out[(size_t)(t + 1) * rows + (r + 0)] = hsum256_ps(a01) * s0;
            out[(size_t)(t + 2) * rows + (r + 0)] = hsum256_ps(a02) * s0;
            out[(size_t)(t + 3) * rows + (r + 0)] = hsum256_ps(a03) * s0;

            out[(size_t)(t + 0) * rows + (r + 1)] = hsum256_ps(a10) * s1;
            out[(size_t)(t + 1) * rows + (r + 1)] = hsum256_ps(a11) * s1;
            out[(size_t)(t + 2) * rows + (r + 1)] = hsum256_ps(a12) * s1;
            out[(size_t)(t + 3) * rows + (r + 1)] = hsum256_ps(a13) * s1;

            out[(size_t)(t + 0) * rows + (r + 2)] = hsum256_ps(a20) * s2;
            out[(size_t)(t + 1) * rows + (r + 2)] = hsum256_ps(a21) * s2;
            out[(size_t)(t + 2) * rows + (r + 2)] = hsum256_ps(a22) * s2;
            out[(size_t)(t + 3) * rows + (r + 2)] = hsum256_ps(a23) * s2;
        }
        for (; t < seq_len; ++t) {
            const float *xt = x + (size_t)t * cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            for (int c = 0; c < cols; c += 8) {
                __m256 xv = _mm256_loadu_ps(xt + c);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
            }
            out[(size_t)t * rows + (r + 0)] = hsum256_ps(a0) * s0;
            out[(size_t)t * rows + (r + 1)] = hsum256_ps(a1) * s1;
            out[(size_t)t * rows + (r + 2)] = hsum256_ps(a2) * s2;
        }
    }
    for (; r < rows; ++r) {
        for (int t = 0; t < seq_len; ++t) {
            const float *xt = x + (size_t)t * cols;
            __m256 acc = _mm256_setzero_ps();
            float sr = 1.0f;
            if (!lw->is_int8) {
                const float *wr = lw->w_fp32 + (size_t)r * cols;
                for (int c = 0; c < cols; c += 8) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(xt + c), acc);
                }
            } else {
                const int8_t *qr = lw->w_int8 + (size_t)r * cols;
                sr = lw->scales[r];
                for (int c = 0; c < cols; c += 8) {
                    __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qr + c))));
                    acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xt + c), acc);
                }
            }
            out[(size_t)t * rows + r] = hsum256_ps(acc) * sr;
        }
    }
}

/* Defined in command_attention.inc.c (included after the loader helpers). */
static void cmd_attn_step(const CernibundusModel *model, CernibundusState *st, float *x, uint64_t position);
static void cmd_attn_chunk(const CernibundusModel *model, CernibundusState *st, float *x_chunk, int c_len, uint64_t base_pos);
static void cmd_attn_probe(const CernibundusModel *model, const CernibundusState *st, float *x, uint64_t position);

/* Also clears the command memory and sets the command length to 0 (attention off). */

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif
