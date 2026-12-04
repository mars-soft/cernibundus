/* O(1) CernibundusSSM trunk stepping, cerno head bank evaluator, and non-mutating probe. */

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

void cerno_reset_state(CernibundusState *st) {
    /* Zero recurrent trunk state + tokens_seen + command_tokens; cmd_k/cmd_v slots are written before any read. */
    memset(st, 0, offsetof(CernibundusState, cmd_k));
}

void cerno_step_trunk_token(const CernibundusModel *model, CernibundusState *st, uint16_t token_id) {
    if (token_id >= VOCAB_SIZE) {
        fprintf(stderr, "Invalid token_id %u >= %d\n", (unsigned)token_id, VOCAB_SIZE);
        exit(1);
    }
    float x[D_MODEL];
    memcpy(x, model->embed[token_id], sizeof(x));

    const __m256 one_v = _mm256_set1_ps(1.0f);

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const LayerWeights *lyr = &model->layers[l];
        const int d = (int)lyr->dilation;
        const int cache_base = LAYER_CONV_OFFSET[l];
        const int cache_len = LAYER_CONV_LEN[l];
        const int rpos = st->ring_pos[l];

        float h_in[D_MODEL];
        rmsnorm_f32(h_in, x, lyr->norm1_w, D_MODEL);

        const float *c0 = st->conv_cache[cache_base + rpos];
        const float *c1 = st->conv_cache[cache_base + ((rpos + d) % cache_len)];
        const float *c2 = st->conv_cache[cache_base + ((rpos + 2 * d) % cache_len)];

        float h_conv[D_MODEL];
        for (int i = 0; i < D_MODEL; i += 8) {
            __m256 v = _mm256_loadu_ps(lyr->conv_b + i);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(c0 + i), _mm256_loadu_ps(lyr->conv_w[0] + i), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(c1 + i), _mm256_loadu_ps(lyr->conv_w[1] + i), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(c2 + i), _mm256_loadu_ps(lyr->conv_w[2] + i), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(h_in + i), _mm256_loadu_ps(lyr->conv_w[3] + i), v);
            _mm256_storeu_ps(h_conv + i, silu256_ps(v));
        }

        memcpy(st->conv_cache[cache_base + rpos], h_in, sizeof(h_in));
        st->ring_pos[l] = (rpos + 1) % cache_len;

        float rec_out[3 * D_MODEL];
        matvec_exec(rec_out, &lyr->rec_proj, h_conv);

        float gated[D_MODEL];
        float *rec_st = st->rec_state[l];
        for (int i = 0; i < D_MODEL; i += 8) {
            __m256 u = tanh256_ps(_mm256_loadu_ps(rec_out + i));
            __m256 a = sigmoid256_ps(_mm256_add_ps(_mm256_loadu_ps(rec_out + D_MODEL + i), _mm256_loadu_ps(lyr->forget_b + i)));
            __m256 h_prev = _mm256_loadu_ps(rec_st + i);
            __m256 h_new = _mm256_fmadd_ps(a, h_prev, _mm256_mul_ps(_mm256_sub_ps(one_v, a), u));
            _mm256_storeu_ps(rec_st + i, h_new);
            __m256 o_gate = silu256_ps(_mm256_loadu_ps(rec_out + 2 * D_MODEL + i));
            _mm256_storeu_ps(gated + i, _mm256_mul_ps(h_new, o_gate));
        }

        float o_buf[D_MODEL];
        matvec_exec(o_buf, &lyr->o_proj, gated);
        for (int i = 0; i < D_MODEL; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(o_buf + i)));
        }

        float h_norm2[D_MODEL];
        rmsnorm_f32(h_norm2, x, lyr->norm2_w, D_MODEL);
        float gu[2 * D_FF];
        matvec_exec(gu, &lyr->gate_up, h_norm2);
        float ffn_mid[D_FF];
        for (int i = 0; i < D_FF; i += 8) {
            __m256 g = silu256_ps(_mm256_loadu_ps(gu + i));
            _mm256_storeu_ps(ffn_mid + i, _mm256_mul_ps(g, _mm256_loadu_ps(gu + D_FF + i)));
        }
        float ffn_out[D_MODEL];
        matvec_exec(ffn_out, &lyr->down, ffn_mid);
        for (int i = 0; i < D_MODEL; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(ffn_out + i)));
        }
        if (l == CMD_ATTN_AFTER_LAYER) cmd_attn_step(model, st, x, st->tokens_seen);
    }

    const PoolerWeights *pl = &model->pooler;
    float p_in[D_MODEL];
    rmsnorm_f32(p_in, x, pl->norm_in_w, D_MODEL);
    float gv[2 * D_MODEL];
    matvec_exec(gv, &pl->gv_proj, p_in);
    for (int i = 0; i < D_MODEL; i += 8) {
        __m256 a = sigmoid256_ps(_mm256_add_ps(_mm256_loadu_ps(gv + i), _mm256_loadu_ps(pl->retain_b + i)));
        __m256 v = silu256_ps(_mm256_loadu_ps(gv + D_MODEL + i));
        __m256 ps = _mm256_loadu_ps(st->pool_state + i);
        _mm256_storeu_ps(st->pool_state + i, _mm256_fmadd_ps(a, ps, _mm256_mul_ps(_mm256_sub_ps(one_v, a), v)));
        _mm256_storeu_ps(st->last_x + i, _mm256_loadu_ps(x + i));
    }
    st->tokens_seen++;
}

void cerno_step_trunk_chunk(const CernibundusModel *model, CernibundusState *st, const uint16_t *tokens, int len) {
    if (len <= 0) return;
    if (len == 1) {
        cerno_step_trunk_token(model, st, tokens[0]);
        return;
    }
    CernibundusWorkspace *ws = model->ws;
    const __m256 one_v = _mm256_set1_ps(1.0f);
    int pos = 0;

    while (pos < len) {
        int c_len = (len - pos > MAX_CHUNK) ? MAX_CHUNK : (len - pos);
        for (int t = 0; t < c_len; ++t) {
            uint16_t tid = tokens[pos + t];
            if (tid >= VOCAB_SIZE) {
                fprintf(stderr, "Invalid token_id %u >= %d\n", (unsigned)tid, VOCAB_SIZE);
                exit(1);
            }
            memcpy(ws->x + (size_t)t * D_MODEL, model->embed[tid], D_MODEL * sizeof(float));
        }

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const LayerWeights *lyr = &model->layers[l];
            const int d = (int)lyr->dilation;
            const int cache_base = LAYER_CONV_OFFSET[l];
            const int cache_len = LAYER_CONV_LEN[l];
            int rpos = st->ring_pos[l];

            for (int t = 0; t < c_len; ++t) {
                float *ht = ws->h_in + (size_t)t * D_MODEL;
                rmsnorm_f32(ht, ws->x + (size_t)t * D_MODEL, lyr->norm1_w, D_MODEL);

                const float *c0 = st->conv_cache[cache_base + rpos];
                const float *c1 = st->conv_cache[cache_base + ((rpos + d) % cache_len)];
                const float *c2 = st->conv_cache[cache_base + ((rpos + 2 * d) % cache_len)];
                float *hct = ws->h_conv + (size_t)t * D_MODEL;
                for (int i = 0; i < D_MODEL; i += 8) {
                    __m256 v = _mm256_loadu_ps(lyr->conv_b + i);
                    v = _mm256_fmadd_ps(_mm256_loadu_ps(c0 + i), _mm256_loadu_ps(lyr->conv_w[0] + i), v);
                    v = _mm256_fmadd_ps(_mm256_loadu_ps(c1 + i), _mm256_loadu_ps(lyr->conv_w[1] + i), v);
                    v = _mm256_fmadd_ps(_mm256_loadu_ps(c2 + i), _mm256_loadu_ps(lyr->conv_w[2] + i), v);
                    v = _mm256_fmadd_ps(_mm256_loadu_ps(ht + i), _mm256_loadu_ps(lyr->conv_w[3] + i), v);
                    _mm256_storeu_ps(hct + i, silu256_ps(v));
                }
                memcpy(st->conv_cache[cache_base + rpos], ht, D_MODEL * sizeof(float));
                rpos = (rpos + 1) % cache_len;
            }
            st->ring_pos[l] = rpos;

            matchunk_exec(ws->rec_out, &lyr->rec_proj, ws->h_conv, c_len);

            float *rec_st = st->rec_state[l];
            for (int t = 0; t < c_len; ++t) {
                const float *ro = ws->rec_out + (size_t)t * (3 * D_MODEL);
                float *gt = ws->gated + (size_t)t * D_MODEL;
                for (int i = 0; i < D_MODEL; i += 8) {
                    __m256 u = tanh256_ps(_mm256_loadu_ps(ro + i));
                    __m256 a = sigmoid256_ps(_mm256_add_ps(_mm256_loadu_ps(ro + D_MODEL + i), _mm256_loadu_ps(lyr->forget_b + i)));
                    __m256 h_prev = _mm256_loadu_ps(rec_st + i);
                    __m256 h_new = _mm256_fmadd_ps(a, h_prev, _mm256_mul_ps(_mm256_sub_ps(one_v, a), u));
                    _mm256_storeu_ps(rec_st + i, h_new);
                    __m256 o_gate = silu256_ps(_mm256_loadu_ps(ro + 2 * D_MODEL + i));
                    _mm256_storeu_ps(gt + i, _mm256_mul_ps(h_new, o_gate));
                }
            }

            matchunk_exec(ws->o_buf, &lyr->o_proj, ws->gated, c_len);
            for (int i = 0; i < c_len * D_MODEL; i += 8) {
                _mm256_storeu_ps(ws->x + i, _mm256_add_ps(_mm256_loadu_ps(ws->x + i), _mm256_loadu_ps(ws->o_buf + i)));
            }

            for (int t = 0; t < c_len; ++t) {
                rmsnorm_f32(ws->h_in + (size_t)t * D_MODEL, ws->x + (size_t)t * D_MODEL, lyr->norm2_w, D_MODEL);
            }
            matchunk_exec(ws->gu, &lyr->gate_up, ws->h_in, c_len);
            for (int t = 0; t < c_len; ++t) {
                const float *gut = ws->gu + (size_t)t * (2 * D_FF);
                float *fmt = ws->ffn_mid + (size_t)t * D_FF;
                for (int i = 0; i < D_FF; i += 8) {
                    __m256 g = silu256_ps(_mm256_loadu_ps(gut + i));
                    _mm256_storeu_ps(fmt + i, _mm256_mul_ps(g, _mm256_loadu_ps(gut + D_FF + i)));
                }
            }
            matchunk_exec(ws->o_buf, &lyr->down, ws->ffn_mid, c_len);
            for (int i = 0; i < c_len * D_MODEL; i += 8) {
                _mm256_storeu_ps(ws->x + i, _mm256_add_ps(_mm256_loadu_ps(ws->x + i), _mm256_loadu_ps(ws->o_buf + i)));
            }
            if (l == CMD_ATTN_AFTER_LAYER) {
                cmd_attn_chunk(model, st, ws->x, c_len, st->tokens_seen);
            }
        }

        const PoolerWeights *pl = &model->pooler;
        for (int t = 0; t < c_len; ++t) {
            rmsnorm_f32(ws->h_in + (size_t)t * D_MODEL, ws->x + (size_t)t * D_MODEL, pl->norm_in_w, D_MODEL);
        }
        matchunk_exec(ws->gu, &pl->gv_proj, ws->h_in, c_len);
        for (int t = 0; t < c_len; ++t) {
            const float *gvt = ws->gu + (size_t)t * (2 * D_MODEL);
            for (int i = 0; i < D_MODEL; i += 8) {
                __m256 a = sigmoid256_ps(_mm256_add_ps(_mm256_loadu_ps(gvt + i), _mm256_loadu_ps(pl->retain_b + i)));
                __m256 v = silu256_ps(_mm256_loadu_ps(gvt + D_MODEL + i));
                __m256 ps = _mm256_loadu_ps(st->pool_state + i);
                _mm256_storeu_ps(st->pool_state + i, _mm256_fmadd_ps(a, ps, _mm256_mul_ps(_mm256_sub_ps(one_v, a), v)));
            }
        }
        memcpy(st->last_x, ws->x + (size_t)(c_len - 1) * D_MODEL, D_MODEL * sizeof(float));
        st->tokens_seen += (uint64_t)c_len;
        pos += c_len;
    }
}

static void eval_cerno_bank_from_pair(
    const CernibundusModel *model,
    const float * restrict pool_state,
    const float * restrict last_x,
    const CernoWeights * restrict cerno_bank,
    int num_cernos,
    float * restrict out_logits
) {
    const PoolerWeights *pl = &model->pooler;
    float cat_px[2 * D_MODEL];
    memcpy(cat_px, pool_state, D_MODEL * sizeof(float));
    memcpy(cat_px + D_MODEL, last_x, D_MODEL * sizeof(float));

    float norm_cat[2 * D_MODEL];
    rmsnorm_f32(norm_cat, cat_px, pl->mix_norm_w, 2 * D_MODEL);

    float pooled[D_MODEL];
    matvec_exec(pooled, &pl->mix_proj, norm_cat);

    float pooled_unit[D_MODEL];
    rmsnorm_unit_f32(pooled_unit, pooled, D_MODEL);

    int offset = 0;
    for (int h = 0; h < num_cernos; ++h) {
        const CernoWeights *cw = &cerno_bank[h];
        float mid[CERNO_HIDDEN];
        for (int r = 0; r < CERNO_HIDDEN; r += 4) {
            const float *w0 = cw->fc1_w + (r + 0) * D_MODEL;
            const float *w1 = cw->fc1_w + (r + 1) * D_MODEL;
            const float *w2 = cw->fc1_w + (r + 2) * D_MODEL;
            const float *w3 = cw->fc1_w + (r + 3) * D_MODEL;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int c = 0; c < D_MODEL; c += 8) {
                __m256 xv = _mm256_loadu_ps(pooled_unit + c);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, a3);
            }
            mid[r + 0] = hsum256_ps(a0);
            mid[r + 1] = hsum256_ps(a1);
            mid[r + 2] = hsum256_ps(a2);
            mid[r + 3] = hsum256_ps(a3);
        }
        for (int r = 0; r < CERNO_HIDDEN; r += 8) {
            _mm256_storeu_ps(mid + r, silu256_ps(_mm256_loadu_ps(mid + r)));
        }

        for (uint32_t k = 0; k < cw->num_classes; ++k) {
            const float *wk = cw->fc2_w + k * CERNO_HIDDEN;
            __m256 acc = _mm256_setzero_ps();
            for (int c = 0; c < CERNO_HIDDEN; c += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(wk + c), _mm256_loadu_ps(mid + c), acc);
            }
            out_logits[offset + k] = hsum256_ps(acc) + cw->fc2_b[k];
        }
        offset += (int)cw->num_classes;
    }
}

void cerno_eval_cernos(const CernibundusModel *model, const CernibundusState *st, float * restrict out_logits) {
    eval_cerno_bank_from_pair(model, st->pool_state, st->last_x, model->cernos, NUM_CERNOS, out_logits);
}

void cerno_probe_token(const CernibundusModel *model, const CernibundusState *st, uint16_t token_id, float * restrict out_logits) {
    if (token_id >= VOCAB_SIZE) {
        fprintf(stderr, "Invalid probe token_id %u >= %d\n", (unsigned)token_id, VOCAB_SIZE);
        exit(1);
    }
    float x[D_MODEL];
    memcpy(x, model->embed[token_id], sizeof(x));
    const __m256 one_v = _mm256_set1_ps(1.0f);

    for (int l = 0; l < NUM_LAYERS; ++l) {
        const LayerWeights *lyr = &model->layers[l];
        const int d = (int)lyr->dilation;
        const int cache_base = LAYER_CONV_OFFSET[l];
        const int cache_len = LAYER_CONV_LEN[l];
        const int rpos = st->ring_pos[l];

        float h_in[D_MODEL];
        rmsnorm_f32(h_in, x, lyr->norm1_w, D_MODEL);

        const float *c0 = st->conv_cache[cache_base + rpos];
        const float *c1 = st->conv_cache[cache_base + ((rpos + d) % cache_len)];
        const float *c2 = st->conv_cache[cache_base + ((rpos + 2 * d) % cache_len)];

        float h_conv[D_MODEL];
        for (int i = 0; i < D_MODEL; i += 8) {
            __m256 v = _mm256_loadu_ps(lyr->conv_b + i);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(c0 + i), _mm256_loadu_ps(lyr->conv_w[0] + i), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(c1 + i), _mm256_loadu_ps(lyr->conv_w[1] + i), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(c2 + i), _mm256_loadu_ps(lyr->conv_w[2] + i), v);
            v = _mm256_fmadd_ps(_mm256_loadu_ps(h_in + i), _mm256_loadu_ps(lyr->conv_w[3] + i), v);
            _mm256_storeu_ps(h_conv + i, silu256_ps(v));
        }

        float rec_out[3 * D_MODEL];
        matvec_exec(rec_out, &lyr->rec_proj, h_conv);

        float gated[D_MODEL];
        const float *rec_st = st->rec_state[l];
        for (int i = 0; i < D_MODEL; i += 8) {
            __m256 u = tanh256_ps(_mm256_loadu_ps(rec_out + i));
            __m256 a = sigmoid256_ps(_mm256_add_ps(_mm256_loadu_ps(rec_out + D_MODEL + i), _mm256_loadu_ps(lyr->forget_b + i)));
            __m256 h_prev = _mm256_loadu_ps(rec_st + i);
            __m256 h_new = _mm256_fmadd_ps(a, h_prev, _mm256_mul_ps(_mm256_sub_ps(one_v, a), u));
            __m256 o_gate = silu256_ps(_mm256_loadu_ps(rec_out + 2 * D_MODEL + i));
            _mm256_storeu_ps(gated + i, _mm256_mul_ps(h_new, o_gate));
        }

        float o_buf[D_MODEL];
        matvec_exec(o_buf, &lyr->o_proj, gated);
        for (int i = 0; i < D_MODEL; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(o_buf + i)));
        }

        float h_norm2[D_MODEL];
        rmsnorm_f32(h_norm2, x, lyr->norm2_w, D_MODEL);
        float gu[2 * D_FF];
        matvec_exec(gu, &lyr->gate_up, h_norm2);
        float ffn_mid[D_FF];
        for (int i = 0; i < D_FF; i += 8) {
            __m256 g = silu256_ps(_mm256_loadu_ps(gu + i));
            _mm256_storeu_ps(ffn_mid + i, _mm256_mul_ps(g, _mm256_loadu_ps(gu + D_FF + i)));
        }
        float ffn_out[D_MODEL];
        matvec_exec(ffn_out, &lyr->down, ffn_mid);
        for (int i = 0; i < D_MODEL; i += 8) {
            _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(ffn_out + i)));
        }
        if (l == CMD_ATTN_AFTER_LAYER) cmd_attn_probe(model, st, x, st->tokens_seen);
    }

    const PoolerWeights *pl = &model->pooler;
    float p_in[D_MODEL];
    rmsnorm_f32(p_in, x, pl->norm_in_w, D_MODEL);
    float gv[2 * D_MODEL];
    matvec_exec(gv, &pl->gv_proj, p_in);
    float pool_tmp[D_MODEL];
    for (int i = 0; i < D_MODEL; i += 8) {
        __m256 a = sigmoid256_ps(_mm256_add_ps(_mm256_loadu_ps(gv + i), _mm256_loadu_ps(pl->retain_b + i)));
        __m256 v = silu256_ps(_mm256_loadu_ps(gv + D_MODEL + i));
        __m256 ps = _mm256_loadu_ps(st->pool_state + i);
        _mm256_storeu_ps(pool_tmp + i, _mm256_fmadd_ps(a, ps, _mm256_mul_ps(_mm256_sub_ps(one_v, a), v)));
    }
    eval_cerno_bank_from_pair(model, pool_tmp, x, model->cernos, NUM_CERNOS, out_logits);
}

#if defined(__GNUC__) || defined(__clang__)
#endif


#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif
