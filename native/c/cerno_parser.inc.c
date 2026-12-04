/* Exact Python-parity ANSI/CSI/SGR/OSC stream tokenizer (split from cernibundus_o1_s4.c). */

static int inject_line_repeat_tokens(LineRepeatState *lr, const uint16_t *in_toks, int in_len, uint16_t *out_toks, int max_out) {
    uint64_t sig = lr->sig;
    int alpha_cnt = lr->alpha_cnt;
    uint64_t h0 = lr->h0, h1 = lr->h1, h2 = lr->h2;
    int n = 0;
    for (int i = 0; i < in_len; ++i) {
        uint16_t tok = in_toks[i];
        if (n < max_out) out_toks[n++] = tok;
        if (tok == 10) {
            if (alpha_cnt >= 6) {
                int matches = (sig == h0 ? 1 : 0) + (sig == h1 ? 1 : 0) + (sig == h2 ? 1 : 0);
                h0 = h1;
                h1 = h2;
                h2 = sig;
                if (matches >= 2 && n < max_out) {
                    /* Branch16: omit only derived LINE_REPEAT; preserve all source tokens. */
                }
            }
            sig = FNV64_OFFSET;
            alpha_cnt = 0;
        } else if (tok == TOK_CR_OVERWRITE) {
            sig = FNV64_OFFSET;
            alpha_cnt = 0;
        } else if (tok < 128) {
            if ((tok >= 65 && tok <= 90) || (tok >= 97 && tok <= 122)) {
                uint64_t c = (uint64_t)(tok | 0x20u);
                sig = (sig ^ c) * FNV64_PRIME;
                alpha_cnt++;
            } else if (tok == 58 || tok == 47 || tok == 45 || tok == 95 || tok == 46) {
                sig = (sig ^ (uint64_t)tok) * FNV64_PRIME;
            }
        }
    }
    lr->sig = sig;
    lr->alpha_cnt = alpha_cnt;
    lr->h0 = h0;
    lr->h1 = h1;
    lr->h2 = h2;
    return n;
}

static inline int is_csi_param_byte(uint8_t b) {
    return (b >= '0' && b <= '9') || b == ';' || b == ':' || b == '<' || b == '=' || b == '>' || b == '?' ||
           (b >= 0x20 && b <= 0x2f);
}

static inline int is_csi_final_byte(uint8_t b) {
    return (b >= 0x40 && b <= 0x7e);
}

/*
 * Exact match for Python `_INCOMPLETE_TAIL_RE = re.compile(rb"(?:\x1b(?:\[[0-9;:<>?\x20-\x2f]*|\][^\x07\x1b]*(?:\x1b)?)?|\r)$")`
 * with `len(buf) - start <= MAX_PENDING`.
 * Returns the start index of the incomplete tail, or `buf_len` if none.
 */
static int find_incomplete_tail_start(const uint8_t *buf, int buf_len) {
    if (buf_len <= 0) return 0;
    int min_start = (buf_len > MAX_PENDING) ? (buf_len - MAX_PENDING) : 0;

    for (int s = min_start; s < buf_len; ++s) {
        if (buf[s] != 0x1b) continue;
        int rem = buf_len - s;
        if (rem == 1) {
            return s;
        }
        if (buf[s + 1] == '[') {
            int ok = 1;
            for (int k = s + 2; k < buf_len; ++k) {
                if (!is_csi_param_byte(buf[k])) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return s;
        } else if (buf[s + 1] == ']') {
            int ok = 1;
            for (int k = s + 2; k < buf_len; ++k) {
                if (buf[k] == 0x07) {
                    ok = 0;
                    break;
                }
                if (buf[k] == 0x1b && k != buf_len - 1) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return s;
        }
    }

    if (buf[buf_len - 1] == '\r') {
        return buf_len - 1;
    }
    return buf_len;
}

static int next_sgr_part(const uint8_t *params, int param_len, int *pos, const uint8_t **part_ptr, int *part_len) {
    if (*pos > param_len) return 0;
    int start = *pos;
    int end = start;
    while (end < param_len && params[end] != ';' && params[end] != ':') {
        end++;
    }
    *part_ptr = params + start;
    *part_len = end - start;
    *pos = end + 1;
    return 1;
}

static int parse_sgr_tokens_exact(const uint8_t *params, int param_len, uint16_t *out, int max_out) {
    if (param_len <= 0) return 0;
    for (int i = 0; i < param_len; ++i) {
        if (params[i] == '?' || params[i] == '=' || params[i] == '>' || params[i] == '<') return 0;
    }

    int emitted = 0;
    int pos = 0;
    const uint8_t *p = NULL;
    int l = 0;
    while (next_sgr_part(params, param_len, &pos, &p, &l)) {
        if (l == 2 && (memcmp(p, "38", 2) == 0 || memcmp(p, "48", 2) == 0 || memcmp(p, "58", 2) == 0)) {
            int saved_pos = pos;
            const uint8_t *p_mode = NULL;
            int l_mode = 0;
            if (next_sgr_part(params, param_len, &pos, &p_mode, &l_mode) && l_mode == 1) {
                uint8_t mode = p_mode[0];
                if (mode == '5') {
                    const uint8_t *dummy_p = NULL;
                    int dummy_l = 0;
                    next_sgr_part(params, param_len, &pos, &dummy_p, &dummy_l);
                    continue;
                }
                if (mode == '2') {
                    const uint8_t *dummy_p = NULL;
                    int dummy_l = 0;
                    for (int sk = 0; sk < 3; ++sk) {
                        next_sgr_part(params, param_len, &pos, &dummy_p, &dummy_l);
                    }
                    continue;
                }
            }
            pos = saved_pos;
        }
        if (l == 2) {
            if ((memcmp(p, "31", 2) == 0 || memcmp(p, "91", 2) == 0) && emitted < max_out) {
                out[emitted++] = TOK_ANSI_RED;
            } else if ((memcmp(p, "32", 2) == 0 || memcmp(p, "92", 2) == 0) && emitted < max_out) {
                out[emitted++] = TOK_ANSI_GREEN;
            } else if ((memcmp(p, "33", 2) == 0 || memcmp(p, "93", 2) == 0) && emitted < max_out) {
                out[emitted++] = TOK_ANSI_YELLOW;
            }
        }
    }
    return emitted;
}

static int encode_bytes_with_ansi_exact(const uint8_t *buf, int len, uint16_t *out, int max_out) {
    if (len <= 0) return 0;

    uint8_t clean_stack[PARSER_BUF_CAP];
    uint8_t *clean = (len <= PARSER_BUF_CAP) ? clean_stack : (uint8_t *)malloc((size_t)len);
    if (!clean) exit(1);
    int clean_len = 0;

    int i = 0;
    while (i < len) {
        if (i + 1 < len && buf[i] == 0x1b && buf[i + 1] == ']') {
            int k = i + 2;
            while (k < len && buf[k] != 0x07 && buf[k] != 0x1b) {
                k++;
            }
            if (k < len && buf[k] == 0x07) {
                i = k + 1;
                continue;
            }
            if (k + 1 < len && buf[k] == 0x1b && buf[k + 1] == '\\') {
                i = k + 2;
                continue;
            }
        }
        clean[clean_len++] = buf[i++];
    }

    int n_out = 0;
    int pos = 0;
    while (pos < clean_len) {
        int match_start = -1;
        int param_start = -1;
        int param_end = -1;
        int match_end = -1;
        uint8_t final_byte = 0;

        for (int s = pos; s + 2 < clean_len; ++s) {
            if (clean[s] == 0x1b && clean[s + 1] == '[') {
                int k = s + 2;
                while (k < clean_len && is_csi_param_byte(clean[k])) {
                    k++;
                }
                if (k < clean_len && is_csi_final_byte(clean[k])) {
                    match_start = s;
                    param_start = s + 2;
                    param_end = k;
                    final_byte = clean[k];
                    match_end = k + 1;
                    break;
                }
            }
        }

        int seg_end = (match_start >= 0) ? match_start : clean_len;
        int j = pos;
        while (j < seg_end) {
            uint8_t b = clean[j];
            if (b == '\r') {
                if (j + 1 < seg_end && clean[j + 1] == '\n') {
                    if (n_out < max_out) out[n_out++] = '\n';
                    j += 2;
                    continue;
                }
                if (n_out < max_out) out[n_out++] = TOK_CR_OVERWRITE;
            } else {
                if (n_out < max_out) out[n_out++] = (uint16_t)b;
            }
            j++;
        }

        if (match_start < 0) break;

        if (final_byte == 'm' && param_end > param_start) {
            n_out += parse_sgr_tokens_exact(
                clean + param_start,
                param_end - param_start,
                out + n_out,
                max_out - n_out
            );
        }
        pos = match_end;
    }

    if (clean != clean_stack) free(clean);
    return n_out;
}

int cerno_parser_feed(
    CernibundusStreamParser *p,
    const uint8_t *raw,
    int raw_len,
    int is_stderr,
    float dt_ms,
    int flush,
    uint16_t *out_tokens,
    int max_tokens
) {
    int ch = is_stderr ? 1 : 0;
    int is_first = !p->has_started;
    p->has_started = 1;

    int pend_len = p->pending_len[ch];
    int total_len = pend_len + (raw_len > 0 ? raw_len : 0);

    uint8_t stack_buf[PARSER_BUF_CAP];
    uint8_t *buf = (total_len <= PARSER_BUF_CAP) ? stack_buf : (uint8_t *)malloc((size_t)total_len);
    if (!buf && total_len > 0) exit(1);

    if (pend_len > 0) {
        memcpy(buf, p->pending[ch], (size_t)pend_len);
    }
    if (raw_len > 0 && raw != NULL) {
        memcpy(buf + pend_len, raw, (size_t)raw_len);
    }

    int ready_len = total_len;
    if (!flush) {
        int tail_start = find_incomplete_tail_start(buf, total_len);
        int tail_len = total_len - tail_start;
        if (tail_len > 0 && tail_len <= MAX_PENDING) {
            memcpy(p->pending[ch], buf + tail_start, (size_t)tail_len);
            p->pending_len[ch] = tail_len;
            ready_len = tail_start;
        } else {
            p->pending_len[ch] = 0;
        }
    } else {
        p->pending_len[ch] = 0;
    }

    uint16_t raw_stack[PARSER_BUF_CAP];
    int raw_cap = (ready_len * 2 + 16 > PARSER_BUF_CAP) ? (ready_len * 2 + 16) : PARSER_BUF_CAP;
    uint16_t *raw_body = (raw_cap <= PARSER_BUF_CAP) ? raw_stack : (uint16_t *)malloc((size_t)raw_cap * sizeof(uint16_t));
    if (!raw_body) exit(1);
    int raw_body_len = encode_bytes_with_ansi_exact(buf, ready_len, raw_body, raw_cap);

    uint16_t body_stack[PARSER_BUF_CAP];
    int body_cap = (raw_body_len * 2 + 16 > PARSER_BUF_CAP) ? (raw_body_len * 2 + 16) : PARSER_BUF_CAP;
    uint16_t *body = (body_cap <= PARSER_BUF_CAP) ? body_stack : (uint16_t *)malloc((size_t)body_cap * sizeof(uint16_t));
    if (!body) exit(1);

    int body_len = inject_line_repeat_tokens(&p->line_rep[ch], raw_body, raw_body_len, body, body_cap);
    if (raw_body != raw_stack) free(raw_body);

    int n_out = 0;
    if (is_first && n_out < max_tokens) {
        out_tokens[n_out++] = TOK_BOS;
    }
    if (dt_ms >= 10000.0f) {
        if (n_out < max_tokens) out_tokens[n_out++] = TOK_DT_10S_IDLE;
    } else if (dt_ms >= 1000.0f) {
        if (n_out < max_tokens) out_tokens[n_out++] = TOK_DT_2S;
    } else if (dt_ms >= 100.0f) {
        if (n_out < max_tokens) out_tokens[n_out++] = TOK_DT_100MS;
    }

    if (body_len > 0 && p->last_stream_is_stderr != ch) {
        if (n_out < max_tokens) {
            out_tokens[n_out++] = ch ? TOK_STDERR : TOK_STDOUT;
        }
        p->last_stream_is_stderr = ch;
    }

    for (int i = 0; i < body_len && n_out < max_tokens; ++i) {
        out_tokens[n_out++] = body[i];
    }

    if (body != body_stack) free(body);
    if (buf != stack_buf) free(buf);
    return n_out;
}

