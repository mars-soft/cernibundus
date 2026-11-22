/*
 * cernibundus_o1.c — Zero-Dependency Pure C11 + AVX2/FMA O(1) Stream Sifting Engine
 *
 * From Latin "cernibundus" ("actively sifting and discerning") and "cerno" ("I discern").
 *
 * Implements:
 *   1. Exact Python-Parity CernibundusStreamParser (per-channel pending tail buffer, OSC strip,
 *      CSI/SGR exact tokenizer, CRLF normalization, and <BOS>/<DT>/<STDOUT|STDERR> ordering)
 *   2. Exact O(1) CernibundusSSM trunk + Cerno head bank inference engine (FP32 & W8A32 INT8)
 *      - Compact 38.27 KB O(1) state (packed 45-row circular ring buffer for d=1,2,4,8)
 *      - 8-wide AVX2 Cody-Waite polynomial exp256_ps / silu256_ps / sigmoid256_ps / tanh256_ps
 *      - L1-pinned 3-row x 4-token AVX2 chunk GEMM & 4-row unrolled INT8 AVX2 GEMV
 *      - Non-mutating O(1) `cerno_probe_token` for zero-copy silence probing
 *      - Shared Cernibundus Trunk + N Distinct Cerno Heads evaluator (pre-folded RMSNorm weights)
 *   3. Direct CLI tool invocation (`--sift "<text>" [--dt-ms <ms>] [--stderr]`) emitting
 *      clean `cerno.state` / `cerno_state` JSON in < 1 ms.
 *   4. Universal Process & Shell Supervisor (`cerno-exec` / `/bin/bash` / `/bin/sh` wrapper).
 *
 * Node 41 copy of nodes/16-no-repeat-feature/native/cernibundus_o1.c (sha256 118b9601...0732).
 * Only change: the optional command attention sublayer (command_attention.inc.c), its state, its
 * header flag (bit 1) and its three call sites. Files without the flag run as before.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <time.h>
#include <unistd.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
#include <immintrin.h>

extern char **environ;

#define CERNO_MAGIC 0x4E524543u /* "CERN" in little-endian */
#define VOCAB_SIZE 272
#define D_MODEL 192
#define D_FF 384
#define NUM_LAYERS 4
#define MAX_DILATION 8
#define TOTAL_CONV_ROWS 45 /* 3 * (1 + 2 + 4 + 8) = 45 rows across the 4 layers */
#define NUM_CERNOS 8
#define CERNO_HIDDEN 48
#define MAX_CLASSES 8
#define TOTAL_LOGITS 22
#define MAX_CHUNK 64
#define MAX_PENDING 64
#define PARSER_BUF_CAP 4096

/* Special token IDs matching stream_tokenizer.py */
#define TOK_PAD 256
#define TOK_BOS 257
#define TOK_EOS 258
#define TOK_STDOUT 259
#define TOK_STDERR 260
#define TOK_CR_OVERWRITE 261
#define TOK_ANSI_RED 262
#define TOK_ANSI_GREEN 263
#define TOK_ANSI_YELLOW 264
#define TOK_DT_100MS 265
#define TOK_DT_2S 266
#define TOK_DT_10S_IDLE 267
#define TOK_EXIT_0 268
#define TOK_EXIT_NZ 269
#define TOK_EXIT_SIGKILL 270
#define TOK_LINE_REPEAT 271

#define FNV64_OFFSET 0xCBF29CE484222325ULL
#define FNV64_PRIME 0x100000001B3ULL

static const int LAYER_CONV_OFFSET[NUM_LAYERS] = {0, 3, 9, 21};
static const int LAYER_CONV_LEN[NUM_LAYERS] = {3, 6, 12, 24};

typedef struct {
    int is_int8;
    int rows;
    int cols;
    float *w_fp32;  /* [rows * cols] if FP32 */
    float *scales;  /* [rows] if INT8 */
    int8_t *w_int8; /* [rows * cols] if INT8 */
} LinearWeight;

typedef struct {
    uint32_t dilation;
    float norm1_w[D_MODEL];
    float conv_w[4][D_MODEL];
    float conv_b[D_MODEL];
    LinearWeight rec_proj; /* [3 * D_MODEL, D_MODEL] */
    float forget_b[D_MODEL];
    LinearWeight o_proj;   /* [D_MODEL, D_MODEL] */
    float norm2_w[D_MODEL];
    LinearWeight gate_up;  /* [2 * D_FF, D_MODEL] */
    LinearWeight down;     /* [D_MODEL, D_FF] */
} LayerWeights;

typedef struct {
    float norm_in_w[D_MODEL];
    LinearWeight gv_proj;  /* [2 * D_MODEL, D_MODEL] */
    float retain_b[D_MODEL];
    float mix_norm_w[2 * D_MODEL];
    LinearWeight mix_proj; /* [D_MODEL, 2 * D_MODEL] */
} PoolerWeights;

typedef struct {
    uint32_t num_classes;
    float norm_w[D_MODEL];
    float fc1_w[CERNO_HIDDEN * D_MODEL];       /* Pre-folded with norm_w at load time */
    float fc2_w[MAX_CLASSES * CERNO_HIDDEN];
    float fc2_b[MAX_CLASSES];
} CernoWeights;

/* Heap-allocated workspace for chunk GEMM to keep thread stack usage < 4 KB */
typedef struct {
    float x[MAX_CHUNK * D_MODEL];
    float h_in[MAX_CHUNK * D_MODEL];
    float h_conv[MAX_CHUNK * D_MODEL];
    float rec_out[MAX_CHUNK * 3 * D_MODEL];
    float gated[MAX_CHUNK * D_MODEL];
    float o_buf[MAX_CHUNK * D_MODEL];
    float gu[MAX_CHUNK * 2 * D_FF];
    float ffn_mid[MAX_CHUNK * D_FF];
} CernibundusWorkspace;

/* Command attention (node 41): see command_attention.inc.c for the semantics and the file section. */
#define CERNO_FLAG_PREFOLDED_HEADS 1u
#define CERNO_FLAG_COMMAND_ATTENTION 2u
#define CMD_ATTN_HEADS 4
#define CMD_ATTN_HEAD_DIM (D_MODEL / CMD_ATTN_HEADS)
#define CMD_ATTN_AFTER_LAYER 2      /* applied after the FFN residual of block index 2 */
#define CMD_ATTN_FRAME 2            /* BOS and channel tokens come before the command */
#define CERNO_MAX_COMMAND_TOKENS 320

typedef struct {
    int present;
    float norm_w[D_MODEL];
    LinearWeight q;        /* [D_MODEL, D_MODEL] */
    LinearWeight kv;       /* [2 * D_MODEL, D_MODEL]: rows 0..191 = K, rows 192..383 = V */
    float q_norm_w[CMD_ATTN_HEAD_DIM];
    float k_norm_w[CMD_ATTN_HEAD_DIM];
    float qk_scale[CMD_ATTN_HEADS];  /* exp(scale[h]) / sqrt(head_dim), computed at load */
    LinearWeight o_proj;   /* [D_MODEL, D_MODEL] */
} CmdAttnWeights;

typedef struct {
    uint32_t version;
    void *mmap_base;
    size_t mmap_size;
    float embed[VOCAB_SIZE][D_MODEL];
    LayerWeights layers[NUM_LAYERS];
    PoolerWeights pooler;
    CernoWeights cernos[NUM_CERNOS];
    CmdAttnWeights cmd_attn;
    CernibundusWorkspace *ws;
} CernibundusModel;

/*
 * Compact O(1) Recurrent State (39,192 bytes = 38.27 KB total!)
 * Packs only the exact 3 * d_l rows per layer (3 + 6 + 12 + 24 = 45 rows).
 * Node 41: the fixed-size command memory (2 x 320 x 192 floats) follows; it is used only by a model
 * file with the command attention section.
 */
typedef struct {
    float conv_cache[TOTAL_CONV_ROWS][D_MODEL];
    int ring_pos[NUM_LAYERS];
    float rec_state[NUM_LAYERS][D_MODEL];
    float pool_state[D_MODEL];
    float last_x[D_MODEL];
    uint64_t tokens_seen;
    /* Command memory: L = command_tokens slots of normalised K and of V (all heads, D_MODEL each). */
    int command_tokens;
    float cmd_k[CERNO_MAX_COMMAND_TOKENS][D_MODEL];
    float cmd_v[CERNO_MAX_COMMAND_TOKENS][D_MODEL];
} CernibundusState;

typedef struct {
    uint64_t h0;
    uint64_t h1;
    uint64_t h2;
    uint64_t sig;
    int alpha_cnt;
} LineRepeatState;

/*
 * Exact Python-Parity StatefulStreamParser + encode_chunk_delta_tokens state
 */
typedef struct {
    int has_started;
    int last_stream_is_stderr; /* -1 = None, 0 = False, 1 = True */
    uint8_t pending[2][MAX_PENDING];
    int pending_len[2];
    LineRepeatState line_rep[2];
} CernibundusStreamParser;

static inline void cerno_parser_init(CernibundusStreamParser *p) {
    memset(p, 0, sizeof(CernibundusStreamParser));
    p->last_stream_is_stderr = -1;
    p->line_rep[0].sig = FNV64_OFFSET;
    p->line_rep[1].sig = FNV64_OFFSET;
}

static inline uint16_t exit_code_to_token(int exit_code) {
    if (exit_code == 0) return TOK_EXIT_0;
    if (exit_code == 137 || exit_code == -9) return TOK_EXIT_SIGKILL;
    return TOK_EXIT_NZ;
}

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
static void cmd_attn_probe(const CernibundusModel *model, const CernibundusState *st, float *x, uint64_t position);

/* Also clears the command memory and sets the command length to 0 (attention off). */
void cerno_reset_state(CernibundusState *st) {
    memset(st, 0, sizeof(CernibundusState));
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
                /* In stream order, so every memory slot is written before the first reader, also
                   when one sub-chunk holds the frame, the command and the start of the output. */
                for (int t = 0; t < c_len; ++t)
                    cmd_attn_step(model, st, ws->x + (size_t)t * D_MODEL, st->tokens_seen + (uint64_t)t);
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
    free(m->ws);
    free(m);
}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef struct {
    int best_state;
    float confidence;
    float margin;
    int srv_ready;
    int outcome_idx;
    int prompt_b;
    int hang_l;
    int auth_req;
    float auth_margin;
    int rk_idx;
    float rk_margin;
    int gc_idx;
    float gc_margin;
} DecodedCernos;

static const char *STATE_NAMES[5] = {"RUNNING", "SUCCEEDED", "FAILED", "NEEDS_INPUT", "STUCK_LOOP"};
static const char *OUTCOME_NAMES[3] = {"IN_PROGRESS", "PASS", "FAIL"};
static const char *RK_NAMES[3] = {"NORMAL", "OOM_KILLED", "DISK_FULL"};
static const char *GC_NAMES[3] = {"NORMAL", "MERGE_CONFLICT", "REJECTED_OR_LOCK"};

static DecodedCernos decode_all_cernos(const float logits[TOTAL_LOGITS]) {
    DecodedCernos d;
    int best_s = 0, second_s = 1;
    if (logits[1] > logits[0]) {
        best_s = 1;
        second_s = 0;
    }
    for (int k = 2; k < 5; ++k) {
        if (logits[k] > logits[best_s]) {
            second_s = best_s;
            best_s = k;
        } else if (logits[k] > logits[second_s]) {
            second_s = k;
        }
    }
    float max_l = logits[best_s];
    float sum_exp = 0.0f;
    for (int k = 0; k < 5; ++k) sum_exp += expf(logits[k] - max_l);
    d.best_state = best_s;
    d.confidence = 1.0f / sum_exp;
    d.margin = logits[best_s] - logits[second_s];
    d.srv_ready = (logits[6] > logits[5]) ? 1 : 0;
    d.outcome_idx = 0;
    if (logits[8] > logits[7 + d.outcome_idx]) d.outcome_idx = 1;
    if (logits[9] > logits[7 + d.outcome_idx]) d.outcome_idx = 2;
    d.prompt_b = (logits[11] > logits[10]) ? 1 : 0;
    d.hang_l = (logits[13] > logits[12]) ? 1 : 0;
    d.auth_req = (logits[15] > logits[14]) ? 1 : 0;
    d.auth_margin = logits[15] - logits[14];
    d.rk_idx = 0;
    if (logits[17] > logits[16 + d.rk_idx]) d.rk_idx = 1;
    if (logits[18] > logits[16 + d.rk_idx]) d.rk_idx = 2;
    d.rk_margin = logits[16 + d.rk_idx] - logits[16];
    d.gc_idx = 0;
    if (logits[20] > logits[19 + d.gc_idx]) d.gc_idx = 1;
    if (logits[21] > logits[19 + d.gc_idx]) d.gc_idx = 2;
    d.gc_margin = logits[19 + d.gc_idx] - logits[19];
    return d;
}

static int str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static const char *strrstr_last(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return NULL;
    const char *last = NULL;
    const char *p = strstr(hay, needle);
    while (p) {
        last = p;
        p = strstr(p + 1, needle);
    }
    return last;
}

static void reconcile_domain_anchors(const char *tail_str, int exit_code, int process_exited, DecodedCernos *d) {
    if (process_exited) {
        if (exit_code == 0) {
            d->best_state = 1; /* SUCCEEDED */
            d->outcome_idx = 1; /* PASS */
            d->srv_ready = 0;
            d->prompt_b = 0;
            d->hang_l = 0;
            d->auth_req = 0;
            d->rk_idx = 0;
            d->gc_idx = 0;
        } else {
            d->best_state = 2; /* FAILED */
            d->outcome_idx = 2; /* FAIL */
            d->srv_ready = 0;
            d->prompt_b = 0;
            d->hang_l = 0;
        }
        return;
    }
    if (!tail_str) return;
    /* Preserve explicit ship-queue job protocol framing (`QUEUED job=`, `DONE job=`, `FAILED reason=`, action gates) */
    int has_sq = (
        strstr(tail_str, "QUEUED job=") != NULL ||
        strstr(tail_str, "WAITING_WATCHER") != NULL ||
        strstr(tail_str, "STARTED job=") != NULL ||
        strstr(tail_str, "DONE job=") != NULL ||
        strstr(tail_str, "FAILED reason=") != NULL ||
        strstr(tail_str, "QUIET job=") != NULL ||
        strstr(tail_str, "WATCHER_LOST ") != NULL ||
        strstr(tail_str, "NEEDS_DEPENDENCIES job=") != NULL ||
        strstr(tail_str, "NEEDS_ROOT job=") != NULL ||
        strstr(tail_str, "ACTION_REQUIRED job=") != NULL
    );
    if (has_sq) {
        const char *last_done = strrstr_last(tail_str, "DONE job=");
        const char *last_fail = strrstr_last(tail_str, "FAILED reason=");
        const char *last_quiet = strrstr_last(tail_str, "QUIET job=");
        if (!last_quiet) last_quiet = strrstr_last(tail_str, "WATCHER_LOST ");
        const char *last_gate = strrstr_last(tail_str, "ACTION_REQUIRED job=");
        const char *last_nd = strrstr_last(tail_str, "NEEDS_DEPENDENCIES job=");
        const char *last_nr = strrstr_last(tail_str, "NEEDS_ROOT job=");
        if (last_nd && (!last_gate || last_nd > last_gate)) last_gate = last_nd;
        if (last_nr && (!last_gate || last_nr > last_gate)) last_gate = last_nr;
        const char *last_run = strrstr_last(tail_str, "STARTED job=");
        const char *last_ww = strrstr_last(tail_str, "WAITING_WATCHER");
        if (last_ww && (!last_run || last_ww > last_run)) last_run = last_ww;
        const char *winner = NULL;
        int win_type = 0;
        if (last_done && (!winner || last_done > winner)) { winner = last_done; win_type = 1; }
        if (last_fail && (!winner || last_fail > winner)) { winner = last_fail; win_type = 2; }
        if (last_quiet && (!winner || last_quiet > winner)) { winner = last_quiet; win_type = 4; }
        if (last_gate && (!winner || last_gate > winner) && (!last_run || last_gate > last_run)) { winner = last_gate; win_type = 3; }
        if (win_type == 1) {
            d->best_state = 1; d->outcome_idx = 1; d->prompt_b = 0; d->hang_l = 0;
        } else if (win_type == 2) {
            d->best_state = 2; d->outcome_idx = 2; d->prompt_b = 0; d->hang_l = 0;
        } else if (win_type == 3) {
            d->best_state = 3; d->outcome_idx = 0; d->prompt_b = 1; d->hang_l = 0;
            if (d->margin < 2.0f) d->margin = 2.0f;
        } else if (win_type == 4) {
            d->best_state = 4; d->outcome_idx = 0; d->hang_l = 1;
        } else if (!d->prompt_b) {
            d->best_state = 0; d->outcome_idx = 0; d->srv_ready = 0; d->hang_l = 0;
        }
        return;
    }
    if (d->best_state == 0) {
        if (d->prompt_b) {
            d->best_state = 3; /* NEEDS_INPUT */
            if (d->margin < 2.0f) d->margin = 2.0f;
        } else if (d->hang_l) {
            d->best_state = 4; /* STUCK_LOOP */
            if (d->margin < 2.0f) d->margin = 2.0f;
        }
    }
}

static void run_cli_sift_ex(
    const CernibundusModel *model,
    const char *tool_name,
    const char *text,
    float dt_ms,
    int is_stderr,
    int has_exit_code,
    int exit_code,
    double t0_ns
) {
    char tname_safe[64];
    size_t ti = 0;
    const char *tsrc = (tool_name && *tool_name) ? tool_name : "cerno.state";
    for (size_t k = 0; tsrc[k] && ti + 1 < sizeof(tname_safe); ++k) {
        char ch = tsrc[k];
        if (isalnum((unsigned char)ch) || ch == '.' || ch == '_' || ch == '-') tname_safe[ti++] = ch;
    }
    tname_safe[ti] = '\0';
    const char *tname = tname_safe[0] ? tname_safe : "cerno.state";
    size_t raw_len = strlen(text);
    if (raw_len == 0 && !has_exit_code) {
        double ovh_us = (now_ns() - t0_ns) / 1e3;
        printf("{\n");
        printf("  \"tool\": \"%s\",\n", tname);
        printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
        printf("  \"cerno_overhead_us\": %.2f,\n", ovh_us);
        printf("  \"cerno.state\": \"RUNNING\",\n");
        printf("  \"cerno_state\": \"RUNNING\",\n");
        printf("  \"confidence\": 1.0000,\n");
        printf("  \"logit_margin\": 10.0000,\n");
        printf("  \"should_interrupt\": false,\n");
        printf("  \"cerno.server_ready\": false,\n");
        printf("  \"cerno_server_ready\": false,\n");
        printf("  \"cerno.outcome\": \"IN_PROGRESS\",\n");
        printf("  \"cerno_outcome\": \"IN_PROGRESS\",\n");
        printf("  \"cerno.prompt\": false,\n");
        printf("  \"cerno_prompt\": false,\n");
        printf("  \"cerno.hang_loop\": false,\n");
        printf("  \"cerno_hang_loop\": false,\n");
        printf("  \"cerno.auth_required\": false,\n");
        printf("  \"cerno_auth_required\": false,\n");
        printf("  \"cerno.resource_kill\": \"NORMAL\",\n");
        printf("  \"cerno_resource_kill\": \"NORMAL\",\n");
        printf("  \"cerno.git_conflict\": \"NORMAL\",\n");
        printf("  \"cerno_git_conflict\": \"NORMAL\"\n");
        printf("}\n");
        return;
    }
    CernibundusState st;
    cerno_reset_state(&st);
    CernibundusStreamParser parser;
    cerno_parser_init(&parser);
    int cap = (int)(raw_len * 3 + 32);
    uint16_t *toks = (uint16_t *)malloc((size_t)cap * sizeof(uint16_t));
    if (!toks) exit(1);

    int n_toks = cerno_parser_feed(&parser, (const uint8_t *)text, (int)raw_len, is_stderr, 0.0f, 1, toks, cap);
    if (dt_ms >= 10000.0f && n_toks < cap) {
        toks[n_toks++] = TOK_DT_10S_IDLE;
    } else if (dt_ms >= 1000.0f && n_toks < cap) {
        toks[n_toks++] = TOK_DT_2S;
    } else if (dt_ms >= 100.0f && n_toks < cap) {
        toks[n_toks++] = TOK_DT_100MS;
    }
    if (has_exit_code && n_toks < cap) {
        toks[n_toks++] = exit_code_to_token(exit_code);
    }

    cerno_step_trunk_chunk(model, &st, toks, n_toks);
    float logits[TOTAL_LOGITS];
    cerno_eval_cernos(model, &st, logits);
    free(toks);

    DecodedCernos d = decode_all_cernos(logits);
    reconcile_domain_anchors(text, exit_code, has_exit_code, &d);

    int should_int = (d.best_state != 0 && d.margin >= 1.0f) ? 1 : 0;
    double ovh_us = (now_ns() - t0_ns) / 1e3;
    printf("{\n");
    printf("  \"tool\": \"%s\",\n", tname);
    printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
    printf("  \"cerno_overhead_us\": %.2f,\n", ovh_us);
    printf("  \"cerno.state\": \"%s\",\n", STATE_NAMES[d.best_state]);
    printf("  \"cerno_state\": \"%s\",\n", STATE_NAMES[d.best_state]);
    printf("  \"confidence\": %.4f,\n", d.confidence);
    printf("  \"logit_margin\": %.4f,\n", d.margin);
    printf("  \"should_interrupt\": %s,\n", should_int ? "true" : "false");
    printf("  \"cerno.server_ready\": %s,\n", d.srv_ready ? "true" : "false");
    printf("  \"cerno_server_ready\": %s,\n", d.srv_ready ? "true" : "false");
    printf("  \"cerno.outcome\": \"%s\",\n", OUTCOME_NAMES[d.outcome_idx]);
    printf("  \"cerno_outcome\": \"%s\",\n", OUTCOME_NAMES[d.outcome_idx]);
    printf("  \"cerno.prompt\": %s,\n", d.prompt_b ? "true" : "false");
    printf("  \"cerno_prompt\": %s,\n", d.prompt_b ? "true" : "false");
    printf("  \"cerno.hang_loop\": %s,\n", d.hang_l ? "true" : "false");
    printf("  \"cerno_hang_loop\": %s,\n", d.hang_l ? "true" : "false");
    printf("  \"cerno.auth_required\": %s,\n", d.auth_req ? "true" : "false");
    printf("  \"cerno_auth_required\": %s,\n", d.auth_req ? "true" : "false");
    printf("  \"cerno.resource_kill\": \"%s\",\n", RK_NAMES[d.rk_idx]);
    printf("  \"cerno_resource_kill\": \"%s\",\n", RK_NAMES[d.rk_idx]);
    printf("  \"cerno.git_conflict\": \"%s\",\n", GC_NAMES[d.gc_idx]);
    printf("  \"cerno_git_conflict\": \"%s\"\n", GC_NAMES[d.gc_idx]);
    printf("}\n");
}

static void run_cli_sift(const CernibundusModel *model, const char *tool_name, const char *text, float dt_ms, int is_stderr, double t0_ns) {
    run_cli_sift_ex(model, tool_name, text, dt_ms, is_stderr, 0, 0, t0_ns);
}

static volatile sig_atomic_t g_child_pgid = 0;

static void forward_sig_handler(int sig) {
    pid_t pg = (pid_t)g_child_pgid;
    if (pg > 0) {
        kill(-pg, sig);
    }
}

static void write_all_fd(int fd, const void *buf, size_t count) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = count;
    while (rem > 0) {
        ssize_t nw = write(fd, p, rem);
        if (nw > 0) {
            p += nw;
            rem -= (size_t)nw;
        } else if (nw < 0 && errno == EINTR) {
            continue;
        } else if (nw < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd wpfd = {fd, POLLOUT, 0};
            if (poll(&wpfd, 1, 50) <= 0) break;
            continue;
        } else {
            break;
        }
    }
}

static void json_escape_into(char *dst, size_t dst_cap, const char *src, size_t max_src) {
    static const char hex[] = "0123456789abcdef";
    size_t j = 0;
    size_t i = 0;
    while (src[i] && i < max_src && j + 7 < dst_cap) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            dst[j++] = '\\';
            dst[j++] = (char)c;
            i++;
        } else if (c == '\n') {
            dst[j++] = '\\';
            dst[j++] = 'n';
            i++;
        } else if (c == '\r') {
            dst[j++] = '\\';
            dst[j++] = 'r';
            i++;
        } else if (c == '\t') {
            dst[j++] = '\\';
            dst[j++] = 't';
            i++;
        } else if (c < 32 || c == 127) {
            dst[j++] = '\\';
            dst[j++] = 'u';
            dst[j++] = '0';
            dst[j++] = '0';
            dst[j++] = hex[(c >> 4) & 0xf];
            dst[j++] = hex[c & 0xf];
            i++;
        } else if (c < 0x80) {
            dst[j++] = (char)c;
            i++;
        } else {
            /* Validate UTF-8 sequence; hex-escape invalid high bytes */
            int seq_len = 0;
            if ((c & 0xE0) == 0xC0 && c >= 0xC2) seq_len = 2;
            else if ((c & 0xF0) == 0xE0) seq_len = 3;
            else if ((c & 0xF8) == 0xF0 && c <= 0xF4) seq_len = 4;

            int valid = (seq_len > 0 && i + (size_t)seq_len <= max_src && j + (size_t)seq_len + 1 < dst_cap);
            for (int k = 1; valid && k < seq_len; ++k) {
                unsigned char ck = (unsigned char)src[i + (size_t)k];
                if ((ck & 0xC0) != 0x80) valid = 0;
            }
            if (valid && seq_len == 3) {
                unsigned char c1 = (unsigned char)src[i + 1];
                if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) valid = 0;
            } else if (valid && seq_len == 4) {
                unsigned char c1 = (unsigned char)src[i + 1];
                if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) valid = 0;
            }
            if (valid) {
                for (int k = 0; k < seq_len; ++k) dst[j++] = src[i++];
            } else {
                dst[j++] = '\\';
                dst[j++] = 'u';
                dst[j++] = '0';
                dst[j++] = '0';
                dst[j++] = hex[(c >> 4) & 0xf];
                dst[j++] = hex[c & 0xf];
                i++;
            }
        }
    }
    dst[j] = '\0';
}

static int resolve_exe_dir(char *out, size_t out_cap) {
    ssize_t n = readlink("/proc/self/exe", out, out_cap - 1);
    if (n <= 0 || (size_t)n >= out_cap) return 0;
    out[n] = '\0';
    char *slash = strrchr(out, '/');
    if (!slash) return 0;
    *slash = '\0';
    return 1;
}

static const char *resolve_default_model_path(void) {
    static char resolved[1024];
    const char *env_p = getenv("CERNO_MODEL_PATH");
    if (env_p && env_p[0] && access(env_p, R_OK) == 0) return env_p;
    if (access("/etc/cerno/cernibundus_ssm.int8.cerno", R_OK) == 0) {
        return "/etc/cerno/cernibundus_ssm.int8.cerno";
    }
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0]) {
        snprintf(resolved, sizeof(resolved), "%s/cerno/models/cernibundus_ssm.int8.cerno", xdg);
        if (access(resolved, R_OK) == 0) return resolved;
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(resolved, sizeof(resolved), "%s/.local/share/cerno/models/cernibundus_ssm.int8.cerno", home);
        if (access(resolved, R_OK) == 0) return resolved;
    }
    char exe_dir[768];
    if (resolve_exe_dir(exe_dir, sizeof(exe_dir))) {
        static const char *const rels[] = {
            "../../models/cernibundus_ssm.int8.cerno",
            "../../runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno",
            "../share/cerno/models/cernibundus_ssm.int8.cerno",
            "cernibundus_ssm.int8.cerno",
        };
        for (size_t i = 0; i < sizeof(rels) / sizeof(rels[0]); ++i) {
            snprintf(resolved, sizeof(resolved), "%s/%s", exe_dir, rels[i]);
            if (access(resolved, R_OK) == 0) return resolved;
        }
    }
    if (access("models/cernibundus_ssm.int8.cerno", R_OK) == 0) {
        return "models/cernibundus_ssm.int8.cerno";
    }
    return "models/cernibundus_ssm.int8.cerno";
}

static void exec_cerno_mcp_server(void) {
    const char *mcp_env = getenv("CERNO_MCP_SCRIPT");
    if (mcp_env && mcp_env[0] && access(mcp_env, R_OK) == 0) {
        execlp("python3", "python3", mcp_env, (char *)NULL);
    }
    char exe_dir[768];
    char script_p[1024];
    if (resolve_exe_dir(exe_dir, sizeof(exe_dir))) {
        snprintf(script_p, sizeof(script_p), "%s/../../code/cerno_mcp.py", exe_dir);
        if (access(script_p, R_OK) == 0) {
            execlp("python3", "python3", script_p, (char *)NULL);
        }
        snprintf(script_p, sizeof(script_p), "%s/../share/cerno/cerno_mcp.py", exe_dir);
        if (access(script_p, R_OK) == 0) {
            execlp("python3", "python3", script_p, (char *)NULL);
        }
    }
    execlp("cerno-mcp", "cerno-mcp", (char *)NULL);
}

/*
 * Enumerate direct child processes across ALL threads in `/proc/<pid>/task/<tid>/children`
 * so multi-threaded runtimes (`go`, `cargo`, `bun`, `node`, `java`) spawning children from
 * non-main OS threads have 100% of their worker trees discovered.
 */
static int list_pid_children_all_threads(pid_t p, pid_t *out, int max_out) {
    if (p <= 0 || !out || max_out <= 0) return 0;
    int n_out = 0;
    char tdir_path[64];
    snprintf(tdir_path, sizeof(tdir_path), "/proc/%d/task", (int)p);
    DIR *td = opendir(tdir_path);
    if (!td) return 0;
    struct dirent *de;
    while ((de = readdir(td)) != NULL && n_out < max_out) {
        if (de->d_name[0] == '.') continue;
        char ch_path[320];
        snprintf(ch_path, sizeof(ch_path), "/proc/%d/task/%s/children", (int)p, de->d_name);
        int cfd = open(ch_path, O_RDONLY);
        if (cfd < 0) continue;
        char cbuf[2048];
        ssize_t cn = read(cfd, cbuf, sizeof(cbuf) - 1);
        close(cfd);
        if (cn <= 0) continue;
        cbuf[cn] = '\0';
        char *cur = cbuf;
        while (*cur && n_out < max_out) {
            while (*cur == ' ' || *cur == '\n') cur++;
            if (!*cur) break;
            char *end = NULL;
            long cpid = strtol(cur, &end, 10);
            if (end == cur) break;
            if (cpid > 0) {
                pid_t cp = (pid_t)cpid;
                int dup = 0;
                for (int i = 0; i < n_out; ++i) {
                    if (out[i] == cp) { dup = 1; break; }
                }
                if (!dup) out[n_out++] = cp;
            }
            cur = end;
        }
    }
    closedir(td);
    return n_out;
}

static int is_pid_blocked_on_stdin(pid_t p, int depth) {
    if (p <= 0 || depth > 8) return 0;
    if (depth == 0) {
        int avail_in = 0;
        if (ioctl(STDIN_FILENO, FIONREAD, &avail_in) == 0 && avail_in > 0) {
            return 0;
        }
    }
    int best = 0;
    char sc_path[64];
    snprintf(sc_path, sizeof(sc_path), "/proc/%d/syscall", (int)p);
    int fd = open(sc_path, O_RDONLY);
    if (fd >= 0) {
        char buf[64];
        ssize_t n = read(fd, buf, sizeof(buf) - 1);
        close(fd);
        if (n > 0) {
            buf[n] = '\0';
            if (strncmp(buf, "0 0x0 ", 6) == 0) {
                return 2;
            }
            if (strncmp(buf, "23 ", 3) == 0 ||
                strncmp(buf, "7 ", 2) == 0 ||
                strncmp(buf, "270 ", 4) == 0 ||
                strncmp(buf, "271 ", 4) == 0 ||
                strncmp(buf, "232 ", 4) == 0 ||
                strncmp(buf, "281 ", 4) == 0 ||
                strncmp(buf, "441 ", 4) == 0) {
                best = 1;
            }
        }
    }
    char wc_path[64];
    snprintf(wc_path, sizeof(wc_path), "/proc/%d/wchan", (int)p);
    int wfd = open(wc_path, O_RDONLY);
    if (wfd >= 0) {
        char wbuf[64];
        ssize_t wn = read(wfd, wbuf, sizeof(wbuf) - 1);
        close(wfd);
        if (wn > 0) {
            wbuf[wn] = '\0';
            if (strstr(wbuf, "tty_read") != NULL) {
                return 2;
            }
            if (strstr(wbuf, "pipe_read") != NULL ||
                strstr(wbuf, "wait_woken") != NULL ||
                strstr(wbuf, "do_select") != NULL ||
                strstr(wbuf, "do_sys_poll") != NULL ||
                strstr(wbuf, "ep_poll") != NULL) {
                if (best < 1) best = 1;
            }
        }
    }
    pid_t kids[64];
    int n_kids = list_pid_children_all_threads(p, kids, 64);
    for (int i = 0; i < n_kids; ++i) {
        int sub = is_pid_blocked_on_stdin(kids[i], depth + 1);
        if (sub == 2) return 2;
        if (sub > best) best = sub;
    }
    return best;
}

static void collect_pid_socket_inodes(pid_t p, int depth, uint64_t *inodes, int *n_inodes, int max_inodes) {
    if (p <= 0 || depth > 8 || *n_inodes >= max_inodes) return;
    char fd_dir[64];
    snprintf(fd_dir, sizeof(fd_dir), "/proc/%d/fd", (int)p);
    DIR *d = opendir(fd_dir);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL && *n_inodes < max_inodes) {
            if (de->d_name[0] == '.') continue;
            char lpath[320], target[128];
            snprintf(lpath, sizeof(lpath), "/proc/%d/fd/%s", (int)p, de->d_name);
            ssize_t ln = readlink(lpath, target, sizeof(target) - 1);
            if (ln > 8) {
                target[ln] = '\0';
                if (strncmp(target, "socket:[", 8) == 0) {
                    uint64_t ino = (uint64_t)strtoull(target + 8, NULL, 10);
                    if (ino > 0) inodes[(*n_inodes)++] = ino;
                }
            }
        }
        closedir(d);
    }
    pid_t kids[64];
    int n_kids = list_pid_children_all_threads(p, kids, 64);
    for (int i = 0; i < n_kids && *n_inodes < max_inodes; ++i) {
        collect_pid_socket_inodes(kids[i], depth + 1, inodes, n_inodes, max_inodes);
    }
}

static int proc_net_tcp_has_listen_inode(const char *proc_path, const uint64_t *inodes, int n_inodes) {
    FILE *fp = fopen(proc_path, "r");
    if (!fp) return -1;
    char line[512];
    int found = 0;
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 0; }
    while (fgets(line, sizeof(line), fp)) {
        unsigned int st = 0;
        unsigned long long ino = 0;
        if (sscanf(line, " %*d: %*64[0-9A-Fa-f]:%*x %*64[0-9A-Fa-f]:%*x %x %*x:%*x %*x:%*x %*x %*u %*d %llu", &st, &ino) == 2) {
            if (st == 0x0Au && ino > 0) {
                for (int i = 0; i < n_inodes; ++i) {
                    if (inodes[i] == (uint64_t)ino) { found = 1; break; }
                }
                if (found) break;
            }
        }
    }
    fclose(fp);
    return found;
}

static int has_pid_tree_listening_socket(pid_t root_pid) {
    uint64_t inodes[64];
    int n_inodes = 0;
    collect_pid_socket_inodes(root_pid, 0, inodes, &n_inodes, 64);
    if (n_inodes == 0) return 0;
    int r4 = proc_net_tcp_has_listen_inode("/proc/net/tcp", inodes, n_inodes);
    if (r4 == 1) return 1;
    int r6 = proc_net_tcp_has_listen_inode("/proc/net/tcp6", inodes, n_inodes);
    if (r6 == 1) return 1;
    return (r4 < 0 && r6 < 0) ? -1 : 0;
}

static void inspect_pid_tree_activity(
    pid_t p,
    int depth,
    uint64_t *cpu_ticks_out,
    int *has_run_or_disk_out,
    char *wchan_out,
    size_t wchan_cap
) {
    if (p <= 0 || depth > 8) return;
    char st_path[64];
    snprintf(st_path, sizeof(st_path), "/proc/%d/stat", (int)p);
    int sfd = open(st_path, O_RDONLY);
    if (sfd >= 0) {
        char sbuf[512];
        ssize_t sn = read(sfd, sbuf, sizeof(sbuf) - 1);
        close(sfd);
        if (sn > 0) {
            sbuf[sn] = '\0';
            char *rp = strrchr(sbuf, ')');
            if (rp && rp[1] == ' ' && rp[2] != '\0') {
                char proc_state = rp[2];
                if (proc_state == 'R' || proc_state == 'D') *has_run_or_disk_out = 1;
                unsigned long long ut = 0, st = 0;
                long long cut = 0, cst = 0;
                int nf = sscanf(rp + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu %lld %lld", &ut, &st, &cut, &cst);
                if (nf >= 2) {
                    uint64_t ticks = (uint64_t)(ut + st);
                    if (nf >= 4) {
                        if (cut > 0) ticks += (uint64_t)cut;
                        if (cst > 0) ticks += (uint64_t)cst;
                    }
                    *cpu_ticks_out += ticks;
                }
            }
        }
    }
    char tdir_path[64];
    snprintf(tdir_path, sizeof(tdir_path), "/proc/%d/task", (int)p);
    DIR *td = opendir(tdir_path);
    if (td) {
        struct dirent *de;
        while ((de = readdir(td)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char ts_path[320];
            snprintf(ts_path, sizeof(ts_path), "/proc/%d/task/%s/stat", (int)p, de->d_name);
            int tfd = open(ts_path, O_RDONLY);
            if (tfd >= 0) {
                char tbuf[256];
                ssize_t tn = read(tfd, tbuf, sizeof(tbuf) - 1);
                close(tfd);
                if (tn > 0) {
                    tbuf[tn] = '\0';
                    char *trp = strrchr(tbuf, ')');
                    if (trp && trp[1] == ' ' && (trp[2] == 'R' || trp[2] == 'D')) {
                        *has_run_or_disk_out = 1;
                    }
                }
            }
            if (wchan_cap > 0) {
                char tw_path[320];
                snprintf(tw_path, sizeof(tw_path), "/proc/%d/task/%s/wchan", (int)p, de->d_name);
                int wfd = open(tw_path, O_RDONLY);
                if (wfd >= 0) {
                    char wbuf[64];
                    ssize_t wn = read(wfd, wbuf, sizeof(wbuf) - 1);
                    close(wfd);
                    if (wn > 0) {
                        wbuf[wn] = '\0';
                        while (wn > 0 && isspace((unsigned char)wbuf[wn - 1])) wbuf[--wn] = '\0';
                        if (wn > 0 && strcmp(wbuf, "0") != 0 && strcmp(wbuf, "do_wait") != 0 &&
                            (wchan_out[0] == '\0' || strcmp(wchan_out, "pipe_read") == 0 || strstr(wbuf, "futex") != NULL)) {
                            snprintf(wchan_out, wchan_cap, "%s", wbuf);
                        }
                    }
                }
            }
        }
        closedir(td);
    }
    pid_t kids[64];
    int n_kids = list_pid_children_all_threads(p, kids, 64);
    for (int i = 0; i < n_kids; ++i) {
        inspect_pid_tree_activity(kids[i], depth + 1, cpu_ticks_out, has_run_or_disk_out, wchan_out, wchan_cap);
    }
}

static void build_agent_guidance(
    const DecodedCernos *d,
    int exit_code,
    int interrupted_early,
    const char *interrupt_reason,
    const char *stall_wchan,
    double elapsed_ms,
    const char **action_out,
    char *guidance_buf,
    size_t guidance_cap
) {
    const char *wch = (stall_wchan && stall_wchan[0]) ? stall_wchan : "sleep";
    if (interrupted_early && strcmp(interrupt_reason, "cerno.server_ready") == 0) {
        *action_out = "PROCEED_SERVER_RUNNING";
        snprintf(guidance_buf, guidance_cap,
                 "Service bound listening socket and emitted readiness banner in %.0fms; ready for client requests.",
                 elapsed_ms);
        return;
    }
    if (d->best_state == 3 || d->prompt_b) {
        if (d->auth_req) {
            *action_out = "PROVIDE_CREDENTIALS";
            snprintf(guidance_buf, guidance_cap,
                     "Process blocked on interactive credential/password prompt (stdin); supply non-interactive auth token/SSH key instead of waiting.");
        } else {
            *action_out = "PASS_NONINTERACTIVE_FLAGS";
            snprintf(guidance_buf, guidance_cap,
                     "Process blocked waiting for interactive stdin input; re-run with non-interactive flags (-y, --yes, --no-input, GIT_TERMINAL_PROMPT=0).");
        }
        return;
    }
    if (interrupted_early && strcmp(interrupt_reason, "cerno.stall") == 0) {
        *action_out = "INSPECT_STALL_OR_DEADLOCK";
        snprintf(guidance_buf, guidance_cap,
                 "Silent stall/deadlock detected after %.0fms with 0 CPU progress (kernel wchan=%s); inspect lock/pipe/network wait.",
                 elapsed_ms, wch);
        return;
    }
    if (d->best_state == 4 || d->hang_l) {
        *action_out = "ABORT_RETRY_FIX_TARGET";
        snprintf(guidance_buf, guidance_cap,
                 "Infinite retry/lock/error loop detected in %.0fms and terminated early; fix target endpoint or clear lockfile before retrying.",
                 elapsed_ms);
        return;
    }
    if (interrupted_early && strcmp(interrupt_reason, "timeout") == 0) {
        *action_out = "INSPECT_STALL_OR_DEADLOCK";
        snprintf(guidance_buf, guidance_cap,
                 "Process exceeded max_wait budget (%.0fms) and was terminated; split workload or increase timeout.",
                 elapsed_ms);
        return;
    }
    if (d->best_state == 1 && exit_code == 0) {
        *action_out = "PROCEED";
        snprintf(guidance_buf, guidance_cap,
                 "Command completed cleanly (exit 0) in %.0fms.", elapsed_ms);
        return;
    }
    if (d->auth_req) {
        *action_out = "PROVIDE_CREDENTIALS";
        snprintf(guidance_buf, guidance_cap,
                 "Command failed (exit %d) due to missing/expired authentication (401/403/permission denied); refresh credentials instead of retrying.",
                 exit_code);
        return;
    }
    if (d->rk_idx == 1) {
        *action_out = "REDUCE_MEMORY_OR_DISK";
        snprintf(guidance_buf, guidance_cap,
                 "Process killed by memory exhaustion / SIGKILL (exit %d, OOM_KILLED); lower batch size, concurrency, or memory footprint.",
                 exit_code);
        return;
    }
    if (d->rk_idx == 2) {
        *action_out = "REDUCE_MEMORY_OR_DISK";
        snprintf(guidance_buf, guidance_cap,
                 "Command failed (exit %d) due to filesystem exhaustion (DISK_FULL / ENOSPC); free disk space or change output path.",
                 exit_code);
        return;
    }
    if (d->gc_idx != 0) {
        *action_out = "RESOLVE_GIT_STATE";
        snprintf(guidance_buf, guidance_cap,
                 "Git operation failed (exit %d, %s); inspect git status, fetch/rebase, or resolve unmerged paths before retrying.",
                 exit_code, GC_NAMES[d->gc_idx]);
        return;
    }
    *action_out = "INSPECT_ERROR_OUTPUT";
    snprintf(guidance_buf, guidance_cap,
             "Command failed (exit %d) in %.0fms; inspect tail_preview traceback/compiler error to fix root cause.",
             exit_code, elapsed_ms);
}

static void reap_pgid(pid_t pgid) {
    if (pgid <= 0) return;
    kill(-pgid, SIGTERM);
    for (int i = 0; i < 10; ++i) {
        int st = 0;
        while (waitpid(-pgid, &st, WNOHANG) > 0) {}
        if (kill(-pgid, 0) < 0 && errno == ESRCH) return;
        struct timespec ts = {0, 200000L}; /* 200 us */
        nanosleep(&ts, NULL);
    }
    kill(-pgid, SIGKILL);
    for (int i = 0; i < 25; ++i) {
        int st = 0;
        while (waitpid(-pgid, &st, WNOHANG) > 0) {}
        if (kill(-pgid, 0) < 0 && errno == ESRCH) return;
        struct timespec ts = {0, 200000L}; /* 200 us */
        nanosleep(&ts, NULL);
    }
}

/*
 * Out-of-band PGID guardian reaper for uncatchable parent death (`SIGKILL` / crash).
 * Runs in its own process group with all inherited stdio/harness FDs closed, blocked
 * on a 1-byte control pipe. On clean exit (including `--keep-alive` detach), parent
 * writes `'K'` to disarm and reaps the guardian. On abrupt parent death (`EOF`), the
 * guardian terminates the entire child process group (`SIGTERM` -> 500ms -> `SIGKILL`).
 */
typedef struct {
    pid_t reaper_pid;
    int ctrl_write_fd;
} PgidReaper;

static void close_reaper_inherited_fds(int keep_fd) {
    int devnull = open("/dev/null", O_RDWR);
    if (devnull >= 0) {
        if (devnull != STDIN_FILENO) dup2(devnull, STDIN_FILENO);
        if (devnull != STDOUT_FILENO) dup2(devnull, STDOUT_FILENO);
        if (devnull != STDERR_FILENO) dup2(devnull, STDERR_FILENO);
        if (devnull > STDERR_FILENO && devnull != keep_fd) close(devnull);
    } else {
        close(STDIN_FILENO);
        close(STDOUT_FILENO);
        close(STDERR_FILENO);
    }
    for (;;) {
        DIR *d = opendir("/proc/self/fd");
        if (!d) {
            long max_fd = sysconf(_SC_OPEN_MAX);
            if (max_fd < 0 || max_fd > 4096) max_fd = 4096;
            for (int fd = 3; fd < (int)max_fd; ++fd) {
                if (fd != keep_fd) close(fd);
            }
            return;
        }
        int dfd = dirfd(d);
        int to_close[128];
        int n_close = 0;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL && n_close < 128) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
            int fd = atoi(ent->d_name);
            if (fd > STDERR_FILENO && fd != keep_fd && fd != dfd) {
                to_close[n_close++] = fd;
            }
        }
        closedir(d);
        if (n_close == 0) break;
        for (int i = 0; i < n_close; ++i) close(to_close[i]);
    }
}

static void pgid_reaper_start(PgidReaper *r, pid_t target_pgid) {
    r->reaper_pid = -1;
    r->ctrl_write_fd = -1;
    if (target_pgid <= 0) return;

    int pfd[2];
    if (pipe(pfd) != 0) return;
    fcntl(pfd[0], F_SETFD, FD_CLOEXEC);
    fcntl(pfd[1], F_SETFD, FD_CLOEXEC);

    fflush(stdout);
    fflush(stderr);
    pid_t rpid = fork();
    if (rpid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return;
    }
    if (rpid == 0) {
        setpgid(0, 0);
        signal(SIGINT, SIG_IGN);
        signal(SIGTERM, SIG_IGN);
        signal(SIGHUP, SIG_IGN);
        signal(SIGPIPE, SIG_IGN);
        close(pfd[1]);
        int read_fd = pfd[0];
        if (read_fd <= STDERR_FILENO) {
            int nfd = fcntl(read_fd, F_DUPFD_CLOEXEC, 3);
            if (nfd >= 0) {
                close(read_fd);
                read_fd = nfd;
            }
        }
        close_reaper_inherited_fds(read_fd);
        char cmd = 0;
        ssize_t nr;
        while ((nr = read(read_fd, &cmd, 1)) < 0 && errno == EINTR) {}
        close(read_fd);
        if (nr == 1 && cmd == 'K') {
            _exit(0);
        }
        kill(-target_pgid, SIGTERM);
        kill(target_pgid, SIGTERM);
        for (int i = 0; i < 25; ++i) {
            if (kill(-target_pgid, 0) < 0 && errno == ESRCH &&
                kill(target_pgid, 0) < 0 && errno == ESRCH) {
                _exit(0);
            }
            struct timespec ts = {0, 20000000L}; /* 20 ms */
            nanosleep(&ts, NULL);
        }
        kill(-target_pgid, SIGKILL);
        kill(target_pgid, SIGKILL);
        _exit(0);
    }
    close(pfd[0]);
    r->reaper_pid = rpid;
    r->ctrl_write_fd = pfd[1];
}

static void pgid_reaper_disarm(PgidReaper *r) {
    if (!r) return;
    if (r->ctrl_write_fd >= 0) {
        char k = 'K';
        ssize_t w = write(r->ctrl_write_fd, &k, 1);
        (void)w;
        close(r->ctrl_write_fd);
        r->ctrl_write_fd = -1;
    }
    if (r->reaper_pid > 0) {
        int st = 0;
        while (waitpid(r->reaper_pid, &st, 0) < 0 && errno == EINTR) {}
        r->reaper_pid = -1;
    }
}

#include "capture_telemetry.inc.c"

static int g_cerno_tail_mode = 0;

static int run_cerno_exec(const char *model_path, const char *invoked_prog, int cmd_argc, char **cmd_argv, int passthrough, int emit_json_summary) {
    if (cmd_argc <= 0 || !cmd_argv || !cmd_argv[0]) return 0;

    int is_sh = (strcmp(invoked_prog, "sh") == 0);
    int is_shell_wrapper = (is_sh || strcmp(invoked_prog, "bash") == 0 || strcmp(invoked_prog, "cerno-sh") == 0);

    const char *real_shell = getenv("CERNO_REAL_SHELL");
    if (!real_shell || !*real_shell) {
        if (is_sh && access("/bin/sh.real", X_OK) == 0) {
            real_shell = "/bin/sh.real";
        } else if (access("/bin/bash.real", X_OK) == 0) {
            real_shell = "/bin/bash.real";
        } else if (access("/bin/bash", X_OK) == 0) {
            real_shell = "/bin/bash";
        } else {
            real_shell = "/bin/sh";
        }
    }

    char **sh_argv = NULL;
    char **exec_argv = cmd_argv;
    if (is_shell_wrapper || cmd_argv[0][0] == '-') {
        sh_argv = (char **)malloc((size_t)(cmd_argc + 2) * sizeof(char *));
        if (!sh_argv) exit(1);
        sh_argv[0] = (char *)real_shell;
        for (int i = 0; i < cmd_argc; ++i) {
            sh_argv[i + 1] = cmd_argv[i];
        }
        sh_argv[cmd_argc + 1] = NULL;
        exec_argv = sh_argv;
    }

    /*
     * 1. PID 1 keepalive / interactive login shell / recursion / AVX2 guard:
     *    Fail-open directly to `execvp` if:
     *    - Running as PID 1 keepalive (`sleep infinity`, `tail -f /dev/null`) or bare login/interactive shell (`-l`, `-i`)
     *    - Already inside an active `cerno-exec` tree (`CERNO_EXEC_ACTIVE=1`)
     *    - CPU does not support AVX2 (`!__builtin_cpu_supports("avx2")`)
     */
    const char *active = getenv("CERNO_EXEC_ACTIVE");
    int is_bypass = 0;
    if (cmd_argc == 1 && (strcmp(cmd_argv[0], "-l") == 0 || strcmp(cmd_argv[0], "-i") == 0 || strcmp(cmd_argv[0], "--login") == 0)) {
        is_bypass = 1;
    }
    if (getpid() == 1) {
        for (int ai = 0; ai < cmd_argc; ++ai) {
            if (strstr(cmd_argv[ai], "sleep infinity") != NULL ||
                strstr(cmd_argv[ai], "tail -f /dev/null") != NULL) {
                is_bypass = 1;
            }
        }
    }
    if (is_bypass || (active && strcmp(active, "1") == 0) || !__builtin_cpu_supports("avx2")) {
        execvp(exec_argv[0], exec_argv);
        perror("cerno-exec: execvp");
        free(sh_argv);
        return 127;
    }

    double t_load0 = now_ns();
    CernibundusModel *model = cerno_load_model_ex(model_path, 1);
    if (!model) {
        /* Fail-open to real shell if .cerno model is missing or unreadable */
        execvp(exec_argv[0], exec_argv);
        perror("cerno-exec: execvp");
        free(sh_argv);
        return 127;
    }

    int out_pipe[2], err_pipe[2];
    if (pipe(out_pipe) < 0) {
        cerno_free_model(model);
        execvp(exec_argv[0], exec_argv);
        free(sh_argv);
        return 1;
    }
    if (pipe(err_pipe) < 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        cerno_free_model(model);
        execvp(exec_argv[0], exec_argv);
        free(sh_argv);
        return 1;
    }

    CernibundusState st;
    cerno_reset_state(&st);
    CernibundusStreamParser parser;
    cerno_parser_init(&parser);

    const char *mon_env = getenv("CERNO_MONITOR_MODE");
    int monitor_mode = (mon_env && strcmp(mon_env, "1") == 0) ? 1 : 0;
    const char *ff_env = getenv("CERNO_FAIL_FAST");
    int fail_fast = (ff_env && strcmp(ff_env, "1") == 0) ? 1 : 0;
    const char *woa_env = getenv("CERNO_WAKE_ON_ALERT");
    int wake_on_alert = (woa_env && strcmp(woa_env, "1") == 0) ? 1 : 0;
    const char *tee_env = getenv("CERNO_TEE_PATH");
    int tee_fd = -1;
    if (monitor_mode) {
        passthrough = 0;
        if (tee_env && *tee_env) {
            tee_fd = open(tee_env, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
    }

    if (model->cmd_attn.present) {
        uint16_t cmd_frame[2 + CERNO_MAX_COMMAND_TOKENS];
        int cfc = 0;
        cmd_frame[cfc++] = TOK_BOS;
        cmd_frame[cfc++] = TOK_STDOUT;
        cmd_frame[cfc++] = (uint16_t)'$';
        cmd_frame[cfc++] = (uint16_t)' ';
        const char *raw_cmd_str = cmd_argv[0];
        for (int ai = 0; ai + 1 < cmd_argc; ++ai) {
            if (strcmp(cmd_argv[ai], "-c") == 0 || strcmp(cmd_argv[ai], "-lc") == 0 || strcmp(cmd_argv[ai], "-ec") == 0) {
                raw_cmd_str = cmd_argv[ai + 1];
                break;
            }
        }
        int gap = 0;
        if (raw_cmd_str != cmd_argv[0] || cmd_argc == 1) {
            for (const unsigned char *p = (const unsigned char *)raw_cmd_str; *p && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 1; ++p) {
                if (isspace(*p)) { gap = (cfc > 4); continue; }
                if (gap && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 2) { cmd_frame[cfc++] = (uint16_t)' '; gap = 0; }
                cmd_frame[cfc++] = (uint16_t)(*p);
            }
        } else {
            for (int ai = 0; ai < cmd_argc && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 1; ++ai) {
                if (ai > 0 && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 2) cmd_frame[cfc++] = (uint16_t)' ';
                for (const unsigned char *p = (const unsigned char *)cmd_argv[ai]; *p && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 1; ++p) {
                    cmd_frame[cfc++] = (uint16_t)(*p);
                }
            }
        }
        cmd_frame[cfc++] = (uint16_t)'\n';
        st.command_tokens = cfc - 2;
        cerno_step_trunk_chunk(model, &st, cmd_frame, cfc);
        parser.has_started = 1;
        parser.last_stream_is_stderr = 0;
    }

    double cerno_setup_ns = now_ns() - t_load0;
    double cerno_infer_ns = 0.0;

    /* In `cerno watch` (`emit_json_summary`), if parent stdin is a TTY or /dev/null, attach a held-open
     * empty stdin pipe + setsid() so interactive prompts genuinely block on SYS_read(0) (`kernel_stdin_blocked == 2`)
     * instead of getting immediate EOF on /dev/null or hijacking the host /dev/tty.
     */
    int in_pipe[2] = {-1, -1};
    int use_held_stdin = 0;
    if (emit_json_summary) {
        struct stat st_in, st_null;
        int is_devnull = (fstat(STDIN_FILENO, &st_in) == 0 &&
                          stat("/dev/null", &st_null) == 0 &&
                          S_ISCHR(st_in.st_mode) &&
                          st_in.st_rdev == st_null.st_rdev);
        if (isatty(STDIN_FILENO) || is_devnull) {
            if (pipe(in_pipe) == 0) {
                use_held_stdin = 1;
            }
        }
    }

    const char *keep_srv_env = getenv("CERNO_KEEP_SERVER_ALIVE");
    int keep_server_alive = (keep_srv_env && strcmp(keep_srv_env, "1") == 0) ? 1 : 0;

    int ready_pipe[2] = {-1, -1};
    int has_ready_pipe = (pipe(ready_pipe) == 0);
    if (has_ready_pipe) {
        fcntl(ready_pipe[0], F_SETFD, FD_CLOEXEC);
        fcntl(ready_pipe[1], F_SETFD, FD_CLOEXEC);
    }

    pid_t parent_pid = getpid();
    double t_start_ns = now_ns();
    pid_t pid = fork();
    if (pid < 0) {
        perror("cerno-exec: fork");
        if (has_ready_pipe) { close(ready_pipe[0]); close(ready_pipe[1]); }
        if (tee_fd >= 0) close(tee_fd);
        if (in_pipe[0] >= 0) close(in_pipe[0]);
        if (in_pipe[1] >= 0) close(in_pipe[1]);
        free(sh_argv);
        cerno_free_model(model);
        return 1;
    }
    if (pid == 0) {
        if (has_ready_pipe) close(ready_pipe[0]);
        if (tee_fd >= 0) close(tee_fd);
#ifdef __linux__
        if (!keep_server_alive) {
            prctl(PR_SET_PDEATHSIG, SIGTERM);
        }
#endif
        if (getppid() != parent_pid) {
            _exit(128 + SIGTERM);
        }
        if (emit_json_summary) {
            setsid();
            setenv("GIT_ASKPASS", "", 1);
            setenv("SSH_ASKPASS", "", 1);
        } else {
            setpgid(0, 0);
        }
        if (has_ready_pipe) close(ready_pipe[1]);
        setenv("CERNO_EXEC_ACTIVE", "1", 1);
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        setenv("HIP_VISIBLE_DEVICES", "", 1);
        setenv("ROCR_VISIBLE_DEVICES", "", 1);
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        signal(SIGQUIT, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        if (use_held_stdin) {
            dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]);
            close(in_pipe[1]);
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        execvp(exec_argv[0], exec_argv);
        fprintf(stderr, "cerno-exec: %s: %s\n", exec_argv[0], strerror(errno));
        _exit(127);
    }

    if (has_ready_pipe) {
        close(ready_pipe[1]);
        char rb = 0;
        while (read(ready_pipe[0], &rb, 1) < 0 && errno == EINTR) {}
        close(ready_pipe[0]);
    }
    if (!emit_json_summary) {
        setpgid(pid, pid);
    }
    g_child_pgid = pid;
    PgidReaper pg_reaper;
    pgid_reaper_start(&pg_reaper, pid);
    int is_tail_mode = g_cerno_tail_mode;
    const char *cap_mode = is_tail_mode
        ? (monitor_mode ? "tail-monitor" : "tail")
        : (emit_json_summary ? (monitor_mode ? "watch-monitor" : "watch") : "exec");
    CernoCaptureRecorder cap;
    cerno_capture_start(&cap, cap_mode, cmd_argc, cmd_argv);
    signal(SIGINT, forward_sig_handler);
    signal(SIGTERM, forward_sig_handler);
    signal(SIGHUP, forward_sig_handler);
    signal(SIGPIPE, SIG_IGN);

    if (in_pipe[0] >= 0) close(in_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[1]);

    const char *max_wait_env = getenv("CERNO_MAX_WAIT_MS");
    double max_wait_ms = (monitor_mode || (is_shell_wrapper && !emit_json_summary)) ? 0.0 : 120000.0;
    if (max_wait_env && *max_wait_env) {
        char *endp = NULL;
        double parsed_mw = strtod(max_wait_env, &endp);
        if (endp != max_wait_env && parsed_mw >= 0.0) max_wait_ms = parsed_mw;
    }
    const char *stall_env = getenv("CERNO_STALL_MS");
    double stall_timeout_ms = (emit_json_summary && !monitor_mode) ? 8000.0 : 0.0;
    if (stall_env && *stall_env) {
        char *endp = NULL;
        double parsed_st = strtod(stall_env, &endp);
        if (endp != stall_env && parsed_st >= 0.0) stall_timeout_ms = parsed_st;
    }
    const char *prompt_sil_env = getenv("CERNO_PROMPT_SILENCE_MS");
    double prompt_silence_ms = (prompt_sil_env && *prompt_sil_env) ? atof(prompt_sil_env) : 8.0;
    const char *quiet_env = getenv("CERNO_QUIET");
    int quiet_annotations = (quiet_env && strcmp(quiet_env, "1") == 0) ? 1 : 0;

    struct pollfd pfds[2];
    pfds[0].fd = out_pipe[0];
    pfds[0].events = POLLIN;
    pfds[1].fd = err_pipe[0];
    pfds[1].events = POLLIN;
    int open_fds = 2;

    double last_chunk_ns = now_ns();
    double last_active_ns = last_chunk_ns;
    double last_stall_poll_ns = last_chunk_ns;
    uint64_t prev_cpu_ticks = 0;
    char stall_wchan[64];
    stall_wchan[0] = '\0';

    int is_first_chunk = 1;
    size_t total_stdout = 0, total_stderr = 0;
    char tail_buf[2049];
    size_t tail_len = 0;
    tail_buf[0] = '\0';

    /* Ring of last 12 non-empty stripped lines for 1/2/3-line cycle detection & progress guarding */
    char recent_lines[12][160];
    uint64_t recent_line_hashes[12] = {0};
    int n_recent_lines = 0;
    int recent_repeat_toks = 0;
    char line_accum[160];
    size_t line_accum_len = 0;

    int interrupted_early = 0;
    int left_process_alive = 0;
    int last_is_err = 0;
    const char *interrupt_reason = "none";
    double interrupt_detect_us = 0.0;
    int child_exited = 0;
    double child_exit_ns = 0.0;
    int wstatus = 0;
    size_t next_outcome_check = 1024;
    size_t last_quiet_outcome_bytes = 0;
    int susp_fail_emitted = 0;
    int confirmed_fail_emitted = 0;
    int server_ready_emitted = 0;
    float susp_thresh = 0.80f;
    const char *susp_env = getenv("CERNO_SUSPICION_THRESHOLD");
    if (susp_env && *susp_env) {
        char *endp = NULL;
        float v = strtof(susp_env, &endp);
        if (endp != susp_env && v > 0.0f && v <= 1.0f) susp_thresh = v;
    }
    float susp_margin = 1.40f;
    const char *susp_m_env = getenv("CERNO_SUSPICION_MARGIN");
    if (susp_m_env && *susp_m_env) {
        char *endp = NULL;
        float v = strtof(susp_m_env, &endp);
        if (endp != susp_m_env && v >= 0.0f) susp_margin = v;
    }
    uint8_t rbuf[65536];
    uint16_t tok_buf[4096];

    while (!child_exited || open_fds > 0) {
        double now = now_ns();
        double elapsed_ms = (now - t_start_ns) / 1e6;
        if (max_wait_ms > 0.0 && elapsed_ms >= max_wait_ms) {
            interrupted_early = 1;
            interrupt_reason = "timeout";
            reap_pgid(pid);
            break;
        }
        /* If direct child has already exited (`sleep 6 & echo started`), drain pipes for at most 200ms
         * so background jobs holding stdout/stderr never hang the shell wrapper indefinitely!
         */
        if (child_exited && ((now - child_exit_ns) / 1e6) >= 200.0) {
            break;
        }

        int got_bytes = 0;
        if (open_fds > 0) {
            int poll_timeout_ms = (tail_len > 0 && tail_buf[tail_len - 1] != '\n') ? 2 : 10;
            int pr = poll(pfds, 2, poll_timeout_ms);
            if (pr > 0) {
                for (int ch = 0; ch < 2; ++ch) {
                    if (pfds[ch].fd < 0) continue;
                    if (pfds[ch].revents & (POLLIN | POLLHUP | POLLERR)) {
                        ssize_t nr = read(pfds[ch].fd, rbuf, sizeof(rbuf));
                        if (nr > 0) {
                            got_bytes = 1;
                            int is_err = (ch == 1);
                            last_is_err = is_err;
                            /* 1. Forward output IMMEDIATELY before any parsing or inference */
                            if (passthrough) write_all_fd(is_err ? STDERR_FILENO : STDOUT_FILENO, rbuf, (size_t)nr);
                            if (tee_fd >= 0) write_all_fd(tee_fd, rbuf, (size_t)nr);
                            if (is_err) total_stderr += (size_t)nr;
                            else total_stdout += (size_t)nr;

                            double chunk_now = now_ns();
                            double delta_ns = chunk_now - last_chunk_ns;
                            if (delta_ns < 0.0) delta_ns = 0.0;
                            float dt_ms = (float)(delta_ns / 1e6);
                            uint32_t dt_us = (delta_ns / 1e3 > 4294967295.0) ? 4294967295u : (uint32_t)(delta_ns / 1e3);
                            cerno_capture_feed_chunk(&cap, rbuf, (size_t)nr, is_err, dt_us);
                            last_chunk_ns = chunk_now;
                            last_active_ns = chunk_now;

                            double t_cerno0 = now_ns();
                            /* 2. Update tail_buf (last 2048B) */
                            if ((size_t)nr >= 2048) {
                                memcpy(tail_buf, rbuf + (nr - 2048), 2048);
                                tail_len = 2048;
                            } else {
                                if (tail_len + (size_t)nr > 2048) {
                                    size_t drop = (tail_len + (size_t)nr) - 2048;
                                    memmove(tail_buf, tail_buf + drop, tail_len - drop);
                                    tail_len -= drop;
                                }
                                memcpy(tail_buf + tail_len, rbuf, (size_t)nr);
                                tail_len += (size_t)nr;
                            }
                            tail_buf[tail_len] = '\0';

                            /* 3. Inspect line-repeat on tail (<= 1024B) and step SSM:
                             *    In watch/monitor mode (`emit_json_summary`), feed full chunks at 1024B stride
                             *    so mid-stream `cerno_outcome=FAIL` sees the exact stream without dropping bytes.
                             */
                            const uint8_t *line_ptr = (nr > 1024) ? (rbuf + (nr - 1024)) : rbuf;
                            int line_len = (nr > 1024) ? 1024 : (int)nr;

                            for (int bi = 0; bi < line_len; ++bi) {
                                char c = (char)line_ptr[bi];
                                if (c == '\n') {
                                    while (line_accum_len > 0 && isspace((unsigned char)line_accum[line_accum_len - 1])) {
                                        line_accum_len--;
                                    }
                                    line_accum[line_accum_len] = '\0';
                                    size_t start_ws = 0;
                                    while (line_accum[start_ws] && isspace((unsigned char)line_accum[start_ws])) start_ws++;
                                    if (line_accum[start_ws] != '\0') {
                                        uint64_t lhash = FNV64_OFFSET;
                                        int in_dig = 0;
                                        for (const char *lp = line_accum + start_ws; *lp; ++lp) {
                                            unsigned char uc = (unsigned char)*lp;
                                            if (isdigit(uc)) {
                                                if (!in_dig) {
                                                    lhash ^= (uint64_t)'#';
                                                    lhash *= FNV64_PRIME;
                                                    in_dig = 1;
                                                }
                                            } else {
                                                in_dig = 0;
                                                lhash ^= (uint64_t)tolower(uc);
                                                lhash *= FNV64_PRIME;
                                            }
                                        }
                                        if (n_recent_lines < 12) {
                                            recent_line_hashes[n_recent_lines] = lhash;
                                            strncpy(recent_lines[n_recent_lines++], line_accum + start_ws, 159);
                                            recent_lines[n_recent_lines - 1][159] = '\0';
                                        } else {
                                            for (int k = 0; k < 11; ++k) {
                                                recent_line_hashes[k] = recent_line_hashes[k + 1];
                                                memcpy(recent_lines[k], recent_lines[k + 1], 160);
                                            }
                                            recent_line_hashes[11] = lhash;
                                            strncpy(recent_lines[11], line_accum + start_ws, 159);
                                            recent_lines[11][159] = '\0';
                                        }
                                    }
                                    line_accum_len = 0;
                                } else if (c != '\r' && line_accum_len < 158) {
                                    line_accum[line_accum_len++] = c;
                                }
                            }

                            const uint8_t *feed_ptr = emit_json_summary ? rbuf : line_ptr;
                            size_t feed_rem = emit_json_summary ? (size_t)nr : (size_t)line_len;
                            size_t feed_off = 0;
                            while (feed_rem > 0) {
                                int piece = (feed_rem > 1024) ? 1024 : (int)feed_rem;
                                float feed_dt = (is_first_chunk || model->cmd_attn.present) ? 0.0f : dt_ms;
                                int n_toks = cerno_parser_feed(&parser, feed_ptr + feed_off, piece, is_err,
                                                               feed_dt, 0, tok_buf, 4096);
                                is_first_chunk = 0;
                                dt_ms = 0.0f;
                                if (n_toks > 0) {
                                    for (int ti = 0; ti < n_toks; ++ti) {
                                        if (tok_buf[ti] == TOK_LINE_REPEAT) {
                                            recent_repeat_toks++;
                                        } else if (tok_buf[ti] == 10 && (ti + 1 >= n_toks || tok_buf[ti + 1] != TOK_LINE_REPEAT)) {
                                            if (recent_repeat_toks > 0) recent_repeat_toks--;
                                        }
                                    }
                                    cerno_step_trunk_chunk(model, &st, tok_buf, n_toks);
                                }
                                feed_off += (size_t)piece;
                                feed_rem -= (size_t)piece;

                                /* Live mid-stream outcome=FAIL readout every 1024B when s4_preeos / watch is active */
                                size_t seen_bytes = (total_stdout + total_stderr) - feed_rem;
                                if (emit_json_summary && seen_bytes >= next_outcome_check) {
                                    while (next_outcome_check <= seen_bytes) next_outcome_check += 1024;
                                    last_quiet_outcome_bytes = seen_bytes;
                                    float oc_logits[TOTAL_LOGITS];
                                    cerno_eval_cernos(model, &st, oc_logits);
                                    float l0 = oc_logits[7], l1 = oc_logits[8], l2 = oc_logits[9];
                                    float lmax = l0 > l1 ? l0 : l1;
                                    if (l2 > lmax) lmax = l2;
                                    float e0 = expf(l0 - lmax), e1 = expf(l1 - lmax), e2 = expf(l2 - lmax);
                                    float p_fail = e2 / (e0 + e1 + e2);
                                    float other_max = l0 > l1 ? l0 : l1;
                                    float margin_fail = l2 - other_max;
                                    DecodedCernos oc_d = decode_all_cernos(oc_logits);
                                    reconcile_domain_anchors(tail_buf, 0, 0, &oc_d);
                                    int is_srv_ready = (oc_logits[6] > oc_logits[5]);
                                    int allow_fail = (!is_srv_ready && oc_d.outcome_idx == 2);
                                    int is_conf = (allow_fail && p_fail >= 0.99f && margin_fail >= 4.6f);
                                    int is_susp = (allow_fail && p_fail >= susp_thresh && margin_fail >= susp_margin);
                                    if ((is_conf && !confirmed_fail_emitted) || (is_susp && !susp_fail_emitted)) {
                                        if (is_conf) { confirmed_fail_emitted = 1; susp_fail_emitted = 1; }
                                        else { susp_fail_emitted = 1; }
                                        const char *lvl = is_conf ? "confirmed" : "suspicion";
                                        char t_esc[600];
                                        const char *t_start = (tail_len > 240) ? (tail_buf + tail_len - 240) : tail_buf;
                                        json_escape_into(t_esc, sizeof(t_esc), t_start, 240);
                                        double cur_sec = (now_ns() - t_start_ns) / 1e9;
                                        cerno_capture_record_alert(&cap, "mid_stream_fail", lvl, seen_bytes, cur_sec * 1e3, p_fail, margin_fail);
                                        if (monitor_mode) {
                                            printf("{\"event\":\"mid_stream_fail\",\"level\":\"%s\",\"signal\":\"outcome=FAIL\",\"probability\":%.4f,\"margin\":%.2f,\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                                                   lvl, p_fail, margin_fail, seen_bytes, cur_sec, t_esc);
                                            fflush(stdout);
                                        } else if (!quiet_annotations) {
                                            fprintf(stderr, "[CERNO_ALERT] mid_stream_fail level=%s outcome=FAIL prob=%.4f margin=%.2f bytes=%zu\n",
                                                    lvl, p_fail, margin_fail, seen_bytes);
                                            fflush(stderr);
                                        }
                                        if ((fail_fast || (monitor_mode && wake_on_alert)) && is_conf) {
                                            interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                                            interrupted_early = 1;
                                            interrupt_reason = "cerno.outcome_fail";
                                            if (!fail_fast && keep_server_alive) {
                                                left_process_alive = 1;
                                            } else {
                                                reap_pgid(pid);
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            cerno_infer_ns += (now_ns() - t_cerno0);
                            if (interrupted_early) break;
                        } else if (nr == 0 || (nr < 0 && errno != EINTR && errno != EAGAIN)) {
                            close(pfds[ch].fd);
                            pfds[ch].fd = -1;
                            open_fds--;
                        }
                    }
                }
            }
            if (interrupted_early) break;
        } else {
            /* Child closed stdout/stderr FDs (`exec 1>&- 2>&-`), wait with 1ms sleep while checking max_wait_ms */
            struct timespec ts = {0, 1000000L}; /* 1 ms */
            nanosleep(&ts, NULL);
        }

        /* Quiet-settle mid-stream outcome=FAIL check for short (<1KB or tail-chunk) failures while process keeps running */
        if (!child_exited && emit_json_summary && !got_bytes) {
            size_t seen_bytes = total_stdout + total_stderr;
            double quiet_ms = (now_ns() - last_chunk_ns) / 1e6;
            if (seen_bytes > last_quiet_outcome_bytes && quiet_ms >= 300.0) {
                last_quiet_outcome_bytes = seen_bytes;
                float oc_logits[TOTAL_LOGITS];
                cerno_eval_cernos(model, &st, oc_logits);
                float l0 = oc_logits[7], l1 = oc_logits[8], l2 = oc_logits[9];
                float lmax = l0 > l1 ? l0 : l1;
                if (l2 > lmax) lmax = l2;
                float e0 = expf(l0 - lmax), e1 = expf(l1 - lmax), e2 = expf(l2 - lmax);
                float p_fail = e2 / (e0 + e1 + e2);
                float other_max = l0 > l1 ? l0 : l1;
                float margin_fail = l2 - other_max;
                DecodedCernos oc_d = decode_all_cernos(oc_logits);
                reconcile_domain_anchors(tail_buf, 0, 0, &oc_d);
                int is_srv_ready = (oc_logits[6] > oc_logits[5]);
                int allow_fail = (!is_srv_ready && oc_d.outcome_idx == 2);
                int is_conf = (allow_fail && p_fail >= 0.99f && margin_fail >= 4.6f);
                int is_susp = (allow_fail && p_fail >= susp_thresh && margin_fail >= susp_margin);
                if ((is_conf && !confirmed_fail_emitted) || (is_susp && !susp_fail_emitted)) {
                    if (is_conf) { confirmed_fail_emitted = 1; susp_fail_emitted = 1; }
                    else { susp_fail_emitted = 1; }
                    const char *lvl = is_conf ? "confirmed" : "suspicion";
                    char t_esc[600];
                    const char *t_start = (tail_len > 240) ? (tail_buf + tail_len - 240) : tail_buf;
                    json_escape_into(t_esc, sizeof(t_esc), t_start, 240);
                    double cur_sec = (now_ns() - t_start_ns) / 1e9;
                    cerno_capture_record_alert(&cap, "mid_stream_fail", lvl, seen_bytes, cur_sec * 1e3, p_fail, margin_fail);
                    if (monitor_mode) {
                        printf("{\"event\":\"mid_stream_fail\",\"level\":\"%s\",\"signal\":\"outcome=FAIL\",\"probability\":%.4f,\"margin\":%.2f,\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                               lvl, p_fail, margin_fail, seen_bytes, cur_sec, t_esc);
                        fflush(stdout);
                    } else if (!quiet_annotations) {
                        fprintf(stderr, "[CERNO_ALERT] mid_stream_fail level=%s outcome=FAIL prob=%.4f margin=%.2f bytes=%zu\n",
                                lvl, p_fail, margin_fail, seen_bytes);
                        fflush(stderr);
                    }
                    if ((fail_fast || (monitor_mode && wake_on_alert)) && is_conf) {
                        interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                        interrupted_early = 1;
                        interrupt_reason = "cerno.outcome_fail";
                        if (!fail_fast && keep_server_alive) {
                            left_process_alive = 1;
                        } else {
                            reap_pgid(pid);
                        }
                        break;
                    }
                }
            }
        }

        if (!child_exited) {
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            if (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOHANG | WNOWAIT) == 0 && si.si_pid == pid) {
                child_exited = 1;
                child_exit_ns = now_ns();
            }
        }

        /* Check live edge interrupts ONLY while child process is still running (`!child_exited`) */
        if (!child_exited && open_fds > 0) {
            double t_chk0 = now_ns();
            double cur_elapsed_ms = (t_chk0 - t_start_ns) / 1e6;
            double silence_ms = (t_chk0 - last_chunk_ns) / 1e6;

            if ((total_stdout + total_stderr) > 0) {
                /* 1. Neural + FNV-1a <LINE_REPEAT> Hang/Retry Loop Interrupt:
                 *    Catches 1-line (4x), 2-line (3x), and 3-line (3x) cyclic loops even when timestamps,
                 *    attempt counters, ports, or PIDs increment each iteration!
                 */
                int is_cycle_loop = 0;
                if (n_recent_lines >= 4) {
                    uint64_t h_last = recent_line_hashes[n_recent_lines - 1];
                    if (recent_line_hashes[n_recent_lines - 2] == h_last &&
                        recent_line_hashes[n_recent_lines - 3] == h_last &&
                        recent_line_hashes[n_recent_lines - 4] == h_last) {
                        is_cycle_loop = 1;
                    }
                }
                for (int period = 2; period <= 3 && !is_cycle_loop; ++period) {
                    int need = period * 3;
                    if (n_recent_lines >= need) {
                        int base = n_recent_lines - need;
                        int cyc_ok = 1;
                        for (int k = period; k < need; ++k) {
                            if (recent_line_hashes[base + k] != recent_line_hashes[base + (k % period)]) {
                                cyc_ok = 0;
                                break;
                            }
                        }
                        if (cyc_ok) is_cycle_loop = 1;
                    }
                }
                if ((recent_repeat_toks >= 2 || is_cycle_loop) && n_recent_lines >= 4 && cur_elapsed_ms >= 120.0) {
                    int benign_progress = 0;
                    for (int k = 0; k < n_recent_lines; ++k) {
                        if (strstr(recent_lines[k], "... ok") != NULL ||
                            strstr(recent_lines[k], "PASSED") != NULL ||
                            str_contains_ci(recent_lines[k], "compiling ") ||
                            str_contains_ci(recent_lines[k], "building ") ||
                            str_contains_ci(recent_lines[k], "completed ")) {
                            benign_progress = 1;
                            break;
                        }
                    }
                    const char *last_rline = recent_lines[n_recent_lines - 1];
                    int has_alnum = 0;
                    for (const char *p = last_rline; *p; ++p) {
                        if (isalnum((unsigned char)*p)) { has_alnum = 1; break; }
                    }
                    if (!benign_progress && has_alnum && strlen(last_rline) > 10) {
                        float live_logits[TOTAL_LOGITS];
                        float loop_logits[TOTAL_LOGITS];
                        cerno_eval_cernos(model, &st, live_logits);
                        cerno_probe_token(model, &st, TOK_LINE_REPEAT, loop_logits);
                        if ((loop_logits[13] - loop_logits[12]) >= 1.2f || (live_logits[13] - live_logits[12]) >= 1.2f) {
                            cerno_infer_ns += (now_ns() - t_chk0);
                            interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                            interrupted_early = 1;
                            interrupt_reason = "cerno.hang_loop";
                            cerno_capture_record_alert(&cap, "hang_loop", "confirmed", total_stdout + total_stderr, (now_ns() - t_start_ns) / 1e6, 1.0f, loop_logits[13] - loop_logits[12]);
                            reap_pgid(pid);
                            break;
                        }
                    }
                }

                /* 2. Neural + Kernel Syscall Interactive Stdin Prompt Interrupt:
                 *    Combines kernel proof of stdin wait (`SYS_read(0,...)` / `tty_read` / `select` / `ep_poll`)
                 *    with the `cerno.prompt` & `cerno.auth_required` neural heads.
                 */
                const char *env_noninter = getenv("CERNO_NONINTERACTIVE");
                int stdin_non_interactive = use_held_stdin || (!isatty(STDIN_FILENO)) || emit_json_summary ||
                                            !is_shell_wrapper ||
                                            (env_noninter && strcmp(env_noninter, "1") == 0);
                if (stdin_non_interactive && tail_len > 0 && tail_buf[tail_len - 1] != '\n') {
                    int kernel_stdin_blocked = is_pid_blocked_on_stdin(pid, 0);
                    if (!kernel_stdin_blocked && got_bytes) {
                        for (int y = 0; y < 8 && !kernel_stdin_blocked; ++y) {
                            sched_yield();
                            kernel_stdin_blocked = is_pid_blocked_on_stdin(pid, 0);
                        }
                    }
                    if (kernel_stdin_blocked >= 2 || (!got_bytes && silence_ms >= prompt_silence_ms && kernel_stdin_blocked >= 1)) {
                        uint16_t probe_tok = (silence_ms >= 1000.0) ? TOK_DT_2S : TOK_DT_100MS;
                        float probe_logits[TOTAL_LOGITS];
                        cerno_probe_token(model, &st, probe_tok, probe_logits);
                        DecodedCernos pd = decode_all_cernos(probe_logits);
                        reconcile_domain_anchors(tail_buf, 0, 0, &pd);

                        int prompt_confirmed = 0;
                        if (kernel_stdin_blocked == 2 && (pd.prompt_b || pd.best_state == 3) && pd.margin >= 1.2f) {
                            prompt_confirmed = 1;
                        } else if (kernel_stdin_blocked == 1 && silence_ms >= 180.0 &&
                                   pd.prompt_b && pd.best_state == 3 && pd.margin >= 1.5f &&
                                   has_pid_tree_listening_socket(pid) != 1) {
                            prompt_confirmed = 1;
                        }
                        if (!prompt_confirmed) {
                            /* If noisy prior progress lines (e.g. `..+.++++++\n`) diluted rolling `&st`,
                             * evaluate the clean unterminated final line on a scratch SSM state.
                             */
                            const char *last_nl = strrchr(tail_buf, '\n');
                            if (last_nl != NULL && last_nl[1] != '\0') {
                                size_t flen = strlen(last_nl + 1);
                                if (flen >= 2 && flen <= 160) {
                                    CernibundusState line_st;
                                    cerno_reset_state(&line_st);
                                    CernibundusStreamParser line_parser;
                                    cerno_parser_init(&line_parser);
                                    uint16_t line_toks[512];
                                    int nl_toks = cerno_parser_feed(&line_parser, (const uint8_t *)(last_nl + 1),
                                                                    (int)flen, last_is_err, 0.0f, 0, line_toks, 512);
                                    if (nl_toks > 0) {
                                        cerno_step_trunk_chunk(model, &line_st, line_toks, nl_toks);
                                        cerno_probe_token(model, &line_st, probe_tok, probe_logits);
                                        pd = decode_all_cernos(probe_logits);
                                        reconcile_domain_anchors(last_nl + 1, 0, 0, &pd);
                                        if (kernel_stdin_blocked == 2 && (pd.prompt_b || pd.best_state == 3) && pd.margin >= 1.2f) {
                                            prompt_confirmed = 1;
                                        } else if (kernel_stdin_blocked == 1 && silence_ms >= 180.0 &&
                                                   pd.prompt_b && pd.best_state == 3 && pd.margin >= 1.5f &&
                                                   has_pid_tree_listening_socket(pid) != 1) {
                                            prompt_confirmed = 1;
                                        }
                                    }
                                }
                            }
                        }
                        if (prompt_confirmed) {
                            cerno_infer_ns += (now_ns() - t_chk0);
                            interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                            interrupted_early = 1;
                            interrupt_reason = pd.auth_req ? "cerno.auth_required+prompt" : "cerno.prompt";
                            cerno_capture_record_alert(&cap, pd.auth_req ? "auth_prompt" : "prompt", "confirmed", total_stdout + total_stderr, (now_ns() - t_start_ns) / 1e6, 1.0f, pd.margin);
                            reap_pgid(pid);
                            break;
                        }
                    }
                }

                /* 3. Neural + Kernel TCP_LISTEN Socket Dev-Server Ready Detection:
                 *    Requires `cerno.server_ready`, >=350ms post-banner quiet settle, an actual kernel
                 *    LISTEN socket owned by the process tree, and no in-flight HTTP access logs (which
                 *    indicate an integration test suite actively exercising a fixture server).
                 */
                if (emit_json_summary && !got_bytes && silence_ms >= 350.0 &&
                    !(monitor_mode && server_ready_emitted) &&
                    strstr(tail_buf, "HTTP/1.1\" ") == NULL && strstr(tail_buf, "HTTP/1.0\" ") == NULL) {
                    float srv_logits[TOTAL_LOGITS];
                    cerno_probe_token(model, &st, TOK_DT_100MS, srv_logits);
                    DecodedCernos sd = decode_all_cernos(srv_logits);
                    if (sd.srv_ready && (sd.best_state == 0 || sd.best_state == 1) && !sd.hang_l && !sd.prompt_b) {
                        int listen_state = has_pid_tree_listening_socket(pid);
                        if (listen_state == 1 || (listen_state < 0 && sd.margin >= 3.0f && silence_ms >= 450.0)) {
                            if (monitor_mode) {
                                server_ready_emitted = 1;
                                char t_esc[600];
                                const char *t_start = (tail_len > 240) ? (tail_buf + tail_len - 240) : tail_buf;
                                json_escape_into(t_esc, sizeof(t_esc), t_start, 240);
                                double cur_sec = (now_ns() - t_start_ns) / 1e9;
                                size_t seen_bytes = total_stdout + total_stderr;
                                cerno_capture_record_alert(&cap, "server_ready", "confirmed", seen_bytes, cur_sec * 1e3, 1.0f, sd.margin);
                                printf("{\"event\":\"server_ready\",\"signal\":\"server_ready=1\",\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                                       seen_bytes, cur_sec, t_esc);
                                fflush(stdout);
                                if (wake_on_alert) {
                                    cerno_infer_ns += (now_ns() - t_chk0);
                                    interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                                    interrupted_early = 1;
                                    interrupt_reason = "cerno.server_ready";
                                    if (keep_server_alive) {
                                        left_process_alive = 1;
                                    } else {
                                        reap_pgid(pid);
                                    }
                                    break;
                                }
                            } else {
                                cerno_infer_ns += (now_ns() - t_chk0);
                                interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                                interrupted_early = 1;
                                interrupt_reason = "cerno.server_ready";
                                cerno_capture_record_alert(&cap, "server_ready", "confirmed", total_stdout + total_stderr, (now_ns() - t_start_ns) / 1e6, 1.0f, sd.margin);
                                if (keep_server_alive) {
                                    left_process_alive = 1;
                                } else {
                                    reap_pgid(pid);
                                }
                                break;
                            }
                        }
                    }
                }
            }

            /* 4. Silent Stall / Deadlock Detector (`cerno.stall`):
             *    Polls conserved process-tree CPU ticks (`utime + stime + cutime + cstime`) + R/D state every 50ms.
             *    Active CPU compilation (`delta_ticks > 0`) resets `last_active_ns`, whereas frozen
             *    futex/pipe/socket deadlocks with 0 CPU progress trigger `cerno.stall` cleanly!
             */
            if (stall_timeout_ms > 0.0 && !got_bytes && ((t_chk0 - last_stall_poll_ns) / 1e6) >= 50.0) {
                last_stall_poll_ns = t_chk0;
                uint64_t cur_ticks = 0;
                int has_run_or_disk = 0;
                stall_wchan[0] = '\0';
                inspect_pid_tree_activity(pid, 0, &cur_ticks, &has_run_or_disk, stall_wchan, sizeof(stall_wchan));
                if (cur_ticks > prev_cpu_ticks || has_run_or_disk) {
                    prev_cpu_ticks = cur_ticks;
                    last_active_ns = t_chk0;
                } else {
                    if (cur_ticks < prev_cpu_ticks) prev_cpu_ticks = cur_ticks;
                    if (((t_chk0 - last_active_ns) / 1e6) >= stall_timeout_ms) {
                        if (has_pid_tree_listening_socket(pid) != 1) {
                            cerno_infer_ns += (now_ns() - t_chk0);
                            interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                            interrupted_early = 1;
                            interrupt_reason = "cerno.stall";
                            cerno_capture_record_alert(&cap, "stall", "confirmed", total_stdout + total_stderr, (now_ns() - t_start_ns) / 1e6, 1.0f, 0.0f);
                            reap_pgid(pid);
                            break;
                        }
                    }
                }
            }
            cerno_infer_ns += (now_ns() - t_chk0);
        }
    }

    if (in_pipe[1] >= 0) close(in_pipe[1]);
    if (pfds[0].fd >= 0) close(pfds[0].fd);
    if (pfds[1].fd >= 0) close(pfds[1].fd);

    double t_fin0 = now_ns();
    /* Flush any pending partial CSI/CR sequence in parser before final evaluation */
    for (int ch = 0; ch < 2; ++ch) {
        if (parser.pending_len[ch] > 0) {
            int n_fl = cerno_parser_feed(&parser, NULL, 0, ch, 0.0f, 1, tok_buf, 4096);
            if (n_fl > 0) {
                cerno_step_trunk_chunk(model, &st, tok_buf, n_fl);
            }
        }
    }

    if (tee_fd >= 0) {
        close(tee_fd);
        tee_fd = -1;
    }

    int exit_code = 125;
    int exit_signal = 0;
    int killed_by_sigkill = 0;
    if (!interrupted_early) {
        if (!child_exited) {
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            while (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOWAIT) < 0 && errno == EINTR) {}
            if (child_exit_ns == 0.0) child_exit_ns = now_ns();
            child_exited = 1;
        }
        pgid_reaper_disarm(&pg_reaper);
        if (waitpid(pid, &wstatus, 0) > 0) {
            if (child_exit_ns == 0.0) child_exit_ns = now_ns();
            if (WIFEXITED(wstatus)) {
                exit_code = WEXITSTATUS(wstatus);
            } else if (WIFSIGNALED(wstatus)) {
                int sig = WTERMSIG(wstatus);
                exit_signal = sig;
                exit_code = 128 + sig;
                if (sig == SIGKILL) killed_by_sigkill = 1;
            }
        } else {
            child_exited = 0;
        }
    } else {
        pgid_reaper_disarm(&pg_reaper);
        child_exit_ns = now_ns();
    }

    /* Finalize Cernibundus evaluation */
    float final_logits[TOTAL_LOGITS];
    if ((total_stdout + total_stderr) > 0 || !interrupted_early) {
        uint16_t fin_tok = !interrupted_early
            ? (model->cmd_attn.present ? TOK_EOS : exit_code_to_token(exit_code))
            : (strcmp(interrupt_reason, "cerno.stall") == 0 ? TOK_DT_10S_IDLE : TOK_DT_100MS);
        cerno_probe_token(model, &st, fin_tok, final_logits);
    } else {
        memset(final_logits, 0, sizeof(final_logits));
        final_logits[0] = 10.0f;
    }
    DecodedCernos raw_out = decode_all_cernos(final_logits);
    DecodedCernos fd_out = raw_out;
    reconcile_domain_anchors(tail_buf, exit_code, !interrupted_early, &fd_out);
    if (!interrupted_early && (killed_by_sigkill || exit_code == 137) && fd_out.rk_idx == 0) {
        fd_out.rk_idx = 1; /* External/kernel SIGKILL (exit 137) -> OOM_KILLED */
    }
    cerno_infer_ns += (now_ns() - t_fin0);

    if (interrupted_early) {
        if (strcmp(interrupt_reason, "timeout") == 0) {
            fd_out.best_state = 2; /* FAILED (timeout) */
            fd_out.hang_l = 0;
            fd_out.outcome_idx = 2; /* FAIL */
            exit_code = 124;
            if (!quiet_annotations && !emit_json_summary) {
                char msg[256];
                int n = snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: timeout=TRUE | Process exceeded CERNO_MAX_WAIT_MS (%.0fms); terminated process group]\n", max_wait_ms);
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strcmp(interrupt_reason, "cerno.outcome_fail") == 0) {
            fd_out.best_state = 2; /* FAILED */
            fd_out.outcome_idx = 2; /* FAIL */
            exit_code = 1;
        } else if (strcmp(interrupt_reason, "cerno.hang_loop") == 0) {
            fd_out.best_state = 4; /* STUCK_LOOP */
            fd_out.hang_l = 1;
            fd_out.outcome_idx = 0;
            if (!quiet_annotations && !emit_json_summary) {
                char msg[256];
                int n = snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: cerno.hang_loop=TRUE | Infinite retry/lock loop detected; terminated process group]\n");
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strcmp(interrupt_reason, "cerno.stall") == 0) {
            fd_out.best_state = 4; /* STUCK_LOOP */
            fd_out.hang_l = 1;
            fd_out.outcome_idx = 0;
            exit_code = 124;
            if (!quiet_annotations && !emit_json_summary) {
                char msg[280];
                int n = snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: cerno.stall=TRUE | Silent deadlock/stall with 0 CPU progress (wchan=%s); terminated process group]\n",
                                 stall_wchan[0] ? stall_wchan : "sleep");
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strstr(interrupt_reason, "prompt") != NULL) {
            fd_out.best_state = 3; /* NEEDS_INPUT */
            fd_out.prompt_b = 1;
            fd_out.outcome_idx = 0;
            fd_out.auth_req = (strcmp(interrupt_reason, "cerno.auth_required+prompt") == 0) ? 1 : 0;
            if (!quiet_annotations && !emit_json_summary) {
                char msg[320];
                int n = snprintf(
                    msg, sizeof(msg),
                    "\n[CERNO INTERRUPT: cerno.prompt=TRUE cerno.auth_required=%s | Process blocked waiting on interactive stdin; terminated in %.2fms]\n",
                    fd_out.auth_req ? "TRUE" : "FALSE",
                    interrupt_detect_us / 1e3
                );
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strcmp(interrupt_reason, "cerno.server_ready") == 0) {
            fd_out.best_state = 1; /* SUCCEEDED */
            fd_out.srv_ready = 1;
            fd_out.outcome_idx = 1; /* PASS */
            exit_code = 0;
        }
    } else if (exit_code != 0 && !quiet_annotations && !emit_json_summary) {
        /* Post-exit specialist cerno annotations on non-zero exit (silent when normal!) */
        char msg[320];
        int n = 0;
        if (fd_out.auth_req) {
            n = snprintf(msg, sizeof(msg), "\n[CERNO: cerno.auth_required=TRUE | Authentication/credential failure detected. Do not retry blindly; authenticate or check credentials.]\n");
        } else if (fd_out.rk_idx != 0) {
            n = snprintf(msg, sizeof(msg), "\n[CERNO: cerno.resource_kill=%s | Process failed due to system resource exhaustion (OOM/Disk), not a code bug.]\n", RK_NAMES[fd_out.rk_idx]);
        } else if (fd_out.gc_idx != 0) {
            n = snprintf(msg, sizeof(msg), "\n[CERNO: cerno.git_conflict=%s | Git conflict, non-fast-forward rejection, or repository lock detected.]\n", GC_NAMES[fd_out.gc_idx]);
        }
        if (n > 0) {
            write_all_fd(STDERR_FILENO, msg, (size_t)n);
        }
    }

    double cerno_infer_us = cerno_infer_ns / 1e3;
    double cerno_overhead_us = (cerno_setup_ns + cerno_infer_ns) / 1e3;
    double total_ms = (now_ns() - t_start_ns) / 1e6;
    double child_wall_ms = (child_exit_ns > t_start_ns) ? ((child_exit_ns - t_start_ns) / 1e6) : total_ms;

    cerno_capture_finalize(
        &cap, model, is_tail_mode, monitor_mode, wake_on_alert, fail_fast, keep_server_alive,
        max_wait_ms, stall_timeout_ms, child_exited, exit_code, exit_signal,
        interrupted_early, interrupt_reason, left_process_alive, stall_wchan,
        total_stdout, total_stderr, total_ms, child_wall_ms, cerno_overhead_us, cerno_infer_us,
        final_logits, &raw_out, &fd_out
    );

    const char *rec_action = "PROCEED";
    char guidance_raw[384];
    guidance_raw[0] = '\0';
    build_agent_guidance(&fd_out, exit_code, interrupted_early, interrupt_reason, stall_wchan,
                         total_ms, &rec_action, guidance_raw, sizeof(guidance_raw));

    /* Atomic O_APPEND JSONL flight-recorder telemetry when CERNO_LOG_PATH is set */
    const char *log_path = getenv("CERNO_LOG_PATH");
    if (log_path && *log_path) {
        int lfd = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (lfd >= 0) {
            char cmd_esc[512];
            char tail_esc[512];
            const char *raw_cmd = cmd_argv[0];
            for (int ai = 0; ai + 1 < cmd_argc; ++ai) {
                if (strcmp(cmd_argv[ai], "-c") == 0 || strcmp(cmd_argv[ai], "-lc") == 0 || strcmp(cmd_argv[ai], "-ec") == 0) {
                    raw_cmd = cmd_argv[ai + 1];
                    break;
                }
            }
            json_escape_into(cmd_esc, sizeof(cmd_esc), raw_cmd, 240);
            const char *tail_start = (tail_len > 200) ? (tail_buf + tail_len - 200) : tail_buf;
            json_escape_into(tail_esc, sizeof(tail_esc), tail_start, 200);
            char jline[2400];
            int jlen = snprintf(
                jline, sizeof(jline),
                "{\"cmd\":\"%s\",\"exit_code\":%d,\"cerno_overhead_us\":%.2f,\"cerno_infer_us\":%.2f,\"interrupt_detect_us\":%.2f,\"child_wall_ms\":%.2f,\"elapsed_ms\":%.2f,\"stdout_bytes\":%zu,\"stderr_bytes\":%zu,"
                "\"interrupted_early\":%s,\"interrupt_reason\":\"%s\",\"recommended_action\":\"%s\","
                "\"cerno.state\":\"%s\",\"cerno.auth_required\":%s,\"cerno.resource_kill\":\"%s\","
                "\"cerno.git_conflict\":\"%s\",\"cerno.prompt\":%s,\"cerno.hang_loop\":%s,"
                "\"cerno.server_ready\":%s,\"cerno.outcome\":\"%s\",\"logit_margin\":%.4f,\"tail\":\"%s\"}\n",
                cmd_esc, exit_code, cerno_overhead_us, cerno_infer_us, interrupt_detect_us, child_wall_ms, total_ms, total_stdout, total_stderr,
                interrupted_early ? "true" : "false", interrupt_reason, rec_action,
                STATE_NAMES[fd_out.best_state],
                fd_out.auth_req ? "true" : "false",
                RK_NAMES[fd_out.rk_idx],
                GC_NAMES[fd_out.gc_idx],
                fd_out.prompt_b ? "true" : "false",
                fd_out.hang_l ? "true" : "false",
                fd_out.srv_ready ? "true" : "false",
                OUTCOME_NAMES[fd_out.outcome_idx],
                fd_out.margin,
                tail_esc
            );
            if (jlen > 0 && (size_t)jlen < sizeof(jline)) {
                write_all_fd(lfd, jline, (size_t)jlen);
            }
            close(lfd);
        }
    }

    if (emit_json_summary) {
        char tail_esc[600];
        char guidance_esc[512];
        char wchan_esc[96];
        const char *tail_start = (tail_len > 240) ? (tail_buf + tail_len - 240) : tail_buf;
        json_escape_into(tail_esc, sizeof(tail_esc), tail_start, 240);
        json_escape_into(guidance_esc, sizeof(guidance_esc), guidance_raw, strlen(guidance_raw));
        json_escape_into(wchan_esc, sizeof(wchan_esc), stall_wchan, strlen(stall_wchan));
        int should_int = (fd_out.best_state != 0 && fd_out.margin >= 1.0f) || interrupted_early;
        if (monitor_mode) {
            printf("{\"event\":\"%s\",\"exit_code\":%d,\"reason\":\"%s\",\"cerno_state\":\"%s\",\"cerno_outcome\":\"%s\",\"mid_stream_fail\":%s,\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                   interrupted_early ? "interrupted" : "exited",
                   exit_code,
                   interrupt_reason,
                   STATE_NAMES[fd_out.best_state],
                   OUTCOME_NAMES[fd_out.outcome_idx],
                   (susp_fail_emitted || confirmed_fail_emitted) ? "true" : "false",
                   total_stdout + total_stderr,
                   total_ms / 1e3,
                   tail_esc);
            fflush(stdout);
            free(sh_argv);
            cerno_free_model(model);
            return exit_code;
        }
        printf("{\n");
        printf("  \"tool\": \"cerno.state\",\n");
        printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
        printf("  \"cerno.state\": \"%s\",\n", STATE_NAMES[fd_out.best_state]);
        printf("  \"cerno_state\": \"%s\",\n", STATE_NAMES[fd_out.best_state]);
        printf("  \"recommended_action\": \"%s\",\n", rec_action);
        printf("  \"agent_guidance\": \"%s\",\n", guidance_esc);
        printf("  \"confidence\": %.4f,\n", fd_out.confidence);
        printf("  \"logit_margin\": %.4f,\n", fd_out.margin);
        printf("  \"should_interrupt\": %s,\n", should_int ? "true" : "false");
        printf("  \"cerno.server_ready\": %s,\n", fd_out.srv_ready ? "true" : "false");
        printf("  \"cerno_server_ready\": %s,\n", fd_out.srv_ready ? "true" : "false");
        printf("  \"cerno.outcome\": \"%s\",\n", OUTCOME_NAMES[fd_out.outcome_idx]);
        printf("  \"cerno_outcome\": \"%s\",\n", OUTCOME_NAMES[fd_out.outcome_idx]);
        printf("  \"cerno.prompt\": %s,\n", fd_out.prompt_b ? "true" : "false");
        printf("  \"cerno_prompt\": %s,\n", fd_out.prompt_b ? "true" : "false");
        printf("  \"cerno.hang_loop\": %s,\n", fd_out.hang_l ? "true" : "false");
        printf("  \"cerno_hang_loop\": %s,\n", fd_out.hang_l ? "true" : "false");
        printf("  \"cerno.auth_required\": %s,\n", fd_out.auth_req ? "true" : "false");
        printf("  \"cerno_auth_required\": %s,\n", fd_out.auth_req ? "true" : "false");
        printf("  \"cerno.resource_kill\": \"%s\",\n", RK_NAMES[fd_out.rk_idx]);
        printf("  \"cerno_resource_kill\": \"%s\",\n", RK_NAMES[fd_out.rk_idx]);
        printf("  \"cerno.git_conflict\": \"%s\",\n", GC_NAMES[fd_out.gc_idx]);
        printf("  \"cerno_git_conflict\": \"%s\",\n", GC_NAMES[fd_out.gc_idx]);
        printf("  \"process_alive\": %s,\n", left_process_alive ? "true" : "false");
        if (left_process_alive) {
            printf("  \"server_pid\": %d,\n", (int)pid);
        }
        printf("  \"interrupted_early\": %s,\n", interrupted_early ? "true" : "false");
        printf("  \"interrupt_reason\": \"%s\",\n", interrupt_reason);
        if (stall_wchan[0] != '\0') {
            printf("  \"kernel_wchan\": \"%s\",\n", wchan_esc);
        }
        printf("  \"cerno_overhead_us\": %.2f,\n", cerno_overhead_us);
        printf("  \"cerno_infer_us\": %.2f,\n", cerno_infer_us);
        printf("  \"interrupt_detect_us\": %.2f,\n", interrupt_detect_us);
        printf("  \"child_wall_ms\": %.2f,\n", child_wall_ms);
        printf("  \"elapsed_sec\": %.4f,\n", total_ms / 1e3);
        printf("  \"exit_code\": %d,\n", exit_code);
        printf("  \"tail_preview\": \"%s\"\n", tail_esc);
        printf("}\n");
        fflush(stdout);
        free(sh_argv);
        cerno_free_model(model);
        if (strcmp(interrupt_reason, "cerno.server_ready") == 0) return 0;
        if (fd_out.best_state == 2) return 1;
        if (fd_out.best_state == 3 || fd_out.best_state == 4 || interrupted_early) return 2;
        return 0;
    }

    free(sh_argv);
    cerno_free_model(model);
    return exit_code;
}

static int run_cerno_acp_harness(const char *model_path, int cmd_argc, char **cmd_argv) {
    if (cmd_argc <= 0 || !cmd_argv || !cmd_argv[0]) return 1;

    int out_pipe[2], err_pipe[2];
    if (pipe(out_pipe) < 0) return 1;
    if (pipe(err_pipe) < 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        return 1;
    }

    double t_load0 = now_ns();
    CernibundusModel *model = cerno_load_model(model_path);
    CernibundusState st;
    cerno_reset_state(&st);
    CernibundusStreamParser parser;
    cerno_parser_init(&parser);
    double cerno_setup_ns = now_ns() - t_load0;
    double cerno_infer_ns = 0.0;

    int ready_pipe[2] = {-1, -1};
    int has_ready_pipe = (pipe(ready_pipe) == 0);
    if (has_ready_pipe) {
        fcntl(ready_pipe[0], F_SETFD, FD_CLOEXEC);
        fcntl(ready_pipe[1], F_SETFD, FD_CLOEXEC);
    }

    pid_t parent_pid = getpid();
    double t_start_ns = now_ns();
    pid_t pid = fork();
    if (pid < 0) {
        if (has_ready_pipe) { close(ready_pipe[0]); close(ready_pipe[1]); }
        cerno_free_model(model);
        return 1;
    }
    if (pid == 0) {
        if (has_ready_pipe) close(ready_pipe[0]);
#ifdef __linux__
        prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
        if (getppid() != parent_pid) {
            _exit(128 + SIGTERM);
        }
        setpgid(0, 0);
        if (has_ready_pipe) close(ready_pipe[1]);
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        signal(SIGQUIT, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]);
        close(out_pipe[1]);
        close(err_pipe[0]);
        close(err_pipe[1]);
        execvp(cmd_argv[0], cmd_argv);
        _exit(127);
    }

    if (has_ready_pipe) {
        close(ready_pipe[1]);
        char rb = 0;
        while (read(ready_pipe[0], &rb, 1) < 0 && errno == EINTR) {}
        close(ready_pipe[0]);
    }
    setpgid(pid, pid);
    g_child_pgid = pid;
    PgidReaper pg_reaper;
    pgid_reaper_start(&pg_reaper, pid);
    signal(SIGINT, forward_sig_handler);
    signal(SIGTERM, forward_sig_handler);
    signal(SIGHUP, forward_sig_handler);

    close(out_pipe[1]);
    close(err_pipe[1]);

    const char *step_sil_env = getenv("CERNO_ACP_STEP_SILENCE_MS");
    double step_silence_ms = (step_sil_env && *step_sil_env) ? atof(step_sil_env) : 45000.0;
    const char *max_wait_env = getenv("CERNO_MAX_WAIT_MS");
    double max_wait_ms = (max_wait_env && *max_wait_env) ? atof(max_wait_env) : 3600000.0;

    struct pollfd pfds[2];
    pfds[0].fd = out_pipe[0];
    pfds[0].events = POLLIN;
    pfds[1].fd = err_pipe[0];
    pfds[1].events = POLLIN;
    int open_fds = 2;

    double last_chunk_ns = now_ns();
    int is_first_chunk = 1;
    size_t total_stdout = 0, total_stderr = 0;
    char tail_buf[2049];
    size_t tail_len = 0;
    tail_buf[0] = '\0';

    int saw_step_done_pending_turn = 0;
    double step_done_ns = 0.0;
    int interrupted_early = 0;
    const char *interrupt_reason = "none";
    double interrupt_detect_us = 0.0;
    int child_exited = 0;
    int wstatus = 0;
    uint8_t rbuf[2048];
    uint16_t tok_buf[8208];

    while (!child_exited || open_fds > 0) {
        double now = now_ns();
        if ((now - t_start_ns) / 1e6 >= max_wait_ms) {
            interrupted_early = 1;
            interrupt_reason = "acp.timeout";
            reap_pgid(pid);
            break;
        }

        if (open_fds > 0) {
            int pr = poll(pfds, 2, 10);
            if (pr > 0) {
                for (int ch = 0; ch < 2; ++ch) {
                    if (pfds[ch].fd < 0) continue;
                    if (pfds[ch].revents & (POLLIN | POLLHUP | POLLERR)) {
                        ssize_t nr = read(pfds[ch].fd, rbuf, 1024);
                        if (nr > 0) {
                            int is_err = (ch == 1);
                            /* Transparently forward stdout and stderr without ever injecting text */
                            write_all_fd(is_err ? STDERR_FILENO : STDOUT_FILENO, rbuf, (size_t)nr);
                            if (is_err) total_stderr += (size_t)nr;
                            else total_stdout += (size_t)nr;

                            double chunk_now = now_ns();
                            float dt_sec = (float)((chunk_now - last_chunk_ns) / 1e9);
                            last_chunk_ns = chunk_now;

                            double t_c0 = now_ns();
                            if ((size_t)nr >= 2048) {
                                memcpy(tail_buf, rbuf + (nr - 2048), 2048);
                                tail_len = 2048;
                            } else {
                                if (tail_len + (size_t)nr > 2048) {
                                    size_t drop = (tail_len + (size_t)nr) - 2048;
                                    memmove(tail_buf, tail_buf + drop, tail_len - drop);
                                    tail_len -= drop;
                                }
                                memcpy(tail_buf + tail_len, rbuf, (size_t)nr);
                                tail_len += (size_t)nr;
                            }
                            tail_buf[tail_len] = '\0';

                            int n_toks = cerno_parser_feed(&parser, rbuf, (int)nr, is_err, is_first_chunk ? 0.0f : (dt_sec * 1000.0f), 0, tok_buf, 8208);
                            is_first_chunk = 0;
                            if (n_toks > 0) {
                                cerno_step_trunk_chunk(model, &st, tok_buf, n_toks);
                            }

                            /* Track ACP turn lifecycle markers */
                            if (!is_err) {
                                /* JSON-RPC response on stdout means the harness delivered a frame to the host */
                                if (strstr(tail_buf, "\"result\"") != NULL || strstr(tail_buf, "\"stopReason\"") != NULL) {
                                    saw_step_done_pending_turn = 0;
                                }
                            } else {
                                /* Check for fatal crash or unhandled disconnect on stderr */
                                int ws_disconnect = (
                                    str_contains_ci(tail_buf, "close code 1006") ||
                                    str_contains_ci(tail_buf, "websocket: close 1006") ||
                                    str_contains_ci(tail_buf, "abnormal closure") ||
                                    str_contains_ci(tail_buf, "transport is closing") ||
                                    (str_contains_ci(tail_buf, "websocket") && str_contains_ci(tail_buf, "connection reset by peer"))
                                );
                                int has_glog_fatal = 0;
                                for (const char *gp = tail_buf; *gp; ++gp) {
                                    if (gp == tail_buf || gp[-1] == '\n') {
                                        if (gp[0] == 'F' && (gp[1] == '0' || gp[1] == '1') &&
                                            isdigit((unsigned char)gp[2]) && isdigit((unsigned char)gp[3]) &&
                                            isdigit((unsigned char)gp[4]) && gp[5] == ' ' &&
                                            isdigit((unsigned char)gp[6]) && isdigit((unsigned char)gp[7]) && gp[8] == ':') {
                                            has_glog_fatal = 1;
                                            break;
                                        }
                                    }
                                }
                                int fatal_crash = (
                                    strstr(tail_buf, "Check failed:") != NULL ||
                                    strstr(tail_buf, "panic:") != NULL ||
                                    strstr(tail_buf, "fatal error:") != NULL ||
                                    has_glog_fatal
                                );
                                if (ws_disconnect || fatal_crash) {
                                    cerno_infer_ns += (now_ns() - t_c0);
                                    interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                                    interrupted_early = 1;
                                    interrupt_reason = ws_disconnect ? "acp.ws_disconnect_1006" : "acp.fatal_crash";
                                    reap_pgid(pid);
                                    break;
                                }
                                if (strstr(tail_buf, "step_status: DONE") != NULL ||
                                    strstr(tail_buf, "status: DONE") != NULL ||
                                    strstr(tail_buf, "PLANNER_RESPONSE") != NULL) {
                                    saw_step_done_pending_turn = 1;
                                    step_done_ns = chunk_now;
                                }
                                if (strstr(tail_buf, "USER_INPUT") != NULL || strstr(tail_buf, "session/prompt") != NULL) {
                                    saw_step_done_pending_turn = 0;
                                }
                            }
                            cerno_infer_ns += (now_ns() - t_c0);
                        } else if (nr == 0 || (nr < 0 && errno != EINTR && errno != EAGAIN)) {
                            close(pfds[ch].fd);
                            pfds[ch].fd = -1;
                            open_fds--;
                        }
                    }
                }
            }
        } else {
            struct timespec ts = {0, 1000000L};
            nanosleep(&ts, NULL);
        }

        if (interrupted_early) break;

        if (!child_exited) {
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            if (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOHANG | WNOWAIT) == 0 && si.si_pid == pid) {
                child_exited = 1;
            }
        }

        /* Enforce: a turn that finished its planner step (`step_status: DONE`) and stops making progress must end */
        if (!child_exited && saw_step_done_pending_turn) {
            double silence_since_chunk_ms = (now_ns() - last_chunk_ns) / 1e6;
            double silence_since_step_ms = (now_ns() - step_done_ns) / 1e6;
            if (silence_since_chunk_ms >= step_silence_ms && silence_since_step_ms >= step_silence_ms) {
                double t_p0 = now_ns();
                float probe_logits[TOTAL_LOGITS];
                cerno_probe_token(model, &st, TOK_DT_10S_IDLE, probe_logits);
                cerno_infer_ns += (now_ns() - t_p0);
                interrupt_detect_us = (now_ns() - last_chunk_ns) / 1e3;
                interrupted_early = 1;
                interrupt_reason = "acp.turn_stalled_after_step_done";
                reap_pgid(pid);
                break;
            }
        }
    }

    if (pfds[0].fd >= 0) close(pfds[0].fd);
    if (pfds[1].fd >= 0) close(pfds[1].fd);

    int exit_code = 125;
    if (!interrupted_early) {
        if (!child_exited) {
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            while (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOWAIT) < 0 && errno == EINTR) {}
            child_exited = 1;
        }
        pgid_reaper_disarm(&pg_reaper);
        if (waitpid(pid, &wstatus, 0) > 0) {
            if (WIFEXITED(wstatus)) exit_code = WEXITSTATUS(wstatus);
            else if (WIFSIGNALED(wstatus)) exit_code = 128 + WTERMSIG(wstatus);
        }
    } else {
        pgid_reaper_disarm(&pg_reaper);
    }

    const char *log_path = getenv("CERNO_LOG_PATH");
    if (log_path && *log_path) {
        int lfd = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (lfd >= 0) {
            char cmd_esc[512];
            char tail_esc[512];
            json_escape_into(cmd_esc, sizeof(cmd_esc), cmd_argv[0], 240);
            const char *tail_start = (tail_len > 200) ? (tail_buf + tail_len - 200) : tail_buf;
            json_escape_into(tail_esc, sizeof(tail_esc), tail_start, 200);
            double total_ms = (now_ns() - t_start_ns) / 1e6;
            double cerno_infer_us = cerno_infer_ns / 1e3;
            double cerno_overhead_us = (cerno_setup_ns + cerno_infer_ns) / 1e3;
            char jline[2048];
            int jlen = snprintf(
                jline, sizeof(jline),
                "{\"mode\":\"acp-harness\",\"cmd\":\"%s\",\"exit_code\":%d,\"cerno_overhead_us\":%.2f,\"cerno_infer_us\":%.2f,\"interrupt_detect_us\":%.2f,\"elapsed_ms\":%.2f,\"stdout_bytes\":%zu,\"stderr_bytes\":%zu,\"interrupted_early\":%s,\"interrupt_reason\":\"%s\",\"tail\":\"%s\"}\n",
                cmd_esc, exit_code, cerno_overhead_us, cerno_infer_us, interrupt_detect_us, total_ms, total_stdout, total_stderr,
                interrupted_early ? "true" : "false", interrupt_reason, tail_esc
            );
            if (jlen > 0 && (size_t)jlen < sizeof(jline)) {
                write_all_fd(lfd, jline, (size_t)jlen);
            }
            close(lfd);
        }
    }

    cerno_free_model(model);
    return exit_code;
}

static char *read_stdin_all(size_t *out_len) {
    size_t cap = 8192;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    while (1) {
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) exit(1);
            buf = nb;
        }
        ssize_t n = read(STDIN_FILENO, buf + len, 4096);
        if (n > 0) {
            len += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

/* Minimal JSON string field extractor (supports \n, \r, \t, \", \\, \u00XX) */
static int json_extract_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!json || !key || !out || out_cap == 0) return 0;
    out[0] = '\0';
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '\"') return 0;
    p++;
    size_t j = 0;
    while (*p && *p != '\"' && j + 1 < out_cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 'r') out[j++] = '\r';
            else if (*p == 't') out[j++] = '\t';
            else if (*p == '\"' || *p == '\\' || *p == '/') out[j++] = *p;
            else if (*p == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                     isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                char hex[3] = {p[3], p[4], '\0'};
                unsigned int val = (unsigned int)strtoul(hex, NULL, 16);
                if (val > 0 && val < 128) out[j++] = (char)val;
                p += 4;
            } else {
                out[j++] = *p;
            }
            p++;
        } else {
            out[j++] = *p++;
        }
    }
    out[j] = '\0';
    return 1;
}

static int json_extract_int(const char *json, const char *key, int *out_val) {
    if (!json || !key || !out_val) return 0;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '-' || isdigit((unsigned char)*p)) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end != p) {
            *out_val = (int)v;
            return 1;
        }
    }
    return 0;
}

/* Strip `#` comments and blank out interior of `'...'` and `"..."` quotes so monitor guard
 * only matches actual shell command tokens and never triggers on commit messages or strings.
 */
static void sanitize_shell_unquoted(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    int in_sq = 0, in_dq = 0;
    for (size_t i = 0; src[i] && j + 1 < cap; ++i) {
        char c = src[i];
        if (in_sq) {
            if (c == '\'') { in_sq = 0; dst[j++] = ' '; }
            else dst[j++] = ' ';
        } else if (in_dq) {
            if (c == '\\' && src[i + 1]) { i++; dst[j++] = ' '; }
            else if (c == '"') { in_dq = 0; dst[j++] = ' '; }
            else dst[j++] = ' ';
        } else {
            if (c == '\\' && src[i + 1]) {
                dst[j++] = ' ';
                i++;
            } else if (c == '\'') {
                in_sq = 1;
                dst[j++] = ' ';
            } else if (c == '"') {
                in_dq = 1;
                dst[j++] = ' ';
            } else if (c == '#' && (i == 0 || isspace((unsigned char)src[i - 1]) || src[i - 1] == ';' || src[i - 1] == '&' || src[i - 1] == '|')) {
                while (src[i] && src[i] != '\n') i++;
                if (!src[i]) break;
                dst[j++] = '\n';
            } else {
                dst[j++] = c;
            }
        }
    }
    dst[j] = '\0';
}

static int has_word_followed_by_sleep(const char *s, const char *word) {
    size_t wlen = strlen(word);
    for (const char *p = s; *p; ++p) {
        if ((p == s || !isalnum((unsigned char)p[-1])) &&
            strncmp(p, word, wlen) == 0 &&
            !isalnum((unsigned char)p[wlen])) {
            const char *dp = strstr(p + wlen, "do");
            while (dp && ((dp > p + wlen && isalnum((unsigned char)dp[-1])) || isalnum((unsigned char)dp[2]))) {
                dp = strstr(dp + 2, "do");
            }
            if (!dp) continue;
            const char *sp = strstr(dp + 2, "sleep");
            if (sp && (sp == dp + 2 || !isalnum((unsigned char)sp[-1])) &&
                isspace((unsigned char)sp[5])) {
                const char *q = sp + 5;
                while (*q && isspace((unsigned char)*q)) q++;
                if (isdigit((unsigned char)*q) || (*q == '.' && isdigit((unsigned char)q[1]))) {
                    const char *donep = strstr(q, "done");
                    while (donep && (isalnum((unsigned char)donep[-1]) || isalnum((unsigned char)donep[4]))) {
                        donep = strstr(donep + 4, "done");
                    }
                    if (donep) return 1;
                }
            }
        }
    }
    return 0;
}

static int has_watch_cmd_flag(const char *s) {
    const char *p = s;
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ';' || *p == '|' || *p == '&' || *p == '(')) p++;
        if (!*p) break;
        if (strncmp(p, "sudo", 4) == 0 && isspace((unsigned char)p[4])) {
            p += 4;
            while (*p && isspace((unsigned char)*p)) p++;
        }
        if (strncmp(p, "watch", 5) == 0 && isspace((unsigned char)p[5])) {
            const char *q = p + 5;
            while (*q && isspace((unsigned char)*q)) q++;
            if (*q == '-') return 1;
        }
        /* Advance to next command separator */
        while (*p && *p != ';' && *p != '|' && *p != '&' && *p != '\n' && *p != '(') p++;
    }
    return 0;
}

/* Strip shell heredoc bodies (`<<EOF`, `<<'EOF'`, `<<"EOF"`, `<<-EOF`) so writing scripts
 * via `cat > foo.sh <<'EOF' ... EOF` or `python3 - <<'EOF' ... EOF` never triggers polling rules.
 * Leaves `<<<` here-strings and normal quoted strings intact.
 */
static void strip_heredocs(const char *src, char *dst, size_t cap) {
    size_t i = 0, j = 0;
    while (src[i] && j + 1 < cap) {
        char delims[8][64];
        int strip_tabs[8];
        int n_hd = 0;
        int in_sq = 0, in_dq = 0;

        /* Copy one physical command line while collecting any unquoted `<<` / `<<-` delimiters */
        while (src[i] && src[i] != '\n') {
            char c = src[i];
            if (j + 1 < cap) dst[j++] = c;
            if (in_sq) {
                if (c == '\'') in_sq = 0;
                i++;
            } else if (in_dq) {
                if (c == '\\' && src[i + 1] && src[i + 1] != '\n') {
                    i++;
                    if (j + 1 < cap) dst[j++] = src[i];
                } else if (c == '"') {
                    in_dq = 0;
                }
                i++;
            } else {
                if (c == '\\' && src[i + 1] && src[i + 1] != '\n') {
                    i++;
                    if (j + 1 < cap) dst[j++] = src[i];
                    i++;
                } else if (c == '\'') {
                    in_sq = 1;
                    i++;
                } else if (c == '"') {
                    in_dq = 1;
                    i++;
                } else if (c == '#' && (i == 0 || isspace((unsigned char)src[i - 1]) ||
                                        src[i - 1] == ';' || src[i - 1] == '&' || src[i - 1] == '|')) {
                    /* Comment to end of line */
                    i++;
                    while (src[i] && src[i] != '\n') {
                        if (j + 1 < cap) dst[j++] = src[i];
                        i++;
                    }
                } else if (c == '<' && src[i + 1] == '<' && src[i + 2] != '<' && n_hd < 8) {
                    size_t k = i + 2;
                    int st = 0;
                    if (src[k] == '-') { st = 1; k++; }
                    while (src[k] == ' ' || src[k] == '\t') k++;
                    char d[64];
                    size_t dl = 0;
                    int d_sq = 0, d_dq = 0;
                    while (src[k] && src[k] != '\n' && dl + 1 < sizeof(d)) {
                        char dc = src[k];
                        if (d_sq) {
                            if (dc == '\'') d_sq = 0;
                            else d[dl++] = dc;
                        } else if (d_dq) {
                            if (dc == '\\' && src[k + 1] && src[k + 1] != '\n') { k++; d[dl++] = src[k]; }
                            else if (dc == '"') d_dq = 0;
                            else d[dl++] = dc;
                        } else {
                            if (isspace((unsigned char)dc) || dc == ';' || dc == '&' || dc == '|' ||
                                dc == '<' || dc == '>' || dc == '(' || dc == ')') {
                                break;
                            } else if (dc == '\\' && src[k + 1] && src[k + 1] != '\n') {
                                k++;
                                d[dl++] = src[k];
                            } else if (dc == '\'') {
                                d_sq = 1;
                            } else if (dc == '"') {
                                d_dq = 1;
                            } else {
                                d[dl++] = dc;
                            }
                        }
                        k++;
                    }
                    d[dl] = '\0';
                    if (dl > 0) {
                        memcpy(delims[n_hd], d, dl + 1);
                        strip_tabs[n_hd] = st;
                        n_hd++;
                    }
                    i++;
                } else {
                    i++;
                }
            }
        }
        if (src[i] == '\n') {
            if (j + 1 < cap) dst[j++] = '\n';
            i++;
        }

        /* Skip body lines for each heredoc collected on this line */
        for (int h = 0; h < n_hd && src[i]; ++h) {
            size_t dlen = strlen(delims[h]);
            while (src[i]) {
                size_t ls = i;
                while (src[i] && src[i] != '\n') i++;
                size_t le = i;
                if (src[i] == '\n') i++;
                size_t cs = ls;
                if (strip_tabs[h]) {
                    while (cs < le && src[cs] == '\t') cs++;
                }
                size_t ce = le;
                if (ce > cs && src[ce - 1] == '\r') ce--;
                if ((ce - cs) == dlen && memcmp(src + cs, delims[h], dlen) == 0) {
                    break;
                }
            }
        }
    }
    dst[j] = '\0';
}

static int run_cerno_monitor_guard_c(void) {
    size_t in_len = 0;
    char *raw = read_stdin_all(&in_len);
    char *cmd = (char *)calloc(1, in_len + 16);
    if (!cmd) exit(1);
    if (!json_extract_string(raw, "command", cmd, in_len + 16) || cmd[0] == '\0') {
        free(cmd);
        free(raw);
        printf("{}\n");
        return 0;
    }
    free(raw);

    const char *s_orig = cmd;
    while (*s_orig && isspace((unsigned char)*s_orig)) s_orig++;
    if (!*s_orig) {
        free(cmd);
        printf("{}\n");
        return 0;
    }

    size_t slen = strlen(s_orig) + 16;
    char *no_hd = (char *)calloc(1, slen);
    char *san = (char *)calloc(1, slen);
    if (!no_hd || !san) exit(1);
    strip_heredocs(s_orig, no_hd, slen);
    sanitize_shell_unquoted(no_hd, san, slen);

    const char *s = san;
    while (*s && isspace((unsigned char)*s)) s++;
    if (!*s) {
        free(san);
        free(no_hd);
        free(cmd);
        printf("{}\n");
        return 0;
    }

    if (strstr(no_hd, "CERNO_GUARD_OFF=1") != NULL) {
        free(san);
        free(no_hd);
        free(cmd);
        printf("{}\n");
        return 0;
    }

    /* Allow pure `ship-queue watch <ID>` or `tail -F .../jobs/<ID>/log` without chained loops */
    int has_chain = (strchr(s, ';') != NULL || strchr(s, '|') != NULL || strchr(s, '&') != NULL || strchr(s, '\n') != NULL);
    if (!has_chain) {
        if (strncmp(s, "ship-queue watch ", 17) == 0 || strncmp(s, "ship-queue.sh watch ", 20) == 0) {
            free(san);
            free(no_hd);
            free(cmd);
            printf("{}\n");
            return 0;
        }
        if (strncmp(s, "tail ", 5) == 0 && strstr(no_hd, "-F ") != NULL && strstr(no_hd, "/jobs/") != NULL && strstr(no_hd, "/log") != NULL) {
            free(san);
            free(no_hd);
            free(cmd);
            printf("{}\n");
            return 0;
        }
    }

    /* 1. Block `gh pr checks --watch` / `gh run watch` */
    if (strstr(s, "gh run watch") != NULL || (strstr(s, "gh pr checks") != NULL && strstr(s, "--watch") != NULL)) {
        free(san);
        free(no_hd);
        free(cmd);
        fprintf(stderr, "cerno monitor guard: refusing `gh ... watch` polling loop. Use `watch_pull_request` for PR checks, or run `cerno watch --monitor -- <cmd>` inside Monitor.\n");
        return 2;
    }

    /* 2. Block `while/until/for ... do ... sleep ... done` and `watch -n` polling loops (including inside bash -c / sh -c) */
    if (has_word_followed_by_sleep(s, "while") ||
        has_word_followed_by_sleep(s, "until") ||
        has_word_followed_by_sleep(s, "for") ||
        ((strstr(no_hd, "bash -c") != NULL || strstr(no_hd, "sh -c") != NULL) &&
         (has_word_followed_by_sleep(no_hd, "while") || has_word_followed_by_sleep(no_hd, "until") || has_word_followed_by_sleep(no_hd, "for"))) ||
        has_watch_cmd_flag(s)) {
        free(san);
        free(no_hd);
        free(cmd);
        fprintf(stderr, "cerno monitor guard: refusing manual shell polling loop (`while/until/for ... sleep` or `watch -n`). Use `ship-queue watch <JOB>` for ship-queue jobs, `watch_pull_request` for PRs, or `cerno watch --monitor [--log <file>] -- <cmd>` / `cerno tail --monitor -F [--pid <pid>] <logfile>` inside Monitor.\n");
        return 2;
    }

    /* 3. Block raw `tail -f` / `tail -F` / `tail -qf` / `tail --follow` on non-ship-queue logs:
     *    Inspect each `tail` pipeline stage itself (up to the next `;`, `|`, `&`, or `\n`)
     *    so `grep -F x f | tail -n 5` and zero-CPU `tail --pid=<PID> -f /dev/null` are NEVER false-blocked!
     */
    int tail_has_bad_follow = 0;
    for (const char *cur = s; *cur; ++cur) {
        int is_tail_start = 0;
        if (strncmp(cur, "tail ", 5) == 0 &&
            (cur == s || isspace((unsigned char)cur[-1]) || cur[-1] == ';' || cur[-1] == '|' || cur[-1] == '&' || cur[-1] == '/' || cur[-1] == '(')) {
            /* Exclude `cerno tail` (or `/path/to/cerno tail`) */
            int is_cerno_tail = 0;
            const char *b = cur;
            while (b > s && isspace((unsigned char)b[-1])) b--;
            if (b - s >= 5 && strncmp(b - 5, "cerno", 5) == 0 &&
                (b - 5 == s || !isalnum((unsigned char)b[-6]))) {
                is_cerno_tail = 1;
            }
            if (!is_cerno_tail) is_tail_start = 1;
        }
        if (!is_tail_start) continue;

        int stage_follow = 0;
        int stage_pid = 0;
        int stage_devnull = 0;
        const char *p = cur + 4;
        while (*p && *p != ';' && *p != '|' && *p != '&' && *p != '\n') {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p || *p == ';' || *p == '|' || *p == '&' || *p == '\n') break;
            const char *tok_start = p;
            while (*p && !isspace((unsigned char)*p) && *p != ';' && *p != '|' && *p != '&' && *p != '\n') p++;
            size_t tlen = (size_t)(p - tok_start);
            if (tlen >= 8 && strncmp(tok_start, "--follow", 8) == 0) {
                stage_follow = 1;
            } else if (tlen >= 5 && strncmp(tok_start, "--pid", 5) == 0) {
                stage_pid = 1;
            } else if (tlen == 9 && strncmp(tok_start, "/dev/null", 9) == 0) {
                stage_devnull = 1;
            } else if (tlen >= 2 && tok_start[0] == '-' && tok_start[1] != '-') {
                for (size_t fi = 1; fi < tlen; ++fi) {
                    char fc = tok_start[fi];
                    if (fc == 'f' || fc == 'F') { stage_follow = 1; break; }
                    if (fc == 'n' || fc == 'c') break;
                }
            }
        }
        if (stage_follow && !(stage_pid && stage_devnull)) {
            tail_has_bad_follow = 1;
            break;
        }
    }
    if (tail_has_bad_follow && strstr(no_hd, "/jobs/") == NULL) {
        free(san);
        free(no_hd);
        free(cmd);
        fprintf(stderr, "cerno monitor guard: refusing raw `tail -f/-F`. Use `cerno watch --monitor --log <logfile> -- <cmd>` (preferred: tracks exit code + mid-stream failures directly) or `cerno tail --monitor -F [--pid <pid>] <logfile>` (for an already-running process) inside Monitor.\n");
        return 2;
    }

    free(san);
    free(no_hd);
    free(cmd);
    printf("{}\n");
    return 0;
}

static int run_cerno_post_hook_c(const char *model_path) {
    double t0 = now_ns();
    size_t in_len = 0;
    char *raw = read_stdin_all(&in_len);
    if (in_len == 0) {
        free(raw);
        printf("{}\n");
        return 0;
    }

    char tool_name[128];
    if (json_extract_string(raw, "tool_name", tool_name, sizeof(tool_name)) && tool_name[0] != '\0') {
        if (!str_contains_ci(tool_name, "bash") &&
            !str_contains_ci(tool_name, "run_command") &&
            !str_contains_ci(tool_name, "shell") &&
            !str_contains_ci(tool_name, "exec_command")) {
            free(raw);
            printf("{}\n");
            return 0;
        }
    }

    size_t buf_cap = in_len + 16;
    char *stdout_buf = (char *)calloc(1, buf_cap);
    char *stderr_buf = (char *)calloc(1, buf_cap);
    if (!stdout_buf || !stderr_buf) exit(1);
    if (!json_extract_string(raw, "stdout", stdout_buf, buf_cap)) {
        json_extract_string(raw, "output", stdout_buf, buf_cap);
    }
    json_extract_string(raw, "stderr", stderr_buf, buf_cap);

    int exit_code = 0;
    int has_ec = json_extract_int(raw, "exit_code", &exit_code);
    if (!has_ec) {
        has_ec = json_extract_int(raw, "returncode", &exit_code);
    }
    free(raw);

    if ((has_ec && exit_code == 0) || (!has_ec && stdout_buf[0] == '\0' && stderr_buf[0] == '\0')) {
        free(stdout_buf);
        free(stderr_buf);
        printf("{}\n");
        return 0;
    }

    const char *sift_text = (stderr_buf[0] != '\0') ? stderr_buf : stdout_buf;
    int sift_is_stderr = (stderr_buf[0] != '\0') ? 1 : 0;
    size_t slen = strlen(sift_text);
    if (slen > 4096) {
        sift_text += (slen - 4096);
        slen = 4096;
    }

    CernibundusModel *model = cerno_load_model(model_path);
    CernibundusState st;
    cerno_reset_state(&st);
    CernibundusStreamParser parser;
    cerno_parser_init(&parser);

    double t_inf0 = now_ns();
    int cap = (int)(slen * 2 + 32);
    uint16_t *toks = (uint16_t *)malloc((size_t)cap * sizeof(uint16_t));
    if (!toks) exit(1);
    int n_toks = cerno_parser_feed(&parser, (const uint8_t *)sift_text, (int)slen, sift_is_stderr, 0.0f, 1, toks, cap);
    if (n_toks < cap) toks[n_toks++] = has_ec ? exit_code_to_token(exit_code) : TOK_DT_100MS;
    if (n_toks > 0) cerno_step_trunk_chunk(model, &st, toks, n_toks);
    float logits[TOTAL_LOGITS];
    cerno_eval_cernos(model, &st, logits);
    free(toks);

    DecodedCernos d = decode_all_cernos(logits);
    reconcile_domain_anchors(sift_text, exit_code, has_ec ? 1 : 0, &d);
    if (!has_ec && d.best_state <= 1 && !d.auth_req && d.rk_idx == 0 && d.gc_idx == 0 && !d.prompt_b && !d.hang_l) {
        cerno_free_model(model);
        free(stdout_buf);
        free(stderr_buf);
        printf("{}\n");
        return 0;
    }
    double cerno_infer_us = (now_ns() - t_inf0) / 1e3;
    cerno_free_model(model);
    double cerno_us = (now_ns() - t0) / 1e3;

    char directives[1024];
    directives[0] = '\0';
    if (d.auth_req) {
        strncat(directives, "[CERNO: cerno.auth_required=TRUE] Output indicates an authentication or credential failure; avoid blind retries and verify credentials. ", sizeof(directives) - strlen(directives) - 1);
    }
    if (d.rk_idx != 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[CERNO: cerno.resource_kill=%s] Command failed due to system resource exhaustion (%s), not a code logic bug. Reduce memory/disk footprint or clean temporary files. ", RK_NAMES[d.rk_idx], RK_NAMES[d.rk_idx]);
        strncat(directives, buf, sizeof(directives) - strlen(directives) - 1);
    }
    if (d.gc_idx != 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[CERNO: cerno.git_conflict=%s] Git operation hit %s. Inspect `git status` / resolve conflicts or fetch/rebase before retrying. ", GC_NAMES[d.gc_idx], GC_NAMES[d.gc_idx]);
        strncat(directives, buf, sizeof(directives) - strlen(directives) - 1);
    }
    if (d.prompt_b) {
        strncat(directives, "[CERNO: cerno.prompt=TRUE] Command blocked waiting for interactive stdin input. Pass non-interactive flags (`-y`, `--yes`, `--non-interactive`, `GIT_TERMINAL_PROMPT=0`). ", sizeof(directives) - strlen(directives) - 1);
    }
    if (d.hang_l) {
        strncat(directives, "[CERNO: cerno.hang_loop=TRUE] Command entered a repetitive retry or lock-wait loop. ", sizeof(directives) - strlen(directives) - 1);
    }

    free(stdout_buf);
    free(stderr_buf);

    if (directives[0] == '\0') {
        printf("{}\n");
        return 0;
    }

    size_t dlen = strlen(directives);
    if (dlen > 0 && directives[dlen - 1] == ' ') directives[dlen - 1] = '\0';

    char dir_esc[1200];
    json_escape_into(dir_esc, sizeof(dir_esc), directives, strlen(directives));

    printf("{\"hookSpecificOutput\":{\"hookEventName\":\"PostToolUse\",\"additionalContext\":\"%s\",\"cerno\":{\"cerno.state\":\"%s\",\"cerno.auth_required\":%s,\"cerno.resource_kill\":\"%s\",\"cerno.git_conflict\":\"%s\",\"cerno.prompt\":%s,\"cerno.hang_loop\":%s,\"cerno_overhead_us\":%.2f,\"cerno_infer_us\":%.2f}}}\n",
           dir_esc,
           STATE_NAMES[d.best_state],
           d.auth_req ? "true" : "false",
           RK_NAMES[d.rk_idx],
           GC_NAMES[d.gc_idx],
           d.prompt_b ? "true" : "false",
           d.hang_l ? "true" : "false",
           cerno_us,
           cerno_infer_us);
    return 0;
}

static int run_cerno_tail_c(const char *model_path, int argc, char **argv) {
    const char *file_path = NULL;
    double max_wait_s = -1.0;
    int passthrough = 1;
    int monitor_mode = 0;
    int n_lines = 40;
    const char *pid_str = NULL;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: cerno tail [--monitor] [-F] [-n <lines>] [--pid <pid>] [--fail-fast] [--wake-on-alert] [--max-wait <sec>] <logfile>\n");
            return 0;
        } else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "-F") == 0 || strcmp(argv[i], "--follow") == 0)) {
            continue;
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--lines") == 0) && i + 1 < argc) {
            n_lines = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-wait") == 0 && i + 1 < argc) {
            max_wait_s = atof(argv[++i]);
        } else if (strcmp(argv[i], "--pid") == 0 && i + 1 < argc) {
            pid_str = argv[++i];
        } else if (strncmp(argv[i], "--pid=", 6) == 0) {
            pid_str = argv[i] + 6;
        } else if (strcmp(argv[i], "--monitor") == 0) {
            monitor_mode = 1;
            passthrough = 0;
            setenv("CERNO_MONITOR_MODE", "1", 1);
        } else if (strcmp(argv[i], "--fail-fast") == 0) {
            setenv("CERNO_FAIL_FAST", "1", 1);
        } else if (strcmp(argv[i], "--wake-on-alert") == 0) {
            setenv("CERNO_WAKE_ON_ALERT", "1", 1);
        } else if (strcmp(argv[i], "--no-passthrough") == 0) {
            passthrough = 0;
        } else if (argv[i][0] != '-') {
            file_path = argv[i];
        }
    }
    if (!file_path || strcmp(file_path, "-") == 0) {
        size_t slen = 0;
        char *stdin_buf = read_stdin_all(&slen);
        const char *sift_ptr = (slen > 4096) ? (stdin_buf + slen - 4096) : stdin_buf;
        double t0_ns = now_ns();
        CernibundusModel *model = cerno_load_model(model_path);
        run_cli_sift(model, "cerno.state", sift_ptr, 0.0f, 0, t0_ns);
        cerno_free_model(model);
        free(stdin_buf);
        return 0;
    }
    if (max_wait_s < 0.0) {
        max_wait_s = (monitor_mode || pid_str) ? 0.0 : 30.0;
    }
    char mw_buf[64];
    snprintf(mw_buf, sizeof(mw_buf), "%.0f", max_wait_s * 1000.0);
    setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
    char n_buf[32];
    snprintf(n_buf, sizeof(n_buf), "%d", n_lines);
    g_cerno_tail_mode = 1;
    if (pid_str && *pid_str) {
        char pid_arg[64];
        snprintf(pid_arg, sizeof(pid_arg), "--pid=%s", pid_str);
        char *tail_args[7] = {(char *)"/usr/bin/tail", (char *)"-n", n_buf, (char *)"-F", pid_arg, (char *)file_path, NULL};
        return run_cerno_exec(model_path, "cerno-exec", 6, tail_args, passthrough, 1);
    }
    char *tail_args[6] = {(char *)"/usr/bin/tail", (char *)"-n", n_buf, (char *)"-F", (char *)file_path, NULL};
    return run_cerno_exec(model_path, "cerno-exec", 5, tail_args, passthrough, 1);
}

int main(int argc, char **argv) {
    const char *prog = strrchr(argv[0], '/');
    prog = prog ? (prog + 1) : argv[0];
    while (*prog == '-') prog++;
    if (strcmp(prog, "cerno-monitor-guard") == 0 || (argc >= 2 && strcmp(argv[1], "--monitor-guard") == 0)) {
        return run_cerno_monitor_guard_c();
    }
    if (strcmp(prog, "cerno-post-hook") == 0 || (argc >= 2 && strcmp(argv[1], "--post-hook") == 0)) {
        return run_cerno_post_hook_c(resolve_default_model_path());
    }
    if (strcmp(prog, "cernibundus-mcp") == 0) {
        exec_cerno_mcp_server();
        perror("cernibundus-mcp");
        return 1;
    }
    if (strcmp(prog, "cerno-acp-harness") == 0 || (argc >= 2 && strcmp(argv[1], "--acp-harness") == 0)) {
        int arg_idx = (strcmp(prog, "cerno-acp-harness") == 0) ? 1 : 2;
        if (arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) arg_idx++;
        if (arg_idx >= argc) {
            fprintf(stderr, "Usage: cerno-acp-harness [--] <localharness_binary> [args...]\n");
            return 1;
        }
        return run_cerno_acp_harness(resolve_default_model_path(), argc - arg_idx, &argv[arg_idx]);
    }
    /* Direct `cerno` binary invocation (zero-shell, zero-Python C11 entrypoint) */
    if (strcmp(prog, "cerno") == 0) {
        if (argc >= 2 && (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "-V") == 0)) {
            printf("cerno 2.2.0 (s4_preeos_v4 cernibundus_c11_avx2_int8)\n");
            return 0;
        }
        if (argc <= 1 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
            printf("cerno — Zero-Dependency C11 + AVX2 O(1) Stream Sifting CLI (s4_preeos_v4)\n");
            printf("Usage:\n");
            printf("  cerno watch [--monitor] [--log <file>] [--fail-fast] [--wake-on-alert] [--keep-alive] [--max-wait <sec>] [--cwd <dir>] [--passthrough] -- <cmd> [args...]\n");
            printf("  cerno tail [--monitor] [-F] [-n <lines>] [--pid <pid>] [--fail-fast] [--wake-on-alert] [--max-wait <sec>] <logfile>\n");
            printf("  cerno sift [cerno.state] [--stderr] [--dt-ms <ms>] [\"<text>\"]\n");
            printf("  cerno telemetry status|local|share|export|validate|index|prune [args...]\n");
            printf("  cerno acp-harness -- <localharness_binary> [args...]\n");
            return 0;
        }
        if (strcmp(argv[1], "telemetry") == 0) {
            return run_cerno_telemetry_cli(argc - 2, &argv[2]);
        }
        if (strcmp(argv[1], "watch") == 0) {
            argv[1] = (char *)"--watch-cli";
        } else if (strcmp(argv[1], "sift") == 0 || strncmp(argv[1], "cerno.", 6) == 0 || strncmp(argv[1], "cerno_", 6) == 0) {
            /* Shift args into --sift-cli handling below */
            double t0_ns = now_ns();
            int i = 1;
            if (strcmp(argv[i], "sift") == 0) i++;
            const char *tool_name = "cerno.state";
            if (i < argc && (strncmp(argv[i], "cerno.", 6) == 0 || strncmp(argv[i], "cerno_", 6) == 0)) {
                tool_name = argv[i++];
            }
            const char *text_arg = NULL;
            float dt_ms = 0.0f;
            int is_stderr = 0;
            int has_ec = 0;
            int ec_val = 0;
            const char *cmd_watch = NULL;
            const char *cwd = NULL;
            double max_wait_s = 20.0;
            while (i < argc) {
                if (strcmp(argv[i], "--stderr") == 0) { is_stderr = 1; i++; }
                else if ((strcmp(argv[i], "--dt-ms") == 0 || strcmp(argv[i], "--dt_ms") == 0) && i + 1 < argc) { dt_ms = (float)atof(argv[i + 1]); i += 2; }
                else if ((strcmp(argv[i], "--silence-sec") == 0 || strcmp(argv[i], "--trailing-silence-sec") == 0) && i + 1 < argc) { dt_ms = (float)(atof(argv[i + 1]) * 1000.0); i += 2; }
                else if ((strcmp(argv[i], "--exit-code") == 0 || strcmp(argv[i], "--exit_code") == 0) && i + 1 < argc) { has_ec = 1; ec_val = atoi(argv[i + 1]); i += 2; }
                else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) { text_arg = argv[i + 1]; i += 2; }
                else if (strcmp(argv[i], "--command") == 0 && i + 1 < argc) { cmd_watch = argv[i + 1]; i += 2; }
                else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) { cwd = argv[i + 1]; i += 2; }
                else if (strcmp(argv[i], "--max-wait-sec") == 0 && i + 1 < argc) { max_wait_s = atof(argv[i + 1]); i += 2; }
                else if (argv[i][0] != '-' && !text_arg) { text_arg = argv[i++]; }
                else { i++; }
            }
            if (cmd_watch) {
                char mw_buf[64];
                snprintf(mw_buf, sizeof(mw_buf), "%.0f", max_wait_s * 1000.0);
                setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
                if (cwd && chdir(cwd) != 0) { perror("cerno sift --command: chdir"); return 1; }
                char *sh_args[3] = {(char *)"-c", (char *)cmd_watch, NULL};
                return run_cerno_exec(resolve_default_model_path(), "cerno-sh", 2, sh_args, 0, 1);
            }
            char *stdin_buf = NULL;
            if (!text_arg) {
                size_t slen = 0;
                stdin_buf = read_stdin_all(&slen);
                text_arg = stdin_buf;
            }
            size_t tlen = strlen(text_arg);
            const char *sift_ptr = (tlen > 4096) ? (text_arg + tlen - 4096) : text_arg;
            CernibundusModel *model = cerno_load_model(resolve_default_model_path());
            run_cli_sift_ex(model, tool_name, sift_ptr, dt_ms, is_stderr, has_ec, ec_val, t0_ns);
            cerno_free_model(model);
            free(stdin_buf);
            return 0;
        } else if (strcmp(argv[1], "tail") == 0) {
            return run_cerno_tail_c(resolve_default_model_path(), argc - 2, &argv[2]);
        } else if (strcmp(argv[1], "acp-harness") == 0) {
            int arg_idx = 2;
            if (arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) arg_idx++;
            return run_cerno_acp_harness(resolve_default_model_path(), argc - arg_idx, &argv[arg_idx]);
        } else if (strcmp(argv[1], "mcp") == 0) {
            exec_cerno_mcp_server();
            perror("cerno mcp");
            return 1;
        } else if (strcmp(argv[1], "ship-watch") == 0) {
            char **py_argv = (char **)calloc((size_t)argc + 1, sizeof(char *));
            py_argv[0] = (char *)"cerno-cli";
            for (int i = 1; i < argc; ++i) py_argv[i] = argv[i];
            py_argv[argc] = NULL;
            execvp("cerno-cli", py_argv);
            perror("cerno ship-watch");
            return 1;
        }
    }
    /* If invoked via symlink `cerno-exec`, `cerno-sh`, `bash`, or `sh`, run transparent supervisor */
    if (strcmp(prog, "cerno-exec") == 0 || strcmp(prog, "cerno-sh") == 0 ||
        strcmp(prog, "bash") == 0 || strcmp(prog, "sh") == 0) {
        if (argc <= 1 || strcmp(argv[1], "--version") == 0) {
            const char *real_sh = (strcmp(prog, "sh") == 0 && access("/bin/sh.real", X_OK) == 0)
                ? "/bin/sh.real"
                : ((access("/bin/bash.real", X_OK) == 0) ? "/bin/bash.real" : "/bin/bash");
            execv(real_sh, argv);
            return 127;
        }
        int arg_idx = 1;
        if (strcmp(prog, "cerno-exec") == 0 && arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) {
            arg_idx++;
        }
        if (arg_idx >= argc) return 0;
        return run_cerno_exec(resolve_default_model_path(), prog, argc - arg_idx, &argv[arg_idx], 1, 0);
    }

    if (argc >= 2 && strcmp(argv[1], "--tail-cli") == 0) {
        return run_cerno_tail_c(resolve_default_model_path(), argc - 2, &argv[2]);
    }

    if (argc >= 2 && strcmp(argv[1], "--watch-cli") == 0) {
        int i = 2;
        int passthrough = 0;
        const char *cwd = NULL;
        while (i < argc && strncmp(argv[i], "-", 1) == 0 && strcmp(argv[i], "--") != 0) {
            if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
                printf("Usage: cerno watch [--monitor] [--log <file>] [--fail-fast] [--wake-on-alert] [--keep-alive] [--stall-timeout <sec>] [--max-wait <sec>] [--cwd <dir>] [--passthrough] -- <cmd> [args...]\n");
                return 0;
            } else if (strcmp(argv[i], "--max-wait") == 0 && i + 1 < argc) {
                char mw_buf[64];
                snprintf(mw_buf, sizeof(mw_buf), "%.0f", atof(argv[i + 1]) * 1000.0);
                setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
                i += 2;
            } else if ((strcmp(argv[i], "--stall-timeout") == 0 || strcmp(argv[i], "--stall-sec") == 0) && i + 1 < argc) {
                char st_buf[64];
                snprintf(st_buf, sizeof(st_buf), "%.0f", atof(argv[i + 1]) * 1000.0);
                setenv("CERNO_STALL_MS", st_buf, 1);
                i += 2;
            } else if (strcmp(argv[i], "--keep-alive") == 0) {
                setenv("CERNO_KEEP_SERVER_ALIVE", "1", 1);
                i++;
            } else if (strcmp(argv[i], "--monitor") == 0) {
                setenv("CERNO_MONITOR_MODE", "1", 1);
                passthrough = 0;
                i++;
            } else if (strcmp(argv[i], "--fail-fast") == 0) {
                setenv("CERNO_FAIL_FAST", "1", 1);
                i++;
            } else if (strcmp(argv[i], "--wake-on-alert") == 0) {
                setenv("CERNO_WAKE_ON_ALERT", "1", 1);
                i++;
            } else if ((strcmp(argv[i], "--log") == 0 || strcmp(argv[i], "--tee") == 0) && i + 1 < argc) {
                setenv("CERNO_TEE_PATH", argv[i + 1], 1);
                i += 2;
            } else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
                cwd = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--passthrough") == 0) {
                passthrough = 1;
                i++;
            } else {
                i++;
            }
        }
        if (i < argc && strcmp(argv[i], "--") == 0) i++;
        if (i >= argc) {
            fprintf(stderr, "cerno watch: error: missing command\n");
            return 1;
        }
        if (cwd && chdir(cwd) != 0) {
            perror("cerno watch: chdir");
            return 1;
        }
        int rem_argc = argc - i;
        if (rem_argc == 1) {
            char *sh_args[3] = {(char *)"-c", argv[i], NULL};
            return run_cerno_exec(resolve_default_model_path(), "cerno-sh", 2, sh_args, passthrough, 1);
        }
        return run_cerno_exec(resolve_default_model_path(), "cerno-exec", rem_argc, &argv[i], passthrough, 1);
    }

    if (argc >= 2 && strcmp(argv[1], "--sift-cli") == 0) {
        double t0_ns = now_ns();
        int i = 2;
        if (i < argc && strcmp(argv[i], "sift") == 0) i++;
        const char *tool_name = "cerno.state";
        if (i < argc && (strncmp(argv[i], "cerno.", 6) == 0 || strncmp(argv[i], "cerno_", 6) == 0)) {
            tool_name = argv[i++];
        }
        const char *text_arg = NULL;
        float dt_ms = 0.0f;
        int is_stderr = 0;
        int has_ec = 0;
        int ec_val = 0;
        const char *cmd_watch = NULL;
        const char *cwd = NULL;
        double max_wait_s = 20.0;
        while (i < argc) {
            if (strcmp(argv[i], "--stderr") == 0) {
                is_stderr = 1;
                i++;
            } else if ((strcmp(argv[i], "--dt-ms") == 0 || strcmp(argv[i], "--dt_ms") == 0) && i + 1 < argc) {
                dt_ms = (float)atof(argv[i + 1]);
                i += 2;
            } else if ((strcmp(argv[i], "--silence-sec") == 0 || strcmp(argv[i], "--trailing-silence-sec") == 0) && i + 1 < argc) {
                dt_ms = (float)(atof(argv[i + 1]) * 1000.0);
                i += 2;
            } else if ((strcmp(argv[i], "--exit-code") == 0 || strcmp(argv[i], "--exit_code") == 0) && i + 1 < argc) {
                has_ec = 1;
                ec_val = atoi(argv[i + 1]);
                i += 2;
            } else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) {
                text_arg = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--command") == 0 && i + 1 < argc) {
                cmd_watch = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
                cwd = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--max-wait-sec") == 0 && i + 1 < argc) {
                max_wait_s = atof(argv[i + 1]);
                i += 2;
            } else if (argv[i][0] != '-' && !text_arg) {
                text_arg = argv[i++];
            } else {
                i++;
            }
        }
        if (cmd_watch) {
            char mw_buf[64];
            snprintf(mw_buf, sizeof(mw_buf), "%.0f", max_wait_s * 1000.0);
            setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
            if (cwd && chdir(cwd) != 0) {
                perror("cerno sift --command: chdir");
                return 1;
            }
            char *sh_args[3] = {(char *)"-c", (char *)cmd_watch, NULL};
            return run_cerno_exec(resolve_default_model_path(), "cerno-sh", 2, sh_args, 0, 1);
        }
        char *stdin_buf = NULL;
        if (!text_arg) {
            size_t slen = 0;
            stdin_buf = read_stdin_all(&slen);
            text_arg = stdin_buf;
        }
        size_t tlen = strlen(text_arg);
        const char *sift_ptr = (tlen > 4096) ? (text_arg + tlen - 4096) : text_arg;
        CernibundusModel *model = cerno_load_model(resolve_default_model_path());
        run_cli_sift_ex(model, tool_name, sift_ptr, dt_ms, is_stderr, has_ec, ec_val, t0_ns);
        cerno_free_model(model);
        free(stdin_buf);
        return 0;
    }

    if (argc < 3) {
        fprintf(stderr, "Usage:\n  %s <model.cerno> <parity_vectors.bin>\n  %s <model.cerno> --sift \"<stream_text>\" [dt_ms] [is_stderr] [--exit-code <ec>]\n  %s <model.cerno> --exec [-c \"<cmd>\" | -- <cmd> ...]\n", argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[2], "--exec") == 0) {
        int arg_idx = 3;
        if (arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) arg_idx++;
        if (arg_idx >= argc) return 0;
        return run_cerno_exec(argv[1], "cerno-exec", argc - arg_idx, &argv[arg_idx], 1, 0);
    }

    double t0_sift = now_ns();
    CernibundusModel *model = cerno_load_model(argv[1]);
    if (strcmp(argv[2], "--sift") == 0) {
        const char *text = (argc >= 4) ? argv[3] : "";
        float dt_ms = (argc >= 5 && argv[4][0] != '-') ? (float)atof(argv[4]) : 0.0f;
        int is_stderr = (argc >= 6 && argv[5][0] != '-') ? atoi(argv[5]) : 0;
        int has_ec = 0;
        int ec_val = 0;
        for (int k = 4; k + 1 < argc; ++k) {
            if (strcmp(argv[k], "--exit-code") == 0 || strcmp(argv[k], "--exit_code") == 0) {
                has_ec = 1;
                ec_val = atoi(argv[k + 1]);
                break;
            }
        }
        run_cli_sift_ex(model, "cerno.state", text, dt_ms, is_stderr, has_ec, ec_val, t0_sift);
        cerno_free_model(model);
        return 0;
    }

    FILE *vf = fopen(argv[2], "rb");
    if (!vf) {
        perror("fopen parity_vectors.bin");
        return 1;
    }

    uint32_t num_vecs = 0;
    must_read(&num_vecs, sizeof(uint32_t), 1, vf);

    CernibundusState st, st_single;
    float max_abs_diff_vs_fp32 = 0.0f;
    float max_abs_diff_vs_ref = 0.0f;
    float max_chunk_vs_single_diff = 0.0f;
    float max_probe_diff = 0.0f;
    int top1_matches = 0;

    for (uint32_t v = 0; v < num_vecs; ++v) {
        uint32_t hdr[2];
        must_read(hdr, sizeof(uint32_t), 2, vf);
        uint32_t seq_len = hdr[0];
        if (seq_len == 0) { fprintf(stderr, "Empty parity vector sequence\n"); exit(1); }
        uint16_t *toks = (uint16_t *)malloc(seq_len * sizeof(uint16_t));
        if (!toks) exit(1);
        float ref_fp32[TOTAL_LOGITS];
        float ref_int8[TOTAL_LOGITS];
        must_read(toks, sizeof(uint16_t), seq_len, vf);
        must_read(ref_fp32, sizeof(float), TOTAL_LOGITS, vf);
        must_read(ref_int8, sizeof(float), TOTAL_LOGITS, vf);

        cerno_reset_state(&st);
        cerno_step_trunk_chunk(model, &st, toks, (int)seq_len);
        float out_logits[TOTAL_LOGITS];
        cerno_eval_cernos(model, &st, out_logits);

        /* Verify single-token stepping and non-mutating cerno_probe_token equivalence */
        cerno_reset_state(&st_single);
        for (uint32_t i = 0; i + 1 < seq_len; ++i) {
            cerno_step_trunk_token(model, &st_single, toks[i]);
        }
        float probe_logits[TOTAL_LOGITS];
        cerno_probe_token(model, &st_single, toks[seq_len - 1], probe_logits);
        cerno_step_trunk_token(model, &st_single, toks[seq_len - 1]);
        float single_logits[TOTAL_LOGITS];
        cerno_eval_cernos(model, &st_single, single_logits);

        const float *target_ref = (model->version == 2) ? ref_int8 : ref_fp32;
        for (int i = 0; i < TOTAL_LOGITS; ++i) {
            float df = fabsf(out_logits[i] - ref_fp32[i]);
            if (df > max_abs_diff_vs_fp32) max_abs_diff_vs_fp32 = df;
            float dr = fabsf(out_logits[i] - target_ref[i]);
            if (dr > max_abs_diff_vs_ref) max_abs_diff_vs_ref = dr;
            float dc = fabsf(out_logits[i] - single_logits[i]);
            if (dc > max_chunk_vs_single_diff) max_chunk_vs_single_diff = dc;
            float dp = fabsf(probe_logits[i] - single_logits[i]);
            if (dp > max_probe_diff) max_probe_diff = dp;
        }

        int pred_cls = 0, ref_cls = 0;
        for (int k = 1; k < 5; ++k) {
            if (out_logits[k] > out_logits[pred_cls]) pred_cls = k;
            if (ref_fp32[k] > ref_fp32[ref_cls]) ref_cls = k;
        }
        if (pred_cls == ref_cls) top1_matches++;
        free(toks);
    }

    /* Verify all 12 adversarial differential parser cases against Python StatefulStreamParser */
    uint32_t num_parser_cases = 0;
    must_read(&num_parser_cases, sizeof(uint32_t), 1, vf);
    uint32_t parser_matches = 0;
    for (uint32_t pc = 0; pc < num_parser_cases; ++pc) {
        uint32_t num_chunks = 0;
        must_read(&num_chunks, sizeof(uint32_t), 1, vf);
        CernibundusStreamParser parser;
        cerno_parser_init(&parser);
        uint16_t got_toks[1024];
        int got_len = 0;

        for (uint32_t c = 0; c < num_chunks; ++c) {
            uint32_t raw_len = 0, is_err = 0, fl = 0;
            float dt_ms = 0.0f;
            must_read(&raw_len, sizeof(uint32_t), 1, vf);
            must_read(&is_err, sizeof(uint32_t), 1, vf);
            must_read(&dt_ms, sizeof(float), 1, vf);
            must_read(&fl, sizeof(uint32_t), 1, vf);
            uint8_t *raw = (raw_len > 0) ? (uint8_t *)malloc(raw_len) : NULL;
            if (raw_len > 0) must_read(raw, 1, raw_len, vf);
            got_len += cerno_parser_feed(&parser, raw, (int)raw_len, (int)is_err, dt_ms, (int)fl, got_toks + got_len, 1024 - got_len);
            free(raw);
        }

        uint32_t exp_len = 0;
        must_read(&exp_len, sizeof(uint32_t), 1, vf);
        uint16_t *exp_toks = (uint16_t *)malloc(exp_len * sizeof(uint16_t));
        must_read(exp_toks, sizeof(uint16_t), exp_len, vf);

        int ok = ((uint32_t)got_len == exp_len) && (memcmp(got_toks, exp_toks, exp_len * sizeof(uint16_t)) == 0);
        if (ok) {
            parser_matches++;
        } else {
            fprintf(stderr, "Parser mismatch on case %u: got_len=%d exp_len=%u\n", pc, got_len, exp_len);
        }
        free(exp_toks);
    }
    fclose(vf);

    if (parser_matches != num_parser_cases || top1_matches != (int)num_vecs ||
        max_abs_diff_vs_ref > 1e-4f || max_chunk_vs_single_diff > 1e-4f || max_probe_diff > 1e-5f) {
        fprintf(stderr, "PARITY GATE FAILED: parser=%u/%u top1=%d/%u ref_diff=%.6f chunk_diff=%.6f probe_diff=%.6f\n",
                parser_matches, num_parser_cases, top1_matches, num_vecs,
                max_abs_diff_vs_ref, max_chunk_vs_single_diff, max_probe_diff);
        cerno_free_model(model);
        return 1;
    }

    cerno_reset_state(&st);
    float logits[TOTAL_LOGITS * 25];
    uint16_t dummy_seq[256];
    for (int i = 0; i < 256; ++i) dummy_seq[i] = (uint16_t)(32 + (i % 90));
    cerno_step_trunk_chunk(model, &st, dummy_seq, 256);

    const int iters_1b = 10000;
    double t0 = now_ns();
    for (int i = 0; i < iters_1b; ++i) {
        cerno_step_trunk_token(model, &st, (uint16_t)(48 + (i & 63)));
    }
    double trunk_1b_us = (now_ns() - t0) / (double)iters_1b / 1000.0;

    t0 = now_ns();
    for (int i = 0; i < iters_1b; ++i) {
        cerno_step_trunk_token(model, &st, (uint16_t)(48 + (i & 63)));
        cerno_eval_cernos(model, &st, logits);
    }
    double full_1b_us = (now_ns() - t0) / (double)iters_1b / 1000.0;

    t0 = now_ns();
    for (int i = 0; i < iters_1b; ++i) {
        cerno_probe_token(model, &st, TOK_DT_2S, logits);
        st.last_x[0] += logits[0] * 1e-12f;
    }
    double probe_1b_us = (now_ns() - t0) / (double)iters_1b / 1000.0;

    const int iters_32b = 4000;
    t0 = now_ns();
    for (int i = 0; i < iters_32b; ++i) {
        cerno_step_trunk_chunk(model, &st, dummy_seq + (i & 31), 32);
        cerno_eval_cernos(model, &st, logits);
    }
    double chunk_32b_us = (now_ns() - t0) / (double)iters_32b / 1000.0;

    const int iters_256b = 1000;
    t0 = now_ns();
    for (int i = 0; i < iters_256b; ++i) {
        cerno_reset_state(&st);
        cerno_step_trunk_chunk(model, &st, dummy_seq, 256);
        cerno_eval_cernos(model, &st, logits);
    }
    double win_256b_us = (now_ns() - t0) / (double)iters_256b / 1000.0;

    CernoWeights *distinct_cernos = (CernoWeights *)aligned_alloc_32_checked(100 * sizeof(CernoWeights));
    for (int h = 0; h < 100; ++h) {
        distinct_cernos[h] = model->cernos[h % NUM_CERNOS];
        distinct_cernos[h].fc2_b[0] += (float)h * 1e-7f;
    }

    const int iters_cernos = 40000;
    int cerno_counts[5] = {1, 5, 10, 50, 100};
    double cerno_us[5];
    for (int hc = 0; hc < 5; ++hc) {
        int nh = cerno_counts[hc];
        int it = iters_cernos / (nh > 10 ? 5 : 1);
        t0 = now_ns();
        for (int i = 0; i < it; ++i) {
            eval_cerno_bank_from_pair(model, st.pool_state, st.last_x, distinct_cernos, nh, logits);
            st.last_x[0] += logits[0] * 1e-12f;
        }
        cerno_us[hc] = (now_ns() - t0) / (double)it / 1000.0;
    }

    printf("{\n");
    printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
    printf("  \"parser_differential_cases\": \"%u/%u\",\n", parser_matches, num_parser_cases);
    printf("  \"max_abs_logit_diff_vs_ref\": %.6f,\n", max_abs_diff_vs_ref);
    printf("  \"max_abs_logit_diff_vs_pytorch_fp32\": %.6f,\n", max_abs_diff_vs_fp32);
    printf("  \"max_chunk_vs_single_diff\": %.6f,\n", max_chunk_vs_single_diff);
    printf("  \"max_probe_vs_step_diff\": %.6f,\n", max_probe_diff);
    printf("  \"top1_parity_matches\": \"%d/%u\",\n", top1_matches, num_vecs);
    printf("  \"state_bytes\": %zu,\n", sizeof(CernibundusState));
    printf("  \"trunk_1B_step_us\": %.3f,\n", trunk_1b_us);
    printf("  \"step_1B_with_5cernos_us\": %.3f,\n", full_1b_us);
    printf("  \"probe_silence_1B_nonmutating_us\": %.3f,\n", probe_1b_us);
    printf("  \"chunk_32B_with_5cernos_us\": %.3f,\n", chunk_32b_us);
    printf("  \"window_256B_with_5cernos_us\": %.3f,\n", win_256b_us);
    printf("  \"readout_1cerno_us\": %.3f,\n", cerno_us[0]);
    printf("  \"readout_5cernos_only_us\": %.3f,\n", cerno_us[1]);
    printf("  \"readout_10cernos_us\": %.3f,\n", cerno_us[2]);
    printf("  \"readout_50cernos_l3_us\": %.3f,\n", cerno_us[3]);
    printf("  \"readout_100cernos_l3_us\": %.3f,\n", cerno_us[4]);
    printf("  \"single_cerno_marginal_l3_us\": %.3f\n", (cerno_us[4] - cerno_us[0]) / 99.0);
    printf("}\n");

    free(distinct_cernos);
    cerno_free_model(model);
    return 0;
}
