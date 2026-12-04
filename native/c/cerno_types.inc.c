/* Core constants, model/state/parser structs, and stream init helpers (split from cernibundus_o1_s4.c). */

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
#define MAX_CHUNK 192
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
    float *w_pack;  /* optional 64B-aligned N-packed [rows/16][cols][16] FP32 weights */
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
    float eof_thresh;
    float sift_thresh;
    float susp_thresh;
    float susp_margin;
    float conf_thresh;
    float conf_margin;
    int loaded_from_sidecar;
    size_t sidecar_len;
    uint8_t sidecar_raw[4096];
} CernoCutoffs;

typedef struct {
    uint32_t version;
    void *mmap_base;
    size_t mmap_size;
    float embed[VOCAB_SIZE][D_MODEL];
    LayerWeights layers[NUM_LAYERS];
    PoolerWeights pooler;
    CernoWeights cernos[NUM_CERNOS];
    CmdAttnWeights cmd_attn;
    CernoCutoffs cutoffs;
    CernibundusWorkspace *ws;
    float *packed_arena;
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

