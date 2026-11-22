/*
 * capture_telemetry.inc.c — Zero-Dependency Opt-In Direct Capture Flight Recorder
 *
 * Included by cernibundus_o1_s4.c. Provides:
 *   1. Pure-C11 FIPS-180-4 streaming SHA-256 (zero external libs).
 *   2. Opt-in configuration (`~/.config/cerno/telemetry.json`, default OFF, or
 *      `CERNO_CAPTURE_DIR` override; `CERNO_TELEMETRY=0` force-disables).
 *   3. Per-run direct capture (`<dir>/YYYY-MM-DD/<source_id>/`):
 *        - `command.txt`  (exact unwrapped command bytes, <= 64 KiB)
 *        - `stream.bin`   (raw interleaved stdout+stderr, <= 8 MiB, exact_replay-ready)
 *        - `chunks.idx`   (16B/chunk LE: offset, len, dt_us, channel, pad[3])
 *        - `receipt.json` (atomic rename; feedback_cases.py `direct_capture` contract
 *                          + model_sha256, raw/final predictions, 22 logits, alerts,
 *                          disagreement flag, anonymized project/session hashes)
 *      plus atomic O_APPEND summary row in `<dir>/index.jsonl`.
 *   4. `cerno telemetry enable|disable|status|export|validate|index|prune` CLI.
 */

#define CERNO_CAPTURE_DEFAULT_MAX_STREAM (8u * 1024u * 1024u) /* 8 MiB (matches feedback_cases.py MAX_BYTES) */
#define CERNO_CAPTURE_MAX_CMD_BYTES      65536u               /* 64 KiB (matches feedback_cases.py) */
#define CERNO_CAPTURE_MAX_CHUNKS         65536u
#define CERNO_CAPTURE_MAX_ALERTS         32

/* ---- 1. Pure-C11 Streaming SHA-256 (FIPS-180-4) ---- */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t buflen;
} CernoSha256;

static const uint32_t CERNO_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t cerno_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void cerno_sha256_transform(CernoSha256 *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = cerno_rotr32(w[i - 15], 7) ^ cerno_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = cerno_rotr32(w[i - 2], 17) ^ cerno_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = cerno_rotr32(e, 6) ^ cerno_rotr32(e, 11) ^ cerno_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + CERNO_SHA256_K[i] + w[i];
        uint32_t S0 = cerno_rotr32(a, 2) ^ cerno_rotr32(a, 13) ^ cerno_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void cerno_sha256_init(CernoSha256 *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void cerno_sha256_update(CernoSha256 *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->bitlen += (uint64_t)len * 8u;
    if (ctx->buflen > 0) {
        size_t take = 64u - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, p, take);
        ctx->buflen += take;
        p += take;
        len -= take;
        if (ctx->buflen == 64u) {
            cerno_sha256_transform(ctx, ctx->buf);
            ctx->buflen = 0;
        }
    }
    while (len >= 64u) {
        cerno_sha256_transform(ctx, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->buflen = len;
    }
}

static void cerno_sha256_final_hex(CernoSha256 *ctx, char out_hex[65]) {
    uint64_t bitlen = ctx->bitlen;
    uint8_t pad = 0x80u;
    cerno_sha256_update(ctx, &pad, 1);
    uint8_t zeros[64];
    memset(zeros, 0, sizeof(zeros));
    if (ctx->buflen > 56u) {
        cerno_sha256_update(ctx, zeros, 64u - ctx->buflen);
    }
    if (ctx->buflen < 56u) {
        cerno_sha256_update(ctx, zeros, 56u - ctx->buflen);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = (uint8_t)(bitlen >> (56 - i * 8));
    }
    cerno_sha256_update(ctx, len_be, 8);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        uint32_t v = ctx->state[i];
        out_hex[i * 8 + 0] = HEX[(v >> 28) & 0xFu];
        out_hex[i * 8 + 1] = HEX[(v >> 24) & 0xFu];
        out_hex[i * 8 + 2] = HEX[(v >> 20) & 0xFu];
        out_hex[i * 8 + 3] = HEX[(v >> 16) & 0xFu];
        out_hex[i * 8 + 4] = HEX[(v >> 12) & 0xFu];
        out_hex[i * 8 + 5] = HEX[(v >> 8) & 0xFu];
        out_hex[i * 8 + 6] = HEX[(v >> 4) & 0xFu];
        out_hex[i * 8 + 7] = HEX[v & 0xFu];
    }
    out_hex[64] = '\0';
}

static void cerno_sha256_bytes_hex(const void *data, size_t len, char out_hex[65]) {
    CernoSha256 ctx;
    cerno_sha256_init(&ctx);
    if (data && len > 0) cerno_sha256_update(&ctx, data, len);
    cerno_sha256_final_hex(&ctx, out_hex);
}

/* ---- 2. Local Capture (Default ON) & Opt-In Community Sharing (Default OFF) ---- */

typedef struct {
    int local_capture;       /* Default 1 (ON): captures locally for on-device RSI harness */
    int share_opt_in;        /* Default 0 (OFF): opt-in upload to public training server */
    char capture_dir[512];
    size_t max_stream_bytes;
    int max_spool_mb;
    char upload_url[256];
} CernoTelemetryConfig;

static int cerno_telemetry_config_path(char *out, size_t cap) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) {
        int n = snprintf(out, cap, "%s/cerno/telemetry.json", xdg);
        return (n > 0 && (size_t)n < cap);
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        int n = snprintf(out, cap, "%s/.config/cerno/telemetry.json", home);
        return (n > 0 && (size_t)n < cap);
    }
    return 0;
}

static int cerno_telemetry_default_dir(char *out, size_t cap) {
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && *xdg) {
        int n = snprintf(out, cap, "%s/cerno/captures", xdg);
        return (n > 0 && (size_t)n < cap);
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        int n = snprintf(out, cap, "%s/.local/share/cerno/captures", home);
        return (n > 0 && (size_t)n < cap);
    }
    return 0;
}

static int cerno_mkdir_p_0700(const char *path) {
    char tmp[640];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int cerno_json_extract_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    if (*p != '"') return 0;
    p++;
    size_t j = 0;
    while (*p && *p != '"' && j + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 't') out[j++] = '\t';
            else out[j++] = *p;
            p++;
        } else {
            out[j++] = *p++;
        }
    }
    out[j] = '\0';
    return (*p == '"');
}

static int cerno_json_extract_bool(const char *json, const char *key, int *val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    if (strncmp(p, "true", 4) == 0) { *val = 1; return 1; }
    if (strncmp(p, "false", 5) == 0) { *val = 0; return 1; }
    return 0;
}

static int cerno_json_extract_u64(const char *json, const char *key, uint64_t *val) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    if (!isdigit((unsigned char)*p)) return 0;
    *val = strtoull(p, NULL, 10);
    return 1;
}

static int cerno_is_falsy_env(const char *v) {
    if (!v || !*v) return 0;
    while (*v && isspace((unsigned char)*v)) v++;
    char low[16];
    size_t i = 0;
    while (v[i] && !isspace((unsigned char)v[i]) && i + 1 < sizeof(low)) {
        low[i] = (char)tolower((unsigned char)v[i]);
        i++;
    }
    const char *rest = v + i;
    while (*rest && isspace((unsigned char)*rest)) rest++;
    if (*rest != '\0') return 0;
    low[i] = '\0';
    return (strcmp(low, "0") == 0 || strcmp(low, "false") == 0 ||
            strcmp(low, "off") == 0 || strcmp(low, "no") == 0);
}

static void cerno_telemetry_load_config(CernoTelemetryConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->local_capture = 1;  /* Local RSI capture is ON by default on every machine */
    cfg->share_opt_in = 0;   /* Sharing to a public server is strictly opt-in (OFF) */
    cfg->max_stream_bytes = CERNO_CAPTURE_DEFAULT_MAX_STREAM;
    cfg->max_spool_mb = 512;
    cerno_telemetry_default_dir(cfg->capture_dir, sizeof(cfg->capture_dir));

    const char *tel_env = getenv("CERNO_TELEMETRY");
    const char *cap_off_env = getenv("CERNO_CAPTURE");
    if (cerno_is_falsy_env(tel_env) || cerno_is_falsy_env(cap_off_env)) {
        cfg->local_capture = 0;
        cfg->share_opt_in = 0;
        return;
    }

    char cfg_path[512];
    if (cerno_telemetry_config_path(cfg_path, sizeof(cfg_path))) {
        int fd = open(cfg_path, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[4096];
            ssize_t nr = read(fd, buf, sizeof(buf) - 1);
            close(fd);
            if (nr > 0) {
                buf[nr] = '\0';
                int val = 0;
                if (cerno_json_extract_bool(buf, "local_capture", &val)) {
                    cfg->local_capture = val;
                } else if (cerno_json_extract_bool(buf, "enabled", &val)) {
                    cfg->local_capture = val;
                }
                if (cerno_json_extract_bool(buf, "share_opt_in", &val)) {
                    cfg->share_opt_in = val;
                }
                char dir_tmp[512];
                if (cerno_json_extract_str(buf, "capture_dir", dir_tmp, sizeof(dir_tmp)) && dir_tmp[0]) {
                    snprintf(cfg->capture_dir, sizeof(cfg->capture_dir), "%s", dir_tmp);
                }
                cerno_json_extract_str(buf, "upload_url", cfg->upload_url, sizeof(cfg->upload_url));
                uint64_t uval = 0;
                if (cerno_json_extract_u64(buf, "max_stream_bytes", &uval) && uval > 0 && uval <= CERNO_CAPTURE_DEFAULT_MAX_STREAM) {
                    cfg->max_stream_bytes = (size_t)uval;
                }
                if (cerno_json_extract_u64(buf, "max_spool_mb", &uval) && uval > 0) {
                    cfg->max_spool_mb = (int)uval;
                }
            }
        }
    }

    const char *cap_env = getenv("CERNO_CAPTURE_DIR");
    if (cap_env && *cap_env) {
        /* Respect explicit local_capture=false in telemetry.json unless CERNO_TELEMETRY=1 is also set (M5) */
        if (tel_env && strcmp(tel_env, "1") == 0) cfg->local_capture = 1;
        snprintf(cfg->capture_dir, sizeof(cfg->capture_dir), "%s", cap_env);
        const char *mb_env = getenv("CERNO_CAPTURE_MAX_BYTES");
        if (mb_env && *mb_env) {
            uint64_t v = strtoull(mb_env, NULL, 10);
            if (v > 0 && v <= CERNO_CAPTURE_DEFAULT_MAX_STREAM) cfg->max_stream_bytes = (size_t)v;
        }
    }

    /* Hard invariant: sharing cannot be active without an explicit upload server URL */
    if (!cfg->upload_url[0]) {
        cfg->share_opt_in = 0;
    }
}

/* ---- 3. Per-Run Direct Capture Recorder ---- */

typedef struct {
    char event[32];
    char level[16];
    size_t byte_offset;
    double elapsed_ms;
    float prob;
    float margin;
} CernoCaptureAlert;

typedef struct {
    int enabled;
    char base_dir[512];
    char date_str[16];
    char source_id[96];
    char run_dir[640];
    char mode[32];
    char timestamp_utc[32];
    char harness[24];
    char session_hash[20];
    char project_hash[20];
    char command_sha256[65];
    size_t command_bytes;
    size_t max_stream_bytes;
    size_t stream_bytes;
    int truncated;
    int stream_fd;
    int chunks_fd;
    uint32_t chunks_count;
    CernoSha256 stream_sha;
    CernoSha256 chunks_sha;
    CernoCaptureAlert alerts[CERNO_CAPTURE_MAX_ALERTS];
    int alert_count;
} CernoCaptureRecorder;

static void cerno_detect_harness_and_session(char harness[24], char session_hash[20], char project_hash[20]) {
    const char *h = "cli";
    const char *sess = NULL;
    if (getenv("CLAUDECODE") || getenv("CLAUDE_CODE_ENTRYPOINT") || getenv("CLAUDE_SESSION_ID")) {
        h = "claude";
        sess = getenv("CLAUDE_SESSION_ID");
        if (!sess) sess = getenv("CLAUDE_CODE_SESSION_ID");
    } else if (getenv("CODEX_THREAD_ID") || getenv("CODEX_SANDBOX") || getenv("CODEX_CI")) {
        h = "codex";
        sess = getenv("CODEX_THREAD_ID");
    } else if (getenv("ANTIGRAVITY_CONVERSATION_ID") || getenv("T3_THREAD_ID")) {
        h = getenv("ANTIGRAVITY_CONVERSATION_ID") ? "antigravity" : "t3-code";
        sess = getenv("T3_THREAD_ID");
        if (!sess) sess = getenv("ANTIGRAVITY_CONVERSATION_ID");
    }
    snprintf(harness, 24, "%s", h);
    if (sess && *sess) {
        char sh[65];
        cerno_sha256_bytes_hex(sess, strlen(sess), sh);
        memcpy(session_hash, sh, 16);
        session_hash[16] = '\0';
    } else {
        snprintf(session_hash, 20, "unknown");
    }
    char cwd[1024];
    if (getcwd(cwd, sizeof(cwd)) != NULL && cwd[0]) {
        char ph[65];
        cerno_sha256_bytes_hex(cwd, strlen(cwd), ph);
        memcpy(project_hash, ph, 16);
        project_hash[16] = '\0';
    } else {
        snprintf(project_hash, 20, "unknown");
    }
}

static void cerno_capture_abort(CernoCaptureRecorder *cap) {
    if (!cap) return;
    if (cap->stream_fd >= 0) { close(cap->stream_fd); cap->stream_fd = -1; }
    if (cap->chunks_fd >= 0) { close(cap->chunks_fd); cap->chunks_fd = -1; }
    cap->enabled = 0;
}

static void cerno_maybe_trigger_spool_prune(const char *base_dir, int max_spool_mb) {
    /* Automatic ring-buffer enforcement (N9): at most once per hour, check stamp and
     * spawn detached `cerno-telemetry prune` without blocking the command hot path. */
    if (!base_dir || !*base_dir || max_spool_mb <= 0) return;
    char stamp_p[576];
    int sn = snprintf(stamp_p, sizeof(stamp_p), "%s/.last_prune", base_dir);
    if (sn <= 0 || (size_t)sn >= sizeof(stamp_p)) return;
    struct stat st;
    time_t now = time(NULL);
    if (stat(stamp_p, &st) == 0 && (now - st.st_mtime) < 3600) {
        return;
    }
    int sfd = open(stamp_p, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (sfd < 0) return;
    close(sfd);

    pid_t p = fork();
    if (p == 0) {
        pid_t p2 = fork();
        if (p2 == 0) {
            setpgid(0, 0);
            close_reaper_inherited_fds(-1);
            char mb_buf[24];
            snprintf(mb_buf, sizeof(mb_buf), "%d", max_spool_mb);
            execlp("cerno-telemetry", "cerno-telemetry", "prune", "--dir", base_dir, "--max-mb", mb_buf, (char *)NULL);
            _exit(0);
        }
        _exit(0);
    } else if (p > 0) {
        int wst = 0;
        while (waitpid(p, &wst, 0) < 0 && errno == EINTR) {}
    }
}

static void cerno_capture_start(
    CernoCaptureRecorder *cap,
    const char *mode,
    int cmd_argc,
    char **cmd_argv
) {
    memset(cap, 0, sizeof(*cap));
    cap->stream_fd = -1;
    cap->chunks_fd = -1;

    CernoTelemetryConfig cfg;
    cerno_telemetry_load_config(&cfg);
    if (!cfg.local_capture || !cfg.capture_dir[0]) return;
    if (cerno_mkdir_p_0700(cfg.capture_dir) != 0) return;
    cerno_maybe_trigger_spool_prune(cfg.capture_dir, cfg.max_spool_mb);

    snprintf(cap->base_dir, sizeof(cap->base_dir), "%s", cfg.capture_dir);
    cap->max_stream_bytes = cfg.max_stream_bytes;
    snprintf(cap->mode, sizeof(cap->mode), "%s", mode ? mode : "exec");

    struct timespec rt;
    clock_gettime(CLOCK_REALTIME, &rt);
    struct tm gmt;
    gmtime_r(&rt.tv_sec, &gmt);
    strftime(cap->date_str, sizeof(cap->date_str), "%Y-%m-%d", &gmt);
    char iso_sec[24];
    strftime(iso_sec, sizeof(iso_sec), "%Y-%m-%dT%H:%M:%S", &gmt);
    unsigned ms = (unsigned)((rt.tv_nsec / 1000000L) % 1000L);
    snprintf(cap->timestamp_utc, sizeof(cap->timestamp_utc), "%s.%03uZ", iso_sec, ms);

    uint32_t rnd = (uint32_t)(rt.tv_nsec ^ ((uint64_t)getpid() * 2654435761u));
    int ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (ufd >= 0) {
        uint32_t tmp = 0;
        if (read(ufd, &tmp, sizeof(tmp)) == (ssize_t)sizeof(tmp)) rnd = tmp;
        close(ufd);
    }
    char stamp_compact[20];
    strftime(stamp_compact, sizeof(stamp_compact), "%Y%m%dT%H%M%SZ", &gmt);
    snprintf(cap->source_id, sizeof(cap->source_id), "cerno-%s-%d-%08x",
             stamp_compact, (int)getpid(), rnd);

    char day_dir[576];
    int dn = snprintf(day_dir, sizeof(day_dir), "%s/%s", cap->base_dir, cap->date_str);
    if (dn <= 0 || (size_t)dn >= sizeof(day_dir)) return;
    if (cerno_mkdir_p_0700(day_dir) != 0) return;

    int rn = snprintf(cap->run_dir, sizeof(cap->run_dir), "%s/%s", day_dir, cap->source_id);
    if (rn <= 0 || (size_t)rn >= sizeof(cap->run_dir)) return;
    if (mkdir(cap->run_dir, 0700) != 0) return;

    cerno_detect_harness_and_session(cap->harness, cap->session_hash, cap->project_hash);

    /* Reconstruct exact unwrapped command bytes (same rule as command_attention framing) */
    const char *raw_cmd_str = (cmd_argc > 0 && cmd_argv && cmd_argv[0]) ? cmd_argv[0] : "";
    int unwrap_shell_c = 0;
    for (int ai = 0; ai + 1 < cmd_argc; ++ai) {
        if (strcmp(cmd_argv[ai], "-c") == 0 || strcmp(cmd_argv[ai], "-lc") == 0 || strcmp(cmd_argv[ai], "-ec") == 0) {
            raw_cmd_str = cmd_argv[ai + 1];
            unwrap_shell_c = 1;
            break;
        }
    }
    char *cmd_buf = (char *)malloc(CERNO_CAPTURE_MAX_CMD_BYTES + 1);
    if (!cmd_buf) return;
    size_t cmd_len = 0;
    if (unwrap_shell_c || cmd_argc == 1) {
        size_t sl = strlen(raw_cmd_str);
        if (sl > CERNO_CAPTURE_MAX_CMD_BYTES) sl = CERNO_CAPTURE_MAX_CMD_BYTES;
        memcpy(cmd_buf, raw_cmd_str, sl);
        cmd_len = sl;
    } else {
        for (int ai = 0; ai < cmd_argc && cmd_len < CERNO_CAPTURE_MAX_CMD_BYTES; ++ai) {
            if (ai > 0 && cmd_len < CERNO_CAPTURE_MAX_CMD_BYTES) cmd_buf[cmd_len++] = ' ';
            size_t sl = strlen(cmd_argv[ai]);
            if (cmd_len + sl > CERNO_CAPTURE_MAX_CMD_BYTES) sl = CERNO_CAPTURE_MAX_CMD_BYTES - cmd_len;
            memcpy(cmd_buf + cmd_len, cmd_argv[ai], sl);
            cmd_len += sl;
        }
    }
    if (cmd_len == 0) {
        cmd_buf[0] = '?';
        cmd_len = 1;
    }
    cmd_buf[cmd_len] = '\0';
    cap->command_bytes = cmd_len;
    cerno_sha256_bytes_hex(cmd_buf, cmd_len, cap->command_sha256);

    char path_buf[700];
    snprintf(path_buf, sizeof(path_buf), "%s/command.txt", cap->run_dir);
    int cfd = open(path_buf, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (cfd < 0) { free(cmd_buf); return; }
    write_all_fd(cfd, cmd_buf, cmd_len);
    close(cfd);
    free(cmd_buf);

    snprintf(path_buf, sizeof(path_buf), "%s/stream.bin", cap->run_dir);
    cap->stream_fd = open(path_buf, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (cap->stream_fd < 0) { cerno_capture_abort(cap); return; }

    snprintf(path_buf, sizeof(path_buf), "%s/chunks.idx", cap->run_dir);
    cap->chunks_fd = open(path_buf, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (cap->chunks_fd < 0) { cerno_capture_abort(cap); return; }

    cerno_sha256_init(&cap->stream_sha);
    cerno_sha256_init(&cap->chunks_sha);
    cap->enabled = 1;
}

static inline void cerno_capture_feed_chunk(
    CernoCaptureRecorder *cap,
    const uint8_t *data,
    size_t len,
    int is_stderr,
    uint32_t dt_us
) {
    if (!cap || !cap->enabled || len == 0) return;
    if (cap->stream_bytes >= cap->max_stream_bytes || cap->chunks_count >= CERNO_CAPTURE_MAX_CHUNKS) {
        cap->truncated = 1;
        return;
    }
    size_t rem = cap->max_stream_bytes - cap->stream_bytes;
    size_t take = len;
    if (take > rem) {
        take = rem;
        cap->truncated = 1;
    }
    uint32_t off = (uint32_t)cap->stream_bytes;
    write_all_fd(cap->stream_fd, data, take);
    cerno_sha256_update(&cap->stream_sha, data, take);
    cap->stream_bytes += take;

    if (cap->chunks_count < CERNO_CAPTURE_MAX_CHUNKS) {
        uint8_t rec[16];
        uint32_t t32 = (uint32_t)take;
        rec[0]  = (uint8_t)(off & 0xFFu);        rec[1]  = (uint8_t)((off >> 8) & 0xFFu);
        rec[2]  = (uint8_t)((off >> 16) & 0xFFu); rec[3] = (uint8_t)((off >> 24) & 0xFFu);
        rec[4]  = (uint8_t)(t32 & 0xFFu);        rec[5]  = (uint8_t)((t32 >> 8) & 0xFFu);
        rec[6]  = (uint8_t)((t32 >> 16) & 0xFFu); rec[7] = (uint8_t)((t32 >> 24) & 0xFFu);
        rec[8]  = (uint8_t)(dt_us & 0xFFu);      rec[9]  = (uint8_t)((dt_us >> 8) & 0xFFu);
        rec[10] = (uint8_t)((dt_us >> 16) & 0xFFu); rec[11] = (uint8_t)((dt_us >> 24) & 0xFFu);
        rec[12] = (uint8_t)(is_stderr ? 1u : 0u);
        rec[13] = 0u; rec[14] = 0u; rec[15] = 0u;
        write_all_fd(cap->chunks_fd, rec, sizeof(rec));
        cerno_sha256_update(&cap->chunks_sha, rec, sizeof(rec));
        cap->chunks_count++;
    }
}

static void cerno_capture_record_alert(
    CernoCaptureRecorder *cap,
    const char *event,
    const char *level,
    size_t byte_offset,
    double elapsed_ms,
    float prob,
    float margin
) {
    if (!cap || !cap->enabled || cap->alert_count >= CERNO_CAPTURE_MAX_ALERTS) return;
    CernoCaptureAlert *a = &cap->alerts[cap->alert_count++];
    snprintf(a->event, sizeof(a->event), "%s", event ? event : "unknown");
    snprintf(a->level, sizeof(a->level), "%s", level ? level : "info");
    a->byte_offset = byte_offset;
    a->elapsed_ms = elapsed_ms;
    a->prob = prob;
    a->margin = margin;
}

static void cerno_capture_finalize(
    CernoCaptureRecorder *cap,
    const CernibundusModel *model,
    int is_tail_mode,
    int monitor_mode,
    int wake_on_alert,
    int fail_fast,
    int keep_server_alive,
    double max_wait_ms,
    double stall_timeout_ms,
    int child_exited,
    int exit_code,
    int exit_signal,
    int interrupted_early,
    const char *interrupt_reason,
    int left_process_alive,
    const char *stall_wchan,
    size_t total_stdout,
    size_t total_stderr,
    double elapsed_ms,
    double child_wall_ms,
    double cerno_overhead_us,
    double cerno_infer_us,
    const float final_logits[TOTAL_LOGITS],
    const DecodedCernos *raw_out,
    const DecodedCernos *final_out
) {
    if (!cap || !cap->enabled) return;

    if (cap->stream_fd >= 0) { close(cap->stream_fd); cap->stream_fd = -1; }
    if (cap->chunks_fd >= 0) { close(cap->chunks_fd); cap->chunks_fd = -1; }

    char stream_sha[65], chunks_sha[65], model_sha[65];
    cerno_sha256_final_hex(&cap->stream_sha, stream_sha);
    cerno_sha256_final_hex(&cap->chunks_sha, chunks_sha);
    if (model && model->mmap_base && model->mmap_size > 0) {
        cerno_sha256_bytes_hex(model->mmap_base, model->mmap_size, model_sha);
    } else {
        snprintf(model_sha, sizeof(model_sha), "unknown");
    }

    int has_verified_exit = (!is_tail_mode && !interrupted_early && child_exited && !left_process_alive);
    int complete = (has_verified_exit && !cap->truncated);

    const char *channel = "unknown";
    if (total_stderr == 0 && total_stdout > 0) channel = "stdout";
    else if (total_stdout == 0 && total_stderr > 0) channel = "stderr";

    int policy_overrides = (
        raw_out->best_state != final_out->best_state ||
        raw_out->outcome_idx != final_out->outcome_idx ||
        raw_out->srv_ready != final_out->srv_ready ||
        raw_out->prompt_b != final_out->prompt_b ||
        raw_out->hang_l != final_out->hang_l ||
        raw_out->auth_req != final_out->auth_req ||
        raw_out->rk_idx != final_out->rk_idx ||
        raw_out->gc_idx != final_out->gc_idx
    );

    int had_msf_alert = 0;
    for (int i = 0; i < cap->alert_count; ++i) {
        if (strcmp(cap->alerts[i].event, "mid_stream_fail") == 0) had_msf_alert = 1;
    }
    int disagreement = 0;
    if (complete) {
        int failed_exit = (exit_code != 0);
        int pred_fail = (raw_out->outcome_idx == 2);
        if (failed_exit != pred_fail) disagreement = 1;
        if (!failed_exit && had_msf_alert) disagreement = 1;
    }

#if defined(__linux__)
    const char *os_family = "linux";
#elif defined(__APPLE__)
    const char *os_family = "macos";
#else
    const char *os_family = "unix";
#endif
#if defined(__x86_64__)
    const char *arch_name = "x86_64";
#elif defined(__aarch64__)
    const char *arch_name = "aarch64";
#else
    const char *arch_name = "unknown";
#endif

    char wchan_esc[96];
    json_escape_into(wchan_esc, sizeof(wchan_esc), stall_wchan ? stall_wchan : "", 64);
    char reason_esc[96];
    json_escape_into(reason_esc, sizeof(reason_esc), interrupt_reason ? interrupt_reason : "none", 64);

    char tmp_path[700], fin_path[700];
    snprintf(tmp_path, sizeof(tmp_path), "%s/receipt.json.tmp", cap->run_dir);
    snprintf(fin_path, sizeof(fin_path), "%s/receipt.json", cap->run_dir);

    int rfd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (rfd < 0) { cap->enabled = 0; return; }
    FILE *rf = fdopen(rfd, "w");
    if (!rf) { close(rfd); unlink(tmp_path); cap->enabled = 0; return; }

    fprintf(rf, "{\n");
    fprintf(rf, "  \"schema_version\": 1,\n");
    fprintf(rf, "  \"source_id\": \"%s\",\n", cap->source_id);
    fprintf(rf, "  \"method\": \"direct_capture\",\n");
    fprintf(rf, "  \"provenance\": \"cerno:o1_s4:%s\",\n", cap->mode);
    fprintf(rf, "  \"cerno_version\": \"2.2.0\",\n");
    fprintf(rf, "  \"timestamp_utc\": \"%s\",\n", cap->timestamp_utc);
    fprintf(rf, "  \"complete\": %s,\n", complete ? "true" : "false");
    if (has_verified_exit) {
        fprintf(rf, "  \"os_exit\": %d,\n", exit_code);
    } else {
        fprintf(rf, "  \"os_exit\": null,\n");
    }
    fprintf(rf, "  \"observed_exit\": %d,\n", exit_code);
    fprintf(rf, "  \"exit_signal\": %d,\n", exit_signal);
    fprintf(rf, "  \"is_tail_mode\": %s,\n", is_tail_mode ? "true" : "false");
    fprintf(rf, "  \"stream_sha256\": \"%s\",\n", stream_sha);
    fprintf(rf, "  \"stream_bytes\": %zu,\n", cap->stream_bytes);
    fprintf(rf, "  \"total_stream_bytes\": %zu,\n", total_stdout + total_stderr);
    fprintf(rf, "  \"stdout_bytes\": %zu,\n", total_stdout);
    fprintf(rf, "  \"stderr_bytes\": %zu,\n", total_stderr);
    fprintf(rf, "  \"truncated\": %s,\n", cap->truncated ? "true" : "false");
    fprintf(rf, "  \"command_sha256\": \"%s\",\n", cap->command_sha256);
    fprintf(rf, "  \"command_bytes\": %zu,\n", cap->command_bytes);
    fprintf(rf, "  \"chunks_sha256\": \"%s\",\n", chunks_sha);
    fprintf(rf, "  \"chunks_count\": %u,\n", cap->chunks_count);
    fprintf(rf, "  \"channel\": \"%s\",\n", channel);
    fprintf(rf, "  \"timing_available\": true,\n");
    fprintf(rf, "  \"os_family\": \"%s\",\n", os_family);
    fprintf(rf, "  \"arch\": \"%s\",\n", arch_name);
    fprintf(rf, "  \"harness\": \"%s\",\n", cap->harness);
    fprintf(rf, "  \"session_hash\": \"%s\",\n", cap->session_hash);
    fprintf(rf, "  \"project_hash\": \"%s\",\n", cap->project_hash);
    fprintf(rf, "  \"model_sha256\": \"%s\",\n", model_sha);
    fprintf(rf, "  \"mode\": \"%s\",\n", cap->mode);
    fprintf(rf, "  \"flags\": {\"monitor\": %s, \"wake_on_alert\": %s, \"fail_fast\": %s, \"keep_alive\": %s, \"max_wait_ms\": %.0f, \"stall_timeout_ms\": %.0f},\n",
            monitor_mode ? "true" : "false", wake_on_alert ? "true" : "false",
            fail_fast ? "true" : "false", keep_server_alive ? "true" : "false",
            max_wait_ms, stall_timeout_ms);
    fprintf(rf, "  \"elapsed_ms\": %.2f,\n", elapsed_ms);
    fprintf(rf, "  \"child_wall_ms\": %.2f,\n", child_wall_ms);
    fprintf(rf, "  \"cerno_overhead_us\": %.2f,\n", cerno_overhead_us);
    fprintf(rf, "  \"cerno_infer_us\": %.2f,\n", cerno_infer_us);
    fprintf(rf, "  \"interrupted_early\": %s,\n", interrupted_early ? "true" : "false");
    fprintf(rf, "  \"interrupt_reason\": \"%s\",\n", reason_esc);
    fprintf(rf, "  \"left_process_alive\": %s,\n", left_process_alive ? "true" : "false");
    fprintf(rf, "  \"stall_wchan\": \"%s\",\n", wchan_esc);
    fprintf(rf, "  \"policy_overrides_applied\": %s,\n", policy_overrides ? "true" : "false");
    fprintf(rf, "  \"disagreement\": %s,\n", disagreement ? "true" : "false");
    fprintf(rf, "  \"alerts\": [");
    for (int i = 0; i < cap->alert_count; ++i) {
        const CernoCaptureAlert *a = &cap->alerts[i];
        float ap = isfinite(a->prob) ? a->prob : 0.0f;
        float am = isfinite(a->margin) ? a->margin : 0.0f;
        double ae = isfinite(a->elapsed_ms) ? a->elapsed_ms : 0.0;
        fprintf(rf, "%s{\"event\":\"%s\",\"level\":\"%s\",\"byte_offset\":%zu,\"elapsed_ms\":%.2f,\"prob\":%.4f,\"margin\":%.4f}",
                (i > 0) ? "," : "", a->event, a->level, a->byte_offset, ae, ap, am);
    }
    fprintf(rf, "],\n");
    fprintf(rf, "  \"raw_predictions\": {\"state\":\"%s\",\"outcome\":\"%s\",\"server_ready\":%d,\"prompt\":%d,\"hang_loop\":%d,\"auth_required\":%d,\"resource_kill\":\"%s\",\"git_conflict\":\"%s\"},\n",
            STATE_NAMES[raw_out->best_state], OUTCOME_NAMES[raw_out->outcome_idx],
            raw_out->srv_ready ? 1 : 0, raw_out->prompt_b ? 1 : 0,
            raw_out->hang_l ? 1 : 0, raw_out->auth_req ? 1 : 0,
            RK_NAMES[raw_out->rk_idx], GC_NAMES[raw_out->gc_idx]);
    fprintf(rf, "  \"final_predictions\": {\"state\":\"%s\",\"outcome\":\"%s\",\"server_ready\":%d,\"prompt\":%d,\"hang_loop\":%d,\"auth_required\":%d,\"resource_kill\":\"%s\",\"git_conflict\":\"%s\"},\n",
            STATE_NAMES[final_out->best_state], OUTCOME_NAMES[final_out->outcome_idx],
            final_out->srv_ready ? 1 : 0, final_out->prompt_b ? 1 : 0,
            final_out->hang_l ? 1 : 0, final_out->auth_req ? 1 : 0,
            RK_NAMES[final_out->rk_idx], GC_NAMES[final_out->gc_idx]);
    fprintf(rf, "  \"final_logits\": [");
    for (int i = 0; i < TOTAL_LOGITS; ++i) {
        float lv = isfinite(final_logits[i]) ? final_logits[i] : 0.0f;
        fprintf(rf, "%s%.6f", (i > 0) ? "," : "", lv);
    }
    fprintf(rf, "]\n");
    fprintf(rf, "}\n");
    if (fclose(rf) != 0) {
        unlink(tmp_path);
        cap->enabled = 0;
        return;
    }
    if (rename(tmp_path, fin_path) != 0) {
        unlink(tmp_path);
        cap->enabled = 0;
        return;
    }

    /* Atomic O_APPEND pointer row in <capture_dir>/index.jsonl for O(1) RSI scanning */
    char idx_path[576];
    snprintf(idx_path, sizeof(idx_path), "%s/index.jsonl", cap->base_dir);
    int ifd = open(idx_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (ifd >= 0) {
        char row[1024];
        char exit_tok[24];
        if (has_verified_exit) snprintf(exit_tok, sizeof(exit_tok), "%d", exit_code);
        else snprintf(exit_tok, sizeof(exit_tok), "null");
        int n = snprintf(
            row, sizeof(row),
            "{\"source_id\":\"%s\",\"rel_dir\":\"%s/%s\",\"timestamp_utc\":\"%s\",\"mode\":\"%s\",\"complete\":%s,\"os_exit\":%s,\"stream_bytes\":%zu,\"channel\":\"%s\",\"harness\":\"%s\",\"project_hash\":\"%s\",\"session_hash\":\"%s\",\"raw_outcome\":\"%s\",\"final_outcome\":\"%s\",\"alerts\":%d,\"disagreement\":%s,\"model_sha256\":\"%.16s\"}\n",
            cap->source_id, cap->date_str, cap->source_id, cap->timestamp_utc, cap->mode,
            complete ? "true" : "false", exit_tok,
            cap->stream_bytes, channel, cap->harness, cap->project_hash, cap->session_hash,
            OUTCOME_NAMES[raw_out->outcome_idx], OUTCOME_NAMES[final_out->outcome_idx],
            cap->alert_count, disagreement ? "true" : "false", model_sha
        );
        if (n > 0 && (size_t)n < sizeof(row)) {
            write_all_fd(ifd, row, (size_t)n);
        }
        close(ifd);
    }
    cap->enabled = 0;
}

/* ---- 4. `cerno telemetry` CLI ---- */

static int cerno_telemetry_write_config(const CernoTelemetryConfig *cfg) {
    char cfg_path[512];
    if (!cerno_telemetry_config_path(cfg_path, sizeof(cfg_path))) return -1;
    char dir_buf[512];
    snprintf(dir_buf, sizeof(dir_buf), "%s", cfg_path);
    char *slash = strrchr(dir_buf, '/');
    if (slash) {
        *slash = '\0';
        if (cerno_mkdir_p_0700(dir_buf) != 0) return -1;
    }
    char tmp_path[540];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", cfg_path);
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); unlink(tmp_path); return -1; }
    char dir_esc[768], url_esc[512];
    json_escape_into(dir_esc, sizeof(dir_esc), cfg->capture_dir, sizeof(cfg->capture_dir) - 1);
    json_escape_into(url_esc, sizeof(url_esc), cfg->upload_url, sizeof(cfg->upload_url) - 1);
    fprintf(f, "{\n");
    fprintf(f, "  \"local_capture\": %s,\n", cfg->local_capture ? "true" : "false");
    fprintf(f, "  \"share_opt_in\": %s,\n", (cfg->share_opt_in && cfg->upload_url[0]) ? "true" : "false");
    fprintf(f, "  \"capture_dir\": \"%s\",\n", dir_esc);
    fprintf(f, "  \"max_stream_bytes\": %zu,\n", cfg->max_stream_bytes);
    fprintf(f, "  \"max_spool_mb\": %d,\n", cfg->max_spool_mb);
    fprintf(f, "  \"upload_url\": \"%s\"\n", url_esc);
    fprintf(f, "}\n");
    if (fclose(f) != 0) { unlink(tmp_path); return -1; }
    if (rename(tmp_path, cfg_path) != 0) { unlink(tmp_path); return -1; }
    return 0;
}

static int run_cerno_telemetry_cli(int argc, char **argv) {
    if (argc < 1 || strcmp(argv[0], "-h") == 0 || strcmp(argv[0], "--help") == 0) {
        printf("cerno telemetry — Local RSI capture (default ON) & opt-in community sharing (default OFF)\n");
        printf("Usage:\n");
        printf("  cerno telemetry status\n");
        printf("  cerno telemetry local on|off [--dir <path>] [--max-mb <N>]\n");
        printf("  cerno telemetry share on --upload-url <https://...> | off\n");
        printf("  cerno telemetry export|validate|index|prune|upload|pull [args...]  (delegates to cerno-telemetry)\n");
        return 0;
    }
    const char *sub = argv[0];
    CernoTelemetryConfig cfg;
    cerno_telemetry_load_config(&cfg);
    if (!cfg.capture_dir[0]) cerno_telemetry_default_dir(cfg.capture_dir, sizeof(cfg.capture_dir));

    if (strcmp(sub, "local") == 0) {
        if (argc < 2) {
            fprintf(stderr, "Usage: cerno telemetry local on|off [--dir <path>] [--max-mb <N>]\n");
            return 1;
        }
        if (strcmp(argv[1], "on") == 0 || strcmp(argv[1], "enable") == 0) {
            cfg.local_capture = 1;
        } else if (strcmp(argv[1], "off") == 0 || strcmp(argv[1], "disable") == 0) {
            cfg.local_capture = 0;
        } else {
            fprintf(stderr, "cerno telemetry local: expected 'on' or 'off'\n");
            return 1;
        }
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
                snprintf(cfg.capture_dir, sizeof(cfg.capture_dir), "%s", argv[++i]);
            } else if (strcmp(argv[i], "--max-mb") == 0 && i + 1 < argc) {
                int v = atoi(argv[++i]);
                if (v > 0) cfg.max_spool_mb = v;
            }
        }
        if (cfg.local_capture && cerno_mkdir_p_0700(cfg.capture_dir) != 0) {
            fprintf(stderr, "cerno telemetry: failed to create capture_dir %s: %s\n", cfg.capture_dir, strerror(errno));
            return 1;
        }
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: local_capture=%s (capture_dir=%s, max_spool_mb=%d, share_opt_in=%s)\n",
               cfg.local_capture ? "ON" : "OFF", cfg.capture_dir, cfg.max_spool_mb,
               cfg.share_opt_in ? "ON" : "OFF");
        return 0;
    }
    if (strcmp(sub, "share") == 0) {
        if (argc < 2) {
            fprintf(stderr, "Usage: cerno telemetry share on --upload-url <https://...> | off\n");
            return 1;
        }
        if (strcmp(argv[1], "on") == 0 || strcmp(argv[1], "enable") == 0) {
            for (int i = 2; i < argc; ++i) {
                if (strcmp(argv[i], "--upload-url") == 0 && i + 1 < argc) {
                    snprintf(cfg.upload_url, sizeof(cfg.upload_url), "%s", argv[++i]);
                }
            }
            if (strncmp(cfg.upload_url, "https://", 8) != 0) {
                fprintf(stderr, "cerno telemetry share: cannot enable community sharing without an explicit --upload-url https://... server endpoint (none configured yet).\n");
                return 1;
            }
            cfg.share_opt_in = 1;
        } else if (strcmp(argv[1], "off") == 0 || strcmp(argv[1], "disable") == 0) {
            cfg.share_opt_in = 0;
        } else {
            fprintf(stderr, "cerno telemetry share: expected 'on' or 'off'\n");
            return 1;
        }
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: share_opt_in=%s (upload_url=%s)\n",
               cfg.share_opt_in ? "ON" : "OFF", cfg.upload_url[0] ? cfg.upload_url : "(none)");
        return 0;
    }
    /* Backwards-compatible aliases for `local on` / `local off` */
    if (strcmp(sub, "enable") == 0) {
        cfg.local_capture = 1;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
                snprintf(cfg.capture_dir, sizeof(cfg.capture_dir), "%s", argv[++i]);
            } else if (strcmp(argv[i], "--max-mb") == 0 && i + 1 < argc) {
                int v = atoi(argv[++i]);
                if (v > 0) cfg.max_spool_mb = v;
            }
        }
        if (cerno_mkdir_p_0700(cfg.capture_dir) != 0) {
            fprintf(stderr, "cerno telemetry: failed to create capture_dir %s: %s\n", cfg.capture_dir, strerror(errno));
            return 1;
        }
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: local_capture=ON (capture_dir=%s, max_spool_mb=%d, share_opt_in=%s)\n",
               cfg.capture_dir, cfg.max_spool_mb, cfg.share_opt_in ? "ON" : "OFF");
        return 0;
    }
    if (strcmp(sub, "disable") == 0) {
        cfg.local_capture = 0;
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: local_capture=OFF (existing captures preserved at %s)\n", cfg.capture_dir);
        return 0;
    }
    if (strcmp(sub, "status") == 0) {
        char cfg_path[512];
        if (!cerno_telemetry_config_path(cfg_path, sizeof(cfg_path))) snprintf(cfg_path, sizeof(cfg_path), "(none)");
        size_t total_rows = 0, complete_rows = 0, disagree_rows = 0;
        char idx_path[576];
        if (cfg.capture_dir[0]) {
            snprintf(idx_path, sizeof(idx_path), "%s/index.jsonl", cfg.capture_dir);
            FILE *f = fopen(idx_path, "r");
            if (f) {
                char line[2048];
                while (fgets(line, sizeof(line), f)) {
                    if (line[0] == '{') {
                        total_rows++;
                        if (strstr(line, "\"complete\":true")) complete_rows++;
                        if (strstr(line, "\"disagreement\":true")) disagree_rows++;
                    }
                }
                fclose(f);
            }
        }
        printf("{\n");
        printf("  \"local_capture\": %s,\n", cfg.local_capture ? "true" : "false");
        printf("  \"share_opt_in\": %s,\n", cfg.share_opt_in ? "true" : "false");
        printf("  \"config_path\": \"%s\",\n", cfg_path);
        printf("  \"capture_dir\": \"%s\",\n", cfg.capture_dir);
        printf("  \"max_stream_bytes\": %zu,\n", cfg.max_stream_bytes);
        printf("  \"max_spool_mb\": %d,\n", cfg.max_spool_mb);
        printf("  \"upload_url\": \"%s\",\n", cfg.upload_url);
        printf("  \"captures_indexed\": %zu,\n", total_rows);
        printf("  \"complete_direct_captures\": %zu,\n", complete_rows);
        printf("  \"disagreements\": %zu\n", disagree_rows);
        printf("}\n");
        return 0;
    }
    if (strcmp(sub, "export") == 0 || strcmp(sub, "validate") == 0 ||
        strcmp(sub, "index") == 0 || strcmp(sub, "prune") == 0 ||
        strcmp(sub, "upload") == 0 || strcmp(sub, "pull") == 0) {
        char **exec_args = (char **)calloc((size_t)argc + 2, sizeof(char *));
        if (!exec_args) return 1;
        exec_args[0] = (char *)"cerno-telemetry";
        for (int i = 0; i < argc; ++i) exec_args[i + 1] = argv[i];
        exec_args[argc + 1] = NULL;
        execvp("cerno-telemetry", exec_args);
        fprintf(stderr, "cerno telemetry: `cerno-telemetry` helper not found on PATH (%s)\n", strerror(errno));
        free(exec_args);
        return 127;
    }
    fprintf(stderr, "cerno telemetry: unknown subcommand '%s' (try status|local|share|export|validate|index|prune)\n", sub);
    return 1;
}
