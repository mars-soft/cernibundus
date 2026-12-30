/*
 * cerno_sha256_config.inc.c — Pure-C11 FIPS-180-4 SHA-256, Telemetry Config, and Spool Helpers
 *
 * Included by cernibundus_o1_s4.c before capture_telemetry.inc.c.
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

static void cerno_model_provenance_hashes(const CernibundusModel *model, char model_sha[65], char cutoffs_sha[65]) {
    if (model && model->mmap_base && model->mmap_size > 0) {
        cerno_sha256_bytes_hex(model->mmap_base, model->mmap_size, model_sha);
    } else {
        snprintf(model_sha, 65, "unknown");
    }
    if (model && model->cutoffs.loaded_from_sidecar && model->cutoffs.sidecar_len > 0) {
        cerno_sha256_bytes_hex(model->cutoffs.sidecar_raw, model->cutoffs.sidecar_len, cutoffs_sha);
    } else {
        snprintf(cutoffs_sha, 65, "default");
    }
}

static void cerno_detect_harness_and_session(char harness[24], char session_hash[20], char project_hash[20]) {
    const char *h = "cli";
    const char *sess = NULL;
    const char *t3_tid = getenv("T3CODE_THREAD_ID");
    if (!t3_tid || !*t3_tid) t3_tid = getenv("T3_THREAD_ID");
    if (getenv("CLAUDECODE") || getenv("CLAUDE_CODE_ENTRYPOINT") || getenv("CLAUDE_SESSION_ID")) {
        h = "claude";
        sess = getenv("CLAUDE_SESSION_ID");
        if (!sess || !*sess) sess = getenv("CLAUDE_CODE_SESSION_ID");
        if (!sess || !*sess) sess = t3_tid;
    } else if (getenv("CODEX_THREAD_ID") || getenv("CODEX_SANDBOX") || getenv("CODEX_CI")) {
        h = "codex";
        sess = getenv("CODEX_THREAD_ID");
        if (!sess || !*sess) sess = t3_tid;
    } else if (getenv("ANTIGRAVITY_CONVERSATION_ID") || (t3_tid && *t3_tid)) {
        h = getenv("ANTIGRAVITY_CONVERSATION_ID") ? "antigravity" : "t3-code";
        sess = t3_tid;
        if (!sess || !*sess) sess = getenv("ANTIGRAVITY_CONVERSATION_ID");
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
