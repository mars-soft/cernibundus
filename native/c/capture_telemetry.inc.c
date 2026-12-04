/*
 * capture_telemetry.inc.c — Per-Run Direct Capture Flight Recorder
 *
 * Included by cernibundus_o1_s4.c between cerno_sha256_config.inc.c and
 * cerno_telemetry_cli.inc.c. Writes per-run direct captures (`command.txt`,
 * `stream.bin`, `chunks.idx`, atomic `receipt.json`, and `index.jsonl`).
 */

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
    const char *shell_cmd = cerno_extract_shell_cmd(cmd_argc, cmd_argv);
    const char *raw_cmd_str = shell_cmd ? shell_cmd : ((cmd_argc > 0 && cmd_argv && cmd_argv[0]) ? cmd_argv[0] : "");
    int unwrap_shell_c = (shell_cmd != NULL);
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

    char stream_sha[65], chunks_sha[65], model_sha[65], cutoffs_sha[65];
    cerno_sha256_final_hex(&cap->stream_sha, stream_sha);
    cerno_sha256_final_hex(&cap->chunks_sha, chunks_sha);
    cerno_model_provenance_hashes(model, model_sha, cutoffs_sha);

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
    fprintf(rf, "  \"cutoffs_sha256\": \"%s\",\n", cutoffs_sha);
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
