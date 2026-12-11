/* Execution context and atomic live status snapshot sidecar for external monitors (e.g. T3 Code). */

typedef struct {
    CernibundusModel *model;
    CernibundusState st;
    CernibundusStreamParser parser;
    CernoCaptureRecorder cap;
    pid_t pid;
    pid_t tail_watch_pid;
    size_t tail_base_offset;
    int tail_offset_valid;
    int cmd_argc;
    char **cmd_argv;
    int passthrough;
    int emit_json_summary;
    int is_shell_wrapper;
    int agent_shell_mode;
    int is_tail_mode;
    int monitor_mode;
    int fail_fast;
    int wake_on_alert;
    int keep_server_alive;
    int quiet_annotations;
    int use_held_stdin;
    int stdin_is_tty;
    int stdin_is_devnull;
    dev_t held_stdin_dev;
    ino_t held_stdin_ino;
    dev_t outer_stdin_dev;
    ino_t outer_stdin_ino;
    int tee_fd;
    double t_start_ns;
    double cerno_infer_ns;
    double last_chunk_ns;
    double last_active_ns;
    double last_file_io_ns;
    double last_file_io_probe_ns;
    double last_local_deadlock_reset_ns;
    double last_stall_poll_ns;
    double last_idle_heavy_probe_ns;
    double last_child_cerno_check_ns;
    double last_srv_sock_poll_ns;
    double last_stall_alert_ns;
    double last_prompt_poll_ns;
    double prompt_stdin_since_ns;
    uint64_t prev_cpu_ticks;
    uint64_t prompt_prev_cpu_ticks;
    uint64_t last_chunk_epoch_ns;
    uint64_t prev_file_mtime_ns;
    uint64_t prev_file_bytes;
    uint64_t prev_io_write_bytes;
    int prev_file_io_valid;
    char stall_wchan[64];
    char live_file_writer[32];
    char live_file_path[64];
    int stall_explicit;
    int stall_warning_emitted;
    int startup_bind_error_seen;
    int is_first_chunk;
    size_t total_stdout;
    size_t total_stderr;
    char tail_buf[2049];
    size_t tail_len;
    char recent_lines[12][160];
    uint64_t recent_line_hashes[12];
    int n_recent_lines;
    int recent_repeat_toks;
    char line_accum[160];
    size_t line_accum_len;
    int interrupted_early;
    int left_process_alive;
    int drain_pipes_to_log;
    int last_is_err;
    const char *interrupt_reason;
    double interrupt_detect_us;
    size_t next_outcome_check;
    size_t last_quiet_outcome_bytes;
    size_t susp_eval_bytes;
    int susp_fail_emitted;
    int confirmed_fail_emitted;
    int server_ready_emitted;
    int srv_probe_valid;
    int loop_probe_checked;
    DecodedCernos srv_probe_decoded;
    int prompt_probe_valid;
    int prompt_probe_line_checked;
    int prompt_probe_has_line_pd;
    uint16_t prompt_probe_tok;
    DecodedCernos prompt_probe_pd;
    DecodedCernos prompt_probe_line_pd;
    int live_cpu_active, live_file_io_active, live_has_remote, live_has_listen, live_has_timed_wait, live_has_ext_lock, live_dirty;
    int child_cerno_active;
    const char *live_alert;
    float susp_thresh;
    float susp_margin;
    float conf_thresh;
    float conf_margin;
    double max_wait_ms;
    double stall_timeout_ms;
    double prompt_silence_ms;
    uint16_t tok_buf[4096];
} CernoExecCtx;

static int cerno_mem_contains(const uint8_t *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) return 0;
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        if (hay[i] == (uint8_t)needle[0] && memcmp(hay + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

static int cerno_tail_stderr_invalidates_offset(const uint8_t *buf, size_t len) {
    return cerno_mem_contains(buf, len, "file truncated") ||
           cerno_mem_contains(buf, len, "has been replaced") ||
           cerno_mem_contains(buf, len, "has become inaccessible");
}

static double cerno_stall_poll_interval_ms(double stall_timeout_ms) {
    if (stall_timeout_ms <= 0.0) return 2000.0;
    double sp = stall_timeout_ms / 16.0;
    if (sp < 50.0) sp = 50.0;
    if (sp > 2000.0) sp = 2000.0;
    return sp;
}

static double cerno_idle_heavy_probe_interval_ms(double stall_timeout_ms) {
    double sp = cerno_stall_poll_interval_ms(stall_timeout_ms);
    if (stall_timeout_ms <= 0.0) return 15000.0;
    double hp = stall_timeout_ms / 12.0;
    if (hp < sp) hp = sp;
    if (hp > 15000.0) hp = 15000.0;
    return hp;
}

static void cerno_defer_to_child_cerno(CernoExecCtx *ctx, double now) {
    ctx->child_cerno_active = 1;
    ctx->last_child_cerno_check_ns = now;
    ctx->last_active_ns = now;
    ctx->last_local_deadlock_reset_ns = now;
    ctx->last_stall_poll_ns = now;
    ctx->last_prompt_poll_ns = now;
    ctx->prompt_stdin_since_ns = 0.0;
    ctx->stall_warning_emitted = 0;
    ctx->last_idle_heavy_probe_ns = 0.0;
}

static int cerno_ctx_defers_to_explicit_cerno(const CernoExecCtx *ctx) {
    dev_t outer_dev = ctx->use_held_stdin ? ctx->held_stdin_dev : ctx->outer_stdin_dev;
    ino_t outer_ino = ctx->use_held_stdin ? ctx->held_stdin_ino : ctx->outer_stdin_ino;
    return cerno_root_defers_to_explicit_cerno(ctx->pid, outer_dev, outer_ino);
}

typedef struct {
    int enabled;
    char dir_path[320];
    char final_path[384];
    char tmp_path[416];
    char cmd_esc[512];
    char cwd_esc[512];
    char log_esc[512];
    int has_log_path;
    int is_tail_mode;
    const char *mode;
    uint64_t proc_start_ticks;
    int64_t started_at_ms;
    double last_write_ns;
    size_t last_written_bytes;
} CernoLiveStatus;

static int64_t now_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static uint64_t now_epoch_ns(void) {
    struct timespec ts;
#ifdef CLOCK_REALTIME_COARSE
    clock_gettime(CLOCK_REALTIME_COARSE, &ts);
#else
    clock_gettime(CLOCK_REALTIME, &ts);
#endif
    return (ts.tv_sec > 0) ? ((uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec) : 0ULL;
}

static uint64_t read_self_start_ticks(void) {
    FILE *fp = fopen("/proc/self/stat", "r");
    if (!fp) return 0;
    char buf[1024];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    const char *rp = strrchr(buf, ')');
    if (!rp) return 0;
    const char *p = rp + 1;
    int field = 2;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        field++;
        if (field == 22) return (uint64_t)strtoull(p, NULL, 10);
        while (*p && *p != ' ') p++;
    }
    return 0;
}

static int write_exact_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        off += (size_t)w;
    }
    return 1;
}

static int cerno_ensure_private_dir(const char *path) {
    struct stat st;
    if (lstat(path, &st) == 0) {
        return S_ISDIR(st.st_mode) && st.st_uid == getuid() && (st.st_mode & 077) == 0;
    }
    if (mkdir(path, 0700) == 0) {
        return lstat(path, &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == getuid() && (st.st_mode & 077) == 0;
    }
    if (errno == EEXIST && lstat(path, &st) == 0) {
        return S_ISDIR(st.st_mode) && st.st_uid == getuid() && (st.st_mode & 077) == 0;
    }
    return 0;
}

static void cerno_prune_stale_snapshots(const char *dir_path) {
    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *de;
    int checked = 0;
    while ((de = readdir(d)) != NULL && checked < 64) {
        const char *name = de->d_name;
        if (name[0] < '1' || name[0] > '9') continue;
        char *endp = NULL;
        long pval = strtol(name, &endp, 10);
        if (!endp || strcmp(endp, ".json") != 0 || pval <= 0) continue;
        checked++;
        if (kill((pid_t)pval, 0) < 0 && errno == ESRCH) {
            char stale[416];
            int sn = snprintf(stale, sizeof(stale), "%s/%s", dir_path, name);
            if (sn > 0 && (size_t)sn < sizeof(stale)) unlink(stale);
        }
    }
    closedir(d);
}

static void cerno_build_command_preview(int cmd_argc, char **cmd_argv, char *out, size_t out_cap) {
    int start_i = 0;
    if (cmd_argc >= 2 && cmd_argv[0] &&
        (strcmp(cmd_argv[0], "-c") == 0 || strcmp(cmd_argv[0], "-lc") == 0 || strcmp(cmd_argv[0], "-ec") == 0)) {
        start_i = 1;
    }
    size_t pos = 0;
    for (int i = start_i; i < cmd_argc && pos + 2 < out_cap; ++i) {
        if (!cmd_argv[i]) continue;
        if (i > start_i && pos + 1 < out_cap) out[pos++] = ' ';
        for (const char *p = cmd_argv[i]; *p && pos + 1 < out_cap; ++p) {
            char ch = (*p == '\n' || *p == '\r' || *p == '\t') ? ' ' : *p;
            if (ch == ' ' && pos > 0 && out[pos - 1] == ' ') continue;
            out[pos++] = ch;
        }
    }
    while (pos > 0 && out[pos - 1] == ' ') pos--;
    out[pos] = '\0';
}

static void cerno_live_status_init(
    CernoLiveStatus *ls,
    int enabled,
    int is_tail_mode,
    const char *mode,
    int cmd_argc,
    char **cmd_argv,
    const char *log_path
) {
    memset(ls, 0, sizeof(*ls));
    if (!enabled) return;

    const char *xdg = getenv("XDG_RUNTIME_DIR");
    int ok = 0;
    if (xdg && xdg[0] == '/') {
        int n = snprintf(ls->dir_path, sizeof(ls->dir_path), "%s/cerno", xdg);
        if (n > 0 && (size_t)n < sizeof(ls->dir_path) && cerno_ensure_private_dir(ls->dir_path)) {
            ok = 1;
        }
    }
    if (!ok) {
        int n = snprintf(ls->dir_path, sizeof(ls->dir_path), "/tmp/cerno-%lu", (unsigned long)getuid());
        if (n > 0 && (size_t)n < sizeof(ls->dir_path) && cerno_ensure_private_dir(ls->dir_path)) {
            ok = 1;
        }
    }
    if (!ok) return;
    cerno_prune_stale_snapshots(ls->dir_path);

    pid_t self_pid = getpid();
    int fn = snprintf(ls->final_path, sizeof(ls->final_path), "%s/%d.json", ls->dir_path, (int)self_pid);
    int tn = snprintf(ls->tmp_path, sizeof(ls->tmp_path), "%s/.%d.json.tmp", ls->dir_path, (int)self_pid);
    if (fn <= 0 || (size_t)fn >= sizeof(ls->final_path) || tn <= 0 || (size_t)tn >= sizeof(ls->tmp_path)) {
        return;
    }

    char cmd_raw[320];
    cerno_build_command_preview(cmd_argc, cmd_argv, cmd_raw, sizeof(cmd_raw));
    json_escape_into(ls->cmd_esc, sizeof(ls->cmd_esc), cmd_raw, strlen(cmd_raw));

    char cwd_raw[320];
    if (getcwd(cwd_raw, sizeof(cwd_raw)) != NULL) {
        json_escape_into(ls->cwd_esc, sizeof(ls->cwd_esc), cwd_raw, strlen(cwd_raw));
    }
    if (log_path && *log_path) {
        json_escape_into(ls->log_esc, sizeof(ls->log_esc), log_path, strlen(log_path));
        ls->has_log_path = 1;
    }
    ls->is_tail_mode = is_tail_mode ? 1 : 0;
    ls->mode = (mode && *mode) ? mode : "watch";
    ls->proc_start_ticks = read_self_start_ticks();
    ls->started_at_ms = now_epoch_ms();
    ls->enabled = 1;
}

static int cerno_stall_sample_cpu_activity(
    CernoExecCtx *ctx,
    double now_ts,
    const pid_t *tree_pids,
    int n_tree,
    char *wbuf,
    size_t wcap
);

static int cerno_stall_sample_file_io(
    CernoExecCtx *ctx,
    double now_ts,
    double silence_ms,
    const pid_t *tree_pids,
    int n_tree
);

static void cerno_live_status_write(CernoLiveStatus *ls, CernoExecCtx *ctx, int force) {
    if (!ls || !ls->enabled || !ctx) return;

    double now = now_ns();
    size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
    double since_write_ms = (ls->last_write_ns > 0.0) ? ((now - ls->last_write_ns) / 1e6) : 1e9;
    int bytes_changed = (seen_bytes != ls->last_written_bytes);
    if (!force && !ctx->live_dirty) {
        double min_interval_ms = bytes_changed ? 1000.0 : 2000.0;
        if (since_write_ms < min_interval_ms) return;
    }

    if (!ls->is_tail_mode && ctx->pid > 0 && (force || (ctx->stall_timeout_ms > 0.0 && ((now - ctx->last_stall_poll_ns) / 1e6) >= 2500.0))) {
        char wbuf[64];
        wbuf[0] = '\0';
        pid_t tree_pids[512];
        int n_tree = 0;
        collect_pid_tree_pids(ctx->pid, 0, tree_pids, &n_tree, 512);
        double cur_sil_ms = (now - ctx->last_chunk_ns) / 1e6;
        if (cur_sil_ms < 0.0) cur_sil_ms = 0.0;
        int file_io_adv = (!force) ? cerno_stall_sample_file_io(ctx, now, cur_sil_ms, tree_pids, n_tree) : 0;
        if (file_io_adv) {
            ctx->last_active_ns = now;
            ctx->last_local_deadlock_reset_ns = now;
        }
        if (cerno_stall_sample_cpu_activity(ctx, now, tree_pids, n_tree, wbuf, sizeof(wbuf))) {
            ctx->last_active_ns = now;
            ctx->stall_warning_emitted = 0;
            if (ctx->live_alert && strncmp(ctx->live_alert, "stall:", 6) == 0) ctx->live_alert = NULL;
            ctx->stall_wchan[0] = '\0';
            ctx->live_cpu_active = 1;
        } else {
            ctx->live_cpu_active = 0;
        }
        if (wbuf[0]) {
            strncpy(ctx->stall_wchan, wbuf, sizeof(ctx->stall_wchan) - 1);
            ctx->stall_wchan[sizeof(ctx->stall_wchan) - 1] = '\0';
        }
        if (ctx->live_cpu_active) {
            ctx->live_has_listen = 0;
            ctx->live_has_remote = 0;
            ctx->live_has_timed_wait = 0;
            ctx->live_has_ext_lock = 0;
            ctx->last_idle_heavy_probe_ns = 0.0;
        } else if (!force) {
            double heavy_ms = cerno_idle_heavy_probe_interval_ms(ctx->stall_timeout_ms);
            if (ctx->last_idle_heavy_probe_ns == 0.0 ||
                ((now - ctx->last_idle_heavy_probe_ns) / 1e6) >= heavy_ms) {
                int has_listen = 0, has_remote = 0;
                int protect_long_waits = (ctx->monitor_mode || ctx->agent_shell_mode);
                query_pid_list_sockets(tree_pids, n_tree, 1, &has_listen, &has_remote);
                ctx->live_has_listen = has_listen ? 1 : 0;
                ctx->live_has_remote = (!has_listen && has_remote) ? 1 : 0;
                int has_timed_wait = (!has_listen && protect_long_waits && !has_remote)
                    ? has_pid_list_timed_wait(tree_pids, n_tree)
                    : 0;
                ctx->live_has_timed_wait = has_timed_wait ? 1 : 0;
                ctx->live_has_ext_lock = (!has_listen &&
                                          !(protect_long_waits && (has_remote || has_timed_wait)) &&
                                          has_pid_list_external_file_lock_wait(tree_pids, n_tree) == 1) ? 1 : 0;
                ctx->last_idle_heavy_probe_ns = now;
            }
        }
    }

    float state_probs[5] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float p_fail = 0.0f;
    float fail_margin = -10.0f;
    DecodedCernos d;
    memset(&d, 0, sizeof(d));
    d.best_state = 0;
    d.confidence = 1.0f;
    d.margin = 10.0f;
    if (seen_bytes > 0) {
        float logits[TOTAL_LOGITS];
        cerno_eval_cernos(ctx->model, &ctx->st, logits);
        d = decode_all_cernos(logits);
        reconcile_domain_anchors(ctx->tail_buf, 0, 0, &d);

        float smax = logits[0];
        for (int k = 1; k < 5; ++k) if (logits[k] > smax) smax = logits[k];
        float ssum = 0.0f;
        for (int k = 0; k < 5; ++k) {
            state_probs[k] = expf(logits[k] - smax);
            ssum += state_probs[k];
        }
        if (ssum > 0.0f) {
            for (int k = 0; k < 5; ++k) state_probs[k] /= ssum;
        }

        float l0 = logits[7], l1 = logits[8], l2 = logits[9];
        float lmax = l0 > l1 ? l0 : l1;
        if (l2 > lmax) lmax = l2;
        float e0 = expf(l0 - lmax), e1 = expf(l1 - lmax), e2 = expf(l2 - lmax);
        p_fail = e2 / (e0 + e1 + e2);
        fail_margin = l2 - (l0 > l1 ? l0 : l1);
    }

    char wchan_esc[128], tail_esc[600], writer_esc[96], path_esc[160];
    const char *wstr = ctx->stall_wchan[0] ? ctx->stall_wchan : (ctx->live_cpu_active ? "running" : "");
    json_escape_into(wchan_esc, sizeof(wchan_esc), wstr, strlen(wstr));
    int has_writer = (ctx->live_file_io_active && ctx->live_file_writer[0] != '\0');
    int has_fpath = (ctx->live_file_io_active && ctx->live_file_path[0] != '\0');
    if (has_writer) json_escape_into(writer_esc, sizeof(writer_esc), ctx->live_file_writer, sizeof(ctx->live_file_writer) - 1);
    else writer_esc[0] = '\0';
    if (has_fpath) json_escape_into(path_esc, sizeof(path_esc), ctx->live_file_path, sizeof(ctx->live_file_path) - 1);
    else path_esc[0] = '\0';
    const char *t_start = (ctx->tail_len > 240) ? (ctx->tail_buf + ctx->tail_len - 240) : ctx->tail_buf;
    json_escape_into(tail_esc, sizeof(tail_esc), t_start, 240);

    double elapsed_sec = (now - ctx->t_start_ns) / 1e9;
    if (elapsed_sec < 0.0) elapsed_sec = 0.0;
    double silence_sec = (now - ctx->last_chunk_ns) / 1e9;
    if (silence_sec < 0.0) silence_sec = 0.0;

    char json_buf[4096];
    int jlen = snprintf(
        json_buf, sizeof(json_buf),
        "{\"schema_version\":1,\"pid\":%d,\"child_pid\":%d,\"proc_start_ticks\":%llu,"
        "\"started_at_ms\":%lld,\"updated_at_ms\":%lld,\"elapsed_sec\":%.3f,"
        "\"mode\":\"%s\",\"engine\":\"cernibundus_c11_avx2_%s\","
        "\"cwd\":\"%s\",\"command\":\"%s\",\"log_path\":%s%s%s,"
        "\"state\":\"%s\",\"confidence\":%.4f,\"margin\":%.3f,"
        "\"state_probs\":{\"RUNNING\":%.4f,\"SUCCEEDED\":%.4f,\"FAILED\":%.4f,\"NEEDS_INPUT\":%.4f,\"STUCK_LOOP\":%.4f},"
        "\"outcome\":\"%s\",\"p_fail\":%.4f,\"fail_margin\":%.3f,"
        "\"cutoffs\":{\"susp_thresh\":%.4f,\"susp_margin\":%.3f,\"conf_thresh\":%.4f,\"conf_margin\":%.3f},"
        "\"prompt\":%s,\"hang_loop\":%s,\"server_ready\":%s,\"auth_required\":%s,"
        "\"resource_kill\":\"%s\",\"git_conflict\":\"%s\","
        "\"wchan\":\"%s\",\"cpu_active\":%s,\"file_io_active\":%s,\"file_io_writer\":%s%s%s,\"file_io_path\":%s%s%s,"
        "\"has_remote_socket\":%s,\"has_listen_socket\":%s,\"has_ext_file_lock\":%s,"
        "\"silence_sec\":%.2f,\"stall_timeout_sec\":%.1f,"
        "\"bytes_stdout\":%zu,\"bytes_stderr\":%zu,"
        "\"alert\":%s%s%s,\"tail\":\"%s\"}\n",
        (int)getpid(), (int)ctx->pid, (unsigned long long)ls->proc_start_ticks,
        (long long)ls->started_at_ms, (long long)now_epoch_ms(), elapsed_sec,
        ls->mode, ctx->model->version == 2 ? "int8" : "fp32",
        ls->cwd_esc, ls->cmd_esc,
        ls->has_log_path ? "\"" : "", ls->has_log_path ? ls->log_esc : "null", ls->has_log_path ? "\"" : "",
        STATE_NAMES[d.best_state], d.confidence, d.margin,
        state_probs[0], state_probs[1], state_probs[2], state_probs[3], state_probs[4],
        OUTCOME_NAMES[d.outcome_idx], p_fail, fail_margin,
        ctx->susp_thresh, ctx->susp_margin, ctx->conf_thresh, ctx->conf_margin,
        d.prompt_b ? "true" : "false", d.hang_l ? "true" : "false",
        d.srv_ready ? "true" : "false", d.auth_req ? "true" : "false",
        RK_NAMES[d.rk_idx], GC_NAMES[d.gc_idx],
        wchan_esc, ctx->live_cpu_active ? "true" : "false",
        ctx->live_file_io_active ? "true" : "false",
        has_writer ? "\"" : "", has_writer ? writer_esc : "null", has_writer ? "\"" : "",
        has_fpath ? "\"" : "", has_fpath ? path_esc : "null", has_fpath ? "\"" : "",
        ctx->live_has_remote ? "true" : "false", ctx->live_has_listen ? "true" : "false",
        ctx->live_has_ext_lock ? "true" : "false",
        silence_sec, ctx->stall_timeout_ms / 1e3,
        ctx->total_stdout, ctx->total_stderr,
        ctx->live_alert ? "\"" : "", ctx->live_alert ? ctx->live_alert : "null", ctx->live_alert ? "\"" : "",
        tail_esc
    );
    if (jlen <= 0 || (size_t)jlen >= sizeof(json_buf)) return;

    int fd = open(ls->tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    int wrote_ok = write_exact_fd(fd, json_buf, (size_t)jlen);
    int closed_ok = (close(fd) == 0);
    if (!wrote_ok || !closed_ok || rename(ls->tmp_path, ls->final_path) != 0) {
        unlink(ls->tmp_path);
        return;
    }
    ls->last_write_ns = now;
    ls->last_written_bytes = seen_bytes;
    ctx->live_dirty = 0;
}

static void cerno_live_status_cleanup(CernoLiveStatus *ls) {
    if (!ls || !ls->enabled) return;
    unlink(ls->tmp_path);
    unlink(ls->final_path);
    ls->enabled = 0;
}
