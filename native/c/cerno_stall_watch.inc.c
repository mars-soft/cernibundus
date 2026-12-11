/* Silent stall & deadlock watchdog for `cerno watch`, `cerno tail`, and `agent_shell_mode`. */

static int cerno_pid_is_live_non_zombie(pid_t pid);

static uint64_t cerno_stall_min_active_ticks(double poll_dt_ms) {
    static long clk_tck = 0;
    if (clk_tck <= 0) {
        clk_tck = sysconf(_SC_CLK_TCK);
        if (clk_tck <= 0) clk_tck = 100;
    }
    if (poll_dt_ms <= 0.0) return 1u;
    double win_ticks = (poll_dt_ms * (double)clk_tck) / 1000.0;
    uint64_t min_t = (uint64_t)(win_ticks * 0.02);
    return (min_t < 1u) ? 1u : min_t;
}

static int cerno_stall_sample_cpu_activity(
    CernoExecCtx *ctx,
    double now_ts,
    const pid_t *tree_pids,
    int n_tree,
    char *wbuf,
    size_t wcap
) {
    double prev_poll_ns = ctx->last_stall_poll_ns;
    ctx->last_stall_poll_ns = now_ts;
    double poll_dt_ms = (now_ts > prev_poll_ns) ? ((now_ts - prev_poll_ns) / 1e6) : 0.0;
    uint64_t min_active_ticks = cerno_stall_min_active_ticks(poll_dt_ms);
    uint64_t fast_thresh = (ctx->prev_cpu_ticks <= UINT64_MAX - (min_active_ticks - 1u))
        ? (ctx->prev_cpu_ticks + (min_active_ticks - 1u))
        : UINT64_MAX;
    uint64_t cur_ticks = 0;
    int has_run_or_disk = 0;
    if (wbuf && wcap > 0) wbuf[0] = '\0';
    inspect_pid_list_activity(tree_pids, n_tree, fast_thresh, &cur_ticks, &has_run_or_disk, wbuf, wcap);
    uint64_t delta_ticks = (cur_ticks > ctx->prev_cpu_ticks) ? (cur_ticks - ctx->prev_cpu_ticks) : 0u;
    ctx->prev_cpu_ticks = cur_ticks;
    /* Preserve strict zero-CPU invariant for destructive local deadlock kills. */
    if (delta_ticks > 0u || has_run_or_disk) {
        ctx->last_local_deadlock_reset_ns = now_ts;
    }
    return (delta_ticks >= min_active_ticks || has_run_or_disk) ? 1 : 0;
}

static int cerno_stall_sample_file_io(
    CernoExecCtx *ctx,
    double now_ts,
    double silence_ms,
    const pid_t *tree_pids,
    int n_tree
) {
    double probe_ms = cerno_idle_heavy_probe_interval_ms(ctx->stall_timeout_ms);
    if (silence_ms < probe_ms) return 0;
    if (ctx->last_file_io_probe_ns > 0.0 && ((now_ts - ctx->last_file_io_probe_ns) / 1e6) < probe_ms) {
        return 0;
    }
    ctx->last_file_io_probe_ns = now_ts;

    CernoFileIoSample s;
    cerno_probe_tree_file_writes(tree_pids, n_tree, &s);

    int advanced = 0;
    if (!ctx->prev_file_io_valid) {
        if (s.has_reg_file && s.max_mtime_ns > ctx->last_chunk_epoch_ns) {
            advanced = 1;
        }
        ctx->prev_file_mtime_ns = s.max_mtime_ns;
        ctx->prev_file_bytes = s.total_bytes;
        ctx->prev_io_write_bytes = s.io_write_bytes;
        ctx->prev_file_io_valid = 1;
    } else {
        if (s.has_reg_file && s.max_mtime_ns > ctx->prev_file_mtime_ns) {
            advanced = 1;
            ctx->prev_file_mtime_ns = s.max_mtime_ns;
            ctx->prev_file_bytes = s.total_bytes;
        } else if (s.has_reg_file && s.max_mtime_ns == ctx->prev_file_mtime_ns &&
                   s.total_bytes > ctx->prev_file_bytes) {
            advanced = 1;
            ctx->prev_file_bytes = s.total_bytes;
        }
        if (s.io_write_bytes > ctx->prev_io_write_bytes) {
            advanced = 1;
        }
        ctx->prev_io_write_bytes = s.io_write_bytes;
    }

    int prev_active = ctx->live_file_io_active;
    if (advanced) {
        ctx->last_file_io_ns = now_ts;
        ctx->live_file_io_active = 1;
        int meta_changed = 0;
        if (s.writer_comm[0] && strcmp(ctx->live_file_writer, s.writer_comm) != 0) {
            snprintf(ctx->live_file_writer, sizeof(ctx->live_file_writer), "%s", s.writer_comm);
            meta_changed = 1;
        }
        if (s.writer_path[0] && strcmp(ctx->live_file_path, s.writer_path) != 0) {
            snprintf(ctx->live_file_path, sizeof(ctx->live_file_path), "%s", s.writer_path);
            meta_changed = 1;
        }
        if (!prev_active || meta_changed) ctx->live_dirty = 1;
    } else if (prev_active) {
        double active_win_ms = (ctx->stall_timeout_ms > 0.0 && ctx->stall_timeout_ms < 30000.0)
            ? ctx->stall_timeout_ms
            : 30000.0;
        if (((now_ts - ctx->last_file_io_ns) / 1e6) >= active_win_ms) {
            ctx->live_file_io_active = 0;
            ctx->live_file_writer[0] = '\0';
            ctx->live_file_path[0] = '\0';
            ctx->live_dirty = 1;
        }
    }
    return advanced;
}

static void cerno_stall_emit_monitor(
    CernoExecCtx *ctx,
    double t_chk0,
    const char *lvl,
    double idle_ms,
    int has_remote,
    int has_timed_wait,
    int cpu_active
) {
    char t_esc[600], w_esc[96];
    const char *t_start = (ctx->tail_len > 240) ? (ctx->tail_buf + ctx->tail_len - 240) : ctx->tail_buf;
    json_escape_into(t_esc, sizeof(t_esc), t_start, 240);
    const char *w_src = ctx->stall_wchan[0]
        ? ctx->stall_wchan
        : ((ctx->is_tail_mode && ctx->tail_watch_pid <= 0) ? "" : (cpu_active ? "running" : "sleep"));
    json_escape_into(w_esc, sizeof(w_esc), w_src, strlen(w_src));
    size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
    double cur_sec = (now_ns() - ctx->t_start_ns) / 1e9;
    cerno_capture_record_alert(&ctx->cap, "stall", lvl, seen_bytes, cur_sec * 1e3, 1.0f, 0.0f);
    printf("{\"event\":\"stall\",\"level\":\"%s\",\"signal\":\"cerno.stall\",\"idle_sec\":%.1f,\"wchan\":\"%s\",\"has_remote_socket\":%s,\"has_timed_wait\":%s,\"cpu_active\":%s,\"file_io_active\":%s,\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
           lvl, idle_ms / 1e3, w_esc, has_remote ? "true" : "false",
           has_timed_wait ? "true" : "false", cpu_active ? "true" : "false",
           ctx->live_file_io_active ? "true" : "false",
           seen_bytes, cur_sec, t_esc);
    fflush(stdout);
    ctx->stall_warning_emitted = 1;
    ctx->last_stall_alert_ns = t_chk0;
    ctx->live_alert = (strcmp(lvl, "confirmed") == 0) ? "stall:confirmed" : "stall:warning";
    ctx->live_dirty = 1;
}

static int cerno_exec_check_tail_stall(CernoExecCtx *ctx, double t_chk0, double silence_ms) {
    if (silence_ms < ctx->stall_timeout_ms) return 0;
    size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
    double cur_sec = (now_ns() - ctx->t_start_ns) / 1e9;
    int should_detach = (ctx->monitor_mode && ctx->wake_on_alert) ? 1 : 0;
    if (ctx->monitor_mode && !should_detach && ctx->stall_warning_emitted &&
        ((t_chk0 - ctx->last_stall_alert_ns) / 1e6) < ctx->stall_timeout_ms) {
        return 0;
    }
    int has_remote = 0, has_timed_wait = 0, cpu_active = 0;
    ctx->stall_wchan[0] = '\0';
    if (ctx->tail_watch_pid > 0 && cerno_pid_is_live_non_zombie(ctx->tail_watch_pid)) {
        pid_t w_pids[512];
        int n_w = 0;
        collect_pid_tree_pids(ctx->tail_watch_pid, 0, w_pids, &n_w, 512);
        if (n_w > 0) {
            uint64_t wt = 0;
            int wrd = 0;
            inspect_pid_list_activity(w_pids, n_w, UINT64_MAX, &wt, &wrd, ctx->stall_wchan, sizeof(ctx->stall_wchan));
            cpu_active = wrd;
            int w_listen = 0;
            query_pid_list_sockets(w_pids, n_w, 1, &w_listen, &has_remote);
            if (w_listen) has_remote = 0;
            has_timed_wait = has_pid_list_timed_wait(w_pids, n_w);
        }
    }
    if (!ctx->monitor_mode) {
        cerno_capture_record_alert(&ctx->cap, "stall", "warning", seen_bytes, cur_sec * 1e3, 1.0f, 0.0f);
        ctx->cerno_infer_ns += (now_ns() - t_chk0);
        ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
        ctx->interrupted_early = 1;
        ctx->interrupt_reason = "cerno.stall";
        reap_pgid(ctx->pid);
        return 1;
    }
    cerno_stall_emit_monitor(ctx, t_chk0, "warning", silence_ms, has_remote, has_timed_wait, cpu_active);
    if (should_detach) {
        ctx->cerno_infer_ns += (now_ns() - t_chk0);
        ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
        ctx->interrupted_early = 1;
        ctx->interrupt_reason = "cerno.stall_warning";
        ctx->susp_eval_bytes = seen_bytes;
        reap_pgid(ctx->pid);
        return 1;
    }
    return 0;
}

static int cerno_exec_check_stall(
    CernoExecCtx *ctx,
    double t_chk0,
    double silence_ms,
    pid_t *tree_pids,
    int *n_tree,
    int *have_tree
) {
    if (ctx->is_tail_mode) {
        ctx->last_stall_poll_ns = t_chk0;
        return cerno_exec_check_tail_stall(ctx, t_chk0, silence_ms);
    }
    if (ctx->agent_shell_mode && cerno_ctx_defers_to_explicit_cerno(ctx)) {
        ctx->last_stall_poll_ns = t_chk0;
        cerno_defer_to_child_cerno(ctx, t_chk0);
        return 0;
    }
    cerno_ensure_tree_pids(ctx->pid, tree_pids, n_tree, have_tree);
    int file_io_advanced = cerno_stall_sample_file_io(ctx, t_chk0, silence_ms, tree_pids, *n_tree);
    int cpu_active = cerno_stall_sample_cpu_activity(ctx, t_chk0, tree_pids, *n_tree,
                                                     ctx->stall_wchan, sizeof(ctx->stall_wchan));

    if (cpu_active || file_io_advanced) {
        ctx->last_active_ns = t_chk0;
        if (file_io_advanced) ctx->last_local_deadlock_reset_ns = t_chk0;
        ctx->live_cpu_active = cpu_active ? 1 : 0;
        ctx->live_has_timed_wait = 0;
        ctx->live_has_ext_lock = 0;
        /* Non-destructive wake on prolonged 0-output CPU spinloop (3x stall_timeout_ms),
         * unless child processes are actively writing regular files on disk (e.g. > pkg.log). */
        double file_io_silence_ms = (t_chk0 - ctx->last_file_io_ns) / 1e6;
        if (cpu_active && ctx->monitor_mode && ctx->wake_on_alert && !ctx->fail_fast &&
            silence_ms >= 3.0 * ctx->stall_timeout_ms &&
            file_io_silence_ms >= 3.0 * ctx->stall_timeout_ms) {
            double heavy_ms = cerno_idle_heavy_probe_interval_ms(ctx->stall_timeout_ms);
            if (ctx->last_idle_heavy_probe_ns == 0.0 ||
                ((t_chk0 - ctx->last_idle_heavy_probe_ns) / 1e6) >= heavy_ms) {
                int has_listen = 0, has_remote = 0;
                query_pid_list_sockets(tree_pids, *n_tree, 1, &has_listen, &has_remote);
                ctx->live_has_listen = has_listen ? 1 : 0;
                ctx->live_has_remote = (!has_listen && has_remote) ? 1 : 0;
                ctx->last_idle_heavy_probe_ns = t_chk0;
            }
            if (!ctx->live_has_listen) {
                size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
                cerno_stall_emit_monitor(ctx, t_chk0, "warning", silence_ms, ctx->live_has_remote, 0, 1);
                ctx->cerno_infer_ns += (now_ns() - t_chk0);
                ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
                ctx->interrupted_early = 1;
                ctx->interrupt_reason = "cerno.stall_warning";
                ctx->left_process_alive = 1;
                ctx->susp_eval_bytes = seen_bytes;
                return 1;
            }
        } else {
            ctx->live_has_listen = 0;
            ctx->live_has_remote = 0;
            ctx->last_idle_heavy_probe_ns = 0.0;
        }
        ctx->stall_warning_emitted = 0;
        if (ctx->live_alert && strncmp(ctx->live_alert, "stall:", 6) == 0) {
            ctx->live_alert = NULL;
            ctx->live_dirty = 1;
        }
        return 0;
    }

    double idle_ms = (t_chk0 - ctx->last_active_ns) / 1e6;
    double local_deadlock_ms = (t_chk0 - ctx->last_local_deadlock_reset_ns) / 1e6;
    double heavy_ms = cerno_idle_heavy_probe_interval_ms(ctx->stall_timeout_ms);
    int protect_long_waits = (ctx->monitor_mode || ctx->agent_shell_mode);
    int warn_due = (ctx->monitor_mode && idle_ms >= ctx->stall_timeout_ms &&
                    !(ctx->last_idle_heavy_probe_ns > 0.0 && ctx->live_has_listen) &&
                    (!ctx->stall_warning_emitted ||
                     ((t_chk0 - ctx->last_stall_alert_ns) / 1e6) >= ctx->stall_timeout_ms));
    int kill_due = ((!ctx->monitor_mode || ctx->wake_on_alert) &&
                    idle_ms >= ctx->stall_timeout_ms &&
                    local_deadlock_ms >= ctx->stall_timeout_ms);
    int run_heavy = (ctx->last_idle_heavy_probe_ns == 0.0 ||
                     ((t_chk0 - ctx->last_idle_heavy_probe_ns) / 1e6) >= heavy_ms ||
                     warn_due || kill_due);
    int has_listen = ctx->live_has_listen, has_remote = ctx->live_has_remote;
    int has_timed_wait = ctx->live_has_timed_wait, has_ext_lock = ctx->live_has_ext_lock;
    int prev_skip = (ctx->last_idle_heavy_probe_ns > 0.0) &&
        (has_listen || has_ext_lock || (protect_long_waits && (has_remote || has_timed_wait)));
    if (run_heavy) {
        has_listen = 0;
        has_remote = 0;
        query_pid_list_sockets(tree_pids, *n_tree, protect_long_waits, &has_listen, &has_remote);
        if (has_listen) has_remote = 0;
        has_timed_wait = (protect_long_waits && !has_listen && !has_remote)
            ? has_pid_list_timed_wait(tree_pids, *n_tree) : 0;
        has_ext_lock = (!has_listen && !(protect_long_waits && (has_remote || has_timed_wait)))
            ? (has_pid_list_external_file_lock_wait(tree_pids, *n_tree) == 1) : 0;
        ctx->live_has_listen = has_listen;
        ctx->live_has_remote = has_remote;
        ctx->live_has_timed_wait = has_timed_wait;
        ctx->live_has_ext_lock = has_ext_lock;
        ctx->last_idle_heavy_probe_ns = t_chk0;
    }
    ctx->live_cpu_active = 0;
    int skip_interrupt = has_listen || has_ext_lock || (protect_long_waits && (has_remote || has_timed_wait));
    if (run_heavy && (skip_interrupt || prev_skip)) {
        ctx->last_local_deadlock_reset_ns = t_chk0;
        local_deadlock_ms = 0.0;
    }
    if (!has_listen && idle_ms >= ctx->stall_timeout_ms) {
        int should_kill = (!ctx->monitor_mode || ctx->wake_on_alert) &&
                          !skip_interrupt && local_deadlock_ms >= ctx->stall_timeout_ms;
        /* For local non-protected waits (!skip_interrupt), wait until either strict 0-CPU
         * local_deadlock_ms hits timeout (kill) or 2x timeout under persistent <2% background ticks (detach). */
        int should_detach_warn = (ctx->monitor_mode && ctx->wake_on_alert &&
                                  !ctx->fail_fast && !should_kill &&
                                  (skip_interrupt || idle_ms >= 2.0 * ctx->stall_timeout_ms));
        if (ctx->monitor_mode && (should_kill || should_detach_warn || !ctx->stall_warning_emitted ||
                                  ((t_chk0 - ctx->last_stall_alert_ns) / 1e6) >= ctx->stall_timeout_ms)) {
            cerno_stall_emit_monitor(ctx, t_chk0, should_kill ? "confirmed" : "warning",
                                     idle_ms, has_remote, has_timed_wait, 0);
        }
        if (should_kill) {
            if (!ctx->monitor_mode) {
                cerno_capture_record_alert(&ctx->cap, "stall", "confirmed", ctx->total_stdout + ctx->total_stderr,
                                           (now_ns() - ctx->t_start_ns) / 1e6, 1.0f, 0.0f);
            }
            ctx->cerno_infer_ns += (now_ns() - t_chk0);
            ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
            ctx->interrupted_early = 1;
            ctx->interrupt_reason = "cerno.stall";
            reap_pgid(ctx->pid);
            return 1;
        }
        if (should_detach_warn) {
            size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
            ctx->cerno_infer_ns += (now_ns() - t_chk0);
            ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
            ctx->interrupted_early = 1;
            ctx->interrupt_reason = "cerno.stall_warning";
            ctx->left_process_alive = 1;
            ctx->susp_eval_bytes = seen_bytes;
            return 1;
        }
    }
    return 0;
}
