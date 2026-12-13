/* Interactive stdin prompt detector (inline prompts and newline-terminated multi-line TUI menus). */

static int cerno_prompt_pd_can_confirm(const DecodedCernos *d) {
    return (d->prompt_b || d->best_state == 3) && d->margin >= 1.2f;
}

/*
 * For ambiguous `select`/`poll`/`epoll_wait` (`kernel_stdin_blocked == 1`) on non-newline fragments,
 * require zero CPU tick change and no `R`/`D` task across >= 100ms (with >= 180ms total silence)
 * so an active pipeline producer running `epoll_wait` while workers compute never false-kills.
 */
static int cerno_prompt_select_tree_idle(
    CernoExecCtx *ctx,
    double t_chk0,
    double silence_ms,
    const pid_t *tree_pids,
    int n_tree
) {
    uint64_t cur_ticks = 0;
    int has_run_or_disk = 0;
    char wbuf[64] = {0};
    inspect_pid_list_activity(tree_pids, n_tree, ctx->prompt_prev_cpu_ticks, &cur_ticks, &has_run_or_disk, wbuf, sizeof(wbuf));
    if (has_run_or_disk) {
        ctx->prompt_prev_cpu_ticks = cur_ticks;
        ctx->prompt_stdin_since_ns = 0.0;
        return 0;
    }
    if (ctx->prompt_stdin_since_ns == 0.0 || cur_ticks != ctx->prompt_prev_cpu_ticks) {
        ctx->prompt_prev_cpu_ticks = cur_ticks;
        ctx->prompt_stdin_since_ns = t_chk0;
        return 0;
    }
    if (silence_ms < 180.0 || ((t_chk0 - ctx->prompt_stdin_since_ns) / 1e6) < 100.0) {
        return 0;
    }
    int has_listen = 0, has_remote = 0;
    query_pid_list_sockets(tree_pids, n_tree, 1, &has_listen, &has_remote);
    if (has_listen || has_remote || has_pid_list_external_file_lock_wait(tree_pids, n_tree) == 1) {
        ctx->prompt_stdin_since_ns = 0.0;
        return 0;
    }
    return 1;
}

static int cerno_exec_check_stdin_prompt(
    CernoExecCtx *ctx,
    double t_chk0,
    double silence_ms,
    int got_bytes,
    int stall_due,
    double stall_poll_ms,
    pid_t *tree_pids,
    int *n_tree,
    int *have_tree
) {
    const char *env_noninter = getenv("CERNO_NONINTERACTIVE");
    int stdin_non_interactive = ctx->use_held_stdin || (!ctx->stdin_is_tty) || ctx->emit_json_summary ||
                                ctx->agent_shell_mode || !ctx->is_shell_wrapper ||
                                (env_noninter && strcmp(env_noninter, "1") == 0);
    if (!stdin_non_interactive || ctx->tail_len == 0) return 0;

    int ends_with_nl = (ctx->tail_buf[ctx->tail_len - 1] == '\n');
    uint16_t probe_tok = (silence_ms >= 1000.0) ? TOK_DT_2S : TOK_DT_100MS;

    if (ends_with_nl) {
        if (got_bytes || silence_ms < 1000.0) return 0;
        if (!ctx->use_held_stdin && ctx->stdin_is_devnull) return 0;
        int can_coalesce = (silence_ms >= 4500.0 && ctx->prompt_stdin_since_ns == 0.0 &&
                            ctx->stall_timeout_ms > 0.0 && stall_poll_ms >= 1500.0);
        double min_nl_poll_ms = (ctx->prompt_stdin_since_ns > 0.0)
            ? 250.0
            : (can_coalesce && stall_due ? (stall_poll_ms * 0.75)
               : ((silence_ms >= 4500.0) ? 2000.0 : 1000.0));
        double since_poll_ms = (t_chk0 - ctx->last_prompt_poll_ns) / 1e6;
        if (since_poll_ms < min_nl_poll_ms) return 0;
        /* Coalesce long-silence NL prompt polls onto the stall tree walk when both run on ~2s cadence. */
        if (can_coalesce && !stall_due && since_poll_ms < (stall_poll_ms * 2.0 + 250.0)) {
            return 0;
        }
        ctx->last_prompt_poll_ns = t_chk0;
    } else {
        /* Skip synchronous /proc + sched_yield spin on active non-newline chunks; wait for brief silence. */
        if (got_bytes) return 0;
        /* For !ends_with_nl, confirmation requires a positive neural prompt verdict (full-state or last-line);
         * short-circuit before /proc when this (chunk, probe_tok) is already cached negative. */
        if (ctx->prompt_probe_valid && ctx->prompt_probe_tok == probe_tok &&
            ctx->prompt_probe_line_checked &&
            !cerno_prompt_pd_can_confirm(&ctx->prompt_probe_pd) &&
            (!ctx->prompt_probe_has_line_pd || !cerno_prompt_pd_can_confirm(&ctx->prompt_probe_line_pd))) {
            return 0;
        }
        double first_poll_ms = (ctx->prompt_silence_ms > 25.0) ? ctx->prompt_silence_ms : 25.0;
        if (ctx->last_prompt_poll_ns <= ctx->last_chunk_ns) {
            if (silence_ms < first_poll_ms) return 0;
        } else {
            double min_poll_ms = (silence_ms >= 5000.0) ? 2000.0
                : ((silence_ms >= 1000.0) ? 1000.0
                   : ((ctx->prompt_stdin_since_ns > 0.0) ? 100.0
                      : ((silence_ms >= 250.0) ? 250.0 : 100.0)));
            if (((t_chk0 - ctx->last_prompt_poll_ns) / 1e6) < min_poll_ms) return 0;
        }
        ctx->last_prompt_poll_ns = t_chk0;
    }

    int avail_in = 0;
    if (ioctl(STDIN_FILENO, FIONREAD, &avail_in) == 0 && avail_in > 0) {
        ctx->prompt_stdin_since_ns = 0.0;
        return 0;
    }

    if (ctx->agent_shell_mode && cerno_ctx_defers_to_explicit_cerno(ctx)) {
        cerno_defer_to_child_cerno(ctx, t_chk0);
        return 0;
    }
    cerno_ensure_tree_pids(ctx->pid, tree_pids, n_tree, have_tree);
    dev_t outer_dev = ctx->use_held_stdin ? ctx->held_stdin_dev
        : (ctx->stdin_is_devnull ? (dev_t)0 : ctx->outer_stdin_dev);
    ino_t outer_ino = ctx->use_held_stdin ? ctx->held_stdin_ino
        : (ctx->stdin_is_devnull ? (ino_t)0 : ctx->outer_stdin_ino);
    int kernel_stdin_blocked = is_pid_list_blocked_on_outer_stdin(tree_pids, *n_tree, outer_dev, outer_ino);

    if (kernel_stdin_blocked < (ends_with_nl ? 2 : 1)) {
        ctx->prompt_stdin_since_ns = 0.0;
    }

    int eligible = (!ends_with_nl)
        ? (kernel_stdin_blocked >= 2 || (!got_bytes && silence_ms >= ctx->prompt_silence_ms && kernel_stdin_blocked >= 1))
        : (kernel_stdin_blocked == 2);
    if (!eligible) return 0;

    if (ends_with_nl) {
        int has_listen = 0, has_remote = 0;
        query_pid_list_sockets(tree_pids, *n_tree, 1, &has_listen, &has_remote);
        if (has_listen || has_remote || has_pid_list_external_file_lock_wait(tree_pids, *n_tree) == 1) {
            ctx->prompt_stdin_since_ns = 0.0;
            return 0;
        }
    }

    if (!ctx->prompt_probe_valid || ctx->prompt_probe_tok != probe_tok) {
        float probe_logits[TOTAL_LOGITS];
        cerno_probe_token(ctx->model, &ctx->st, probe_tok, probe_logits);
        ctx->prompt_probe_pd = decode_all_cernos(probe_logits);
        reconcile_domain_anchors(ctx->tail_buf, 0, 0, &ctx->prompt_probe_pd);
        ctx->prompt_probe_tok = probe_tok;
        ctx->prompt_probe_valid = 1;
        ctx->prompt_probe_line_checked = 0;
        ctx->prompt_probe_has_line_pd = 0;
    }
    DecodedCernos pd = ctx->prompt_probe_pd;

    int prompt_confirmed = 0;
    int select_idle_checked = 0;
    if (kernel_stdin_blocked == 2 && (pd.prompt_b || pd.best_state == 3) && pd.margin >= 1.2f) {
        prompt_confirmed = 1;
    } else if (kernel_stdin_blocked == 1 &&
               pd.prompt_b && pd.best_state == 3 && pd.margin >= 1.5f &&
               cerno_pid_list_has_listen(tree_pids, *n_tree) != 1) {
        select_idle_checked = 1;
        if (cerno_prompt_select_tree_idle(ctx, t_chk0, silence_ms, tree_pids, *n_tree)) {
            prompt_confirmed = 1;
        }
    }

    if (!prompt_confirmed && !ends_with_nl) {
        if (!ctx->prompt_probe_line_checked) {
            ctx->prompt_probe_line_checked = 1;
            ctx->prompt_probe_has_line_pd = 0;
            const char *last_nl = strrchr(ctx->tail_buf, '\n');
            const char *frag = (last_nl != NULL) ? (last_nl + 1) : ctx->tail_buf;
            if (frag[0] != '\0') {
                size_t flen = strlen(frag);
                if (flen >= 2 && flen <= 160) {
                    CernibundusState *line_st = (CernibundusState *)malloc(sizeof(CernibundusState));
                    if (line_st) {
                        cerno_reset_state(line_st);
                        CernibundusStreamParser line_parser;
                        cerno_parser_init(&line_parser);
                        uint16_t line_toks[512];
                        int nl_toks = cerno_parser_feed(&line_parser, (const uint8_t *)frag,
                                                        (int)flen, ctx->last_is_err, 0.0f, 0, line_toks, 512);
                        if (nl_toks > 0) {
                            float line_logits[TOTAL_LOGITS];
                            cerno_step_trunk_chunk(ctx->model, line_st, line_toks, nl_toks);
                            cerno_probe_token(ctx->model, line_st, probe_tok, line_logits);
                            ctx->prompt_probe_line_pd = decode_all_cernos(line_logits);
                            reconcile_domain_anchors(frag, 0, 0, &ctx->prompt_probe_line_pd);
                            ctx->prompt_probe_has_line_pd = 1;
                        }
                        free(line_st);
                    }
                }
            }
        }
        if (ctx->prompt_probe_has_line_pd) {
            DecodedCernos lpd = ctx->prompt_probe_line_pd;
            if (kernel_stdin_blocked == 2 && (lpd.prompt_b || lpd.best_state == 3) && lpd.margin >= 1.2f) {
                pd = lpd;
                prompt_confirmed = 1;
            } else if (kernel_stdin_blocked == 1 && !select_idle_checked &&
                       lpd.prompt_b && lpd.best_state == 3 && lpd.margin >= 1.5f &&
                       cerno_pid_list_has_listen(tree_pids, *n_tree) != 1) {
                select_idle_checked = 1;
                if (cerno_prompt_select_tree_idle(ctx, t_chk0, silence_ms, tree_pids, *n_tree)) {
                    pd = lpd;
                    prompt_confirmed = 1;
                }
            }
        }
    }
    if (!ends_with_nl && !select_idle_checked) {
        ctx->prompt_stdin_since_ns = 0.0;
    }

    /*
     * Kernel-proven fallback for unseen multi-line TUI menus ending in '\n':
     * If a child is literally blocked in read(fd=0) on our held outer stdin pipe
     * with 0 CPU progress and no server/remote-socket/file-lock for >= 3 seconds,
     * terminate it rather than hanging forever.
     */
    if (!prompt_confirmed && ends_with_nl && ctx->use_held_stdin && kernel_stdin_blocked == 2) {
        uint64_t cur_ticks = 0;
        int has_run_or_disk = 0;
        char wbuf[64] = {0};
        inspect_pid_list_activity(tree_pids, *n_tree, ctx->prompt_prev_cpu_ticks, &cur_ticks, &has_run_or_disk, wbuf, sizeof(wbuf));
        if (has_run_or_disk || cur_ticks > ctx->prompt_prev_cpu_ticks || ctx->prompt_stdin_since_ns == 0.0) {
            ctx->prompt_prev_cpu_ticks = cur_ticks;
            ctx->prompt_stdin_since_ns = t_chk0;
        } else if (((t_chk0 - ctx->prompt_stdin_since_ns) / 1e6) >= 3000.0) {
            prompt_confirmed = 1;
        }
    }

    if (!prompt_confirmed) return 0;

    ctx->cerno_infer_ns += (now_ns() - t_chk0);
    ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
    ctx->interrupted_early = 1;
    ctx->interrupt_reason = pd.auth_req ? "cerno.auth_required+prompt" : "cerno.prompt";
    cerno_capture_record_alert(&ctx->cap, pd.auth_req ? "auth_prompt" : "prompt", "confirmed",
                               ctx->total_stdout + ctx->total_stderr, (now_ns() - ctx->t_start_ns) / 1e6, 1.0f, pd.margin);
    reap_pgid(ctx->pid);
    return 1;
}
