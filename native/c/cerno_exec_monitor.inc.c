/* Live chunk feeding, mid-stream failure alerts, and edge interrupt detectors for `cerno_exec`. */

static int cerno_is_truthy_env(const char *v) {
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
    return (strcmp(low, "1") == 0 || strcmp(low, "true") == 0 ||
            strcmp(low, "on") == 0 || strcmp(low, "yes") == 0);
}

static int cerno_env_is_active(const char *v) {
    if (!v) return 0;
    while (*v && isspace((unsigned char)*v)) v++;
    return (*v != '\0' && !cerno_is_falsy_env(v)) ? 1 : 0;
}

static int cerno_is_claude_streaming_env(void) {
    if (cerno_env_is_active(getenv("CODEX_THREAD_ID")) ||
        cerno_env_is_active(getenv("CODEX_SANDBOX")) ||
        cerno_env_is_active(getenv("CODEX_CI")) ||
        cerno_env_is_active(getenv("ANTIGRAVITY_CONVERSATION_ID"))) {
        return 0;
    }
    return (cerno_env_is_active(getenv("CLAUDECODE")) ||
            cerno_env_is_active(getenv("CLAUDE_CODE_ENTRYPOINT")) ||
            cerno_env_is_active(getenv("CLAUDE_SESSION_ID")) ||
            cerno_env_is_active(getenv("CLAUDE_CODE_SESSION_ID"))) ? 1 : 0;
}

static int cerno_resolve_wake_on_alert(int monitor_mode, int agent_shell_mode) {
    if (agent_shell_mode || !monitor_mode) return 0;
    const char *woa_env = getenv("CERNO_WAKE_ON_ALERT");
    if (woa_env && woa_env[0]) {
        if (cerno_is_falsy_env(woa_env)) return 0;
        if (cerno_is_truthy_env(woa_env)) return 1;
    }
    return cerno_is_claude_streaming_env() ? 0 : 1;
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
);

static int cerno_exec_check_stall(
    CernoExecCtx *ctx,
    double t_chk0,
    double silence_ms,
    pid_t *tree_pids,
    int *n_tree,
    int *have_tree
);

static int cerno_exec_poll_timeout_ms(const CernoExecCtx *ctx, double now) {
    if (ctx->agent_shell_mode && ctx->child_cerno_active) return 200;
    double silence_ms = (now - ctx->last_chunk_ns) / 1e6;
    if (ctx->max_wait_ms > 0.0 && ctx->max_wait_ms < 2000.0) return 10;
    if (ctx->stall_timeout_ms > 0.0 && cerno_stall_poll_interval_ms(ctx->stall_timeout_ms) < 200.0) {
        return 10;
    }
    if (ctx->is_tail_mode) return (silence_ms < 1000.0) ? 50 : 200;
    int ends_with_nl = (ctx->tail_len == 0 || ctx->tail_buf[ctx->tail_len - 1] == '\n');
    if (!ends_with_nl && silence_ms < 250.0) return 10;
    return 50;
}

static int cerno_exec_eval_mid_fail(CernoExecCtx *ctx, size_t seen_bytes) {
    float oc_logits[TOTAL_LOGITS];
    cerno_eval_cernos(ctx->model, &ctx->st, oc_logits);
    float l0 = oc_logits[7], l1 = oc_logits[8], l2 = oc_logits[9];
    float p_fail = cerno_outcome_fail_prob_f32(l0, l1, l2);
    float other_max = l0 > l1 ? l0 : l1;
    float margin_fail = l2 - other_max;
    DecodedCernos oc_d = decode_all_cernos(oc_logits);
    reconcile_domain_anchors(ctx->tail_buf, 0, 0, &oc_d);
    int is_srv_ready = (oc_logits[6] > oc_logits[5]);
    int allow_fail = (!is_srv_ready && oc_d.outcome_idx == 2);
    int is_conf = (allow_fail && p_fail >= ctx->conf_thresh && margin_fail >= ctx->conf_margin);
    int is_susp = (allow_fail && p_fail >= ctx->susp_thresh && margin_fail >= ctx->susp_margin);
    if ((is_conf && !ctx->confirmed_fail_emitted) || (is_susp && !ctx->susp_fail_emitted)) {
        if (is_conf) {
            ctx->confirmed_fail_emitted = 1;
            ctx->susp_fail_emitted = 1;
            ctx->live_alert = "mid_stream_fail:confirmed";
        } else {
            ctx->susp_fail_emitted = 1;
            ctx->live_alert = "mid_stream_fail:suspicion";
        }
        ctx->live_dirty = 1;
        const char *lvl = is_conf ? "confirmed" : "suspicion";
        char t_esc[600];
        const char *t_start = (ctx->tail_len > 240) ? (ctx->tail_buf + ctx->tail_len - 240) : ctx->tail_buf;
        json_escape_into(t_esc, sizeof(t_esc), t_start, 240);
        double cur_sec = (now_ns() - ctx->t_start_ns) / 1e9;
        cerno_capture_record_alert(&ctx->cap, "mid_stream_fail", lvl, seen_bytes, cur_sec * 1e3, p_fail, margin_fail);
        if (ctx->monitor_mode) {
            printf("{\"event\":\"mid_stream_fail\",\"level\":\"%s\",\"signal\":\"outcome=FAIL\",\"probability\":%.4f,\"margin\":%.2f,\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                   lvl, p_fail, margin_fail, seen_bytes, cur_sec, t_esc);
            fflush(stdout);
        } else if (!ctx->quiet_annotations) {
            fprintf(stderr, "[CERNO_ALERT] mid_stream_fail level=%s outcome=FAIL prob=%.4f margin=%.2f bytes=%zu\n",
                    lvl, p_fail, margin_fail, seen_bytes);
            fflush(stderr);
        }
        if ((ctx->fail_fast || (ctx->monitor_mode && ctx->wake_on_alert)) && is_conf) {
            ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
            ctx->interrupted_early = 1;
            ctx->interrupt_reason = "cerno.outcome_fail";
            if (!ctx->fail_fast && ctx->keep_server_alive && !ctx->is_tail_mode) {
                ctx->left_process_alive = 1;
            } else {
                reap_pgid(ctx->pid);
            }
            return 1;
        }
        if (ctx->monitor_mode && ctx->wake_on_alert && !ctx->fail_fast && is_susp) {
            ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
            ctx->interrupted_early = 1;
            ctx->interrupt_reason = "cerno.outcome_suspicion";
            ctx->susp_eval_bytes = seen_bytes;
            if (ctx->is_tail_mode) {
                reap_pgid(ctx->pid);
            } else {
                ctx->left_process_alive = 1;
            }
            return 1;
        }
    }
    return 0;
}

static void cerno_exec_update_line_ring(CernoExecCtx *ctx, const uint8_t *line_ptr, int line_len) {
    for (int bi = 0; bi < line_len; ++bi) {
        char c = (char)line_ptr[bi];
        if (c == '\n') {
            while (ctx->line_accum_len > 0 && isspace((unsigned char)ctx->line_accum[ctx->line_accum_len - 1])) {
                ctx->line_accum_len--;
            }
            ctx->line_accum[ctx->line_accum_len] = '\0';
            size_t start_ws = 0;
            while (ctx->line_accum[start_ws] && isspace((unsigned char)ctx->line_accum[start_ws])) start_ws++;
            if (ctx->line_accum[start_ws] != '\0') {
                uint64_t lhash = FNV64_OFFSET;
                int in_dig = 0;
                for (const char *lp = ctx->line_accum + start_ws; *lp; ++lp) {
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
                if (ctx->n_recent_lines < 12) {
                    ctx->recent_line_hashes[ctx->n_recent_lines] = lhash;
                    strncpy(ctx->recent_lines[ctx->n_recent_lines++], ctx->line_accum + start_ws, 159);
                    ctx->recent_lines[ctx->n_recent_lines - 1][159] = '\0';
                } else {
                    for (int k = 0; k < 11; ++k) {
                        ctx->recent_line_hashes[k] = ctx->recent_line_hashes[k + 1];
                        memcpy(ctx->recent_lines[k], ctx->recent_lines[k + 1], 160);
                    }
                    ctx->recent_line_hashes[11] = lhash;
                    strncpy(ctx->recent_lines[11], ctx->line_accum + start_ws, 159);
                    ctx->recent_lines[11][159] = '\0';
                }
            }
            ctx->line_accum_len = 0;
        } else if (c != '\r' && ctx->line_accum_len < 158) {
            ctx->line_accum[ctx->line_accum_len++] = c;
        }
    }
}

static void cerno_exec_feed_chunk(CernoExecCtx *ctx, const uint8_t *rbuf, ssize_t nr, int is_err) {
    ctx->last_is_err = is_err;
    if (ctx->passthrough) write_all_fd(is_err ? STDERR_FILENO : STDOUT_FILENO, rbuf, (size_t)nr);
    if (ctx->tee_fd >= 0) write_all_fd(ctx->tee_fd, rbuf, (size_t)nr);
    if (is_err) ctx->total_stderr += (size_t)nr;
    else ctx->total_stdout += (size_t)nr;

    double chunk_now = now_ns();
    double delta_ns = chunk_now - ctx->last_chunk_ns;
    if (delta_ns < 0.0) delta_ns = 0.0;
    float dt_ms = (float)(delta_ns / 1e6);
    uint32_t dt_us = (delta_ns / 1e3 > 4294967295.0) ? 4294967295u : (uint32_t)(delta_ns / 1e3);
    cerno_capture_feed_chunk(&ctx->cap, rbuf, (size_t)nr, is_err, dt_us);
    ctx->last_chunk_ns = chunk_now;
    ctx->last_active_ns = chunk_now;
    ctx->last_file_io_ns = chunk_now;
    ctx->last_file_io_probe_ns = 0.0;
    ctx->last_chunk_epoch_ns = now_epoch_ns();
    ctx->prev_file_io_valid = 0;
    ctx->live_file_io_active = 0;
    ctx->live_file_writer[0] = '\0';
    ctx->live_file_path[0] = '\0';
    ctx->last_local_deadlock_reset_ns = chunk_now;
    ctx->last_prompt_poll_ns = chunk_now;
    ctx->last_idle_heavy_probe_ns = 0.0;
    ctx->stall_warning_emitted = 0;
    ctx->srv_probe_valid = 0;
    ctx->loop_probe_checked = 0;
    ctx->prompt_probe_valid = 0;
    ctx->prompt_probe_line_checked = 0;
    ctx->prompt_probe_has_line_pd = 0;
    if (ctx->live_alert && strncmp(ctx->live_alert, "stall:", 6) == 0) {
        ctx->live_alert = NULL;
        ctx->live_dirty = 1;
    }

    double t_cerno0 = now_ns();
    if (!ctx->startup_bind_error_seen) {
        if (has_startup_bind_error((const char *)rbuf, (size_t)nr)) {
            ctx->startup_bind_error_seen = 1;
        } else if (ctx->tail_len > 0) {
            char bridge[128];
            size_t b1 = (ctx->tail_len > 64) ? 64 : ctx->tail_len;
            size_t b2 = ((size_t)nr > 64) ? 64 : (size_t)nr;
            memcpy(bridge, ctx->tail_buf + (ctx->tail_len - b1), b1);
            memcpy(bridge + b1, rbuf, b2);
            if (has_startup_bind_error(bridge, b1 + b2)) ctx->startup_bind_error_seen = 1;
        }
    }
    if ((size_t)nr >= 2048) {
        memcpy(ctx->tail_buf, rbuf + (nr - 2048), 2048);
        ctx->tail_len = 2048;
    } else {
        if (ctx->tail_len + (size_t)nr > 2048) {
            size_t drop = (ctx->tail_len + (size_t)nr) - 2048;
            memmove(ctx->tail_buf, ctx->tail_buf + drop, ctx->tail_len - drop);
            ctx->tail_len -= drop;
        }
        memcpy(ctx->tail_buf + ctx->tail_len, rbuf, (size_t)nr);
        ctx->tail_len += (size_t)nr;
    }
    ctx->tail_buf[ctx->tail_len] = '\0';
    ctx->prompt_stdin_since_ns = 0.0;

    const uint8_t *line_ptr = (nr > 1024) ? (rbuf + (nr - 1024)) : rbuf;
    int line_len = (nr > 1024) ? 1024 : (int)nr;
    cerno_exec_update_line_ring(ctx, line_ptr, line_len);

    const uint8_t *feed_ptr = ctx->emit_json_summary ? rbuf : line_ptr;
    size_t feed_rem = ctx->emit_json_summary ? (size_t)nr : (size_t)line_len;
    size_t feed_off = 0;
    while (feed_rem > 0) {
        int piece = (feed_rem > 1024) ? 1024 : (int)feed_rem;
        float feed_dt = (ctx->is_first_chunk || ctx->model->cmd_attn.present) ? 0.0f : dt_ms;
        int n_toks = cerno_parser_feed(&ctx->parser, feed_ptr + feed_off, piece, is_err,
                                       feed_dt, 0, ctx->tok_buf, 4096);
        ctx->is_first_chunk = 0;
        dt_ms = 0.0f;
        if (n_toks > 0) {
            for (int ti = 0; ti < n_toks; ++ti) {
                if (ctx->tok_buf[ti] == TOK_LINE_REPEAT) {
                    ctx->recent_repeat_toks++;
                } else if (ctx->tok_buf[ti] == 10 && (ti + 1 >= n_toks || ctx->tok_buf[ti + 1] != TOK_LINE_REPEAT)) {
                    if (ctx->recent_repeat_toks > 0) ctx->recent_repeat_toks--;
                }
            }
            cerno_step_trunk_chunk(ctx->model, &ctx->st, ctx->tok_buf, n_toks);
        }
        feed_off += (size_t)piece;
        feed_rem -= (size_t)piece;

        size_t seen_bytes = (ctx->total_stdout + ctx->total_stderr) - feed_rem;
        if (ctx->emit_json_summary && seen_bytes >= ctx->next_outcome_check) {
            while (ctx->next_outcome_check <= seen_bytes) ctx->next_outcome_check += 1024;
            ctx->last_quiet_outcome_bytes = seen_bytes;
            if (cerno_exec_eval_mid_fail(ctx, seen_bytes)) break;
        }
    }
    ctx->cerno_infer_ns += (now_ns() - t_cerno0);
}

static int cerno_exec_check_live_interrupts(CernoExecCtx *ctx, int got_bytes) {
    double t_chk0 = now_ns();
    double cur_elapsed_ms = (t_chk0 - ctx->t_start_ns) / 1e6;
    double silence_ms = (t_chk0 - ctx->last_chunk_ns) / 1e6;
    double stall_poll_ms = cerno_stall_poll_interval_ms(ctx->stall_timeout_ms);
    int stall_due = (ctx->stall_timeout_ms > 0.0 && !got_bytes &&
                     ((t_chk0 - ctx->last_stall_poll_ns) / 1e6) >= stall_poll_ms);
    pid_t tree_pids[512];
    int n_tree = 0;
    int have_tree = 0;

    if (ctx->agent_shell_mode && ctx->child_cerno_active) {
        if (((t_chk0 - ctx->last_child_cerno_check_ns) / 1e6) < 2000.0) return 0;
        if (cerno_ctx_defers_to_explicit_cerno(ctx)) {
            cerno_defer_to_child_cerno(ctx, t_chk0);
            ctx->cerno_infer_ns += (now_ns() - t_chk0);
            return 0;
        }
        ctx->child_cerno_active = 0;
        ctx->last_child_cerno_check_ns = t_chk0;
    }

    if ((ctx->total_stdout + ctx->total_stderr) > 0) {
        /* 1. Neural + FNV-1a <LINE_REPEAT> Hang/Retry Loop Interrupt */
        if (!ctx->loop_probe_checked) {
            int is_cycle_loop = 0;
            if (ctx->n_recent_lines >= 4) {
                uint64_t h_last = ctx->recent_line_hashes[ctx->n_recent_lines - 1];
                if (ctx->recent_line_hashes[ctx->n_recent_lines - 2] == h_last &&
                    ctx->recent_line_hashes[ctx->n_recent_lines - 3] == h_last &&
                    ctx->recent_line_hashes[ctx->n_recent_lines - 4] == h_last) {
                    is_cycle_loop = 1;
                }
            }
            for (int period = 2; period <= 3 && !is_cycle_loop; ++period) {
                int need = period * 3;
                if (ctx->n_recent_lines >= need) {
                    int base = ctx->n_recent_lines - need;
                    int cyc_ok = 1;
                    for (int k = period; k < need; ++k) {
                        if (ctx->recent_line_hashes[base + k] != ctx->recent_line_hashes[base + (k % period)]) {
                            cyc_ok = 0;
                            break;
                        }
                    }
                    if (cyc_ok) is_cycle_loop = 1;
                }
            }
            if ((ctx->recent_repeat_toks >= 2 || is_cycle_loop) && ctx->n_recent_lines >= 4) {
                if (cur_elapsed_ms >= 120.0) {
                    ctx->loop_probe_checked = 1;
                    int benign_progress = 0;
                    for (int k = 0; k < ctx->n_recent_lines; ++k) {
                        if (strstr(ctx->recent_lines[k], "... ok") != NULL ||
                            strstr(ctx->recent_lines[k], "PASSED") != NULL ||
                            str_contains_ci(ctx->recent_lines[k], "compiling ") ||
                            str_contains_ci(ctx->recent_lines[k], "building ") ||
                            str_contains_ci(ctx->recent_lines[k], "completed ")) {
                            benign_progress = 1;
                            break;
                        }
                    }
                    const char *last_rline = ctx->recent_lines[ctx->n_recent_lines - 1];
                    int has_alnum = 0;
                    for (const char *p = last_rline; *p; ++p) {
                        if (isalnum((unsigned char)*p)) { has_alnum = 1; break; }
                    }
                    if (!benign_progress && has_alnum && strlen(last_rline) > 10) {
                        float live_logits[TOTAL_LOGITS], loop_logits[TOTAL_LOGITS];
                        cerno_eval_cernos(ctx->model, &ctx->st, live_logits);
                        cerno_probe_token(ctx->model, &ctx->st, TOK_LINE_REPEAT, loop_logits);
                        if ((loop_logits[13] - loop_logits[12]) >= 1.2f || (live_logits[13] - live_logits[12]) >= 1.2f) {
                            if (ctx->agent_shell_mode && cerno_ctx_defers_to_explicit_cerno(ctx)) {
                                cerno_defer_to_child_cerno(ctx, t_chk0);
                                ctx->cerno_infer_ns += (now_ns() - t_chk0);
                                return 0;
                            }
                            ctx->cerno_infer_ns += (now_ns() - t_chk0);
                            ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
                            ctx->interrupted_early = 1;
                            ctx->interrupt_reason = "cerno.hang_loop";
                            cerno_capture_record_alert(&ctx->cap, "hang_loop", "confirmed", ctx->total_stdout + ctx->total_stderr,
                                                       (now_ns() - ctx->t_start_ns) / 1e6, 1.0f, loop_logits[13] - loop_logits[12]);
                            reap_pgid(ctx->pid);
                            return 1;
                        }
                    }
                }
            } else {
                ctx->loop_probe_checked = 1;
            }
        }

        /* 2. Neural + Kernel Syscall Interactive Stdin Prompt Interrupt */
        if (!ctx->is_tail_mode &&
            cerno_exec_check_stdin_prompt(ctx, t_chk0, silence_ms, got_bytes,
                                          stall_due, stall_poll_ms,
                                          tree_pids, &n_tree, &have_tree)) return 1;
        if (ctx->agent_shell_mode && ctx->child_cerno_active) {
            ctx->cerno_infer_ns += (now_ns() - t_chk0);
            return 0;
        }
    }

    /* 3. Neural + Kernel TCP_LISTEN Socket Dev-Server Ready Detection */
    if (!ctx->is_tail_mode && ctx->emit_json_summary && !got_bytes &&
        ((ctx->total_stdout + ctx->total_stderr) > 0 || ctx->keep_server_alive) &&
        silence_ms >= 350.0 && !(ctx->monitor_mode && ctx->server_ready_emitted)) {
        DecodedCernos sd;
        memset(&sd, 0, sizeof(sd));
        if ((ctx->total_stdout + ctx->total_stderr) > 0) {
            if (!ctx->srv_probe_valid) {
                float srv_logits[TOTAL_LOGITS];
                cerno_probe_token(ctx->model, &ctx->st, TOK_DT_100MS, srv_logits);
                ctx->srv_probe_decoded = decode_all_cernos(srv_logits);
                reconcile_domain_anchors(ctx->tail_buf, 0, 0, &ctx->srv_probe_decoded);
                ctx->srv_probe_valid = 1;
            }
            sd = ctx->srv_probe_decoded;
        }
        int no_http_access = (strstr(ctx->tail_buf, "HTTP/1.1\" ") == NULL && strstr(ctx->tail_buf, "HTTP/1.0\" ") == NULL);
        int neural_ready = (no_http_access && (ctx->total_stdout + ctx->total_stderr) > 0 &&
                            sd.srv_ready && (sd.best_state == 0 || sd.best_state == 1) &&
                            !sd.hang_l && !sd.prompt_b && !ctx->confirmed_fail_emitted &&
                            ((t_chk0 - ctx->last_srv_sock_poll_ns) / 1e6) >= 250.0);
        int keepalive_ready = (ctx->keep_server_alive && silence_ms >= 1000.0 &&
                               !sd.hang_l && !sd.prompt_b &&
                               !ctx->confirmed_fail_emitted && !ctx->susp_fail_emitted &&
                               !ctx->startup_bind_error_seen &&
                               ((t_chk0 - ctx->last_srv_sock_poll_ns) / 1e6) >= 250.0);
        if (neural_ready || keepalive_ready) {
            ctx->last_srv_sock_poll_ns = t_chk0;
            cerno_ensure_tree_pids(ctx->pid, tree_pids, &n_tree, &have_tree);
            int listen_state = cerno_pid_list_has_listen(tree_pids, n_tree);
            if (listen_state == 1 || (neural_ready && listen_state < 0 && sd.margin >= 3.0f && silence_ms >= 450.0)) {
                size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
                double cur_sec = (now_ns() - ctx->t_start_ns) / 1e9;
                cerno_capture_record_alert(&ctx->cap, "server_ready", "confirmed", seen_bytes, cur_sec * 1e3, 1.0f, sd.margin);
                if (ctx->monitor_mode) {
                    ctx->server_ready_emitted = 1;
                    ctx->live_alert = "server_ready";
                    ctx->live_dirty = 1;
                    char t_esc[600];
                    const char *t_start = (ctx->tail_len > 240) ? (ctx->tail_buf + ctx->tail_len - 240) : ctx->tail_buf;
                    json_escape_into(t_esc, sizeof(t_esc), t_start, 240);
                    printf("{\"event\":\"server_ready\",\"signal\":\"server_ready=1\",\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                           seen_bytes, cur_sec, t_esc);
                    fflush(stdout);
                }
                if (!ctx->monitor_mode || ctx->wake_on_alert) {
                    ctx->cerno_infer_ns += (now_ns() - t_chk0);
                    ctx->interrupt_detect_us = (now_ns() - ctx->last_chunk_ns) / 1e3;
                    ctx->interrupted_early = 1;
                    ctx->interrupt_reason = "cerno.server_ready";
                    if (ctx->keep_server_alive) ctx->left_process_alive = 1;
                    else reap_pgid(ctx->pid);
                    return 1;
                }
            }
        }
    }

    /* 4. Silent Stall / Deadlock Detector (`cerno.stall` / `cerno.stall_warning`) */
    if (stall_due && cerno_exec_check_stall(ctx, t_chk0, silence_ms, tree_pids, &n_tree, &have_tree)) {
        return 1;
    }
    ctx->cerno_infer_ns += (now_ns() - t_chk0);
    return 0;
}
