/* Post-exit finalization, interrupt annotation, capture receipt, and JSON summary emission. */

static int cerno_tail_is_cerno_json(const char *tail, size_t tail_len) {
    if (!tail || tail_len == 0) return 0;
    size_t end = tail_len;
    while (end > 0 && (tail[end - 1] == '\n' || tail[end - 1] == '\r' ||
                       tail[end - 1] == ' ' || tail[end - 1] == '\t')) {
        end--;
    }
    if (end == 0 || tail[end - 1] != '}') return 0;

    size_t line_start = end;
    while (line_start > 0 && tail[line_start - 1] != '\n') line_start--;
    const char *last_line = tail + line_start;
    size_t last_len = end - line_start;

    /* 1. Single-line `cerno watch --monitor` / `cerno tail --monitor` JSON event.
     *    If inner cerno reported exit_code=0, a non-zero outer exit came from a later command. */
    if (last_len > 24 && strncmp(last_line, "{\"event\":\"", 10) == 0 &&
        strstr(last_line, "\"cerno_state\":\"") != NULL) {
        if (strstr(last_line, "\"exit_code\":0,") != NULL) return 0;
        return 1;
    }

    /* 2. Pretty-printed `cerno watch` / `cerno tail` / `cerno sift` JSON object. */
    if (last_len == 1 && last_line[0] == '}') {
        const char *block = tail;
        for (size_t i = line_start; i > 0; --i) {
            if (i >= 3 && tail[i - 3] == '\n' && tail[i - 2] == '}' && tail[i - 1] == '\n') {
                block = tail + i;
                break;
            }
        }
        if (strstr(block, "\"tool\": \"cerno.") != NULL ||
            (strstr(block, "\"cerno_overhead_us\":") != NULL &&
             strstr(block, "\"tail_preview\":") != NULL)) {
            if (strstr(block, "\"exit_code\": 0,") != NULL) return 0;
            return 1;
        }
    }
    return 0;
}

static int cerno_pid_is_live_non_zombie(pid_t pid) {
    if (pid <= 0) return 0;
    if (kill(pid, 0) < 0 && errno != EPERM) return 0;
#ifdef __linux__
    char path[64], buf[256];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        ssize_t n = read(fd, buf, sizeof(buf) - 1);
        close(fd);
        if (n > 0) {
            buf[n] = '\0';
            const char *rp = strrchr(buf, ')');
            if (rp && rp[1] == ' ' && (rp[2] == 'Z' || rp[2] == 'X' || rp[2] == 'x')) {
                return 0;
            }
        }
    }
#endif
    return 1;
}

static int cerno_exec_finish_and_emit(
    CernoExecCtx *ctx,
    PgidReaper *pg_reaper,
    struct pollfd *pfds,
    int is_tail_mode,
    int child_exited,
    double child_exit_ns,
    double cerno_setup_ns,
    int wstatus
) {
    double t_fin0 = now_ns();
    for (int ch = 0; ch < 2; ++ch) {
        if (ctx->parser.pending_len[ch] > 0) {
            int n_fl = cerno_parser_feed(&ctx->parser, NULL, 0, ch, 0.0f, 1, ctx->tok_buf, 4096);
            if (n_fl > 0) {
                cerno_step_trunk_chunk(ctx->model, &ctx->st, ctx->tok_buf, n_fl);
            }
        }
    }

    int exit_code = 125;
    int exit_signal = 0;
    int killed_by_sigkill = 0;
    int child_exit_harvested = 0;
    if (!ctx->interrupted_early) {
        if (!child_exited) {
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            while (waitid(P_PID, (id_t)ctx->pid, &si, WEXITED | WNOWAIT) < 0 && errno == EINTR) {}
            if (child_exit_ns == 0.0) child_exit_ns = now_ns();
            child_exited = 1;
        }
        pgid_reaper_disarm(pg_reaper);
        if (waitpid(ctx->pid, &wstatus, 0) > 0) {
            if (child_exit_ns == 0.0) child_exit_ns = now_ns();
            if (WIFEXITED(wstatus)) {
                exit_code = WEXITSTATUS(wstatus);
                child_exit_harvested = 1;
            } else if (WIFSIGNALED(wstatus)) {
                int sig = WTERMSIG(wstatus);
                exit_signal = sig;
                exit_code = 128 + sig;
                if (sig == SIGKILL) killed_by_sigkill = 1;
                child_exit_harvested = 1;
            }
        } else {
            child_exited = 0;
        }
    } else {
        pgid_reaper_disarm(pg_reaper);
        if (ctx->left_process_alive && !ctx->is_tail_mode &&
            (strcmp(ctx->interrupt_reason, "cerno.outcome_suspicion") == 0 ||
             strcmp(ctx->interrupt_reason, "cerno.stall_warning") == 0)) {
            pid_t wp = waitpid(ctx->pid, &wstatus, WNOHANG);
            if (wp > 0) {
                if (WIFEXITED(wstatus)) {
                    exit_code = WEXITSTATUS(wstatus);
                    child_exit_harvested = 1;
                } else if (WIFSIGNALED(wstatus)) {
                    exit_signal = WTERMSIG(wstatus);
                    exit_code = 128 + exit_signal;
                    if (exit_signal == SIGKILL) killed_by_sigkill = 1;
                    child_exit_harvested = 1;
                }
                if (child_exit_harvested) {
                    child_exited = 1;
                    ctx->left_process_alive = 0;
                    ctx->drain_pipes_to_log = 1;
                    if (strcmp(ctx->interrupt_reason, "cerno.stall_warning") == 0) {
                        ctx->interrupted_early = 0;
                        ctx->interrupt_reason = "none";
                    }
                }
            }
        }
        child_exit_ns = now_ns();
    }

    if (ctx->drain_pipes_to_log && pfds) {
        cerno_drain_reaped_pipes_bounded(&pfds[0].fd, &pfds[1].fd, ctx->tee_fd, 100);
        if (pfds[0].fd < 0 && pfds[1].fd < 0) ctx->drain_pipes_to_log = 0;
    }

    if (ctx->tee_fd >= 0 && !ctx->left_process_alive && !ctx->drain_pipes_to_log) {
        close(ctx->tee_fd);
        ctx->tee_fd = -1;
    }

    int has_verified_exit = (!is_tail_mode && !ctx->interrupted_early && child_exit_harvested && !ctx->left_process_alive);
    int has_stream_bytes = ((ctx->total_stdout + ctx->total_stderr) > 0);
    float final_logits[TOTAL_LOGITS];
    if (has_stream_bytes || has_verified_exit) {
        uint16_t fin_tok = !ctx->interrupted_early
            ? (ctx->model->cmd_attn.present ? TOK_EOS : (has_verified_exit ? exit_code_to_token(exit_code) : TOK_DT_100MS))
            : ((strcmp(ctx->interrupt_reason, "cerno.stall") == 0 ||
                strcmp(ctx->interrupt_reason, "cerno.stall_warning") == 0) ? TOK_DT_10S_IDLE : TOK_DT_100MS);
        cerno_probe_token(ctx->model, &ctx->st, fin_tok, final_logits);
    } else {
        memset(final_logits, 0, sizeof(final_logits));
        final_logits[0] = 10.0f;
        final_logits[7] = 10.0f;
    }
    int used_eos_probe = (!ctx->interrupted_early && ctx->model->cmd_attn.present && (has_stream_bytes || has_verified_exit));
    DecodedCernos raw_out = used_eos_probe
        ? decode_all_cernos_ex(final_logits, ctx->model->cutoffs.eof_thresh)
        : decode_all_cernos(final_logits);
    DecodedCernos fd_out = raw_out;
    reconcile_domain_anchors(ctx->tail_buf, exit_code, has_verified_exit, &fd_out);
    if (is_tail_mode && !ctx->interrupted_early) {
        if (!has_stream_bytes && child_exit_harvested && exit_signal == 0 && exit_code != 0) {
            fd_out.best_state = 2;
            fd_out.outcome_idx = 2;
        } else if (has_stream_bytes && fd_out.best_state <= 2) {
            if (fd_out.outcome_idx == 2) {
                fd_out.best_state = 2;
            } else if (fd_out.outcome_idx == 1 && fd_out.best_state == 2) {
                fd_out.best_state = 1;
            }
        }
    }
    if (has_verified_exit && (killed_by_sigkill || exit_code == 137) && fd_out.rk_idx == 0) {
        fd_out.rk_idx = 1;
    }
    ctx->cerno_infer_ns += (now_ns() - t_fin0);

    if (ctx->interrupted_early) {
        if (strcmp(ctx->interrupt_reason, "timeout") == 0) {
            fd_out.best_state = 2;
            fd_out.hang_l = 0;
            fd_out.outcome_idx = 2;
            exit_code = 124;
            if (!ctx->quiet_annotations && !ctx->emit_json_summary) {
                char msg[256];
                int n = snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: timeout=TRUE | Process exceeded CERNO_MAX_WAIT_MS (%.0fms); terminated process group]\n", ctx->max_wait_ms);
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strcmp(ctx->interrupt_reason, "cerno.outcome_fail") == 0) {
            fd_out.best_state = 2;
            fd_out.outcome_idx = 2;
            exit_code = 1;
        } else if (strcmp(ctx->interrupt_reason, "cerno.outcome_suspicion") == 0) {
            if (child_exit_harvested && !ctx->left_process_alive) {
                fd_out.best_state = (exit_code == 0) ? 1 : 2;
                fd_out.outcome_idx = (exit_code == 0) ? 1 : 2;
            } else {
                fd_out.best_state = 0;
                fd_out.outcome_idx = 2;
                exit_code = 1;
            }
        } else if (strcmp(ctx->interrupt_reason, "cerno.hang_loop") == 0) {
            fd_out.best_state = 4;
            fd_out.hang_l = 1;
            fd_out.outcome_idx = 0;
            if (!ctx->quiet_annotations && !ctx->emit_json_summary) {
                char msg[256];
                int n = snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: cerno.hang_loop=TRUE | Infinite retry/lock loop detected; terminated process group]\n");
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strcmp(ctx->interrupt_reason, "cerno.stall_warning") == 0) {
            if (child_exit_harvested && !ctx->left_process_alive) {
                fd_out.best_state = (exit_code == 0) ? 1 : 2;
                fd_out.outcome_idx = (exit_code == 0) ? 1 : 2;
            } else {
                fd_out.best_state = 0;
                fd_out.hang_l = 1;
                fd_out.outcome_idx = 0;
                exit_code = 1;
            }
        } else if (strcmp(ctx->interrupt_reason, "cerno.stall") == 0) {
            if (is_tail_mode) {
                fd_out.best_state = 0;
                fd_out.hang_l = 0;
                fd_out.outcome_idx = 0;
            } else {
                fd_out.best_state = 4;
                fd_out.hang_l = 1;
                fd_out.outcome_idx = 0;
            }
            exit_code = 124;
            if (!ctx->quiet_annotations && !ctx->emit_json_summary) {
                char msg[280];
                int n = is_tail_mode
                    ? snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: cerno.stall=TRUE | Log file produced no new output; stopped tailing (target PID was not terminated)]\n")
                    : snprintf(msg, sizeof(msg), "\n[CERNO INTERRUPT: cerno.stall=TRUE | Silent deadlock/stall with 0 CPU progress (wchan=%s); terminated process group]\n",
                               ctx->stall_wchan[0] ? ctx->stall_wchan : "sleep");
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strstr(ctx->interrupt_reason, "prompt") != NULL) {
            fd_out.best_state = 3;
            fd_out.prompt_b = 1;
            fd_out.outcome_idx = 0;
            fd_out.auth_req = (strcmp(ctx->interrupt_reason, "cerno.auth_required+prompt") == 0) ? 1 : 0;
            if (!ctx->quiet_annotations && !ctx->emit_json_summary) {
                char msg[320];
                int n = snprintf(msg, sizeof(msg),
                                 "\n[CERNO INTERRUPT: cerno.prompt=TRUE cerno.auth_required=%s | Process blocked waiting on interactive stdin; terminated in %.2fms]\n",
                                 fd_out.auth_req ? "TRUE" : "FALSE", ctx->interrupt_detect_us / 1e3);
                write_all_fd(STDERR_FILENO, msg, (size_t)n);
            }
        } else if (strcmp(ctx->interrupt_reason, "cerno.server_ready") == 0) {
            fd_out.best_state = 1;
            fd_out.srv_ready = 1;
            fd_out.outcome_idx = 1;
            exit_code = 0;
        }
    } else if (exit_code != 0 && !ctx->quiet_annotations && !ctx->emit_json_summary &&
               !(ctx->agent_shell_mode && cerno_tail_is_cerno_json(ctx->tail_buf, ctx->tail_len))) {
        char msg[320];
        int n = 0;
        if (fd_out.auth_req) {
            n = snprintf(msg, sizeof(msg), "\n[CERNO: cerno.auth_required=TRUE | Authentication/credential failure detected. Do not retry blindly; authenticate or check credentials.]\n");
        } else if (fd_out.rk_idx != 0) {
            n = snprintf(msg, sizeof(msg), "\n[CERNO: cerno.resource_kill=%s | Process failed due to system resource exhaustion (OOM/Disk), not a code bug.]\n", RK_NAMES[fd_out.rk_idx]);
        } else if (fd_out.gc_idx != 0) {
            n = snprintf(msg, sizeof(msg), "\n[CERNO: cerno.git_conflict=%s | Git conflict, non-fast-forward rejection, or repository lock detected.]\n", GC_NAMES[fd_out.gc_idx]);
        }
        if (n > 0) write_all_fd(STDERR_FILENO, msg, (size_t)n);
    }

    double cerno_infer_us = ctx->cerno_infer_ns / 1e3;
    double cerno_overhead_us = (cerno_setup_ns + ctx->cerno_infer_ns) / 1e3;
    double total_ms = (now_ns() - ctx->t_start_ns) / 1e6;
    double child_wall_ms = (child_exit_ns > ctx->t_start_ns) ? ((child_exit_ns - ctx->t_start_ns) / 1e6) : total_ms;

    cerno_capture_finalize(
        &ctx->cap, ctx->model, is_tail_mode, ctx->monitor_mode, ctx->wake_on_alert, ctx->fail_fast, ctx->keep_server_alive,
        ctx->max_wait_ms, ctx->stall_timeout_ms, child_exit_harvested, exit_code, exit_signal,
        ctx->interrupted_early, ctx->interrupt_reason, ctx->left_process_alive, ctx->stall_wchan,
        ctx->total_stdout, ctx->total_stderr, total_ms, child_wall_ms, cerno_overhead_us, cerno_infer_us,
        final_logits, &raw_out, &fd_out
    );

    const char *rec_action = "PROCEED";
    char guidance_raw[384];
    guidance_raw[0] = '\0';
    build_agent_guidance(&fd_out, exit_code, ctx->interrupted_early, ctx->interrupt_reason, ctx->stall_wchan,
                         total_ms, is_tail_mode, ctx->tee_fd >= 0, &rec_action, guidance_raw, sizeof(guidance_raw));

    const char *log_path = ctx->agent_shell_mode ? NULL : getenv("CERNO_LOG_PATH");
    if (log_path && *log_path) {
        int lfd = open(log_path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0600);
        if (lfd >= 0) {
            char cmd_esc[512], tail_esc[512], raw_cmd_joined[256];
            const char *raw_cmd = cerno_extract_shell_cmd(ctx->cmd_argc, ctx->cmd_argv);
            if (!raw_cmd) {
                cerno_build_command_preview(ctx->cmd_argc, ctx->cmd_argv, raw_cmd_joined, sizeof(raw_cmd_joined));
                raw_cmd = raw_cmd_joined;
            }
            json_escape_into(cmd_esc, sizeof(cmd_esc), raw_cmd, 240);
            const char *tail_start = (ctx->tail_len > 200) ? (ctx->tail_buf + ctx->tail_len - 200) : ctx->tail_buf;
            json_escape_into(tail_esc, sizeof(tail_esc), tail_start, 200);
            char jline[2400];
            int jlen = snprintf(
                jline, sizeof(jline),
                "{\"cmd\":\"%s\",\"exit_code\":%d,\"cerno_overhead_us\":%.2f,\"cerno_infer_us\":%.2f,\"interrupt_detect_us\":%.2f,\"child_wall_ms\":%.2f,\"elapsed_ms\":%.2f,\"stdout_bytes\":%zu,\"stderr_bytes\":%zu,"
                "\"interrupted_early\":%s,\"interrupt_reason\":\"%s\",\"recommended_action\":\"%s\","
                "\"cerno.state\":\"%s\",\"cerno.auth_required\":%s,\"cerno.resource_kill\":\"%s\","
                "\"cerno.git_conflict\":\"%s\",\"cerno.prompt\":%s,\"cerno.hang_loop\":%s,"
                "\"cerno.server_ready\":%s,\"cerno.outcome\":\"%s\",\"logit_margin\":%.4f,\"tail\":\"%s\"}\n",
                cmd_esc, exit_code, cerno_overhead_us, cerno_infer_us, ctx->interrupt_detect_us, child_wall_ms, total_ms,
                ctx->total_stdout, ctx->total_stderr, ctx->interrupted_early ? "true" : "false", ctx->interrupt_reason, rec_action,
                STATE_NAMES[fd_out.best_state], fd_out.auth_req ? "true" : "false", RK_NAMES[fd_out.rk_idx],
                GC_NAMES[fd_out.gc_idx], fd_out.prompt_b ? "true" : "false", fd_out.hang_l ? "true" : "false",
                fd_out.srv_ready ? "true" : "false", OUTCOME_NAMES[fd_out.outcome_idx], fd_out.margin, tail_esc
            );
            if (jlen > 0 && (size_t)jlen < sizeof(jline)) write_all_fd(lfd, jline, (size_t)jlen);
            close(lfd);
        }
    }

    if (ctx->emit_json_summary) {
        char tail_esc[600], guidance_esc[512], wchan_esc[96];
        const char *tail_start = (ctx->tail_len > 240) ? (ctx->tail_buf + ctx->tail_len - 240) : ctx->tail_buf;
        json_escape_into(tail_esc, sizeof(tail_esc), tail_start, 240);
        json_escape_into(guidance_esc, sizeof(guidance_esc), guidance_raw, strlen(guidance_raw));
        json_escape_into(wchan_esc, sizeof(wchan_esc), ctx->stall_wchan, strlen(ctx->stall_wchan));
        int should_int = (fd_out.best_state != 0 && fd_out.margin >= 1.0f) || ctx->interrupted_early;
        if (ctx->monitor_mode) {
            int alive_pid = ctx->left_process_alive
                ? (int)ctx->pid
                : (ctx->is_tail_mode && ctx->interrupted_early &&
                   cerno_pid_is_live_non_zombie(ctx->tail_watch_pid)
                       ? (int)ctx->tail_watch_pid
                       : 0);
            int has_resume = (ctx->interrupted_early &&
                              (strcmp(ctx->interrupt_reason, "cerno.outcome_suspicion") == 0 ||
                               strcmp(ctx->interrupt_reason, "cerno.stall_warning") == 0) &&
                              ((ctx->is_tail_mode && ctx->tail_offset_valid) ||
                               (!ctx->is_tail_mode && ctx->left_process_alive && ctx->tee_fd >= 0)));
            size_t resume_off = ctx->is_tail_mode
                ? (ctx->tail_base_offset + ctx->susp_eval_bytes + 1)
                : (ctx->susp_eval_bytes + 1);
            char extra[160];
            extra[0] = '\0';
            int elen = 0;
            if (alive_pid > 0) {
                elen += snprintf(extra + elen, sizeof(extra) - (size_t)elen,
                                 "\"process_alive\":true,\"child_pid\":%d,", alive_pid);
            }
            if (has_resume) {
                elen += snprintf(extra + elen, sizeof(extra) - (size_t)elen,
                                 "\"resume_offset\":%zu,", resume_off);
            }
            printf("{\"event\":\"%s\",\"exit_code\":%d,\"reason\":\"%s\",\"cerno_state\":\"%s\",\"cerno_outcome\":\"%s\",\"mid_stream_fail\":%s,%s\"bytes_processed\":%zu,\"elapsed_sec\":%.3f,\"tail\":\"%s\"}\n",
                   ctx->interrupted_early ? "interrupted" : "exited", exit_code, ctx->interrupt_reason,
                   STATE_NAMES[fd_out.best_state], OUTCOME_NAMES[fd_out.outcome_idx],
                   (ctx->susp_fail_emitted || ctx->confirmed_fail_emitted) ? "true" : "false",
                   extra, ctx->total_stdout + ctx->total_stderr, total_ms / 1e3, tail_esc);
            fflush(stdout);
            return exit_code;
        }
        printf("{\n");
        printf("  \"tool\": \"cerno.state\",\n");
        printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", ctx->model->version == 2 ? "int8" : "fp32");
        printf("  \"cerno.state\": \"%s\",\n  \"cerno_state\": \"%s\",\n", STATE_NAMES[fd_out.best_state], STATE_NAMES[fd_out.best_state]);
        printf("  \"recommended_action\": \"%s\",\n  \"agent_guidance\": \"%s\",\n", rec_action, guidance_esc);
        printf("  \"confidence\": %.4f,\n  \"logit_margin\": %.4f,\n", fd_out.confidence, fd_out.margin);
        printf("  \"should_interrupt\": %s,\n", should_int ? "true" : "false");
        printf("  \"cerno.server_ready\": %s,\n  \"cerno_server_ready\": %s,\n", fd_out.srv_ready ? "true" : "false", fd_out.srv_ready ? "true" : "false");
        printf("  \"cerno.outcome\": \"%s\",\n  \"cerno_outcome\": \"%s\",\n", OUTCOME_NAMES[fd_out.outcome_idx], OUTCOME_NAMES[fd_out.outcome_idx]);
        printf("  \"cerno.prompt\": %s,\n  \"cerno_prompt\": %s,\n", fd_out.prompt_b ? "true" : "false", fd_out.prompt_b ? "true" : "false");
        printf("  \"cerno.hang_loop\": %s,\n  \"cerno_hang_loop\": %s,\n", fd_out.hang_l ? "true" : "false", fd_out.hang_l ? "true" : "false");
        printf("  \"cerno.auth_required\": %s,\n  \"cerno_auth_required\": %s,\n", fd_out.auth_req ? "true" : "false", fd_out.auth_req ? "true" : "false");
        printf("  \"cerno.resource_kill\": \"%s\",\n  \"cerno_resource_kill\": \"%s\",\n", RK_NAMES[fd_out.rk_idx], RK_NAMES[fd_out.rk_idx]);
        printf("  \"cerno.git_conflict\": \"%s\",\n  \"cerno_git_conflict\": \"%s\",\n", GC_NAMES[fd_out.gc_idx], GC_NAMES[fd_out.gc_idx]);
        int summary_alive = ctx->left_process_alive ||
            (is_tail_mode && ctx->tail_watch_pid > 0 && cerno_pid_is_live_non_zombie(ctx->tail_watch_pid));
        printf("  \"process_alive\": %s,\n", summary_alive ? "true" : "false");
        if (ctx->left_process_alive) printf("  \"server_pid\": %d,\n", (int)ctx->pid);
        printf("  \"interrupted_early\": %s,\n  \"interrupt_reason\": \"%s\",\n", ctx->interrupted_early ? "true" : "false", ctx->interrupt_reason);
        if (ctx->stall_wchan[0] != '\0') printf("  \"kernel_wchan\": \"%s\",\n", wchan_esc);
        printf("  \"cerno_overhead_us\": %.2f,\n  \"cerno_infer_us\": %.2f,\n  \"interrupt_detect_us\": %.2f,\n",
               cerno_overhead_us, cerno_infer_us, ctx->interrupt_detect_us);
        printf("  \"child_wall_ms\": %.2f,\n  \"elapsed_sec\": %.4f,\n  \"exit_code\": %d,\n  \"tail_preview\": \"%s\"\n}\n",
               child_wall_ms, total_ms / 1e3, exit_code, tail_esc);
        fflush(stdout);
        if (strcmp(ctx->interrupt_reason, "cerno.server_ready") == 0) return 0;
        if (fd_out.best_state == 2) return 1;
        if (fd_out.best_state == 3 || fd_out.best_state == 4 || ctx->interrupted_early) return 2;
        return 0;
    }
    return exit_code;
}
