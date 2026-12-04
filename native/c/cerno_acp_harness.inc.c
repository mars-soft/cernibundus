/* ACP agent step silence harness (split from cernibundus_o1_s4.c). */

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

