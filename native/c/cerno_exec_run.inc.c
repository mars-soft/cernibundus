/* Process supervisor lifecycle (`run_cerno_exec`): shell setup, command framing, fork, and poll loop. */

static int g_cerno_tail_mode = 0;
static pid_t g_cerno_tail_watch_pid = 0;
static size_t g_cerno_tail_base_offset = 0;
static int g_cerno_tail_offset_valid = 0;

static void spawn_keepalive_pipe_drainer(int fd0, int fd1, int in_hold, int tee_fd) {
    pid_t dp = fork();
    if (dp != 0) return;
    setsid();
    int devnull = open("/dev/null", O_RDWR);
    if (devnull >= 0) {
        dup2(devnull, STDIN_FILENO);
        dup2(devnull, STDOUT_FILENO);
        dup2(devnull, STDERR_FILENO);
        if (devnull > 2) close(devnull);
    }
    DIR *d = opendir("/proc/self/fd");
    if (d) {
        int dfd = dirfd(d);
        int to_close[512];
        int nc = 0;
        struct dirent *de;
        while ((de = readdir(d)) != NULL && nc < 512) {
            if (de->d_name[0] == '.') continue;
            int fd = atoi(de->d_name);
            if (fd <= 2 || fd == dfd || fd == fd0 || fd == fd1 || fd == in_hold || fd == tee_fd) continue;
            to_close[nc++] = fd;
        }
        closedir(d);
        for (int i = 0; i < nc; ++i) close(to_close[i]);
    }
    signal(SIGINT, SIG_DFL);
    signal(SIGTERM, SIG_DFL);
    signal(SIGHUP, SIG_IGN);
    signal(SIGPIPE, SIG_IGN);
    struct pollfd p[2] = {{fd0, POLLIN, 0}, {fd1, POLLIN, 0}};
    int open_n = (fd0 >= 0 ? 1 : 0) + (fd1 >= 0 ? 1 : 0);
    uint8_t buf[8192];
    while (open_n > 0) {
        if (poll(p, 2, 1000) <= 0) continue;
        for (int i = 0; i < 2; ++i) {
            if (p[i].fd < 0 || !(p[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            ssize_t nr = read(p[i].fd, buf, sizeof(buf));
            if (nr > 0) {
                if (tee_fd >= 0) write_all_fd(tee_fd, buf, (size_t)nr);
            } else if (nr == 0 || (nr < 0 && errno != EINTR && errno != EAGAIN)) {
                close(p[i].fd);
                p[i].fd = -1;
                open_n--;
            }
        }
    }
    if (in_hold >= 0) close(in_hold);
    if (tee_fd >= 0) close(tee_fd);
    _exit(0);
}

static int parse_strict_nonneg_double(const char *s, double *out) {
    if (!s || !*s) return 0;
    if (!((s[0] >= '0' && s[0] <= '9') || s[0] == '.')) return 0;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) return 0;
    errno = 0;
    char *endp = NULL;
    double v = strtod(s, &endp);
    if (endp == s || *endp != '\0' || errno == ERANGE || !isfinite(v) || v < 0.0) return 0;
    *out = v;
    return 1;
}

static void cerno_unset_mode_env(void) {
    unsetenv("CERNO_MONITOR_MODE");
    unsetenv("CERNO_WAKE_ON_ALERT");
    unsetenv("CERNO_FAIL_FAST");
    unsetenv("CERNO_KEEP_SERVER_ALIVE");
    unsetenv("CERNO_TEE_PATH");
    unsetenv("CERNO_STALL_MS");
    unsetenv("CERNO_MAX_WAIT_MS");
    unsetenv("CERNO_SUSPICION_THRESHOLD");
    unsetenv("CERNO_SUSPICION_MARGIN");
}

static int run_cerno_exec(const char *model_path, const char *invoked_prog, int cmd_argc, char **cmd_argv, int passthrough, int emit_json_summary) {
    int is_tail_mode_req = g_cerno_tail_mode ? 1 : 0;
    pid_t tail_watch_pid = is_tail_mode_req ? g_cerno_tail_watch_pid : 0;
    size_t tail_base_offset = is_tail_mode_req ? g_cerno_tail_base_offset : 0;
    int tail_offset_valid = is_tail_mode_req ? g_cerno_tail_offset_valid : 0;
    g_cerno_tail_mode = 0;
    g_cerno_tail_watch_pid = 0;
    g_cerno_tail_base_offset = 0;
    g_cerno_tail_offset_valid = 0;
    if (cmd_argc <= 0 || !cmd_argv || !cmd_argv[0]) return 0;

    int is_sh = (strcmp(invoked_prog, "sh") == 0);
    int is_shell_wrapper = (is_sh || strcmp(invoked_prog, "bash") == 0 || strcmp(invoked_prog, "cerno-sh") == 0);

    const char *real_shell = cerno_resolve_real_shell(is_sh);
    if ((is_shell_wrapper || cmd_argv[0][0] == '-') && !real_shell) {
        fprintf(stderr, "cerno-exec: real %s binary not found\n", is_sh ? "sh" : "bash");
        return 127;
    }

    char **sh_argv = NULL;
    char **exec_argv = cmd_argv;
    if (is_shell_wrapper || cmd_argv[0][0] == '-') {
        sh_argv = (char **)malloc((size_t)(cmd_argc + 2) * sizeof(char *));
        if (!sh_argv) exit(1);
        sh_argv[0] = (char *)real_shell;
        for (int i = 0; i < cmd_argc; ++i) sh_argv[i + 1] = cmd_argv[i];
        sh_argv[cmd_argc + 1] = NULL;
        exec_argv = sh_argv;
    }

    const char *active = getenv("CERNO_EXEC_ACTIVE");
    const char *wrap_only = getenv("CERNO_SHELL_WRAP_ONLY");
    int active_bypass = (active && strcmp(active, "1") == 0) &&
                        !(emit_json_summary && wrap_only && strcmp(wrap_only, "1") == 0);
    int is_bypass = 0;
    if (cmd_argc == 1 && (strcmp(cmd_argv[0], "-l") == 0 || strcmp(cmd_argv[0], "-i") == 0 || strcmp(cmd_argv[0], "--login") == 0)) {
        is_bypass = 1;
    }
    if (getpid() == 1) {
        for (int ai = 0; ai < cmd_argc; ++ai) {
            if (strstr(cmd_argv[ai], "sleep infinity") != NULL || strstr(cmd_argv[ai], "tail -f /dev/null") != NULL) {
                is_bypass = 1;
            }
        }
    }
    if (is_bypass || active_bypass || !__builtin_cpu_supports("avx2")) {
        if (emit_json_summary) cerno_unset_mode_env();
        int brc = cerno_bypass_exec_reaping_pid(exec_argv, tail_watch_pid);
        free(sh_argv);
        return brc;
    }

    double t_load0 = now_ns();
    CernibundusModel *model = cerno_load_model_ex(model_path, 1);
    if (!model) {
        if (emit_json_summary) cerno_unset_mode_env();
        int brc = cerno_bypass_exec_reaping_pid(exec_argv, tail_watch_pid);
        free(sh_argv);
        return brc;
    }

    int out_pipe[2], err_pipe[2];
    if (pipe(out_pipe) < 0) {
        cerno_free_model(model);
        if (emit_json_summary) cerno_unset_mode_env();
        int brc = cerno_bypass_exec_reaping_pid(exec_argv, tail_watch_pid);
        free(sh_argv);
        return brc;
    }
    if (pipe(err_pipe) < 0) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        cerno_free_model(model);
        if (emit_json_summary) cerno_unset_mode_env();
        int brc = cerno_bypass_exec_reaping_pid(exec_argv, tail_watch_pid);
        free(sh_argv);
        return brc;
    }

    CernoExecCtx *ctx = (CernoExecCtx *)calloc(1, sizeof(CernoExecCtx));
    if (!ctx) exit(1);
    ctx->model = model;
    ctx->cmd_argc = cmd_argc;
    ctx->cmd_argv = cmd_argv;
    ctx->passthrough = passthrough;
    ctx->emit_json_summary = emit_json_summary;
    ctx->is_shell_wrapper = is_shell_wrapper;
    ctx->agent_shell_mode = (is_shell_wrapper && !emit_json_summary) ? 1 : 0;
    ctx->is_tail_mode = is_tail_mode_req;
    ctx->tail_watch_pid = tail_watch_pid;
    ctx->tail_base_offset = tail_base_offset;
    ctx->tail_offset_valid = tail_offset_valid;
    ctx->tee_fd = -1;
    ctx->is_first_chunk = 1;
    ctx->interrupt_reason = "none";
    ctx->next_outcome_check = 1024;
    ctx->susp_thresh = model->cutoffs.susp_thresh;
    ctx->susp_margin = model->cutoffs.susp_margin;
    ctx->conf_thresh = model->cutoffs.conf_thresh;
    ctx->conf_margin = model->cutoffs.conf_margin;
    cerno_reset_state(&ctx->st);
    cerno_parser_init(&ctx->parser);

    const char *mon_env = ctx->agent_shell_mode ? NULL : getenv("CERNO_MONITOR_MODE");
    ctx->monitor_mode = (mon_env && strcmp(mon_env, "1") == 0) ? 1 : 0;
    const char *ff_env = ctx->agent_shell_mode ? NULL : getenv("CERNO_FAIL_FAST");
    ctx->fail_fast = (ff_env && strcmp(ff_env, "1") == 0) ? 1 : 0;
    const char *woa_env = ctx->agent_shell_mode ? NULL : getenv("CERNO_WAKE_ON_ALERT");
    ctx->wake_on_alert = (woa_env && strcmp(woa_env, "1") == 0) ? 1 : 0;
    const char *tee_env = ctx->agent_shell_mode ? NULL : getenv("CERNO_TEE_PATH");
    if (ctx->monitor_mode) {
        ctx->passthrough = 0;
        if (tee_env && *tee_env) ctx->tee_fd = open(tee_env, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0644);
    }

    if (model->cmd_attn.present) {
        uint16_t cmd_frame[2 + CERNO_MAX_COMMAND_TOKENS];
        int cfc = 0;
        cmd_frame[cfc++] = TOK_BOS;
        cmd_frame[cfc++] = TOK_STDOUT;
        cmd_frame[cfc++] = (uint16_t)'$';
        cmd_frame[cfc++] = (uint16_t)' ';
        const char *shell_cmd = cerno_extract_shell_cmd(cmd_argc, cmd_argv);
        const char *raw_cmd_str = shell_cmd ? shell_cmd : cmd_argv[0];
        int gap = 0, use_raw = (shell_cmd != NULL || cmd_argc == 1);
        int n_args = use_raw ? 1 : cmd_argc;
        for (int ai = 0; ai < n_args && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 1; ++ai) {
            if (ai > 0 && cfc > 4) gap = 1;
            const unsigned char *p = (const unsigned char *)(use_raw ? raw_cmd_str : cmd_argv[ai]);
            for (; *p && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 1; ++p) {
                if (isspace(*p)) { gap = (cfc > 4); continue; }
                if (gap && cfc < 2 + CERNO_MAX_COMMAND_TOKENS - 2) { cmd_frame[cfc++] = (uint16_t)' '; gap = 0; }
                cmd_frame[cfc++] = (uint16_t)(*p);
            }
        }
        cmd_frame[cfc++] = (uint16_t)'\n';
        ctx->st.command_tokens = cfc - 2;
        cerno_step_trunk_chunk(model, &ctx->st, cmd_frame, cfc);
        ctx->parser.has_started = 1;
        ctx->parser.last_stream_is_stderr = 0;
    }

    double cerno_setup_ns = now_ns() - t_load0;
    int in_pipe[2] = {-1, -1};
    ctx->stdin_is_tty = isatty(STDIN_FILENO);
    struct stat st_in, st_null;
    if (fstat(STDIN_FILENO, &st_in) == 0) {
        ctx->outer_stdin_dev = st_in.st_dev;
        ctx->outer_stdin_ino = st_in.st_ino;
        ctx->stdin_is_devnull = (stat("/dev/null", &st_null) == 0 && S_ISCHR(st_in.st_mode) && st_in.st_rdev == st_null.st_rdev) ? 1 : 0;
    }
    if (!ctx->is_tail_mode && (emit_json_summary || ctx->agent_shell_mode)) {
        int hold_stdin = ctx->stdin_is_tty || (emit_json_summary && ctx->stdin_is_devnull);
        if (hold_stdin && pipe(in_pipe) == 0) {
            ctx->use_held_stdin = 1;
            int wflags = fcntl(in_pipe[1], F_GETFL, 0);
            if (wflags >= 0) fcntl(in_pipe[1], F_SETFL, wflags | O_NONBLOCK);
            struct stat st_pipe;
            if (fstat(in_pipe[0], &st_pipe) == 0) {
                ctx->held_stdin_dev = st_pipe.st_dev;
                ctx->held_stdin_ino = st_pipe.st_ino;
            }
        }
    }
    const char *keep_srv_env = getenv("CERNO_KEEP_SERVER_ALIVE");
    ctx->keep_server_alive = (keep_srv_env && strcmp(keep_srv_env, "1") == 0) ? 1 : 0;

    int ready_pipe[2] = {-1, -1};
    int has_ready_pipe = (pipe(ready_pipe) == 0);
    if (has_ready_pipe) {
        fcntl(ready_pipe[0], F_SETFD, FD_CLOEXEC);
        fcntl(ready_pipe[1], F_SETFD, FD_CLOEXEC);
    }

    pid_t parent_pid = getpid();
    ctx->t_start_ns = now_ns();
    pid_t pid = fork();
    if (pid < 0) {
        perror("cerno-exec: fork");
        if (has_ready_pipe) { close(ready_pipe[0]); close(ready_pipe[1]); }
        if (ctx->tee_fd >= 0) close(ctx->tee_fd);
        if (in_pipe[0] >= 0) close(in_pipe[0]);
        if (in_pipe[1] >= 0) close(in_pipe[1]);
        free(ctx);
        free(sh_argv);
        cerno_free_model(model);
        return 1;
    }
    if (pid == 0) {
        if (has_ready_pipe) close(ready_pipe[0]);
        if (ctx->tee_fd >= 0) close(ctx->tee_fd);
#ifdef __linux__
        if (!ctx->keep_server_alive && !(ctx->monitor_mode && ctx->wake_on_alert && !ctx->fail_fast && !ctx->is_tail_mode)) {
            prctl(PR_SET_PDEATHSIG, SIGTERM);
        }
#endif
        if (getppid() != parent_pid) _exit(128 + SIGTERM);
        if (emit_json_summary || ctx->use_held_stdin) {
            setsid();
            if (!ctx->agent_shell_mode) {
                setenv("GIT_ASKPASS", "", 1);
                setenv("SSH_ASKPASS", "", 1);
            }
        } else {
            setpgid(0, 0);
        }
        if (has_ready_pipe) close(ready_pipe[1]);
        setenv("CERNO_EXEC_ACTIVE", "1", 1);
        if (ctx->agent_shell_mode) setenv("CERNO_SHELL_WRAP_ONLY", "1", 1);
        else unsetenv("CERNO_SHELL_WRAP_ONLY");
        unsetenv("_CERNO_WRAP_DEPTH");
        cerno_unset_mode_env();
        if (!ctx->agent_shell_mode) {
            setenv("CUDA_VISIBLE_DEVICES", "", 1);
            setenv("HIP_VISIBLE_DEVICES", "", 1);
            setenv("ROCR_VISIBLE_DEVICES", "", 1);
        }
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        signal(SIGQUIT, SIG_DFL);
        signal(SIGPIPE, SIG_DFL);
        if (ctx->use_held_stdin) {
            dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]);
            close(in_pipe[1]);
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        execvp(exec_argv[0], exec_argv);
        fprintf(stderr, "cerno-exec: %s: %s\n", exec_argv[0], strerror(errno));
        _exit(127);
    }

    if (has_ready_pipe) {
        close(ready_pipe[1]);
        char rb = 0;
        while (read(ready_pipe[0], &rb, 1) < 0 && errno == EINTR) {}
        close(ready_pipe[0]);
    }
    if (!emit_json_summary && !ctx->use_held_stdin) setpgid(pid, pid);
    ctx->pid = pid;
    g_child_pgid = pid;
    PgidReaper pg_reaper;
    pgid_reaper_start(&pg_reaper, pid);
    const char *cap_mode = ctx->is_tail_mode
        ? (ctx->monitor_mode ? "tail-monitor" : "tail")
        : (emit_json_summary ? (ctx->monitor_mode ? "watch-monitor" : "watch") : "exec");
    /* Security (H1): transparent agent_shell_mode must NOT capture arbitrary shell commands/outputs
     * to disk or telemetry upload queues; only explicit `cerno watch`/`cerno tail`/`cerno-exec` capture. */
    if (!ctx->agent_shell_mode) {
        cerno_capture_start(&ctx->cap, cap_mode, cmd_argc, cmd_argv);
    }
    signal(SIGINT, forward_sig_handler);
    signal(SIGTERM, forward_sig_handler);
    signal(SIGHUP, forward_sig_handler);
    signal(SIGPIPE, SIG_IGN);

    if (in_pipe[0] >= 0) close(in_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[1]);

    const char *max_wait_env = getenv("CERNO_MAX_WAIT_MS");
    ctx->max_wait_ms = (ctx->monitor_mode || (is_shell_wrapper && !emit_json_summary)) ? 0.0 : 120000.0;
    double parsed_mw = 0.0;
    if (parse_strict_nonneg_double(max_wait_env, &parsed_mw)) {
        ctx->max_wait_ms = parsed_mw;
    }
    ctx->stall_explicit = 0;
    if (emit_json_summary && !ctx->monitor_mode && !ctx->is_tail_mode) {
        ctx->stall_timeout_ms = 8000.0;
        ctx->stall_explicit = 1;
    } else if (((ctx->monitor_mode || ctx->agent_shell_mode) && !ctx->keep_server_alive && !ctx->is_tail_mode) ||
               (ctx->is_tail_mode && ctx->monitor_mode && ctx->wake_on_alert)) {
        ctx->stall_timeout_ms = 180000.0;
    } else {
        ctx->stall_timeout_ms = 0.0;
    }
    const char *stall_env = getenv("CERNO_STALL_MS");
    double parsed_st = 0.0;
    if (parse_strict_nonneg_double(stall_env, &parsed_st)) {
        ctx->stall_timeout_ms = parsed_st;
        ctx->stall_explicit = 1;
    }
    const char *prompt_sil_env = getenv("CERNO_PROMPT_SILENCE_MS");
    ctx->prompt_silence_ms = (prompt_sil_env && *prompt_sil_env) ? atof(prompt_sil_env) : 8.0;
    const char *quiet_env = getenv("CERNO_QUIET");
    ctx->quiet_annotations = (quiet_env && strcmp(quiet_env, "1") == 0) ? 1 : 0;
    const char *susp_env = ctx->agent_shell_mode ? NULL : getenv("CERNO_SUSPICION_THRESHOLD");
    if (susp_env && *susp_env) {
        char *endp = NULL;
        float v = strtof(susp_env, &endp);
        if (endp != susp_env && v > 0.0f && v <= 1.0f) ctx->susp_thresh = v;
    }
    const char *susp_m_env = ctx->agent_shell_mode ? NULL : getenv("CERNO_SUSPICION_MARGIN");
    if (susp_m_env && *susp_m_env) {
        char *endp = NULL;
        float v = strtof(susp_m_env, &endp);
        if (endp != susp_m_env && v >= 0.0f) ctx->susp_margin = v;
    }

    struct pollfd pfds[3] = {
        {out_pipe[0], POLLIN, 0},
        {err_pipe[0], POLLIN, 0},
        {(ctx->use_held_stdin && ctx->agent_shell_mode && ctx->stdin_is_tty && in_pipe[1] >= 0) ? STDIN_FILENO : -1, POLLIN, 0},
    };
    int open_fds = 2;
    ctx->last_chunk_ns = now_ns();
    ctx->last_active_ns = ctx->last_chunk_ns;
    ctx->last_file_io_ns = ctx->last_chunk_ns;
    ctx->last_chunk_epoch_ns = now_epoch_ns();
    ctx->last_local_deadlock_reset_ns = ctx->last_chunk_ns;
    ctx->last_stall_poll_ns = ctx->last_chunk_ns;
    ctx->last_srv_sock_poll_ns = ctx->last_chunk_ns;
    ctx->last_stall_alert_ns = ctx->last_chunk_ns;
    ctx->last_prompt_poll_ns = ctx->last_chunk_ns;

    int child_exited = 0;
    double child_exit_ns = 0.0;
    int wstatus = 0;
    uint8_t *rbuf = (uint8_t *)malloc(65536);
    if (!rbuf) exit(1);

    const char *live_log_path = (tee_env && *tee_env) ? tee_env : NULL;
    if (!live_log_path && ctx->is_tail_mode) {
        for (int ai = cmd_argc - 1; ai >= 1; --ai) {
            if (cmd_argv[ai] && cmd_argv[ai][0] != '-') {
                live_log_path = cmd_argv[ai];
                break;
            }
        }
    }
    CernoLiveStatus live_status;
    cerno_live_status_init(&live_status, emit_json_summary, ctx->is_tail_mode, cap_mode, cmd_argc, cmd_argv, live_log_path);
    cerno_live_status_write(&live_status, ctx, 1);

    while (!child_exited || open_fds > 0) {
        if (tail_watch_pid > 0 && tail_watch_pid != pid && tail_watch_pid != pg_reaper.reaper_pid) {
            pid_t reaped = waitpid(tail_watch_pid, NULL, WNOHANG);
            if (reaped > 0) {
                tail_watch_pid = 0;
                ctx->tail_watch_pid = 0;
            } else if (reaped < 0 && errno == ECHILD) {
                tail_watch_pid = 0;
            }
        }
        double now = now_ns();
        if (ctx->max_wait_ms > 0.0 && ((now - ctx->t_start_ns) / 1e6) >= ctx->max_wait_ms) {
            ctx->interrupted_early = 1;
            ctx->interrupt_reason = "timeout";
            reap_pgid(pid);
            break;
        }
        if (child_exited && ((now - child_exit_ns) / 1e6) >= 200.0) break;

        int got_bytes = 0;
        if (open_fds > 0) {
            int poll_timeout_ms = cerno_exec_poll_timeout_ms(ctx, now);
            nfds_t nfds = (pfds[2].fd >= 0) ? 3 : 2;
            if (poll(pfds, nfds, poll_timeout_ms) > 0) {
                for (int ci = 0; ci < 2; ++ci) {
                    int ch = ctx->is_tail_mode ? (1 - ci) : ci;
                    if (pfds[ch].fd < 0 || !(pfds[ch].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                    ssize_t nr = read(pfds[ch].fd, rbuf, 65536);
                    if (nr > 0) {
                        if (ctx->is_tail_mode && ch == 1) {
                            if (cerno_tail_stderr_invalidates_offset(rbuf, (size_t)nr)) ctx->tail_offset_valid = 0;
                            if (ctx->passthrough) write_all_fd(STDERR_FILENO, rbuf, (size_t)nr);
                        } else {
                            got_bytes = 1;
                            cerno_exec_feed_chunk(ctx, rbuf, nr, ch == 1);
                            if (ctx->interrupted_early) break;
                        }
                    } else if (nr == 0 || (nr < 0 && errno != EINTR && errno != EAGAIN)) {
                        close(pfds[ch].fd);
                        pfds[ch].fd = -1;
                        open_fds--;
                    }
                }
                if (!ctx->interrupted_early && pfds[2].fd >= 0 && (pfds[2].revents & (POLLIN | POLLHUP | POLLERR))) {
                    ssize_t in_nr = read(pfds[2].fd, rbuf, 4096);
                    if (in_nr > 0 && in_pipe[1] >= 0) {
                        ssize_t nw = write(in_pipe[1], rbuf, (size_t)in_nr);
                        if (nw < 0 && errno == EPIPE) {
                            close(in_pipe[1]);
                            in_pipe[1] = -1;
                            pfds[2].fd = -1;
                        }
                        ctx->last_chunk_ns = now_ns();
                        ctx->last_active_ns = ctx->last_chunk_ns;
                        ctx->prompt_stdin_since_ns = 0.0;
                    } else if (in_nr == 0 || (in_nr < 0 && errno != EINTR && errno != EAGAIN)) {
                        pfds[2].fd = -1;
                        if (in_pipe[1] >= 0) { close(in_pipe[1]); in_pipe[1] = -1; }
                    }
                }
            }
            if (ctx->interrupted_early) break;
        } else {
            struct timespec ts = {0, 1000000L};
            nanosleep(&ts, NULL);
        }

        if (!child_exited && emit_json_summary && !got_bytes) {
            size_t seen_bytes = ctx->total_stdout + ctx->total_stderr;
            if (seen_bytes > ctx->last_quiet_outcome_bytes && ((now_ns() - ctx->last_chunk_ns) / 1e6) >= 300.0) {
                ctx->last_quiet_outcome_bytes = seen_bytes;
                if (cerno_exec_eval_mid_fail(ctx, seen_bytes)) break;
            }
        }
        if (!child_exited) {
            siginfo_t si;
            memset(&si, 0, sizeof(si));
            if (waitid(P_PID, (id_t)pid, &si, WEXITED | WNOHANG | WNOWAIT) == 0 && si.si_pid == pid) {
                child_exited = 1;
                child_exit_ns = now_ns();
            }
        }
        if (!child_exited && open_fds > 0 && cerno_exec_check_live_interrupts(ctx, got_bytes)) break;
        if (!child_exited) cerno_live_status_write(&live_status, ctx, 0);
    }

    free(rbuf);
    int rc = cerno_exec_finish_and_emit(ctx, &pg_reaper, pfds, ctx->is_tail_mode, child_exited, child_exit_ns, cerno_setup_ns, wstatus);
    cerno_live_status_cleanup(&live_status);
    if ((ctx->left_process_alive || ctx->drain_pipes_to_log || (ctx->agent_shell_mode && child_exited && !ctx->interrupted_early)) &&
        (pfds[0].fd >= 0 || pfds[1].fd >= 0)) {
        spawn_keepalive_pipe_drainer(
            pfds[0].fd, pfds[1].fd,
            ctx->left_process_alive ? in_pipe[1] : -1,
            (ctx->left_process_alive || ctx->drain_pipes_to_log) ? ctx->tee_fd : -1
        );
    }
    if (in_pipe[1] >= 0) close(in_pipe[1]);
    if (pfds[0].fd >= 0) close(pfds[0].fd);
    if (pfds[1].fd >= 0) close(pfds[1].fd);
    if (ctx->tee_fd >= 0) close(ctx->tee_fd);
    free(ctx);
    free(sh_argv);
    cerno_free_model(model);
    return rc;
}
