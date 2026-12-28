/* Agent guidance builder and parent-death SIGKILL process-group reaper. */

static void build_agent_guidance(
    const DecodedCernos *d,
    int exit_code,
    int interrupted_early,
    const char *interrupt_reason,
    const char *stall_wchan,
    double elapsed_ms,
    int is_tail_mode,
    int has_log,
    const char **action_out,
    char *guidance_buf,
    size_t guidance_cap
) {
    const char *wch = (stall_wchan && stall_wchan[0]) ? stall_wchan : "sleep";
    if (interrupted_early && strcmp(interrupt_reason, "cerno.server_ready") == 0) {
        *action_out = "PROCEED_SERVER_RUNNING";
        snprintf(guidance_buf, guidance_cap,
                 "Service bound listening socket and emitted readiness banner in %.0fms; ready for client requests.",
                 elapsed_ms);
        return;
    }
    if (interrupted_early && strcmp(interrupt_reason, "cerno.outcome_suspicion") == 0 && d->best_state == 0) {
        *action_out = "INSPECT_SUSPICION_DECIDE";
        snprintf(guidance_buf, guidance_cap,
                 "Mid-stream failure suspicion detected in %.0fms while command remains running; inspect --log (if set) and either terminate child_pid or continue watching with cerno tail --monitor --wake-on-alert -c +<resume_offset> -F --pid <child_pid> <log>.",
                 elapsed_ms);
        return;
    }
    if (d->best_state == 3 || d->prompt_b) {
        if (d->auth_req) {
            *action_out = "PROVIDE_CREDENTIALS";
            snprintf(guidance_buf, guidance_cap,
                     "Process blocked on interactive credential/password prompt (stdin); supply non-interactive auth token/SSH key instead of waiting.");
        } else {
            *action_out = "PASS_NONINTERACTIVE_FLAGS";
            snprintf(guidance_buf, guidance_cap,
                     "Process blocked waiting for interactive stdin input; re-run with non-interactive flags (-y, --yes, --no-input, GIT_TERMINAL_PROMPT=0).");
        }
        return;
    }
    if (interrupted_early && strcmp(interrupt_reason, "cerno.stall_warning") == 0) {
        *action_out = "INSPECT_STALL_DECIDE";
        if (is_tail_mode) {
            if (stall_wchan && stall_wchan[0]) {
                snprintf(guidance_buf, guidance_cap,
                         "Log silence exceeded stall timeout in %.0fms (kernel wchan=%s); target process was not killed — inspect the log file or re-attach with cerno tail --monitor --wake-on-alert -c +<resume_offset> -F --pid <child_pid> <log>.",
                         elapsed_ms, stall_wchan);
            } else {
                snprintf(guidance_buf, guidance_cap,
                         "Log silence exceeded stall timeout in %.0fms; target process was not killed — inspect the log file or re-attach with cerno tail --monitor --wake-on-alert -c +<resume_offset> -F [--pid <pid>] <log>.",
                         elapsed_ms);
            }
        } else if (has_log) {
            snprintf(guidance_buf, guidance_cap,
                     "Output silence exceeded stall timeout in %.0fms (kernel wchan=%s) while process remains running; inspect --log and either terminate child_pid or re-attach with cerno tail --monitor --wake-on-alert -c +<resume_offset> -F --pid <child_pid> <log>.",
                     elapsed_ms, wch);
        } else {
            snprintf(guidance_buf, guidance_cap,
                     "Output silence exceeded stall timeout in %.0fms (kernel wchan=%s) while process remains running without --log (post-wake output is drained to /dev/null); inspect or terminate child_pid, and pass --log next time to retain post-wake output.",
                     elapsed_ms, wch);
        }
        return;
    }
    if (interrupted_early && strcmp(interrupt_reason, "cerno.stall") == 0) {
        if (is_tail_mode) {
            *action_out = "INSPECT_STALL_DECIDE";
            if (stall_wchan && stall_wchan[0]) {
                snprintf(guidance_buf, guidance_cap,
                         "Log silence exceeded stall timeout in %.0fms (kernel wchan=%s); target process was not killed — inspect the log file or process before deciding.",
                         elapsed_ms, stall_wchan);
            } else {
                snprintf(guidance_buf, guidance_cap,
                         "Log silence exceeded stall timeout in %.0fms; target process was not killed — inspect the log file or process before deciding.",
                         elapsed_ms);
            }
            return;
        }
        *action_out = "INSPECT_STALL_OR_DEADLOCK";
        snprintf(guidance_buf, guidance_cap,
                 "Silent stall/deadlock detected after %.0fms with 0 CPU progress (kernel wchan=%s); inspect lock/pipe/network wait.",
                 elapsed_ms, wch);
        return;
    }
    if (d->best_state == 4 || d->hang_l) {
        *action_out = "ABORT_RETRY_FIX_TARGET";
        snprintf(guidance_buf, guidance_cap,
                 "Infinite retry/lock/error loop detected in %.0fms and terminated early; fix target endpoint or clear lockfile before retrying.",
                 elapsed_ms);
        return;
    }
    if (interrupted_early && strcmp(interrupt_reason, "timeout") == 0) {
        *action_out = "INSPECT_STALL_OR_DEADLOCK";
        snprintf(guidance_buf, guidance_cap,
                 "Process exceeded max_wait budget (%.0fms) and was terminated; split workload or increase timeout.",
                 elapsed_ms);
        return;
    }
    if ((d->best_state == 1 && d->outcome_idx != 2 && (exit_code == 0 || is_tail_mode)) ||
        (is_tail_mode && d->best_state == 0 && d->outcome_idx == 1)) {
        *action_out = "PROCEED";
        if (is_tail_mode) {
            snprintf(guidance_buf, guidance_cap,
                     "Tailed log completed cleanly in %.0fms.", elapsed_ms);
        } else {
            snprintf(guidance_buf, guidance_cap,
                     "Command completed cleanly (exit 0) in %.0fms.", elapsed_ms);
        }
        return;
    }
    if (d->auth_req) {
        *action_out = "PROVIDE_CREDENTIALS";
        if (is_tail_mode) {
            snprintf(guidance_buf, guidance_cap,
                     "Tailed log shows missing/expired authentication (401/403/permission denied); refresh credentials instead of retrying.");
        } else {
            snprintf(guidance_buf, guidance_cap,
                     "Command failed (exit %d) due to missing/expired authentication (401/403/permission denied); refresh credentials instead of retrying.",
                     exit_code);
        }
        return;
    }
    if (d->rk_idx == 1) {
        *action_out = "REDUCE_MEMORY_OR_DISK";
        if (is_tail_mode) {
            snprintf(guidance_buf, guidance_cap,
                     "Tailed log shows memory exhaustion / SIGKILL (OOM_KILLED); lower batch size, concurrency, or memory footprint.");
        } else {
            snprintf(guidance_buf, guidance_cap,
                     "Process killed by memory exhaustion / SIGKILL (exit %d, OOM_KILLED); lower batch size, concurrency, or memory footprint.",
                     exit_code);
        }
        return;
    }
    if (d->rk_idx == 2) {
        *action_out = "REDUCE_MEMORY_OR_DISK";
        if (is_tail_mode) {
            snprintf(guidance_buf, guidance_cap,
                     "Tailed log shows filesystem exhaustion (DISK_FULL / ENOSPC); free disk space or change output path.");
        } else {
            snprintf(guidance_buf, guidance_cap,
                     "Command failed (exit %d) due to filesystem exhaustion (DISK_FULL / ENOSPC); free disk space or change output path.",
                     exit_code);
        }
        return;
    }
    if (d->gc_idx != 0) {
        *action_out = "RESOLVE_GIT_STATE";
        if (is_tail_mode) {
            snprintf(guidance_buf, guidance_cap,
                     "Tailed log shows git failure (%s); inspect git status, fetch/rebase, or resolve unmerged paths before retrying.",
                     GC_NAMES[d->gc_idx]);
        } else {
            snprintf(guidance_buf, guidance_cap,
                     "Git operation failed (exit %d, %s); inspect git status, fetch/rebase, or resolve unmerged paths before retrying.",
                     exit_code, GC_NAMES[d->gc_idx]);
        }
        return;
    }
    if (is_tail_mode && d->best_state == 0 && d->outcome_idx != 2) {
        *action_out = "PROCEED";
        snprintf(guidance_buf, guidance_cap,
                 "Tailed log ended without a terminal failure marker in %.0fms; inspect tail_preview if needed.",
                 elapsed_ms);
        return;
    }
    *action_out = "INSPECT_ERROR_OUTPUT";
    if (is_tail_mode) {
        snprintf(guidance_buf, guidance_cap,
                 "Tailed log indicates failure in %.0fms; inspect tail_preview traceback/compiler error to fix root cause.",
                 elapsed_ms);
    } else {
        snprintf(guidance_buf, guidance_cap,
                 "Command failed (exit %d) in %.0fms; inspect tail_preview traceback/compiler error to fix root cause.",
                 exit_code, elapsed_ms);
    }
}

static void reap_pgid(pid_t pgid) {
    if (pgid <= 0) return;
    kill(-pgid, SIGTERM);
    for (int i = 0; i < 10; ++i) {
        int st = 0;
        while (waitpid(-pgid, &st, WNOHANG) > 0) {}
        if (kill(-pgid, 0) < 0 && errno == ESRCH) return;
        struct timespec ts = {0, 200000L}; /* 200 us */
        nanosleep(&ts, NULL);
    }
    kill(-pgid, SIGKILL);
    for (int i = 0; i < 25; ++i) {
        int st = 0;
        while (waitpid(-pgid, &st, WNOHANG) > 0) {}
        if (kill(-pgid, 0) < 0 && errno == ESRCH) return;
        struct timespec ts = {0, 200000L}; /* 200 us */
        nanosleep(&ts, NULL);
    }
}

/*
 * Out-of-band PGID guardian reaper for uncatchable parent death (`SIGKILL` / crash).
 * Runs in its own process group with all inherited stdio/harness FDs closed, blocked
 * on a 1-byte control pipe. On clean exit (including `--keep-alive` detach), parent
 * writes `'K'` to disarm and reaps the guardian. On abrupt parent death (`EOF`), the
 * guardian terminates the entire child process group (`SIGTERM` -> 500ms -> `SIGKILL`).
 */
typedef struct {
    pid_t reaper_pid;
    int ctrl_write_fd;
} PgidReaper;

static void close_reaper_inherited_fds(int keep_fd) {
    int devnull = open("/dev/null", O_RDWR);
    if (devnull >= 0) {
        if (devnull != STDIN_FILENO) dup2(devnull, STDIN_FILENO);
        if (devnull != STDOUT_FILENO) dup2(devnull, STDOUT_FILENO);
        if (devnull != STDERR_FILENO) dup2(devnull, STDERR_FILENO);
        if (devnull > STDERR_FILENO && devnull != keep_fd) close(devnull);
    } else {
        close(STDIN_FILENO);
        close(STDOUT_FILENO);
        close(STDERR_FILENO);
    }
    for (;;) {
        DIR *d = opendir("/proc/self/fd");
        if (!d) {
            long max_fd = sysconf(_SC_OPEN_MAX);
            if (max_fd < 0 || max_fd > 4096) max_fd = 4096;
            for (int fd = 3; fd < (int)max_fd; ++fd) {
                if (fd != keep_fd) close(fd);
            }
            return;
        }
        int dfd = dirfd(d);
        int to_close[128];
        int n_close = 0;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL && n_close < 128) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
            int fd = atoi(ent->d_name);
            if (fd > STDERR_FILENO && fd != keep_fd && fd != dfd) {
                to_close[n_close++] = fd;
            }
        }
        closedir(d);
        if (n_close == 0) break;
        for (int i = 0; i < n_close; ++i) close(to_close[i]);
    }
}

static void pgid_reaper_start(PgidReaper *r, pid_t target_pgid) {
    r->reaper_pid = -1;
    r->ctrl_write_fd = -1;
    if (target_pgid <= 0) return;

    int pfd[2];
    if (pipe(pfd) != 0) return;
    fcntl(pfd[0], F_SETFD, FD_CLOEXEC);
    fcntl(pfd[1], F_SETFD, FD_CLOEXEC);

    fflush(stdout);
    fflush(stderr);
    pid_t rpid = fork();
    if (rpid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return;
    }
    if (rpid == 0) {
        setpgid(0, 0);
        signal(SIGINT, SIG_IGN);
        signal(SIGTERM, SIG_IGN);
        signal(SIGHUP, SIG_IGN);
        signal(SIGPIPE, SIG_IGN);
        close(pfd[1]);
        int read_fd = pfd[0];
        if (read_fd <= STDERR_FILENO) {
            int nfd = fcntl(read_fd, F_DUPFD_CLOEXEC, 3);
            if (nfd >= 0) {
                close(read_fd);
                read_fd = nfd;
            }
        }
        close_reaper_inherited_fds(read_fd);
        char cmd = 0;
        ssize_t nr;
        while ((nr = read(read_fd, &cmd, 1)) < 0 && errno == EINTR) {}
        close(read_fd);
        if (nr == 1 && cmd == 'K') {
            _exit(0);
        }
        kill(-target_pgid, SIGTERM);
        kill(target_pgid, SIGTERM);
        for (int i = 0; i < 25; ++i) {
            if (kill(-target_pgid, 0) < 0 && errno == ESRCH &&
                kill(target_pgid, 0) < 0 && errno == ESRCH) {
                _exit(0);
            }
            struct timespec ts = {0, 20000000L}; /* 20 ms */
            nanosleep(&ts, NULL);
        }
        kill(-target_pgid, SIGKILL);
        kill(target_pgid, SIGKILL);
        _exit(0);
    }
    setpgid(rpid, rpid);
    close(pfd[0]);
    r->reaper_pid = rpid;
    r->ctrl_write_fd = pfd[1];
}

static void pgid_reaper_disarm(PgidReaper *r) {
    if (!r) return;
    if (r->ctrl_write_fd >= 0) {
        char k = 'K';
        ssize_t w = write(r->ctrl_write_fd, &k, 1);
        (void)w;
        close(r->ctrl_write_fd);
        r->ctrl_write_fd = -1;
    }
    if (r->reaper_pid > 0) {
        int st = 0;
        while (waitpid(r->reaper_pid, &st, 0) < 0 && errno == EINTR) {}
        r->reaper_pid = -1;
    }
}

/*
 * Bypass-path exec helper for `cerno tail --pid`: when `watch_pid` is an
 * inherited direct child (shell `exec`-optimized final command), fork the
 * target command instead of replacing this process in-place so the parent can
 * reap `watch_pid` with WNOHANG and GNU `tail --pid` will not deadlock on a zombie.
 */
static int cerno_bypass_exec_reaping_pid(char **exec_argv, pid_t watch_pid) {
    if (watch_pid > 0) {
        siginfo_t si;
        memset(&si, 0, sizeof(si));
        if (!(waitid(P_PID, (id_t)watch_pid, &si, WEXITED | WNOHANG | WNOWAIT) < 0 && errno == ECHILD)) {
            pid_t orig_ppid = getpid();
            pid_t tp = fork();
            if (tp < 0) {
                /* Cannot fork reaper; enable kernel SIGCHLD auto-reap (persists across execve)
                 * and reap any already-exited zombie so GNU tail streams live without deadlocking. */
                fprintf(stderr, "cerno: warning: fork failed for --pid %d (%s); falling back to SIGCHLD auto-reap\n",
                        (int)watch_pid, strerror(errno));
                signal(SIGCHLD, SIG_IGN);
                while (waitpid(watch_pid, NULL, WNOHANG) < 0 && errno == EINTR) {}
            } else if (tp == 0) {
#ifdef __linux__
                prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
                if (getppid() != orig_ppid) _exit(128 + SIGTERM);
                execvp(exec_argv[0], exec_argv);
                perror("cerno-exec: execvp");
                _exit(127);
            }
            if (tp > 0) {
                int wstatus = 0;
                for (;;) {
                    if (watch_pid > 0 && watch_pid != tp) {
                        pid_t r = waitpid(watch_pid, NULL, WNOHANG);
                        if (r > 0 || (r < 0 && errno == ECHILD)) watch_pid = 0;
                    }
                    pid_t wr = waitpid(tp, &wstatus, watch_pid > 0 ? WNOHANG : 0);
                    if (wr == tp) {
                        if (WIFEXITED(wstatus)) return WEXITSTATUS(wstatus);
                        if (WIFSIGNALED(wstatus)) return 128 + WTERMSIG(wstatus);
                        return 1;
                    }
                    if (wr < 0 && errno != EINTR) return 1;
                    if (watch_pid > 0) {
                        struct timespec ts = {0, 50000000L}; /* 50 ms */
                        nanosleep(&ts, NULL);
                    }
                }
            }
        }
    }
    execvp(exec_argv[0], exec_argv);
    perror("cerno-exec: execvp");
    return 127;
}

/*
 * Bounded foreground drain of unread stdout/stderr pipe bytes into `tee_fd`
 * after an exited watch child is reaped on suspicion. Drains buffered bytes to
 * EOF synchronously (avoiding a --log race) and leaves any still-open pipe(s)
 * (e.g. held by a surviving grandchild) open for `spawn_keepalive_pipe_drainer`.
 */
static void cerno_drain_reaped_pipes_bounded(int *fd0, int *fd1, int tee_fd, int max_ms) {
    if ((!fd0 || *fd0 < 0) && (!fd1 || *fd1 < 0)) return;
    double deadline_ns = now_ns() + (double)max_ms * 1e6;
    uint8_t buf[16384];
    for (;;) {
        struct pollfd pfds[2];
        int map[2];
        nfds_t nf = 0;
        if (fd0 && *fd0 >= 0) { pfds[nf].fd = *fd0; pfds[nf].events = POLLIN; pfds[nf].revents = 0; map[nf++] = 0; }
        if (fd1 && *fd1 >= 0) { pfds[nf].fd = *fd1; pfds[nf].events = POLLIN; pfds[nf].revents = 0; map[nf++] = 1; }
        if (nf == 0) break;
        double rem_ms = (deadline_ns - now_ns()) / 1e6;
        if (rem_ms <= 0.0) break;
        int wait_ms = (rem_ms > 20.0) ? 20 : (int)rem_ms;
        if (wait_ms < 1) wait_ms = 1;
        int pr = poll(pfds, nf, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) break;
        for (nfds_t i = 0; i < nf; ++i) {
            if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            int *fp = (map[i] == 0) ? fd0 : fd1;
            ssize_t nr = read(*fp, buf, sizeof(buf));
            if (nr > 0) {
                if (tee_fd >= 0) write_all_fd(tee_fd, buf, (size_t)nr);
            } else if (nr == 0 || (nr < 0 && errno != EINTR && errno != EAGAIN)) {
                close(*fp);
                *fp = -1;
            }
        }
    }
}

