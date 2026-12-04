/* FD/JSON helpers, portable model path resolver, MCP launcher, and /proc tree inspection. */

static void write_all_fd(int fd, const void *buf, size_t count) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = count;
    while (rem > 0) {
        ssize_t nw = write(fd, p, rem);
        if (nw > 0) {
            p += nw;
            rem -= (size_t)nw;
        } else if (nw < 0 && errno == EINTR) {
            continue;
        } else if (nw < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd wpfd = {fd, POLLOUT, 0};
            if (poll(&wpfd, 1, 50) <= 0) break;
            continue;
        } else {
            break;
        }
    }
}

static void json_escape_into(char *dst, size_t dst_cap, const char *src, size_t max_src) {
    static const char hex[] = "0123456789abcdef";
    size_t j = 0;
    size_t i = 0;
    while (src[i] && i < max_src && j + 7 < dst_cap) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            dst[j++] = '\\';
            dst[j++] = (char)c;
            i++;
        } else if (c == '\n') {
            dst[j++] = '\\';
            dst[j++] = 'n';
            i++;
        } else if (c == '\r') {
            dst[j++] = '\\';
            dst[j++] = 'r';
            i++;
        } else if (c == '\t') {
            dst[j++] = '\\';
            dst[j++] = 't';
            i++;
        } else if (c < 32 || c == 127) {
            dst[j++] = '\\';
            dst[j++] = 'u';
            dst[j++] = '0';
            dst[j++] = '0';
            dst[j++] = hex[(c >> 4) & 0xf];
            dst[j++] = hex[c & 0xf];
            i++;
        } else if (c < 0x80) {
            dst[j++] = (char)c;
            i++;
        } else {
            /* Validate UTF-8 sequence; hex-escape invalid high bytes */
            int seq_len = 0;
            if ((c & 0xE0) == 0xC0 && c >= 0xC2) seq_len = 2;
            else if ((c & 0xF0) == 0xE0) seq_len = 3;
            else if ((c & 0xF8) == 0xF0 && c <= 0xF4) seq_len = 4;

            int valid = (seq_len > 0 && i + (size_t)seq_len <= max_src && j + (size_t)seq_len + 1 < dst_cap);
            for (int k = 1; valid && k < seq_len; ++k) {
                unsigned char ck = (unsigned char)src[i + (size_t)k];
                if ((ck & 0xC0) != 0x80) valid = 0;
            }
            if (valid && seq_len == 3) {
                unsigned char c1 = (unsigned char)src[i + 1];
                if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) valid = 0;
            } else if (valid && seq_len == 4) {
                unsigned char c1 = (unsigned char)src[i + 1];
                if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) valid = 0;
            }
            if (valid) {
                for (int k = 0; k < seq_len; ++k) dst[j++] = src[i++];
            } else {
                dst[j++] = '\\';
                dst[j++] = 'u';
                dst[j++] = '0';
                dst[j++] = '0';
                dst[j++] = hex[(c >> 4) & 0xf];
                dst[j++] = hex[c & 0xf];
                i++;
            }
        }
    }
    dst[j] = '\0';
}

static int resolve_exe_dir(char *out, size_t out_cap) {
    ssize_t n = readlink("/proc/self/exe", out, out_cap - 1);
    if (n <= 0 || (size_t)n >= out_cap) return 0;
    out[n] = '\0';
    char *slash = strrchr(out, '/');
    if (!slash) return 0;
    *slash = '\0';
    return 1;
}

static const char *resolve_default_model_path(void) {
    static char resolved[1024];
    char self_exe[768];
    ssize_t exe_n = readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1);
    int is_system_bash = 0;
    if (exe_n > 0) {
        self_exe[exe_n] = '\0';
        is_system_bash = (strcmp(self_exe, "/usr/bin/bash") == 0 || strcmp(self_exe, "/bin/bash") == 0);
    }

    /* When installed as system /usr/bin/bash, load strictly from root-owned /etc/cerno/
     * (never user-writable XDG_DATA_HOME, ~/.local, or relative CWD models/). */
    if (is_system_bash) {
        return "/etc/cerno/cernibundus_ssm.int8.cerno";
    }

    char exe_dir[768];
    int has_exe_dir = resolve_exe_dir(exe_dir, sizeof(exe_dir));

    const char *env_p = getenv("CERNO_MODEL_PATH");
    if (env_p && env_p[0] && access(env_p, R_OK) == 0) return env_p;
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0]) {
        snprintf(resolved, sizeof(resolved), "%s/cerno/models/cernibundus_ssm.int8.cerno", xdg);
        if (access(resolved, R_OK) == 0) return resolved;
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(resolved, sizeof(resolved), "%s/.local/share/cerno/models/cernibundus_ssm.int8.cerno", home);
        if (access(resolved, R_OK) == 0) return resolved;
    }
    if (has_exe_dir) {
        static const char *const rels[] = {
            "../share/cerno/models/cernibundus_ssm.int8.cerno",
            "../../models/cernibundus_ssm.int8.cerno",
            "../../runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno",
            "cernibundus_ssm.int8.cerno",
        };
        for (size_t i = 0; i < sizeof(rels) / sizeof(rels[0]); ++i) {
            snprintf(resolved, sizeof(resolved), "%s/%s", exe_dir, rels[i]);
            if (access(resolved, R_OK) == 0) return resolved;
        }
    }
    if (access("/etc/cerno/cernibundus_ssm.int8.cerno", R_OK) == 0) {
        return "/etc/cerno/cernibundus_ssm.int8.cerno";
    }
    if (access("models/cernibundus_ssm.int8.cerno", R_OK) == 0) {
        return "models/cernibundus_ssm.int8.cerno";
    }
    return "models/cernibundus_ssm.int8.cerno";
}

static void exec_cerno_mcp_server(void) {
    const char *mcp_env = getenv("CERNO_MCP_SCRIPT");
    if (mcp_env && mcp_env[0] && access(mcp_env, R_OK) == 0) {
        execlp("python3", "python3", mcp_env, (char *)NULL);
    }
    char exe_dir[768];
    char script_p[1024];
    if (resolve_exe_dir(exe_dir, sizeof(exe_dir))) {
        snprintf(script_p, sizeof(script_p), "%s/../../code/cerno_mcp.py", exe_dir);
        if (access(script_p, R_OK) == 0) {
            execlp("python3", "python3", script_p, (char *)NULL);
        }
        snprintf(script_p, sizeof(script_p), "%s/../share/cerno/cerno_mcp.py", exe_dir);
        if (access(script_p, R_OK) == 0) {
            execlp("python3", "python3", script_p, (char *)NULL);
        }
    }
    execlp("cerno-mcp", "cerno-mcp", (char *)NULL);
}

/*
 * Enumerate direct child processes across ALL threads in `/proc/<pid>/task/<tid>/children`
 * so multi-threaded runtimes (`go`, `cargo`, `bun`, `node`, `java`) spawning children from
 * non-main OS threads have 100% of their worker trees discovered.
 */
static int list_pid_children_all_threads(pid_t p, pid_t *out, int max_out) {
    if (p <= 0 || !out || max_out <= 0) return 0;
    int n_out = 0;
    char tdir_path[64];
    snprintf(tdir_path, sizeof(tdir_path), "/proc/%d/task", (int)p);
    DIR *td = opendir(tdir_path);
    if (!td) return 0;
    struct dirent *de;
    while ((de = readdir(td)) != NULL && n_out < max_out) {
        if (de->d_name[0] == '.') continue;
        char ch_path[320];
        snprintf(ch_path, sizeof(ch_path), "/proc/%d/task/%s/children", (int)p, de->d_name);
        int cfd = open(ch_path, O_RDONLY);
        if (cfd < 0) continue;
        char cbuf[4096];
        ssize_t cn = read(cfd, cbuf, sizeof(cbuf) - 1);
        close(cfd);
        if (cn <= 0) continue;
        cbuf[cn] = '\0';
        char *cur = cbuf;
        while (*cur && n_out < max_out) {
            while (*cur == ' ' || *cur == '\n') cur++;
            if (!*cur) break;
            char *end = NULL;
            long cpid = strtol(cur, &end, 10);
            if (end == cur) break;
            if (cpid > 0) {
                pid_t cp = (pid_t)cpid;
                int dup = 0;
                for (int i = 0; i < n_out; ++i) {
                    if (out[i] == cp) { dup = 1; break; }
                }
                if (!dup) out[n_out++] = cp;
            }
            cur = end;
        }
    }
    closedir(td);
    return n_out;
}

/* Operates on the caller's shared tree_pids snapshot (capped at 512 PIDs). */
static int is_pid_list_blocked_on_stdin(const pid_t *tree_pids, int n_tree) {
    int best = 0;
    for (int i = 0; i < n_tree; ++i) {
        pid_t p = tree_pids[i];
        if (p <= 0) continue;
        char sc_path[64];
        snprintf(sc_path, sizeof(sc_path), "/proc/%d/syscall", (int)p);
        int fd = open(sc_path, O_RDONLY);
        if (fd >= 0) {
            char buf[64];
            ssize_t n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
            if (n > 0) {
                buf[n] = '\0';
                if (strncmp(buf, "0 0x0 ", 6) == 0) {
                    return 2;
                }
                if (strncmp(buf, "23 ", 3) == 0 ||
                    strncmp(buf, "7 ", 2) == 0 ||
                    strncmp(buf, "270 ", 4) == 0 ||
                    strncmp(buf, "271 ", 4) == 0 ||
                    strncmp(buf, "232 ", 4) == 0 ||
                    strncmp(buf, "281 ", 4) == 0 ||
                    strncmp(buf, "441 ", 4) == 0) {
                    best = 1;
                }
            }
        }
        char wc_path[64];
        snprintf(wc_path, sizeof(wc_path), "/proc/%d/wchan", (int)p);
        int wfd = open(wc_path, O_RDONLY);
        if (wfd >= 0) {
            char wbuf[64];
            ssize_t wn = read(wfd, wbuf, sizeof(wbuf) - 1);
            close(wfd);
            if (wn > 0) {
                wbuf[wn] = '\0';
                if (strstr(wbuf, "tty_read") != NULL) {
                    return 2;
                }
                if (strstr(wbuf, "pipe_read") != NULL ||
                    strstr(wbuf, "wait_woken") != NULL ||
                    strstr(wbuf, "do_select") != NULL ||
                    strstr(wbuf, "do_sys_poll") != NULL ||
                    strstr(wbuf, "ep_poll") != NULL) {
                    if (best < 1) best = 1;
                }
            }
        }
    }
    return best;
}

/*
 * Check whether any process in `tree_pids` is blocked on fd 0 AND that fd 0 refers to
 * the exact outer stdin pipe/TTY `(outer_dev, outer_ino)` passed by cerno (so internal
 * shell pipelines like `slow_producer | consumer` never false-positive).
 * Returns 2 for direct read(0) / tty_read, 1 for poll/select/epoll_wait, 0 otherwise.
 */
static int is_pid_list_blocked_on_outer_stdin(const pid_t *tree_pids, int n_tree, dev_t outer_dev, ino_t outer_ino) {
    int best = 0;
    for (int i = 0; i < n_tree; ++i) {
        pid_t p = tree_pids[i];
        if (p <= 0) continue;
        int fd0_matches = 0;
        char fd0_path[64];
        snprintf(fd0_path, sizeof(fd0_path), "/proc/%d/fd/0", (int)p);
        struct stat st0;
        if (stat(fd0_path, &st0) == 0) {
            if (outer_ino != 0) {
                fd0_matches = (st0.st_dev == outer_dev && st0.st_ino == outer_ino);
            } else {
                char lnk[128];
                ssize_t ln = readlink(fd0_path, lnk, sizeof(lnk) - 1);
                if (ln > 0) {
                    lnk[ln] = '\0';
                    fd0_matches = (strncmp(lnk, "/dev/pts/", 9) == 0 || strcmp(lnk, "/dev/tty") == 0);
                }
            }
        }
        if (!fd0_matches) continue;
        char sc_path[64];
        snprintf(sc_path, sizeof(sc_path), "/proc/%d/syscall", (int)p);
        int fd = open(sc_path, O_RDONLY);
        if (fd >= 0) {
            char buf[64];
            ssize_t n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
            if (n > 0) {
                buf[n] = '\0';
                if (strncmp(buf, "0 0x0 ", 6) == 0) return 2;
                if (strncmp(buf, "23 ", 3) == 0 || strncmp(buf, "7 ", 2) == 0 ||
                    strncmp(buf, "270 ", 4) == 0 || strncmp(buf, "271 ", 4) == 0 ||
                    strncmp(buf, "232 ", 4) == 0 || strncmp(buf, "281 ", 4) == 0 ||
                    strncmp(buf, "441 ", 4) == 0) {
                    best = 1;
                }
            }
        }
        char wc_path[64];
        snprintf(wc_path, sizeof(wc_path), "/proc/%d/wchan", (int)p);
        int wfd = open(wc_path, O_RDONLY);
        if (wfd >= 0) {
            char wbuf[64];
            ssize_t wn = read(wfd, wbuf, sizeof(wbuf) - 1);
            close(wfd);
            if (wn > 0) {
                wbuf[wn] = '\0';
                if (strstr(wbuf, "tty_read") != NULL) return 2;
                if (strstr(wbuf, "pipe_read") != NULL && best < 1) best = 1;
            }
        }
    }
    return best;
}

/*
 * Return 1 if `p` is an explicit supervising cerno invocation (`cerno
 * watch|tail|exec|acp-harness`, `--watch-cli`/`--tail-cli`/`--acp-harness`/
 * `--exec`, or `cerno-exec`/`cerno-sh`/`cerno-acp-harness`). Rejects `bash`/`sh`
 * and non-supervising subcommands (`cerno sift`, `telemetry`, `mcp`, etc.).
 */
static int cerno_pid_is_explicit_cerno(pid_t p) {
    static const char del_sfx[] = " (deleted)";
    const size_t del_len = sizeof(del_sfx) - 1;
    if (p <= 0) return 0;
    char exe_path[64];
    snprintf(exe_path, sizeof(exe_path), "/proc/%d/exe", (int)p);
    char target[512];
    ssize_t n = readlink(exe_path, target, sizeof(target) - 1);
    if (n <= 0) return 0;
    target[n] = '\0';
    size_t len = (size_t)n;
    if (len > del_len && strcmp(target + len - del_len, del_sfx) == 0) {
        target[len - del_len] = '\0';
    }
    const char *base = strrchr(target, '/');
    base = base ? (base + 1) : target;
    if (strcmp(base, "bash") == 0 || strcmp(base, "sh") == 0) return 0;
    if (strcmp(base, "cerno") != 0 &&
        strcmp(base, "cerno-exec") != 0 &&
        strcmp(base, "cerno-sh") != 0 &&
        strcmp(base, "cerno-acp-harness") != 0 &&
        strcmp(base, "cernibundus_o1_s4") != 0) {
        return 0;
    }
    char cmd_path[64];
    snprintf(cmd_path, sizeof(cmd_path), "/proc/%d/cmdline", (int)p);
    int cfd = open(cmd_path, O_RDONLY);
    if (cfd < 0) return 0;
    char cbuf[512];
    ssize_t cn = read(cfd, cbuf, sizeof(cbuf) - 1);
    close(cfd);
    if (cn <= 0) return 0;
    cbuf[cn] = '\0';
    const char *a0 = cbuf;
    size_t l0 = strlen(a0);
    const char *a0_base = strrchr(a0, '/');
    a0_base = a0_base ? (a0_base + 1) : a0;
    const char *a1 = ((ssize_t)(l0 + 1) < cn) ? (cbuf + l0 + 1) : NULL;
    const char *a2 = NULL;
    if (a1) {
        size_t l1 = strlen(a1);
        if ((ssize_t)(l0 + 1 + l1 + 1) < cn) a2 = a1 + l1 + 1;
    }
    if (strcmp(base, "cerno-acp-harness") == 0 || strcmp(a0_base, "cerno-acp-harness") == 0) {
        return 1;
    }
    if (strcmp(base, "cerno-exec") == 0 || strcmp(base, "cerno-sh") == 0 ||
        strcmp(a0_base, "cerno-exec") == 0 || strcmp(a0_base, "cerno-sh") == 0) {
        return (a1 && a1[0] && strcmp(a1, "--version") != 0) ? 1 : 0;
    }
    if (a1 && (strcmp(a1, "watch") == 0 || strcmp(a1, "--watch-cli") == 0 ||
               strcmp(a1, "tail") == 0 || strcmp(a1, "--tail-cli") == 0 ||
               strcmp(a1, "exec") == 0 || strcmp(a1, "--exec") == 0 ||
               strcmp(a1, "acp-harness") == 0 || strcmp(a1, "--acp-harness") == 0)) {
        return 1;
    }
    return (a2 && strcmp(a2, "--exec") == 0) ? 1 : 0;
}

static int cerno_pid_is_shell(pid_t p) {
    if (p <= 0) return 0;
    char exe_path[64];
    snprintf(exe_path, sizeof(exe_path), "/proc/%d/exe", (int)p);
    char target[512];
    ssize_t n = readlink(exe_path, target, sizeof(target) - 1);
    if (n <= 0) return 0;
    target[n] = '\0';
    const char *base = strrchr(target, '/');
    base = base ? (base + 1) : target;
    return (strcmp(base, "bash") == 0 || strcmp(base, "sh") == 0 ||
            strcmp(base, "dash") == 0 || strcmp(base, "zsh") == 0);
}

static int cerno_pid_is_waiting_for_child(pid_t p) {
    if (p <= 0) return 0;
    char wchan_path[64];
    snprintf(wchan_path, sizeof(wchan_path), "/proc/%d/wchan", (int)p);
    int fd = open(wchan_path, O_RDONLY);
    if (fd < 0) return 0;
    char buf[64];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) --n;
    buf[n] = '\0';
    char *dot = strchr(buf, '.');
    if (dot) *dot = '\0';
    return (strcmp(buf, "do_wait") == 0 ||
            strcmp(buf, "kernel_wait4") == 0 ||
            strcmp(buf, "kernel_waitid") == 0 ||
            strcmp(buf, "sigsuspend") == 0 ||
            strcmp(buf, "rt_sigsuspend") == 0);
}

/*
 * Follow the sole-child waiting shell spine from `root_pid` (up to 8 hops).
 * Defer ONLY when every non-`cerno` ancestor is a shell actively waiting on
 * its sole child (`do_wait` or `sigsuspend`, so zsh foreground waits and dash
 * `wait` still defer while command substitutions `$(cerno ...)` fail closed),
 * not running foreground builtins (`cerno ... & for ...; do printf ...; done`)
 * and not blocked on outer stdin (`cerno ... & read -r pw`).
 * Note: supervision deferral is advisory (not a sandbox security boundary).
 */
static int cerno_root_defers_to_explicit_cerno(pid_t root_pid, dev_t outer_dev, ino_t outer_ino) {
    pid_t cur = root_pid;
    for (int hop = 0; hop < 8 && cur > 0; ++hop) {
        if (cerno_pid_is_explicit_cerno(cur)) return 1;
        if (!cerno_pid_is_shell(cur)) return 0;
        if (!cerno_pid_is_waiting_for_child(cur)) return 0;
        if (is_pid_list_blocked_on_outer_stdin(&cur, 1, outer_dev, outer_ino) > 0) return 0;
        pid_t ch[2];
        int n_ch = list_pid_children_all_threads(cur, ch, 2);
        if (n_ch != 1) return 0;
        cur = ch[0];
    }
    return 0;
}

