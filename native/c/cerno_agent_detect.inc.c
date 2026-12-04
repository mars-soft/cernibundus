/*
 * Transparent shell wrapper gating: detect AI agent ancestry from /proc and
 * resolve the real underlying bash/sh binary without risking recursion or
 * breaking direct human terminals.
 */
#if defined(__linux__) && defined(__GNUC__)
#include <sys/auxv.h>
#endif

static void cerno_normalize_proc_name(const char *raw, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!raw || !raw[0]) return;
    const char *base = strrchr(raw, '/');
    base = base ? (base + 1) : raw;
    size_t len = strlen(base);
    while (len > 0 && (base[len - 1] == '\n' || base[len - 1] == '\r' || base[len - 1] == ' ')) len--;
    if (len >= 10 && memcmp(base + len - 10, " (deleted)", 10) == 0) len -= 10;
    if (len >= cap) len = cap - 1;
    for (size_t i = 0; i < len; ++i) {
        out[i] = (char)tolower((unsigned char)base[i]);
    }
    out[len] = '\0';
}

static int cerno_is_privileged_proc(void) {
    if (geteuid() == 0 || getuid() != geteuid() || getgid() != getegid()) return 1;
#if defined(__linux__) && defined(AT_SECURE)
    if (getauxval(AT_SECURE) != 0) return 1;
#endif
    return 0;
}

static int cerno_exe_is_system_bash(void) {
    char exe_raw[512];
    ssize_t n = readlink("/proc/self/exe", exe_raw, sizeof(exe_raw) - 1);
    if (n <= 0) return -1; /* /proc unavailable (e.g. chroot/bwrap): fail safe as system bash */
    exe_raw[n] = '\0';
    return (strcmp(exe_raw, "/usr/bin/bash") == 0 || strcmp(exe_raw, "/bin/bash") == 0 ||
            strcmp(exe_raw, "/usr/bin/bash (deleted)") == 0 || strcmp(exe_raw, "/bin/bash (deleted)") == 0) ? 1 : 0;
}

static int cerno_exe_is_bash_wrapper(void) {
    char exe_raw[512], exe_name[128];
    ssize_t n = readlink("/proc/self/exe", exe_raw, sizeof(exe_raw) - 1);
    if (n <= 0) return -1; /* /proc unavailable */
    exe_raw[n] = '\0';
    cerno_normalize_proc_name(exe_raw, exe_name, sizeof(exe_name));
    return (strcmp(exe_name, "bash") == 0) ? 1 : 0;
}

static int cerno_path_is_self_exe(const char *cand) {
    if (!cand || !cand[0]) return 0;
    struct stat st_self, st_cand;
    if (stat("/proc/self/exe", &st_self) != 0) return 0;
    if (stat(cand, &st_cand) != 0) return 0;
    if (st_self.st_dev == st_cand.st_dev && st_self.st_ino == st_cand.st_ino) return 1;
    /* Also detect byte-identical copies (same size & prefix/full compare) to prevent copy ping-pong */
    if (st_self.st_size == st_cand.st_size && st_self.st_size > 0 && st_self.st_size < 4 * 1024 * 1024) {
        int fd1 = open("/proc/self/exe", O_RDONLY);
        int fd2 = open(cand, O_RDONLY);
        if (fd1 >= 0 && fd2 >= 0) {
            unsigned char b1[4096], b2[4096];
            int same = 1;
            for (;;) {
                ssize_t n1 = read(fd1, b1, sizeof(b1));
                ssize_t n2 = read(fd2, b2, sizeof(b2));
                if (n1 != n2) { same = 0; break; }
                if (n1 <= 0) break;
                if (memcmp(b1, b2, (size_t)n1) != 0) { same = 0; break; }
            }
            close(fd1);
            close(fd2);
            if (same) return 1;
        } else {
            if (fd1 >= 0) close(fd1);
            if (fd2 >= 0) close(fd2);
        }
    }
    return 0;
}

static int g_cerno_strict_real_shell = 0;

static const char *cerno_resolve_real_shell(int is_sh) {
    /* Security: NEVER honor CERNO_REAL_SHELL when privileged (root/setuid/setgid/AT_SECURE),
     * when installed as system /usr/bin/bash (or when /proc is unavailable), or when invoked
     * via strict system-bash delegation (`cerno-bash-delegate`). */
    int sys_bash = cerno_exe_is_system_bash();
    if (!cerno_is_privileged_proc() && sys_bash == 0 && !g_cerno_strict_real_shell) {
        const char *env_sh = getenv("CERNO_REAL_SHELL");
        if (env_sh && env_sh[0] && access(env_sh, X_OK) == 0 && !cerno_path_is_self_exe(env_sh)) {
            return env_sh;
        }
    }
    static const char *const sh_cands[] = {
        "/usr/libexec/cerno-real/sh",
        "/bin/sh.real",
        "/usr/bin/sh",
        "/bin/sh",
    };
    static const char *const bash_cands[] = {
        "/usr/libexec/cerno-real/bash",
        "/bin/bash.real",
        "/usr/bin/bash",
        "/bin/bash",
    };
    const char *const *cands = is_sh ? sh_cands : bash_cands;
    size_t n_cands = is_sh ? (sizeof(sh_cands) / sizeof(sh_cands[0]))
                           : (sizeof(bash_cands) / sizeof(bash_cands[0]));
    for (size_t i = 0; i < n_cands; ++i) {
        if (access(cands[i], X_OK) == 0 && !cerno_path_is_self_exe(cands[i])) {
            return cands[i];
        }
    }
    return NULL;
}

static uint64_t cerno_hash_shell_args(char **argv) {
    uint64_t h = FNV64_OFFSET;
    if (!argv || !argv[0]) return h;
    for (int i = 1; argv[i] != NULL; ++i) {
        const unsigned char *p = (const unsigned char *)argv[i];
        for (; *p; ++p) {
            h ^= (uint64_t)(*p);
            h *= FNV64_PRIME;
        }
        h ^= 0xffu;
        h *= FNV64_PRIME;
    }
    return h;
}

static int cerno_exec_real_shell(int is_sh, char **argv) {
    pid_t self_pid = getpid();
    uint64_t args_hash = cerno_hash_shell_args(argv);
    int depth = 0;
    int pid_depth = 0;
    const char *depth_env = getenv("_CERNO_WRAP_DEPTH");
    if (depth_env && depth_env[0]) {
        const char *colon = strchr(depth_env, ':');
        if (colon && colon > depth_env && colon[1] != '\0') {
            char *end1 = NULL, *end2 = NULL;
            long env_pid = strtol(depth_env, &end1, 10);
            long env_cnt = strtol(colon + 1, &end2, 10);
            if (end1 == colon && end2 != colon + 1 && env_pid == (long)self_pid) {
                if (*end2 == '\0') {
                    if (env_cnt < 0 || env_cnt > 3) depth = 3;
                    else depth = (int)env_cnt;
                } else if (*end2 == ':' && isxdigit((unsigned char)end2[1])) {
                    const char *hstr = end2 + 1;
                    size_t hlen = 0;
                    while (isxdigit((unsigned char)hstr[hlen]) && hlen <= 16) hlen++;
                    if (hlen > 0 && hlen <= 16 && (hstr[hlen] == '\0' || hstr[hlen] == ':')) {
                        char hbuf[20];
                        memcpy(hbuf, hstr, hlen);
                        hbuf[hlen] = '\0';
                        char *end3 = NULL;
                        errno = 0;
                        unsigned long long env_hash = strtoull(hbuf, &end3, 16);
                        int hash_ok = (errno == 0 && end3 == hbuf + hlen);
                        int pid_ok = 1;
                        long env_pcnt = 0;
                        if (hstr[hlen] == ':') {
                            const char *pstr = hstr + hlen + 1;
                            if (!isdigit((unsigned char)pstr[0])) {
                                pid_ok = 0;
                            } else {
                                char *end4 = NULL;
                                errno = 0;
                                env_pcnt = strtol(pstr, &end4, 10);
                                if (errno != 0 || end4 == pstr || *end4 != '\0' || env_pcnt < 0) pid_ok = 0;
                            }
                        }
                        if (!hash_ok || !pid_ok || env_cnt < 0) {
                            depth = 3;
                        } else {
                            pid_depth = (env_pcnt > 32) ? 32 : (int)env_pcnt;
                            if ((uint64_t)env_hash == args_hash) depth = (env_cnt > 3) ? 3 : (int)env_cnt;
                            else depth = 0;
                        }
                    } else {
                        depth = 3;
                    }
                } else {
                    depth = 3;
                }
            }
        }
    }
    if (depth >= 3 || pid_depth >= 32) {
        fprintf(stderr, "cerno-bash: recursion depth exceeded resolving real shell; aborting\n");
        return 127;
    }
    const char *real_sh = cerno_resolve_real_shell(is_sh);
    if (!real_sh) {
        fprintf(stderr, "cerno-bash: real %s binary not found (expected /usr/libexec/cerno-real/bash)\n",
                is_sh ? "sh" : "bash");
        return 127;
    }
    char dbuf[80];
    snprintf(dbuf, sizeof(dbuf), "%ld:%d:%016llx:%d",
             (long)self_pid, depth + 1, (unsigned long long)args_hash, pid_depth + 1);
    setenv("_CERNO_WRAP_DEPTH", dbuf, 1);
    execv(real_sh, argv);
    fprintf(stderr, "cerno-bash: execv(%s): %s\n", real_sh, strerror(errno));
    return 127;
}

static char g_extra_agent_names[64][64];
static int g_extra_agent_count = -1;

static int cerno_open_user_agent_conf_fd(void);

static void cerno_parse_extra_agent_conf_fd(int fd) {
    if (fd < 0) return;
    char buf[4096];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return;
    buf[n] = '\0';
    char *cur = buf;
    while (*cur && g_extra_agent_count < 64) {
        char *eol = strchr(cur, '\n');
        if (eol) *eol = '\0';
        while (*cur && isspace((unsigned char)*cur)) cur++;
        if (*cur && *cur != '#') {
            char norm[64];
            cerno_normalize_proc_name(cur, norm, sizeof(norm));
            if (norm[0]) {
                int dup = 0;
                for (int i = 0; i < g_extra_agent_count; ++i) {
                    if (strcmp(g_extra_agent_names[i], norm) == 0) { dup = 1; break; }
                }
                if (!dup) {
                    memcpy(g_extra_agent_names[g_extra_agent_count], norm, strlen(norm) + 1);
                    g_extra_agent_count++;
                }
            }
        }
        if (!eol) break;
        cur = eol + 1;
    }
}

static void cerno_load_extra_agent_conf_once(void) {
    if (g_extra_agent_count >= 0) return;
    g_extra_agent_count = 0;
    int sys_bash = cerno_exe_is_system_bash();
    int strict_sys = (sys_bash != 0 || g_cerno_strict_real_shell);
    const char *conf_path = NULL;
    if (!cerno_is_privileged_proc() && !strict_sys) {
        conf_path = getenv("CERNO_AGENT_PROCS_CONF");
    }
    if (!conf_path || !conf_path[0]) conf_path = "/etc/cerno/agent-procs.conf";
    int fd = open(conf_path, O_RDONLY | O_CLOEXEC);
    cerno_parse_extra_agent_conf_fd(fd);
    if (!cerno_is_privileged_proc() && strict_sys && sys_bash >= 0) {
        int ufd = cerno_open_user_agent_conf_fd();
        cerno_parse_extra_agent_conf_fd(ufd);
    }
}

static int cerno_is_exact_agent_name(const char *name) {
    if (!name || !name[0]) return 0;
    static const char *const exact[] = {
        "claude", "codex", "agy", "antigravity", "grok", "cursor", "cursor-server",
        "aider", "goose", "kitty-agent-launch", "claudex", "dscode", "muse",
        "windsurf", "open-interpreter", "copilot", "devin", "opencode", "kiro",
    };
    for (size_t i = 0; i < sizeof(exact) / sizeof(exact[0]); ++i) {
        if (strcmp(name, exact[i]) == 0) return 1;
    }
    cerno_load_extra_agent_conf_once();
    for (int i = 0; i < g_extra_agent_count; ++i) {
        if (strcmp(name, g_extra_agent_names[i]) == 0) return 1;
    }
    return 0;
}

static int cerno_is_known_agent_name(const char *name) {
    if (cerno_is_exact_agent_name(name)) return 1;
    if (!name || !name[0]) return 0;
    return (strncmp(name, "claude", 6) == 0 ||
            strncmp(name, "codex", 5) == 0 ||
            strncmp(name, "antigravity", 11) == 0 ||
            strncmp(name, "cursor", 6) == 0);
}

static int cerno_is_excluded_ancestor_name(const char *name) {
    if (!name || !name[0]) return 0;
    static const char *const excluded[] = {
        "cerno", "cernibundus_o1_s4", "cerno-exec", "cerno-sh",
        "cerno-bash-delegate",
        "cerno-monitor-guard", "cerno-post-hook", "cerno-acp-harness",
        "host_guard.py", "home-dev-install-guard.py", "tree-guard.sh",
        "ship-queue.sh", "codex-notify", "session-worktree.py", "antigravity-hook.sh",
        "exp-cli-guard.py", "exp-config-guard.py", "exp-deploy-guard.py",
        "hg_ports.py", "release-guard.py",
    };
    for (size_t i = 0; i < sizeof(excluded) / sizeof(excluded[0]); ++i) {
        if (strcmp(name, excluded[i]) == 0) return 1;
    }
    return 0;
}

static int cerno_is_script_runtime(const char *name) {
    return (strcmp(name, "node") == 0 || strcmp(name, "python") == 0 ||
            strcmp(name, "python3") == 0 || strcmp(name, "bun") == 0 ||
            strncmp(name, "python3.", 8) == 0);
}

static pid_t cerno_read_ppid(pid_t pid) {
    char path[64], buf[512];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    char *rp = strrchr(buf, ')');
    if (!rp || rp[1] != ' ') return 0;
    char *p = rp + 2;
    while (*p && *p != ' ') p++;
    while (*p == ' ') p++;
    long ppid = strtol(p, NULL, 10);
    return (ppid > 1) ? (pid_t)ppid : 0;
}

/*
 * /proc ancestry agent detector:
 *   1 if called from an agent process (and NOT inside an intervening hook/guard/cerno),
 *   0 if called from a direct user terminal, system service, or excluded guard/hook/cerno wrapper.
 * Nearest ancestor wins. Script runtime cmdline args use exact-name match (never prefix match)
 * and plain bash/sh/dash ancestors are NOT cmdline-scanned for agent names, preventing false
 * positives on human commands like `bash ./codex-setup.sh`.
 */
static int cerno_is_agent_process(void) {
    struct stat st_self;
    int have_self_stat = (stat("/proc/self/exe", &st_self) == 0);

    pid_t pid = cerno_read_ppid(getpid());
    for (int hop = 0; hop < 64 && pid > 1; ++hop) {
        char path[64], exe_raw[512], comm_raw[128], exe_name[128], comm_name[128];
        exe_name[0] = '\0';
        comm_name[0] = '\0';

        snprintf(path, sizeof(path), "/proc/%d/exe", (int)pid);
        if (have_self_stat) {
            struct stat st_anc;
            if (stat(path, &st_anc) == 0 &&
                st_anc.st_dev == st_self.st_dev && st_anc.st_ino == st_self.st_ino) {
                return 0;
            }
        }
        ssize_t en = readlink(path, exe_raw, sizeof(exe_raw) - 1);
        if (en > 0) {
            exe_raw[en] = '\0';
            cerno_normalize_proc_name(exe_raw, exe_name, sizeof(exe_name));
        }

        snprintf(path, sizeof(path), "/proc/%d/comm", (int)pid);
        int cfd = open(path, O_RDONLY);
        if (cfd >= 0) {
            ssize_t cn = read(cfd, comm_raw, sizeof(comm_raw) - 1);
            close(cfd);
            if (cn > 0) {
                comm_raw[cn] = '\0';
                cerno_normalize_proc_name(comm_raw, comm_name, sizeof(comm_name));
            }
        }

        if (cerno_is_excluded_ancestor_name(exe_name) || cerno_is_excluded_ancestor_name(comm_name)) {
            return 0;
        }
        if (cerno_is_known_agent_name(exe_name) || cerno_is_known_agent_name(comm_name)) {
            return 1;
        }

        int is_runtime = cerno_is_script_runtime(exe_name) || cerno_is_script_runtime(comm_name);
        int is_shell_anc = (strcmp(exe_name, "bash") == 0 || strcmp(exe_name, "sh") == 0 ||
                            strcmp(exe_name, "dash") == 0);
        if ((!exe_name[0] && !comm_name[0]) || is_runtime || is_shell_anc) {
            snprintf(path, sizeof(path), "/proc/%d/cmdline", (int)pid);
            int lfd = open(path, O_RDONLY);
            if (lfd >= 0) {
                char cl[2048];
                ssize_t ln = read(lfd, cl, sizeof(cl) - 1);
                close(lfd);
                if (ln > 0) {
                    cl[ln] = '\0';
                    size_t pos = 0;
                    int arg_i = 0;
                    while (pos < (size_t)ln && arg_i < 8) {
                        const char *arg = cl + pos;
                        size_t alen = strlen(arg);
                        if (alen > 0) {
                            char aname[128];
                            cerno_normalize_proc_name(arg, aname, sizeof(aname));
                            if (cerno_is_excluded_ancestor_name(aname)) return 0;
                            /* Only script runtimes (node/python/bun) or unreadable exe/comm check agent args,
                             * using exact match. Shell ancestors only check exclusions. */
                            if (!is_shell_anc && cerno_is_exact_agent_name(aname)) return 1;
                        }
                        pos += alen + 1;
                        arg_i++;
                    }
                }
            }
        }
        pid = cerno_read_ppid(pid);
    }

    static const char *const agent_env_keys[] = {
        "CLAUDECODE", "CLAUDE_CODE", "ANTIGRAVITY_AGENT", "CODEX_SANDBOX", "CURSOR_TRACE_ID",
    };
    for (size_t i = 0; i < sizeof(agent_env_keys) / sizeof(agent_env_keys[0]); ++i) {
        const char *v = getenv(agent_env_keys[i]);
        if (v && v[0]) return 1;
    }

    int cgfd = open("/proc/self/cgroup", O_RDONLY);
    if (cgfd >= 0) {
        char cg[1024];
        ssize_t cn = read(cgfd, cg, sizeof(cg) - 1);
        close(cgfd);
        if (cn > 0) {
            cg[cn] = '\0';
            if (strstr(cg, "agent-") != NULL) return 1;
        }
    }
    return 0;
}

