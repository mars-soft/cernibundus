/* Fail-closed shell-command prelude scanner and `-c` wrapper decision (`cerno_should_wrap_shell`). */

static int cerno_starts_with_token(const char *s, const char *tok) {
    size_t tlen = strlen(tok);
    if (strncmp(s, tok, tlen) != 0) return 0;
    char next = s[tlen];
    return (next == '\0' || isspace((unsigned char)next) || next == ';' || next == '&' || next == '|');
}

static int cerno_is_unsafe_prelude_char(char c) {
    return (c == '(' || c == ')' || c == '`' || c == '\\' ||
            c == '<' || c == '>' || c == '{' || c == '}' || c == '[' || c == ']');
}

static int cerno_is_blocked_prelude_var(const char *name, size_t nlen) {
    static const char *const blocked[] = {
        "PS4", "PROMPT_COMMAND", "BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS", "IFS", "GLOBIGNORE"
    };
    for (size_t i = 0; i < sizeof(blocked) / sizeof(blocked[0]); ++i) {
        if (strlen(blocked[i]) == nlen && memcmp(name, blocked[i], nlen) == 0) return 1;
    }
    return 0;
}

static int cerno_check_safe_set_stmt(const char *s, const char *end) {
    const char *p = s + 3; /* after "set" */
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p >= end || *p == '#' || *p == ';' || *p == '\n' || *p == '&' || *p == '|') break;
        if (*p != '-' || p + 1 >= end || isspace((unsigned char)p[1])) return 0;
        p++;
        int expect_opt = 0;
        while (p < end && !isspace((unsigned char)*p) && *p != ';' && *p != '&' && *p != '|') {
            if (*p == 'e' || *p == 'u') { p++; }
            else if (*p == 'o' && (p + 1 >= end || isspace((unsigned char)p[1]))) { expect_opt = 1; p++; }
            else return 0;
        }
        if (expect_opt) {
            while (p < end && (*p == ' ' || *p == '\t')) p++;
            const char *opt = p;
            while (p < end && !isspace((unsigned char)*p) && *p != ';' && *p != '&' && *p != '|') p++;
            size_t olen = (size_t)(p - opt);
            if (!((olen == 8 && memcmp(opt, "pipefail", 8) == 0) ||
                  (olen == 7 && memcmp(opt, "errexit", 7) == 0) ||
                  (olen == 7 && memcmp(opt, "nounset", 7) == 0))) {
                return 0;
            }
        }
    }
    return 1;
}

static int cerno_check_safe_export_stmt(const char *s, const char *end) {
    const char *p = s + 6; /* after "export" */
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p >= end || *p == '#' || *p == ';' || *p == '\n' || *p == '&' || *p == '|') break;
        if (!(isalpha((unsigned char)*p) || *p == '_')) return 0;
        const char *name = p;
        while (p < end && (isalnum((unsigned char)*p) || *p == '_')) p++;
        if (cerno_is_blocked_prelude_var(name, (size_t)(p - name))) return 0;
        if (p < end && *p == '=') {
            p++;
            int sq = 0, dq = 0;
            while (p < end) {
                if (*p == '\'' && !dq) { sq = !sq; p++; }
                else if (*p == '"' && !sq) { dq = !dq; p++; }
                else if (!sq && !dq && (isspace((unsigned char)*p) || *p == ';' || *p == '&' || *p == '|')) break;
                else p++;
            }
            if (sq || dq) return 0;
        } else if (p < end && !isspace((unsigned char)*p) && *p != ';' && *p != '&' && *p != '|') {
            return 0;
        }
    }
    return 1;
}

static const char *cerno_skip_stmt_end(const char *p) {
    int sq = 0, dq = 0, prev_ws = 1;
    while (*p) {
        if (cerno_is_unsafe_prelude_char(*p)) return NULL;
        if (*p == '\'' && !dq) { sq = !sq; prev_ws = 0; p++; }
        else if (*p == '"' && !sq) { dq = !dq; prev_ws = 0; p++; }
        else if (!sq && *p == '$' && !(isalpha((unsigned char)p[1]) || p[1] == '_')) {
            return NULL;
        } else if (!sq && !dq) {
            if (*p == '#' && prev_ws) {
                while (*p && *p != '\n') p++;
                return (*p == '\n') ? p + 1 : NULL;
            }
            if (*p == ';' || *p == '\n') return p + 1;
            if ((p[0] == '&' && p[1] == '&') || (p[0] == '|' && p[1] == '|')) return p + 2;
            if (*p == '&' || *p == '|') return NULL;
            prev_ws = isspace((unsigned char)*p) ? 1 : 0;
            p++;
        } else {
            prev_ws = 0;
            p++;
        }
    }
    return NULL;
}

static const char *cerno_skip_leading_env_and_cd(const char *s) {
    static const char *const prelude_cmds[] = { "cd", "set", "export", "unset", "umask" };
    const char *orig = s;
    for (int iter = 0; iter < 32 && s && *s; ++iter) {
        while (*s && (isspace((unsigned char)*s) || *s == ';')) s++;
        if (*s == '#') {
            while (*s && *s != '\n') s++;
            if (*s == '\n') { s++; continue; }
            return orig;
        }
        int matched = 0;
        for (size_t i = 0; i < sizeof(prelude_cmds) / sizeof(prelude_cmds[0]); ++i) {
            if (cerno_starts_with_token(s, prelude_cmds[i])) {
                const char *next = cerno_skip_stmt_end(s);
                if (!next) return orig;
                if (i == 1 && !cerno_check_safe_set_stmt(s, next)) return orig;
                if (i == 2 && !cerno_check_safe_export_stmt(s, next)) return orig;
                s = next;
                matched = 1;
                break;
            }
        }
        if (matched) continue;
        const char *p = s;
        if (isalpha((unsigned char)*p) || *p == '_') {
            while (*p && (isalnum((unsigned char)*p) || *p == '_')) p++;
            if (*p == '=') {
                if (cerno_is_blocked_prelude_var(s, (size_t)(p - s))) return orig;
                p++;
                int sq = 0, dq = 0;
                while (*p) {
                    if (cerno_is_unsafe_prelude_char(*p)) return orig;
                    if (*p == '\'' && !dq) { sq = !sq; p++; }
                    else if (*p == '"' && !sq) { dq = !dq; p++; }
                    else if (!sq && *p == '$' && !(isalpha((unsigned char)p[1]) || p[1] == '_')) {
                        return orig;
                    } else if (!sq && !dq && (*p == '&' || *p == '|')) {
                        return orig;
                    } else if (!sq && !dq && (isspace((unsigned char)*p) || *p == ';')) {
                        break;
                    } else {
                        p++;
                    }
                }
                if (sq || dq) return orig;
                s = p;
                continue;
            }
        }
        break;
    }
    while (s && *s && (isspace((unsigned char)*s) || *s == ';')) s++;
    return (s && *s) ? s : orig;
}

static int cerno_cmd_should_bypass(const char *cmd, int allow_prelude) {
    if (!cmd || !cmd[0]) return 1;
    if (strstr(cmd, "CERNO_SHELL_BYPASS=1") != NULL || strstr(cmd, "CERNO_EXEC_ACTIVE=1") != NULL) {
        return 1;
    }
    /* T3 Code / Claude internal watchdogs and host-guard / hook scripts */
    static const char *const bypass_substrings[] = {
        "read -r _ <&4", "antigravity-hook.sh", "cerno-monitor-guard", "cerno-post-hook",
        "host_guard.py", "home-dev-install-guard.py", "tree-guard.sh", "codex-notify",
        "session-worktree.py", "exp-cli-guard.py", "exp-config-guard.py",
        "exp-deploy-guard.py", "hg_ports.py", "release-guard.py",
    };
    for (size_t i = 0; i < sizeof(bypass_substrings) / sizeof(bypass_substrings[0]); ++i) {
        if (strstr(cmd, bypass_substrings[i]) != NULL) return 1;
    }

    /* Unwrap Claude Code's `source .../shell-snapshots/... && eval '<actual>'` wrapper */
    const char *inner = cmd;
    const char *ev = strstr(cmd, "&& eval '");
    if (ev && strstr(cmd, "shell-snapshots") != NULL) {
        inner = ev + 9;
    }
    if (allow_prelude) inner = cerno_skip_leading_env_and_cd(inner);
    if (!inner || !inner[0]) return 0;

    const char *word_end = inner;
    while (*word_end && !isspace((unsigned char)*word_end) &&
           *word_end != ';' && *word_end != '&' && *word_end != '|' && *word_end != '\'' && *word_end != '"') {
        word_end++;
    }
    size_t wlen = (size_t)(word_end - inner);
    if (wlen > 0 && wlen < 256) {
        char wbuf[256], wnorm[128];
        memcpy(wbuf, inner, wlen);
        wbuf[wlen] = '\0';
        cerno_normalize_proc_name(wbuf, wnorm, sizeof(wnorm));
        if (strcmp(wnorm, "cerno") == 0 || strcmp(wnorm, "cerno-exec") == 0 ||
            strcmp(wnorm, "cerno-sh") == 0 || strcmp(wnorm, "cerno-acp-harness") == 0) {
            return 1;
        }
        if (strcmp(wnorm, "ship-queue") == 0 || strcmp(wnorm, "ship-queue.sh") == 0) {
            const char *rest = word_end;
            while (*rest && isspace((unsigned char)*rest)) rest++;
            if (cerno_starts_with_token(rest, "watch")) return 1;
        }
    }
    return 0;
}

static int cerno_is_allowed_set_opt(const char *opt) {
    if (!opt || !opt[0]) return 0;
    static const char *const allowed[] = {
        "allexport", "braceexpand", "errexit", "errtrace", "functrace",
        "hashall", "histexpand", "keyword", "monitor", "noclobber",
        "noglob", "notify", "nounset", "onecmd", "physical",
        "pipefail", "posix", "verbose", "xtrace",
    };
    for (size_t i = 0; i < sizeof(allowed) / sizeof(allowed[0]); ++i) {
        if (strcmp(opt, allowed[i]) == 0) return 1;
    }
    return 0;
}

static int cerno_is_allowed_shopt_opt(const char *opt) {
    if (!opt || !opt[0]) return 0;
    static const char *const allowed[] = {
        "dotglob", "expand_aliases", "extglob", "failglob", "globasciiranges",
        "globskipdots", "globstar", "inherit_errexit", "lastpipe",
        "nocaseglob", "nocasematch", "nullglob", "sourcepath", "xpg_echo",
    };
    for (size_t i = 0; i < sizeof(allowed) / sizeof(allowed[0]); ++i) {
        if (strcmp(opt, allowed[i]) == 0) return 1;
    }
    return 0;
}

static const char *cerno_extract_wrap_dash_c(int argc, char **argv, int *out_has_trace_flag) {
    if (out_has_trace_flag) *out_has_trace_flag = 0;
    if (argc <= 1 || !argv || !argv[0]) return NULL;
    if (argv[0][0] == '-') return NULL;        /* login shell (-bash / -sh) */
    if (cerno_is_privileged_proc()) return NULL; /* never wrap root / setuid / setgid */

    const char *active = getenv("CERNO_EXEC_ACTIVE");
    if (active && strcmp(active, "1") == 0) return NULL;
    const char *bypass = getenv("CERNO_SHELL_BYPASS");
    if (bypass && strcmp(bypass, "1") == 0) return NULL;
    if (!__builtin_cpu_supports("avx2")) return NULL;

    /* Parse Bash invocation options up to `--`, `-`, or the first non-option argument.
     * GNU Bash skips bare `+` as an empty option word and parses short flags even AFTER `-c`
     * (e.g. `bash -c -r 'cmd'`, `bash -c + -r 'cmd'`, `bash -c -l 'cmd'`, `bash -co xtrace 'cmd'`).
     * Use a strict fail-closed allowlist for both long and short invocation options so restricted,
     * login, interactive, stdin, dump, debugger, privileged, noexec, or unknown options bail out
     * directly to real GNU Bash before agent detection or user delegation. */
    const char *cmd_str = NULL;
    int saw_c = 0;
    int has_trace_flag = 0;
    int seen_short_opt = 0;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (!a) break;
        if (strcmp(a, "--") == 0 || strcmp(a, "-") == 0) {
            if (saw_c && i + 1 < argc) cmd_str = argv[i + 1];
            break;
        }
        if (strcmp(a, "+") == 0) {
            seen_short_opt = 1;
            continue;
        }
        if (a[0] != '-' && a[0] != '+') {
            if (saw_c) cmd_str = a;
            break;
        }
        if (a[0] == '-' && a[1] == '-') {
            if (seen_short_opt) return NULL;
            if (strcmp(a, "--rcfile") == 0 || strcmp(a, "--init-file") == 0) {
                if (i + 1 >= argc) return NULL;
                i++;
                continue;
            }
            if (strcmp(a, "--verbose") == 0) {
                has_trace_flag = 1;
                continue;
            }
            if (strcmp(a, "--norc") == 0 || strcmp(a, "--noprofile") == 0 ||
                strcmp(a, "--posix") == 0 || strcmp(a, "--noediting") == 0 ||
                strcmp(a, "--debug") == 0) {
                continue;
            }
            return NULL;
        }
        seen_short_opt = 1;
        int is_plus = (a[0] == '+');
        char opt_kinds[16];
        int opt_args_needed = 0;
        for (const char *f = a + 1; *f; ++f) {
            char ch = *f;
            if (!is_plus && ch == 'c') {
                saw_c = 1;
            } else if (ch == 'o' || ch == 'O') {
                if (opt_args_needed >= (int)sizeof(opt_kinds)) return NULL;
                opt_kinds[opt_args_needed++] = ch;
            } else if (ch == 'x' || ch == 'v') {
                if (!is_plus) has_trace_flag = 1;
            } else if (ch == 'a' || ch == 'b' || ch == 'e' || ch == 'f' || ch == 'h' ||
                       ch == 'k' || ch == 'm' || ch == 't' || ch == 'u' ||
                       ch == 'B' || ch == 'C' || ch == 'E' || ch == 'H' || ch == 'P' || ch == 'T') {
                /* Safe non-restricted, non-login, non-interactive Bash flag */
            } else {
                return NULL;
            }
        }
        for (int k = 0; k < opt_args_needed; ++k) {
            if (i + 1 >= argc) return NULL;
            i++;
            if (opt_kinds[k] == 'o') {
                if (!cerno_is_allowed_set_opt(argv[i])) return NULL;
                if (!is_plus && (strcmp(argv[i], "xtrace") == 0 || strcmp(argv[i], "verbose") == 0)) {
                    has_trace_flag = 1;
                }
            } else {
                if (!cerno_is_allowed_shopt_opt(argv[i])) return NULL;
            }
        }
    }
    if (!cmd_str || !cmd_str[0]) return NULL;
    if (out_has_trace_flag) *out_has_trace_flag = has_trace_flag;
    return cmd_str;
}

static int cerno_should_wrap_shell(int argc, char **argv) {
    int has_trace_flag = 0;
    const char *cmd_str = cerno_extract_wrap_dash_c(argc, argv, &has_trace_flag);
    if (!cmd_str) return 0;
    if (cerno_cmd_should_bypass(cmd_str, !has_trace_flag)) return 0;
    return cerno_is_agent_process();
}

static int cerno_is_shell_prog(const char *prog) {
    if (!prog || !*prog) return 0;
    const char *base = strrchr(prog, '/');
    base = base ? (base + 1) : prog;
    return (strcmp(base, "sh") == 0 || strcmp(base, "bash") == 0 ||
            strcmp(base, "dash") == 0 || strcmp(base, "zsh") == 0 ||
            strcmp(base, "ash") == 0 || strcmp(base, "ksh") == 0 ||
            strcmp(base, "mksh") == 0 || strcmp(base, "cerno-sh") == 0);
}

static const char *cerno_extract_shell_cmd(int cmd_argc, char **cmd_argv) {
    if (cmd_argc < 2 || !cmd_argv || !cmd_argv[0]) return NULL;
    int start_i = 0;
    if (cmd_argv[0][0] == '-') start_i = 0;
    else if (cerno_is_shell_prog(cmd_argv[0])) start_i = 1;
    else return NULL;

    int saw_c = 0;
    for (int i = start_i; i < cmd_argc; ++i) {
        const char *a = cmd_argv[i];
        if (!a) break;
        if (strcmp(a, "--") == 0) {
            return (saw_c && i + 1 < cmd_argc) ? cmd_argv[i + 1] : NULL;
        }
        if ((a[0] != '-' && a[0] != '+') || a[1] == '\0') {
            return saw_c ? a : NULL;
        }
        if (a[0] == '-' && a[1] == '-') {
            if (strcmp(a, "--rcfile") == 0 || strcmp(a, "--init-file") == 0) i++;
            continue;
        }
        int takes_opt_arg = 0;
        for (const char *f = a + 1; *f; ++f) {
            if (*f == 'o' || *f == 'O') {
                if (f[1] == '\0') takes_opt_arg = 1;
                break;
            }
            if (a[0] == '-' && *f == 'c') saw_c = 1;
        }
        if (takes_opt_arg) i++;
    }
    return NULL;
}
