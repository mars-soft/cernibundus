/* PreToolUse monitor guard preventing raw sleep/tail-f polling loops. */

static char *read_stdin_all(size_t *out_len) {
    size_t cap = 8192;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) exit(1);
    while (1) {
        if (len + 4096 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) exit(1);
            buf = nb;
        }
        ssize_t n = read(STDIN_FILENO, buf + len, 4096);
        if (n > 0) {
            len += (size_t)n;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

/* Minimal JSON string field extractor (supports \n, \r, \t, \", \\, \u00XX) */
static int json_extract_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!json || !key || !out || out_cap == 0) return 0;
    out[0] = '\0';
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '\"') return 0;
    p++;
    size_t j = 0;
    while (*p && *p != '\"' && j + 1 < out_cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 'r') out[j++] = '\r';
            else if (*p == 't') out[j++] = '\t';
            else if (*p == '\"' || *p == '\\' || *p == '/') out[j++] = *p;
            else if (*p == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                     isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                char hex[3] = {p[3], p[4], '\0'};
                unsigned int val = (unsigned int)strtoul(hex, NULL, 16);
                if (val > 0 && val < 128) out[j++] = (char)val;
                p += 4;
            } else {
                out[j++] = *p;
            }
            p++;
        } else {
            out[j++] = *p++;
        }
    }
    out[j] = '\0';
    return 1;
}

static int json_extract_int(const char *json, const char *key, int *out_val) {
    if (!json || !key || !out_val) return 0;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != ':') return 0;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '-' || isdigit((unsigned char)*p)) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end != p) {
            *out_val = (int)v;
            return 1;
        }
    }
    return 0;
}

/* Strip `#` comments and blank out interior of `'...'` and `"..."` quotes so monitor guard
 * only matches actual shell command tokens and never triggers on commit messages or strings.
 */
static void sanitize_shell_unquoted(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    int in_sq = 0, in_dq = 0;
    for (size_t i = 0; src[i] && j + 1 < cap; ++i) {
        char c = src[i];
        if (in_sq) {
            if (c == '\'') { in_sq = 0; dst[j++] = ' '; }
            else dst[j++] = ' ';
        } else if (in_dq) {
            if (c == '\\' && src[i + 1]) { i++; dst[j++] = ' '; }
            else if (c == '"') { in_dq = 0; dst[j++] = ' '; }
            else dst[j++] = ' ';
        } else {
            if (c == '\\' && src[i + 1]) {
                dst[j++] = ' ';
                i++;
            } else if (c == '\'') {
                in_sq = 1;
                dst[j++] = ' ';
            } else if (c == '"') {
                in_dq = 1;
                dst[j++] = ' ';
            } else if (c == '#' && (i == 0 || isspace((unsigned char)src[i - 1]) || src[i - 1] == ';' || src[i - 1] == '&' || src[i - 1] == '|')) {
                while (src[i] && src[i] != '\n') i++;
                if (!src[i]) break;
                dst[j++] = '\n';
            } else {
                dst[j++] = c;
            }
        }
    }
    dst[j] = '\0';
}

static int has_word_followed_by_sleep(const char *s, const char *word) {
    size_t wlen = strlen(word);
    for (const char *p = s; *p; ++p) {
        if ((p == s || !isalnum((unsigned char)p[-1])) &&
            strncmp(p, word, wlen) == 0 &&
            !isalnum((unsigned char)p[wlen])) {
            const char *dp = strstr(p + wlen, "do");
            while (dp && ((dp > p + wlen && isalnum((unsigned char)dp[-1])) || isalnum((unsigned char)dp[2]))) {
                dp = strstr(dp + 2, "do");
            }
            if (!dp) continue;
            const char *sp = strstr(dp + 2, "sleep");
            if (sp && (sp == dp + 2 || !isalnum((unsigned char)sp[-1])) &&
                isspace((unsigned char)sp[5])) {
                const char *q = sp + 5;
                while (*q && isspace((unsigned char)*q)) q++;
                if (isdigit((unsigned char)*q) || (*q == '.' && isdigit((unsigned char)q[1]))) {
                    const char *donep = strstr(q, "done");
                    while (donep && (isalnum((unsigned char)donep[-1]) || isalnum((unsigned char)donep[4]))) {
                        donep = strstr(donep + 4, "done");
                    }
                    if (donep) return 1;
                }
            }
        }
    }
    return 0;
}

static int has_watch_cmd_flag(const char *s) {
    const char *p = s;
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ';' || *p == '|' || *p == '&' || *p == '(')) p++;
        if (!*p) break;
        if (strncmp(p, "sudo", 4) == 0 && isspace((unsigned char)p[4])) {
            p += 4;
            while (*p && isspace((unsigned char)*p)) p++;
        }
        if (strncmp(p, "watch", 5) == 0 && isspace((unsigned char)p[5])) {
            const char *q = p + 5;
            while (*q && isspace((unsigned char)*q)) q++;
            if (*q == '-') return 1;
        }
        /* Advance to next command separator */
        while (*p && *p != ';' && *p != '|' && *p != '&' && *p != '\n' && *p != '(') p++;
    }
    return 0;
}

/* Strip shell heredoc bodies (`<<EOF`, `<<'EOF'`, `<<"EOF"`, `<<-EOF`) so writing scripts
 * via `cat > foo.sh <<'EOF' ... EOF` or `python3 - <<'EOF' ... EOF` never triggers polling rules.
 * Leaves `<<<` here-strings and normal quoted strings intact.
 */
static void strip_heredocs(const char *src, char *dst, size_t cap) {
    size_t i = 0, j = 0;
    while (src[i] && j + 1 < cap) {
        char delims[8][64];
        int strip_tabs[8];
        int n_hd = 0;
        int in_sq = 0, in_dq = 0;

        /* Copy one physical command line while collecting any unquoted `<<` / `<<-` delimiters */
        while (src[i] && src[i] != '\n') {
            char c = src[i];
            if (j + 1 < cap) dst[j++] = c;
            if (in_sq) {
                if (c == '\'') in_sq = 0;
                i++;
            } else if (in_dq) {
                if (c == '\\' && src[i + 1] && src[i + 1] != '\n') {
                    i++;
                    if (j + 1 < cap) dst[j++] = src[i];
                } else if (c == '"') {
                    in_dq = 0;
                }
                i++;
            } else {
                if (c == '\\' && src[i + 1] && src[i + 1] != '\n') {
                    i++;
                    if (j + 1 < cap) dst[j++] = src[i];
                    i++;
                } else if (c == '\'') {
                    in_sq = 1;
                    i++;
                } else if (c == '"') {
                    in_dq = 1;
                    i++;
                } else if (c == '#' && (i == 0 || isspace((unsigned char)src[i - 1]) ||
                                        src[i - 1] == ';' || src[i - 1] == '&' || src[i - 1] == '|')) {
                    /* Comment to end of line */
                    i++;
                    while (src[i] && src[i] != '\n') {
                        if (j + 1 < cap) dst[j++] = src[i];
                        i++;
                    }
                } else if (c == '<' && src[i + 1] == '<' && src[i + 2] != '<' && n_hd < 8) {
                    size_t k = i + 2;
                    int st = 0;
                    if (src[k] == '-') { st = 1; k++; }
                    while (src[k] == ' ' || src[k] == '\t') k++;
                    char d[64];
                    size_t dl = 0;
                    int d_sq = 0, d_dq = 0;
                    while (src[k] && src[k] != '\n' && dl + 1 < sizeof(d)) {
                        char dc = src[k];
                        if (d_sq) {
                            if (dc == '\'') d_sq = 0;
                            else d[dl++] = dc;
                        } else if (d_dq) {
                            if (dc == '\\' && src[k + 1] && src[k + 1] != '\n') { k++; d[dl++] = src[k]; }
                            else if (dc == '"') d_dq = 0;
                            else d[dl++] = dc;
                        } else {
                            if (isspace((unsigned char)dc) || dc == ';' || dc == '&' || dc == '|' ||
                                dc == '<' || dc == '>' || dc == '(' || dc == ')') {
                                break;
                            } else if (dc == '\\' && src[k + 1] && src[k + 1] != '\n') {
                                k++;
                                d[dl++] = src[k];
                            } else if (dc == '\'') {
                                d_sq = 1;
                            } else if (dc == '"') {
                                d_dq = 1;
                            } else {
                                d[dl++] = dc;
                            }
                        }
                        k++;
                    }
                    d[dl] = '\0';
                    if (dl > 0) {
                        memcpy(delims[n_hd], d, dl + 1);
                        strip_tabs[n_hd] = st;
                        n_hd++;
                    }
                    i++;
                } else {
                    i++;
                }
            }
        }
        if (src[i] == '\n') {
            if (j + 1 < cap) dst[j++] = '\n';
            i++;
        }

        /* Skip body lines for each heredoc collected on this line */
        for (int h = 0; h < n_hd && src[i]; ++h) {
            size_t dlen = strlen(delims[h]);
            while (src[i]) {
                size_t ls = i;
                while (src[i] && src[i] != '\n') i++;
                size_t le = i;
                if (src[i] == '\n') i++;
                size_t cs = ls;
                if (strip_tabs[h]) {
                    while (cs < le && src[cs] == '\t') cs++;
                }
                size_t ce = le;
                if (ce > cs && src[ce - 1] == '\r') ce--;
                if ((ce - cs) == dlen && memcmp(src + cs, delims[h], dlen) == 0) {
                    break;
                }
            }
        }
    }
    dst[j] = '\0';
}

static int run_cerno_monitor_guard_c(void) {
    size_t in_len = 0;
    char *raw = read_stdin_all(&in_len);
    char *cmd = (char *)calloc(1, in_len + 16);
    if (!cmd) exit(1);
    if (!json_extract_string(raw, "command", cmd, in_len + 16) || cmd[0] == '\0') {
        free(cmd);
        free(raw);
        printf("{}\n");
        return 0;
    }
    free(raw);

    const char *s_orig = cmd;
    while (*s_orig && isspace((unsigned char)*s_orig)) s_orig++;
    if (!*s_orig) {
        free(cmd);
        printf("{}\n");
        return 0;
    }

    size_t slen = strlen(s_orig) + 16;
    char *no_hd = (char *)calloc(1, slen);
    char *san = (char *)calloc(1, slen);
    if (!no_hd || !san) exit(1);
    strip_heredocs(s_orig, no_hd, slen);
    sanitize_shell_unquoted(no_hd, san, slen);

    const char *s = san;
    while (*s && isspace((unsigned char)*s)) s++;
    if (!*s) {
        free(san);
        free(no_hd);
        free(cmd);
        printf("{}\n");
        return 0;
    }

    if (strstr(no_hd, "CERNO_GUARD_OFF=1") != NULL) {
        free(san);
        free(no_hd);
        free(cmd);
        printf("{}\n");
        return 0;
    }

    /* Allow pure `ship-queue watch <ID>` or `tail -F .../jobs/<ID>/log` without chained loops */
    int has_chain = (strchr(s, ';') != NULL || strchr(s, '|') != NULL || strchr(s, '&') != NULL || strchr(s, '\n') != NULL);
    if (!has_chain) {
        if (strncmp(s, "ship-queue watch ", 17) == 0 || strncmp(s, "ship-queue.sh watch ", 20) == 0) {
            free(san);
            free(no_hd);
            free(cmd);
            printf("{}\n");
            return 0;
        }
        if (strncmp(s, "tail ", 5) == 0 && strstr(no_hd, "-F ") != NULL && strstr(no_hd, "/jobs/") != NULL && strstr(no_hd, "/log") != NULL) {
            free(san);
            free(no_hd);
            free(cmd);
            printf("{}\n");
            return 0;
        }
    }

    /* 1. Block `gh pr checks --watch` / `gh run watch` */
    if (strstr(s, "gh run watch") != NULL || (strstr(s, "gh pr checks") != NULL && strstr(s, "--watch") != NULL)) {
        free(san);
        free(no_hd);
        free(cmd);
        fprintf(stderr, "cerno monitor guard: refusing `gh ... watch` polling loop. Use `watch_pull_request` for PR checks, or run `cerno watch --monitor -- <cmd>` inside Monitor.\n");
        return 2;
    }

    /* 2. Block `while/until/for ... do ... sleep ... done` and `watch -n` polling loops (including inside bash -c / sh -c) */
    if (has_word_followed_by_sleep(s, "while") ||
        has_word_followed_by_sleep(s, "until") ||
        has_word_followed_by_sleep(s, "for") ||
        ((strstr(no_hd, "bash -c") != NULL || strstr(no_hd, "sh -c") != NULL) &&
         (has_word_followed_by_sleep(no_hd, "while") || has_word_followed_by_sleep(no_hd, "until") || has_word_followed_by_sleep(no_hd, "for"))) ||
        has_watch_cmd_flag(s)) {
        free(san);
        free(no_hd);
        free(cmd);
        fprintf(stderr, "cerno monitor guard: refusing manual shell polling loop (`while/until/for ... sleep` or `watch -n`). Use `ship-queue watch <JOB>` for ship-queue jobs, `watch_pull_request` for PRs, or `cerno watch --monitor [--log <file>] -- <cmd>` / `cerno tail --monitor -F [--pid <pid>] <logfile>` inside Monitor.\n");
        return 2;
    }

    /* 3. Block raw `tail -f` / `tail -F` / `tail -qf` / `tail --follow` on non-ship-queue logs:
     *    Inspect each `tail` pipeline stage itself (up to the next `;`, `|`, `&`, or `\n`)
     *    so `grep -F x f | tail -n 5` and zero-CPU `tail --pid=<PID> -f /dev/null` are NEVER false-blocked!
     */
    int tail_has_bad_follow = 0;
    for (const char *cur = s; *cur; ++cur) {
        int is_tail_start = 0;
        if (strncmp(cur, "tail ", 5) == 0 &&
            (cur == s || isspace((unsigned char)cur[-1]) || cur[-1] == ';' || cur[-1] == '|' || cur[-1] == '&' || cur[-1] == '/' || cur[-1] == '(')) {
            /* Exclude `cerno tail` (or `/path/to/cerno tail`) */
            int is_cerno_tail = 0;
            const char *b = cur;
            while (b > s && isspace((unsigned char)b[-1])) b--;
            if (b - s >= 5 && strncmp(b - 5, "cerno", 5) == 0 &&
                (b - 5 == s || !isalnum((unsigned char)b[-6]))) {
                is_cerno_tail = 1;
            }
            if (!is_cerno_tail) is_tail_start = 1;
        }
        if (!is_tail_start) continue;

        int stage_follow = 0;
        int stage_pid = 0;
        int stage_devnull = 0;
        const char *p = cur + 4;
        while (*p && *p != ';' && *p != '|' && *p != '&' && *p != '\n') {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p || *p == ';' || *p == '|' || *p == '&' || *p == '\n') break;
            const char *tok_start = p;
            while (*p && !isspace((unsigned char)*p) && *p != ';' && *p != '|' && *p != '&' && *p != '\n') p++;
            size_t tlen = (size_t)(p - tok_start);
            if (tlen >= 8 && strncmp(tok_start, "--follow", 8) == 0) {
                stage_follow = 1;
            } else if (tlen >= 5 && strncmp(tok_start, "--pid", 5) == 0) {
                stage_pid = 1;
            } else if (tlen == 9 && strncmp(tok_start, "/dev/null", 9) == 0) {
                stage_devnull = 1;
            } else if (tlen >= 2 && tok_start[0] == '-' && tok_start[1] != '-') {
                for (size_t fi = 1; fi < tlen; ++fi) {
                    char fc = tok_start[fi];
                    if (fc == 'f' || fc == 'F') { stage_follow = 1; break; }
                    if (fc == 'n' || fc == 'c') break;
                }
            }
        }
        if (stage_follow && !(stage_pid && stage_devnull)) {
            tail_has_bad_follow = 1;
            break;
        }
    }
    if (tail_has_bad_follow && strstr(no_hd, "/jobs/") == NULL) {
        free(san);
        free(no_hd);
        free(cmd);
        fprintf(stderr, "cerno monitor guard: refusing raw `tail -f/-F`. Use `cerno watch --monitor --log <logfile> -- <cmd>` (preferred: tracks exit code + mid-stream failures directly) or `cerno tail --monitor -F [--pid <pid>] <logfile>` (for an already-running process) inside Monitor.\n");
        return 2;
    }

    free(san);
    free(no_hd);
    free(cmd);
    printf("{}\n");
    return 0;
}

