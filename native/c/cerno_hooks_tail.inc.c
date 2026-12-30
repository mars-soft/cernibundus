/* Post-tool hook evaluator and `cerno tail` file-follow driver. */

static int run_cerno_post_hook_c(const char *model_path) {
    double t0 = now_ns();
    size_t in_len = 0;
    char *raw = read_stdin_all(&in_len);
    if (in_len == 0) {
        free(raw);
        printf("{}\n");
        return 0;
    }

    char tool_name[128];
    if (json_extract_string(raw, "tool_name", tool_name, sizeof(tool_name)) && tool_name[0] != '\0') {
        if (!str_contains_ci(tool_name, "bash") &&
            !str_contains_ci(tool_name, "run_command") &&
            !str_contains_ci(tool_name, "shell") &&
            !str_contains_ci(tool_name, "exec_command")) {
            free(raw);
            printf("{}\n");
            return 0;
        }
    }

    size_t buf_cap = in_len + 16;
    char *stdout_buf = (char *)calloc(1, buf_cap);
    char *stderr_buf = (char *)calloc(1, buf_cap);
    if (!stdout_buf || !stderr_buf) exit(1);
    if (!json_extract_string(raw, "stdout", stdout_buf, buf_cap)) {
        json_extract_string(raw, "output", stdout_buf, buf_cap);
    }
    json_extract_string(raw, "stderr", stderr_buf, buf_cap);

    int exit_code = 0;
    int has_ec = json_extract_int(raw, "exit_code", &exit_code);
    if (!has_ec) {
        has_ec = json_extract_int(raw, "returncode", &exit_code);
    }
    free(raw);

    if ((has_ec && exit_code == 0) || (!has_ec && stdout_buf[0] == '\0' && stderr_buf[0] == '\0')) {
        free(stdout_buf);
        free(stderr_buf);
        printf("{}\n");
        return 0;
    }

    const char *sift_text = (stderr_buf[0] != '\0') ? stderr_buf : stdout_buf;
    int sift_is_stderr = (stderr_buf[0] != '\0') ? 1 : 0;
    size_t slen = strlen(sift_text);
    if (slen > 4096) {
        sift_text += (slen - 4096);
        slen = 4096;
    }

    CernibundusModel *model = cerno_load_model(model_path);
    CernibundusState st;
    cerno_reset_state(&st);
    CernibundusStreamParser parser;
    cerno_parser_init(&parser);

    double t_inf0 = now_ns();
    int cap = (int)(slen * 2 + 32);
    uint16_t *toks = (uint16_t *)malloc((size_t)cap * sizeof(uint16_t));
    if (!toks) exit(1);
    int n_toks = cerno_parser_feed(&parser, (const uint8_t *)sift_text, (int)slen, sift_is_stderr, 0.0f, 1, toks, cap);
    if (n_toks < cap) toks[n_toks++] = has_ec ? exit_code_to_token(exit_code) : TOK_DT_100MS;
    if (n_toks > 0) cerno_step_trunk_chunk(model, &st, toks, n_toks);
    float logits[TOTAL_LOGITS];
    cerno_eval_cernos(model, &st, logits);
    free(toks);

    DecodedCernos d = decode_all_cernos(logits);
    reconcile_domain_anchors(sift_text, exit_code, has_ec ? 1 : 0, &d);
    if (!has_ec && d.best_state <= 1 && !d.auth_req && d.rk_idx == 0 && d.gc_idx == 0 && !d.prompt_b && !d.hang_l) {
        cerno_free_model(model);
        free(stdout_buf);
        free(stderr_buf);
        printf("{}\n");
        return 0;
    }
    double cerno_infer_us = (now_ns() - t_inf0) / 1e3;
    cerno_free_model(model);
    double cerno_us = (now_ns() - t0) / 1e3;

    char directives[1024];
    directives[0] = '\0';
    if (d.auth_req) {
        strncat(directives, "[CERNO: cerno.auth_required=TRUE] Output indicates an authentication or credential failure; avoid blind retries and verify credentials. ", sizeof(directives) - strlen(directives) - 1);
    }
    if (d.rk_idx != 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[CERNO: cerno.resource_kill=%s] Command failed due to system resource exhaustion (%s), not a code logic bug. Reduce memory/disk footprint or clean temporary files. ", RK_NAMES[d.rk_idx], RK_NAMES[d.rk_idx]);
        strncat(directives, buf, sizeof(directives) - strlen(directives) - 1);
    }
    if (d.gc_idx != 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[CERNO: cerno.git_conflict=%s] Git operation hit %s. Inspect `git status` / resolve conflicts or fetch/rebase before retrying. ", GC_NAMES[d.gc_idx], GC_NAMES[d.gc_idx]);
        strncat(directives, buf, sizeof(directives) - strlen(directives) - 1);
    }
    if (d.prompt_b) {
        strncat(directives, "[CERNO: cerno.prompt=TRUE] Command blocked waiting for interactive stdin input. Pass non-interactive flags (`-y`, `--yes`, `--non-interactive`, `GIT_TERMINAL_PROMPT=0`). ", sizeof(directives) - strlen(directives) - 1);
    }
    if (d.hang_l) {
        strncat(directives, "[CERNO: cerno.hang_loop=TRUE] Command entered a repetitive retry or lock-wait loop. ", sizeof(directives) - strlen(directives) - 1);
    }

    free(stdout_buf);
    free(stderr_buf);

    if (directives[0] == '\0') {
        printf("{}\n");
        return 0;
    }

    size_t dlen = strlen(directives);
    if (dlen > 0 && directives[dlen - 1] == ' ') directives[dlen - 1] = '\0';

    char dir_esc[1200];
    json_escape_into(dir_esc, sizeof(dir_esc), directives, strlen(directives));

    printf("{\"hookSpecificOutput\":{\"hookEventName\":\"PostToolUse\",\"additionalContext\":\"%s\",\"cerno\":{\"cerno.state\":\"%s\",\"cerno.auth_required\":%s,\"cerno.resource_kill\":\"%s\",\"cerno.git_conflict\":\"%s\",\"cerno.prompt\":%s,\"cerno.hang_loop\":%s,\"cerno_overhead_us\":%.2f,\"cerno_infer_us\":%.2f}}}\n",
           dir_esc,
           STATE_NAMES[d.best_state],
           d.auth_req ? "true" : "false",
           RK_NAMES[d.rk_idx],
           GC_NAMES[d.gc_idx],
           d.prompt_b ? "true" : "false",
           d.hang_l ? "true" : "false",
           cerno_us,
           cerno_infer_us);
    return 0;
}

static int cerno_parse_tail_plus_offset(const char *bytes_arg, size_t *out_off) {
    errno = 0;
    unsigned long long v = strtoull(bytes_arg + 1, NULL, 10);
    if (errno == ERANGE) return 0;
    *out_off = (v > 1ULL) ? (size_t)(v - 1ULL) : 0;
    return 1;
}

static int cerno_tail_resolve_start_offset(const char *path, int n_lines, const char *bytes_arg, size_t *out_off) {
    if (!path || !out_off) return 0;
    struct stat st;
    if (stat(path, &st) != 0) {
        if (errno == ENOENT) {
            if (bytes_arg && bytes_arg[0] == '+') return cerno_parse_tail_plus_offset(bytes_arg, out_off);
            *out_off = 0;
            return 1;
        }
        return 0;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) return 0;
    if (bytes_arg && bytes_arg[0] == '+') return cerno_parse_tail_plus_offset(bytes_arg, out_off);
    size_t fsz = (size_t)st.st_size;
    if (bytes_arg) {
        const char *num = (bytes_arg[0] == '-') ? (bytes_arg + 1) : bytes_arg;
        errno = 0;
        unsigned long long v = strtoull(num, NULL, 10);
        if (errno == ERANGE) { *out_off = 0; return 1; }
        *out_off = (fsz > (size_t)v) ? (fsz - (size_t)v) : 0;
        return 1;
    }
    if (n_lines == 0 || fsz == 0) {
        *out_off = (n_lines == 0) ? fsz : 0;
        return 1;
    }
    long abs_n = (n_lines < 0) ? -(long)n_lines : (long)n_lines;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    uint8_t buf[4096];
    size_t pos = fsz;
    long newlines = 0;
    int skipped_trailing = 0;
    while (pos > 0) {
        size_t chunk = (pos > sizeof(buf)) ? sizeof(buf) : pos;
        pos -= chunk;
        size_t got = 0;
        while (got < chunk) {
            size_t rem = chunk - got;
            if (rem > sizeof(buf)) { close(fd); return 0; }
            ssize_t nr = pread(fd, buf + got, rem, (off_t)(pos + got));
            if (nr < 0 && errno == EINTR) continue;
            if (nr <= 0 || (size_t)nr > rem) { close(fd); return 0; }
            got += (size_t)nr;
        }
        for (ssize_t i = (ssize_t)chunk - 1; i >= 0; --i) {
            if (!skipped_trailing) {
                skipped_trailing = 1;
                if (buf[i] == '\n') continue;
            }
            if (buf[i] == '\n') {
                newlines++;
                if (newlines >= abs_n) {
                    close(fd);
                    *out_off = pos + (size_t)i + 1;
                    return 1;
                }
            }
        }
    }
    close(fd);
    *out_off = 0;
    return 1;
}

static int run_cerno_tail_c(const char *model_path, int argc, char **argv) {
    const char *file_path = NULL;
    double max_wait_s = -1.0;
    int passthrough = 1;
    int monitor_mode = 0;
    int n_lines = 40;
    const char *bytes_arg = NULL;
    const char *pid_str = NULL;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: cerno tail [--monitor] [-F] [-n <lines> | -c <bytes>] [--pid <pid>] [--fail-fast] [--wake-on-alert | --no-wake-on-alert | --stream] [--stall-timeout <sec>] [--max-wait <sec>] <logfile>\n");
            printf("  In --monitor mode, wake-on-alert is ON by default (OFF in Claude Monitor or with --no-wake-on-alert / --stream / CERNO_WAKE_ON_ALERT=0).\n");
            return 0;
        } else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "-F") == 0 || strcmp(argv[i], "--follow") == 0)) {
            continue;
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--lines") == 0) && i + 1 < argc) {
            n_lines = atoi(argv[++i]);
            bytes_arg = NULL;
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--bytes") == 0) && i + 1 < argc) {
            const char *ba = argv[++i];
            const char *bp = (ba[0] == '+' || ba[0] == '-') ? (ba + 1) : ba;
            if (!bp[0]) { fprintf(stderr, "cerno tail: invalid -c value: %s\n", ba); return 2; }
            for (; *bp; ++bp) {
                if (!isdigit((unsigned char)*bp)) { fprintf(stderr, "cerno tail: invalid -c value: %s\n", ba); return 2; }
            }
            bytes_arg = ba;
        } else if (strcmp(argv[i], "--max-wait") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "cerno tail: error: --max-wait requires a value\n");
                return 2;
            }
            max_wait_s = atof(argv[++i]);
        } else if (strcmp(argv[i], "--stall-timeout") == 0 || strcmp(argv[i], "--stall-sec") == 0) {
            const char *flag = argv[i];
            if (i + 1 >= argc) {
                fprintf(stderr, "cerno tail: error: %s requires a value\n", flag);
                return 2;
            }
            const char *val = argv[++i];
            double st_sec = 0.0;
            if (!parse_strict_nonneg_double(val, &st_sec) || st_sec > 1e12) {
                fprintf(stderr, "cerno tail: error: invalid %s value '%s'\n", flag, val);
                return 2;
            }
            double st_ms = st_sec * 1000.0;
            if (st_sec > 0.0 && st_ms < 1.0) st_ms = 1.0;
            char st_buf[64];
            snprintf(st_buf, sizeof(st_buf), "%.0f", st_ms);
            setenv("CERNO_STALL_MS", st_buf, 1);
        } else if (strcmp(argv[i], "--pid") == 0 && i + 1 < argc) {
            pid_str = argv[++i];
        } else if (strncmp(argv[i], "--pid=", 6) == 0) {
            pid_str = argv[i] + 6;
        } else if (strcmp(argv[i], "--monitor") == 0) {
            monitor_mode = 1;
            passthrough = 0;
            setenv("CERNO_MONITOR_MODE", "1", 1);
        } else if (strcmp(argv[i], "--fail-fast") == 0) {
            setenv("CERNO_FAIL_FAST", "1", 1);
        } else if (strcmp(argv[i], "--wake-on-alert") == 0) {
            setenv("CERNO_WAKE_ON_ALERT", "1", 1);
        } else if (strcmp(argv[i], "--no-wake-on-alert") == 0 || strcmp(argv[i], "--stream") == 0) {
            setenv("CERNO_WAKE_ON_ALERT", "0", 1);
        } else if (strcmp(argv[i], "--no-passthrough") == 0) {
            passthrough = 0;
        } else if (argv[i][0] != '-') {
            file_path = argv[i];
        }
    }
    if (!file_path || strcmp(file_path, "-") == 0) {
        size_t slen = 0;
        char *stdin_buf = read_stdin_all(&slen);
        const char *sift_ptr = (slen > 4096) ? (stdin_buf + slen - 4096) : stdin_buf;
        double t0_ns = now_ns();
        CernibundusModel *model = cerno_load_model(model_path);
        run_cli_sift(model, "cerno.state", sift_ptr, 0.0f, 0, t0_ns);
        cerno_free_model(model);
        free(stdin_buf);
        return 0;
    }
    if (max_wait_s < 0.0) {
        max_wait_s = (monitor_mode || pid_str) ? 0.0 : 30.0;
    }
    char mw_buf[64];
    snprintf(mw_buf, sizeof(mw_buf), "%.0f", max_wait_s * 1000.0);
    setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
    char n_buf[32], c_buf[40];
    snprintf(n_buf, sizeof(n_buf), "%d", n_lines);
    const char *range_flag = bytes_arg ? "-c" : "-n";
    const char *range_val = bytes_arg ? bytes_arg : n_buf;
    size_t start_off = 0;
    int off_valid = cerno_tail_resolve_start_offset(file_path, n_lines, bytes_arg, &start_off);
    if (off_valid) {
        snprintf(c_buf, sizeof(c_buf), "+%zu", start_off + 1);
        range_flag = "-c";
        range_val = c_buf;
    }
    g_cerno_tail_mode = 1;
    g_cerno_tail_watch_pid = 0;
    g_cerno_tail_base_offset = start_off;
    g_cerno_tail_offset_valid = off_valid;
    if (pid_str && *pid_str) {
        char *endp = NULL;
        errno = 0;
        long pval = strtol(pid_str, &endp, 10);
        if (errno == 0 && endp != pid_str && *endp == '\0' && pval > 0 && (long)(pid_t)pval == pval) {
            g_cerno_tail_watch_pid = (pid_t)pval;
        }
        char pid_arg[64];
        snprintf(pid_arg, sizeof(pid_arg), "--pid=%s", pid_str);
        char *tail_args[7] = {(char *)"/usr/bin/tail", (char *)range_flag, (char *)range_val, (char *)"-F", pid_arg, (char *)file_path, NULL};
        return run_cerno_exec(model_path, "cerno-exec", 6, tail_args, passthrough, 1);
    }
    char *tail_args[6] = {(char *)"/usr/bin/tail", (char *)range_flag, (char *)range_val, (char *)"-F", (char *)file_path, NULL};
    return run_cerno_exec(model_path, "cerno-exec", 5, tail_args, passthrough, 1);
}

