/*
 * cerno_telemetry_cli.inc.c — `cerno telemetry` CLI subcommand handler
 *
 * Included by cernibundus_o1_s4.c after capture_telemetry.inc.c.
 */

static int cerno_telemetry_write_config(const CernoTelemetryConfig *cfg) {
    char cfg_path[512];
    if (!cerno_telemetry_config_path(cfg_path, sizeof(cfg_path))) return -1;
    char dir_buf[512];
    snprintf(dir_buf, sizeof(dir_buf), "%s", cfg_path);
    char *slash = strrchr(dir_buf, '/');
    if (slash) {
        *slash = '\0';
        if (cerno_mkdir_p_0700(dir_buf) != 0) return -1;
    }
    char tmp_path[540];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", cfg_path);
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); unlink(tmp_path); return -1; }
    char dir_esc[768], url_esc[512];
    json_escape_into(dir_esc, sizeof(dir_esc), cfg->capture_dir, sizeof(cfg->capture_dir) - 1);
    json_escape_into(url_esc, sizeof(url_esc), cfg->upload_url, sizeof(cfg->upload_url) - 1);
    fprintf(f, "{\n");
    fprintf(f, "  \"local_capture\": %s,\n", cfg->local_capture ? "true" : "false");
    fprintf(f, "  \"share_opt_in\": %s,\n", (cfg->share_opt_in && cfg->upload_url[0]) ? "true" : "false");
    fprintf(f, "  \"capture_dir\": \"%s\",\n", dir_esc);
    fprintf(f, "  \"max_stream_bytes\": %zu,\n", cfg->max_stream_bytes);
    fprintf(f, "  \"max_spool_mb\": %d,\n", cfg->max_spool_mb);
    fprintf(f, "  \"upload_url\": \"%s\"\n", url_esc);
    fprintf(f, "}\n");
    if (fclose(f) != 0) { unlink(tmp_path); return -1; }
    if (rename(tmp_path, cfg_path) != 0) { unlink(tmp_path); return -1; }
    return 0;
}

static int run_cerno_telemetry_cli(int argc, char **argv) {
    if (argc < 1 || strcmp(argv[0], "-h") == 0 || strcmp(argv[0], "--help") == 0) {
        printf("cerno telemetry — Local RSI capture (default ON) & opt-in community sharing (default OFF)\n");
        printf("Usage:\n");
        printf("  cerno telemetry status\n");
        printf("  cerno telemetry local on|off [--dir <path>] [--max-mb <N>]\n");
        printf("  cerno telemetry share on --upload-url <https://...> | off\n");
        printf("  cerno telemetry export|validate|index|prune|upload|pull [args...]  (delegates to cerno-telemetry)\n");
        return 0;
    }
    const char *sub = argv[0];
    CernoTelemetryConfig cfg;
    cerno_telemetry_load_config(&cfg);
    if (!cfg.capture_dir[0]) cerno_telemetry_default_dir(cfg.capture_dir, sizeof(cfg.capture_dir));

    if (strcmp(sub, "local") == 0) {
        if (argc < 2) {
            fprintf(stderr, "Usage: cerno telemetry local on|off [--dir <path>] [--max-mb <N>]\n");
            return 1;
        }
        if (strcmp(argv[1], "on") == 0 || strcmp(argv[1], "enable") == 0) {
            cfg.local_capture = 1;
        } else if (strcmp(argv[1], "off") == 0 || strcmp(argv[1], "disable") == 0) {
            cfg.local_capture = 0;
        } else {
            fprintf(stderr, "cerno telemetry local: expected 'on' or 'off'\n");
            return 1;
        }
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
                snprintf(cfg.capture_dir, sizeof(cfg.capture_dir), "%s", argv[++i]);
            } else if (strcmp(argv[i], "--max-mb") == 0 && i + 1 < argc) {
                int v = atoi(argv[++i]);
                if (v > 0) cfg.max_spool_mb = v;
            }
        }
        if (cfg.local_capture && cerno_mkdir_p_0700(cfg.capture_dir) != 0) {
            fprintf(stderr, "cerno telemetry: failed to create capture_dir %s: %s\n", cfg.capture_dir, strerror(errno));
            return 1;
        }
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: local_capture=%s (capture_dir=%s, max_spool_mb=%d, share_opt_in=%s)\n",
               cfg.local_capture ? "ON" : "OFF", cfg.capture_dir, cfg.max_spool_mb,
               cfg.share_opt_in ? "ON" : "OFF");
        return 0;
    }
    if (strcmp(sub, "share") == 0) {
        if (argc < 2) {
            fprintf(stderr, "Usage: cerno telemetry share on --upload-url <https://...> | off\n");
            return 1;
        }
        if (strcmp(argv[1], "on") == 0 || strcmp(argv[1], "enable") == 0) {
            for (int i = 2; i < argc; ++i) {
                if (strcmp(argv[i], "--upload-url") == 0 && i + 1 < argc) {
                    snprintf(cfg.upload_url, sizeof(cfg.upload_url), "%s", argv[++i]);
                }
            }
            if (strncmp(cfg.upload_url, "https://", 8) != 0) {
                fprintf(stderr, "cerno telemetry share: cannot enable community sharing without an explicit --upload-url https://... server endpoint (none configured yet).\n");
                return 1;
            }
            cfg.share_opt_in = 1;
        } else if (strcmp(argv[1], "off") == 0 || strcmp(argv[1], "disable") == 0) {
            cfg.share_opt_in = 0;
        } else {
            fprintf(stderr, "cerno telemetry share: expected 'on' or 'off'\n");
            return 1;
        }
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: share_opt_in=%s (upload_url=%s)\n",
               cfg.share_opt_in ? "ON" : "OFF", cfg.upload_url[0] ? cfg.upload_url : "(none)");
        return 0;
    }
    /* Backwards-compatible aliases for `local on` / `local off` */
    if (strcmp(sub, "enable") == 0) {
        cfg.local_capture = 1;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
                snprintf(cfg.capture_dir, sizeof(cfg.capture_dir), "%s", argv[++i]);
            } else if (strcmp(argv[i], "--max-mb") == 0 && i + 1 < argc) {
                int v = atoi(argv[++i]);
                if (v > 0) cfg.max_spool_mb = v;
            }
        }
        if (cerno_mkdir_p_0700(cfg.capture_dir) != 0) {
            fprintf(stderr, "cerno telemetry: failed to create capture_dir %s: %s\n", cfg.capture_dir, strerror(errno));
            return 1;
        }
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: local_capture=ON (capture_dir=%s, max_spool_mb=%d, share_opt_in=%s)\n",
               cfg.capture_dir, cfg.max_spool_mb, cfg.share_opt_in ? "ON" : "OFF");
        return 0;
    }
    if (strcmp(sub, "disable") == 0) {
        cfg.local_capture = 0;
        if (cerno_telemetry_write_config(&cfg) != 0) {
            fprintf(stderr, "cerno telemetry: failed to write config: %s\n", strerror(errno));
            return 1;
        }
        printf("cerno telemetry: local_capture=OFF (existing captures preserved at %s)\n", cfg.capture_dir);
        return 0;
    }
    if (strcmp(sub, "status") == 0) {
        char cfg_path[512];
        if (!cerno_telemetry_config_path(cfg_path, sizeof(cfg_path))) snprintf(cfg_path, sizeof(cfg_path), "(none)");
        size_t total_rows = 0, complete_rows = 0, disagree_rows = 0;
        char idx_path[576];
        if (cfg.capture_dir[0]) {
            snprintf(idx_path, sizeof(idx_path), "%s/index.jsonl", cfg.capture_dir);
            FILE *f = fopen(idx_path, "r");
            if (f) {
                char line[2048];
                while (fgets(line, sizeof(line), f)) {
                    if (line[0] == '{') {
                        total_rows++;
                        if (strstr(line, "\"complete\":true")) complete_rows++;
                        if (strstr(line, "\"disagreement\":true")) disagree_rows++;
                    }
                }
                fclose(f);
            }
        }
        printf("{\n");
        printf("  \"local_capture\": %s,\n", cfg.local_capture ? "true" : "false");
        printf("  \"share_opt_in\": %s,\n", cfg.share_opt_in ? "true" : "false");
        printf("  \"config_path\": \"%s\",\n", cfg_path);
        printf("  \"capture_dir\": \"%s\",\n", cfg.capture_dir);
        printf("  \"max_stream_bytes\": %zu,\n", cfg.max_stream_bytes);
        printf("  \"max_spool_mb\": %d,\n", cfg.max_spool_mb);
        printf("  \"upload_url\": \"%s\",\n", cfg.upload_url);
        printf("  \"captures_indexed\": %zu,\n", total_rows);
        printf("  \"complete_direct_captures\": %zu,\n", complete_rows);
        printf("  \"disagreements\": %zu\n", disagree_rows);
        printf("}\n");
        return 0;
    }
    if (strcmp(sub, "export") == 0 || strcmp(sub, "validate") == 0 ||
        strcmp(sub, "index") == 0 || strcmp(sub, "prune") == 0 ||
        strcmp(sub, "upload") == 0 || strcmp(sub, "pull") == 0) {
        char **exec_args = (char **)calloc((size_t)argc + 2, sizeof(char *));
        if (!exec_args) return 1;
        exec_args[0] = (char *)"cerno-telemetry";
        for (int i = 0; i < argc; ++i) exec_args[i + 1] = argv[i];
        exec_args[argc + 1] = NULL;
        execvp("cerno-telemetry", exec_args);
        fprintf(stderr, "cerno telemetry: `cerno-telemetry` helper not found on PATH (%s)\n", strerror(errno));
        free(exec_args);
        return 127;
    }
    fprintf(stderr, "cerno telemetry: unknown subcommand '%s' (try status|local|share|export|validate|index|prune)\n", sub);
    return 1;
}
