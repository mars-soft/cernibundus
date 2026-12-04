/* Cerno head decoder, domain-anchor reconciliation, --sift CLI, and signal forwarder. */

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

typedef struct {
    int best_state;
    float confidence;
    float margin;
    int srv_ready;
    int outcome_idx;
    int prompt_b;
    int hang_l;
    int auth_req;
    float auth_margin;
    int rk_idx;
    float rk_margin;
    int gc_idx;
    float gc_margin;
} DecodedCernos;

static const char *STATE_NAMES[5] = {"RUNNING", "SUCCEEDED", "FAILED", "NEEDS_INPUT", "STUCK_LOOP"};
static const char *OUTCOME_NAMES[3] = {"IN_PROGRESS", "PASS", "FAIL"};
static const char *RK_NAMES[3] = {"NORMAL", "OOM_KILLED", "DISK_FULL"};
static const char *GC_NAMES[3] = {"NORMAL", "MERGE_CONFLICT", "REJECTED_OR_LOCK"};

static float cerno_outcome_fail_prob_f32(float l0, float l1, float l2) {
    float lmax = l0 > l1 ? l0 : l1;
    if (l2 > lmax) lmax = l2;
    float e0 = expf(l0 - lmax), e1 = expf(l1 - lmax), e2 = expf(l2 - lmax);
    return e2 / (e0 + e1 + e2);
}

static DecodedCernos decode_all_cernos_ex(const float logits[TOTAL_LOGITS], float eof_thresh) {
    DecodedCernos d;
    int best_s = 0, second_s = 1;
    if (logits[1] > logits[0]) {
        best_s = 1;
        second_s = 0;
    }
    for (int k = 2; k < 5; ++k) {
        if (logits[k] > logits[best_s]) {
            second_s = best_s;
            best_s = k;
        } else if (logits[k] > logits[second_s]) {
            second_s = k;
        }
    }
    float max_l = logits[best_s];
    float sum_exp = 0.0f;
    for (int k = 0; k < 5; ++k) sum_exp += expf(logits[k] - max_l);
    d.best_state = best_s;
    d.confidence = 1.0f / sum_exp;
    d.margin = logits[best_s] - logits[second_s];
    d.srv_ready = (logits[6] > logits[5]) ? 1 : 0;
    if (eof_thresh > 0.0f && eof_thresh < 1.0f && fabsf(eof_thresh - 0.50f) > 1e-4f) {
        float p_fail = cerno_outcome_fail_prob_f32(logits[7], logits[8], logits[9]);
        d.outcome_idx = (p_fail >= eof_thresh) ? 2 : ((logits[8] > logits[7]) ? 1 : 0);
    } else {
        d.outcome_idx = 0;
        if (logits[8] > logits[7 + d.outcome_idx]) d.outcome_idx = 1;
        if (logits[9] > logits[7 + d.outcome_idx]) d.outcome_idx = 2;
    }
    d.prompt_b = (logits[11] > logits[10]) ? 1 : 0;
    d.hang_l = (logits[13] > logits[12]) ? 1 : 0;
    d.auth_req = (logits[15] > logits[14]) ? 1 : 0;
    d.auth_margin = logits[15] - logits[14];
    d.rk_idx = 0;
    if (logits[17] > logits[16 + d.rk_idx]) d.rk_idx = 1;
    if (logits[18] > logits[16 + d.rk_idx]) d.rk_idx = 2;
    d.rk_margin = logits[16 + d.rk_idx] - logits[16];
    d.gc_idx = 0;
    if (logits[20] > logits[19 + d.gc_idx]) d.gc_idx = 1;
    if (logits[21] > logits[19 + d.gc_idx]) d.gc_idx = 2;
    d.gc_margin = logits[19 + d.gc_idx] - logits[19];
    return d;
}

static DecodedCernos decode_all_cernos(const float logits[TOTAL_LOGITS]) {
    return decode_all_cernos_ex(logits, 0.50f);
}

static int str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static const char *strrstr_last(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return NULL;
    const char *last = NULL;
    const char *p = strstr(hay, needle);
    while (p) {
        last = p;
        p = strstr(p + 1, needle);
    }
    return last;
}

static int buf_contains_lit(const char *buf, size_t len, const char *lit) {
    size_t n = strlen(lit);
    if (!buf || n == 0 || len < n) return 0;
    for (size_t i = 0; i + n <= len; ++i) {
        if (buf[i] == lit[0] && memcmp(buf + i, lit, n) == 0) return 1;
    }
    return 0;
}

static int has_startup_bind_error(const char *buf, size_t len) {
    if (!buf || len == 0) return 0;
    return (buf_contains_lit(buf, len, "EADDRINUSE") ||
            buf_contains_lit(buf, len, "EADDRNOTAVAIL") ||
            buf_contains_lit(buf, len, "Address already in use") ||
            buf_contains_lit(buf, len, "address already in use") ||
            buf_contains_lit(buf, len, "is already in use") ||
            buf_contains_lit(buf, len, "bind: permission denied") ||
            buf_contains_lit(buf, len, "Error: listen ") ||
            buf_contains_lit(buf, len, "Unhandled 'error' event"));
}

static void reconcile_domain_anchors(const char *tail_str, int exit_code, int process_exited, DecodedCernos *d) {
    if (process_exited) {
        if (exit_code == 0) {
            d->best_state = 1; /* SUCCEEDED */
            d->outcome_idx = 1; /* PASS */
            d->srv_ready = 0;
            d->prompt_b = 0;
            d->hang_l = 0;
            d->auth_req = 0;
            d->rk_idx = 0;
            d->gc_idx = 0;
        } else {
            d->best_state = 2; /* FAILED */
            d->outcome_idx = 2; /* FAIL */
            d->srv_ready = 0;
            d->prompt_b = 0;
            d->hang_l = 0;
        }
        return;
    }
    if (!tail_str) return;
    /* Preserve explicit ship-queue job protocol framing (`QUEUED job=`, `DONE job=`, `FAILED reason=`, action gates) */
    int has_sq = (
        strstr(tail_str, "QUEUED job=") != NULL ||
        strstr(tail_str, "WAITING_WATCHER") != NULL ||
        strstr(tail_str, "STARTED job=") != NULL ||
        strstr(tail_str, "DONE job=") != NULL ||
        strstr(tail_str, "FAILED reason=") != NULL ||
        strstr(tail_str, "QUIET job=") != NULL ||
        strstr(tail_str, "WATCHER_LOST ") != NULL ||
        strstr(tail_str, "NEEDS_DEPENDENCIES job=") != NULL ||
        strstr(tail_str, "NEEDS_ROOT job=") != NULL ||
        strstr(tail_str, "ACTION_REQUIRED job=") != NULL
    );
    if (has_sq) {
        const char *last_done = strrstr_last(tail_str, "DONE job=");
        const char *last_fail = strrstr_last(tail_str, "FAILED reason=");
        const char *last_quiet = strrstr_last(tail_str, "QUIET job=");
        if (!last_quiet) last_quiet = strrstr_last(tail_str, "WATCHER_LOST ");
        const char *last_gate = strrstr_last(tail_str, "ACTION_REQUIRED job=");
        const char *last_nd = strrstr_last(tail_str, "NEEDS_DEPENDENCIES job=");
        const char *last_nr = strrstr_last(tail_str, "NEEDS_ROOT job=");
        if (last_nd && (!last_gate || last_nd > last_gate)) last_gate = last_nd;
        if (last_nr && (!last_gate || last_nr > last_gate)) last_gate = last_nr;
        const char *last_run = strrstr_last(tail_str, "STARTED job=");
        const char *last_ww = strrstr_last(tail_str, "WAITING_WATCHER");
        if (last_ww && (!last_run || last_ww > last_run)) last_run = last_ww;
        const char *winner = NULL;
        int win_type = 0;
        if (last_done && (!winner || last_done > winner)) { winner = last_done; win_type = 1; }
        if (last_fail && (!winner || last_fail > winner)) { winner = last_fail; win_type = 2; }
        if (last_quiet && (!winner || last_quiet > winner)) { winner = last_quiet; win_type = 4; }
        if (last_gate && (!winner || last_gate > winner) && (!last_run || last_gate > last_run)) { winner = last_gate; win_type = 3; }
        if (win_type == 1) {
            d->best_state = 1; d->outcome_idx = 1; d->prompt_b = 0; d->hang_l = 0;
        } else if (win_type == 2) {
            d->best_state = 2; d->outcome_idx = 2; d->prompt_b = 0; d->hang_l = 0;
        } else if (win_type == 3) {
            d->best_state = 3; d->outcome_idx = 0; d->prompt_b = 1; d->hang_l = 0;
            if (d->margin < 2.0f) d->margin = 2.0f;
        } else if (win_type == 4) {
            d->best_state = 4; d->outcome_idx = 0; d->hang_l = 1;
        } else if (!d->prompt_b) {
            d->best_state = 0; d->outcome_idx = 0; d->srv_ready = 0; d->hang_l = 0;
        }
        return;
    }
    if (d->best_state == 0) {
        if (d->prompt_b) {
            d->best_state = 3; /* NEEDS_INPUT */
            if (d->margin < 2.0f) d->margin = 2.0f;
        } else if (d->hang_l) {
            d->best_state = 4; /* STUCK_LOOP */
            if (d->margin < 2.0f) d->margin = 2.0f;
        }
    }
}

static void run_cli_sift_ex(
    const CernibundusModel *model,
    const char *tool_name,
    const char *text,
    float dt_ms,
    int is_stderr,
    int has_exit_code,
    int exit_code,
    double t0_ns
) {
    char tname_safe[64];
    size_t ti = 0;
    const char *tsrc = (tool_name && *tool_name) ? tool_name : "cerno.state";
    for (size_t k = 0; tsrc[k] && ti + 1 < sizeof(tname_safe); ++k) {
        char ch = tsrc[k];
        if (isalnum((unsigned char)ch) || ch == '.' || ch == '_' || ch == '-') tname_safe[ti++] = ch;
    }
    tname_safe[ti] = '\0';
    const char *tname = tname_safe[0] ? tname_safe : "cerno.state";
    size_t raw_len = strlen(text);
    if (raw_len == 0 && !has_exit_code) {
        double ovh_us = (now_ns() - t0_ns) / 1e3;
        printf("{\n");
        printf("  \"tool\": \"%s\",\n", tname);
        printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
        printf("  \"cerno_overhead_us\": %.2f,\n", ovh_us);
        printf("  \"cerno.state\": \"RUNNING\",\n");
        printf("  \"cerno_state\": \"RUNNING\",\n");
        printf("  \"confidence\": 1.0000,\n");
        printf("  \"logit_margin\": 10.0000,\n");
        printf("  \"should_interrupt\": false,\n");
        printf("  \"cerno.server_ready\": false,\n");
        printf("  \"cerno_server_ready\": false,\n");
        printf("  \"cerno.outcome\": \"IN_PROGRESS\",\n");
        printf("  \"cerno_outcome\": \"IN_PROGRESS\",\n");
        printf("  \"cerno.prompt\": false,\n");
        printf("  \"cerno_prompt\": false,\n");
        printf("  \"cerno.hang_loop\": false,\n");
        printf("  \"cerno_hang_loop\": false,\n");
        printf("  \"cerno.auth_required\": false,\n");
        printf("  \"cerno_auth_required\": false,\n");
        printf("  \"cerno.resource_kill\": \"NORMAL\",\n");
        printf("  \"cerno_resource_kill\": \"NORMAL\",\n");
        printf("  \"cerno.git_conflict\": \"NORMAL\",\n");
        printf("  \"cerno_git_conflict\": \"NORMAL\"\n");
        printf("}\n");
        return;
    }
    CernibundusState st;
    cerno_reset_state(&st);
    CernibundusStreamParser parser;
    cerno_parser_init(&parser);
    int cap = (int)(raw_len * 3 + 32);
    uint16_t *toks = (uint16_t *)malloc((size_t)cap * sizeof(uint16_t));
    if (!toks) exit(1);

    int n_toks = cerno_parser_feed(&parser, (const uint8_t *)text, (int)raw_len, is_stderr, 0.0f, 1, toks, cap);
    if (dt_ms >= 10000.0f && n_toks < cap) {
        toks[n_toks++] = TOK_DT_10S_IDLE;
    } else if (dt_ms >= 1000.0f && n_toks < cap) {
        toks[n_toks++] = TOK_DT_2S;
    } else if (dt_ms >= 100.0f && n_toks < cap) {
        toks[n_toks++] = TOK_DT_100MS;
    }
    if (has_exit_code && n_toks < cap) {
        toks[n_toks++] = exit_code_to_token(exit_code);
    }

    cerno_step_trunk_chunk(model, &st, toks, n_toks);
    float logits[TOTAL_LOGITS];
    cerno_eval_cernos(model, &st, logits);
    free(toks);

    DecodedCernos d = decode_all_cernos_ex(logits, model->cutoffs.sift_thresh);
    reconcile_domain_anchors(text, exit_code, has_exit_code, &d);

    int should_int = (d.best_state != 0 && d.margin >= 1.0f) ? 1 : 0;
    double ovh_us = (now_ns() - t0_ns) / 1e3;
    printf("{\n");
    printf("  \"tool\": \"%s\",\n", tname);
    printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
    printf("  \"cerno_overhead_us\": %.2f,\n", ovh_us);
    printf("  \"cerno.state\": \"%s\",\n", STATE_NAMES[d.best_state]);
    printf("  \"cerno_state\": \"%s\",\n", STATE_NAMES[d.best_state]);
    printf("  \"confidence\": %.4f,\n", d.confidence);
    printf("  \"logit_margin\": %.4f,\n", d.margin);
    printf("  \"should_interrupt\": %s,\n", should_int ? "true" : "false");
    printf("  \"cerno.server_ready\": %s,\n", d.srv_ready ? "true" : "false");
    printf("  \"cerno_server_ready\": %s,\n", d.srv_ready ? "true" : "false");
    printf("  \"cerno.outcome\": \"%s\",\n", OUTCOME_NAMES[d.outcome_idx]);
    printf("  \"cerno_outcome\": \"%s\",\n", OUTCOME_NAMES[d.outcome_idx]);
    printf("  \"cerno.prompt\": %s,\n", d.prompt_b ? "true" : "false");
    printf("  \"cerno_prompt\": %s,\n", d.prompt_b ? "true" : "false");
    printf("  \"cerno.hang_loop\": %s,\n", d.hang_l ? "true" : "false");
    printf("  \"cerno_hang_loop\": %s,\n", d.hang_l ? "true" : "false");
    printf("  \"cerno.auth_required\": %s,\n", d.auth_req ? "true" : "false");
    printf("  \"cerno_auth_required\": %s,\n", d.auth_req ? "true" : "false");
    printf("  \"cerno.resource_kill\": \"%s\",\n", RK_NAMES[d.rk_idx]);
    printf("  \"cerno_resource_kill\": \"%s\",\n", RK_NAMES[d.rk_idx]);
    printf("  \"cerno.git_conflict\": \"%s\",\n", GC_NAMES[d.gc_idx]);
    printf("  \"cerno_git_conflict\": \"%s\"\n", GC_NAMES[d.gc_idx]);
    printf("}\n");
}

static void run_cli_sift(const CernibundusModel *model, const char *tool_name, const char *text, float dt_ms, int is_stderr, double t0_ns) {
    run_cli_sift_ex(model, tool_name, text, dt_ms, is_stderr, 0, 0, t0_ns);
}

static volatile sig_atomic_t g_child_pgid = 0;

static void forward_sig_handler(int sig) {
    pid_t pg = (pid_t)g_child_pgid;
    if (pg > 0) {
        kill(-pg, sig);
    }
}

