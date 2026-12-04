/* Binary parity vector verification and microsecond latency benchmark suite. */

static int run_parity_and_bench(CernibundusModel *model, const char *parity_path) {
    FILE *vf = fopen(parity_path, "rb");
    if (!vf) {
        perror("fopen parity_vectors.bin");
        cerno_free_model(model);
        return 1;
    }
    uint32_t num_vecs = 0;
    must_read(&num_vecs, sizeof(uint32_t), 1, vf);

    CernibundusState st, st_single;
    float max_abs_diff_vs_fp32 = 0.0f;
    float max_abs_diff_vs_ref = 0.0f;
    float max_chunk_vs_single_diff = 0.0f;
    float max_probe_diff = 0.0f;
    int top1_matches = 0;

    for (uint32_t v = 0; v < num_vecs; ++v) {
        uint32_t hdr[2];
        must_read(hdr, sizeof(uint32_t), 2, vf);
        uint32_t seq_len = hdr[0];
        if (seq_len == 0) { fprintf(stderr, "Empty parity vector sequence\n"); exit(1); }
        uint16_t *toks = (uint16_t *)malloc(seq_len * sizeof(uint16_t));
        if (!toks) exit(1);
        float ref_fp32[TOTAL_LOGITS];
        float ref_int8[TOTAL_LOGITS];
        must_read(toks, sizeof(uint16_t), seq_len, vf);
        must_read(ref_fp32, sizeof(float), TOTAL_LOGITS, vf);
        must_read(ref_int8, sizeof(float), TOTAL_LOGITS, vf);

        cerno_reset_state(&st);
        cerno_step_trunk_chunk(model, &st, toks, (int)seq_len);
        float out_logits[TOTAL_LOGITS];
        cerno_eval_cernos(model, &st, out_logits);

        /* Verify single-token stepping and non-mutating cerno_probe_token equivalence */
        cerno_reset_state(&st_single);
        for (uint32_t i = 0; i + 1 < seq_len; ++i) {
            cerno_step_trunk_token(model, &st_single, toks[i]);
        }
        float probe_logits[TOTAL_LOGITS];
        cerno_probe_token(model, &st_single, toks[seq_len - 1], probe_logits);
        cerno_step_trunk_token(model, &st_single, toks[seq_len - 1]);
        float single_logits[TOTAL_LOGITS];
        cerno_eval_cernos(model, &st_single, single_logits);

        const float *target_ref = (model->version == 2) ? ref_int8 : ref_fp32;
        for (int i = 0; i < TOTAL_LOGITS; ++i) {
            float df = fabsf(out_logits[i] - ref_fp32[i]);
            if (df > max_abs_diff_vs_fp32) max_abs_diff_vs_fp32 = df;
            float dr = fabsf(out_logits[i] - target_ref[i]);
            if (dr > max_abs_diff_vs_ref) max_abs_diff_vs_ref = dr;
            float dc = fabsf(out_logits[i] - single_logits[i]);
            if (dc > max_chunk_vs_single_diff) max_chunk_vs_single_diff = dc;
            float dp = fabsf(probe_logits[i] - single_logits[i]);
            if (dp > max_probe_diff) max_probe_diff = dp;
        }

        int pred_cls = 0, ref_cls = 0;
        for (int k = 1; k < 5; ++k) {
            if (out_logits[k] > out_logits[pred_cls]) pred_cls = k;
            if (ref_fp32[k] > ref_fp32[ref_cls]) ref_cls = k;
        }
        if (pred_cls == ref_cls) top1_matches++;
        free(toks);
    }

    /* Verify all 12 adversarial differential parser cases against Python StatefulStreamParser */
    uint32_t num_parser_cases = 0;
    must_read(&num_parser_cases, sizeof(uint32_t), 1, vf);
    uint32_t parser_matches = 0;
    for (uint32_t pc = 0; pc < num_parser_cases; ++pc) {
        uint32_t num_chunks = 0;
        must_read(&num_chunks, sizeof(uint32_t), 1, vf);
        CernibundusStreamParser parser;
        cerno_parser_init(&parser);
        uint16_t got_toks[1024];
        int got_len = 0;

        for (uint32_t c = 0; c < num_chunks; ++c) {
            uint32_t raw_len = 0, is_err = 0, fl = 0;
            float dt_ms = 0.0f;
            must_read(&raw_len, sizeof(uint32_t), 1, vf);
            must_read(&is_err, sizeof(uint32_t), 1, vf);
            must_read(&dt_ms, sizeof(float), 1, vf);
            must_read(&fl, sizeof(uint32_t), 1, vf);
            uint8_t *raw = (raw_len > 0) ? (uint8_t *)malloc(raw_len) : NULL;
            if (raw_len > 0) must_read(raw, 1, raw_len, vf);
            got_len += cerno_parser_feed(&parser, raw, (int)raw_len, (int)is_err, dt_ms, (int)fl, got_toks + got_len, 1024 - got_len);
            free(raw);
        }

        uint32_t exp_len = 0;
        must_read(&exp_len, sizeof(uint32_t), 1, vf);
        uint16_t *exp_toks = (uint16_t *)malloc(exp_len * sizeof(uint16_t));
        must_read(exp_toks, sizeof(uint16_t), exp_len, vf);

        int ok = ((uint32_t)got_len == exp_len) && (memcmp(got_toks, exp_toks, exp_len * sizeof(uint16_t)) == 0);
        if (ok) {
            parser_matches++;
        } else {
            fprintf(stderr, "Parser mismatch on case %u: got_len=%d exp_len=%u\n", pc, got_len, exp_len);
        }
        free(exp_toks);
    }
    fclose(vf);

    if (parser_matches != num_parser_cases || top1_matches != (int)num_vecs ||
        max_abs_diff_vs_ref > 1e-4f || max_chunk_vs_single_diff > 1e-4f || max_probe_diff > 1e-5f) {
        fprintf(stderr, "PARITY GATE FAILED: parser=%u/%u top1=%d/%u ref_diff=%.6f chunk_diff=%.6f probe_diff=%.6f\n",
                parser_matches, num_parser_cases, top1_matches, num_vecs,
                max_abs_diff_vs_ref, max_chunk_vs_single_diff, max_probe_diff);
        cerno_free_model(model);
        return 1;
    }

    cerno_reset_state(&st);
    float logits[TOTAL_LOGITS * 25];
    uint16_t dummy_seq[256];
    for (int i = 0; i < 256; ++i) dummy_seq[i] = (uint16_t)(32 + (i % 90));
    cerno_step_trunk_chunk(model, &st, dummy_seq, 256);

    const int iters_1b = 10000;
    double t0 = now_ns();
    for (int i = 0; i < iters_1b; ++i) {
        cerno_step_trunk_token(model, &st, (uint16_t)(48 + (i & 63)));
    }
    double trunk_1b_us = (now_ns() - t0) / (double)iters_1b / 1000.0;

    t0 = now_ns();
    for (int i = 0; i < iters_1b; ++i) {
        cerno_step_trunk_token(model, &st, (uint16_t)(48 + (i & 63)));
        cerno_eval_cernos(model, &st, logits);
    }
    double full_1b_us = (now_ns() - t0) / (double)iters_1b / 1000.0;

    t0 = now_ns();
    for (int i = 0; i < iters_1b; ++i) {
        cerno_probe_token(model, &st, TOK_DT_2S, logits);
        st.last_x[0] += logits[0] * 1e-12f;
    }
    double probe_1b_us = (now_ns() - t0) / (double)iters_1b / 1000.0;

    const int iters_32b = 4000;
    t0 = now_ns();
    for (int i = 0; i < iters_32b; ++i) {
        cerno_step_trunk_chunk(model, &st, dummy_seq + (i & 31), 32);
        cerno_eval_cernos(model, &st, logits);
    }
    double chunk_32b_us = (now_ns() - t0) / (double)iters_32b / 1000.0;

    const int iters_256b = 1000;
    t0 = now_ns();
    for (int i = 0; i < iters_256b; ++i) {
        cerno_reset_state(&st);
        cerno_step_trunk_chunk(model, &st, dummy_seq, 256);
        cerno_eval_cernos(model, &st, logits);
    }
    double win_256b_us = (now_ns() - t0) / (double)iters_256b / 1000.0;

    CernoWeights *distinct_cernos = (CernoWeights *)aligned_alloc_32_checked(100 * sizeof(CernoWeights));
    for (int h = 0; h < 100; ++h) {
        distinct_cernos[h] = model->cernos[h % NUM_CERNOS];
        distinct_cernos[h].fc2_b[0] += (float)h * 1e-7f;
    }

    const int iters_cernos = 40000;
    int cerno_counts[5] = {1, 5, 10, 50, 100};
    double cerno_us[5];
    for (int hc = 0; hc < 5; ++hc) {
        int nh = cerno_counts[hc];
        int it = iters_cernos / (nh > 10 ? 5 : 1);
        t0 = now_ns();
        for (int i = 0; i < it; ++i) {
            eval_cerno_bank_from_pair(model, st.pool_state, st.last_x, distinct_cernos, nh, logits);
            st.last_x[0] += logits[0] * 1e-12f;
        }
        cerno_us[hc] = (now_ns() - t0) / (double)it / 1000.0;
    }

    printf("{\n");
    printf("  \"engine\": \"cernibundus_c11_avx2_%s\",\n", model->version == 2 ? "int8" : "fp32");
    printf("  \"parser_differential_cases\": \"%u/%u\",\n", parser_matches, num_parser_cases);
    printf("  \"max_abs_logit_diff_vs_ref\": %.6f,\n", max_abs_diff_vs_ref);
    printf("  \"max_abs_logit_diff_vs_pytorch_fp32\": %.6f,\n", max_abs_diff_vs_fp32);
    printf("  \"max_chunk_vs_single_diff\": %.6f,\n", max_chunk_vs_single_diff);
    printf("  \"max_probe_vs_step_diff\": %.6f,\n", max_probe_diff);
    printf("  \"top1_parity_matches\": \"%d/%u\",\n", top1_matches, num_vecs);
    printf("  \"state_bytes\": %zu,\n", sizeof(CernibundusState));
    printf("  \"trunk_1B_step_us\": %.3f,\n", trunk_1b_us);
    printf("  \"step_1B_with_5cernos_us\": %.3f,\n", full_1b_us);
    printf("  \"probe_silence_1B_nonmutating_us\": %.3f,\n", probe_1b_us);
    printf("  \"chunk_32B_with_5cernos_us\": %.3f,\n", chunk_32b_us);
    printf("  \"window_256B_with_5cernos_us\": %.3f,\n", win_256b_us);
    printf("  \"readout_1cerno_us\": %.3f,\n", cerno_us[0]);
    printf("  \"readout_5cernos_only_us\": %.3f,\n", cerno_us[1]);
    printf("  \"readout_10cernos_us\": %.3f,\n", cerno_us[2]);
    printf("  \"readout_50cernos_l3_us\": %.3f,\n", cerno_us[3]);
    printf("  \"readout_100cernos_l3_us\": %.3f,\n", cerno_us[4]);
    printf("  \"single_cerno_marginal_l3_us\": %.3f\n", (cerno_us[4] - cerno_us[0]) / 99.0);
    printf("}\n");

    free(distinct_cernos);
    cerno_free_model(model);
    return 0;
}
