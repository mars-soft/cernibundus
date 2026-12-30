/*
 * cernibundus_o1.c — Zero-Dependency Pure C11 + AVX2/FMA O(1) Stream Sifting Engine
 *
 * From Latin "cernibundus" ("actively sifting and discerning") and "cerno" ("I discern").
 *
 * Implements:
 *   1. Exact Python-Parity CernibundusStreamParser (per-channel pending tail buffer, OSC strip,
 *      CSI/SGR exact tokenizer, CRLF normalization, and <BOS>/<DT>/<STDOUT|STDERR> ordering)
 *   2. Exact O(1) CernibundusSSM trunk + Cerno head bank inference engine (FP32 & W8A32 INT8)
 *      - Compact 38.27 KB O(1) state (packed 45-row circular ring buffer for d=1,2,4,8)
 *      - 8-wide AVX2 Cody-Waite polynomial exp256_ps / silu256_ps / sigmoid256_ps / tanh256_ps
 *      - L1-pinned 3-row x 4-token AVX2 chunk GEMM & 4-row unrolled INT8 AVX2 GEMV
 *      - Non-mutating O(1) `cerno_probe_token` for zero-copy silence probing
 *      - Shared Cernibundus Trunk + N Distinct Cerno Heads evaluator (pre-folded RMSNorm weights)
 *   3. Direct CLI tool invocation (`--sift "<text>" [--dt-ms <ms>] [--stderr]`) emitting
 *      clean `cerno.state` / `cerno_state` JSON in < 1 ms.
 *   4. Universal Process & Shell Supervisor (`cerno-exec` / `/bin/bash` / `/bin/sh` wrapper).
 *
 * Node 41 copy of nodes/16-no-repeat-feature/native/cernibundus_o1.c (sha256 118b9601...0732).
 * Only change: the optional command attention sublayer (command_attention.inc.c), its state, its
 * header flag (bit 1) and its three call sites. Files without the flag run as before.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pwd.h>
#include <sched.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

extern char **environ;

#include "cerno_types.inc.c"
#include "cerno_parser.inc.c"
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
#include "cerno_avx2_pack.inc.c"
#include "cerno_avx2_math.inc.c"
#include "cerno_ssm_infer.inc.c"
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#pragma GCC pop_options
#endif
#include "cerno_model_loader.inc.c"
#include "cerno_sift_policy.inc.c"
#include "cerno_proc_inspect.inc.c"
#include "cerno_proc_wait.inc.c"
#include "cerno_proc_io.inc.c"
#include "cerno_agent_detect.inc.c"
#include "cerno_cmd_bypass.inc.c"
#include "cerno_user_delegate.inc.c"
#include "cerno_reaper_guidance.inc.c"
#include "cerno_sha256_config.inc.c"
#include "capture_telemetry.inc.c"
#include "cerno_telemetry_cli.inc.c"
#include "cerno_live_status.inc.c"
#include "cerno_exec_monitor.inc.c"
#include "cerno_stall_watch.inc.c"
#include "cerno_prompt_watch.inc.c"
#include "cerno_exec_finish.inc.c"
#include "cerno_exec_run.inc.c"
#include "cerno_acp_harness.inc.c"
#include "cerno_monitor_guard.inc.c"
#include "cerno_hooks_tail.inc.c"
#include "cerno_parity_bench.inc.c"

int main(int argc, char **argv) {
    const char *prog = strrchr(argv[0], '/');
    prog = prog ? (prog + 1) : argv[0];
    while (*prog == '-') prog++;
    /* When installed as `/usr/bin/bash` (or when /proc is unmounted and argv[0] is not cerno*),
     * NEVER fall through to the cerno model CLI: exec real GNU bash with PID-scoped depth guard.
     * Privileged (root/setuid/setgid/AT_SECURE) callers always bypass wrapping and ignore CERNO_REAL_SHELL. */
    int exe_bash = cerno_exe_is_bash_wrapper();
    if (exe_bash == 1 || (exe_bash < 0 && strncmp(prog, "cerno", 5) != 0)) {
        if (exe_bash == 1 && !cerno_is_privileged_proc() && strcmp(prog, "bash") == 0) {
            int has_trace = 0;
            const char *cmd_str = cerno_extract_wrap_dash_c(argc, argv, &has_trace);
            if (cmd_str && cerno_is_agent_process()) {
                cerno_try_exec_user_delegate(argc, argv);
                if (!cerno_cmd_should_bypass(cmd_str, !has_trace)) {
                    return run_cerno_exec(resolve_default_model_path(), prog, argc - 1, &argv[1], 1, 0);
                }
            }
        }
        return cerno_exec_real_shell(0, argv);
    }
    if (strcmp(prog, "cerno-bash-delegate") == 0) {
        if (argc <= 1) return 127;
        char **orig_argv = &argv[1];
        int orig_argc = argc - 1;
        const char *orig_prog = strrchr(orig_argv[0], '/');
        orig_prog = orig_prog ? (orig_prog + 1) : orig_argv[0];
        g_cerno_strict_real_shell = 1;
        if (cerno_is_privileged_proc() || strcmp(orig_prog, "bash") != 0 ||
            !cerno_should_wrap_shell(orig_argc, orig_argv)) {
            return cerno_exec_real_shell(0, orig_argv);
        }
        return run_cerno_exec(
            cerno_resolve_delegated_model_path(), "bash", orig_argc - 1, &orig_argv[1], 1, 0
        );
    }
    if (strcmp(prog, "cerno-monitor-guard") == 0 || (argc >= 2 && strcmp(argv[1], "--monitor-guard") == 0)) {
        return run_cerno_monitor_guard_c();
    }
    if (strcmp(prog, "cerno-post-hook") == 0 || (argc >= 2 && strcmp(argv[1], "--post-hook") == 0)) {
        return run_cerno_post_hook_c(resolve_default_model_path());
    }
    if (strcmp(prog, "cernibundus-mcp") == 0) {
        exec_cerno_mcp_server();
        perror("cernibundus-mcp");
        return 1;
    }
    if (strcmp(prog, "cerno-acp-harness") == 0 || (argc >= 2 && strcmp(argv[1], "--acp-harness") == 0)) {
        int arg_idx = (strcmp(prog, "cerno-acp-harness") == 0) ? 1 : 2;
        if (arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) arg_idx++;
        if (arg_idx >= argc) {
            fprintf(stderr, "Usage: cerno-acp-harness [--] <localharness_binary> [args...]\n");
            return 1;
        }
        return run_cerno_acp_harness(resolve_default_model_path(), argc - arg_idx, &argv[arg_idx]);
    }
    /* Direct `cerno` binary invocation (zero-shell, zero-Python C11 entrypoint) */
    if (strcmp(prog, "cerno") == 0) {
        if (argc >= 2 && (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "-V") == 0)) {
            printf("cerno 2.2.0 (s4_preeos_v4 cernibundus_c11_avx2_int8)\n");
            return 0;
        }
        if (argc <= 1 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
            printf("cerno — Zero-Dependency C11 + AVX2 O(1) Stream Sifting CLI (s4_preeos_v4)\n");
            printf("Usage:\n");
            printf("  cerno watch [--monitor] [--log <file>] [--fail-fast] [--wake-on-alert | --no-wake-on-alert | --stream] [--keep-alive] [--stall-timeout <sec>] [--max-wait <sec>] [--cwd <dir>] [--passthrough] -- <cmd> [args...]\n");
            printf("  cerno tail [--monitor] [-F] [-n <lines> | -c <bytes>] [--pid <pid>] [--fail-fast] [--wake-on-alert | --no-wake-on-alert | --stream] [--stall-timeout <sec>] [--max-wait <sec>] <logfile>\n");
            printf("  cerno sift [cerno.state] [--stderr] [--dt-ms <ms>] [\"<text>\"]\n");
            printf("  cerno telemetry status|local|share|export|validate|index|prune [args...]\n");
            printf("  cerno acp-harness -- <localharness_binary> [args...]\n");
            return 0;
        }
        if (strcmp(argv[1], "telemetry") == 0) {
            return run_cerno_telemetry_cli(argc - 2, &argv[2]);
        }
        if (strcmp(argv[1], "watch") == 0) {
            argv[1] = (char *)"--watch-cli";
        } else if (strcmp(argv[1], "sift") == 0 || strncmp(argv[1], "cerno.", 6) == 0 || strncmp(argv[1], "cerno_", 6) == 0) {
            /* Shift args into --sift-cli handling below */
            double t0_ns = now_ns();
            int i = 1;
            if (strcmp(argv[i], "sift") == 0) i++;
            const char *tool_name = "cerno.state";
            if (i < argc && (strncmp(argv[i], "cerno.", 6) == 0 || strncmp(argv[i], "cerno_", 6) == 0)) {
                tool_name = argv[i++];
            }
            const char *text_arg = NULL;
            float dt_ms = 0.0f;
            int is_stderr = 0;
            int has_ec = 0;
            int ec_val = 0;
            const char *cmd_watch = NULL;
            const char *cwd = NULL;
            double max_wait_s = 20.0;
            while (i < argc) {
                if (strcmp(argv[i], "--stderr") == 0) { is_stderr = 1; i++; }
                else if ((strcmp(argv[i], "--dt-ms") == 0 || strcmp(argv[i], "--dt_ms") == 0) && i + 1 < argc) { dt_ms = (float)atof(argv[i + 1]); i += 2; }
                else if ((strcmp(argv[i], "--silence-sec") == 0 || strcmp(argv[i], "--trailing-silence-sec") == 0) && i + 1 < argc) { dt_ms = (float)(atof(argv[i + 1]) * 1000.0); i += 2; }
                else if ((strcmp(argv[i], "--exit-code") == 0 || strcmp(argv[i], "--exit_code") == 0) && i + 1 < argc) { has_ec = 1; ec_val = atoi(argv[i + 1]); i += 2; }
                else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) { text_arg = argv[i + 1]; i += 2; }
                else if (strcmp(argv[i], "--command") == 0 && i + 1 < argc) { cmd_watch = argv[i + 1]; i += 2; }
                else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) { cwd = argv[i + 1]; i += 2; }
                else if (strcmp(argv[i], "--max-wait-sec") == 0 && i + 1 < argc) { max_wait_s = atof(argv[i + 1]); i += 2; }
                else if (argv[i][0] != '-' && !text_arg) { text_arg = argv[i++]; }
                else { i++; }
            }
            if (cmd_watch) {
                char mw_buf[64];
                snprintf(mw_buf, sizeof(mw_buf), "%.0f", max_wait_s * 1000.0);
                setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
                if (cwd && chdir(cwd) != 0) { perror("cerno sift --command: chdir"); return 1; }
                char *sh_args[3] = {(char *)"-c", (char *)cmd_watch, NULL};
                return run_cerno_exec(resolve_default_model_path(), "cerno-sh", 2, sh_args, 0, 1);
            }
            char *stdin_buf = NULL;
            if (!text_arg) {
                size_t slen = 0;
                stdin_buf = read_stdin_all(&slen);
                text_arg = stdin_buf;
            }
            size_t tlen = strlen(text_arg);
            const char *sift_ptr = (tlen > 4096) ? (text_arg + tlen - 4096) : text_arg;
            CernibundusModel *model = cerno_load_model(resolve_default_model_path());
            run_cli_sift_ex(model, tool_name, sift_ptr, dt_ms, is_stderr, has_ec, ec_val, t0_ns);
            cerno_free_model(model);
            free(stdin_buf);
            return 0;
        } else if (strcmp(argv[1], "tail") == 0) {
            return run_cerno_tail_c(resolve_default_model_path(), argc - 2, &argv[2]);
        } else if (strcmp(argv[1], "acp-harness") == 0) {
            int arg_idx = 2;
            if (arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) arg_idx++;
            return run_cerno_acp_harness(resolve_default_model_path(), argc - arg_idx, &argv[arg_idx]);
        } else if (strcmp(argv[1], "mcp") == 0) {
            exec_cerno_mcp_server();
            perror("cerno mcp");
            return 1;
        } else if (strcmp(argv[1], "ship-watch") == 0) {
            char **py_argv = (char **)calloc((size_t)argc + 1, sizeof(char *));
            py_argv[0] = (char *)"cerno-cli";
            for (int i = 1; i < argc; ++i) py_argv[i] = argv[i];
            py_argv[argc] = NULL;
            execvp("cerno-cli", py_argv);
            perror("cerno ship-watch");
            return 1;
        }
    }
    /* If invoked via symlink named `bash` or `sh`: wrap ONLY agent -c invocations;
     * human terminals, login shells, root, scripts, and excluded ancestors exec real shell immediately. */
    if (strcmp(prog, "bash") == 0 || strcmp(prog, "sh") == 0) {
        int is_sh = (strcmp(prog, "sh") == 0);
        if (!cerno_should_wrap_shell(argc, argv)) {
            return cerno_exec_real_shell(is_sh, argv);
        }
        return run_cerno_exec(resolve_default_model_path(), prog, argc - 1, &argv[1], 1, 0);
    }
    /* Explicit `cerno-exec` or `cerno-sh` always runs transparent supervisor */
    if (strcmp(prog, "cerno-exec") == 0 || strcmp(prog, "cerno-sh") == 0) {
        if (argc <= 1 || strcmp(argv[1], "--version") == 0) {
            return cerno_exec_real_shell(0, argv);
        }
        int arg_idx = 1;
        if (strcmp(prog, "cerno-exec") == 0 && arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) {
            arg_idx++;
        }
        if (arg_idx >= argc) return 0;
        return run_cerno_exec(resolve_default_model_path(), prog, argc - arg_idx, &argv[arg_idx], 1, 0);
    }

    if (argc >= 2 && strcmp(argv[1], "--tail-cli") == 0) {
        return run_cerno_tail_c(resolve_default_model_path(), argc - 2, &argv[2]);
    }

    if (argc >= 2 && strcmp(argv[1], "--watch-cli") == 0) {
        int i = 2;
        int passthrough = 0;
        const char *cwd = NULL;
        while (i < argc && strncmp(argv[i], "-", 1) == 0 && strcmp(argv[i], "--") != 0) {
            if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
                printf("Usage: cerno watch [--monitor] [--log <file>] [--fail-fast] [--wake-on-alert | --no-wake-on-alert | --stream] [--keep-alive] [--stall-timeout <sec>] [--max-wait <sec>] [--cwd <dir>] [--passthrough] -- <cmd> [args...]\n");
                printf("  In --monitor mode, wake-on-alert is ON by default (OFF in Claude Monitor or with --no-wake-on-alert / --stream / CERNO_WAKE_ON_ALERT=0).\n");
                return 0;
            } else if (strcmp(argv[i], "--max-wait") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cerno watch: error: --max-wait requires a value\n");
                    return 2;
                }
                double mw_sec = 0.0;
                if (!parse_strict_nonneg_double(argv[i + 1], &mw_sec) || mw_sec > 1e12) {
                    fprintf(stderr, "cerno watch: error: invalid --max-wait value '%s'\n", argv[i + 1]);
                    return 2;
                }
                double mw_ms = mw_sec * 1000.0;
                if (mw_sec > 0.0 && mw_ms < 1.0) mw_ms = 1.0;
                char mw_buf[64];
                snprintf(mw_buf, sizeof(mw_buf), "%.0f", mw_ms);
                setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
                i += 2;
            } else if (strcmp(argv[i], "--stall-timeout") == 0 || strcmp(argv[i], "--stall-sec") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "cerno watch: error: %s requires a value\n", argv[i]);
                    return 2;
                }
                double st_sec = 0.0;
                if (!parse_strict_nonneg_double(argv[i + 1], &st_sec) || st_sec > 1e12) {
                    fprintf(stderr, "cerno watch: error: invalid %s value '%s'\n", argv[i], argv[i + 1]);
                    return 2;
                }
                double st_ms = st_sec * 1000.0;
                if (st_sec > 0.0 && st_ms < 1.0) st_ms = 1.0;
                char st_buf[64];
                snprintf(st_buf, sizeof(st_buf), "%.0f", st_ms);
                setenv("CERNO_STALL_MS", st_buf, 1);
                i += 2;
            } else if (strcmp(argv[i], "--keep-alive") == 0) {
                setenv("CERNO_KEEP_SERVER_ALIVE", "1", 1);
                i++;
            } else if (strcmp(argv[i], "--monitor") == 0) {
                setenv("CERNO_MONITOR_MODE", "1", 1);
                passthrough = 0;
                i++;
            } else if (strcmp(argv[i], "--fail-fast") == 0) {
                setenv("CERNO_FAIL_FAST", "1", 1);
                i++;
            } else if (strcmp(argv[i], "--wake-on-alert") == 0) {
                setenv("CERNO_WAKE_ON_ALERT", "1", 1);
                i++;
            } else if (strcmp(argv[i], "--no-wake-on-alert") == 0 || strcmp(argv[i], "--stream") == 0) {
                setenv("CERNO_WAKE_ON_ALERT", "0", 1);
                i++;
            } else if ((strcmp(argv[i], "--log") == 0 || strcmp(argv[i], "--tee") == 0) && i + 1 < argc) {
                setenv("CERNO_TEE_PATH", argv[i + 1], 1);
                i += 2;
            } else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
                cwd = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--passthrough") == 0) {
                passthrough = 1;
                i++;
            } else {
                i++;
            }
        }
        if (i < argc && strcmp(argv[i], "--") == 0) i++;
        if (i >= argc) {
            fprintf(stderr, "cerno watch: error: missing command\n");
            return 1;
        }
        if (cwd && chdir(cwd) != 0) {
            perror("cerno watch: chdir");
            return 1;
        }
        int rem_argc = argc - i;
        if (rem_argc == 1) {
            char *sh_args[3] = {(char *)"-c", argv[i], NULL};
            return run_cerno_exec(resolve_default_model_path(), "cerno-sh", 2, sh_args, passthrough, 1);
        }
        return run_cerno_exec(resolve_default_model_path(), "cerno-exec", rem_argc, &argv[i], passthrough, 1);
    }

    if (argc >= 2 && strcmp(argv[1], "--sift-cli") == 0) {
        double t0_ns = now_ns();
        int i = 2;
        if (i < argc && strcmp(argv[i], "sift") == 0) i++;
        const char *tool_name = "cerno.state";
        if (i < argc && (strncmp(argv[i], "cerno.", 6) == 0 || strncmp(argv[i], "cerno_", 6) == 0)) {
            tool_name = argv[i++];
        }
        const char *text_arg = NULL;
        float dt_ms = 0.0f;
        int is_stderr = 0;
        int has_ec = 0;
        int ec_val = 0;
        const char *cmd_watch = NULL;
        const char *cwd = NULL;
        double max_wait_s = 20.0;
        while (i < argc) {
            if (strcmp(argv[i], "--stderr") == 0) {
                is_stderr = 1;
                i++;
            } else if ((strcmp(argv[i], "--dt-ms") == 0 || strcmp(argv[i], "--dt_ms") == 0) && i + 1 < argc) {
                dt_ms = (float)atof(argv[i + 1]);
                i += 2;
            } else if ((strcmp(argv[i], "--silence-sec") == 0 || strcmp(argv[i], "--trailing-silence-sec") == 0) && i + 1 < argc) {
                dt_ms = (float)(atof(argv[i + 1]) * 1000.0);
                i += 2;
            } else if ((strcmp(argv[i], "--exit-code") == 0 || strcmp(argv[i], "--exit_code") == 0) && i + 1 < argc) {
                has_ec = 1;
                ec_val = atoi(argv[i + 1]);
                i += 2;
            } else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) {
                text_arg = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--command") == 0 && i + 1 < argc) {
                cmd_watch = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
                cwd = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--max-wait-sec") == 0 && i + 1 < argc) {
                max_wait_s = atof(argv[i + 1]);
                i += 2;
            } else if (argv[i][0] != '-' && !text_arg) {
                text_arg = argv[i++];
            } else {
                i++;
            }
        }
        if (cmd_watch) {
            char mw_buf[64];
            snprintf(mw_buf, sizeof(mw_buf), "%.0f", max_wait_s * 1000.0);
            setenv("CERNO_MAX_WAIT_MS", mw_buf, 1);
            if (cwd && chdir(cwd) != 0) {
                perror("cerno sift --command: chdir");
                return 1;
            }
            char *sh_args[3] = {(char *)"-c", (char *)cmd_watch, NULL};
            return run_cerno_exec(resolve_default_model_path(), "cerno-sh", 2, sh_args, 0, 1);
        }
        char *stdin_buf = NULL;
        if (!text_arg) {
            size_t slen = 0;
            stdin_buf = read_stdin_all(&slen);
            text_arg = stdin_buf;
        }
        size_t tlen = strlen(text_arg);
        const char *sift_ptr = (tlen > 4096) ? (text_arg + tlen - 4096) : text_arg;
        CernibundusModel *model = cerno_load_model(resolve_default_model_path());
        run_cli_sift_ex(model, tool_name, sift_ptr, dt_ms, is_stderr, has_ec, ec_val, t0_ns);
        cerno_free_model(model);
        free(stdin_buf);
        return 0;
    }

    if (argc < 3) {
        fprintf(stderr, "Usage:\n  %s <model.cerno> <parity_vectors.bin>\n  %s <model.cerno> --sift \"<stream_text>\" [dt_ms] [is_stderr] [--exit-code <ec>]\n  %s <model.cerno> --exec [-c \"<cmd>\" | -- <cmd> ...]\n", argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[2], "--exec") == 0) {
        int arg_idx = 3;
        if (arg_idx < argc && strcmp(argv[arg_idx], "--") == 0) arg_idx++;
        if (arg_idx >= argc) return 0;
        return run_cerno_exec(argv[1], "cerno-exec", argc - arg_idx, &argv[arg_idx], 1, 0);
    }

    double t0_sift = now_ns();
    CernibundusModel *model = cerno_load_model(argv[1]);
    if (strcmp(argv[2], "--sift") == 0) {
        const char *text = (argc >= 4) ? argv[3] : "";
        float dt_ms = (argc >= 5 && argv[4][0] != '-') ? (float)atof(argv[4]) : 0.0f;
        int is_stderr = (argc >= 6 && argv[5][0] != '-') ? atoi(argv[5]) : 0;
        int has_ec = 0;
        int ec_val = 0;
        for (int k = 4; k + 1 < argc; ++k) {
            if (strcmp(argv[k], "--exit-code") == 0 || strcmp(argv[k], "--exit_code") == 0) {
                has_ec = 1;
                ec_val = atoi(argv[k + 1]);
                break;
            }
        }
        run_cli_sift_ex(model, "cerno.state", text, dt_ms, is_stderr, has_ec, ec_val, t0_sift);
        cerno_free_model(model);
        return 0;
    }


    return run_parity_and_bench(model, argv[2]);
}
