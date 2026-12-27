# Changelog

All notable public releases, runtime changes, and verified model promotions for **Cernibundus (`cerno`)** are documented in this file.

## [2026-12-27] — Model `s25_soup_123` (`sha256: 735b8200bbdc`)

### Model Update
- **Promoted `s25_soup_123` (`models/cernibundus_ssm.int8.cerno` `sha256: 735b8200bbdc`):** 3-way FP32 continual-learning model soup (`0.34 v1_bal` [`split_layer=0`] + `0.33 v2_smooth` [`split_layer=1`] + `0.33 v3_top` [`split_layer=1`], trained from `s24_soup_12` on `26,103` training captures out of `28,672` leak-checked curated live captures—`2,569` held out; `+9,191` net-new curated records and `+3,346` failures—using stationary incremental DLA with Bayes EOF/pre-EOS logit adjustment, single-pass two-way soup prior calibration, and strict-Pareto cutoff de-creep) quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.7000`, `sift_threshold=0.5300`, `susp_thresh=0.6700`, `susp_margin=0.7100`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the hardened 6-suite continual-learning promotion gate across `11,467` streams at `candidates_screened=9` (`alpha_eff=0.0056`, `gen0_clamped=false`) with `0` confirmed false positives (`conf_fp = 0`), `+0.0051` paired-bootstrap `rsi_holdout` AUC gain (`0.9512 → 0.9563`, `LCB = +0.0013 > 0`; pooled holdout `delta_auc = +0.0051`, `LCB = +0.0013 > 0`; `local_sessions` `0.9801 → 0.9812`; `command_breadth` `0.9770 → 0.9774`), `+1` TP / `-4` FP combined EOF (`998/73 → 999/69`), `+8` TP / `-3` FP combined early mid-run (`266/25 → 274/22` across all 6 suites), `+4` TP / `0` FP combined sift (`889/64 → 893/64`), and `-6` raw pass-drift `LS+CB FP@0.50` (`96 → 90`) (`ship_queue` EOF `89/0` / mid `20/2` / sift `91/0`; `local_sessions` EOF `54/20` / mid `2/4` / sift `58/20`; `command_breadth` EOF `570/40` / mid `105/8` / sift `442/33`; `confirmed_error` EOF `2/0` / mid `1/0`; `rsi_holdout` EOF `281/9` / mid `146/8` / sift `299/11`; `fresh_holdout` EOF `3/0` / mid `0/0` / sift `3/0`).

## [2026-12-20] — Model `s24_soup_12` (`sha256: b30906ddeca5`)

### Model Update
- **Promoted `s24_soup_12` (`models/cernibundus_ssm.int8.cerno` `sha256: b30906ddeca5`):** 2-way FP32 continual-learning model soup (`0.50 v1_bal` [`split_layer=0`] + `0.50 v2_smooth` [`split_layer=1`], trained from `s23_soup_123` on `19,481` leak-checked live captures after `#191` bounded `p95`/`p98` prior calibration, balanced EOF/pre-EOS DLA weights, and Phase 1A `confirmed_error` screening) quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.7100`, `sift_threshold=0.5300`, `susp_thresh=0.6700`, `susp_margin=0.7100`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the hardened 6-suite continual-learning promotion gate across `10,907` streams at `candidates_screened=5` (`alpha_eff=0.01`) with `0` confirmed false positives (`conf_fp = 0`), `+0.0066` paired-bootstrap `rsi_holdout` AUC gain (`0.9381 → 0.9447`, `LCB = +0.0022 > 0`; pooled holdout `delta_auc = +0.0076`, `LCB = +0.0030 > 0`; `fresh_holdout` `0.9310 → 0.9426`; `local_sessions` `0.9785 → 0.9801`), `-1` combined EOF FP (`971/71 → 969/70`), `+11` combined early mid-run TP at `0` FP increase (`237/24 → 248/24` across all 6 suites), and `-4` combined sift FP across the 5 sift suites (`882/65 → 859/61`) (`ship_queue` EOF `88/0` / mid `19/2` / sift `91/0`; `local_sessions` EOF `54/22` / mid `2/5` / sift `58/19`; `command_breadth` EOF `569/42` / mid `101/9` / sift `438/34`; `confirmed_error` EOF `3/0` / mid `1/0`; `rsi_holdout` EOF `236/6` / mid `124/8` / sift `250/8`; `fresh_holdout` EOF `19/0` / mid `1/0` / sift `22/0`).

## [2026-12-16] — Model `s23_soup_123` (`sha256: 95b0a14af51b`)

### Model Update
- **Promoted `s23_soup_123` (`models/cernibundus_ssm.int8.cerno` `sha256: 95b0a14af51b`):** 3-way FP32 continual-learning model soup (`0.34 v1_bal` [`split_layer=0`] + `0.33 v2_smooth` [`split_layer=1`] + `0.33 v3_top` [`split_layer=1`], trained from `s22_v3_top` on `16,661` leak-checked live captures after 1-hop bridge-cut recovery, SHA-only unseen-delta prioritization, and expanded delta-weighted DLA sampling) quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.6800`, `sift_threshold=0.5300`, `susp_thresh=0.7000`, `susp_margin=0.8500`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the hardened 6-suite continual-learning promotion gate across `10,627` streams with `0` confirmed false positives (`conf_fp = 0`), AUC improved or held on every suite (`rsi_holdout` paired-bootstrap `delta_auc = +0.0056`, `0.9318 → 0.9374`, `LCB = +0.0026 > 0`, `alpha_eff = 0.025`; pooled holdout `delta_auc = +0.0053`, `LCB = +0.0026 > 0`; `fresh_holdout` `0.9019 → 0.9053`; `local_sessions` `0.9778 → 0.9785`; `command_breadth` `0.9771 → 0.9772`), lower pass `p95` on every suite (`LS+CB FP@0.50 99 → 94`), `-5` combined EOF FP (`958/81 → 950/76`), `-2` combined early mid-run FP at `0` TP loss (`229/26 → 229/24`), and `-19` combined sift FP (`869/87 → 859/68`) (`ship_queue` EOF `89/0` / sift `91/0`; `local_sessions` EOF `54/23` / sift `59/19`; `command_breadth` EOF `570/42` / mid `89/9` / sift `463/37`; `confirmed_error` `3/0`; `rsi_holdout` EOF `220/6` / mid `110/8` / sift `231/9`; `fresh_holdout` EOF `14/5` / mid `5/0` / sift `15/3`).

## [2026-12-16] — Model `s22_v3_top` (`sha256: 68880853472f`)

### Model Update
- **Promoted `s22_v3_top` (`models/cernibundus_ssm.int8.cerno` `sha256: 68880853472f`):** Top-layer FP32 continual-learning adaptation (`v3_top`, `split_layer=1` trained from `s21_soup_12` on leak-checked live captures including blind-judged interrupted runs with pre-EOS interrupted-pass supervision, balanced pass/fail EOF weights, and matched benign-warning contrasts) quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.6900`, `sift_threshold=0.5700`, `susp_thresh=0.7300`, `susp_margin=1.0000`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the hardened 6-suite continual-learning promotion gate across `10,703` streams with `0` confirmed false positives (`conf_fp = 0`), `+0.0109` paired-bootstrap live-holdout AUC gain (`0.9199 → 0.9308`, `LCB = +0.0034 > 0`, Bonferroni `alpha_eff = 0.004167`), `+0.0089` pooled-holdout AUC gain (`LCB = +0.0030 > 0`) and `+0.0185` pooled-holdout fail-recall gain (`LCB = +0.0031 > 0`), lower pass-score `p95` across live and fresh holdouts (`0.089 → 0.086`, `0.241 → 0.217`) and local sessions (`0.100 → 0.094`), `-1` combined EOF FP (`975/79 → 974/78`), `+14` combined early mid-run TP at `0` net FP (`219/26 → 233/26`), and `-4` combined sift FP (`898/92 → 888/88`) (`ship_queue` EOF `89/0` / sift `91/0`; `local_sessions` EOF `55/25` / sift `60/21`; `command_breadth` EOF `577/45` / sift `471/49`; `confirmed_error` `3/0`; `rsi_holdout` EOF `217/6` / mid `109/8` / sift `228/10`; `fresh_holdout` EOF `33/2` / mid `9/0` / sift `38/8`).

## [2026-12-11] — Model `s21_soup_12` (`sha256: 215225b99dbc`)

### Model Update
- **Promoted `s21_soup_12` (`models/cernibundus_ssm.int8.cerno` `sha256: 215225b99dbc`):** 2-way FP32 continual-learning model soup (`50/50` blend of two parent-distilled variants trained from `s19_soup_123` with symmetric pre-EOS `sift` supervision and balanced anchor-CE/EOF weights) quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.6800`, `sift_threshold=0.5800`, `susp_thresh=0.7600`, `susp_margin=1.1500`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the hardened 6-suite continual-learning promotion gate across `9,922` streams with `0` confirmed false positives (`conf_fp = 0`), `+0.0116` paired-bootstrap live-holdout AUC gain (`0.8894 → 0.9010`, `LCB = +0.0047 > 0`, Bonferroni `alpha_eff = 0.004167`), `+0.0009` fresh-holdout AUC gain (`0.9935 → 0.9944`), `-2` combined EOF FP (`870/74 → 868/72`), `-2` combined mid-run FP (`180/21 → 166/19`), `-3` combined sift FP (`784/80 → 780/77`), and lower anchor pass-score drift (`LS+CB FP@0.50 97 → 96`, live-holdout `p95 0.143 → 0.098`) (`ship_queue` EOF `89/0` / sift `91/0`; `local_sessions` EOF `56/27` / sift `60/23`; `command_breadth` EOF `583/44` / sift `481/51`; `confirmed_error` `3/0`; `rsi_holdout` EOF `123/1` / mid `57/1` / sift `136/2`; `fresh_holdout` EOF `14/0` / mid `4/0` / sift `12/1`).

## [2026-12-09] — Roll Back `s20_soup_123` to `s19_soup_123` (`sha256: e50fb08660d5`) & Harden Promotion Gate

### Fixed
- **Model rollback (`s20_soup_123` → `s19_soup_123`, `sha256: e50fb08660d5`):** Reverted shipped INT8 weights (`models/cernibundus_ssm.int8.cerno` `sha256: e50fb08660d5`) and calibrated sidecar (`models/cernibundus_ssm.int8.cerno.cutoffs`: `eof_threshold=0.6800`, `sift_threshold=0.6300`, `susp_thresh=0.7800`, `susp_margin=1.2700`, `conf_thresh=0.9900`, `conf_margin=4.6000`) after post-promotion audit flagged `s20_soup_123` (`129155001518`) regressions on `cerno sift` (`-33 TP, +3 FP` combined; `command_breadth` `-35 TP, +2 FP`), `local_sessions` mid-run (`+1 FP`), and raw pass-score drift (`LS+CB FP@0.50 97 → 106`).
- **Hardened continual-learning promotion gate:** Enforced zero net canonical FP increase per head (`EOF`, `MID`, `SIFT`), added recall non-collapse guards when FPs do not decrease, tightened per-suite FP slack (bounded swap only when combined canonical FP does not rise) and `sift` per-step and equal-FP anchor recall tolerances, required zero-net-FP compliance during cutoff calibration (including baseline-cutoff hold checks), and added baseline-relative + tightened anchor raw pass-score drift caps (`FP@0.50` and `pass_p95`).

## [2026-12-09] — Model `s20_soup_123` (`sha256: 129155001518`, rolled back)

### Model Update
- **Promoted `s20_soup_123` (`models/cernibundus_ssm.int8.cerno` `sha256: 129155001518`):** 3-way FP32 continual-learning model soup quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.6900`, `sift_threshold=0.6500`, `susp_thresh=0.7800`, `susp_margin=1.2700`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the full 6-suite continual-learning promotion gate across `9,743` streams with `0` confirmed false positives (`conf_fp = 0`), `+0.0098` paired-bootstrap holdout AUC gain (`0.8825 → 0.8923`, `LCB = +0.0043 > 0`, Bonferroni `alpha_eff = 0.005`), `+0.0092` fresh-holdout AUC gain (`0.8315 → 0.8407`), `+5` combined EOF TP / `-1` combined EOF FP (`839/74 → 844/73`), and `+11` combined early mid-run TP (`167/21 → 178/22`) (`ship_queue` EOF `89/0` / sift `91/0`; `local_sessions` EOF `56/27` / sift `61/25`; `command_breadth` EOF `587/45` / sift `452/55`; `confirmed_error` `3/0`; `rsi_holdout` EOF `100/1` / mid `52/1` / sift `107/2`; `fresh_holdout` EOF `9/0` / mid `1/0` / sift `9/0`).

## [2026-12-04] — Model `s19_soup_123` (`sha256: e50fb08660d5`) & Release Docs Sync Gate

### Model Update
- **Promoted `s19_soup_123` (`models/cernibundus_ssm.int8.cerno` `sha256: e50fb08660d5`):** 3-way FP32 continual-learning model soup quantized to W8A32 INT8 (`2.3 MB`) with calibrated sidecar `models/cernibundus_ssm.int8.cerno.cutoffs` (`eof_threshold=0.6800`, `sift_threshold=0.6300`, `susp_thresh=0.7800`, `susp_margin=1.2700`, `conf_thresh=0.9900`, `conf_margin=4.6000`).
- Cleared the full 6-suite continual-learning promotion gate across `9,352` streams with `0` confirmed false positives (`conf_fp = 0`), `+0.0056` paired-bootstrap holdout AUC gain (`0.8903 → 0.8959`, `LCB = +0.0021 > 0`), `-1` combined EOF FP, and `-4` combined sift FP (`ship_queue` EOF `89/0` / sift `91/0`; `local_sessions` EOF `56/28` / sift `61/24`; `command_breadth` EOF `586/45` / sift `487/53`; `confirmed_error` `3/0`).

### Added
- **Public release changelog & automated sync gate:** Added [CHANGELOG.md](CHANGELOG.md) and `scripts/check-docs-sync.sh` enforcing strict parity between the shipped runtime version (`cerno 2.2.0`), INT8 model SHA-256, calibrated `.cutoffs` sidecar, [README.md](README.md), and [CHANGELOG.md](CHANGELOG.md) across CI and public release publication.

## [2026-12-03] — N-Packed 6×16 AVX2 Kernel & Model `s18_soup_12` (`sha256: 7b3bc2c952a0`)

### Changed
- **AVX2/FMA GEMV optimization:** Added N-packed 6×16 W8A32 weight layouts and vectorized GEMV kernels (`native/c/cerno_avx2_pack.inc.c`) for faster C11 inference with bit-identical accuracy.

### Model Update
- **Promoted `s18_soup_12` (`sha256: 7b3bc2c952a0`):** Continually-adapted 2-way model soup (`eof_threshold=0.6700`, `sift_threshold=0.6300`, `susp_thresh=0.7800`, `susp_margin=1.2700`), improving holdout AUC (`0.8691 → 0.8750`, `+0.0059`, `LCB = +0.0008 > 0`) while cutting combined sift FPs (`-4`) and mid-stream FPs (`-1`) with `0` `conf_fp` across `9,487` streams.

## [2026-12-01] — Tail Wakeup Exit-Code Fix & Model `s17_bpe_soup12` (`sha256: d17a78c93710`)

### Fixed
- **Clean tail suspicion exit code:** Prevented `cerno tail --monitor --wake-on-alert` suspicion wakeups from leaking internal exit code `125` instead of `1`.

### Model Update
- **Promoted `s17_bpe_soup12` (`sha256: d17a78c93710`, `2026-11-29`):** Continually-adapted model soup (`eof_threshold=0.6600`, `sift_threshold=0.6200`, `susp_thresh=0.7800`, `susp_margin=1.2700`), reducing raw anchor pass-score false-positive drift at `0.50` by `50.5%` (`190 → 94`) and combined sift FPs by `-16` (`97 → 81`) across `9,139` streams.

## [2026-11-28] — Non-Destructive Stall Wakeups & Statistical Anti-Drift Gating

### Added
- **Non-destructive stall wakeups:** Added `stall:warning` (`cerno.stall_warning`, `rc=1`, `process_alive=true`, `resume_offset`) to `cerno watch --monitor --wake-on-alert` and `cerno tail --monitor --wake-on-alert` (`180s` default stall timeout, `3×` silent-CPU spinloop ceiling, `--stall-timeout 0` to disable), while preserving destructive termination (`cerno.stall`, `rc=124`) for strict 0-CPU local untimed deadlocks.
- **Anti-drift promotion gating:** Added rolling fresh-holdout evaluation and paired-bootstrap statistical testing to continual-learning model promotion gates.

## [2026-11-27] — Per-User Agent Shell Delegation, Decoupled Sift Cutoffs, & Models `s9`–`s12`

### Added
- **Per-user agent shell delegation:** Added `native/c/cerno_user_delegate.inc.c` enabling transparent agent-only `/usr/bin/bash` delegation to user-space `~/.local/bin/cerno` with fail-closed named option allowlists (`-o`/`-O`) and trust verification.
- **Decoupled `sift_threshold`:** Split one-shot `cerno sift` operating threshold (`sift_threshold`) from EOF `cerno watch` threshold (`eof_threshold`) in `models/cernibundus_ssm.int8.cerno.cutoffs` with strict fail-closed C/Python sidecar parsing.

### Fixed
- Accepted C-emitted `warning` alert level in `ingest-worker/` edge validation schema.
- Scoped `-c` command unwrapping strictly to shell binaries and removed `mktemp` path flakes in `scripts/check.sh`.

### Model Updates
- Promoted continually-adapted models `s9_svd_soup24_from_d50`, `s10_svd_v3_p50` (`4020c6dbcb43`), `s11_svd_v2_p50` (`3fc35cb7e203`), and `s12_svd_v2_p50` (`5cf4322b1434`).

## [2026-11-26] — Non-Destructive Suspicion Wakeups & Idle CPU Hardening

### Added
- **Non-destructive mid-stream suspicion wakeup:** Under `--monitor --wake-on-alert`, `mid_stream_fail:suspicion` wakes exit-based harnesses immediately (`rc=1`, `process_alive=true`, `child_pid`, `resume_offset`) while draining child output continuously to `--log` without killing the running process.

### Fixed
- Eliminated idle `/proc` polling storms (`16–18%` idle CPU in default `cerno watch`, `69%` non-newline prompt spin, and unnecessary tail-mode stdin/server polling).
- Fixed exact `resume_offset` tracking on log truncation/FIFO, inherited zombie `--pid` reaping in `cerno tail`, and agent-shell double-supervision prevention.

## [2026-11-23] — Atomic Live Status, File-Lock Stall Guard, & Model `s5_v2`

### Added
- **Atomic live status & lock-wait awareness:** Added atomic live status snapshots (`cerno_live_status.inc.c`), `/proc/locks` FLOCK/POSIX wait detection to prevent false compile stalls, and dynamic `.cutoffs` sidecar loading (`models/cernibundus_ssm.int8.cerno.cutoffs`).

### Fixed
- Fixed dev-server `--keep-alive` `server_ready` hang, socket inode cap, and child environment leaks.

### Model Update
- **Promoted `s5_v2` (`sha256: a8682f5b`, `2026-11-22`):** First continually-adapted model over `S4`, cutting mid-stream false positives by `78%` (`36 → 8`) while increasing held-out AUC across all 5 evaluation suites.

## [2026-11-22] — Initial Public Release (`cerno 2.2.0`, `S4` `s4_preeos_v4`)

### Added
- Initial public release of **Cernibundus (`cerno 2.2.0`)**: zero-dependency C11 + AVX2/FMA $O(1)$ streaming neural sifter (`1.91M`-param `CernibundusSSM` with 4-head Command Attention and 8 specialist `cerno` heads, W8A32 INT8 `2.3 MB`), pure Rust AVX2 reference engine, `cerno watch` / `tail` / `sift` / `acp-harness`, `SIGKILL`-safe `PgidReaper`, JSON-RPC 2.0 MCP server (`code/cerno_mcp.py`), `cerno-monitor-guard` / `cerno-post-hook`, on-device RSI flight recorder, opt-in 3-layer scrubbed community telemetry, and Cloudflare Worker + R2 quarantine `ingest-worker/`.
