# Cernibundus (`cerno`)

**O(1)-memory, CPU-native semantic stream sifter and process/log monitor.**

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="#model-architecture--capabilities">Architecture</a> ·
  <a href="#complete-model--iteration-lineage">Model Lineage</a> ·
  <a href="#on-device-rsi-capture--opt-in-community-telemetry">Telemetry &amp; Privacy</a> ·
  <a href="SECURITY.md">Security</a>
</p>

**Cernibundus** (Latin: *"actively sifting and discerning"*) is a compact (**1.91M-parameter**, **2.3 MB INT8**) decode-free streaming neural trunk paired with ultra-lightweight specialist readout heads called **cernos**. Instead of polling logs with regexes or burning frontier LLM tokens on noisy terminal output, `cerno` attaches directly to raw `stdout`/`stderr` byte streams and emits strictly discrete semantic states and structured JSON alerts in microseconds—on a single CPU core, with zero GPU and zero Python/PyTorch runtime dependencies.

- **Current Release (`cerno 2.2.0` — see [CHANGELOG.md](CHANGELOG.md)):**
  - **Shipped Model (`s25_soup_123`):** `models/cernibundus_ssm.int8.cerno` (`sha256: 735b8200bbdc`, `2.3 MB` W8A32 INT8 3-way continual-learning soup over the `S4` Command-Attention trunk).
  - **Calibrated Cutoffs (`models/cernibundus_ssm.int8.cerno.cutoffs`):** `eof_threshold=0.7000`, `sift_threshold=0.5300`, `susp_thresh=0.6700`, `susp_margin=0.7100`, `conf_thresh=0.9900`, `conf_margin=4.6000`.
- **Single-core C11 + AVX2/FMA inference**: N-packed 6×16 W8A32 GEMV (`cerno_avx2_pack.inc.c`), `58.9 µs` (`0.059 ms`) base 5-head 1-byte trunk step; `~0.5 µs` marginal latency per additional specialist `cerno` head.
- **Strict $O(1)$ per-stream state**: `38.27 KB` base recurrent state per stream (`+ 491 KB` command memory when Command Attention is enabled)—fitting thousands of concurrent streams inside CPU L3 cache.
- **Lossless W8A32 quantization**: `0.00 pp` accuracy/F1 drop between FP32 and W8A32 INT8 (`max FP32 parity diff = 1e-5` vs. PyTorch).
- **Production CLI & Agent Guardrails**: `cerno watch`, `cerno tail`, `cerno sift`, `cerno acp-harness`, `cerno mcp`, `cerno-monitor-guard`, `cerno-post-hook`, `SIGKILL`-safe out-of-band PGID guardian reaper, and an on-device Recursive Self-Improvement (RSI) flight recorder with strictly opt-in, privacy-preserving community telemetry.

---

## Quick Start

### Build & Run (Linux x86_64 with AVX2/FMA)

```bash
# Compile zero-dependency C11 + AVX2 binary and run all 18 guard + 14 live tests
./scripts/check.sh --install

# Or build directly with make
make
```

### Everyday CLI Usage

```bash
# Supervise a build/test command (wakes on mid-stream failure/stall/exit by default; auto-streams in Claude Monitor)
cerno watch --monitor --log /tmp/test.log -- pytest -q

# Supervise a dev server: wakes cleanly once TCP LISTEN + neural server_ready confirm, keeps server alive
cerno watch --monitor --keep-alive --log /tmp/dev.log -- npm run dev

# Follow an existing log file tied to a live PID (wakes on suspicion, stall, or confirmed failure without killing the PID)
cerno tail --monitor -F --pid "$PID" /tmp/train.log

# Force streaming mode (never detach early on suspicion/server_ready/stall:warning)
cerno watch --monitor --stream --log /tmp/test.log -- pytest -q

# Sub-millisecond one-shot classification of a stream snippet
cerno sift cerno.sift "[sudo] password for dev: " --stderr --dt-ms 2500

# Inspect local RSI capture status (local capture ON by default; external sharing OFF by default)
cerno telemetry status
```

---

## Model Architecture & Capabilities

### 1. Byte-Level Rolling Stream Tokenizer (`272` Tokens)

`cerno` operates directly on raw UTF-8 bytes with zero out-of-vocabulary tokens across compilers, shells, languages, and log formats:

| Token IDs | Meaning |
|---|---|
| `0..255` | Raw UTF-8 bytes |
| `256..258` | `<PAD>`, `<BOS>`, `<EOS>` (process-boundary readout marker) |
| `259..261` | `<STDOUT>`, `<STDERR>`, `<CR_OVERWRITE>` (standalone `\r` spinner overwrites; `\r\n` normalized to `\n`) |
| `262..264` | `<ANSI_RED>`, `<ANSI_GREEN>`, `<ANSI_YELLOW>` (CSI/OSC escapes stripped while preserving semantic SGR color cues) |
| `265..267` | `<DT_100MS>`, `<DT_2S>`, `<DT_10S_IDLE>` (quantized inter-arrival silence tokens) |
| `268..271` | `<EXIT_0>`, `<EXIT_NZ>`, `<EXIT_SIGKILL>`, `<LINE_REPEAT>` *(token `271` emission retired in Node 16; raw bytes retained)* |

A `StatefulStreamParser` maintains per-channel 64-byte pending tail buffers so split ANSI escape sequences and `\r\n` pairs across arbitrary `read()` boundaries are bit-identical across Python, C11, and Rust.

### 2. Trunk Architecture: `S4` `CernibundusSSM` (`1,905,242` Parameters)

Three 1M–4M parameter trunks (`CernibundusTCN`, `CernibundusSSM`, `CernibundusEncoder`) were trained and benchmarked head-to-head at frontier scale (`1.52B` tokens). The exact-$O(1)$ **`CernibundusSSM`** beat both the ConvNet and a 2× larger Transformer while running in constant memory:

- **4 × `O1GatedRecurrenceBlock`** (`d_model = 192`, `ffn = 384`):
  - 4-tap dilated causal depthwise 1D convolution (dilations `1, 2, 4, 8`) with a 45-row circular ring buffer.
  - Kogge-Stone associative parallel scan Gated Linear Recurrence ($h_t = a_t h_{t-1} + (1 - a_t)u_t$) with log-spaced `forget_bias` (`0.5..6.0`, spanning ~2–500 byte half-lives) for exact $O(1)$ step updates (`max_diff < 2e-6` vs. batch).
  - SwiGLU feed-forward sublayer with RMSNorm.
- **Command Attention Sublayer** (`147,748` params, inserted after layer 2):
  - 4-head cross-attention (`head_dim = 48`) with QK-RMSNorm over up to `320` tokens of the executed command (`$ <command>\n`), letting the model interpret whether output is expected or failing given the specific command being run.
- **`O1AssociativePooler`**:
  - Exponentially gated recurrent pooling ($p_t = g_t p_{t-1} + (1 - g_t)v_t$, `retain_bias` `1.5..6.0`) fused with the current hidden state via `mix_proj(mix_norm([p_t, x_t]))`.

### 3. Eight Specialist `cerno` Readout Heads (`22` Logits Total)

Each `cerno` head is a compact `~9.5K`-parameter MLP (`RMSNorm(192) → Linear(192, 48) → SiLU → Linear(48, C)`, with RMSNorm pre-folded into `fc1` for zero-copy `mmap` loading):

| # | Head (`dot` / `underscore`) | Classes (`C`) | Output Enums |
|---|---|---|---|
| 1 | `cerno.state` / `cerno_state` | `5` | `RUNNING`, `SUCCEEDED`, `FAILED`, `NEEDS_INPUT`, `STUCK_LOOP` |
| 2 | `cerno.server_ready` / `cerno_server_ready` | `2` | `FALSE`, `TRUE` |
| 3 | `cerno.outcome` / `cerno_outcome` | `3` | `IN_PROGRESS`, `PASS`, `FAIL` |
| 4 | `cerno.prompt` / `cerno_prompt` | `2` | `FALSE`, `TRUE` |
| 5 | `cerno.hang_loop` / `cerno_hang_loop` | `2` | `FALSE`, `TRUE` |
| 6 | `cerno.auth_required` / `cerno_auth_required` | `2` | `FALSE`, `TRUE` |
| 7 | `cerno.resource_kill` / `cerno_resource_kill` | `3` | `NORMAL`, `OOM_KILLED`, `DISK_FULL` |
| 8 | `cerno.git_conflict` / `cerno_git_conflict` | `3` | `NORMAL`, `MERGE_CONFLICT`, `REJECTED_OR_LOCK` |

### 4. Production Runtime Features (`cerno 2.2.0`)

- **`cerno watch`**: Live process supervisor with `--monitor`, `--log/--tee`, `--fail-fast`, wake-on-alert **ON by default** in `--monitor` mode outside streaming Claude `Monitor` (`--no-wake-on-alert` / `--stream` / `CERNO_WAKE_ON_ALERT=0` opt out; `--wake-on-alert` remains accepted to force wake-on-alert everywhere — wakes non-destructively on `mid_stream_fail:suspicion` and `stall:warning` with `rc=1`, `process_alive=true`, `child_pid`, `resume_offset`, pipe-draining to `--log`, default `180s` stall timeout and `3×` silent-CPU spinloop ceiling, `--stall-timeout 0` to disable, while terminating confirmed failures, strict 0-CPU local untimed deadlocks, or exiting `rc=0` on `server_ready`), `--keep-alive` (detaches cleanly once a server binds), `--stall-timeout`, and `--max-wait`. Fuses neural pre-EOS alerts loaded from `models/cernibundus_ssm.int8.cerno.cutoffs` (`susp_thresh=0.6700 / susp_margin=0.7100`, `conf_thresh=0.9900 / conf_margin=4.6000`) with Linux `/proc` ground truth:
  - `/proc/<pid>/syscall` + `wchan` for real stdin-wait prompt confirmation,
  - `/proc/net/tcp` + `/proc/net/tcp6` (`TCP_LISTEN`) for deterministic `server_ready`,
  - `/proc/<pid>/stat` + `task/*/stat` conserved CPU ticks for silent deadlock/stall detection,
  - FNV-1a 1/2/3-line cycle detection and OS exit-code reconciliation at EOF.
- **`cerno tail`**: Semantic log follower (`-f`/`-F`, `--pid`, `--monitor`, `--wake-on-alert` / `--no-wake-on-alert` / `--stream`, `--stall-timeout`, stdin pipe mode). In `--monitor` mode with wake-on-alert active (default outside Claude `Monitor`), enables the default `180s` log-silence watchdog (`cerno.stall_warning`, `rc=1`, `resume_offset`, never signals `--pid`; `--stall-timeout 0` disables). Always records `is_tail_mode=true, complete=false, os_exit=null` so tailed logs never forge exit codes.
- **`cerno sift`**: Sub-millisecond one-shot classification over arbitrary text or logs.
- **`cerno acp-harness`**: Transparent stdio supervisor for agent harness binaries, catching WebSocket `1006` drops, panics, and post-turn stalls.
- **`SIGKILL`-Safe PGID Guardian Reaper (`PgidReaper`)**: Prevents orphaned child/grandchild process trees when an outer harness sends uncatchable `SIGKILL` to `cerno`, using `ready_pipe` PGID sync, `PR_SET_PDEATHSIG`, `waitid(WEXITED | WNOWAIT)` PID pinning, and a detached guardian that escalates `SIGTERM → 500 ms → SIGKILL` on abrupt parent death (while disarming cleanly on normal exit or `--keep-alive`).
- **Per-User Agent Shell Delegation (`cerno_user_delegate.inc.c`)**: Optional transparent agent-only `/usr/bin/bash` wrapping delegates cleanly to `~/.local/bin/cerno` with fail-closed option allowlists and trust verification.
- **MCP Server & Agent Hooks**: Standards-compliant JSON-RPC 2.0 stdio MCP server (`code/cerno_mcp.py`, 11 tools with persistent `stream_id` sessions), `cerno-monitor-guard` (`PreToolUse` hook blocking `sleep`/`tail -f` polling loops), and `cerno-post-hook` (`PostToolUse` context injector running in `< 3 ms`).

---

## Complete Model & Iteration Lineage

Every iteration below was driven by concrete failure modes exposed by real workloads and adversarial audits—not synthetic benchmarks.

### Phase 1 — Prototype & Data Integrity Audit (`proto_v1`)
- Built three compact trunks (`TCN` `1.61M`, `SSM` `1.76M`, `Encoder` `3.63M`), exact $O(1)$ associative recurrence, prefix-trajectory supervision (eliminating `<EOS>` pollution), and zero-dependency C11 + Rust AVX2/FMA engines (`~1 ULP` Cody-Waite polynomial intrinsics, zero `libm` calls in the hot loop).
- **What we learned**: An adversarial 12-dimension audit scored the initial prototype dataset **`25/100`** because synthetic templates leaked cue substrings and `(is_stderr, num_chunks, silence)` metadata alone predicted `71.8%` of labels. We discarded the synthetic dataset and rebuilt from scratch using 100% real execution logs.

### Phase 2 — Real-Archive Scaling & Frontier Pretraining (`C1` → `C7`)

All Phase 2–3 models were evaluated against a permanently frozen, 16-layer leak-checked holdout (`val_holdout_v1`: **`2,752` windows** across **`474` canonical groups**, `0` overlaps with training):

| Iteration | Training Corpus Scale | Trunk & Recipe | `val_holdout_v1` State Acc | `val_holdout_v1` Mean 8-Head Macro-F1 | Key Finding |
|---|---|---|---|---|---|
| **`C1`** | `87,715` real windows (`56.1M` pres.) | `TCN` (`1.61M`), unweighted CE | `72.82%` | — (`3` rare classes `0.0` recall) | First 100%-real baseline; exposed rare-class starvation |
| **`C2`** | `87,715` real windows | `SSM` (`1.76M`) / `Encoder` (`3.63M`), unweighted | `66.24%` / `60.32%` | — | Real-corpus baseline across all 3 trunks |
| **`C3`** | `189,115` real windows (`95.6M` pres.) | `TCN`, unclipped inverse-mass class weights | `75.58%` | — (`3` classes still `0.0` recall) | Unclipped `>86,000×` weights triggered gradient spikes and hurt `prompt` |
| **`C4`–`C6`** | `189,115` real windows | `TCN` / `SSM` / `Encoder`, unweighted controls | `74.64%` / `63.95%` / `59.48%` | `0.5295` / `0.5300` / `0.4422` | `1:250,000` class imbalance starved rare heads under unweighted CE |
| **`c7_frontier_v22`** | **`6,226,618` windows** (`1.52B` tokens; `1.21B` `1/k`-weighted tokens) | All 3 trunks; columnar `uint16` CSR loader (`5.39 GB` RSS), exposure-capped sampler (`tau=0.35`, `<=3` rare exposures), tempered weights `min(64, (M_max/M_c)^0.5)` | **`76.05%` (`SSM`)**<br>`79.61%` (`TCN`)<br>— (`Encoder`) | **`0.7140` (`SSM`, `+18.40 pp`)**<br>`0.7117` (`TCN`)<br>`0.5908` (`Encoder`) | **$O(1)$ `SSM` beat the 2× larger Transformer by `+12.32 pp`** and beat `TCN` overall with **`0.00 pp` INT8 quantization drop** (`prompt 0.9441`, `DISK_FULL 0.9333`, `auth 0.7370`) |

### Phase 3 — Exit-Token Vocabulary (`272`), Curriculum Scrubbing & Weight-Space Programming (`C8` → `C12`)

Expanded the `SSM` vocabulary to `272` tokens (`1,757,494` params), scrubbed poisoned loop labels (`3,466` rows), and introduced closed-form **Weight-Space Programming (WSP)** readout/bias calibrations:

| Iteration | Key Change | `val_holdout_v1` State Acc | `val_holdout_v1` Mean 8-Head Macro-F1 | `val_v2` Mean 8-Head Macro-F1 |
|---|---|---|---|---|
| **`c8_clean_v1`** | `2,400` steps (`bs=128`) + train-calibrated bias deltas | **`97.93%`** *(no-exit-code: `96.42%`)* | `0.8668` | `0.8716` |
| **`c9_clean_v1`** | Targeted curriculum (`1,920` rows + `21` mined real rows) | `96.91%` | `0.8906` | `0.8893` |
| **`c10_clean_v1`** | Scrubbed `3,466` poisoned loop rows; relabeled auth/OOM/gitlock | — | `0.8815` | `0.8729` |
| **`c11_clean_v1`** | `6,397` balanced curriculum rows; head loss weights (`state:2.2, auth:1.25, hang:1.2`) | `96.91%` | **`0.8941`** (`server_ready 0.9501`, `resource_kill 0.9472`, `prompt 0.9441`, `auth 0.9068`) | `0.8889` |
| **`c12_wsp_v3`** | Multi-head WSP calibration (pinned INT8 baseline for Phase 4) | *(Pinned Phase-4 baseline)* | *(Pinned Phase-4 baseline)* | *(Pinned Phase-4 baseline)* |

### Phase 4 — Full-Stream Continuous CI, Failure Factory, Command Attention & 4-Seed Soup (Nodes 01–42 → `S4`)

Replaying `c12_wsp_v3` continuously over **120 complete multi-megabyte Neovim CI shell steps (`7.28 MB`)** with zero exit tokens and zero rules uncovered a critical failure mode invisible in 512-token offline windows: **recurrent state drift** (`86/343` false alerts on healthy checkpoints). Over 42 hash-pinned reversible experiment nodes, we solved each root cause in sequence:

1. **Retired Derived `<LINE_REPEAT>` Emission (Node 16)**: Raw bytes already capture repetition; dropping synthetic repeat token emission eliminated benign progress-bar false alerts.
2. **Carried-State Long-Stream TBPTT & Line-End Debiasing (Nodes 28–32)**: Trained with 16-lane × `1,024`-token carried-state TBPTT over `3,964` complete real CI streams (`245 MB`, 7 non-Neovim repos) + `1,169` anonymized real CI logs (`225 MB`) and fixed a `21%` line-end position shortcut. Un-reset healthy false alerts plunged **`85 → 1/343`**, raw correct checkpoints rose **`196 → 339/380`**, and total false events dropped **`4,098 → 12`**.
3. **Elicited Failure Factory for Unseen Tools (Nodes 33–37)**: Blind testing across 8 unseen tool families showed frozen-trunk adaptation plateaued at `76–78%` recall. Building a real-execution Failure Factory (**`60,702`** real tool runs with single controlled injected defects across `14+` tool families and `392` defect kinds) and unfreezing the trunk lifted unseen-tool AUC to **`0.973`**.
4. **Unified `<EOS>` Model & Trailing-Newline Shortcut Fix (Nodes 38–40)**: Discovered that recorded agent transcripts never ended with `\n` (`0 / 20,000`) while factory runs always did—causing a subtle source shortcut. Normalizing trailing-newline rates (`85%` `\n` / `15%` none) and adding Factory Round 3 lifted unseen-tool AUC to **`0.982`**.
5. **Architecture Ablation — Command Attention Wins (Node 41)**: Tested three trunk extensions on the exact same training recipe: Gated DeltaNet (`L1`) and next-byte auxiliary loss (`M1`) gave zero gain, whereas **4-head Command Attention** (`147,748` params) added **`+1 to +2 pp`** across unseen tools (`0.985` AUC), known tools (`0.988` AUC), and real developer sessions (false warnings `2.0% → 1.2%`).
6. **`S4` 4-Seed Model Soup (`s4_preeos_v4`, Node 42)**: Weight-averaging 4 independently trained seeds eliminated single-seed variance on long GitHub Actions logs (`12` false wakes vs. up to `514` on individual seeds) and established the pinned `S4` anchor baseline for continual learning:

| Held-Out Evaluation Suite (Text-Only C Runtime, INT8 `S4` Anchor Baseline) | Failure Recall | False Alert Rate |
|---|---|---|
| Held-out complete local CI logs (`91` fail / `129` pass) | **`100.0%`** (`91/91`) | **`0.0%`** (`0/129`) |
| Held-out real developer/agent CLI sessions (`70` fail / `5,044` pass) | **`84.3%`** (`59/70`) | **`1.8%`** |
| Unseen tool families (blind held-out tools) | **`91.8%`** | **`4.3%`** |
| Known tool families (held-out runs) | **`96.8%`** | **`2.9%`** |

### Phase 5 — Autonomous Continual Learning (`S5` → `S25`)

Subsequent releases (`s5_v2` → `s9` → `s10` → `s11` → `s12` → `s17_bpe_soup12` → `s18_soup_12` → `s19_soup_123` → `s21_soup_12` → `s22_v3_top` → `s23_soup_123` → `s24_soup_12` → **`s25_soup_123`**) continually adapt the `S4` Command-Attention trunk on leak-checked live captures using balanced-PCGrad continual updates, weight-space model soups, decoupled `.cutoffs` sidecar calibration (`eof_threshold` + `sift_threshold` + `susp`/`conf` margins), and a pinned 6-suite promotion gate with paired-bootstrap statistical testing and cumulative anti-drift limits against `S4` (see [CHANGELOG.md](CHANGELOG.md) for every promoted model digest and delta):

| Held-Out Evaluation Suite (Shipped INT8 `s25_soup_123`, `sha256: 735b8200bbdc`) | EOF (`TP/FP`) | Sift (`TP/FP`) | Confirmed FP (`conf_fp`) |
|---|---|---|---|
| Held-out complete CI logs (`ship_queue_v2`, `91` fail / `129` pass) | **`89 / 0`** | **`91 / 0`** | **`0`** |
| Held-out real developer/agent CLI sessions (`local_sessions_v1`, `70` fail / `5,044` pass) | **`54 / 20`** | **`58 / 20`** | **`0`** |
| Unseen tool families (`command_breadth_v1`, `723` fail / `2,834` pass) | **`570 / 40`** | **`442 / 33`** | **`0`** |
| Frozen continual-learning holdout (`2,548` live streams, AUC **`0.9563`**, `+0.0051` vs. `s24_soup_12`) | **`281 / 9`** | **`299 / 11`** | **`0`** |
| Rolling fresh holdout (`21` recent streams, AUC **`1.0000`**) | **`3 / 0`** | **`3 / 0`** | **`0`** |
| Confirmed-error regression cohort (`3` fail / `4` pass) | **`2 / 0`** | — | **`0`** |

> **Evaluation transparency:** Model-only benchmarks above score ordered raw bytes + command text only—no OS exit tokens, no `/proc` kernel rules, and no semantic overrides. Live `cerno watch` combines these neural alerts with deterministic Linux `/proc` and exit-code checks.

---

## Training Datasets & Curation Methodology

Datasets are **not** redistributed in this repository to respect upstream licenses and protect developer privacy. Below is the complete inventory and curation contract describing what `cerno` was trained on.

### Public Upstream Datasets Used
1. **Agentic Terminal & Software-Engineering Trajectories**
   - `SWE-bench/SWE-smith-trajectories` (`tool`, `ticks`, `train`, `xml`)
   - `nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1`
   - `SWE-Gym/OpenHands-SFT-Trajectories`
   - `nebius/SWE-agent-trajectories` & `nebius/openhands-sft-trajectories-sampled`
   - `yoonholee/terminalbench-trajectories` & `hanspeterlyngsoeraaschoujensen/terminal-bench-pro-eval-trajectories`
   - `DCAgent/dev_set_71_tasks_tbench2` & `DCAgent2/gpt-5-tbench2-traces`
2. **CI, Build & Package Ecosystem Logs**
   - `JetBrains-Research/lca-ci-builds-repair` (Python CI failures)
   - `pkgforge/build-logs` (multi-package build logs)
   - Hydra / Nix build logs
   - Public multi-OS GitHub Actions workflow logs across major open-source repositories (`nodejs/node`, `python/cpython`, `neovim/neovim`, `PowerShell/PowerShell`, `curl/curl`, `electron/electron`, `git/git`, `dotnet/runtime`, `alacritty/alacritty`, etc.)
3. **Production System Logs**
   - **Loghub** (Zenodo `8196385`, 16 production systems: Android, Apache, BGL, Hadoop, HDFS, HealthApp, HPC, Linux, Mac, OpenSSH, OpenStack, Proxifier, Spark, Thunderbird, Windows, Zookeeper)
4. **Controlled Elicited Failure Factory**
   - `60,702` real tool executions (`26,078 + 16,483 + 18,141` across 3 rounds) on real source trees with single controlled injected defects across `14+` tool families and `392` defect kinds (compilers, test runners, linters, package/dependency errors, chains; `50/50` rerun reproducible).
5. **Anonymized Real-World Developer & Agent CLI Traces** *(aggregate stats only; not redistributed)*
   - `1,169` complete multi-step CI logs (`225 MB`, split 80/20 by repository+branch).
   - `23,257` cleaned single-command developer/agent CLI transcripts (`17,870` pass / `273` fail train; `5,044` pass / `70` fail held-out test; multi-line scripts, pipes, heredocs, and harness wrappers excluded).

### Data Hygiene & Anti-Leakage Guarantees
- **Frontier pretraining scale (`Selection v22`)**: `6,226,618` admitted windows (`5,472,352` canonical observations, `61,527` canonical groups, `1,518,541,270` retained tokens across Linux `5.56M`, Windows `637K`, macOS `28K`).
- **Strict OS-exit ground truth**: Terminal success/failure labels require verified OS exit codes or authoritative CI step receipts; file-read dumps, diffs, and directory listings are filtered out prior to admission.
- **Hard-negative & shortcut guards**: `>= 15%` hard negatives (passing runs containing `"error"`, `"0 failed"`, `"expected error"`), label-independent metadata distributions, line-end position balancing, and trailing-newline normalization (`85%` `\n` / `15%` none).
- **Causal prefix vs. EOF sampling**: Each long run emits up to 5 non-overlapping causal `RUNNING` `:prefix` windows plus the terminal window, weighted by `1/k` (`obs_window_weight`).
- **16-layer hash-set leakage gate**: Verifies **`0` overlaps** between training pools and frozen `val_holdout_v1` across exact text, 511-token sequences, raw observation hashes, canonical repository/task groups, structural templates, cue lines, normalized last lines, and Loghub hashes.

---

## On-Device RSI Capture & Opt-In Community Telemetry

Every `cerno` installation separates **local self-improvement** from **external sharing**:

| Layer | Default | Purpose & Controls |
|---|---|---|
| **Local RSI Flight Recorder** (`local_capture`) | **ON** (`0700`/`0600` under `$XDG_DATA_HOME/cerno/captures`, `512 MiB` auto-pruned ring buffer) | Records raw `command.txt`, `stream.bin` (`<= 8 MiB`), `chunks.idx` (per-chunk byte offsets, `dt_us`, channel), and atomic `receipt.json` (SHA-256 hashes, OS exit code, raw vs. reconciled logits, `disagreement` flag) so your local model can improve on your own workloads. Disable anytime with `cerno telemetry local off` or `CERNO_CAPTURE=0` / `CERNO_TELEMETRY=0`. |
| **Community Sharing** (`share_opt_in`) | **OFF** | Strictly opt-in; refuses to send without an explicit `https://` `--upload-url`. Honors `DO_NOT_TRACK=1`, `CI=true`, and `CERNO_SHARE=0`. |

### Privacy & Enterprise Ingest Hardening (`ingest-worker/`)

Before any opt-in capture leaves a machine (and again at the edge and on pull), it passes through a 3-layer security pipeline audited through 5 independent adversarial review rounds (`PASS`):
1. **Drop-on-secret-hit**: 22 bounded linear-time secret regexes (`0` Python/JS parity mismatches across `79,948` differential fuzz probes) plus `gitleaks` (and fail-closed `gitleaks` + `trufflehog` on admin pull). Any hit drops the entire capture rather than attempting risky partial redaction.
2. **Format-preserving PII anonymization**: Rewrites usernames, home/media/Windows paths (`/home/user`, `/Users/user`, `C:\Users\user`), emails (`user@example.com`), hostnames (`workstation`), public IPv4 (`203.0.113.1`), and global IPv6 (`2001:db8::1`) while keeping real file-path syntax intact for byte-level training and remapping `chunks.idx` offsets accurately (`3,000/3,000` idempotent boundary fuzz cases).
3. **Zero-VPS Cloudflare Worker + R2 Quarantine (`ingest-worker/`)**: Deploy your own ingest collector on Cloudflare Workers + R2 (see `ingest-worker/wrangler.toml`) with sequential fail-closed rate limiters (`RL_IP48`, `RL_IP`, `RL_INSTALL`, `RL_GLOBAL`, `RL_ADMIN`), streaming zip-bomb (`64×`) and newline-bomb (`400`-line) caps, strict schema + SHA-256 + 15-day timestamp validation, canonical re-serialization, keyed `source_hmac` anti-poisoning caps, and 14-day automatic R2 quarantine expiry.

---

## Repository Layout

- `native/c/cernibundus_o1_s4.c` (+ modular `native/c/*.inc.c`) — Production zero-dependency C11 + AVX2/FMA $O(1)$ inference engine, N-packed 6×16 GEMV (`cerno_avx2_pack.inc.c`), Command Attention (`command_attention.inc.c`), per-user shell delegation (`cerno_user_delegate.inc.c`), RSI flight recorder (`capture_telemetry.inc.c`), `watch`/`tail`/`sift`/`acp-harness`, `PgidReaper`, and native agent hooks.
- `native/rust/` — Pure Rust + AVX2/FMA $O(1)$ reference engine.
- `models/cernibundus_ssm.int8.cerno` & `models/cernibundus_ssm.int8.cerno.cutoffs` — Shipped `s25_soup_123` (`sha256: 735b8200bbdc`) W8A32 INT8 weights (`2.3 MB`) and calibrated operating cutoffs sidecar.
- `CHANGELOG.md` — Public release and verified model promotion history.
- `scripts/check-docs-sync.sh` — Automated parity check enforcing sync across runtime version, shipped model digest, `.cutoffs`, `README.md`, and `CHANGELOG.md`.
- `code/models.py`, `code/stream_tokenizer.py`, `code/stream_watcher.py`, `code/export_cerno_binary.py` — PyTorch trunks (`TCN`, `SSM`, `Encoder`), `CernoBank`, rolling byte tokenizer, and `.cerno` binary exporter.
- `code/cerno_mcp.py`, `code/cerno_tools.py`, `code/cerno_monitor_guard.py`, `code/cerno_post_hook.py` — MCP server, Python tool wrappers, and agent hooks.
- `code/cerno_telemetry*.py` — Capture validator, pruner, 22-rule secret/PII scrubber, binary-isolating uploader, and fail-closed desktop puller.
- `ingest-worker/` — Hardened Cloudflare Worker + R2 quarantine ingest service and live security test suite.
- `scripts/check.sh` — Fast CPU-only build, 18-case guard matrix, and 14-case live supervision/reaper/telemetry verification suite.
- `skill/SKILL.md` — Agent skill instructions for supervising builds, tests, and dev servers with `cerno`.
- `SECURITY.md` — Vulnerability reporting policy and privacy guarantees.
