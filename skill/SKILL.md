---
name: cernibundus
description: O(1) semantic stream sifting and process/log watching (`cerno` CLI and `cernibundus` MCP). Use INSTEAD of polling loops (`sleep`, `tail -f`, `gh --watch`, manual log grep) when supervising commands, CI checks, dev servers, interactive prompts, or `ship-queue` jobs.
---

# Cernibundus (`cerno`) — Semantic Stream Sifting & Monitor Supervisor Skill

**Cernibundus** (S4-family INT8 Command-Attention $O(1)$ associative recurrence trunk + specialist `cerno` heads) sifts `stdout`/`stderr` streams and log files in $O(1)$ memory with **zero text generation** and **zero polling loops**.

## Primary Pattern for Claude `Monitor` (and Background Runs)

**NEVER** wrap a background job in `tail -F <log> | grep ...` or `while ... sleep` inside `Monitor` (enforced by `cerno-monitor-guard` `PreToolUse` hook). Use `cerno`'s `--monitor` mode instead:

```bash
# Preferred: run the command directly under cerno.
# - Tees full raw output to <logfile> without spamming stdout.
# - Wake-on-alert is ON by default in exit-based harnesses (Antigravity, Codex,
#   T3 Code, generic CLI) and auto-switches to streaming mode inside Claude `Monitor`
#   (`CLAUDECODE` / `CLAUDE_CODE_ENTRYPOINT` / `CLAUDE_SESSION_ID` / `CLAUDE_CODE_SESSION_ID`).
# - Explicit overrides: `--no-wake-on-alert` / `--stream` / `CERNO_WAKE_ON_ALERT=0`
#   force streaming mode; `--wake-on-alert` / `CERNO_WAKE_ON_ALERT=1` force wake-on-alert
#   (accepted as backwards-compatible flags everywhere).
# - Emits JSON lines on live mid-stream failures (`mid_stream_fail`), interactive
#   prompts (`NEEDS_INPUT`), retry/hang loops (`STUCK_LOOP`), stalls (`stall`), or
#   dev server boot (`SERVER_READY`), plus a final JSON line on exit.
cerno watch --monitor --log /tmp/run.log -- <cmd> [args...]

# Fail-fast variant: skip non-destructive suspicion/stall detach so confirmed
# mid-stream failures (and strict 0-CPU local untimed deadlocks when wake-on-alert
# is active) terminate early.
cerno watch --monitor --log /tmp/run.log --fail-fast -- <cmd> [args...]

# Exit-based harness behavior (default ON outside Claude `Monitor`; `--wake-on-alert` optional):
# - server_ready: exits rc=0 (--keep-alive keeps server up).
# - mid_stream_fail:suspicion: wakes immediately (rc=1, process_alive=true, child_pid=<pid>, resume_offset=<byte>)
#   WITHOUT killing the command so the agent can inspect <log> and decide whether to kill
#   child_pid or continue watching (`cerno tail --monitor -c +<resume_offset> -F --pid <pid> <log>`).
#   Always pass `--log <file>` so post-wake output continues draining to disk.
# - stall:warning (`cerno.stall_warning`): wakes non-destructively (rc=1, process_alive=true, child_pid=<pid>,
#   resume_offset=<byte>) after `--stall-timeout` (default 180s for both `watch --monitor` and
#   `tail --monitor` when wake-on-alert is active; 3x = 540s ceiling for silent busy-CPU loops;
#   `--stall-timeout 0` disables). The command (or `--pid` in tail mode) stays alive; inspect `<log>`
#   and either terminate `child_pid` or re-attach with `cerno tail --monitor -c +<resume_offset> -F --pid <pid> <log>`.
#   Confirmed strict 0-CPU local untimed deadlocks still terminate early (`cerno.stall`, rc=124).
# - mid_stream_fail:confirmed: exits rc=1 (reaps child unless --keep-alive or `cerno tail`).
cerno watch --monitor --keep-alive --log /tmp/srv.log -- <server_cmd>
cerno tail --monitor -F --pid <pid> /tmp/run.log

# Force streaming mode (never detach early on suspicion/server_ready/stall:warning;
# automatic inside Claude `Monitor`):
cerno watch --monitor --stream --log /tmp/run.log -- <cmd> [args...]
cerno tail --monitor --no-wake-on-alert -F --pid <pid> /tmp/run.log
```

## Core Rules & Division of Responsibility

1. **OS Exit Code Is Ground Truth for Finished Commands**:
   - When a command finishes and exits, its exit code (`0` vs non-zero) is authoritative for `SUCCEEDED` vs `FAILED`.
   - Cernibundus detects **live mid-stream edge states while a process is still running**:
     - `mid_stream_fail` (`cerno.outcome = FAIL`): Early traceback/assertion/build failure while the process is still running.
     - `NEEDS_INPUT` (`cerno.prompt = true`): Blocked on interactive stdin (`[Y/n]`, `[sudo] password`, `ssh` host key, `pdb`/`gdb`).
     - `STUCK_LOOP` (`cerno.hang_loop = true`): Stuck in an infinite retry loop, lock wait, mutex deadlock, or `QUIET` stall.
     - `SERVER_READY` (`cerno.server_ready = true`): Dev/web server finished booting (`Vite`, `Uvicorn`, `Next.js`, `Flask`, `Actix`, `Astro`) and is ready for traffic.
2. **Never Replace `ship-queue watch <JOB>` without Arming the Watcher**:
   - `ship-queue` requires an active `ship-queue watch <JOB>` or `tail -F .../jobs/<ID>/log` watcher process (explicitly allowed by `cerno-monitor-guard`).
   - Always run `ship-queue watch <JOB>` as instructed by `ship-queue`, or use `cerno ship-watch <JOB>` to inspect a snapshot.
3. **Run Long Follow Modes in `Monitor` or Background**:
   - Foreground Bash tool calls often time out at 120s. Run long `cerno watch --monitor` / `cerno tail --monitor -F` commands inside Claude `Monitor` (auto-streams with unlimited wait and non-destructive `stall:warning` lines without stall-kill) or as background tasks in exit-based harnesses (wake-on-alert is active by default, exiting `rc=1` non-destructively on `stall:warning` after `--stall-timeout`, default 180s; `--stall-timeout 0` disables; `--no-wake-on-alert` / `--stream` / `CERNO_WAKE_ON_ALERT=0` forces streaming mode).

---

## 1. CLI Commands (`cerno`)

### A. Live Command Supervisor (`cerno watch`)
```bash
# Inside Claude Monitor (silent until mid-stream alert or exit; tees raw output to log):
cerno watch --monitor --log /tmp/test.log -- pytest -q

# Foreground bounded run (interrupts immediately on prompts/loops/server-ready):
cerno watch --max-wait 30 -- pytest -q
```

### B. Smart Tail & Pipe Passthrough (`cerno tail`) — Replaces `tail -f`
```bash
# Inside Claude Monitor for an existing PID + log file:
cerno tail --monitor -F --pid 12345 /path/to/run.log

# Interactive passthrough (streams stdout while watching for mid-stream failures/prompts/loops):
cerno tail -F /path/to/build.log
cargo test 2>&1 | cerno tail -f
```

### C. Ship-Queue Job Sifter (`cerno ship-watch`)
```bash
cerno ship-watch 12085
```

### D. Native AVX2 One-Shot Sift (`cerno sift`)
```bash
cerno sift cerno.state "[sudo] password for developer: " --stderr --dt-ms 2500
cerno sift cerno.sift "AssertionError: expected 200 got 500\n" --stderr
```

---

## 2. MCP Tools (`cernibundus` Server)

- `cerno_state` (`cerno.state`): One-shot snapshot (`stream`), stateful $O(1)$ incremental session (`stream_id`), or live command supervisor (`command`).
- `cerno_sift` (`cerno.sift`): Evaluates the trunk once and returns all heads simultaneously (`cerno.state`, `cerno.prompt`, `cerno.hang_loop`, `cerno.server_ready`, `cerno.outcome`).
- Specialist Cernos: `cerno_prompt`, `cerno_hang_loop`, `cerno_server_ready`, `cerno_outcome`.
- `cerno_tail_file` / `cerno_watch_command`: MCP equivalents of `cerno tail` and `cerno watch`.
