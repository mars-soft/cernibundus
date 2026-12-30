#!/usr/bin/env bash
# Local §14/§15 verification gate for cernibundus (CPU-only, <5s).
# Usage:
#   ./scripts/check.sh            # compile to temp binary & run all checks
#   ./scripts/check.sh --install  # also atomically install native/c/cernibundus_o1_s4
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export ROCR_VISIBLE_DEVICES=""
export CERNO_TELEMETRY="0"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/native/c/cernibundus_o1_s4.c"
DEST="$ROOT/native/c/cernibundus_o1_s4"
INSTALL=0
CHECK_BIN=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --install) INSTALL=1; shift ;;
    --bin) CHECK_BIN="${2:?missing --bin argument}"; shift 2 ;;
    *) echo "FAIL: unknown argument: $1" >&2; exit 2 ;;
  esac
done

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
BIN="$TMPDIR/cerno"

if [[ -n "$CHECK_BIN" ]]; then
  [[ -x "$CHECK_BIN" ]] || { echo "FAIL: preset --bin is not executable: $CHECK_BIN" >&2; exit 1; }
  ln -s "$(realpath -s "$CHECK_BIN")" "$BIN"
  echo "[1/3] Using prebuilt cerno binary: $CHECK_BIN"
else
  echo "[1/3] Compiling cernibundus_o1_s4.c (-Wall -Wextra -Werror)..."
  gcc -O3 -std=c11 -Wall -Wextra -Werror -o "$BIN" "$SRC" -lm
fi
ln -s "$BIN" "$TMPDIR/cerno-monitor-guard"

echo "[2/3] Running cerno-monitor-guard test matrix (18 cases)..."
python3 - "$TMPDIR/cerno-monitor-guard" <<'PY'
import json, subprocess, sys

guard = sys.argv[1]
cases = [
    ("heredoc bash script with while+sleep", "Bash",
     "cat > /tmp/p.sh <<'EOF'\n#!/usr/bin/env bash\nwhile true; do sleep 5; done\nEOF", 0),
    ("heredoc python script with while+sleep", "Bash",
     "cd /tmp && python3 - <<'EOF'\n# while true; do sleep 1; done\nprint('ok')\nEOF", 0),
    ("heredoc with bash -c inside body", "Bash",
     "cat > /tmp/run.sh <<EOF\nbash -c 'until false; do sleep 2; done'\nEOF", 0),
    ("heredoc <<- tab-stripped delimiter", "Bash",
     "cat <<-EOF\n\twhile true; do sleep 1; done\n\tEOF", 0),
    ("tail --pid=123 -f /dev/null", "Bash",
     "cd /tmp && tail --pid=2679761 -f /dev/null; echo ok", 0),
    ("timeout 590 tail --pid=\"$pid\" -f /dev/null", "Bash",
     'pid=$(pgrep -f "mutate.sh" | head -1); [ -n "$pid" ] && timeout 590 tail --pid="$pid" -f /dev/null; grep "^==" /tmp/a', 0),
    ("bash -c until curl sleep", "Bash",
     "cd /tmp && timeout 300 bash -c 'until curl -sf http://localhost:24041/v1/health >/dev/null; do sleep 2; done'", 2),
    ("bash -c until grep sleep", "Bash",
     "timeout 590 bash -c 'until grep -q \"^== done\" /tmp/m.out; do sleep 5; done'", 2),
    ("Monitor until awk loadavg sleep", "Monitor",
     "until awk '{exit !($1 < 12)}' /proc/loadavg; do sleep 15; done; echo done", 2),
    ("cerno watch -- tail -F", "Bash",
     "cerno watch --max-wait 590 -- tail -n 0 -F /tmp/measure.log 2>&1 | tail -3", 2),
    ("tail --pid=123 -f real.log", "Bash",
     "tail --pid=123 -f /tmp/real.log", 2),
    ("heredoc followed by real polling loop", "Bash",
     "cat > /tmp/a <<'EOF'\nhello\nEOF\nwhile true; do sleep 2; done", 2),
    ("tail /dev/null chained with raw tail -F real.log", "Bash",
     "tail --pid=123 -f /dev/null; tail -F /tmp/real.log", 2),
    ("cerno watch --monitor", "Monitor",
     "cerno watch --monitor --log /tmp/m.log -- node measure.mjs mobile", 0),
    ("cerno tail --monitor -F --pid", "Monitor",
     "cerno tail --monitor -F --pid 4219 /tmp/m.log", 0),
    ("ship-queue watch", "Monitor", "ship-queue watch 12345", 0),
    ("ship-queue tail -F /jobs/", "Monitor", "tail -n +1 -F /var/lib/ship-queue/jobs/12345/log", 0),
    ("here-string <<<", "Bash", "grep foo <<< 'while true; do sleep 1; done'", 0),
]

for label, tool, cmd, want in cases:
    payload = json.dumps({"tool_name": tool, "tool_input": {"command": cmd}})
    p = subprocess.run([guard], input=payload, text=True, capture_output=True)
    if p.returncode != want:
        raise SystemExit(f"FAIL: {label}: got rc={p.returncode}, want {want}\n{p.stderr}")
print(f"  OK ({len(cases)}/{len(cases)} guard cases passed)")
PY

echo "[3/3] Running live --monitor & sift smoke suite..."
MODEL_PATH=""
if [[ -n "${CERNO_MODEL_PATH:-}" ]]; then
  if [[ ! -f "$CERNO_MODEL_PATH" ]]; then
    echo "FAIL: preset CERNO_MODEL_PATH does not exist: $CERNO_MODEL_PATH" >&2
    exit 1
  fi
  MODEL_PATH="$CERNO_MODEL_PATH"
elif [[ -f "$ROOT/models/cernibundus_ssm.int8.cerno" ]]; then
  MODEL_PATH="$ROOT/models/cernibundus_ssm.int8.cerno"
elif [[ -f "$ROOT/runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno" ]]; then
  MODEL_PATH="$ROOT/runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno"
fi
if [[ -n "$MODEL_PATH" ]]; then
  env -u CERNO_EXEC_ACTIVE -u CERNO_WAKE_ON_ALERT -u CLAUDECODE -u CLAUDE_CODE_ENTRYPOINT -u CLAUDE_SESSION_ID -u CLAUDE_CODE_SESSION_ID -u CODEX_THREAD_ID -u CODEX_SANDBOX -u CODEX_CI -u ANTIGRAVITY_CONVERSATION_ID CERNO_MODEL_PATH="$(realpath -s "$MODEL_PATH")" ROOT_DIR="$ROOT" python3 - "$BIN" "$TMPDIR" <<'PY'
import json, subprocess, sys

cerno_bin, tmpdir = sys.argv[1], sys.argv[2]

# 1. Passing run: 0 mid_stream_fail, exit_code=0
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/pass.log", "--",
     "python3", "-u", "-c", 'for i in range(30): print(f"PASSED test_{i}", flush=True)'],
    text=True, capture_output=True, check=True,
)
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert len(evs) == 1 and evs[0]["event"] == "exited" and evs[0]["exit_code"] == 0 and not evs[0]["mid_stream_fail"], evs

# 2. Live mid-stream AssertionError before exit (streaming mode via --stream)
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--stream", "--log", f"{tmpdir}/fail.log", "--",
     "python3", "-u", "-c",
     'import sys, time; print("running...", flush=True); time.sleep(0.05); '
     'print("AssertionError: expected 200 got 500", file=sys.stderr, flush=True); time.sleep(0.5); sys.exit(1)'],
    text=True, capture_output=True,
)
assert p.returncode == 1, p.returncode
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert any(e["event"] == "mid_stream_fail" for e in evs), evs
assert evs[-1]["event"] == "exited" and evs[-1]["exit_code"] == 1, evs

# 3. server_ready in streaming --monitor stays alive and emits no bogus mid_stream_fail
srv_code = (
    'import socket, time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); '
    's.bind(("127.0.0.1", 0)); port=s.getsockname()[1]; s.listen(5); '
    'print(f"INFO:     Uvicorn running on http://127.0.0.1:{port} (Press CTRL+C to quit)", flush=True); '
    'print("INFO:     Application startup complete.", flush=True); time.sleep(0.6); '
    'print("PASS flow", flush=True); s.close()'
)
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--stream", "--log", f"{tmpdir}/srv.log", "--", "python3", "-u", "-c", srv_code],
    text=True, capture_output=True, check=True,
)
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert any(e["event"] == "server_ready" for e in evs), evs
assert not any(e["event"] == "mid_stream_fail" for e in evs), evs
assert evs[-1]["event"] == "exited" and evs[-1]["exit_code"] == 0, evs

# 4. Sudo prompt sift
p = subprocess.run(
    [cerno_bin, "sift", "cerno.sift", "[sudo] password for dev: ", "--stderr", "--dt-ms", "2500"],
    text=True, capture_output=True, check=True,
)
out = json.loads(p.stdout)
assert out["cerno_state"] == "NEEDS_INPUT" and out["cerno_prompt"] is True, out

# 5. Clean CI queue watch run (REBASED + PUSH_EXIT=0 + REVIEW: PASS) emits 0 mid_stream_fail
sq_pass_code = r'''
import time
print("QUEUED job=1042 branch=demo-parser-fix worktree=y at=2026-01-15T10:11:05", flush=True)
print("WAITING_WATCHER job=1042 (up to 300s)", flush=True)
print("STARTED job=1042 branch=demo-parser-fix at=2026-01-15T10:11:37", flush=True)
print("REBASED a1b2c3d feat: tighten parser boundary tests and fixture coverage (#42)", flush=True)
print("PUSH_EXIT=0", flush=True)
time.sleep(0.45)
print("PR=43\nMERGE_EXIT=0\nSYNC_EXIT=0\nDONE job=1042 pr=43 at=2026-01-15T10:25:08", flush=True)
print("REVIEW job=1042 (automated reviewer outcome):", flush=True)
print("  " + "=" * 80, flush=True)
print("  REVIEW: PASS\n  Bypass Flagged: No\n  Rule Friction:  No", flush=True)
print("  Summary:\n    Meets repository standards with clean test coverage.", flush=True)
print("  " + "=" * 80, flush=True)
print("Done.", flush=True)
'''
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/sq_pass.log", "--", "python3", "-u", "-c", sq_pass_code],
    text=True, capture_output=True, check=True,
)
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert len(evs) == 1 and evs[0]["event"] == "exited" and evs[0]["exit_code"] == 0 and not evs[0]["mid_stream_fail"], evs

# 6. Benign custom progress log via cerno tail --monitor -F --pid emits 0 mid_stream_fail
import threading
mars_log = f"{tmpdir}/mars.log"
with open(mars_log, "w") as fh:
    for i in range(1, 12):
        fh.write(f"Station terminal {i}/11 verified: app{i}\n")
mars_writer = subprocess.Popen(["python3", "-c", "import time; time.sleep(0.5)"])
reaper = threading.Thread(target=mars_writer.wait, daemon=True)
reaper.start()
p = subprocess.run(
    [cerno_bin, "tail", "--monitor", "-F", f"--pid={mars_writer.pid}", "mars.log"],
    cwd=tmpdir, text=True, capture_output=True, timeout=10, check=True,
)
reaper.join(timeout=5)
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert len(evs) == 1 and evs[0]["event"] == "exited" and evs[0]["exit_code"] == 0 and not evs[0]["mid_stream_fail"], evs

# 6b. True cargo compile error still triggers mid_stream_fail under 0.80 / 1.40 gate
cargo_code = (
    'import sys, time; '
    'print("   Compiling demo-crate v0.1.0\\nerror[E0308]: mismatched types\\n --> src/lib.rs:42:5\\nerror: aborting due to 1 previous error", file=sys.stderr, flush=True); '
    'time.sleep(0.45); sys.exit(1)'
)
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/cargo_err.log", "--", "python3", "-u", "-c", cargo_code],
    text=True, capture_output=True,
)
assert p.returncode == 1, p.returncode
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert any(e["event"] == "mid_stream_fail" for e in evs), evs

# 7. Queue exit 3 (ACTION_REQUIRED) propagates exit code 3 cleanly through cerno watch --monitor
sq_gate_code = r'''
import sys
print("QUEUED job=1043 branch=demo-deps-gate worktree=y at=now", flush=True)
print("NEEDS_DEPENDENCIES job=1043", flush=True)
print("DEPENDENCIES Next: queue deps status example-repo", flush=True)
print("ACTION_REQUIRED job=1043 gate=dependencies: owner must resolve the dependency gate above", flush=True)
sys.exit(3)
'''
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/sq_gate.log", "--", "python3", "-u", "-c", sq_gate_code],
    text=True, capture_output=True,
)
assert p.returncode == 3, p.returncode
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert evs[-1]["event"] == "exited" and evs[-1]["exit_code"] == 3 and "ACTION_REQUIRED" in evs[-1]["tail"], evs

# 8. Default --monitor wakes immediately on server_ready (exit 0) and on confirmed mid_stream_fail in tail (exit 1)
#    without needing --wake-on-alert (while --wake-on-alert remains accepted and Claude Monitor auto-streams)
srv_wake_code = (
    'import socket, time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); '
    's.bind(("127.0.0.1", 0)); port=s.getsockname()[1]; s.listen(5); '
    'print(f"INFO:     Uvicorn running on http://127.0.0.1:{port} (Press CTRL+C to quit)", flush=True); '
    'print("INFO:     Application startup complete.", flush=True); time.sleep(30); s.close()'
)
p = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/srv_wake.log", "--", "python3", "-u", "-c", srv_wake_code],
    text=True, capture_output=True, timeout=10, check=True,
)
evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
assert any(e["event"] == "server_ready" for e in evs), evs
assert evs[-1]["event"] == "interrupted" and evs[-1]["reason"] == "cerno.server_ready" and evs[-1]["exit_code"] == 0, evs

tail_log = f"{tmpdir}/tail_wake.log"
with open(tail_log, "w") as fh:
    fh.write("starting test suite...\n")
writer = subprocess.Popen(
    ["python3", "-u", "-c",
     f'import time; time.sleep(0.2); open("{tail_log}", "a").write("Traceback (most recent call last):\\n  File \\"a.py\\", line 1\\nAssertionError: expected 200 got 500\\n"); time.sleep(10)']
)
try:
    p = subprocess.run(
        [cerno_bin, "tail", "--monitor", "-F", f"--pid={writer.pid}", "tail_wake.log"],
        cwd=tmpdir, text=True, capture_output=True, timeout=10,
    )
    assert p.returncode == 1, p.returncode
    evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    assert any(e["event"] == "mid_stream_fail" and e["level"] == "confirmed" for e in evs), evs
    assert evs[-1]["event"] == "interrupted" and evs[-1]["reason"] == "cerno.outcome_fail", evs
    assert writer.poll() is None, "cerno tail --monitor must not kill the watched PID"
finally:
    writer.terminate()
    writer.wait(timeout=5)

# 9. Hard SIGKILL of cerno's entire pgrp reaps both direct child AND grandchild, and does not hold stdout open
import os, signal, time

def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False

def wait_dead(pids, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(not pid_alive(pid) for pid in pids):
            return True
        time.sleep(0.05)
    return all(not pid_alive(pid) for pid in pids)

pids_file = f"{tmpdir}/tree_pids.txt"
proc = subprocess.Popen(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/sigkill_tree.log", "--",
     "bash", "-c", f'sleep 60 & echo "$$ $!" > "{pids_file}"; wait'],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
)
child_pids = []
try:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if os.path.exists(pids_file):
            raw = open(pids_file).read().strip().split()
            if len(raw) == 2:
                child_pids = [int(raw[0]), int(raw[1])]
                break
        time.sleep(0.02)
    assert len(child_pids) == 2 and all(pid_alive(p) for p in child_pids), f"expected live tree, got {child_pids}"
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)
    # stdout must hit EOF immediately (guardian reaper must not hold harness pipes open)
    assert proc.stdout.read() is not None
    assert wait_dead(child_pids, timeout=3.0), f"orphaned child/grandchild survived SIGKILL: {child_pids}"
finally:
    for p in child_pids:
        try: os.kill(p, signal.SIGKILL)
        except OSError: pass

# 10. Hard SIGKILL of cerno escalates SIGTERM -> SIGKILL for a SIGTERM-ignoring child
ign_pid_file = f"{tmpdir}/ign_pid.txt"
proc_ign = subprocess.Popen(
    [cerno_bin, "watch", "--monitor", "--log", f"{tmpdir}/sigkill_ign.log", "--",
     "python3", "-u", "-c",
     f'import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
     f'open("{ign_pid_file}", "w").write(str(os.getpid())); time.sleep(60)'],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
)
ign_pid = None
try:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if os.path.exists(ign_pid_file):
            raw = open(ign_pid_file).read().strip()
            if raw.isdigit():
                ign_pid = int(raw)
                break
        time.sleep(0.02)
    assert ign_pid is not None and pid_alive(ign_pid), f"expected live SIGTERM-ignoring child, got {ign_pid}"
    os.killpg(proc_ign.pid, signal.SIGKILL)
    proc_ign.wait(timeout=5)
    assert wait_dead([ign_pid], timeout=3.0), f"SIGTERM-ignoring child survived SIGKILL: {ign_pid}"
finally:
    if ign_pid is not None:
        try: os.kill(ign_pid, signal.SIGKILL)
        except OSError: pass

# 11. --keep-alive clean detach disarms reaper and keeps server alive after cerno exits
ka_pid_file = f"{tmpdir}/ka_pid.txt"
ka_code = (
    f'import os, socket, time; open("{ka_pid_file}", "w").write(str(os.getpid())); '
    's=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); '
    's.bind(("127.0.0.1", 0)); port=s.getsockname()[1]; s.listen(5); '
    'print(f"INFO:     Uvicorn running on http://127.0.0.1:{port} (Press CTRL+C to quit)", flush=True); '
    'print("INFO:     Application startup complete.", flush=True); time.sleep(30); s.close()'
)
srv_pid = None
try:
    p = subprocess.run(
        [cerno_bin, "watch", "--monitor", "--keep-alive", "--wake-on-alert",
         "--log", f"{tmpdir}/ka.log", "--", "python3", "-u", "-c", ka_code],
        text=True, capture_output=True, timeout=10, check=True,
    )
    evs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    assert any(e["event"] == "server_ready" for e in evs), evs
    assert evs[-1]["event"] == "interrupted" and evs[-1]["reason"] == "cerno.server_ready", evs
    srv_pid = int(open(ka_pid_file).read().strip())
    time.sleep(0.3)
    assert pid_alive(srv_pid), f"--keep-alive server {srv_pid} died after clean cerno detach"
finally:
    if srv_pid is not None:
        try: os.kill(srv_pid, signal.SIGKILL)
        except OSError: pass

# 12. Default-ON local RSI capture (zero config needed) + default-OFF community sharing + cryptographic parity
import gzip, hashlib, pathlib, struct

clean_env = os.environ.copy()
clean_env.pop("CERNO_TELEMETRY", None)
clean_env.pop("CERNO_CAPTURE", None)
clean_env.pop("CERNO_CAPTURE_DIR", None)
clean_env["XDG_CONFIG_HOME"] = f"{tmpdir}/fresh_xdg_cfg"
clean_env["XDG_DATA_HOME"] = f"{tmpdir}/fresh_xdg_data"
# Fresh user with NO config file: local_capture defaults ON, share_opt_in defaults OFF
st_fresh = json.loads(subprocess.run([cerno_bin, "telemetry", "status"], env=clean_env, text=True, capture_output=True, check=True).stdout)
assert st_fresh["local_capture"] is True and st_fresh["share_opt_in"] is False and st_fresh["upload_url"] == "", st_fresh
subprocess.run(
    [cerno_bin, "watch", "--monitor", "--", "python3", "-c", "print('default_local_rsi_capture')"],
    env=clean_env, text=True, capture_output=True, check=True,
)
default_idx = pathlib.Path(f"{tmpdir}/fresh_xdg_data/cerno/captures/index.jsonl")
assert default_idx.is_file() and len(default_idx.read_text().splitlines()) == 1, "Local RSI capture must work out of the box with zero config"
# Sharing without an explicit https:// server URL must be refused
assert subprocess.run([cerno_bin, "telemetry", "share", "on"], env=clean_env, capture_output=True).returncode != 0

cap_dir = f"{tmpdir}/captures"
cap_env = clean_env.copy()
cap_env["CERNO_CAPTURE_DIR"] = cap_dir

# 12a. Passing mixed stdout+stderr run
p_pass = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--", "python3", "-u", "-c",
     "import sys, time; print('hello stdout /home/alice/proj'); time.sleep(0.03); print('warn stderr', file=sys.stderr)"],
    env=cap_env, text=True, capture_output=True, check=True,
)
# 12b. Failing run with mid-stream AssertionError traceback (streaming mode completes to EOF)
p_fail = subprocess.run(
    [cerno_bin, "watch", "--monitor", "--stream", "--", "python3", "-u", "-c",
     'import sys, time; print("running...", flush=True); time.sleep(0.05); '
     'print("Traceback (most recent call last):\\n  File \\"a.py\\", line 1\\nAssertionError: expected 200 got 500", file=sys.stderr, flush=True); '
     'time.sleep(0.5); sys.exit(1)'],
    env=cap_env, text=True, capture_output=True,
)
assert p_fail.returncode == 1, p_fail.returncode

# 12c. Tail mode must record is_tail_mode=True, complete=False, os_exit=None
tail_cap_log = f"{tmpdir}/tail_cap.log"
open(tail_cap_log, "w").write("line 1\nline 2\n")
tw = subprocess.Popen(["python3", "-c", "import time; time.sleep(0.25)"])
tw_reaper = threading.Thread(target=tw.wait, daemon=True)
tw_reaper.start()
subprocess.run(
    [cerno_bin, "tail", "--monitor", "-F", f"--pid={tw.pid}", "tail_cap.log"],
    cwd=tmpdir, env=cap_env, text=True, capture_output=True, timeout=10, check=True,
)
tw_reaper.join(timeout=5)

# Validate all 3 captures via cerno_telemetry.py
tel_py = str(pathlib.Path(cerno_bin).parent.parent if False else pathlib.Path(os.environ["ROOT_DIR"]) / "code" / "cerno_telemetry.py")
val_p = subprocess.run(["python3", tel_py, "validate", "--dir", cap_dir], text=True, capture_output=True, check=True)
val_j = json.loads(val_p.stdout)
assert val_j["total"] == 3 and val_j["valid"] == 3 and val_j["invalid"] == 0, val_j

idx_rows = [json.loads(l) for l in open(f"{cap_dir}/index.jsonl") if l.strip()]
assert len(idx_rows) == 3, idx_rows
receipts = [json.loads((pathlib.Path(cap_dir) / r["rel_dir"] / "receipt.json").read_text()) for r in idx_rows]
pass_rec = [r for r in receipts if r["mode"] == "watch-monitor" and r["os_exit"] == 0][0]
fail_rec = [r for r in receipts if r["mode"] == "watch-monitor" and r["os_exit"] == 1][0]
tail_rec = [r for r in receipts if r["mode"] == "tail-monitor"][0]
assert pass_rec["complete"] is True and pass_rec["channel"] == "unknown" and pass_rec["stdout_bytes"] > 0 and pass_rec["stderr_bytes"] > 0, pass_rec
assert fail_rec["complete"] is True and fail_rec["os_exit"] == 1 and len(fail_rec["alerts"]) >= 1, fail_rec
assert tail_rec["is_tail_mode"] is True and tail_rec["complete"] is False and tail_rec["os_exit"] is None, tail_rec

import hashlib as _hl
expected_model_sha = _hl.sha256(pathlib.Path(os.environ["CERNO_MODEL_PATH"]).read_bytes()).hexdigest()
assert pass_rec["model_sha256"] == expected_model_sha and fail_rec["model_sha256"] == expected_model_sha, (
    pass_rec.get("model_sha256"), fail_rec.get("model_sha256"), expected_model_sha,
)
print(f"  cerno_loaded_model_sha256={expected_model_sha}")
print(f"  cerno_verified_bin_sha256={_hl.sha256(pathlib.Path(cerno_bin).read_bytes()).hexdigest()}")

# Verify chunks.idx separates stdout (0) and stderr (1) accurately on pass_rec
pass_dir = pathlib.Path(cap_dir) / [r["rel_dir"] for r in idx_rows if r["source_id"] == pass_rec["source_id"]][0]
raw_stream = (pass_dir / "stream.bin").read_bytes()
raw_chunks = (pass_dir / "chunks.idx").read_bytes()
chs = set()
rebuilt = bytearray()
for i in range(0, len(raw_chunks), 16):
    off, ln, dt_us, ch = struct.unpack_from("<IIIB3x", raw_chunks, i)
    chs.add(ch)
    rebuilt.extend(raw_stream[off:off+ln])
assert chs == {0, 1} and bytes(rebuilt) == raw_stream, (chs, len(rebuilt), len(raw_stream))

# 13. Secret-drop scrubber + path anonymization on opt-in export
fake_pat = "ghp" + "_1234567890abcdef1234567890abcdef1234"
subprocess.run(
    [cerno_bin, "watch", "--monitor", "--", "python3", "-c",
     f"print('token={fake_pat}')"],
    env=cap_env, text=True, capture_output=True, check=True,
)
bundle_p = f"{tmpdir}/export.jsonl.gz"
exp_p = subprocess.run(
    ["python3", tel_py, "export", "--dir", cap_dir, "--out", bundle_p, "--external-scanners", "off"],
    text=True, capture_output=True, check=True,
)
exp_j = json.loads(exp_p.stdout)
assert exp_j["dropped_secrets"] == 1 and exp_j["eligible_exported"] == 3, exp_j
bundle_txt = gzip.open(bundle_p, "rt", encoding="utf-8").read()
assert fake_pat[:20] not in bundle_txt, "Secret leaked into export bundle!"
assert "/home/alice" not in bundle_txt, "Home username leaked into export bundle!"
import base64 as _b64
exported_streams = [_b64.b64decode(json.loads(l)["stream_b64"]).decode("utf-8", "replace") for l in bundle_txt.splitlines() if l.strip()]
assert any("/home/user/proj" in s for s in exported_streams), f"Format-preserving path structure lost: {exported_streams}"
assert all("<USER>" not in s and "<IP>" not in s for s in exported_streams), "Synthetic angle-bracket tokens must not appear"

# 14. Subcommand --help + `cerno telemetry local on|off` and `share off`
assert subprocess.run([cerno_bin, "watch", "--help"], capture_output=True).returncode == 0
assert subprocess.run([cerno_bin, "tail", "--help"], capture_output=True).returncode == 0
subprocess.run([cerno_bin, "telemetry", "local", "on", "--dir", f"{tmpdir}/tel_dir", "--max-mb", "64"], env=clean_env, check=True, capture_output=True)
st_j = json.loads(subprocess.run([cerno_bin, "telemetry", "status"], env=clean_env, text=True, capture_output=True, check=True).stdout)
assert st_j["local_capture"] is True and st_j["share_opt_in"] is False and st_j["max_spool_mb"] == 64, st_j
subprocess.run([cerno_bin, "telemetry", "local", "off"], env=clean_env, check=True, capture_output=True)
st_j2 = json.loads(subprocess.run([cerno_bin, "telemetry", "status"], env=clean_env, text=True, capture_output=True, check=True).stdout)
assert st_j2["local_capture"] is False and st_j2["share_opt_in"] is False, st_j2
# Verify local=off actually suppresses writes
subprocess.run([cerno_bin, "watch", "--monitor", "--", "python3", "-c", "print('suppressed')"], env=clean_env, check=True, capture_output=True)
assert not os.path.exists(f"{tmpdir}/tel_dir/index.jsonl"), "local off must stop writing captures"

print("  OK (14/14 live --monitor, sift, SIGKILL-reaper & RSI capture tests passed)")
PY
else
  echo "  SKIP (model weights not present at runs/s4_preeos_v4/ssm/cernibundus_ssm.int8.cerno)"
fi

if [[ "$INSTALL" -eq 1 ]]; then
  cp "$BIN" "${DEST}.new"
  chmod 755 "${DEST}.new"
  mv -f "${DEST}.new" "$DEST"
  echo "Installed $DEST"
fi

echo "ALL CHECKS PASSED"
