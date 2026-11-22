#!/usr/bin/env python3
"""Cernibundus LLM Tool Interface (`cerno.state` / `cerno_state` and specialist cernos).

Key Invariants (Post-Opus Audit Fixes):
  - **Exit Code Is Ground Truth on Process Exit**:
    When `cerno_watch_shell_task` supervises a subprocess (`command`), the neural model
    is used for **live edge interrupts** while the process is running (`NEEDS_INPUT` prompts,
    `STUCK_LOOP` hangs, `SERVER_READY` dev-server readiness). Once the process exits,
    `exit_code == 0` -> `SUCCEEDED` (`PASS`) and `exit_code != 0` -> `FAILED` (`FAIL`),
    unless the process exited after an interactive prompt reject (`NEEDS_INPUT`).
  - **Zero Orphan Processes & Proper Argument Lists**:
    Spawns subprocesses in their own session (`start_new_session=True`) and reaps the entire
    process group (`os.killpg(pgid, SIGTERM)` -> `SIGKILL`) on early interrupt or timeout.
    Accepts `command: str | Sequence[str]` so CLI `argv` arrays preserve exact quoting.
  - **No Premature Mid-Stream Interrupts on SUCCEEDED/FAILED**:
    While a child process is still alive (`proc.poll() is None`), `cerno_watch_shell_task`
    only interrupts early on `NEEDS_INPUT`, `STUCK_LOOP`, or `cerno_server_ready=True`
    (when `"SERVER_READY"` is in `wake_on`). It never kills an active compiler/test run
    mid-stream because of an intermediate `ok` or `error` line.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from typing import Any, Sequence

# Strictly enforce CPU-only execution (never touch local display GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import torch

from models import (
    CERNO_DOT_NAMES,
    CernibundusSSM,
    StreamState,
    normalize_cerno_name,
    upgrade_state_dict_to_cernos,
)
from stream_watcher import CernibundusWatcher

_RUNS_ROOT = Path(__file__).resolve().parent.parent / "runs"
DEFAULT_CKPT_PATH = next(
    (
        p
        for p in (
            _RUNS_ROOT / "c11_clean_v1" / "ssm" / "cernibundus_ssm.pt",
            _RUNS_ROOT / "c10_clean_v1" / "ssm" / "cernibundus_ssm.pt",
            _RUNS_ROOT / "c9_clean_v1" / "ssm" / "cernibundus_ssm.pt",
            _RUNS_ROOT / "c8_clean_v1" / "ssm" / "cernibundus_ssm.pt",
            _RUNS_ROOT / "proto_v1" / "ssm" / "cernibundus_ssm.pt",
        )
        if p.is_file()
    ),
    _RUNS_ROOT / "c8_clean_v1" / "ssm" / "cernibundus_ssm.pt",
)

_CACHED_TRUNK: CernibundusSSM | None = None

_BENIGN_REPEAT_RE = re.compile(
    r"(?:\.\.\.\s*ok\b|\bPASSED\b|\bcompleted\b|\bcompiled\b|\bbuilding\b|\bcompiling\b)",
    re.IGNORECASE,
)
_DIGIT_NORM_RE = re.compile(r"\d+")


def _norm_line_template(line: str) -> str:
    return _DIGIT_NORM_RE.sub("#", line.strip().lower())


def _build_py_guidance(
    res: dict[str, Any],
    exit_code: int | None,
    interrupted_early: bool,
    early_reason: str | None,
    elapsed_sec: float,
) -> tuple[str, str]:
    ms = elapsed_sec * 1000.0
    st = str(res.get("cerno.state", "RUNNING"))
    if interrupted_early and early_reason and "server_ready" in early_reason:
        return (
            "PROCEED_SERVER_RUNNING",
            f"Service bound listening socket and emitted readiness banner in {ms:.0f}ms; ready for client requests.",
        )
    if st == "NEEDS_INPUT" or res.get("cerno.prompt"):
        if res.get("cerno.auth_required"):
            return (
                "PROVIDE_CREDENTIALS",
                "Process blocked on interactive credential/password prompt (stdin); supply non-interactive auth token/SSH key.",
            )
        return (
            "PASS_NONINTERACTIVE_FLAGS",
            "Process blocked waiting for interactive stdin input; re-run with non-interactive flags (-y, --yes, --no-input, GIT_TERMINAL_PROMPT=0).",
        )
    if interrupted_early and early_reason == "cerno.stall":
        return (
            "INSPECT_STALL_OR_DEADLOCK",
            f"Silent stall/deadlock detected after {ms:.0f}ms with 0 output/CPU progress; inspect lock, pipe, or socket wait.",
        )
    if st == "STUCK_LOOP" or res.get("cerno.hang_loop"):
        return (
            "ABORT_RETRY_FIX_TARGET",
            f"Infinite retry/lock/error loop detected in {ms:.0f}ms and terminated early; fix target endpoint or clear lockfile.",
        )
    if interrupted_early and early_reason == "timeout":
        return (
            "INSPECT_STALL_OR_DEADLOCK",
            f"Process exceeded max_wait budget ({ms:.0f}ms) and was terminated; split workload or increase timeout.",
        )
    if st == "SUCCEEDED" and (exit_code == 0 or exit_code is None):
        return ("PROCEED", f"Command completed cleanly (exit 0) in {ms:.0f}ms.")
    if res.get("cerno.auth_required"):
        return (
            "PROVIDE_CREDENTIALS",
            f"Command failed (exit {exit_code}) due to missing/expired authentication (401/403/permission denied); refresh credentials.",
        )
    rk = str(res.get("cerno.resource_kill", "NORMAL"))
    if rk == "OOM_KILLED":
        return (
            "REDUCE_MEMORY_OR_DISK",
            f"Process killed by memory exhaustion / SIGKILL (exit {exit_code}, OOM_KILLED); lower batch size or concurrency.",
        )
    if rk == "DISK_FULL":
        return (
            "REDUCE_MEMORY_OR_DISK",
            f"Command failed (exit {exit_code}) due to filesystem exhaustion (DISK_FULL / ENOSPC); free disk space.",
        )
    gc = str(res.get("cerno.git_conflict", "NORMAL"))
    if gc != "NORMAL":
        return (
            "RESOLVE_GIT_STATE",
            f"Git operation failed (exit {exit_code}, {gc}); inspect git status, fetch/rebase, or resolve unmerged paths.",
        )
    return (
        "INSPECT_ERROR_OUTPUT",
        f"Command failed (exit {exit_code}) in {ms:.0f}ms; inspect tail_preview traceback/compiler error to fix root cause.",
    )


def load_cernibundus_trunk(ckpt_path: Path | None = None, *, allow_untrained: bool = False) -> CernibundusSSM:
    """Load and cache the trained O(1) CernibundusSSM trunk + cerno bank on CPU."""
    global _CACHED_TRUNK
    if _CACHED_TRUNK is not None and ckpt_path is None:
        return _CACHED_TRUNK

    path = ckpt_path or DEFAULT_CKPT_PATH
    if not path.exists() and not allow_untrained:
        raise FileNotFoundError(
            f"Cernibundus checkpoint not found at {path}. "
            "Refusing to run inference on uninitialized random weights."
        )
    model = CernibundusSSM()
    if path.exists():
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        sd = upgrade_state_dict_to_cernos(raw_sd)
        model.load_state_dict(sd)
    model.eval()
    if ckpt_path is None:
        _CACHED_TRUNK = model
    return model


def cerno_sift(
    stream: str | bytes,
    *,
    is_stderr: bool = False,
    trailing_silence_sec: float = 0.0,
    use_dot_keys: bool = True,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Run the Cernibundus trunk on a stream buffer and return all cerno outputs."""
    trunk = load_cernibundus_trunk(ckpt_path)
    watcher = CernibundusWatcher(trunk)
    ev = watcher.ingest(
        stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        incremental_ssm=True,
        flush_incomplete_escape=True,
    )
    return ev.to_tool_dict(use_dot_keys=use_dot_keys)


def cerno_state(
    stream: str | bytes,
    *,
    is_stderr: bool = False,
    trailing_silence_sec: float = 0.0,
    use_dot_keys: bool = True,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.state` / `cerno_state` on a stream buffer."""
    res = cerno_sift(
        stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        use_dot_keys=use_dot_keys,
        ckpt_path=ckpt_path,
    )
    key = "cerno.state" if use_dot_keys else "cerno_state"
    return {
        "tool": key,
        "cerno.state": res["cerno.state"],
        "cerno_state": res["cerno_state"],
        "confidence": res["confidence"],
        "logit_margin": res["logit_margin"],
        "should_interrupt": res["should_interrupt"],
    }


def cerno_prompt(
    stream: str | bytes,
    *,
    is_stderr: bool = True,
    trailing_silence_sec: float = 2.0,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.prompt` / `cerno_prompt` on a stream buffer."""
    return call_cerno_tool(
        "cerno.prompt",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def cerno_hang_loop(
    stream: str | bytes,
    *,
    is_stderr: bool = True,
    trailing_silence_sec: float = 2.0,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.hang_loop` / `cerno_hang_loop` on a stream buffer."""
    return call_cerno_tool(
        "cerno.hang_loop",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def cerno_server_ready(
    stream: str | bytes,
    *,
    is_stderr: bool = False,
    trailing_silence_sec: float = 0.5,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.server_ready` / `cerno_server_ready` on a stream buffer."""
    return call_cerno_tool(
        "cerno.server_ready",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def cerno_outcome(
    stream: str | bytes,
    *,
    is_stderr: bool = False,
    trailing_silence_sec: float = 0.5,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.outcome` / `cerno_outcome` on a stream buffer."""
    return call_cerno_tool(
        "cerno.outcome",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def cerno_auth_required(
    stream: str | bytes,
    *,
    is_stderr: bool = True,
    trailing_silence_sec: float = 0.5,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.auth_required` / `cerno_auth_required` on a stream buffer."""
    return call_cerno_tool(
        "cerno.auth_required",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def cerno_resource_kill(
    stream: str | bytes,
    *,
    is_stderr: bool = True,
    trailing_silence_sec: float = 0.5,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.resource_kill` / `cerno_resource_kill` on a stream buffer."""
    return call_cerno_tool(
        "cerno.resource_kill",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def cerno_git_conflict(
    stream: str | bytes,
    *,
    is_stderr: bool = True,
    trailing_silence_sec: float = 0.5,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `cerno.git_conflict` / `cerno_git_conflict` on a stream buffer."""
    return call_cerno_tool(
        "cerno.git_conflict",
        stream=stream,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        ckpt_path=ckpt_path,
    )


def call_cerno_tool(
    tool_name: str,
    *,
    stream: str | bytes | None = None,
    command: str | Sequence[str] | None = None,
    cwd: str | None = None,
    is_stderr: bool = False,
    trailing_silence_sec: float = 0.0,
    max_wait_sec: float = 30.0,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Unified dispatcher for `cerno.state` / `cerno_state` and all specialist cerno tools."""
    raw_name = tool_name.strip()
    use_dot = "." in raw_name

    if command is not None:
        return cerno_watch_shell_task(
            command=command,
            cwd=cwd,
            max_wait_sec=max_wait_sec,
            use_dot_keys=use_dot,
            ckpt_path=ckpt_path,
        )

    payload = stream if stream is not None else ""
    if isinstance(payload, str):
        payload = payload.replace("\x00", "")
        if len(payload) > 4096:
            payload = payload[-4096:]
    elif isinstance(payload, (bytes, bytearray)) and len(payload) > 4096:
        payload = bytes(payload[-4096:])

    full = cerno_sift(
        payload,
        is_stderr=is_stderr,
        trailing_silence_sec=trailing_silence_sec,
        use_dot_keys=use_dot,
        ckpt_path=ckpt_path,
    )
    if raw_name in ("cerno.sift", "cerno_sift", "cerno.all", "cerno_all"):
        full["tool"] = raw_name
        return full

    canon = normalize_cerno_name(raw_name)
    if canon not in CERNO_DOT_NAMES:
        raise ValueError(
            f"Unknown cerno tool '{tool_name}'. Available: "
            "cerno.state, cerno.server_ready, cerno.outcome, cerno.prompt, cerno.hang_loop, cerno.sift"
        )
    dot_key = CERNO_DOT_NAMES[canon]
    out_key = dot_key if use_dot else canon
    return {
        "tool": out_key,
        dot_key: full[dot_key],
        canon: full[canon],
        "cerno.state": full["cerno.state"],
        "cerno_state": full["cerno_state"],
        "confidence": full["confidence"],
        "logit_margin": full["logit_margin"],
        "should_interrupt": full["should_interrupt"],
    }


def _reap_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate and reap an entire process group (`start_new_session=True`) leaving zero orphans."""
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass

    for _ in range(10):
        if proc.poll() is not None:
            break
        time.sleep(0.02)

    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except Exception:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


def _pid_tree_pids(root_pid: int, depth: int = 0) -> list[int]:
    if root_pid <= 0 or depth > 3:
        return []
    out = [root_pid]
    ch = Path(f"/proc/{root_pid}/task/{root_pid}/children")
    try:
        for tok in ch.read_text(encoding="ascii").split():
            out.extend(_pid_tree_pids(int(tok), depth + 1))
    except Exception:
        pass
    return out


def _pid_tree_has_listen_socket(root_pid: int) -> int:
    inodes: set[str] = set()
    for p in _pid_tree_pids(root_pid):
        fd_dir = Path(f"/proc/{p}/fd")
        try:
            for entry in os.listdir(fd_dir):
                target = os.readlink(fd_dir / entry)
                if target.startswith("socket:[") and target.endswith("]"):
                    inodes.add(target[8:-1])
        except Exception:
            continue
    if not inodes:
        return 0
    readable = False
    for net_path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(net_path, encoding="ascii") as f:
                next(f, None)
                readable = True
                for line in f:
                    parts = line.split()
                    if len(parts) >= 10 and parts[3].upper() == "0A" and parts[9] in inodes:
                        return 1
        except Exception:
            continue
    return 0 if readable else -1


def _pid_tree_cpu_and_active(root_pid: int) -> tuple[int, bool]:
    ticks = 0
    active = False
    for p in _pid_tree_pids(root_pid):
        try:
            raw = Path(f"/proc/{p}/stat").read_text(encoding="ascii")
            after = raw[raw.rfind(")") + 2 :].split()
            if after[0] in ("R", "D"):
                active = True
            ticks += int(after[11]) + int(after[12])
        except Exception:
            continue
    return ticks, active


def cerno_watch_shell_task(
    command: str | Sequence[str],
    *,
    cwd: str | None = None,
    wake_on: tuple[str, ...] = ("NEEDS_INPUT", "STUCK_LOOP", "SERVER_READY"),
    max_wait_sec: float = 30.0,
    stall_timeout_sec: float | None = 8.0,
    silence_probe_intervals_sec: tuple[float, ...] = (0.2, 1.0, 10.2),
    use_dot_keys: bool = True,
    passthrough: bool = False,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Run and supervise a shell command with O(1) Cernibundus C8 stream sifting."""
    trunk = load_cernibundus_trunk(ckpt_path)
    watcher = CernibundusWatcher(trunk)
    sep = "." if use_dot_keys else "_"

    use_shell = isinstance(command, str)
    proc = subprocess.Popen(
        command,
        shell=use_shell,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    sel = selectors.DefaultSelector()
    if proc.stdout is not None:
        sel.register(proc.stdout, selectors.EVENT_READ, data=False)
    if proc.stderr is not None:
        sel.register(proc.stderr, selectors.EVENT_READ, data=True)

    t0 = time.monotonic()
    last_chunk_t = t0
    last_active_t = t0
    prev_ticks = 0
    child_exit_t: float | None = None
    tail_buf = bytearray()
    last_event = None
    interrupted_early = False
    early_reason: str | None = None
    line_window: list[str] = []

    try:
        while True:
            now = time.monotonic()
            elapsed = now - t0
            if elapsed >= max_wait_sec:
                interrupted_early = True
                early_reason = "timeout"
                break

            if child_exit_t is not None and (now - child_exit_t) >= 0.2:
                break

            events = sel.select(timeout=0.05)
            got_bytes = False
            for key, _ in events:
                stream_obj = key.fileobj
                is_err = bool(key.data)
                chunk = os.read(stream_obj.fileno(), 4096)  # type: ignore[arg-type]
                if not chunk:
                    sel.unregister(stream_obj)
                    continue
                got_bytes = True
                if passthrough:
                    import sys

                    out_s = sys.stderr.buffer if is_err else sys.stdout.buffer
                    out_s.write(chunk)
                    out_s.flush()
                dt_s = max(0.0, time.monotonic() - last_chunk_t)
                last_chunk_t = time.monotonic()
                last_active_t = last_chunk_t
                tail_buf.extend(chunk)
                if len(tail_buf) > 2048:
                    del tail_buf[:-2048]
                for ln in chunk.decode("utf-8", errors="replace").splitlines():
                    s_ln = ln.strip()
                    if s_ln:
                        line_window.append(s_ln)
                        if len(line_window) > 12:
                            line_window.pop(0)
                last_event = watcher.ingest(
                    chunk,
                    is_stderr=is_err,
                    dt_sec=dt_s,
                    incremental_ssm=True,
                )

            if proc.poll() is not None and child_exit_t is None:
                child_exit_t = time.monotonic()

            if not got_bytes and watcher._has_started:
                silence_sec = time.monotonic() - last_chunk_t
                if any(silence_sec >= iv for iv in silence_probe_intervals_sec):
                    last_event = watcher.probe_silence(silence_sec)

            # Live mid-stream edge interrupts (only while process is still alive)
            if proc.poll() is None:
                silence_now = time.monotonic() - last_chunk_t
                if last_event is not None:
                    # 1. Interactive prompt blocked on stdin (requires silence >= 0.12s and no trailing newline)
                    if (
                        "NEEDS_INPUT" in wake_on
                        and silence_now >= 0.12
                        and tail_buf
                        and not tail_buf.endswith(b"\n")
                        and (last_event.cerno_state == "NEEDS_INPUT" or last_event.cerno_prompt)
                        and last_event.logit_margin >= 1.2
                    ):
                        interrupted_early = True
                        early_reason = "cerno.prompt(NEEDS_INPUT)"
                        break

                    # 2. Dev server ready banner + >=350ms quiet settle + kernel TCP_LISTEN verification
                    if (
                        "SERVER_READY" in wake_on
                        and silence_now >= 0.35
                        and b'HTTP/1.1" ' not in tail_buf
                        and b'HTTP/1.0" ' not in tail_buf
                        and not last_event.cerno_hang_loop
                        and not last_event.cerno_prompt
                        and last_event.cerno_server_ready
                        and last_event.cerno_state in ("RUNNING", "SUCCEEDED")
                    ):
                        listen_st = _pid_tree_has_listen_socket(proc.pid)
                        if listen_st == 1 or (listen_st < 0 and silence_now >= 0.45):
                            interrupted_early = True
                            early_reason = "cerno.server_ready(SUCCEEDED)"
                            break

                    # 3. Stuck retry / lock loop (1-line or 2-line alternating) + C8 specialist hang_loop margin
                    if "STUCK_LOOP" in wake_on and (time.monotonic() - t0) >= 0.12 and len(line_window) >= 4:
                        is_1line = len({_norm_line_template(x) for x in line_window[-4:]}) == 1
                        is_2line = len(line_window) >= 6 and len({_norm_line_template(x) for x in line_window[-6:]}) <= 2
                        check_slice = line_window[-6:] if len(line_window) >= 6 else line_window[-4:]
                        benign = any(_BENIGN_REPEAT_RE.search(x) for x in check_slice)
                        if not benign and len(line_window[-1]) > 10 and (is_1line or is_2line):
                            hl_ok = False
                            if watcher._last_logits is not None:
                                hl0 = watcher._last_logits["cerno_hang_loop"][0].detach()
                                hl_ok = float(hl0[1] - hl0[0]) >= 1.2
                            if not hl_ok and watcher.ssm_state is not None:
                                with torch.no_grad():
                                    p_logits, _ = trunk.forward_with_state(
                                        torch.tensor([[271]], dtype=torch.long), state=watcher.ssm_state
                                    )
                                    hlp = p_logits["cerno_hang_loop"][0]
                                    hl_ok = float(hlp[1] - hlp[0]) >= 1.2
                            if hl_ok:
                                interrupted_early = True
                                early_reason = "cerno.hang_loop(STUCK_LOOP)"
                                break

                # 4. Silent deadlock / stall check (0 CPU tick delta + not listening server)
                if stall_timeout_sec is not None and stall_timeout_sec > 0 and not got_bytes and "STUCK_LOOP" in wake_on:
                    cur_ticks, is_active = _pid_tree_cpu_and_active(proc.pid)
                    if cur_ticks > prev_ticks or is_active:
                        prev_ticks = cur_ticks
                        last_active_t = time.monotonic()
                    elif (time.monotonic() - last_active_t) >= stall_timeout_sec:
                        if _pid_tree_has_listen_socket(proc.pid) != 1:
                            interrupted_early = True
                            early_reason = "cerno.stall"
                            break

            if proc.poll() is not None and not sel.get_map():
                break

        exit_code = proc.poll()
        process_alive = exit_code is None
        if process_alive:
            _reap_process_group(proc)

        if not interrupted_early and exit_code is not None:
            norm_ec = 128 + abs(exit_code) if exit_code < 0 else exit_code
            exit_code = norm_ec
            last_event = watcher.finalize_exit(norm_ec, max(0.0, time.monotonic() - last_chunk_t))
        elif not watcher._has_started:
            last_event = watcher.ingest(b"", flush_incomplete_escape=True)
        else:
            last_event = watcher.probe_silence(max(0.15, time.monotonic() - last_chunk_t))
    finally:
        sel.close()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        if proc.stdin is not None:
            proc.stdin.close()
        if proc.poll() is None:
            _reap_process_group(proc)

    assert last_event is not None
    result = last_event.to_tool_dict(use_dot_keys=use_dot_keys)

    if interrupted_early:
        if early_reason == "cerno.prompt(NEEDS_INPUT)":
            result["cerno.state"] = result["cerno_state"] = "NEEDS_INPUT"
            result["cerno.prompt"] = result["cerno_prompt"] = True
            result["cerno.outcome"] = result["cerno_outcome"] = "IN_PROGRESS"
            result["should_interrupt"] = True
        elif early_reason in ("cerno.hang_loop(STUCK_LOOP)", "cerno.stall"):
            result["cerno.state"] = result["cerno_state"] = "STUCK_LOOP"
            result["cerno.hang_loop"] = result["cerno_hang_loop"] = True
            result["cerno.outcome"] = result["cerno_outcome"] = "IN_PROGRESS"
            result["should_interrupt"] = True
            if early_reason == "cerno.stall":
                exit_code = 124
        elif early_reason == "cerno.server_ready(SUCCEEDED)":
            result["cerno.state"] = result["cerno_state"] = "SUCCEEDED"
            result["cerno.server_ready"] = result["cerno_server_ready"] = True
            result["cerno.outcome"] = result["cerno_outcome"] = "PASS"
            result["should_interrupt"] = True
            exit_code = 0
        elif early_reason == "timeout":
            result["cerno.state"] = result["cerno_state"] = "FAILED"
            result["cerno.outcome"] = result["cerno_outcome"] = "FAIL"
            result["cerno.hang_loop"] = result["cerno_hang_loop"] = False
            result["should_interrupt"] = True
            exit_code = 124
    elif exit_code is not None:
        if exit_code == 0:
            result["cerno.state"] = result["cerno_state"] = "SUCCEEDED"
            result["cerno.outcome"] = result["cerno_outcome"] = "PASS"
            result["cerno.prompt"] = result["cerno_prompt"] = False
            result["cerno.hang_loop"] = result["cerno_hang_loop"] = False
            result["cerno.auth_required"] = result["cerno_auth_required"] = False
            result["cerno.resource_kill"] = result["cerno_resource_kill"] = "NORMAL"
            result["cerno.git_conflict"] = result["cerno_git_conflict"] = "NORMAL"
            result["should_interrupt"] = True
        else:
            result["cerno.state"] = result["cerno_state"] = "FAILED"
            result["cerno.outcome"] = result["cerno_outcome"] = "FAIL"
            result["cerno.prompt"] = result["cerno_prompt"] = False
            result["cerno.hang_loop"] = result["cerno_hang_loop"] = False
            if exit_code in (137, -9) and result.get("cerno.resource_kill") == "NORMAL":
                result["cerno.resource_kill"] = result["cerno_resource_kill"] = "OOM_KILLED"
            result["should_interrupt"] = True

    elapsed_s = round(time.monotonic() - t0, 4)
    rec_action, guidance = _build_py_guidance(result, exit_code, interrupted_early, early_reason, elapsed_s)
    result["recommended_action"] = rec_action
    result["agent_guidance"] = guidance
    result["process_alive"] = False
    result["interrupted_early"] = interrupted_early
    result["interrupt_reason"] = early_reason or "none"
    result["exit_code"] = exit_code
    result["elapsed_sec"] = elapsed_s
    result["tail_preview"] = tail_buf.decode("utf-8", errors="replace")[-240:]
    result["tool"] = f"cerno{sep}state"
    return result


def get_llm_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI / Anthropic / MCP compatible tool definitions for Cernibundus cernos."""
    return [
        {
            "name": "cerno.state",
            "alias": "cerno_state",
            "description": (
                "Cernibundus O(1) stream-state classifier. Sifts raw terminal stdout/stderr or "
                "watches a live shell command and returns strictly a clean discrete enum "
                "(`RUNNING`, `SUCCEEDED`, `FAILED`, `NEEDS_INPUT`, `STUCK_LOOP`) + specialist cerno "
                "predicates without requiring custom regex or polling code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "stream": {
                        "type": "string",
                        "description": "Raw stdout/stderr snapshot to classify in one shot.",
                    },
                    "command": {
                        "type": "string",
                        "description": "Optional shell command to run and watch with O(1) edge interrupts.",
                    },
                    "is_stderr": {"type": "boolean", "default": False},
                    "trailing_silence_sec": {"type": "number", "default": 0.0},
                    "max_wait_sec": {"type": "number", "default": 30.0},
                },
            },
        },
        {
            "name": "cerno.prompt",
            "alias": "cerno_prompt",
            "description": "Cerno head that discerns whether a CLI stream is waiting on an interactive stdin prompt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 2.0},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno.hang_loop",
            "alias": "cerno_hang_loop",
            "description": "Cerno head that discerns whether a stream is stuck in a repetitive retry or lock loop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 2.0},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno.server_ready",
            "alias": "cerno_server_ready",
            "description": "Cerno head that discerns whether a service/dev server stream has finished booting and is ready.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno.outcome",
            "alias": "cerno_outcome",
            "description": "Cerno head that returns IN_PROGRESS, PASS, or FAIL for a build or test stream.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                },
                "required": ["stream"],
            },
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cernibundus (`cerno.state` / `cerno_state`) CLI & LLM Tool Runner."
    )
    parser.add_argument(
        "tool",
        nargs="?",
        default="cerno.state",
        help="Cerno tool to invoke (e.g. cerno.state, cerno_state, cerno.prompt, cerno.sift, schemas)",
    )
    parser.add_argument("--stream", type=str, default=None, help="Raw terminal text to sift")
    parser.add_argument("--command", type=str, default=None, help="Live shell command to watch")
    parser.add_argument("--cwd", type=str, default=None, help="Working directory for --command")
    parser.add_argument("--stderr", action="store_true", help="Mark input stream as stderr")
    parser.add_argument("--silence-sec", type=float, default=0.5, help="Trailing silence seconds")
    parser.add_argument("--max-wait-sec", type=float, default=15.0, help="Max wait seconds for --command")
    args = parser.parse_args()

    if args.tool in ("schemas", "--schemas"):
        print(json.dumps(get_llm_tool_schemas(), indent=2))
        return

    out = call_cerno_tool(
        args.tool,
        stream=args.stream,
        command=args.command,
        cwd=args.cwd,
        is_stderr=args.stderr,
        trailing_silence_sec=args.silence_sec,
        max_wait_sec=args.max_wait_sec,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
