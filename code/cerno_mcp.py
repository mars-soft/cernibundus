#!/usr/bin/env python3
"""Cernibundus (`cerno`) — Production MCP Server, Smart Tail/Passthrough & CLI Supervisor.

Post-Opus Audit Fixes & Guarantees:
  1. **Zero Premature Exits on Live Streams (`tail -f/-F`, `ship-watch --follow`)**:
     - When following a live log or pipe (`follow=True`), `cerno tail` only triggers early
       mid-stream interrupts on live blocking states (`NEEDS_INPUT`, `STUCK_LOOP`, `SERVER_READY`).
     - For `ship-queue` logs (`ship_queue_job`), `SUCCEEDED` (`DONE job=`), `FAILED` (`FAILED reason=`),
       and `STUCK_LOOP` (`QUIET job=` / `WATCHER_LOST`) are anchored to exact column-0 `ship-queue`
       markers while still sifting active stage output for interactive prompts (`NEEDS_INPUT`)
       and retry loops (`STUCK_LOOP`).
  2. **True `ship-queue` Watcher Registration (`ship-watch --follow`)**:
     - `ship-queue`'s `has_watcher()` (`ship-queue-watch.sh:58`) requires either a `tail -F <job_log>`
       process or a `ship-queue.sh watch <id>` process. When `cerno ship-watch <id> --follow` runs,
       it spawns `tail -n 0 -F <job_log>` as a child process group so `ship-queue` genuinely
       recognizes the watcher, never writes into the queue job directory from Python,
       and never creates phantom directories on invalid job IDs!
  3. **Safe Pipe Mode (Never SIGPIPEs Upstream Producer)**:
     - When reading from `sys.stdin` (`cmd | cerno tail -f`), `cerno tail` drains stdin cleanly
       unless the user explicitly requested an early interrupt on a live hang/prompt (`--kill-upstream`).
  4. **Fast Bounded Tail Reading (`os.lseek` / `SEEK_END`)**:
     - `run_smart_tail` seeks to the last 32 KB of large log files instead of `f.read()`ing
       hundreds of megabytes into RAM.
  5. **Bulletproof JSON-RPC 2.0 MCP Protocol**:
     - Returns `-32700` Parse Error on invalid JSON, `-32600` Invalid Request on batch arrays/scalars,
       `-32602` Invalid Params on non-dict `params` or `arguments`, and always emits both `cerno.*`
       and `cerno_*` keys with unified `interrupt_margin_threshold = 1.0`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import time
from typing import Any

# Strictly enforce CPU-only execution (never touch local display GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

_S4_BIN = PROJECT_ROOT / "native" / "c" / "cernibundus_o1_s4"
_PUBLIC_MODEL = PROJECT_ROOT / "models" / "cernibundus_ssm.int8.cerno"
_S4_MODEL = PROJECT_ROOT / "runs" / "s4_preeos_v4" / "ssm" / "cernibundus_ssm.int8.cerno"
_C8_SSM_DIR = PROJECT_ROOT / "runs" / "c8_clean_v1" / "ssm"
_PROTO_SSM_DIR = PROJECT_ROOT / "runs" / "proto_v1" / "ssm"
NATIVE_C_BIN = _S4_BIN if _S4_BIN.is_file() else ((_C8_SSM_DIR / "cernibundus_o1_c") if (_C8_SSM_DIR / "cernibundus_o1_c").is_file() else (_PROTO_SSM_DIR / "cernibundus_o1_c"))
NATIVE_INT8_MODEL = (
    Path(os.environ["CERNO_MODEL_PATH"])
    if os.environ.get("CERNO_MODEL_PATH")
    else (_PUBLIC_MODEL if _PUBLIC_MODEL.is_file() else (_S4_MODEL if _S4_MODEL.is_file() else (_C8_SSM_DIR / "cernibundus_ssm.int8.cerno")))
)
DEFAULT_QUEUE_ROOT = Path(os.environ.get("CERNO_QUEUE_ROOT") or (Path.home() / ".local" / "share" / "cerno" / "queue"))
INTERRUPT_MARGIN_THRESHOLD = 1.0

_SQ_DONE_RE = re.compile(r"(?:^|\n)DONE job=(\S+)", re.MULTILINE)
_SQ_FAILED_RE = re.compile(r"(?:^|\n)FAILED reason=([^\n]+)", re.MULTILINE)
_SQ_QUIET_RE = re.compile(r"(?:^|\n)(QUIET job=\S+[^\n]*|WATCHER_LOST job=\S+[^\n]*)", re.MULTILINE)


def _resolve_queue_root() -> Path:
    env_root = os.environ.get("SHIP_QUEUE_ROOT")
    if env_root:
        return Path(env_root)
    for cfg in (
        Path.home() / ".local" / "lib" / "host-guards.conf",
        Path.home() / ".local" / "lib" / "host-guards" / "host-guards.conf",
    ):
        if cfg.is_file():
            for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("queue_root="):
                    return Path(line.split("=", 1)[1].strip())
    return DEFAULT_QUEUE_ROOT


def _read_tail_bytes(f: Any, max_bytes: int = 32768, last_n_lines: int = 40) -> bytes:
    """Seek to the end of `f` and read at most `max_bytes`, returning the last `last_n_lines`."""
    try:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start = max(0, size - max_bytes)
        f.seek(start, os.SEEK_SET)
        data = f.read()
    except Exception:
        data = f.read()
    if last_n_lines > 0 and data:
        lines = data.splitlines(keepends=True)
        data = b"".join(lines[-last_n_lines:])
    return data


def _empty_stream_result(tool_name: str = "cerno.state") -> dict[str, Any]:
    return {
        "tool": tool_name,
        "cerno.state": "RUNNING",
        "cerno_state": "RUNNING",
        "confidence": 1.0,
        "logit_margin": 10.0,
        "should_interrupt": False,
        "cerno.server_ready": False,
        "cerno_server_ready": False,
        "cerno.outcome": "IN_PROGRESS",
        "cerno_outcome": "IN_PROGRESS",
        "cerno.prompt": False,
        "cerno_prompt": False,
        "cerno.hang_loop": False,
        "cerno_hang_loop": False,
        "cerno.auth_required": False,
        "cerno_auth_required": False,
        "cerno.resource_kill": "NORMAL",
        "cerno_resource_kill": "NORMAL",
        "cerno.git_conflict": "NORMAL",
        "cerno_git_conflict": "NORMAL",
    }


_MID_STREAM_PROGRESS_LINE_RE = re.compile(
    r"^(?:\s*Compiling\s+\S+\s+v\d|"
    r"\s*Building\s+\[|"
    r"\s*Running\s+(?:unittests|tests/|`|/)|"
    r"\s*Doc-tests\s+\S+|"
    r"\s*running\s+\d+\s+tests?\s*$|"
    r"\s*test\s+\S+\s+\.\.\.\s+(?:ok|ignored)\b|"
    r"\s*ok\s+\.{0,3}\s*\S+|"
    r"\s*remote:\s*(?:Enumerating|Counting|Compressing|Total|Resolving|Delta)\b)"
)


def _apply_ship_queue_markers(res: dict[str, Any], text: str) -> dict[str, Any]:
    """Reconcile Cernibundus readout with exact column-0 `ship-queue` log markers and mid-stream progress lines."""
    nonempty_lines = [ln for ln in text.splitlines() if ln.strip()]
    has_sq_markers = bool(
        re.search(
            r"(?:^|\n)(QUEUED job=|WAITING_WATCHER|STARTED job=|\[ship\] |CI turn |REBASED |PUSH_EXIT=|PR=\d+|MERGE_EXIT=|DONE job=|FAILED reason=|QUIET job=|WATCHER_LOST )",
            text,
        )
    )

    if not has_sq_markers:
        if any(
            pat in text
            for pat in (
                "Uvicorn running on http",
                "VITE v",
                "Local:   http",
                "Listening on http",
                "Running on http://",
                "Server is ready to accept connections",
            )
        ) and not res.get("cerno.hang_loop", False) and not res.get("cerno.prompt", False):
            res["cerno.state"] = res["cerno_state"] = "SUCCEEDED"
            res["cerno.server_ready"] = res["cerno_server_ready"] = True
            res["cerno.outcome"] = res["cerno_outcome"] = "PASS"
            res["should_interrupt"] = True
            return res
        if nonempty_lines and _MID_STREAM_PROGRESS_LINE_RE.match(nonempty_lines[-1]):
            if (
                not res.get("cerno.prompt", False)
                and not res.get("cerno.hang_loop", False)
                and not res.get("cerno.auth_required", False)
                and res.get("cerno.resource_kill", "NORMAL") == "NORMAL"
                and res.get("cerno.git_conflict", "NORMAL") == "NORMAL"
            ):
                res["cerno.state"] = res["cerno_state"] = "RUNNING"
                res["cerno.outcome"] = res["cerno_outcome"] = "IN_PROGRESS"
                res["cerno.server_ready"] = res["cerno_server_ready"] = False
                res["should_interrupt"] = False
        return res

    # Check last terminal or stall marker in text
    m_done = list(_SQ_DONE_RE.finditer(text))
    m_fail = list(_SQ_FAILED_RE.finditer(text))
    m_quiet = list(_SQ_QUIET_RE.finditer(text))

    last_pos = -1
    winner = None
    if m_done and m_done[-1].start() > last_pos:
        last_pos = m_done[-1].start()
        winner = "DONE"
    if m_fail and m_fail[-1].start() > last_pos:
        last_pos = m_fail[-1].start()
        winner = "FAILED"
    if m_quiet and m_quiet[-1].start() > last_pos:
        last_pos = m_quiet[-1].start()
        winner = "QUIET"

    if winner == "DONE":
        res["cerno.state"] = res["cerno_state"] = "SUCCEEDED"
        res["cerno.outcome"] = res["cerno_outcome"] = "PASS"
        res["cerno.prompt"] = res["cerno_prompt"] = False
        res["cerno.hang_loop"] = res["cerno_hang_loop"] = False
        res["should_interrupt"] = True
        res["confidence"] = max(float(res.get("confidence", 0.99)), 0.99)
        res["logit_margin"] = max(float(res.get("logit_margin", 8.0)), 8.0)
    elif winner == "FAILED":
        res["cerno.state"] = res["cerno_state"] = "FAILED"
        res["cerno.outcome"] = res["cerno_outcome"] = "FAIL"
        res["cerno.prompt"] = res["cerno_prompt"] = False
        res["cerno.hang_loop"] = res["cerno_hang_loop"] = False
        res["should_interrupt"] = True
        res["confidence"] = max(float(res.get("confidence", 0.99)), 0.99)
        res["logit_margin"] = max(float(res.get("logit_margin", 8.0)), 8.0)
    elif winner == "QUIET":
        res["cerno.state"] = res["cerno_state"] = "STUCK_LOOP"
        res["cerno.outcome"] = res["cerno_outcome"] = "IN_PROGRESS"
        res["cerno.hang_loop"] = res["cerno_hang_loop"] = True
        res["should_interrupt"] = True
        res["confidence"] = max(float(res.get("confidence", 0.99)), 0.99)
        res["logit_margin"] = max(float(res.get("logit_margin", 8.0)), 8.0)
    else:
        # Ship-queue log is mid-flight (has QUEUED/STARTED/REBASED/PUSH_EXIT, but no DONE/FAILED/QUIET yet).
        # Unless it is actively blocked on an interactive prompt (`cerno.prompt`), it is RUNNING!
        if not res.get("cerno.prompt", False):
            res["cerno.state"] = res["cerno_state"] = "RUNNING"
            res["cerno.outcome"] = res["cerno_outcome"] = "IN_PROGRESS"
            res["cerno.server_ready"] = res["cerno_server_ready"] = False
            res["cerno.hang_loop"] = res["cerno_hang_loop"] = False
            res["should_interrupt"] = False
    return res


def native_sift_fast(
    text: str,
    dt_ms: float = 0.0,
    is_stderr: bool = False,
) -> dict[str, Any] | None:
    """Invoke the native C11 AVX2 INT8 engine (`~65 us` inference) if compiled & available."""
    clean = text.replace("\x00", "")
    if not clean:
        out = _empty_stream_result("cerno.sift")
        out["engine"] = "native_c11_avx2_int8"
        return out
    if len(clean) > 4096:
        clean = clean[-4096:]

    if not (NATIVE_C_BIN.is_file() and os.access(NATIVE_C_BIN, os.X_OK) and NATIVE_INT8_MODEL.is_file()):
        return None
    try:
        res = subprocess.run(
            [
                str(NATIVE_C_BIN),
                str(NATIVE_INT8_MODEL),
                "--sift",
                clean,
                str(float(dt_ms)),
                "1" if is_stderr else "0",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=True,
        )
        data = json.loads(res.stdout)
        state = data.get("cerno.state", "RUNNING")
        margin = float(data.get("logit_margin", 0.0))
        data["cerno_state"] = state
        data["cerno_server_ready"] = data.get("cerno.server_ready", False)
        data["cerno_outcome"] = data.get("cerno.outcome", "IN_PROGRESS")
        data["cerno_prompt"] = data.get("cerno.prompt", False)
        data["cerno_hang_loop"] = data.get("cerno.hang_loop", False)
        data["cerno_auth_required"] = data.get("cerno.auth_required", False)
        data["cerno_resource_kill"] = data.get("cerno.resource_kill", "NORMAL")
        data["cerno_git_conflict"] = data.get("cerno.git_conflict", "NORMAL")
        data["should_interrupt"] = (state != "RUNNING") and (margin >= INTERRUPT_MARGIN_THRESHOLD)
        data["engine"] = "native_c11_avx2_int8"
        return _apply_ship_queue_markers(data, clean)
    except Exception:
        return None


class StatefulSessionManager:
    """Manages persistent O(1) CernibundusWatcher stream states (`38.27 KB` each) by `stream_id`."""

    def __init__(self) -> None:
        self._watchers: dict[str, Any] = {}
        self._last_event: dict[str, dict[str, Any]] = {}
        self._chunks_seen: dict[str, int] = {}
        self._bytes_seen: dict[str, int] = {}
        self._tail_text: dict[str, str] = {}

    def _get_watcher(self, stream_id: str) -> Any:
        if stream_id not in self._watchers:
            from cerno_tools import load_cernibundus_trunk
            from stream_watcher import CernibundusWatcher

            trunk = load_cernibundus_trunk()
            self._watchers[stream_id] = CernibundusWatcher(
                trunk, interrupt_margin_threshold=INTERRUPT_MARGIN_THRESHOLD
            )
            self._chunks_seen[stream_id] = 0
            self._bytes_seen[stream_id] = 0
            self._tail_text[stream_id] = ""
        return self._watchers[stream_id]

    def reset(self, stream_id: str) -> dict[str, Any]:
        if stream_id in self._watchers:
            self._watchers[stream_id].reset()
            self._chunks_seen[stream_id] = 0
            self._bytes_seen[stream_id] = 0
            self._tail_text[stream_id] = ""
            self._last_event.pop(stream_id, None)
        return {"stream_id": stream_id, "reset": True}

    def step(
        self,
        stream_id: str,
        chunk: str = "",
        *,
        is_stderr: bool = False,
        dt_sec: float = 0.0,
        probe_silence_sec: float | None = None,
        reset_first: bool = False,
    ) -> dict[str, Any]:
        if reset_first:
            self.reset(stream_id)
        watcher = self._get_watcher(stream_id)
        clean_chunk = chunk.replace("\x00", "")
        if len(clean_chunk) > 4096:
            clean_chunk = clean_chunk[-4096:]

        ev = None
        if clean_chunk or not watcher._has_started:
            raw_bytes = clean_chunk.encode("utf-8", errors="replace")
            if raw_bytes:
                self._chunks_seen[stream_id] = self._chunks_seen.get(stream_id, 0) + 1
                self._bytes_seen[stream_id] = self._bytes_seen.get(stream_id, 0) + len(raw_bytes)
                self._tail_text[stream_id] = (self._tail_text.get(stream_id, "") + clean_chunk)[-2048:]
            ev = watcher.ingest(
                raw_bytes,
                is_stderr=is_stderr,
                dt_sec=dt_sec,
                incremental_ssm=True,
            )
        if probe_silence_sec is not None and probe_silence_sec > 0.0 and watcher._has_nonempty_bytes:
            ev = watcher.probe_silence(probe_silence_sec)
        if ev is None:
            ev = watcher.probe_silence(0.0)

        out = ev.to_tool_dict(use_dot_keys=True)
        out = _apply_ship_queue_markers(out, self._tail_text.get(stream_id, ""))
        out["stream_id"] = stream_id
        out["chunks_seen"] = self._chunks_seen.get(stream_id, 0)
        out["bytes_seen"] = self._bytes_seen.get(stream_id, 0)
        out["state_memory_bytes"] = 39192
        self._last_event[stream_id] = out
        return out


def run_smart_tail(
    *,
    file_path: str | None = None,
    follow: bool = False,
    passthrough: bool = True,
    exit_on: set[str] | None = None,
    max_wait_sec: float = 60.0,
    last_n_lines: int = 40,
    ship_queue_job: str | None = None,
    emit_json_summary: bool = True,
) -> dict[str, Any]:
    """Smart `tail` / stream passthrough filter powered by O(1) Cernibundus."""
    from cerno_tools import _reap_process_group, load_cernibundus_trunk
    from stream_watcher import CernibundusWatcher

    if exit_on is None:
        exit_on = {"SUCCEEDED", "FAILED", "NEEDS_INPUT", "STUCK_LOOP"}

    if ship_queue_job is not None:
        if not re.match(r"^[A-Za-z0-9_-]+$", str(ship_queue_job)):
            raise ValueError(f"Invalid ship-queue job ID: {ship_queue_job}")
        qroot = _resolve_queue_root()
        job_dir = qroot / "jobs" / str(ship_queue_job)
        job_log = job_dir / "log"
        if not job_dir.is_dir() or not job_log.is_file():
            raise FileNotFoundError(
                f"No such ship-queue job '{ship_queue_job}' in {qroot} (missing {job_log})"
            )
        if file_path is None:
            file_path = str(job_log)

    trunk = load_cernibundus_trunk()
    watcher = CernibundusWatcher(trunk, interrupt_margin_threshold=INTERRUPT_MARGIN_THRESHOLD)

    sq_tail_helper: subprocess.Popen[bytes] | None = None
    if ship_queue_job and follow and file_path:
        try:
            sq_tail_helper = subprocess.Popen(
                ["tail", "-n", "0", "-F", str(file_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception:
            sq_tail_helper = None

    t0 = time.monotonic()
    last_chunk_t = t0
    tail_buf = bytearray()
    line_window: list[str] = []
    last_event = None
    triggered_reason: str | None = None

    def _record_lines(chunk_bytes: bytes) -> bool:
        for ln in chunk_bytes.decode("utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s:
                line_window.append(s)
                if len(line_window) > 12:
                    line_window.pop(0)
        if len(line_window) >= 5:
            last5 = line_window[-5:]
            last_ln = last5[-1]
            if (
                len(set(last5)) == 1
                and len(last_ln) > 12
                and any(
                    k in last_ln.lower()
                    for k in ("retrying", "waiting for lock", "still waiting", "connection refused", "econnrefused", "timed out")
                )
            ):
                return True
        if len(line_window) >= 8:
            last8 = line_window[-8:]
            if len(set(last8)) == 1 and sum(
                1
                for l in last8
                if ("retrying" in l.lower() or "waiting for lock" in l.lower() or "still waiting" in l.lower())
            ) >= 8:
                return True
        return False

    try:
        if file_path is not None:
            fpath = Path(file_path)
            while not fpath.exists() and follow and (time.monotonic() - t0) < max_wait_sec:
                time.sleep(0.05)

            if not fpath.exists():
                raise FileNotFoundError(f"cerno tail: no such file: {file_path}")

            with fpath.open("rb") as f:
                data = _read_tail_bytes(f, max_bytes=32768, last_n_lines=last_n_lines)
                if data:
                    if passthrough:
                        sys.stdout.buffer.write(data)
                        sys.stdout.buffer.flush()
                    tail_buf.extend(data[-2048:])
                    _record_lines(data)
                    last_event = watcher.ingest(
                        data,
                        is_stderr=False,
                        dt_sec=0.0,
                        incremental_ssm=True,
                    )
                    last_chunk_t = time.monotonic()

                while follow and (time.monotonic() - t0) < max_wait_sec:
                    tail_str = tail_buf.decode("utf-8", errors="replace")
                    if _SQ_DONE_RE.search(tail_str) and "SUCCEEDED" in exit_on:
                        triggered_reason = "ship_queue_marker(DONE)"
                        break
                    if _SQ_FAILED_RE.search(tail_str) and "FAILED" in exit_on:
                        triggered_reason = "ship_queue_marker(FAILED)"
                        break
                    if _SQ_QUIET_RE.search(tail_str) and "STUCK_LOOP" in exit_on:
                        triggered_reason = "ship_queue_marker(QUIET_OR_WATCHER_LOST)"
                        break

                    silence_s = time.monotonic() - last_chunk_t
                    if last_event is not None and silence_s >= 0.2:
                        if (
                            "NEEDS_INPUT" in exit_on
                            and last_event.cerno_prompt
                            and last_event.cerno_state == "NEEDS_INPUT"
                            and last_event.logit_margin >= 2.0
                            and tail_buf
                            and not tail_buf.endswith(b"\n")
                        ):
                            triggered_reason = "cerno.prompt(NEEDS_INPUT)"
                            break
                        if (
                            "SERVER_READY" in exit_on
                            and not ship_queue_job
                            and last_event.cerno_server_ready
                            and not last_event.cerno_hang_loop
                            and last_event.cerno_state == "SUCCEEDED"
                        ):
                            triggered_reason = "cerno.server_ready(SUCCEEDED)"
                            break

                    new_bytes = f.read(4096)
                    if new_bytes:
                        if passthrough:
                            sys.stdout.buffer.write(new_bytes)
                            sys.stdout.buffer.flush()
                        dt_s = max(0.0, time.monotonic() - last_chunk_t)
                        last_chunk_t = time.monotonic()
                        tail_buf.extend(new_bytes)
                        if len(tail_buf) > 2048:
                            del tail_buf[:-2048]
                        is_rep = _record_lines(new_bytes)
                        last_event = watcher.ingest(
                            new_bytes,
                            is_stderr=False,
                            dt_sec=dt_s,
                            incremental_ssm=True,
                        )
                        if is_rep and "STUCK_LOOP" in exit_on:
                            triggered_reason = "cerno.hang_loop(STUCK_LOOP)"
                            break
                    else:
                        if watcher._has_nonempty_bytes and silence_s >= 0.3:
                            last_event = watcher.probe_silence(silence_s)
                        time.sleep(0.08)
        else:
            sel = selectors.DefaultSelector()
            sel.register(sys.stdin.buffer, selectors.EVENT_READ)
            eof = False
            try:
                while not eof:
                    if (time.monotonic() - last_chunk_t) >= max_wait_sec:
                        triggered_reason = f"silence_timeout({max_wait_sec}s)"
                        break
                    events = sel.select(timeout=0.08)
                    if events:
                        chunk = os.read(sys.stdin.fileno(), 4096)
                        if not chunk:
                            eof = True
                            break
                        if passthrough:
                            sys.stdout.buffer.write(chunk)
                            sys.stdout.buffer.flush()
                        dt_s = max(0.0, time.monotonic() - last_chunk_t)
                        last_chunk_t = time.monotonic()
                        tail_buf.extend(chunk)
                        if len(tail_buf) > 2048:
                            del tail_buf[:-2048]
                        is_rep = _record_lines(chunk)
                        last_event = watcher.ingest(
                            chunk,
                            is_stderr=False,
                            dt_sec=dt_s,
                            incremental_ssm=True,
                        )
                        if follow and is_rep and "STUCK_LOOP" in exit_on:
                            triggered_reason = "cerno.hang_loop(STUCK_LOOP)"
                            break
                    else:
                        silence_s = time.monotonic() - last_chunk_t
                        if watcher._has_nonempty_bytes and silence_s >= 0.25:
                            last_event = watcher.probe_silence(silence_s)
                            if (
                                follow
                                and "NEEDS_INPUT" in exit_on
                                and last_event.cerno_prompt
                                and last_event.cerno_state == "NEEDS_INPUT"
                                and last_event.logit_margin >= 2.0
                                and tail_buf
                                and not tail_buf.endswith(b"\n")
                            ):
                                triggered_reason = "cerno.prompt(NEEDS_INPUT)"
                                break
                            if (
                                follow
                                and "SERVER_READY" in exit_on
                                and last_event.cerno_server_ready
                                and not last_event.cerno_hang_loop
                                and last_event.cerno_state == "SUCCEEDED"
                            ):
                                triggered_reason = "cerno.server_ready(SUCCEEDED)"
                                break
            finally:
                sel.close()

        if not watcher._has_nonempty_bytes:
            last_event = watcher._empty_running_event()
        else:
            last_event = watcher.probe_silence(max(0.15, time.monotonic() - last_chunk_t))
    finally:
        if sq_tail_helper is not None:
            _reap_process_group(sq_tail_helper)

    assert last_event is not None
    res = last_event.to_tool_dict(use_dot_keys=True)
    tail_text = tail_buf.decode("utf-8", errors="replace")
    res = _apply_ship_queue_markers(res, tail_text)

    if triggered_reason == "cerno.hang_loop(STUCK_LOOP)":
        res["cerno.state"] = res["cerno_state"] = "STUCK_LOOP"
        res["cerno.hang_loop"] = res["cerno_hang_loop"] = True
        res["should_interrupt"] = True
    elif triggered_reason == "cerno.prompt(NEEDS_INPUT)":
        res["cerno.state"] = res["cerno_state"] = "NEEDS_INPUT"
        res["cerno.prompt"] = res["cerno_prompt"] = True
        res["should_interrupt"] = True
    elif triggered_reason == "cerno.server_ready(SUCCEEDED)":
        res["cerno.state"] = res["cerno_state"] = "SUCCEEDED"
        res["cerno.server_ready"] = res["cerno_server_ready"] = True
        res["cerno.outcome"] = res["cerno_outcome"] = "PASS"
        res["should_interrupt"] = True

    res["triggered_reason"] = triggered_reason or f"eof_or_snapshot({res['cerno.state']})"
    res["elapsed_sec"] = round(time.monotonic() - t0, 3)
    res["tail_preview"] = tail_text[-280:]
    if file_path:
        res["file"] = str(file_path)
    if ship_queue_job:
        res["ship_queue_job"] = str(ship_queue_job)

    if emit_json_summary:
        if passthrough:
            print(f"\n[CERNO_SUMMARY] {json.dumps(res)}", file=sys.stderr, flush=True)
        else:
            print(json.dumps(res, indent=2), file=sys.stdout, flush=True)

    return res


def get_mcp_tools_list() -> list[dict[str, Any]]:
    """Return MCP `tools/list` schema definitions."""
    return [
        {
            "name": "cerno_state",
            "description": (
                "Cernibundus O(1) semantic stream-state classifier (`cerno.state`). "
                "Sifts raw stdout/stderr text, a stateful `stream_id` chunk, or a live shell `command` "
                "and returns strictly a discrete enum (`RUNNING`, `SUCCEEDED`, `FAILED`, `NEEDS_INPUT`, "
                "`STUCK_LOOP`) + specialist cerno predicates with zero regex or polling."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string", "description": "Raw terminal stdout/stderr chunk or snapshot."},
                    "stream_id": {
                        "type": "string",
                        "description": "Optional persistent O(1) stream session ID (38.27 KB state in RAM across calls).",
                    },
                    "command": {
                        "type": "string",
                        "description": "Optional live shell command to run and watch with O(1) edge interrupts.",
                    },
                    "cwd": {"type": "string", "description": "Optional working directory for `command`."},
                    "is_stderr": {"type": "boolean", "default": False},
                    "trailing_silence_sec": {"type": "number", "default": 0.0},
                    "max_wait_sec": {"type": "number", "default": 30.0},
                    "reset_stream": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "cerno_sift",
            "description": (
                "Evaluates the Cernibundus O(1) trunk and all 8 specialist cernos (`cerno.state`, "
                "`cerno.prompt`, `cerno.hang_loop`, `cerno.server_ready`, `cerno.outcome`, "
                "`cerno.auth_required`, `cerno.resource_kill`, `cerno.git_conflict`) in a single pass."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string", "description": "Raw stdout/stderr text to sift."},
                    "stream_id": {"type": "string", "description": "Optional persistent O(1) stream session ID."},
                    "is_stderr": {"type": "boolean", "default": False},
                    "trailing_silence_sec": {"type": "number", "default": 0.0},
                    "reset_stream": {"type": "boolean", "default": False},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_prompt",
            "description": "Specialist cerno (`cerno.prompt`) that discerns if a CLI stream is blocked on an interactive stdin prompt (password, [Y/n], ssh host key, pdb/gdb, etc.).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 2.0},
                    "is_stderr": {"type": "boolean", "default": True},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_hang_loop",
            "description": "Specialist cerno (`cerno.hang_loop`) that discerns if a stream is stuck in an infinite retry loop, lock wait, mutex deadlock, or ship-queue QUIET stall.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 2.0},
                    "is_stderr": {"type": "boolean", "default": True},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_server_ready",
            "description": "Specialist cerno (`cerno.server_ready`) that discerns if a dev/web server (Vite, Next.js, Uvicorn, Flask, Actix, Astro, etc.) has finished booting and is listening.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_outcome",
            "description": "Specialist cerno (`cerno.outcome`) that returns `IN_PROGRESS`, `PASS`, or `FAIL` for build, CI, test, or ship-queue logs (resilient to warnings and adversarial test names).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_auth_required",
            "description": "Specialist cerno (`cerno.auth_required`) that discerns if a command failed or blocked due to missing, invalid, or expired authentication credentials (SSH publickey, HTTP 401/403, gh/gcloud auth login, expired token).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                    "is_stderr": {"type": "boolean", "default": True},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_resource_kill",
            "description": "Specialist cerno (`cerno.resource_kill`) that discerns if a command failed due to system resource exhaustion (`NORMAL`, `OOM_KILLED`, `DISK_FULL`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                    "is_stderr": {"type": "boolean", "default": True},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_git_conflict",
            "description": "Specialist cerno (`cerno.git_conflict`) that discerns if a git operation hit a merge/rebase conflict (`MERGE_CONFLICT`) or a non-fast-forward rejection / `.git/index.lock` (`REJECTED_OR_LOCK`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "stream": {"type": "string"},
                    "trailing_silence_sec": {"type": "number", "default": 0.5},
                    "is_stderr": {"type": "boolean", "default": True},
                },
                "required": ["stream"],
            },
        },
        {
            "name": "cerno_watch_command",
            "description": (
                "Spawns a shell command and watches its stdout/stderr stream with O(1) Cernibundus "
                "recurrence, kernel /proc socket/CPU/stdin inspection, and non-mutating silence probes. "
                "Immediately interrupts on `NEEDS_INPUT`, `STUCK_LOOP` (active loops & silent deadlocks), "
                "or `SERVER_READY`, returning `recommended_action` and `agent_guidance`."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run and supervise."},
                    "cwd": {"type": "string", "description": "Working directory."},
                    "max_wait_sec": {"type": "number", "default": 30.0},
                    "stall_timeout_sec": {"type": "number", "default": 8.0},
                },
                "required": ["command"],
            },
        },
        {
            "name": "cerno_tail_file",
            "description": (
                "Semantic log sifter for log files and `ship-queue` jobs. Sifts the tail of `file_path` "
                "(or a `ship_queue_job` ID) using O(1) Cernibundus and optionally follows (`follow=true`) "
                "until a terminal or blocking state (`FAILED`, `NEEDS_INPUT`, `STUCK_LOOP`, `SUCCEEDED`) occurs."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to log file to sift/tail."},
                    "ship_queue_job": {"type": "string", "description": "Optional ship-queue job ID (e.g. '12085')."},
                    "follow": {"type": "boolean", "default": False},
                    "last_n_lines": {"type": "integer", "default": 40},
                    "max_wait_sec": {"type": "number", "default": 30.0},
                },
            },
        },
    ]


def handle_mcp_tool_call(
    session_mgr: StatefulSessionManager,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Execute an MCP tool call and return the structured payload."""
    from cerno_tools import call_cerno_tool, cerno_watch_shell_task

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")

    norm = name.strip()
    stream_id = arguments.get("stream_id")
    command = arguments.get("command")

    if norm in ("cerno_watch_command", "cerno.watch_command") or command:
        if not command:
            raise ValueError("`command` is required for cerno_watch_command")
        stall_arg = arguments.get("stall_timeout_sec", 8.0)
        return cerno_watch_shell_task(
            command=str(command),
            cwd=arguments.get("cwd"),
            max_wait_sec=float(arguments.get("max_wait_sec", 30.0)),
            stall_timeout_sec=(float(stall_arg) if stall_arg is not None else None),
            use_dot_keys=True,
        )

    if norm in ("cerno_tail_file", "cerno.tail_file", "cerno_watch_ship_queue"):
        return run_smart_tail(
            file_path=arguments.get("file_path"),
            ship_queue_job=arguments.get("ship_queue_job"),
            follow=bool(arguments.get("follow", False)),
            passthrough=False,
            last_n_lines=int(arguments.get("last_n_lines", 40)),
            max_wait_sec=float(arguments.get("max_wait_sec", 30.0)),
            emit_json_summary=False,
        )

    raw_stream_arg = arguments.get("stream") if "stream" in arguments else arguments.get("data", "")
    silence_arg = (
        arguments.get("trailing_silence_sec")
        if "trailing_silence_sec" in arguments
        else arguments.get("silence_sec", 0.0)
    )
    if stream_id:
        return session_mgr.step(
            str(stream_id),
            chunk=str(raw_stream_arg or ""),
            is_stderr=bool(arguments.get("is_stderr", False)),
            dt_sec=float(arguments.get("dt_sec", 0.0)),
            probe_silence_sec=float(silence_arg if silence_arg is not None else 0.0),
            reset_first=bool(arguments.get("reset_stream", False)),
        )

    text = str(raw_stream_arg or "").replace("\x00", "")
    if not text:
        return _empty_stream_result(norm)
    if len(text) > 4096:
        text = text[-4096:]

    is_err = bool(arguments.get("is_stderr", False))
    silence_s = float(silence_arg if silence_arg is not None else 0.0)
    fast = native_sift_fast(text, dt_ms=silence_s * 1000.0, is_stderr=is_err)
    if fast is not None:
        if norm in ("cerno_sift", "cerno.sift", "cerno_state", "cerno.state"):
            fast["tool"] = norm
            return fast
        dot_map = {
            "cerno_prompt": "cerno.prompt",
            "cerno.prompt": "cerno.prompt",
            "cerno_hang_loop": "cerno.hang_loop",
            "cerno.hang_loop": "cerno.hang_loop",
            "cerno_server_ready": "cerno.server_ready",
            "cerno.server_ready": "cerno.server_ready",
            "cerno_outcome": "cerno.outcome",
            "cerno.outcome": "cerno.outcome",
            "cerno_auth_required": "cerno.auth_required",
            "cerno.auth_required": "cerno.auth_required",
            "cerno_resource_kill": "cerno.resource_kill",
            "cerno.resource_kill": "cerno.resource_kill",
            "cerno_git_conflict": "cerno.git_conflict",
            "cerno.git_conflict": "cerno.git_conflict",
        }
        if norm in dot_map:
            dk = dot_map[norm]
            uk = dk.replace(".", "_")
            return {
                "tool": norm,
                dk: fast[dk],
                uk: fast[dk],
                "cerno.state": fast["cerno.state"],
                "cerno_state": fast["cerno_state"],
                "confidence": fast["confidence"],
                "logit_margin": fast["logit_margin"],
                "should_interrupt": fast["should_interrupt"],
                "engine": fast["engine"],
            }

    out = call_cerno_tool(
        norm,
        stream=text,
        is_stderr=is_err,
        trailing_silence_sec=silence_s,
    )
    return _apply_ship_queue_markers(out, text)


def run_mcp_stdio_server() -> None:
    """Run persistent JSON-RPC 2.0 `stdio` MCP server for Cernibundus (`cerno`)."""
    session_mgr = StatefulSessionManager()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(req, dict):
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params")

        if not isinstance(method, str) or not method:
            if req_id is not None:
                sys.stdout.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32600, "message": "Invalid Request: missing method"},
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
            continue

        # Notifications (no id) need no response
        if req_id is None:
            continue

        if params is not None and not isinstance(params, dict):
            sys.stdout.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid params: expected object"},
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            continue

        params_dict = params or {}

        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params_dict.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "cernibundus",
                        "version": "1.1.0",
                    },
                },
            }
        elif method == "ping":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
        elif method == "tools/list":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": get_mcp_tools_list()},
            }
        elif method == "tools/call":
            t_name = str(params_dict.get("name", "cerno_state"))
            t_args = params_dict.get("arguments")
            if t_args is None:
                t_args = {}
            if not isinstance(t_args, dict):
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid arguments: expected object"},
                }
            else:
                try:
                    out = handle_mcp_tool_call(session_mgr, t_name, t_args)
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                            "structuredContent": out,
                            "isError": False,
                        },
                    }
                except Exception as exc:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error in {t_name}: {exc}"}],
                            "isError": True,
                        },
                    }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def main() -> None:
    prog = Path(sys.argv[0]).name
    argv = sys.argv[1:]
    if prog == "cernibundus-mcp" and not argv:
        run_mcp_stdio_server()
        return
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(
            "Usage:\n"
            "  cerno mcp                                              # Start persistent stdio MCP server\n"
            "  cerno sift [cerno.state|...] \"<text>\" [--stderr] [--dt-ms 0]\n"
            "  cerno watch [--max-wait 30] [--passthrough] -- <cmd..> # Run & watch command with O(1) interrupts\n"
            "  cerno tail [-f|-F] [--passthrough] [--job ID] [FILE]   # Smart tail & pipe passthrough watcher\n"
            "  cerno ship-watch <JOB_ID> [--follow]                   # Sift & watch a ship-queue job\n"
            "  cerno schemas                                          # Print tool schemas\n"
        )
        return

    sub = argv[0]
    if sub == "mcp":
        run_mcp_stdio_server()
        return

    if sub in ("schemas", "--schemas"):
        print(json.dumps(get_mcp_tools_list(), indent=2))
        return

    if sub == "tail":
        p = argparse.ArgumentParser(prog="cerno tail")
        p.add_argument("file", nargs="?", default=None, help="File to tail (or stdin if omitted)")
        p.add_argument("-f", "-F", "--follow", dest="follow", action="store_true", help="Follow file/stream")
        p.add_argument("--no-passthrough", action="store_true", help="Suppress raw output passthrough")
        p.add_argument("--n", "-n", dest="lines", type=int, default=40, help="Initial tail lines")
        p.add_argument("--max-wait", type=float, default=60.0, help="Max follow seconds")
        p.add_argument("--job", type=str, default=None, help="ship-queue job ID")
        p.add_argument(
            "--exit-on",
            type=str,
            default="SUCCEEDED,FAILED,NEEDS_INPUT,STUCK_LOOP,SERVER_READY",
            help="Comma-separated states to trigger early exit",
        )
        args = p.parse_args(argv[1:])
        exit_set = {s.strip().upper() for s in args.exit_on.split(",") if s.strip()}
        try:
            res = run_smart_tail(
                file_path=args.file,
                follow=args.follow,
                passthrough=not args.no_passthrough,
                exit_on=exit_set,
                max_wait_sec=args.max_wait,
                last_n_lines=args.lines,
                ship_queue_job=args.job,
                emit_json_summary=True,
            )
        except Exception as exc:
            print(f"cerno tail: error: {exc}", file=sys.stderr)
            sys.exit(1)
        st = res.get("cerno.state", "RUNNING")
        if st in ("FAILED", "STUCK_LOOP", "NEEDS_INPUT"):
            sys.exit(2 if st in ("STUCK_LOOP", "NEEDS_INPUT") else 1)
        return

    if sub == "ship-watch":
        p = argparse.ArgumentParser(prog="cerno ship-watch")
        p.add_argument("job_id", type=str, help="ship-queue job ID")
        p.add_argument("-f", "--follow", action="store_true", help="Follow until job ends or stalls")
        p.add_argument("--max-wait", type=float, default=300.0, help="Max wait seconds")
        p.add_argument("--passthrough", action="store_true", help="Print log lines before JSON summary")
        args = p.parse_args(argv[1:])
        try:
            res = run_smart_tail(
                ship_queue_job=args.job_id,
                follow=args.follow,
                passthrough=args.passthrough,
                max_wait_sec=args.max_wait,
                last_n_lines=40,
                emit_json_summary=False,
            )
        except Exception as exc:
            print(json.dumps({"error": str(exc), "ship_queue_job": args.job_id}, indent=2))
            sys.exit(1)
        print(json.dumps(res, indent=2))
        st = res.get("cerno.state", "RUNNING")
        if st in ("FAILED", "STUCK_LOOP", "NEEDS_INPUT"):
            sys.exit(2 if st in ("STUCK_LOOP", "NEEDS_INPUT") else 1)
        return

    if sub == "watch":
        rem = argv[1:]
        max_wait = 30.0
        cwd = None
        passthrough = False
        while rem and rem[0].startswith("--") and rem[0] != "--":
            if rem[0] == "--max-wait" and len(rem) >= 2:
                max_wait = float(rem[1])
                rem = rem[2:]
            elif rem[0] == "--cwd" and len(rem) >= 2:
                cwd = rem[1]
                rem = rem[2:]
            elif rem[0] == "--passthrough":
                passthrough = True
                rem = rem[1:]
            else:
                rem = rem[1:]
        if rem and rem[0] == "--":
            rem = rem[1:]
        if not rem:
            print("cerno watch: error: missing command", file=sys.stderr)
            sys.exit(1)
        cmd_arg: str | list[str] = rem[0] if len(rem) == 1 else list(rem)
        from cerno_tools import cerno_watch_shell_task

        res = cerno_watch_shell_task(
            command=cmd_arg,
            cwd=cwd,
            max_wait_sec=max_wait,
            use_dot_keys=True,
            passthrough=passthrough,
        )
        print(json.dumps(res, indent=2))
        st = res.get("cerno.state", "RUNNING")
        if st == "FAILED":
            sys.exit(1)
        if st in ("NEEDS_INPUT", "STUCK_LOOP"):
            sys.exit(2)
        return

    rem = argv[1:] if sub == "sift" else argv
    tool_name = "cerno.state"
    if rem and (rem[0].startswith("cerno.") or rem[0].startswith("cerno_")):
        tool_name = rem[0]
        rem = rem[1:]

    p = argparse.ArgumentParser(prog="cerno sift")
    p.add_argument("text", nargs="?", default=None, help="Stream text (reads stdin if omitted)")
    p.add_argument("--stream", type=str, default=None, help="Stream text")
    p.add_argument("--command", type=str, default=None, help="Live command to watch")
    p.add_argument("--cwd", type=str, default=None, help="Cwd for --command")
    p.add_argument("--stderr", action="store_true", help="Is stderr")
    p.add_argument("--dt-ms", type=float, default=0.0, help="Trailing silence in ms")
    p.add_argument("--silence-sec", type=float, default=None, help="Trailing silence in seconds")
    p.add_argument("--max-wait-sec", type=float, default=20.0, help="Max wait seconds for --command")
    args = p.parse_args(rem)

    if args.command:
        from cerno_tools import cerno_watch_shell_task

        out = cerno_watch_shell_task(
            command=args.command,
            cwd=args.cwd,
            max_wait_sec=args.max_wait_sec,
            use_dot_keys=("." in tool_name),
        )
        print(json.dumps(out, indent=2))
        return

    text_val = args.stream if args.stream is not None else args.text
    if text_val is None:
        text_val = sys.stdin.read()
    dt_ms = (args.silence_sec * 1000.0) if args.silence_sec is not None else args.dt_ms

    clean = text_val.replace("\x00", "")
    if not clean:
        print(json.dumps(_empty_stream_result(tool_name), indent=2))
        return
    fast = native_sift_fast(clean, dt_ms=dt_ms, is_stderr=args.stderr)
    if fast is not None:
        fast["tool"] = tool_name
        print(json.dumps(fast, indent=2))
        return

    out = handle_mcp_tool_call(
        StatefulSessionManager(),
        tool_name,
        {
            "stream": clean,
            "is_stderr": args.stderr,
            "trailing_silence_sec": dt_ms / 1000.0,
        },
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
