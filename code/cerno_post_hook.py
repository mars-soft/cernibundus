#!/usr/bin/env python3
"""Cernibundus (`cerno`) Universal `PostToolUse` Hook for `Bash` Tool Calls.

Runs in < 3 ms via the native C11 AVX2 engine (`cernibundus_o1_c`) after every `Bash`
tool execution:
  - Silent (`{}`) when a command succeeds normally or fails with an ordinary code error.
  - Emits `hookSpecificOutput.additionalContext` when a specialist cerno head discerns:
      * `cerno.auth_required == True` (SSH key, 401/403, expired token, `gh auth login`, etc.)
      * `cerno.resource_kill != "NORMAL"` (`OOM_KILLED` / exit 137, `DISK_FULL` / `ENOSPC`)
      * `cerno.git_conflict != "NORMAL"` (`MERGE_CONFLICT`, `REJECTED_OR_LOCK`)
      * `cerno.prompt == True` (interactive stdin prompt)
      * `cerno.hang_loop == True` (infinite retry / lock loop)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
_C8_DIR = PROJECT_ROOT / "runs" / "c8_clean_v1" / "ssm"
_PROTO_DIR = PROJECT_ROOT / "runs" / "proto_v1" / "ssm"
NATIVE_BIN = (_C8_DIR / "cernibundus_o1_c") if (_C8_DIR / "cernibundus_o1_c").is_file() else (_PROTO_DIR / "cernibundus_o1_c")
NATIVE_MODEL = (_C8_DIR / "cernibundus_ssm.int8.cerno") if (_C8_DIR / "cernibundus_ssm.int8.cerno").is_file() else (_PROTO_DIR / "cernibundus_ssm.int8.cerno")


def evaluate_post_bash(
    command: str,
    stdout: str,
    stderr: str,
    exit_code: int | None = None,
) -> dict[str, Any]:
    """Run all 8 Cernibundus heads on `(stdout, stderr, exit_code)` and return hook output."""
    out_clean = (stdout or "").replace("\x00", "")
    err_clean = (stderr or "").replace("\x00", "")
    combined = out_clean + ("\n" if out_clean and err_clean else "") + err_clean
    tail = combined[-4096:] if len(combined) > 4096 else combined

    if not tail and (exit_code is None or exit_code == 0):
        return {}

    # When stderr is present and exit_code is non-zero, mark the error stream with `<STDERR>`
    sift_text = err_clean[-4096:] if (err_clean and exit_code not in (None, 0)) else tail
    sift_is_stderr = "1" if (err_clean and exit_code not in (None, 0)) else "0"
    cmd_args = [
        str(NATIVE_BIN),
        str(NATIVE_MODEL),
        "--sift",
        sift_text,
        "250.0",
        sift_is_stderr,
    ]
    if exit_code is not None:
        cmd_args.extend(["--exit-code", str(int(exit_code))])

    cerno_res: dict[str, Any] = {}
    if NATIVE_BIN.is_file() and os.access(NATIVE_BIN, os.X_OK) and NATIVE_MODEL.is_file():
        try:
            proc = subprocess.run(
                cmd_args,
                capture_output=True,
                text=True,
                timeout=1.5,
                check=True,
            )
            cerno_res = json.loads(proc.stdout)
        except Exception:
            cerno_res = {}

    if not cerno_res:
        return {}

    tail_lower = tail.lower()
    if exit_code == 137 and any(
        k in tail_lower
        for k in ("out of memory", "oom-kill", "cannot allocate memory", "memoryerror", "killed process")
    ):
        cerno_res["cerno.resource_kill"] = cerno_res["cerno_resource_kill"] = "OOM_KILLED"
    elif exit_code == 0:
        # On explicit exit_code == 0, never emit false-positive failure diagnostics
        cerno_res["cerno.auth_required"] = cerno_res["cerno_auth_required"] = False
        cerno_res["cerno.resource_kill"] = cerno_res["cerno_resource_kill"] = "NORMAL"
        cerno_res["cerno.git_conflict"] = cerno_res["cerno_git_conflict"] = "NORMAL"

    log_path = os.environ.get("CERNO_LOG_PATH")
    if log_path:
        try:
            rec = {
                "ts": round(time.time(), 3),
                "source": "post_tool_use_hook",
                "cmd": command[:240],
                "exit_code": exit_code,
                **cerno_res,
            }
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    if exit_code == 0:
        return {}

    directives: list[str] = []
    if cerno_res.get("cerno.auth_required"):
        directives.append(
            "[CERNO: cerno.auth_required=TRUE] Command failed due to missing, invalid, or expired "
            "authentication credentials. Do NOT retry blindly or modify application logic; call "
            "`request_secret` or ask the user to authenticate."
        )
    rk = cerno_res.get("cerno.resource_kill", "NORMAL")
    if rk != "NORMAL":
        directives.append(
            f"[CERNO: cerno.resource_kill={rk}] Command failed due to system resource exhaustion "
            f"({rk}), not a code logic bug. Reduce memory/disk footprint or clean temporary files."
        )
    gc = cerno_res.get("cerno.git_conflict", "NORMAL")
    if gc != "NORMAL":
        directives.append(
            f"[CERNO: cerno.git_conflict={gc}] Git operation hit {gc}. Inspect `git status` / "
            "resolve conflicts or fetch/rebase before retrying."
        )
    if cerno_res.get("cerno.prompt"):
        directives.append(
            "[CERNO: cerno.prompt=TRUE] Command blocked waiting for interactive stdin input. "
            "Pass non-interactive flags (`-y`, `--yes`, `--non-interactive`, `GIT_TERMINAL_PROMPT=0`)."
        )
    if cerno_res.get("cerno.hang_loop"):
        directives.append(
            "[CERNO: cerno.hang_loop=TRUE] Command entered a repetitive retry or lock-wait loop."
        )

    if not directives:
        return {}

    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": " ".join(directives),
            "cerno": cerno_res,
        }
    }


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return
    try:
        payload = json.loads(raw)
    except Exception:
        print("{}")
        return
    if not isinstance(payload, dict):
        print("{}")
        return

    tool_name = str(payload.get("tool_name", ""))
    if tool_name and tool_name.lower() not in ("bash", "run_command", "shell", "exec_command"):
        print("{}")
        return

    t_in = payload.get("tool_input") or {}
    t_resp = payload.get("tool_response") or {}
    cmd = str(t_in.get("command", "")) if isinstance(t_in, dict) else ""
    if isinstance(t_resp, dict):
        stdout = str(t_resp.get("stdout", t_resp.get("output", "")))
        stderr = str(t_resp.get("stderr", ""))
        ec = t_resp.get("exit_code", t_resp.get("returncode"))
        exit_code = int(ec) if (isinstance(ec, int) and not isinstance(ec, bool)) else None
    else:
        stdout = str(t_resp)
        stderr = ""
        exit_code = None

    out = evaluate_post_bash(cmd, stdout, stderr, exit_code)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
