#!/usr/bin/env python3
"""Cernibundus PreToolUse Bash Monitor Guard (`cerno_monitor_guard.py`).

Intercepts brittle agent monitoring patterns in Claude Code / Codex `PreToolUse` Bash hooks:
  1. `tail -f` / `tail -F` / `tail --follow` on non-ship-queue logs -> suggests `cerno tail -F`.
  2. `gh pr checks --watch` / `gh run watch` -> blocks infinite polling and points to
     `watch_pull_request` (or `cerno watch`).
  3. Manual `while ...; do ... sleep ...; done`, `until ...; do ... sleep ...; done`,
     `for ...; do ... sleep ...; done`, and `watch -n` polling loops -> advises using
     `cerno watch`, `cerno tail -F`, or `ship-queue watch <JOB>`.

IMPORTANT:
  - Preserves `ship-queue watch <JOB>` and `tail -F <queue_root>/jobs/<JOB>/log`
    because `ship-queue`'s `has_watcher()` explicitly checks `proc_cmdline` for those processes!
  - Preserves legitimate one-shot commands containing the word "for" or "while" in echoed strings
    followed by a single sleep (e.g. `echo waiting for build && sleep 5 && make`).
"""

from __future__ import annotations

import json
import re
import sys

_POLL_LOOP_PATTERNS = [
    re.compile(r"(?:^|[;&|(\n'\"]\s*)\b(?:while|until)\b[\s\S]*?\bdo\b[\s\S]*?\bsleep\s+[0-9.]+\b[\s\S]*?\bdone\b", re.MULTILINE),
    re.compile(r"(?:^|[;&|(\n'\"]\s*)\bfor\s+[A-Za-z_][A-Za-z0-9_]*\s+in\b[\s\S]*?\bdo\b[\s\S]*?\bsleep\s+[0-9.]+\b[\s\S]*?\bdone\b", re.MULTILINE),
    re.compile(
        r"(?:^|[;&|(\n'\"]\s*)(?:(?:sudo|env|command|nohup)\s+(?:-[A-Za-z0-9]+\s+)*)*watch\s+(?:-[nwtd]\s*\S*\s*|--interval\b)",
        re.MULTILINE,
    ),
]

_GH_WATCH_RE = re.compile(
    r"\bgh\s+(?:pr\s+checks|run\s+watch)\b[^\n;|&]*--watch|\bgh\s+run\s+watch\b"
)

_RAW_TAIL_FOLLOW_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:(?:sudo|env|command)\s+)*tail\s+(?:-[nqc]\s*\S+\s+)*(?:-[A-Za-z]*[fF]\b|--follow\b)"
)

_SAFE_SHIP_QUEUE_WATCH_RE = re.compile(
    r"^\s*(?:ship-queue(?:\.sh)?\s+watch\s+\S+|tail\s+(?:-[nqc]\s*\S+\s+)*-F\s+\S*/jobs/[0-9]+/log)\s*$"
)


def check_bash_command(cmd: str) -> tuple[bool, str]:
    """Return `(allow, message)`. Preserves legitimate `ship-queue watch` commands."""
    stripped = cmd.strip()
    if not stripped:
        return True, ""

    # Allow pure `ship-queue watch <ID>` or `tail -F .../jobs/<ID>/log` (without polling loops chained onto it)
    if _SAFE_SHIP_QUEUE_WATCH_RE.match(stripped):
        return True, ""

    # 1. Block `gh pr checks --watch` / `gh run watch`
    if _GH_WATCH_RE.search(stripped):
        return (
            False,
            "cerno monitor guard: refusing `gh ... watch` polling loop. "
            "Use `watch_pull_request` for PR checks or `cerno watch -- <cmd>` / `cerno_state` MCP tool for one-shot CI inspection.",
        )

    # 2. Block `while/until/for ... do ... sleep ... done` and `watch -n` polling loops (including inside bash -c / sudo)
    for pat in _POLL_LOOP_PATTERNS:
        if pat.search(stripped):
            return (
                False,
                "cerno monitor guard: refusing manual shell polling loop (`while/until/for ... sleep` or `watch -n`). "
                "Use `ship-queue watch <JOB>` for ship-queue jobs, `watch_pull_request` for PRs, or `cerno tail -F <logfile>` / `cerno watch -- <cmd>` for local processes.",
            )

    # 3. Block raw `tail -f` / `tail -F` (unless it is specifically `tail -F .../jobs/<ID>/log` for ship-queue or `cerno tail`)
    if _RAW_TAIL_FOLLOW_RE.search(stripped) and "/jobs/" not in stripped and "cerno tail" not in stripped:
        return (
            False,
            "cerno monitor guard: refusing raw `tail -f/-F`. "
            "Use `cerno tail -F <logfile>` (or MCP `cerno_tail_file`) so output passes through while Cernibundus watches in O(1) memory for prompts and hang loops.",
        )

    return True, ""


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print("{}")
        return

    tool_input = payload.get("tool_input") or {}
    cmd = str(tool_input.get("command", ""))
    allow, reason = check_bash_command(cmd)
    if not allow:
        print(reason, file=sys.stderr)
        sys.exit(2)
    print("{}")


if __name__ == "__main__":
    main()
