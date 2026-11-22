#!/usr/bin/env python3
"""cerno-telemetry: Validator, RSI indexer, pruner, scrubber/exporter, uploader, and desktop puller."""

from __future__ import annotations

import argparse
import collections
import getpass
import gzip
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure sibling modules import cleanly when invoked via symlink in ~/.local/bin/cerno-telemetry
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cerno_telemetry_scrub import (  # noqa: E402
    build_export_record,
    config_path,
    default_capture_dir,
    iter_capture_dirs,
    load_telemetry_config,
    validate_one,
)
from cerno_telemetry_pull import cmd_pull  # noqa: E402
from cerno_telemetry_upload import cmd_upload  # noqa: E402


def _safe_user_bytes() -> bytes:
    try:
        return getpass.getuser().encode("utf-8", errors="ignore")
    except Exception:
        return (os.environ.get("USER") or "").encode("utf-8", errors="ignore")


def configured_max_spool_mb() -> int:
    data = load_telemetry_config()
    try:
        v = int(data.get("max_spool_mb") or 512)
        if v > 0:
            return v
    except (TypeError, ValueError):
        pass
    return 512


def cmd_validate(args: argparse.Namespace) -> int:
    root = Path(args.dir) if args.dir else default_capture_dir()
    dirs = iter_capture_dirs(root)
    ok_cnt = 0
    bad: list[tuple[str, str]] = []
    for d in dirs:
        ok, msg, _ = validate_one(d)
        if ok:
            ok_cnt += 1
        else:
            bad.append((d.name, msg))
    print(
        json.dumps(
            {
                "capture_dir": str(root),
                "total": len(dirs),
                "valid": ok_cnt,
                "invalid": len(bad),
                "errors": [{"source_id": sid, "error": err} for sid, err in bad[:20]],
            },
            indent=2,
        )
    )
    return 0 if not bad else 1


def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.dir) if args.dir else default_capture_dir()
    dirs = iter_capture_dirs(root)
    by_harness: collections.Counter[str] = collections.Counter()
    by_mode: collections.Counter[str] = collections.Counter()
    by_channel: collections.Counter[str] = collections.Counter()
    complete_cnt = disagree_cnt = alert_cnt = 0
    rows: list[dict[str, Any]] = []

    for d in dirs:
        ok, _msg, rec = validate_one(d)
        if not ok or rec is None:
            continue
        by_harness[str(rec.get("harness", "unknown"))] += 1
        by_mode[str(rec.get("mode", "unknown"))] += 1
        by_channel[str(rec.get("channel", "unknown"))] += 1
        if rec.get("complete"):
            complete_cnt += 1
        if rec.get("disagreement"):
            disagree_cnt += 1
        if rec.get("alerts"):
            alert_cnt += 1
        if args.disagreements_only and not rec.get("disagreement"):
            continue
        rows.append(
            {
                "source_id": rec["source_id"],
                "dir": str(d),
                "timestamp_utc": rec["timestamp_utc"],
                "mode": rec["mode"],
                "complete": rec["complete"],
                "os_exit": rec["os_exit"],
                "stream_bytes": rec["stream_bytes"],
                "channel": rec["channel"],
                "harness": rec["harness"],
                "project_hash": rec["project_hash"],
                "session_hash": rec["session_hash"],
                "raw_outcome": rec["raw_predictions"]["outcome"],
                "final_outcome": rec["final_predictions"]["outcome"],
                "alerts": len(rec["alerts"]),
                "disagreement": rec["disagreement"],
            }
        )

    print(
        json.dumps(
            {
                "capture_dir": str(root),
                "valid_captures": sum(by_mode.values()),
                "complete_direct_captures": complete_cnt,
                "prefix_only_captures": sum(by_mode.values()) - complete_cnt,
                "disagreements": disagree_cnt,
                "with_alerts": alert_cnt,
                "by_harness": dict(by_harness),
                "by_mode": dict(by_mode),
                "by_channel": dict(by_channel),
                "cases": rows[-args.limit :] if args.limit > 0 else rows,
            },
            indent=2,
        )
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    root = Path(args.dir) if args.dir else default_capture_dir()
    dirs = iter_capture_dirs(root)
    user_b = _safe_user_bytes()
    host_b = socket.gethostname().encode("utf-8", errors="ignore")

    dropped_by_rule: collections.Counter[str] = collections.Counter()
    invalid_cnt = 0
    exported_records: list[dict[str, Any]] = []
    total_stream_bytes = 0

    for d in dirs:
        ok, _msg, rec = validate_one(d)
        if not ok or rec is None:
            invalid_cnt += 1
            continue
        if args.disagreements_only and not rec.get("disagreement"):
            continue

        exp, hit = build_export_record(d, rec, user_b, host_b, use_external_scanners=(args.external_scanners == "auto"))
        if hit is not None:
            dropped_by_rule[hit] += 1
            continue
        assert exp is not None
        total_stream_bytes += exp["stream_bytes"]
        exported_records.append(exp)
        if args.max_records and len(exported_records) >= args.max_records:
            break

    report = {
        "capture_dir": str(root),
        "dry_run": bool(args.dry_run),
        "eligible_exported": len(exported_records),
        "dropped_secrets": sum(dropped_by_rule.values()),
        "dropped_by_rule": dict(dropped_by_rule),
        "skipped_invalid": invalid_cnt,
        "scrubbed_stream_bytes": total_stream_bytes,
        "out": args.out if not args.dry_run else None,
    }

    if not args.dry_run:
        if not args.out:
            print("cerno-telemetry export: --out <path.jsonl.gz> is required unless --dry-run is set", file=sys.stderr)
            return 2
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(out_p.parent), prefix=f".{out_p.name}.", suffix=".tmp")
        try:
            os.chmod(fd, 0o600)
            with os.fdopen(fd, "wb") as raw_fh, gzip.GzipFile(fileobj=raw_fh, mode="wb") as gz:
                for item in exported_records:
                    gz.write((json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8"))
            os.replace(tmp_name, out_p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    print(json.dumps(report, indent=2))
    return 0


def dir_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def _newest_mtime(run_dir: Path) -> float:
    newest = 0.0
    try:
        newest = run_dir.stat().st_mtime
    except OSError:
        pass
    for f in run_dir.iterdir():
        try:
            mt = f.stat().st_mtime
            if mt > newest:
                newest = mt
        except OSError:
            pass
    return newest


def _source_pid_alive(dir_name: str) -> bool:
    parts = dir_name.split("-")
    if len(parts) == 4 and parts[0] == "cerno" and parts[2].isdigit():
        pid = int(parts[2])
        if pid > 1:
            try:
                os.kill(pid, 0)
                return True
            except PermissionError:
                return True
            except ProcessLookupError:
                return False
    return False


def cmd_prune(args: argparse.Namespace) -> int:
    root = Path(args.dir) if args.dir else default_capture_dir()
    max_mb = args.max_mb if args.max_mb is not None else configured_max_spool_mb()
    budget = max_mb * 1024 * 1024
    now = time.time()
    entries: list[tuple[int, float, int, Path]] = []
    orphans_removed = 0
    total = 0

    if root.is_dir():
        for day_dir in sorted(root.iterdir()):
            if not day_dir.is_dir() or day_dir.name.startswith("."):
                continue
            for run_dir in sorted(day_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                sz = dir_size_bytes(run_dir)
                mtime = _newest_mtime(run_dir)
                receipt_p = run_dir / "receipt.json"
                # N6: NEVER reap live captures — check BOTH PID liveness AND newest file mtime!
                if not receipt_p.is_file():
                    if not _source_pid_alive(run_dir.name) and (now - mtime > 3600):
                        if not args.dry_run:
                            shutil.rmtree(run_dir, ignore_errors=True)
                        orphans_removed += 1
                    else:
                        total += sz
                    continue
                total += sz
                is_disagree = 0
                try:
                    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
                    is_disagree = 1 if rec.get("disagreement") else 0
                except (OSError, ValueError):
                    pass
                entries.append((is_disagree, mtime, sz, run_dir))

    entries.sort()
    removed: list[str] = []
    freed = 0
    for _is_d, _mt, sz, d in entries:
        if total - freed <= budget:
            break
        if not args.dry_run:
            shutil.rmtree(d, ignore_errors=True)
        removed.append(d.name)
        freed += sz

    print(
        json.dumps(
            {
                "capture_dir": str(root),
                "dry_run": bool(args.dry_run),
                "budget_mb": max_mb,
                "before_bytes": total,
                "freed_bytes": freed,
                "after_bytes": total - freed,
                "removed_count": len(removed),
                "orphans_removed": orphans_removed,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="cerno-telemetry", description="Cerno RSI capture validator, scrubber, and sync CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Cryptographically validate local direct captures")
    p_val.add_argument("--dir", help="Override capture directory")
    p_val.set_defaults(func=cmd_validate)

    p_idx = sub.add_parser("index", help="Summarize RSI-ready captures and disagreements")
    p_idx.add_argument("--dir", help="Override capture directory")
    p_idx.add_argument("--disagreements-only", action="store_true")
    p_idx.add_argument("--limit", type=int, default=50)
    p_idx.set_defaults(func=cmd_index)

    p_exp = sub.add_parser("export", help="Secret-scrub, anonymize, and export opt-in training bundle (.jsonl.gz)")
    p_exp.add_argument("--dir", help="Override capture directory")
    p_exp.add_argument("--out", help="Output .jsonl.gz bundle path")
    p_exp.add_argument("--disagreements-only", action="store_true")
    p_exp.add_argument("--dry-run", action="store_true")
    p_exp.add_argument("--max-records", type=int, default=0)
    p_exp.add_argument("--external-scanners", choices=["auto", "off"], default="auto")
    p_exp.set_defaults(func=cmd_export)

    p_pr = sub.add_parser("prune", help="Enforce ring-buffer max_spool_mb cap and reap orphan capture dirs")
    p_pr.add_argument("--dir", help="Override capture directory")
    p_pr.add_argument("--max-mb", type=int, default=None)
    p_pr.add_argument("--dry-run", action="store_true")
    p_pr.set_defaults(func=cmd_prune)

    p_up = sub.add_parser("upload", help="Batch-upload scrubbed opt-in captures to ingest Worker")
    p_up.add_argument("--dir", help="Override capture directory")
    p_up.add_argument("--url", help="Override https:// ingest base URL")
    p_up.add_argument("--state-file", help="Override watermark state file path")
    p_up.add_argument("--healthy-rate", type=float, default=1.0, help="Sampling rate for non-disagreement runs (0..1)")
    p_up.add_argument("--max-records", type=int, default=50)
    p_up.add_argument("--external-scanners", choices=["auto", "off"], default="auto")
    p_up.add_argument("--dry-run", action="store_true")
    p_up.add_argument("--ignore-ci", action="store_true", help="Ignore CI=true for explicit tests (never bypasses DO_NOT_TRACK)")
    p_up.add_argument("--one-shot-opt-in", action="store_true", help="Explicitly opt in for this one-shot upload to --url")
    p_up.set_defaults(func=cmd_upload)

    p_pl = sub.add_parser("pull", help="Admin pull, second-pass scrub, dedup, and drain R2 quarantine")
    p_pl.add_argument("--url", required=True, help="Ingest Worker https:// base URL")
    p_pl.add_argument("--out-dir", required=True, help="Local community dataset output directory")
    p_pl.add_argument(
        "--admin-token-file",
        default=str(config_path().parent / "admin-token"),
        help="Path to 0600 file containing CERNO_ADMIN_TOKEN",
    )
    p_pl.add_argument("--limit", type=int, default=100)
    p_pl.add_argument("--max-per-install-day", type=int, default=200)
    p_pl.add_argument("--external-scanners", choices=["auto", "off"], default="auto")
    p_pl.add_argument("--keep-remote", action="store_true", help="Do not DELETE quarantine objects after pull")
    p_pl.add_argument("--dry-run", action="store_true")
    p_pl.set_defaults(func=cmd_pull)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
