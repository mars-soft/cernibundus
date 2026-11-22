"""Desktop admin quarantine puller, second-pass secret scrubber, and deduplicator (`pull`)."""

from __future__ import annotations

import base64
import binascii
import collections
import datetime
import fcntl
import gzip
import io
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from cerno_telemetry_patterns import (
    ISO_UTC_RE,
    SOURCE_ID_RE,
    detect_secret,
    external_secret_scan,
)
from cerno_telemetry_scrub import (
    CHUNK_STRUCT,
    MAX_COMMAND_BYTES,
    MAX_STREAM_BYTES,
    anonymize_bytes,
    iter_capture_dirs,
    sha256_bytes,
    text_keys,
)
from cerno_telemetry_upload import (
    CERNO_CLIENT_VERSION,
    NO_REDIRECT_OPENER,
    load_json_dict,
    write_json_0600_atomic,
)

MAX_DECOMPRESSED_PULL_BYTES = 16 * 1024 * 1024


def _bounded_gunzip(gz_raw: bytes, max_bytes: int) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(gz_raw), mode="rb") as gz:
        out = gz.read(max_bytes + 1)
    if len(out) > max_bytes:
        raise ValueError(f"Decompressed object exceeds {max_bytes} bytes")
    return out


def _admin_request(
    url: str,
    headers: dict[str, str],
    method: str = "GET",
    data: bytes | None = None,
    timeout: int = 25,
) -> tuple[int, Any, bytes]:
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 2:
                wait_s = min(65, max(5, int(exc.headers.get("Retry-After") or 15)))
                time.sleep(wait_s)
                continue
            return exc.code, exc.headers, exc.read()
    return 429, {}, b""


def _bulk_delete_keys(base_url: str, headers: dict[str, str], keys: list[str]) -> int:
    deleted = 0
    del_hdrs = {**headers, "Content-Type": "application/json"}
    for i in range(0, len(keys), 100):
        chunk = keys[i : i + 100]
        st, _, _ = _admin_request(
            f"{base_url}/v1/admin/objects/delete",
            del_hdrs,
            method="POST",
            data=json.dumps({"keys": chunk}).encode("utf-8"),
            timeout=20,
        )
        if st == 200:
            deleted += len(chunk)
    return deleted


def _load_existing_dedup(out_dir: Path) -> tuple[set[str], set[str], set[str]]:
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    seen_pairs: set[str] = set()
    for d in iter_capture_dirs(out_dir):
        try:
            rec = json.loads((d / "receipt.json").read_text(encoding="utf-8"))
            seen_ids.add(str(rec.get("source_id", "")))
            seen_shas.add(str(rec.get("stream_sha256", "")))
            _, pairs = text_keys((d / "stream.bin").read_bytes())
            seen_pairs.update(pairs)
        except (OSError, ValueError):
            continue
    return seen_ids, seen_shas, seen_pairs


def _write_community_capture(
    out_dir: Path, rec: dict[str, Any], cmd_bytes: bytes, stream_bytes: bytes, install_id: str, source_hmac: str
) -> Path:
    day = rec["timestamp_utc"][:10]
    run_dir = out_dir / day / rec["source_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(run_dir, 0o700)

    chunks_raw = bytearray()
    for ch in rec["chunks"]:
        chunks_raw.extend(CHUNK_STRUCT.pack(ch["offset"], ch["len"], ch["dt_us"], 1 if ch["channel"] == "stderr" else 0))

    for fn, payload in (("command.txt", cmd_bytes), ("stream.bin", stream_bytes), ("chunks.idx", bytes(chunks_raw))):
        fd = os.open(run_dir / fn, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)

    receipt = {
        "schema_version": 1,
        "source_id": rec["source_id"],
        "method": "direct_capture",
        "provenance": rec["provenance"],
        "cerno_version": rec["cerno_version"],
        "timestamp_utc": rec["timestamp_utc"],
        "complete": rec["complete"],
        "os_exit": rec["os_exit"],
        "exit_signal": rec["exit_signal"],
        "is_tail_mode": rec["is_tail_mode"],
        "stream_sha256": sha256_bytes(stream_bytes),
        "stream_bytes": len(stream_bytes),
        "command_sha256": sha256_bytes(cmd_bytes),
        "command_bytes": len(cmd_bytes),
        "chunks_sha256": sha256_bytes(bytes(chunks_raw)),
        "chunks_count": len(rec["chunks"]),
        "channel": rec["channel"],
        "timing_available": True,
        "os_family": rec["os_family"],
        "arch": rec["arch"],
        "harness": rec["harness"],
        "session_hash": rec["session_hash"],
        "project_hash": rec["project_hash"],
        "install_id": install_id,
        "source_hmac": source_hmac,
        "model_sha256": rec["model_sha256"],
        "mode": rec["mode"],
        "flags": rec["flags"],
        "elapsed_ms": rec["elapsed_ms"],
        "child_wall_ms": rec["child_wall_ms"],
        "interrupted_early": rec["interrupted_early"],
        "interrupt_reason": rec["interrupt_reason"],
        "left_process_alive": rec["left_process_alive"],
        "policy_overrides_applied": rec["policy_overrides_applied"],
        "disagreement": rec["disagreement"],
        "alerts": rec["alerts"],
        "raw_predictions": rec["raw_predictions"],
        "final_predictions": rec["final_predictions"],
        "final_logits": rec["final_logits"],
        "scrubbed": True,
    }
    write_json_0600_atomic(run_dir / "receipt.json", receipt)

    idx_p = out_dir / "index.jsonl"
    row = {
        "source_id": receipt["source_id"],
        "rel_dir": f"{day}/{receipt['source_id']}",
        "timestamp_utc": receipt["timestamp_utc"],
        "mode": receipt["mode"],
        "complete": receipt["complete"],
        "os_exit": receipt["os_exit"],
        "stream_bytes": receipt["stream_bytes"],
        "channel": receipt["channel"],
        "harness": receipt["harness"],
        "install_id": install_id,
        "source_hmac": source_hmac,
        "project_hash": receipt["project_hash"],
        "session_hash": receipt["session_hash"],
        "raw_outcome": receipt["raw_predictions"]["outcome"],
        "final_outcome": receipt["final_predictions"]["outcome"],
        "alerts": len(receipt["alerts"]),
        "disagreement": receipt["disagreement"],
    }
    fd = os.open(idx_p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return run_dir


def _audit_drop(out_dir: Path, reason: str, key: str, source_id: str, source_hmac: str) -> None:
    p = out_dir / ".dropped_audit.jsonl"
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "reason": reason,
                    "key": key,
                    "source_id": source_id,
                    "source_hmac": source_hmac,
                }
            )
            + "\n"
        )


def cmd_pull(args: Any) -> int:
    base_url = args.url.rstrip("/")
    if not base_url.startswith("https://"):
        raise SystemExit("cerno-telemetry pull: --url must start with https://")
    token_path = Path(args.admin_token_file)
    if not token_path.is_file():
        raise SystemExit(f"cerno-telemetry pull: admin token file not found: {token_path}")
    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit("cerno-telemetry pull: admin token file is empty")

    # N2: fail closed on pull if external scanners are enabled but missing from PATH
    if args.external_scanners == "auto":
        if not shutil.which("gitleaks") or not shutil.which("trufflehog"):
            raise SystemExit("cerno-telemetry pull: refusing to run with --external-scanners auto when gitleaks or trufflehog is missing")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    pull_state_p = out_dir / ".pull_state.json"
    lock_p = out_dir / ".pull.lock"
    with lock_p.open("a+") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        return _cmd_pull_locked(args, base_url, token, out_dir, pull_state_p)


def _cmd_pull_locked(args: Any, base_url: str, token: str, out_dir: Path, pull_state_p: Path) -> int:
    pull_state = load_json_dict(pull_state_p, {"source_day_counts": {}})
    source_day_counts: dict[str, int] = pull_state.setdefault("source_day_counts", {})
    seen_ids, seen_shas, seen_pairs = _load_existing_dedup(out_dir)
    headers = {"Authorization": f"Bearer {token}", "User-Agent": f"cerno-pull/{CERNO_CLIENT_VERSION}"}
    stats = collections.Counter()
    cursor: str | None = None
    processed_objs = 0
    max_objs = max(1, int(args.limit))

    while processed_objs < max_objs:
        page_lim = min(100, max_objs - processed_objs)
        q = f"limit={page_lim}" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
        st, _h, body = _admin_request(f"{base_url}/v1/admin/quarantine?{q}", headers)
        if st != 200:
            stats[f"list_http_{st}"] += 1
            break
        listing = json.loads(body.decode("utf-8"))
        objects = listing.get("objects", [])
        if not objects:
            break

        keys_to_delete: list[str] = []
        for obj in objects:
            processed_objs += 1
            stats["objects_seen"] += 1
            key = obj["key"]
            meta = obj.get("metadata") or {}
            install_id = str(meta.get("install_id") or "unknown")
            source_hmac = str(meta.get("source_hmac") or install_id)
            recv_day = str(meta.get("received_at") or "")[:10] or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            cap_key = f"{source_hmac}:{recv_day}"

            # N5: check source daily cap from list metadata BEFORE issuing GET!
            if source_day_counts.get(cap_key, 0) >= args.max_per_install_day:
                stats["skipped_capped_before_get"] += 1
                _audit_drop(out_dir, "source_cap_pre_get", key, "", source_hmac)
                keys_to_delete.append(key)
                continue

            enc_key = urllib.parse.quote(key, safe="/")
            try:
                gst, ghdrs, gz_raw = _admin_request(f"{base_url}/v1/admin/object/{enc_key}", headers, timeout=30)
                if gst != 200:
                    stats[f"get_http_{gst}"] += 1
                    continue
                expected_batch_sha = (ghdrs.get("X-Batch-Sha256") or "").strip()
                if not expected_batch_sha:
                    stats["missing_batch_sha"] += 1
                    _audit_drop(out_dir, "missing_batch_sha", key, "", source_hmac)
                    keys_to_delete.append(key)
                    continue
                raw_jsonl_bytes = _bounded_gunzip(gz_raw, MAX_DECOMPRESSED_PULL_BYTES)
                if sha256_bytes(raw_jsonl_bytes) != expected_batch_sha:
                    stats["batch_hash_mismatch"] += 1
                    _audit_drop(out_dir, "batch_hash_mismatch", key, "", source_hmac)
                    keys_to_delete.append(key)
                    continue

                for line in raw_jsonl_bytes.decode("utf-8").split("\n"):
                    if not line.strip():
                        continue
                    stats["records_seen"] += 1
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        stats["dropped_corrupt"] += 1
                        continue
                    sid = str(rec.get("source_id") or "")
                    ts_utc = str(rec.get("timestamp_utc") or "")
                    if not SOURCE_ID_RE.match(sid) or not ISO_UTC_RE.match(ts_utc):
                        stats["dropped_bad_id"] += 1
                        continue
                    if source_day_counts.get(cap_key, 0) >= args.max_per_install_day:
                        stats["dropped_source_cap"] += 1
                        _audit_drop(out_dir, "source_cap", key, sid, source_hmac)
                        continue
                    if sid in seen_ids:
                        stats["dropped_dup_id"] += 1
                        continue

                    cmd_b64 = rec.get("command_b64")
                    stream_b64 = rec.get("stream_b64")
                    if not isinstance(cmd_b64, str) or not isinstance(stream_b64, str):
                        stats["dropped_corrupt"] += 1
                        continue
                    cmd_bytes = base64.b64decode(cmd_b64, validate=True)
                    stream_bytes = base64.b64decode(stream_b64, validate=True)
                    if (
                        len(cmd_bytes) == 0
                        or len(cmd_bytes) > MAX_COMMAND_BYTES
                        or len(stream_bytes) > MAX_STREAM_BYTES
                        or sha256_bytes(cmd_bytes) != rec.get("command_sha256")
                        or sha256_bytes(stream_bytes) != rec.get("stream_sha256")
                    ):
                        stats["dropped_corrupt"] += 1
                        continue

                    hit = detect_secret(cmd_bytes) or detect_secret(stream_bytes)
                    if hit is None and args.external_scanners == "auto":
                        hit = external_secret_scan(cmd_bytes, stream_bytes, include_trufflehog=True, require_scanners=True)
                    if hit is not None:
                        stats["dropped_secrets"] += 1
                        _audit_drop(out_dir, f"secret:{hit}", key, sid, source_hmac)
                        continue

                    if anonymize_bytes(cmd_bytes, b"", b"") != cmd_bytes or anonymize_bytes(stream_bytes, b"", b"") != stream_bytes:
                        stats["dropped_unscrubbed_pii"] += 1
                        _audit_drop(out_dir, "unscrubbed_pii", key, sid, source_hmac)
                        continue

                    _, pairs = text_keys(stream_bytes)
                    overlap = len(pairs & seen_pairs) if pairs else 0
                    is_near_dup = len(pairs) >= 3 and (overlap / len(pairs)) >= 0.80
                    if rec["stream_sha256"] in seen_shas or is_near_dup:
                        stats["dropped_dup_content"] += 1
                        _audit_drop(out_dir, "dup_content", key, sid, source_hmac)
                        continue

                    if not args.dry_run:
                        _write_community_capture(out_dir, rec, cmd_bytes, stream_bytes, install_id, source_hmac)
                    seen_ids.add(sid)
                    seen_shas.add(rec["stream_sha256"])
                    seen_pairs.update(pairs)
                    source_day_counts[cap_key] = source_day_counts.get(cap_key, 0) + 1
                    stats["accepted"] += 1
                keys_to_delete.append(key)
            except (ValueError, json.JSONDecodeError, gzip.BadGzipFile, UnicodeDecodeError, binascii.Error) as exc:
                # N4: deterministic permanent object corruption -> audit & drain so it can never jam pull
                stats["object_corrupt_drained"] += 1
                _audit_drop(out_dir, f"corrupt:{type(exc).__name__}", key, "", source_hmac)
                keys_to_delete.append(key)
            except Exception as exc:
                # Transient error -> keep remote object for next retry
                stats["object_transient_errors"] += 1
                _audit_drop(out_dir, f"transient:{type(exc).__name__}", key, "", source_hmac)

        # N5: single bulk DELETE call per page (drains 100 objects in 1 admin call!)
        if keys_to_delete and not args.dry_run and not args.keep_remote:
            stats["remote_deleted"] += _bulk_delete_keys(base_url, headers, keys_to_delete)

        if not listing.get("truncated") or not listing.get("cursor"):
            break
        cursor = listing["cursor"]

    if not args.dry_run:
        if len(source_day_counts) > 10000:
            for k in sorted(source_day_counts.keys())[:-10000]:
                del source_day_counts[k]
        write_json_0600_atomic(pull_state_p, pull_state)

    print(json.dumps({"out_dir": str(out_dir), "dry_run": bool(args.dry_run), **dict(stats)}, indent=2))
    return 0
