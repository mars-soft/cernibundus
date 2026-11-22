"""Opt-in client batch uploader (`upload`) for Cerno RSI telemetry."""

from __future__ import annotations

import datetime
import fcntl
import getpass
import gzip
import hashlib
import json
import os
import socket
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from cerno_telemetry_scrub import (
    build_export_record,
    config_path,
    default_capture_dir,
    iter_capture_dirs,
    load_telemetry_config,
    validate_one,
)

CERNO_CLIENT_VERSION = "2.2.0"
# Sized to stay comfortably inside Cloudflare Workers Free-plan CPU limits (N3)
MAX_BATCH_RECORDS = 10
MAX_BATCH_GZ_BYTES = 128 * 1024
MAX_BATCH_RAW_BYTES = 512 * 1024
MAX_CAPTURE_AGE_DAYS = 14
DAILY_UPLOAD_CAP_BYTES = 10 * 1024 * 1024
TRUTHY_ENV = {"1", "true", "yes", "on"}
FALSY_ENV = {"0", "false", "no", "off"}


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so Authorization / ingest-key headers can never leak to third parties."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked ({code})", headers, fp)


NO_REDIRECT_OPENER = urllib.request.build_opener(NoRedirectHandler())


def safe_user_bytes() -> bytes:
    try:
        return getpass.getuser().encode("utf-8", errors="ignore")
    except Exception:
        return (os.environ.get("USER") or "").encode("utf-8", errors="ignore")


def write_json_0600_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_json_dict(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except (OSError, ValueError):
            pass
    return default


def _state_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "cerno"
    return Path.home() / ".local" / "share" / "cerno"


def _rotating_install_id() -> str:
    p = config_path().parent / "install_id.json"
    month = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("month") == month and isinstance(d.get("install_id"), str):
                uuid.UUID(d["install_id"], version=4)
                return d["install_id"]
        except (OSError, ValueError):
            pass
    new_id = str(uuid.uuid4())
    write_json_0600_atomic(p, {"month": month, "install_id": new_id})
    return new_id


def _save_upload_state(path: Path, state: dict[str, Any]) -> None:
    state["uploaded_ids"] = state.get("uploaded_ids", [])[-50000:]
    daily = state.get("daily_bytes", {})
    if isinstance(daily, dict) and len(daily) > 14:
        for k in sorted(daily.keys())[:-14]:
            del daily[k]
    fails = state.get("single_5xx_counts", {})
    if isinstance(fails, dict) and len(fails) > 1000:
        for k in list(fails.keys())[:-1000]:
            del fails[k]
    deprio = state.get("deprioritized_5xx", [])
    if isinstance(deprio, list) and len(deprio) > 1000:
        state["deprioritized_5xx"] = deprio[-1000:]
    write_json_0600_atomic(path, state)


def _select_by_sampling(source_id: str, disagreement: bool, healthy_rate: float) -> bool:
    if disagreement or healthy_rate >= 1.0:
        return True
    if healthy_rate <= 0.0:
        return False
    h = int(hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < healthy_rate


def _is_stale_timestamp(ts_utc: str, now_utc: datetime.datetime) -> bool:
    try:
        dt = datetime.datetime.fromisoformat(ts_utc.replace("Z", "+00:00"))
    except ValueError:
        return True
    age = (now_utc - dt).total_seconds()
    return age > MAX_CAPTURE_AGE_DAYS * 86400 or age < -300


MAX_REQUESTS_PER_RUN = 4
RECORD_SCOPED_4XX = frozenset({
    "invalid_schema",
    "unexpected_field",
    "invalid_timestamp",
    "invalid_base64",
    "field_too_large",
    "hash_mismatch",
    "invalid_chunks",
    "invalid_json",
    "invalid_utf8",
    "all_records_dropped",
    "payload_too_large",
    "decompressed_too_large",
    "zip_bomb_rejected",
    "too_many_lines",
    "too_many_records",
    "canonical_too_large",
    "canonical_gz_too_large",
})
SYSTEMIC_5XX = frozenset({"hmac_unconfigured", "rate_limiter_unconfigured", "admin_unconfigured"})


def _parse_error_fields(body: Any) -> tuple[str, str]:
    if not isinstance(body, dict):
        return "", ""
    err, msg = body.get("error"), body.get("message")
    if isinstance(err, str) or isinstance(msg, str):
        return str(err or ""), str(msg or "")
    raw = body.get("error_body")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return str(parsed.get("error") or ""), str(parsed.get("message") or "")
        except ValueError:
            pass
    return "", ""


SYSTEMIC_4XX = frozenset({
    "invalid_header",
    "unsupported_schema",
    "invalid_content_length",
    "unauthorized",
    "rate_limited",
    "unsupported_media_type",
    "unsupported_encoding",
})


def _is_record_scoped_4xx(status: int, body: Any) -> bool:
    if status not in (400, 413, 422):
        return False
    err, msg = _parse_error_fields(body)
    if err in SYSTEMIC_4XX:
        return False
    if err in RECORD_SCOPED_4XX:
        return True
    return "record[" in msg


def _post_batch(endpoint: str, gz_bytes: bytes, install_id: str) -> tuple[int, dict[str, Any]]:
    headers = {
        "Content-Type": "application/x-ndjson",
        "Content-Encoding": "gzip",
        "X-Cerno-Schema": "1",
        "X-Cerno-Version": CERNO_CLIENT_VERSION,
        "X-Install-Id": install_id,
        "User-Agent": f"cerno/{CERNO_CLIENT_VERSION}",
    }
    ingest_key = os.environ.get("CERNO_INGEST_KEY", "").strip()
    if ingest_key:
        headers["X-Cerno-Ingest-Key"] = ingest_key
    req = urllib.request.Request(endpoint, data=gz_bytes, headers=headers, method="POST")
    try:
        with NO_REDIRECT_OPENER.open(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        return exc.code, {"error_body": body}


def _send_recursive(
    endpoint: str,
    records: list[dict[str, Any]],
    ids: list[str],
    install_id: str,
    uploaded_set: set[str],
    state: dict[str, Any],
    today: str,
    ctx: dict[str, Any],
) -> dict[str, Any]:
    if ctx["requests"] >= MAX_REQUESTS_PER_RUN:
        return {"uploaded": 0, "isolated_bad": 0, "bytes": 0, "last_status": ctx["last_status"], "server": ctx["last_server"]}

    jsonl = "\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in records) + "\n"
    gz_bytes = gzip.compress(jsonl.encode("utf-8"), compresslevel=6)
    ctx["requests"] += 1
    try:
        status, body = _post_batch(endpoint, gz_bytes, install_id)
    except Exception as exc:
        return {"uploaded": 0, "isolated_bad": 0, "bytes": 0, "last_status": 0, "error": type(exc).__name__}

    ctx["last_status"] = status
    ctx["last_server"] = body

    if status in (200, 202):
        ctx["any_success"] = True
        fails = state.get("single_5xx_counts")
        deprio = state.get("deprioritized_5xx")
        for sid in ids:
            if isinstance(fails, dict):
                fails.pop(sid, None)
            if isinstance(deprio, list) and sid in deprio:
                deprio.remove(sid)
            if sid not in uploaded_set:
                uploaded_set.add(sid)
                state.setdefault("uploaded_ids", []).append(sid)
        daily = state.setdefault("daily_bytes", {})
        daily[today] = int(daily.get(today, 0)) + len(gz_bytes)
        return {"uploaded": len(records), "isolated_bad": 0, "bytes": len(gz_bytes), "last_status": status, "server": body}

    err_code, _ = _parse_error_fields(body)
    if status in (400, 413, 422):
        if not _is_record_scoped_4xx(status, body):
            # Batch/header/config rejection (e.g. invalid_header): stop immediately, never mark valid records done (M1)
            return {"uploaded": 0, "isolated_bad": 0, "bytes": 0, "last_status": status, "server": body}
        if len(records) == 1:
            uploaded_set.add(ids[0])
            state.setdefault("uploaded_ids", []).append(ids[0])
            return {"uploaded": 0, "isolated_bad": 1, "bytes": 0, "last_status": status, "server": body}
    elif status in (500, 502, 503):
        if err_code in SYSTEMIC_5XX:
            # Server misconfiguration (e.g. missing HMAC key): abort run, zero strikes (M1)
            return {"uploaded": 0, "isolated_bad": 0, "bytes": 0, "last_status": status, "server": body}
        if len(records) == 1:
            ctx["pending_5xx"].append(ids[0])
            return {"uploaded": 0, "isolated_bad": 0, "bytes": 0, "last_status": status, "server": body}
    else:
        return {"uploaded": 0, "isolated_bad": 0, "bytes": 0, "last_status": status, "server": body}

    mid = len(records) // 2
    left = _send_recursive(endpoint, records[:mid], ids[:mid], install_id, uploaded_set, state, today, ctx)
    if left["last_status"] == 429 or ctx["requests"] >= MAX_REQUESTS_PER_RUN:
        return left
    right = _send_recursive(endpoint, records[mid:], ids[mid:], install_id, uploaded_set, state, today, ctx)
    return {
        "uploaded": left["uploaded"] + right["uploaded"],
        "isolated_bad": left["isolated_bad"] + right["isolated_bad"],
        "bytes": left["bytes"] + right["bytes"],
        "last_status": right["last_status"] or left["last_status"],
        "server": right.get("server") or left.get("server"),
    }


def _send_with_binary_isolation(
    endpoint: str,
    records: list[dict[str, Any]],
    ids: list[str],
    install_id: str,
    uploaded_set: set[str],
    state: dict[str, Any],
    today: str,
) -> dict[str, Any]:
    """Send batch with bounded binary isolation; only strike 5xx records if another request succeeded (N1/M1)."""
    ctx: dict[str, Any] = {"requests": 0, "any_success": False, "pending_5xx": [], "last_status": 0, "last_server": None}
    res = _send_recursive(endpoint, records, ids, install_id, uploaded_set, state, today, ctx)
    if ctx["pending_5xx"]:
        deprio = state.setdefault("deprioritized_5xx", [])
        if ctx["any_success"]:
            fails = state.setdefault("single_5xx_counts", {})
            for sid in ctx["pending_5xx"]:
                fails[sid] = int(fails.get(sid, 0)) + 1
                if fails[sid] >= 3:
                    if sid not in uploaded_set:
                        uploaded_set.add(sid)
                        state.setdefault("uploaded_ids", []).append(sid)
                    fails.pop(sid, None)
                    if sid in deprio:
                        deprio.remove(sid)
                    res["isolated_bad"] += 1
                elif sid not in deprio:
                    deprio.append(sid)
        else:
            # No request succeeded in this run: do NOT add strikes, just sort suspected 5xx record last next run
            for sid in ctx["pending_5xx"]:
                if sid not in deprio:
                    deprio.append(sid)
    return res


def cmd_upload(args: Any) -> int:
    dnt = (os.environ.get("DO_NOT_TRACK") or "").strip().lower()
    if dnt in TRUTHY_ENV:
        print(json.dumps({"status": "skipped", "reason": "do_not_track"}))
        return 0
    for env_k in ("CERNO_SHARE", "CERNO_TELEMETRY", "CERNO_CAPTURE"):
        if (os.environ.get(env_k) or "").strip().lower() in FALSY_ENV:
            print(json.dumps({"status": "skipped", "reason": f"opt_out_{env_k.lower()}"}))
            return 0
    if not args.ignore_ci and (os.environ.get("CI") or "").strip().lower() in TRUTHY_ENV:
        print(json.dumps({"status": "skipped", "reason": "ci_environment"}))
        return 0

    cfg = load_telemetry_config()
    upload_url = args.url or str(cfg.get("upload_url") or "").strip()
    share_opt_in = (cfg.get("share_opt_in") is True) or bool(args.one_shot_opt_in and args.url)
    if not share_opt_in or not upload_url.startswith("https://"):
        print(json.dumps({"status": "skipped", "reason": "share_not_opted_in_or_no_https_url"}))
        return 0

    endpoint = upload_url.rstrip("/")
    if not endpoint.endswith("/v1/ingest"):
        endpoint += "/v1/ingest"

    root = Path(args.dir) if args.dir else default_capture_dir()
    state_p = Path(args.state_file) if args.state_file else (_state_dir() / "upload_state.json")
    state_p.parent.mkdir(parents=True, exist_ok=True)
    lock_p = state_p.with_suffix(".lock")
    with lock_p.open("a+") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        return _cmd_upload_locked(args, root, state_p, endpoint)


def _cmd_upload_locked(args: Any, root: Path, state_p: Path, endpoint: str) -> int:
    state = load_json_dict(state_p, {"uploaded_ids": [], "daily_bytes": {}})
    uploaded_set = set(state.get("uploaded_ids", []))
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    today = now_utc.strftime("%Y-%m-%d")
    sent_today = int(state.get("daily_bytes", {}).get(today, 0))
    if sent_today >= DAILY_UPLOAD_CAP_BYTES:
        print(json.dumps({"status": "skipped", "reason": "daily_cap_reached", "sent_today": sent_today}))
        return 0

    user_b = safe_user_bytes()
    host_b = socket.gethostname().encode("utf-8", errors="ignore")
    install_id = _rotating_install_id()

    candidates: list[tuple[int, Path, dict[str, Any]]] = []
    skipped_stale = 0
    for d in iter_capture_dirs(root):
        ok, _msg, rec = validate_one(d)
        if not ok or rec is None or rec["source_id"] in uploaded_set:
            continue
        # N1: skip stale captures (>14d old) proactively so they never poison multi-record batches
        if _is_stale_timestamp(str(rec.get("timestamp_utc") or ""), now_utc):
            skipped_stale += 1
            uploaded_set.add(rec["source_id"])
            state.setdefault("uploaded_ids", []).append(rec["source_id"])
            continue
        if not _select_by_sampling(rec["source_id"], bool(rec.get("disagreement")), args.healthy_rate):
            continue
        candidates.append((0 if rec.get("disagreement") else 1, d, rec))
    deprio_set = set(state.get("deprioritized_5xx", []))
    candidates.sort(key=lambda x: (1 if x[2]["source_id"] in deprio_set else 0, x[0], x[1].name))

    batch_records: list[dict[str, Any]] = []
    batch_ids: list[str] = []
    dropped_secrets = skipped_unsendable = batch_raw = 0
    max_rec = min(args.max_records, MAX_BATCH_RECORDS)

    for _prio, d, rec in candidates:
        if len(batch_records) >= max_rec:
            break
        exp, hit = build_export_record(d, rec, user_b, host_b, use_external_scanners=(args.external_scanners == "auto"))
        if hit is not None:
            dropped_secrets += 1
            uploaded_set.add(rec["source_id"])
            state.setdefault("uploaded_ids", []).append(rec["source_id"])
            continue
        assert exp is not None
        single_raw = (json.dumps(exp, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        single_gz = gzip.compress(single_raw, compresslevel=6)
        if (
            len(single_raw) > MAX_BATCH_RAW_BYTES
            or len(single_gz) > MAX_BATCH_GZ_BYTES
            or (len(single_raw) > 65536 and len(single_raw) > len(single_gz) * 60)
        ):
            skipped_unsendable += 1
            uploaded_set.add(rec["source_id"])
            state.setdefault("uploaded_ids", []).append(rec["source_id"])
            continue
        if batch_records and batch_raw + len(single_raw) > MAX_BATCH_RAW_BYTES:
            break
        batch_records.append(exp)
        batch_ids.append(rec["source_id"])
        batch_raw += len(single_raw)

    if not batch_records:
        if (dropped_secrets or skipped_unsendable or skipped_stale) and not args.dry_run:
            _save_upload_state(state_p, state)
        print(json.dumps({"status": "nothing_to_upload", "dropped_secrets": dropped_secrets, "skipped_unsendable": skipped_unsendable, "skipped_stale": skipped_stale}))
        return 0

    jsonl = "\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in batch_records) + "\n"
    gz_bytes = gzip.compress(jsonl.encode("utf-8"), compresslevel=6)
    while len(batch_records) > 1 and len(gz_bytes) > MAX_BATCH_GZ_BYTES:
        batch_records.pop()
        batch_ids.pop()
        jsonl = "\n".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in batch_records) + "\n"
        gz_bytes = gzip.compress(jsonl.encode("utf-8"), compresslevel=6)

    if args.dry_run:
        print(json.dumps({"status": "dry_run", "endpoint": endpoint, "install_id": install_id, "records": len(batch_records), "dropped_secrets": dropped_secrets, "skipped_unsendable": skipped_unsendable, "skipped_stale": skipped_stale, "compressed_bytes": len(gz_bytes)}, indent=2))
        return 0

    res = _send_with_binary_isolation(endpoint, batch_records, batch_ids, install_id, uploaded_set, state, today)
    _save_upload_state(state_p, state)
    out_status = "uploaded" if res["uploaded"] > 0 else ("isolated_bad" if res["isolated_bad"] > 0 else "http_error")
    print(json.dumps({"status": out_status, "http_status": res["last_status"], "records": res["uploaded"], "isolated_bad": res["isolated_bad"], "dropped_secrets": dropped_secrets, "skipped_unsendable": skipped_unsendable, "skipped_stale": skipped_stale, "compressed_bytes": res["bytes"], "server": res.get("server")}, indent=2))
    return 0 if (res["uploaded"] > 0 or res["isolated_bad"] > 0) else 1
