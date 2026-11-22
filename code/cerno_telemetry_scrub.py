"""Validation, full-stream format-preserving anonymization, and export building."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

from cerno_telemetry_patterns import (
    EMAIL_RE,
    GENERIC_HOSTNAMES,
    GLOBAL_IPV6_RE,
    LINUX_HOME_RE,
    MAC_HOME_RE,
    MEDIA_USER_RE,
    NET_IPV4_RE,
    PYTEST_TMP_RE,
    TILDE_USER_RE,
    UID_PAREN_RE,
    URLENC_HOME_RE,
    WIN_HOME_RE,
    detect_secret,
    external_secret_scan,
)

MAX_STREAM_BYTES = 8 * 1024 * 1024
MAX_COMMAND_BYTES = 65536
CHUNK_STRUCT = struct.Struct("<IIIB3x")
REQUIRED_EXPORT_KEYS = (
    "source_id",
    "method",
    "provenance",
    "cerno_version",
    "timestamp_utc",
    "complete",
    "os_exit",
    "exit_signal",
    "is_tail_mode",
    "os_family",
    "arch",
    "harness",
    "session_hash",
    "project_hash",
    "model_sha256",
    "mode",
    "flags",
    "elapsed_ms",
    "child_wall_ms",
    "interrupted_early",
    "interrupt_reason",
    "left_process_alive",
    "policy_overrides_applied",
    "disagreement",
    "alerts",
    "raw_predictions",
    "final_predictions",
    "final_logits",
    "channel",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_keys(data: bytes) -> tuple[str, set[str]]:
    """Exact normalized SHA-256 + 96-byte adjacent-line hashes (matches feedback_cases.py)."""
    normalized = data.replace(b"\r\n", b"\n").strip()
    lines = [line.strip() for line in normalized.split(b"\n") if line.strip()]
    pairs = {sha256_bytes(a + b"\n" + b) for a, b in zip(lines, lines[1:]) if len(a) + len(b) >= 96}
    return sha256_bytes(normalized), pairs


def config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "cerno" / "telemetry.json"
    return Path.home() / ".config" / "cerno" / "telemetry.json"


def load_telemetry_config() -> dict[str, Any]:
    cfg = config_path()
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def default_capture_dir() -> Path:
    env_dir = os.environ.get("CERNO_CAPTURE_DIR")
    if env_dir:
        return Path(env_dir)
    data = load_telemetry_config()
    if data.get("capture_dir"):
        return Path(data["capture_dir"])
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "cerno" / "captures"
    return Path.home() / ".local" / "share" / "cerno" / "captures"


def iter_capture_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    found: list[Path] = []
    for day_dir in sorted(root.iterdir()):
        if not day_dir.is_dir() or day_dir.name.startswith("."):
            continue
        for run_dir in sorted(day_dir.iterdir()):
            if run_dir.is_dir() and (run_dir / "receipt.json").is_file():
                found.append(run_dir)
    return found


def validate_one(run_dir: Path) -> tuple[bool, str, dict[str, Any] | None]:
    receipt_p = run_dir / "receipt.json"
    stream_p = run_dir / "stream.bin"
    cmd_p = run_dir / "command.txt"
    chunks_p = run_dir / "chunks.idx"

    for p in (receipt_p, stream_p, cmd_p, chunks_p):
        if not p.is_file():
            return False, f"missing {p.name}", None

    try:
        receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"invalid receipt.json: {exc}", None
    if not isinstance(receipt, dict):
        return False, "receipt.json must be an object", None

    stream = stream_p.read_bytes()
    cmd = cmd_p.read_bytes()
    chunks_raw = chunks_p.read_bytes()

    if len(stream) > MAX_STREAM_BYTES:
        return False, f"stream exceeds {MAX_STREAM_BYTES} bytes", receipt
    if len(cmd) == 0 or len(cmd) > MAX_COMMAND_BYTES or b"\0" in cmd:
        return False, "invalid command.txt", receipt
    if receipt.get("method") != "direct_capture":
        return False, f"unexpected method {receipt.get('method')!r}", receipt
    if not str(receipt.get("provenance") or "").strip():
        return False, "missing provenance", receipt
    if receipt.get("stream_sha256") != sha256_bytes(stream):
        return False, "stream_sha256 mismatch", receipt
    if receipt.get("command_sha256") != sha256_bytes(cmd):
        return False, "command_sha256 mismatch", receipt
    if receipt.get("chunks_sha256") != sha256_bytes(chunks_raw):
        return False, "chunks_sha256 mismatch", receipt
    if receipt.get("stream_bytes") != len(stream):
        return False, "stream_bytes mismatch", receipt
    if receipt.get("command_bytes") != len(cmd):
        return False, "command_bytes mismatch", receipt
    if receipt.get("channel") not in {"stdout", "stderr", "unknown"}:
        return False, f"bad channel {receipt.get('channel')!r}", receipt
    if receipt.get("is_tail_mode") and receipt.get("complete") is True:
        return False, "tail mode must never claim complete=true", receipt
    if receipt.get("complete") is True and type(receipt.get("os_exit")) is not int:
        return False, "complete=true requires integer os_exit", receipt

    if len(chunks_raw) % CHUNK_STRUCT.size != 0:
        return False, "chunks.idx size not multiple of 16", receipt
    n_chunks = len(chunks_raw) // CHUNK_STRUCT.size
    if receipt.get("chunks_count") != n_chunks:
        return False, "chunks_count mismatch", receipt

    cursor = 0
    for idx in range(n_chunks):
        off, clen, _dt_us, ch = CHUNK_STRUCT.unpack_from(chunks_raw, idx * CHUNK_STRUCT.size)
        if ch not in (0, 1) or off != cursor or off + clen > len(stream):
            return False, f"bad chunk record at index {idx}", receipt
        cursor += clen
    if n_chunks < 65536 and cursor != len(stream):
        return False, f"chunks cursor {cursor} != stream len {len(stream)}", receipt

    logits = receipt.get("final_logits")
    if not isinstance(logits, list) or len(logits) != 22:
        return False, "final_logits must have 22 floats", receipt

    return True, "ok", receipt


def _is_non_public_ipv4(a: int, b: int, c: int, d: int) -> bool:
    if any(x > 255 for x in (a, b, c, d)):
        return True
    if a in (0, 10, 127) or a >= 224:
        return True
    if a == 169 and b == 254:
        return True
    if a == 172 and 16 <= b <= 31:
        return True
    if a == 192 and b == 168:
        return True
    if a == 100 and 64 <= b <= 127:
        return True
    if a == 203 and b == 0 and c == 113:
        return True
    return False


def _apply_sub_with_map(data: bytes, rx: re.Pattern[bytes], repl_fn: Any, boundaries: list[int]) -> tuple[bytes, list[int]]:
    """Apply regex substitution over full byte buffer while accurately remapping chunk boundaries (H7)."""
    edits: list[tuple[int, int, bytes]] = []
    for m in rx.finditer(data):
        rep = repl_fn(m) if callable(repl_fn) else repl_fn
        if rep != m.group(0):
            edits.append((m.start(), m.end(), rep))
    if not edits:
        return data, boundaries

    out = bytearray()
    prev = 0
    for s, e, rep in edits:
        out.extend(data[prev:s])
        out.extend(rep)
        prev = e
    out.extend(data[prev:])

    new_bounds: list[int] = []
    ei = 0
    delta = 0
    n_edits = len(edits)
    for b in boundaries:
        while ei < n_edits and edits[ei][1] <= b:
            delta += len(edits[ei][2]) - (edits[ei][1] - edits[ei][0])
            ei += 1
        if ei < n_edits and edits[ei][0] < b < edits[ei][1]:
            new_b = edits[ei][0] + delta
        else:
            new_b = b + delta
        new_bounds.append(max(0, min(len(out), new_b)))
    return bytes(out), new_bounds


def _is_standalone_line_span(buf: bytes, start: int, end: int) -> bool:
    ls = buf.rfind(b"\n", 0, start) + 1
    le = buf.find(b"\n", end)
    if le < 0:
        le = len(buf)
    return buf[ls:start].strip(b" \t\r") == b"" and buf[end:le].strip(b" \t\r") == b""


def anonymize_with_boundaries(
    data: bytes,
    boundaries: list[int],
    user_b: bytes,
    host_b: bytes,
) -> tuple[bytes, list[int]]:
    """Full-stream format-preserving anonymization with exact chunk-boundary remapping (H7/M4/N7/L1)."""
    out, bnds = _apply_sub_with_map(data, LINUX_HOME_RE, b"/home/user", boundaries)
    out, bnds = _apply_sub_with_map(out, URLENC_HOME_RE, b"%2Fhome%2Fuser", bnds)
    out, bnds = _apply_sub_with_map(out, MAC_HOME_RE, b"/Users/user", bnds)
    out, bnds = _apply_sub_with_map(out, MEDIA_USER_RE, lambda m: m.group(1) + b"user", bnds)
    out, bnds = _apply_sub_with_map(
        out, WIN_HOME_RE, lambda m: m.group(1) + b":" + m.group(2) + b"Users" + m.group(3) + b"user", bnds
    )
    out, bnds = _apply_sub_with_map(out, PYTEST_TMP_RE, b"/tmp/pytest-of-user", bnds)
    out, bnds = _apply_sub_with_map(out, UID_PAREN_RE, lambda m: m.group(1) + b"user" + m.group(2), bnds)
    out, bnds = _apply_sub_with_map(out, TILDE_USER_RE, b"~user", bnds)

    if len(user_b) >= 3:
        esc_u = re.escape(user_b)
        out, bnds = _apply_sub_with_map(
            out,
            re.compile(rb"(?i)(password for |logged in as |owner:[ \t]+|user:[ \t]+|id:[ \t]+)" + esc_u + rb"\b"),
            lambda m: m.group(1) + b"user",
            bnds,
        )
        out, bnds = _apply_sub_with_map(
            out,
            re.compile(rb"(?i)\b((?:USER|LOGNAME|USERNAME|SUDO_USER)=)" + esc_u + rb"(?=\s|$)"),
            lambda m: m.group(1) + b"user",
            bnds,
        )
        out, bnds = _apply_sub_with_map(
            out,
            re.compile(rb"\b(chown[ \t]+(?:-[A-Za-z]+[ \t]+)*)" + esc_u + rb":" + esc_u + rb"\b"),
            lambda m: m.group(1) + b"user:user",
            bnds,
        )
        out, bnds = _apply_sub_with_map(
            out,
            re.compile(rb"\b(chown[ \t]+(?:-[A-Za-z]+[ \t]+)*)" + esc_u + rb"\b"),
            lambda m: m.group(1) + b"user",
            bnds,
        )
        out, bnds = _apply_sub_with_map(
            out, re.compile(rb"\b(\d+\()" + esc_u + rb"(\))"), lambda m: m.group(1) + b"user" + m.group(2), bnds
        )
        out, bnds = _apply_sub_with_map(
            out, re.compile(rb"\b" + esc_u + rb"@([A-Za-z0-9._\-]+)"), b"user@workstation", bnds
        )
        ls_both = re.compile(rb"(?m)^([-dlcbps][rwxstST\-]{9}[+@.]?[ \t]+\d+[ \t]+)" + esc_u + rb"([ \t]+)" + esc_u + rb"\b")
        out, bnds = _apply_sub_with_map(out, ls_both, lambda m: m.group(1) + b"user" + m.group(2) + b"user", bnds)
        ls_own = re.compile(rb"(?m)^([-dlcbps][rwxstST\-]{9}[+@.]?[ \t]+\d+[ \t]+)" + esc_u + rb"\b")
        out, bnds = _apply_sub_with_map(out, ls_own, lambda m: m.group(1) + b"user", bnds)
        ls_grp = re.compile(rb"(?m)^([-dlcbps][rwxstST\-]{9}[+@.]?[ \t]+\d+[ \t]+[A-Za-z0-9._\-]+[ \t]+)" + esc_u + rb"\b")
        out, bnds = _apply_sub_with_map(out, ls_grp, lambda m: m.group(1) + b"user", bnds)
        ps_rx = re.compile(rb"(?m)^([ \t]*)" + esc_u + rb"(?=[ \t]+\d+[ \t])")
        out, bnds = _apply_sub_with_map(out, ps_rx, lambda m: m.group(1) + b"user", bnds)
        whoami_rx = re.compile(rb"(?m)^([ \t]*)" + esc_u + rb"([ \t]*)$")
        out, bnds = _apply_sub_with_map(out, whoami_rx, lambda m: m.group(1) + b"user" + m.group(2), bnds)

    if len(host_b) >= 4 and host_b.lower() not in GENERIC_HOSTNAMES:
        esc_h = re.escape(host_b)
        fqdn_rx = re.compile(rb"(?<![A-Za-z0-9._/\-])" + esc_h + rb"(\.(?:local|lan|internal|home|corp|ts\.net))\b", re.I)
        out, bnds = _apply_sub_with_map(out, fqdn_rx, lambda m: b"workstation" + m.group(1), bnds)
        host_rx = re.compile(rb"(?<![A-Za-z0-9._/\-])" + esc_h + rb"(?![A-Za-z0-9._/\-])")
        out, bnds = _apply_sub_with_map(out, host_rx, b"workstation", bnds)

    out, bnds = _apply_sub_with_map(out, EMAIL_RE, b"user@example.com", bnds)

    ip_buf = out

    def _mask_ip(m: re.Match[bytes]) -> bytes:
        g = m.groups()
        if g[0] is not None:
            a, b, c, d = (int(x) for x in g[0:4])
        elif g[4] is not None:
            a, b, c, d = (int(x) for x in g[4:8])
        else:
            a, b, c, d = (int(x) for x in g[8:12])
            if (a < 11 or (b == 0 and c == 0)) and not _is_standalone_line_span(ip_buf, m.start(), m.end()):
                return m.group(0)
        if _is_non_public_ipv4(a, b, c, d):
            return m.group(0)
        return b"203.0.113.1"

    out, bnds = _apply_sub_with_map(out, NET_IPV4_RE, _mask_ip, bnds)
    out, bnds = _apply_sub_with_map(out, GLOBAL_IPV6_RE, b"2001:db8::1", bnds)
    return out, bnds


def anonymize_bytes(data: bytes, user_b: bytes, host_b: bytes) -> bytes:
    out, _ = anonymize_with_boundaries(data, [], user_b, host_b)
    return out


def build_export_record(
    run_dir: Path,
    rec: dict[str, Any],
    user_b: bytes,
    host_b: bytes,
    use_external_scanners: bool,
    require_scanners: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    if any(k not in rec for k in REQUIRED_EXPORT_KEYS):
        return None, "missing_receipt_key"

    cmd_raw = (run_dir / "command.txt").read_bytes()
    stream_raw = (run_dir / "stream.bin").read_bytes()
    chunks_raw = (run_dir / "chunks.idx").read_bytes()

    hit = detect_secret(cmd_raw) or detect_secret(stream_raw)
    if hit is None and use_external_scanners:
        hit = external_secret_scan(cmd_raw, stream_raw, include_trufflehog=False, require_scanners=require_scanners)
    if hit is not None:
        return None, hit

    scrubbed_cmd = anonymize_bytes(cmd_raw, user_b, host_b)

    n_chunks = len(chunks_raw) // CHUNK_STRUCT.size
    raw_chunks: list[tuple[int, int, int, str]] = []
    cursor = 0
    for idx in range(n_chunks):
        off, clen, dt_us, ch = CHUNK_STRUCT.unpack_from(chunks_raw, idx * CHUNK_STRUCT.size)
        raw_chunks.append((off, clen, dt_us, "stderr" if ch == 1 else "stdout"))
        cursor = off + clen
    if cursor < len(stream_raw):
        if len(raw_chunks) >= 65536:
            off0, clen0, dt0, ch0 = raw_chunks[-1]
            raw_chunks[-1] = (off0, clen0 + (len(stream_raw) - cursor), dt0, ch0)
        else:
            tail_ch = "stderr" if rec.get("channel") == "stderr" else "stdout"
            raw_chunks.append((cursor, len(stream_raw) - cursor, 0, tail_ch))

    boundaries = [0] + [off + clen for off, clen, _, _ in raw_chunks]
    stream_out, mapped = anonymize_with_boundaries(stream_raw, boundaries, user_b, host_b)
    if mapped:
        mapped[-1] = len(stream_out)

    scrubbed_chunks: list[dict[str, Any]] = []
    for i, (_off, _clen, dt_us, ch_name) in enumerate(raw_chunks):
        s_off = mapped[i]
        e_off = mapped[i + 1]
        if e_off < s_off:
            e_off = s_off
        scrubbed_chunks.append({"offset": s_off, "len": e_off - s_off, "dt_us": dt_us, "channel": ch_name})

    post_hit = detect_secret(scrubbed_cmd) or detect_secret(stream_out)
    if post_hit is not None:
        return None, f"post:{post_hit}"

    out = {k: rec[k] for k in REQUIRED_EXPORT_KEYS}
    out.update(
        {
            "export_schema_version": 1,
            "timing_available": True,
            "scrubbed": True,
            "command_b64": base64.b64encode(scrubbed_cmd).decode("ascii"),
            "command_sha256": sha256_bytes(scrubbed_cmd),
            "stream_b64": base64.b64encode(stream_out).decode("ascii"),
            "stream_sha256": sha256_bytes(stream_out),
            "stream_bytes": len(stream_out),
            "chunks": scrubbed_chunks,
        }
    )
    return out, None
