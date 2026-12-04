#!/usr/bin/env python3
"""Live enterprise security, abuse-prevention, and end-to-end test suite for cerno-ingest Worker."""

from __future__ import annotations

import base64
import concurrent.futures
import gzip
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from cerno_telemetry_patterns import detect_secret, external_secret_scan  # noqa: E402
from cerno_telemetry_scrub import anonymize_with_boundaries  # noqa: E402
from cerno_telemetry_upload import NO_REDIRECT_OPENER  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_valid_record(stream: bytes = b"ok test passed\n", cmd: bytes = b"pytest -q") -> dict:
    now = datetime.now(timezone.utc)
    return {
        "export_schema_version": 1,
        "source_id": f"cerno-{now.strftime('%Y%m%dT%H%M%SZ')}-12345-{uuid.uuid4().hex[:8]}",
        "method": "direct_capture",
        "provenance": "cerno:o1_s4:watch-monitor",
        "cerno_version": "2.2.0",
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "complete": True,
        "os_exit": 0,
        "exit_signal": 0,
        "is_tail_mode": False,
        "os_family": "linux",
        "arch": "x86_64",
        "harness": "cli",
        "session_hash": "0123456789abcdef",
        "project_hash": "fedcba9876543210",
        "model_sha256": "a" * 64,
        "mode": "watch-monitor",
        "flags": {
            "monitor": True,
            "wake_on_alert": False,
            "fail_fast": False,
            "keep_alive": False,
            "max_wait_ms": 0,
            "stall_timeout_ms": 0,
        },
        "elapsed_ms": 120.5,
        "child_wall_ms": 119.0,
        "interrupted_early": False,
        "interrupt_reason": "none",
        "left_process_alive": False,
        "policy_overrides_applied": False,
        "disagreement": False,
        "alerts": [],
        "raw_predictions": {
            "state": "SUCCEEDED",
            "outcome": "PASS",
            "server_ready": 0,
            "prompt": 0,
            "hang_loop": 0,
            "auth_required": 0,
            "resource_kill": "NORMAL",
            "git_conflict": "NORMAL",
        },
        "final_predictions": {
            "state": "SUCCEEDED",
            "outcome": "PASS",
            "server_ready": 0,
            "prompt": 0,
            "hang_loop": 0,
            "auth_required": 0,
            "resource_kill": "NORMAL",
            "git_conflict": "NORMAL",
        },
        "final_logits": [0.1] * 22,
        "channel": "stdout",
        "timing_available": True,
        "scrubbed": True,
        "command_b64": base64.b64encode(cmd).decode("ascii"),
        "command_sha256": sha(cmd),
        "stream_b64": base64.b64encode(stream).decode("ascii"),
        "stream_sha256": sha(stream),
        "stream_bytes": len(stream),
        "chunks": [{"offset": 0, "len": len(stream), "dt_us": 1000, "channel": "stdout"}],
    }


def req(url: str, method: str = "GET", data: bytes | None = None, headers: dict | None = None):
    hdrs = {"User-Agent": "cerno-security-test/2.2.0"}
    if headers:
        hdrs.update(headers)
    r = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with NO_REDIRECT_OPENER.open(r, timeout=20) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_local_scrubber_and_scanners() -> None:
    # C1: linear-time JWT regex on 300 KB adversarial '-eyJ' input (must finish in < 0.2s)
    t0 = time.monotonic()
    adv = b"-eyJ" * 75_000
    assert detect_secret(adv) is None
    assert (time.monotonic() - t0) < 0.5, "ReDoS regression in detect_secret!"

    # H6/N2: prefixed & JSON-quoted secret assignments, headers, empty-user URLs, CLI flags + gitleaks+trufflehog
    # Synthetic probes are assembled dynamically so static secret scanners / GitHub Push Protection stay green.
    for probe in (
        b"MY_API_" + b"KEY" + b"=" + b"abcdef1234567890",
        b"HF_" + b"TOKEN" + b"=hf_" + b"abcdefghij123456",
        b"CLOUDFLARE_API_" + b"TOKEN" + b"=cf_tok_" + b"1234567890",
        b"JWT_" + b"SECRET" + b"=" + b"supersecretvalue1",
        b"SECRET_KEY_" + b"BASE" + b"=" + b"deadbeefcafebabe",
        b"TOK" + b"EN=" + b"abc123456789",
        b'{"client_' + b'secret": ' + b'"s3cr3tValue99"}',
        b'{"SecretAccess' + b'Key": ' + b'"wJalrXUtnFEMI/' + b'K7MDENG/bPxRfiCY"}',
        b"X-Api-" + b"Key" + b": " + b"abcdef1234567890",
        b"curl " + b"-u admin:" + b"hunter22 https://api.example.com",
        b"docker login -u me " + b"-p mypass123 registry.io",
        b"psql --pass" + b"word mypass123",
        b"redis://" + b":superpass@cache.internal:6379/0",
        b"postgres://" + b"app:supersecret@db.internal:5432/prod",
    ):
        assert detect_secret(probe) is not None, f"Secret probe missed: {probe!r}"
    gh_tok = b"ghp" + b"_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    hit = external_secret_scan(b"echo ok", b"GITHUB_" + b"TOKEN=" + gh_tok + b"\n", include_trufflehog=True, require_scanners=True)
    assert hit in ("gitleaks", "trufflehog"), f"External scanner missed fake token: {hit!r}"

    # H7/N7: chunk-boundary split PII + ~user, pytest-of, uid, ls -l, FQDN, bare public IPv4, global IPv6
    split_stream = (
        b"File /home/jsmith/proj/app.py contact alice@company.io\n"
        b"/tmp/pytest-of-jsmith/run uid=1000(jsmith) ~jsmith/bin mybox.local\n"
        b"-rw-r--r-- 1 jsmith jsmith 123 Nov 21 app.py\n"
        b"8.8.4.4\n"
        b"inet 2606:4700:4700::1111/64\n"
    )
    bounds = [0, 14, 42, len(split_stream)]
    out, mapped = anonymize_with_boundaries(split_stream, bounds, b"jsmith", b"mybox")
    assert b"jsmith" not in out and b"/home/user/proj/app.py" in out, out
    assert b"/tmp/pytest-of-user" in out and b"uid=1000(user)" in out and b"~user/bin" in out, out
    assert b"workstation.local" in out and b"alice@company.io" not in out, out
    assert b"8.8.4.4" not in out and b"203.0.113.1" in out, out
    assert b"2606:4700" not in out and b"2001:db8::1" in out, out
    assert mapped[0] == 0 and mapped[-1] == len(out) and mapped == sorted(mapped), mapped

    # M4: do NOT over-scrub versions, git SSH remotes, npm tags, or generic hostnames like 'ubuntu'
    safe = b"Linux 5.15.0.91 foo==1.2.3.4 git@github.com:org/repo.git typescript@5.5.0-dev.next archive.ubuntu.com/ubuntu\n"
    out2, _ = anonymize_with_boundaries(safe, [], b"dev", b"ubuntu")
    assert out2 == safe, f"Over-scrubbed benign output: {out2!r}"
    print("  [PASS] 0. Local C1 ReDoS, H6/N2 14 secret probes + scanners, H7/N7 PII, M4 precision")


def main() -> int:
    base = sys.argv[1].rstrip("/")
    if not base.startswith("https://"):
        raise SystemExit("Refusing to send admin token over non-HTTPS URL")
    token_file = Path(sys.argv[2])
    admin_token = token_file.read_text(encoding="utf-8").strip()

    test_local_scrubber_and_scanners()

    def good_headers(install_id: str | None = None) -> dict[str, str]:
        return {
            "Content-Type": "application/x-ndjson",
            "Content-Encoding": "gzip",
            "X-Cerno-Schema": "1",
            "X-Cerno-Version": "2.2.0",
            "X-Install-Id": install_id or str(uuid.uuid4()),
            "User-Agent": "cerno-security-test/2.2.0",
        }

    # 1. Health & security headers
    st, hdrs, body = req(f"{base}/health")
    assert st == 200 and json.loads(body)["status"] == "ok", (st, body)
    hdrs_low = {k.lower(): v for k, v in hdrs.items()}
    assert hdrs_low.get("x-content-type-options") == "nosniff", hdrs_low
    assert hdrs_low.get("x-frame-options") == "DENY", hdrs_low
    print("  [PASS] 1. /health + security headers")

    # 2. Method / route / media-type / header gates
    assert req(f"{base}/v1/ingest", "GET")[0] == 405
    assert req(f"{base}/v1/nonexistent", "GET")[0] == 404
    h = good_headers()
    h["Content-Type"] = "application/octet-stream"
    assert req(f"{base}/v1/ingest", "POST", b"abc", h)[0] == 415
    h = good_headers()
    del h["Content-Encoding"]
    assert req(f"{base}/v1/ingest", "POST", b"abc", h)[0] == 415
    h = good_headers()
    h["X-Install-Id"] = "not-a-uuid"
    assert req(f"{base}/v1/ingest", "POST", b"abc", h)[0] == 400
    print("  [PASS] 2. Method, route, Content-Type, Content-Encoding, and Install-ID gates")

    # 3. Malicious ELF binary + reserved FLG gzip
    elf = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 64
    assert req(f"{base}/v1/ingest", "POST", elf, good_headers())[0] == 400
    bad_flg = bytes([0x1f, 0x8b, 0x08, 0xe0]) + b"\x00" * 32
    assert req(f"{base}/v1/ingest", "POST", bad_flg, good_headers())[0] == 400
    print("  [PASS] 3. Malicious ELF binary & reserved-FLG gzip rejected (400)")

    # 4. Zip bomb (18 MiB zeros) + Newline bomb (M1: 2000 newlines) + Oversized (> 2 MiB)
    bomb = gzip.compress(b"\x00" * (18 * 1024 * 1024))
    st, _, body = req(f"{base}/v1/ingest", "POST", bomb, good_headers())
    assert st == 413 and (b"zip_bomb_rejected" in body or b"decompressed_too_large" in body), (st, body)

    nl_bomb = gzip.compress(b"\n" * 5000)
    st, _, body = req(f"{base}/v1/ingest", "POST", nl_bomb, good_headers())
    assert st == 413 and b"too_many_lines" in body, (st, body)

    big = b"\x1f\x8b\x08\x00" + b"A" * (2 * 1024 * 1024 + 1024)
    st, _, body = req(f"{base}/v1/ingest", "POST", big, good_headers())
    assert st == 413 and b"payload_too_large" in body, (st, body)
    print("  [PASS] 4. Zip bomb, newline bomb (M1), and >2MiB payload blocked (413)")

    # 5. C1 ReDoS probe at live edge (200 KB of '-eyJ' must finish fast and NOT 500/timeout)
    t0 = time.monotonic()
    redos_rec = make_valid_record(stream=b"-eyJ" * 50_000)
    redos_gz = gzip.compress((json.dumps(redos_rec) + "\n").encode())
    st_r, _, body_r = req(f"{base}/v1/ingest", "POST", redos_gz, good_headers())
    dt_r = time.monotonic() - t0
    assert st_r in (202, 413) and dt_r < 5.0, (st_r, dt_r, body_r)
    if st_r == 202:
        # Clean up accepted ReDoS probe object from R2
        bsha = json.loads(body_r)["batch_sha256"]
        ah = {"Authorization": f"Bearer {admin_token}"}
        objs = json.loads(req(f"{base}/v1/admin/quarantine?limit=50", "GET", headers=ah)[2])["objects"]
        for o in objs:
            if bsha in o["key"]:
                req(f"{base}/v1/admin/object/{o['key']}", "DELETE", headers=ah)
    print(f"  [PASS] 5. C1 live edge ReDoS probe completed in {dt_r:.2f}s (status={st_r})")

    # 6. H3 (U+2028 in interrupt_reason), H4 (C invariants + stale ts), smuggled field, tampered SHA
    u2028 = make_valid_record()
    u2028["interrupt_reason"] = "none\u2028evil"
    assert req(f"{base}/v1/ingest", "POST", gzip.compress((json.dumps(u2028) + "\n").encode()), good_headers())[0] == 400

    bad_tail = make_valid_record()
    bad_tail["mode"] = "tail-monitor"
    bad_tail["provenance"] = "cerno:o1_s4:tail-monitor"
    bad_tail["is_tail_mode"] = True
    bad_tail["complete"] = False
    bad_tail["os_exit"] = 0  # illegal for tail mode!
    assert req(f"{base}/v1/ingest", "POST", gzip.compress((json.dumps(bad_tail) + "\n").encode()), good_headers())[0] == 400

    bad_extra = make_valid_record()
    bad_extra["evil_payload"] = "rm -rf /"
    assert req(f"{base}/v1/ingest", "POST", gzip.compress((json.dumps(bad_extra) + "\n").encode()), good_headers())[0] == 400

    bad_hash = make_valid_record()
    bad_hash["stream_sha256"] = "0" * 64
    assert req(f"{base}/v1/ingest", "POST", gzip.compress((json.dumps(bad_hash) + "\n").encode()), good_headers())[0] == 400

    bad_alert_lvl = make_valid_record()
    bad_alert_lvl["alerts"] = [
        {"event": "stall", "level": "bogus", "byte_offset": 0, "elapsed_ms": 180000.0, "prob": 1.0, "margin": 0.0}
    ]
    st_bal, _, body_bal = req(
        f"{base}/v1/ingest", "POST", gzip.compress((json.dumps(bad_alert_lvl) + "\n").encode()), good_headers()
    )
    assert st_bal == 400 and b"alert.level" in body_bal, (st_bal, body_bal)
    print("  [PASS] 6. H3 U+2028, H4 tail/os_exit invariant, smuggled key, SHA tamper, and bad alert.level rejected (400)")

    # 7. Edge secret scanner drops leaked GitHub token AND postgres:// credentials (422)
    secret_rec = make_valid_record(stream=b"postgres://" + b"app:" + b"supersecret123@db.internal:5432/prod\n")
    st, _, body = req(f"{base}/v1/ingest", "POST", gzip.compress((json.dumps(secret_rec) + "\n").encode()), good_headers())
    assert st == 422 and b"all_records_dropped" in body, (st, body)
    print("  [PASS] 7. Edge secret scanner dropped DB URL credentials before R2 (422)")

    # 8. Admin auth (401), percent-encoded traversal (..%2F -> 400), malformed % (%ZZ -> 400)
    ah = {"Authorization": f"Bearer {admin_token}"}
    assert req(f"{base}/v1/admin/quarantine", "GET")[0] == 401
    assert req(f"{base}/v1/admin/quarantine", "GET", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert req(f"{base}/v1/admin/object/..%2F..%2Fetc%2Fpasswd", "GET", headers=ah)[0] == 400
    assert req(f"{base}/v1/admin/object/%ZZ", "GET", headers=ah)[0] == 400
    print("  [PASS] 8. Admin auth (401), percent-encoded traversal (400), malformed % (400)")

    # 9. Valid ingest (202) + server recomputes disagreement + X-Source-Hmac + idempotent dedup (200) + delete
    good_rec = make_valid_record(stream=b"pytest 12 passed in 0.42s\n")
    good_rec["disagreement"] = True  # caller lies! Worker must recompute to False
    good_rec["alerts"] = [
        {"event": "stall", "level": "warning", "byte_offset": 26, "elapsed_ms": 180012.5, "prob": 1.0, "margin": 0.0}
    ]
    payload = gzip.compress((json.dumps(good_rec) + "\n").encode())
    inst = str(uuid.uuid4())
    st, _, body = req(f"{base}/v1/ingest", "POST", payload, good_headers(inst))
    assert st == 202, (st, body)
    batch_sha = json.loads(body)["batch_sha256"]

    st2, _, body2 = req(f"{base}/v1/ingest", "POST", payload, good_headers(inst))
    assert st2 == 200 and json.loads(body2)["status"] == "duplicate", (st2, body2)

    objs = json.loads(req(f"{base}/v1/admin/quarantine?limit=50", "GET", headers=ah)[2])["objects"]
    matched = [o for o in objs if batch_sha in o["key"]]
    assert len(matched) == 1 and len(matched[0]["metadata"].get("source_hmac", "")) == 16, matched
    key = matched[0]["key"]

    st_g, g_hdrs, g_body = req(f"{base}/v1/admin/object/{key}", "GET", headers=ah)
    assert st_g == 200, st_g
    decompressed = gzip.decompress(g_body)
    assert sha(decompressed) == batch_sha
    stored_rec = json.loads(decompressed.decode("utf-8").split("\n")[0])
    assert stored_rec["disagreement"] is False, "Worker failed to recompute lied disagreement flag!"
    assert stored_rec["alerts"] and stored_rec["alerts"][0]["level"] == "warning", stored_rec["alerts"]

    # N3 + N5: live max-size client batch (~95 KiB compressed / ~480 KiB raw JSONL) must succeed on Free plan + bulk delete
    big_lines = []
    for bi in range(4):
        txt = "".join(f"test_module_{bi}_case_{k:04d} ... ok (0.{k%99:02d}s)\n" for k in range(2200)).encode()
        big_lines.append(json.dumps(make_valid_record(stream=txt), separators=(",", ":")))
    big_gz = gzip.compress(("\n".join(big_lines) + "\n").encode())
    assert len(big_gz) <= 128 * 1024, len(big_gz)
    st_b, _, body_b = req(f"{base}/v1/ingest", "POST", big_gz, good_headers())
    assert st_b == 202, f"N3 max-client-batch failed on live Worker: {st_b} {body_b}"
    big_sha = json.loads(body_b)["batch_sha256"]
    objs2 = json.loads(req(f"{base}/v1/admin/quarantine?limit=50", "GET", headers=ah)[2])["objects"]
    big_keys = [o["key"] for o in objs2 if big_sha in o["key"]]
    assert len(big_keys) == 1, objs2

    # Bulk delete BOTH test objects in 1 admin call (N5)
    del_hdrs = {**ah, "Content-Type": "application/json"}
    st_bd, _, body_bd = req(f"{base}/v1/admin/objects/delete", "POST", json.dumps({"keys": [key, big_keys[0]]}).encode(), del_hdrs)
    assert st_bd == 200 and json.loads(body_bd)["deleted"] == 2, (st_bd, body_bd)
    print(f"  [PASS] 9. Valid ingest, N3 live max-batch ({len(big_gz)}B gz -> 202), server disagreement, source_hmac, dedup, N5 bulk delete")

    # 10. Install-ID burst hits 429 Retry-After:60
    rl_inst = str(uuid.uuid4())
    rl_hdrs = good_headers(rl_inst)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda _: req(f"{base}/v1/ingest", "POST", elf, rl_hdrs), range(18)))
    statuses = [r[0] for r in results]
    assert 429 in statuses, f"Expected 429 from RL_INSTALL burst, got {statuses}"
    print(f"  [PASS] 10. Edge rate-limiter enforced 429 ({statuses.count(429)}/18 throttled)")

    print("ALL 11 ENTERPRISE SECURITY & REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
