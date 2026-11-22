#!/usr/bin/env python3
"""Secret detection regex catalog, PII anonymization regexes, and external scanners."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SOURCE_ID_RE = re.compile(r"\Acerno-\d{8}T\d{6}Z-\d{1,10}-[0-9a-f]{8}\Z", re.ASCII)
ISO_UTC_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z\Z", re.ASCII)

# Bounded, linear-time secret patterns (C1/H6/N2/M2 fixed; kept in strict parity with ingest-worker/src/schema.js).
SECRET_PATTERNS: list[tuple[str, re.Pattern[bytes]]] = [
    ("pem_private_key", re.compile(rb"-----BEGIN [A-Z0-9 ]{0,48}PRIVATE KEY-----")),
    ("aws_access_key", re.compile(rb"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(rb"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,255}\b")),
    ("github_pat", re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{30,255}\b")),
    ("gitlab_token", re.compile(rb"\bglpat-[A-Za-z0-9_\-]{20,128}\b")),
    ("slack_token", re.compile(rb"\bxox[baprs]-[A-Za-z0-9\-]{10,256}\b")),
    ("anthropic_key", re.compile(rb"\bsk-ant-[A-Za-z0-9_\-]{20,256}\b")),
    ("openai_key", re.compile(rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{32,256}\b")),
    ("google_api_key", re.compile(rb"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("stripe_live_key", re.compile(rb"\b(?:sk|rk)_live_[0-9A-Za-z]{20,256}\b")),
    ("npm_token", re.compile(rb"\bnpm_[A-Za-z0-9]{30,256}\b")),
    ("pypi_token", re.compile(rb"\bpypi-[A-Za-z0-9_\-]{30,256}\b")),
    ("huggingface_token", re.compile(rb"\bhf_[A-Za-z0-9]{20,256}\b")),
    ("sendgrid_key", re.compile(rb"\bSG\.[A-Za-z0-9_\-]{16,64}\.[A-Za-z0-9_\-]{32,128}\b")),
    (
        "jwt_token",
        re.compile(
            rb"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{10,4096}\.eyJ[A-Za-z0-9_\-]{10,4096}\.[A-Za-z0-9_\-]{10,4096}"
        ),
    ),
    (
        "bearer_auth",
        re.compile(rb"(?i)Authorization[ \t]{0,16}:[ \t]{0,16}(?:Bearer|Basic|Token)[ \t]{1,16}[A-Za-z0-9_\-.=:+/]{8,512}"),
    ),
    (
        "cookie_header",
        re.compile(rb"(?i)(?:^|[\r\n])[ \t]{0,16}(?:Set-)?Cookie[ \t]{0,16}:[ \t]{0,16}[^\r\n]{6,512}"),
    ),
    (
        "header_api_key",
        re.compile(
            rb"(?i)\b(?:X-Api-Key|X-Auth-Token|X-Secret-Key|X-Amz-Signature|Api-Key|Private-Token)"
            rb"[ \t]{0,16}[:=][ \t]{0,16}[A-Za-z0-9_\-.=:+/]{8,512}"
        ),
    ),
    (
        "url_credentials",
        re.compile(
            rb"(?i)\b(?:https?|postgres(?:ql)?|mysql|redis(?:s)?|mongodb(?:\+srv)?|amqps?|s?ftp)"
            rb"://[^/\s:@]{0,64}:[^/\s@]{4,128}@[^\s]{1,256}"
        ),
    ),
    (
        "cli_credentials",
        re.compile(
            rb"(?i)(?:--(?:http-)?(?:password|passwd|token|api-key|secret)[ \t=]{1,8}['\"]?[^\s'\"]{4,256}['\"]?"
            rb"|(?:^|[\r\n;|&$#>+'\"])[ \t]{0,16}(?:(?:sudo|env|time|exec|xargs)[ \t]{1,8})?"
            rb"(?:curl\b[^\r\n]{0,80}?[ \t](?:--user[ \t=]{1,8}|-u[ \t]{0,4})[^\s'\":]{1,64}:[^\s'\"]{1,256}"
            rb"|(?:mysql|mysqldump|mariadb|sshpass)\b[^\r\n]{0,80}?[ \t]-p[ \t=]{0,4}['\"]?[^\s'\"]{1,256}['\"]?"
            rb"|docker[ \t]{1,8}login\b[^\r\n]{0,80}?[ \t]-p[ \t=]{1,4}['\"]?[^\s'\"]{1,256}['\"]?))"
        ),
    ),
    (
        "secret_assignment",
        re.compile(
            rb"(?i)(?:^|[^A-Za-z0-9_$])['\"]?(?:[A-Za-z0-9_]{0,64}"
            rb"(?:secret|token|password|passwd|passphrase|apikey|api_key|access_?key|private_?key|signing_?key|"
            rb"master_?key|encryption_?key|secret_?key|account_?key|stripe_?key|openai_?key|"
            rb"client_?key|auth_?key|hmac_?key|database_?url|credential|signature)"
            rb"(?:_(?:[0-9]{1,4}|prod|dev|staging|stage|test|live|local|v[0-9]|base|primary|secondary)|[0-9]{1,2})?)['\"]?"
            rb"[ \t]{0,8}(?::|=(?!=))[ \t]{0,8}(?:\"[^\"\r\n]{6,512}\"|'[^'\r\n]{6,512}'|[A-Za-z0-9_\-./+:=!@#$%^&*()]{6,512})"
        ),
    ),
    (
        "env_secret_assignment",
        re.compile(
            rb"(?:(?:^|[^A-Za-z0-9_$])(?:(?:[A-Z0-9_]{1,48}_)?(?:KEY|PASS|PWD)(?:_[A-Z0-9]{1,16})?)"
            rb"[ \t]{0,4}=(?!=)[ \t]{0,4}(?:\"[^\"\r\n]{6,512}\"|'[^'\r\n]{6,512}'|[A-Za-z0-9_\-./+:=!@#$%^&*()]{6,512})"
            rb"|(?:^|[^A-Za-z0-9_$])(?:auth|AUTH)[ \t]{0,4}=(?!=)[ \t]{0,4}(?:\"[^\s\"\r\n]{12,512}\"|'[^\s'\r\n]{12,512}'|[A-Za-z0-9_\-./+:=!@#$%^&*()]{12,512}))"
        ),
    ),
]

# Format-preserving anonymization patterns (M4/N7/L1/L6 fixed).
LINUX_HOME_RE = re.compile(rb"/home/[A-Za-z0-9._\-]+")
URLENC_HOME_RE = re.compile(rb"(?i)%2Fhome%2F[A-Za-z0-9._\-]+")
MAC_HOME_RE = re.compile(rb"/Users/[A-Za-z0-9._\-]+")
MEDIA_USER_RE = re.compile(rb"(/(?:run/)?media/|/var/mail/)[A-Za-z0-9._\-]+")
WIN_HOME_RE = re.compile(rb"([A-Za-z]):(\\{1,2})Users(\\{1,2})[A-Za-z0-9._\-]+")
PYTEST_TMP_RE = re.compile(rb"/tmp/pytest-of-[A-Za-z0-9._\-]+")
UID_PAREN_RE = re.compile(rb"\b((?:(?:u|g)id|groups)=\d+\()[A-Za-z0-9._\-]+(\))")
TILDE_USER_RE = re.compile(rb"(?<![A-Za-z0-9._/\-])~[a-z_][a-z0-9._\-]{2,31}(?=/|\s|$)")
EMAIL_RE = re.compile(
    rb"(?<![A-Za-z0-9._%+\-])(?!git@(?:github|gitlab|bitbucket|ssh\.dev\.azure)\.)"
    rb"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z][A-Za-z0-9\-]{0,62}(?:\.[A-Za-z0-9\-]{1,63})*\.[A-Za-z]{2,12}\b"
)
# Public IPv4 in network context, CIDR/port, standalone line, or mid-line (first octet >= 11, non-version)
NET_IPV4_RE = re.compile(
    rb"(?:(?<=://)|(?<=@)|(?<=\bhost\s)|(?<=\bfrom\s)|(?<=\bto\s)|(?<=\blisten\s)|(?<=\bbind\s)|(?<=\binet\s)|(?<=\[))"
    rb"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?=[:/\s\]\"',)]|$)"
    rb"|(?<![=vV0-9.\-/])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?=(?::\d{1,5}|/\d{1,2})\b)"
    rb"|(?<![A-Za-z0-9_.\-/])(?<!version )(?<!ver )(?<!release )(?<!build )(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![0-9.\-])",
    re.MULTILINE,
)
# Global unicast IPv6 (2000::/3 -> 2001:db8::1); requires '::' or 8 hextets so dates like 2026:11:21 are untouched (L6)
GLOBAL_IPV6_RE = re.compile(
    rb"(?<![0-9A-Fa-f])(?<![0-9A-Fa-f]{2}:)(?<!::)"
    rb"([23][0-9A-Fa-f]{3}(?:(?::[0-9A-Fa-f]{1,4}){7}|(?::[0-9A-Fa-f]{1,4}){0,5}::(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,5})?))"
    rb"(?![0-9A-Fa-f:])"
)
GENERIC_HOSTNAMES = frozenset(
    {b"localhost", b"workstation", b"ubuntu", b"debian", b"linux", b"docker", b"fedora", b"arch", b"macos", b"runner"}
)


def detect_secret(data: bytes) -> str | None:
    """Return first matched secret rule name, or None if clean."""
    for name, rx in SECRET_PATTERNS:
        if rx.search(data):
            return name
    return None


def external_secret_scan(
    cmd_bytes: bytes,
    stream_bytes: bytes,
    include_trufflehog: bool = False,
    require_scanners: bool = False,
) -> str | None:
    """Run gitleaks (and trufflehog on pull) against .txt files; fail closed on scanner errors (H6/N2)."""
    gitleaks = shutil.which("gitleaks")
    trufflehog = shutil.which("trufflehog") if include_trufflehog else None
    if require_scanners and (not gitleaks or (include_trufflehog and not trufflehog)):
        missing = [n for n, p in (("gitleaks", gitleaks), ("trufflehog", trufflehog if include_trufflehog else "ok")) if not p]
        return f"scanner_missing:{','.join(missing)}"
    if not gitleaks and not trufflehog:
        return None
    with tempfile.TemporaryDirectory(prefix="cerno-scan-") as td:
        p = Path(td)
        os.chmod(p, 0o700)
        (p / "command.txt").write_bytes(cmd_bytes)
        (p / "stream.txt").write_bytes(stream_bytes)
        if gitleaks:
            try:
                proc = subprocess.run(
                    [gitleaks, "detect", "--no-git", "--source", str(p), "--redact", "--exit-code", "99"],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return "gitleaks_timeout"
            if proc.returncode == 99:
                return "gitleaks"
            if proc.returncode != 0:
                return f"gitleaks_err_{proc.returncode}"
        if trufflehog:
            try:
                proc = subprocess.run(
                    [
                        trufflehog,
                        "filesystem",
                        "--no-verification",
                        "--fail",
                        "--results=verified,unknown,unverified",
                        str(p),
                    ],
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return "trufflehog_timeout"
            if proc.returncode == 183:
                return "trufflehog"
            if proc.returncode != 0:
                return f"trufflehog_err_{proc.returncode}"
    return None
