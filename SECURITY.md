# Security Policy

## Reporting a Vulnerability

Please report security issues privately using **GitHub Security Advisories** ("Report a vulnerability" on the repository Security tab). Do not open public issues for undisclosed vulnerabilities.

When reporting, include:
- A minimal reproduction (command, input bytes, or HTTP request)
- Affected component (`native/c`, `code/cerno_telemetry*.py`, `ingest-worker/`, or `code/cerno_mcp.py`)
- Impact assessment

## Telemetry & Privacy Guarantees

- **Local capture (`local_capture`)** writes strictly to your local machine (`$XDG_DATA_HOME/cerno/captures`, `0700`/`0600` permissions) for on-device evaluation and training. Disable anytime with `cerno telemetry local off` or `CERNO_CAPTURE=0` / `CERNO_TELEMETRY=0`.
- **Community sharing (`share_opt_in`)** is **OFF by default** and refuses to transmit data without an explicit `https://` endpoint. It honors `DO_NOT_TRACK=1`, `CI=true`, and `CERNO_SHARE=0`.
- **Drop-on-secret-hit**: Captures matching any secret pattern or external scanner rule (`gitleaks` / `trufflehog`) are dropped entirely rather than partially redacted.
- **No silent redirects**: Upload and admin pull clients refuse HTTP 3xx redirects so tokens and payloads cannot be redirected to third-party origins.
