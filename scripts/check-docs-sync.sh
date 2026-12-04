#!/usr/bin/env bash
# Enforce release documentation sync between shipped binaries/weights/cutoffs, README.md, and CHANGELOG.md.
# Runs in CI (contracts/tools), public release staging (export_public_release.sh), and public GitHub Actions.
# Usage:
#   ./scripts/check-docs-sync.sh [repo_root]
set -euo pipefail

ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
README="$ROOT/README.md"
CHANGELOG="$ROOT/CHANGELOG.md"
MODEL="$ROOT/models/cernibundus_ssm.int8.cerno"
CUTOFFS="$ROOT/models/cernibundus_ssm.int8.cerno.cutoffs"
MAIN_C="$ROOT/native/c/cernibundus_o1_s4.c"
TELEM_C="$ROOT/native/c/capture_telemetry.inc.c"
UPLOAD_PY="$ROOT/code/cerno_telemetry_upload.py"
EXPORTER="$ROOT/scripts/export_public_release.sh"

fail=0

for req in "$README" "$CHANGELOG" "$MODEL" "$MAIN_C" "$TELEM_C" "$UPLOAD_PY"; do
  if [[ ! -f "$req" ]]; then
    echo "[docs-sync] FAIL: missing required file: $req" >&2
    fail=1
  fi
done
if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

# 1. Runtime version parity across C CLI, C telemetry receipt, Python uploader, README.md, and CHANGELOG.md.
C_VER="$(sed -nE '/printf\("cerno [0-9]+\.[0-9]+\.[0-9]+ /{s/.*printf\("cerno ([0-9]+\.[0-9]+\.[0-9]+) .*/\1/p;q;}' "$MAIN_C")"
T_VER="$(sed -nE '/\\"cerno_version\\": \\"[0-9]+\.[0-9]+\.[0-9]+\\"/{s/.*\\"cerno_version\\": \\"([0-9]+\.[0-9]+\.[0-9]+)\\".*/\1/p;q;}' "$TELEM_C")"
P_VER="$(sed -nE '/^CERNO_CLIENT_VERSION = "[0-9]+\.[0-9]+\.[0-9]+"/{s/^CERNO_CLIENT_VERSION = "([0-9]+\.[0-9]+\.[0-9]+)".*/\1/p;q;}' "$UPLOAD_PY")"

if [[ -z "$C_VER" || "$C_VER" != "$T_VER" || "$C_VER" != "$P_VER" ]]; then
  echo "[docs-sync] FAIL: runtime version mismatch (c_cli='$C_VER', c_telem='$T_VER', py_upload='$P_VER')" >&2
  fail=1
else
  if ! grep -Fq "cerno ${C_VER}" "$README"; then
    echo "[docs-sync] FAIL: README.md does not document current runtime version 'cerno ${C_VER}'" >&2
    fail=1
  fi
  if ! grep -Fq "cerno ${C_VER}" "$CHANGELOG"; then
    echo "[docs-sync] FAIL: CHANGELOG.md does not document current runtime version 'cerno ${C_VER}'" >&2
    fail=1
  fi
fi

# 2. Shipped INT8 model SHA-256 parity across README.md and CHANGELOG.md.
MODEL_SHA12="$(sha256sum "$MODEL" | awk '{print substr($1, 1, 12)}')"
if [[ ! "$MODEL_SHA12" =~ ^[0-9a-f]{12}$ ]]; then
  echo "[docs-sync] FAIL: could not compute model SHA-256 for $MODEL" >&2
  fail=1
else
  if ! grep -Fq "sha256: ${MODEL_SHA12}" "$README"; then
    echo "[docs-sync] FAIL: README.md missing current shipped model digest 'sha256: ${MODEL_SHA12}'" >&2
    fail=1
  fi
  if ! grep -Eq '^## \[' "$CHANGELOG"; then
    echo "[docs-sync] FAIL: CHANGELOG.md has no '## [...]' release heading" >&2
    fail=1
  elif ! grep -Fq "sha256: ${MODEL_SHA12}" "$CHANGELOG"; then
    echo "[docs-sync] FAIL: CHANGELOG.md missing current shipped model digest 'sha256: ${MODEL_SHA12}'" >&2
    fail=1
  fi
fi

# 3. README.md must link to CHANGELOG.md.
if ! grep -Fq "CHANGELOG.md" "$README"; then
  echo "[docs-sync] FAIL: README.md missing link to CHANGELOG.md" >&2
  fail=1
fi

# 4. Calibrated .cutoffs sidecar parity with README.md (when sidecar is shipped).
if [[ -f "$CUTOFFS" ]]; then
  for key in eof_threshold sift_threshold susp_thresh susp_margin conf_thresh conf_margin; do
    kv="$(grep -E "^${key}=[0-9]+(\.[0-9]+)?$" "$CUTOFFS" | head -n 1 || true)"
    if [[ -z "$kv" ]]; then
      echo "[docs-sync] FAIL: missing or malformed '${key}' in $CUTOFFS" >&2
      fail=1
    elif ! grep -Fq "$kv" "$README"; then
      echo "[docs-sync] FAIL: README.md missing calibrated sidecar entry '${kv}' from models/cernibundus_ssm.int8.cerno.cutoffs" >&2
      fail=1
    fi
  done
fi

# 5. Guard against stale pre-RSI phrasing claiming S4 is still the shipped model binary.
for stale in \
  "Pretrained \`S4\` (\`s4_preeos_v4\`) W8A32 INT8 weights" \
  "produced the shipped W8A32 INT8 weights (\`models/cernibundus_ssm.int8.cerno\`)"; do
  if grep -Fq "$stale" "$README"; then
    echo "[docs-sync] FAIL: stale pre-RSI model statement in README.md: $stale" >&2
    fail=1
  fi
done

# 6. Private-repo-only check: verify public exporter ALLOWLIST covers docs, sync script, and all included .inc.c files.
if [[ -f "$EXPORTER" ]]; then
  if ! python3 - "$EXPORTER" "$ROOT/native/c" <<'PY'
import pathlib, re, sys

exporter_text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
c_dir = pathlib.Path(sys.argv[2])

active_lines = [ln for ln in exporter_text.splitlines() if not ln.lstrip().startswith("#")]
active_body = "\n".join(active_lines)
listed = set()
for blk in re.finditer(r"(?:OPTIONAL_)?ALLOWLIST=\((.*?)\)", active_body, re.DOTALL):
    listed.update(re.findall(r'"([^"\n]+)"', blk.group(1)))

missing = []
for req in (
    "README.md",
    "CHANGELOG.md",
    "scripts/check-docs-sync.sh",
    "models/cernibundus_ssm.int8.cerno",
    "models/cernibundus_ssm.int8.cerno.cutoffs",
):
    if req not in listed:
        missing.append(req)

seen = set()
queue = [c_dir / "cernibundus_o1_s4.c"]
inc_re = re.compile(r'^\s*#\s*include\s+"([^"]+\.inc\.c)"', re.MULTILINE)
while queue:
    p = queue.pop()
    if not p.is_file():
        continue
    for m in inc_re.finditer(p.read_text(encoding="utf-8", errors="replace")):
        name = m.group(1)
        if name not in seen:
            seen.add(name)
            queue.append(c_dir / name)

for inc in sorted(seen):
    rel = f"native/c/{inc}"
    if rel not in listed:
        missing.append(rel)

if missing:
    for item in missing:
        print(f"[docs-sync] FAIL: scripts/export_public_release.sh missing public export entry: {item}", file=sys.stderr)
    sys.exit(1)
PY
  then
    fail=1
  fi
fi

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi
echo "[docs-sync] OK: cerno ${C_VER}, model sha256:${MODEL_SHA12}, .cutoffs, README.md, and CHANGELOG.md are in sync"
