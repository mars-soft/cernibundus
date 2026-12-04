/**
 * Strict allowlist validator, SHA-256 verifier, linear-time edge secret scanner,
 * C-invariant enforcer, and canonicalizer for Cerno export_schema_version=1 batches.
 */

import { HttpError } from "./gzip.js";

const MAX_COMMAND_BYTES = 65536;
const MAX_STREAM_BYTES = 8 * 1024 * 1024;
const MAX_CHUNKS = 65536;
const MAX_ALERTS = 32;
const MAX_PAST_AGE_MS = 15 * 24 * 60 * 60 * 1000;   // 15 days
const MAX_FUTURE_SKEW_MS = 10 * 60 * 1000;           // 10 minutes

const SOURCE_ID_RE = /^cerno-\d{8}T\d{6}Z-\d{1,10}-[0-9a-f]{8}$/;
const SEMVER_RE = /^\d{1,3}\.\d{1,3}\.\d{1,3}$/;
const ISO_UTC_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$/;
const HEX16_OR_UNK_RE = /^(?:[0-9a-f]{16}|unknown)$/;
const HEX64_RE = /^[0-9a-f]{64}$/;
const HEX64_OR_UNK_RE = /^(?:[0-9a-f]{64}|unknown)$/;
const BASE64_RE = /^[A-Za-z0-9+/]*={0,2}$/;
const INTERRUPT_REASON_RE = /^[a-z0-9_.+\-]{1,64}$/;
const ALERT_EVENT_RE = /^[a-z0-9_.\-]{1,32}$/;

const VALID_ALERT_LEVELS = new Set(["confirmed", "suspicion", "warning", "info"]);
const VALID_CHANNELS = new Set(["stdout", "stderr", "unknown"]);
const VALID_CHUNK_CHANNELS = new Set(["stdout", "stderr"]);
const VALID_OS = new Set(["linux", "macos", "unix", "windows"]);
const VALID_ARCH = new Set(["x86_64", "aarch64", "arm64", "unknown"]);
const VALID_HARNESS = new Set(["claude", "codex", "antigravity", "t3-code", "cli", "unknown"]);
const VALID_MODES = new Set(["watch-monitor", "watch", "tail-monitor", "tail", "exec"]);
const VALID_STATES = new Set(["RUNNING", "SUCCEEDED", "FAILED", "NEEDS_INPUT", "STUCK_LOOP"]);
const VALID_OUTCOMES = new Set(["IN_PROGRESS", "PASS", "FAIL"]);
const VALID_RK = new Set(["NORMAL", "OOM_KILLED", "DISK_FULL"]);
const VALID_GC = new Set(["NORMAL", "MERGE_CONFLICT", "REJECTED_OR_LOCK"]);

const ALLOWED_TOP_KEYS = new Set([
  "export_schema_version", "source_id", "method", "provenance", "cerno_version",
  "timestamp_utc", "complete", "os_exit", "exit_signal", "is_tail_mode",
  "os_family", "arch", "harness", "session_hash", "project_hash", "model_sha256",
  "mode", "flags", "elapsed_ms", "child_wall_ms", "interrupted_early",
  "interrupt_reason", "left_process_alive", "policy_overrides_applied",
  "disagreement", "alerts", "raw_predictions", "final_predictions",
  "final_logits", "channel", "timing_available", "scrubbed",
  "command_b64", "command_sha256", "stream_b64", "stream_sha256",
  "stream_bytes", "chunks",
]);

const ALLOWED_FLAG_KEYS = new Set([
  "monitor", "wake_on_alert", "fail_fast", "keep_alive", "max_wait_ms", "stall_timeout_ms",
]);

const ALLOWED_PRED_KEYS = new Set([
  "state", "outcome", "server_ready", "prompt", "hang_loop", "auth_required", "resource_kill", "git_conflict",
]);

const ALLOWED_ALERT_KEYS = new Set([
  "event", "level", "byte_offset", "elapsed_ms", "prob", "margin",
]);

const ALLOWED_CHUNK_KEYS = new Set(["offset", "len", "dt_us", "channel"]);

// Bounded, linear-time edge secret detectors (C1/H6/N2/M2 fixed; parity with cerno_telemetry_patterns.py).
const EDGE_SECRET_PATTERNS = [
  ["pem_private_key", /-----BEGIN [A-Z0-9 ]{0,48}PRIVATE KEY-----/],
  ["aws_access_key", /\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b/],
  ["github_token", /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,255}\b/],
  ["github_pat", /\bgithub_pat_[A-Za-z0-9_]{30,255}\b/],
  ["gitlab_token", /\bglpat-[A-Za-z0-9_\-]{20,128}\b/],
  ["slack_token", /\bxox[baprs]-[A-Za-z0-9\-]{10,256}\b/],
  ["anthropic_key", /\bsk-ant-[A-Za-z0-9_\-]{20,256}\b/],
  ["openai_key", /\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{32,256}\b/],
  ["google_api_key", /\bAIza[0-9A-Za-z_\-]{35}\b/],
  ["stripe_live_key", /\b(?:sk|rk)_live_[0-9A-Za-z]{20,256}\b/],
  ["npm_token", /\bnpm_[A-Za-z0-9]{30,256}\b/],
  ["pypi_token", /\bpypi-[A-Za-z0-9_\-]{30,256}\b/],
  ["huggingface_token", /\bhf_[A-Za-z0-9]{20,256}\b/],
  ["sendgrid_key", /\bSG\.[A-Za-z0-9_\-]{16,64}\.[A-Za-z0-9_\-]{32,128}\b/],
  [
    "jwt_token",
    /(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{10,4096}\.eyJ[A-Za-z0-9_\-]{10,4096}\.[A-Za-z0-9_\-]{10,4096}/,
  ],
  ["bearer_auth", /Authorization[ \t]{0,16}:[ \t]{0,16}(?:Bearer|Basic|Token)[ \t]{1,16}[A-Za-z0-9_\-.=:+/]{8,512}/i],
  ["cookie_header", /(?:^|[\r\n])[ \t]{0,16}(?:Set-)?Cookie[ \t]{0,16}:[ \t]{0,16}[^\r\n]{6,512}/i],
  [
    "header_api_key",
    /\b(?:X-Api-Key|X-Auth-Token|X-Secret-Key|X-Amz-Signature|Api-Key|Private-Token)[ \t]{0,16}[:=][ \t]{0,16}[A-Za-z0-9_\-.=:+/]{8,512}/i,
  ],
  [
    "url_credentials",
    /\b(?:https?|postgres(?:ql)?|mysql|redis(?:s)?|mongodb(?:\+srv)?|amqps?|s?ftp):\/\/[^/\s:@]{0,64}:[^/\s@]{4,128}@[^\s]{1,256}/i,
  ],
  [
    "cli_credentials",
    /(?:--(?:http-)?(?:password|passwd|token|api-key|secret)[ \t=]{1,8}['"]?[^\s'"]{4,256}['"]?|(?:^|[\r\n;|&$#>+'"])[ \t]{0,16}(?:(?:sudo|env|time|exec|xargs)[ \t]{1,8})?(?:curl\b[^\r\n]{0,80}?[ \t](?:--user[ \t=]{1,8}|-u[ \t]{0,4})[^\s'":]{1,64}:[^\s'"]{1,256}|(?:mysql|mysqldump|mariadb|sshpass)\b[^\r\n]{0,80}?[ \t]-p[ \t=]{0,4}['"]?[^\s'"]{1,256}['"]?|docker[ \t]{1,8}login\b[^\r\n]{0,80}?[ \t]-p[ \t=]{1,4}['"]?[^\s'"]{1,256}['"]?))/i,
  ],
  [
    "secret_assignment",
    /(?:^|[^A-Za-z0-9_$])['"]?(?:[A-Za-z0-9_]{0,64}(?:secret|token|password|passwd|passphrase|apikey|api_key|access_?key|private_?key|signing_?key|master_?key|encryption_?key|secret_?key|account_?key|stripe_?key|openai_?key|client_?key|auth_?key|hmac_?key|database_?url|credential|signature)(?:_(?:[0-9]{1,4}|prod|dev|staging|stage|test|live|local|v[0-9]|base|primary|secondary)|[0-9]{1,2})?)['"]?[ \t]{0,8}(?::|=(?!=))[ \t]{0,8}(?:"[^"\r\n]{6,512}"|'[^'\r\n]{6,512}'|[A-Za-z0-9_\-./+:=!@#$%^&*()]{6,512})/i,
  ],
  [
    "env_secret_assignment",
    /(?:(?:^|[^A-Za-z0-9_$])(?:(?:[A-Z0-9_]{1,48}_)?(?:KEY|PASS|PWD)(?:_[A-Z0-9]{1,16})?)[ \t]{0,4}=(?!=)[ \t]{0,4}(?:"[^"\r\n]{6,512}"|'[^'\r\n]{6,512}'|[A-Za-z0-9_\-./+:=!@#$%^&*()]{6,512})|(?:^|[^A-Za-z0-9_$])(?:auth|AUTH)[ \t]{0,4}=(?!=)[ \t]{0,4}(?:"[^\s"\r\n]{12,512}"|'[^\s'\r\n]{12,512}'|[A-Za-z0-9_\-./+:=!@#$%^&*()]{12,512}))/,
  ],
];

function isPlainObject(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function assertAllowedKeys(obj, allowed, label) {
  if (!isPlainObject(obj)) throw new HttpError(400, "invalid_schema", `${label} must be an object.`);
  for (const k of Object.keys(obj)) {
    if (!allowed.has(k)) {
      const safeK = k.length > 32 ? `${k.slice(0, 32)}...` : k;
      throw new HttpError(400, "unexpected_field", `Unexpected key '${safeK}' in ${label}.`);
    }
  }
}

function assertBool(v, label) {
  if (typeof v !== "boolean") throw new HttpError(400, "invalid_schema", `${label} must be boolean.`);
  return v;
}

function assertFiniteNum(v, min, max, label) {
  if (typeof v !== "number" || !Number.isFinite(v) || v < min || v > max) {
    throw new HttpError(400, "invalid_schema", `${label} out of range.`);
  }
  return v;
}

function assertInt(v, min, max, label) {
  if (!Number.isInteger(v) || v < min || v > max) {
    throw new HttpError(400, "invalid_schema", `${label} must be integer in [${min}, ${max}].`);
  }
  return v;
}

function assertRegex(v, re, label) {
  if (typeof v !== "string" || !re.test(v)) {
    throw new HttpError(400, "invalid_schema", `${label} failed format check.`);
  }
  return v;
}

function decodeBase64Strict(b64, maxBytes, label) {
  if (typeof b64 !== "string" || (b64.length % 4) !== 0 || !BASE64_RE.test(b64)) {
    throw new HttpError(400, "invalid_base64", `${label} is not valid base64.`);
  }
  const est = Math.floor((b64.length * 3) / 4);
  if (est > maxBytes + 2) {
    throw new HttpError(413, "field_too_large", `${label} exceeds ${maxBytes} bytes.`);
  }
  let bin;
  try {
    bin = atob(b64);
  } catch {
    throw new HttpError(400, "invalid_base64", `${label} failed base64 decode.`);
  }
  if (bin.length > maxBytes) {
    throw new HttpError(413, "field_too_large", `${label} exceeds ${maxBytes} bytes.`);
  }
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

function encodeBase64(bytes) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, Math.min(i + chunk, bytes.length)));
  }
  return btoa(bin);
}

export async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const view = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < view.length; i++) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function validatePredictions(pred, label) {
  assertAllowedKeys(pred, ALLOWED_PRED_KEYS, label);
  if (!VALID_STATES.has(pred.state)) throw new HttpError(400, "invalid_schema", `${label}.state invalid.`);
  if (!VALID_OUTCOMES.has(pred.outcome)) throw new HttpError(400, "invalid_schema", `${label}.outcome invalid.`);
  if (!VALID_RK.has(pred.resource_kill)) throw new HttpError(400, "invalid_schema", `${label}.resource_kill invalid.`);
  if (!VALID_GC.has(pred.git_conflict)) throw new HttpError(400, "invalid_schema", `${label}.git_conflict invalid.`);
  return {
    state: pred.state,
    outcome: pred.outcome,
    server_ready: assertInt(pred.server_ready, 0, 1, `${label}.server_ready`),
    prompt: assertInt(pred.prompt, 0, 1, `${label}.prompt`),
    hang_loop: assertInt(pred.hang_loop, 0, 1, `${label}.hang_loop`),
    auth_required: assertInt(pred.auth_required, 0, 1, `${label}.auth_required`),
    resource_kill: pred.resource_kill,
    git_conflict: pred.git_conflict,
  };
}

function detectEdgeSecret(text) {
  for (const [rule, rx] of EDGE_SECRET_PATTERNS) {
    if (rx.test(text)) return rule;
  }
  return null;
}

async function validateAndCanonicalizeRecord(raw, idx, nowMs) {
  const pfx = `record[${idx}]`;
  assertAllowedKeys(raw, ALLOWED_TOP_KEYS, pfx);

  if (raw.export_schema_version !== 1) {
    throw new HttpError(400, "unsupported_schema", `${pfx}.export_schema_version must be 1.`);
  }
  const source_id = assertRegex(raw.source_id, SOURCE_ID_RE, `${pfx}.source_id`);
  if (raw.method !== "direct_capture") {
    throw new HttpError(400, "invalid_schema", `${pfx}.method must be direct_capture.`);
  }
  const cerno_version = assertRegex(raw.cerno_version, SEMVER_RE, `${pfx}.cerno_version`);
  const timestamp_utc = assertRegex(raw.timestamp_utc, ISO_UTC_RE, `${pfx}.timestamp_utc`);
  const tsMs = Date.parse(timestamp_utc);
  if (!Number.isFinite(tsMs) || tsMs < nowMs - MAX_PAST_AGE_MS || tsMs > nowMs + MAX_FUTURE_SKEW_MS) {
    throw new HttpError(400, "invalid_timestamp", `${pfx}.timestamp_utc outside plausible window.`);
  }

  if (!VALID_OS.has(raw.os_family)) throw new HttpError(400, "invalid_schema", `${pfx}.os_family invalid.`);
  if (!VALID_ARCH.has(raw.arch)) throw new HttpError(400, "invalid_schema", `${pfx}.arch invalid.`);
  if (!VALID_HARNESS.has(raw.harness)) throw new HttpError(400, "invalid_schema", `${pfx}.harness invalid.`);
  if (!VALID_MODES.has(raw.mode)) throw new HttpError(400, "invalid_schema", `${pfx}.mode invalid.`);
  if (!VALID_CHANNELS.has(raw.channel)) throw new HttpError(400, "invalid_schema", `${pfx}.channel invalid.`);

  // Cross-check provenance against mode (H4)
  const expectedProvenance = `cerno:o1_s4:${raw.mode}`;
  if (raw.provenance !== expectedProvenance) {
    throw new HttpError(400, "invalid_schema", `${pfx}.provenance does not match mode.`);
  }

  const complete = assertBool(raw.complete, `${pfx}.complete`);
  const is_tail_mode = assertBool(raw.is_tail_mode, `${pfx}.is_tail_mode`);
  const interrupted_early = assertBool(raw.interrupted_early, `${pfx}.interrupted_early`);
  const left_process_alive = assertBool(raw.left_process_alive, `${pfx}.left_process_alive`);

  // Cross-check mode vs is_tail_mode and enforce C terminal invariants (H4)
  if ((raw.mode === "tail" || raw.mode === "tail-monitor") !== is_tail_mode) {
    throw new HttpError(400, "invalid_schema", `${pfx}.is_tail_mode disagrees with mode.`);
  }
  const cannotHaveVerifiedExit = is_tail_mode || interrupted_early || left_process_alive;
  if (cannotHaveVerifiedExit && (complete || raw.os_exit !== null)) {
    throw new HttpError(400, "invalid_schema", `${pfx} cannot claim complete or os_exit when tail/interrupted/alive.`);
  }

  let os_exit = null;
  if (raw.os_exit !== null) {
    os_exit = assertInt(raw.os_exit, -1, 255, `${pfx}.os_exit`);
  } else if (complete) {
    throw new HttpError(400, "invalid_schema", `${pfx} complete=true requires integer os_exit.`);
  }
  const exit_signal = assertInt(raw.exit_signal, 0, 128, `${pfx}.exit_signal`);

  const session_hash = assertRegex(raw.session_hash, HEX16_OR_UNK_RE, `${pfx}.session_hash`);
  const project_hash = assertRegex(raw.project_hash, HEX16_OR_UNK_RE, `${pfx}.project_hash`);
  const model_sha256 = assertRegex(raw.model_sha256, HEX64_OR_UNK_RE, `${pfx}.model_sha256`);

  assertAllowedKeys(raw.flags, ALLOWED_FLAG_KEYS, `${pfx}.flags`);
  const flags = {
    monitor: assertBool(raw.flags.monitor, `${pfx}.flags.monitor`),
    wake_on_alert: assertBool(raw.flags.wake_on_alert, `${pfx}.flags.wake_on_alert`),
    fail_fast: assertBool(raw.flags.fail_fast, `${pfx}.flags.fail_fast`),
    keep_alive: assertBool(raw.flags.keep_alive, `${pfx}.flags.keep_alive`),
    max_wait_ms: assertFiniteNum(raw.flags.max_wait_ms, 0, 86400000, `${pfx}.flags.max_wait_ms`),
    stall_timeout_ms: assertFiniteNum(raw.flags.stall_timeout_ms, 0, 86400000, `${pfx}.flags.stall_timeout_ms`),
  };

  // Strict ASCII identifier allowlists (blocks U+2028/U+2029/U+0085 and secret smuggling — H3)
  const interrupt_reason = assertRegex(raw.interrupt_reason, INTERRUPT_REASON_RE, `${pfx}.interrupt_reason`);

  if (!Array.isArray(raw.alerts) || raw.alerts.length > MAX_ALERTS) {
    throw new HttpError(400, "invalid_schema", `${pfx}.alerts invalid.`);
  }
  const alerts = raw.alerts.map((a, ai) => {
    assertAllowedKeys(a, ALLOWED_ALERT_KEYS, `${pfx}.alerts[${ai}]`);
    const event = assertRegex(a.event, ALERT_EVENT_RE, "alert.event");
    if (!VALID_ALERT_LEVELS.has(a.level)) throw new HttpError(400, "invalid_schema", "alert.level");
    return {
      event,
      level: a.level,
      byte_offset: assertInt(a.byte_offset, 0, 1e9, "alert.byte_offset"),
      elapsed_ms: assertFiniteNum(a.elapsed_ms, 0, 1e9, "alert.elapsed_ms"),
      prob: assertFiniteNum(a.prob, 0, 1, "alert.prob"),
      margin: assertFiniteNum(a.margin, -250, 250, "alert.margin"),
    };
  });

  if (!Array.isArray(raw.final_logits) || raw.final_logits.length !== 22) {
    throw new HttpError(400, "invalid_schema", `${pfx}.final_logits must have 22 elements.`);
  }
  const final_logits = raw.final_logits.map((v, li) => assertFiniteNum(v, -250, 250, `${pfx}.final_logits[${li}]`));

  const raw_predictions = validatePredictions(raw.raw_predictions, `${pfx}.raw_predictions`);
  const final_predictions = validatePredictions(raw.final_predictions, `${pfx}.final_predictions`);

  const timing_available = assertBool(raw.timing_available, `${pfx}.timing_available`);
  const scrubbed = assertBool(raw.scrubbed, `${pfx}.scrubbed`);
  if (!scrubbed) {
    throw new HttpError(400, "unscrubbed_rejected", `${pfx}.scrubbed must be true.`);
  }

  const command_sha256 = assertRegex(raw.command_sha256, HEX64_RE, `${pfx}.command_sha256`);
  const stream_sha256 = assertRegex(raw.stream_sha256, HEX64_RE, `${pfx}.stream_sha256`);
  const cmdBytes = decodeBase64Strict(raw.command_b64, MAX_COMMAND_BYTES, `${pfx}.command_b64`);
  if (cmdBytes.byteLength === 0 || cmdBytes.includes(0)) {
    throw new HttpError(400, "invalid_command", `${pfx}.command_b64 empty or contains NUL.`);
  }
  const streamBytes = decodeBase64Strict(raw.stream_b64, MAX_STREAM_BYTES, `${pfx}.stream_b64`);
  const stream_bytes = assertInt(raw.stream_bytes, 0, MAX_STREAM_BYTES, `${pfx}.stream_bytes`);
  if (stream_bytes !== streamBytes.byteLength) {
    throw new HttpError(400, "size_mismatch", `${pfx}.stream_bytes disagrees with decoded stream_b64.`);
  }

  const [calcCmdSha, calcStreamSha] = await Promise.all([sha256Hex(cmdBytes), sha256Hex(streamBytes)]);
  if (calcCmdSha !== command_sha256) {
    throw new HttpError(400, "hash_mismatch", `${pfx}.command_sha256 mismatch.`);
  }
  if (calcStreamSha !== stream_sha256) {
    throw new HttpError(400, "hash_mismatch", `${pfx}.stream_sha256 mismatch.`);
  }

  if (!Array.isArray(raw.chunks) || raw.chunks.length > MAX_CHUNKS) {
    throw new HttpError(400, "invalid_schema", `${pfx}.chunks invalid.`);
  }
  let cursor = 0;
  const chunks = raw.chunks.map((ch, ci) => {
    assertAllowedKeys(ch, ALLOWED_CHUNK_KEYS, `${pfx}.chunks[${ci}]`);
    const offset = assertInt(ch.offset, 0, MAX_STREAM_BYTES, "chunk.offset");
    const len = assertInt(ch.len, 0, MAX_STREAM_BYTES, "chunk.len");
    const dt_us = assertInt(ch.dt_us, 0, 4294967295, "chunk.dt_us");
    if (!VALID_CHUNK_CHANNELS.has(ch.channel)) throw new HttpError(400, "invalid_schema", "chunk.channel");
    if (offset !== cursor || offset + len > stream_bytes) {
      throw new HttpError(400, "invalid_chunks", `${pfx}.chunks[${ci}] offset/len not contiguous.`);
    }
    cursor += len;
    return { offset, len, dt_us, channel: ch.channel };
  });
  if (cursor !== stream_bytes) {
    throw new HttpError(400, "invalid_chunks", `${pfx}.chunks total length != stream_bytes.`);
  }

  // Defense-in-depth edge secret check on decoded command + stream (linear-time regexes)
  const decoder = new TextDecoder("utf-8", { fatal: false });
  const secretHit = detectEdgeSecret(decoder.decode(cmdBytes)) || detectEdgeSecret(decoder.decode(streamBytes));
  if (secretHit) {
    return { dropped: true, rule: secretHit };
  }

  // Recompute disagreement server-side (never trust client's claim — H4)
  assertBool(raw.disagreement, `${pfx}.disagreement`);
  const hadMsfAlert = alerts.some((a) => a.event === "mid_stream_fail");
  const computedDisagreement = complete
    ? ((os_exit !== 0) !== (raw_predictions.outcome === "FAIL") || (os_exit === 0 && hadMsfAlert))
    : false;

  const clean = {
    export_schema_version: 1,
    source_id,
    method: "direct_capture",
    provenance: expectedProvenance,
    cerno_version,
    timestamp_utc,
    complete,
    os_exit,
    exit_signal,
    is_tail_mode,
    os_family: raw.os_family,
    arch: raw.arch,
    harness: raw.harness,
    session_hash,
    project_hash,
    model_sha256,
    mode: raw.mode,
    flags,
    elapsed_ms: assertFiniteNum(raw.elapsed_ms, 0, 1e9, `${pfx}.elapsed_ms`),
    child_wall_ms: assertFiniteNum(raw.child_wall_ms, 0, 1e9, `${pfx}.child_wall_ms`),
    interrupted_early,
    interrupt_reason,
    left_process_alive,
    policy_overrides_applied: assertBool(raw.policy_overrides_applied, `${pfx}.policy_overrides_applied`),
    disagreement: computedDisagreement,
    alerts,
    raw_predictions,
    final_predictions,
    final_logits,
    channel: raw.channel,
    timing_available,
    scrubbed: true,
    command_b64: encodeBase64(cmdBytes),
    command_sha256,
    stream_b64: encodeBase64(streamBytes),
    stream_sha256,
    stream_bytes,
    chunks,
  };
  return { dropped: false, record: clean };
}

export async function validateAndCanonicalizeBatch(jsonlText, maxRecords) {
  const lines = jsonlText.split("\n").filter((l) => l.trim().length > 0);
  if (lines.length === 0) {
    throw new HttpError(400, "empty_batch", "Batch contains zero JSONL records.");
  }
  if (lines.length > maxRecords) {
    throw new HttpError(413, "too_many_records", `Batch exceeds ${maxRecords} records.`);
  }

  const nowMs = Date.now();
  const seenIds = new Set();
  const cleanLines = [];
  let droppedSecrets = 0;

  for (let i = 0; i < lines.length; i++) {
    let parsed;
    try {
      parsed = JSON.parse(lines[i]);
    } catch {
      throw new HttpError(400, "invalid_json", `Line ${i} is not valid JSON.`);
    }
    const res = await validateAndCanonicalizeRecord(parsed, i, nowMs);
    if (res.dropped) {
      droppedSecrets++;
      continue;
    }
    if (seenIds.has(res.record.source_id)) {
      continue;
    }
    seenIds.add(res.record.source_id);
    cleanLines.push(JSON.stringify(res.record));
  }

  if (cleanLines.length === 0) {
    throw new HttpError(422, "all_records_dropped", "All records were dropped by edge secret scanner.");
  }

  return {
    canonicalJsonl: cleanLines.join("\n") + "\n",
    acceptedCount: cleanLines.length,
    droppedSecrets,
  };
}
