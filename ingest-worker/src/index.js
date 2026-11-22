/**
 * cerno-ingest — Enterprise-hardened Cloudflare Worker for opt-in Cerno RSI telemetry.
 *
 * Routes:
 *   GET    /health                   -> liveness probe
 *   POST   /v1/ingest                -> sequential rate limits (IP/64 -> Install -> Global on write),
 *                                       zip/newline-bomb defense, strict schema+SHA-256+C-invariant check,
 *                                       linear-time edge secret drop, canonical re-gzip to R2 quarantine/
 *   GET    /v1/admin/quarantine      -> admin-authenticated listing of quarantine/ objects
 *   GET    /v1/admin/object/<key>    -> admin-authenticated download of one quarantine object
 *   DELETE /v1/admin/object/<key>    -> admin-authenticated delete after desktop second-pass scrub
 */

import { HttpError, boundedGunzipToUtf8, gzipString, readBoundedBytes } from "./gzip.js";
import { sha256Hex, validateAndCanonicalizeBatch } from "./schema.js";

const INSTALL_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const SEMVER_RE = /^\d{1,3}\.\d{1,3}\.\d{1,3}$/;
const QUARANTINE_KEY_RE = /^quarantine\/\d{4}-\d{2}-\d{2}\/[0-9a-f]{64}\.jsonl\.gz$/;

const SEC_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "Cache-Control": "no-store",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
};

function jsonResp(status, body, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...SEC_HEADERS,
      ...extraHeaders,
    },
  });
}

function normalizeIpPrefixes(rawIp) {
  const ip = (rawIp || "").trim();
  if (!ip) return { narrow: "unknown", wide: "unknown" };
  if (!ip.includes(":")) {
    const oct = ip.split(".");
    const wide = oct.length === 4 ? `${oct[0]}.${oct[1]}.${oct[2]}.0/24` : ip;
    return { narrow: ip, wide };
  }
  const parts = ip.split("::");
  if (parts.length > 2) return { narrow: ip, wide: ip };
  const left = parts[0] ? parts[0].split(":").filter(Boolean) : [];
  const right = parts.length === 2 && parts[1] ? parts[1].split(":").filter(Boolean) : [];
  const missing = Math.max(0, 8 - left.length - right.length);
  const full = [...left, ...Array(missing).fill("0"), ...right].slice(0, 8);
  while (full.length < 4) full.push("0");
  const hextets = full.slice(0, 4).map((h) => h.toLowerCase().padStart(4, "0"));
  return {
    narrow: `${hextets.join(":")}::/64`,
    wide: `${hextets.slice(0, 3).join(":")}::/48`,
  };
}

async function hmacHex16(secret, message) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
  const view = new Uint8Array(sig).subarray(0, 8);
  let hex = "";
  for (let i = 0; i < view.length; i++) hex += view[i].toString(16).padStart(2, "0");
  return hex;
}

async function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const enc = new TextEncoder();
  const [ha, hb] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  const va = new Uint8Array(ha);
  const vb = new Uint8Array(hb);
  let diff = a.length ^ b.length;
  for (let i = 0; i < va.length; i++) {
    diff |= va[i] ^ vb[i];
  }
  return diff === 0;
}

async function enforceRateLimit(binding, key, scope) {
  // Fail-closed if limiter binding is missing (M7)
  if (!binding || typeof binding.limit !== "function") {
    throw new HttpError(503, "rate_limiter_unconfigured", `Rate limiter '${scope}' unavailable.`);
  }
  const res = await binding.limit({ key });
  if (!res || !res.success) {
    throw new HttpError(429, "rate_limited", `Rate limit exceeded (${scope}).`);
  }
}

async function requireAdmin(request, env) {
  if (!env.CERNO_ADMIN_TOKEN) {
    throw new HttpError(503, "admin_unconfigured", "Admin token is not configured.");
  }
  const { narrow: ipKey } = normalizeIpPrefixes(request.headers.get("CF-Connecting-IP"));
  await enforceRateLimit(env.RL_ADMIN, `admin:${ipKey}`, "admin");
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) {
    throw new HttpError(401, "unauthorized", "Missing Bearer token.");
  }
  const token = auth.slice(7).trim();
  if (!(await constantTimeEqual(token, env.CERNO_ADMIN_TOKEN))) {
    throw new HttpError(401, "unauthorized", "Invalid admin token.");
  }
}

async function handleIngest(request, env) {
  // 1. Cheap header/media gates BEFORE reading body or touching R2
  const ct = (request.headers.get("Content-Type") || "").toLowerCase().split(";")[0].trim();
  if (ct !== "application/x-ndjson" && ct !== "application/jsonl+gzip") {
    throw new HttpError(415, "unsupported_media_type", "Content-Type must be application/x-ndjson.");
  }
  const ce = (request.headers.get("Content-Encoding") || "").toLowerCase().trim();
  if (ce !== "gzip") {
    throw new HttpError(415, "unsupported_encoding", "Content-Encoding must be gzip.");
  }
  const schemaVer = (request.headers.get("X-Cerno-Schema") || "").trim();
  if (schemaVer !== "1") {
    throw new HttpError(400, "invalid_header", "X-Cerno-Schema must be '1'.");
  }
  const cernoVer = (request.headers.get("X-Cerno-Version") || "").trim();
  if (!SEMVER_RE.test(cernoVer)) {
    throw new HttpError(400, "invalid_header", "X-Cerno-Version must be semver.");
  }
  const installId = (request.headers.get("X-Install-Id") || "").trim().toLowerCase();
  if (!INSTALL_ID_RE.test(installId)) {
    throw new HttpError(400, "invalid_header", "X-Install-Id must be a valid UUIDv4.");
  }

  const maxCompressed = Number(env.MAX_COMPRESSED_BYTES || 2097152);
  const maxDecompressed = Number(env.MAX_DECOMPRESSED_BYTES || 16777216);
  const maxRecords = Number(env.MAX_RECORDS_PER_BATCH || 100);
  const maxRatio = Number(env.MAX_COMPRESSION_RATIO || 64);

  const clHeader = request.headers.get("Content-Length");
  if (clHeader !== null) {
    const cl = Number(clHeader);
    if (!Number.isFinite(cl) || cl <= 0) {
      throw new HttpError(400, "invalid_content_length", "Invalid Content-Length.");
    }
    if (cl > maxCompressed) {
      throw new HttpError(413, "payload_too_large", `Content-Length exceeds ${maxCompressed} bytes.`);
    }
  }

  // 2. Sequential edge rate limiting: IP (/64) -> IP (/48 or /24) -> Install.
  //    RL_GLOBAL is checked ONLY right before an accepted R2 write (H1/N5).
  const { narrow: ipPrefix, wide: ipWide } = normalizeIpPrefixes(request.headers.get("CF-Connecting-IP"));
  await enforceRateLimit(env.RL_IP, `ip:${ipPrefix}`, "ip");
  await enforceRateLimit(env.RL_IP48, `ip48:${ipWide}`, "ip48");
  await enforceRateLimit(env.RL_INSTALL, `inst:${installId}`, "install");

  // Optional private-beta ingest key (checked AFTER IP/install rate limits)
  if (env.CERNO_INGEST_KEY) {
    const provided = (request.headers.get("X-Cerno-Ingest-Key") || "").trim();
    if (!(await constantTimeEqual(provided, env.CERNO_INGEST_KEY))) {
      throw new HttpError(401, "unauthorized", "Invalid or missing X-Cerno-Ingest-Key.");
    }
  }

  // 3. Bounded read + strict gzip header + bounded zip/newline-bomb-safe gunzip + fatal UTF-8 decode
  const compressedBytes = await readBoundedBytes(request.body, maxCompressed);
  const jsonlText = await boundedGunzipToUtf8(compressedBytes, maxDecompressed, maxRatio, maxRecords * 4);

  // 4. Strict allowlist schema + SHA-256 + C-invariants + linear-time edge secret drop
  const { canonicalJsonl, acceptedCount, droppedSecrets } = await validateAndCanonicalizeBatch(
    jsonlText,
    maxRecords
  );

  // 5. Re-compress clean canonical JSONL and enforce post-canonicalization size caps (N4)
  const canonicalBytes = new TextEncoder().encode(canonicalJsonl);
  if (canonicalBytes.byteLength > maxDecompressed) {
    throw new HttpError(413, "canonical_too_large", `Canonical JSONL exceeds ${maxDecompressed} bytes.`);
  }
  const [batchSha, cleanGz] = await Promise.all([sha256Hex(canonicalBytes), gzipString(canonicalJsonl)]);
  if (cleanGz.byteLength > maxCompressed) {
    throw new HttpError(413, "canonical_gz_too_large", `Canonical gzip exceeds ${maxCompressed} bytes.`);
  }

  const day = new Date().toISOString().slice(0, 10);
  const key = `quarantine/${day}/${batchSha}.jsonl.gz`;

  // Idempotent dedup before consuming RL_GLOBAL or R2 Class A write
  const existing = await env.TELEMETRY_BUCKET.head(key);
  if (existing) {
    return jsonResp(200, {
      status: "duplicate",
      batch_sha256: batchSha,
      accepted: acceptedCount,
      dropped_secrets: droppedSecrets,
    });
  }

  if (!env.CERNO_SOURCE_HMAC_KEY) {
    throw new HttpError(503, "hmac_unconfigured", "Source attribution HMAC key is not configured.");
  }

  // Global write circuit breaker (only charged on genuine new R2 writes — H1/H2)
  await enforceRateLimit(env.RL_GLOBAL, "global:r2-write", "global");

  const colo = request.cf && request.cf.colo ? String(request.cf.colo) : "unknown";
  const asn = request.cf && request.cf.asn ? String(request.cf.asn) : "0";
  const sourceHmac = await hmacHex16(env.CERNO_SOURCE_HMAC_KEY, `${ipWide}|${asn}`);

  const putRes = await env.TELEMETRY_BUCKET.put(key, cleanGz, {
    onlyIf: { etagDoesNotMatch: "*" },
    httpMetadata: {
      contentType: "application/x-ndjson",
      contentEncoding: "gzip",
    },
    customMetadata: {
      install_id: installId,
      source_hmac: sourceHmac,
      asn,
      cerno_version: cernoVer,
      record_count: String(acceptedCount),
      dropped_secrets: String(droppedSecrets),
      batch_sha256: batchSha,
      received_at: new Date().toISOString(),
      cf_colo: colo,
    },
  });
  if (putRes === null) {
    return jsonResp(200, {
      status: "duplicate",
      batch_sha256: batchSha,
      accepted: acceptedCount,
      dropped_secrets: droppedSecrets,
    });
  }

  return jsonResp(202, {
    status: "accepted",
    batch_sha256: batchSha,
    accepted: acceptedCount,
    dropped_secrets: droppedSecrets,
    stored_bytes: cleanGz.byteLength,
  });
}

async function handleAdmin(request, env, pathname, searchParams) {
  await requireAdmin(request, env);

  if (pathname === "/v1/admin/quarantine" && request.method === "GET") {
    const cursor = searchParams.get("cursor") || undefined;
    const limitRaw = Number(searchParams.get("limit") || 25);
    const limit = Math.max(1, Math.min(200, Number.isFinite(limitRaw) ? limitRaw : 25));
    const listed = await env.TELEMETRY_BUCKET.list({
      prefix: "quarantine/",
      cursor,
      limit,
      include: ["customMetadata"],
    });
    return jsonResp(200, {
      objects: listed.objects.map((o) => ({
        key: o.key,
        size: o.size,
        uploaded: o.uploaded ? o.uploaded.toISOString() : null,
        metadata: o.customMetadata || {},
      })),
      truncated: listed.truncated,
      cursor: listed.truncated ? listed.cursor : null,
    });
  }

  if (pathname === "/v1/admin/objects/delete" && request.method === "POST") {
    const raw = await readBoundedBytes(request.body, 65536);
    let parsed;
    try {
      parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw));
    } catch {
      throw new HttpError(400, "invalid_json", "Expected JSON body { keys: [...] }.");
    }
    if (!parsed || !Array.isArray(parsed.keys) || parsed.keys.length === 0 || parsed.keys.length > 100) {
      throw new HttpError(400, "invalid_keys", "keys must be an array of 1..100 quarantine keys.");
    }
    const cleanKeys = [];
    for (const k of parsed.keys) {
      if (typeof k !== "string" || !QUARANTINE_KEY_RE.test(k)) {
        throw new HttpError(400, "invalid_key", "One or more keys failed quarantine format check.");
      }
      cleanKeys.push(k);
    }
    await env.TELEMETRY_BUCKET.delete(cleanKeys);
    return jsonResp(200, { status: "deleted", deleted: cleanKeys.length });
  }

  if (pathname.startsWith("/v1/admin/object/")) {
    let key;
    try {
      key = decodeURIComponent(pathname.slice("/v1/admin/object/".length));
    } catch {
      throw new HttpError(400, "invalid_key", "Malformed percent-encoding in key.");
    }
    if (!QUARANTINE_KEY_RE.test(key)) {
      throw new HttpError(400, "invalid_key", "Key does not match quarantine object format.");
    }
    if (request.method === "GET") {
      const obj = await env.TELEMETRY_BUCKET.get(key);
      if (!obj) throw new HttpError(404, "not_found", "Quarantine object not found.");
      const meta = obj.customMetadata || {};
      return new Response(obj.body, {
        status: 200,
        encodeBody: "manual",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Batch-Sha256": meta.batch_sha256 || "",
          "X-Install-Id": meta.install_id || "",
          "X-Source-Hmac": meta.source_hmac || "",
          "X-Received-At": meta.received_at || "",
          ...SEC_HEADERS,
        },
      });
    }
    if (request.method === "DELETE") {
      await env.TELEMETRY_BUCKET.delete(key);
      return jsonResp(200, { status: "deleted", key });
    }
    throw new HttpError(405, "method_not_allowed", "Allowed: GET, DELETE.");
  }

  throw new HttpError(404, "not_found", "Unknown admin route.");
}

export default {
  async fetch(request, env) {
    try {
      const url = new URL(request.url);
      if (url.pathname === "/health") {
        if (request.method !== "GET") {
          return jsonResp(405, { error: "method_not_allowed" }, { Allow: "GET" });
        }
        return jsonResp(200, { status: "ok", service: "cerno-ingest", schema: 1 });
      }
      if (url.pathname === "/v1/ingest") {
        if (request.method !== "POST") {
          return jsonResp(405, { error: "method_not_allowed" }, { Allow: "POST" });
        }
        return await handleIngest(request, env);
      }
      if (
        url.pathname === "/v1/admin/quarantine" ||
        url.pathname === "/v1/admin/objects/delete" ||
        url.pathname.startsWith("/v1/admin/object/")
      ) {
        return await handleAdmin(request, env, url.pathname, url.searchParams);
      }
      return jsonResp(404, { error: "not_found" });
    } catch (err) {
      if (err instanceof HttpError) {
        const extra = err.status === 429 ? { "Retry-After": "60" } : {};
        return jsonResp(err.status, { error: err.code, message: err.message }, extra);
      }
      console.error("cerno-ingest unhandled error:", err && err.stack ? err.stack : String(err));
      return jsonResp(500, { error: "internal_error" });
    }
  },
};
