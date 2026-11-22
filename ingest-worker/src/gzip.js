/**
 * Bounded streaming GZIP reader, zip-bomb defense, newline-bomb defense,
 * and clean canonical re-compressor.
 */

export class HttpError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export async function readBoundedBytes(stream, maxBytes) {
  if (!stream) {
    throw new HttpError(400, "empty_body", "Request body is empty.");
  }
  const reader = stream.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        try {
          await reader.cancel();
        } catch {
          // ignore
        }
        throw new HttpError(413, "payload_too_large", `Compressed payload exceeds ${maxBytes} bytes.`);
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  if (total === 0) {
    throw new HttpError(400, "empty_body", "Request body is empty.");
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

export function assertValidGzipHeader(bytes) {
  if (bytes.byteLength < 20) {
    throw new HttpError(400, "invalid_gzip", "Payload is too short to be a valid gzip stream.");
  }
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b || bytes[2] !== 0x08) {
    throw new HttpError(400, "invalid_gzip", "Payload does not have valid gzip/deflate magic bytes.");
  }
  if ((bytes[3] & 0xe0) !== 0) {
    throw new HttpError(400, "invalid_gzip", "Gzip header has invalid reserved flag bits.");
  }
}

export async function boundedGunzipToUtf8(compressedBytes, maxDecompressedBytes, maxRatio, maxNewlines = 400) {
  assertValidGzipHeader(compressedBytes);

  const ds = new DecompressionStream("gzip");
  const writer = ds.writable.getWriter();
  const reader = ds.readable.getReader();

  const writePromise = (async () => {
    try {
      await writer.write(compressedBytes);
      await writer.close();
    } catch {
      // Errors surface on reader side or on abort
    }
  })();

  const chunks = [];
  let total = 0;
  let newlineCount = 0;
  try {
    while (true) {
      let step;
      try {
        step = await reader.read();
      } catch {
        throw new HttpError(400, "corrupt_gzip", "Failed to decompress gzip stream.");
      }
      if (step.done) break;
      const value = step.value;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > maxDecompressedBytes) {
        try {
          await reader.cancel();
          await writer.abort();
        } catch {
          // ignore
        }
        throw new HttpError(413, "decompressed_too_large", `Decompressed payload exceeds ${maxDecompressedBytes} bytes.`);
      }
      if (total > 65536 && total > compressedBytes.byteLength * maxRatio) {
        try {
          await reader.cancel();
          await writer.abort();
        } catch {
          // ignore
        }
        throw new HttpError(413, "zip_bomb_rejected", "Compression ratio exceeds safe limit.");
      }
      // Defeat newline-bomb OOM (M1) BEFORE concatenating or calling .split("\n")
      for (let i = 0; i < value.byteLength; i++) {
        if (value[i] === 0x0a) {
          newlineCount++;
          if (newlineCount > maxNewlines) {
            try {
              await reader.cancel();
              await writer.abort();
            } catch {
              // ignore
            }
            throw new HttpError(413, "too_many_lines", `Payload exceeds ${maxNewlines} lines.`);
          }
        }
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
    await writePromise;
  }

  if (total === 0) {
    throw new HttpError(400, "empty_decompressed", "Decompressed gzip payload is empty.");
  }

  const raw = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    raw.set(c, off);
    off += c.byteLength;
  }

  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(raw);
  } catch {
    throw new HttpError(400, "invalid_utf8", "Decompressed payload is not valid UTF-8.");
  }
}

export async function gzipString(text) {
  const bytes = new TextEncoder().encode(text);
  const cs = new CompressionStream("gzip");
  const writer = cs.writable.getWriter();
  const reader = cs.readable.getReader();

  const writePromise = (async () => {
    await writer.write(bytes);
    await writer.close();
  })();

  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      total += value.byteLength;
    }
  }
  reader.releaseLock();
  await writePromise;

  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}
