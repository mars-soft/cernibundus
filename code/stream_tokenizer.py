#!/usr/bin/env python3
"""Byte + Structural + Timing Stream Tokenizer for Cernibundus (1M-5M stream classifiers).

Vocabulary layout (272 tokens total, stored as uint16 in C/Rust, 8-aligned for AVX2):
  - 0..255:   Raw UTF-8 bytes
  - 256:      <PAD>
  - 257:      <BOS>
  - 258:      <EOS>          (stream EOF when exit code is unavailable)
  - 259:      <STDOUT>       (stdout chunk transition)
  - 260:      <STDERR>       (stderr chunk transition)
  - 261:      <CR_OVERWRITE> (carriage-return line overwrite, e.g. progress bars / spinners)
  - 262:      <ANSI_RED>     (semantic SGR red 31/91 extracted before ANSI stripping)
  - 263:      <ANSI_GREEN>   (semantic SGR green 32/92 extracted before ANSI stripping)
  - 264:      <ANSI_YELLOW>  (semantic SGR yellow 33/93 extracted before ANSI stripping)
  - 265:      <DT_100MS>     (100ms <= silence_dt < 1.0s)
  - 266:      <DT_2S>        (1.0s  <= silence_dt < 10.0s)
  - 267:      <DT_10S_IDLE>  (silence_dt >= 10.0s — key signal for prompts & hangs)
  - 268:      <EXIT_0>       (supervised process exited cleanly with status 0)
  - 269:      <EXIT_NZ>      (supervised process exited with non-zero status != SIGKILL)
  - 270:      <EXIT_SIGKILL> (supervised process killed by SIGKILL / status 137)
  - 271:      <LINE_REPEAT>  (O(1) structural 3x+ line-skeleton repetition marker)
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
STDOUT_ID = 259
STDERR_ID = 260
CR_OVERWRITE_ID = 261
ANSI_RED_ID = 262
ANSI_GREEN_ID = 263
ANSI_YELLOW_ID = 264
DT_100MS_ID = 265
DT_2S_ID = 266
DT_10S_IDLE_ID = 267
EXIT_0_ID = 268
EXIT_NZ_ID = 269
EXIT_SIGKILL_ID = 270
LINE_REPEAT_ID = 271

VOCAB_SIZE = 272

_FNV64_OFFSET = 0xCBF29CE484222325
_FNV64_PRIME = 0x100000001B3
_MASK64 = 0xFFFFFFFFFFFFFFFF

# Matches standard & private CSI sequences (e.g., \x1b[31m, \x1b[?25l, \x1b[=1h, \x1b[2K)
# Note: ECMA-48 parameter bytes are 0x30..0x3f (`0-9:;<=>?`) and intermediate bytes are 0x20..0x2f.
_CSI_RE = re.compile(rb"\x1b\[([\x30-\x3f\x20-\x2f]*)([\x40-\x7e])")
_OSC_RE = re.compile(rb"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
# Trailing incomplete escape or CR at the exact end of a transport read() chunk.
# Uses \Z (not $) so `\r\n` at the end of a non-flushed chunk is never mistaken for a trailing `\r`!
_INCOMPLETE_TAIL_RE = re.compile(rb"(?:\x1b(?:\[[\x30-\x3f\x20-\x2f]*|\][^\x07\x1b]*(?:\x1b)?)?|\r)\Z")


@dataclass(frozen=True)
class StreamChunk:
    """A single chunk of terminal output with stream source and inter-arrival delta."""

    data: bytes | str
    is_stderr: bool = False
    dt_sec: float = 0.0


def silence_dt_to_token(dt_sec: float) -> int | None:
    """Map silence duration (in seconds) to a discrete structural timing token."""
    if dt_sec >= 10.0:
        return DT_10S_IDLE_ID
    if dt_sec >= 1.0:
        return DT_2S_ID
    if dt_sec >= 0.1:
        return DT_100MS_ID
    return None


def exit_status_to_token(
    has_exit_code: bool,
    explicit_exit_code: int | None,
    *,
    stream_eof: bool = False,
) -> int | None:
    """Map physical process exit metadata (when present) to a terminal token."""
    if has_exit_code and explicit_exit_code is not None:
        ec = int(explicit_exit_code)
        if ec == 0:
            return EXIT_0_ID
        if ec in (137, -9):
            return EXIT_SIGKILL_ID
        return EXIT_NZ_ID
    if stream_eof:
        return EOS_ID
    return None


class _LineRepeatState:
    """Chunk-boundary-invariant O(1) FNV-1a digit-stripped line-skeleton repeat detector."""

    __slots__ = ("h0", "h1", "h2", "sig", "alpha_cnt")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.h0 = 0
        self.h1 = 0
        self.h2 = 0
        self.sig = _FNV64_OFFSET
        self.alpha_cnt = 0

    def inject_repeat_tokens(self, tokens: list[int]) -> list[int]:
        out: list[int] = []
        sig = self.sig
        alpha_cnt = self.alpha_cnt
        h0, h1, h2 = self.h0, self.h1, self.h2
        for tok in tokens:
            out.append(tok)
            if tok == 10:  # '\n'
                if alpha_cnt >= 6:
                    matches = (1 if sig == h0 else 0) + (1 if sig == h1 else 0) + (1 if sig == h2 else 0)
                    h0, h1, h2 = h1, h2, sig
                    if matches >= 2:
                        out.append(LINE_REPEAT_ID)
                sig = _FNV64_OFFSET
                alpha_cnt = 0
            elif tok == CR_OVERWRITE_ID:
                sig = _FNV64_OFFSET
                alpha_cnt = 0
            elif tok < 128:
                if (65 <= tok <= 90) or (97 <= tok <= 122):
                    c = tok | 0x20
                    sig = ((sig ^ c) * _FNV64_PRIME) & _MASK64
                    alpha_cnt += 1
                elif tok in (58, 47, 45, 95, 46):  # ':', '/', '-', '_', '.'
                    sig = ((sig ^ tok) * _FNV64_PRIME) & _MASK64
        self.sig = sig
        self.alpha_cnt = alpha_cnt
        self.h0, self.h1, self.h2 = h0, h1, h2
        return out


def _parse_sgr_color_tokens(params_bytes: bytes) -> list[int]:
    """Parse SGR parameter list while skipping 256-color (38;5;N) and RGB (38;2;R;G;B) arguments."""
    if not params_bytes or b"?" in params_bytes or b"=" in params_bytes or b">" in params_bytes or b"<" in params_bytes:
        return []
    parts = params_bytes.replace(b":", b";").split(b";")
    out: list[int] = []
    i = 0
    n = len(parts)
    while i < n:
        p = parts[i]
        if p in (b"38", b"48", b"58"):
            # Extended foreground/background/underline color: 38;5;idx or 38;2;r;g;b
            if i + 1 < n and parts[i + 1] == b"5":
                i += 3
                continue
            if i + 1 < n and parts[i + 1] == b"2":
                i += 5
                continue
        if p in (b"31", b"91"):
            out.append(ANSI_RED_ID)
        elif p in (b"32", b"92"):
            out.append(ANSI_GREEN_ID)
        elif p in (b"33", b"93"):
            out.append(ANSI_YELLOW_ID)
        i += 1
    return out


def encode_bytes_with_ansi_semantics(raw: bytes) -> list[int]:
    """Strip noisy CSI/OSC escape sequences while preserving semantic color & CR overwrites."""
    raw = _OSC_RE.sub(b"", raw)
    tokens: list[int] = []
    pos = 0
    n = len(raw)

    while pos < n:
        match = _CSI_RE.search(raw, pos)
        segment_end = match.start() if match else n

        # Process plain bytes in raw[pos:segment_end], folding \r (when not \r\n) into CR_OVERWRITE_ID
        i = pos
        while i < segment_end:
            b = raw[i]
            if b == 13:  # '\r'
                if i + 1 < segment_end and raw[i + 1] == 10:  # '\r\n' -> normal '\n'
                    tokens.append(10)
                    i += 2
                    continue
                tokens.append(CR_OVERWRITE_ID)
            else:
                tokens.append(b)
            i += 1

        if not match:
            break

        params_bytes, final_byte = match.group(1), match.group(2)
        if final_byte == b"m" and params_bytes:
            tokens.extend(_parse_sgr_color_tokens(params_bytes))
        pos = match.end()

    return tokens


class StatefulStreamParser:
    """Transport-chunk-invariant parser holding bounded pending bytes & O(1) line-repeat state."""

    def __init__(self, max_pending_bytes: int = 64) -> None:
        self.max_pending_bytes = max_pending_bytes
        self._pending: dict[bool, bytes] = {False: b"", True: b""}
        self._line_rep: dict[bool, _LineRepeatState] = {
            False: _LineRepeatState(),
            True: _LineRepeatState(),
        }

    def reset(self) -> None:
        self._pending[False] = b""
        self._pending[True] = b""
        self._line_rep[False].reset()
        self._line_rep[True].reset()

    def feed(self, raw: bytes, is_stderr: bool = False, flush: bool = False) -> list[int]:
        buf = self._pending[is_stderr] + raw
        if not flush:
            m = _INCOMPLETE_TAIL_RE.search(buf)
            if m is not None and (len(buf) - m.start()) <= self.max_pending_bytes:
                self._pending[is_stderr] = buf[m.start() :]
                buf = buf[: m.start()]
            else:
                self._pending[is_stderr] = b""
        else:
            self._pending[is_stderr] = b""

        if not buf:
            return []
        return self._line_rep[is_stderr].inject_repeat_tokens(encode_bytes_with_ansi_semantics(buf))

    def flush_channel(self, is_stderr: bool) -> list[int]:
        rem = self._pending[is_stderr]
        self._pending[is_stderr] = b""
        if not rem:
            return []
        return self._line_rep[is_stderr].inject_repeat_tokens(encode_bytes_with_ansi_semantics(rem))


def encode_chunk_delta_tokens(
    chunk: StreamChunk,
    *,
    is_first: bool,
    last_stderr: bool | None,
    parser: StatefulStreamParser | None = None,
    flush: bool = True,
) -> tuple[list[int], bool | None]:
    """Encode a single arriving StreamChunk into delta tokens + updated `last_stderr`."""
    raw = chunk.data.encode("utf-8", errors="replace") if isinstance(chunk.data, str) else chunk.data
    body_tokens = (
        parser.feed(raw, is_stderr=chunk.is_stderr, flush=flush)
        if parser is not None
        else encode_bytes_with_ansi_semantics(raw)
    )
    dt_tok = silence_dt_to_token(chunk.dt_sec)

    delta: list[int] = []
    if is_first:
        delta.append(BOS_ID)
    if dt_tok is not None:
        delta.append(dt_tok)

    # Only emit channel marker if we actually have payload bytes or channel switched with tokens
    if body_tokens and chunk.is_stderr != last_stderr:
        delta.append(STDERR_ID if chunk.is_stderr else STDOUT_ID)
        last_stderr = chunk.is_stderr

    delta.extend(body_tokens)
    return delta, last_stderr


class RollingStreamTokenizer:
    """Encodes a rolling tail window of stdout/stderr chunks into fixed-budget token IDs."""

    def __init__(self, max_len: int = 1024) -> None:
        self.max_len = max_len

    def encode_chunks_with_offset(
        self,
        chunks: Sequence[StreamChunk],
        trailing_silence_sec: float = 0.0,
        *,
        has_exit_code: bool = False,
        explicit_exit_code: int | None = None,
        stream_eof: bool = False,
    ) -> tuple[list[int], int]:
        """Encode chunks and return `(token_ids, dropped_front_tokens)` for exact prefix alignment."""
        stream_tokens: list[int] = []
        last_stderr: bool | None = None
        parser = StatefulStreamParser()

        for idx, chunk in enumerate(chunks):
            is_last_same_channel = True
            for later in chunks[idx + 1 :]:
                if later.is_stderr == chunk.is_stderr:
                    is_last_same_channel = False
                    break
            delta, last_stderr = encode_chunk_delta_tokens(
                chunk,
                is_first=(idx == 0),
                last_stderr=last_stderr,
                parser=parser,
                flush=is_last_same_channel,
            )
            if idx == 0 and delta and delta[0] == BOS_ID:
                delta = delta[1:]
            stream_tokens.extend(delta)

        tail_dt_tok = silence_dt_to_token(trailing_silence_sec)
        if tail_dt_tok is not None:
            stream_tokens.append(tail_dt_tok)

        exit_tok = exit_status_to_token(has_exit_code, explicit_exit_code, stream_eof=stream_eof)
        if exit_tok is not None:
            stream_tokens.append(exit_tok)

        budget = self.max_len - 1  # reserve BOS_ID
        dropped = 0
        if len(stream_tokens) > budget:
            dropped = len(stream_tokens) - budget
            stream_tokens = stream_tokens[-budget:]

        return [BOS_ID, *stream_tokens], dropped

    def encode_chunks(
        self,
        chunks: Sequence[StreamChunk],
        trailing_silence_sec: float = 0.0,
        *,
        has_exit_code: bool = False,
        explicit_exit_code: int | None = None,
        stream_eof: bool = False,
    ) -> list[int]:
        """Encode a sequence of StreamChunks + trailing silence into at most `max_len` token IDs."""
        ids, _ = self.encode_chunks_with_offset(
            chunks,
            trailing_silence_sec=trailing_silence_sec,
            has_exit_code=has_exit_code,
            explicit_exit_code=explicit_exit_code,
            stream_eof=stream_eof,
        )
        return ids

    def encode_text(
        self,
        text: str | bytes,
        *,
        is_stderr: bool = False,
        trailing_silence_sec: float = 0.0,
        has_exit_code: bool = False,
        explicit_exit_code: int | None = None,
        stream_eof: bool = False,
    ) -> list[int]:
        """Convenience wrapper for single-buffer stdout/stderr snapshot."""
        return self.encode_chunks(
            [StreamChunk(data=text, is_stderr=is_stderr, dt_sec=0.0)],
            trailing_silence_sec=trailing_silence_sec,
            has_exit_code=has_exit_code,
            explicit_exit_code=explicit_exit_code,
            stream_eof=stream_eof,
        )

    def batch_pad(
        self,
        batch_ids: Sequence[Sequence[int]],
        pad_to_multiple: int = 16,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-pad a batch of token sequences so the most recent tail tokens align at the end."""
        import torch

        max_seq = max((len(seq) for seq in batch_ids), default=2)
        if pad_to_multiple > 1:
            rem = max_seq % pad_to_multiple
            if rem != 0:
                max_seq += pad_to_multiple - rem
        max_seq = min(max_seq, self.max_len)

        bsz = len(batch_ids)
        input_ids = torch.full((bsz, max_seq), PAD_ID, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_seq), dtype=torch.bool, device=device)

        for i, seq in enumerate(batch_ids):
            trimmed = seq[-max_seq:]
            length = len(trimmed)
            input_ids[i, max_seq - length :] = torch.tensor(trimmed, dtype=torch.long, device=device)
            attention_mask[i, max_seq - length :] = True

        return input_ids, attention_mask

    pad_batch = batch_pad
