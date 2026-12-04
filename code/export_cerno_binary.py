#!/usr/bin/env python3
"""Binary Weight & Reference Vector Exporter for Cernibundus O(1) (`CernibundusSSM`).

Exports a trained `CernibundusSSM` PyTorch checkpoint into two zero-dependency binary
files consumed directly by the native C11 (`native/c/`) and Rust (`native/rust/`) engines:
  1. `cernibundus_ssm.fp32.cerno` (Version 1: all weights in IEEE-754 float32, ~6.59 MB)
  2. `cernibundus_ssm.int8.cerno` (Version 2: symmetric per-row INT8 trunk linear layers
     + FP32 embeddings, norms, convs, forget/retain biases, and cerno heads, ~1.98 MB)
     NOTE: When `hdr[7] == 1` (`CERNO_FLAG_PREFOLDED_HEADS`), each cerno head's `fc1_w`
     is pre-multiplied by `norm_w` at export time and `norm_w` is set to all `1.0f`,
     allowing `cerno_load_model()` in C11 to `mmap()` the `.cerno` file directly in ~10 us
     with zero heap allocations or weight-folding loops!

Also writes `parity_vectors.json` and `parity_vectors.bin` containing:
  - 10 held-out token sequences + both FP32 and fake-quantized INT8 PyTorch reference logits
  - 15 adversarial multi-chunk differential parser vectors generated directly by Python's
    `StatefulStreamParser` + `encode_chunk_delta_tokens` so C11 and Rust machine-check
    both math parity and parser parity on every run.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import struct
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from rsi_device_env import apply_cpu_only_env  # noqa: E402

apply_cpu_only_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dataset import generate_stream_samples  # noqa: E402
from models import CERNO_SPECS, CernibundusSSM, upgrade_state_dict_to_cernos  # noqa: E402
from stream_tokenizer import (  # noqa: E402
    RollingStreamTokenizer,
    StatefulStreamParser,
    StreamChunk,
    VOCAB_SIZE,
    encode_chunk_delta_tokens,
)

CERNO_ORDER = [
    "cerno_state",
    "cerno_server_ready",
    "cerno_outcome",
    "cerno_prompt",
    "cerno_hang_loop",
    "cerno_auth_required",
    "cerno_resource_kill",
    "cerno_git_conflict",
]


def _write_f32(f, tensor: torch.Tensor) -> None:
    arr = tensor.detach().cpu().float().contiguous().numpy()
    f.write(arr.tobytes(order="C"))


def _fake_quantize_int8_weight(weight: torch.Tensor) -> torch.Tensor:
    w = weight.detach().cpu().float().contiguous()
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = max_abs / 127.0
    q = torch.round(w / max_abs * 127.0).clamp(-127, 127).to(torch.int8)
    return q.float() * scales


def _write_linear(f, weight: torch.Tensor, quantize_int8: bool) -> None:
    """Write a [Out, In] weight matrix in either FP32 or per-row symmetric INT8."""
    w = weight.detach().cpu().float().contiguous()
    if not quantize_int8:
        f.write(w.numpy().tobytes(order="C"))
        return
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = (max_abs / 127.0).squeeze(-1).contiguous()
    q = torch.round(w / max_abs * 127.0).clamp(-127, 127).to(torch.int8).contiguous()
    f.write(scales.numpy().astype(np.float32).tobytes(order="C"))
    f.write(q.numpy().astype(np.int8).tobytes(order="C"))


def build_fake_quant_int8_model(model: CernibundusSSM) -> CernibundusSSM:
    """Create an exact W8A32 fake-quantized PyTorch reference model for INT8 kernel parity."""
    m_q = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for layer in m_q.layers:
            layer.rec_proj.weight.copy_(_fake_quantize_int8_weight(layer.rec_proj.weight))
            layer.o_proj.weight.copy_(_fake_quantize_int8_weight(layer.o_proj.weight))
            layer.ffn.gate_up.weight.copy_(_fake_quantize_int8_weight(layer.ffn.gate_up.weight))
            layer.ffn.down.weight.copy_(_fake_quantize_int8_weight(layer.ffn.down.weight))
        m_q.pooler.gv_proj.weight.copy_(_fake_quantize_int8_weight(m_q.pooler.gv_proj.weight))
        m_q.pooler.mix_proj.weight.copy_(_fake_quantize_int8_weight(m_q.pooler.mix_proj.weight))
        if hasattr(m_q, "cmd_attn"):
            m_q.cmd_attn.q.weight.copy_(_fake_quantize_int8_weight(m_q.cmd_attn.q.weight))
            m_q.cmd_attn.kv.weight.copy_(_fake_quantize_int8_weight(m_q.cmd_attn.kv.weight))
            m_q.cmd_attn.o_proj.weight.copy_(_fake_quantize_int8_weight(m_q.cmd_attn.o_proj.weight))
    return m_q


def build_adversarial_parser_cases() -> list[list[tuple[bytes, bool, float, bool]]]:
    """15 adversarial multi-chunk byte streams testing every edge case found by Astra & Opus."""
    return [
        # 1. Split CSI + SGR 38;5;196;32m + split CRLF + progress CR + flush
        [
            (b"\x1b", False, 0.01, False),
            (b"[38;5;196;32mOK\r", False, 0.15, False),
            (b"\n50%\r100%", False, 0.01, True),
        ],
        # 2. <DT_2S> threshold at 1.2s (1200ms) + <DT_10S_IDLE> at 10.5s
        [
            (b"building...\n", False, 1.2, False),
            (b"still waiting\n", True, 10.5, True),
        ],
        # 3. OSC 8 hyperlink stripping + window title OSC stripping (both BEL and ST \x1b\\)
        [
            (b"\x1b]8;;https://example.com/foo\x07main.c\x1b]8;;\x1b\\:10\n", False, 0.0, True),
        ],
        # 4. Split OSC across chunks
        [
            (b"start \x1b]0;my window ", False, 0.0, False),
            (b"title\x07done\n", False, 0.0, True),
        ],
        # 5. Interleaved stdout and stderr with split escape on stdout while stderr emits
        [
            (b"a\x1b[3", False, 0.0, False),
            (b"E", True, 0.0, False),
            (b"1mb", False, 0.0, True),
        ],
        # 6. Interleaved pending CR on stdout while stderr emits
        [
            (b"prog\r", False, 0.0, False),
            (b"warn\n", True, 0.0, False),
            (b"\nnext", False, 0.0, True),
        ],
        # 7. Malformed CSI with newline or CR inside (`\x1b[3\nX` and `\x1b[3\r1m`)
        [
            (b"\x1b[3\nX\x1b[3\r1m", False, 0.0, True),
        ],
        # 8. Truecolor colon syntax + huge number + multi-color SGR (`31;32`) + `58;5;n` underline
        [
            (b"\x1b[38:2:255:255:255;58;5;31;999999999999999999999;31;32mhi\x1b[0m", False, 0.0, True),
        ],
        # 9. DEC private mode `?25l` (must not emit color) + leading zero `031m` (must not match 31)
        [
            (b"\x1b[?31h\x1b[031m\x1b[93mwarn\n", True, 0.0, True),
        ],
        # 10. Long >60 byte SGR sequence within a single chunk
        [
            (b"\x1b[0;1;2;3;4;38;2;100;100;100;48;2;200;200;200;38;5;123;48;5;231;31mERR\n", True, 0.0, True),
        ],
        # 11. Empty chunk with dt >= 100ms followed by non-empty chunk
        [
            (b"", False, 0.25, False),
            (b"ok\n", False, 0.01, True),
        ],
        # 12. Pure ANSI reset chunk (zero body tokens) on stderr should NOT flip channel marker early
        [
            (b"out\n", False, 0.0, False),
            (b"\x1b[0m", True, 0.2, False),
            (b"more\n", False, 0.0, True),
        ],
        # 13. Opus fuzz reproducer 1: chunk ending in \r\n with flush=False followed by dt >= 100ms chunk
        [
            (b"abc\r\n", False, 0.0, False),
            (b"def", False, 0.2, True),
        ],
        # 14. Opus fuzz reproducer 2: CSI private sequence with '=' parameter byte (\x1b[=1h and split \x1b[=3)
        [
            (b"\x1b[=1hhello\x1b[=3", False, 0.0, False),
            (b"1mworld\n", False, 0.0, True),
        ],
        # 15. Opus fuzz reproducer 3: SGR sequence with >64 semicolon-separated parameters ending in 31m
        [
            (b"\x1b[" + b"0;" * 70 + b"31mX\x1b[0m\n", True, 0.0, True),
        ],
        # 16. C8 chunk-boundary-split FNV-1a digit-stripped <LINE_REPEAT> (271) across 3 chunks
        [
            (b"2026-11-11 10:01:02 [WARN] retrying conn #1\n2026-11-11 10:01:05 [WA", False, 0.0, False),
            (b"RN] retrying conn #2\n2026-11-11 10:01:09 [WARN] retry", False, 0.2, False),
            (b"ing conn #3\n", False, 0.2, True),
        ],
    ]


def _write_command_attention(f, cmd_attn, quantize_int8: bool) -> None:
    """Write CommandAttention section matching native/c/command_attention.inc.c:cmd_attn_load."""
    _write_f32(f, cmd_attn.norm.weight)
    _write_linear(f, cmd_attn.q.weight, quantize_int8)
    _write_linear(f, cmd_attn.kv.weight, quantize_int8)
    _write_f32(f, cmd_attn.q_norm.weight)
    _write_f32(f, cmd_attn.k_norm.weight)
    _write_f32(f, cmd_attn.scale.reshape(-1))
    _write_linear(f, cmd_attn.o_proj.weight, quantize_int8)


def export_cerno_file(model: CernibundusSSM, out_path: Path, quantize_int8: bool = False) -> int:
    """Serialize `CernibundusSSM` into `.cerno` binary format (v1=FP32, v2=INT8, flags=1|2)."""
    model.eval()
    version = 2 if quantize_int8 else 1
    d_model = model.d_model
    d_ff = model.layers[0].ffn.down.weight.shape[1]
    num_layers = model.num_layers
    num_cernos = len(CERNO_ORDER)
    has_cmd_attn = hasattr(model, "cmd_attn")
    flags = 1 | (2 if has_cmd_attn else 0)

    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    with tmp_path.open("wb") as f:
        header = struct.pack(
            "<8I",
            0x4E524543,  # "CERN" magic
            version,
            VOCAB_SIZE,
            d_model,
            d_ff,
            num_layers,
            num_cernos,
            flags,
        )
        f.write(header)

        # 1. Embedding table [272, 192] float32
        _write_f32(f, model.embed.weight)

        # 2. Layers 0..3
        for layer in model.layers:
            f.write(struct.pack("<I", int(layer.dilation)))
            _write_f32(f, layer.norm1.weight)
            _write_f32(f, layer.conv_weight)  # [4, 192]
            _write_f32(f, layer.conv_bias)    # [192]
            _write_linear(f, layer.rec_proj.weight, quantize_int8)  # [576, 192]
            _write_f32(f, layer.forget_bias)  # [192]
            _write_linear(f, layer.o_proj.weight, quantize_int8)    # [192, 192]
            _write_f32(f, layer.norm2.weight)
            _write_linear(f, layer.ffn.gate_up.weight, quantize_int8)  # [768, 192]
            _write_linear(f, layer.ffn.down.weight, quantize_int8)     # [192, 384]

        # 3. O1AssociativePooler
        _write_f32(f, model.pooler.norm_in.weight)
        _write_linear(f, model.pooler.gv_proj.weight, quantize_int8)   # [384, 192]
        _write_f32(f, model.pooler.retain_bias)                        # [192]
        _write_f32(f, model.pooler.mix_norm.weight)                    # [384]
        _write_linear(f, model.pooler.mix_proj.weight, quantize_int8)  # [192, 384]

        # 4. Individual Cerno heads (pre-folded fc1_w = fc1.weight * norm.weight)
        for name in CERNO_ORDER:
            cerno_seq = model.cernos.cernos[name]
            n_cls = CERNO_SPECS[name]
            f.write(struct.pack("<I", int(n_cls)))
            norm_w = cerno_seq[0].weight.detach().cpu().float()
            fc1_w = cerno_seq[1].weight.detach().cpu().float() * norm_w.unsqueeze(0)
            ones_norm = torch.ones_like(norm_w)
            _write_f32(f, ones_norm)            # RMSNorm [192] = 1.0 (already folded into fc1_w)
            _write_f32(f, fc1_w)                # Pre-folded Linear1 [48, 192]
            _write_f32(f, cerno_seq[3].weight)  # Linear2 [n_cls, 48]
            _write_f32(f, cerno_seq[3].bias)    # Linear2 bias [n_cls]

        if has_cmd_attn:
            _write_command_attention(f, model.cmd_attn, quantize_int8)

        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    return out_path.stat().st_size


@torch.no_grad()
def export_all(ckpt_path: Path) -> dict:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")

    model = CernibundusSSM()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    upgraded_sd = upgrade_state_dict_to_cernos(raw_sd)
    model.load_state_dict(upgraded_sd)
    model.eval()
    model_int8 = build_fake_quant_int8_model(model)

    out_dir = ckpt_path.parent
    fp32_path = out_dir / "cernibundus_ssm.fp32.cerno"
    int8_path = out_dir / "cernibundus_ssm.int8.cerno"

    fp32_bytes = export_cerno_file(model, fp32_path, quantize_int8=False)
    int8_bytes = export_cerno_file(model, int8_path, quantize_int8=True)

    tok = RollingStreamTokenizer(max_len=512)
    samples = generate_stream_samples(10, seed=2026, is_val=True)
    vectors = []
    vec_bin_path = out_dir / "parity_vectors.bin"

    parser_cases = build_adversarial_parser_cases()

    with vec_bin_path.open("wb") as bf:
        bf.write(struct.pack("<I", len(samples)))
        for idx, s in enumerate(samples):
            ids = tok.encode_chunks(s.chunks, trailing_silence_sec=s.trailing_silence_sec)
            t_ids = torch.tensor([ids], dtype=torch.long)
            logits_fp32 = model(t_ids)
            logits_int8 = model_int8(t_ids)
            flat_fp32: list[float] = []
            flat_int8: list[float] = []
            for name in CERNO_ORDER:
                flat_fp32.extend(float(v) for v in logits_fp32[name][0].tolist())
                flat_int8.extend(float(v) for v in logits_int8[name][0].tolist())

            bf.write(struct.pack("<2I", len(ids), int(s.cerno_state)))
            bf.write(np.array(ids, dtype=np.uint16).tobytes(order="C"))
            bf.write(np.array(flat_fp32, dtype=np.float32).tobytes(order="C"))
            bf.write(np.array(flat_int8, dtype=np.float32).tobytes(order="C"))

            vectors.append(
                {
                    "id": idx,
                    "source": s.source,
                    "token_ids": ids,
                    "true_cerno_state": s.cerno_state,
                    "logits_fp32": {
                        name: [round(float(v), 6) for v in logits_fp32[name][0].tolist()]
                        for name in CERNO_ORDER
                    },
                    "logits_int8": {
                        name: [round(float(v), 6) for v in logits_int8[name][0].tolist()]
                        for name in CERNO_ORDER
                    },
                }
            )

        # Write 15 adversarial parser differential test cases
        bf.write(struct.pack("<I", len(parser_cases)))
        for case_chunks in parser_cases:
            p = StatefulStreamParser()
            last_stderr = None
            expected_tokens: list[int] = []
            for c_idx, (raw_b, is_err, dt_s, fl) in enumerate(case_chunks):
                sc = StreamChunk(data=raw_b, is_stderr=is_err, dt_sec=dt_s)
                d_toks, last_stderr = encode_chunk_delta_tokens(
                    sc,
                    is_first=(c_idx == 0),
                    last_stderr=last_stderr,
                    parser=p,
                    flush=fl,
                )
                expected_tokens.extend(d_toks)

            bf.write(struct.pack("<I", len(case_chunks)))
            for raw_b, is_err, dt_s, fl in case_chunks:
                bf.write(struct.pack("<IIfI", len(raw_b), 1 if is_err else 0, float(dt_s * 1000.0), 1 if fl else 0))
                bf.write(raw_b)
            bf.write(struct.pack("<I", len(expected_tokens)))
            bf.write(np.array(expected_tokens, dtype=np.uint16).tobytes(order="C"))

    vec_path = out_dir / "parity_vectors.json"
    vec_path.write_text(json.dumps(vectors, indent=2) + "\n", encoding="utf-8")

    info = {
        "fp32_path": str(fp32_path),
        "fp32_bytes": fp32_bytes,
        "fp32_mb": round(fp32_bytes / (1024 * 1024), 3),
        "int8_path": str(int8_path),
        "int8_bytes": int8_bytes,
        "int8_mb": round(int8_bytes / (1024 * 1024), 3),
        "parity_vectors_bin": str(vec_bin_path),
        "num_model_parity_vectors": len(samples),
        "num_parser_differential_cases": len(parser_cases),
    }
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    import sys

    default_ckpt = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent / "runs" / "c8_clean_v1" / "ssm" / "cernibundus_ssm.pt"
    )
    export_all(default_ckpt)
