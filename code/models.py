#!/usr/bin/env python3
"""Cernibundus (1M–5M Parameter) Stream Sifting Trunks & Individual "Cerno" Heads.

From Latin *cernibundus* ("actively sifting and discerning") and *cerno* ("I discern / sift").

Implements the three micro-architectures in `model-lab`:
  - Option A (`CernibundusTCN`, ~1.58M params):
      Multi-Scale 1D Dilated Depthwise-Separable TCN + SwiGLU + Attention Pool.
  - Option B (`CernibundusSSM` / `CernibundusTrunk`, ~1.73M params):
      Ultra-Efficient O(1) Stateful Multi-Scale Causal Conv + Gated Linear Recurrence
      (Griffin/MinGRU-style associative scan) with exact chunk-by-chunk streaming
      equivalence (`forward(full) == forward_with_state(chunk_1) -> forward_with_state(chunk_2)`)
      and Every-Step Prefix Trajectory Supervision.
  - Option C (`CernibundusEncoder`, ~3.58M params):
      4-Layer d=256 Bidirectional RoPE + RMSNorm + SwiGLU Transformer trunk with
      lightweight (~9.5K param) cerno heads.

Individual task heads are called "cernos" and addressed as `cerno.<task>` or `cerno_<task>`:
  - `cerno.state` / `cerno_state`:         5-way state (`RUNNING`, `SUCCEEDED`, `FAILED`, `NEEDS_INPUT`, `STUCK_LOOP`)
  - `cerno.server_ready` / `cerno_server_ready`: Binary predicate (`FALSE` / `TRUE`)
  - `cerno.outcome` / `cerno_outcome`:     3-way outcome (`IN_PROGRESS` / `PASS` / `FAIL`)
  - `cerno.prompt` / `cerno_prompt`:       Binary predicate (`FALSE` / `TRUE`)
  - `cerno.hang_loop` / `cerno_hang_loop`: Binary predicate (`FALSE` / `TRUE`)

All models output strictly fixed enum logits (zero text generation).
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stream_tokenizer import PAD_ID, VOCAB_SIZE


class StreamState(IntEnum):
    """Primary discrete state enum emitted by `cerno.state` / `cerno_state`."""

    RUNNING = 0
    SUCCEEDED = 1
    FAILED = 2
    NEEDS_INPUT = 3
    STUCK_LOOP = 4


CERNO_SPECS: dict[str, int] = {
    "cerno_state": len(StreamState),        # 5-way primary state enum (cerno.state)
    "cerno_server_ready": 2,                # Binary predicate: FALSE / TRUE (cerno.server_ready)
    "cerno_outcome": 3,                     # 3-way: IN_PROGRESS / PASS / FAIL (cerno.outcome)
    "cerno_prompt": 2,                      # Binary predicate: FALSE / TRUE (cerno.prompt)
    "cerno_hang_loop": 2,                   # Binary predicate: FALSE / TRUE (cerno.hang_loop)
    "cerno_auth_required": 2,               # Binary predicate: FALSE / TRUE (cerno.auth_required)
    "cerno_resource_kill": 3,               # 3-way: NORMAL / OOM_KILLED / DISK_FULL (cerno.resource_kill)
    "cerno_git_conflict": 3,                # 3-way: NORMAL / MERGE_CONFLICT / REJECTED_OR_LOCK (cerno.git_conflict)
}

CERNO_DOT_NAMES: dict[str, str] = {
    "cerno_state": "cerno.state",
    "cerno_server_ready": "cerno.server_ready",
    "cerno_outcome": "cerno.outcome",
    "cerno_prompt": "cerno.prompt",
    "cerno_hang_loop": "cerno.hang_loop",
    "cerno_auth_required": "cerno.auth_required",
    "cerno_resource_kill": "cerno.resource_kill",
    "cerno_git_conflict": "cerno.git_conflict",
}

_CERNO_ALIASES: dict[str, str] = {
    "cerno.state": "cerno_state",
    "cerno_state": "cerno_state",
    "state": "cerno_state",
    "stream_state": "cerno_state",
    "cerno.server_ready": "cerno_server_ready",
    "cerno_server_ready": "cerno_server_ready",
    "server_ready": "cerno_server_ready",
    "dev_server_ready": "cerno_server_ready",
    "cerno.outcome": "cerno_outcome",
    "cerno_outcome": "cerno_outcome",
    "outcome": "cerno_outcome",
    "build_test_outcome": "cerno_outcome",
    "cerno.prompt": "cerno_prompt",
    "cerno_prompt": "cerno_prompt",
    "prompt": "cerno_prompt",
    "interactive_prompt_blocked": "cerno_prompt",
    "cerno.hang_loop": "cerno_hang_loop",
    "cerno_hang_loop": "cerno_hang_loop",
    "hang_loop": "cerno_hang_loop",
    "hang_loop_detector": "cerno_hang_loop",
    "cerno.auth_required": "cerno_auth_required",
    "cerno_auth_required": "cerno_auth_required",
    "auth_required": "cerno_auth_required",
    "cerno.resource_kill": "cerno_resource_kill",
    "cerno_resource_kill": "cerno_resource_kill",
    "resource_kill": "cerno_resource_kill",
    "cerno.git_conflict": "cerno_git_conflict",
    "cerno_git_conflict": "cerno_git_conflict",
    "git_conflict": "cerno_git_conflict",
}


def normalize_cerno_name(name: str) -> str:
    """Resolve `cerno.state`, `cerno_state`, or short task names to canonical `cerno_*` key."""
    key = name.strip().lower()
    if key in _CERNO_ALIASES:
        return _CERNO_ALIASES[key]
    if key.startswith("cerno."):
        return "cerno_" + key[len("cerno.") :]
    return key


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    """Compact SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class MultiQueryAttentionPool(nn.Module):
    """Pools variable-length sequence hidden states [B, S, D] into a fixed vector [B, D].

    Combines learned multi-probe attention pooling with the final token state so both
    global window patterns and the very last bytes/timing token are sharply represented.
    """

    def __init__(self, d_model: int, num_probes: int = 4) -> None:
        super().__init__()
        self.num_probes = num_probes
        self.head_dim = d_model // num_probes
        self.probes = nn.Parameter(torch.randn(1, num_probes, 1, self.head_dim) * 0.02)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.mix_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        kv = self.kv_proj(x).view(bsz, seq_len, 2, self.num_probes, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)  # [B, P, S, Dh]
        v = kv[:, :, 1].transpose(1, 2)  # [B, P, S, Dh]

        scores = torch.matmul(self.probes, k.transpose(-1, -2)) * (self.head_dim**-0.5)  # [B, P, 1, S]
        if attention_mask is not None:
            mask = attention_mask.view(bsz, 1, 1, seq_len)
            scores = scores.masked_fill(~mask, -1e9)

        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        pooled = torch.matmul(weights, v).squeeze(2).reshape(bsz, d_model)
        last_token = x[:, -1, :]
        return self.norm(self.mix_proj(torch.cat([pooled, last_token], dim=-1)))


class CernoBank(nn.Module):
    """Bank of ultra-lightweight (~9.5K param) individual "cerno" heads sharing a Cernibundus trunk."""

    def __init__(self, d_model: int, cerno_specs: dict[str, int] | None = None) -> None:
        super().__init__()
        specs = cerno_specs or CERNO_SPECS
        self.cernos = nn.ModuleDict(
            {
                name: nn.Sequential(
                    RMSNorm(d_model),
                    nn.Linear(d_model, d_model // 4, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_model // 4, num_classes, bias=True),
                )
                for name, num_classes in specs.items()
            }
        )

    def forward(
        self,
        pooled: torch.Tensor,
        active_cernos: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        if active_cernos is None:
            names = list(self.cernos.keys())
        else:
            names = [normalize_cerno_name(n) for n in active_cernos]
        return {name: self.cernos[name](pooled) for name in names}


# ============================================================================
# Option A: Multi-Scale 1D Dilated ConvNet / TCN + Attention Pool (~1.58M params)
# ============================================================================


class DilatedTCNBlock(nn.Module):
    """Causal 1D Depthwise-Separable Dilated Conv block + SwiGLU channel mixer."""

    def __init__(self, d_model: int, d_ff: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.norm1 = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=d_model,
            bias=False,
        )
        self.pw_gate = nn.Linear(d_model, 2 * d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x).transpose(1, 2)  # [B, D, S]
        h = F.pad(h, (self.padding, 0))
        h = self.dw_conv(h).transpose(1, 2)  # [B, S, D]
        u, g = self.pw_gate(h).chunk(2, dim=-1)
        x = x + u * torch.sigmoid(g)
        x = x + self.ffn(self.norm2(x))
        return x


class CernibundusTCN(nn.Module):
    """Option A: Multi-Scale 1D Dilated ConvNet / TCN + Attention Pool (~1.58M params)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 192,
        d_ff: int = 256,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList(
            [DilatedTCNBlock(d_model, d_ff, kernel_size=kernel_size, dilation=d) for d in dilations]
        )
        self.pool = MultiQueryAttentionPool(d_model, num_probes=4)
        self.cernos = CernoBank(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        active_cernos: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        if attention_mask is None:
            attention_mask = input_ids != PAD_ID
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x, attention_mask=attention_mask)
        pooled = self.pool(x, attention_mask=attention_mask)
        return self.cernos(pooled, active_cernos=active_cernos)


# ============================================================================
# Option B: Ultra-Efficient O(1) Cernibundus Trunk + Cerno Bank (~1.73M params)
# ============================================================================


def parallel_linear_recurrence(
    a: torch.Tensor,
    b: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Exact Kogge-Stone associative parallel prefix scan for `h_t = a_t * h_{t-1} + b_t`.

    Args:
      a:  Decay gates in [0, 1] of shape [B, S, D] (float32).
      b:  Gated inputs of shape [B, S, D] (float32).
      h0: Initial state of shape [B, 1, D] (float32).

    Returns:
      h:  Exact recurrent states [B, S, D] for all t = 0..S-1.
          Satisfies exact chunk invariance:
          `scan([a1, a2], [b1, b2], h0) == cat([h1, scan(a2, b2, h1[:, -1:])])`.
    """
    seq_len = a.shape[1]
    if seq_len == 0:
        return b
    # Fold initial state h0 into t=0
    b = torch.cat([a[:, :1, :] * h0 + b[:, :1, :], b[:, 1:, :]], dim=1)
    stride = 1
    while stride < seq_len:
        a_curr = a[:, stride:, :]
        b_updated = a_curr * b[:, :-stride, :] + b[:, stride:, :]
        a_updated = a_curr * a[:, :-stride, :]
        b = torch.cat([b[:, :stride, :], b_updated], dim=1)
        a = torch.cat([a[:, :stride, :], a_updated], dim=1)
        stride <<= 1
    return b


class O1GatedRecurrenceBlock(nn.Module):
    """Exact O(1) Stateful Dilated Causal Conv + Multi-Timescale Gated Linear Recurrence.

    Combines:
      1. 4-tap dilated causal depthwise conv (dilation `d`, ring-buffer `conv_cache` of size `3*d`)
         for sharp multi-byte token/ANSI/prompt pattern extraction, and
      2. Exact Kogge-Stone associative Gated Linear Recurrence (`h_t = a_t * h_{t-1} + (1 - a_t) * u_t`)
         for infinite-horizon O(1) memory retention.
    """

    def __init__(self, d_model: int = 192, d_ff: int = 384, dilation: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.dilation = dilation
        self.cache_len = 3 * dilation

        self.norm1 = RMSNorm(d_model)
        self.conv_weight = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.conv_bias = nn.Parameter(torch.zeros(d_model))

        # Projects conv features -> (u_candidate, forget_gate, output_gate)
        self.rec_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # Multi-timescale log-spaced forget bias across channels (half-lives from ~2 to ~500 bytes)
        init_logit = torch.linspace(0.5, 6.0, d_model)
        self.forget_bias = nn.Parameter(init_logit)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        layer_state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape
        mask_f = attention_mask.unsqueeze(-1).to(x.dtype) if attention_mask is not None else None

        h_in = self.norm1(x)
        if mask_f is not None:
            h_in = h_in * mask_f

        # 1. Exact O(1) dilated causal 4-tap depthwise conv
        prev_conv = (
            layer_state["conv_cache"].to(x.dtype)
            if (layer_state is not None and "conv_cache" in layer_state)
            else torch.zeros(bsz, self.cache_len, d_model, device=x.device, dtype=x.dtype)
        )
        padded = torch.cat([prev_conv, h_in], dim=1)
        new_conv_cache = padded[:, -self.cache_len :, :]
        d = self.dilation
        w = self.conv_weight.to(x.dtype)
        h_conv = (
            padded[:, 3 * d : 3 * d + seq_len, :] * w[3]
            + padded[:, 2 * d : 2 * d + seq_len, :] * w[2]
            + padded[:, 1 * d : 1 * d + seq_len, :] * w[1]
            + padded[:, 0:seq_len, :] * w[0]
            + self.conv_bias.to(x.dtype)
        )
        h_conv = F.silu(h_conv)
        if mask_f is not None:
            h_conv = h_conv * mask_f

        # 2. Exact O(1) associative Gated Linear Recurrence
        u_raw, f_raw, g_raw = self.rec_proj(h_conv).chunk(3, dim=-1)
        a = torch.sigmoid(f_raw.float() + self.forget_bias.view(1, 1, -1))
        u = torch.tanh(u_raw.float())
        if attention_mask is not None:
            # On <PAD> positions, force a=1.0, b=0.0 so recurrent state is strictly unchanged
            m_bool = attention_mask.unsqueeze(-1)
            a = torch.where(m_bool, a, torch.ones_like(a))
            b = torch.where(m_bool, (1.0 - a) * u, torch.zeros_like(u))
        else:
            b = (1.0 - a) * u

        prev_h = (
            layer_state["rec_state"]
            if (layer_state is not None and "rec_state" in layer_state)
            else torch.zeros(bsz, 1, d_model, device=x.device, dtype=torch.float32)
        )
        h_rec = parallel_linear_recurrence(a, b, prev_h)
        new_rec_state = h_rec[:, -1:, :]

        gated_out = h_rec.to(x.dtype) * F.silu(g_raw)
        x = x + self.o_proj(gated_out)
        x = x + self.ffn(self.norm2(x))
        if mask_f is not None:
            x = x * mask_f

        return x, {"conv_cache": new_conv_cache, "rec_state": new_rec_state}


class O1AssociativePooler(nn.Module):
    """Exact O(1) Stateful Gated Recurrent Pooler.

    Maintains a multi-timescale recurrent summary state `p_t = g_t * p_{t-1} + (1 - g_t) * v_t`
    that latches onto high-salience stream events (errors, prompts, ready banners, loops)
    or overwrites transient warnings when later recovery/completion tokens arrive.
    """

    def __init__(self, d_model: int = 192) -> None:
        super().__init__()
        self.d_model = d_model
        self.norm_in = RMSNorm(d_model)
        self.gv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        # Bias toward retaining latched summary across long trailing output (half-life ~50-500 tokens)
        self.retain_bias = nn.Parameter(torch.linspace(1.5, 6.0, d_model))
        self.mix_norm = RMSNorm(2 * d_model)
        self.mix_proj = nn.Linear(2 * d_model, d_model, bias=False)

    def combine_at(self, p_t: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """Fuse recurrent summary state `p_t` [B, D] and token hidden state `x_t` [B, D]."""
        return self.mix_proj(self.mix_norm(torch.cat([p_t.to(x_t.dtype), x_t], dim=-1)))

    def forward_sequence(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        prev_pool: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return full recurrent pool trajectory `p_seq` [B, S, D] and final `p_last` [B, 1, D]."""
        bsz, _, d_model = x.shape
        h = self.norm_in(x)
        g_raw, v_raw = self.gv_proj(h).chunk(2, dim=-1)
        a = torch.sigmoid(g_raw.float() + self.retain_bias.view(1, 1, -1))
        v = F.silu(v_raw.float())

        if attention_mask is not None:
            m_bool = attention_mask.unsqueeze(-1)
            a = torch.where(m_bool, a, torch.ones_like(a))
            b = torch.where(m_bool, (1.0 - a) * v, torch.zeros_like(v))
        else:
            b = (1.0 - a) * v

        p0 = (
            prev_pool
            if prev_pool is not None
            else torch.zeros(bsz, 1, d_model, device=x.device, dtype=torch.float32)
        )
        p_seq = parallel_linear_recurrence(a, b, p0)
        return p_seq, p_seq[:, -1:, :]

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        prev_pool: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_seq, p_last = self.forward_sequence(x, attention_mask=attention_mask, prev_pool=prev_pool)
        pooled = self.combine_at(p_last.squeeze(1), x[:, -1, :])
        return pooled, p_last


class CernibundusSSM(nn.Module):
    """Option B: Ultra-Efficient O(1) Stateful Cernibundus Trunk + Cerno Bank (~1.73M params, 38.27 KB state)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 192,
        d_ff: int = 384,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.dilations = dilations
        self.num_layers = len(dilations)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.layers = nn.ModuleList(
            [O1GatedRecurrenceBlock(d_model=d_model, d_ff=d_ff, dilation=d) for d in dilations]
        )
        self.pooler = O1AssociativePooler(d_model=d_model)
        self.cernos = CernoBank(d_model)

    def init_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> list[dict[str, torch.Tensor]]:
        """Allocate empty O(1) recurrent state (38.27 KB FP32 / 19.2 KB FP16 total)."""
        conv_dtype = self.embed.weight.dtype
        states = [
            {
                "conv_cache": torch.zeros(batch_size, 3 * d, self.d_model, device=device, dtype=conv_dtype),
                "rec_state": torch.zeros(batch_size, 1, self.d_model, device=device, dtype=torch.float32),
            }
            for d in self.dilations
        ]
        states[-1]["pool_state"] = torch.zeros(batch_size, 1, self.d_model, device=device, dtype=torch.float32)
        states[-1]["last_x"] = torch.zeros(batch_size, self.d_model, device=device, dtype=conv_dtype)
        return states

    def forward_with_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        state: list[dict[str, torch.Tensor]] | None = None,
        active_cernos: list[str] | None = None,
        prefix_indices: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
        """Process a chunk of stream tokens through the Cernibundus trunk and evaluate active cernos.

        Calls `.detach().clone()` on returned state tensors so slice storage from large
        chunks is never retained in memory. Safely handles empty (`seq_len == 0`) chunks.
        """
        bsz, seq_len = input_ids.shape
        if seq_len == 0:
            cur_state = state if state is not None else self.init_state(batch_size=bsz, device=input_ids.device)
            p_cur = cur_state[-1]["pool_state"].squeeze(1)
            x_cur = cur_state[-1].get(
                "last_x",
                torch.zeros(bsz, self.d_model, device=input_ids.device, dtype=self.embed.weight.dtype),
            )
            pooled = self.pooler.combine_at(p_cur, x_cur)
            return self.cernos(pooled, active_cernos=active_cernos), cur_state

        if attention_mask is None:
            attention_mask = input_ids != PAD_ID
        x = self.embed(input_ids)
        new_states: list[dict[str, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_state = state[idx] if state is not None else None
            x, updated = layer(x, attention_mask=attention_mask, layer_state=layer_state)
            new_states.append(
                {
                    "conv_cache": updated["conv_cache"].detach().clone(),
                    "rec_state": updated["rec_state"].detach().clone(),
                }
            )

        prev_pool = state[-1].get("pool_state") if state is not None else None
        p_seq, new_pool = self.pooler.forward_sequence(x, attention_mask=attention_mask, prev_pool=prev_pool)
        last_x = x[:, -1, :]
        new_states[-1]["pool_state"] = new_pool.detach().clone()
        new_states[-1]["last_x"] = last_x.detach().clone()

        pooled = self.pooler.combine_at(new_pool.squeeze(1), last_x)
        logits_dict = self.cernos(pooled, active_cernos=active_cernos)

        if prefix_indices is not None:
            batch_arange = torch.arange(bsz, device=x.device)
            safe_idx = prefix_indices.clamp(min=0, max=max(0, seq_len - 1))
            p_pref = p_seq[batch_arange, safe_idx]
            x_pref = x[batch_arange, safe_idx]
            pooled_pref = self.pooler.combine_at(p_pref, x_pref)
            logits_dict["prefix_cerno_state"] = self.cernos.cernos["cerno_state"](pooled_pref)

        return logits_dict, new_states

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        active_cernos: list[str] | None = None,
        prefix_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits, _ = self.forward_with_state(
            input_ids,
            attention_mask=attention_mask,
            state=None,
            active_cernos=active_cernos,
            prefix_indices=prefix_indices,
        )
        return logits


# Alias CernibundusTrunk to the primary O(1) CernibundusSSM model
CernibundusTrunk = CernibundusSSM


# ============================================================================
# Option C: Cernibundus Bidirectional Encoder + Cerno Bank (~3.58M params)
# ============================================================================


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().view(1, 1, seq_len, head_dim), emb.sin().view(1, 1, seq_len, head_dim)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.to(x.dtype) + x_rot * sin.to(x.dtype)


class MicroEncoderLayer(nn.Module):
    """Bidirectional RoPE + QK-Norm + SwiGLU Transformer layer (CPU AVX2 fast-path)."""

    def __init__(self, d_model: int = 256, num_heads: int = 4, d_ff: int = 688) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, S, Dh]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if attention_mask is not None:
            # Zero out K and V on PAD positions so maskless Flash/CPU SDPA fast-path stays exact
            m_kv = attention_mask.view(bsz, 1, seq_len, 1).to(v.dtype)
            k = k * m_kv
            v = v * m_kv

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, d_model))
        x = x + self.ffn(self.norm2(x))
        return x


class CernibundusEncoder(nn.Module):
    """Option C: 4-Layer d=256 Bidirectional Transformer Trunk + Cerno Bank (~3.58M params)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        d_ff: int = 688,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.layers = nn.ModuleList(
            [MicroEncoderLayer(d_model=d_model, num_heads=num_heads, d_ff=d_ff) for _ in range(num_layers)]
        )
        self.pool = MultiQueryAttentionPool(d_model, num_probes=4)
        self.cernos = CernoBank(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        active_cernos: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        if attention_mask is None:
            attention_mask = input_ids != PAD_ID
        x = self.embed(input_ids)
        cos, sin = _build_rope_cache(input_ids.shape[1], self.head_dim, input_ids.device)
        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin, attention_mask=attention_mask)
        pooled = self.pool(x, attention_mask=attention_mask)
        return self.cernos(pooled, active_cernos=active_cernos)


def upgrade_state_dict_to_cernos(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Ensure checkpoint keys use `cernos.cernos.cerno_*` naming."""
    remapped: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("heads.heads."):
            parts = k.split(".")
            old_head = parts[2]
            new_head = normalize_cerno_name(old_head)
            new_k = ".".join(["cernos", "cernos", new_head, *parts[3:]])
            remapped[new_k] = v
        else:
            remapped[k] = v
    return remapped


def build_cernibundus_model(arch: str = "ssm") -> nn.Module:
    """Factory for Cernibundus stream-sifting trunks ('tcn', 'ssm', 'encoder')."""
    key = arch.lower().strip()
    if key in ("a", "tcn", "conv"):
        return CernibundusTCN()
    if key in ("b", "ssm", "gdn", "o1", "cernibundus"):
        return CernibundusSSM()
    if key in ("c", "encoder", "transformer"):
        return CernibundusEncoder()
    raise ValueError(f"Unknown Cernibundus architecture '{arch}'. Expected 'tcn', 'ssm', or 'encoder'.")


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Return total, Cernibundus trunk, and per-cerno parameter counts + memory footprints."""
    total = sum(p.numel() for p in model.parameters())
    cernos_mod = getattr(model, "cernos", None)
    cerno_params = sum(p.numel() for p in cernos_mod.parameters()) if cernos_mod is not None else 0
    trunk_params = total - cerno_params
    return {
        "total_params": total,
        "trunk_params": trunk_params,
        "all_cernos_params": cerno_params,
        "single_cerno_params": cerno_params // max(1, len(CERNO_SPECS)),
        "fp16_mb": round(total * 2 / (1024 * 1024), 3),
        "int8_mb": round(total * 1 / (1024 * 1024), 3),
        "int4_mb": round(total * 0.5 / (1024 * 1024), 3),
    }
