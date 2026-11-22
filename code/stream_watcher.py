#!/usr/bin/env python3
"""Cernibundus Runtime Stream Trigger / Interrupt Watcher.

Attaches a 1M–5M parameter Cernibundus trunk + cerno bank to a live stdout/stderr
stream and evaluates either:
  - Incremental O(1)-state updates (`CernibundusSSM`) as new chunks arrive, using
    non-mutating 1-token ephemeral probes for trailing silence and a bounded
    `StatefulStreamParser` for transport chunk-boundary invariance, or
  - Rolling tail buffer snapshots (`CernibundusTCN` / `CernibundusEncoder`).

Emits a structured `CernoEvent` strictly over discrete enums with signed logit
confidence margins and zero text generation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from models import CernibundusSSM, StreamState
from stream_tokenizer import (
    RollingStreamTokenizer,
    StatefulStreamParser,
    StreamChunk,
    encode_chunk_delta_tokens,
    exit_status_to_token,
    silence_dt_to_token,
)


@dataclass(frozen=True)
class CernoEvent:
    """Discrete semantic interrupt emitted by a Cernibundus stream watcher."""

    state: StreamState
    cerno_state: str
    confidence_prob: float
    logit_margin: float
    cernos: dict[str, bool | str]
    should_interrupt_agent: bool

    @property
    def cerno_server_ready(self) -> bool:
        return bool(self.cernos.get("cerno.server_ready", False))

    @property
    def cerno_outcome(self) -> str:
        return str(self.cernos.get("cerno.outcome", "IN_PROGRESS"))

    @property
    def cerno_prompt(self) -> bool:
        return bool(self.cernos.get("cerno.prompt", False))

    @property
    def cerno_hang_loop(self) -> bool:
        return bool(self.cernos.get("cerno.hang_loop", False))

    @property
    def cerno_auth_required(self) -> bool:
        return bool(self.cernos.get("cerno.auth_required", False))

    @property
    def cerno_resource_kill(self) -> str:
        return str(self.cernos.get("cerno.resource_kill", "NORMAL"))

    @property
    def cerno_git_conflict(self) -> str:
        return str(self.cernos.get("cerno.git_conflict", "NORMAL"))

    def to_tool_dict(self, use_dot_keys: bool = True) -> dict[str, object]:
        """Return a clean JSON-serializable tool payload containing BOTH `cerno.*` and `cerno_*` keys."""
        return {
            "cerno.state": self.cerno_state,
            "cerno_state": self.cerno_state,
            "confidence": self.confidence_prob,
            "logit_margin": self.logit_margin,
            "should_interrupt": self.should_interrupt_agent,
            "cerno.server_ready": self.cerno_server_ready,
            "cerno_server_ready": self.cerno_server_ready,
            "cerno.outcome": self.cerno_outcome,
            "cerno_outcome": self.cerno_outcome,
            "cerno.prompt": self.cerno_prompt,
            "cerno_prompt": self.cerno_prompt,
            "cerno.hang_loop": self.cerno_hang_loop,
            "cerno_hang_loop": self.cerno_hang_loop,
            "cerno.auth_required": self.cerno_auth_required,
            "cerno_auth_required": self.cerno_auth_required,
            "cerno.resource_kill": self.cerno_resource_kill,
            "cerno_resource_kill": self.cerno_resource_kill,
            "cerno.git_conflict": self.cerno_git_conflict,
            "cerno_git_conflict": self.cerno_git_conflict,
        }


class CernibundusWatcher:
    """Attaches a Cernibundus trunk + cernos to a stream and emits discrete semantic interrupts."""

    def __init__(
        self,
        model: torch.nn.Module,
        max_window_tokens: int = 512,
        interrupt_margin_threshold: float = 1.0,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.tokenizer = RollingStreamTokenizer(max_len=max_window_tokens)
        self.interrupt_margin_threshold = interrupt_margin_threshold
        self.chunks: deque[StreamChunk] = deque(maxlen=64)
        self.ssm_state = (
            self.model.init_state(batch_size=1, device=self.device)
            if isinstance(self.model, CernibundusSSM)
            else None
        )
        self._parser = StatefulStreamParser()
        self._has_started: bool = False
        self._has_nonempty_bytes: bool = False
        self._has_valid_ssm_state: bool = False
        self._last_stderr: bool | None = None
        self._last_logits: dict[str, torch.Tensor] | None = None

    def reset(self) -> None:
        """Reset stream buffer, parser state, and recurrent state."""
        self.chunks.clear()
        self._parser.reset()
        self._has_started = False
        self._has_nonempty_bytes = False
        self._has_valid_ssm_state = False
        self._last_stderr = None
        self._last_logits = None
        if isinstance(self.model, CernibundusSSM):
            self.ssm_state = self.model.init_state(batch_size=1, device=self.device)

    @staticmethod
    def _empty_running_event() -> CernoEvent:
        cernos: dict[str, bool | str] = {
            "cerno.server_ready": False,
            "cerno_server_ready": False,
            "cerno.outcome": "IN_PROGRESS",
            "cerno_outcome": "IN_PROGRESS",
            "cerno.prompt": False,
            "cerno_prompt": False,
            "cerno.hang_loop": False,
            "cerno_hang_loop": False,
            "cerno.auth_required": False,
            "cerno_auth_required": False,
            "cerno.resource_kill": "NORMAL",
            "cerno_resource_kill": "NORMAL",
            "cerno.git_conflict": "NORMAL",
            "cerno_git_conflict": "NORMAL",
        }
        return CernoEvent(
            state=StreamState.RUNNING,
            cerno_state="RUNNING",
            confidence_prob=1.0,
            logit_margin=10.0,
            cernos=cernos,
            should_interrupt_agent=False,
        )

    @torch.no_grad()
    def ingest(
        self,
        data: bytes | str,
        *,
        is_stderr: bool = False,
        dt_sec: float = 0.0,
        trailing_silence_sec: float = 0.0,
        incremental_ssm: bool = True,
        flush_incomplete_escape: bool = False,
    ) -> CernoEvent:
        """Ingest a new stdout/stderr chunk and evaluate discrete cerno states."""
        raw = data.encode("utf-8", errors="replace") if isinstance(data, str) else data
        if not raw and not self._has_nonempty_bytes:
            return self._empty_running_event()

        is_first = not self._has_started
        if raw:
            self._has_nonempty_bytes = True

        max_bytes = self.tokenizer.max_len * 4
        capped_raw = raw[-max_bytes:] if len(raw) > max_bytes else raw
        retained_chunk = StreamChunk(data=capped_raw, is_stderr=is_stderr, dt_sec=dt_sec)
        # Bound live_chunk at max(max_bytes, 32768) so normal OS pipe reads preserve full recurrence while multi-MB dumps stay bounded
        max_live_bytes = max(max_bytes, 32768)
        live_raw = raw[-max_live_bytes:] if len(raw) > max_live_bytes else raw
        live_chunk = StreamChunk(data=live_raw, is_stderr=is_stderr, dt_sec=dt_sec)
        self.chunks.append(retained_chunk)
        self._has_started = True

        if incremental_ssm and isinstance(self.model, CernibundusSSM):
            if not self._has_valid_ssm_state and len(self.chunks) > 1:
                self.ssm_state = self.model.init_state(batch_size=1, device=self.device)
                self._parser.reset()
                self._last_stderr = None
                for idx, prev_c in enumerate(list(self.chunks)[:-1]):
                    d_toks, self._last_stderr = encode_chunk_delta_tokens(
                        prev_c,
                        is_first=(idx == 0),
                        last_stderr=self._last_stderr,
                        parser=self._parser,
                        flush=False,
                    )
                    if d_toks:
                        ids = torch.tensor([d_toks], dtype=torch.long, device=self.device)
                        self._last_logits, self.ssm_state = self.model.forward_with_state(
                            ids, state=self.ssm_state
                        )

            delta_tokens, self._last_stderr = encode_chunk_delta_tokens(
                live_chunk,
                is_first=is_first,
                last_stderr=self._last_stderr,
                parser=self._parser,
                flush=flush_incomplete_escape,
            )
            if delta_tokens:
                ids = torch.tensor([delta_tokens], dtype=torch.long, device=self.device)
                logits_dict, self.ssm_state = self.model.forward_with_state(ids, state=self.ssm_state)
                self._last_logits = logits_dict
            elif self._last_logits is not None:
                logits_dict = self._last_logits
            else:
                return self._empty_running_event()

            self._has_valid_ssm_state = True

            tail_tok = silence_dt_to_token(trailing_silence_sec)
            if tail_tok is not None:
                probe_ids = torch.tensor([[tail_tok]], dtype=torch.long, device=self.device)
                logits_dict, _ = self.model.forward_with_state(probe_ids, state=self.ssm_state)
        else:
            self._has_valid_ssm_state = False
            token_ids = self.tokenizer.encode_chunks(
                list(self.chunks),
                trailing_silence_sec=trailing_silence_sec,
            )
            ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
            logits_dict = self.model(ids)
            self._last_logits = logits_dict

        return self._decode_logits(logits_dict)

    @torch.no_grad()
    def probe_silence(self, trailing_silence_sec: float) -> CernoEvent:
        """O(1) 1-token silence probe when a pipe has been silent for `trailing_silence_sec`."""
        if not self._has_started or not self._has_nonempty_bytes:
            return self._empty_running_event()
        if (
            isinstance(self.model, CernibundusSSM)
            and self.ssm_state is not None
            and self._has_valid_ssm_state
        ):
            tail_tok = silence_dt_to_token(trailing_silence_sec)
            if tail_tok is None and self._last_logits is not None:
                return self._decode_logits(self._last_logits)
            if tail_tok is not None:
                probe_ids = torch.tensor([[tail_tok]], dtype=torch.long, device=self.device)
                logits_dict, _ = self.model.forward_with_state(probe_ids, state=self.ssm_state)
                return self._decode_logits(logits_dict)

        token_ids = self.tokenizer.encode_chunks(
            list(self.chunks),
            trailing_silence_sec=trailing_silence_sec,
        )
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        return self._decode_logits(self.model(ids))

    @torch.no_grad()
    def finalize_exit(self, explicit_exit_code: int, trailing_silence_sec: float = 0.25) -> CernoEvent:
        """O(1) terminal evaluation when the supervised child process exits with `explicit_exit_code`."""
        exit_tok = exit_status_to_token(True, explicit_exit_code)
        if (
            isinstance(self.model, CernibundusSSM)
            and self.ssm_state is not None
            and self._has_valid_ssm_state
            and exit_tok is not None
        ):
            probe: list[int] = []
            tail_tok = silence_dt_to_token(trailing_silence_sec)
            if tail_tok is not None:
                probe.append(tail_tok)
            probe.append(exit_tok)
            probe_ids = torch.tensor([probe], dtype=torch.long, device=self.device)
            logits_dict, _ = self.model.forward_with_state(probe_ids, state=self.ssm_state)
            return self._decode_logits(logits_dict)

        token_ids = self.tokenizer.encode_chunks(
            list(self.chunks),
            trailing_silence_sec=trailing_silence_sec,
            has_exit_code=True,
            explicit_exit_code=explicit_exit_code,
        )
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        return self._decode_logits(self.model(ids))

    def _decode_logits(self, logits_dict: dict[str, torch.Tensor]) -> CernoEvent:
        state_logits = logits_dict["cerno_state"][0].float()
        probs = torch.softmax(state_logits, dim=-1)
        top2_vals, top2_idx = state_logits.topk(2, dim=-1)
        pred_idx = int(top2_idx[0].item())
        margin = float((top2_vals[0] - top2_vals[1]).item())
        conf = float(probs[pred_idx].item())
        state = StreamState(pred_idx)

        outcome_idx = int(logits_dict["cerno_outcome"][0].argmax(dim=-1).item())
        outcome_map = {0: "IN_PROGRESS", 1: "PASS", 2: "FAIL"}
        srv_ready = bool(logits_dict["cerno_server_ready"][0].argmax(dim=-1).item() == 1)
        outcome_str = outcome_map[outcome_idx]
        prompt_blocked = bool(logits_dict["cerno_prompt"][0].argmax(dim=-1).item() == 1)
        hang_loop = bool(logits_dict["cerno_hang_loop"][0].argmax(dim=-1).item() == 1)
        auth_req = bool(
            logits_dict["cerno_auth_required"][0].argmax(dim=-1).item() == 1
            if "cerno_auth_required" in logits_dict
            else False
        )
        rk_map = {0: "NORMAL", 1: "OOM_KILLED", 2: "DISK_FULL"}
        rk_idx = (
            int(logits_dict["cerno_resource_kill"][0].argmax(dim=-1).item())
            if "cerno_resource_kill" in logits_dict
            else 0
        )
        gc_map = {0: "NORMAL", 1: "MERGE_CONFLICT", 2: "REJECTED_OR_LOCK"}
        gc_idx = (
            int(logits_dict["cerno_git_conflict"][0].argmax(dim=-1).item())
            if "cerno_git_conflict" in logits_dict
            else 0
        )

        cernos: dict[str, bool | str] = {
            "cerno.server_ready": srv_ready,
            "cerno_server_ready": srv_ready,
            "cerno.outcome": outcome_str,
            "cerno_outcome": outcome_str,
            "cerno.prompt": prompt_blocked,
            "cerno_prompt": prompt_blocked,
            "cerno.hang_loop": hang_loop,
            "cerno_hang_loop": hang_loop,
            "cerno.auth_required": auth_req,
            "cerno_auth_required": auth_req,
            "cerno.resource_kill": rk_map.get(rk_idx, "NORMAL"),
            "cerno_resource_kill": rk_map.get(rk_idx, "NORMAL"),
            "cerno.git_conflict": gc_map.get(gc_idx, "NORMAL"),
            "cerno_git_conflict": gc_map.get(gc_idx, "NORMAL"),
        }

        should_interrupt = (
            state in (StreamState.SUCCEEDED, StreamState.FAILED, StreamState.NEEDS_INPUT, StreamState.STUCK_LOOP)
            and margin >= self.interrupt_margin_threshold
        )

        return CernoEvent(
            state=state,
            cerno_state=state.name,
            confidence_prob=round(conf, 4),
            logit_margin=round(margin, 4),
            cernos=cernos,
            should_interrupt_agent=should_interrupt,
        )
