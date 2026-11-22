#!/usr/bin/env python3
"""Train-Only Per-Class Loss Balancing & Multi-Cerno Loss Computation for Cernibundus.

Extracted into a dedicated loss-domain module so `train_and_benchmark.py` and all touched
files remain strictly `<= 500` LOC.

Implements:
- `HEAD_SCALAR_WEIGHTS` and `PREFIX_RUNNING_SCALAR_WEIGHT`: canonical head scalars (`1.0` for
  `cerno_state`, `cerno_server_ready`, `cerno_outcome`, `cerno_prompt`, `cerno_hang_loop`;
  `1.25` for `cerno_auth_required`, `cerno_resource_kill`, `cerno_git_conflict`; `0.50` for
  `prefix_cerno_state`).
- `compute_train_class_balance_report(train_ds)`: computes effective class mass
  `M_hc = sum(train obs_window_weight for class c)` and exact inverse-mass class weight
  `W_hc = M_h / (K_h * M_hc)` for each of the 8 heads over `train_ds.records` (in scale mode,
  `WeightedScaleStreamDataset`) or `train_ds.samples` (in `CernibundusStreamDataset`). Fails
  loud (`ValueError`) if any required class `0..K_h-1` has zero count or `M_hc <= 0`, without
  silent capping or holdout fitting.
- `build_class_weight_tensors(balance_report, device)`: materializes `torch.float32` per-head
  weight tensors `[W_{h,0}, ..., W_{h,K_h-1}]` on `device`.
- `compute_multicerno_loss(logits_dict, batch, class_weight_tensors=None)`: computes weighted
  cross-entropy across all 8 heads and `prefix_cerno_state`. When `class_weight_tensors` is
  `None` (default), behavior is identical to unweighted within-head cross-entropy. When
  `class_weight_tensors` is provided (opt-in `--class-balance`), multiplies each example's
  cross-entropy by `W_{h, y_i}` while preserving `obs_window_weight = 1/k` and its
  denominator `sum(obs_w).clamp_min(1e-6)`, the head scalars (`1.0` / `1.25`), and prefix
  `0.50` scalar.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from models import CERNO_SPECS

HEAD_SCALAR_WEIGHTS: dict[str, float] = {
    "cerno_state": 1.0,
    "cerno_server_ready": 1.0,
    "cerno_outcome": 1.0,
    "cerno_prompt": 1.0,
    "cerno_hang_loop": 1.0,
    "cerno_auth_required": 1.25,
    "cerno_resource_kill": 1.25,
    "cerno_git_conflict": 1.25,
}
PREFIX_RUNNING_SCALAR_WEIGHT: float = 0.50
CLASS_BALANCE_FORMULA: str = (
    "M_hc = sum_{i: y_{i,h} == c} obs_window_weight_i; "
    "M_h = sum_{c=0..K_h-1} M_hc; "
    "W_hc = M_h / (K_h * M_hc)"
)
TEMPERED_BALANCE_FORMULA: str = (
    "M_hc = sum_{i: y_{i,h} == c} (obs_window_weight_i * sampler_mult_i); "
    "M_{h,max} = max_c M_hc; "
    "W_hc = min(max_class_weight, (M_{h,max} / M_hc) ** power)"
)


def _get_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _count_head_classes_and_masses(
    train_ds: Any,
    row_multipliers: np.ndarray | None = None,
) -> tuple[int, dict[str, tuple[dict[int, int], dict[int, float]]]]:
    """Compute exact per-head `(class_counts, class_masses)` for either columnar or list datasets."""
    if getattr(train_ds, "is_compact_columnar", False):
        n_samples = len(train_ds)
        if n_samples <= 0:
            raise ValueError("Cannot compute class-balance weights on an empty training dataset")
        obs_w = np.asarray(train_ds.obs_window_weight, dtype=np.float64)
        if bool((obs_w <= 0.0).any()):
            raise ValueError("Non-positive obs_window_weight detected in compact dataset")
        eff_w = obs_w if row_multipliers is None else (obs_w * np.asarray(row_multipliers, dtype=np.float64))
        out_col: dict[str, tuple[dict[int, int], dict[int, float]]] = {}
        for head_name, k_h in CERNO_SPECS.items():
            arr = np.asarray(train_ds.head_targets[head_name], dtype=np.int64)
            if bool(((arr < 0) | (arr >= k_h)).any()):
                raise ValueError(f"Out-of-range label in compact dataset for head {head_name!r}")
            cnts = np.bincount(arr, minlength=k_h)
            masses = np.bincount(arr, weights=eff_w, minlength=k_h)
            out_col[head_name] = (
                {c: int(cnts[c]) for c in range(k_h)},
                {c: float(masses[c]) for c in range(k_h)},
            )
        return n_samples, out_col

    items = getattr(train_ds, "records", None)
    if items is None:
        items = getattr(train_ds, "samples", None)
    if not items:
        raise ValueError("Cannot compute class-balance weights on an empty training dataset")

    n_samples = len(items)
    out_lst: dict[str, tuple[dict[int, int], dict[int, float]]] = {}
    for head_name, k_h in CERNO_SPECS.items():
        class_counts: dict[int, int] = {c: 0 for c in range(k_h)}
        class_masses: dict[int, float] = {c: 0.0 for c in range(k_h)}
        for idx, it in enumerate(items):
            raw_c = _get_field(it, head_name)
            if raw_c is None:
                raise ValueError(f"Missing label {head_name!r} on training item")
            c_val = int(raw_c)
            if c_val < 0 or c_val >= k_h:
                raise ValueError(
                    f"Out-of-range class label {c_val} for head {head_name!r} (expected 0..{k_h - 1})"
                )
            w_obs = float(_get_field(it, "obs_window_weight", 1.0))
            if w_obs <= 0.0:
                rid = _get_field(it, "record_id", "")
                raise ValueError(f"Non-positive obs_window_weight={w_obs} on sample {rid!r}")
            mult = 1.0 if row_multipliers is None else float(row_multipliers[idx])
            class_counts[c_val] += 1
            class_masses[c_val] += w_obs * mult
        out_lst[head_name] = (class_counts, class_masses)
    return n_samples, out_lst


def compute_train_class_balance_report(
    train_ds: Any,
    *,
    mode: str = "inverse_mass",
    power: float = 0.5,
    max_class_weight: float = 64.0,
    row_multipliers: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-head class counts, effective `1/k` masses `M_hc`, and weights `W_hc`.

    Modes:
    - `inverse_mass` (default): exact `W_hc = M_h / (K_h * M_hc)`.
    - `tempered` (Stage 8): `W_hc = min(max_class_weight, (M_{h,max} / M_hc) ** power)`.
    """
    if mode not in ("inverse_mass", "tempered"):
        raise ValueError(f"Unsupported class balance mode={mode!r}")
    n_samples, stats_map = _count_head_classes_and_masses(train_ds, row_multipliers=row_multipliers)
    per_head_accounting: dict[str, Any] = {}

    for head_name, k_h in CERNO_SPECS.items():
        if head_name not in HEAD_SCALAR_WEIGHTS:
            raise ValueError(f"Missing head scalar weight for head {head_name!r}")
        class_counts, class_masses = stats_map[head_name]
        missing_classes = [c for c in range(k_h) if class_counts[c] <= 0 or class_masses[c] <= 0.0]
        if missing_classes:
            raise ValueError(
                f"Required class(es) {missing_classes} missing or zero-mass in training split for head {head_name!r}: "
                f"counts={class_counts}, masses={class_masses}"
            )

        m_h = float(sum(class_masses.values()))
        if mode == "inverse_mass":
            class_weights = {c: float(m_h / (float(k_h) * class_masses[c])) for c in range(k_h)}
        else:
            m_max = float(max(class_masses.values()))
            class_weights = {
                c: float(min(float(max_class_weight), (m_max / class_masses[c]) ** float(power)))
                for c in range(k_h)
            }
        balanced_mass_check = {c: round(class_masses[c] * class_weights[c], 6) for c in range(k_h)}

        per_head_accounting[head_name] = {
            "num_classes_K_h": int(k_h),
            "head_scalar_weight": float(HEAD_SCALAR_WEIGHTS[head_name]),
            "total_effective_mass_M_h": round(m_h, 6),
            "class_window_counts": {str(c): int(class_counts[c]) for c in range(k_h)},
            "effective_class_mass_M_hc": {str(c): round(class_masses[c], 6) for c in range(k_h)},
            "class_weights_W_hc": {str(c): round(class_weights[c], 8) for c in range(k_h)},
            "class_weights_vector": [class_weights[c] for c in range(k_h)],
            "balanced_class_mass_M_hc_times_W_hc": {
                str(c): balanced_mass_check[c] for c in range(k_h)
            },
        }

    canonical_payload = json.dumps(per_head_accounting, sort_keys=True).encode("utf-8")
    weights_sha256 = hashlib.sha256(canonical_payload).hexdigest()
    rep: dict[str, Any] = {
        "enabled": True,
        "mode": mode,
        "formula": CLASS_BALANCE_FORMULA if mode == "inverse_mass" else TEMPERED_BALANCE_FORMULA,
        "train_rows_counted": int(n_samples),
        "head_scalar_weights": dict(HEAD_SCALAR_WEIGHTS),
        "prefix_running_scalar_weight": float(PREFIX_RUNNING_SCALAR_WEIGHT),
        "weights_table_sha256": weights_sha256,
        "per_head": per_head_accounting,
    }
    if mode == "tempered":
        rep["temper_power"] = float(power)
        rep["max_class_weight"] = float(max_class_weight)
        rep["sampler_multipliers_applied"] = bool(row_multipliers is not None)
    return rep


def build_class_weight_tensors(
    balance_report: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert `compute_train_class_balance_report` output into `device` float32 weight tensors."""
    out: dict[str, torch.Tensor] = {}
    per_head = balance_report["per_head"]
    for head_name, k_h in CERNO_SPECS.items():
        if head_name not in per_head:
            raise ValueError(f"Missing head {head_name!r} in class balance report")
        vec = per_head[head_name]["class_weights_vector"]
        if len(vec) != k_h:
            raise ValueError(
                f"Class weight vector length {len(vec)} != {k_h} for head {head_name!r}"
            )
        t = torch.tensor(vec, dtype=torch.float32, device=device)
        if not bool(torch.isfinite(t).all().item()) or bool((t <= 0.0).any().item()):
            raise ValueError(f"Non-finite or non-positive class weight tensor for head {head_name!r}")
        out[head_name] = t
    return out


def compute_multicerno_loss(
    logits_dict: dict[str, torch.Tensor],
    batch: dict[str, Any],
    class_weight_tensors: dict[str, torch.Tensor] | None = None,
    *,
    return_float_losses: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted cross-entropy across the primary cerno_state head, 7 specialist cernos, and prefix checkpoint.

    When `return_float_losses=False` (non-logged steps on GPU), avoids all synchronous `.item()` stalls.
    """
    dev = batch["input_ids"].device
    bsz = int(batch["input_ids"].shape[0])
    obs_w = batch.get("obs_window_weight")
    if obs_w is None:
        obs_w = torch.ones((bsz,), dtype=torch.float32, device=dev)
    else:
        obs_w = obs_w.to(device=dev, dtype=torch.float32, non_blocking=True)
    obs_w_denom = obs_w.sum().clamp_min(1e-6)

    total_loss = torch.zeros((), device=dev)
    per_cerno: dict[str, float] = {}
    for name, w in HEAD_SCALAR_WEIGHTS.items():
        targets = batch[name]
        per_ex = F.cross_entropy(logits_dict[name], targets, reduction="none")
        if class_weight_tensors is not None:
            w_tensor = class_weight_tensors[name]
            if w_tensor.device != dev:
                w_tensor = w_tensor.to(device=dev)
            per_ex = per_ex * w_tensor[targets]
        head_loss = (per_ex * obs_w).sum() / obs_w_denom
        total_loss = total_loss + w * head_loss
        if return_float_losses:
            per_cerno[name] = float(head_loss.item())

    if "prefix_cerno_state" in logits_dict and "prefix_targets" in batch:
        prefix_targets = batch["prefix_targets"]
        valid_mask = prefix_targets != -100
        per_pref = F.cross_entropy(
            logits_dict["prefix_cerno_state"],
            prefix_targets,
            ignore_index=-100,
            reduction="none",
        )
        if class_weight_tensors is not None and "cerno_state" in class_weight_tensors:
            w_state = class_weight_tensors["cerno_state"]
            if w_state.device != dev:
                w_state = w_state.to(device=dev)
            per_pref = per_pref * w_state[prefix_targets.clamp_min(0)]
        pref_w = obs_w * valid_mask.to(dtype=torch.float32)
        prefix_loss = (per_pref * pref_w).sum() / pref_w.sum().clamp_min(1e-6)
        total_loss = total_loss + PREFIX_RUNNING_SCALAR_WEIGHT * prefix_loss
        if return_float_losses and bool(valid_mask.any().item()):
            per_cerno["prefix_running_ce"] = float(prefix_loss.item())

    return total_loss, per_cerno
