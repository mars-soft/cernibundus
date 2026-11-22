#!/usr/bin/env python3
"""Evaluation & CPU Latency Benchmark Utilities for Cernibundus (1M–5M Stream Classifiers).

Extracted from `train_and_benchmark.py` to keep all training and evaluation modules
under `<= 500` LOC with direct domain responsibilities.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import CERNO_SPECS, CernibundusSSM, StreamState


def _head_param_sha256_map(model: nn.Module) -> dict[str, str]:
    """Compute SHA-256 hex digest of each head's parameters in `model.cernos.cernos`."""
    out: dict[str, str] = {}
    for h_name in CERNO_SPECS:
        h = hashlib.sha256()
        h_mod = model.cernos.cernos[h_name]
        for p in h_mod.parameters():
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        out[h_name] = h.hexdigest()
    return out


def _compute_head_grad_norms(model: nn.Module) -> dict[str, float]:
    """Compute L2 gradient norms for each specialist head in `model.cernos.cernos`."""
    out: dict[str, float] = {}
    for h_name in CERNO_SPECS:
        h_gn = 0.0
        for p in model.cernos.cernos[h_name].parameters():
            if p.grad is not None:
                h_gn += float(p.grad.detach().norm(2).item() ** 2)
        out[h_name] = round(h_gn ** 0.5, 6)
    return out


def _compute_class_report(
    preds: list[int],
    targets: list[int],
    num_classes: int,
) -> dict[str, Any]:
    """Return full per-class precision, recall, F1, support, unsupported classes, and macro-F1."""
    f1s_supported: list[float] = []
    f1s_all: list[float] = []
    recalls: dict[int, float] = {}
    precisions: dict[int, float] = {}
    f1_by_class: dict[int, float] = {}
    support_by_class: dict[int, int] = {}
    predicted_by_class: dict[int, int] = {}
    confusion_matrix: dict[str, dict[str, int]] = {
        str(t_c): {str(p_c): 0 for p_c in range(num_classes)} for t_c in range(num_classes)
    }
    unsupported_classes: list[int] = []

    for p, t in zip(preds, targets):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            confusion_matrix[str(int(t))][str(int(p))] += 1

    for c in range(num_classes):
        tp = confusion_matrix[str(c)][str(c)]
        fp = sum(confusion_matrix[str(t_c)][str(c)] for t_c in range(num_classes) if t_c != c)
        fn = sum(confusion_matrix[str(c)][str(p_c)] for p_c in range(num_classes) if p_c != c)
        support = tp + fn
        pred_cnt = tp + fp
        rec = tp / support if support > 0 else 0.0
        prec = tp / pred_cnt if pred_cnt > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls[c] = round(rec, 4)
        precisions[c] = round(prec, 4)
        f1_by_class[c] = round(f1, 4)
        support_by_class[c] = int(support)
        predicted_by_class[c] = int(pred_cnt)
        f1s_all.append(f1)
        if support > 0:
            f1s_supported.append(f1)
        else:
            unsupported_classes.append(c)

    macro_f1 = round(sum(f1s_supported) / max(1, len(f1s_supported)), 4)
    macro_f1_all_classes = round(sum(f1s_all) / max(1, num_classes), 4)
    return {
        "macro_f1": macro_f1,
        "macro_f1_all_classes": macro_f1_all_classes,
        "recalls": recalls,
        "precisions": precisions,
        "f1_by_class": f1_by_class,
        "support_by_class": support_by_class,
        "predicted_by_class": predicted_by_class,
        "confusion_matrix": confusion_matrix,
        "unsupported_classes": unsupported_classes,
    }


def _compute_macro_f1_and_recalls(
    preds: list[int],
    targets: list[int],
    num_classes: int,
) -> tuple[float, dict[int, float]]:
    rep = _compute_class_report(preds, targets, num_classes)
    return rep["macro_f1"], rep["recalls"]


def _compute_group_bootstrap_cis(
    all_preds: dict[str, list[int]],
    all_targets: dict[str, list[int]],
    all_groups: list[str],
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Stage 8 cluster-bootstrap 95% CIs by `canonical_group_id` for macro-F1 and per-class F1."""
    if not all_groups:
        return {}
    grp_vocab: dict[str, int] = {}
    grp_idx = np.empty(len(all_groups), dtype=np.int32)
    for i, g in enumerate(all_groups):
        key = g if g else f"__row_{i}"
        gid = grp_vocab.get(key)
        if gid is None:
            gid = len(grp_vocab)
            grp_vocab[key] = gid
        grp_idx[i] = gid

    num_groups = len(grp_vocab)
    rng = np.random.default_rng(seed)
    sampled_g = rng.integers(0, num_groups, size=(n_boot, num_groups), dtype=np.int32)
    out: dict[str, Any] = {"n_bootstrap": n_boot, "num_clusters": num_groups, "heads": {}}

    for name, k_h in CERNO_SPECS.items():
        p_arr = np.asarray(all_preds[name], dtype=np.int32)
        t_arr = np.asarray(all_targets[name], dtype=np.int32)
        valid = (t_arr >= 0) & (t_arr < k_h) & (p_arr >= 0) & (p_arr < k_h)
        flat_cell = grp_idx[valid] * (k_h * k_h) + t_arr[valid] * k_h + p_arr[valid]
        grp_cm = np.bincount(flat_cell, minlength=num_groups * k_h * k_h).reshape(num_groups, k_h, k_h)
        boot_cm = grp_cm[sampled_g].sum(axis=1)  # [n_boot, k_h, k_h]

        tp = np.diagonal(boot_cm, axis1=1, axis2=2).astype(np.float64)
        sup = boot_cm.sum(axis=2).astype(np.float64)
        pred_c = boot_cm.sum(axis=1).astype(np.float64)
        denom = sup + pred_c
        f1_mat = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
        sup_mask = sup > 0
        sup_cnt = np.maximum(sup_mask.sum(axis=1), 1)
        macro_sup = (f1_mat * sup_mask).sum(axis=1) / sup_cnt

        cls_ci = {
            str(c): [round(float(np.percentile(f1_mat[:, c], 2.5)), 4), round(float(np.percentile(f1_mat[:, c], 97.5)), 4)]
            for c in range(k_h)
        }
        out["heads"][name] = {
            "macro_f1_95ci": [
                round(float(np.percentile(macro_sup, 2.5)), 4),
                round(float(np.percentile(macro_sup, 97.5)), 4),
            ],
            "f1_by_class_95ci": cls_ci,
        }
    return out


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate classification accuracy, per-class precision/recall/F1/support, OS-by-state, recovery, quiet/empty, and worst-group metrics."""
    model.eval()
    correct = {name: 0 for name in CERNO_SPECS}
    all_preds: dict[str, list[int]] = {name: [] for name in CERNO_SPECS}
    all_targets: dict[str, list[int]] = {name: [] for name in CERNO_SPECS}
    all_groups: list[str] = []

    prefix_correct = 0
    prefix_total = 0
    prefix_ge1s_correct = 0
    prefix_ge1s_total = 0

    hn_correct = 0
    hn_total = 0
    recov_correct = 0
    recov_total = 0
    trunc_correct = 0
    trunc_total = 0
    quiet_correct = 0
    quiet_total = 0
    empty_correct = 0
    empty_total = 0
    multi_sig_correct = 0
    multi_sig_total = 0

    os_correct: Counter = Counter()
    os_total: Counter = Counter()
    os_state_correct: Counter = Counter()
    os_state_total: Counter = Counter()
    src_correct: Counter = Counter()
    src_total: Counter = Counter()
    total = 0

    specialist_keys = (
        "cerno_server_ready",
        "cerno_prompt",
        "cerno_hang_loop",
        "cerno_auth_required",
        "cerno_resource_kill",
        "cerno_git_conflict",
    )

    for batch in loader:
        inp = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        pref_idx = batch["prefix_indices"].to(device)
        pref_tgt = batch["prefix_targets"].to(device)
        pref_ge1s = batch.get("prefix_pause_ge1s", torch.zeros_like(pref_tgt, dtype=torch.bool)).to(device)
        is_hn = batch.get("is_hard_negative", torch.zeros_like(pref_tgt, dtype=torch.bool)).to(device)
        is_trunc = batch.get("is_truncated", torch.zeros_like(pref_tgt, dtype=torch.bool)).to(device)
        byte_lens = batch.get("byte_len", torch.full_like(pref_tgt, 100)).to(device)
        is_empty = batch.get("is_empty_output", torch.zeros_like(pref_tgt, dtype=torch.bool)).to(device)
        os_list = batch.get("os_family", ["linux"] * inp.shape[0])
        src_list = batch.get("source", ["real_unknown"] * inp.shape[0])
        grp_list = batch.get("canonical_group_id", [""] * inp.shape[0])

        if isinstance(model, CernibundusSSM):
            logits_dict = model(inp, mask, prefix_indices=pref_idx)
            valid_mask = pref_tgt != -100
            if bool(valid_mask.any().item()):
                pref_preds = logits_dict["prefix_cerno_state"][valid_mask].argmax(dim=-1)
                pref_matches = pref_preds == pref_tgt[valid_mask]
                prefix_correct += int(pref_matches.sum().item())
                prefix_total += int(valid_mask.sum().item())
                ge1s_valid = valid_mask & pref_ge1s
                if bool(ge1s_valid.any().item()):
                    ge1s_preds = logits_dict["prefix_cerno_state"][ge1s_valid].argmax(dim=-1)
                    prefix_ge1s_correct += int((ge1s_preds == pref_tgt[ge1s_valid]).sum().item())
                    prefix_ge1s_total += int(ge1s_valid.sum().item())
        else:
            logits_dict = model(inp, mask)

        bsz = inp.shape[0]
        total += bsz
        all_groups.extend(str(g) for g in grp_list)
        state_preds = logits_dict["cerno_state"].argmax(dim=-1)
        state_tgts = batch["cerno_state"].to(device)
        state_eq = state_preds == state_tgts

        if bool(is_hn.any().item()):
            hn_correct += int(state_eq[is_hn].sum().item())
            hn_total += int(is_hn.sum().item())
        recov_mask = is_hn & (state_tgts == int(StreamState.SUCCEEDED))
        if bool(recov_mask.any().item()):
            recov_correct += int(state_eq[recov_mask].sum().item())
            recov_total += int(recov_mask.sum().item())
        if bool(is_trunc.any().item()):
            trunc_correct += int(state_eq[is_trunc].sum().item())
            trunc_total += int(is_trunc.sum().item())
        quiet_mask = (byte_lens >= 1) & (byte_lens <= 30) & (~is_empty)
        if bool(quiet_mask.any().item()):
            quiet_correct += int(state_eq[quiet_mask].sum().item())
            quiet_total += int(quiet_mask.sum().item())
        if bool(is_empty.any().item()):
            empty_correct += int(state_eq[is_empty].sum().item())
            empty_total += int(is_empty.sum().item())

        spec_active = sum((batch[k].to(device) > 0).long() for k in specialist_keys)
        ms_mask = spec_active >= 2
        if bool(ms_mask.any().item()):
            multi_sig_correct += int(state_eq[ms_mask].sum().item())
            multi_sig_total += int(ms_mask.sum().item())

        for i in range(bsz):
            ok_i = int(state_eq[i].item())
            st_i = int(state_tgts[i].item())
            os_k = str(os_list[i])
            src_k = str(src_list[i])
            os_total[os_k] += 1
            os_correct[os_k] += ok_i
            os_state_total[(os_k, st_i)] += 1
            os_state_correct[(os_k, st_i)] += ok_i
            src_total[src_k] += 1
            src_correct[src_k] += ok_i

        for name in CERNO_SPECS:
            preds = logits_dict[name].argmax(dim=-1)
            tgts = batch[name].to(device)
            correct[name] += int((preds == tgts).sum().item())
            all_preds[name].extend(preds.cpu().tolist())
            all_targets[name].extend(tgts.cpu().tolist())

    metrics: dict[str, Any] = {
        f"{name}_acc": round(correct[name] / max(1, total), 4) for name in CERNO_SPECS
    }
    per_head_class_reports: dict[str, Any] = {}
    for name, num_cls in CERNO_SPECS.items():
        rep = _compute_class_report(all_preds[name], all_targets[name], num_cls)
        metrics[f"{name}_macro_f1"] = rep["macro_f1"]
        metrics[f"{name}_macro_f1_all_classes"] = rep["macro_f1_all_classes"]
        per_head_class_reports[name] = rep
        recs = rep["recalls"]
        if name == "cerno_resource_kill":
            metrics["resource_kill_oom_recall"] = recs.get(1, 0.0)
            metrics["resource_kill_disk_full_recall"] = recs.get(2, 0.0)
        elif name == "cerno_git_conflict":
            metrics["git_conflict_merge_recall"] = recs.get(1, 0.0)
            metrics["git_conflict_rejected_or_lock_recall"] = recs.get(2, 0.0)

    metrics["per_head_class_reports"] = per_head_class_reports
    metrics["group_bootstrap_95ci"] = _compute_group_bootstrap_cis(all_preds, all_targets, all_groups)

    if isinstance(model, CernibundusSSM) and prefix_total > 0:
        metrics["prefix_running_acc"] = round(prefix_correct / prefix_total, 4)
        metrics["prefix_running_support"] = int(prefix_total)
        metrics["prefix_pause_ge1s_acc"] = round(prefix_ge1s_correct / max(1, prefix_ge1s_total), 4)
        metrics["prefix_pause_ge1s_support"] = int(prefix_ge1s_total)

    metrics["hard_negative_state_acc"] = round(hn_correct / max(1, hn_total), 4)
    metrics["hard_negative_support"] = int(hn_total)
    metrics["recovery_slice_state_acc"] = round(recov_correct / max(1, recov_total), 4)
    metrics["recovery_slice_support"] = int(recov_total)
    metrics["truncated_gt512_state_acc"] = round(trunc_correct / max(1, trunc_total), 4)
    metrics["truncated_gt512_support"] = int(trunc_total)
    metrics["quiet_1_30_state_acc"] = round(quiet_correct / max(1, quiet_total), 4)
    metrics["quiet_1_30_support"] = int(quiet_total)
    metrics["empty_output_state_acc"] = round(empty_correct / max(1, empty_total), 4)
    metrics["empty_output_support"] = int(empty_total)
    metrics["multi_signal_state_acc"] = round(multi_sig_correct / max(1, multi_sig_total), 4)
    metrics["multi_signal_support"] = int(multi_sig_total)

    per_os_acc = {k: round(os_correct[k] / max(1, os_total[k]), 4) for k in sorted(os_total.keys())}
    per_os_support = {k: int(os_total[k]) for k in sorted(os_total.keys())}
    per_os_by_state_acc = {
        f"{os_k}:state_{st_i}": round(os_state_correct[(os_k, st_i)] / max(1, os_state_total[(os_k, st_i)]), 4)
        for (os_k, st_i) in sorted(os_state_total.keys())
    }
    per_os_by_state_support = {
        f"{os_k}:state_{st_i}": int(os_state_total[(os_k, st_i)])
        for (os_k, st_i) in sorted(os_state_total.keys())
    }
    per_src_acc = {k: round(src_correct[k] / max(1, src_total[k]), 4) for k in sorted(src_total.keys())}
    per_src_support = {k: int(src_total[k]) for k in sorted(src_total.keys())}

    metrics["per_os_state_acc"] = per_os_acc
    metrics["per_os_support"] = per_os_support
    metrics["per_os_by_state_acc"] = per_os_by_state_acc
    metrics["per_os_by_state_support"] = per_os_by_state_support
    metrics["per_source_state_acc"] = per_src_acc
    metrics["per_source_support"] = per_src_support

    state_f1s = per_head_class_reports["cerno_state"]["f1_by_class"]
    metrics["worst_group"] = {
        "worst_os_acc": min(per_os_acc.values()) if per_os_acc else 0.0,
        "worst_os_name": min(per_os_acc, key=per_os_acc.get) if per_os_acc else "",
        "worst_source_acc": min(per_src_acc.values()) if per_src_acc else 0.0,
        "worst_source_name": min(per_src_acc, key=per_src_acc.get) if per_src_acc else "",
        "worst_os_by_state_acc": min(per_os_by_state_acc.values()) if per_os_by_state_acc else 0.0,
        "worst_os_by_state_cell": min(per_os_by_state_acc, key=per_os_by_state_acc.get) if per_os_by_state_acc else "",
        "worst_primary_class_f1": min(state_f1s.values()) if state_f1s else 0.0,
    }
    return metrics


@torch.no_grad()
def benchmark_cpu_latency(
    model: nn.Module,
    seq_len: int = 256,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, float]:
    """Measure single-stream CPU inference latency (ms) and incremental O(1) chunk latency."""
    model.eval()
    dummy_ids = torch.randint(32, 126, (1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.bool)

    for _ in range(warmup):
        _ = model(dummy_ids, dummy_mask)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(dummy_ids, dummy_mask)
    full_window_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    result = {"full_window_ms": round(full_window_ms, 3), "seq_len": seq_len}

    if isinstance(model, CernibundusSSM):
        state = model.init_state(batch_size=1, device="cpu")
        delta_chunk = torch.randint(32, 126, (1, 32), dtype=torch.long)
        delta_mask = torch.ones((1, 32), dtype=torch.bool)
        for _ in range(warmup):
            _, state = model.forward_with_state(delta_chunk, delta_mask, state=state)
        t1 = time.perf_counter()
        for _ in range(iters):
            _, state = model.forward_with_state(delta_chunk, delta_mask, state=state)
        result["incremental_32B_ms"] = round(((time.perf_counter() - t1) / iters) * 1000.0, 3)

        single_tok = torch.randint(32, 126, (1, 1), dtype=torch.long)
        single_mask = torch.ones((1, 1), dtype=torch.bool)
        for _ in range(warmup):
            _, state = model.forward_with_state(single_tok, single_mask, state=state)
        t2 = time.perf_counter()
        for _ in range(iters):
            _, state = model.forward_with_state(single_tok, single_mask, state=state)
        result["incremental_1B_ms"] = round(((time.perf_counter() - t2) / iters) * 1000.0, 3)

    return result
