"""Confidence calibration and selective prediction analysis on official GTSRB test data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.evaluation.class_robustness import (
    DEFAULT_MODEL_VARIANTS,
    SELECTED_CONDITIONS,
    SPEC_BY_NAME,
    ModelVariantSpec,
)
from ml.evaluation.evaluate import DEFAULT_REPORTS_DIR, load_checkpoint_model
from ml.evaluation.robustness import DEFAULT_SEED, CorruptedEvalDataset
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

DEFAULT_CALIBRATION_DIR: Path = DEFAULT_REPORTS_DIR / "calibration"
DEFAULT_NUM_BINS: int = 15
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
DEFAULT_COVERAGE_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 21))
HIGH_CONF_THRESHOLDS: tuple[float, ...] = (0.80, 0.90, 0.95, 0.99)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _validate_num_bins(num_bins: int) -> int:
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins <= 0:
        raise ValueError(f"num_bins must be a positive integer, got {num_bins!r}.")
    return int(num_bins)


def _validate_thresholds(thresholds: Sequence[float]) -> tuple[float, ...]:
    if not thresholds:
        raise ValueError("thresholds must be a non-empty sequence.")
    validated: list[float] = []
    for t in thresholds:
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t):
            raise ValueError(f"Invalid threshold value: {t!r}.")
        ft = float(t)
        if not (0.0 <= ft <= 1.0):
            raise ValueError(f"Thresholds must lie in [0.0, 1.0], got {ft!r}.")
        validated.append(ft)
    return tuple(sorted(set(validated)))


def extract_probabilities_and_correctness(
    logits: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw logits ``(N, C)`` and targets ``(N,)`` to probabilities, predictions, confidences, and correctness."""
    logits_t = torch.as_tensor(logits, dtype=torch.float64)
    targets_t = torch.as_tensor(targets)

    if logits_t.ndim != 2 or logits_t.shape[0] == 0 or logits_t.shape[1] < 2:
        raise ValueError(
            f"logits must be a non-empty 2D array (N, C>=2), got shape {tuple(logits_t.shape)}."
        )
    if targets_t.ndim != 1 or targets_t.shape[0] != logits_t.shape[0]:
        raise ValueError(
            f"targets must be 1D with length {logits_t.shape[0]}, got shape {tuple(targets_t.shape)}."
        )
    if not bool(torch.isfinite(logits_t).all()):
        raise ValueError("logits contain non-finite values (NaN or Inf).")
    if targets_t.is_floating_point() or targets_t.dtype == torch.bool:
        raise ValueError(f"targets must contain integer class IDs, got dtype {targets_t.dtype}.")

    num_classes = int(logits_t.shape[1])
    targets_long = targets_t.to(dtype=torch.long)
    if int(targets_long.min().item()) < 0 or int(targets_long.max().item()) >= num_classes:
        raise ValueError(f"targets contain class IDs outside [0, {num_classes - 1}].")

    probs_t = torch.softmax(logits_t, dim=1)
    confs_t, preds_t = probs_t.max(dim=1)
    correct_t = preds_t == targets_long

    return (
        probs_t.cpu().numpy().astype(np.float64),
        preds_t.cpu().numpy().astype(np.int64),
        confs_t.cpu().numpy().astype(np.float64),
        correct_t.cpu().numpy().astype(np.float64),
    )


def compute_ece_and_mce(
    confidences: Union[np.ndarray, Sequence[float]],
    correctness: Union[np.ndarray, Sequence[float]],
    num_bins: int = DEFAULT_NUM_BINS,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and equal-width bins.

    Bin 0 is inclusive on ``[0.0, edge_1]`` and subsequent bins cover ``(edge_b, edge_{b+1}]``.
    Empty bins are explicitly flagged with ``is_empty=True`` and excluded from MCE and weighted ECE.
    """
    nbins = _validate_num_bins(num_bins)
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)

    if confs.ndim != 1 or corr.ndim != 1 or len(confs) == 0 or len(confs) != len(corr):
        raise ValueError("confidences and correctness must be non-empty 1D arrays of equal length.")
    if not (bool(np.isfinite(confs).all()) and bool(np.isfinite(corr).all())):
        raise ValueError("confidences and correctness must be finite.")
    if float(confs.min()) < -1e-9 or float(confs.max()) > 1.0 + 1e-9:
        raise ValueError("confidences must lie within [0.0, 1.0].")
    if not bool(np.all((corr == 0.0) | (corr == 1.0))):
        raise ValueError("correctness indicators must be binary (0 or 1).")

    confs = np.clip(confs, 0.0, 1.0)
    n_total = len(confs)
    edges = np.linspace(0.0, 1.0, nbins + 1)

    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    non_empty_bins = 0

    for b_idx in range(nbins):
        lo = float(edges[b_idx])
        hi = float(edges[b_idx + 1])
        if b_idx == 0:
            in_bin = (confs >= lo) & (confs <= hi)
        else:
            in_bin = (confs > lo) & (confs <= hi)

        cnt = int(np.sum(in_bin))
        if cnt == 0:
            bins.append(
                {
                    "bin_index": b_idx,
                    "lower_bound": lo,
                    "upper_bound": hi,
                    "midpoint": 0.5 * (lo + hi),
                    "count": 0,
                    "proportion": 0.0,
                    "is_empty": True,
                    "avg_confidence": None,
                    "avg_accuracy": None,
                    "calibration_gap": None,
                    "abs_gap": 0.0,
                }
            )
            continue

        non_empty_bins += 1
        avg_conf = float(np.mean(confs[in_bin]))
        avg_acc = float(np.mean(corr[in_bin]))
        gap = avg_acc - avg_conf
        abs_gap = abs(gap)
        prop = cnt / n_total
        ece += prop * abs_gap
        if abs_gap > mce:
            mce = abs_gap

        bins.append(
            {
                "bin_index": b_idx,
                "lower_bound": lo,
                "upper_bound": hi,
                "midpoint": 0.5 * (lo + hi),
                "count": cnt,
                "proportion": float(prop),
                "is_empty": False,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "calibration_gap": float(gap),
                "abs_gap": float(abs_gap),
            }
        )

    return {
        "num_bins": nbins,
        "non_empty_bins": non_empty_bins,
        "empty_bins": nbins - non_empty_bins,
        "ece": float(ece),
        "mce": float(mce),
        "reliability_bins": bins,
    }


def compute_multiclass_brier_score(
    probs: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> float:
    """Compute multiclass Brier score: mean squared error vs one-hot ground truth (in ``[0, 2]``)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] < 2:
        raise ValueError(f"probs must be 2D (N, C>=2), got {p.shape}.")
    if y.ndim != 1 or len(y) != p.shape[0] or np.issubdtype(y.dtype, np.floating) or y.dtype == np.bool_:
        raise ValueError("targets must be 1D integer array matching probs.")
    if not bool(np.isfinite(p).all()):
        raise ValueError("probs contain non-finite values.")
    if int(y.min()) < 0 or int(y.max()) >= p.shape[1]:
        raise ValueError("targets contain out-of-range class indices.")

    one_hot = np.zeros_like(p, dtype=np.float64)
    one_hot[np.arange(len(y)), y.astype(np.int64)] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_nll(
    values: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
    *,
    from_logits: bool = True,
    eps: float = 1e-12,
) -> float:
    """Compute numerically stable Negative Log Likelihood from logits or probability simplex."""
    val_t = torch.as_tensor(values, dtype=torch.float64)
    tgt_t = torch.as_tensor(targets)
    if val_t.ndim != 2 or val_t.shape[0] == 0 or val_t.shape[1] < 2:
        raise ValueError(f"Expected 2D array (N, C>=2), got {tuple(val_t.shape)}.")
    if tgt_t.ndim != 1 or tgt_t.shape[0] != val_t.shape[0]:
        raise ValueError("targets must match sample dimension of values.")
    if tgt_t.is_floating_point() or tgt_t.dtype == torch.bool:
        raise ValueError("targets must contain integer class IDs.")
    if not bool(torch.isfinite(val_t).all()):
        raise ValueError("values contain non-finite entries.")

    tgt_long = tgt_t.to(dtype=torch.long)
    if int(tgt_long.min().item()) < 0 or int(tgt_long.max().item()) >= val_t.shape[1]:
        raise ValueError("targets contain out-of-range class indices.")

    if from_logits:
        return float(F.cross_entropy(val_t, tgt_long, reduction="mean").item())

    clamped = torch.clamp(val_t, min=float(eps), max=1.0)
    true_probs = clamped.gather(1, tgt_long.unsqueeze(1)).squeeze(1)
    return float((-torch.log(true_probs)).mean().item())


def compute_threshold_metrics(
    confidences: np.ndarray,
    correctness: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Compute coverage, selective accuracy, and selective risk across confidence thresholds."""
    validated = _validate_thresholds(thresholds)
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    n_total = len(confs)
    full_acc = float(np.mean(corr))
    full_risk = 1.0 - full_acc

    rows: list[dict[str, Any]] = []
    for tau in validated:
        mask = confs >= tau
        accepted = int(np.sum(mask))
        coverage = accepted / n_total
        if accepted > 0:
            sel_acc = float(np.mean(corr[mask]))
            sel_risk = 1.0 - sel_acc
            incorrect_accepted = int(accepted - round(sel_acc * accepted))
            risk_reduction = full_risk - sel_risk
        else:
            sel_acc = None
            sel_risk = None
            incorrect_accepted = 0
            risk_reduction = None

        rows.append(
            {
                "threshold": tau,
                "total_samples": n_total,
                "accepted_count": accepted,
                "abstained_count": n_total - accepted,
                "coverage": float(coverage),
                "selective_accuracy": sel_acc,
                "selective_risk": sel_risk,
                "incorrect_accepted": incorrect_accepted,
                "full_coverage_risk": float(full_risk),
                "risk_reduction_vs_full": risk_reduction,
            }
        )
    return rows


def compute_risk_coverage_curve(
    confidences: np.ndarray,
    correctness: np.ndarray,
    coverage_grid: Sequence[float] = DEFAULT_COVERAGE_GRID,
) -> dict[str, Any]:
    """Compute selective accuracy, risk-coverage curve, and AURC via confidence ranking."""
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    n_total = len(confs)
    if n_total == 0:
        raise ValueError("Cannot compute risk-coverage curve on empty arrays.")

    order = np.argsort(-confs, kind="mergesort")
    sorted_confs = confs[order]
    sorted_corr = corr[order]

    points: list[dict[str, Any]] = []
    for cov in coverage_grid:
        k = max(1, min(n_total, int(round(float(cov) * n_total))))
        sel_acc = float(np.mean(sorted_corr[:k]))
        sel_risk = 1.0 - sel_acc
        points.append(
            {
                "target_coverage": float(cov),
                "effective_coverage": float(k / n_total),
                "selected_count": k,
                "confidence_cutoff": float(sorted_confs[k - 1]),
                "selective_accuracy": sel_acc,
                "selective_risk": sel_risk,
            }
        )

    cov_x = np.asarray([p["effective_coverage"] for p in points], dtype=np.float64)
    risk_y = np.asarray([p["selective_risk"] for p in points], dtype=np.float64)
    aurc = float(np.trapezoid(risk_y, cov_x) / (cov_x[-1] - cov_x[0])) if len(points) >= 2 else float(risk_y[0])

    # Compute exact optimal (oracle) AURC given overall accuracy for E-AURC reference
    overall_acc = float(np.mean(corr))
    ideal_risks = np.maximum(0.0, (cov_x - overall_acc) / cov_x)
    ideal_aurc = float(np.trapezoid(ideal_risks, cov_x) / (cov_x[-1] - cov_x[0])) if len(points) >= 2 else float(ideal_risks[0])

    return {
        "aurc": aurc,
        "ideal_aurc": ideal_aurc,
        "excess_aurc": aurc - ideal_aurc,
        "points": points,
    }


def analyze_confident_incorrect(
    confidences: np.ndarray,
    correctness: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    thresholds: Sequence[float] = HIGH_CONF_THRESHOLDS,
) -> dict[str, Any]:
    """Summarize correct vs incorrect confidence separation and high-confidence errors."""
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    correct_mask = corr == 1.0
    incorrect_mask = corr == 0.0

    corr_confs = confs[correct_mask]
    inc_confs = confs[incorrect_mask]

    n_inc = int(np.sum(incorrect_mask))
    n_total = len(confs)

    high_conf_counts = {}
    for tau in thresholds:
        cnt = int(np.sum(incorrect_mask & (confs >= tau)))
        high_conf_counts[f"ge_{tau:.2f}"] = {
            "count": cnt,
            "fraction_of_all_samples": float(cnt / n_total),
            "fraction_of_errors": float(cnt / n_inc) if n_inc > 0 else 0.0,
        }

    # Most frequent confused pairs at >= 0.90 confidence
    err_pairs = Counter(
        (int(targets[i]), int(preds[i]))
        for i in np.where(incorrect_mask & (confs >= 0.90))[0].tolist()
    )
    top_ge90_pairs = [
        {
            "true_class_id": tid,
            "true_class_name": get_class_name(tid) if tid < NUM_CLASSES else f"Class {tid}",
            "predicted_class_id": pid,
            "predicted_class_name": get_class_name(pid) if pid < NUM_CLASSES else f"Class {pid}",
            "count": cnt,
        }
        for (tid, pid), cnt in err_pairs.most_common(5)
    ]

    mean_c = float(np.mean(corr_confs)) if len(corr_confs) > 0 else None
    mean_i = float(np.mean(inc_confs)) if len(inc_confs) > 0 else None
    sep = (mean_c - mean_i) if (mean_c is not None and mean_i is not None) else None

    return {
        "correct_count": int(np.sum(correct_mask)),
        "incorrect_count": n_inc,
        "mean_conf_correct": mean_c,
        "median_conf_correct": float(np.median(corr_confs)) if len(corr_confs) > 0 else None,
        "mean_conf_incorrect": mean_i,
        "median_conf_incorrect": float(np.median(inc_confs)) if len(inc_confs) > 0 else None,
        "confidence_separation": sep,
        "high_confidence_errors": high_conf_counts,
        "top_ge_0_90_error_pairs": top_ge90_pairs,
    }


def evaluate_calibration_from_logits(
    logits: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    num_bins: int = DEFAULT_NUM_BINS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Run all calibration and selective prediction metrics from raw logits and integer targets."""
    probs, preds, confs, corr = extract_probabilities_and_correctness(logits, targets)
    accuracy = float(np.mean(corr))
    mean_conf = float(np.mean(confs))

    ece_info = compute_ece_and_mce(confs, corr, num_bins=num_bins)
    brier = compute_multiclass_brier_score(probs, targets)
    nll = compute_nll(logits, targets, from_logits=True)
    thresh_rows = compute_threshold_metrics(confs, corr, thresholds=thresholds)
    rc_info = compute_risk_coverage_curve(confs, corr)
    conf_err = analyze_confident_incorrect(confs, corr, preds, np.asarray(targets))

    return {
        "num_samples": int(len(confs)),
        "accuracy": accuracy,
        "mean_confidence": mean_conf,
        "overconfidence_gap": float(mean_conf - accuracy),
        "ece": ece_info["ece"],
        "mce": ece_info["mce"],
        "non_empty_bins": ece_info["non_empty_bins"],
        "empty_bins": ece_info["empty_bins"],
        "brier_score": brier,
        "nll": nll,
        "aurc": rc_info["aurc"],
        "ideal_aurc": rc_info["ideal_aurc"],
        "excess_aurc": rc_info["excess_aurc"],
        "reliability_bins": ece_info["reliability_bins"],
        "threshold_metrics": thresh_rows,
        "risk_coverage_points": rc_info["points"],
        "confident_incorrect": conf_err,
        "_raw_correct_confs": confs[corr == 1.0],
        "_raw_incorrect_confs": confs[corr == 0.0],
    }


def _collect_logits_shared_dataloader(
    models: Mapping[str, nn.Module],
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Collect exact logits across multiple models in a single deterministic pass."""
    if len(dataloader) == 0:
        raise ValueError("Evaluation DataLoader is empty.")
    non_blocking = device.type == "cuda"
    for m in models.values():
        m.eval()

    all_targets: list[torch.Tensor] = []
    logits_chunks: dict[str, list[torch.Tensor]] = {k: [] for k in models}

    with torch.inference_mode():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=non_blocking)
            all_targets.append(targets.detach().cpu())
            for k, model in models.items():
                logits_chunks[k].append(model(images).detach().cpu())

    y_np = torch.cat(all_targets, dim=0).numpy().astype(np.int64)
    logits_np = {k: torch.cat(v, dim=0).numpy() for k, v in logits_chunks.items()}
    return y_np, logits_np


def _cross_check_existing_metrics(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
) -> list[dict[str, Any]]:
    checks = []
    for variant in variants:
        ref_path = variant.reference_robustness_json
        if ref_path is None or not ref_path.is_file():
            continue
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_by_cond = {c["condition_name"]: c for c in ref_data["conditions"]}
        for cond, cond_map in results.items():
            cur = cond_map[variant.key]
            ref = ref_by_cond[cond]
            acc_diff = abs(cur["accuracy"] - float(ref["accuracy"]))
            nll_diff = abs(cur["nll"] - float(ref["test_loss"]))
            if acc_diff > 1e-6 or nll_diff > 1e-5:
                raise RuntimeError(
                    f"Calibration cross-check mismatch for {variant.key}/{cond}: "
                    f"acc_diff={acc_diff:.2e}, nll_diff={nll_diff:.2e}"
                )
            checks.append(
                {
                    "model_key": variant.key,
                    "condition_name": cond,
                    "accuracy_diff": acc_diff,
                    "nll_diff": nll_diff,
                    "matched": True,
                }
            )
    return checks


def _plot_reliability_diagrams(
    clean_results: Mapping[str, Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, len(variants), figsize=(17.5, 5.6), sharey=True)
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    try:
        for idx, (ax, v) in enumerate(zip(axes, variants)):
            res = clean_results[v.key]
            bins = [b for b in res["reliability_bins"] if not b["is_empty"]]
            mids = [b["midpoint"] for b in bins]
            accs = [b["avg_accuracy"] for b in bins]
            confs = [b["avg_confidence"] for b in bins]
            width = 1.0 / max(1, len(res["reliability_bins"]))

            ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
            ax.bar(mids, accs, width=width * 0.88, color=colors[v.key], edgecolor="#1e293b", alpha=0.82, label="Empirical bin accuracy")
            # Highlight gap bars cleanly
            for m, a, c in zip(mids, accs, confs):
                lo, hi = min(a, c), max(a, c)
                ax.bar(m, hi - lo, bottom=lo, width=width * 0.88, color="#ef4444", alpha=0.22, edgecolor="#dc2626", linewidth=0.6)

            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.04)
            ax.set_xlabel("Confidence Bin Midpoint", fontsize=10)
            if idx == 0:
                ax.set_ylabel("Empirical Accuracy", fontsize=10)
            ax.set_title(
                f"{v.label}\nAcc: {res['accuracy']*100:.2f}% | ECE: {res['ece']:.4f} | MCE: {res['mce']:.4f}",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8.5, frameon=True)

        fig.suptitle(
            "Clean Official GTSRB Test Reliability Diagrams (15 Equal-Width Bins, N=12,630)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_confidence_distributions(
    results_by_cond: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, len(variants), figsize=(17.5, 9.0), sharex=True)
    bins = np.linspace(0.0, 1.0, 21)
    try:
        for col, v in enumerate(variants):
            # Row 0: Clean
            res_c = results_by_cond["clean"][v.key]
            ax0 = axes[0, col]
            ax0.hist(res_c["_raw_correct_confs"], bins=bins, density=True, alpha=0.6, color="#16a34a", label=f"Correct (n={len(res_c['_raw_correct_confs'])})")
            ax0.hist(res_c["_raw_incorrect_confs"], bins=bins, density=True, alpha=0.6, color="#dc2626", label=f"Incorrect (n={len(res_c['_raw_incorrect_confs'])})")
            ax0.set_title(f"{v.label} — Clean\nMean Corr: {res_c['confident_incorrect']['mean_conf_correct']:.3f} | Inc: {res_c['confident_incorrect']['mean_conf_incorrect']:.3f}", fontsize=9.8, fontweight="bold")
            ax0.grid(True, linestyle=":", alpha=0.5)
            ax0.legend(loc="upper left", fontsize=8, frameon=True)
            if col == 0:
                ax0.set_ylabel("Density (Clean)", fontsize=10)

            # Row 1: Pooled 5 severe conditions
            sev_corr = np.concatenate([results_by_cond[c][v.key]["_raw_correct_confs"] for c in SELECTED_CONDITIONS if c != "clean"])
            sev_inc = np.concatenate([results_by_cond[c][v.key]["_raw_incorrect_confs"] for c in SELECTED_CONDITIONS if c != "clean"])
            ax1 = axes[1, col]
            ax1.hist(sev_corr, bins=bins, density=True, alpha=0.6, color="#16a34a", label=f"Correct (n={len(sev_corr)})")
            ax1.hist(sev_inc, bins=bins, density=True, alpha=0.6, color="#dc2626", label=f"Incorrect (n={len(sev_inc)})")
            ax1.set_title(f"{v.label} — Severe Corruptions Pooled\nMean Corr: {sev_corr.mean():.3f} | Inc: {sev_inc.mean():.3f}", fontsize=9.8, fontweight="bold")
            ax1.set_xlabel("Top-1 Softmax Confidence", fontsize=10)
            ax1.grid(True, linestyle=":", alpha=0.5)
            ax1.legend(loc="upper left", fontsize=8, frameon=True)
            if col == 0:
                ax1.set_ylabel("Density (Severe S3)", fontsize=10)

        fig.suptitle(
            "Top-1 Confidence Distributions: Correct vs. Incorrect Predictions",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_corruption_calibration(
    results_by_cond: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16.0, 9.8))
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    conds = list(SELECTED_CONDITIONS)
    x = np.arange(len(conds))
    w = 0.25

    try:
        for ax, metric_key, title, ylabel in [
            (ax1, "ece", "Expected Calibration Error (ECE, Lower = Better)", "ECE"),
            (ax2, "brier_score", "Multiclass Brier Score (Lower = Better)", "Brier Score"),
            (ax3, "nll", "Negative Log Likelihood (NLL, Lower = Better)", "NLL"),
            (ax4, "overconfidence_gap", "Overconfidence Gap (Mean Confidence - Accuracy)", "Confidence - Accuracy"),
        ]:
            for idx, v in enumerate(variants):
                vals = [results_by_cond[c][v.key][metric_key] for c in conds]
                bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=colors[v.key], label=v.label)
                for bar, val in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + (0.005 if val >= 0 else -0.005),
                        f"{val:.3f}",
                        ha="center",
                        va="bottom" if val >= 0 else "top",
                        fontsize=6.8,
                        rotation=90,
                    )
            if metric_key == "overconfidence_gap":
                ax.axhline(0.0, color="#111111", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(conds, rotation=28, ha="right", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8.5, frameon=True)
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin * 1.15 if ymin < 0 else ymin, ymax * 1.15)

        fig.suptitle(
            "Calibration Degradation Across Clean and Severe Synthetic Corruptions (N=12,630/cond)",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_risk_coverage_and_selective_accuracy(
    results_by_cond: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), sharex=True)
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    try:
        # Columns: Clean | Occlusion S3 | Low Light S3
        panels = [("clean", "Clean Test"), ("low_light_s3", "Low Light S3"), ("occlusion_s3", "Occlusion S3")]
        for col, (cond, title_lbl) in enumerate(panels):
            ax_r = axes[0, col]
            ax_a = axes[1, col]
            for v in variants:
                res = results_by_cond[cond][v.key]
                pts = res["risk_coverage_points"]
                covs = [p["effective_coverage"] * 100.0 for p in pts]
                risks = [p["selective_risk"] * 100.0 for p in pts]
                accs = [p["selective_accuracy"] * 100.0 for p in pts]
                ax_r.plot(covs, risks, linewidth=2.2, color=colors[v.key], label=f"{v.label} (AURC={res['aurc']:.4f})")
                ax_a.plot(covs, accs, linewidth=2.2, color=colors[v.key], label=v.label)

            ax_r.set_title(f"{title_lbl} — Risk vs. Coverage", fontsize=10.8, fontweight="bold")
            ax_r.grid(True, linestyle=":", alpha=0.5)
            ax_r.legend(loc="upper left", fontsize=8, frameon=True)
            ax_a.set_title(f"{title_lbl} — Selective Accuracy vs. Coverage", fontsize=10.8, fontweight="bold")
            ax_a.set_xlabel("Coverage (%)", fontsize=10)
            ax_a.grid(True, linestyle=":", alpha=0.5)
            ax_a.legend(loc="lower left", fontsize=8, frameon=True)
            if col == 0:
                ax_r.set_ylabel("Selective Risk (%)", fontsize=10)
                ax_a.set_ylabel("Selective Accuracy (%)", fontsize=10)

        fig.suptitle(
            "Selective Prediction: Risk-Coverage & Selective Accuracy Trade-Offs",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_threshold_coverage(
    results_by_cond: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15.5, 9.5), sharex=True)
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    try:
        for v in variants:
            t_clean = results_by_cond["clean"][v.key]["threshold_metrics"]
            th = [r["threshold"] for r in t_clean]
            ax1.plot(th, [r["coverage"] * 100.0 for r in t_clean], marker="o", linewidth=2.1, color=colors[v.key], label=v.label)
            ax2.plot(th, [r["selective_accuracy"] * 100.0 for r in t_clean], marker="o", linewidth=2.1, color=colors[v.key], label=v.label)

            # Pooled mean across the 5 severe corruptions
            sev_conds = [c for c in SELECTED_CONDITIONS if c != "clean"]
            sev_cov = [
                float(np.mean([results_by_cond[c][v.key]["threshold_metrics"][i]["coverage"] for c in sev_conds])) * 100.0
                for i in range(len(th))
            ]
            sev_acc = [
                float(np.mean([
                    results_by_cond[c][v.key]["threshold_metrics"][i]["selective_accuracy"]
                    for c in sev_conds
                    if results_by_cond[c][v.key]["threshold_metrics"][i]["selective_accuracy"] is not None
                ])) * 100.0
                for i in range(len(th))
            ]
            ax3.plot(th, sev_cov, marker="s", linewidth=2.1, color=colors[v.key], label=v.label)
            ax4.plot(th, sev_acc, marker="s", linewidth=2.1, color=colors[v.key], label=v.label)

        ax1.set_title("Clean Test — Coverage vs. Threshold", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Coverage (%)")
        ax2.set_title("Clean Test — Selective Accuracy vs. Threshold", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Selective Accuracy (%)")
        ax3.set_title("5 Severe Corruptions Mean — Coverage vs. Threshold", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Mean Coverage (%)")
        ax3.set_xlabel("Confidence Threshold")
        ax4.set_title("5 Severe Corruptions Mean — Selective Accuracy vs. Threshold", fontsize=11, fontweight="bold")
        ax4.set_ylabel("Mean Selective Accuracy (%)")
        ax4.set_xlabel("Confidence Threshold")

        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8.5, frameon=True)

        fig.suptitle(
            "Confidence Threshold Trade-Off: Coverage vs. Selective Accuracy",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_confident_incorrect(
    results_by_cond: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 5.8))
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    conds = list(SELECTED_CONDITIONS)
    x = np.arange(len(conds))
    w = 0.25
    try:
        for idx, v in enumerate(variants):
            cnt_90 = [results_by_cond[c][v.key]["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"] for c in conds]
            cnt_95 = [results_by_cond[c][v.key]["confident_incorrect"]["high_confidence_errors"]["ge_0.95"]["count"] for c in conds]
            bars1 = ax_l.bar(x + (idx - 1) * w, cnt_90, width=w, color=colors[v.key], label=v.label)
            bars2 = ax_r.bar(x + (idx - 1) * w, cnt_95, width=w, color=colors[v.key], label=v.label)
            for bars, ax in ((bars1, ax_l), (bars2, ax_r)):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2.0, h + 12, f"{int(h)}", ha="center", va="bottom", fontsize=7.0, rotation=90)

        for ax, title in (
            (ax_l, "Incorrect Predictions with Confidence >= 0.90 (N=12,630/cond)"),
            (ax_r, "Incorrect Predictions with Confidence >= 0.95 (N=12,630/cond)"),
        ):
            ax.set_xticks(x)
            ax.set_xticklabels(conds, rotation=28, ha="right", fontsize=9)
            ax.set_ylabel("Error Count", fontsize=10)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8.5, frameon=True)
            ymax = ax.get_ylim()[1]
            ax.set_ylim(0.0, ymax * 1.18)

        fig.suptitle(
            "High-Confidence Incorrect Predictions Across Models and Corruptions",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _build_calibration_markdown(
    summary_payload: Mapping[str, Any],
) -> str:
    meta = summary_payload["metadata"]
    res_map = summary_payload["results_by_condition_and_model"]
    clean = res_map["clean"]
    sev_conds = [c for c in meta["conditions"] if c != "clean"]

    def _sev_mean(mk: str, field: str) -> float:
        return float(np.mean([res_map[c][mk][field] for c in sev_conds]))

    lines = [
        "# Confidence Calibration & Selective Prediction Report (GTSRB Official Test Split)",
        "",
        "> **Exploratory Evaluation Notice**: This study evaluates already-trained checkpoints (`V1`, `V2`, `V3`) post-hoc on the already-used official GTSRB test split (`12,630` images). It is an exploratory diagnostic study, **not** an independent validation benchmark or deployment-safety proof.",
        "",
        "## 1. Objective",
        "",
        "Quantify how closely predicted top-1 softmax probabilities align with empirical accuracy across `TrafficSignCNN` variants (`V1` Baseline, `V2` Standard Augmentation, `V3` Illumination-Aware Augmentation) under clean and severe corrupted inputs, and measure whether confidence-based selective prediction isolates more reliable predictions.",
        "",
        "---",
        "",
        "## 2. Methodology",
        "",
        "- **Inference Pipeline**: Identical deterministic preprocessing (`get_eval_transforms()`: `32x32` RGB resize, normalization `mean=0.5, std=0.5`), `model.eval()`, `torch.inference_mode()`, `batch_size=64`, and fixed sample order (`shuffle=False`).",
        f"- **Calibration Binning**: `{meta['num_bins']}` equal-width bins over `[0.0, 1.0]` (`[0, 1/B]` inclusive for bin 0, `(edges[b], edges[b+1]]` thereafter). Empty bins are explicitly tracked and excluded from non-empty weighted ECE and MCE.",
        "- **Selective Prediction & Risk-Coverage**: Evaluates confidence thresholds `{0.50, 0.60, 0.70, 0.80, 0.90, 0.95}` and sorts predictions by descending confidence (mergesort) across 20 cumulative coverage levels (`5%..100%`) to measure `Selective Accuracy`, `Selective Risk = 1 - Selective Accuracy`, and `AURC` (Area Under the Risk-Coverage Curve).",
        "",
        "---",
        "",
        "## 3. Dataset and Evaluation Conditions",
        "",
        f"- **Dataset**: Official GTSRB test split (`{meta['dataset_validation']['total_samples']:,}` samples, `{meta['dataset_validation']['num_unique_classes']}` classes).",
        "- **Conditions (`seed=42`)**: `clean` (`none`), `low_light_s3` (`brightness_factor=0.25`), `gaussian_blur_s3` (`radius=3.0`), `gaussian_noise_s3` (`std=40`), `occlusion_s3` (`patch=16x16`), `rotation_s3` (`angle=30deg`).",
        "",
        "---",
        "",
        "## 4. Calibration Metrics",
        "",
        "- **ECE**: $\\sum_b \\frac{|B_b|}{N} |\\text{acc}(B_b) - \\text{conf}(B_b)|$ over non-empty bins (lower is better).",
        "- **MCE**: $\\max_{b: |B_b|>0} |\\text{acc}(B_b) - \\text{conf}(B_b)|$ (worst-bin calibration gap).",
        "- **Multiclass Brier Score**: $\\frac{1}{N} \\sum_i \\sum_k (p_{i,k} - y_{i,k})^2$ (`[0, 2]`, lower is better).",
        "- **NLL**: Cross-entropy loss computed stably from logits via `torch.nn.functional.cross_entropy`.",
        "",
        "---",
        "",
        "## 5. Clean Model Comparison",
        "",
        "| Variant | Clean Acc | Mean Conf | Overconf Gap | ECE | MCE | Brier Score | NLL | AURC | Err>=0.90 / >=0.95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        c = clean[mk]
        hc = c["confident_incorrect"]["high_confidence_errors"]
        lines.append(
            f"| {lbl} | {c['accuracy']*100:.2f}% | {c['mean_confidence']*100:.2f}% | {c['overconfidence_gap']*100:+.2f} pp | {c['ece']:.4f} | {c['mce']:.4f} | {c['brier_score']:.4f} | {c['nll']:.4f} | {c['aurc']:.4f} | {hc['ge_0.90']['count']} / {hc['ge_0.95']['count']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Corruption Calibration Analysis",
        "",
        f"Mean metrics across the 5 severe corruptions (`{', '.join(sev_conds)}`):",
        "",
        "| Variant | Mean Severe Acc | Mean Conf | Mean Overconf Gap | Mean ECE | Mean MCE | Mean Brier | Mean NLL | Mean AURC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        lines.append(
            f"| {lbl} | {_sev_mean(mk, 'accuracy')*100:.2f}% | {_sev_mean(mk, 'mean_confidence')*100:.2f}% | {_sev_mean(mk, 'overconfidence_gap')*100:+.2f} pp | {_sev_mean(mk, 'ece'):.4f} | {_sev_mean(mk, 'mce'):.4f} | {_sev_mean(mk, 'brier_score'):.4f} | {_sev_mean(mk, 'nll'):.4f} | {_sev_mean(mk, 'aurc'):.4f} |"
        )

    lines.extend([
        "",
        "| Condition | V1 ECE / Acc | V2 ECE / Acc | V3 ECE / Acc | V1 NLL | V2 NLL | V3 NLL |",
        "|---|---|---|---|---:|---:|---:|",
    ])
    for cond in meta["conditions"]:
        r1, r2, r3 = res_map[cond]["v1_baseline"], res_map[cond]["v2_augmented"], res_map[cond]["v3_illumination"]
        lines.append(
            f"| `{cond}` | {r1['ece']:.4f} / {r1['accuracy']*100:.2f}% | {r2['ece']:.4f} / {r2['accuracy']*100:.2f}% | {r3['ece']:.4f} / {r3['accuracy']*100:.2f}% | {r1['nll']:.4f} | {r2['nll']:.4f} | {r3['nll']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 7. Selective Prediction Methodology",
        "",
        "Predictions are either accepted (`confidence >= threshold`) or abstained (`confidence < threshold`). Selective risk measures the error rate strictly within the accepted subset (`1 - selective_accuracy`), quantifying whether confidence thresholds concentrate correct classifications.",
        "",
        "---",
        "",
        "## 8. Risk-Coverage Findings",
        "",
        f"- **Clean AURC**: V1 `{clean['v1_baseline']['aurc']:.4f}`, V2 `{clean['v2_augmented']['aurc']:.4f}`, V3 `{clean['v3_illumination']['aurc']:.4f}`.",
        f"- **5-Severe Mean AURC**: V1 `{_sev_mean('v1_baseline', 'aurc'):.4f}`, V2 `{_sev_mean('v2_augmented', 'aurc'):.4f}`, V3 `{_sev_mean('v3_illumination', 'aurc'):.4f}`.",
        "",
        "---",
        "",
        "## 9. Confidence Threshold Analysis",
        "",
        "Clean Official Test Threshold Trade-Off (`0.50`..`0.95`):",
        "",
        "| Threshold | V1 Cov / SelAcc | V2 Cov / SelAcc | V3 Cov / SelAcc |",
        "|---:|---|---|---|",
    ])
    for idx in range(len(meta["thresholds"])):
        t1 = clean["v1_baseline"]["threshold_metrics"][idx]
        t2 = clean["v2_augmented"]["threshold_metrics"][idx]
        t3 = clean["v3_illumination"]["threshold_metrics"][idx]
        def _fmt_t(row: Mapping[str, Any]) -> str:
            acc_s = f"{row['selective_accuracy']*100:.2f}%" if row["selective_accuracy"] is not None else "N/A"
            return f"{row['coverage']*100:.2f}% / {acc_s}"
        lines.append(f"| {t1['threshold']:.2f} | {_fmt_t(t1)} | {_fmt_t(t2)} | {_fmt_t(t3)} |")

    lines.extend([
        "",
        "---",
        "",
        "## 10. High-Confidence Incorrect Predictions",
        "",
        "| Condition | V1 Mean Conf (Corr / Inc) | V1 Err >=0.90 | V2 Mean Conf (Corr / Inc) | V2 Err >=0.90 | V3 Mean Conf (Corr / Inc) | V3 Err >=0.90 |",
        "|---|---|---:|---|---:|---|---:|",
    ])
    for cond in meta["conditions"]:
        cells = []
        for mk in ("v1_baseline", "v2_augmented", "v3_illumination"):
            ci = res_map[cond][mk]["confident_incorrect"]
            mc = f"{ci['mean_conf_correct']:.3f}" if ci["mean_conf_correct"] is not None else "N/A"
            mi = f"{ci['mean_conf_incorrect']:.3f}" if ci["mean_conf_incorrect"] is not None else "N/A"
            cells.append(f"{mc} / {mi} | {ci['high_confidence_errors']['ge_0.90']['count']}")
        lines.append(f"| `{cond}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend([
        "",
        "---",
        "",
        "## 11. Key Findings",
        "",
        "1. On clean images, confidence filtering sharply increases selective accuracy at moderate coverage cost, though high-confidence misclassifications (`>=0.90` and `>=0.95`) remain non-zero for all three models.",
        "2. Under severe corruptions (`blur`, `occlusion`, `rotation`), calibration degrades substantially: mean confidence remains elevated well above actual accuracy (large positive overconfidence gap and rising ECE/NLL/Brier).",
        "3. Selective prediction reduces the error rate *within accepted samples* by filtering out low-confidence predictions, but cannot eliminate overconfident errors under severe domain shift.",
        "",
        "---",
        "",
        "## 12. Limitations",
        "",
        "- Softmax probabilities are uncalibrated by post-hoc temperature scaling here; this study characterizes raw checkpoint calibration only.",
        "- Threshold behavior is evaluated on the same official test split used in earlier tasks, without an out-of-sample held-out calibration fold.",
        "- Abstention in real-world perception systems transfers uncertainty to downstream fallback policies and does **not** prove intrinsic model or system safety.",
        "",
        "---",
        "",
        "## 13. Threats to Validity",
        "",
        "- Synthetic corruptions (`low_light_s3`, `gaussian_blur_s3`, etc.) probe stylized worst-case shifts rather than continuous natural lighting/weather distributions.",
        "- Equal-width binning can be dominated by high-confidence bins (`[0.93, 1.0]`) where most clean GTSRB predictions cluster.",
        "",
        "---",
        "",
        "## 14. Future Work",
        "",
        "- Fit post-hoc temperature scaling or Dirichlet calibration on the GTSRB validation split and test transferability to unseen corruptions.",
        "- Evaluate ensemble disagreement or Monte Carlo dropout alongside raw softmax confidence for stronger out-of-distribution failure detection.",
        "",
    ])
    return "\n".join(lines)


def run_calibration_evaluation(
    output_dir: Union[str, Path] = DEFAULT_CALIBRATION_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    conditions: Sequence[str] = SELECTED_CONDITIONS,
    num_bins: int = DEFAULT_NUM_BINS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    batch_size: int = 64,
    device: Optional[Union[str, torch.device]] = "cpu",
    seed: int = DEFAULT_SEED,
    verify_references: bool = True,
) -> dict[str, Any]:
    """Run Task 28 calibration & selective prediction study and write CSV/JSON/MD/PNG artifacts."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _validate_num_bins(num_bins)
    validated_thresholds = _validate_thresholds(thresholds)

    base_dataset = get_test_dataset(transform=None)
    validation = validate_dataset(base_dataset, expected_num_classes=NUM_CLASSES)
    if not validation["is_valid"] or validation["total_samples"] != 12630:
        raise RuntimeError(f"GTSRB test dataset validation failed: {validation}")

    pre_hashes = {
        v.key: _sha256_file(v.checkpoint_path) if v.checkpoint_path.is_file() else None
        for v in variants
    }

    loaded_models: dict[str, nn.Module] = {}
    ckpt_meta: dict[str, Any] = {}
    resolved_device: Optional[torch.device] = None
    for v in variants:
        model, meta, dev = load_checkpoint_model(
            checkpoint_path=v.checkpoint_path,
            device=device,
            num_classes=NUM_CLASSES,
            dropout_rate=DEFAULT_DROPOUT_RATE,
        )
        loaded_models[v.key] = model
        ckpt_meta[v.key] = meta
        resolved_device = dev
    assert resolved_device is not None
    eval_transform = get_eval_transforms()

    results_by_cond: dict[str, dict[str, dict[str, Any]]] = {}
    for cond_name in conditions:
        ds = CorruptedEvalDataset(
            base_dataset=base_dataset,
            spec=SPEC_BY_NAME[cond_name],
            eval_transform=eval_transform,
            seed=seed,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        targets_np, logits_by_model = _collect_logits_shared_dataloader(
            loaded_models, loader, device=resolved_device
        )
        results_by_cond[cond_name] = {
            v.key: evaluate_calibration_from_logits(
                logits_by_model[v.key],
                targets_np,
                num_bins=num_bins,
                thresholds=validated_thresholds,
            )
            for v in variants
        }

    ref_checks = (
        _cross_check_existing_metrics(results_by_cond, variants)
        if verify_references
        else []
    )

    # Generate all 6 visualizations before stripping temporary raw confidence arrays
    plots = {
        "reliability_diagrams": str(_plot_reliability_diagrams(results_by_cond["clean"], variants, out_dir / "calibration_clean_reliability_diagrams.png")),
        "confidence_distributions": str(_plot_confidence_distributions(results_by_cond, variants, out_dir / "calibration_confidence_distributions.png")),
        "corruption_comparison": str(_plot_corruption_calibration(results_by_cond, variants, out_dir / "calibration_corruption_comparison.png")),
        "risk_coverage_selective_acc": str(_plot_risk_coverage_and_selective_accuracy(results_by_cond, variants, out_dir / "calibration_risk_coverage_and_selective_accuracy.png")),
        "threshold_coverage": str(_plot_threshold_coverage(results_by_cond, variants, out_dir / "calibration_threshold_coverage_analysis.png")),
        "confident_incorrect": str(_plot_confident_incorrect(results_by_cond, variants, out_dir / "calibration_confident_incorrect_analysis.png")),
    }

    # Build clean serializable tables & strip raw confidence numpy arrays
    clean_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []
    rc_rows: list[dict[str, Any]] = []
    conf_rows: list[dict[str, Any]] = []

    for cond_name in conditions:
        for v in variants:
            res = results_by_cond[cond_name][v.key]
            res.pop("_raw_correct_confs", None)
            res.pop("_raw_incorrect_confs", None)
            ci = res["confident_incorrect"]
            hc = ci["high_confidence_errors"]

            row_base = {
                "condition_name": cond_name,
                "model_key": v.key,
                "model_label": v.label,
                "num_samples": res["num_samples"],
                "accuracy": res["accuracy"],
                "mean_confidence": res["mean_confidence"],
                "overconfidence_gap": res["overconfidence_gap"],
                "ece": res["ece"],
                "mce": res["mce"],
                "non_empty_bins": res["non_empty_bins"],
                "brier_score": res["brier_score"],
                "nll": res["nll"],
                "aurc": res["aurc"],
                "excess_aurc": res["excess_aurc"],
                "high_conf_err_ge_0_90": hc["ge_0.90"]["count"],
                "high_conf_err_ge_0_95": hc["ge_0.95"]["count"],
            }
            comp_rows.append(row_base)
            if cond_name == "clean":
                clean_rows.append(row_base)

            for tr in res["threshold_metrics"]:
                sel_rows.append({"condition_name": cond_name, "model_key": v.key, "model_label": v.label, **tr})
            for rp in res["risk_coverage_points"]:
                rc_rows.append({"condition_name": cond_name, "model_key": v.key, "model_label": v.label, **rp})

            conf_rows.append(
                {
                    "condition_name": cond_name,
                    "model_key": v.key,
                    "model_label": v.label,
                    "correct_count": ci["correct_count"],
                    "incorrect_count": ci["incorrect_count"],
                    "mean_conf_correct": ci["mean_conf_correct"],
                    "median_conf_correct": ci["median_conf_correct"],
                    "mean_conf_incorrect": ci["mean_conf_incorrect"],
                    "median_conf_incorrect": ci["median_conf_incorrect"],
                    "confidence_separation": ci["confidence_separation"],
                    "err_ge_0_80": hc["ge_0.80"]["count"],
                    "err_ge_0_90": hc["ge_0.90"]["count"],
                    "err_ge_0_95": hc["ge_0.95"]["count"],
                    "err_ge_0_99": hc["ge_0.99"]["count"],
                }
            )

    def _save_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
        with path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return str(path)

    artifacts = {
        "calibration_summary_csv": _save_csv(out_dir / "calibration_summary.csv", clean_rows),
        "corruption_calibration_comparison_csv": _save_csv(out_dir / "corruption_calibration_comparison.csv", comp_rows),
        "selective_prediction_summary_csv": _save_csv(out_dir / "selective_prediction_summary.csv", sel_rows),
        "risk_coverage_csv": _save_csv(out_dir / "risk_coverage.csv", rc_rows),
        "confidence_analysis_csv": _save_csv(out_dir / "confidence_analysis.csv", conf_rows),
        "plots": plots,
    }

    summary_payload = {
        "metadata": {
            "exploratory_notice": "Post-hoc exploratory evaluation on already-used official GTSRB test split; not an independent validation or deployment safety guarantee.",
            "dataset_validation": validation,
            "conditions": list(conditions),
            "num_bins": num_bins,
            "thresholds": list(validated_thresholds),
            "batch_size": batch_size,
            "device": str(resolved_device),
            "seed": seed,
            "checkpoint_sha256_pre": pre_hashes,
            "checkpoints": ckpt_meta,
            "reference_cross_checks": ref_checks,
        },
        "results_by_condition_and_model": results_by_cond,
        "artifacts": artifacts,
    }

    report_md_path = out_dir / "CALIBRATION_REPORT.md"
    report_md_path.write_text(_build_calibration_markdown(summary_payload), encoding="utf-8")
    artifacts["calibration_report_md"] = str(report_md_path)

    summary_json_path = out_dir / "calibration_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts["calibration_summary_json"] = str(summary_json_path)
    return summary_payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run confidence calibration and selective prediction evaluation across all 3 TrafficSignCNN variants."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--v1-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[0].checkpoint_path)
    parser.add_argument("--v2-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[1].checkpoint_path)
    parser.add_argument("--v3-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[2].checkpoint_path)
    parser.add_argument("--num-bins", type=int, default=DEFAULT_NUM_BINS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    variants = (
        ModelVariantSpec("v1_baseline", "Baseline (V1)", args.v1_checkpoint, DEFAULT_MODEL_VARIANTS[0].reference_robustness_json),
        ModelVariantSpec("v2_augmented", "Standard Aug (V2)", args.v2_checkpoint, DEFAULT_MODEL_VARIANTS[1].reference_robustness_json),
        ModelVariantSpec("v3_illumination", "Illum-Aware Aug (V3)", args.v3_checkpoint, DEFAULT_MODEL_VARIANTS[2].reference_robustness_json),
    )
    try:
        payload = run_calibration_evaluation(
            output_dir=args.output_dir,
            variants=variants,
            num_bins=args.num_bins,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            verify_references=True,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Calibration evaluation failed: {exc}", file=sys.stderr)
        return 1

    clean = payload["results_by_condition_and_model"]["clean"]
    print(
        f"Completed Task 28 calibration & selective prediction "
        f"({len(payload['metadata']['conditions'])} conditions x {len(variants)} models; "
        f"verified {len(payload['metadata']['reference_cross_checks'])} reference checks)."
    )
    for v in variants:
        r = clean[v.key]
        print(
            f"  {v.label:<22} clean Acc={r['accuracy']*100:.2f}% ECE={r['ece']:.4f} "
            f"MCE={r['mce']:.4f} Brier={r['brier_score']:.4f} NLL={r['nll']:.4f} AURC={r['aurc']:.4f}"
        )
    print(f"Summary JSON: {payload['artifacts']['calibration_summary_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
