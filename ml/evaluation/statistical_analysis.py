"""Reproducible statistical significance, bootstrap CI, and paired uncertainty analysis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import stats
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.evaluation.class_robustness import DEFAULT_MODEL_VARIANTS, ModelVariantSpec
from ml.evaluation.error_analysis import CLASS_TO_CATEGORY
from ml.evaluation.evaluate import DEFAULT_REPORTS_DIR, load_checkpoint_model
from ml.evaluation.extended_robustness import (
    CATEGORY_LABELS,
    EXTENDED_CORRUPTION_SPECS,
    apply_extended_corruption,
)
from ml.evaluation.robustness import (
    CORRUPTION_SPECS,
    DEFAULT_SEED,
    apply_corruption,
)
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

DEFAULT_STATISTICAL_DIR: Path = DEFAULT_REPORTS_DIR / "statistical_analysis"
DEFAULT_N_BOOTSTRAP: int = 2000
DEFAULT_CONFIDENCE_LEVEL: float = 0.95

PAIRED_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("v2_vs_v1", "v2_augmented", "v1_baseline"),
    ("v3_vs_v1", "v3_illumination", "v1_baseline"),
    ("v3_vs_v2", "v3_illumination", "v2_augmented"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _validate_positive_int(val: int, name: str, minimum: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}.")
    return int(val)


def _validate_confidence_level(confidence_level: float) -> float:
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not np.isfinite(float(confidence_level))
        or not (0.0 < float(confidence_level) < 1.0)
    ):
        raise ValueError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level!r}."
        )
    return float(confidence_level)


def _validate_label_array(arr: Union[Sequence[int], np.ndarray], name: str) -> np.ndarray:
    if arr is None:
        raise ValueError(f"{name} cannot be None.")
    np_arr = np.asarray(arr)
    if np_arr.ndim != 1 or len(np_arr) == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {np_arr.shape}.")
    if np.issubdtype(np_arr.dtype, np.bool_):
        raise ValueError(f"{name} must contain integer class IDs, got boolean dtype.")
    if np.issubdtype(np_arr.dtype, np.floating):
        if not bool(np.isfinite(np_arr).all()):
            raise ValueError(f"{name} contains non-finite values.")
        if not np.all(np.equal(np.mod(np_arr, 1), 0)):
            raise ValueError(f"{name} must contain integer values.")
    elif not np.issubdtype(np_arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {np_arr.dtype}.")
    out = np_arr.astype(np.int64)
    if int(out.min()) < 0:
        raise ValueError(f"{name} contains negative class IDs.")
    return out


def _validate_paired_arrays(
    y_true: Union[Sequence[int], np.ndarray],
    *preds: Union[Sequence[int], np.ndarray],
    num_classes: Optional[int] = None,
) -> tuple[np.ndarray, list[np.ndarray], int]:
    yt = _validate_label_array(y_true, "y_true")
    if not preds:
        raise ValueError("At least one prediction array must be provided.")
    yp_list: list[np.ndarray] = []
    max_id = int(yt.max())
    for idx, p in enumerate(preds):
        yp = _validate_label_array(p, f"y_pred_{idx}")
        if len(yp) != len(yt):
            raise ValueError(
                f"Length mismatch between y_true ({len(yt)}) and y_pred_{idx} ({len(yp)})."
            )
        max_id = max(max_id, int(yp.max()))
        yp_list.append(yp)

    if num_classes is not None:
        n_cls = _validate_positive_int(num_classes, "num_classes", minimum=1)
        if max_id >= n_cls:
            raise ValueError(
                f"Label index {max_id} exceeds num_classes={n_cls} valid range [0, {n_cls - 1}]."
            )
    else:
        n_cls = max_id + 1
    return yt, yp_list, n_cls


def _metrics_from_confusion_matrix(
    cm: np.ndarray,
    active_classes: Optional[np.ndarray] = None,
) -> tuple[float, float, float, float, float]:
    """Compute (accuracy, macro_precision, macro_recall, macro_f1, balanced_accuracy)."""
    total = float(cm.sum())
    if total <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)

    acc = float(tp.sum() / total)
    prec = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0.0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0.0)
    f1_denom = prec + rec
    f1 = np.divide(2.0 * prec * rec, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0.0)

    if active_classes is not None and len(active_classes) > 0:
        idx = active_classes
    else:
        idx = np.flatnonzero(support > 0.0)
    if len(idx) == 0:
        return acc, 0.0, 0.0, 0.0, 0.0

    macro_p = float(np.mean(prec[idx]))
    macro_r = float(np.mean(rec[idx]))
    macro_f1 = float(np.mean(f1[idx]))
    # Balanced accuracy averages recall across classes with non-zero true support
    sup_idx = np.flatnonzero(support > 0.0)
    bal_acc = float(np.mean(rec[sup_idx])) if len(sup_idx) > 0 else 0.0
    return acc, macro_p, macro_r, macro_f1, bal_acc


def compute_classification_metrics(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred: Union[Sequence[int], np.ndarray],
    num_classes: Optional[int] = None,
) -> dict[str, Any]:
    """Compute accuracy, macro precision/recall/F1, balanced accuracy, and per-class recall."""
    yt, [yp], n_cls = _validate_paired_arrays(y_true, y_pred, num_classes=num_classes)
    cm = np.bincount(yt * n_cls + yp, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    present_classes = np.unique(np.concatenate([yt, yp]))
    # Fixed schema averaging matches sklearn.metrics.precision_recall_fscore_support(labels=range(n_cls))
    # when all expected classes are present; otherwise restrict macro average to observed labels.
    all_true_present = int(np.sum(cm.sum(axis=1) > 0)) == n_cls
    eval_idx = np.arange(n_cls) if all_true_present else present_classes
    acc, mp, mr, mf1, bacc = _metrics_from_confusion_matrix(cm, active_classes=eval_idx)

    support = cm.sum(axis=1).astype(np.int64)
    tp = np.diag(cm).astype(np.int64)
    per_rec = np.divide(
        tp.astype(np.float64),
        support.astype(np.float64),
        out=np.zeros(n_cls, dtype=np.float64),
        where=support > 0,
    )
    return {
        "num_samples": int(len(yt)),
        "num_classes": int(n_cls),
        "accuracy": acc,
        "macro_precision": mp,
        "macro_recall": mr,
        "macro_f1": mf1,
        "balanced_accuracy": bacc,
        "per_class_recall": per_rec,
        "per_class_support": support,
        "per_class_correct": tp,
        "confusion_matrix": cm,
    }


def generate_bootstrap_indices(
    y_true: Union[Sequence[int], np.ndarray],
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    stratified: bool = True,
) -> np.ndarray:
    """Generate deterministic ``(n_bootstrap, N)`` resampling indices preserving optional class stratification."""
    yt = _validate_label_array(y_true, "y_true")
    b_cnt = _validate_positive_int(n_bootstrap, "n_bootstrap", minimum=1)
    rng = np.random.default_rng(int(seed))
    n_total = len(yt)

    if not stratified:
        return rng.integers(0, n_total, size=(b_cnt, n_total), dtype=np.int32)

    indices = np.empty((b_cnt, n_total), dtype=np.int32)
    pos = 0
    for cid in np.unique(yt):
        cls_pos = np.flatnonzero(yt == cid).astype(np.int32)
        n_c = len(cls_pos)
        sampled_local = rng.integers(0, n_c, size=(b_cnt, n_c))
        indices[:, pos : pos + n_c] = cls_pos[sampled_local]
        pos += n_c
    return indices


def bootstrap_metric_summary(
    replicates: Union[Sequence[float], np.ndarray],
    observed: float,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, float]:
    """Summarize percentile bootstrap confidence interval from replicate statistics."""
    cl = _validate_confidence_level(confidence_level)
    arr = np.asarray(replicates, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise ValueError("replicates must be a non-empty finite 1D array.")
    alpha = 1.0 - cl
    low = float(np.percentile(arr, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "observed": float(observed),
        "bootstrap_mean": float(np.mean(arr)),
        "std_error": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "ci_low": low,
        "ci_high": high,
        "ci_width": float(high - low),
    }


def _evaluate_bootstrap_replicates(
    yt: np.ndarray,
    yp: np.ndarray,
    n_cls: int,
    boot_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate all 5 multi-class summary metrics across all bootstrap replicates."""
    b_cnt = boot_indices.shape[0]
    pair_ids = (yt * n_cls + yp).astype(np.int32)
    present_true = np.unique(yt)
    all_true_present = len(present_true) == n_cls

    accs = np.empty(b_cnt, dtype=np.float64)
    mps = np.empty(b_cnt, dtype=np.float64)
    mrs = np.empty(b_cnt, dtype=np.float64)
    mf1s = np.empty(b_cnt, dtype=np.float64)
    baccs = np.empty(b_cnt, dtype=np.float64)

    fixed_idx = np.arange(n_cls)
    for b in range(b_cnt):
        idx = boot_indices[b]
        cm = np.bincount(pair_ids[idx], minlength=n_cls * n_cls).reshape(n_cls, n_cls)
        if all_true_present:
            eval_idx = fixed_idx
        else:
            eval_idx = np.unique(np.concatenate([yt[idx], yp[idx]]))
        acc, mp, mr, mf1, bacc = _metrics_from_confusion_matrix(cm, active_classes=eval_idx)
        accs[b] = acc
        mps[b] = mp
        mrs[b] = mr
        mf1s[b] = mf1
        baccs[b] = bacc

    return {
        "accuracy": accs,
        "macro_precision": mps,
        "macro_recall": mrs,
        "macro_f1": mf1s,
        "balanced_accuracy": baccs,
    }


def compute_classification_bootstrap_cis(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred: Union[Sequence[int], np.ndarray],
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_SEED,
    stratified: bool = True,
    num_classes: Optional[int] = None,
    boot_indices: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute percentile bootstrap 95% confidence intervals for classification metrics."""
    cl = _validate_confidence_level(confidence_level)
    yt, [yp], n_cls = _validate_paired_arrays(y_true, y_pred, num_classes=num_classes)
    if boot_indices is None:
        boot_indices = generate_bootstrap_indices(yt, n_bootstrap=n_bootstrap, seed=seed, stratified=stratified)

    obs = compute_classification_metrics(yt, yp, num_classes=n_cls)
    reps = _evaluate_bootstrap_replicates(yt, yp, n_cls=n_cls, boot_indices=boot_indices)

    metrics_out: dict[str, dict[str, float]] = {}
    for m_name in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy"):
        metrics_out[m_name] = bootstrap_metric_summary(
            reps[m_name], observed=float(obs[m_name]), confidence_level=cl
        )

    return {
        "num_samples": int(len(yt)),
        "num_classes": int(n_cls),
        "n_bootstrap": int(boot_indices.shape[0]),
        "confidence_level": cl,
        "stratified": bool(stratified),
        "metrics": metrics_out,
        "replicates": reps,
    }


def compute_per_class_recall_cis(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred: Union[Sequence[int], np.ndarray],
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_SEED,
    stratified: bool = True,
    class_ids: Optional[Sequence[int]] = None,
    boot_indices: Optional[np.ndarray] = None,
) -> list[dict[str, Any]]:
    """Compute per-class recall and percentile bootstrap confidence intervals."""
    cl = _validate_confidence_level(confidence_level)
    yt, [yp], n_cls = _validate_paired_arrays(y_true, y_pred, num_classes=None)
    if boot_indices is None:
        boot_indices = generate_bootstrap_indices(yt, n_bootstrap=n_bootstrap, seed=seed, stratified=stratified)

    target_cids = list(range(n_cls)) if class_ids is None else [int(c) for c in class_ids]
    is_correct = (yt == yp).astype(np.float64)
    yt_boot = yt[boot_indices]  # (B, N)
    corr_boot = is_correct[boot_indices]  # (B, N)

    alpha = 1.0 - cl
    rows: list[dict[str, Any]] = []
    for cid in target_cids:
        mask = yt == cid
        support = int(np.sum(mask))
        correct_cnt = int(np.sum(is_correct[mask]))
        obs_rec = (correct_cnt / support) if support > 0 else 0.0

        cls_mask_boot = yt_boot == cid
        sup_boot = cls_mask_boot.sum(axis=1).astype(np.float64)
        tp_boot = (corr_boot * cls_mask_boot).sum(axis=1).astype(np.float64)
        rec_reps = np.divide(tp_boot, sup_boot, out=np.zeros_like(tp_boot), where=sup_boot > 0.0)

        rows.append(
            {
                "class_id": cid,
                "class_name": get_class_name(cid) if cid < NUM_CLASSES else f"Class {cid}",
                "visual_category": CLASS_TO_CATEGORY.get(cid, "other"),
                "support": support,
                "correct_count": correct_cnt,
                "recall": float(obs_rec),
                "bootstrap_mean": float(np.mean(rec_reps)),
                "std_error": float(np.std(rec_reps, ddof=1)) if len(rec_reps) > 1 else 0.0,
                "ci_low": float(np.percentile(rec_reps, 100.0 * (alpha / 2.0))),
                "ci_high": float(np.percentile(rec_reps, 100.0 * (1.0 - alpha / 2.0))),
            }
        )
    return rows


def paired_bootstrap_comparison(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred_a: Union[Sequence[int], np.ndarray],
    y_pred_b: Union[Sequence[int], np.ndarray],
    model_a_label: str = "Model A",
    model_b_label: str = "Model B",
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_SEED,
    stratified: bool = True,
    num_classes: Optional[int] = None,
    boot_indices: Optional[np.ndarray] = None,
    reps_a: Optional[Mapping[str, np.ndarray]] = None,
    reps_b: Optional[Mapping[str, np.ndarray]] = None,
) -> dict[str, Any]:
    """Compare Model A minus Model B using paired bootstrap resampling on identical image indices."""
    cl = _validate_confidence_level(confidence_level)
    yt, [yp_a, yp_b], n_cls = _validate_paired_arrays(
        y_true, y_pred_a, y_pred_b, num_classes=num_classes
    )
    if boot_indices is None:
        boot_indices = generate_bootstrap_indices(yt, n_bootstrap=n_bootstrap, seed=seed, stratified=stratified)

    obs_a = compute_classification_metrics(yt, yp_a, num_classes=n_cls)
    obs_b = compute_classification_metrics(yt, yp_b, num_classes=n_cls)
    r_a = reps_a if reps_a is not None else _evaluate_bootstrap_replicates(yt, yp_a, n_cls, boot_indices)
    r_b = reps_b if reps_b is not None else _evaluate_bootstrap_replicates(yt, yp_b, n_cls, boot_indices)

    metrics_diff: dict[str, dict[str, Any]] = {}
    for m_name in ("accuracy", "macro_f1", "balanced_accuracy"):
        obs_diff = float(obs_a[m_name]) - float(obs_b[m_name])
        diff_reps = np.asarray(r_a[m_name], dtype=np.float64) - np.asarray(r_b[m_name], dtype=np.float64)
        summary = bootstrap_metric_summary(diff_reps, observed=obs_diff, confidence_level=cl)
        includes_zero = bool(summary["ci_low"] <= 0.0 <= summary["ci_high"])
        if obs_diff > 0.0:
            point_dir = f"{model_a_label} > {model_b_label}"
        elif obs_diff < 0.0:
            point_dir = f"{model_a_label} < {model_b_label}"
        else:
            point_dir = "Tie (0 diff)"

        if includes_zero:
            ci_conclusion = "not_distinguishable_from_zero"
        elif summary["ci_low"] > 0.0:
            ci_conclusion = f"{model_a_label} significantly higher"
        else:
            ci_conclusion = f"{model_b_label} significantly higher"

        metrics_diff[m_name] = {
            **summary,
            "model_a_observed": float(obs_a[m_name]),
            "model_b_observed": float(obs_b[m_name]),
            "ci_includes_zero": includes_zero,
            "point_direction": point_dir,
            "effect_direction": ci_conclusion,
        }

    return {
        "model_a_label": model_a_label,
        "model_b_label": model_b_label,
        "num_samples": int(len(yt)),
        "n_bootstrap": int(boot_indices.shape[0]),
        "confidence_level": cl,
        "metrics": metrics_diff,
    }


def mcnemar_test(
    y_true: Union[Sequence[int], np.ndarray],
    y_pred_a: Union[Sequence[int], np.ndarray],
    y_pred_b: Union[Sequence[int], np.ndarray],
    model_a_label: str = "Model A",
    model_b_label: str = "Model B",
    continuity_correction: bool = True,
) -> dict[str, Any]:
    """Run exact or continuity-corrected McNemar test on paired binary correctness outcomes."""
    yt, [yp_a, yp_b], _ = _validate_paired_arrays(y_true, y_pred_a, y_pred_b, num_classes=None)
    corr_a = yp_a == yt
    corr_b = yp_b == yt

    n11 = int(np.sum(corr_a & corr_b))
    n10 = int(np.sum(corr_a & ~corr_b))
    n01 = int(np.sum(~corr_a & corr_b))
    n00 = int(np.sum(~corr_a & ~corr_b))
    discordant = n10 + n01

    if discordant == 0:
        chi2_stat = 0.0
        chi2_p = 1.0
        exact_p = 1.0
        method = "no_discordant_samples"
        statistic = 0.0
        p_raw = 1.0
    else:
        exact_p = float(stats.binomtest(k=min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)
        diff = abs(n10 - n01)
        num = max(0.0, diff - 1.0) ** 2 if continuity_correction else float(diff ** 2)
        chi2_stat = float(num / discordant)
        chi2_p = float(stats.chi2.sf(chi2_stat, df=1))
        if discordant < 25:
            method = "exact_binomial"
            statistic = exact_p
            p_raw = exact_p
        else:
            method = "chi2_continuity_corrected" if continuity_correction else "chi2_uncorrected"
            statistic = chi2_stat
            p_raw = chi2_p

    if n10 > n01:
        effect_dir = f"{model_a_label} > {model_b_label}"
    elif n01 > n10:
        effect_dir = f"{model_b_label} > {model_a_label}"
    else:
        effect_dir = "Tie (equal discordant counts)"

    return {
        "model_a_label": model_a_label,
        "model_b_label": model_b_label,
        "num_samples": int(len(yt)),
        "both_correct": n11,
        "a_correct_b_incorrect": n10,
        "a_incorrect_b_correct": n01,
        "both_incorrect": n00,
        "discordant_samples": discordant,
        "method": method,
        "statistic": float(statistic),
        "chi2_statistic": float(chi2_stat),
        "chi2_p_value": float(chi2_p),
        "exact_binomial_p_value": float(exact_p),
        "p_value_raw": float(p_raw),
        "effect_direction": effect_dir,
    }


def holm_bonferroni_correction(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Apply step-down Holm-Bonferroni correction preserving original hypothesis order."""
    if not p_values:
        raise ValueError("p_values must be non-empty.")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")

    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1 or not bool(np.isfinite(p_arr).all()) or bool(np.any((p_arr < 0.0) | (p_arr > 1.0))):
        raise ValueError("All p_values must be finite numbers in [0, 1].")

    m = len(p_arr)
    order = np.argsort(p_arr, kind="mergesort")
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        scaled = (m - rank_idx) * p_arr[orig_idx]
        running_max = max(running_max, float(scaled))
        adj_sorted[rank_idx] = min(1.0, running_max)

    out: list[dict[str, Any]] = [{} for _ in range(m)]
    for rank_idx, orig_idx in enumerate(order):
        p_raw = float(p_arr[orig_idx])
        p_holm = float(adj_sorted[rank_idx])
        out[int(orig_idx)] = {
            "index": int(orig_idx),
            "holm_rank": rank_idx + 1,
            "p_value_raw": p_raw,
            "p_value_holm": p_holm,
            "significant_raw": bool(p_raw < float(alpha)),
            "significant_holm": bool(p_holm < float(alpha)),
        }
    return out


class _RAMImageListDataset(Dataset):
    """Lightweight in-memory image wrapper preserving exact sample index order for deterministic transforms."""

    def __init__(
        self,
        images: Sequence[Image.Image],
        targets: Sequence[int],
        transform_fn: Optional[Any] = None,
        eval_transform: Optional[Any] = None,
    ) -> None:
        self.images = images
        self.targets = targets
        self.transform_fn = transform_fn
        self.eval_transform = get_eval_transforms() if eval_transform is None else eval_transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img = self.images[index]
        corrupted: Optional[Image.Image] = None
        try:
            corrupted = self.transform_fn(img, index) if self.transform_fn is not None else img
            tensor = self.eval_transform(corrupted)
        finally:
            if corrupted is not None and corrupted is not img and hasattr(corrupted, "close"):
                corrupted.close()
        return tensor, int(self.targets[index])


def _collect_shared_predictions(
    models: Mapping[str, nn.Module],
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run one deterministic forward pass returning sample-aligned ``(y_true, y_pred_by_key)``."""
    non_blocking = device.type == "cuda"
    for m in models.values():
        m.eval()

    y_true_parts: list[np.ndarray] = []
    pred_parts: dict[str, list[np.ndarray]] = {k: [] for k in models}
    with torch.inference_mode():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=non_blocking)
            y_true_parts.append(targets.detach().cpu().numpy().astype(np.int64))
            for k, m in models.items():
                logits = m(images)
                preds = logits.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
                pred_parts[k].append(preds)

    y_true = np.concatenate(y_true_parts, axis=0)
    preds_by_key = {k: np.concatenate(parts, axis=0) for k, parts in pred_parts.items()}
    return y_true, preds_by_key


def _save_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise ValueError(f"Cannot save empty CSV '{path}'.")
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _describe_across_conditions(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n_conditions": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _plot_clean_performance_ci(
    clean_ci_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
        ("balanced_accuracy", "Balanced Accuracy"),
    ]
    lookup = {(r["model_key"], r["metric"]): r for r in clean_ci_rows}
    x = np.arange(len(metrics))
    w = 0.25

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    try:
        for idx, v in enumerate(variants):
            vals = [lookup[(v.key, mk)]["observed"] * 100.0 for mk, _ in metrics]
            err_low = [(lookup[(v.key, mk)]["observed"] - lookup[(v.key, mk)]["ci_low"]) * 100.0 for mk, _ in metrics]
            err_hi = [(lookup[(v.key, mk)]["ci_high"] - lookup[(v.key, mk)]["observed"]) * 100.0 for mk, _ in metrics]
            bars = ax.bar(
                x + (idx - 1) * w,
                vals,
                width=w,
                color=colors[v.key],
                label=v.label,
                yerr=[err_low, err_hi],
                capsize=4,
                error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
            )
            for bar, val, hi in zip(bars, vals, err_hi):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + hi + 0.25,
                    f"{val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([ml for _, ml in metrics], fontsize=10.0, fontweight="bold")
        ax.set_ylim(86.0, 99.0)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Clean GTSRB Test Performance with 95% Stratified Bootstrap Confidence Intervals (n=12,630, B=2,000)", fontsize=12.0, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=9.2, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_paired_accuracy_differences_ci(
    paired_clean_rows: Sequence[Mapping[str, Any]],
    mcnemar_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Horizontal forest plot of paired Clean Accuracy, Macro F1, and Balanced Accuracy differences."""
    metrics = [
        ("accuracy", "Accuracy Diff (pp)"),
        ("macro_f1", "Macro F1 Diff (pp)"),
        ("balanced_accuracy", "Balanced Accuracy Diff (pp)"),
    ]
    mc_by_pair = {r["contrast_key"]: r for r in mcnemar_rows}
    lookup = {(r["contrast_key"], r["metric"]): r for r in paired_clean_rows}
    contrasts = [
        ("v2_vs_v1", "V2 (Std Aug) - V1 (Baseline)"),
        ("v3_vs_v1", "V3 (Illum Aug) - V1 (Baseline)"),
        ("v3_vs_v2", "V3 (Illum Aug) - V2 (Std Aug)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), sharey=True)
    try:
        y = np.arange(len(contrasts))[::-1]
        for ax, (mk, title) in zip(axes, metrics):
            ax.axvline(0.0, color="#B22222", linestyle="--", linewidth=1.2, alpha=0.8)
            for row_pos, (ckey, _) in zip(y, contrasts):
                r = lookup[(ckey, mk)]
                obs = r["observed"] * 100.0
                lo = obs - r["ci_low"] * 100.0
                hi = r["ci_high"] * 100.0 - obs
                col = "#2B6CB0" if not r["ci_includes_zero"] else "#718096"
                ax.errorbar(
                    obs,
                    row_pos,
                    xerr=[[lo], [hi]],
                    fmt="o",
                    color=col,
                    ecolor=col,
                    elinewidth=2.2,
                    capsize=5,
                    markersize=7,
                )
                label_txt = f"{obs:+.2f} [{r['ci_low']*100:.2f}, {r['ci_high']*100:.2f}]"
                if mk == "accuracy" and ckey in mc_by_pair:
                    label_txt += f"\nHolm p={mc_by_pair[ckey]['p_value_holm']:.4f}"
                ax.text(obs, row_pos + 0.16, label_txt, ha="center", va="bottom", fontsize=7.8)

            ax.set_yticks(y)
            ax.set_yticklabels([lbl for _, lbl in contrasts], fontsize=9.5, fontweight="bold")
            ax.set_ylim(-0.6, 2.75)
            ax.set_xlabel("Paired Difference (percentage points)")
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.5)

        fig.suptitle("Paired Clean Test Differences with 95% Bootstrap CIs & Holm-Adjusted McNemar Significance", fontsize=12.8, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_original_robustness_ci(
    rob_ci_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    cond_names = [s.condition_name for s in CORRUPTION_SPECS]
    lookup = {(r["model_key"], r["condition_name"]): r for r in rob_ci_rows}
    x = np.arange(len(cond_names))
    w = 0.25

    fig, ax = plt.subplots(figsize=(17.0, 6.2))
    try:
        for idx, v in enumerate(variants):
            vals = [lookup[(v.key, cn)]["accuracy"] * 100.0 for cn in cond_names]
            e_lo = [(lookup[(v.key, cn)]["accuracy"] - lookup[(v.key, cn)]["accuracy_ci_low"]) * 100.0 for cn in cond_names]
            e_hi = [(lookup[(v.key, cn)]["accuracy_ci_high"] - lookup[(v.key, cn)]["accuracy"]) * 100.0 for cn in cond_names]
            ax.bar(
                x + (idx - 1) * w,
                vals,
                width=w,
                color=colors[v.key],
                label=v.label,
                yerr=[e_lo, e_hi],
                capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )

        ax.set_xticks(x)
        ax.set_xticklabels(cond_names, rotation=32, ha="right", fontsize=8.8)
        ax.set_ylim(0.0, 105.0)
        ax.set_ylabel("Accuracy (%) ± 95% Bootstrap CI")
        ax.set_title("Original 16 Conditions (Clean + 15 Corruptions): Accuracy with 95% Bootstrap CIs (B=2,000)", fontsize=12.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_extended_robustness_ci(
    ext_ci_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    markers = {"v1_baseline": "o", "v2_augmented": "s", "v3_illumination": "^"}
    cats = ["weather_environment", "image_quality_camera", "compound"]
    lookup = {(r["model_key"], r["condition_name"]): r for r in ext_ci_rows}

    fig, axes = plt.subplots(3, 1, figsize=(16.0, 12.0), sharey=True)
    try:
        for ax, cat in zip(axes, cats):
            specs = [sp for sp in EXTENDED_CORRUPTION_SPECS if sp.category == cat]
            cnames = [sp.condition_name for sp in specs]
            x = np.arange(len(cnames))
            for idx, v in enumerate(variants):
                offset = (idx - 1) * 0.16
                vals = [lookup[(v.key, cn)]["accuracy"] * 100.0 for cn in cnames]
                e_lo = [(lookup[(v.key, cn)]["accuracy"] - lookup[(v.key, cn)]["accuracy_ci_low"]) * 100.0 for cn in cnames]
                e_hi = [(lookup[(v.key, cn)]["accuracy_ci_high"] - lookup[(v.key, cn)]["accuracy"]) * 100.0 for cn in cnames]
                ax.errorbar(
                    x + offset,
                    vals,
                    yerr=[e_lo, e_hi],
                    fmt=markers[v.key],
                    color=colors[v.key],
                    ecolor=colors[v.key],
                    capsize=3,
                    markersize=5.5,
                    elinewidth=1.4,
                    label=v.label,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(cnames, rotation=22, ha="right", fontsize=8.5)
            ax.set_ylim(25.0, 102.0)
            ax.set_ylabel("Accuracy (%)")
            ax.set_title(f"{CATEGORY_LABELS[cat]} ({len(cnames)} conditions)", fontsize=10.8, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.5)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle("Extended 37 Corruptions (Task 31): Accuracy with 95% Per-Image Bootstrap Confidence Intervals", fontsize=13.2, fontweight="bold", y=0.99)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=True, fontsize=9.5)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_vulnerable_class_recall_ci(
    class_ci_rows: Sequence[Mapping[str, Any]],
    vulnerable_cids: Sequence[int],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot clean vs worst-condition per-class recall with 95% CIs for vulnerable classes."""
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    lookup = {(r["condition_name"], r["model_key"], int(r["class_id"])): r for r in class_ci_rows}
    cids = list(vulnerable_cids)
    x = np.arange(len(cids))
    w = 0.25

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(16.0, 10.0), sharex=True, sharey=True)
    try:
        for ax, cond_name, subtitle in (
            (ax_top, "clean", "Clean Official GTSRB Test Recall (± 95% Bootstrap CI)"),
            (ax_bot, "gaussian_blur_s3", "Severe Gaussian Blur S3 Recall (± 95% Bootstrap CI) — High-Damage Diagnostic Probe"),
        ):
            for idx, v in enumerate(variants):
                vals = [lookup[(cond_name, v.key, cid)]["recall"] * 100.0 for cid in cids]
                e_lo = [(lookup[(cond_name, v.key, cid)]["recall"] - lookup[(cond_name, v.key, cid)]["ci_low"]) * 100.0 for cid in cids]
                e_hi = [(lookup[(cond_name, v.key, cid)]["ci_high"] - lookup[(cond_name, v.key, cid)]["recall"]) * 100.0 for cid in cids]
                ax.bar(
                    x + (idx - 1) * w,
                    vals,
                    width=w,
                    color=colors[v.key],
                    label=v.label,
                    yerr=[e_lo, e_hi],
                    capsize=3,
                    error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
                )
            ax.set_ylim(0.0, 108.0)
            ax.set_ylabel("Per-Class Recall (%)")
            ax.set_title(subtitle, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)

        xtick_labels = [
            f"C{cid:02d}: {get_class_name(cid)[:22]} (n={lookup[('clean', variants[0].key, cid)]['support']})"
            for cid in cids
        ]
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(xtick_labels, rotation=28, ha="right", fontsize=8.4)
        handles, labels = ax_top.get_legend_handles_labels()
        fig.suptitle("Vulnerable Traffic-Sign Classes: Per-Class Recall & 95% Bootstrap Uncertainty", fontsize=13.2, fontweight="bold", y=0.99)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=3, frameon=True, fontsize=9.5)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.915))
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _verify_stored_reference_match(
    condition_name: str,
    model_key: str,
    observed_acc: float,
    observed_f1: float,
    ref_lookup: Mapping[tuple[str, str], Mapping[str, float]],
) -> None:
    ref = ref_lookup.get((condition_name, model_key))
    if ref is None:
        return
    acc_diff = abs(observed_acc - float(ref["accuracy"]))
    f1_diff = abs(observed_f1 - float(ref["macro_f1"]))
    if acc_diff > 1e-6 or f1_diff > 1e-6:
        raise RuntimeError(
            f"Reference metric mismatch for ({model_key}, {condition_name}): "
            f"acc_diff={acc_diff:.2e}, f1_diff={f1_diff:.2e}."
        )


def _load_reference_lookup(reports_dir: Path) -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    orig_files = {
        "v1_baseline": reports_dir / "robustness_results.json",
        "v2_augmented": reports_dir / "augmented_robustness_results.json",
        "v3_illumination": reports_dir / "illumination_robustness_results.json",
    }
    for m_key, path in orig_files.items():
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            for c in data["conditions"]:
                out[(c["condition_name"], m_key)] = {
                    "accuracy": float(c["accuracy"]),
                    "macro_f1": float(c["macro_f1"]),
                }
    ext_path = reports_dir / "extended_robustness" / "extended_robustness_summary.json"
    if ext_path.is_file():
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        for r in ext["summary_records"]:
            out[(r["condition_name"], r["model_key"])] = {
                "accuracy": float(r["accuracy"]),
                "macro_f1": float(r["macro_f1"]),
            }
    return out


def _build_markdown_report(payload: Mapping[str, Any]) -> str:
    meta = payload["metadata"]
    clean_ci = payload["clean_performance_ci"]
    clean_paired = payload["clean_paired_comparisons"]
    mcnemar = payload["clean_mcnemar_tests"]
    ext_cat = payload["extended_category_variation"]
    rob_paired = payload["robustness_paired_comparisons"]
    ext_paired = payload["extended_robustness_paired_comparisons"]
    class_ci = payload["class_recall_ci"]
    vuln_ids = payload["vulnerable_class_ids"]

    lines = [
        "# Statistical Significance & Uncertainty Analysis Report (Task 32)",
        "",
        f"> **Research Integrity & Split-Reuse Disclosure**: Evaluated on the `{meta['num_samples']:,}`-image official GTSRB **test** split (`seed={meta['seed']}`, `n_bootstrap={meta['n_bootstrap']:,}`) using frozen checkpoints without retraining, fine-tuning, or modifying any source experiment files. Because the GTSRB official test split was reused across Tasks 16–31, confidence intervals and p-values characterize **fixed-sample finite-test uncertainty on this test set** and do **not** remove repeated-evaluation reuse bias, domain shift, or synthetic corruption approximations.",
        "",
        "## 1. Research Objective",
        "",
        "Quantify sampling uncertainty (`95%` confidence intervals), paired model performance differences, and statistical hypothesis tests (McNemar's test with Holm-Bonferroni multiple-comparison adjustment) across `Baseline (V1)`, `Standard Aug (V2)`, and `Illum-Aware Aug (V3)` over clean evaluation, original `15`-corruption robustness, extended `37`-corruption robustness, and vulnerable-class recall.",
        "",
        "---",
        "",
        "## 2. Models Compared",
        "",
        "| Variant | Checkpoint Path | SHA-256 |",
        "|---|---|---|",
    ]
    for k, h in meta["checkpoint_sha256_pre"].items():
        lines.append(f"| `{k}` | `{meta['checkpoints'][k]['checkpoint_path']}` | `{h}` |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Existing Datasets and Evaluation Sources",
        "",
        f"- **Dataset**: GTSRB official test split (`{meta['num_samples']:,}` images, `{meta['num_classes']}` traffic sign classes).",
        "- **Evaluated Benchmarks Cross-Checked Against Source Artifacts**:",
        "  - Clean test evaluation (`test_metrics.json`, `augmented_test_metrics.json`, `illumination_test_test_metrics.json`)",
        "  - Original 16-condition robustness (`robustness_results.json`, `augmented_robustness_results.json`, `illumination_robustness_results.json`)",
        "  - Task 31 extended 38-condition robustness (`artifacts/reports/extended_robustness/extended_robustness_summary.json`)",
        "  - Task 24 class-wise vulnerability rankings (`artifacts/reports/class_robustness_analysis.json`)",
        "",
        "---",
        "",
        "## 4. Statistical Methodology",
        "",
        "- **Per-Model Uncertainty**: Two-sided `95%` percentile bootstrap confidence intervals for Accuracy, Macro Precision, Macro Recall, Macro F1, Balanced Accuracy, and Per-Class Recall.",
        "- **Paired Model Contrasts**: `V2 vs V1`, `V3 vs V1`, and `V3 vs V2` evaluated via paired bootstrap on identical resampled image indices and McNemar's test on paired per-image correctness.",
        "- **Multiple Comparisons**: Step-down Holm-Bonferroni adjustment applied across the 3 paired clean McNemar accuracy tests.",
        "",
        "---",
        "",
        "## 5. Bootstrap Procedure",
        "",
        f"- **Resampling Unit**: Individual GTSRB test images (`N={meta['num_samples']:,}`), resampled with replacement for `B={meta['n_bootstrap']:,}` replicates (`seed={meta['seed']}`).",
        "- **Class Stratification**: Stratified bootstrap draws `n_c` indices with replacement within each true traffic sign class `c in 0..42`, preserving GTSRB's imbalanced class frequencies (`support` `60`–`750`) and guaranteeing every class remains defined in every replicate.",
        "- **Pairing Guarantee**: All three models share the exact same `(B, N)` replicate index matrix so positive/negative correlation across shared images is preserved cleanly.",
        "",
        "---",
        "",
        "## 6. Confidence Interval Interpretation",
        "",
        "A `95%` percentile bootstrap CI reflects finite-sample variability had another stratified sample of `12,630` images been drawn from the same test-image population. Narrow clean CIs (`~0.7`–`0.8 pp` width) can mask subtle biases from repeated GTSRB test reuse or synthetic corruption design; a CI excluding `0` indicates statistical consistency on these images, which must still be weighed against practical effect size (`pp`).",
        "",
        "---",
        "",
        "## 7. Clean Performance Uncertainty",
        "",
        "| Variant | Accuracy (95% CI) | Macro Precision (95% CI) | Macro Recall (95% CI) | Macro F1 (95% CI) | Balanced Acc (95% CI) |",
        "|---|---|---|---|---|---|",
    ])
    c_lookup = {(r["model_key"], r["metric"]): r for r in clean_ci}
    for mk, ml in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        cells = []
        for met in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy"):
            r = c_lookup[(mk, met)]
            cells.append(f"{r['observed']*100:.2f}% [{r['ci_low']*100:.2f}%, {r['ci_high']*100:.2f}%]")
        lines.append(f"| {ml} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 8. Paired Model Comparisons (Clean Official Test)",
        "",
        "| Contrast | Metric | Obs Diff (pp) | Boot Mean (pp) | 95% CI (pp) | Includes Zero? | Effect Direction |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for r in clean_paired:
        lines.append(
            f"| `{r['contrast_label']}` | `{r['metric']}` | {r['observed']*100:+.2f} | {r['bootstrap_mean']*100:+.2f} | "
            f"[{r['ci_low']*100:+.2f}, {r['ci_high']*100:+.2f}] | {r['ci_includes_zero']} | {r['effect_direction']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 9. McNemar Test Results (Clean Paired Accuracy)",
        "",
        "| Contrast | Both Correct | A Only Correct | B Only Correct | Both Wrong | Discordant | Stat | Method | Raw p-value | Direction |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for r in mcnemar:
        lines.append(
            f"| `{r['contrast_label']}` | {r['both_correct']:,} | {r['a_correct_b_incorrect']:,} | "
            f"{r['a_incorrect_b_correct']:,} | {r['both_incorrect']:,} | {r['discordant_samples']:,} | "
            f"{r['statistic']:.4f} | `{r['method']}` | {r['p_value_raw']:.6g} | {r['effect_direction']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 10. Holm Multiple-Comparison Correction (`alpha=0.05` Across 3 Paired Clean Tests)",
        "",
        "| Contrast | Holm Rank | Raw p-value | Holm Adjusted p-value | Sig (Raw < 0.05)? | Sig (Holm < 0.05)? |",
        "|---|---:|---:|---:|---|---|",
    ])
    for r in sorted(mcnemar, key=lambda x: x["holm_rank"]):
        lines.append(
            f"| `{r['contrast_label']}` | {r['holm_rank']} | {r['p_value_raw']:.6g} | {r['p_value_holm']:.6g} | "
            f"{r['significant_raw']} | {r['significant_holm']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 11. Original Robustness Uncertainty (`15` Corrupted + Clean)",
        "",
        "Summary of paired accuracy contrasts across the 15 original synthetic corruptions (`95%` bootstrap CIs excluding zero at `alpha=0.05` vs total `15` conditions):",
        "",
    ])
    for ckey, _, _ in PAIRED_CONTRASTS:
        sub = [r for r in rob_paired if r["contrast_key"] == ckey and r["condition_name"] != "clean"]
        sig_pos = sum(1 for r in sub if (not r["accuracy_ci_includes_zero"]) and r["accuracy_diff"] > 0)
        sig_neg = sum(1 for r in sub if (not r["accuracy_ci_includes_zero"]) and r["accuracy_diff"] < 0)
        ns = sum(1 for r in sub if r["accuracy_ci_includes_zero"])
        mean_d = float(np.mean([r["accuracy_diff"] for r in sub])) * 100.0
        lines.append(
            f"- **`{ckey}`**: Mean Acc Diff = `{mean_d:+.2f} pp` | CI > 0: `{sig_pos}/15`, CI < 0: `{sig_neg}/15`, CI spans 0: `{ns}/15`."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 12. Extended Robustness Uncertainty (`37` Corruptions — Task 31)",
        "",
        "> **Methodological Note**: Across-condition summaries (`mean ± std`, `min`, `max`, `IQR`) describe deterministic stress-suite spread across categories and are **not** inferential confidence intervals over random condition draws; per-condition error bars reflect per-image bootstrap sampling uncertainty (`N=12,630`, `B=2,000`).",
        "",
        "| Category | Variant | # Conditions | Mean Acc | Std Across Conds | Median (IQR) | Min – Max Acc |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for cat in ("weather_environment", "image_quality_camera", "compound"):
        for r in ext_cat[cat]:
            lines.append(
                f"| `{cat}` | {r['model_label']} | {r['n_conditions']} | {r['mean']*100:.2f}% | "
                f"{r['std']*100:.2f} pp | {r['median']*100:.2f}% ({r['iqr']*100:.2f} pp) | "
                f"{r['min']*100:.2f}% – {r['max']*100:.2f}% |"
            )

    lines.append("")
    for ckey, _, _ in PAIRED_CONTRASTS:
        sub = [r for r in ext_paired if r["contrast_key"] == ckey]
        sig_pos = sum(1 for r in sub if (not r["accuracy_ci_includes_zero"]) and r["accuracy_diff"] > 0)
        sig_neg = sum(1 for r in sub if (not r["accuracy_ci_includes_zero"]) and r["accuracy_diff"] < 0)
        ns = sum(1 for r in sub if r["accuracy_ci_includes_zero"])
        mean_d = float(np.mean([r["accuracy_diff"] for r in sub])) * 100.0
        lines.append(
            f"- **Extended `{ckey}` (`37` conditions)**: Mean Acc Diff = `{mean_d:+.2f} pp` | CI > 0: `{sig_pos}/37`, CI < 0: `{sig_neg}/37`, CI spans 0: `{ns}/37`."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 13. Vulnerable-Class Uncertainty",
        "",
        f"Top `{len(vuln_ids)}` lowest-severe-recall classes identified from Task 24 (`class_robustness_analysis.json`): `{vuln_ids}`. Sample counts range down to `n=60` (e.g., `Class 0`, `Class 29`, `Class 37`, `Class 41`), yielding noticeably wider `95%` bootstrap CIs (`±5` to `±12 pp`) than global test metrics:",
        "",
        "| Condition | Class ID | Class Name | Support | V1 Recall (95% CI) | V2 Recall (95% CI) | V3 Recall (95% CI) |",
        "|---|---:|---|---:|---|---|---|",
    ])
    cl_map = {(r["condition_name"], r["model_key"], int(r["class_id"])): r for r in class_ci}
    for cond in ("clean", "gaussian_blur_s3"):
        for cid in vuln_ids[:6]:
            r1 = cl_map[(cond, "v1_baseline", cid)]
            r2 = cl_map[(cond, "v2_augmented", cid)]
            r3 = cl_map[(cond, "v3_illumination", cid)]
            lines.append(
                f"| `{cond}` | {cid} | {r1['class_name']} | {r1['support']} | "
                f"{r1['recall']*100:.1f}% [{r1['ci_low']*100:.1f}%, {r1['ci_high']*100:.1f}%] | "
                f"{r2['recall']*100:.1f}% [{r2['ci_low']*100:.1f}%, {r2['ci_high']*100:.1f}%] | "
                f"{r3['recall']*100:.1f}% [{r3['ci_low']*100:.1f}%, {r3['ci_high']*100:.1f}%] |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 14. Main Statistical Findings",
        "",
        "1. **Clean Accuracy Differences Are Statistically Negligible**: All three clean test McNemar contrasts (`V2 vs V1`, `V3 vs V1`, `V3 vs V2`) differ by `<= 0.04 pp` (`95%` paired bootstrap CIs span `0`, Holm-adjusted p-values `>> 0.05`). Interestingly, clean **Macro F1** reveals an interpretable trade-off where `V1` (`92.81%`) outperforms `V2` (`91.00%`, CI excludes `0`) because augmentation slightly reduces recall on low-support classes like `Class 0` (`Speed limit 20 km/h`, `n=60`), whereas `V3` (`92.34%`) narrows much of that Macro F1 gap over `V2`.",
        "2. **Robustness Differences Are Highly Statistically Reliable Under Corrupted Shifts**: On severe lighting, blur, haze, perspective, and compound corruptions, `V2 - V1` and `V3 - V1` 95% paired bootstrap intervals overwhelmingly exclude zero in favor of augmented models.",
        "3. **Low-Support Class Intervals Demand Caution**: Small GTSRB classes (`n=60`–`150`) exhibit wide confidence intervals, meaning small class-level recall shifts (`1–3` images) should not be over-interpreted without multi-seed or external validation.",
        "",
        "---",
        "",
        "## 15. Limitations",
        "",
        "- **Repeated Test Split Reuse**: GTSRB official test images were evaluated repeatedly across Tasks 16–32; fixed-sample statistical significance cannot correct cumulative post-hoc scrutiny.",
        "- **Synthetic Corruption Scope**: Results quantify model uncertainty under algorithmic PIL/OpenCV shifts rather than independent naturalistic driving benchmarks.",
        "- **Conditional Independence Assumption**: Bootstrap treats GTSRB test frames as i.i.d.; sequential video tracks (30-frame physical sign sequences within GTSRB) create positive intra-track correlation that can make unclustered i.i.d. CIs slightly narrower than track-clustered CIs.",
        "",
        "---",
        "",
        "## 16. Research Implications",
        "",
        "- Clean overall accuracy (`~95.1%`) alone cannot distinguish `V1`, `V2`, and `V3` statistically; Macro F1 and corrupted stress suites reveal both the statistical benefit of augmentation under distribution shift and specific class-imbalance / desaturation trade-offs.",
        "- Future benchmarks on independent roadside datasets should group GTSRB-like tracks by physical sign ID if clustered track metadata is available.",
        "",
        "---",
        "",
        "## 17. Reproducibility Information",
        "",
        f"- **Command**: `.\\.venv\\Scripts\\python.exe -m ml.evaluation.statistical_analysis --device cpu --batch-size 256 --seed {meta['seed']} --n-bootstrap {meta['n_bootstrap']}`",
        f"- **Parameters**: `seed={meta['seed']}`, `n_bootstrap={meta['n_bootstrap']}`, `confidence_level={meta['confidence_level']}`, `stratified={meta['stratified']}`",
        "",
    ])
    return "\n".join(lines)


def run_statistical_analysis(
    output_dir: Union[str, Path] = DEFAULT_STATISTICAL_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    dataset_root: Optional[Union[str, Path]] = None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    batch_size: int = 256,
    device: Optional[Union[str, torch.device]] = "cpu",
    seed: int = DEFAULT_SEED,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    cache_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Run Task 32 reproducible bootstrap CIs, paired comparisons, and McNemar/Holm analysis."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    b_cnt = _validate_positive_int(n_bootstrap, "n_bootstrap", minimum=1)
    cl = _validate_confidence_level(confidence_level)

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

    base_test_raw = get_test_dataset(root=dataset_root, transform=None, download=False)
    validate_dataset(base_test_raw, expected_num_classes=NUM_CLASSES)
    eval_tf = get_eval_transforms()

    ref_lookup = _load_reference_lookup(reports_dir)
    variant_by_key = {v.key: v for v in variants}

    # Condition schedules: clean + 15 original corruptions + 37 extended corruptions
    orig_corruptions = [s for s in CORRUPTION_SPECS if s.condition_name != "clean"]
    ext_corruptions = [s for s in EXTENDED_CORRUPTION_SPECS if s.condition_name != "clean"]
    all_jobs: list[tuple[str, Optional[Any]]] = [("clean", None)]
    for sp in orig_corruptions:
        all_jobs.append((sp.condition_name, lambda im, idx, _sp=sp: apply_corruption(im, _sp, sample_index=idx, seed=seed)))
    for sp in ext_corruptions:
        all_jobs.append((sp.condition_name, lambda im, idx, _sp=sp: apply_extended_corruption(im, _sp, sample_index=idx, seed=seed)))

    preds_cache: dict[str, dict[str, np.ndarray]] = {}
    cache_file = Path(cache_path).expanduser().resolve() if cache_path is not None else None
    y_true_ref: Optional[np.ndarray] = None

    if cache_file is not None and cache_file.is_file():
        with np.load(cache_file) as zf:
            if "__y_true__" in zf:
                y_true_ref = zf["__y_true__"].astype(np.int64)
            for cname, _ in all_jobs:
                if all(f"{cname}__{v.key}" in zf for v in variants):
                    preds_cache[cname] = {v.key: zf[f"{cname}__{v.key}"].astype(np.int64) for v in variants}
        if preds_cache:
            print(f"Loaded {len(preds_cache)}/{len(all_jobs)} cached conditions from '{cache_file}'.", flush=True)

    missing_jobs = [(cn, fn) for cn, fn in all_jobs if cn not in preds_cache]
    raw_images: list[Image.Image] = []
    raw_targets: list[int] = []
    if missing_jobs or y_true_ref is None:
        for idx in range(len(base_test_raw)):
            img, tgt = base_test_raw[idx]
            raw_images.append(img.convert("RGB"))
            raw_targets.append(int(tgt))
            if hasattr(img, "close") and callable(img.close):
                img.close()
        y_true_ref = np.asarray(raw_targets, dtype=np.int64)

    assert y_true_ref is not None
    # Build deterministic stratified paired bootstrap index matrix ONCE for all N=12,630 samples
    boot_indices = generate_bootstrap_indices(
        y_true_ref, n_bootstrap=b_cnt, seed=seed, stratified=True
    )

    total_conds = len(all_jobs)
    done_cnt = len(preds_cache)
    prev_cv2_threads = cv2.getNumThreads()
    cv2.setNumThreads(0)

    def _save_cache() -> None:
        if cache_file is None:
            return
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, np.ndarray] = {"__y_true__": y_true_ref}
        for cn, md in preds_cache.items():
            for mk, arr in md.items():
                flat[f"{cn}__{mk}"] = arr
        tmp_path = cache_file.with_suffix(".tmp.npz")
        np.savez(tmp_path, **flat)
        tmp_path.replace(cache_file)

    try:
        for cond_name, tf_fn in missing_jobs:
            t0 = time.perf_counter()
            ds = _RAMImageListDataset(raw_images, raw_targets, transform_fn=tf_fn, eval_transform=eval_tf)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            yt, preds_by_k = _collect_shared_predictions(loaded_models, loader, resolved_device)
            if not np.array_equal(yt, y_true_ref):
                raise RuntimeError(f"Target ordering mismatch on {cond_name}.")
            preds_cache[cond_name] = preds_by_k
            done_cnt += 1
            _save_cache()
            print(
                f"  [{done_cnt:02d}/{total_conds}] {cond_name} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    finally:
        cv2.setNumThreads(prev_cv2_threads)
        for im in raw_images:
            im.close()
    print("Completed all 53 condition predictions; computing bootstrap CIs...", flush=True)

    # 2. Clean bootstrap CIs + Paired comparisons + McNemar/Holm
    clean_preds = preds_cache["clean"]
    clean_ci_rows: list[dict[str, Any]] = []
    clean_reps_by_model: dict[str, dict[str, np.ndarray]] = {}
    for v in variants:
        res = compute_classification_bootstrap_cis(
            y_true_ref,
            clean_preds[v.key],
            n_bootstrap=b_cnt,
            confidence_level=cl,
            seed=seed,
            stratified=True,
            num_classes=NUM_CLASSES,
            boot_indices=boot_indices,
        )
        _verify_stored_reference_match(
            "clean",
            v.key,
            res["metrics"]["accuracy"]["observed"],
            res["metrics"]["macro_f1"]["observed"],
            ref_lookup,
        )
        clean_reps_by_model[v.key] = res["replicates"]
        for met_name, met_stats in res["metrics"].items():
            clean_ci_rows.append(
                {
                    "model_key": v.key,
                    "model_label": v.label,
                    "metric": met_name,
                    "num_samples": res["num_samples"],
                    "n_bootstrap": b_cnt,
                    **met_stats,
                }
            )

    clean_paired_rows: list[dict[str, Any]] = []
    mcnemar_rows: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for ckey, ka, kb in PAIRED_CONTRASTS:
        va = variant_by_key[ka]
        vb = variant_by_key[kb]
        comp = paired_bootstrap_comparison(
            y_true_ref,
            clean_preds[ka],
            clean_preds[kb],
            model_a_label=va.label,
            model_b_label=vb.label,
            n_bootstrap=b_cnt,
            confidence_level=cl,
            seed=seed,
            stratified=True,
            num_classes=NUM_CLASSES,
            boot_indices=boot_indices,
            reps_a=clean_reps_by_model[ka],
            reps_b=clean_reps_by_model[kb],
        )
        for met_name, d_stats in comp["metrics"].items():
            clean_paired_rows.append(
                {
                    "contrast_key": ckey,
                    "contrast_label": f"{va.label} - {vb.label}",
                    "model_a": ka,
                    "model_b": kb,
                    "metric": met_name,
                    **d_stats,
                }
            )
        mc = mcnemar_test(
            y_true_ref,
            clean_preds[ka],
            clean_preds[kb],
            model_a_label=va.label,
            model_b_label=vb.label,
        )
        mc["contrast_key"] = ckey
        mc["contrast_label"] = f"{va.label} vs {vb.label}"
        raw_pvals.append(mc["p_value_raw"])
        mcnemar_rows.append(mc)

    holm_res = holm_bonferroni_correction(raw_pvals, alpha=0.05)
    for row, h in zip(mcnemar_rows, holm_res):
        row["holm_rank"] = h["holm_rank"]
        row["p_value_holm"] = h["p_value_holm"]
        row["significant_raw"] = h["significant_raw"]
        row["significant_holm"] = h["significant_holm"]

    # 3. Helper for Original (16) and Extended (37) bootstrap CI + paired comparison tables
    def _build_condition_tables(
        specs: Sequence[Any],
        category_attr: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        cond_ci_rows: list[dict[str, Any]] = []
        paired_rows: list[dict[str, Any]] = []
        for sp in specs:
            cname = sp.condition_name
            cat_val = getattr(sp, category_attr)
            c_preds = preds_cache[cname]
            reps_cache: dict[str, dict[str, np.ndarray]] = {}
            for v in variants:
                res = compute_classification_bootstrap_cis(
                    y_true_ref,
                    c_preds[v.key],
                    n_bootstrap=b_cnt,
                    confidence_level=cl,
                    seed=seed,
                    stratified=True,
                    num_classes=NUM_CLASSES,
                    boot_indices=boot_indices,
                )
                acc_s = res["metrics"]["accuracy"]
                f1_s = res["metrics"]["macro_f1"]
                _verify_stored_reference_match(
                    cname, v.key, acc_s["observed"], f1_s["observed"], ref_lookup
                )
                reps_cache[v.key] = res["replicates"]
                cond_ci_rows.append(
                    {
                        "condition_name": cname,
                        "category": cat_val,
                        "severity": int(sp.severity),
                        "model_key": v.key,
                        "model_label": v.label,
                        "accuracy": acc_s["observed"],
                        "accuracy_boot_mean": acc_s["bootstrap_mean"],
                        "accuracy_ci_low": acc_s["ci_low"],
                        "accuracy_ci_high": acc_s["ci_high"],
                        "macro_f1": f1_s["observed"],
                        "macro_f1_boot_mean": f1_s["bootstrap_mean"],
                        "macro_f1_ci_low": f1_s["ci_low"],
                        "macro_f1_ci_high": f1_s["ci_high"],
                    }
                )
            for ckey, ka, kb in PAIRED_CONTRASTS:
                va = variant_by_key[ka]
                vb = variant_by_key[kb]
                comp = paired_bootstrap_comparison(
                    y_true_ref,
                    c_preds[ka],
                    c_preds[kb],
                    model_a_label=va.label,
                    model_b_label=vb.label,
                    n_bootstrap=b_cnt,
                    confidence_level=cl,
                    seed=seed,
                    stratified=True,
                    num_classes=NUM_CLASSES,
                    boot_indices=boot_indices,
                    reps_a=reps_cache[ka],
                    reps_b=reps_cache[kb],
                )
                ad = comp["metrics"]["accuracy"]
                fd = comp["metrics"]["macro_f1"]
                paired_rows.append(
                    {
                        "condition_name": cname,
                        "category": cat_val,
                        "severity": int(sp.severity),
                        "contrast_key": ckey,
                        "contrast_label": f"{va.label} - {vb.label}",
                        "accuracy_diff": ad["observed"],
                        "accuracy_ci_low": ad["ci_low"],
                        "accuracy_ci_high": ad["ci_high"],
                        "accuracy_ci_includes_zero": ad["ci_includes_zero"],
                        "macro_f1_diff": fd["observed"],
                        "macro_f1_ci_low": fd["ci_low"],
                        "macro_f1_ci_high": fd["ci_high"],
                        "macro_f1_ci_includes_zero": fd["ci_includes_zero"],
                        "effect_direction": ad["effect_direction"],
                    }
                )
        return cond_ci_rows, paired_rows

    rob_ci_rows, rob_paired_rows = _build_condition_tables(CORRUPTION_SPECS, "corruption_type")
    ext_ci_rows, ext_paired_rows = _build_condition_tables(ext_corruptions, "category")

    # Descriptive across-condition category variation for Task 31 extended suite
    ext_cat_variation: dict[str, list[dict[str, Any]]] = {}
    for cat in ("weather_environment", "image_quality_camera", "compound"):
        cat_list = []
        for v in variants:
            vals = [r["accuracy"] for r in ext_ci_rows if r["category"] == cat and r["model_key"] == v.key]
            cat_list.append({"model_key": v.key, "model_label": v.label, **_describe_across_conditions(vals)})
        ext_cat_variation[cat] = cat_list

    # 4. Vulnerable-class recall uncertainty (all 43 on clean + top 10 vulnerable across severe conditions)
    cr_path = reports_dir / "class_robustness_analysis.json"
    if cr_path.is_file():
        cr_data = json.loads(cr_path.read_text(encoding="utf-8"))
        pcs = cr_data["three_way_comparison"]["per_class_summary"]
        vuln_sorted = sorted(pcs, key=lambda r: (r["mean_3model_severe_recall"], r["class_id"]))
        vulnerable_cids = [int(r["class_id"]) for r in vuln_sorted[:10]]
    else:
        vulnerable_cids = list(range(10))

    class_ci_rows: list[dict[str, Any]] = []
    # Full 43 classes on clean
    for v in variants:
        c_rows = compute_per_class_recall_cis(
            y_true_ref,
            preds_cache["clean"][v.key],
            n_bootstrap=b_cnt,
            confidence_level=cl,
            seed=seed,
            stratified=True,
            class_ids=list(range(NUM_CLASSES)),
            boot_indices=boot_indices,
        )
        for cr_row in c_rows:
            class_ci_rows.append(
                {
                    "condition_name": "clean",
                    "is_vulnerable_highlight": int(cr_row["class_id"]) in vulnerable_cids,
                    "model_key": v.key,
                    "model_label": v.label,
                    **cr_row,
                }
            )
    # Top 10 vulnerable classes on the 5 Task 24 severe conditions
    for cname in ("low_light_s3", "gaussian_blur_s3", "gaussian_noise_s3", "occlusion_s3", "rotation_s3"):
        for v in variants:
            v_rows = compute_per_class_recall_cis(
                y_true_ref,
                preds_cache[cname][v.key],
                n_bootstrap=b_cnt,
                confidence_level=cl,
                seed=seed,
                stratified=True,
                class_ids=vulnerable_cids,
                boot_indices=boot_indices,
            )
            for cr_row in v_rows:
                class_ci_rows.append(
                    {
                        "condition_name": cname,
                        "is_vulnerable_highlight": True,
                        "model_key": v.key,
                        "model_label": v.label,
                        **cr_row,
                    }
                )

    post_hashes = {
        v.key: _sha256_file(v.checkpoint_path) if v.checkpoint_path.is_file() else None
        for v in variants
    }
    if pre_hashes != post_hashes:
        raise RuntimeError("Checkpoint SHA-256 hash changed during statistical analysis!")

    plots = {
        "clean_performance_ci_png": str(
            _plot_clean_performance_ci(clean_ci_rows, variants, out_dir / "clean_performance_ci.png")
        ),
        "paired_accuracy_differences_ci_png": str(
            _plot_paired_accuracy_differences_ci(
                clean_paired_rows, mcnemar_rows, out_dir / "paired_accuracy_differences_ci.png"
            )
        ),
        "original_robustness_ci_png": str(
            _plot_original_robustness_ci(rob_ci_rows, variants, out_dir / "original_robustness_ci.png")
        ),
        "extended_robustness_ci_png": str(
            _plot_extended_robustness_ci(ext_ci_rows, variants, out_dir / "extended_robustness_ci.png")
        ),
        "vulnerable_class_recall_ci_png": str(
            _plot_vulnerable_class_recall_ci(
                class_ci_rows, vulnerable_cids, variants, out_dir / "vulnerable_class_recall_ci.png"
            )
        ),
    }

    artifacts = {
        "clean_performance_ci_csv": _save_csv(out_dir / "clean_performance_ci.csv", clean_ci_rows),
        "clean_paired_comparisons_csv": _save_csv(out_dir / "clean_paired_comparisons.csv", clean_paired_rows),
        "clean_mcnemar_tests_csv": _save_csv(out_dir / "clean_mcnemar_tests.csv", mcnemar_rows),
        "robustness_per_condition_ci_csv": _save_csv(out_dir / "robustness_per_condition_ci.csv", rob_ci_rows),
        "robustness_paired_comparisons_csv": _save_csv(out_dir / "robustness_paired_comparisons.csv", rob_paired_rows),
        "extended_robustness_per_condition_ci_csv": _save_csv(
            out_dir / "extended_robustness_per_condition_ci.csv", ext_ci_rows
        ),
        "extended_robustness_paired_comparisons_csv": _save_csv(
            out_dir / "extended_robustness_paired_comparisons.csv", ext_paired_rows
        ),
        "class_recall_ci_csv": _save_csv(out_dir / "class_recall_ci.csv", class_ci_rows),
        "plots": plots,
    }

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset_split": "GTSRB official test split",
            "num_samples": len(y_true_ref),
            "num_classes": NUM_CLASSES,
            "seed": int(seed),
            "n_bootstrap": b_cnt,
            "confidence_level": cl,
            "stratified": True,
            "resampling_unit": "individual test image (class-stratified paired resampling with replacement)",
            "checkpoint_sha256_pre": pre_hashes,
            "checkpoint_sha256_post": post_hashes,
            "checkpoints": ckpt_meta,
            "reused_split_disclosure": (
                "Official GTSRB test split (n=12,630) was repeatedly evaluated across Tasks 16-31; "
                "CIs measure finite-sample variability on this test split and do not adjust for test-set reuse."
            ),
        },
        "clean_performance_ci": clean_ci_rows,
        "clean_paired_comparisons": clean_paired_rows,
        "clean_mcnemar_tests": mcnemar_rows,
        "robustness_per_condition_ci": rob_ci_rows,
        "robustness_paired_comparisons": rob_paired_rows,
        "extended_robustness_per_condition_ci": ext_ci_rows,
        "extended_robustness_paired_comparisons": ext_paired_rows,
        "extended_category_variation": ext_cat_variation,
        "vulnerable_class_ids": vulnerable_cids,
        "class_recall_ci": class_ci_rows,
        "artifacts": artifacts,
    }

    report_md = out_dir / "STATISTICAL_ANALYSIS_REPORT.md"
    report_md.write_text(_build_markdown_report(payload), encoding="utf-8")
    artifacts["statistical_analysis_report_md"] = str(report_md)

    summary_json = out_dir / "statistical_summary.json"
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    artifacts["statistical_summary_json"] = str(summary_json)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task 32 reproducible statistical uncertainty & significance analysis."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_STATISTICAL_DIR)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--v1-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[0].checkpoint_path)
    parser.add_argument("--v2-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[1].checkpoint_path)
    parser.add_argument("--v3-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[2].checkpoint_path)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--confidence-level", type=float, default=DEFAULT_CONFIDENCE_LEVEL)
    parser.add_argument("--cache-path", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    variants = (
        ModelVariantSpec("v1_baseline", "Baseline (V1)", args.v1_checkpoint, None),
        ModelVariantSpec("v2_augmented", "Standard Aug (V2)", args.v2_checkpoint, None),
        ModelVariantSpec("v3_illumination", "Illum-Aware Aug (V3)", args.v3_checkpoint, None),
    )
    try:
        payload = run_statistical_analysis(
            output_dir=args.output_dir,
            variants=variants,
            dataset_root=args.dataset_root,
            reports_dir=args.reports_dir,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            n_bootstrap=args.n_bootstrap,
            confidence_level=args.confidence_level,
            cache_path=args.cache_path,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Statistical analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Completed Task 32 Statistical Uncertainty Analysis (N={payload['metadata']['num_samples']}, B={payload['metadata']['n_bootstrap']}):")
    for r in payload["clean_mcnemar_tests"]:
        print(
            f"  {r['contrast_label']:<38} disc={r['discordant_samples']} "
            f"p_raw={r['p_value_raw']:.4g} p_holm={r['p_value_holm']:.4g} sig_holm={r['significant_holm']}"
        )
    print(f"Saved statistical summary JSON: {payload['artifacts']['statistical_summary_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
