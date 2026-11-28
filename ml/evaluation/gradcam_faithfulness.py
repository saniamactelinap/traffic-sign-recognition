"""Quantitative Grad-CAM faithfulness evaluation via controlled progressive perturbations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.evaluation.class_robustness import (
    DEFAULT_MODEL_VARIANTS,
    SELECTED_CONDITIONS,
    ModelVariantSpec,
)
from ml.evaluation.error_analysis import CLASS_TO_CATEGORY
from ml.evaluation.evaluate import DEFAULT_REPORTS_DIR, load_checkpoint_model
from ml.evaluation.gradcam import GradCAM, GradCAMResult
from ml.evaluation.robustness import CORRUPTION_SPECS, DEFAULT_SEED, apply_corruption
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

DEFAULT_FAITHFULNESS_DIR: Path = DEFAULT_REPORTS_DIR / "gradcam_faithfulness"
SPEC_BY_NAME = {spec.condition_name: spec for spec in CORRUPTION_SPECS}

DEFAULT_PATCH_SIZE: int = 4
DEFAULT_FRACTIONS: tuple[float, ...] = tuple(round(i * 0.1, 1) for i in range(11))
DELETION_STRATEGIES: tuple[str, ...] = (
    "high_gradcam",
    "random",
    "uniform_spatial",
    "low_gradcam",
)
INSERTION_STRATEGIES: tuple[str, ...] = (
    "high_gradcam",
    "random",
    "low_gradcam",
)

RESILIENT_CLASSES: tuple[int, ...] = (12, 14, 25, 33, 38)
VULNERABLE_CLASSES: tuple[int, ...] = (0, 8, 20, 30, 31, 42)
REPRESENTATIVE_EXTRA_CLASSES: tuple[int, ...] = (4, 5, 10, 18)
STRATIFIED_CLASSES: tuple[int, ...] = (
    RESILIENT_CLASSES + VULNERABLE_CLASSES + REPRESENTATIVE_EXTRA_CLASSES
)


@dataclass(frozen=True)
class FaithfulnessSampleSpec:
    """Reproducibly selected test-set sample for faithfulness evaluation."""

    sample_index: int
    true_class_id: int
    true_class_name: str
    visual_category: str
    robustness_group: str
    selection_stratum: str


def _classify_robustness_group(class_id: int) -> str:
    if class_id in RESILIENT_CLASSES:
        return "resilient"
    if class_id in VULNERABLE_CLASSES:
        return "vulnerable"
    return "other"


def _classify_confidence_stratum(prob: float) -> str:
    if prob >= 0.85:
        return "high (>=0.85)"
    if prob >= 0.50:
        return "medium [0.50, 0.85)"
    return "low (<0.50)"


def select_stratified_test_samples(
    dataset: Any,
    models: Mapping[str, nn.Module],
    eval_transform: Any,
    samples_per_class: int = 3,
    misclassified_quota: int = 15,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> list[FaithfulnessSampleSpec]:
    """Deterministically sample resilient, vulnerable, and clean-misclassified images."""
    if samples_per_class <= 0 or misclassified_quota < 0:
        raise ValueError("samples_per_class must be > 0 and misclassified_quota >= 0.")

    rng = np.random.default_rng(seed)
    n_total = len(dataset)
    if n_total == 0:
        raise ValueError("Dataset is empty.")

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_total):
        label = int(dataset.targets[idx]) if hasattr(dataset, "targets") else int(dataset[idx][1])
        by_class[label].append(idx)

    selected_indices: set[int] = set()
    specs: list[FaithfulnessSampleSpec] = []

    for cid in STRATIFIED_CLASSES:
        pool = by_class.get(cid, [])
        if len(pool) < samples_per_class:
            raise ValueError(f"Insufficient samples in class {cid}: {len(pool)} < {samples_per_class}.")
        chosen = sorted(int(x) for x in rng.choice(pool, size=samples_per_class, replace=False))
        for idx in chosen:
            selected_indices.add(idx)
            specs.append(
                FaithfulnessSampleSpec(
                    sample_index=idx,
                    true_class_id=cid,
                    true_class_name=get_class_name(cid),
                    visual_category=CLASS_TO_CATEGORY.get(cid, "other"),
                    robustness_group=_classify_robustness_group(cid),
                    selection_stratum=f"class_stratified_{_classify_robustness_group(cid)}",
                )
            )

    if misclassified_quota > 0:
        # Deterministically scan remaining indices in shuffled order and include the
        # first misclassified_quota clean samples where >=1 model predicts wrong.
        remaining = np.array([i for i in range(n_total) if i not in selected_indices], dtype=np.int64)
        rng.shuffle(remaining)
        dev = torch.device(device)
        mis_added = 0
        for raw_idx in remaining.tolist():
            img, label = dataset[raw_idx]
            x = eval_transform(img.convert("RGB")).unsqueeze(0).to(dev)
            y_true = int(label)
            any_wrong = False
            with torch.inference_mode():
                for model in models.values():
                    pred = int(model(x).argmax(dim=1).item())
                    if pred != y_true:
                        any_wrong = True
                        break
            if any_wrong:
                selected_indices.add(raw_idx)
                specs.append(
                    FaithfulnessSampleSpec(
                        sample_index=raw_idx,
                        true_class_id=y_true,
                        true_class_name=get_class_name(y_true),
                        visual_category=CLASS_TO_CATEGORY.get(y_true, "other"),
                        robustness_group=_classify_robustness_group(y_true),
                        selection_stratum="clean_misclassified_pool",
                    )
                )
                mis_added += 1
                if mis_added >= misclassified_quota:
                    break

    specs.sort(key=lambda s: s.sample_index)
    return specs


def compute_region_scores(heatmap: np.ndarray, patch_size: int = DEFAULT_PATCH_SIZE) -> np.ndarray:
    """Partition a 2D heatmap into non-overlapping ``patch_size x patch_size`` mean scores."""
    heat = np.asarray(heatmap, dtype=np.float32)
    if heat.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {heat.shape}.")
    if patch_size <= 0 or heat.shape[0] % patch_size != 0 or heat.shape[1] % patch_size != 0:
        raise ValueError(
            f"Heatmap shape {heat.shape} must be divisible by positive patch_size={patch_size}."
        )
    if not bool(np.isfinite(heat).all()):
        raise ValueError("Heatmap contains non-finite values.")

    gh = heat.shape[0] // patch_size
    gw = heat.shape[1] // patch_size
    blocks = heat.reshape(gh, patch_size, gw, patch_size).transpose(0, 2, 1, 3)
    return blocks.mean(axis=(2, 3)).reshape(-1).astype(np.float32)


def uniform_spatial_order(grid_h: int, grid_w: int) -> np.ndarray:
    """Return a deterministic spatially dispersed ordering of ``grid_h * grid_w`` blocks."""
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("Grid dimensions must be positive.")

    def _bit_reverse_key(r: int, c: int) -> tuple[int, int, int, int]:
        # Recursive quadrant/strided priority so early prefixes spread evenly across the grid
        bits = max(grid_h, grid_w).bit_length()
        score = 0
        for b in range(bits):
            r_bit = (r >> b) & 1
            c_bit = (c >> b) & 1
            score = (score << 2) | (r_bit << 1) | (c_bit ^ r_bit)
        return (score, r, c, r * grid_w + c)

    coords = [_bit_reverse_key(r, c) for r in range(grid_h) for c in range(grid_w)]
    coords.sort()
    return np.asarray([item[3] for item in coords], dtype=np.int64)


def rank_regions_for_strategy(
    region_scores: np.ndarray,
    grid_shape: tuple[int, int],
    strategy: str,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Return a full permutation of region indices ``0..N-1`` for ``strategy``."""
    n_regions = int(region_scores.shape[0])
    gh, gw = grid_shape
    if gh * gw != n_regions:
        raise ValueError(f"grid_shape {grid_shape} incompatible with {n_regions} regions.")

    if strategy == "high_gradcam":
        # Stable descending order by score, deterministic tie-break by index
        return np.argsort(-region_scores, kind="mergesort").astype(np.int64)
    if strategy == "low_gradcam":
        # Stable ascending order by score, deterministic tie-break by index
        return np.argsort(region_scores, kind="mergesort").astype(np.int64)
    if strategy == "random":
        rng = np.random.default_rng(int(seed))
        return rng.permutation(n_regions).astype(np.int64)
    if strategy == "uniform_spatial":
        return uniform_spatial_order(gh, gw)
    raise ValueError(f"Unsupported perturbation strategy: {strategy!r}.")


def build_perturbation_mask(
    region_order: Sequence[int],
    num_selected: int,
    image_shape: tuple[int, int],
    patch_size: int = DEFAULT_PATCH_SIZE,
    mode: str = "deletion",
) -> torch.Tensor:
    """Build a binary spatial retention mask ``(1, 1, H, W)`` in ``{0.0, 1.0}``.

    In ``"deletion"`` mode, the first ``num_selected`` regions are zeroed (``0.0``)
    and the rest are kept (``1.0``). In ``"insertion"`` mode, the first
    ``num_selected`` regions are kept (``1.0``) and the rest are masked (``0.0``).
    """
    h, w = image_shape
    gh, gw = h // patch_size, w // patch_size
    n_regions = gh * gw
    if num_selected < 0 or num_selected > n_regions:
        raise ValueError(f"num_selected={num_selected} out of [0, {n_regions}].")
    if mode not in ("deletion", "insertion"):
        raise ValueError(f"mode must be 'deletion' or 'insertion', got {mode!r}.")

    active = np.ones(n_regions, dtype=np.float32) if mode == "deletion" else np.zeros(n_regions, dtype=np.float32)
    if num_selected > 0:
        chosen = np.asarray(region_order[:num_selected], dtype=np.int64)
        active[chosen] = 0.0 if mode == "deletion" else 1.0

    grid_mask = active.reshape(gh, gw)
    pixel_mask = np.repeat(np.repeat(grid_mask, patch_size, axis=0), patch_size, axis=1)
    return torch.from_numpy(pixel_mask).unsqueeze(0).unsqueeze(0)


def compute_curve_auc(fractions: Sequence[float], values: Sequence[float]) -> float:
    """Compute trapezoidal Area Under the Curve over normalized fraction axis ``[0, 1]``."""
    fx = np.asarray(fractions, dtype=np.float64)
    vy = np.asarray(values, dtype=np.float64)
    if fx.ndim != 1 or vy.ndim != 1 or len(fx) != len(vy) or len(fx) < 2:
        raise ValueError("fractions and values must be matching 1D sequences of length >= 2.")
    if not (bool(np.isfinite(fx).all()) and bool(np.isfinite(vy).all())):
        raise ValueError("fractions and values must be finite.")
    return float(np.trapezoid(vy, fx))


def evaluate_perturbation_curves(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    orig_prob: float,
    orig_logit: float,
    region_order: Sequence[int],
    mode: str = "deletion",
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    patch_size: int = DEFAULT_PATCH_SIZE,
    baseline_value: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a progressive deletion or insertion curve in a single batched pass."""
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(f"Expected input_tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}.")
    h, w = int(input_tensor.shape[2]), int(input_tensor.shape[3])
    n_regions = (h // patch_size) * (w // patch_size)
    counts = [int(round(f * n_regions)) for f in fractions]

    masks = torch.cat(
        [
            build_perturbation_mask(
                region_order, k, image_shape=(h, w), patch_size=patch_size, mode=mode
            )
            for k in counts
        ],
        dim=0,
    ).to(device=input_tensor.device, dtype=input_tensor.dtype)

    base = torch.full_like(input_tensor, float(baseline_value))
    perturbed_batch = input_tensor * masks + base * (1.0 - masks)

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            logits = model(perturbed_batch)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
    finally:
        model.train(was_training)

    prob_curve = [float(p) for p in probs[:, target_class].cpu().tolist()]
    logit_curve = [float(z) for z in logits[:, target_class].cpu().tolist()]
    pred_list = [int(c) for c in preds.cpu().tolist()]
    pred_changed = [1.0 if c != target_class else 0.0 for c in pred_list]
    prob_drop_curve = [float(orig_prob - p) for p in prob_curve]
    logit_drop_curve = [float(orig_logit - z) for z in logit_curve]

    idx_20 = list(fractions).index(0.2) if 0.2 in fractions else 1
    idx_50 = list(fractions).index(0.5) if 0.5 in fractions else len(fractions) // 2

    auc = compute_curve_auc(fractions, prob_curve)
    drop_auc = compute_curve_auc(fractions, prob_drop_curve)
    pred_change_auc = compute_curve_auc(fractions, pred_changed)

    return {
        "fractions": [float(f) for f in fractions],
        "region_counts": counts,
        "prob_curve": prob_curve,
        "logit_curve": logit_curve,
        "prob_drop_curve": prob_drop_curve,
        "logit_drop_curve": logit_drop_curve,
        "pred_changed_curve": pred_changed,
        "auc": auc,
        "prob_drop_auc": drop_auc,
        "pred_change_auc": pred_change_auc,
        "prob_drop_at_20pct": prob_drop_curve[idx_20],
        "prob_drop_at_50pct": prob_drop_curve[idx_50],
        "logit_drop_at_20pct": logit_drop_curve[idx_20],
        "logit_drop_at_50pct": logit_drop_curve[idx_50],
        "pred_changed_at_20pct": pred_changed[idx_20],
        "pred_changed_at_50pct": pred_changed[idx_50],
    }


def _bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def summarize_metric_distribution(
    values: Sequence[float],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute sample count, mean, std, median, IQR, and 95% bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "iqr": None, "ci95": [None, None]}
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    lo, hi = _bootstrap_ci(arr, seed=seed)
    return {
        "n": n,
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "ci95": [lo, hi],
    }


def _summarize_group(
    records: Sequence[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Aggregate faithfulness metrics and paired strategy comparisons for a subset."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    del_summary = {}
    for strat in DELETION_STRATEGIES:
        del_summary[strat] = {
            "deletion_auc": summarize_metric_distribution([r[f"del_{strat}_auc"] for r in records], seed=seed),
            "prob_drop_at_20pct": summarize_metric_distribution([r[f"del_{strat}_prob_drop_20"] for r in records], seed=seed),
            "prob_drop_at_50pct": summarize_metric_distribution([r[f"del_{strat}_prob_drop_50"] for r in records], seed=seed),
            "logit_drop_at_20pct": summarize_metric_distribution([r[f"del_{strat}_logit_drop_20"] for r in records], seed=seed),
            "logit_drop_at_50pct": summarize_metric_distribution([r[f"del_{strat}_logit_drop_50"] for r in records], seed=seed),
            "pred_change_rate_20pct": float(np.mean([r[f"del_{strat}_pred_chg_20"] for r in records])),
            "pred_change_rate_50pct": float(np.mean([r[f"del_{strat}_pred_chg_50"] for r in records])),
            "pred_change_auc": summarize_metric_distribution([r[f"del_{strat}_pred_chg_auc"] for r in records], seed=seed),
        }

    ins_summary = {}
    for strat in INSERTION_STRATEGIES:
        ins_summary[strat] = {
            "insertion_auc": summarize_metric_distribution([r[f"ins_{strat}_auc"] for r in records], seed=seed),
        }

    gap_vs_rand = [r["paired_del_auc_gap_vs_random"] for r in records]
    gap_vs_low = [r["paired_del_auc_gap_vs_low"] for r in records]
    gap_vs_unif = [r["paired_del_auc_gap_vs_uniform"] for r in records]
    ins_gap_low = [r["paired_ins_auc_gap_vs_low"] for r in records]
    ins_gap_rand = [r["paired_ins_auc_gap_vs_random"] for r in records]

    return {
        "n": n,
        "orig_prob": summarize_metric_distribution([r["orig_prob"] for r in records], seed=seed),
        "accuracy_rate": float(np.mean([1.0 if r["is_correct"] else 0.0 for r in records])),
        "deletion": del_summary,
        "insertion": ins_summary,
        "paired_comparisons": {
            "del_auc_gap_random_minus_high": {
                **summarize_metric_distribution(gap_vs_rand, seed=seed),
                "win_rate_high_faster_drop": float(np.mean([1.0 if g > 0.0 else 0.0 for g in gap_vs_rand])),
            },
            "del_auc_gap_low_minus_high": {
                **summarize_metric_distribution(gap_vs_low, seed=seed),
                "win_rate_high_faster_drop": float(np.mean([1.0 if g > 0.0 else 0.0 for g in gap_vs_low])),
            },
            "del_auc_gap_uniform_minus_high": {
                **summarize_metric_distribution(gap_vs_unif, seed=seed),
                "win_rate_high_faster_drop": float(np.mean([1.0 if g > 0.0 else 0.0 for g in gap_vs_unif])),
            },
            "ins_auc_gap_high_minus_low": {
                **summarize_metric_distribution(ins_gap_low, seed=seed),
                "win_rate_high_faster_recovery": float(np.mean([1.0 if g > 0.0 else 0.0 for g in ins_gap_low])),
            },
            "ins_auc_gap_high_minus_random": {
                **summarize_metric_distribution(ins_gap_rand, seed=seed),
                "win_rate_high_faster_recovery": float(np.mean([1.0 if g > 0.0 else 0.0 for g in ins_gap_rand])),
            },
        },
    }


def _mean_curves_by_model(
    curve_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for variant in variants:
        sub = [r for r in curve_records if r["model_key"] == variant.key]
        out[variant.key] = {
            "deletion": {
                s: {
                    "prob": np.mean([r["del_curves"][s]["prob_curve"] for r in sub], axis=0).tolist(),
                    "prob_drop": np.mean([r["del_curves"][s]["prob_drop_curve"] for r in sub], axis=0).tolist(),
                    "logit_drop": np.mean([r["del_curves"][s]["logit_drop_curve"] for r in sub], axis=0).tolist(),
                    "pred_changed": np.mean([r["del_curves"][s]["pred_changed_curve"] for r in sub], axis=0).tolist(),
                }
                for s in DELETION_STRATEGIES
            },
            "insertion": {
                s: {
                    "prob": np.mean([r["ins_curves"][s]["prob_curve"] for r in sub], axis=0).tolist(),
                }
                for s in INSERTION_STRATEGIES
            },
        }
    return out


def _plot_progressive_curves(
    curve_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot 2x3 grid: Top=Deletion curves (4 strategies), Bottom=Insertion recovery curves."""
    mean_curves = _mean_curves_by_model(curve_records, variants)
    pct_x = np.asarray(DEFAULT_FRACTIONS) * 100.0
    styles = {
        "high_gradcam": ("#dc2626", "o", "-", "High Grad-CAM (Most-Attributed)"),
        "random": ("#2563eb", "s", "--", "Random (3-trial mean)"),
        "uniform_spatial": ("#7c3aed", "^", "-.", "Uniform Spatial"),
        "low_gradcam": ("#16a34a", "D", ":", "Low Grad-CAM (Least-Attributed)"),
    }

    fig, axes = plt.subplots(2, len(variants), figsize=(17.5, 9.6), sharex=True, sharey=True)
    try:
        for col, variant in enumerate(variants):
            ax_del = axes[0, col]
            ax_ins = axes[1, col]
            mc = mean_curves[variant.key]

            for strat in DELETION_STRATEGIES:
                color, marker, ls, label = styles[strat]
                vals = mc["deletion"][strat]["prob"]
                auc = compute_curve_auc(DEFAULT_FRACTIONS, vals)
                ax_del.plot(pct_x, vals, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5, label=f"{label} (AUC={auc:.3f})")

            ax_del.set_title(f"{variant.label} — Progressive Deletion\n(Lower AUC = Faster Probability Drop)", fontsize=10.5, fontweight="bold")
            ax_del.grid(True, linestyle=":", alpha=0.5)
            ax_del.legend(loc="upper right", fontsize=7.8, frameon=True)
            if col == 0:
                ax_del.set_ylabel("Mean Predicted-Class Probability", fontsize=10.5)

            for strat in INSERTION_STRATEGIES:
                color, marker, ls, label = styles[strat]
                vals = mc["insertion"][strat]["prob"]
                auc = compute_curve_auc(DEFAULT_FRACTIONS, vals)
                ax_ins.plot(pct_x, vals, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5, label=f"{label} (AUC={auc:.3f})")

            ax_ins.set_title(f"{variant.label} — Insertion Recovery Control\n(Higher AUC = Faster Recovery)", fontsize=10.5, fontweight="bold")
            ax_ins.set_xlabel("Perturbed / Revealed Area (%)", fontsize=10)
            ax_ins.set_ylim(0.0, 0.90)
            ax_ins.grid(True, linestyle=":", alpha=0.5)
            ax_ins.legend(loc="lower right", fontsize=7.8, frameon=True)
            if col == 0:
                ax_ins.set_ylabel("Mean Predicted-Class Probability", fontsize=10.5)

        fig.suptitle(
            "Quantitative Grad-CAM Faithfulness: Deletion & Insertion Recovery Curves (N=360 evals/model)",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_paired_gaps(
    summary: Mapping[str, Any],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot High-vs-Random and High-vs-Low Deletion AUC gaps with 95% CIs across conditions."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.5, 6.2))
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    try:
        conds = list(SELECTED_CONDITIONS)
        x = np.arange(len(conds))
        w = 0.25

        for ax, gap_key, title in [
            (ax_l, "del_auc_gap_random_minus_high", "High Grad-CAM vs. Random Deletion AUC Gap\n(Random AUC - High AUC; >0 supports faithfulness)"),
            (ax_r, "del_auc_gap_low_minus_high", "High Grad-CAM vs. Low Grad-CAM Deletion AUC Gap\n(Low AUC - High AUC; >0 supports ranking)"),
        ]:
            for idx, variant in enumerate(variants):
                means, lo_err, hi_err = [], [], []
                for cond in conds:
                    st = summary["by_model_and_condition"][variant.key][cond]["paired_comparisons"][gap_key]
                    m = st["mean"]
                    means.append(m)
                    lo_err.append(m - st["ci95"][0])
                    hi_err.append(st["ci95"][1] - m)
                ax.bar(
                    x + (idx - 1) * w,
                    means,
                    width=w,
                    yerr=[lo_err, hi_err],
                    capsize=3,
                    color=colors[variant.key],
                    label=variant.label,
                    alpha=0.9,
                )
            ax.axhline(0.0, color="#111111", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(conds, rotation=28, ha="right", fontsize=9)
            ax.set_ylabel("Mean Paired Deletion AUC Gap (95% CI)", fontsize=10)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(loc="upper right", fontsize=8.5, frameon=True)

        fig.suptitle(
            "Paired Strategy Comparisons Across Models and Conditions (n=60/condition/model)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_three_model_overview(
    summary: Mapping[str, Any],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Three-model overview of Deletion AUC across strategies and Insertion AUC recovery."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    strat_colors = {
        "high_gradcam": "#dc2626",
        "random": "#2563eb",
        "uniform_spatial": "#7c3aed",
        "low_gradcam": "#16a34a",
    }
    try:
        x = np.arange(len(variants))
        w = 0.19
        for idx, strat in enumerate(DELETION_STRATEGIES):
            means = [summary["by_model"][v.key]["deletion"][strat]["deletion_auc"]["mean"] for v in variants]
            bars = ax_l.bar(x + (idx - 1.5) * w, means, width=w, color=strat_colors[strat], label=strat)
            for bar, val in zip(bars, means):
                ax_l.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([v.label for v in variants], fontsize=10)
        ax_l.set_ylim(0.0, 0.72)
        ax_l.set_ylabel("Mean Deletion AUC (Lower = Faster Collapse)", fontsize=10)
        ax_l.set_title("Deletion AUC by Strategy Across Models (N=360 each)", fontsize=11.5, fontweight="bold")
        ax_l.grid(axis="y", linestyle=":", alpha=0.5)
        ax_l.legend(loc="upper right", fontsize=8.5, frameon=True)

        w2 = 0.25
        for idx, strat in enumerate(INSERTION_STRATEGIES):
            means = [summary["by_model"][v.key]["insertion"][strat]["insertion_auc"]["mean"] for v in variants]
            bars = ax_r.bar(x + (idx - 1) * w2, means, width=w2, color=strat_colors[strat], label=strat)
            for bar, val in zip(bars, means):
                ax_r.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels([v.label for v in variants], fontsize=10)
        ax_r.set_ylim(0.0, 0.72)
        ax_r.set_ylabel("Mean Insertion AUC (Higher = Faster Recovery)", fontsize=10)
        ax_r.set_title("Insertion Recovery AUC by Strategy Across Models (N=360 each)", fontsize=11.5, fontweight="bold")
        ax_r.grid(axis="y", linestyle=":", alpha=0.5)
        ax_r.legend(loc="upper right", fontsize=8.5, frameon=True)

        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_per_corruption_curves(
    curve_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """2x3 grid of pooled 3-model High vs Random vs Low Deletion curves per condition."""
    pct_x = np.asarray(DEFAULT_FRACTIONS) * 100.0
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    try:
        for ax, cond in zip(axes_flat, SELECTED_CONDITIONS):
            sub = [r for r in curve_records if r["condition_name"] == cond]
            for strat, color, ls, label in [
                ("high_gradcam", "#dc2626", "-", "High Grad-CAM"),
                ("random", "#2563eb", "--", "Random"),
                ("low_gradcam", "#16a34a", ":", "Low Grad-CAM"),
            ]:
                vals = np.mean([r["del_curves"][strat]["prob_curve"] for r in sub], axis=0)
                auc = compute_curve_auc(DEFAULT_FRACTIONS, vals)
                ax.plot(pct_x, vals, color=color, linestyle=ls, linewidth=2.2, label=f"{label} ({auc:.3f})")
            ax.set_title(f"{cond} (n={len(sub)} evals)", fontsize=11, fontweight="bold")
            ax.set_ylim(0.0, 0.95)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="upper right", fontsize=8.5, frameon=True)

        for ax in axes[1]:
            ax.set_xlabel("Deleted Area (%)", fontsize=10)
        for ax in axes[:, 0]:
            ax.set_ylabel("Mean Predicted-Class Probability", fontsize=10)

        fig.suptitle(
            "Per-Corruption Faithfulness Curves (Pooled Across V1, V2, V3; n=180/condition)",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_per_class_summary(
    summary: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Plot per-class paired Deletion AUC gaps (n >= 18) sorted ascending, colored by group."""
    per_cls = summary["by_class"]
    eligible = [
        (int(cid), info)
        for cid, info in per_cls.items()
        if info["n"] >= 18
    ]
    eligible.sort(key=lambda x: x[1]["paired_comparisons"]["del_auc_gap_random_minus_high"]["mean"])

    labels = [f"{cid:02d}: {get_class_name(cid)[:24]} (n={info['n']})" for cid, info in eligible]
    gap_rand = [info["paired_comparisons"]["del_auc_gap_random_minus_high"]["mean"] for _, info in eligible]
    gap_low = [info["paired_comparisons"]["del_auc_gap_low_minus_high"]["mean"] for _, info in eligible]
    y = np.arange(len(eligible))
    h = 0.36

    fig, ax = plt.subplots(figsize=(13.0, max(6.5, 0.45 * len(eligible))))
    try:
        ax.barh(y - h / 2, gap_rand, height=h, color="#2563eb", label="Random AUC - High AUC")
        ax.barh(y + h / 2, gap_low, height=h, color="#16a34a", label="Low Grad-CAM AUC - High AUC")
        ax.axvline(0.0, color="#111111", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Mean Paired Deletion AUC Gap (> 0 = High Grad-CAM Faster Drop)", fontsize=10.5)
        ax.set_title("Per-Class Grad-CAM Faithfulness Summary (Classes with n >= 18 Evaluations)", fontsize=12.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=9.5, frameon=True)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_confidence_and_pred_change(
    curve_records: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot logit/probability degradation, prediction change rate, and confidence strata."""
    pct_x = np.asarray(DEFAULT_FRACTIONS) * 100.0
    fig, ((ax_p, ax_l), (ax_c, ax_s)) = plt.subplots(2, 2, figsize=(15.5, 10.5))
    try:
        for strat, color, ls, label in [
            ("high_gradcam", "#dc2626", "-", "High Grad-CAM"),
            ("random", "#2563eb", "--", "Random"),
            ("uniform_spatial", "#7c3aed", "-.", "Uniform Spatial"),
            ("low_gradcam", "#16a34a", ":", "Low Grad-CAM"),
        ]:
            p_drop = np.mean([r["del_curves"][strat]["prob_drop_curve"] for r in curve_records], axis=0)
            l_drop = np.mean([r["del_curves"][strat]["logit_drop_curve"] for r in curve_records], axis=0)
            p_chg = np.mean([r["del_curves"][strat]["pred_changed_curve"] for r in curve_records], axis=0) * 100.0
            ax_p.plot(pct_x, p_drop, color=color, linestyle=ls, linewidth=2.2, label=label)
            ax_l.plot(pct_x, l_drop, color=color, linestyle=ls, linewidth=2.2, label=label)
            ax_c.plot(pct_x, p_chg, color=color, linestyle=ls, linewidth=2.2, label=label)

        ax_p.set_title("Mean Probability Drop vs. Perturbed Area", fontsize=11, fontweight="bold")
        ax_p.set_ylabel("Probability Drop (orig - perturbed)")
        ax_p.set_xlabel("Deleted Area (%)")
        ax_p.grid(True, linestyle=":", alpha=0.5)
        ax_p.legend(fontsize=8.5, frameon=True)

        ax_l.set_title("Mean Logit Drop vs. Perturbed Area", fontsize=11, fontweight="bold")
        ax_l.set_ylabel("Target Logit Drop (orig - perturbed)")
        ax_l.set_xlabel("Deleted Area (%)")
        ax_l.grid(True, linestyle=":", alpha=0.5)
        ax_l.legend(fontsize=8.5, frameon=True)

        ax_c.set_title("Prediction-Change Rate vs. Perturbed Area", fontsize=11, fontweight="bold")
        ax_c.set_ylabel("Prediction Changed (%)")
        ax_c.set_xlabel("Deleted Area (%)")
        ax_c.set_ylim(0.0, 102.0)
        ax_c.grid(True, linestyle=":", alpha=0.5)
        ax_c.legend(fontsize=8.5, frameon=True)

        # Panel 4: Correct vs Misclassified + Confidence Strata (Paired Gap Random - High)
        groups = [
            ("Correct\nAll", summary["by_correctness"]["correct"]),
            ("Miscls\nAll", summary["by_correctness"]["misclassified"]),
            ("Miscls\nConf>=0.85", summary["high_confidence_misclassified"]),
            ("High Conf\n(>=0.85)", summary["by_confidence_stratum"]["high (>=0.85)"]),
            ("Med Conf\n[0.5,0.85)", summary["by_confidence_stratum"]["medium [0.50, 0.85)"]),
            ("Low Conf\n(<0.50)", summary["by_confidence_stratum"]["low (<0.50)"]),
        ]
        labels = [f"{g[0]}\n(n={g[1]['n']})" for g in groups]
        xg = np.arange(len(groups))
        w = 0.35
        vals_r = [g[1]["paired_comparisons"]["del_auc_gap_random_minus_high"]["mean"] if g[1]["n"] > 0 else 0.0 for g in groups]
        vals_l = [g[1]["paired_comparisons"]["del_auc_gap_low_minus_high"]["mean"] if g[1]["n"] > 0 else 0.0 for g in groups]
        ax_s.bar(xg - w / 2, vals_r, width=w, color="#2563eb", label="Random - High AUC")
        ax_s.bar(xg + w / 2, vals_l, width=w, color="#16a34a", label="Low - High AUC")
        ax_s.axhline(0.0, color="#111111", linewidth=1.0)
        ax_s.set_xticks(xg)
        ax_s.set_xticklabels(labels, fontsize=8.2)
        ax_s.set_ylabel("Mean Paired Deletion AUC Gap")
        ax_s.set_title("Faithfulness Across Correctness & Confidence Strata", fontsize=11, fontweight="bold")
        ax_s.grid(axis="y", linestyle=":", alpha=0.5)
        ax_s.legend(fontsize=8.5, frameon=True)

        fig.suptitle(
            "Confidence Degradation, Logit Drop, Prediction Changes, and Stratum Comparison",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def run_faithfulness_evaluation(
    output_dir: Union[str, Path] = DEFAULT_FAITHFULNESS_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    conditions: Sequence[str] = SELECTED_CONDITIONS,
    samples_per_class: int = 3,
    misclassified_quota: int = 15,
    random_trials: int = 3,
    patch_size: int = DEFAULT_PATCH_SIZE,
    device: str = "cpu",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Task 26 quantitative Grad-CAM faithfulness evaluation across all 3 models."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dataset = get_test_dataset(transform=None)
    validation = validate_dataset(base_dataset, expected_num_classes=NUM_CLASSES)
    if not validation["is_valid"] or validation["total_samples"] != 12630:
        raise RuntimeError(f"GTSRB official test dataset validation failed: {validation}")

    eval_transform = get_eval_transforms()
    loaded_models: dict[str, nn.Module] = {}
    explainers: dict[str, GradCAM] = {}
    checkpoint_meta: dict[str, Any] = {}
    for variant in variants:
        model, meta, _ = load_checkpoint_model(
            checkpoint_path=variant.checkpoint_path,
            device=device,
            num_classes=NUM_CLASSES,
            dropout_rate=DEFAULT_DROPOUT_RATE,
        )
        loaded_models[variant.key] = model
        explainers[variant.key] = GradCAM(model)
        checkpoint_meta[variant.key] = meta

    selected_specs = select_stratified_test_samples(
        dataset=base_dataset,
        models=loaded_models,
        eval_transform=eval_transform,
        samples_per_class=samples_per_class,
        misclassified_quota=misclassified_quota,
        seed=seed,
        device=device,
    )

    records: list[dict[str, Any]] = []
    curve_records: list[dict[str, Any]] = []

    for cond_idx, cond_name in enumerate(conditions):
        spec = SPEC_BY_NAME[cond_name]
        for s_spec in selected_specs:
            raw_img, true_cls = base_dataset[s_spec.sample_index]
            corrupted = apply_corruption(
                raw_img.convert("RGB"),
                spec,
                sample_index=s_spec.sample_index,
                seed=seed,
            )
            tensor = eval_transform(corrupted).unsqueeze(0).to(device)
            h, w = int(tensor.shape[2]), int(tensor.shape[3])
            grid_shape = (h // patch_size, w // patch_size)

            for variant in variants:
                model = loaded_models[variant.key]
                cam_res: GradCAMResult = explainers[variant.key].explain(tensor, target_class=None)
                target_cls = cam_res.predicted_class
                orig_prob = cam_res.predicted_confidence
                orig_logit = cam_res.target_logit

                region_scores = compute_region_scores(cam_res.heatmap, patch_size=patch_size)
                orders = {
                    "high_gradcam": rank_regions_for_strategy(region_scores, grid_shape, "high_gradcam", seed=seed),
                    "low_gradcam": rank_regions_for_strategy(region_scores, grid_shape, "low_gradcam", seed=seed),
                    "uniform_spatial": rank_regions_for_strategy(region_scores, grid_shape, "uniform_spatial", seed=seed),
                }

                del_curves: dict[str, dict[str, Any]] = {}
                ins_curves: dict[str, dict[str, Any]] = {}
                for strat in ("high_gradcam", "low_gradcam", "uniform_spatial"):
                    del_curves[strat] = evaluate_perturbation_curves(
                        model, tensor, target_cls, orig_prob, orig_logit, orders[strat], mode="deletion", patch_size=patch_size
                    )
                    if strat in INSERTION_STRATEGIES:
                        ins_curves[strat] = evaluate_perturbation_curves(
                            model, tensor, target_cls, orig_prob, orig_logit, orders[strat], mode="insertion", patch_size=patch_size
                        )

                # Average multiple deterministic random trials for stable random baseline
                rand_del_trials = []
                rand_ins_trials = []
                for trial in range(random_trials):
                    trial_seed = seed + 100000 * cond_idx + 100 * s_spec.sample_index + trial
                    r_order = rank_regions_for_strategy(region_scores, grid_shape, "random", seed=trial_seed)
                    rand_del_trials.append(
                        evaluate_perturbation_curves(
                            model, tensor, target_cls, orig_prob, orig_logit, r_order, mode="deletion", patch_size=patch_size
                        )
                    )
                    rand_ins_trials.append(
                        evaluate_perturbation_curves(
                            model, tensor, target_cls, orig_prob, orig_logit, r_order, mode="insertion", patch_size=patch_size
                        )
                    )

                def _avg_trial_dicts(trial_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
                    out_d: dict[str, Any] = {}
                    for k in ("prob_curve", "prob_drop_curve", "logit_drop_curve", "pred_changed_curve"):
                        out_d[k] = np.mean([t[k] for t in trial_dicts], axis=0).tolist()
                    for k in ("auc", "prob_drop_auc", "pred_change_auc", "prob_drop_at_20pct", "prob_drop_at_50pct", "logit_drop_at_20pct", "logit_drop_at_50pct", "pred_changed_at_20pct", "pred_changed_at_50pct"):
                        out_d[k] = float(np.mean([t[k] for t in trial_dicts]))
                    return out_d

                del_curves["random"] = _avg_trial_dicts(rand_del_trials)
                ins_curves["random"] = _avg_trial_dicts(rand_ins_trials)

                row: dict[str, Any] = {
                    "sample_index": s_spec.sample_index,
                    "condition_name": cond_name,
                    "model_key": variant.key,
                    "model_label": variant.label,
                    "true_class_id": int(true_cls),
                    "true_class_name": s_spec.true_class_name,
                    "visual_category": s_spec.visual_category,
                    "robustness_group": s_spec.robustness_group,
                    "selection_stratum": s_spec.selection_stratum,
                    "predicted_class_id": target_cls,
                    "is_correct": target_cls == int(true_cls),
                    "orig_prob": orig_prob,
                    "orig_logit": orig_logit,
                    "confidence_stratum": _classify_confidence_stratum(orig_prob),
                    "is_zero_attribution": cam_res.is_zero_attribution,
                }
                for strat in DELETION_STRATEGIES:
                    c = del_curves[strat]
                    row[f"del_{strat}_auc"] = c["auc"]
                    row[f"del_{strat}_drop_auc"] = c["prob_drop_auc"]
                    row[f"del_{strat}_prob_drop_20"] = c["prob_drop_at_20pct"]
                    row[f"del_{strat}_prob_drop_50"] = c["prob_drop_at_50pct"]
                    row[f"del_{strat}_logit_drop_20"] = c["logit_drop_at_20pct"]
                    row[f"del_{strat}_logit_drop_50"] = c["logit_drop_at_50pct"]
                    row[f"del_{strat}_pred_chg_20"] = c["pred_changed_at_20pct"]
                    row[f"del_{strat}_pred_chg_50"] = c["pred_changed_at_50pct"]
                    row[f"del_{strat}_pred_chg_auc"] = c["pred_change_auc"]
                for strat in INSERTION_STRATEGIES:
                    row[f"ins_{strat}_auc"] = ins_curves[strat]["auc"]

                row["paired_del_auc_gap_vs_random"] = row["del_random_auc"] - row["del_high_gradcam_auc"]
                row["paired_del_auc_gap_vs_low"] = row["del_low_gradcam_auc"] - row["del_high_gradcam_auc"]
                row["paired_del_auc_gap_vs_uniform"] = row["del_uniform_spatial_auc"] - row["del_high_gradcam_auc"]
                row["paired_ins_auc_gap_vs_low"] = row["ins_high_gradcam_auc"] - row["ins_low_gradcam_auc"]
                row["paired_ins_auc_gap_vs_random"] = row["ins_high_gradcam_auc"] - row["ins_random_auc"]

                records.append(row)
                curve_records.append(
                    {
                        "sample_index": s_spec.sample_index,
                        "condition_name": cond_name,
                        "model_key": variant.key,
                        "del_curves": del_curves,
                        "ins_curves": ins_curves,
                    }
                )

    # Statistical summaries across strata
    by_model = {
        v.key: _summarize_group([r for r in records if r["model_key"] == v.key], seed=seed)
        for v in variants
    }
    by_condition = {
        cond: _summarize_group([r for r in records if r["condition_name"] == cond], seed=seed)
        for cond in conditions
    }
    by_model_and_condition = {
        v.key: {
            cond: _summarize_group(
                [r for r in records if r["model_key"] == v.key and r["condition_name"] == cond],
                seed=seed,
            )
            for cond in conditions
        }
        for v in variants
    }
    by_correctness = {
        "correct": _summarize_group([r for r in records if r["is_correct"]], seed=seed),
        "misclassified": _summarize_group([r for r in records if not r["is_correct"]], seed=seed),
    }
    by_confidence = {
        st: _summarize_group([r for r in records if r["confidence_stratum"] == st], seed=seed)
        for st in ("high (>=0.85)", "medium [0.50, 0.85)", "low (<0.50)")
    }
    by_robustness_group = {
        grp: _summarize_group([r for r in records if r["robustness_group"] == grp], seed=seed)
        for grp in ("resilient", "vulnerable", "other")
    }
    high_conf_mis = _summarize_group(
        [r for r in records if (not r["is_correct"]) and r["orig_prob"] >= 0.85],
        seed=seed,
    )
    by_class = {
        str(cid): _summarize_group([r for r in records if r["true_class_id"] == cid], seed=seed)
        for cid in sorted({r["true_class_id"] for r in records})
    }

    summary_block = {
        "overall_pooled": _summarize_group(records, seed=seed),
        "by_model": by_model,
        "by_condition": by_condition,
        "by_model_and_condition": by_model_and_condition,
        "by_correctness": by_correctness,
        "by_confidence_stratum": by_confidence,
        "by_robustness_group": by_robustness_group,
        "high_confidence_misclassified": high_conf_mis,
        "by_class": by_class,
    }

    # Save CSV files
    records_csv = out_dir / "faithfulness_per_evaluation_records.csv"
    with records_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    samples_csv = out_dir / "faithfulness_selected_samples.csv"
    with samples_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["sample_index", "true_class_id", "true_class_name", "visual_category", "robustness_group", "selection_stratum"],
        )
        writer.writeheader()
        for s in selected_specs:
            writer.writerow(
                {
                    "sample_index": s.sample_index,
                    "true_class_id": s.true_class_id,
                    "true_class_name": s.true_class_name,
                    "visual_category": s.visual_category,
                    "robustness_group": s.robustness_group,
                    "selection_stratum": s.selection_stratum,
                }
            )

    # Generate all 6 visualizations
    plots = {
        "progressive_curves": str(_plot_progressive_curves(curve_records, variants, out_dir / "faithfulness_progressive_deletion_curves.png")),
        "paired_gaps": str(_plot_paired_gaps(summary_block, variants, out_dir / "faithfulness_high_vs_random_and_low.png")),
        "three_model_overview": str(_plot_three_model_overview(summary_block, variants, out_dir / "faithfulness_three_model_comparison.png")),
        "per_corruption": str(_plot_per_corruption_curves(curve_records, variants, out_dir / "faithfulness_per_corruption.png")),
        "per_class_summary": str(_plot_per_class_summary(summary_block, out_dir / "faithfulness_per_class_summary.png")),
        "confidence_and_pred_change": str(_plot_confidence_and_pred_change(curve_records, summary_block, variants, out_dir / "faithfulness_confidence_and_prediction_change.png")),
    }

    payload = {
        "metadata": {
            "dataset_validation": validation,
            "target_layer": "block3.3",
            "explanation_target": "predicted_class",
            "perturbation_method": "zero_in_normalized_space (mid-gray RGB=0.5 baseline)",
            "perturbation_limitations": (
                "Setting normalized RGB pixels to 0.0 (mid-gray 0.5) in non-overlapping 4x4 "
                "patches creates out-of-distribution sharp grid boundaries and may partially "
                "resemble neutral/dim backgrounds on low-contrast traffic signs."
            ),
            "patch_size": patch_size,
            "fractions": list(DEFAULT_FRACTIONS),
            "random_trials_per_sample": random_trials,
            "samples_per_class_quota": samples_per_class,
            "misclassified_quota": misclassified_quota,
            "unique_test_samples": len(selected_specs),
            "conditions": list(conditions),
            "total_evaluations": len(records),
            "seed": seed,
            "device": device,
            "checkpoints": checkpoint_meta,
        },
        "selected_samples": [
            {
                "sample_index": s.sample_index,
                "true_class_id": s.true_class_id,
                "true_class_name": s.true_class_name,
                "visual_category": s.visual_category,
                "robustness_group": s.robustness_group,
                "selection_stratum": s.selection_stratum,
            }
            for s in selected_specs
        ],
        "statistical_summary": summary_block,
        "mean_curves_by_model": _mean_curves_by_model(curve_records, variants),
        "artifacts": {
            "records_csv": str(records_csv),
            "samples_csv": str(samples_csv),
            "plots": plots,
        },
    }

    summary_json = out_dir / "faithfulness_summary.json"
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["artifacts"]["summary_json"] = str(summary_json)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task 26 quantitative Grad-CAM faithfulness evaluation."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FAITHFULNESS_DIR)
    parser.add_argument("--samples-per-class", type=int, default=3)
    parser.add_argument("--misclassified-quota", type=int, default=15)
    parser.add_argument("--random-trials", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    payload = run_faithfulness_evaluation(
        output_dir=args.output_dir,
        samples_per_class=args.samples_per_class,
        misclassified_quota=args.misclassified_quota,
        random_trials=args.random_trials,
        device=args.device,
        seed=args.seed,
    )
    print(
        f"Completed Task 26 Grad-CAM faithfulness evaluation "
        f"({payload['metadata']['total_evaluations']} evaluations across "
        f"{payload['metadata']['unique_test_samples']} unique samples)."
    )
    print(f"Saved summary JSON: {payload['artifacts']['summary_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
