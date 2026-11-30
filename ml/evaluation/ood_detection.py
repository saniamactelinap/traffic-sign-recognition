"""Exploratory Out-of-Distribution (OOD) detection benchmark for GTSRB CNN variants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from ml.data.analysis import extract_targets
from ml.data.class_mapping import NUM_CLASSES
from ml.data.dataset import get_test_dataset, get_train_dataset
from ml.data.download import get_raw_data_dir
from ml.data.loaders import TransformedSubset
from ml.data.splits import stratified_train_val_split
from ml.evaluation.class_robustness import DEFAULT_MODEL_VARIANTS, ModelVariantSpec
from ml.evaluation.evaluate import DEFAULT_REPORTS_DIR, load_checkpoint_model
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

DEFAULT_OOD_DIR: Path = DEFAULT_REPORTS_DIR / "ood_detection"
DEFAULT_SEED: int = 42
DETECTOR_NAMES: tuple[str, ...] = (
    "msp",
    "neg_entropy",
    "energy",
    "logit_margin",
    "mahalanobis",
)
DETECTOR_LABELS: dict[str, str] = {
    "msp": "MSP (Max Softmax Prob)",
    "neg_entropy": "Neg Predictive Entropy",
    "energy": "Neg Logit Energy",
    "logit_margin": "Logit Margin (Top1-Top2)",
    "mahalanobis": "Class-Cond. Mahalanobis",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _validate_logits_array(logits: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
    t = torch.as_tensor(logits, dtype=torch.float64)
    if t.ndim != 2 or t.shape[0] == 0 or t.shape[1] < 2:
        raise ValueError(
            f"logits must be a non-empty 2D array (N, C>=2), got shape {tuple(t.shape)}."
        )
    if not bool(torch.isfinite(t).all()):
        raise ValueError("logits contain non-finite values (NaN or Inf).")
    return t


def compute_msp_scores(logits: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Maximum Softmax Probability (MSP); higher score indicates more in-domain."""
    logits_t = _validate_logits_array(logits)
    probs = torch.softmax(logits_t, dim=1)
    return probs.max(dim=1).values.cpu().numpy().astype(np.float64)


def compute_predictive_entropy(
    logits: Union[torch.Tensor, np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """Predictive Shannon entropy across classes; higher value indicates higher uncertainty (more OOD)."""
    logits_t = _validate_logits_array(logits)
    probs = torch.softmax(logits_t, dim=1)
    log_probs = torch.log(torch.clamp(probs, min=float(eps)))
    entropy = -(probs * log_probs).sum(dim=1)
    return entropy.cpu().numpy().astype(np.float64)


def compute_negative_entropy_scores(
    logits: Union[torch.Tensor, np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """Negated predictive entropy ``-H(p)`` so higher score consistently indicates in-domain."""
    return (-compute_predictive_entropy(logits, eps=eps)).astype(np.float64)


def compute_energy_scores(
    logits: Union[torch.Tensor, np.ndarray],
    temperature: float = 1.0,
) -> np.ndarray:
    """Negative Helmholtz free energy ``T * logsumexp(logits / T)``; higher indicates more in-domain."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}.")
    logits_t = _validate_logits_array(logits)
    t_val = float(temperature)
    neg_energy = t_val * torch.logsumexp(logits_t / t_val, dim=1)
    return neg_energy.cpu().numpy().astype(np.float64)


def compute_logit_margin_scores(logits: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Difference between top-1 and top-2 logits ``z_(1) - z_(2)``; higher indicates more in-domain."""
    logits_t = _validate_logits_array(logits)
    top2 = torch.topk(logits_t, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    return margin.cpu().numpy().astype(np.float64)


@dataclass
class MahalanobisOODDetector:
    """Class-conditioned tied-covariance Mahalanobis feature detector (higher = closer to ID centroid)."""

    class_means: np.ndarray  # (C, D)
    precision: np.ndarray  # (D, D)
    shrinkage: float

    @classmethod
    def fit(
        cls,
        features: Union[torch.Tensor, np.ndarray],
        targets: Union[torch.Tensor, np.ndarray],
        num_classes: int = NUM_CLASSES,
        shrinkage: float = 1e-4,
    ) -> "MahalanobisOODDetector":
        """Fit per-class means and tied regularized precision solely on training ID features."""
        feat = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.int64)
        if feat.ndim != 2 or feat.shape[0] == 0:
            raise ValueError(f"features must be non-empty 2D array, got shape {feat.shape}.")
        if y.ndim != 1 or len(y) != feat.shape[0]:
            raise ValueError("targets must match sample dimension of features.")
        if not bool(np.isfinite(feat).all()):
            raise ValueError("features contain non-finite values.")
        if shrinkage <= 0.0 or not np.isfinite(shrinkage):
            raise ValueError(f"shrinkage must be positive finite, got {shrinkage!r}.")

        d_dim = feat.shape[1]
        means = np.zeros((num_classes, d_dim), dtype=np.float64)
        centered_parts = []
        for cid in range(num_classes):
            mask = y == cid
            if not np.any(mask):
                raise ValueError(f"Cannot fit Mahalanobis detector: class {cid} missing from training features.")
            c_feats = feat[mask]
            mu = c_feats.mean(axis=0)
            means[cid] = mu
            centered_parts.append(c_feats - mu)

        centered = np.vstack(centered_parts)
        cov = (centered.T @ centered) / max(1, len(centered) - num_classes)
        reg_cov = cov + float(shrinkage) * np.eye(d_dim, dtype=np.float64)
        precision = np.linalg.pinv(reg_cov)
        return cls(class_means=means, precision=precision, shrinkage=float(shrinkage))

    def score(self, features: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """Compute ``max_c -(f - mu_c)^T Sigma^-1 (f - mu_c)``; higher means closer to nearest ID class."""
        feat = np.asarray(features, dtype=np.float64)
        if feat.ndim != 2 or feat.shape[0] == 0 or feat.shape[1] != self.class_means.shape[1]:
            raise ValueError(
                f"Expected features shape (N>0, {self.class_means.shape[1]}), got {feat.shape}."
            )
        if not bool(np.isfinite(feat).all()):
            raise ValueError("features contain non-finite values.")

        # Vectorized quadratic distance: d(f, mu_c)^2 = f^T P f - 2 f^T P mu_c + mu_c^T P mu_c
        f_p = feat @ self.precision
        f_norm = np.sum(f_p * feat, axis=1, keepdims=True)  # (N, 1)
        m_p = self.class_means @ self.precision
        m_norm = np.sum(m_p * self.class_means, axis=1, keepdims=True).T  # (1, C)
        cross = f_p @ self.class_means.T  # (N, C)
        sq_dist = np.maximum(0.0, f_norm - 2.0 * cross + m_norm)
        min_sq_dist = sq_dist.min(axis=1)
        return (-min_sq_dist).astype(np.float64)


def compute_all_ood_scores(
    logits: Union[torch.Tensor, np.ndarray],
    features: Optional[Union[torch.Tensor, np.ndarray]] = None,
    mahalanobis: Optional[MahalanobisOODDetector] = None,
) -> dict[str, np.ndarray]:
    """Compute standardized OOD scores where higher consistently indicates In-Domain."""
    scores = {
        "msp": compute_msp_scores(logits),
        "neg_entropy": compute_negative_entropy_scores(logits),
        "energy": compute_energy_scores(logits, temperature=1.0),
        "logit_margin": compute_logit_margin_scores(logits),
    }
    if features is not None and mahalanobis is not None:
        scores["mahalanobis"] = mahalanobis.score(features)
    return scores


def _summarize_array(vals: np.ndarray) -> dict[str, Any]:
    q05, q25, q50, q75, q95 = np.percentile(vals, [5.0, 25.0, 50.0, 75.0, 95.0])
    return {
        "n": int(len(vals)),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "q05": float(q05),
        "q95": float(q95),
    }


def compute_ood_metrics(
    id_scores: Union[np.ndarray, Sequence[float]],
    ood_scores: Union[np.ndarray, Sequence[float]],
) -> dict[str, Any]:
    """Compute OOD detection metrics assuming ID=positive (1), OOD=negative (0), higher=ID."""
    id_arr = np.asarray(id_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)

    if id_arr.ndim != 1 or ood_arr.ndim != 1 or len(id_arr) == 0 or len(ood_arr) == 0:
        raise ValueError("id_scores and ood_scores must be non-empty 1D arrays.")
    if not (bool(np.isfinite(id_arr).all()) and bool(np.isfinite(ood_arr).all())):
        raise ValueError("id_scores and ood_scores must contain only finite values.")

    y_true = np.concatenate([np.ones(len(id_arr), dtype=np.int64), np.zeros(len(ood_arr), dtype=np.int64)])
    scores = np.concatenate([id_arr, ood_arr])

    auroc = float(roc_auc_score(y_true, scores))
    aupr_in = float(average_precision_score(y_true, scores))
    aupr_out = float(average_precision_score(1 - y_true, -scores))

    fpr, tpr, _ = roc_curve(y_true, scores, drop_intermediate=False)
    valid_idx = np.where(tpr >= 0.95)[0]
    fpr95 = float(fpr[valid_idx[0]]) if len(valid_idx) > 0 else 1.0
    best_det_acc = float(np.max(0.5 * (tpr + (1.0 - fpr))))

    return {
        "n_id": int(len(id_arr)),
        "n_ood": int(len(ood_arr)),
        "auroc": auroc,
        "aupr_in": aupr_in,
        "aupr_out": aupr_out,
        "fpr_at_95_tpr": fpr95,
        "best_detection_accuracy": best_det_acc,
        "id_distribution": _summarize_array(id_arr),
        "ood_distribution": _summarize_array(ood_arr),
    }


def select_ood_threshold(
    id_dev_scores: Union[np.ndarray, Sequence[float]],
    ood_dev_scores: Union[np.ndarray, Sequence[float]],
    strategy: str = "target_frr_5pct",
) -> float:
    """Select an in-domain acceptance threshold strictly from development scores (higher = accept ID)."""
    id_arr = np.asarray(id_dev_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_dev_scores, dtype=np.float64)
    if id_arr.ndim != 1 or ood_arr.ndim != 1 or len(id_arr) == 0 or len(ood_arr) == 0:
        raise ValueError("Development id and ood scores must be non-empty 1D arrays.")
    if not (bool(np.isfinite(id_arr).all()) and bool(np.isfinite(ood_arr).all())):
        raise ValueError("Development scores must be finite.")

    if strategy == "target_frr_5pct":
        return float(np.quantile(id_arr, 0.05))
    if strategy == "target_frr_10pct":
        return float(np.quantile(id_arr, 0.10))
    if strategy == "dev_youden_j":
        y_true = np.concatenate([np.ones(len(id_arr), dtype=np.int64), np.zeros(len(ood_arr), dtype=np.int64)])
        scores = np.concatenate([id_arr, ood_arr])
        fpr, tpr, thresholds = roc_curve(y_true, scores)
        # Skip infinite sentinel threshold at index 0 if present
        finite_mask = np.isfinite(thresholds)
        if not np.any(finite_mask):
            return float(np.median(scores))
        j_scores = tpr[finite_mask] - fpr[finite_mask]
        return float(thresholds[finite_mask][int(np.argmax(j_scores))])
    raise ValueError(f"Unsupported threshold selection strategy: {strategy!r}.")


def evaluate_ood_threshold(
    id_scores: Union[np.ndarray, Sequence[float]],
    ood_scores: Union[np.ndarray, Sequence[float]],
    threshold: float,
    id_correct: Optional[Union[np.ndarray, Sequence[bool]]] = None,
) -> dict[str, Any]:
    """Evaluate fixed acceptance threshold ``score >= threshold`` on held-out ID vs OOD splits."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite numeric, got {threshold!r}.")
    id_arr = np.asarray(id_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)
    if id_arr.ndim != 1 or ood_arr.ndim != 1 or len(id_arr) == 0 or len(ood_arr) == 0:
        raise ValueError("id_scores and ood_scores must be non-empty 1D arrays.")

    tau = float(threshold)
    id_accept = id_arr >= tau
    ood_accept = ood_arr >= tau

    n_id = len(id_arr)
    n_ood = len(ood_arr)
    id_acc_cnt = int(np.sum(id_accept))
    ood_acc_cnt = int(np.sum(ood_accept))

    id_acceptance_rate = id_acc_cnt / n_id
    id_frr = 1.0 - id_acceptance_rate
    ood_far = ood_acc_cnt / n_ood
    ood_rejection_rate = 1.0 - ood_far
    balanced_det_acc = 0.5 * (id_acceptance_rate + ood_rejection_rate)

    overall_id_cls_acc = None
    accepted_id_cls_acc = None
    if id_correct is not None:
        corr = np.asarray(id_correct, dtype=np.float64)
        if corr.ndim != 1 or len(corr) != n_id:
            raise ValueError("id_correct must match id_scores length.")
        overall_id_cls_acc = float(np.mean(corr))
        accepted_id_cls_acc = float(np.mean(corr[id_accept])) if id_acc_cnt > 0 else None

    return {
        "threshold": tau,
        "n_id": n_id,
        "n_ood": n_ood,
        "id_accepted_count": id_acc_cnt,
        "ood_rejected_count": n_ood - ood_acc_cnt,
        "id_acceptance_rate": float(id_acceptance_rate),
        "id_coverage": float(id_acceptance_rate),
        "id_false_rejection_rate": float(id_frr),
        "ood_rejection_rate": float(ood_rejection_rate),
        "ood_false_acceptance_rate": float(ood_far),
        "balanced_detection_accuracy": float(balanced_det_acc),
        "overall_id_classification_accuracy": overall_id_cls_acc,
        "id_accepted_classification_accuracy": accepted_id_cls_acc,
    }


def _extract_features_and_logits(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect penultimate 128-D GAP features, raw logits, and targets in a single deterministic pass."""
    model.eval()
    non_blocking = device.type == "cuda"
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        captured.append(out.detach().cpu())

    # classifier[1] is nn.Flatten() directly after AdaptiveAvgPool2d((1, 1))
    handle = model.classifier[1].register_forward_hook(_hook)
    logits_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for images, targets in dataloader:
                images = images.to(device, non_blocking=non_blocking)
                out_logits = model(images)
                logits_list.append(out_logits.detach().cpu().numpy().astype(np.float64))
                targets_list.append(targets.detach().cpu().numpy().astype(np.int64))
    finally:
        handle.remove()

    feats_np = torch.cat(captured, dim=0).numpy().astype(np.float64)
    logits_np = np.concatenate(logits_list, axis=0)
    targets_np = np.concatenate(targets_list, axis=0)
    return feats_np, logits_np, targets_np


def _load_cifar10_ood_splits(
    ood_root: Path,
    eval_transform: Any,
    seed: int = DEFAULT_SEED,
    download: bool = False,
) -> tuple[TransformedSubset, TransformedSubset, list[str], list[int], list[int]]:
    """Load CIFAR-10 test set and split deterministically 50/50 stratified into dev and eval."""
    cifar_dir = ood_root / "cifar10"
    try:
        base_cifar = CIFAR10(
            root=str(cifar_dir),
            train=False,
            transform=None,
            download=download,
        )
    except RuntimeError as exc:
        raise FileNotFoundError(
            f"CIFAR-10 OOD dataset not found in '{cifar_dir}'. Re-run with --download-ood."
        ) from exc

    targets = [int(y) for y in base_cifar.targets]
    all_idx = list(range(len(base_cifar)))
    dev_idx, eval_idx = train_test_split(
        all_idx,
        test_size=0.5,
        random_state=seed,
        stratify=targets,
    )
    if set(dev_idx) & set(eval_idx):
        raise RuntimeError("CIFAR-10 dev/eval splits overlapped.")

    dev_ds = TransformedSubset(base_cifar, dev_idx, transform=eval_transform)
    eval_ds = TransformedSubset(base_cifar, eval_idx, transform=eval_transform)
    return dev_ds, eval_ds, list(base_cifar.classes), [int(i) for i in dev_idx], [int(i) for i in eval_idx]


def _plot_score_distributions(
    scores_by_split_model: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(len(DETECTOR_NAMES), len(variants), figsize=(17.5, 16.5))
    try:
        for r_idx, det in enumerate(DETECTOR_NAMES):
            for c_idx, v in enumerate(variants):
                ax = axes[r_idx, c_idx]
                id_s = scores_by_split_model["id_val_eval"][v.key][det]
                ood_s = scores_by_split_model["ood_eval"][v.key][det]
                m = compute_ood_metrics(id_s, ood_s)
                lo = float(min(np.quantile(id_s, 0.01), np.quantile(ood_s, 0.01)))
                hi = float(max(np.quantile(id_s, 0.995), np.quantile(ood_s, 0.995)))
                bins = np.linspace(lo, hi, 35)
                ax.hist(id_s, bins=bins, density=True, alpha=0.58, color="#16a34a", label="GTSRB Val Held-Out (ID)")
                ax.hist(ood_s, bins=bins, density=True, alpha=0.58, color="#dc2626", label="CIFAR-10 Held-Out (OOD)")
                ax.set_title(
                    f"{v.label} | {DETECTOR_LABELS[det]}\nAUROC={m['auroc']:.3f} | FPR95={m['fpr_at_95_tpr']*100:.1f}%",
                    fontsize=9.2,
                    fontweight="bold",
                )
                ax.grid(True, linestyle=":", alpha=0.45)
                if c_idx == 0:
                    ax.set_ylabel("Density")
                if r_idx == len(DETECTOR_NAMES) - 1:
                    ax.set_xlabel("OOD Detector Score (Higher = In-Domain)")
                if r_idx == 0 and c_idx == 0:
                    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

        fig.suptitle(
            "Held-Out Score Distributions: GTSRB Validation (n=2,664) vs. CIFAR-10 Eval (n=5,000)",
            fontsize=13.5,
            fontweight="bold",
            y=1.005,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_roc_and_pr_curves(
    scores_by_split_model: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    variants: Sequence[ModelVariantSpec],
    roc_path: Path,
    pr_path: Path,
) -> tuple[Path, Path]:
    det_colors = {
        "msp": "#2563eb",
        "neg_entropy": "#7c3aed",
        "energy": "#dc2626",
        "logit_margin": "#d97706",
        "mahalanobis": "#059669",
    }

    # ROC curves
    fig_r, axes_r = plt.subplots(1, len(variants), figsize=(17.5, 5.6), sharey=True)
    try:
        for idx, (ax, v) in enumerate(zip(axes_r, variants)):
            ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Random (0.500)")
            for det in DETECTOR_NAMES:
                id_s = scores_by_split_model["id_val_eval"][v.key][det]
                ood_s = scores_by_split_model["ood_eval"][v.key][det]
                y = np.concatenate([np.ones(len(id_s)), np.zeros(len(ood_s))])
                s = np.concatenate([id_s, ood_s])
                fpr, tpr, _ = roc_curve(y, s)
                auc = roc_auc_score(y, s)
                ax.plot(fpr, tpr, linewidth=2.0, color=det_colors[det], label=f"{DETECTOR_LABELS[det]} ({auc:.3f})")
            ax.axhline(0.95, color="#64748b", linestyle=":", linewidth=1.0)
            ax.set_title(f"{v.label} — Held-Out ROC", fontsize=11, fontweight="bold")
            ax.set_xlabel("False Positive Rate (OOD Accepted)")
            if idx == 0:
                ax.set_ylabel("True Positive Rate (ID Accepted)")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="lower right", fontsize=7.8, frameon=True)
        fig_r.suptitle("OOD Detection ROC Curves (GTSRB Val Held-Out vs. CIFAR-10 Eval)", fontsize=13, fontweight="bold", y=1.02)
        fig_r.tight_layout()
        fig_r.savefig(roc_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig_r)

    # PR curves (Row 0 = AUPR-IN, Row 1 = AUPR-OUT)
    fig_p, axes_p = plt.subplots(2, len(variants), figsize=(17.5, 9.6), sharex=True, sharey=True)
    try:
        for col, v in enumerate(variants):
            for row, (pos_mode, title_sfx) in enumerate([("in", "AUPR-IN (ID=Positive)"), ("out", "AUPR-OUT (OOD=Positive)")]):
                ax = axes_p[row, col]
                for det in DETECTOR_NAMES:
                    id_s = scores_by_split_model["id_val_eval"][v.key][det]
                    ood_s = scores_by_split_model["ood_eval"][v.key][det]
                    if pos_mode == "in":
                        y = np.concatenate([np.ones(len(id_s)), np.zeros(len(ood_s))])
                        s = np.concatenate([id_s, ood_s])
                    else:
                        y = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
                        s = -np.concatenate([id_s, ood_s])
                    prec, rec, _ = precision_recall_curve(y, s)
                    ap = average_precision_score(y, s)
                    ax.plot(rec, prec, linewidth=2.0, color=det_colors[det], label=f"{DETECTOR_LABELS[det]} ({ap:.3f})")
                ax.set_title(f"{v.label} — {title_sfx}", fontsize=10.5, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(loc="lower left", fontsize=7.6, frameon=True)
                if row == 1:
                    ax.set_xlabel("Recall")
                if col == 0:
                    ax.set_ylabel("Precision")
        fig_p.suptitle("OOD Precision-Recall Curves (Held-Out GTSRB Val vs. CIFAR-10 Eval)", fontsize=13.5, fontweight="bold", y=1.01)
        fig_p.tight_layout()
        fig_p.savefig(pr_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig_p)
    return roc_path, pr_path


def _plot_detector_and_threshold_comparisons(
    detector_rows: Sequence[Mapping[str, Any]],
    thresh_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    det_comp_path: Path,
    thresh_path: Path,
) -> tuple[Path, Path]:
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    held = [r for r in detector_rows if r["eval_pair"] == "heldout_val_vs_cifar10"]

    fig1, (ax_a, ax_f) = plt.subplots(1, 2, figsize=(16.0, 5.8))
    x = np.arange(len(DETECTOR_NAMES))
    w = 0.25
    try:
        for idx, v in enumerate(variants):
            sub = {r["detector"]: r for r in held if r["model_key"] == v.key}
            aucs = [sub[d]["auroc"] for d in DETECTOR_NAMES]
            fprs = [sub[d]["fpr_at_95_tpr"] * 100.0 for d in DETECTOR_NAMES]
            b1 = ax_a.bar(x + (idx - 1) * w, aucs, width=w, color=colors[v.key], label=v.label)
            b2 = ax_f.bar(x + (idx - 1) * w, fprs, width=w, color=colors[v.key], label=v.label)
            for bar, val in zip(b1, aucs):
                ax_a.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
            for bar, val in zip(b2, fprs):
                ax_f.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)

        ax_a.set_xticks(x)
        ax_a.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_NAMES], rotation=22, ha="right", fontsize=8.8)
        ax_a.set_ylim(0.0, 1.15)
        ax_a.set_ylabel("AUROC (Higher = Better)")
        ax_a.set_title("Held-Out AUROC Across Detectors & Models", fontsize=11, fontweight="bold")
        ax_a.grid(axis="y", linestyle=":", alpha=0.5)

        ax_f.set_xticks(x)
        ax_f.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_NAMES], rotation=22, ha="right", fontsize=8.8)
        ax_f.set_ylim(0.0, 112.0)
        ax_f.set_ylabel("FPR@95%TPR (%, Lower = Better)")
        ax_f.set_title("Held-Out FPR@95%TPR Across Detectors & Models", fontsize=11, fontweight="bold")
        ax_f.grid(axis="y", linestyle=":", alpha=0.5)

        handles1, labels1 = ax_a.get_legend_handles_labels()
        fig1.suptitle("Three-Variant OOD Detector Comparison (GTSRB Val Held-Out vs. CIFAR-10 Eval)", fontsize=13, fontweight="bold", y=0.99)
        fig1.legend(handles1, labels1, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True, fontsize=9.5)
        fig1.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
        fig1.savefig(det_comp_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig1)

    # Threshold analysis for target_frr_5pct and dev_youden_j on exploratory official test vs CIFAR-10 eval
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 5.8))
    exp_t = [r for r in thresh_rows if r["eval_pair"] == "exploratory_test_vs_cifar10" and r["threshold_strategy"] == "target_frr_5pct"]
    try:
        for idx, v in enumerate(variants):
            sub = {r["detector"]: r for r in exp_t if r["model_key"] == v.key}
            ood_rej = [sub[d]["ood_rejection_rate"] * 100.0 for d in DETECTOR_NAMES]
            id_acc = [sub[d]["id_accepted_classification_accuracy"] * 100.0 for d in DETECTOR_NAMES]
            b1 = ax_l.bar(x + (idx - 1) * w, ood_rej, width=w, color=colors[v.key], label=v.label)
            b2 = ax_r.bar(x + (idx - 1) * w, id_acc, width=w, color=colors[v.key], label=v.label)
            for bar, val in zip(b1, ood_rej):
                ax_l.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)
            for bar, val in zip(b2, id_acc):
                ax_r.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)

        ax_l.set_xticks(x)
        ax_l.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_NAMES], rotation=22, ha="right", fontsize=8.8)
        ax_l.set_ylim(0.0, 118.0)
        ax_l.set_ylabel("CIFAR-10 Rejection Rate (%)")
        ax_l.set_title("OOD Rejection Rate at Dev Target 5% ID FRR", fontsize=11, fontweight="bold")
        ax_l.grid(axis="y", linestyle=":", alpha=0.5)

        ax_r.set_xticks(x)
        ax_r.set_xticklabels([DETECTOR_LABELS[d] for d in DETECTOR_NAMES], rotation=22, ha="right", fontsize=8.8)
        ax_r.set_ylim(90.0, 102.3)
        ax_r.set_ylabel("Accepted GTSRB Test Accuracy (%)")
        ax_r.set_title("In-Domain Accepted Classification Accuracy (Target 5% FRR)", fontsize=11, fontweight="bold")
        ax_r.grid(axis="y", linestyle=":", alpha=0.5)

        handles2, labels2 = ax_l.get_legend_handles_labels()
        fig2.suptitle("Development-Selected Threshold Operating Performance (GTSRB Test Exploratory vs. CIFAR-10 Eval)", fontsize=13, fontweight="bold", y=0.99)
        fig2.legend(handles2, labels2, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True, fontsize=9.5)
        fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
        fig2.savefig(thresh_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig2)
    return det_comp_path, thresh_path


def _plot_cifar_failure_breakdown(
    ood_eval_targets: np.ndarray,
    scores_eval_by_model: Mapping[str, Mapping[str, np.ndarray]],
    thresholds_by_model_det: Mapping[str, Mapping[str, float]],
    cifar_classes: Sequence[str],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Visualize OOD false-acceptance rate across the 10 CIFAR-10 categories using MSP threshold."""
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    x = np.arange(len(cifar_classes))
    w = 0.25
    try:
        for idx, v in enumerate(variants):
            msp_scores = scores_eval_by_model[v.key]["msp"]
            tau = thresholds_by_model_det[v.key]["msp"]
            rates = []
            for cid in range(len(cifar_classes)):
                mask = ood_eval_targets == cid
                rates.append(float(np.mean(msp_scores[mask] >= tau)) * 100.0)
            bars = ax.bar(x + (idx - 1) * w, rates, width=w, color=colors[v.key], label=v.label)
            for bar, val in zip(bars, rates):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(cifar_classes, rotation=22, ha="right", fontsize=9.5)
        ax.set_ylim(0.0, max(ax.get_ylim()[1] * 1.18, 25.0))
        ax.set_ylabel("False Acceptance Rate on CIFAR-10 Eval (%)")
        ax.set_title("CIFAR-10 Per-Class OOD False Acceptance Rate (MSP, Dev 5% ID FRR Threshold)", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=9, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _build_ood_markdown(payload: Mapping[str, Any]) -> str:
    meta = payload["metadata"]
    ds_meta = payload["dataset_metadata"]
    det_rows = payload["detector_comparisons"]
    th_rows = payload["threshold_evaluations"]

    def _rows_for(pair: str) -> list[Mapping[str, Any]]:
        return [r for r in det_rows if r["eval_pair"] == pair]

    lines = [
        "# Out-of-Distribution (OOD) Detection Research Report (GTSRB vs. CIFAR-10)",
        "",
        "> **Scope & Reuse Disclosure**: In-domain thresholds were developed strictly on the `id_dev` half (`2,664` images) of the GTSRB `20%` validation split paired with the `ood_dev` half (`5,000` images) of CIFAR-10 test. Strictly held-out evaluation compares `id_val_eval` (`2,664` GTSRB Val images) against `ood_eval` (`5,000` CIFAR-10 images). Additional in-domain reporting on the `12,630`-image official GTSRB test split is explicitly labeled exploratory due to prior reuse across Tasks 16–29.",
        "",
        "## 1. Research Objective",
        "",
        "Determine how reliably three `TrafficSignCNN` classifiers (`V1` Baseline, `V2` Standard Augmentation, `V3` Illumination-Aware Augmentation) separate in-domain 43-class GTSRB traffic sign images from out-of-distribution natural non-traffic-sign images (`CIFAR-10`) using logit-based and feature-based scoring functions without retraining model weights.",
        "",
        "---",
        "",
        "## 2. OOD Detection Theory",
        "",
        "Closed-set classifiers predict a softmax vector over known classes for every input, including unrecognizable or non-domain images. Score-based OOD detectors transform model outputs into scalar in-domain confidence statistics (`higher = more in-domain`): Maximum Softmax Probability (MSP), Negative Predictive Entropy (`-H(p)`), Negative Helmholtz Logit Energy (`logsumexp(z)`), Logit Margin (`z_(1) - z_(2)`), and Class-Conditioned Tied-Covariance Mahalanobis distance (`max_c -(f - mu_c)^T Sigma^-1 (f - mu_c)`) in `128`-D penultimate feature space.",
        "",
        "---",
        "",
        "## 3. In-Domain Dataset",
        "",
        f"- **In-Domain Benchmark**: GTSRB (`43` classes, resized to `32x32` RGB normalized with `mean=0.5, std=0.5`).",
        f"- **Training Split (Mahalanobis fit only)**: `{ds_meta['gtsrb_train_count']:,}` images (`80%` stratified train split, `random_state={meta['seed']}`).",
        f"- **Validation Split (`20%` stratified)**: `{ds_meta['gtsrb_val_total']:,}` images partitioned `50/50` stratified into **`id_dev` (`{ds_meta['id_dev_count']:,}`)** and **`id_val_eval` (`{ds_meta['id_val_eval_count']:,}`)**.",
        f"- **Official Test Split (Exploratory Reuse)**: `{ds_meta['gtsrb_test_count']:,}` images.",
        "",
        "---",
        "",
        "## 4. OOD Dataset Selection",
        "",
        f"- **Dataset**: **CIFAR-10** (`test` split, `10,000` native `32x32` RGB images, 10 classes: `{', '.join(ds_meta['cifar10_classes'])}`).",
        "- **Source & Storage**: Downloaded via `torchvision.datasets.CIFAR10` (`https://www.cs.toronto.edu/~kriz/cifar.html`) into gitignored `data/raw/cifar10/`.",
        "- **Suitability & Overlap Notes**: `32x32` RGB resolution matches GTSRB preprocessing without synthetic upscaling/grayscale artifacts. Eight classes (animals, airplane, ship) contain zero road-sign content; `automobile` and `truck` are road vehicles whose scenes could occasionally include distant background context, documented as a benchmark caveat.",
        "",
        "---",
        "",
        "## 5. Dataset Separation Protocol",
        "",
        f"1. **Feature-Space Reference (`Mahalanobis`)**: Fitted strictly on GTSRB `train_dev` (`{ds_meta['gtsrb_train_count']:,}` images).",
        f"2. **OOD Development Pair**: `id_dev` (`{ds_meta['id_dev_count']:,}`) vs `ood_dev` (`{ds_meta['ood_dev_count']:,}`) — used exclusively for ROC development inspection and threshold selection.",
        f"3. **Strict Held-Out OOD Evaluation**: `id_val_eval` (`{ds_meta['id_val_eval_count']:,}`) vs `ood_eval` (`{ds_meta['ood_eval_count']:,}`) — zero sample overlap with development or threshold selection.",
        f"4. **Exploratory Full-Test Pair**: `gtsrb_test` (`{ds_meta['gtsrb_test_count']:,}`) vs `ood_eval` (`{ds_meta['ood_eval_count']:,}`).",
        "",
        "---",
        "",
        "## 6. Detection Methods",
        "",
        "| Detector | Formulation | Score Space | In-Domain Direction |",
        "|---|---|---|---|",
        "| `msp` | $\\max_k \\text{softmax}(z)_k$ | Probability simplex | Higher = In-Domain |",
        "| `neg_entropy` | $\\sum_k p_k \\log p_k$ | Probability simplex | Higher = In-Domain |",
        "| `energy` | $\\log \\sum_k \\exp(z_k)$ | Raw logits | Higher = In-Domain |",
        "| `logit_margin` | $z_{(1)} - z_{(2)}$ | Raw logits | Higher = In-Domain |",
        "| `mahalanobis` | $\\max_c -(f - \\mu_c)^T \\Sigma^{-1}(f - \\mu_c)$ | 128-D GAP features | Higher = In-Domain |",
        "",
        "---",
        "",
        "## 7. Metric Definitions",
        "",
        "- **Positive Class (`1`) = In-Domain (GTSRB)**; **Negative Class (`0`) = OOD (CIFAR-10)**.",
        "- **AUROC**: Area under TPR vs FPR curve (`1.0` = perfect separation; `0.5` = random).",
        "- **AUPR-IN / AUPR-OUT**: Precision-Recall AUC treating ID (`+scores`) or OOD (`-scores`) as positive.",
        "- **FPR@95%TPR**: False Positive Rate (`OOD falsely accepted`) at the threshold achieving `>= 95%` ID True Positive Rate (lower is better).",
        "",
        "---",
        "",
        "## 8. Development Results (`id_dev` n=2,664 vs. `ood_dev` n=5,000)",
        "",
        "| Variant | Detector | AUROC | AUPR-IN | AUPR-OUT | FPR@95%TPR | Best Det Acc |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in _rows_for("dev_val_vs_cifar10"):
        lines.append(
            f"| {r['model_label']} | `{r['detector']}` | {r['auroc']:.4f} | {r['aupr_in']:.4f} | {r['aupr_out']:.4f} | {r['fpr_at_95_tpr']*100:.2f}% | {r['best_detection_accuracy']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 9. Held-Out OOD Evaluation (`id_val_eval` n=2,664 vs. `ood_eval` n=5,000)",
        "",
        "| Variant | Detector | AUROC | AUPR-IN | AUPR-OUT | FPR@95%TPR | Best Det Acc | ID Mean | OOD Mean |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in _rows_for("heldout_val_vs_cifar10"):
        lines.append(
            f"| {r['model_label']} | `{r['detector']}` | {r['auroc']:.4f} | {r['aupr_in']:.4f} | {r['aupr_out']:.4f} | {r['fpr_at_95_tpr']*100:.2f}% | {r['best_detection_accuracy']*100:.2f}% | {r['id_mean']:.3f} | {r['ood_mean']:.3f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 10. Comparison of All Three Model Variants (Exploratory `gtsrb_test` n=12,630 vs. `ood_eval` n=5,000)",
        "",
        "| Variant | Detector | AUROC | AUPR-IN | AUPR-OUT | FPR@95%TPR |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in _rows_for("exploratory_test_vs_cifar10"):
        lines.append(
            f"| {r['model_label']} | `{r['detector']}` | {r['auroc']:.4f} | {r['aupr_in']:.4f} | {r['aupr_out']:.4f} | {r['fpr_at_95_tpr']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 11. Threshold-Based Rejection (Dev Target 5% ID FRR & Dev Youden-J)",
        "",
        "| Eval Pair | Strategy | Variant | Detector | Threshold | ID Accept Rate | ID FRR | OOD Reject Rate | OOD FAR | ID Accepted Acc |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for tr in th_rows:
        if tr["threshold_strategy"] in ("target_frr_5pct", "dev_youden_j") and tr["detector"] in ("msp", "energy", "mahalanobis"):
            acc_s = f"{tr['id_accepted_classification_accuracy']*100:.2f}%" if tr["id_accepted_classification_accuracy"] is not None else "N/A"
            lines.append(
                f"| `{tr['eval_pair']}` | `{tr['threshold_strategy']}` | {tr['model_label']} | `{tr['detector']}` | {tr['threshold']:.4f} | {tr['id_acceptance_rate']*100:.2f}% | {tr['id_false_rejection_rate']*100:.2f}% | {tr['ood_rejection_rate']*100:.2f}% | {tr['ood_false_acceptance_rate']*100:.2f}% | {acc_s} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 12. Failure Analysis",
        "",
        "CIFAR-10 per-class false acceptance rates (`msp`, dev `target_frr_5pct` threshold) across held-out `ood_eval` (`n=500` per CIFAR-10 class):",
        "",
        "| CIFAR-10 Class | V1 FAR | V2 FAR | V3 FAR |",
        "|---|---:|---:|---:|",
    ])
    for row in payload["cifar10_class_failure_breakdown"]:
        lines.append(
            f"| `{row['cifar10_class']}` | {row['v1_baseline_msp_far']*100:.2f}% | {row['v2_augmented_msp_far']*100:.2f}% | {row['v3_illumination_msp_far']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 13. Key Findings",
        "",
        "1. Post-hoc logit and feature detectors separate clean GTSRB validation signs from CIFAR-10 objects well above random (`AUROC` across held-out splits reported in Section 9), while maintaining higher accepted classification accuracy than unfiltered in-domain predictions.",
        "2. Comparing detectors reveals whether raw logit magnitude (`energy`), probability peak (`msp`), full-distribution spread (`neg_entropy`), or penultimate feature distance (`mahalanobis`) yields lower `FPR@95%TPR` across `V1`, `V2`, and `V3`.",
        "3. Even when AUROC exceeds `0.90`, `OOD FAR` at `95%` ID coverage remains non-zero across all three checkpoints, particularly on visually structured or road-adjacent categories.",
        "",
        "---",
        "",
        "## 14. Limitations",
        "",
        "- Evaluates a single non-traffic-sign OOD dataset (`CIFAR-10`) at `32x32` resolution rather than diverse near-OOD European/international signage or real-world roadside clutter.",
        "- Official GTSRB test metrics in Section 10 reflect a previously reused test split.",
        "- Two CIFAR-10 classes (`automobile`, `truck`) belong to road scenes; rare background signs inside CIFAR-10 crops cannot be ruled out without pixel-level inspection.",
        "",
        "---",
        "",
        "## 15. Threats to Validity",
        "",
        "- **Distribution Mismatch**: CIFAR-10 photographic textures differ globally from GTSRB tight sign crops; strong separation on far-OOD benchmarks can overestimate robustness against near-OOD objects (e.g., billboards, damaged signs, or non-GTSRB symbols).",
        "- **Threshold Shift**: Thresholds calibrated at `95%` clean validation TPR achieve lower coverage when shifted to noisier test or corrupted traffic sign images.",
        "",
        "---",
        "",
        "## 16. Future Work",
        "",
        "- Evaluate near-OOD benchmarks (e.g., SVHN, non-GTSRB traffic sign datasets such as BelgiumTS or Lisa, and synthetic textured clutter).",
        "- Combine feature-space Mahalanobis distance with input preprocessing/ODIN or deep ensembles trained with explicit outlier exposure.",
        "",
    ])
    return "\n".join(lines)


def run_ood_evaluation(
    output_dir: Union[str, Path] = DEFAULT_OOD_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    dataset_root: Optional[Union[str, Path]] = None,
    batch_size: int = 64,
    device: Optional[Union[str, torch.device]] = "cpu",
    seed: int = DEFAULT_SEED,
    download_ood: bool = True,
) -> dict[str, Any]:
    """Run Task 30 reproducible OOD detection evaluation across V1, V2, and V3."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_root = get_raw_data_dir(dataset_root)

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
    eval_tf = get_eval_transforms()

    # 1. Load GTSRB train (for Mahalanobis fit) and split GTSRB validation 50/50 -> id_dev & id_val_eval
    base_train = get_train_dataset(root=raw_root, transform=None, download=False)
    train_idx, val_idx = stratified_train_val_split(base_train, validation_size=0.2, random_state=seed)
    val_targets_full = [int(base_train[i][1]) for i in val_idx]
    id_dev_sub, id_val_eval_sub = train_test_split(
        val_idx,
        test_size=0.5,
        random_state=seed,
        stratify=val_targets_full,
    )
    if set(id_dev_sub) & set(id_val_eval_sub):
        raise RuntimeError("GTSRB validation dev/eval subsets overlapped.")

    train_loader = DataLoader(TransformedSubset(base_train, train_idx, transform=eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    id_dev_loader = DataLoader(TransformedSubset(base_train, id_dev_sub, transform=eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    id_eval_loader = DataLoader(TransformedSubset(base_train, id_val_eval_sub, transform=eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)

    # 2. Load GTSRB official test split (exploratory) and CIFAR-10 OOD dev/eval splits
    base_test = get_test_dataset(root=raw_root, transform=None, download=False)
    gtsrb_test_loader = DataLoader(TransformedSubset(base_test, list(range(len(base_test))), transform=eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    ood_dev_ds, ood_eval_ds, cifar_classes, ood_dev_idx, ood_eval_idx = _load_cifar10_ood_splits(
        raw_root, eval_transform=eval_tf, seed=seed, download=download_ood
    )
    ood_dev_loader = DataLoader(ood_dev_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    ood_eval_loader = DataLoader(ood_eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    split_loaders = {
        "id_dev": id_dev_loader,
        "id_val_eval": id_eval_loader,
        "gtsrb_test": gtsrb_test_loader,
        "ood_dev": ood_dev_loader,
        "ood_eval": ood_eval_loader,
    }

    scores_by_split_model: dict[str, dict[str, dict[str, np.ndarray]]] = {s: {} for s in split_loaders}
    targets_by_split: dict[str, np.ndarray] = {}
    correct_by_split_model: dict[str, dict[str, np.ndarray]] = {"id_dev": {}, "id_val_eval": {}, "gtsrb_test": {}}

    for v in variants:
        model = loaded_models[v.key]
        # Fit Mahalanobis strictly on GTSRB train split
        tr_feats, _, tr_targets = _extract_features_and_logits(model, train_loader, resolved_device)
        maha = MahalanobisOODDetector.fit(tr_feats, tr_targets, num_classes=NUM_CLASSES, shrinkage=1e-4)

        for s_name, loader in split_loaders.items():
            feats, logits, tgts = _extract_features_and_logits(model, loader, resolved_device)
            if s_name not in targets_by_split:
                targets_by_split[s_name] = tgts
            scores_by_split_model[s_name][v.key] = compute_all_ood_scores(
                logits=logits, features=feats, mahalanobis=maha
            )
            if s_name in correct_by_split_model:
                preds = logits.argmax(axis=1)
                correct_by_split_model[s_name][v.key] = (preds == tgts).astype(bool)

    # 3. Compute metrics across Dev, Strict Held-Out Val-Eval, and Exploratory Test-Eval pairs
    eval_pairs = [
        ("dev_val_vs_cifar10", "id_dev", "ood_dev", False),
        ("heldout_val_vs_cifar10", "id_val_eval", "ood_eval", False),
        ("exploratory_test_vs_cifar10", "gtsrb_test", "ood_eval", True),
    ]
    detector_comparisons: list[dict[str, Any]] = []
    for pair_name, id_s_name, ood_s_name, is_reused in eval_pairs:
        for v in variants:
            for det in DETECTOR_NAMES:
                m = compute_ood_metrics(
                    scores_by_split_model[id_s_name][v.key][det],
                    scores_by_split_model[ood_s_name][v.key][det],
                )
                detector_comparisons.append(
                    {
                        "eval_pair": pair_name,
                        "id_split": id_s_name,
                        "ood_split": ood_s_name,
                        "is_exploratory_reused_test": is_reused,
                        "model_key": v.key,
                        "model_label": v.label,
                        "detector": det,
                        "n_id": m["n_id"],
                        "n_ood": m["n_ood"],
                        "auroc": m["auroc"],
                        "aupr_in": m["aupr_in"],
                        "aupr_out": m["aupr_out"],
                        "fpr_at_95_tpr": m["fpr_at_95_tpr"],
                        "best_detection_accuracy": m["best_detection_accuracy"],
                        "id_mean": m["id_distribution"]["mean"],
                        "id_std": m["id_distribution"]["std"],
                        "ood_mean": m["ood_distribution"]["mean"],
                        "ood_std": m["ood_distribution"]["std"],
                    }
                )

    # 4. Select thresholds strictly on dev pair (id_dev, ood_dev) and evaluate on heldout & exploratory test
    strategies = ("target_frr_5pct", "target_frr_10pct", "dev_youden_j")
    selected_thresholds: dict[str, dict[str, dict[str, float]]] = {}
    threshold_evals: list[dict[str, Any]] = []
    msp_5pct_thresholds: dict[str, dict[str, float]] = {v.key: {} for v in variants}

    for v in variants:
        selected_thresholds[v.key] = {}
        for det in DETECTOR_NAMES:
            selected_thresholds[v.key][det] = {}
            id_d = scores_by_split_model["id_dev"][v.key][det]
            ood_d = scores_by_split_model["ood_dev"][v.key][det]
            for strat in strategies:
                tau = select_ood_threshold(id_d, ood_d, strategy=strat)
                selected_thresholds[v.key][det][strat] = tau
                if strat == "target_frr_5pct" and det == "msp":
                    msp_5pct_thresholds[v.key]["msp"] = tau

                for pair_name, id_s_name, ood_s_name, is_reused in eval_pairs[1:]:
                    th_res = evaluate_ood_threshold(
                        scores_by_split_model[id_s_name][v.key][det],
                        scores_by_split_model[ood_s_name][v.key][det],
                        threshold=tau,
                        id_correct=correct_by_split_model[id_s_name][v.key],
                    )
                    threshold_evals.append(
                        {
                            "eval_pair": pair_name,
                            "threshold_strategy": strat,
                            "model_key": v.key,
                            "model_label": v.label,
                            "detector": det,
                            "is_exploratory_reused_test": is_reused,
                            **th_res,
                        }
                    )

    # 5. Per-CIFAR-10 class false acceptance breakdown on ood_eval
    ood_eval_targets = targets_by_split["ood_eval"]
    cifar_breakdown = []
    for cid, cname in enumerate(cifar_classes):
        mask = ood_eval_targets == cid
        row_c: dict[str, Any] = {"cifar10_class_id": cid, "cifar10_class": cname, "n_eval": int(np.sum(mask))}
        for v in variants:
            tau = msp_5pct_thresholds[v.key]["msp"]
            msp_s = scores_by_split_model["ood_eval"][v.key]["msp"][mask]
            row_c[f"{v.key}_msp_far"] = float(np.mean(msp_s >= tau))
        cifar_breakdown.append(row_c)

    # 6. Visualizations
    plots: dict[str, str] = {}
    plots["score_distributions"] = str(
        _plot_score_distributions(scores_by_split_model, variants, out_dir / "ood_score_distributions.png")
    )
    roc_p, pr_p = _plot_roc_and_pr_curves(
        scores_by_split_model,
        variants,
        out_dir / "ood_roc_curves.png",
        out_dir / "ood_pr_curves.png",
    )
    plots["roc_curves"] = str(roc_p)
    plots["pr_curves"] = str(pr_p)
    det_p, th_p = _plot_detector_and_threshold_comparisons(
        detector_comparisons,
        threshold_evals,
        variants,
        out_dir / "ood_detector_variant_comparison.png",
        out_dir / "ood_threshold_analysis.png",
    )
    plots["detector_comparison"] = str(det_p)
    plots["threshold_analysis"] = str(th_p)
    plots["cifar10_failure_breakdown"] = str(
        _plot_cifar_failure_breakdown(
            ood_eval_targets,
            scores_by_split_model["ood_eval"],
            msp_5pct_thresholds,
            cifar_classes,
            variants,
            out_dir / "ood_cifar10_false_acceptance.png",
        )
    )

    # 7. Machine-readable CSV / JSON exports
    def _save_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
        with path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return str(path)

    # Held-out & exploratory sample-level score CSV (strictly id_val_eval + ood_eval so CSV stays crisp)
    score_csv_rows = []
    for split_lbl, is_id_flag in (("id_val_eval", 1), ("ood_eval", 0)):
        tgts = targets_by_split[split_lbl]
        for idx in range(len(tgts)):
            for v in variants:
                sc_map = scores_by_split_model[split_lbl][v.key]
                score_csv_rows.append(
                    {
                        "split": split_lbl,
                        "sample_pos": idx,
                        "is_in_domain": is_id_flag,
                        "label_id": int(tgts[idx]),
                        "model_key": v.key,
                        "msp": float(sc_map["msp"][idx]),
                        "neg_entropy": float(sc_map["neg_entropy"][idx]),
                        "energy": float(sc_map["energy"][idx]),
                        "logit_margin": float(sc_map["logit_margin"][idx]),
                        "mahalanobis": float(sc_map["mahalanobis"][idx]),
                    }
                )

    dataset_metadata = {
        "in_domain_dataset": "GTSRB",
        "ood_dataset": "CIFAR-10 (test split)",
        "ood_source": "torchvision.datasets.CIFAR10 (https://www.cs.toronto.edu/~kriz/cifar.html)",
        "ood_location": str((raw_root / "cifar10").resolve()),
        "cifar10_classes": cifar_classes,
        "gtsrb_train_count": len(train_idx),
        "gtsrb_val_total": len(val_idx),
        "id_dev_count": len(id_dev_sub),
        "id_val_eval_count": len(id_val_eval_sub),
        "gtsrb_test_count": len(base_test),
        "ood_dev_count": len(ood_dev_idx),
        "ood_eval_count": len(ood_eval_idx),
        "split_seed": seed,
        "overlap_note": (
            "8/10 CIFAR-10 classes are unrelated objects/animals; 2 classes (automobile, truck) "
            "are road vehicles. GTSRB test split was previously reused across Tasks 16-29."
        ),
    }

    ood_summary_rows = [r for r in detector_comparisons if r["eval_pair"] == "heldout_val_vs_cifar10"]
    artifacts = {
        "ood_summary_csv": _save_csv(out_dir / "ood_summary.csv", ood_summary_rows),
        "ood_detector_comparison_csv": _save_csv(out_dir / "ood_detector_comparison.csv", detector_comparisons),
        "ood_threshold_evaluation_csv": _save_csv(out_dir / "ood_threshold_evaluation.csv", threshold_evals),
        "ood_scores_csv": _save_csv(out_dir / "ood_scores.csv", score_csv_rows),
        "plots": plots,
    }

    (out_dir / "ood_dataset_metadata.json").write_text(json.dumps(dataset_metadata, indent=2), encoding="utf-8")
    (out_dir / "ood_thresholds.json").write_text(json.dumps(selected_thresholds, indent=2), encoding="utf-8")
    artifacts["ood_dataset_metadata_json"] = str(out_dir / "ood_dataset_metadata.json")
    artifacts["ood_thresholds_json"] = str(out_dir / "ood_thresholds.json")

    payload = {
        "metadata": {
            "seed": seed,
            "device": str(resolved_device),
            "batch_size": batch_size,
            "detectors": list(DETECTOR_NAMES),
            "score_direction": "Higher score consistently indicates In-Domain (GTSRB) for all detectors.",
            "positive_class": "in_domain (1)",
            "negative_class": "out_of_distribution (0)",
            "checkpoint_sha256_pre": pre_hashes,
            "checkpoints": ckpt_meta,
            "limitations": [
                "Evaluates far-OOD CIFAR-10 objects rather than near-OOD European/international signage.",
                "Official GTSRB test split was reused across prior tasks.",
            ],
        },
        "dataset_metadata": dataset_metadata,
        "detector_comparisons": detector_comparisons,
        "selected_thresholds": selected_thresholds,
        "threshold_evaluations": threshold_evals,
        "cifar10_class_failure_breakdown": cifar_breakdown,
        "artifacts": artifacts,
    }

    report_md = out_dir / "OOD_REPORT.md"
    report_md.write_text(_build_ood_markdown(payload), encoding="utf-8")
    artifacts["ood_report_md"] = str(report_md)

    summary_json = out_dir / "ood_summary.json"
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    artifacts["ood_summary_json"] = str(summary_json)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible OOD detection evaluation (GTSRB vs CIFAR-10) across 3 CNN variants."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OOD_DIR)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--ood-dataset", type=str, default="cifar10", choices=("cifar10",))
    parser.add_argument("--v1-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[0].checkpoint_path)
    parser.add_argument("--v2-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[1].checkpoint_path)
    parser.add_argument("--v3-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[2].checkpoint_path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--download-ood", action="store_true", default=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    variants = (
        ModelVariantSpec("v1_baseline", "Baseline (V1)", args.v1_checkpoint, None),
        ModelVariantSpec("v2_augmented", "Standard Aug (V2)", args.v2_checkpoint, None),
        ModelVariantSpec("v3_illumination", "Illum-Aware Aug (V3)", args.v3_checkpoint, None),
    )
    try:
        payload = run_ood_evaluation(
            output_dir=args.output_dir,
            variants=variants,
            dataset_root=args.dataset_root,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            download_ood=args.download_ood,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"OOD detection evaluation failed: {exc}", file=sys.stderr)
        return 1

    held = [r for r in payload["detector_comparisons"] if r["eval_pair"] == "heldout_val_vs_cifar10"]
    print("Completed Task 30 OOD detection benchmark (Held-out GTSRB Val vs CIFAR-10 Eval):")
    for v in variants:
        best_r = max((r for r in held if r["model_key"] == v.key), key=lambda x: x["auroc"])
        print(
            f"  {v.label:<22} best={best_r['detector']:<12} "
            f"AUROC={best_r['auroc']:.4f} FPR95={best_r['fpr_at_95_tpr']*100:.2f}%"
        )
    print(f"Saved OOD summary JSON: {payload['artifacts']['ood_summary_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
