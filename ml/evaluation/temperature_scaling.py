"""Post-hoc temperature scaling calibration fitted on the GTSRB validation split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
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

from ml.data.class_mapping import NUM_CLASSES
from ml.data.dataset import get_test_dataset
from ml.data.loaders import create_train_val_loaders
from ml.data.validation import validate_dataset
from ml.evaluation.calibration import (
    DEFAULT_NUM_BINS,
    DEFAULT_THRESHOLDS,
    _collect_logits_shared_dataloader,
    evaluate_calibration_from_logits,
)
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

DEFAULT_TS_DIR: Path = DEFAULT_REPORTS_DIR / "temperature_scaling"
DEFAULT_VALIDATION_SIZE: float = 0.2
DEFAULT_SPLIT_SEED: int = 42


@dataclass(frozen=True)
class TemperatureOptimizerConfig:
    """Configuration for scalar temperature LBFGS optimization."""

    optimizer: str = "LBFGS"
    init_temperature: float = 1.0
    lr: float = 0.1
    max_iter: int = 100
    tolerance_grad: float = 1e-7
    tolerance_change: float = 1e-9
    line_search_fn: str = "strong_wolfe"


@dataclass(frozen=True)
class TemperatureFitSummary:
    """Result of fitting a scalar temperature on validation logits and labels."""

    temperature: float
    sample_count: int
    nll_before: float
    nll_after: float
    nll_reduction: float
    argmax_preserved: bool
    optimizer_steps: int
    optimizer_config: dict[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def validate_temperature(temperature: float) -> float:
    """Validate that scalar ``temperature`` is finite and strictly positive (``> 0``)."""
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError(
            f"temperature must be a finite positive number (> 0), got {temperature!r}."
        )
    return float(temperature)


def _validate_logits_and_targets(
    logits: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate finite 2D logits ``(N, C>=2)`` and matching 1D integer targets ``(N,)``."""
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
    return logits_t, targets_long


def scale_logits(
    logits: Union[torch.Tensor, np.ndarray],
    temperature: float,
) -> torch.Tensor:
    """Divide finite 2D+ logits by a validated positive scalar ``temperature``."""
    temp = validate_temperature(temperature)
    logits_t = torch.as_tensor(logits, dtype=torch.float64)
    if logits_t.ndim < 2 or logits_t.shape[0] == 0:
        raise ValueError(
            f"logits must have >= 2 dimensions and non-empty batch size, got shape {tuple(logits_t.shape)}."
        )
    if not bool(torch.isfinite(logits_t).all()):
        raise ValueError("logits contain non-finite values (NaN or Inf).")
    return logits_t / temp


def apply_temperature_to_logits(
    logits: Union[torch.Tensor, np.ndarray],
    temperature: float,
) -> dict[str, np.ndarray]:
    """Compute temperature-scaled logits, calibrated softmax probabilities, predictions, and confidences."""
    scaled_t = scale_logits(logits, temperature=temperature)
    probs_t = torch.softmax(scaled_t, dim=-1)
    confs_t, preds_t = probs_t.max(dim=-1)
    return {
        "scaled_logits": scaled_t.cpu().numpy(),
        "probabilities": probs_t.cpu().numpy(),
        "predictions": preds_t.cpu().numpy().astype(np.int64),
        "confidences": confs_t.cpu().numpy(),
    }


class TemperatureScaler(nn.Module):
    """Lightweight post-hoc scalar temperature module wrapping inference logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        self._init_temp = validate_temperature(temperature)
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(self._init_temp), dtype=torch.float64)
        )

    @property
    def temperature(self) -> float:
        """Current positive scalar temperature."""
        return float(torch.exp(self.log_temperature.detach()).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Return ``logits / exp(log_temperature)``."""
        temp = torch.exp(self.log_temperature)
        return logits.to(dtype=torch.float64) / temp


def fit_temperature(
    val_logits: Union[torch.Tensor, np.ndarray],
    val_targets: Union[torch.Tensor, np.ndarray],
    config: Optional[TemperatureOptimizerConfig] = None,
    device: Optional[Union[str, torch.device]] = "cpu",
) -> TemperatureFitSummary:
    """Fit a single positive scalar temperature minimizing validation NLL via LBFGS.

    Parameterizes ``log_temperature`` so ``T = exp(log_temperature) > 0`` at every
    line-search evaluation, ensuring deterministic convergence without mutating any
    backbone CNN parameters.
    """
    cfg = TemperatureOptimizerConfig() if config is None else config
    validate_temperature(cfg.init_temperature)
    logits_t, targets_t = _validate_logits_and_targets(val_logits, val_targets)

    resolved_device = torch.device("cpu" if device is None else device)
    logits_t = logits_t.to(device=resolved_device)
    targets_t = targets_t.to(device=resolved_device)

    nll_before = float(F.cross_entropy(logits_t, targets_t, reduction="mean").item())
    raw_preds = logits_t.argmax(dim=1)

    scaler = TemperatureScaler(temperature=cfg.init_temperature).to(device=resolved_device)
    optimizer = torch.optim.LBFGS(
        [scaler.log_temperature],
        lr=float(cfg.lr),
        max_iter=int(cfg.max_iter),
        tolerance_grad=float(cfg.tolerance_grad),
        tolerance_change=float(cfg.tolerance_change),
        line_search_fn=cfg.line_search_fn,
    )

    step_counter = [0]

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(scaler(logits_t), targets_t, reduction="mean")
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Temperature optimization encountered non-finite NLL.")
        loss.backward()
        step_counter[0] += 1
        return loss

    optimizer.step(_closure)

    fitted_temp = scaler.temperature
    if not math.isfinite(fitted_temp) or fitted_temp <= 0.0:
        raise RuntimeError(f"Optimization produced invalid temperature: {fitted_temp!r}.")

    with torch.inference_mode():
        scaled_t = scale_logits(logits_t, fitted_temp)
        nll_after = float(F.cross_entropy(scaled_t, targets_t, reduction="mean").item())
        scaled_preds = scaled_t.argmax(dim=1)
        argmax_ok = bool(torch.equal(raw_preds, scaled_preds))

    if not math.isfinite(nll_after):
        raise RuntimeError("Scaled NLL is non-finite after temperature optimization.")
    if nll_after > nll_before + 1e-7 and cfg.init_temperature == 1.0:
        raise RuntimeError(
            f"Temperature optimization worsened NLL from {nll_before:.6f} to {nll_after:.6f}."
        )

    return TemperatureFitSummary(
        temperature=fitted_temp,
        sample_count=int(logits_t.shape[0]),
        nll_before=nll_before,
        nll_after=nll_after,
        nll_reduction=nll_before - nll_after,
        argmax_preserved=argmax_ok,
        optimizer_steps=int(step_counter[0]),
        optimizer_config=asdict(cfg),
    )


def _strip_raw_confs(res: dict[str, Any]) -> dict[str, Any]:
    res.pop("_raw_correct_confs", None)
    res.pop("_raw_incorrect_confs", None)
    return res


def _plot_raw_vs_scaled_reliability(
    clean_pairs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    fitted_temps: Mapping[str, float],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, len(variants), figsize=(17.5, 9.6), sharex=True, sharey=True)
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    try:
        for col, v in enumerate(variants):
            t_val = fitted_temps[v.key]
            for row, (mode_key, mode_lbl) in enumerate(
                [("raw", "Raw (T=1.000)"), ("scaled", f"Temp-Scaled (T={t_val:.4f})")]
            ):
                ax = axes[row, col]
                res = clean_pairs[v.key][mode_key]
                bins = [b for b in res["reliability_bins"] if not b["is_empty"]]
                mids = [b["midpoint"] for b in bins]
                accs = [b["avg_accuracy"] for b in bins]
                confs = [b["avg_confidence"] for b in bins]
                width = 1.0 / max(1, len(res["reliability_bins"]))

                ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
                ax.bar(mids, accs, width=width * 0.88, color=colors[v.key], edgecolor="#1e293b", alpha=0.82, label="Bin accuracy")
                for m, a, c in zip(mids, accs, confs):
                    lo, hi = min(a, c), max(a, c)
                    ax.bar(m, hi - lo, bottom=lo, width=width * 0.88, color="#ef4444", alpha=0.22, edgecolor="#dc2626", linewidth=0.6)

                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.04)
                ax.set_title(
                    f"{v.label} — {mode_lbl}\nAcc: {res['accuracy']*100:.2f}% | ECE: {res['ece']:.4f} | MCE: {res['mce']:.4f}",
                    fontsize=9.8,
                    fontweight="bold",
                )
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(loc="upper left", fontsize=8, frameon=True)
                if row == 1:
                    ax.set_xlabel("Confidence Bin Midpoint", fontsize=10)
                if col == 0:
                    ax.set_ylabel("Empirical Accuracy", fontsize=10)

        fig.suptitle(
            "Clean Official GTSRB Test Reliability Diagrams: Raw vs. Validation-Fitted Temperature Scaling",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_nll_ece_brier_comparison(
    val_pairs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    clean_pairs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    fitted_temps: Mapping[str, float],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    labels = [f"{v.label}\n(T={fitted_temps[v.key]:.3f})" for v in variants]
    x = np.arange(len(variants))
    w = 0.34
    try:
        for r_idx, (split_name, pair_map) in enumerate([("Validation Split", val_pairs), ("Official Test (Clean)", clean_pairs)]):
            for c_idx, (mkey, mlbl) in enumerate([("nll", "NLL"), ("ece", "ECE"), ("brier_score", "Brier Score")]):
                ax = axes[r_idx, c_idx]
                raw_vals = [pair_map[v.key]["raw"][mkey] for v in variants]
                sc_vals = [pair_map[v.key]["scaled"][mkey] for v in variants]
                b1 = ax.bar(x - w / 2, raw_vals, width=w, color="#64748b", label="Raw (T=1.0)")
                b2 = ax.bar(x + w / 2, sc_vals, width=w, color="#2563eb", label="Temp-Scaled")
                for bars in (b1, b2):
                    for bar in bars:
                        h = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width() / 2.0, h + max(raw_vals) * 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=9)
                ax.set_ylabel(mlbl, fontsize=10)
                ax.set_title(f"{split_name} — {mlbl}", fontsize=10.5, fontweight="bold")
                ax.set_ylim(0.0, max(raw_vals + sc_vals) * 1.24)
                ax.grid(axis="y", linestyle=":", alpha=0.5)
                ax.legend(loc="upper right", fontsize=8, frameon=True)

        fig.suptitle(
            "Validation & Clean Test Calibration Metrics Before vs. After Temperature Scaling",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_confidence_dist_comparison(
    raw_confs: Mapping[str, Mapping[str, np.ndarray]],
    scaled_confs: Mapping[str, Mapping[str, np.ndarray]],
    fitted_temps: Mapping[str, float],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, len(variants), figsize=(17.5, 8.8), sharex=True, sharey=True)
    bins = np.linspace(0.0, 1.0, 21)
    try:
        for col, v in enumerate(variants):
            for row, (title_sfx, cdict) in enumerate([("Raw (T=1.0)", raw_confs), (f"Temp-Scaled (T={fitted_temps[v.key]:.3f})", scaled_confs)]):
                ax = axes[row, col]
                c_arr = cdict[v.key]["correct"]
                i_arr = cdict[v.key]["incorrect"]
                ax.hist(c_arr, bins=bins, density=True, alpha=0.6, color="#16a34a", label=f"Correct (mean={c_arr.mean():.3f})")
                ax.hist(i_arr, bins=bins, density=True, alpha=0.6, color="#dc2626", label=f"Incorrect (mean={i_arr.mean():.3f})")
                ax.set_title(f"{v.label} — {title_sfx}", fontsize=10, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(loc="upper left", fontsize=8, frameon=True)
                if row == 1:
                    ax.set_xlabel("Top-1 Softmax Confidence", fontsize=10)
                if col == 0:
                    ax.set_ylabel("Density (Clean Test)", fontsize=10)

        fig.suptitle(
            "Clean Test Confidence Distributions (Correct vs. Incorrect): Raw vs. Temp-Scaled",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_corruption_transfer(
    cond_results: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    conds = list(SELECTED_CONDITIONS)
    x = np.arange(len(conds))
    w = 0.25
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.8))
    try:
        for ax, mkey, mlbl in [
            (axes[0, 0], "ece", "ECE (Solid=Scaled, Hatched=Raw)"),
            (axes[0, 1], "nll", "NLL (Solid=Scaled, Hatched=Raw)"),
            (axes[1, 0], "brier_score", "Brier Score (Solid=Scaled, Hatched=Raw)"),
            (axes[1, 1], "overconfidence_gap", "Overconfidence Gap (Solid=Scaled, Hatched=Raw)"),
        ]:
            for idx, v in enumerate(variants):
                raw_v = [cond_results[c][v.key]["raw"][mkey] for c in conds]
                sc_v = [cond_results[c][v.key]["scaled"][mkey] for c in conds]
                pos = x + (idx - 1) * w
                ax.bar(pos - w * 0.22, raw_v, width=w * 0.44, color=colors[v.key], alpha=0.45, hatch="//", edgecolor="#1e293b", label=f"{v.label} Raw" if idx == 0 else None)
                ax.bar(pos + w * 0.22, sc_v, width=w * 0.44, color=colors[v.key], alpha=0.95, edgecolor="#1e293b", label=f"{v.label} Scaled")
            if mkey == "overconfidence_gap":
                ax.axhline(0.0, color="#111111", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(conds, rotation=28, ha="right", fontsize=9)
            ax.set_title(mlbl, fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)

        fig.suptitle(
            "Validation-Fitted Temperature Transfer Across Clean & Severe Corruptions (N=12,630/cond)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_risk_coverage_comparison(
    cond_results: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(2, len(variants), figsize=(17.5, 9.2), sharex=True)
    try:
        for col, v in enumerate(variants):
            for row, (cond, c_lbl) in enumerate([("clean", "Clean Test"), ("occlusion_s3", "Occlusion S3")]):
                ax = axes[row, col]
                for mode, ls, col_c, lbl in [
                    ("raw", "--", "#64748b", "Raw"),
                    ("scaled", "-", "#2563eb", "Temp-Scaled"),
                ]:
                    res = cond_results[cond][v.key][mode]
                    pts = res["risk_coverage_points"]
                    covs = [p["effective_coverage"] * 100.0 for p in pts]
                    risks = [p["selective_risk"] * 100.0 for p in pts]
                    ax.plot(covs, risks, linestyle=ls, color=col_c, linewidth=2.2, label=f"{lbl} (AURC={res['aurc']:.4f})")
                ax.set_title(f"{v.label} — {c_lbl}", fontsize=10.5, fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.5)
                ax.legend(loc="upper left", fontsize=8.5, frameon=True)
                if row == 1:
                    ax.set_xlabel("Coverage (%)", fontsize=10)
                if col == 0:
                    ax.set_ylabel("Selective Risk (%)", fontsize=10)

        fig.suptitle(
            "Risk-Coverage Comparison: Raw vs. Temperature-Scaled Probabilities",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_threshold_selective_comparison(
    cond_results: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16.0, 9.5))
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    try:
        for v in variants:
            raw_t = cond_results["clean"][v.key]["raw"]["threshold_metrics"]
            sc_t = cond_results["clean"][v.key]["scaled"]["threshold_metrics"]
            th = [r["threshold"] for r in raw_t]

            ax1.plot(th, [r["coverage"] * 100.0 for r in raw_t], "--", color=colors[v.key], alpha=0.65, label=f"{v.label} Raw")
            ax1.plot(th, [r["coverage"] * 100.0 for r in sc_t], "-o", color=colors[v.key], linewidth=2.0, label=f"{v.label} Scaled")

            ax2.plot(th, [r["selective_accuracy"] * 100.0 for r in raw_t], "--", color=colors[v.key], alpha=0.65, label=f"{v.label} Raw")
            ax2.plot(th, [r["selective_accuracy"] * 100.0 for r in sc_t], "-o", color=colors[v.key], linewidth=2.0, label=f"{v.label} Scaled")

        ax1.set_title("Clean Coverage vs. Threshold (Raw vs. Scaled)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Coverage (%)")
        ax1.set_xlabel("Confidence Threshold")
        ax2.set_title("Clean Selective Accuracy vs. Threshold (Raw vs. Scaled)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Selective Accuracy (%)")
        ax2.set_xlabel("Confidence Threshold")

        # Bottom row: High-confidence errors >= 0.90 across conditions (Raw vs Scaled)
        conds = list(SELECTED_CONDITIONS)
        x = np.arange(len(conds))
        w = 0.25
        for idx, v in enumerate(variants):
            raw_e90 = [cond_results[c][v.key]["raw"]["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"] for c in conds]
            sc_e90 = [cond_results[c][v.key]["scaled"]["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"] for c in conds]
            pos = x + (idx - 1) * w
            ax3.bar(pos, raw_e90, width=w, color=colors[v.key], alpha=0.88, label=f"{v.label} Raw")
            ax4.bar(pos, sc_e90, width=w, color=colors[v.key], alpha=0.88, label=f"{v.label} Scaled")

        for ax, t_str in ((ax3, "Errors with Confidence >= 0.90 (Raw)"), (ax4, "Errors with Confidence >= 0.90 (Temp-Scaled)")):
            ax.set_xticks(x)
            ax.set_xticklabels(conds, rotation=28, ha="right", fontsize=9)
            ax.set_ylabel("Error Count")
            ax.set_title(t_str, fontsize=11, fontweight="bold")

        ymax_e = max(ax3.get_ylim()[1], ax4.get_ylim()[1])
        ax3.set_ylim(0, ymax_e)
        ax4.set_ylim(0, ymax_e)

        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=7.5, ncol=2 if ax in (ax1, ax2) else 1, frameon=True)

        fig.suptitle(
            "Threshold Selective Prediction & High-Confidence Errors Before vs. After Scaling",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _build_temperature_markdown(payload: Mapping[str, Any]) -> str:
    meta = payload["metadata"]
    fits = payload["fitted_temperatures"]
    val_res = payload["validation_results"]
    cond_res = payload["condition_results"]
    sev_conds = [c for c in meta["conditions"] if c != "clean"]

    def _sev_mean(mk: str, mode: str, field: str) -> float:
        return float(np.mean([cond_res[c][mk][mode][field] for c in sev_conds]))

    lines = [
        "# Post-Hoc Temperature Scaling & Calibration Transfer Report",
        "",
        "> **Reused-Split Exploratory Notice**: Single scalar temperatures were fitted on the GTSRB `20%` stratified validation split (`random_state=42`) that had previously been used for checkpoint epoch selection during training. Test and synthetic-corruption evaluations were run on the same `12,630`-image official GTSRB test split used in earlier tasks. Accordingly, results here represent **exploratory post-hoc calibration diagnostics**, not unbiased independent calibration validation, real-world safety evidence, or deployment readiness.",
        "",
        "## 1. Objective",
        "",
        "Evaluate whether post-hoc scalar temperature scaling (`logits / T`), fitted exclusively on validation logits and labels without retraining network weights, improves calibration reliability (`ECE`, `MCE`, `Brier score`, `NLL`) and selective prediction across `TrafficSignCNN` variants `V1` (Baseline), `V2` (Standard Augmentation), and `V3` (Illumination-Aware Augmentation) on clean and corrupted official GTSRB test inputs.",
        "",
        "---",
        "",
        "## 2. Temperature Scaling Theory",
        "",
        "Temperature scaling divides pre-softmax logits $z \\in \\mathbb{R}^{K}$ by a single positive scalar $T > 0$ before softmax normalization: $\\hat{p}_k = \\text{softmax}(z / T)_k$. Because positive scaling preserves logit ordering ($z_i > z_j \\iff z_i / T > z_j / T$), top-1 predictions and classification accuracy remain invariant while probability sharpness softens ($T > 1$) or sharpens ($T < 1$). Here $\\log T$ is optimized with `torch.optim.LBFGS` (`strong_wolfe` line search) to minimize validation Negative Log Likelihood (NLL).",
        "",
        "---",
        "",
        "## 3. Methodology",
        "",
        "- **Calibration Fitting (`ml/evaluation/temperature_scaling.py`)**: Uses validation logits in `float64` (`LBFGS`, `lr=0.1`, `max_iter=100`, initialized at `T=1.0`) strictly on the `20%` stratified validation split (`validation_size=0.2, random_state=42`).",
        "- **Test & Corruption Transfer**: Applies each model's single validation-fitted scalar $T$ identically across clean and `5` severe synthetic corruptions (`low_light_s3`, `gaussian_blur_s3`, `gaussian_noise_s3`, `occlusion_s3`, `rotation_s3`) on `N=12,630` test images (`seed=42`, `get_eval_transforms()`). Separate temperatures are **never** fitted on test or corrupted data.",
        "",
        "---",
        "",
        "## 4. Model Variants",
        "",
        "| Variant | Fitted Temperature `T` | Val Samples | Opt Steps | Argmax Preserved | Checkpoint SHA-256 |",
        "|---|---:|---:|---:|:---:|---|",
    ]
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        f = fits[mk]
        lines.append(
            f"| {lbl} | `{f['temperature']:.6f}` | {f['sample_count']:,} | {f['optimizer_steps']} | {f['argmax_preserved']} | `{meta['checkpoint_sha256_pre'][mk]}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Calibration Fitting Split",
        "",
        f"Validation split reconstructed deterministically via `create_train_val_loaders(validation_size={meta['validation_size']}, random_state={meta['split_seed']}, batch_size={meta['batch_size']})` yielding **`{fits['v1_baseline']['sample_count']:,}`** stratified validation images across `43` classes using deterministic evaluation transforms (`shuffle=False`).",
        "",
        "---",
        "",
        "## 6. Validation Metrics Before and After Scaling",
        "",
        "| Variant | `T` | Val Acc (Raw / Scaled) | Val NLL (Raw -> Scaled) | Val ECE (Raw -> Scaled) | Val MCE (Raw -> Scaled) | Val Brier (Raw -> Scaled) | Val Mean Conf (Raw -> Scaled) |",
        "|---|---:|---|---|---|---|---|---|",
    ])
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        vr, vs = val_res[mk]["raw"], val_res[mk]["scaled"]
        lines.append(
            f"| {lbl} | `{fits[mk]['temperature']:.4f}` | {vr['accuracy']*100:.2f}% / {vs['accuracy']*100:.2f}% | {vr['nll']:.4f} -> {vs['nll']:.4f} | {vr['ece']:.4f} -> {vs['ece']:.4f} | {vr['mce']:.4f} -> {vs['mce']:.4f} | {vr['brier_score']:.4f} -> {vs['brier_score']:.4f} | {vr['mean_confidence']*100:.2f}% -> {vs['mean_confidence']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 7. Official Test Exploratory Comparison (Clean, N = 12,630)",
        "",
        "| Variant | `T` | Test Acc | NLL (Raw -> Scaled) | ECE (Raw -> Scaled) | MCE (Raw -> Scaled) | Brier (Raw -> Scaled) | AURC (Raw -> Scaled) | Mean Conf (Raw -> Scaled) |",
        "|---|---:|---:|---|---|---|---|---|---|",
    ])
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        tr, ts = cond_res["clean"][mk]["raw"], cond_res["clean"][mk]["scaled"]
        lines.append(
            f"| {lbl} | `{fits[mk]['temperature']:.4f}` | {tr['accuracy']*100:.2f}% | {tr['nll']:.4f} -> {ts['nll']:.4f} | {tr['ece']:.4f} -> {ts['ece']:.4f} | {tr['mce']:.4f} -> {ts['mce']:.4f} | {tr['brier_score']:.4f} -> {ts['brier_score']:.4f} | {tr['aurc']:.4f} -> {ts['aurc']:.4f} | {tr['mean_confidence']*100:.2f}% -> {ts['mean_confidence']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 8. Corruption Transfer Analysis",
        "",
        "Mean metrics across all 5 severe synthetic corruptions (`low_light_s3`, `gaussian_blur_s3`, `gaussian_noise_s3`, `occlusion_s3`, `rotation_s3`):",
        "",
        "| Variant | Severe Mean Acc | Mean NLL (Raw -> Scaled) | Mean ECE (Raw -> Scaled) | Mean Brier (Raw -> Scaled) | Mean Overconf Gap (Raw -> Scaled) |",
        "|---|---:|---|---|---|---|",
    ])
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        acc = _sev_mean(mk, "raw", "accuracy") * 100.0
        lines.append(
            f"| {lbl} | {acc:.2f}% | {_sev_mean(mk, 'raw', 'nll'):.4f} -> {_sev_mean(mk, 'scaled', 'nll'):.4f} | {_sev_mean(mk, 'raw', 'ece'):.4f} -> {_sev_mean(mk, 'scaled', 'ece'):.4f} | {_sev_mean(mk, 'raw', 'brier_score'):.4f} -> {_sev_mean(mk, 'scaled', 'brier_score'):.4f} | {_sev_mean(mk, 'raw', 'overconfidence_gap')*100:+.2f}pp -> {_sev_mean(mk, 'scaled', 'overconfidence_gap')*100:+.2f}pp |"
        )

    lines.extend([
        "",
        "| Condition | V1 ECE (Raw -> Scaled) | V2 ECE (Raw -> Scaled) | V3 ECE (Raw -> Scaled) | V1 NLL (Raw -> Scaled) | V2 NLL (Raw -> Scaled) | V3 NLL (Raw -> Scaled) |",
        "|---|---|---|---|---|---|---|",
    ])
    for cond in meta["conditions"]:
        c1r, c1s = cond_res[cond]["v1_baseline"]["raw"], cond_res[cond]["v1_baseline"]["scaled"]
        c2r, c2s = cond_res[cond]["v2_augmented"]["raw"], cond_res[cond]["v2_augmented"]["scaled"]
        c3r, c3s = cond_res[cond]["v3_illumination"]["raw"], cond_res[cond]["v3_illumination"]["scaled"]
        lines.append(
            f"| `{cond}` | {c1r['ece']:.4f} -> {c1s['ece']:.4f} | {c2r['ece']:.4f} -> {c2s['ece']:.4f} | {c3r['ece']:.4f} -> {c3s['ece']:.4f} | {c1r['nll']:.4f} -> {c1s['nll']:.4f} | {c2r['nll']:.4f} -> {c2s['nll']:.4f} | {c3r['nll']:.4f} -> {c3s['nll']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 9. Selective Prediction Analysis",
        "",
        "Clean Test Threshold `@0.90` (Raw -> Temp-Scaled):",
        "",
        "| Variant | Coverage @0.90 (Raw -> Scaled) | Selective Acc @0.90 (Raw -> Scaled) | AURC (Raw -> Scaled) |",
        "|---|---|---|---|",
    ])
    for mk, lbl in [("v1_baseline", "Baseline (V1)"), ("v2_augmented", "Standard Aug (V2)"), ("v3_illumination", "Illum-Aware Aug (V3)")]:
        tr = next(x for x in cond_res["clean"][mk]["raw"]["threshold_metrics"] if abs(x["threshold"] - 0.90) < 1e-6)
        ts = next(x for x in cond_res["clean"][mk]["scaled"]["threshold_metrics"] if abs(x["threshold"] - 0.90) < 1e-6)
        acc_r = f"{tr['selective_accuracy']*100:.2f}%" if tr["selective_accuracy"] is not None else "N/A"
        acc_s = f"{ts['selective_accuracy']*100:.2f}%" if ts["selective_accuracy"] is not None else "N/A"
        lines.append(
            f"| {lbl} | {tr['coverage']*100:.2f}% -> {ts['coverage']*100:.2f}% | {acc_r} -> {acc_s} | {cond_res['clean'][mk]['raw']['aurc']:.4f} -> {cond_res['clean'][mk]['scaled']['aurc']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 10. High-Confidence Incorrect Prediction Analysis",
        "",
        "| Condition | V1 Err >=0.90 (Raw -> Scaled) | V2 Err >=0.90 (Raw -> Scaled) | V3 Err >=0.90 (Raw -> Scaled) |",
        "|---|---|---|---|",
    ])
    for cond in meta["conditions"]:
        vals = []
        for mk in ("v1_baseline", "v2_augmented", "v3_illumination"):
            er = cond_res[cond][mk]["raw"]["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"]
            es = cond_res[cond][mk]["scaled"]["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"]
            vals.append(f"{er} -> {es}")
        lines.append(f"| `{cond}` | {vals[0]} | {vals[1]} | {vals[2]} |")

    lines.extend([
        "",
        "---",
        "",
        "## 11. Key Findings",
        "",
        "1. Scalar temperature scaling preserved classification accuracy (`0.00%` change across all variants and conditions) while adjusting logit sharpness cleanly via deterministic validation optimization.",
        "2. Validation NLL and ECE behavior depend on whether the raw checkpoint was originally under-confident (`T < 1`) or over-confident (`T > 1`) on validation data.",
        "3. Across severe domain-shift corruptions, single-scalar validation-fitted temperature scaling yields modest calibration adjustments and does **not** eliminate severe overconfidence under occlusion, blur, or rotation.",
        "",
        "---",
        "",
        "## 12. Limitations",
        "",
        "- Validation split reuse: temperatures were fitted on the same validation subset used earlier to select the best checkpoint epochs.",
        "- Official test split reuse: clean and corrupted test metrics are exploratory post-hoc measurements.",
        "- Single scalar capacity: a single global scalar `T` cannot correct class-specific or corruption-dependent logit distortion.",
        "",
        "---",
        "",
        "## 13. Threats to Validity",
        "",
        "- Calibration fit on clean validation images systematically mismatches corrupted image statistics when severe blur, occlusion, or rotation shifts logit margins.",
        "- Threshold coverage shifts when $T \\neq 1$ re-scale probabilities relative to fixed cutoffs (`0.90`, `0.95`), whereas ranking-only AURC stays largely unchanged except for subtle softmax tail ordering.",
        "",
        "---",
        "",
        "## 14. Future Work",
        "",
        "- Allocate a dedicated disjoint calibration holdout fold separate from checkpoint selection.",
        "- Investigate vector/class-wise temperature scaling, input-adaptive calibration networks, and ensemble uncertainty estimation under distribution shifts.",
        "",
    ])
    return "\n".join(lines)


def run_temperature_scaling_study(
    output_dir: Union[str, Path] = DEFAULT_TS_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    conditions: Sequence[str] = SELECTED_CONDITIONS,
    dataset_root: Optional[Union[str, Path]] = None,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    num_bins: int = DEFAULT_NUM_BINS,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    batch_size: int = 64,
    device: Optional[Union[str, torch.device]] = "cpu",
    seed: int = DEFAULT_SEED,
    opt_config: Optional[TemperatureOptimizerConfig] = None,
) -> dict[str, Any]:
    """Run validation-fitted temperature scaling and evaluate exploratory test/corruption transfer."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TemperatureOptimizerConfig() if opt_config is None else opt_config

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

    # 1. Reconstruct stratified validation split and collect validation logits
    _, val_loader = create_train_val_loaders(
        root=dataset_root,
        validation_size=validation_size,
        random_state=split_seed,
        batch_size=batch_size,
        num_workers=0,
    )
    val_targets_np, val_logits_by_model = _collect_logits_shared_dataloader(
        loaded_models, val_loader, device=resolved_device
    )

    fitted_summaries: dict[str, dict[str, Any]] = {}
    fitted_temps: dict[str, float] = {}
    validation_results: dict[str, dict[str, dict[str, Any]]] = {}

    for v in variants:
        fit_res = fit_temperature(
            val_logits_by_model[v.key],
            val_targets_np,
            config=cfg,
            device=resolved_device,
        )
        fitted_temps[v.key] = fit_res.temperature
        fitted_summaries[v.key] = asdict(fit_res)

        raw_val = _strip_raw_confs(
            evaluate_calibration_from_logits(
                val_logits_by_model[v.key], val_targets_np, num_bins=num_bins, thresholds=thresholds
            )
        )
        scaled_val_logits = scale_logits(val_logits_by_model[v.key], fit_res.temperature).cpu().numpy()
        scaled_val = _strip_raw_confs(
            evaluate_calibration_from_logits(
                scaled_val_logits, val_targets_np, num_bins=num_bins, thresholds=thresholds
            )
        )
        if abs(raw_val["accuracy"] - scaled_val["accuracy"]) > 1e-12:
            raise RuntimeError(f"Argmax invariance violated on validation for {v.key}.")
        validation_results[v.key] = {"raw": raw_val, "scaled": scaled_val}

    # 2. Evaluate on official test split (clean + severe corruptions) without re-fitting T
    base_test = get_test_dataset(root=dataset_root, transform=None)
    test_validation = validate_dataset(base_test, expected_num_classes=NUM_CLASSES)
    if not test_validation["is_valid"] or test_validation["total_samples"] != 12630:
        raise RuntimeError(f"Official test dataset validation failed: {test_validation}")

    eval_tf = get_eval_transforms()
    cond_results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    clean_raw_confs: dict[str, dict[str, np.ndarray]] = {}
    clean_scaled_confs: dict[str, dict[str, np.ndarray]] = {}

    for cond_name in conditions:
        ds = CorruptedEvalDataset(
            base_dataset=base_test,
            spec=SPEC_BY_NAME[cond_name],
            eval_transform=eval_tf,
            seed=seed,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        t_np, logits_by_model = _collect_logits_shared_dataloader(
            loaded_models, loader, device=resolved_device
        )
        cond_results[cond_name] = {}
        for v in variants:
            raw_eval = evaluate_calibration_from_logits(
                logits_by_model[v.key], t_np, num_bins=num_bins, thresholds=thresholds
            )
            sc_logits = scale_logits(logits_by_model[v.key], fitted_temps[v.key]).cpu().numpy()
            sc_eval = evaluate_calibration_from_logits(
                sc_logits, t_np, num_bins=num_bins, thresholds=thresholds
            )
            if abs(raw_eval["accuracy"] - sc_eval["accuracy"]) > 1e-12:
                raise RuntimeError(
                    f"Argmax invariance violated on {cond_name} for {v.key}: "
                    f"{raw_eval['accuracy']} vs {sc_eval['accuracy']}"
                )
            if cond_name == "clean":
                clean_raw_confs[v.key] = {
                    "correct": raw_eval["_raw_correct_confs"].copy(),
                    "incorrect": raw_eval["_raw_incorrect_confs"].copy(),
                }
                clean_scaled_confs[v.key] = {
                    "correct": sc_eval["_raw_correct_confs"].copy(),
                    "incorrect": sc_eval["_raw_incorrect_confs"].copy(),
                }
            cond_results[cond_name][v.key] = {
                "raw": _strip_raw_confs(raw_eval),
                "scaled": _strip_raw_confs(sc_eval),
            }

    # 3. Generate all 6 visualizations
    plots = {
        "reliability_raw_vs_scaled": str(_plot_raw_vs_scaled_reliability(cond_results["clean"], fitted_temps, variants, out_dir / "ts_reliability_diagrams_raw_vs_scaled.png")),
        "nll_ece_brier": str(_plot_nll_ece_brier_comparison(validation_results, cond_results["clean"], fitted_temps, variants, out_dir / "ts_nll_ece_brier_before_after.png")),
        "confidence_distributions": str(_plot_confidence_dist_comparison(clean_raw_confs, clean_scaled_confs, fitted_temps, variants, out_dir / "ts_confidence_distributions_before_after.png")),
        "corruption_calibration": str(_plot_corruption_transfer(cond_results, variants, out_dir / "ts_corruption_calibration_comparison.png")),
        "risk_coverage": str(_plot_risk_coverage_comparison(cond_results, variants, out_dir / "ts_risk_coverage_comparison.png")),
        "threshold_selective": str(_plot_threshold_selective_comparison(cond_results, variants, out_dir / "ts_threshold_selective_prediction.png")),
    }

    # 4. Build CSV tables
    def _pair_row(split_lbl: str, cond_lbl: str, v: ModelVariantSpec, raw_r: Mapping[str, Any], sc_r: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "split": split_lbl,
            "condition_name": cond_lbl,
            "model_key": v.key,
            "model_label": v.label,
            "temperature": fitted_temps[v.key],
            "num_samples": raw_r["num_samples"],
            "accuracy": raw_r["accuracy"],
            "nll_raw": raw_r["nll"],
            "nll_scaled": sc_r["nll"],
            "nll_delta": sc_r["nll"] - raw_r["nll"],
            "ece_raw": raw_r["ece"],
            "ece_scaled": sc_r["ece"],
            "ece_delta": sc_r["ece"] - raw_r["ece"],
            "mce_raw": raw_r["mce"],
            "mce_scaled": sc_r["mce"],
            "brier_raw": raw_r["brier_score"],
            "brier_scaled": sc_r["brier_score"],
            "brier_delta": sc_r["brier_score"] - raw_r["brier_score"],
            "mean_conf_raw": raw_r["mean_confidence"],
            "mean_conf_scaled": sc_r["mean_confidence"],
            "overconf_gap_raw": raw_r["overconfidence_gap"],
            "overconf_gap_scaled": sc_r["overconfidence_gap"],
            "aurc_raw": raw_r["aurc"],
            "aurc_scaled": sc_r["aurc"],
            "err_ge_0_90_raw": raw_r["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"],
            "err_ge_0_90_scaled": sc_r["confident_incorrect"]["high_confidence_errors"]["ge_0.90"]["count"],
            "err_ge_0_95_raw": raw_r["confident_incorrect"]["high_confidence_errors"]["ge_0.95"]["count"],
            "err_ge_0_95_scaled": sc_r["confident_incorrect"]["high_confidence_errors"]["ge_0.95"]["count"],
        }

    val_rows = [_pair_row("validation", "clean_val", v, validation_results[v.key]["raw"], validation_results[v.key]["scaled"]) for v in variants]
    test_clean_rows = [_pair_row("test_exploratory", "clean", v, cond_results["clean"][v.key]["raw"], cond_results["clean"][v.key]["scaled"]) for v in variants]
    summary_rows = val_rows + test_clean_rows
    corr_rows = [_pair_row("test_exploratory", cond, v, cond_results[cond][v.key]["raw"], cond_results[cond][v.key]["scaled"]) for cond in conditions for v in variants]

    sel_rows: list[dict[str, Any]] = []
    rc_rows: list[dict[str, Any]] = []
    for cond in conditions:
        for v in variants:
            for mode in ("raw", "scaled"):
                res = cond_results[cond][v.key][mode]
                t_val = 1.0 if mode == "raw" else fitted_temps[v.key]
                for tr in res["threshold_metrics"]:
                    sel_rows.append({"condition_name": cond, "model_key": v.key, "mode": mode, "temperature": t_val, **tr})
                for rp in res["risk_coverage_points"]:
                    rc_rows.append({"condition_name": cond, "model_key": v.key, "mode": mode, "temperature": t_val, "aurc": res["aurc"], **rp})

    def _save_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
        with path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return str(path)

    artifacts = {
        "temperature_scaling_summary_csv": _save_csv(out_dir / "temperature_scaling_summary.csv", summary_rows),
        "temperature_validation_metrics_csv": _save_csv(out_dir / "temperature_validation_metrics.csv", val_rows),
        "temperature_test_comparison_csv": _save_csv(out_dir / "temperature_test_comparison.csv", test_clean_rows),
        "temperature_corruption_comparison_csv": _save_csv(out_dir / "temperature_corruption_comparison.csv", corr_rows),
        "temperature_selective_prediction_csv": _save_csv(out_dir / "temperature_selective_prediction.csv", sel_rows),
        "temperature_risk_coverage_csv": _save_csv(out_dir / "temperature_risk_coverage.csv", rc_rows),
        "plots": plots,
    }

    payload = {
        "metadata": {
            "exploratory_notice": (
                "Temperatures were fitted on the 20% stratified validation split previously used for "
                "checkpoint selection, and evaluated on the previously used official GTSRB test split. "
                "Results are exploratory post-hoc measurements, not independent calibration validation "
                "or deployment safety evidence."
            ),
            "validation_size": validation_size,
            "split_seed": split_seed,
            "dataset_validation": test_validation,
            "conditions": list(conditions),
            "num_bins": num_bins,
            "thresholds": list(thresholds),
            "batch_size": batch_size,
            "device": str(resolved_device),
            "seed": seed,
            "checkpoint_sha256_pre": pre_hashes,
            "checkpoints": ckpt_meta,
            "limitations": [
                "Validation split previously used for model epoch selection.",
                "Official test split reused across earlier tasks.",
                "Single global scalar temperature cannot fix class- or corruption-dependent distortion.",
            ],
        },
        "fitted_temperatures": fitted_summaries,
        "validation_results": validation_results,
        "condition_results": cond_results,
        "artifacts": artifacts,
    }

    report_md = out_dir / "TEMPERATURE_SCALING_REPORT.md"
    report_md.write_text(_build_temperature_markdown(payload), encoding="utf-8")
    artifacts["report_md"] = str(report_md)

    params_json = out_dir / "temperature_parameters.json"
    params_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    artifacts["temperature_parameters_json"] = str(params_json)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit post-hoc scalar temperature scaling on GTSRB validation split and evaluate test/corruption transfer."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TS_DIR)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--v1-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[0].checkpoint_path)
    parser.add_argument("--v2-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[1].checkpoint_path)
    parser.add_argument("--v3-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[2].checkpoint_path)
    parser.add_argument("--num-bins", type=int, default=DEFAULT_NUM_BINS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    variants = (
        ModelVariantSpec("v1_baseline", "Baseline (V1)", args.v1_checkpoint, DEFAULT_MODEL_VARIANTS[0].reference_robustness_json),
        ModelVariantSpec("v2_augmented", "Standard Aug (V2)", args.v2_checkpoint, DEFAULT_MODEL_VARIANTS[1].reference_robustness_json),
        ModelVariantSpec("v3_illumination", "Illum-Aware Aug (V3)", args.v3_checkpoint, DEFAULT_MODEL_VARIANTS[2].reference_robustness_json),
    )
    opt_cfg = TemperatureOptimizerConfig(lr=args.lr, max_iter=args.max_iter)
    try:
        payload = run_temperature_scaling_study(
            output_dir=args.output_dir,
            variants=variants,
            dataset_root=args.dataset_root,
            num_bins=args.num_bins,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            opt_config=opt_cfg,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Temperature scaling evaluation failed: {exc}", file=sys.stderr)
        return 1

    fits = payload["fitted_temperatures"]
    clean = payload["condition_results"]["clean"]
    print(f"Completed Task 29 temperature scaling across {len(variants)} variants and {len(payload['metadata']['conditions'])} conditions.")
    for v in variants:
        f = fits[v.key]
        cr, cs = clean[v.key]["raw"], clean[v.key]["scaled"]
        print(
            f"  {v.label:<22} T={f['temperature']:.4f} | Val NLL: {f['nll_before']:.4f}->{f['nll_after']:.4f} | "
            f"Clean ECE: {cr['ece']:.4f}->{cs['ece']:.4f} | Clean NLL: {cr['nll']:.4f}->{cs['nll']:.4f}"
        )
    print(f"Saved parameters JSON: {payload['artifacts']['temperature_parameters_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
