"""Controlled image-corruption robustness evaluation on the official GTSRB test split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

from ml.data.class_mapping import NUM_CLASSES
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.evaluation.evaluate import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_REPORTS_DIR,
    evaluate_on_dataloader,
    load_checkpoint_model,
)
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class CorruptionSpec:
    """Definition of a single evaluation condition (clean or corrupted)."""

    condition_name: str
    corruption_type: str
    severity: int
    parameter_label: str
    parameter_value: Union[float, int, str]
    description: str


def apply_low_light(image: Image.Image, factor: float) -> Image.Image:
    """Adjust RGB image brightness by ``factor`` (< 1.0 darkens the image)."""
    rgb = image.convert("RGB")
    return ImageEnhance.Brightness(rgb).enhance(float(factor))


def apply_gaussian_blur(image: Image.Image, radius: float) -> Image.Image:
    """Apply PIL Gaussian blur with the specified ``radius``."""
    rgb = image.convert("RGB")
    return rgb.filter(ImageFilter.GaussianBlur(radius=float(radius)))


def apply_gaussian_noise(
    image: Image.Image,
    std: float,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Add deterministic zero-mean Gaussian pixel noise on the 0-255 RGB scale."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    rng = np.random.default_rng(int(seed) + int(sample_index))
    noise = rng.normal(loc=0.0, scale=float(std), size=arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(noisy, mode="RGB")


def apply_occlusion(image: Image.Image, patch_size: int) -> Image.Image:
    """Apply a deterministic center-aligned square black occlusion patch inside the image."""
    rgb = image.convert("RGB").copy()
    width, height = rgb.size
    eff_w = min(int(patch_size), width)
    eff_h = min(int(patch_size), height)
    x0 = max(0, (width - eff_w) // 2)
    y0 = max(0, (height - eff_h) // 2)
    x1 = x0 + eff_w - 1
    y1 = y0 + eff_h - 1

    draw = ImageDraw.Draw(rgb)
    draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    return rgb


def apply_rotation(image: Image.Image, angle: float) -> Image.Image:
    """Rotate image counter-clockwise without canvas expansion using black border fill."""
    rgb = image.convert("RGB")
    return rgb.rotate(
        float(angle),
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=(0, 0, 0),
    )


CORRUPTION_SPECS: tuple[CorruptionSpec, ...] = (
    CorruptionSpec(
        condition_name="clean",
        corruption_type="clean",
        severity=0,
        parameter_label="none",
        parameter_value="none",
        description="Unperturbed official GTSRB test images.",
    ),
    CorruptionSpec(
        condition_name="low_light_s1",
        corruption_type="low_light",
        severity=1,
        parameter_label="brightness_factor=0.75",
        parameter_value=0.75,
        description="PIL Brightness enhancement with factor 0.75.",
    ),
    CorruptionSpec(
        condition_name="low_light_s2",
        corruption_type="low_light",
        severity=2,
        parameter_label="brightness_factor=0.50",
        parameter_value=0.50,
        description="PIL Brightness enhancement with factor 0.50.",
    ),
    CorruptionSpec(
        condition_name="low_light_s3",
        corruption_type="low_light",
        severity=3,
        parameter_label="brightness_factor=0.25",
        parameter_value=0.25,
        description="PIL Brightness enhancement with factor 0.25.",
    ),
    CorruptionSpec(
        condition_name="gaussian_blur_s1",
        corruption_type="gaussian_blur",
        severity=1,
        parameter_label="radius=1.0",
        parameter_value=1.0,
        description="PIL GaussianBlur with radius 1.0.",
    ),
    CorruptionSpec(
        condition_name="gaussian_blur_s2",
        corruption_type="gaussian_blur",
        severity=2,
        parameter_label="radius=2.0",
        parameter_value=2.0,
        description="PIL GaussianBlur with radius 2.0.",
    ),
    CorruptionSpec(
        condition_name="gaussian_blur_s3",
        corruption_type="gaussian_blur",
        severity=3,
        parameter_label="radius=3.0",
        parameter_value=3.0,
        description="PIL GaussianBlur with radius 3.0.",
    ),
    CorruptionSpec(
        condition_name="gaussian_noise_s1",
        corruption_type="gaussian_noise",
        severity=1,
        parameter_label="std=10",
        parameter_value=10,
        description="Deterministic per-sample RGB Gaussian noise (std=10 on 0-255 scale, clipped [0, 255]).",
    ),
    CorruptionSpec(
        condition_name="gaussian_noise_s2",
        corruption_type="gaussian_noise",
        severity=2,
        parameter_label="std=25",
        parameter_value=25,
        description="Deterministic per-sample RGB Gaussian noise (std=25 on 0-255 scale, clipped [0, 255]).",
    ),
    CorruptionSpec(
        condition_name="gaussian_noise_s3",
        corruption_type="gaussian_noise",
        severity=3,
        parameter_label="std=40",
        parameter_value=40,
        description="Deterministic per-sample RGB Gaussian noise (std=40 on 0-255 scale, clipped [0, 255]).",
    ),
    CorruptionSpec(
        condition_name="occlusion_s1",
        corruption_type="occlusion",
        severity=1,
        parameter_label="patch=8x8",
        parameter_value=8,
        description="Center-aligned 8x8 black square occlusion patch clamped inside image bounds.",
    ),
    CorruptionSpec(
        condition_name="occlusion_s2",
        corruption_type="occlusion",
        severity=2,
        parameter_label="patch=12x12",
        parameter_value=12,
        description="Center-aligned 12x12 black square occlusion patch clamped inside image bounds.",
    ),
    CorruptionSpec(
        condition_name="occlusion_s3",
        corruption_type="occlusion",
        severity=3,
        parameter_label="patch=16x16",
        parameter_value=16,
        description="Center-aligned 16x16 black square occlusion patch clamped inside image bounds.",
    ),
    CorruptionSpec(
        condition_name="rotation_s1",
        corruption_type="rotation",
        severity=1,
        parameter_label="angle=10deg",
        parameter_value=10.0,
        description="Bilinear rotation by 10 degrees with expand=False and black (0, 0, 0) fill.",
    ),
    CorruptionSpec(
        condition_name="rotation_s2",
        corruption_type="rotation",
        severity=2,
        parameter_label="angle=20deg",
        parameter_value=20.0,
        description="Bilinear rotation by 20 degrees with expand=False and black (0, 0, 0) fill.",
    ),
    CorruptionSpec(
        condition_name="rotation_s3",
        corruption_type="rotation",
        severity=3,
        parameter_label="angle=30deg",
        parameter_value=30.0,
        description="Bilinear rotation by 30 degrees with expand=False and black (0, 0, 0) fill.",
    ),
)

CORRUPTION_DISPLAY_NAMES: dict[str, str] = {
    "low_light": "Low Light (Brightness)",
    "gaussian_blur": "Gaussian Blur",
    "gaussian_noise": "Gaussian Noise",
    "occlusion": "Center Occlusion",
    "rotation": "Rotation",
}


def apply_corruption(
    image: Image.Image,
    spec: CorruptionSpec,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Apply the configured PIL corruption for ``spec`` to a single image."""
    ctype = spec.corruption_type
    if ctype == "clean":
        return image.convert("RGB")
    if ctype == "low_light":
        return apply_low_light(image, factor=float(spec.parameter_value))
    if ctype == "gaussian_blur":
        return apply_gaussian_blur(image, radius=float(spec.parameter_value))
    if ctype == "gaussian_noise":
        return apply_gaussian_noise(
            image,
            std=float(spec.parameter_value),
            sample_index=sample_index,
            seed=seed,
        )
    if ctype == "occlusion":
        return apply_occlusion(image, patch_size=int(spec.parameter_value))
    if ctype == "rotation":
        return apply_rotation(image, angle=float(spec.parameter_value))
    raise ValueError(f"Unsupported corruption_type: {ctype!r}.")


class CorruptedEvalDataset(Dataset):
    """Dataset wrapper applying a deterministic PIL corruption before eval transforms."""

    def __init__(
        self,
        base_dataset: Dataset,
        spec: CorruptionSpec,
        eval_transform: Optional[Callable[[Any], Any]] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.base_dataset = base_dataset
        self.spec = spec
        self.eval_transform = (
            get_eval_transforms() if eval_transform is None else eval_transform
        )
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image, target = self.base_dataset[index]
        corrupted: Optional[Image.Image] = None
        try:
            corrupted = apply_corruption(
                image=image,
                spec=self.spec,
                sample_index=index,
                seed=self.seed,
            )
            tensor = self.eval_transform(corrupted)
        finally:
            if corrupted is not None and corrupted is not image and hasattr(corrupted, "close"):
                corrupted.close()
            if hasattr(image, "close") and callable(image.close):
                image.close()

        return tensor, int(target)


def _validate_output_prefix(output_prefix: str) -> str:
    """Validate that ``output_prefix`` is a safe filename prefix."""
    if not isinstance(output_prefix, str) or any(sep in output_prefix for sep in ("/", "\\")):
        raise ValueError(
            f"output_prefix must be a filename prefix without path separators, got {output_prefix!r}."
        )
    return output_prefix


def _cross_check_clean_accuracy(
    clean_accuracy: float,
    reports_dir: Path,
    output_prefix: str = "",
) -> dict[str, Any]:
    """Compare measured clean accuracy against existing ``{prefix}test_metrics.json`` when present."""
    test_metrics_path = reports_dir / f"{output_prefix}test_metrics.json"
    if not test_metrics_path.is_file():
        return {"reference_found": False}

    ref = json.loads(test_metrics_path.read_text(encoding="utf-8"))
    ref_acc = float(ref["test_accuracy"])
    diff = abs(clean_accuracy - ref_acc)
    if diff > 1e-6:
        raise RuntimeError(
            f"Clean baseline accuracy mismatch: robustness={clean_accuracy:.8f}, "
            f"{test_metrics_path.name}={ref_acc:.8f} (diff={diff:.8e})."
        )
    return {
        "reference_found": True,
        "reference_path": str(test_metrics_path),
        "reference_test_accuracy": ref_acc,
        "robustness_clean_accuracy": clean_accuracy,
        "absolute_difference": diff,
    }


def _summarize_corruption_types(
    records: Sequence[Mapping[str, Any]],
    clean_accuracy: float,
    clean_macro_f1: float,
) -> list[dict[str, Any]]:
    """Aggregate per-corruption-type degradation metrics across severity levels 1-3."""
    summaries: list[dict[str, Any]] = []
    for ctype, display_name in CORRUPTION_DISPLAY_NAMES.items():
        rows = sorted(
            (r for r in records if r["corruption_type"] == ctype),
            key=lambda r: r["severity"],
        )
        accs = [r["accuracy"] for r in rows]
        f1s = [r["macro_f1"] for r in rows]
        step_drops = [
            clean_accuracy - accs[0],
            accs[0] - accs[1],
            accs[1] - accs[2],
        ]
        summaries.append(
            {
                "corruption_type": ctype,
                "display_name": display_name,
                "severity_accuracies": {f"s{r['severity']}": r["accuracy"] for r in rows},
                "severity_macro_f1": {f"s{r['severity']}": r["macro_f1"] for r in rows},
                "mean_corrupted_accuracy": float(np.mean(accs)),
                "worst_severity_accuracy": float(min(accs)),
                "max_accuracy_drop_vs_clean": float(clean_accuracy - min(accs)),
                "mean_accuracy_drop_vs_clean": float(clean_accuracy - np.mean(accs)),
                "max_macro_f1_drop_vs_clean": float(clean_macro_f1 - min(f1s)),
                "stepwise_accuracy_drops": step_drops,
            }
        )

    summaries.sort(key=lambda item: item["mean_corrupted_accuracy"])
    return summaries


def _plot_accuracy_comparison(
    records: Sequence[Mapping[str, Any]],
    clean_accuracy: float,
    output_path: Path,
    model_label: str = "Baseline CNN",
) -> Path:
    """Plot grouped bar chart of accuracy across corruption types and severity levels."""
    ctypes = list(CORRUPTION_DISPLAY_NAMES.keys())
    display_labels = [CORRUPTION_DISPLAY_NAMES[c] for c in ctypes]
    severities = [1, 2, 3]
    colors = {1: "#3b82f6", 2: "#f59e0b", 3: "#dc2626"}

    x = np.arange(len(ctypes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    try:
        for idx, sev in enumerate(severities):
            vals = []
            for ctype in ctypes:
                match = next(
                    r for r in records
                    if r["corruption_type"] == ctype and r["severity"] == sev
                )
                vals.append(match["accuracy"] * 100.0)
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=colors[sev],
                edgecolor="#1e293b",
                linewidth=0.5,
                label=f"Severity {sev}",
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )

        ax.axhline(
            clean_accuracy * 100.0,
            color="#16a34a",
            linestyle="--",
            linewidth=1.8,
            label=f"Clean Baseline ({clean_accuracy * 100:.2f}%)",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(display_labels, fontsize=10)
        ax.set_ylim(0.0, 108.0)
        ax.set_ylabel("Official Test Accuracy (%)", fontsize=11)
        ax.set_title(
            f"{model_label} Accuracy Under Controlled Corruptions (GTSRB Test, N=12,630)",
            fontsize=13,
            fontweight="bold",
            pad=34,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=4,
            frameon=True,
        )

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _plot_severity_comparison(
    records: Sequence[Mapping[str, Any]],
    clean_accuracy: float,
    output_path: Path,
    model_label: str = "Baseline CNN",
) -> Path:
    """Plot accuracy degradation curves from clean baseline across severities 1-3."""
    line_styles = {
        "low_light": ("#f59e0b", "o"),
        "gaussian_blur": ("#8b5cf6", "s"),
        "gaussian_noise": ("#dc2626", "^"),
        "occlusion": ("#0ea5e9", "D"),
        "rotation": ("#10b981", "v"),
    }

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    try:
        x_vals = [0, 1, 2, 3]
        for ctype, display_name in CORRUPTION_DISPLAY_NAMES.items():
            color, marker = line_styles[ctype]
            sev_rows = sorted(
                (r for r in records if r["corruption_type"] == ctype),
                key=lambda r: r["severity"],
            )
            y_vals = [clean_accuracy * 100.0] + [r["accuracy"] * 100.0 for r in sev_rows]
            ax.plot(
                x_vals,
                y_vals,
                marker=marker,
                linewidth=2.2,
                markersize=7,
                color=color,
                label=display_name,
            )
            ax.text(
                3.06,
                y_vals[-1],
                f"{y_vals[-1]:.1f}%",
                va="center",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

        ax.set_xticks(x_vals)
        ax.set_xticklabels(["Clean (0)", "Severity 1", "Severity 2", "Severity 3"], fontsize=10)
        ax.set_xlim(-0.15, 3.35)
        ax.set_ylim(0.0, 105.0)
        ax.set_xlabel("Corruption Severity Level", fontsize=11)
        ax.set_ylabel("Official Test Accuracy (%)", fontsize=11)
        ax.set_title(
            f"{model_label}: Accuracy Degradation Across Corruption Severity Levels",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower left", frameon=True)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _plot_robustness_summary(
    corruption_summaries: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    clean_accuracy: float,
    clean_macro_f1: float,
    output_path: Path,
    model_label: str = "Baseline TrafficSignCNN",
) -> Path:
    """Plot summary ranking (mean & worst accuracy) and Macro F1 degradation curves."""
    ordered = list(corruption_summaries)  # Already sorted ascending by mean accuracy.
    names = [item["display_name"] for item in ordered]
    mean_accs = [item["mean_corrupted_accuracy"] * 100.0 for item in ordered]
    worst_accs = [item["worst_severity_accuracy"] * 100.0 for item in ordered]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.0, 6.2))
    try:
        y = np.arange(len(names))
        height = 0.35
        bars_mean = ax_left.barh(
            y - height / 2,
            mean_accs,
            height=height,
            color="#2563eb",
            edgecolor="#1e293b",
            linewidth=0.5,
            label="Mean Corrupted (S1-S3)",
        )
        bars_worst = ax_left.barh(
            y + height / 2,
            worst_accs,
            height=height,
            color="#dc2626",
            edgecolor="#1e293b",
            linewidth=0.5,
            label="Worst Severity (S3)",
        )
        ax_left.axvline(
            clean_accuracy * 100.0,
            color="#16a34a",
            linestyle="--",
            linewidth=1.5,
            label=f"Clean ({clean_accuracy * 100:.2f}%)",
        )
        ax_left.set_yticks(y)
        ax_left.set_yticklabels(names, fontsize=9.5)
        ax_left.invert_yaxis()
        ax_left.set_xlim(0.0, 112.0)
        ax_left.set_xlabel("Accuracy (%)", fontsize=10.5)
        ax_left.set_title("Corruption Sensitivity Ranking (Weakest First)", fontsize=11.5, fontweight="bold")
        ax_left.grid(axis="x", linestyle=":", alpha=0.6)
        ax_left.set_axisbelow(True)
        ax_left.legend(loc="upper right", fontsize=8.5, frameon=True)
        for bar, val in zip(bars_mean, mean_accs):
            ax_left.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)
        for bar, val in zip(bars_worst, worst_accs):
            ax_left.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)

        line_styles = {
            "low_light": ("#f59e0b", "o"),
            "gaussian_blur": ("#8b5cf6", "s"),
            "gaussian_noise": ("#dc2626", "^"),
            "occlusion": ("#0ea5e9", "D"),
            "rotation": ("#10b981", "v"),
        }
        x_vals = [0, 1, 2, 3]
        for ctype, display_name in CORRUPTION_DISPLAY_NAMES.items():
            color, marker = line_styles[ctype]
            sev_rows = sorted(
                (r for r in records if r["corruption_type"] == ctype),
                key=lambda r: r["severity"],
            )
            f1_vals = [clean_macro_f1 * 100.0] + [r["macro_f1"] * 100.0 for r in sev_rows]
            ax_right.plot(
                x_vals,
                f1_vals,
                marker=marker,
                linewidth=2.0,
                markersize=6.5,
                color=color,
                label=display_name,
            )
        ax_right.set_xticks(x_vals)
        ax_right.set_xticklabels(["Clean (0)", "S1", "S2", "S3"], fontsize=9.5)
        ax_right.set_ylim(0.0, 105.0)
        ax_right.set_xlabel("Severity Level", fontsize=10.5)
        ax_right.set_ylabel("Macro F1-Score (%)", fontsize=10.5)
        ax_right.set_title("Macro F1 Degradation Across Severities", fontsize=11.5, fontweight="bold")
        ax_right.grid(True, linestyle=":", alpha=0.6)
        ax_right.legend(loc="lower left", fontsize=8.5, frameon=True)

        fig.suptitle(
            f"{model_label} Robustness Evaluation Summary (GTSRB Official Test Split)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def save_robustness_artifacts(
    results: Mapping[str, Any],
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    output_prefix: str = "",
) -> dict[str, Path]:
    """Save JSON, CSV, and PNG robustness reports under ``artifacts/reports/``."""
    prefix = _validate_output_prefix(output_prefix)
    target_dir = Path(reports_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{prefix}robustness_results.json"
    csv_path = target_dir / f"{prefix}robustness_results.csv"
    acc_png_path = target_dir / f"{prefix}robustness_accuracy_comparison.png"
    sev_png_path = target_dir / f"{prefix}robustness_severity_comparison.png"
    summary_png_path = target_dir / f"{prefix}robustness_summary.png"

    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(dict(results), fp, indent=2, allow_nan=False)
        fp.write("\n")

    csv_fields = [
        "condition_name",
        "corruption_type",
        "severity",
        "parameter",
        "total_samples",
        "correct_predictions",
        "incorrect_predictions",
        "accuracy",
        "accuracy_drop_vs_clean",
        "relative_accuracy_retained",
        "test_loss",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "macro_f1_drop_vs_clean",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "total_inference_seconds",
        "avg_inference_time_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_fields)
        writer.writeheader()
        for row in results["conditions"]:
            writer.writerow({field: row.get(field) for field in csv_fields})

    clean_acc = float(results["clean_baseline"]["accuracy"])
    clean_f1 = float(results["clean_baseline"]["macro_f1"])
    model_label = (
        f"{prefix.rstrip('_').replace('_', ' ').title()} CNN"
        if prefix
        else "Baseline CNN"
    )

    _plot_accuracy_comparison(
        results["conditions"],
        clean_acc,
        acc_png_path,
        model_label=model_label,
    )
    _plot_severity_comparison(
        results["conditions"],
        clean_acc,
        sev_png_path,
        model_label=model_label,
    )
    _plot_robustness_summary(
        results["corruption_summary"],
        results["conditions"],
        clean_acc,
        clean_f1,
        summary_png_path,
        model_label=model_label,
    )

    return {
        "robustness_results_json": json_path,
        "robustness_results_csv": csv_path,
        "robustness_accuracy_comparison_png": acc_png_path,
        "robustness_severity_comparison_png": sev_png_path,
        "robustness_summary_png": summary_png_path,
    }


def _plot_baseline_vs_augmented_16(
    comparison_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot baseline vs. augmented accuracy across all 16 evaluation conditions."""
    labels = [row["condition_name"] for row in comparison_rows]
    base_vals = [row["baseline_accuracy"] * 100.0 for row in comparison_rows]
    aug_vals = [row["augmented_accuracy"] * 100.0 for row in comparison_rows]

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(16.5, 6.8))
    try:
        ax.bar(x - width / 2, base_vals, width=width, color="#64748b", edgecolor="#1e293b", linewidth=0.4, label="Baseline CNN")
        ax.bar(x + width / 2, aug_vals, width=width, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.4, label="Augmented CNN")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 108.0)
        ax.set_ylabel("Official Test Accuracy (%)", fontsize=11)
        ax.set_title(
            "Baseline vs. Augmented TrafficSignCNN Across All 16 Conditions (GTSRB Test, N=12,630)",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_baseline_vs_augmented_severity(
    baseline_conditions: Sequence[Mapping[str, Any]],
    augmented_conditions: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot clean-to-S3 severity curves comparing baseline vs. augmented per corruption."""
    base_clean = next(r["accuracy"] for r in baseline_conditions if r["condition_name"] == "clean")
    aug_clean = next(r["accuracy"] for r in augmented_conditions if r["condition_name"] == "clean")

    ctypes = list(CORRUPTION_DISPLAY_NAMES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
    try:
        flat_axes = axes.ravel()
        x_vals = [0, 1, 2, 3]
        for idx, ctype in enumerate(ctypes):
            ax = flat_axes[idx]
            b_rows = sorted(
                (r for r in baseline_conditions if r["corruption_type"] == ctype),
                key=lambda r: r["severity"],
            )
            a_rows = sorted(
                (r for r in augmented_conditions if r["corruption_type"] == ctype),
                key=lambda r: r["severity"],
            )
            b_y = [base_clean * 100.0] + [r["accuracy"] * 100.0 for r in b_rows]
            a_y = [aug_clean * 100.0] + [r["accuracy"] * 100.0 for r in a_rows]

            ax.plot(x_vals, b_y, marker="o", linewidth=2.0, color="#64748b", linestyle="--", label="Baseline")
            ax.plot(x_vals, a_y, marker="s", linewidth=2.2, color="#2563eb", label="Augmented")
            ax.set_title(CORRUPTION_DISPLAY_NAMES[ctype], fontsize=11, fontweight="bold")
            ax.set_xticks(x_vals)
            ax.set_xticklabels(["Clean", "S1", "S2", "S3"], fontsize=9)
            ax.set_ylim(0.0, 105.0)
            ax.set_ylabel("Accuracy (%)", fontsize=9.5)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="lower left", fontsize=8.5, frameon=True)

        flat_axes[-1].axis("off")
        fig.suptitle(
            "Baseline vs. Augmented Accuracy Across Corruption Severities",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_robustness_improvement_delta(
    comparison_rows: Sequence[Mapping[str, Any]],
    corruption_comparisons: Sequence[Mapping[str, Any]],
    clean_vs_corrupted: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Plot accuracy delta (pp) per condition and clean vs. corrupted summary."""
    labels = [row["condition_name"] for row in comparison_rows]
    deltas = [row["accuracy_diff_pp"] for row in comparison_rows]
    bar_colors = ["#16a34a" if d >= 0.0 else "#dc2626" for d in deltas]

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(16.0, 7.0), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    try:
        y = np.arange(len(labels))
        bars = ax_left.barh(y, deltas, color=bar_colors, edgecolor="#1e293b", linewidth=0.4)
        ax_left.axvline(0.0, color="#0f172a", linewidth=1.1)
        ax_left.set_yticks(y)
        ax_left.set_yticklabels(labels, fontsize=8.5)
        ax_left.invert_yaxis()
        min_d, max_d = min(deltas, default=-1.0), max(deltas, default=1.0)
        pad = max(abs(min_d), abs(max_d), 5.0) * 0.18
        ax_left.set_xlim(min(min_d - pad, -5.0), max(max_d + pad, 5.0))
        ax_left.set_xlabel("Accuracy Difference: Augmented − Baseline (pp)", fontsize=10)
        ax_left.set_title("Per-Condition Robustness Change (Percentage Points)", fontsize=11.5, fontweight="bold")
        ax_left.grid(axis="x", linestyle=":", alpha=0.6)
        ax_left.set_axisbelow(True)
        for bar, d in zip(bars, deltas):
            ha = "left" if d >= 0 else "right"
            offset = 0.6 if d >= 0 else -0.6
            ax_left.text(
                d + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{d:+.2f}",
                va="center",
                ha=ha,
                fontsize=7.5,
                fontweight="bold",
            )

        summary_names = ["Clean\nBaseline", "Mean 15\nCorrupted"] + [
            c["display_name"].replace("Light (", "Light\n(").replace(" ", "\n", 1)
            if "(" in c["display_name"]
            else c["display_name"].replace(" ", "\n", 1)
            for c in corruption_comparisons
        ]
        b_means = [
            clean_vs_corrupted["baseline_clean_accuracy"] * 100.0,
            clean_vs_corrupted["baseline_mean_15_corrupted_accuracy"] * 100.0,
        ] + [c["baseline_mean_accuracy"] * 100.0 for c in corruption_comparisons]
        a_means = [
            clean_vs_corrupted["augmented_clean_accuracy"] * 100.0,
            clean_vs_corrupted["augmented_mean_15_corrupted_accuracy"] * 100.0,
        ] + [c["augmented_mean_accuracy"] * 100.0 for c in corruption_comparisons]

        x_r = np.arange(len(summary_names))
        w = 0.36
        ax_right.bar(x_r - w / 2, b_means, width=w, color="#64748b", edgecolor="#1e293b", linewidth=0.4, label="Baseline")
        ax_right.bar(x_r + w / 2, a_means, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.4, label="Augmented")
        ax_right.set_xticks(x_r)
        ax_right.set_xticklabels(summary_names, fontsize=7.5)
        ax_right.set_ylim(0.0, 106.0)
        ax_right.set_ylabel("Accuracy (%)", fontsize=10)
        ax_right.set_title("Clean vs. Corrupted Mean Accuracy Summary", fontsize=11.5, fontweight="bold")
        ax_right.grid(axis="y", linestyle=":", alpha=0.6)
        ax_right.set_axisbelow(True)
        ax_right.legend(loc="upper right", fontsize=8.5, frameon=True)

        fig.suptitle(
            "Robustness Impact of Training Augmentation (Augmented vs. Baseline CNN)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def compare_baseline_vs_augmented(
    baseline_results_path: Union[str, Path],
    augmented_results: Mapping[str, Any],
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Compare baseline and augmented robustness runs across all 16 conditions."""
    base_path = Path(baseline_results_path).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Baseline robustness results not found: '{base_path}'.")

    baseline_data = json.loads(base_path.read_text(encoding="utf-8"))
    base_by_name = {row["condition_name"]: row for row in baseline_data["conditions"]}
    aug_conditions = augmented_results["conditions"]

    comparison_rows: list[dict[str, Any]] = []
    for a_row in aug_conditions:
        cname = a_row["condition_name"]
        if cname not in base_by_name:
            raise ValueError(f"Condition {cname!r} missing from baseline results.")
        b_row = base_by_name[cname]
        if int(b_row["total_samples"]) != int(a_row["total_samples"]):
            raise ValueError(f"Sample count mismatch for condition {cname!r}.")

        acc_diff_pp = (float(a_row["accuracy"]) - float(b_row["accuracy"])) * 100.0
        f1_diff_pp = (float(a_row["macro_f1"]) - float(b_row["macro_f1"])) * 100.0
        loss_diff = float(a_row["test_loss"]) - float(b_row["test_loss"])
        rel_acc_change_pct = (
            ((float(a_row["accuracy"]) - float(b_row["accuracy"])) / float(b_row["accuracy"])) * 100.0
            if float(b_row["accuracy"]) > 0.0
            else 0.0
        )

        comparison_rows.append(
            {
                "condition_name": cname,
                "corruption_type": a_row["corruption_type"],
                "severity": a_row["severity"],
                "parameter": a_row["parameter"],
                "baseline_accuracy": float(b_row["accuracy"]),
                "augmented_accuracy": float(a_row["accuracy"]),
                "accuracy_diff_pp": float(acc_diff_pp),
                "relative_accuracy_change_pct": float(rel_acc_change_pct),
                "baseline_macro_f1": float(b_row["macro_f1"]),
                "augmented_macro_f1": float(a_row["macro_f1"]),
                "macro_f1_diff_pp": float(f1_diff_pp),
                "baseline_test_loss": float(b_row["test_loss"]),
                "augmented_test_loss": float(a_row["test_loss"]),
                "test_loss_diff": float(loss_diff),
            }
        )

    corrupted_rows = [r for r in comparison_rows if r["corruption_type"] != "clean"]
    clean_row = next(r for r in comparison_rows if r["corruption_type"] == "clean")

    corruption_comparisons: list[dict[str, Any]] = []
    for ctype, display_name in CORRUPTION_DISPLAY_NAMES.items():
        rows = [r for r in corrupted_rows if r["corruption_type"] == ctype]
        b_mean = float(np.mean([r["baseline_accuracy"] for r in rows]))
        a_mean = float(np.mean([r["augmented_accuracy"] for r in rows]))
        b_f1 = float(np.mean([r["baseline_macro_f1"] for r in rows]))
        a_f1 = float(np.mean([r["augmented_macro_f1"] for r in rows]))
        corruption_comparisons.append(
            {
                "corruption_type": ctype,
                "display_name": display_name,
                "baseline_mean_accuracy": b_mean,
                "augmented_mean_accuracy": a_mean,
                "mean_accuracy_diff_pp": (a_mean - b_mean) * 100.0,
                "baseline_mean_macro_f1": b_f1,
                "augmented_mean_macro_f1": a_f1,
                "mean_macro_f1_diff_pp": (a_f1 - b_f1) * 100.0,
            }
        )

    b_corr_mean = float(np.mean([r["baseline_accuracy"] for r in corrupted_rows]))
    a_corr_mean = float(np.mean([r["augmented_accuracy"] for r in corrupted_rows]))
    b_corr_f1 = float(np.mean([r["baseline_macro_f1"] for r in corrupted_rows]))
    a_corr_f1 = float(np.mean([r["augmented_macro_f1"] for r in corrupted_rows]))

    clean_vs_corrupted = {
        "averaging_method": "equal-weighted arithmetic mean across all 15 corrupted conditions (5 types x 3 severities)",
        "baseline_clean_accuracy": clean_row["baseline_accuracy"],
        "augmented_clean_accuracy": clean_row["augmented_accuracy"],
        "clean_accuracy_diff_pp": clean_row["accuracy_diff_pp"],
        "baseline_mean_15_corrupted_accuracy": b_corr_mean,
        "augmented_mean_15_corrupted_accuracy": a_corr_mean,
        "mean_15_corrupted_accuracy_diff_pp": (a_corr_mean - b_corr_mean) * 100.0,
        "baseline_mean_15_corrupted_macro_f1": b_corr_f1,
        "augmented_mean_15_corrupted_macro_f1": a_corr_f1,
        "mean_15_corrupted_macro_f1_diff_pp": (a_corr_f1 - b_corr_f1) * 100.0,
    }

    target_dir = Path(reports_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    comp_json_path = target_dir / "robustness_comparison.json"
    comp_csv_path = target_dir / "robustness_comparison.csv"
    comp_16_png_path = target_dir / "robustness_baseline_vs_augmented_16conditions.png"
    comp_sev_png_path = target_dir / "robustness_baseline_vs_augmented_severity.png"
    comp_delta_png_path = target_dir / "robustness_improvement_delta.png"

    payload = {
        "baseline_results_path": str(base_path),
        "clean_vs_corrupted_summary": clean_vs_corrupted,
        "corruption_type_summary": corruption_comparisons,
        "conditions": comparison_rows,
    }
    with comp_json_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    comp_fields = list(comparison_rows[0].keys())
    with comp_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=comp_fields)
        writer.writeheader()
        writer.writerows(comparison_rows)

    _plot_baseline_vs_augmented_16(comparison_rows, comp_16_png_path)
    _plot_baseline_vs_augmented_severity(
        baseline_data["conditions"],
        aug_conditions,
        comp_sev_png_path,
    )
    _plot_robustness_improvement_delta(
        comparison_rows,
        corruption_comparisons,
        clean_vs_corrupted,
        comp_delta_png_path,
    )

    payload["comparison_artifacts"] = {
        "robustness_comparison_json": str(comp_json_path),
        "robustness_comparison_csv": str(comp_csv_path),
        "robustness_baseline_vs_augmented_16conditions_png": str(comp_16_png_path),
        "robustness_baseline_vs_augmented_severity_png": str(comp_sev_png_path),
        "robustness_improvement_delta_png": str(comp_delta_png_path),
    }
    return payload


def run_robustness_evaluation(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    root: Optional[Union[str, Path]] = None,
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    batch_size: int = 64,
    num_workers: int = 0,
    device: Optional[Union[str, torch.device]] = "cpu",
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    seed: int = DEFAULT_SEED,
    output_prefix: str = "",
    compare_baseline_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Evaluate the saved checkpoint across clean and 15 corrupted GTSRB test conditions."""
    prefix = _validate_output_prefix(output_prefix)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError(f"num_workers must be a non-negative integer, got {num_workers!r}.")

    resolved_reports_dir = Path(reports_dir).expanduser().resolve()
    base_test_dataset = get_test_dataset(root=root, transform=None, download=False)
    validation_summary = validate_dataset(base_test_dataset, expected_num_classes=NUM_CLASSES)

    model, ckpt_metadata, resolved_device = load_checkpoint_model(
        checkpoint_path=checkpoint_path,
        device=device,
        num_classes=NUM_CLASSES,
        dropout_rate=dropout_rate,
    )
    eval_transform = get_eval_transforms()

    raw_records: list[dict[str, Any]] = []
    for idx, spec in enumerate(CORRUPTION_SPECS, start=1):
        corrupted_ds = CorruptedEvalDataset(
            base_dataset=base_test_dataset,
            spec=spec,
            eval_transform=eval_transform,
            seed=seed,
        )
        loader = DataLoader(
            corrupted_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(resolved_device.type == "cuda"),
        )
        eval_res = evaluate_on_dataloader(
            model=model,
            dataloader=loader,
            device=resolved_device,
            num_classes=NUM_CLASSES,
        )

        record = {
            "condition_name": spec.condition_name,
            "corruption_type": spec.corruption_type,
            "severity": spec.severity,
            "parameter": spec.parameter_label,
            "description": spec.description,
            "total_samples": int(eval_res["num_samples"]),
            "correct_predictions": int(eval_res["correct_samples"]),
            "incorrect_predictions": int(eval_res["incorrect_samples"]),
            "accuracy": float(eval_res["test_accuracy"]),
            "test_loss": float(eval_res["test_loss"]),
            "macro_precision": float(eval_res["macro_avg"]["precision"]),
            "macro_recall": float(eval_res["macro_avg"]["recall"]),
            "macro_f1": float(eval_res["macro_avg"]["f1_score"]),
            "weighted_precision": float(eval_res["weighted_avg"]["precision"]),
            "weighted_recall": float(eval_res["weighted_avg"]["recall"]),
            "weighted_f1": float(eval_res["weighted_avg"]["f1_score"]),
            "total_inference_seconds": float(eval_res["timing"]["total_inference_seconds"]),
            "avg_inference_time_ms": float(eval_res["timing"]["avg_inference_time_ms"]),
        }
        raw_records.append(record)
        print(
            f"[{idx:02d}/{len(CORRUPTION_SPECS)}] {spec.condition_name:<18} | "
            f"acc={record['accuracy'] * 100:6.2f}% | "
            f"macro_f1={record['macro_f1'] * 100:6.2f}% | "
            f"loss={record['test_loss']:.4f} | "
            f"time={record['total_inference_seconds']:.2f}s",
            flush=True,
        )

    clean_record = next(r for r in raw_records if r["condition_name"] == "clean")
    clean_accuracy = clean_record["accuracy"]
    clean_macro_f1 = clean_record["macro_f1"]
    clean_cross_check = _cross_check_clean_accuracy(
        clean_accuracy,
        resolved_reports_dir,
        output_prefix=prefix,
    )

    for record in raw_records:
        record["accuracy_drop_vs_clean"] = float(clean_accuracy - record["accuracy"])
        record["relative_accuracy_retained"] = (
            float(record["accuracy"] / clean_accuracy) if clean_accuracy > 0 else 0.0
        )
        record["macro_f1_drop_vs_clean"] = float(clean_macro_f1 - record["macro_f1"])

    corruption_summary = _summarize_corruption_types(
        raw_records,
        clean_accuracy=clean_accuracy,
        clean_macro_f1=clean_macro_f1,
    )

    results: dict[str, Any] = {
        "device": str(resolved_device),
        "seed": seed,
        "output_prefix": prefix,
        "checkpoint": ckpt_metadata,
        "dataset_validation": {
            "total_samples": validation_summary["total_samples"],
            "num_unique_classes": validation_summary["num_unique_classes"],
            "missing_classes": validation_summary["missing_classes"],
        },
        "clean_cross_check": clean_cross_check,
        "clean_baseline": clean_record,
        "num_conditions": len(raw_records),
        "conditions": raw_records,
        "corruption_summary": corruption_summary,
    }

    artifact_paths = save_robustness_artifacts(
        results,
        reports_dir=resolved_reports_dir,
        output_prefix=prefix,
    )
    results["artifacts"] = {key: str(path) for key, path in artifact_paths.items()}

    if compare_baseline_path is not None:
        comparison = compare_baseline_vs_augmented(
            baseline_results_path=compare_baseline_path,
            augmented_results=results,
            reports_dir=resolved_reports_dir,
        )
        results["comparison"] = comparison

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for GTSRB robustness evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate TrafficSignCNN robustness across 15 corruption conditions on GTSRB test."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"Path to saved checkpoint (default: {DEFAULT_CHECKPOINT_PATH}).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional raw dataset root directory (defaults to data/raw).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help=f"Output directory for robustness reports (default: {DEFAULT_REPORTS_DIR}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Evaluation batch size (default: 64).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes (default: 0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Execution device, e.g. 'cpu' or 'cuda' (default: 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic noise generation (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="",
        help="Optional filename prefix for generated report files (default: '').",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Optional path to baseline robustness_results.json for comparison outputs.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for GTSRB robustness evaluation."""
    args = parse_args(argv)
    try:
        results = run_robustness_evaluation(
            checkpoint_path=args.checkpoint_path,
            root=args.root,
            reports_dir=args.reports_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            seed=args.seed,
            output_prefix=args.output_prefix,
            compare_baseline_path=args.compare_baseline,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\nRobustness Evaluation Complete")
    print("=" * 45)
    print(f"Conditions evaluated: {results['num_conditions']}")
    print(
        f"Clean baseline      : {results['clean_baseline']['accuracy'] * 100:.2f}% "
        f"(Macro F1: {results['clean_baseline']['macro_f1'] * 100:.2f}%)"
    )
    print("Generated robustness artifacts:")
    for name, path in results["artifacts"].items():
        print(f"  {name}: {path}")
    if "comparison" in results:
        print("Generated comparison artifacts:")
        for name, path in results["comparison"]["comparison_artifacts"].items():
            print(f"  {name}: {path}")
    return 0


__all__ = [
    "CORRUPTION_SPECS",
    "CorruptedEvalDataset",
    "CorruptionSpec",
    "apply_corruption",
    "apply_gaussian_blur",
    "apply_gaussian_noise",
    "apply_low_light",
    "apply_occlusion",
    "apply_rotation",
    "compare_baseline_vs_augmented",
    "run_robustness_evaluation",
    "save_robustness_artifacts",
]


if __name__ == "__main__":
    raise SystemExit(main())
