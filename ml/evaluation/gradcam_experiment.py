"""Reproducible multi-variant Grad-CAM experiment and diagnostic visualization suite."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from PIL import Image

from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.evaluation.class_robustness import (
    DEFAULT_MODEL_VARIANTS,
    SELECTED_CONDITIONS,
    ModelVariantSpec,
)
from ml.evaluation.evaluate import DEFAULT_REPORTS_DIR, load_checkpoint_model
from ml.evaluation.gradcam import GradCAM, GradCAMResult, create_gradcam_overlay
from ml.evaluation.robustness import (
    CORRUPTION_SPECS,
    DEFAULT_SEED,
    apply_corruption,
)
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import IMAGE_SIZE, get_eval_transforms
from torchvision import transforms as T

DEFAULT_GRADCAM_DIR: Path = DEFAULT_REPORTS_DIR / "gradcam"
SPEC_BY_NAME = {spec.condition_name: spec for spec in CORRUPTION_SPECS}


@dataclass(frozen=True)
class SelectedSampleCase:
    """Reproducibly selected test case documented with its deterministic rule."""

    case_id: str
    category: str
    sample_index: int
    condition_name: str
    expected_true_class: int
    selection_rule: str
    include_gt_cam: bool = False


# All indices below were selected deterministically as the lowest official test-split
# index (0..12629) satisfying each pre-specified behavioral criterion (seed=42).
REPRODUCIBLE_CASES: tuple[SelectedSampleCase, ...] = (
    # Clean correctly classified (resilient + vulnerable classes)
    SelectedSampleCase(
        case_id="clean_ok_14_stop",
        category="clean_correct_resilient",
        sample_index=93,
        condition_name="clean",
        expected_true_class=14,
        selection_rule="Lowest test index of resilient Class 14 (Stop) correct across V1, V2, V3 cleanly.",
    ),
    SelectedSampleCase(
        case_id="clean_ok_12_priority",
        category="clean_correct_resilient",
        sample_index=7,
        condition_name="clean",
        expected_true_class=12,
        selection_rule="Lowest test index of resilient Class 12 (Priority road) correct across V1, V2, V3 cleanly.",
    ),
    SelectedSampleCase(
        case_id="clean_ok_30_ice",
        category="clean_correct_vulnerable",
        sample_index=41,
        condition_name="clean",
        expected_true_class=30,
        selection_rule="Lowest test index of vulnerable Class 30 (Beware of ice/snow) correct across V1, V2, V3 cleanly.",
    ),
    SelectedSampleCase(
        case_id="clean_ok_10_nopass35",
        category="clean_correct_vulnerable",
        sample_index=27,
        condition_name="clean",
        expected_true_class=10,
        selection_rule="Lowest test index of Class 10 (No passing >3.5t, largest V3 gain) correct across V1, V2, V3 cleanly.",
    ),
    # Clean misclassified examples (with Pred vs GT explanations)
    SelectedSampleCase(
        case_id="clean_err_25_shared",
        category="clean_misclassified",
        sample_index=50,
        condition_name="clean",
        expected_true_class=25,
        selection_rule="Lowest clean test index misclassified by all 3 models (Class 25 Road work).",
        include_gt_cam=True,
    ),
    SelectedSampleCase(
        case_id="clean_err_18_v1_only",
        category="clean_misclassified",
        sample_index=48,
        condition_name="clean",
        expected_true_class=18,
        selection_rule="Lowest clean test index where V1 misclassifies (Class 18 -> 23) while V2 and V3 are correct.",
        include_gt_cam=True,
    ),
    # Severe Low Light (brightness=0.25)
    SelectedSampleCase(
        case_id="lowlight_err_18_v3_ok",
        category="severe_low_light",
        sample_index=186,
        condition_name="low_light_s3",
        expected_true_class=18,
        selection_rule="Lowest Class 18 index where V1/V2 fail under low_light_s3 while V3 predicts correctly.",
        include_gt_cam=True,
    ),
    SelectedSampleCase(
        case_id="lowlight_err_30_all",
        category="severe_low_light",
        sample_index=114,
        condition_name="low_light_s3",
        expected_true_class=30,
        selection_rule="Lowest vulnerable Class 30 index misclassified by all 3 models under low_light_s3.",
        include_gt_cam=True,
    ),
    # Severe Blur (radius=3.0)
    SelectedSampleCase(
        case_id="blur_err_5_to_15",
        category="severe_blur",
        sample_index=30,
        condition_name="gaussian_blur_s3",
        expected_true_class=5,
        selection_rule="Lowest Class 5 index exhibiting top blur_s3 confusion (5 -> 15 No vehicles in V1/V2, 5 -> 13 Yield in V3).",
        include_gt_cam=True,
    ),
    SelectedSampleCase(
        case_id="blur_ok_14_stop",
        category="severe_blur",
        sample_index=93,
        condition_name="gaussian_blur_s3",
        expected_true_class=14,
        selection_rule="Lowest resilient Class 14 index remaining correctly predicted by all 3 models under gaussian_blur_s3.",
    ),
    # Severe Noise (std=40)
    SelectedSampleCase(
        case_id="noise_err_4_to_2",
        category="severe_noise",
        sample_index=20,
        condition_name="gaussian_noise_s3",
        expected_true_class=4,
        selection_rule="Lowest Class 4 index exhibiting top noise_s3 confusion (V1 -> 2, while V2 & V3 retain 4).",
        include_gt_cam=True,
    ),
    SelectedSampleCase(
        case_id="noise_err_30_all",
        category="severe_noise",
        sample_index=41,
        condition_name="gaussian_noise_s3",
        expected_true_class=30,
        selection_rule="Lowest vulnerable Class 30 index (same idx=41 as clean_ok_30_ice) failing across all 3 models under gaussian_noise_s3.",
        include_gt_cam=True,
    ),
    # Severe Occlusion (16x16 center patch)
    SelectedSampleCase(
        case_id="occ_err_4_to_7",
        category="severe_occlusion",
        sample_index=20,
        condition_name="occlusion_s3",
        expected_true_class=4,
        selection_rule="Lowest Class 4 index exhibiting top occlusion_s3 sink (V1/V2 -> 7 100km/h, V3 -> 8 120km/h).",
        include_gt_cam=True,
    ),
    SelectedSampleCase(
        case_id="occ_ok_14_stop",
        category="severe_occlusion",
        sample_index=93,
        condition_name="occlusion_s3",
        expected_true_class=14,
        selection_rule="Lowest resilient Class 14 index remaining correctly classified by all 3 models under occlusion_s3.",
    ),
    # Severe Rotation (30 deg)
    SelectedSampleCase(
        case_id="rot_err_13_to_15",
        category="severe_rotation",
        sample_index=26,
        condition_name="rotation_s3",
        expected_true_class=13,
        selection_rule="Lowest Class 13 index exhibiting top rotation_s3 confusion (V1/V2 -> 15 No vehicles, V3 -> 13 Yield).",
        include_gt_cam=True,
    ),
    SelectedSampleCase(
        case_id="rot_err_36_all",
        category="severe_rotation",
        sample_index=130,
        condition_name="rotation_s3",
        expected_true_class=36,
        selection_rule="Lowest Class 36 index (0% recall in Task 24 rotation_s3) misclassified by all 3 models.",
        include_gt_cam=True,
    ),
)


def compute_attention_stats(heatmap: np.ndarray) -> dict[str, float]:
    """Measure center-16x16 vs outer-border Grad-CAM energy share on a 32x32 map."""
    h, w = heatmap.shape
    total = float(heatmap.sum())
    if total <= 1e-12:
        return {
            "heatmap_mean": 0.0,
            "heatmap_max": 0.0,
            "center_16x16_mass_fraction": 0.0,
            "border_mass_fraction": 0.0,
            "high_activation_area_gt_0_5": 0.0,
        }
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    center_sum = float(heatmap[y0:y1, x0:x1].sum())
    center_frac = center_sum / total
    return {
        "heatmap_mean": float(heatmap.mean()),
        "heatmap_max": float(heatmap.max()),
        "center_16x16_mass_fraction": float(center_frac),
        "border_mass_fraction": float(1.0 - center_frac),
        "high_activation_area_gt_0_5": float((heatmap >= 0.5).mean()),
    }


def _short_name(class_id: int, max_len: int = 18) -> str:
    name = get_class_name(class_id)
    if len(name) > max_len:
        name = name[: max_len - 2].rstrip() + ".."
    return f"{class_id}:{name}"


def _prepare_sample(
    base_dataset: Any,
    sample_index: int,
    condition_name: str,
    eval_transform: Any,
    seed: int = DEFAULT_SEED,
) -> tuple[Image.Image, Any, int]:
    raw_img, label = base_dataset[sample_index]
    rgb_raw = raw_img.convert("RGB")
    corrupted = apply_corruption(
        rgb_raw,
        SPEC_BY_NAME[condition_name],
        sample_index=sample_index,
        seed=seed,
    )
    resized_rgb = T.Resize(IMAGE_SIZE)(corrupted)
    tensor = eval_transform(corrupted).unsqueeze(0)
    return resized_rgb, tensor, int(label)


def _explain_sample_across_models(
    corrupted_img: Image.Image,
    input_tensor: Any,
    true_class: int,
    explainers: Mapping[str, GradCAM],
    variants: Sequence[ModelVariantSpec],
    include_gt_cam: bool,
) -> dict[str, dict[str, Any]]:
    per_model: dict[str, dict[str, Any]] = {}
    for variant in variants:
        pred_res: GradCAMResult = explainers[variant.key].explain(input_tensor, target_class=None)
        pred_overlay = create_gradcam_overlay(corrupted_img, pred_res.heatmap, alpha=0.45)
        entry: dict[str, Any] = {
            "pred_result": pred_res,
            "pred_overlay": pred_overlay,
            "pred_stats": compute_attention_stats(pred_res.heatmap),
            "is_correct": pred_res.predicted_class == true_class,
        }
        if include_gt_cam and pred_res.predicted_class != true_class:
            gt_res: GradCAMResult = explainers[variant.key].explain(
                input_tensor, target_class=true_class
            )
            gt_overlay = create_gradcam_overlay(corrupted_img, gt_res.heatmap, alpha=0.45)
            entry["gt_result"] = gt_res
            entry["gt_overlay"] = gt_overlay
            entry["gt_stats"] = compute_attention_stats(gt_res.heatmap)
        per_model[variant.key] = entry
    return per_model


def _add_shared_colorbar(fig: plt.Figure, axes: Any) -> None:
    sm = cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="jet")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.02)
    cbar.set_label("Normalized Grad-CAM Importance [0, 1]", fontsize=10)


def _plot_clean_correct_panels(
    case_outputs: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Grid: rows=clean correct samples, cols=Original | V1 Heatmap | V1 Overlay | V2 Heatmap | V2 Overlay | V3 Heatmap | V3 Overlay."""
    nrows = len(case_outputs)
    ncols = 1 + 2 * len(variants)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.2 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    try:
        for r_idx, item in enumerate(case_outputs):
            img_arr = np.asarray(item["image"], dtype=np.uint8)
            true_cls = item["true_class"]
            ax0 = axes[r_idx, 0]
            ax0.imshow(img_arr)
            ax0.set_title(
                f"Idx {item['case'].sample_index} | Clean RGB\nGT: {_short_name(true_cls, 16)}",
                fontsize=8.5,
                fontweight="bold",
            )
            ax0.axis("off")

            for v_idx, variant in enumerate(variants):
                m_out = item["models"][variant.key]
                res: GradCAMResult = m_out["pred_result"]
                c_frac = m_out["pred_stats"]["center_16x16_mass_fraction"] * 100.0
                ax_h = axes[r_idx, 1 + 2 * v_idx]
                ax_o = axes[r_idx, 2 + 2 * v_idx]

                ax_h.imshow(res.heatmap, cmap="jet", vmin=0.0, vmax=1.0)
                ax_h.set_title(
                    f"{variant.label} Heatmap\nCenter: {c_frac:.0f}%",
                    fontsize=8.2,
                )
                ax_h.axis("off")

                ax_o.imshow(m_out["pred_overlay"])
                status = "OK" if m_out["is_correct"] else "ERR"
                ax_o.set_title(
                    f"{variant.label} Overlay [{status}]\nPred {_short_name(res.predicted_class, 13)} ({res.predicted_confidence*100:.1f}%)",
                    fontsize=8.0,
                )
                ax_o.axis("off")

        _add_shared_colorbar(fig, axes)
        fig.suptitle(
            "Clean Correctly Classified Signs — Resilient (14, 12) vs. Vulnerable (30, 10)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_clean_misclassified_pred_vs_gt(
    case_outputs: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """For clean misclassified cases, show Original + for V1/V2/V3 Pred-class vs GT-class Grad-CAM."""
    nrows = len(case_outputs)
    ncols = 1 + 2 * len(variants)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.6 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    try:
        for r_idx, item in enumerate(case_outputs):
            true_cls = item["true_class"]
            ax0 = axes[r_idx, 0]
            ax0.imshow(np.asarray(item["image"], dtype=np.uint8))
            ax0.set_title(
                f"Idx {item['case'].sample_index} | Clean RGB\nGT: {_short_name(true_cls, 16)}",
                fontsize=8.5,
                fontweight="bold",
            )
            ax0.axis("off")

            for v_idx, variant in enumerate(variants):
                m_out = item["models"][variant.key]
                pred_res: GradCAMResult = m_out["pred_result"]
                ax_p = axes[r_idx, 1 + 2 * v_idx]
                ax_g = axes[r_idx, 2 + 2 * v_idx]

                ax_p.imshow(m_out["pred_overlay"])
                status = "OK" if m_out["is_correct"] else "MISCLS"
                ax_p.set_title(
                    f"{variant.label} Pred [{status}]\n{_short_name(pred_res.predicted_class, 15)} ({pred_res.predicted_confidence*100:.1f}%)",
                    fontsize=8.0,
                    color="#15803d" if m_out["is_correct"] else "#b91c1c",
                )
                ax_p.axis("off")

                if "gt_overlay" in m_out:
                    gt_res: GradCAMResult = m_out["gt_result"]
                    ax_g.imshow(m_out["gt_overlay"])
                    ax_g.set_title(
                        f"{variant.label} GT CAM\nCls {true_cls} ({gt_res.target_confidence*100:.1f}%)",
                        fontsize=8.0,
                    )
                else:
                    ax_g.imshow(pred_res.heatmap, cmap="jet", vmin=0.0, vmax=1.0)
                    ax_g.set_title(
                        f"{variant.label} Heatmap\n(Pred == GT {true_cls})",
                        fontsize=8.0,
                    )
                ax_g.axis("off")

        _add_shared_colorbar(fig, axes)
        fig.suptitle(
            "Clean Misclassified Examples — Predicted-Class vs. Ground-Truth-Class Grad-CAM",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_clean_vs_corrupted_sample(
    sample_index: int,
    base_dataset: Any,
    eval_transform: Any,
    explainers: Mapping[str, GradCAM],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, list[dict[str, Any]]]:
    """Plot a single sample across clean + 5 severe corruptions for V1, V2, and V3."""
    nrows = len(SELECTED_CONDITIONS)
    ncols = 4  # Input | V1 Overlay | V2 Overlay | V3 Overlay
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.0, 2.85 * nrows))
    records: list[dict[str, Any]] = []
    true_cls = -1
    try:
        for r_idx, cond in enumerate(SELECTED_CONDITIONS):
            img, tensor, true_cls = _prepare_sample(
                base_dataset, sample_index, cond, eval_transform, seed=seed
            )
            m_outputs = _explain_sample_across_models(
                img, tensor, true_cls, explainers, variants, include_gt_cam=False
            )
            ax0 = axes[r_idx, 0]
            ax0.imshow(np.asarray(img, dtype=np.uint8))
            ax0.set_title(
                f"{cond}\n({SPEC_BY_NAME[cond].parameter_label})",
                fontsize=8.5,
                fontweight="bold",
            )
            ax0.axis("off")

            for v_idx, variant in enumerate(variants):
                m_out = m_outputs[variant.key]
                res: GradCAMResult = m_out["pred_result"]
                stats = m_out["pred_stats"]
                ax = axes[r_idx, 1 + v_idx]
                ax.imshow(m_out["pred_overlay"])
                status = "OK" if m_out["is_correct"] else "ERR"
                ax.set_title(
                    f"{variant.label} [{status}]\n{_short_name(res.predicted_class, 14)} ({res.predicted_confidence*100:.1f}%) | Ctr {stats['center_16x16_mass_fraction']*100:.0f}%",
                    fontsize=7.8,
                    color="#15803d" if m_out["is_correct"] else "#b91c1c",
                )
                ax.axis("off")
                records.append(
                    {
                        "sample_index": sample_index,
                        "true_class_id": true_cls,
                        "condition_name": cond,
                        "model_key": variant.key,
                        "predicted_class_id": res.predicted_class,
                        "predicted_confidence": res.predicted_confidence,
                        "is_correct": m_out["is_correct"],
                        **stats,
                    }
                )

        _add_shared_colorbar(fig, axes)
        fig.suptitle(
            f"Clean vs. Severe Corruptions Progression — Idx {sample_index} | GT: {true_cls} ({get_class_name(true_cls)})",
            fontsize=13,
            fontweight="bold",
            y=1.005,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path, records


def _plot_severe_condition_panel(
    condition_name: str,
    case_outputs: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Detailed severe-corruption panel showing RGB + Pred Heatmap/Overlay + GT Overlay when misclassified."""
    nrows = len(case_outputs)
    ncols = 1 + 3 * len(variants)  # RGB + (Heatmap, Pred Overlay, GT Overlay or Pred Heatmap)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.75 * ncols, 3.4 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    try:
        for r_idx, item in enumerate(case_outputs):
            true_cls = item["true_class"]
            ax0 = axes[r_idx, 0]
            ax0.imshow(np.asarray(item["image"], dtype=np.uint8))
            ax0.set_title(
                f"Idx {item['case'].sample_index}\n{condition_name}\nGT: {_short_name(true_cls, 15)}",
                fontsize=8.2,
                fontweight="bold",
            )
            ax0.axis("off")

            for v_idx, variant in enumerate(variants):
                m_out = item["models"][variant.key]
                pred_res: GradCAMResult = m_out["pred_result"]
                c_frac = m_out["pred_stats"]["center_16x16_mass_fraction"] * 100.0
                base_col = 1 + 3 * v_idx

                axes[r_idx, base_col].imshow(pred_res.heatmap, cmap="jet", vmin=0.0, vmax=1.0)
                axes[r_idx, base_col].set_title(
                    f"{variant.label}\nPred Heatmap (Ctr {c_frac:.0f}%)",
                    fontsize=7.6,
                )
                axes[r_idx, base_col].axis("off")

                status = "OK" if m_out["is_correct"] else "MISCLS"
                axes[r_idx, base_col + 1].imshow(m_out["pred_overlay"])
                axes[r_idx, base_col + 1].set_title(
                    f"Pred [{status}]: {_short_name(pred_res.predicted_class, 13)}\nConf: {pred_res.predicted_confidence*100:.1f}%",
                    fontsize=7.6,
                    color="#15803d" if m_out["is_correct"] else "#b91c1c",
                )
                axes[r_idx, base_col + 1].axis("off")

                if "gt_overlay" in m_out:
                    gt_res: GradCAMResult = m_out["gt_result"]
                    gt_c = m_out["gt_stats"]["center_16x16_mass_fraction"] * 100.0
                    axes[r_idx, base_col + 2].imshow(m_out["gt_overlay"])
                    axes[r_idx, base_col + 2].set_title(
                        f"GT Cls {true_cls} Overlay\nConf: {gt_res.target_confidence*100:.1f}% | Ctr {gt_c:.0f}%",
                        fontsize=7.6,
                    )
                else:
                    axes[r_idx, base_col + 2].imshow(m_out["pred_overlay"])
                    axes[r_idx, base_col + 2].set_title(
                        f"GT == Pred ({true_cls})\nMatches Prediction",
                        fontsize=7.6,
                        color="#15803d",
                    )
                axes[r_idx, base_col + 2].axis("off")

        _add_shared_colorbar(fig, axes)
        fig.suptitle(
            f"Grad-CAM Severe Corruption Diagnostic — {condition_name} ({SPEC_BY_NAME[condition_name].parameter_label})",
            fontsize=13.5,
            fontweight="bold",
            y=1.02,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_attention_summary(
    progression_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot measured center-16x16 attention fraction by condition across V1, V2, and V3."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15.0, 5.8))
    colors = {
        "v1_baseline": "#4C72B0",
        "v2_augmented": "#DD8452",
        "v3_illumination": "#55A868",
    }
    try:
        x = np.arange(len(SELECTED_CONDITIONS))
        w = 0.26
        for idx, variant in enumerate(variants):
            means = [
                float(
                    np.mean(
                        [
                            r["center_16x16_mass_fraction"] * 100.0
                            for r in progression_records
                            if r["model_key"] == variant.key and r["condition_name"] == cond
                        ]
                    )
                )
                for cond in SELECTED_CONDITIONS
            ]
            bars = ax_left.bar(
                x + (idx - 1) * w,
                means,
                width=w,
                color=colors[variant.key],
                label=variant.label,
            )
            for bar, val in zip(bars, means):
                ax_left.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.0,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax_left.axhline(25.0, color="#64748b", linestyle="--", linewidth=1.2, label="Uniform area baseline (25%)")
        ax_left.set_xticks(x)
        ax_left.set_xticklabels(SELECTED_CONDITIONS, rotation=28, ha="right", fontsize=9)
        ax_left.set_ylim(0.0, 100.0)
        ax_left.set_ylabel("Center 16x16 Grad-CAM Mass Share (%)", fontsize=10)
        ax_left.set_title("Center vs. Border Attention Shift Across Corruptions\n(Mean across Idx 93, 41, 20)", fontsize=11, fontweight="bold")
        ax_left.grid(axis="y", linestyle=":", alpha=0.5)
        ax_left.legend(loc="upper right", fontsize=8.5, frameon=True)

        # Right panel: Correct vs Misclassified center mass fraction across progression + case records
        for idx, variant in enumerate(variants):
            corr_vals = [
                r["center_16x16_mass_fraction"] * 100.0
                for r in progression_records
                if r["model_key"] == variant.key and r["is_correct"]
            ]
            err_vals = [
                r["center_16x16_mass_fraction"] * 100.0
                for r in progression_records
                if r["model_key"] == variant.key and not r["is_correct"]
            ]
            corr_mean = float(np.mean(corr_vals)) if corr_vals else 0.0
            err_mean = float(np.mean(err_vals)) if err_vals else 0.0
            ax_right.bar(idx - 0.16, corr_mean, width=0.30, color=colors[variant.key], edgecolor="#111111", label=f"{variant.label} Correct" if idx == 0 else "")
            ax_right.bar(idx + 0.16, err_mean, width=0.30, color=colors[variant.key], alpha=0.45, hatch="//", edgecolor="#111111")
            ax_right.text(idx - 0.16, corr_mean + 1.2, f"{corr_mean:.1f}%\n(n={len(corr_vals)})", ha="center", va="bottom", fontsize=8)
            ax_right.text(idx + 0.16, err_mean + 1.2, f"{err_mean:.1f}%\n(n={len(err_vals)})", ha="center", va="bottom", fontsize=8)

        ax_right.axhline(25.0, color="#64748b", linestyle="--", linewidth=1.2)
        ax_right.set_xticks(np.arange(len(variants)))
        ax_right.set_xticklabels([v.label for v in variants], fontsize=9.5)
        ax_right.set_ylim(0.0, 90.0)
        ax_right.set_ylabel("Mean Center 16x16 Mass Share (%)", fontsize=10)
        ax_right.set_title("Center Attention Share: Correct (Solid) vs. Misclassified (Hatched)", fontsize=11, fontweight="bold")
        ax_right.grid(axis="y", linestyle=":", alpha=0.5)

        fig.suptitle(
            "Quantitative Grad-CAM Attribution Summary Across Models and Corruptions",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def run_gradcam_experiment(
    output_dir: Union[str, Path] = DEFAULT_GRADCAM_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    cases: Sequence[SelectedSampleCase] = REPRODUCIBLE_CASES,
    device: str = "cpu",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run reproducible Task 25 Grad-CAM experiment and save CSV, JSON, and PNGs."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dataset = get_test_dataset(transform=None)
    validation = validate_dataset(base_dataset, expected_num_classes=NUM_CLASSES)
    if not validation["is_valid"] or validation["total_samples"] != 12630:
        raise RuntimeError(f"GTSRB official test dataset validation failed: {validation}")

    eval_transform = get_eval_transforms()
    explainers: dict[str, GradCAM] = {}
    checkpoint_meta: dict[str, Any] = {}
    for variant in variants:
        model, meta, _ = load_checkpoint_model(
            checkpoint_path=variant.checkpoint_path,
            device=device,
            num_classes=NUM_CLASSES,
            dropout_rate=DEFAULT_DROPOUT_RATE,
        )
        explainers[variant.key] = GradCAM(model)
        checkpoint_meta[variant.key] = meta

    case_outputs: list[dict[str, Any]] = []
    flat_records: list[dict[str, Any]] = []

    for case in cases:
        img, tensor, true_cls = _prepare_sample(
            base_dataset, case.sample_index, case.condition_name, eval_transform, seed=seed
        )
        if true_cls != case.expected_true_class:
            raise RuntimeError(
                f"Sample {case.sample_index} expected class {case.expected_true_class}, got {true_cls}."
            )
        models_out = _explain_sample_across_models(
            img, tensor, true_cls, explainers, variants, include_gt_cam=case.include_gt_cam
        )
        case_outputs.append(
            {
                "case": case,
                "image": img,
                "true_class": true_cls,
                "models": models_out,
            }
        )

        for variant in variants:
            m_out = models_out[variant.key]
            res: GradCAMResult = m_out["pred_result"]
            stats = m_out["pred_stats"]
            gt_res: Optional[GradCAMResult] = m_out.get("gt_result")
            gt_stats: Optional[dict[str, float]] = m_out.get("gt_stats")
            flat_records.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "sample_index": case.sample_index,
                    "condition_name": case.condition_name,
                    "true_class_id": true_cls,
                    "true_class_name": get_class_name(true_cls),
                    "model_key": variant.key,
                    "model_label": variant.label,
                    "predicted_class_id": res.predicted_class,
                    "predicted_class_name": get_class_name(res.predicted_class),
                    "predicted_confidence": res.predicted_confidence,
                    "is_correct": m_out["is_correct"],
                    "is_zero_attribution": res.is_zero_attribution,
                    "center_16x16_mass_fraction": stats["center_16x16_mass_fraction"],
                    "border_mass_fraction": stats["border_mass_fraction"],
                    "high_activation_area_gt_0_5": stats["high_activation_area_gt_0_5"],
                    "gt_target_confidence": gt_res.target_confidence if gt_res else res.predicted_confidence,
                    "gt_center_16x16_mass_fraction": gt_stats["center_16x16_mass_fraction"] if gt_stats else stats["center_16x16_mass_fraction"],
                    "selection_rule": case.selection_rule,
                }
            )

    # Generate organized visualizations
    plots: dict[str, str] = {}
    clean_correct = [x for x in case_outputs if x["case"].category.startswith("clean_correct")]
    plots["clean_correct"] = str(
        _plot_clean_correct_panels(
            clean_correct, variants, out_dir / "gradcam_clean_correct_panels.png"
        )
    )
    clean_mis = [x for x in case_outputs if x["case"].category == "clean_misclassified"]
    plots["clean_misclassified"] = str(
        _plot_clean_misclassified_pred_vs_gt(
            clean_mis, variants, out_dir / "gradcam_clean_misclassified_pred_vs_gt.png"
        )
    )

    prog_records: list[dict[str, Any]] = []
    for label_slug, s_idx in [
        ("resilient_stop_93", 93),
        ("vulnerable_ice_41", 41),
        ("vulnerable_speed70_20", 20),
    ]:
        p_path, recs = _plot_clean_vs_corrupted_sample(
            sample_index=s_idx,
            base_dataset=base_dataset,
            eval_transform=eval_transform,
            explainers=explainers,
            variants=variants,
            output_path=out_dir / f"gradcam_clean_vs_corrupted_{label_slug}.png",
            seed=seed,
        )
        plots[f"progression_{label_slug}"] = str(p_path)
        prog_records.extend(recs)

    for sev_cat, cond_name in [
        ("severe_low_light", "low_light_s3"),
        ("severe_blur", "gaussian_blur_s3"),
        ("severe_noise", "gaussian_noise_s3"),
        ("severe_occlusion", "occlusion_s3"),
        ("severe_rotation", "rotation_s3"),
    ]:
        sub_cases = [x for x in case_outputs if x["case"].category == sev_cat]
        plots[sev_cat] = str(
            _plot_severe_condition_panel(
                cond_name, sub_cases, variants, out_dir / f"gradcam_{cond_name}.png"
            )
        )

    plots["attention_summary"] = str(
        _plot_attention_summary(
            prog_records, variants, out_dir / "gradcam_attention_summary.png"
        )
    )

    records_csv = out_dir / "gradcam_experiment_records.csv"
    with records_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(flat_records[0].keys()))
        writer.writeheader()
        writer.writerows(flat_records)

    summary_json = out_dir / "gradcam_experiment_summary.json"
    payload = {
        "metadata": {
            "dataset_validation": validation,
            "target_layer": "block3.3",
            "device": device,
            "seed": seed,
            "checkpoints": checkpoint_meta,
            "sample_count": len(cases),
        },
        "cases": flat_records,
        "progression_records": prog_records,
        "artifacts": {
            "records_csv": str(records_csv),
            "summary_json": str(summary_json),
            "plots": plots,
        },
    }
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible Task 25 Grad-CAM explainability experiment."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GRADCAM_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    payload = run_gradcam_experiment(
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
    )
    print(f"Completed Task 25 Grad-CAM experiment ({payload['metadata']['sample_count']} cases).")
    print(f"Saved summary JSON: {payload['artifacts']['summary_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
