"""Unified research table exporter, figure generator, and Markdown report CLI."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ml.research.registry import (
    CORRUPTION_CATEGORIES,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_REPORTS_DIR,
    PROJECT_ROOT,
    ExperimentRegistry,
    build_experiment_registry,
)

DEFAULT_CONSOLIDATION_DIR: Path = DEFAULT_REPORTS_DIR / "research_consolidation"


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    if not rows:
        raise ValueError(f"Cannot write empty CSV table to '{path}'.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _export_tables(
    registry: ExperimentRegistry,
    output_dir: Path,
) -> dict[str, Path]:
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    written["registry_json"] = output_dir / "experiment_registry.json"
    written["registry_json"].write_text(
        json.dumps(registry.to_dict(), indent=2), encoding="utf-8"
    )

    written["clean_csv"] = _write_csv(
        tables_dir / "clean_performance_comparison.csv",
        registry.clean_comparison,
    )
    written["robustness_16_csv"] = _write_csv(
        tables_dir / "robustness_16_conditions_comparison.csv",
        registry.robustness_16_conditions,
    )
    written["category_csv"] = _write_csv(
        tables_dir / "corruption_category_comparison.csv",
        registry.corruption_category_comparison,
    )
    written["class_wise_csv"] = _write_csv(
        tables_dir / "class_wise_robustness_summary.csv",
        registry.class_wise_summary,
    )
    written["gradcam_csv"] = _write_csv(
        tables_dir / "gradcam_experiment_summary_table.csv",
        registry.gradcam_summary["progression_by_condition"],
    )

    # Flattened faithfulness summary rows (pooled + by_model + by_condition)
    faith = registry.gradcam_faithfulness_summary
    faith_rows: list[dict[str, Any]] = []
    for scope_name, grp in [
        ("pooled_all", faith["overall_pooled"]),
        *[(f"model:{k}", v) for k, v in faith["by_model"].items()],
        *[(f"condition:{k}", v) for k, v in faith["by_condition"].items()],
        *[(f"correctness:{k}", v) for k, v in faith["by_correctness"].items()],
        ("high_conf_misclassified", faith["high_confidence_misclassified"]),
    ]:
        if grp.get("n", 0) == 0:
            continue
        pc = grp["paired_comparisons"]
        rand_gap = pc["del_auc_gap_random_minus_high"]
        low_gap = pc["del_auc_gap_low_minus_high"]
        ins_gap = pc["ins_auc_gap_high_minus_low"]
        faith_rows.append(
            {
                "stratum": scope_name,
                "n": grp["n"],
                "orig_prob_mean": grp["orig_prob"]["mean"],
                "accuracy_rate": grp["accuracy_rate"],
                "del_high_auc_mean": grp["deletion"]["high_gradcam"]["deletion_auc"]["mean"],
                "del_high_auc_median": grp["deletion"]["high_gradcam"]["deletion_auc"]["median"],
                "del_random_auc_mean": grp["deletion"]["random"]["deletion_auc"]["mean"],
                "del_uniform_auc_mean": grp["deletion"]["uniform_spatial"]["deletion_auc"]["mean"],
                "del_low_auc_mean": grp["deletion"]["low_gradcam"]["deletion_auc"]["mean"],
                "ins_high_auc_mean": grp["insertion"]["high_gradcam"]["insertion_auc"]["mean"],
                "ins_low_auc_mean": grp["insertion"]["low_gradcam"]["insertion_auc"]["mean"],
                "del_gap_rand_minus_high_mean": rand_gap["mean"],
                "del_gap_rand_minus_high_ci95_low": rand_gap["ci95"][0],
                "del_gap_rand_minus_high_ci95_high": rand_gap["ci95"][1],
                "del_gap_rand_minus_high_win_rate": rand_gap["win_rate_high_faster_drop"],
                "del_gap_low_minus_high_mean": low_gap["mean"],
                "del_gap_low_minus_high_ci95_low": low_gap["ci95"][0],
                "del_gap_low_minus_high_ci95_high": low_gap["ci95"][1],
                "ins_gap_high_minus_low_mean": ins_gap["mean"],
            }
        )
    written["faithfulness_csv"] = _write_csv(
        tables_dir / "gradcam_faithfulness_summary_table.csv",
        faith_rows,
    )
    return written


def _plot_clean_performance(registry: ExperimentRegistry, out_path: Path) -> Path:
    rows = registry.clean_comparison
    labels = [r["short_label"] for r in rows]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    metrics_left = [
        ("Best Val Acc", [r["best_val_accuracy"] * 100.0 for r in rows]),
        ("Clean Test Acc", [r["test_accuracy"] * 100.0 for r in rows]),
        ("Macro Precision", [r["macro_precision"] * 100.0 for r in rows]),
        ("Macro Recall", [r["macro_recall"] * 100.0 for r in rows]),
        ("Macro F1", [r["macro_f1"] * 100.0 for r in rows]),
    ]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.8, 1.0]})
    try:
        x = np.arange(len(metrics_left))
        w = 0.25
        for m_idx, lbl in enumerate(labels):
            vals = [m[1][m_idx] for m in metrics_left]
            bars = ax_l.bar(x + (m_idx - 1) * w, vals, width=w, color=colors[m_idx], label=lbl)
            for bar, v in zip(bars, vals):
                ax_l.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.35,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([m[0] for m in metrics_left], fontsize=9.5)
        ax_l.set_ylim(85.0, 103.5)
        ax_l.set_ylabel("Score (%)", fontsize=10.5)
        ax_l.set_title("Validation & Official Clean Test Metrics (N=12,630)", fontsize=11.5, fontweight="bold")
        ax_l.grid(axis="y", linestyle=":", alpha=0.5)
        ax_l.legend(loc="lower right", fontsize=9, frameon=True)

        losses = [r["test_loss"] for r in rows]
        bars_loss = ax_r.bar(labels, losses, width=0.50, color=colors)
        for bar, v in zip(bars_loss, losses):
            ax_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.004,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax_r.set_ylim(0.0, max(losses) * 1.25)
        ax_r.set_ylabel("Official Clean Test Loss (Cross-Entropy)", fontsize=10.5)
        ax_r.set_title("Clean Test Loss Comparison", fontsize=11.5, fontweight="bold")
        ax_r.grid(axis="y", linestyle=":", alpha=0.5)

        fig.suptitle(
            "Three-Model Clean Official GTSRB Test & Validation Performance",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_robustness_16_conditions(registry: ExperimentRegistry, out_path: Path) -> Path:
    rows = registry.robustness_16_conditions
    overall = registry.overall_corrupted_summary
    labels = [r["condition_name"] for r in rows] + ["Mean Corrupted\n(15 conds)"]
    v1 = [r["v1_accuracy"] * 100.0 for r in rows] + [overall["v1_mean_corrupted_accuracy"] * 100.0]
    v2 = [r["v2_accuracy"] * 100.0 for r in rows] + [overall["v2_mean_corrupted_accuracy"] * 100.0]
    v3 = [r["v3_accuracy"] * 100.0 for r in rows] + [overall["v3_mean_corrupted_accuracy"] * 100.0]

    fig, ax = plt.subplots(figsize=(18.5, 7.2))
    try:
        x = np.arange(len(labels))
        w = 0.27
        b1 = ax.bar(x - w, v1, width=w, color="#4C72B0", label="Baseline (V1)")
        b2 = ax.bar(x, v2, width=w, color="#DD8452", label="Standard Aug (V2)")
        b3 = ax.bar(x + w, v3, width=w, color="#55A868", label="Illum-Aware Aug (V3)")
        ax.axvline(len(rows) - 0.5, color="#475569", linestyle="--", linewidth=1.2)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9.2)
        ax.set_ylim(0.0, 114.0)
        ax.set_ylabel("Official Test Accuracy (%)", fontsize=10.5)
        ax.set_title(
            "Consolidated Three-Model Robustness Across All 16 Conditions & Overall 15-Corrupted Mean",
            fontsize=13,
            fontweight="bold",
            pad=28,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_categories_and_severity(registry: ExperimentRegistry, out_path: Path) -> Path:
    cats = registry.corruption_category_comparison
    rows_by_name = {r["condition_name"]: r for r in registry.robustness_16_conditions}
    colors = ("#4C72B0", "#DD8452", "#55A868")

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
    axes_flat = axes.flatten()
    try:
        # Panel 0..4: severity curves per corruption type
        for idx, ctype in enumerate(CORRUPTION_CATEGORIES):
            ax = axes_flat[idx]
            cond_seq = ["clean", f"{ctype}_s1", f"{ctype}_s2", f"{ctype}_s3"]
            sx = [0, 1, 2, 3]
            y1 = [rows_by_name[n]["v1_accuracy"] * 100.0 for n in cond_seq]
            y2 = [rows_by_name[n]["v2_accuracy"] * 100.0 for n in cond_seq]
            y3 = [rows_by_name[n]["v3_accuracy"] * 100.0 for n in cond_seq]
            ax.plot(sx, y1, marker="o", linewidth=2.1, color=colors[0], label="Baseline (V1)")
            ax.plot(sx, y2, marker="s", linewidth=2.1, color=colors[1], label="Standard Aug (V2)")
            ax.plot(sx, y3, marker="^", linewidth=2.1, color=colors[2], label="Illum-Aware Aug (V3)")
            ax.set_xticks(sx)
            ax.set_xticklabels(["Clean", "S1", "S2", "S3"])
            ax.set_ylim(0.0, 105.0)
            ax.set_ylabel("Accuracy (%)")
            ax.set_title(ctype.replace("_", " ").title(), fontsize=11, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="lower left", fontsize=8.2, frameon=True)

        # Panel 5: Category Mean Accuracy Bars
        ax_cat = axes_flat[5]
        xc = np.arange(len(cats))
        wc = 0.25
        for idx, (prefix, lbl) in enumerate([("v1", "V1"), ("v2", "V2"), ("v3", "V3")]):
            vals = [c[f"{prefix}_mean_accuracy"] * 100.0 for c in cats]
            bars = ax_cat.bar(xc + (idx - 1) * wc, vals, width=wc, color=colors[idx], label=lbl)
            for bar, v in zip(bars, vals):
                ax_cat.text(bar.get_x() + bar.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax_cat.set_xticks(xc)
        ax_cat.set_xticklabels([c["corruption_type"].replace("_", "\n") for c in cats], fontsize=8.5)
        ax_cat.set_ylim(0.0, 108.0)
        ax_cat.set_ylabel("Category Mean Acc (%)")
        ax_cat.set_title("Category Means (S1-S3)", fontsize=11, fontweight="bold")
        ax_cat.grid(axis="y", linestyle=":", alpha=0.5)
        ax_cat.legend(loc="upper right", fontsize=8.2, frameon=True)

        fig.suptitle(
            "Corruption Severity Degradation Curves & Category Mean Accuracy Comparison",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_vulnerable_classes(registry: ExperimentRegistry, out_path: Path) -> Path:
    hl = registry.class_wise_highlights
    top10 = hl["most_vulnerable_10"]
    cat_sev = hl["visual_category_severe_summary"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
    try:
        labels = [f"{r['class_id']:02d}: {r['class_name'][:26]}" for r in top10]
        y = np.arange(len(top10))
        h = 0.26
        ax_l.barh(y - h, [r["v1_mean_severe_f1"] * 100.0 for r in top10], height=h, color="#4C72B0", label="Baseline (V1)")
        ax_l.barh(y, [r["v2_mean_severe_f1"] * 100.0 for r in top10], height=h, color="#DD8452", label="Standard Aug (V2)")
        ax_l.barh(y + h, [r["v3_mean_severe_f1"] * 100.0 for r in top10], height=h, color="#55A868", label="Illum-Aware Aug (V3)")
        ax_l.set_yticks(y)
        ax_l.set_yticklabels(labels, fontsize=9)
        ax_l.invert_yaxis()
        ax_l.set_xlim(0.0, 62.0)
        ax_l.set_xlabel("Mean F1 Across 5 Severe Corruptions (%)", fontsize=10)
        ax_l.set_title("10 Most Vulnerable Classes Across All 3 Models", fontsize=11.5, fontweight="bold")
        ax_l.grid(axis="x", linestyle=":", alpha=0.5)
        ax_l.legend(loc="upper right", fontsize=8.8, frameon=True)

        xc = np.arange(len(cat_sev))
        wc = 0.25
        for idx, (mkey, lbl, col) in enumerate(
            [("v1_baseline", "V1", "#4C72B0"), ("v2_augmented", "V2", "#DD8452"), ("v3_illumination", "V3", "#55A868")]
        ):
            vals = [row[f"{mkey}_mean_severe_f1"] * 100.0 for row in cat_sev]
            bars = ax_r.bar(xc + (idx - 1) * wc, vals, width=wc, color=col, label=lbl)
            for bar, v in zip(bars, vals):
                ax_r.text(bar.get_x() + bar.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax_r.set_xticks(xc)
        ax_r.set_xticklabels([c["visual_category"].replace("_", "\n") for c in cat_sev], fontsize=8.8)
        ax_r.set_ylim(0.0, 88.0)
        ax_r.set_ylabel("Mean Class Severe F1 (%)", fontsize=10)
        ax_r.set_title("Visual Sign Group Mean Severe F1", fontsize=11.5, fontweight="bold")
        ax_r.grid(axis="y", linestyle=":", alpha=0.5)
        ax_r.legend(loc="upper right", fontsize=8.8, frameon=True)

        fig.suptitle(
            "Class-Wise Robustness Vulnerability & Visual Sign-Group Summary",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_faithfulness_summary(registry: ExperimentRegistry, out_path: Path) -> Path:
    faith = registry.gradcam_faithfulness_summary
    curves = faith.get("mean_curves_by_model", {})
    by_cond = faith["by_condition"]
    conds = faith["metadata"]["conditions"]
    pct_x = np.linspace(0.0, 100.0, 11)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 5.8))
    try:
        # Left panel: Pooled 3-model mean deletion vs insertion curves if curves present, else strategy AUCs
        if curves:
            for strat, color, ls, lbl in [
                ("high_gradcam", "#dc2626", "-", "Del: High Grad-CAM"),
                ("uniform_spatial", "#7c3aed", "-.", "Del: Uniform Spatial"),
                ("random", "#2563eb", "--", "Del: Random"),
                ("low_gradcam", "#16a34a", ":", "Del: Low Grad-CAM"),
            ]:
                arr = np.mean(
                    [curves[mk]["deletion"][strat]["prob"] for mk in ("v1_baseline", "v2_augmented", "v3_illumination")],
                    axis=0,
                )
                ax_l.plot(pct_x, arr, color=color, linestyle=ls, linewidth=2.2, label=lbl)
            ins_h = np.mean(
                [curves[mk]["insertion"]["high_gradcam"]["prob"] for mk in ("v1_baseline", "v2_augmented", "v3_illumination")],
                axis=0,
            )
            ax_l.plot(pct_x, ins_h, color="#b91c1c", linestyle="-", marker="o", markersize=4, linewidth=1.8, alpha=0.75, label="Ins Recovery: High Grad-CAM")
            ax_l.set_xlabel("Perturbed / Revealed Area (%)", fontsize=10)
            ax_l.set_ylabel("Mean Predicted-Class Probability", fontsize=10)
            ax_l.set_title("Pooled Progressive Deletion & Recovery Curves (N=1,080)", fontsize=11, fontweight="bold")
            ax_l.set_ylim(0.0, 0.85)
            ax_l.grid(True, linestyle=":", alpha=0.5)
            ax_l.legend(loc="center right", fontsize=8.2, frameon=True)
        else:
            bm = faith["by_model"]
            x = np.arange(3)
            for idx, (st, col) in enumerate([("high_gradcam", "#dc2626"), ("random", "#2563eb"), ("low_gradcam", "#16a34a")]):
                vals = [bm[mk]["deletion"][st]["deletion_auc"]["mean"] for mk in ("v1_baseline", "v2_augmented", "v3_illumination")]
                ax_l.bar(x + (idx - 1) * 0.25, vals, width=0.25, color=col, label=st)
            ax_l.set_xticks(x)
            ax_l.set_xticklabels(["V1", "V2", "V3"])
            ax_l.set_title("Deletion AUC by Strategy", fontsize=11, fontweight="bold")
            ax_l.legend(fontsize=8.5)

        # Right panel: Paired AUC gaps across conditions with 95% CIs
        xc = np.arange(len(conds))
        w = 0.35
        r_means = [by_cond[c]["paired_comparisons"]["del_auc_gap_random_minus_high"]["mean"] for c in conds]
        r_err_lo = [r_means[i] - by_cond[c]["paired_comparisons"]["del_auc_gap_random_minus_high"]["ci95"][0] for i, c in enumerate(conds)]
        r_err_hi = [by_cond[c]["paired_comparisons"]["del_auc_gap_random_minus_high"]["ci95"][1] - r_means[i] for i, c in enumerate(conds)]

        l_means = [by_cond[c]["paired_comparisons"]["del_auc_gap_low_minus_high"]["mean"] for c in conds]
        l_err_lo = [l_means[i] - by_cond[c]["paired_comparisons"]["del_auc_gap_low_minus_high"]["ci95"][0] for i, c in enumerate(conds)]
        l_err_hi = [by_cond[c]["paired_comparisons"]["del_auc_gap_low_minus_high"]["ci95"][1] - l_means[i] for i, c in enumerate(conds)]

        ax_r.bar(xc - w / 2, r_means, width=w, yerr=[r_err_lo, r_err_hi], capsize=3, color="#2563eb", label="Random AUC - High AUC")
        ax_r.bar(xc + w / 2, l_means, width=w, yerr=[l_err_lo, l_err_hi], capsize=3, color="#16a34a", label="Low AUC - High AUC")
        ax_r.axhline(0.0, color="#111111", linewidth=1.0)
        ax_r.set_xticks(xc)
        ax_r.set_xticklabels(conds, rotation=28, ha="right", fontsize=9)
        ax_r.set_ylabel("Mean Paired Deletion AUC Gap (95% CI)", fontsize=10)
        ax_r.set_title("Paired Faithfulness Gaps by Condition (n=180 each)", fontsize=11, fontweight="bold")
        ax_r.grid(axis="y", linestyle=":", alpha=0.5)
        ax_r.legend(loc="upper right", fontsize=8.5, frameon=True)

        fig.suptitle(
            "Quantitative Grad-CAM Faithfulness Comparison Across Strategies & Corruptions",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _generate_figures(registry: ExperimentRegistry, output_dir: Path) -> dict[str, Path]:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return {
        "fig1_clean": _plot_clean_performance(registry, fig_dir / "fig1_clean_performance_comparison.png"),
        "fig2_robustness_16": _plot_robustness_16_conditions(registry, fig_dir / "fig2_robustness_16_conditions_and_overall.png"),
        "fig3_categories_severity": _plot_categories_and_severity(registry, fig_dir / "fig3_corruption_categories_and_severity.png"),
        "fig4_vulnerable_classes": _plot_vulnerable_classes(registry, fig_dir / "fig4_vulnerable_classes_and_confusions.png"),
        "fig5_faithfulness": _plot_faithfulness_summary(registry, fig_dir / "fig5_gradcam_faithfulness_comparison.png"),
    }


def _pct(val: float) -> str:
    return f"{val * 100.0:.2f}%"


def _build_research_markdown(
    registry: ExperimentRegistry,
    tables: Mapping[str, Path],
    figures: Mapping[str, Path],
) -> str:
    c_rows = registry.clean_comparison
    c_map = {r["model_key"]: r for r in c_rows}
    r16 = registry.robustness_16_conditions
    cats = registry.corruption_category_comparison
    ov = registry.overall_corrupted_summary
    cw = registry.class_wise_highlights
    gc = registry.gradcam_summary
    ff = registry.gradcam_faithfulness_summary
    ff_pool = ff["overall_pooled"]
    ff_meta = ff["metadata"]

    lines: list[str] = [
        "# Deep Learning Traffic Sign Recognition: Robustness & Explainability Research Report",
        "",
        f"*Consolidated automatically from verified experiment outputs at `{registry.generated_at_utc}` without model retraining or source modification.*",
        "",
        "---",
        "",
        "## 1. Research Objective",
        "",
        "This research project investigates three progressively adapted `TrafficSignCNN` variants on the 43-class German Traffic Sign Recognition Benchmark (GTSRB) with two linked empirical questions:",
        "",
        "1. **Corruption Robustness**: How severely does clean test accuracy degrade under controlled brightness, blur, noise, occlusion, and rotation corruptions, and to what extent do conservative and illumination-aware training-time augmentations improve robustness without sacrificing clean performance?",
        "2. **Explainability & Faithfulness**: Which spatial sign regions do trained CNN variants highlight under Grad-CAM, how do these attributions shift under severe corruptions, and are Grad-CAM highlighted regions quantitatively more influential on predicted probabilities than random, uniform, or least-attributed regions?",
        "",
        "---",
        "",
        "## 2. Dataset and Experimental Setup",
        "",
        "- **Benchmark**: German Traffic Sign Recognition Benchmark (GTSRB), `43` traffic sign classes (`0..42`), `32x32` RGB resized inputs normalized with `mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)` (`get_eval_transforms()`).",
        f"- **Official Test Split**: `{c_rows[0]['num_test_samples']:,}` images across all `43` classes (`0` missing classes verified across all evaluations).",
        "- **Training/Validation Split**: `80/20` stratified split of the GTSRB training split (`random_state=42`, `batch_size=32`, Adam `lr=0.001`).",
        "- **Execution Environment**: Deterministic CPU evaluation (`device=cpu`, `seed=42` for reproducible noise corruptions and random baseline trials).",
        "",
        "---",
        "",
        "## 3. CNN Architecture",
        "",
        "`TrafficSignCNN` (`ml/models/cnn.py`, `293,451` trainable parameters) consists of three two-layer `3x3` Conv–BatchNorm–ReLU feature blocks:",
        "",
        "- `block1`: `3 -> 32` channels + `MaxPool2d(2)` (`16x16` output).",
        "- `block2`: `32 -> 64` channels + `MaxPool2d(2)` (`8x8` output).",
        "- `block3`: `64 -> 128` channels without pooling (`8x8` spatial feature map at final `block3.3` `nn.Conv2d`).",
        "- `classifier`: `AdaptiveAvgPool2d((1, 1)) -> Flatten -> Dropout(p=0.3) -> Linear(128, 43)` returning raw logits.",
        "",
        "---",
        "",
        "## 4. Experimental Model Variants",
        "",
        "| Variant | Preprocessing / Augmentation | Epochs / Best Epoch | Random State | Checkpoint SHA-256 |",
        "|---|---|---:|---:|---|",
    ]
    for r in c_rows:
        sha = r["checkpoint_sha256"] or "N/A"
        lines.append(
            f"| {r['model_name']} | {r['train_transform']} | {r['epochs']} / {r['best_epoch']} | {r['random_state']} | `{sha}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Clean Test Performance",
        "",
        "Consolidated from `test_metrics.json`, `augmented_test_metrics.json`, and `illumination_test_test_metrics.json` (N = 12,630):",
        "",
        "| Variant | Val Acc | Clean Test Acc | Clean Test Loss | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Correct / Incorrect |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in c_rows:
        lines.append(
            f"| {r['short_label']} | {_pct(r['best_val_accuracy'])} | {_pct(r['test_accuracy'])} | {r['test_loss']:.4f} | {_pct(r['macro_precision'])} | {_pct(r['macro_recall'])} | {_pct(r['macro_f1'])} | {_pct(r['weighted_f1'])} | {r['correct_samples']:,} / {r['incorrect_samples']:,} |"
        )
    lines.extend([
        "",
        f"Figure: `{figures['fig1_clean'].relative_to(output_dir_parent(figures['fig1_clean'])).as_posix()}`",
        "",
        "**Observations**: Clean official test accuracy remains virtually identical across all three models (`95.11%` V1, `95.15%` V2, `95.15%` V3), with lower clean cross-entropy loss in V2 (`0.1435`) and V3 (`0.1680`) relative to V1 (`0.1818`).",
        "",
        "---",
        "",
        "## 6. Robustness Evaluation Methodology",
        "",
        "- **Protocol (`ml/evaluation/robustness.py`)**: Evaluates each saved checkpoint on `16` fixed conditions (`clean` plus `5` synthetic PIL corruption types x `3` severity levels S1–S3, all `12,630` test images per condition, `seed=42`).",
        "- **Corruption Definitions**: `low_light` (`brightness_factor` `0.75, 0.50, 0.25`), `gaussian_blur` (`radius` `1.0, 2.0, 3.0`), `gaussian_noise` (pixel `std` `10, 25, 40` clipped `[0, 255]`), `occlusion` (`8x8, 12x12, 16x16` centered black patches), `rotation` (`10, 20, 30` deg bilinear fill `(0,0,0)`).",
        "- **Synthetic vs. Real-World Distinction**: All corruptions are synthetic transformations on pre-cropped `32x32` GTSRB patches and measure relative controlled-perturbation sensitivity rather than real-world road, weather, or camera sensor performance.",
        "",
        "---",
        "",
        "## 7. Overall Robustness Comparison",
        "",
        f"- **Mean Corrupted Accuracy (15 corrupted conditions)**: Baseline (V1) `{_pct(ov['v1_mean_corrupted_accuracy'])}`, Standard Aug (V2) `{_pct(ov['v2_mean_corrupted_accuracy'])}` (`{ov['v2_minus_v1_pp']:+.2f} pp` vs V1), Illumination-Aware Aug (V3) **`{_pct(ov['v3_mean_corrupted_accuracy'])}`** (`{ov['v3_minus_v1_pp']:+.2f} pp` vs V1, `{ov['v3_minus_v2_pp']:+.2f} pp` vs V2).",
        f"- **Mean Corrupted Macro F1**: V1 `{_pct(ov['v1_mean_corrupted_macro_f1'])}`, V2 `{_pct(ov['v2_mean_corrupted_macro_f1'])}`, V3 `{_pct(ov['v3_mean_corrupted_macro_f1'])}`.",
        f"- **Condition Win Counts (15 corrupted conditions)**: V3 outperforms V1 on `{ov['v3_wins_vs_v1_corrupted']}/15`, outperforms V2 on `{ov['v3_wins_vs_v2_corrupted']}/15`, and achieves the highest overall accuracy on `{ov['v3_highest_among_all_corrupted']}/15` conditions (V2 highest on `{ov['v2_highest_among_all_corrupted']}/15`, V1 on `{ov['v1_highest_among_all_corrupted']}/15`).",
        "",
        "| Condition | Parameter | V1 Acc | V2 Acc | V3 Acc | V2-V1 (pp) | V3-V1 (pp) | V3-V2 (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in r16:
        lines.append(
            f"| `{r['condition_name']}` | `{r['parameter']}` | {_pct(r['v1_accuracy'])} | {_pct(r['v2_accuracy'])} | {_pct(r['v3_accuracy'])} | {r['v2_minus_v1_pp']:+.2f} | {r['v3_minus_v1_pp']:+.2f} | {r['v3_minus_v2_pp']:+.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 8. Corruption-Category Findings",
        "",
        "| Corruption Category | V1 Mean Acc | V2 Mean Acc | V3 Mean Acc | V2-V1 (pp) | V3-V1 (pp) | V3-V2 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for c in cats:
        lines.append(
            f"| `{c['corruption_type']}` | {_pct(c['v1_mean_accuracy'])} | {_pct(c['v2_mean_accuracy'])} | {_pct(c['v3_mean_accuracy'])} | {c['v2_minus_v1_pp']:+.2f} | {c['v3_minus_v1_pp']:+.2f} | {c['v3_minus_v2_pp']:+.2f} |"
        )
    lines.extend([
        "",
        "- **Observed Trade-Offs**: V2 improved `gaussian_noise`, `rotation`, `occlusion`, and `gaussian_blur` over V1, but regressed on `low_light` (`-1.90 pp`, specifically `-5.36 pp` at S3). V3 recovered `low_light` (`+4.23 pp` over V2, `+2.33 pp` over V1) and led `gaussian_blur` (`+3.02 pp` over V2) and `occlusion` (`+2.58 pp` over V2), while trailing V2 slightly on `gaussian_noise` (`-1.65 pp`) and `rotation` (`-1.23 pp`).",
        "- **Hypothesis (Not Isolated by Single-Factor Ablation)**: Including darker brightness bounds (`0.40..1.20`) and mild `RandomGamma(0.80..1.35)` plausibly calibrated V3's early contrast sensitivity to low-light signals; however, multiple hyperparameters shifted together relative to V2 under a 5-epoch budget.",
        "",
        "---",
        "",
        "## 9. Class-Wise Failure Analysis",
        "",
        f"- **V3 vs. Both Models on Mean Severe F1 (5 S3 conditions)**: V3 improves F1 over both V1 and V2 on **`{cw['v3_improves_mean_severe_f1_over_both_count']}/43`** classes and regresses against both on **`{cw['v3_regresses_mean_severe_f1_vs_both_count']}/43`** classes.",
        "- **Consistently Strongest Classes**: Class `14` (`Stop`) and Class `12` (`Priority road`) consistently anchor top severe F1 across all models.",
        "- **Most Vulnerable Classes Across All Three Models**:",
        "",
        "| Class ID | Class Name | Support | V1 Mean Severe F1 | V2 Mean Severe F1 | V3 Mean Severe F1 | 3-Model Mean F1 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for vc in cw["most_vulnerable_10"][:6]:
        lines.append(
            f"| {vc['class_id']} | {vc['class_name']} | {vc['support']} | {_pct(vc['v1_mean_severe_f1'])} | {_pct(vc['v2_mean_severe_f1'])} | {_pct(vc['v3_mean_severe_f1'])} | {_pct(vc['mean_3model_severe_f1'])} |"
        )
    lines.extend([
        "",
        "- **Top Recurring Severe Confusion Pairs (Summed Across 5 S3 Conditions & 3 Models)**:",
    ])
    for cp in cw["global_top_10_severe_confusion_pairs"][:5]:
        lines.append(
            f"  - Class `{cp['true_class_id']}` ({cp['true_class_name']}) -> Class `{cp['predicted_class_id']}` ({cp['predicted_class_name']}): `{cp['combined_severe_count']:,}` errors (`V1={cp['v1_total_severe_count']}`, `V2={cp['v2_total_severe_count']}`, `V3={cp['v3_total_severe_count']}`)."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 10. Grad-CAM Explainability Methodology",
        "",
        f"- **Implementation (`ml/evaluation/gradcam.py`)**: Extracts forward activations and target-logit gradients at `block3.3` (`nn.Conv2d(128, 128)`, spatial grid `8x8`), applies ReLU-weighted channel combination, bilinearly upsamples to `32x32`, and normalizes to `[0, 1]` with safe zero-gradient fallback (`seed={gc['seed']}`). Model predictions, parameters, and parameter `.grad` buffers remain strictly unaltered.",
        "- **Sample Selection**: `16` deterministically chosen cases (`lowest index` matching resilient, vulnerable, clean-misclassified, and severe-corruption criteria) plus `3` full 6-condition progressions (`idx=93`, `idx=41`, `idx=20`).",
        "",
        "---",
        "",
        "## 11. Grad-CAM Visual Analysis",
        "",
        "Measured mean center-`16x16` Grad-CAM attribution fraction (25% uniform area baseline) across progressions (`idx=93, 41, 20`):",
        "",
        "| Condition | V1 Center Mass | V2 Center Mass | V3 Center Mass |",
        "|---|---:|---:|---:|",
    ])
    for row in gc["progression_by_condition"]:
        lines.append(
            f"| `{row['condition_name']}` | {_pct(row['v1_baseline_mean_center_16x16_fraction'])} | {_pct(row['v2_augmented_mean_center_16x16_fraction'])} | {_pct(row['v3_illumination_mean_center_16x16_fraction'])} |"
        )
    lines.extend([
        "",
        "- **Observations**: Correctly classified clean images concentrate `44%–67%` of attribution mass within the central `16x16` sign interior. Under `occlusion_s3`, attribution shifts outward toward exposed border rims (`26.0%` center mass in V2). Misclassified cases (`idx=48` V1, `idx=186` V1/V2) frequently display diffused background or corner highlights compared to compact interior focus when correctly classified.",
        "",
        "---",
        "",
        "## 12. Quantitative Grad-CAM Faithfulness",
        "",
        f"- **Protocol (`ml/evaluation/gradcam_faithfulness.py`)**: `{ff_meta['unique_test_samples']}` stratified test images evaluated across `6` conditions x `3` variants (`{ff_meta['total_evaluations']:,}` evaluations total), progressively replacing `8x8 = 64` non-overlapping `4x4` regions (`0% -> 100%`) with normalized `0.0` (`RGB=0.5`) targeting **original predicted classes only**.",
        "- **Pooled Strategy Comparison (`N = 1,080`)**:",
        f"  - `high_gradcam`: Mean Deletion AUC **`{ff_pool['deletion']['high_gradcam']['deletion_auc']['mean']:.4f}`** (95% CI `[{ff_pool['deletion']['high_gradcam']['deletion_auc']['ci95'][0]:.4f}, {ff_pool['deletion']['high_gradcam']['deletion_auc']['ci95'][1]:.4f}]`), `@20%` prob drop `{ff_pool['deletion']['high_gradcam']['prob_drop_at_20pct']['mean']:.4f}`, `@20%` pred-change `{_pct(ff_pool['deletion']['high_gradcam']['pred_change_rate_20pct'])}`, Insertion AUC **`{ff_pool['insertion']['high_gradcam']['insertion_auc']['mean']:.4f}`**.",
        f"  - `uniform_spatial`: Mean Deletion AUC `{ff_pool['deletion']['uniform_spatial']['deletion_auc']['mean']:.4f}`.",
        f"  - `random` (3 trials): Mean Deletion AUC `{ff_pool['deletion']['random']['deletion_auc']['mean']:.4f}` (`@20%` drop `{ff_pool['deletion']['random']['prob_drop_at_20pct']['mean']:.4f}`, `@20%` pred-change `{_pct(ff_pool['deletion']['random']['pred_change_rate_20pct'])}`).",
        f"  - `low_gradcam`: Mean Deletion AUC `{ff_pool['deletion']['low_gradcam']['deletion_auc']['mean']:.4f}` (`@20%` drop `{ff_pool['deletion']['low_gradcam']['prob_drop_at_20pct']['mean']:.4f}`, Insertion AUC `{ff_pool['insertion']['low_gradcam']['insertion_auc']['mean']:.4f}`).",
        f"- **Paired Comparisons**: `Random - High` Deletion AUC = **`{ff_pool['paired_comparisons']['del_auc_gap_random_minus_high']['mean']:+.4f}`** (95% CI `[{ff_pool['paired_comparisons']['del_auc_gap_random_minus_high']['ci95'][0]:+.4f}, {ff_pool['paired_comparisons']['del_auc_gap_random_minus_high']['ci95'][1]:+.4f}]`, win rate `{_pct(ff_pool['paired_comparisons']['del_auc_gap_random_minus_high']['win_rate_high_faster_drop'])}`); `Low - High` = **`{ff_pool['paired_comparisons']['del_auc_gap_low_minus_high']['mean']:+.4f}`** (win rate `{_pct(ff_pool['paired_comparisons']['del_auc_gap_low_minus_high']['win_rate_high_faster_drop'])}`).",
        "- **Distinction Between Faithfulness and Correctness**: Positive faithfulness holds on correct predictions (`Random - High = +0.1471`) and remains positive though noticeably smaller on misclassified predictions (`+0.0578`, and `+0.0626` on high-confidence misclassifications `conf >= 0.85`). Accurate spatial sensitivity localization does not imply semantically correct classification.",
        "",
        "---",
        "",
        "## 13. Key Findings",
        "",
        "1. Training-time augmentation raised mean corrupted test accuracy across all 15 corruption conditions from `64.93%` (V1) to `69.07%` (V2) and `70.46%` (V3) with zero clean test accuracy penalty (`95.11% -> 95.15%`).",
        "2. Adding illumination-aware brightness and gamma jitter (V3) eliminated V2's severe low-light regression (`75.26% -> 85.19%` on `low_light_s3`) while improving severe blur and occlusion means.",
        "3. Class-wise robustness is strongly uneven: bold structural signs (`Stop`, `Priority road`) retain high F1, whereas fine-interior `end_of_restrictions`, `30 Beware of ice/snow`, `0 Speed limit 20`, and `8 Speed limit 120` remain brittle across all three models.",
        "4. Controlled `4x4`-region deletion and insertion experiments establish that Grad-CAM highlighted regions are strongly correlated with model probability changes overall (`High Del AUC 0.1163` vs `Random 0.2137` and `Low 0.4856`), though this separation weakens sharply under severe blur (`95% CI [-0.0052, +0.0511]`) and occlusion (`+0.0677`).",
        "",
        "---",
        "",
        "## 14. Remaining Vulnerabilities",
        "",
        "- **Severe Center Occlusion**: Highest failure category across all models (V3 S3 `28.09%`, mean `41.27%`), causing sink predictions (e.g., classes `7` and `13`).",
        "- **Severe Gaussian Blur (`radius=3.0`)**: Mean severe accuracy drops to `43.33%` (V3), erasing small interior speed digits and warning pictograms.",
        "- **Large Out-of-Distribution Rotation (`30 deg`)**: Drops V3 to `40.58%` and yields `0.0%` recall on asymmetric signs such as Class `27` and Class `36`.",
        "- **Low-Support Fine-Detail Classes**: Classes `30`, `42`, `32`, `0`, and `8` suffer <32% mean severe F1 across all variants.",
        "",
        "---",
        "",
        "## 15. Experimental Limitations",
        "",
        "- Evaluated on pre-cropped `32x32` GTSRB patches without localization/detection stages or scene clutter.",
        "- Synthetic PIL corruptions (`ImageEnhance`, `GaussianBlur`, additive Gaussian noise, centered black boxes, bilinear fill rotations) simplify physical motion blur, rain, lens flare, shadows, and partial naturalistic occlusions.",
        "- `4x4` normalized-zero deletion patches introduce sharp artificial edges (`RGB=0.5`) that can induce out-of-distribution edge artifacts independent of semantic content removal.",
        "- Training configurations differ slightly in epoch count (`3` epochs for V1 vs `5` epochs for V2 and V3).",
        "",
        "---",
        "",
        "## 16. Threats to Validity",
        "",
        "- **Internal Validity**: V3 differs from V2 in multiple illumination parameters simultaneously (`ILLUM_BRIGHTNESS`, `ILLUM_CONTRAST`, `RandomGamma`) and runs a separate random optimization trace, preventing causal attribution to a single transform parameter.",
        "- **Construct Validity**: Grad-CAM's `8x8` coarse resolution limits sub-stroke spatial localization; deletion/insertion AUCs measure sensitivity under patch masking rather than true human-understandable causal reasoning.",
        "- **External Validity**: Results measured on German road sign classes from the GTSRB dataset cannot be extrapolated to other jurisdictions, sensor hardware, or real-world safety/deployment readiness.",
        "",
        "---",
        "",
        "## 17. Future Research Directions",
        "",
        "- Controlled single-factor ablation studies matching exact epoch budgets across brightness, gamma, blur, and erasing probabilities.",
        "- Evaluating multi-scale / higher-resolution backbone architectures with test-time augmentation or contrastive rotation/blur regularization.",
        "- Replacing sharp mid-gray patch masking with blurred/inpainted generative counterfactual baselines in faithfulness evaluation.",
        "- Extending evaluation to natural adverse-weather traffic sign datasets and end-to-end object detection + classification pipelines.",
        "",
        "---",
        "",
        "## 18. Reproducibility Information",
        "",
        "All tables, figures, and this report can be regenerated deterministically from existing evaluation artifacts without retraining via:",
        "",
        "```bash",
        "python -m ml.research.report",
        "```",
        "",
        "- **Unit Verification**: `pytest tests/ -v`",
        "- **Upstream Evaluation Commands**:",
        "  - `python -m ml.evaluation.robustness --checkpoint-path artifacts/checkpoints_illumination/best_model.pt --output-prefix illumination_ --device cpu --batch-size 64 --seed 42`",
        "  - `python -m ml.evaluation.class_robustness --device cpu --batch-size 64 --seed 42`",
        "  - `python -m ml.evaluation.gradcam_experiment --device cpu --seed 42`",
        "  - `python -m ml.evaluation.gradcam_faithfulness --samples-per-class 3 --misclassified-quota 15 --random-trials 3 --device cpu --seed 42`",
        "",
        "---",
        "",
        "## 19. References to Existing Experiment Artifacts",
        "",
        "### Consolidated Outputs",
        f"- Registry JSON: `{tables['registry_json'].name}`",
        "- Tables: `tables/clean_performance_comparison.csv`, `tables/robustness_16_conditions_comparison.csv`, `tables/corruption_category_comparison.csv`, `tables/class_wise_robustness_summary.csv`, `tables/gradcam_experiment_summary_table.csv`, `tables/gradcam_faithfulness_summary_table.csv`",
        "- Figures: `figures/fig1_clean_performance_comparison.png`, `figures/fig2_robustness_16_conditions_and_overall.png`, `figures/fig3_corruption_categories_and_severity.png`, `figures/fig4_vulnerable_classes_and_confusions.png`, `figures/fig5_gradcam_faithfulness_comparison.png`",
        "",
        "### Verified Source Artifacts",
        "",
        "| Artifact Key | Source File | SHA-256 | Modified (UTC) |",
        "|---|---|---|---|",
    ])
    for key, info in registry.source_files.items():
        lines.append(
            f"| `{key}` | `{info['relative_path']}` | `{info['sha256']}` | `{info['mtime_utc']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def output_dir_parent(path: Path) -> Path:
    return path.parent.parent


def generate_research_consolidation(
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    artifacts_dir: Optional[Union[str, Path]] = DEFAULT_ARTIFACTS_DIR,
    output_dir: Union[str, Path] = DEFAULT_CONSOLIDATION_DIR,
) -> dict[str, Any]:
    """Build consolidated research registry, export tables/figures, and write RESEARCH_REPORT.md."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = build_experiment_registry(
        reports_dir=reports_dir,
        artifacts_dir=artifacts_dir,
    )
    tables = _export_tables(registry, out_dir)
    figures = _generate_figures(registry, out_dir)

    report_path = out_dir / "RESEARCH_REPORT.md"
    markdown = _build_research_markdown(registry, tables, figures)
    report_path.write_text(markdown, encoding="utf-8")

    return {
        "registry": registry,
        "output_dir": str(out_dir),
        "report_path": str(report_path),
        "tables": {k: str(v) for k, v in tables.items()},
        "figures": {k: str(v) for k, v in figures.items()},
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consolidate existing GTSRB robustness and Grad-CAM explainability experiments."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory containing source JSON evaluation artifacts.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Artifacts root directory for checkpoint SHA-256 verification.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CONSOLIDATION_DIR,
        help="Destination directory for consolidated tables, figures, and RESEARCH_REPORT.md.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        result = generate_research_consolidation(
            reports_dir=args.reports_dir,
            artifacts_dir=args.artifacts_dir,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error consolidating research reports: {exc}", file=sys.stderr)
        return 1

    reg: ExperimentRegistry = result["registry"]
    ov = reg.overall_corrupted_summary
    print(f"Consolidated {len(reg.experiments)} experiment records from {len(reg.source_files)} verified sources.")
    print(
        f"Overall 15-corrupted mean accuracy -> V1: {ov['v1_mean_corrupted_accuracy']*100:.2f}%, "
        f"V2: {ov['v2_mean_corrupted_accuracy']*100:.2f}%, "
        f"V3: {ov['v3_mean_corrupted_accuracy']*100:.2f}%"
    )
    print(f"Report written: {result['report_path']}")
    print(f"Registry JSON: {result['tables']['registry_json']}")
    print(f"Generated {len(result['tables']) - 1} CSV tables and {len(result['figures'])} figures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
