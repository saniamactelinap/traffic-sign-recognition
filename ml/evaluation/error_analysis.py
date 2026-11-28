"""Error analysis and diagnostic visualization for official GTSRB test predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ml.data.analysis import get_class_distribution
from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset, get_train_dataset

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR: Path = PROJECT_ROOT / "artifacts" / "reports"

# Visual/semantic sign groupings in GTSRB for pattern aggregation.
SIGN_CATEGORIES: dict[str, set[int]] = {
    "speed_limits": {0, 1, 2, 3, 4, 5, 7, 8},
    "prohibitory_and_passing": {9, 10, 15, 16, 17},
    "end_of_restrictions": {6, 32, 41, 42},
    "priority_yield_stop": {11, 12, 13, 14},
    "warning_triangles": set(range(18, 32)),
    "mandatory_directions": set(range(33, 41)),
}

CLASS_TO_CATEGORY: dict[int, str] = {
    class_id: category
    for category, ids in SIGN_CATEGORIES.items()
    for class_id in ids
}


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling for Spearman correlation."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _pearson_corr(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Compute Pearson correlation safely, returning None for constant/short inputs."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if len(arr_x) < 2 or np.std(arr_x) == 0.0 or np.std(arr_y) == 0.0:
        return None
    return float(np.corrcoef(arr_x, arr_y)[0, 1])


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Compute Spearman rank correlation safely without external dependencies."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if len(arr_x) < 2:
        return None
    return _pearson_corr(_average_ranks(arr_x), _average_ranks(arr_y))


def load_evaluation_artifacts(
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load existing official test metrics, classification report, and misclassifications."""
    base_dir = Path(reports_dir).expanduser().resolve()
    metrics_path = base_dir / "test_metrics.json"
    report_path = base_dir / "test_classification_report.csv"
    misclassified_path = base_dir / "misclassified_samples.csv"

    for path in (metrics_path, report_path, misclassified_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation artifact not found: '{path}'.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    report_rows: list[dict[str, Any]] = []
    with report_path.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            report_rows.append(
                {
                    "class_id": int(row["class_id"]),
                    "class_name": row["class_name"],
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1_score": float(row["f1_score"]),
                    "accuracy": float(row["accuracy"]),
                    "support": int(row["support"]),
                    "correct": int(row["correct"]),
                    "error_count": int(row["support"]) - int(row["correct"]),
                }
            )

    misclassified_rows: list[dict[str, Any]] = []
    with misclassified_path.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            misclassified_rows.append(
                {
                    "sample_index": int(row["sample_index"]),
                    "true_class_id": int(row["true_class_id"]),
                    "true_class_name": row["true_class_name"],
                    "predicted_class_id": int(row["predicted_class_id"]),
                    "predicted_class_name": row["predicted_class_name"],
                    "confidence": float(row["confidence"]),
                    "true_class_confidence": float(row["true_class_confidence"]),
                }
            )

    return metrics, report_rows, misclassified_rows


def _cross_check_artifacts(
    metrics: Mapping[str, Any],
    report_rows: Sequence[Mapping[str, Any]],
    misclassified_rows: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Verify consistency across test_metrics.json, CSV report, and misclassified CSV."""
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    if cm.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(
            f"Expected {NUM_CLASSES}x{NUM_CLASSES} confusion matrix, got {cm.shape}."
        )

    if len(report_rows) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} class rows in classification report, got {len(report_rows)}."
        )

    for row in report_rows:
        cid = row["class_id"]
        if int(cm[cid].sum()) != row["support"]:
            raise ValueError(
                f"Support mismatch for class {cid}: CM={cm[cid].sum()}, CSV={row['support']}."
            )
        if int(cm[cid, cid]) != row["correct"]:
            raise ValueError(
                f"Correct-count mismatch for class {cid}: CM={cm[cid, cid]}, CSV={row['correct']}."
            )

    total_errors_cm = int(cm.sum() - np.trace(cm))
    if total_errors_cm != len(misclassified_rows):
        raise ValueError(
            f"Misclassified sample count mismatch: CM off-diagonal={total_errors_cm}, "
            f"CSV={len(misclassified_rows)}."
        )

    pair_counts_csv = Counter(
        (row["true_class_id"], row["predicted_class_id"])
        for row in misclassified_rows
    )
    for true_id in range(NUM_CLASSES):
        for pred_id in range(NUM_CLASSES):
            if true_id == pred_id:
                continue
            if int(cm[true_id, pred_id]) != pair_counts_csv.get((true_id, pred_id), 0):
                raise ValueError(
                    f"Confusion pair mismatch for ({true_id} -> {pred_id}): "
                    f"CM={cm[true_id, pred_id]}, CSV={pair_counts_csv.get((true_id, pred_id), 0)}."
                )

    return cm


def _analyze_confusion_pairs(
    cm: np.ndarray,
    total_errors: int,
) -> list[dict[str, Any]]:
    """Extract all non-zero off-diagonal confusion pairs sorted by count descending."""
    pairs: list[dict[str, Any]] = []
    for true_id in range(cm.shape[0]):
        true_errors = int(cm[true_id].sum() - cm[true_id, true_id])
        for pred_id in range(cm.shape[1]):
            if true_id == pred_id:
                continue
            count = int(cm[true_id, pred_id])
            if count <= 0:
                continue
            pairs.append(
                {
                    "true_class_id": true_id,
                    "true_class_name": get_class_name(true_id),
                    "predicted_class_id": pred_id,
                    "predicted_class_name": get_class_name(pred_id),
                    "count": count,
                    "reverse_count": int(cm[pred_id, true_id]),
                    "share_of_true_class_errors": (
                        count / true_errors if true_errors > 0 else 0.0
                    ),
                    "share_of_all_errors": (
                        count / total_errors if total_errors > 0 else 0.0
                    ),
                    "same_visual_category": (
                        CLASS_TO_CATEGORY.get(true_id) == CLASS_TO_CATEGORY.get(pred_id)
                    ),
                    "true_category": CLASS_TO_CATEGORY.get(true_id, "other"),
                    "predicted_category": CLASS_TO_CATEGORY.get(pred_id, "other"),
                }
            )

    pairs.sort(key=lambda item: (-item["count"], item["true_class_id"], item["predicted_class_id"]))
    return pairs


def _analyze_imbalance(
    enriched_classes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute observed associations between training class frequency and test errors."""
    with_train = [row for row in enriched_classes if row.get("train_sample_count") is not None]
    if not with_train:
        return {"available": False}

    train_counts = [float(row["train_sample_count"]) for row in with_train]
    recalls = [float(row["recall"]) for row in with_train]
    f1s = [float(row["f1_score"]) for row in with_train]
    error_rates = [1.0 - float(row["recall"]) for row in with_train]

    low_support = [row for row in with_train if row["train_sample_count"] <= 300]
    high_support = [row for row in with_train if row["train_sample_count"] >= 900]

    return {
        "available": True,
        "pearson_train_count_vs_recall": _pearson_corr(train_counts, recalls),
        "spearman_train_count_vs_recall": _spearman_corr(train_counts, recalls),
        "pearson_train_count_vs_f1": _pearson_corr(train_counts, f1s),
        "spearman_train_count_vs_f1": _spearman_corr(train_counts, f1s),
        "pearson_train_count_vs_error_rate": _pearson_corr(train_counts, error_rates),
        "low_support_threshold": 300,
        "low_support_class_count": len(low_support),
        "low_support_mean_recall": (
            float(np.mean([r["recall"] for r in low_support])) if low_support else None
        ),
        "low_support_mean_f1": (
            float(np.mean([r["f1_score"] for r in low_support])) if low_support else None
        ),
        "high_support_threshold": 900,
        "high_support_class_count": len(high_support),
        "high_support_mean_recall": (
            float(np.mean([r["recall"] for r in high_support])) if high_support else None
        ),
        "high_support_mean_f1": (
            float(np.mean([r["f1_score"] for r in high_support])) if high_support else None
        ),
        "note": (
            "Observed correlations and group averages reflect associations in this "
            "3-epoch baseline run; visual similarity and short training duration may "
            "also contribute alongside class frequency."
        ),
    }


def _analyze_category_patterns(
    cm: np.ndarray,
    confusion_pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize errors within vs across visual/semantic GTSRB sign categories."""
    total_errors = int(cm.sum() - np.trace(cm))
    within_category_errors = sum(
        pair["count"] for pair in confusion_pairs if pair["same_visual_category"]
    )
    cross_category_errors = total_errors - within_category_errors

    by_category_pair: dict[str, int] = defaultdict(int)
    for pair in confusion_pairs:
        key = f"{pair['true_category']} -> {pair['predicted_category']}"
        by_category_pair[key] += pair["count"]

    top_category_transitions = [
        {"transition": key, "count": count, "share_of_all_errors": count / total_errors}
        for key, count in sorted(by_category_pair.items(), key=lambda x: (-x[1], x[0]))[:10]
    ]

    return {
        "total_errors": total_errors,
        "within_same_category_errors": within_category_errors,
        "within_same_category_share": (
            within_category_errors / total_errors if total_errors > 0 else 0.0
        ),
        "cross_category_errors": cross_category_errors,
        "cross_category_share": (
            cross_category_errors / total_errors if total_errors > 0 else 0.0
        ),
        "top_category_transitions": top_category_transitions,
    }


def _plot_class_accuracy(
    enriched_classes: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot per-class test recall/accuracy sorted ascending so weakest classes stand out."""
    ordered = sorted(
        enriched_classes,
        key=lambda row: (row["recall"], row["f1_score"], row["class_id"]),
    )
    labels = [f"{row['class_id']}: {row['class_name']}" for row in ordered]
    recalls = [row["recall"] * 100.0 for row in ordered]
    errors = [row["error_count"] for row in ordered]
    supports = [row["support"] for row in ordered]
    colors = [
        "#dc2626" if val < 85.0 else ("#f59e0b" if val < 95.0 else "#2563eb")
        for val in recalls
    ]

    fig, ax = plt.subplots(figsize=(13, 12))
    try:
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, recalls, color=colors, edgecolor="#1e293b", linewidth=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 113.0)
        ax.set_xlabel("Official Test Recall / Class Accuracy (%)", fontsize=11)
        ax.set_title(
            "Baseline CNN Per-Class Test Accuracy Across All 43 GTSRB Classes",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)

        for bar, rec, err, sup in zip(bars, recalls, errors, supports):
            ax.text(
                bar.get_width() + 0.8,
                bar.get_y() + bar.get_height() / 2.0,
                f"{rec:.1f}% ({err}/{sup} err)",
                va="center",
                fontsize=7.5,
            )

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _plot_top_confusion_pairs(
    confusion_pairs: Sequence[Mapping[str, Any]],
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Plot the top-N most frequent (True -> Predicted) misclassification pairs."""
    top_pairs = list(confusion_pairs[:top_n])
    labels = [
        f"{p['true_class_id']}: {p['true_class_name']}  →  "
        f"{p['predicted_class_id']}: {p['predicted_class_name']}"
        for p in top_pairs
    ]
    counts = [p["count"] for p in top_pairs]
    shares = [p["share_of_all_errors"] * 100.0 for p in top_pairs]
    colors = ["#7c3aed" if p["same_visual_category"] else "#e11d48" for p in top_pairs]

    fig, ax = plt.subplots(figsize=(14, 7.5))
    try:
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, counts, color=colors, edgecolor="#1e293b", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        max_count = max(counts, default=1)
        ax.set_xlim(0, max_count * 1.24)
        ax.set_xlabel("Misclassified Test Samples", fontsize=11)
        ax.set_title(
            f"Top {len(top_pairs)} Most Frequent Misclassification Pairs "
            "(Purple = Same Visual Category, Red = Cross-Category)",
            fontsize=12.5,
            fontweight="bold",
            pad=12,
        )
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)

        for bar, cnt, share in zip(bars, counts, shares):
            ax.text(
                bar.get_width() + max_count * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt} ({share:.1f}%)",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _select_representative_misclassifications(
    misclassified_rows: Sequence[Mapping[str, Any]],
    top_pairs: Sequence[Mapping[str, Any]],
    num_samples: int = 16,
) -> list[dict[str, Any]]:
    """Select genuine representative misclassifications across top confusion pairs."""
    by_pair: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in misclassified_rows:
        by_pair[(row["true_class_id"], row["predicted_class_id"])].append(dict(row))

    for items in by_pair.values():
        items.sort(key=lambda r: (-r["confidence"], r["sample_index"]))

    selected: list[dict[str, Any]] = []
    seen_indices: set[int] = set()

    # First pass: one representative sample per top confusion pair.
    for pair in top_pairs:
        key = (pair["true_class_id"], pair["predicted_class_id"])
        candidates = by_pair.get(key, [])
        if candidates:
            chosen = candidates[0]
            selected.append(chosen)
            seen_indices.add(chosen["sample_index"])
            if len(selected) == num_samples:
                return selected

    # Second pass: fill remaining slots from highest-confidence remaining errors.
    remaining = sorted(
        (dict(r) for r in misclassified_rows if r["sample_index"] not in seen_indices),
        key=lambda r: (-r["confidence"], r["sample_index"]),
    )
    for row in remaining:
        selected.append(row)
        if len(selected) == num_samples:
            break

    return selected


def _plot_misclassified_samples_grid(
    selected_samples: Sequence[Mapping[str, Any]],
    root: Optional[Union[str, Path]],
    output_path: Path,
    cols: int = 4,
) -> Path:
    """Plot genuine misclassified GTSRB test images with true/predicted labels and confidence."""
    if not selected_samples:
        raise ValueError("No misclassified samples available to plot.")

    test_dataset = get_test_dataset(root=root, transform=None, download=False)
    count = len(selected_samples)
    actual_cols = min(cols, count)
    rows = math.ceil(count / actual_cols)

    fig, axes = plt.subplots(
        rows,
        actual_cols,
        figsize=(actual_cols * 3.5, rows * 3.9 + 0.8),
        squeeze=False,
    )
    try:
        flat_axes = axes.ravel()
        for plot_idx, record in enumerate(selected_samples):
            ax = flat_axes[plot_idx]
            sample_idx = int(record["sample_index"])
            image, actual_label = test_dataset[sample_idx]
            try:
                if int(actual_label) != int(record["true_class_id"]):
                    raise ValueError(
                        f"Dataset label mismatch at test index {sample_idx}: "
                        f"dataset={actual_label}, CSV={record['true_class_id']}."
                    )
                img_arr = np.asarray(image)
            finally:
                if hasattr(image, "close") and callable(image.close):
                    image.close()

            true_txt = textwrap.fill(
                f"True {record['true_class_id']}: {record['true_class_name']}",
                width=26,
            )
            pred_txt = textwrap.fill(
                f"Pred {record['predicted_class_id']}: {record['predicted_class_name']}",
                width=26,
            )
            ax.imshow(img_arr)
            ax.set_title(
                f"{true_txt}\n{pred_txt}\nConf: {record['confidence'] * 100:.1f}% (idx {sample_idx})",
                fontsize=8,
                pad=6,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        for unused_idx in range(count, len(flat_axes)):
            flat_axes[unused_idx].axis("off")

        fig.suptitle(
            "Representative Misclassified Official GTSRB Test Samples (Baseline CNN)",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.4)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def run_error_analysis(
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    root: Optional[Union[str, Path]] = None,
    top_n: int = 10,
    grid_samples: int = 16,
) -> dict[str, Any]:
    """Perform error analysis on official test artifacts and generate diagnostic reports."""
    target_dir = Path(reports_dir).expanduser().resolve()
    metrics, report_rows, misclassified_rows = load_evaluation_artifacts(target_dir)
    cm = _cross_check_artifacts(metrics, report_rows, misclassified_rows)

    try:
        train_ds = get_train_dataset(root=root, download=False)
        train_dist = get_class_distribution(train_ds, num_classes=NUM_CLASSES, include_missing=True)
    except FileNotFoundError:
        train_dist = {}

    predicted_totals = cm.sum(axis=0)
    enriched_classes: list[dict[str, Any]] = []
    for row in report_rows:
        cid = row["class_id"]
        pred_total = int(predicted_totals[cid])
        enriched_classes.append(
            {
                **row,
                "predicted_total": pred_total,
                "prediction_bias": pred_total - row["support"],
                "train_sample_count": train_dist.get(cid),
                "category": CLASS_TO_CATEGORY.get(cid, "other"),
            }
        )

    total_errors = len(misclassified_rows)
    confusion_pairs = _analyze_confusion_pairs(cm, total_errors=total_errors)

    worst_by_recall = sorted(
        enriched_classes, key=lambda r: (r["recall"], r["f1_score"], r["class_id"])
    )
    worst_by_f1 = sorted(
        enriched_classes, key=lambda r: (r["f1_score"], r["recall"], r["class_id"])
    )
    most_errors = sorted(
        enriched_classes, key=lambda r: (-r["error_count"], r["recall"], r["class_id"])
    )

    over_predicted = sorted(
        enriched_classes, key=lambda r: (-r["prediction_bias"], r["class_id"])
    )[:top_n]
    under_predicted = sorted(
        enriched_classes, key=lambda r: (r["prediction_bias"], r["class_id"])
    )[:top_n]

    confidences = [r["confidence"] for r in misclassified_rows]
    high_conf_80 = sum(1 for c in confidences if c >= 0.80)
    high_conf_90 = sum(1 for c in confidences if c >= 0.90)

    selected_grid = _select_representative_misclassifications(
        misclassified_rows, confusion_pairs, num_samples=grid_samples
    )

    summary_json_path = target_dir / "error_analysis_summary.json"
    worst_csv_path = target_dir / "worst_performing_classes.csv"
    pairs_csv_path = target_dir / "top_confusion_pairs.csv"
    class_acc_png_path = target_dir / "class_accuracy.png"
    pairs_png_path = target_dir / "top_confusion_pairs.png"
    grid_png_path = target_dir / "misclassified_samples_grid.png"

    summary: dict[str, Any] = {
        "overview": {
            "total_samples": int(metrics["num_samples"]),
            "correct_samples": int(metrics["correct_samples"]),
            "incorrect_samples": int(metrics["incorrect_samples"]),
            "test_accuracy": float(metrics["test_accuracy"]),
            "test_loss": float(metrics["test_loss"]),
            "macro_f1": float(metrics["macro_avg"]["f1_score"]),
            "weighted_f1": float(metrics["weighted_avg"]["f1_score"]),
            "misclassified_mean_confidence": (
                float(np.mean(confidences)) if confidences else None
            ),
            "misclassified_median_confidence": (
                float(np.median(confidences)) if confidences else None
            ),
            "high_confidence_errors_ge_0_80": high_conf_80,
            "high_confidence_errors_ge_0_90": high_conf_90,
        },
        "worst_classes_by_recall": worst_by_recall[:top_n],
        "worst_classes_by_f1": worst_by_f1[:top_n],
        "classes_with_most_errors": most_errors[:top_n],
        "top_confusion_pairs": confusion_pairs[:15],
        "true_vs_predicted_patterns": {
            "most_over_predicted_classes": over_predicted,
            "most_under_predicted_classes": under_predicted,
        },
        "imbalance_analysis": _analyze_imbalance(enriched_classes),
        "category_pattern_observations": _analyze_category_patterns(cm, confusion_pairs),
        "representative_grid_sample_indices": [
            int(r["sample_index"]) for r in selected_grid
        ],
    }

    with summary_json_path.open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, allow_nan=False)
        fp.write("\n")

    worst_fields = [
        "class_id",
        "class_name",
        "category",
        "support",
        "correct",
        "error_count",
        "predicted_total",
        "prediction_bias",
        "recall",
        "precision",
        "f1_score",
        "accuracy",
        "train_sample_count",
    ]
    with worst_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=worst_fields)
        writer.writeheader()
        for row in worst_by_recall:
            writer.writerow({field: row[field] for field in worst_fields})

    pair_fields = [
        "true_class_id",
        "true_class_name",
        "predicted_class_id",
        "predicted_class_name",
        "count",
        "reverse_count",
        "share_of_true_class_errors",
        "share_of_all_errors",
        "same_visual_category",
        "true_category",
        "predicted_category",
    ]
    with pairs_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=pair_fields)
        writer.writeheader()
        for pair in confusion_pairs:
            writer.writerow({field: pair[field] for field in pair_fields})

    _plot_class_accuracy(enriched_classes, output_path=class_acc_png_path)
    _plot_top_confusion_pairs(confusion_pairs, output_path=pairs_png_path, top_n=15)
    _plot_misclassified_samples_grid(
        selected_samples=selected_grid,
        root=root,
        output_path=grid_png_path,
        cols=4,
    )

    summary["artifacts"] = {
        "error_analysis_summary_json": str(summary_json_path),
        "worst_performing_classes_csv": str(worst_csv_path),
        "top_confusion_pairs_csv": str(pairs_csv_path),
        "class_accuracy_png": str(class_acc_png_path),
        "top_confusion_pairs_png": str(pairs_png_path),
        "misclassified_samples_grid_png": str(grid_png_path),
    }
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for baseline error analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze baseline CNN misclassifications on official GTSRB test outputs."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help=f"Directory containing evaluation reports (default: {DEFAULT_REPORTS_DIR}).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional raw dataset root directory (defaults to data/raw).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top/worst classes to highlight in summary JSON (default: 10).",
    )
    parser.add_argument(
        "--grid-samples",
        type=int,
        default=16,
        help="Number of genuine misclassified images to show in the grid (default: 16).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for baseline CNN error analysis."""
    args = parse_args(argv)
    try:
        summary = run_error_analysis(
            reports_dir=args.reports_dir,
            root=args.root,
            top_n=args.top_n,
            grid_samples=args.grid_samples,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ov = summary["overview"]
    cat = summary["category_pattern_observations"]
    print("Baseline Error Analysis Complete")
    print("=" * 45)
    print(f"Incorrect samples   : {ov['incorrect_samples']} / {ov['total_samples']}")
    print(
        f"Mean/Median err conf: {ov['misclassified_mean_confidence']:.4f} / "
        f"{ov['misclassified_median_confidence']:.4f}"
    )
    print(
        f"Within-category err : {cat['within_same_category_errors']} / "
        f"{cat['total_errors']} ({cat['within_same_category_share'] * 100:.2f}%)"
    )
    print("Generated error analysis artifacts:")
    for name, path in summary["artifacts"].items():
        print(f"  {name}: {path}")
    return 0


__all__ = [
    "DEFAULT_REPORTS_DIR",
    "load_evaluation_artifacts",
    "run_error_analysis",
]


if __name__ == "__main__":
    raise SystemExit(main())
