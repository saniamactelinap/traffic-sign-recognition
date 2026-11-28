"""Official GTSRB test-split evaluation and reporting utilities."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.models.cnn import DEFAULT_DROPOUT_RATE, TrafficSignCNN
from ml.preprocessing.transforms import get_eval_transforms
from ml.training.engine import select_device

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_PATH: Path = PROJECT_ROOT / "artifacts" / "checkpoints" / "best_model.pt"
DEFAULT_REPORTS_DIR: Path = PROJECT_ROOT / "artifacts" / "reports"


def load_checkpoint_model(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    device: Optional[Union[str, torch.device]] = "cpu",
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
) -> Tuple[TrafficSignCNN, dict[str, Any], torch.device]:
    """Load a trained ``TrafficSignCNN`` checkpoint strictly in evaluation mode.

    Args:
        checkpoint_path: Path to the saved ``.pt`` state-dict checkpoint.
        device: Target execution device (defaults to ``"cpu"``).
        num_classes: Number of output classes (defaults to ``43``).
        dropout_rate: Dropout rate used to reconstruct ``TrafficSignCNN``.

    Returns:
        Tuple ``(model, checkpoint_metadata, resolved_device)``.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        ValueError: If checkpoint payload or ``device`` is invalid.
    """
    resolved_path = Path(checkpoint_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at '{resolved_path}'.")

    resolved_device = select_device(device)
    checkpoint = torch.load(
        resolved_path,
        map_location=resolved_device,
        weights_only=True,
    )
    if not isinstance(checkpoint, Mapping) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint format at '{resolved_path}': "
            "expected a dictionary containing 'model_state_dict'."
        )

    model = TrafficSignCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(resolved_device)
    model.eval()

    metadata = {
        "checkpoint_path": str(resolved_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_best_val_loss": checkpoint.get("best_val_loss"),
        "checkpoint_val_accuracy": checkpoint.get("val_accuracy"),
    }
    return model, metadata, resolved_device


def evaluate_on_dataloader(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Run inference on an evaluation DataLoader and compute classification metrics.

    Uses ``model.eval()`` and ``torch.inference_mode()`` without mutating weights.
    """
    if len(dataloader) == 0:
        raise ValueError("Evaluation DataLoader is empty (0 batches).")

    model.eval()
    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confidences: list[float] = []
    all_true_confidences: list[float] = []

    running_loss = 0.0
    total_samples = 0

    start_time = time.perf_counter()
    with torch.inference_mode():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)

            logits = model(images)
            loss = criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            confidences, preds = probs.max(dim=1)
            true_confidences = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

            batch_size = int(targets.size(0))
            running_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_targets.extend(int(x) for x in targets.detach().cpu().tolist())
            all_preds.extend(int(x) for x in preds.detach().cpu().tolist())
            all_confidences.extend(float(x) for x in confidences.detach().cpu().tolist())
            all_true_confidences.extend(
                float(x) for x in true_confidences.detach().cpu().tolist()
            )
    total_inference_seconds = time.perf_counter() - start_time

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader yielded 0 samples.")

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    labels = list(range(num_classes))

    test_loss = running_loss / total_samples
    test_accuracy = float(accuracy_score(y_true, y_pred))
    correct_samples = int(np.sum(y_true == y_pred))
    incorrect_samples = int(total_samples - correct_samples)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if cm.shape != (num_classes, num_classes):
        raise RuntimeError(
            f"Unexpected confusion matrix shape {cm.shape}; expected {(num_classes, num_classes)}."
        )

    per_class_metrics: list[dict[str, Any]] = []
    for class_id in labels:
        support = int(per_support[class_id])
        correct_cls = int(cm[class_id, class_id])
        cls_acc = (correct_cls / support) if support > 0 else 0.0
        per_class_metrics.append(
            {
                "class_id": class_id,
                "class_name": get_class_name(class_id)
                if num_classes == NUM_CLASSES
                else f"Class {class_id}",
                "support": support,
                "correct": correct_cls,
                "accuracy": float(cls_acc),
                "precision": float(per_p[class_id]),
                "recall": float(per_r[class_id]),
                "f1_score": float(per_f1[class_id]),
            }
        )

    misclassified_samples: list[dict[str, Any]] = []
    for idx, (true_id, pred_id, conf, true_conf) in enumerate(
        zip(all_targets, all_preds, all_confidences, all_true_confidences)
    ):
        if true_id != pred_id:
            misclassified_samples.append(
                {
                    "sample_index": idx,
                    "true_class_id": true_id,
                    "true_class_name": get_class_name(true_id)
                    if num_classes == NUM_CLASSES
                    else f"Class {true_id}",
                    "predicted_class_id": pred_id,
                    "predicted_class_name": get_class_name(pred_id)
                    if num_classes == NUM_CLASSES
                    else f"Class {pred_id}",
                    "confidence": float(conf),
                    "true_class_confidence": float(true_conf),
                }
            )

    avg_inference_seconds = total_inference_seconds / total_samples
    return {
        "split": "test",
        "num_samples": total_samples,
        "num_classes": num_classes,
        "correct_samples": correct_samples,
        "incorrect_samples": incorrect_samples,
        "test_accuracy": test_accuracy,
        "test_loss": float(test_loss),
        "macro_avg": {
            "precision": float(macro_p),
            "recall": float(macro_r),
            "f1_score": float(macro_f1),
        },
        "weighted_avg": {
            "precision": float(weighted_p),
            "recall": float(weighted_r),
            "f1_score": float(weighted_f1),
        },
        "timing": {
            "total_inference_seconds": float(total_inference_seconds),
            "avg_inference_time_seconds": float(avg_inference_seconds),
            "avg_inference_time_ms": float(avg_inference_seconds * 1000.0),
        },
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "misclassified_samples": misclassified_samples,
    }


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    test_accuracy: float,
    num_samples: int,
    output_path: Path,
) -> Path:
    """Save a readable 43x43 row-normalized confusion matrix heatmap."""
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized_cm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )

    num_classes = cm.shape[0]
    ticks = np.arange(num_classes)

    fig, ax = plt.subplots(figsize=(14, 12))
    try:
        im = ax.imshow(normalized_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Per-Class Recall (Row-Normalized)", fontsize=10)

        ax.set_title(
            f"GTSRB Official Test Confusion Matrix (43x43) — "
            f"Accuracy: {test_accuracy * 100:.2f}% (N={num_samples})",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Predicted Class ID", fontsize=11, labelpad=8)
        ax.set_ylabel("True Class ID", fontsize=11, labelpad=8)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([str(i) for i in ticks], fontsize=7, rotation=90)
        ax.set_yticklabels([str(i) for i in ticks], fontsize=7)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _save_metrics_summary_plot(
    metrics: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Save a summary plot of aggregate test metrics and per-class F1 scores."""
    macro = metrics["macro_avg"]
    weighted = metrics["weighted_avg"]
    per_class = metrics["per_class_metrics"]

    summary_labels = [
        "Accuracy",
        "Macro\nPrecision",
        "Macro\nRecall",
        "Macro\nF1",
        "Weighted\nPrecision",
        "Weighted\nRecall",
        "Weighted\nF1",
    ]
    summary_values = [
        metrics["test_accuracy"],
        macro["precision"],
        macro["recall"],
        macro["f1_score"],
        weighted["precision"],
        weighted["recall"],
        weighted["f1_score"],
    ]

    class_ids = [row["class_id"] for row in per_class]
    class_f1s = [row["f1_score"] for row in per_class]

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(15, 9), gridspec_kw={"height_ratios": [1.0, 1.3]}
    )
    try:
        bars = ax_top.bar(
            summary_labels,
            summary_values,
            color=["#2563eb", "#0891b2", "#0891b2", "#0891b2", "#16a34a", "#16a34a", "#16a34a"],
            edgecolor="#1e293b",
            linewidth=0.6,
            width=0.55,
        )
        ax_top.set_ylim(0.0, 1.08)
        ax_top.set_ylabel("Score", fontsize=10)
        ax_top.set_title(
            f"Official GTSRB Test Metrics Summary (Test Loss: {metrics['test_loss']:.4f}, "
            f"Correct: {metrics['correct_samples']}/{metrics['num_samples']})",
            fontsize=12,
            fontweight="bold",
        )
        ax_top.grid(axis="y", linestyle=":", alpha=0.6)
        ax_top.set_axisbelow(True)
        for bar, val in zip(bars, summary_values):
            ax_top.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val * 100:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        bar_colors = ["#dc2626" if f1 < 0.90 else "#2563eb" for f1 in class_f1s]
        ax_bottom.bar(class_ids, class_f1s, color=bar_colors, edgecolor="#1e3a8a", linewidth=0.4)
        ax_bottom.axhline(
            macro["f1_score"],
            color="#d97706",
            linestyle="--",
            linewidth=1.5,
            label=f"Macro F1: {macro['f1_score'] * 100:.2f}%",
        )
        ax_bottom.set_ylim(0.0, 1.08)
        ax_bottom.set_xlim(-0.8, max(class_ids) + 0.8)
        ax_bottom.set_xticks(class_ids)
        ax_bottom.set_xticklabels([str(cid) for cid in class_ids], fontsize=8)
        ax_bottom.set_xlabel("Traffic Sign Class ID", fontsize=10)
        ax_bottom.set_ylabel("F1-Score", fontsize=10)
        ax_bottom.set_title("Per-Class F1-Score Across All 43 GTSRB Classes", fontsize=11, fontweight="bold")
        ax_bottom.grid(axis="y", linestyle=":", alpha=0.6)
        ax_bottom.set_axisbelow(True)
        ax_bottom.legend(loc="lower right", frameon=True)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def save_evaluation_artifacts(
    results: Mapping[str, Any],
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    output_prefix: str = "",
) -> dict[str, Path]:
    """Save JSON, CSV, and PNG evaluation artifacts under ``artifacts/reports/``."""
    if not isinstance(output_prefix, str) or any(sep in output_prefix for sep in ("/", "\\")):
        raise ValueError(
            f"output_prefix must be a filename prefix without path separators, got {output_prefix!r}."
        )

    target_dir = Path(reports_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    metrics_json_path = target_dir / f"{output_prefix}test_metrics.json"
    report_csv_path = target_dir / f"{output_prefix}test_classification_report.csv"
    misclassified_csv_path = target_dir / f"{output_prefix}misclassified_samples.csv"
    cm_png_path = target_dir / f"{output_prefix}test_confusion_matrix.png"
    summary_png_path = target_dir / f"{output_prefix}test_metrics_summary.png"

    json_payload = {
        key: value
        for key, value in results.items()
        if key != "misclassified_samples"
    }
    json_payload["misclassified_count"] = len(results["misclassified_samples"])
    with metrics_json_path.open("w", encoding="utf-8") as fp:
        json.dump(json_payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    report_fields = [
        "class_id",
        "class_name",
        "precision",
        "recall",
        "f1_score",
        "accuracy",
        "support",
        "correct",
    ]
    with report_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=report_fields)
        writer.writeheader()
        for row in results["per_class_metrics"]:
            writer.writerow({field: row[field] for field in report_fields})

    misclassified_fields = [
        "sample_index",
        "true_class_id",
        "true_class_name",
        "predicted_class_id",
        "predicted_class_name",
        "confidence",
        "true_class_confidence",
    ]
    with misclassified_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=misclassified_fields)
        writer.writeheader()
        for row in results["misclassified_samples"]:
            writer.writerow({field: row[field] for field in misclassified_fields})

    cm_array = np.asarray(results["confusion_matrix"], dtype=np.int64)
    _save_confusion_matrix_plot(
        cm=cm_array,
        test_accuracy=float(results["test_accuracy"]),
        num_samples=int(results["num_samples"]),
        output_path=cm_png_path,
    )
    _save_metrics_summary_plot(results, output_path=summary_png_path)

    return {
        "test_metrics_json": metrics_json_path,
        "test_classification_report_csv": report_csv_path,
        "misclassified_samples_csv": misclassified_csv_path,
        "test_confusion_matrix_png": cm_png_path,
        "test_metrics_summary_png": summary_png_path,
    }


def run_test_evaluation(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    root: Optional[Union[str, Path]] = None,
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    batch_size: int = 64,
    num_workers: int = 0,
    device: Optional[Union[str, torch.device]] = "cpu",
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    output_prefix: str = "",
) -> dict[str, Any]:
    """Load the saved checkpoint and evaluate strictly on the official GTSRB test split."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError(f"num_workers must be a non-negative integer, got {num_workers!r}.")

    test_dataset = get_test_dataset(
        root=root,
        transform=get_eval_transforms(),
        download=False,
    )
    validation_summary = validate_dataset(test_dataset, expected_num_classes=NUM_CLASSES)

    model, ckpt_metadata, resolved_device = load_checkpoint_model(
        checkpoint_path=checkpoint_path,
        device=device,
        num_classes=NUM_CLASSES,
        dropout_rate=dropout_rate,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(resolved_device.type == "cuda"),
    )

    eval_results = evaluate_on_dataloader(
        model=model,
        dataloader=test_loader,
        device=resolved_device,
        num_classes=NUM_CLASSES,
    )

    full_results: dict[str, Any] = {
        "device": str(resolved_device),
        "checkpoint": ckpt_metadata,
        "dataset_validation": {
            "is_valid": validation_summary["is_valid"],
            "total_samples": validation_summary["total_samples"],
            "num_unique_classes": validation_summary["num_unique_classes"],
            "missing_classes": validation_summary["missing_classes"],
        },
        **eval_results,
    }

    artifact_paths = save_evaluation_artifacts(
        full_results,
        reports_dir=reports_dir,
        output_prefix=output_prefix,
    )
    full_results["artifacts"] = {key: str(path) for key, path in artifact_paths.items()}
    return full_results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for official GTSRB test evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate saved TrafficSignCNN checkpoint on the official GTSRB test split."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"Path to saved model checkpoint (default: {DEFAULT_CHECKPOINT_PATH}).",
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
        help=f"Output directory for evaluation reports (default: {DEFAULT_REPORTS_DIR}).",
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
        "--dropout-rate",
        type=float,
        default=DEFAULT_DROPOUT_RATE,
        help=f"Model dropout rate (default: {DEFAULT_DROPOUT_RATE}).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="",
        help="Optional filename prefix for generated report files (default: '').",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for official GTSRB test evaluation."""
    args = parse_args(argv)
    try:
        results = run_test_evaluation(
            checkpoint_path=args.checkpoint_path,
            root=args.root,
            reports_dir=args.reports_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            dropout_rate=args.dropout_rate,
            output_prefix=args.output_prefix,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    macro = results["macro_avg"]
    weighted = results["weighted_avg"]
    timing = results["timing"]

    print("Official GTSRB Test Evaluation")
    print("=" * 45)
    print(f"Test samples        : {results['num_samples']}")
    print(f"Correct / Incorrect : {results['correct_samples']} / {results['incorrect_samples']}")
    print(f"Official test acc   : {results['test_accuracy']:.4f} ({results['test_accuracy'] * 100:.2f}%)")
    print(f"Official test loss  : {results['test_loss']:.4f}")
    print(
        f"Macro Avg (P/R/F1)  : {macro['precision']:.4f} / "
        f"{macro['recall']:.4f} / {macro['f1_score']:.4f}"
    )
    print(
        f"Weighted (P/R/F1)   : {weighted['precision']:.4f} / "
        f"{weighted['recall']:.4f} / {weighted['f1_score']:.4f}"
    )
    print(
        f"Inference duration  : {timing['total_inference_seconds']:.3f}s "
        f"({timing['avg_inference_time_ms']:.4f} ms/image)"
    )
    print("Generated artifacts:")
    for key, path in results["artifacts"].items():
        print(f"  {key}: {path}")
    return 0


__all__ = [
    "DEFAULT_CHECKPOINT_PATH",
    "DEFAULT_REPORTS_DIR",
    "evaluate_on_dataloader",
    "load_checkpoint_model",
    "run_test_evaluation",
    "save_evaluation_artifacts",
]


if __name__ == "__main__":
    raise SystemExit(main())
