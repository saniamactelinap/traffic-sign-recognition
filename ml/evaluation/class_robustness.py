"""Class-wise robustness failure analysis and confusion diagnostics across model variants."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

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
from ml.evaluation.error_analysis import (
    CLASS_TO_CATEGORY,
    SIGN_CATEGORIES,
    _analyze_confusion_pairs,
)
from ml.evaluation.evaluate import (
    DEFAULT_REPORTS_DIR,
    PROJECT_ROOT,
    load_checkpoint_model,
)
from ml.evaluation.robustness import (
    CORRUPTION_SPECS,
    DEFAULT_SEED,
    CorruptedEvalDataset,
    CorruptionSpec,
)
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

SELECTED_CONDITIONS: tuple[str, ...] = (
    "clean",
    "low_light_s3",
    "gaussian_blur_s3",
    "gaussian_noise_s3",
    "occlusion_s3",
    "rotation_s3",
)
SEVERE_CONDITIONS: tuple[str, ...] = tuple(
    c for c in SELECTED_CONDITIONS if c != "clean"
)
CONDITION_SHORT_LABELS: dict[str, str] = {
    "clean": "Clean",
    "low_light_s3": "Low Light S3",
    "gaussian_blur_s3": "Blur S3",
    "gaussian_noise_s3": "Noise S3",
    "occlusion_s3": "Occlusion S3",
    "rotation_s3": "Rotation S3",
}
SPEC_BY_NAME: dict[str, CorruptionSpec] = {
    spec.condition_name: spec for spec in CORRUPTION_SPECS
}


@dataclass(frozen=True)
class ModelVariantSpec:
    """Configuration for a trained TrafficSignCNN checkpoint variant."""

    key: str
    label: str
    checkpoint_path: Path
    reference_robustness_json: Optional[Path] = None


DEFAULT_MODEL_VARIANTS: tuple[ModelVariantSpec, ...] = (
    ModelVariantSpec(
        key="v1_baseline",
        label="Baseline (V1)",
        checkpoint_path=PROJECT_ROOT / "artifacts" / "checkpoints" / "best_model.pt",
        reference_robustness_json=DEFAULT_REPORTS_DIR / "robustness_results.json",
    ),
    ModelVariantSpec(
        key="v2_augmented",
        label="Standard Aug (V2)",
        checkpoint_path=PROJECT_ROOT / "artifacts" / "checkpoints_augmented" / "best_model.pt",
        reference_robustness_json=DEFAULT_REPORTS_DIR / "augmented_robustness_results.json",
    ),
    ModelVariantSpec(
        key="v3_illumination",
        label="Illum-Aware Aug (V3)",
        checkpoint_path=PROJECT_ROOT / "artifacts" / "checkpoints_illumination" / "best_model.pt",
        reference_robustness_json=DEFAULT_REPORTS_DIR / "illumination_robustness_results.json",
    ),
)

ZERO_DIVISION_DOCUMENTATION: str = (
    "Per-class precision, recall, and F1 follow scikit-learn precision_recall_fscore_support "
    "with zero_division=0. Specifically: if predicted_count == 0 (no test sample predicted as "
    "class c), precision is defined as 0.0 and F1 as 0.0 rather than NaN; if support == 0, "
    "recall and F1 are 0.0. Classes with predicted_count == 0 remain included in all tables "
    "and are explicitly flagged via zero_prediction_classes."
)


def _short_class_label(class_id: int, max_len: int = 24) -> str:
    """Format a compact 'ID: Name' axis label for readable 43-class plots."""
    name = get_class_name(class_id)
    if len(name) > max_len:
        name = name[: max_len - 3].rstrip() + "..."
    return f"{class_id:02d}: {name}"


def evaluate_models_shared_dataloader(
    models: Mapping[str, nn.Module],
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
) -> dict[str, dict[str, Any]]:
    """Run identical batch inference across multiple models on one deterministic DataLoader."""
    if len(dataloader) == 0:
        raise ValueError("Evaluation DataLoader is empty (0 batches).")
    if not models:
        raise ValueError("At least one model must be supplied for evaluation.")

    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"
    all_targets: list[int] = []
    preds_by_key: dict[str, list[int]] = {k: [] for k in models}
    loss_sum_by_key: dict[str, float] = {k: 0.0 for k in models}
    time_by_key: dict[str, float] = {k: 0.0 for k in models}

    for model in models.values():
        model.eval()

    total_samples = 0
    with torch.inference_mode():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)
            batch_size = int(targets.size(0))
            total_samples += batch_size
            all_targets.extend(int(x) for x in targets.detach().cpu().tolist())

            for key, model in models.items():
                t0 = time.perf_counter()
                logits = model(images)
                loss = criterion(logits, targets)
                preds = logits.argmax(dim=1)
                time_by_key[key] += time.perf_counter() - t0
                loss_sum_by_key[key] += float(loss.item()) * batch_size
                preds_by_key[key].extend(int(x) for x in preds.detach().cpu().tolist())

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader yielded 0 samples.")

    y_true = np.asarray(all_targets, dtype=np.int64)
    labels = list(range(num_classes))
    results: dict[str, dict[str, Any]] = {}

    for key in models:
        y_pred = np.asarray(preds_by_key[key], dtype=np.int64)
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        if cm.shape != (num_classes, num_classes):
            raise RuntimeError(f"Unexpected confusion matrix shape {cm.shape}.")

        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
        per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )

        correct_samples = int(np.sum(y_true == y_pred))
        results[key] = {
            "num_samples": total_samples,
            "num_classes": num_classes,
            "correct_samples": correct_samples,
            "incorrect_samples": int(total_samples - correct_samples),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "test_loss": float(loss_sum_by_key[key] / total_samples),
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_p),
            "weighted_recall": float(weighted_r),
            "weighted_f1": float(weighted_f1),
            "inference_seconds": float(time_by_key[key]),
            "per_precision": [float(x) for x in per_p],
            "per_recall": [float(x) for x in per_r],
            "per_f1": [float(x) for x in per_f1],
            "per_support": [int(x) for x in per_support],
            "confusion_matrix": cm,
        }
    return results


def build_per_class_records(
    eval_result: Mapping[str, Any],
    condition_name: str,
    variant: ModelVariantSpec,
    clean_records_by_class: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build structured per-class metric rows for all 43 classes including 0-prediction flags."""
    cm: np.ndarray = eval_result["confusion_matrix"]
    num_classes = cm.shape[0]
    records: list[dict[str, Any]] = []

    for cid in range(num_classes):
        support = int(cm[cid, :].sum())
        predicted_count = int(cm[:, cid].sum())
        correct = int(cm[cid, cid])
        incorrect = int(support - correct)
        recall = float(eval_result["per_recall"][cid])
        precision = float(eval_result["per_precision"][cid])
        f1 = float(eval_result["per_f1"][cid])

        clean_rec = float(clean_records_by_class[cid]["recall"]) if clean_records_by_class else recall
        clean_f1 = float(clean_records_by_class[cid]["f1_score"]) if clean_records_by_class else f1

        records.append(
            {
                "model_key": variant.key,
                "model_label": variant.label,
                "condition_name": condition_name,
                "class_id": cid,
                "class_name": get_class_name(cid) if num_classes == NUM_CLASSES else f"Class {cid}",
                "visual_category": CLASS_TO_CATEGORY.get(cid, "other"),
                "support": support,
                "predicted_count": predicted_count,
                "zero_predictions": predicted_count == 0,
                "correct": correct,
                "incorrect": incorrect,
                "recall": recall,
                "precision": precision,
                "f1_score": f1,
                "clean_recall": clean_rec,
                "clean_f1": clean_f1,
                "recall_drop_vs_clean": clean_rec - recall,
                "f1_drop_vs_clean": clean_f1 - f1,
            }
        )
    return records


def verify_against_reference_reports(
    eval_results_by_condition: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
) -> list[dict[str, Any]]:
    """Verify aggregate accuracy, macro F1, and loss match previously stored JSON reports."""
    checks: list[dict[str, Any]] = []
    for variant in variants:
        if variant.reference_robustness_json is None or not variant.reference_robustness_json.is_file():
            continue
        ref_payload = json.loads(variant.reference_robustness_json.read_text(encoding="utf-8"))
        ref_by_cond = {c["condition_name"]: c for c in ref_payload["conditions"]}

        for cond_name, model_results in eval_results_by_condition.items():
            cur = model_results[variant.key]
            ref = ref_by_cond[cond_name]
            acc_diff = abs(cur["accuracy"] - float(ref["accuracy"]))
            f1_diff = abs(cur["macro_f1"] - float(ref["macro_f1"]))
            loss_diff = abs(cur["test_loss"] - float(ref["test_loss"]))
            if acc_diff > 1e-6 or f1_diff > 1e-6 or loss_diff > 1e-5:
                raise RuntimeError(
                    f"Reference mismatch for {variant.key} on {cond_name}: "
                    f"acc_diff={acc_diff:.2e}, f1_diff={f1_diff:.2e}, loss_diff={loss_diff:.2e}"
                )
            checks.append(
                {
                    "model_key": variant.key,
                    "condition_name": cond_name,
                    "accuracy_diff": acc_diff,
                    "macro_f1_diff": f1_diff,
                    "loss_diff": loss_diff,
                    "matched": True,
                }
            )
    return checks


def summarize_per_model_condition(
    all_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    conditions: Sequence[str],
) -> dict[str, Any]:
    """Identify lowest-10 recall/F1, sharpest drops, 0-prediction classes, and strongest classes."""
    per_model_cond: dict[str, dict[str, Any]] = {}
    consistently_strong_by_model: dict[str, dict[str, Any]] = {}

    for variant in variants:
        per_model_cond[variant.key] = {}
        model_rows = [r for r in all_records if r["model_key"] == variant.key]

        for cond in conditions:
            rows = [r for r in model_rows if r["condition_name"] == cond]
            lowest_recall = sorted(rows, key=lambda r: (r["recall"], r["f1_score"], r["class_id"]))[:10]
            lowest_f1 = sorted(rows, key=lambda r: (r["f1_score"], r["recall"], r["class_id"]))[:10]
            sharpest_drops = (
                sorted(rows, key=lambda r: (-r["recall_drop_vs_clean"], r["recall"], r["class_id"]))[:10]
                if cond != "clean"
                else []
            )
            zero_pred = [
                {"class_id": r["class_id"], "class_name": r["class_name"], "support": r["support"]}
                for r in rows
                if r["zero_predictions"]
            ]
            per_model_cond[variant.key][cond] = {
                "lowest_10_recall": [_slim_metric_view(r) for r in lowest_recall],
                "lowest_10_f1": [_slim_metric_view(r) for r in lowest_f1],
                "top_10_recall_drops": [_slim_metric_view(r) for r in sharpest_drops],
                "zero_prediction_classes": zero_pred,
            }

        # Aggregate across all 6 conditions & across the 5 severe conditions
        by_cid: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for r in model_rows:
            by_cid[int(r["class_id"])].append(r)

        agg_rows = []
        for cid in range(NUM_CLASSES):
            crows = by_cid[cid]
            severe_rows = [r for r in crows if r["condition_name"] != "clean"]
            mean_all_rec = float(np.mean([r["recall"] for r in crows]))
            mean_all_f1 = float(np.mean([r["f1_score"] for r in crows]))
            min_all_rec = float(min(r["recall"] for r in crows))
            min_all_f1 = float(min(r["f1_score"] for r in crows))
            mean_sev_rec = float(np.mean([r["recall"] for r in severe_rows]))
            mean_sev_f1 = float(np.mean([r["f1_score"] for r in severe_rows]))
            agg_rows.append(
                {
                    "class_id": cid,
                    "class_name": get_class_name(cid),
                    "visual_category": CLASS_TO_CATEGORY.get(cid, "other"),
                    "support": int(crows[0]["support"]),
                    "clean_recall": float(next(r["recall"] for r in crows if r["condition_name"] == "clean")),
                    "clean_f1": float(next(r["f1_score"] for r in crows if r["condition_name"] == "clean")),
                    "mean_all6_recall": mean_all_rec,
                    "mean_all6_f1": mean_all_f1,
                    "min_all6_recall": min_all_rec,
                    "min_all6_f1": min_all_f1,
                    "mean_severe_recall": mean_sev_rec,
                    "mean_severe_f1": mean_sev_f1,
                }
            )

        consistently_strong_by_model[variant.key] = {
            "top_10_by_mean_severe_f1": sorted(
                agg_rows, key=lambda x: (-x["mean_severe_f1"], -x["min_all6_f1"], x["class_id"])
            )[:10],
            "top_10_by_min_recall_across_all6": sorted(
                agg_rows, key=lambda x: (-x["min_all6_recall"], -x["mean_severe_recall"], x["class_id"])
            )[:10],
            "all_classes_summary": agg_rows,
        }

    return {
        "per_model_condition": per_model_cond,
        "consistently_strong": consistently_strong_by_model,
    }


def _slim_metric_view(r: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "class_id": int(r["class_id"]),
        "class_name": r["class_name"],
        "visual_category": r["visual_category"],
        "support": int(r["support"]),
        "predicted_count": int(r["predicted_count"]),
        "correct": int(r["correct"]),
        "incorrect": int(r["incorrect"]),
        "recall": float(r["recall"]),
        "precision": float(r["precision"]),
        "f1_score": float(r["f1_score"]),
        "clean_recall": float(r["clean_recall"]),
        "recall_drop_vs_clean": float(r["recall_drop_vs_clean"]),
    }


def build_three_way_comparison(
    all_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare Variant 3 vs Variant 1 and Variant 2 across classes, severe conditions, and drops."""
    lookup: dict[tuple[str, str, int], Mapping[str, Any]] = {
        (r["model_key"], r["condition_name"], int(r["class_id"])): r
        for r in all_records
    }

    per_class_rows: list[dict[str, Any]] = []
    per_condition_findings: dict[str, Any] = {}

    for cond in SELECTED_CONDITIONS:
        improved_over_both: list[dict[str, Any]] = []
        regressed_vs_both: list[dict[str, Any]] = []
        vulnerable_entries: list[dict[str, Any]] = []

        for cid in range(NUM_CLASSES):
            r1 = lookup[("v1_baseline", cond, cid)]
            r2 = lookup[("v2_augmented", cond, cid)]
            r3 = lookup[("v3_illumination", cond, cid)]
            d31_f1 = float(r3["f1_score"] - r1["f1_score"])
            d32_f1 = float(r3["f1_score"] - r2["f1_score"])
            d31_rec = float(r3["recall"] - r1["recall"])
            d32_rec = float(r3["recall"] - r2["recall"])
            mean_f1 = float((r1["f1_score"] + r2["f1_score"] + r3["f1_score"]) / 3.0)
            mean_rec = float((r1["recall"] + r2["recall"] + r3["recall"]) / 3.0)
            mean_drop = float(
                (r1["recall_drop_vs_clean"] + r2["recall_drop_vs_clean"] + r3["recall_drop_vs_clean"]) / 3.0
            )

            entry = {
                "class_id": cid,
                "class_name": r1["class_name"],
                "visual_category": r1["visual_category"],
                "support": int(r1["support"]),
                "v1_recall": float(r1["recall"]),
                "v2_recall": float(r2["recall"]),
                "v3_recall": float(r3["recall"]),
                "v1_f1": float(r1["f1_score"]),
                "v2_f1": float(r2["f1_score"]),
                "v3_f1": float(r3["f1_score"]),
                "v3_minus_v1_f1": d31_f1,
                "v3_minus_v2_f1": d32_f1,
                "v3_minus_v1_recall": d31_rec,
                "v3_minus_v2_recall": d32_rec,
                "mean_3model_f1": mean_f1,
                "mean_3model_recall": mean_rec,
                "mean_3model_recall_drop": mean_drop,
            }
            vulnerable_entries.append(entry)
            if d31_f1 > 0.0 and d32_f1 > 0.0:
                improved_over_both.append(entry)
            elif d31_f1 < 0.0 and d32_f1 < 0.0:
                regressed_vs_both.append(entry)

        per_condition_findings[cond] = {
            "v3_improves_f1_over_both_count": len(improved_over_both),
            "v3_improves_f1_over_both_top10": sorted(
                improved_over_both, key=lambda x: (-min(x["v3_minus_v1_f1"], x["v3_minus_v2_f1"]), x["class_id"])
            )[:10],
            "v3_regresses_f1_vs_both_count": len(regressed_vs_both),
            "v3_regresses_f1_vs_both_top10": sorted(
                regressed_vs_both, key=lambda x: (max(x["v3_minus_v1_f1"], x["v3_minus_v2_f1"]), x["class_id"])
            )[:10],
            "most_vulnerable_10_by_3model_mean_f1": sorted(
                vulnerable_entries, key=lambda x: (x["mean_3model_f1"], x["mean_3model_recall"], x["class_id"])
            )[:10],
            "most_vulnerable_10_by_3model_mean_recall": sorted(
                vulnerable_entries, key=lambda x: (x["mean_3model_recall"], x["mean_3model_f1"], x["class_id"])
            )[:10],
            "largest_10_recall_drops": (
                sorted(
                    vulnerable_entries,
                    key=lambda x: (-x["mean_3model_recall_drop"], x["mean_3model_recall"], x["class_id"]),
                )[:10]
                if cond != "clean"
                else []
            ),
        }

    # Class-level aggregation across all 5 severe conditions
    for cid in range(NUM_CLASSES):
        c1_clean = lookup[("v1_baseline", "clean", cid)]
        c2_clean = lookup[("v2_augmented", "clean", cid)]
        c3_clean = lookup[("v3_illumination", "clean", cid)]

        sev_1 = [lookup[("v1_baseline", c, cid)] for c in SEVERE_CONDITIONS]
        sev_2 = [lookup[("v2_augmented", c, cid)] for c in SEVERE_CONDITIONS]
        sev_3 = [lookup[("v3_illumination", c, cid)] for c in SEVERE_CONDITIONS]

        row: dict[str, Any] = {
            "class_id": cid,
            "class_name": c1_clean["class_name"],
            "visual_category": c1_clean["visual_category"],
            "support": int(c1_clean["support"]),
            "v1_clean_recall": float(c1_clean["recall"]),
            "v2_clean_recall": float(c2_clean["recall"]),
            "v3_clean_recall": float(c3_clean["recall"]),
            "v1_clean_f1": float(c1_clean["f1_score"]),
            "v2_clean_f1": float(c2_clean["f1_score"]),
            "v3_clean_f1": float(c3_clean["f1_score"]),
            "v1_mean_severe_recall": float(np.mean([r["recall"] for r in sev_1])),
            "v2_mean_severe_recall": float(np.mean([r["recall"] for r in sev_2])),
            "v3_mean_severe_recall": float(np.mean([r["recall"] for r in sev_3])),
            "v1_mean_severe_f1": float(np.mean([r["f1_score"] for r in sev_1])),
            "v2_mean_severe_f1": float(np.mean([r["f1_score"] for r in sev_2])),
            "v3_mean_severe_f1": float(np.mean([r["f1_score"] for r in sev_3])),
            "v1_mean_recall_drop": float(np.mean([r["recall_drop_vs_clean"] for r in sev_1])),
            "v2_mean_recall_drop": float(np.mean([r["recall_drop_vs_clean"] for r in sev_2])),
            "v3_mean_recall_drop": float(np.mean([r["recall_drop_vs_clean"] for r in sev_3])),
        }
        row["v3_minus_v1_mean_severe_f1"] = row["v3_mean_severe_f1"] - row["v1_mean_severe_f1"]
        row["v3_minus_v2_mean_severe_f1"] = row["v3_mean_severe_f1"] - row["v2_mean_severe_f1"]
        row["v3_minus_v1_mean_severe_recall"] = row["v3_mean_severe_recall"] - row["v1_mean_severe_recall"]
        row["v3_minus_v2_mean_severe_recall"] = row["v3_mean_severe_recall"] - row["v2_mean_severe_recall"]
        row["mean_3model_severe_f1"] = (
            row["v1_mean_severe_f1"] + row["v2_mean_severe_f1"] + row["v3_mean_severe_f1"]
        ) / 3.0
        row["mean_3model_severe_recall"] = (
            row["v1_mean_severe_recall"] + row["v2_mean_severe_recall"] + row["v3_mean_severe_recall"]
        ) / 3.0
        row["mean_3model_recall_drop"] = (
            row["v1_mean_recall_drop"] + row["v2_mean_recall_drop"] + row["v3_mean_recall_drop"]
        ) / 3.0
        row["v3_improves_mean_severe_f1_over_both"] = (
            row["v3_minus_v1_mean_severe_f1"] > 0.0 and row["v3_minus_v2_mean_severe_f1"] > 0.0
        )
        row["v3_regresses_mean_severe_f1_vs_both"] = (
            row["v3_minus_v1_mean_severe_f1"] < 0.0 and row["v3_minus_v2_mean_severe_f1"] < 0.0
        )

        # Include exact per-condition F1 and recall for quick CSV inspection
        for cond in SEVERE_CONDITIONS:
            row[f"v1_{cond}_recall"] = float(lookup[("v1_baseline", cond, cid)]["recall"])
            row[f"v2_{cond}_recall"] = float(lookup[("v2_augmented", cond, cid)]["recall"])
            row[f"v3_{cond}_recall"] = float(lookup[("v3_illumination", cond, cid)]["recall"])
            row[f"v1_{cond}_f1"] = float(lookup[("v1_baseline", cond, cid)]["f1_score"])
            row[f"v2_{cond}_f1"] = float(lookup[("v2_augmented", cond, cid)]["f1_score"])
            row[f"v3_{cond}_f1"] = float(lookup[("v3_illumination", cond, cid)]["f1_score"])

        per_class_rows.append(row)

    v3_improves_overall = sorted(
        (r for r in per_class_rows if r["v3_improves_mean_severe_f1_over_both"]),
        key=lambda r: (-min(r["v3_minus_v1_mean_severe_f1"], r["v3_minus_v2_mean_severe_f1"]), r["class_id"]),
    )
    v3_regresses_overall = sorted(
        (r for r in per_class_rows if r["v3_regresses_mean_severe_f1_vs_both"]),
        key=lambda r: (max(r["v3_minus_v1_mean_severe_f1"], r["v3_minus_v2_mean_severe_f1"]), r["class_id"]),
    )
    all_struggle = sorted(
        per_class_rows,
        key=lambda r: (r["mean_3model_severe_f1"], r["mean_3model_severe_recall"], r["class_id"]),
    )
    sharpest_overall_drops = sorted(
        per_class_rows,
        key=lambda r: (-r["mean_3model_recall_drop"], r["mean_3model_severe_recall"], r["class_id"]),
    )
    consistently_strong_all = sorted(
        per_class_rows,
        key=lambda r: (-r["mean_3model_severe_f1"], -r["mean_3model_severe_recall"], r["class_id"]),
    )

    return {
        "per_class_summary": per_class_rows,
        "per_condition_findings": per_condition_findings,
        "overall_severe_findings": {
            "v3_improves_mean_severe_f1_over_both": v3_improves_overall,
            "v3_regresses_mean_severe_f1_vs_both": v3_regresses_overall,
            "all_three_models_struggle_top15": all_struggle[:15],
            "all_three_models_mean_f1_below_0_30": [
                r for r in all_struggle if r["mean_3model_severe_f1"] < 0.30
            ],
            "largest_mean_recall_drops_top15": sharpest_overall_drops[:15],
            "consistently_strong_top10": consistently_strong_all[:10],
        },
    }


def summarize_visual_categories(
    all_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    conditions: Sequence[str],
) -> list[dict[str, Any]]:
    """Compute unweighted class-mean and sample-weighted recall/F1 per visual sign group."""
    summary: list[dict[str, Any]] = []
    for cat_name, class_ids in SIGN_CATEGORIES.items():
        for variant in variants:
            for cond in conditions:
                rows = [
                    r
                    for r in all_records
                    if r["model_key"] == variant.key
                    and r["condition_name"] == cond
                    and int(r["class_id"]) in class_ids
                ]
                total_sup = sum(int(r["support"]) for r in rows)
                total_corr = sum(int(r["correct"]) for r in rows)
                summary.append(
                    {
                        "visual_category": cat_name,
                        "num_classes": len(rows),
                        "model_key": variant.key,
                        "condition_name": cond,
                        "mean_class_recall": float(np.mean([r["recall"] for r in rows])),
                        "mean_class_f1": float(np.mean([r["f1_score"] for r in rows])),
                        "micro_accuracy": float(total_corr / total_sup) if total_sup > 0 else 0.0,
                        "mean_recall_drop": float(np.mean([r["recall_drop_vs_clean"] for r in rows])),
                    }
                )
    return summary


def analyze_confusions(
    eval_results_by_condition: Mapping[str, Mapping[str, Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    conditions: Sequence[str],
    top_k: int = 15,
) -> dict[str, Any]:
    """Extract top confusion pairs per model/condition and recurring pairs across models."""
    top_pairs_by_cond_model: dict[str, dict[str, list[dict[str, Any]]]] = {}
    recurring_by_condition: dict[str, list[dict[str, Any]]] = {}
    severe_pair_totals: dict[tuple[int, int], dict[str, int]] = defaultdict(
        lambda: {v.key: 0 for v in variants}
    )
    severe_pair_cond_hits: dict[tuple[int, int], set[str]] = defaultdict(set)
    flat_csv_rows: list[dict[str, Any]] = []

    for cond in conditions:
        top_pairs_by_cond_model[cond] = {}
        pair_counts_across_models: dict[tuple[int, int], dict[str, int]] = defaultdict(
            lambda: {v.key: 0 for v in variants}
        )
        pair_rank_hits: dict[tuple[int, int], int] = defaultdict(int)

        for variant in variants:
            res = eval_results_by_condition[cond][variant.key]
            cm: np.ndarray = res["confusion_matrix"]
            total_errors = int(res["incorrect_samples"])
            pairs = _analyze_confusion_pairs(cm, total_errors)
            top_list = pairs[:top_k]
            top_pairs_by_cond_model[cond][variant.key] = top_list

            for rank_idx, p in enumerate(pairs):
                pair_key = (int(p["true_class_id"]), int(p["predicted_class_id"]))
                pair_counts_across_models[pair_key][variant.key] = int(p["count"])
                if rank_idx < 25:
                    pair_rank_hits[pair_key] += 1
                if cond != "clean":
                    severe_pair_totals[pair_key][variant.key] += int(p["count"])
                    if rank_idx < 25:
                        severe_pair_cond_hits[pair_key].add(f"{variant.key}:{cond}")

            for rank_idx, p in enumerate(top_list, start=1):
                flat_csv_rows.append(
                    {
                        "condition_name": cond,
                        "model_key": variant.key,
                        "model_label": variant.label,
                        "rank": rank_idx,
                        **p,
                    }
                )

        # Recurring pairs: sorted by number of models with >=15 errors or top-25 rank, then total errors
        recurring_rows = []
        for (tid, pid), model_counts in pair_counts_across_models.items():
            total_cnt = sum(model_counts.values())
            models_with_pair = sum(1 for c in model_counts.values() if c > 0)
            if models_with_pair == len(variants) and total_cnt > 0:
                recurring_rows.append(
                    {
                        "condition_name": cond,
                        "true_class_id": tid,
                        "true_class_name": get_class_name(tid),
                        "predicted_class_id": pid,
                        "predicted_class_name": get_class_name(pid),
                        "same_visual_category": CLASS_TO_CATEGORY.get(tid) == CLASS_TO_CATEGORY.get(pid),
                        "v1_count": model_counts["v1_baseline"],
                        "v2_count": model_counts["v2_augmented"],
                        "v3_count": model_counts["v3_illumination"],
                        "combined_count": total_cnt,
                        "min_model_count": min(model_counts.values()),
                        "top25_model_hits": pair_rank_hits[(tid, pid)],
                    }
                )
        recurring_rows.sort(
            key=lambda x: (-x["combined_count"], -x["min_model_count"], x["true_class_id"], x["predicted_class_id"])
        )
        recurring_by_condition[cond] = recurring_rows[:20]

    # Global recurring severe confusion pairs aggregated across all 5 severe conditions
    global_severe_recurring = []
    for (tid, pid), model_counts in severe_pair_totals.items():
        total_cnt = sum(model_counts.values())
        if all(c > 0 for c in model_counts.values()):
            global_severe_recurring.append(
                {
                    "true_class_id": tid,
                    "true_class_name": get_class_name(tid),
                    "predicted_class_id": pid,
                    "predicted_class_name": get_class_name(pid),
                    "same_visual_category": CLASS_TO_CATEGORY.get(tid) == CLASS_TO_CATEGORY.get(pid),
                    "v1_total_severe_count": model_counts["v1_baseline"],
                    "v2_total_severe_count": model_counts["v2_augmented"],
                    "v3_total_severe_count": model_counts["v3_illumination"],
                    "combined_severe_count": total_cnt,
                    "top25_hits_out_of_15": len(severe_pair_cond_hits[(tid, pid)]),
                }
            )
    global_severe_recurring.sort(
        key=lambda x: (-x["combined_severe_count"], -x["top25_hits_out_of_15"], x["true_class_id"], x["predicted_class_id"])
    )

    return {
        "top_pairs_by_condition_model": top_pairs_by_cond_model,
        "recurring_by_condition": recurring_by_condition,
        "global_severe_recurring_top25": global_severe_recurring[:25],
        "flat_top_pairs_csv": flat_csv_rows,
    }


def _plot_recall_heatmaps(
    all_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    conditions: Sequence[str],
    output_path: Path,
) -> Path:
    """Plot 3-panel class-wise recall heatmaps (43 classes x 6 conditions) for V1, V2, V3."""
    lookup = {(r["model_key"], r["condition_name"], int(r["class_id"])): r["recall"] * 100.0 for r in all_records}
    y_labels = [_short_class_label(cid, max_len=28) for cid in range(NUM_CLASSES)]
    x_labels = [CONDITION_SHORT_LABELS[c] for c in conditions]

    fig, axes = plt.subplots(1, len(variants), figsize=(19.5, 13.5), sharey=True)
    try:
        im = None
        for idx, (ax, variant) in enumerate(zip(axes, variants)):
            mat = np.zeros((NUM_CLASSES, len(conditions)), dtype=np.float64)
            for cid in range(NUM_CLASSES):
                for j, cond in enumerate(conditions):
                    mat[cid, j] = lookup[(variant.key, cond, cid)]

            im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=100.0)
            ax.set_title(variant.label, fontsize=12, fontweight="bold", pad=10)
            ax.set_xticks(np.arange(len(conditions)))
            ax.set_xticklabels(x_labels, rotation=32, ha="right", fontsize=9.5)
            ax.set_yticks(np.arange(NUM_CLASSES))
            if idx == 0:
                ax.set_yticklabels(y_labels, fontsize=8)
                ax.set_ylabel("GTSRB Class ID & Name", fontsize=11)

            for cid in range(NUM_CLASSES):
                for j in range(len(conditions)):
                    val = mat[cid, j]
                    text_color = "#111111" if 25.0 <= val <= 85.0 else "#ffffff" if val < 25.0 else "#064e3b"
                    ax.text(j, cid, f"{val:.0f}", ha="center", va="center", fontsize=6.5, color=text_color)

        cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02)
        cbar.set_label("Per-Class Recall (%)", fontsize=11)
        fig.suptitle(
            "Class-Wise Recall (%) Across Clean and Severe Corruptions (GTSRB Official Test Split, N=12,630)",
            fontsize=14,
            fontweight="bold",
            y=0.995,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_f1_comparison(
    per_class_summary: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot 43-class mean severe F1 comparison across V1, V2, and V3 sorted by combined mean F1."""
    ordered = sorted(per_class_summary, key=lambda r: (r["mean_3model_severe_f1"], r["class_id"]))
    labels = [_short_class_label(int(r["class_id"]), max_len=30) for r in ordered]
    v1_vals = [r["v1_mean_severe_f1"] * 100.0 for r in ordered]
    v2_vals = [r["v2_mean_severe_f1"] * 100.0 for r in ordered]
    v3_vals = [r["v3_mean_severe_f1"] * 100.0 for r in ordered]

    y = np.arange(len(ordered))
    h = 0.26

    fig, ax = plt.subplots(figsize=(13.5, 15.0))
    try:
        ax.barh(y - h, v1_vals, height=h, color="#4C72B0", label="Baseline (V1)")
        ax.barh(y, v2_vals, height=h, color="#DD8452", label="Standard Aug (V2)")
        ax.barh(y + h, v3_vals, height=h, color="#55A868", label="Illum-Aware Aug (V3)")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlim(0.0, 103.0)
        ax.set_xlabel("Mean F1-Score Across 5 Severe Corruptions (%)", fontsize=11)
        ax.set_title(
            "Class-Wise Mean Severe F1 Comparison Across All 43 Classes (Sorted Weakest to Strongest)",
            fontsize=13,
            fontweight="bold",
            pad=26,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=True)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_clean_vs_severe_recall(
    per_class_summary: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot clean vs mean severe recall per class as 3-panel connected dumbbell charts."""
    ordered = sorted(per_class_summary, key=lambda r: (r["mean_3model_severe_recall"], r["class_id"]))
    labels = [_short_class_label(int(r["class_id"]), max_len=26) for r in ordered]
    y = np.arange(len(ordered))

    prefix_by_key = {
        "v1_baseline": "v1",
        "v2_augmented": "v2",
        "v3_illumination": "v3",
    }

    fig, axes = plt.subplots(1, len(variants), figsize=(19.0, 13.5), sharey=True)
    try:
        for idx, (ax, variant) in enumerate(zip(axes, variants)):
            pfx = prefix_by_key[variant.key]
            clean_vals = [r[f"{pfx}_clean_recall"] * 100.0 for r in ordered]
            sev_vals = [r[f"{pfx}_mean_severe_recall"] * 100.0 for r in ordered]

            for yi, cv, sv in zip(y, clean_vals, sev_vals):
                ax.plot([sv, cv], [yi, yi], color="#94a3b8", linewidth=1.6, zorder=1)
            ax.scatter(sev_vals, y, color="#dc2626", s=34, label="Mean Severe (5 S3 conds)", zorder=3)
            ax.scatter(clean_vals, y, color="#16a34a", s=34, label="Clean Test", zorder=3)

            ax.set_xlim(-2.0, 105.0)
            ax.set_yticks(y)
            if idx == 0:
                ax.set_yticklabels(labels, fontsize=8.2)
                ax.set_ylabel("GTSRB Class ID & Name (Sorted by 3-Model Mean Severe Recall)", fontsize=10.5)
            ax.set_xlabel("Recall (%)", fontsize=10)
            ax.set_title(variant.label, fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="lower right", fontsize=8.5, frameon=True)

        fig.suptitle(
            "Clean vs. Mean Severe Corruption Recall Across All 43 GTSRB Classes",
            fontsize=14,
            fontweight="bold",
            y=0.995,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_recall_degradation(
    all_records: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot 3-panel heatmap of clean-to-severe recall drops (percentage points) per class."""
    lookup = {
        (r["model_key"], r["condition_name"], int(r["class_id"])): r["recall_drop_vs_clean"] * 100.0
        for r in all_records
    }
    y_labels = [_short_class_label(cid, max_len=28) for cid in range(NUM_CLASSES)]
    x_labels = [CONDITION_SHORT_LABELS[c] for c in SEVERE_CONDITIONS]

    fig, axes = plt.subplots(1, len(variants), figsize=(18.5, 13.5), sharey=True)
    try:
        im = None
        for idx, (ax, variant) in enumerate(zip(axes, variants)):
            mat = np.zeros((NUM_CLASSES, len(SEVERE_CONDITIONS)), dtype=np.float64)
            for cid in range(NUM_CLASSES):
                for j, cond in enumerate(SEVERE_CONDITIONS):
                    mat[cid, j] = lookup[(variant.key, cond, cid)]

            im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=-10.0, vmax=100.0)
            ax.set_title(variant.label, fontsize=12, fontweight="bold", pad=10)
            ax.set_xticks(np.arange(len(SEVERE_CONDITIONS)))
            ax.set_xticklabels(x_labels, rotation=32, ha="right", fontsize=9.5)
            ax.set_yticks(np.arange(NUM_CLASSES))
            if idx == 0:
                ax.set_yticklabels(y_labels, fontsize=8)
                ax.set_ylabel("GTSRB Class ID & Name", fontsize=11)

            for cid in range(NUM_CLASSES):
                for j in range(len(SEVERE_CONDITIONS)):
                    val = mat[cid, j]
                    text_color = "#ffffff" if val >= 55.0 else "#111111"
                    ax.text(j, cid, f"{val:+.0f}", ha="center", va="center", fontsize=6.5, color=text_color)

        cbar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02)
        cbar.set_label("Recall Drop vs Clean (percentage points)", fontsize=11)
        fig.suptitle(
            "Class-Level Recall Degradation (Clean - Severe Corrupted, pp)",
            fontsize=14,
            fontweight="bold",
            y=0.995,
        )
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_vulnerable_classes(
    comparison: Mapping[str, Any],
    category_summary: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot top 15 most vulnerable classes overall plus visual-category mean severe F1."""
    top15 = comparison["overall_severe_findings"]["all_three_models_struggle_top15"]
    labels = [_short_class_label(int(r["class_id"]), max_len=30) for r in top15]
    y = np.arange(len(top15))
    h = 0.26

    cat_names = list(SIGN_CATEGORIES.keys())
    cat_labels = [c.replace("_", "\n") for c in cat_names]
    cat_lookup = {
        (row["visual_category"], row["model_key"], row["condition_name"]): row["mean_class_f1"] * 100.0
        for row in category_summary
    }

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(17.5, 7.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    try:
        ax_left.barh(y - h, [r["v1_mean_severe_f1"] * 100.0 for r in top15], height=h, color="#4C72B0", label="Baseline (V1)")
        ax_left.barh(y, [r["v2_mean_severe_f1"] * 100.0 for r in top15], height=h, color="#DD8452", label="Standard Aug (V2)")
        ax_left.barh(y + h, [r["v3_mean_severe_f1"] * 100.0 for r in top15], height=h, color="#55A868", label="Illum-Aware Aug (V3)")
        ax_left.set_yticks(y)
        ax_left.set_yticklabels(labels, fontsize=9)
        ax_left.invert_yaxis()
        ax_left.set_xlim(0.0, 82.0)
        ax_left.set_xlabel("Mean F1 Across 5 Severe Corruptions (%)", fontsize=10.5)
        ax_left.set_title("15 Most Vulnerable Classes Across All 3 Models", fontsize=12, fontweight="bold")
        ax_left.grid(axis="x", linestyle="--", alpha=0.4)
        ax_left.set_axisbelow(True)
        ax_left.legend(loc="lower right", fontsize=9, frameon=True)

        xc = np.arange(len(cat_names))
        wc = 0.25
        for idx, (mkey, mlabel, color) in enumerate(
            [
                ("v1_baseline", "Baseline (V1)", "#4C72B0"),
                ("v2_augmented", "Standard Aug (V2)", "#DD8452"),
                ("v3_illumination", "Illum-Aware Aug (V3)", "#55A868"),
            ]
        ):
            vals = [
                float(np.mean([cat_lookup[(cat, mkey, cond)] for cond in SEVERE_CONDITIONS]))
                for cat in cat_names
            ]
            bars = ax_right.bar(xc + (idx - 1) * wc, vals, width=wc, color=color, label=mlabel)
            for bar, val in zip(bars, vals):
                ax_right.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.0,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

        ax_right.set_xticks(xc)
        ax_right.set_xticklabels(cat_labels, fontsize=9)
        ax_right.set_ylim(0.0, 92.0)
        ax_right.set_ylabel("Mean Class F1 Across 5 Severe Corruptions (%)", fontsize=10.5)
        ax_right.set_title("Visual Sign Group Mean Severe F1 Comparison", fontsize=12, fontweight="bold")
        ax_right.grid(axis="y", linestyle="--", alpha=0.4)
        ax_right.set_axisbelow(True)
        ax_right.legend(loc="upper right", fontsize=9, frameon=True)

        fig.suptitle(
            "Vulnerability Diagnostic: Hardest Classes and Visual Sign Categories Under Severe Corruptions",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def _plot_condition_confusion_matrices(
    condition_name: str,
    eval_by_model: Mapping[str, Mapping[str, Any]],
    top_pairs_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    variants: Sequence[ModelVariantSpec],
    output_path: Path,
) -> Path:
    """Plot side-by-side 43x43 row-normalized confusion matrices for V1, V2, and V3."""
    ticks = np.arange(0, NUM_CLASSES, 2)
    fig, axes = plt.subplots(1, len(variants), figsize=(21.0, 7.8), sharey=True)
    try:
        im = None
        for idx, (ax, variant) in enumerate(zip(axes, variants)):
            res = eval_by_model[variant.key]
            cm: np.ndarray = res["confusion_matrix"]
            row_sums = cm.sum(axis=1, keepdims=True)
            norm_cm = np.divide(
                cm.astype(np.float64),
                row_sums,
                out=np.zeros_like(cm, dtype=np.float64),
                where=row_sums != 0,
            )

            im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
            top_p = top_pairs_by_model[variant.key][:3]
            top_txt = "; ".join(
                f"{p['true_class_id']}->{p['predicted_class_id']} ({p['count']})" for p in top_p
            )
            ax.set_title(
                f"{variant.label}\nAcc: {res['accuracy'] * 100:.2f}% | Macro F1: {res['macro_f1'] * 100:.2f}%\n"
                f"Top pairs: {top_txt}",
                fontsize=9.5,
                fontweight="bold",
                pad=8,
            )
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t) for t in ticks], fontsize=7.5, rotation=90)
            ax.set_xlabel("Predicted Class ID", fontsize=10)
            ax.set_yticks(ticks)
            if idx == 0:
                ax.set_yticklabels([str(t) for t in ticks], fontsize=7.5)
                ax.set_ylabel("True Class ID", fontsize=10)

        cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02)
        cbar.set_label("Row-Normalized Recall / Error Share", fontsize=10)
        cond_label = CONDITION_SHORT_LABELS.get(condition_name, condition_name)
        fig.suptitle(
            f"43x43 Row-Normalized Confusion Matrices — {cond_label} ({SPEC_BY_NAME[condition_name].parameter_label})",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.savefig(output_path, dpi=170, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output_path


def run_class_robustness_analysis(
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    conditions: Sequence[str] = SELECTED_CONDITIONS,
    device: Optional[Union[str, torch.device]] = "cpu",
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
    verify_references: bool = True,
) -> dict[str, Any]:
    """Execute Task 24 class-wise robustness evaluation and save CSV/JSON/PNG outputs."""
    out_dir = Path(reports_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dataset = get_test_dataset(transform=None)
    validation = validate_dataset(base_dataset, expected_num_classes=NUM_CLASSES)
    if not validation["is_valid"] or validation["total_samples"] != 12630:
        raise RuntimeError(f"GTSRB official test dataset validation failed: {validation}")

    loaded_models: dict[str, nn.Module] = {}
    checkpoint_metadata: dict[str, Any] = {}
    resolved_device: Optional[torch.device] = None

    for variant in variants:
        model, meta, dev = load_checkpoint_model(
            checkpoint_path=variant.checkpoint_path,
            device=device,
            num_classes=NUM_CLASSES,
            dropout_rate=DEFAULT_DROPOUT_RATE,
        )
        loaded_models[variant.key] = model
        checkpoint_metadata[variant.key] = meta
        resolved_device = dev

    assert resolved_device is not None
    eval_transform = get_eval_transforms()

    eval_results_by_condition: dict[str, dict[str, dict[str, Any]]] = {}
    for cond_name in conditions:
        spec = SPEC_BY_NAME[cond_name]
        ds = CorruptedEvalDataset(
            base_dataset=base_dataset,
            spec=spec,
            eval_transform=eval_transform,
            seed=seed,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        cond_res = evaluate_models_shared_dataloader(
            models=loaded_models,
            dataloader=loader,
            device=resolved_device,
            num_classes=NUM_CLASSES,
        )
        eval_results_by_condition[cond_name] = cond_res

    ref_checks = (
        verify_against_reference_reports(eval_results_by_condition, variants)
        if verify_references
        else []
    )

    # Build clean reference rows first so clean-to-corrupted recall drops are exact
    clean_rows_by_model: dict[str, dict[int, dict[str, Any]]] = {}
    all_records: list[dict[str, Any]] = []
    for variant in variants:
        clean_rows = build_per_class_records(
            eval_results_by_condition["clean"][variant.key],
            condition_name="clean",
            variant=variant,
        )
        clean_rows_by_model[variant.key] = {r["class_id"]: r for r in clean_rows}
        all_records.extend(clean_rows)

        for cond_name in conditions:
            if cond_name == "clean":
                continue
            rows = build_per_class_records(
                eval_results_by_condition[cond_name][variant.key],
                condition_name=cond_name,
                variant=variant,
                clean_records_by_class=clean_rows_by_model[variant.key],
            )
            all_records.extend(rows)

    rankings = summarize_per_model_condition(all_records, variants, conditions)
    three_way = build_three_way_comparison(all_records)
    cat_summary = summarize_visual_categories(all_records, variants, conditions)
    confusions = analyze_confusions(eval_results_by_condition, variants, conditions, top_k=15)

    # Save CSV files
    per_class_csv = out_dir / "class_robustness_per_class_metrics.csv"
    with per_class_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    three_way_csv = out_dir / "class_robustness_three_way_summary.csv"
    with three_way_csv.open("w", encoding="utf-8", newline="") as fp:
        rows = three_way["per_class_summary"]
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    top_pairs_csv = out_dir / "class_robustness_top_confusion_pairs.csv"
    with top_pairs_csv.open("w", encoding="utf-8", newline="") as fp:
        prows = confusions["flat_top_pairs_csv"]
        writer = csv.DictWriter(fp, fieldnames=list(prows[0].keys()))
        writer.writeheader()
        writer.writerows(prows)

    # Generate plots
    plot_paths: dict[str, str] = {}
    plot_paths["recall_heatmaps"] = str(
        _plot_recall_heatmaps(all_records, variants, conditions, out_dir / "class_robustness_recall_heatmaps.png")
    )
    plot_paths["f1_comparison"] = str(
        _plot_f1_comparison(three_way["per_class_summary"], out_dir / "class_robustness_f1_comparison.png")
    )
    plot_paths["clean_vs_severe_recall"] = str(
        _plot_clean_vs_severe_recall(
            three_way["per_class_summary"], variants, out_dir / "class_robustness_clean_vs_severe_recall.png"
        )
    )
    plot_paths["recall_degradation"] = str(
        _plot_recall_degradation(all_records, variants, out_dir / "class_robustness_recall_degradation.png")
    )
    plot_paths["vulnerable_classes"] = str(
        _plot_vulnerable_classes(three_way, cat_summary, out_dir / "class_robustness_vulnerable_classes.png")
    )
    for cond_name in SEVERE_CONDITIONS:
        plot_paths[f"cm_{cond_name}"] = str(
            _plot_condition_confusion_matrices(
                condition_name=cond_name,
                eval_by_model=eval_results_by_condition[cond_name],
                top_pairs_by_model=confusions["top_pairs_by_condition_model"][cond_name],
                variants=variants,
                output_path=out_dir / f"class_robustness_cm_{cond_name}.png",
            )
        )

    # Serialize confusion matrices and summary JSON
    serializable_aggregates = {
        cond: {
            mkey: {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in mres.items()
                if k not in {"per_precision", "per_recall", "per_f1", "per_support"}
            }
            for mkey, mres in cond_res.items()
        }
        for cond, cond_res in eval_results_by_condition.items()
    }

    payload = {
        "metadata": {
            "dataset_validation": validation,
            "selected_conditions": [
                {
                    "condition_name": c,
                    "corruption_type": SPEC_BY_NAME[c].corruption_type,
                    "severity": SPEC_BY_NAME[c].severity,
                    "parameter": SPEC_BY_NAME[c].parameter_label,
                    "description": SPEC_BY_NAME[c].description,
                }
                for c in conditions
            ],
            "device": str(resolved_device),
            "batch_size": batch_size,
            "seed": seed,
            "zero_division_policy": ZERO_DIVISION_DOCUMENTATION,
            "checkpoints": checkpoint_metadata,
            "reference_report_cross_checks": ref_checks,
        },
        "condition_aggregates_and_confusion_matrices": serializable_aggregates,
        "per_class_records": all_records,
        "rankings": rankings,
        "three_way_comparison": three_way,
        "visual_category_summary": cat_summary,
        "confusions": {
            "top_pairs_by_condition_model": confusions["top_pairs_by_condition_model"],
            "recurring_by_condition": confusions["recurring_by_condition"],
            "global_severe_recurring_top25": confusions["global_severe_recurring_top25"],
        },
        "artifacts": {
            "per_class_csv": str(per_class_csv),
            "three_way_csv": str(three_way_csv),
            "top_pairs_csv": str(top_pairs_csv),
            "plots": plot_paths,
        },
    }

    analysis_json = out_dir / "class_robustness_analysis.json"
    analysis_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["artifacts"]["analysis_json"] = str(analysis_json)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run class-wise robustness failure analysis across all three TrafficSignCNN variants."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Output directory for CSV, JSON, and PNG reports.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic seed for Gaussian noise corruption.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    payload = run_class_robustness_analysis(
        reports_dir=args.reports_dir,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        verify_references=True,
    )
    checks = payload["metadata"]["reference_report_cross_checks"]
    print(f"Completed Task 24 class-wise robustness analysis. Verified {len(checks)} reference aggregates.")
    print(f"Saved JSON: {payload['artifacts']['analysis_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
