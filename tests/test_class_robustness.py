"""Unit tests for class-wise robustness evaluation and confusion analysis helpers."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data.class_mapping import NUM_CLASSES
from ml.evaluation.class_robustness import (
    DEFAULT_MODEL_VARIANTS,
    SELECTED_CONDITIONS,
    ModelVariantSpec,
    analyze_confusions,
    build_per_class_records,
    build_three_way_comparison,
    evaluate_models_shared_dataloader,
)
from ml.evaluation.evaluate import evaluate_on_dataloader


class _DeterministicLinearClassifier(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, bias_shift: int = 0) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 8 * 8, num_classes, bias=True)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()
            for idx in range(num_classes):
                self.proj.bias[idx] = float((idx + bias_shift) % 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(start_dim=1))


def test_shared_dataloader_matches_individual_evaluate_on_dataloader() -> None:
    torch.manual_seed(7)
    inputs = torch.randn(24, 3, 8, 8)
    targets = torch.arange(24, dtype=torch.long) % NUM_CLASSES
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=8, shuffle=False)

    models = {
        "m1": _DeterministicLinearClassifier(bias_shift=0),
        "m2": _DeterministicLinearClassifier(bias_shift=2),
    }
    device = torch.device("cpu")
    shared = evaluate_models_shared_dataloader(models, loader, device=device, num_classes=NUM_CLASSES)

    for key, model in models.items():
        single = evaluate_on_dataloader(model, loader, device=device, num_classes=NUM_CLASSES)
        cur = shared[key]
        assert cur["num_samples"] == single["num_samples"]
        assert cur["correct_samples"] == single["correct_samples"]
        assert np.isclose(cur["accuracy"], single["test_accuracy"], atol=1e-12)
        assert np.isclose(cur["test_loss"], single["test_loss"], atol=1e-7)
        assert np.isclose(cur["macro_f1"], single["macro_avg"]["f1_score"], atol=1e-12)
        assert np.array_equal(cur["confusion_matrix"], np.asarray(single["confusion_matrix"]))
        for cid in range(NUM_CLASSES):
            assert np.isclose(cur["per_recall"][cid], single["per_class_metrics"][cid]["recall"], atol=1e-12)
            assert np.isclose(cur["per_precision"][cid], single["per_class_metrics"][cid]["precision"], atol=1e-12)
            assert np.isclose(cur["per_f1"][cid], single["per_class_metrics"][cid]["f1_score"], atol=1e-12)


def test_zero_prediction_classes_are_explicitly_preserved() -> None:
    cm = np.eye(NUM_CLASSES, dtype=np.int64) * 5
    # Force class 0 to receive zero predictions: move all its mass to class 1
    cm[0, 0] = 0
    cm[0, 1] = 5

    per_support = cm.sum(axis=1)
    pred_count = cm.sum(axis=0)
    per_recall = [cm[i, i] / per_support[i] for i in range(NUM_CLASSES)]
    per_precision = [
        (cm[i, i] / pred_count[i]) if pred_count[i] > 0 else 0.0
        for i in range(NUM_CLASSES)
    ]
    per_f1 = [
        (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        for p, r in zip(per_precision, per_recall)
    ]

    clean_ref = {
        i: {"recall": 1.0, "f1_score": 1.0} for i in range(NUM_CLASSES)
    }
    variant = ModelVariantSpec("v1_baseline", "Baseline (V1)", DEFAULT_MODEL_VARIANTS[0].checkpoint_path)
    rows = build_per_class_records(
        eval_result={
            "confusion_matrix": cm,
            "per_recall": per_recall,
            "per_precision": per_precision,
            "per_f1": per_f1,
        },
        condition_name="occlusion_s3",
        variant=variant,
        clean_records_by_class=clean_ref,
    )

    assert len(rows) == NUM_CLASSES
    c0 = rows[0]
    assert c0["class_id"] == 0
    assert c0["support"] == 5
    assert c0["predicted_count"] == 0
    assert c0["zero_predictions"] is True
    assert c0["precision"] == 0.0
    assert c0["recall"] == 0.0
    assert c0["f1_score"] == 0.0
    assert np.isclose(c0["recall_drop_vs_clean"], 1.0)


def test_three_way_comparison_and_recurring_confusions() -> None:
    # Construct synthetic evaluation results for all 3 models & 6 conditions
    eval_results: dict[str, dict[str, dict[str, object]]] = {}
    all_records: list[dict[str, object]] = []
    clean_by_model: dict[str, dict[int, dict[str, object]]] = {}

    for variant in DEFAULT_MODEL_VARIANTS:
        clean_by_model[variant.key] = {}

    for cond in SELECTED_CONDITIONS:
        eval_results[cond] = {}
        for variant in DEFAULT_MODEL_VARIANTS:
            cm = np.eye(NUM_CLASSES, dtype=np.int64) * 10
            if cond != "clean":
                # Recurring confusion: 19 -> 20 across all 3 models
                cm[19, 19] = 4
                cm[19, 20] = 6
                # Class 0 improved in V3 vs V1 and V2
                if variant.key == "v1_baseline":
                    cm[0, 0] = 3
                    cm[0, 1] = 7
                elif variant.key == "v2_augmented":
                    cm[0, 0] = 4
                    cm[0, 1] = 6
                else:
                    cm[0, 0] = 9
                    cm[0, 1] = 1
                # Class 2 regressed in V3 vs V1 and V2
                if variant.key == "v3_illumination":
                    cm[2, 2] = 2
                    cm[2, 3] = 8

            per_sup = cm.sum(axis=1)
            pred_cnt = cm.sum(axis=0)
            per_rec = [float(cm[i, i] / per_sup[i]) for i in range(NUM_CLASSES)]
            per_prec = [float(cm[i, i] / pred_cnt[i]) if pred_cnt[i] > 0 else 0.0 for i in range(NUM_CLASSES)]
            per_f1 = [
                float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                for p, r in zip(per_prec, per_rec)
            ]
            total_err = int(cm.sum() - np.trace(cm))
            eval_results[cond][variant.key] = {
                "confusion_matrix": cm,
                "incorrect_samples": total_err,
                "per_recall": per_rec,
                "per_precision": per_prec,
                "per_f1": per_f1,
            }
            rows = build_per_class_records(
                eval_results[cond][variant.key],
                condition_name=cond,
                variant=variant,
                clean_records_by_class=None if cond == "clean" else clean_by_model[variant.key],
            )
            if cond == "clean":
                clean_by_model[variant.key] = {int(r["class_id"]): r for r in rows}
            all_records.extend(rows)

    comp = build_three_way_comparison(all_records)
    improved_ids = {int(r["class_id"]) for r in comp["overall_severe_findings"]["v3_improves_mean_severe_f1_over_both"]}
    regressed_ids = {int(r["class_id"]) for r in comp["overall_severe_findings"]["v3_regresses_mean_severe_f1_vs_both"]}
    assert 0 in improved_ids
    assert 2 in regressed_ids

    conf = analyze_confusions(eval_results, DEFAULT_MODEL_VARIANTS, SELECTED_CONDITIONS, top_k=5)
    top_global = conf["global_severe_recurring_top25"][0]
    assert top_global["true_class_id"] == 19
    assert top_global["predicted_class_id"] == 20
    assert top_global["combined_severe_count"] == 90  # 6 * 5 conditions * 3 models
