"""Unit tests for ml.research registry, table aggregation, CLI, and report generation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ml.research.registry import (
    CORRUPTION_CATEGORIES,
    DEFAULT_REPORTS_DIR,
    REQUIRED_SOURCE_FILES,
    build_experiment_registry,
)
from ml.research.report import generate_research_consolidation, main


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _create_synthetic_source_tree(reports_dir: Path) -> None:
    # 1. Training histories
    for key, ep, vacc in [
        ("v1_train_history", 3, 0.99),
        ("v2_train_history", 5, 0.98),
        ("v3_train_history", 5, 0.985),
    ]:
        _write_json(
            reports_dir / REQUIRED_SOURCE_FILES[key],
            {
                "best_epoch": ep,
                "best_val_loss": 0.05,
                "best_val_accuracy": vacc,
                "config": {
                    "epochs": ep,
                    "batch_size": 32,
                    "learning_rate": 0.001,
                    "random_state": 42,
                    "dropout_rate": 0.3,
                },
            },
        )

    # 2. Clean test metrics
    for key, tacc, tloss in [
        ("v1_clean_test", 0.95, 0.18),
        ("v2_clean_test", 0.952, 0.15),
        ("v3_clean_test", 0.954, 0.16),
    ]:
        _write_json(
            reports_dir / REQUIRED_SOURCE_FILES[key],
            {
                "num_samples": 12630,
                "num_classes": 43,
                "correct_samples": int(round(12630 * tacc)),
                "incorrect_samples": 12630 - int(round(12630 * tacc)),
                "test_accuracy": tacc,
                "test_loss": tloss,
                "macro_avg": {"precision": 0.92, "recall": 0.91, "f1_score": 0.915},
                "weighted_avg": {"precision": 0.95, "recall": tacc, "f1_score": 0.95},
                "timing": {"avg_inference_time_ms": 1.8},
            },
        )

    # 3. Robustness 16 conditions
    conds_meta = [("clean", "clean", 0, "none")] + [
        (f"{cat}_s{s}", cat, s, f"param={s}")
        for cat in CORRUPTION_CATEGORIES
        for s in (1, 2, 3)
    ]
    for key, base_offset in [
        ("v1_robustness", 0.0),
        ("v2_robustness", 0.04),
        ("v3_robustness", 0.06),
    ]:
        cond_list = []
        for cname, ctype, sev, param in conds_meta:
            acc = 0.95 if ctype == "clean" else max(0.20, 0.85 - 0.15 * sev + base_offset)
            cond_list.append(
                {
                    "condition_name": cname,
                    "corruption_type": ctype,
                    "severity": sev,
                    "parameter": param,
                    "total_samples": 12630,
                    "correct_predictions": int(round(12630 * acc)),
                    "accuracy": acc,
                    "macro_f1": acc - 0.02,
                    "test_loss": 1.0 - acc,
                }
            )
        _write_json(
            reports_dir / REQUIRED_SOURCE_FILES[key],
            {
                "seed": 42,
                "num_conditions": 16,
                "clean_baseline": cond_list[0],
                "conditions": cond_list,
            },
        )

    # 4. Class-wise robustness
    per_cls = []
    for cid in range(43):
        per_cls.append(
            {
                "class_id": cid,
                "class_name": f"Sign {cid}",
                "visual_category": "speed_limits",
                "support": 100,
                "v1_mean_severe_f1": 0.40 + 0.005 * cid,
                "v2_mean_severe_f1": 0.42 + 0.005 * cid,
                "v3_mean_severe_f1": 0.45 + 0.005 * cid,
                "mean_3model_severe_f1": 0.423 + 0.005 * cid,
                "v3_minus_v1_mean_severe_f1": 0.05,
                "v3_minus_v2_mean_severe_f1": 0.03,
                "mean_3model_recall_drop": 0.30,
                "v3_improves_mean_severe_f1_over_both": True,
                "v3_regresses_mean_severe_f1_vs_both": False,
            }
        )
    cat_sum = [
        {
            "visual_category": vc,
            "model_key": mk,
            "condition_name": cond,
            "mean_class_f1": 0.50,
            "mean_class_recall": 0.52,
        }
        for vc in ("speed_limits", "priority_yield_stop")
        for mk in ("v1_baseline", "v2_augmented", "v3_illumination")
        for cond in ("clean", "low_light_s3")
    ]
    _write_json(
        reports_dir / REQUIRED_SOURCE_FILES["class_robustness"],
        {
            "metadata": {
                "seed": 42,
                "selected_conditions": [{"condition_name": c[0]} for c in conds_meta[:6]],
            },
            "rankings": {
                "per_model_condition": {
                    mk: {"occlusion_s3": {"zero_prediction_classes": []}}
                    for mk in ("v1_baseline", "v2_augmented", "v3_illumination")
                }
            },
            "three_way_comparison": {
                "per_class_summary": per_cls,
                "per_condition_findings": {
                    "low_light_s3": {"v3_improves_f1_over_both_count": 20, "v3_regresses_f1_vs_both_count": 5}
                },
                "overall_severe_findings": {
                    "v3_improves_mean_severe_f1_over_both": per_cls[:15],
                    "v3_regresses_mean_severe_f1_vs_both": [],
                    "all_three_models_struggle_top15": per_cls[:10],
                    "largest_mean_recall_drops_top15": per_cls[:10],
                    "consistently_strong_top10": per_cls[-10:],
                },
            },
            "visual_category_summary": cat_sum,
            "confusions": {
                "global_severe_recurring_top25": [
                    {
                        "true_class_id": 4,
                        "true_class_name": "Speed limit (70 km/h)",
                        "predicted_class_id": 7,
                        "predicted_class_name": "Speed limit (100 km/h)",
                        "combined_severe_count": 100,
                        "v1_total_severe_count": 50,
                        "v2_total_severe_count": 30,
                        "v3_total_severe_count": 20,
                    }
                ],
                "recurring_by_condition": {"clean": []},
            },
        },
    )

    # 5. Grad-CAM summary
    prog = [
        {
            "sample_index": 93,
            "condition_name": cond,
            "model_key": mk,
            "center_16x16_mass_fraction": 0.48,
            "is_correct": True,
        }
        for cond in ("clean", "low_light_s3")
        for mk in ("v1_baseline", "v2_augmented", "v3_illumination")
    ]
    _write_json(
        reports_dir / REQUIRED_SOURCE_FILES["gradcam_experiment"],
        {
            "metadata": {"target_layer": "block3.3", "seed": 42, "sample_count": 16},
            "cases": prog,
            "progression_records": prog,
        },
    )

    # 6. Faithfulness summary
    def _grp(n: int) -> dict:
        stat_one = {"n": n, "mean": 0.2, "std": 0.1, "median": 0.18, "iqr": 0.1, "ci95": [0.15, 0.25]}
        return {
            "n": n,
            "orig_prob": {"n": n, "mean": 0.7, "std": 0.2, "median": 0.72, "iqr": 0.3, "ci95": [0.65, 0.75]},
            "accuracy_rate": 0.5,
            "deletion": {
                s: {
                    "deletion_auc": {**stat_one, "mean": 0.1 if s == "high_gradcam" else 0.3},
                    "prob_drop_at_20pct": stat_one,
                    "prob_drop_at_50pct": stat_one,
                    "logit_drop_at_50pct": stat_one,
                    "pred_change_rate_20pct": 0.8,
                    "pred_change_rate_50pct": 0.9,
                }
                for s in ("high_gradcam", "random", "uniform_spatial", "low_gradcam")
            },
            "insertion": {
                s: {"insertion_auc": {**stat_one, "mean": 0.5 if s == "high_gradcam" else 0.2}}
                for s in ("high_gradcam", "random", "low_gradcam")
            },
            "paired_comparisons": {
                "del_auc_gap_random_minus_high": {**stat_one, "win_rate_high_faster_drop": 0.85},
                "del_auc_gap_low_minus_high": {**stat_one, "win_rate_high_faster_drop": 0.95},
                "ins_auc_gap_high_minus_low": {**stat_one, "win_rate_high_faster_recovery": 0.95},
            },
        }

    _write_json(
        reports_dir / REQUIRED_SOURCE_FILES["gradcam_faithfulness"],
        {
            "metadata": {
                "unique_test_samples": 60,
                "total_evaluations": 1080,
                "patch_size": 4,
                "random_trials_per_sample": 3,
                "seed": 42,
                "target_layer": "block3.3",
                "explanation_target": "predicted_class",
                "perturbation_method": "zero_in_normalized_space",
                "perturbation_limitations": "Synthetic grid boundary effects.",
                "conditions": ["clean", "low_light_s3"],
            },
            "statistical_summary": {
                "overall_pooled": _grp(1080),
                "by_model": {mk: _grp(360) for mk in ("v1_baseline", "v2_augmented", "v3_illumination")},
                "by_condition": {c: _grp(180) for c in ("clean", "low_light_s3")},
                "by_correctness": {"correct": _grp(500), "misclassified": _grp(580)},
                "by_confidence_stratum": {"high (>=0.85)": _grp(400)},
                "by_robustness_group": {"resilient": _grp(300)},
                "high_confidence_misclassified": _grp(80),
            },
            "mean_curves_by_model": {
                mk: {
                    "deletion": {s: {"prob": [0.7 - 0.06 * i for i in range(11)]} for s in ("high_gradcam", "uniform_spatial", "random", "low_gradcam")},
                    "insertion": {"high_gradcam": {"prob": [0.05 + 0.06 * i for i in range(11)]}},
                }
                for mk in ("v1_baseline", "v2_augmented", "v3_illumination")
            },
        },
    )


def test_registry_aggregation_and_consolidation_outputs(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    output_dir = tmp_path / "out"
    _create_synthetic_source_tree(reports_dir)

    res = generate_research_consolidation(
        reports_dir=reports_dir,
        artifacts_dir=None,
        output_dir=output_dir,
    )
    reg = res["registry"]
    assert len(reg.clean_comparison) == 3
    assert len(reg.robustness_16_conditions) == 16
    assert len(reg.corruption_category_comparison) == 5
    assert len(reg.class_wise_summary) == 43
    assert len(reg.experiments) == 12

    # Check exact delta calculation without rounding drift
    assert np.isclose(reg.overall_corrupted_summary["v3_minus_v1_pp"], 6.0, atol=1e-9)
    assert np.isclose(reg.overall_corrupted_summary["v2_minus_v1_pp"], 4.0, atol=1e-9)

    report_text = Path(res["report_path"]).read_text(encoding="utf-8")
    for sec_num in range(1, 20):
        assert f"## {sec_num}." in report_text

    for table_path in res["tables"].values():
        assert Path(table_path).is_file()
        assert Path(table_path).stat().st_size > 0
    for fig_path in res["figures"].values():
        assert Path(fig_path).is_file()
        assert Path(fig_path).stat().st_size > 0


def test_missing_and_invalid_source_handling(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    _create_synthetic_source_tree(reports_dir)
    (reports_dir / REQUIRED_SOURCE_FILES["v3_clean_test"]).unlink()

    with pytest.raises(FileNotFoundError):
        build_experiment_registry(reports_dir=reports_dir, artifacts_dir=None)

    exit_code = main(
        [
            "--reports-dir",
            str(reports_dir),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert exit_code == 1

    # Restore empty bad JSON
    (reports_dir / REQUIRED_SOURCE_FILES["v3_clean_test"]).write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        build_experiment_registry(reports_dir=reports_dir, artifacts_dir=None)


def test_real_workspace_registry_consistency_if_present() -> None:
    if not (DEFAULT_REPORTS_DIR / REQUIRED_SOURCE_FILES["gradcam_faithfulness"]).is_file():
        pytest.skip("Real experiment reports directory not populated.")

    reg = build_experiment_registry()
    v1_clean = json.loads((DEFAULT_REPORTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    v3_clean = json.loads((DEFAULT_REPORTS_DIR / "illumination_test_test_metrics.json").read_text(encoding="utf-8"))
    by_mk = {r["model_key"]: r for r in reg.clean_comparison}

    assert np.isclose(by_mk["v1_baseline"]["test_accuracy"], v1_clean["test_accuracy"], atol=1e-12)
    assert np.isclose(by_mk["v3_illumination"]["test_accuracy"], v3_clean["test_accuracy"], atol=1e-12)
    assert len(reg.robustness_16_conditions) == 16
    assert len(reg.class_wise_summary) == 43
