"""Reusable experiment registry and exact result aggregation from existing artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR: Path = PROJECT_ROOT / "artifacts" / "reports"
DEFAULT_ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

REQUIRED_SOURCE_FILES: dict[str, str] = {
    "v1_train_history": "training_history.json",
    "v2_train_history": "augmented_training_history.json",
    "v3_train_history": "illumination_training_history.json",
    "v1_clean_test": "test_metrics.json",
    "v2_clean_test": "augmented_test_metrics.json",
    "v3_clean_test": "illumination_test_test_metrics.json",
    "v1_robustness": "robustness_results.json",
    "v2_robustness": "augmented_robustness_results.json",
    "v3_robustness": "illumination_robustness_results.json",
    "class_robustness": "class_robustness_analysis.json",
    "gradcam_experiment": "gradcam/gradcam_experiment_summary.json",
    "gradcam_faithfulness": "gradcam_faithfulness/faithfulness_summary.json",
}

MODEL_VARIANTS: tuple[dict[str, str], ...] = (
    {
        "key": "v1_baseline",
        "name": "Variant 1 — Baseline CNN",
        "short_label": "Baseline (V1)",
        "train_transform": "Deterministic resize/normalize (no training augmentation)",
        "checkpoint_rel": "checkpoints/best_model.pt",
        "train_key": "v1_train_history",
        "clean_key": "v1_clean_test",
        "robust_key": "v1_robustness",
    },
    {
        "key": "v2_augmented",
        "name": "Variant 2 — Standard Augmented CNN",
        "short_label": "Standard Aug (V2)",
        "train_transform": "get_train_transforms() (affine +/-10deg/8%, brightness/contrast 0.25, blur p=0.2, erase p=0.2)",
        "checkpoint_rel": "checkpoints_augmented/best_model.pt",
        "train_key": "v2_train_history",
        "clean_key": "v2_clean_test",
        "robust_key": "v2_robustness",
    },
    {
        "key": "v3_illumination",
        "name": "Variant 3 — Illumination-Aware Augmented CNN",
        "short_label": "Illum-Aware Aug (V3)",
        "train_transform": "get_train_transforms_illumination() (brightness (0.40,1.20), contrast (0.70,1.30), RandomGamma (0.80,1.35) p=0.30, shared affine/blur/erase)",
        "checkpoint_rel": "checkpoints_illumination/best_model.pt",
        "train_key": "v3_train_history",
        "clean_key": "v3_clean_test",
        "robust_key": "v3_robustness",
    },
)

CORRUPTION_CATEGORIES: tuple[str, ...] = (
    "low_light",
    "gaussian_blur",
    "gaussian_noise",
    "occlusion",
    "rotation",
)


@dataclass(frozen=True)
class ExperimentRecord:
    """Structured metadata and metric summary for a single logged research experiment."""

    experiment_id: str
    stage: str
    model_variant: str
    dataset_split: str
    evaluation_conditions: list[str]
    metrics: dict[str, Any]
    checkpoint_references: list[str]
    checkpoint_sha256: dict[str, Optional[str]]
    seed: Optional[int]
    source_file: str
    source_file_mtime_utc: str
    limitations: list[str]


@dataclass(frozen=True)
class ExperimentRegistry:
    """Consolidated research registry holding exact aggregated tables and metadata."""

    generated_at_utc: str
    reports_dir: str
    source_files: dict[str, dict[str, Any]]
    experiments: list[ExperimentRecord]
    clean_comparison: list[dict[str, Any]]
    robustness_16_conditions: list[dict[str, Any]]
    corruption_category_comparison: list[dict[str, Any]]
    overall_corrupted_summary: dict[str, Any]
    class_wise_summary: list[dict[str, Any]]
    class_wise_highlights: dict[str, Any]
    gradcam_summary: dict[str, Any]
    gradcam_faithfulness_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize registry into a JSON-compatible dictionary."""
        return {
            "generated_at_utc": self.generated_at_utc,
            "reports_dir": self.reports_dir,
            "source_files": self.source_files,
            "experiments": [asdict(rec) for rec in self.experiments],
            "clean_comparison": self.clean_comparison,
            "robustness_16_conditions": self.robustness_16_conditions,
            "corruption_category_comparison": self.corruption_category_comparison,
            "overall_corrupted_summary": self.overall_corrupted_summary,
            "class_wise_summary": self.class_wise_summary,
            "class_wise_highlights": self.class_wise_highlights,
            "gradcam_summary": self.gradcam_summary,
            "gradcam_faithfulness_summary": self.gradcam_faithfulness_summary,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _mtime_utc(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _load_required_json(path: Path, required_keys: Sequence[str]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment artifact not found: '{path}'.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{path}': {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object in '{path}', got {type(payload).__name__}.")
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ValueError(f"Missing required keys {missing} in '{path}'.")
    return dict(payload)


def _resolve_checkpoint_hashes(artifacts_dir: Optional[Path]) -> dict[str, Optional[str]]:
    hashes: dict[str, Optional[str]] = {}
    for v in MODEL_VARIANTS:
        rel = v["checkpoint_rel"]
        if artifacts_dir is not None:
            ckpt = artifacts_dir / rel
            hashes[v["key"]] = _sha256_file(ckpt) if ckpt.is_file() else None
        else:
            hashes[v["key"]] = None
    return hashes


def _build_clean_comparison(
    sources: Mapping[str, Mapping[str, Any]],
    ckpt_hashes: Mapping[str, Optional[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for v in MODEL_VARIANTS:
        hist = sources[v["train_key"]]
        clean = sources[v["clean_key"]]
        cfg = hist["config"]
        macro = clean["macro_avg"]
        weighted = clean["weighted_avg"]
        rows.append(
            {
                "model_key": v["key"],
                "model_name": v["name"],
                "short_label": v["short_label"],
                "train_transform": v["train_transform"],
                "epochs": int(cfg["epochs"]),
                "best_epoch": int(hist["best_epoch"]),
                "batch_size": int(cfg["batch_size"]),
                "learning_rate": float(cfg["learning_rate"]),
                "dropout_rate": float(cfg["dropout_rate"]),
                "random_state": int(cfg["random_state"]),
                "best_val_loss": float(hist["best_val_loss"]),
                "best_val_accuracy": float(hist["best_val_accuracy"]),
                "num_test_samples": int(clean["num_samples"]),
                "num_classes": int(clean["num_classes"]),
                "correct_samples": int(clean["correct_samples"]),
                "incorrect_samples": int(clean["incorrect_samples"]),
                "test_accuracy": float(clean["test_accuracy"]),
                "test_loss": float(clean["test_loss"]),
                "macro_precision": float(macro["precision"]),
                "macro_recall": float(macro["recall"]),
                "macro_f1": float(macro["f1_score"]),
                "weighted_precision": float(weighted["precision"]),
                "weighted_recall": float(weighted["recall"]),
                "weighted_f1": float(weighted["f1_score"]),
                "avg_inference_time_ms": float(clean["timing"]["avg_inference_time_ms"]),
                "checkpoint_sha256": ckpt_hashes.get(v["key"]),
            }
        )
    return rows


def _build_robustness_tables(
    sources: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    r1 = sources["v1_robustness"]["conditions"]
    r2 = sources["v2_robustness"]["conditions"]
    r3 = sources["v3_robustness"]["conditions"]

    m1 = {c["condition_name"]: c for c in r1}
    m2 = {c["condition_name"]: c for c in r2}
    m3 = {c["condition_name"]: c for c in r3}
    ordered = [c["condition_name"] for c in r1]
    if ordered != [c["condition_name"] for c in r2] or ordered != [c["condition_name"] for c in r3]:
        raise ValueError("Robustness condition ordering mismatch across V1, V2, and V3 reports.")

    rows_16: list[dict[str, Any]] = []
    for cname in ordered:
        c1, c2, c3 = m1[cname], m2[cname], m3[cname]
        a1, a2, a3 = float(c1["accuracy"]), float(c2["accuracy"]), float(c3["accuracy"])
        f1, f2, f3 = float(c1["macro_f1"]), float(c2["macro_f1"]), float(c3["macro_f1"])
        rows_16.append(
            {
                "condition_name": cname,
                "corruption_type": str(c1["corruption_type"]),
                "severity": int(c1["severity"]),
                "parameter": str(c1["parameter"]),
                "total_samples": int(c1["total_samples"]),
                "v1_accuracy": a1,
                "v2_accuracy": a2,
                "v3_accuracy": a3,
                "v2_minus_v1_pp": (a2 - a1) * 100.0,
                "v3_minus_v1_pp": (a3 - a1) * 100.0,
                "v3_minus_v2_pp": (a3 - a2) * 100.0,
                "v1_macro_f1": f1,
                "v2_macro_f1": f2,
                "v3_macro_f1": f3,
                "v1_test_loss": float(c1["test_loss"]),
                "v2_test_loss": float(c2["test_loss"]),
                "v3_test_loss": float(c3["test_loss"]),
                "v1_correct": int(c1["correct_predictions"]),
                "v2_correct": int(c2["correct_predictions"]),
                "v3_correct": int(c3["correct_predictions"]),
            }
        )

    cat_rows: list[dict[str, Any]] = []
    for ctype in CORRUPTION_CATEGORIES:
        sub = [r for r in rows_16 if r["corruption_type"] == ctype]
        if len(sub) != 3:
            raise ValueError(f"Expected 3 severities for {ctype}, got {len(sub)}.")
        ma1 = float(np.mean([r["v1_accuracy"] for r in sub]))
        ma2 = float(np.mean([r["v2_accuracy"] for r in sub]))
        ma3 = float(np.mean([r["v3_accuracy"] for r in sub]))
        mf1 = float(np.mean([r["v1_macro_f1"] for r in sub]))
        mf2 = float(np.mean([r["v2_macro_f1"] for r in sub]))
        mf3 = float(np.mean([r["v3_macro_f1"] for r in sub]))
        cat_rows.append(
            {
                "corruption_type": ctype,
                "num_severities": len(sub),
                "v1_mean_accuracy": ma1,
                "v2_mean_accuracy": ma2,
                "v3_mean_accuracy": ma3,
                "v2_minus_v1_pp": (ma2 - ma1) * 100.0,
                "v3_minus_v1_pp": (ma3 - ma1) * 100.0,
                "v3_minus_v2_pp": (ma3 - ma2) * 100.0,
                "v1_mean_macro_f1": mf1,
                "v2_mean_macro_f1": mf2,
                "v3_mean_macro_f1": mf3,
            }
        )

    corrupted = [r for r in rows_16 if r["corruption_type"] != "clean"]
    oa1 = float(np.mean([r["v1_accuracy"] for r in corrupted]))
    oa2 = float(np.mean([r["v2_accuracy"] for r in corrupted]))
    oa3 = float(np.mean([r["v3_accuracy"] for r in corrupted]))
    overall = {
        "num_corrupted_conditions": len(corrupted),
        "v1_mean_corrupted_accuracy": oa1,
        "v2_mean_corrupted_accuracy": oa2,
        "v3_mean_corrupted_accuracy": oa3,
        "v2_minus_v1_pp": (oa2 - oa1) * 100.0,
        "v3_minus_v1_pp": (oa3 - oa1) * 100.0,
        "v3_minus_v2_pp": (oa3 - oa2) * 100.0,
        "v1_mean_corrupted_macro_f1": float(np.mean([r["v1_macro_f1"] for r in corrupted])),
        "v2_mean_corrupted_macro_f1": float(np.mean([r["v2_macro_f1"] for r in corrupted])),
        "v3_mean_corrupted_macro_f1": float(np.mean([r["v3_macro_f1"] for r in corrupted])),
        "v3_wins_vs_v1_corrupted": sum(1 for r in corrupted if r["v3_accuracy"] > r["v1_accuracy"]),
        "v3_wins_vs_v2_corrupted": sum(1 for r in corrupted if r["v3_accuracy"] > r["v2_accuracy"]),
        "v3_highest_among_all_corrupted": sum(
            1
            for r in corrupted
            if r["v3_accuracy"] >= r["v1_accuracy"] and r["v3_accuracy"] >= r["v2_accuracy"]
        ),
        "v2_highest_among_all_corrupted": sum(
            1
            for r in corrupted
            if r["v2_accuracy"] >= r["v1_accuracy"] and r["v2_accuracy"] >= r["v3_accuracy"]
        ),
        "v1_highest_among_all_corrupted": sum(
            1
            for r in corrupted
            if r["v1_accuracy"] >= r["v2_accuracy"] and r["v1_accuracy"] >= r["v3_accuracy"]
        ),
    }
    return rows_16, cat_rows, overall


def _build_class_wise_consolidation(
    class_data: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_class = list(class_data["three_way_comparison"]["per_class_summary"])
    overall_sev = class_data["three_way_comparison"]["overall_severe_findings"]
    per_cond = class_data["three_way_comparison"]["per_condition_findings"]

    # Summarize visual categories across the 5 severe conditions
    cat_summary_rows = []
    cat_source = class_data["visual_category_summary"]
    cats = []
    for row in cat_source:
        if row["visual_category"] not in cats:
            cats.append(row["visual_category"])
    for cat in cats:
        entry: dict[str, Any] = {"visual_category": cat}
        for mk in ("v1_baseline", "v2_augmented", "v3_illumination"):
            sub = [
                x
                for x in cat_source
                if x["visual_category"] == cat
                and x["model_key"] == mk
                and x["condition_name"] != "clean"
            ]
            entry[f"{mk}_mean_severe_f1"] = float(np.mean([x["mean_class_f1"] for x in sub]))
            entry[f"{mk}_mean_severe_recall"] = float(np.mean([x["mean_class_recall"] for x in sub]))
        cat_summary_rows.append(entry)

    # Zero-prediction class counts
    zero_pred_summary = {
        mk: {
            cond: [z["class_id"] for z in cond_info["zero_prediction_classes"]]
            for cond, cond_info in cond_map.items()
            if cond_info["zero_prediction_classes"]
        }
        for mk, cond_map in class_data["rankings"]["per_model_condition"].items()
    }

    highlights = {
        "v3_improves_mean_severe_f1_over_both_count": len(overall_sev["v3_improves_mean_severe_f1_over_both"]),
        "v3_regresses_mean_severe_f1_vs_both_count": len(overall_sev["v3_regresses_mean_severe_f1_vs_both"]),
        "v3_improves_top5": overall_sev["v3_improves_mean_severe_f1_over_both"][:5],
        "v3_regresses_top5": overall_sev["v3_regresses_mean_severe_f1_vs_both"][:5],
        "most_vulnerable_10": overall_sev["all_three_models_struggle_top15"][:10],
        "largest_mean_recall_drops_10": overall_sev["largest_mean_recall_drops_top15"][:10],
        "consistently_strong_10": overall_sev["consistently_strong_top10"][:10],
        "per_condition_v3_f1_win_loss": {
            cond: {
                "improves_over_both": info["v3_improves_f1_over_both_count"],
                "regresses_vs_both": info["v3_regresses_f1_vs_both_count"],
            }
            for cond, info in per_cond.items()
            if cond != "clean"
        },
        "visual_category_severe_summary": cat_summary_rows,
        "zero_prediction_classes": zero_pred_summary,
        "global_top_10_severe_confusion_pairs": class_data["confusions"]["global_severe_recurring_top25"][:10],
        "per_condition_top_3_confusion_pairs": {
            cond: pairs[:3]
            for cond, pairs in class_data["confusions"]["recurring_by_condition"].items()
        },
    }
    return per_class, highlights


def _build_gradcam_consolidation(gradcam_data: Mapping[str, Any]) -> dict[str, Any]:
    meta = gradcam_data["metadata"]
    cases = gradcam_data["cases"]
    prog = gradcam_data["progression_records"]
    conds = []
    for r in prog:
        if r["condition_name"] not in conds:
            conds.append(r["condition_name"])

    prog_by_condition = []
    for cond in conds:
        row: dict[str, Any] = {"condition_name": cond}
        for mk in ("v1_baseline", "v2_augmented", "v3_illumination"):
            sub = [r for r in prog if r["condition_name"] == cond and r["model_key"] == mk]
            row[f"{mk}_mean_center_16x16_fraction"] = float(
                np.mean([r["center_16x16_mass_fraction"] for r in sub])
            )
            row[f"{mk}_correct_count"] = sum(1 for r in sub if r["is_correct"])
            row[f"{mk}_total_count"] = len(sub)
        prog_by_condition.append(row)

    correctness_center = {}
    for mk in ("v1_baseline", "v2_augmented", "v3_illumination"):
        ok_vals = [r["center_16x16_mass_fraction"] for r in prog if r["model_key"] == mk and r["is_correct"]]
        err_vals = [r["center_16x16_mass_fraction"] for r in prog if r["model_key"] == mk and not r["is_correct"]]
        correctness_center[mk] = {
            "correct_n": len(ok_vals),
            "correct_mean_center_fraction": float(np.mean(ok_vals)) if ok_vals else None,
            "misclassified_n": len(err_vals),
            "misclassified_mean_center_fraction": float(np.mean(err_vals)) if err_vals else None,
        }

    return {
        "target_layer": meta["target_layer"],
        "seed": int(meta["seed"]),
        "num_cases": int(meta["sample_count"]),
        "total_case_model_explanations": len(cases),
        "progression_sample_indices": sorted({int(r["sample_index"]) for r in prog}),
        "progression_by_condition": prog_by_condition,
        "progression_correctness_center_attention": correctness_center,
        "cases": cases,
    }


def _build_faithfulness_consolidation(faith_data: Mapping[str, Any]) -> dict[str, Any]:
    meta = faith_data["metadata"]
    stat = faith_data["statistical_summary"]
    return {
        "metadata": {
            "unique_test_samples": int(meta["unique_test_samples"]),
            "total_evaluations": int(meta["total_evaluations"]),
            "patch_size": int(meta["patch_size"]),
            "random_trials_per_sample": int(meta["random_trials_per_sample"]),
            "seed": int(meta["seed"]),
            "target_layer": meta["target_layer"],
            "explanation_target": meta["explanation_target"],
            "perturbation_method": meta["perturbation_method"],
            "perturbation_limitations": meta["perturbation_limitations"],
            "conditions": meta["conditions"],
        },
        "overall_pooled": stat["overall_pooled"],
        "by_model": stat["by_model"],
        "by_condition": stat["by_condition"],
        "by_correctness": stat["by_correctness"],
        "by_confidence_stratum": stat["by_confidence_stratum"],
        "by_robustness_group": stat["by_robustness_group"],
        "high_confidence_misclassified": stat["high_confidence_misclassified"],
        "mean_curves_by_model": faith_data.get("mean_curves_by_model", {}),
    }


def _build_experiment_records(
    reports_dir: Path,
    sources: Mapping[str, Mapping[str, Any]],
    file_info: Mapping[str, Mapping[str, Any]],
    ckpt_hashes: Mapping[str, Optional[str]],
    clean_rows: Sequence[Mapping[str, Any]],
    robust_overall: Mapping[str, Any],
    class_highlights: Mapping[str, Any],
    gradcam_summary: Mapping[str, Any],
    faith_summary: Mapping[str, Any],
) -> list[ExperimentRecord]:
    records: list[ExperimentRecord] = []
    clean_by_key = {r["model_key"]: r for r in clean_rows}

    for v in MODEL_VARIANTS:
        mk = v["key"]
        hist_key = v["train_key"]
        clean_key = v["clean_key"]
        rob_key = v["robust_key"]
        c_row = clean_by_key[mk]
        r_data = sources[rob_key]

        records.append(
            ExperimentRecord(
                experiment_id=f"{mk}_training",
                stage="training",
                model_variant=v["name"],
                dataset_split="GTSRB train (80/20 stratified split)",
                evaluation_conditions=[v["train_transform"]],
                metrics={
                    "epochs": c_row["epochs"],
                    "best_epoch": c_row["best_epoch"],
                    "best_val_loss": c_row["best_val_loss"],
                    "best_val_accuracy": c_row["best_val_accuracy"],
                },
                checkpoint_references=[f"artifacts/{v['checkpoint_rel']}"],
                checkpoint_sha256={mk: ckpt_hashes.get(mk)},
                seed=c_row["random_state"],
                source_file=str(reports_dir / REQUIRED_SOURCE_FILES[hist_key]),
                source_file_mtime_utc=file_info[hist_key]["mtime_utc"],
                limitations=[
                    "3-epoch (V1) vs 5-epoch (V2/V3) training budget differs between baseline and augmented variants.",
                    "Validation split derives from training distribution.",
                ],
            )
        )
        records.append(
            ExperimentRecord(
                experiment_id=f"{mk}_clean_test",
                stage="clean_evaluation",
                model_variant=v["name"],
                dataset_split="GTSRB official test split (12,630 images, 43 classes)",
                evaluation_conditions=["clean"],
                metrics={
                    "test_accuracy": c_row["test_accuracy"],
                    "test_loss": c_row["test_loss"],
                    "macro_precision": c_row["macro_precision"],
                    "macro_recall": c_row["macro_recall"],
                    "macro_f1": c_row["macro_f1"],
                    "weighted_f1": c_row["weighted_f1"],
                },
                checkpoint_references=[f"artifacts/{v['checkpoint_rel']}"],
                checkpoint_sha256={mk: ckpt_hashes.get(mk)},
                seed=None,
                source_file=str(reports_dir / REQUIRED_SOURCE_FILES[clean_key]),
                source_file_mtime_utc=file_info[clean_key]["mtime_utc"],
                limitations=[
                    "Pre-cropped 32x32 GTSRB benchmark does not include full-scene object detection errors.",
                ],
            )
        )
        prefix = mk.split("_")[0]  # v1, v2, v3
        records.append(
            ExperimentRecord(
                experiment_id=f"{mk}_robustness_16",
                stage="corruption_robustness",
                model_variant=v["name"],
                dataset_split="GTSRB official test split (12,630 images x 16 conditions)",
                evaluation_conditions=[c["condition_name"] for c in r_data["conditions"]],
                metrics={
                    "num_conditions": int(r_data["num_conditions"]),
                    "clean_accuracy": float(r_data["clean_baseline"]["accuracy"]),
                    "mean_corrupted_accuracy": float(robust_overall[f"{prefix}_mean_corrupted_accuracy"]),
                    "mean_corrupted_macro_f1": float(robust_overall[f"{prefix}_mean_corrupted_macro_f1"]),
                },
                checkpoint_references=[f"artifacts/{v['checkpoint_rel']}"],
                checkpoint_sha256={mk: ckpt_hashes.get(mk)},
                seed=int(r_data["seed"]),
                source_file=str(reports_dir / REQUIRED_SOURCE_FILES[rob_key]),
                source_file_mtime_utc=file_info[rob_key]["mtime_utc"],
                limitations=[
                    "Synthetic pixel/geometric corruptions (PIL) approximate rather than replicate physical camera/weather degradations.",
                ],
            )
        )

    records.append(
        ExperimentRecord(
            experiment_id="task24_class_wise_robustness",
            stage="class_wise_diagnostic",
            model_variant="All 3 Variants (V1, V2, V3)",
            dataset_split="GTSRB official test split (12,630 images x 6 severe/clean conditions)",
            evaluation_conditions=[c["condition_name"] for c in sources["class_robustness"]["metadata"]["selected_conditions"]],
            metrics={
                "num_classes": 43,
                "v3_improves_mean_severe_f1_over_both": class_highlights["v3_improves_mean_severe_f1_over_both_count"],
                "v3_regresses_mean_severe_f1_vs_both": class_highlights["v3_regresses_mean_severe_f1_vs_both_count"],
                "most_vulnerable_class_id": class_highlights["most_vulnerable_10"][0]["class_id"],
                "most_vulnerable_class_mean_f1": class_highlights["most_vulnerable_10"][0]["mean_3model_severe_f1"],
            },
            checkpoint_references=[f"artifacts/{v['checkpoint_rel']}" for v in MODEL_VARIANTS],
            checkpoint_sha256=dict(ckpt_hashes),
            seed=int(sources["class_robustness"]["metadata"]["seed"]),
            source_file=str(reports_dir / REQUIRED_SOURCE_FILES["class_robustness"]),
            source_file_mtime_utc=file_info["class_robustness"]["mtime_utc"],
            limitations=[
                "Some GTSRB classes have small test support (60 samples), increasing variance on severe subsets.",
            ],
        )
    )
    records.append(
        ExperimentRecord(
            experiment_id="task25_gradcam_explainability",
            stage="gradcam_visual",
            model_variant="All 3 Variants (V1, V2, V3)",
            dataset_split="GTSRB official test split (16 curated reproducible cases + 3 6-condition progressions)",
            evaluation_conditions=["clean", "low_light_s3", "gaussian_blur_s3", "gaussian_noise_s3", "occlusion_s3", "rotation_s3"],
            metrics={
                "target_layer": gradcam_summary["target_layer"],
                "num_cases": gradcam_summary["num_cases"],
                "total_case_model_explanations": gradcam_summary["total_case_model_explanations"],
            },
            checkpoint_references=[f"artifacts/{v['checkpoint_rel']}" for v in MODEL_VARIANTS],
            checkpoint_sha256=dict(ckpt_hashes),
            seed=gradcam_summary["seed"],
            source_file=str(reports_dir / REQUIRED_SOURCE_FILES["gradcam_experiment"]),
            source_file_mtime_utc=file_info["gradcam_experiment"]["mtime_utc"],
            limitations=[
                "Grad-CAM at block3.3 operates at coarse 8x8 resolution upsampled 4x to 32x32 and shows correlated sensitivity rather than causal reasoning.",
            ],
        )
    )
    f_meta = faith_summary["metadata"]
    f_pool = faith_summary["overall_pooled"]
    records.append(
        ExperimentRecord(
            experiment_id="task26_gradcam_faithfulness",
            stage="gradcam_faithfulness",
            model_variant="All 3 Variants (V1, V2, V3)",
            dataset_split="GTSRB official test split (60 stratified samples x 6 conditions x 3 models = 1,080 evaluations)",
            evaluation_conditions=list(f_meta["conditions"]),
            metrics={
                "total_evaluations": f_meta["total_evaluations"],
                "pooled_high_deletion_auc_mean": f_pool["deletion"]["high_gradcam"]["deletion_auc"]["mean"],
                "pooled_random_deletion_auc_mean": f_pool["deletion"]["random"]["deletion_auc"]["mean"],
                "pooled_low_deletion_auc_mean": f_pool["deletion"]["low_gradcam"]["deletion_auc"]["mean"],
                "pooled_high_insertion_auc_mean": f_pool["insertion"]["high_gradcam"]["insertion_auc"]["mean"],
                "pooled_random_minus_high_gap_mean": f_pool["paired_comparisons"]["del_auc_gap_random_minus_high"]["mean"],
                "pooled_low_minus_high_gap_mean": f_pool["paired_comparisons"]["del_auc_gap_low_minus_high"]["mean"],
            },
            checkpoint_references=[f"artifacts/{v['checkpoint_rel']}" for v in MODEL_VARIANTS],
            checkpoint_sha256=dict(ckpt_hashes),
            seed=f_meta["seed"],
            source_file=str(reports_dir / REQUIRED_SOURCE_FILES["gradcam_faithfulness"]),
            source_file_mtime_utc=file_info["gradcam_faithfulness"]["mtime_utc"],
            limitations=[f_meta["perturbation_limitations"]],
        )
    )
    return records


def build_experiment_registry(
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    artifacts_dir: Optional[Union[str, Path]] = DEFAULT_ARTIFACTS_DIR,
) -> ExperimentRegistry:
    """Load, validate, and consolidate all GTSRB experiment outputs without modifying sources."""
    rdir = Path(reports_dir).expanduser().resolve()
    adir = Path(artifacts_dir).expanduser().resolve() if artifacts_dir is not None else None

    schema_requirements: dict[str, tuple[str, ...]] = {
        "v1_train_history": ("best_epoch", "best_val_loss", "best_val_accuracy", "config"),
        "v2_train_history": ("best_epoch", "best_val_loss", "best_val_accuracy", "config"),
        "v3_train_history": ("best_epoch", "best_val_loss", "best_val_accuracy", "config"),
        "v1_clean_test": ("test_accuracy", "test_loss", "macro_avg", "weighted_avg", "num_samples"),
        "v2_clean_test": ("test_accuracy", "test_loss", "macro_avg", "weighted_avg", "num_samples"),
        "v3_clean_test": ("test_accuracy", "test_loss", "macro_avg", "weighted_avg", "num_samples"),
        "v1_robustness": ("conditions", "clean_baseline", "num_conditions", "seed"),
        "v2_robustness": ("conditions", "clean_baseline", "num_conditions", "seed"),
        "v3_robustness": ("conditions", "clean_baseline", "num_conditions", "seed"),
        "class_robustness": ("metadata", "rankings", "three_way_comparison", "visual_category_summary", "confusions"),
        "gradcam_experiment": ("metadata", "cases", "progression_records"),
        "gradcam_faithfulness": ("metadata", "statistical_summary"),
    }

    sources: dict[str, dict[str, Any]] = {}
    file_info: dict[str, dict[str, Any]] = {}
    for key, rel_path in REQUIRED_SOURCE_FILES.items():
        path = rdir / rel_path
        sources[key] = _load_required_json(path, schema_requirements[key])
        file_info[key] = {
            "relative_path": rel_path,
            "resolved_path": str(path),
            "sha256": _sha256_file(path),
            "mtime_utc": _mtime_utc(path),
            "size_bytes": int(path.stat().st_size),
        }

    ckpt_hashes = _resolve_checkpoint_hashes(adir)
    clean_rows = _build_clean_comparison(sources, ckpt_hashes)
    rows_16, cat_rows, robust_overall = _build_robustness_tables(sources)
    class_rows, class_highlights = _build_class_wise_consolidation(sources["class_robustness"])
    gradcam_summary = _build_gradcam_consolidation(sources["gradcam_experiment"])
    faith_summary = _build_faithfulness_consolidation(sources["gradcam_faithfulness"])

    experiments = _build_experiment_records(
        reports_dir=rdir,
        sources=sources,
        file_info=file_info,
        ckpt_hashes=ckpt_hashes,
        clean_rows=clean_rows,
        robust_overall=robust_overall,
        class_highlights=class_highlights,
        gradcam_summary=gradcam_summary,
        faith_summary=faith_summary,
    )

    return ExperimentRegistry(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        reports_dir=str(rdir),
        source_files=file_info,
        experiments=experiments,
        clean_comparison=clean_rows,
        robustness_16_conditions=rows_16,
        corruption_category_comparison=cat_rows,
        overall_corrupted_summary=robust_overall,
        class_wise_summary=class_rows,
        class_wise_highlights=class_highlights,
        gradcam_summary=gradcam_summary,
        gradcam_faithfulness_summary=faith_summary,
    )


__all__ = [
    "CORRUPTION_CATEGORIES",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_REPORTS_DIR",
    "ExperimentRecord",
    "ExperimentRegistry",
    "MODEL_VARIANTS",
    "REQUIRED_SOURCE_FILES",
    "build_experiment_registry",
]
