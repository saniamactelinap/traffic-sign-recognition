"""Unit tests for external dataset validation (BelgiumTSC -> GTSRB taxonomy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ml.evaluation.class_robustness import ModelVariantSpec
from ml.evaluation.external_validation import (
    BELGIUMTSC_MAPPING_SPECS,
    ExternalMappedDataset,
    ExternalMappingEntry,
    compute_subset_bootstrap_cis,
    compute_subset_classification_metrics,
    discover_belgiumtsc_samples,
    validate_external_mapping,
)
from ml.models.cnn import TrafficSignCNN


def _create_dummy_ppm(path: Path, size: tuple[int, int] = (48, 48), color: tuple[int, int, int] = (120, 40, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    img.save(path, format="PPM")
    img.close()


def test_mapping_registry_bijectivity_and_validation() -> None:
    by_ext = validate_external_mapping(BELGIUMTSC_MAPPING_SPECS)
    assert len(by_ext) == 62
    mapped = [e for e in BELGIUMTSC_MAPPING_SPECS if e.mapped]
    assert len(mapped) == 20
    # Speed limits (00032) and multi-direction arrows (00035) are strictly excluded
    assert by_ext[32].mapped is False
    assert by_ext[35].mapped is False
    assert by_ext[19].gtsrb_id == 13  # Yield
    assert by_ext[21].gtsrb_id == 14  # Stop

    # Duplicate GTSRB target must raise ValueError
    bad_dup = (
        ExternalMappingEntry(0, "00000", "A", True, 13, "Yield", "dup"),
        ExternalMappingEntry(1, "00001", "B", True, 13, "Yield", "dup"),
    )
    with pytest.raises(ValueError):
        validate_external_mapping(bad_dup)

    # Invalid GTSRB ID must raise ValueError
    bad_id = (ExternalMappingEntry(0, "00000", "A", True, 99, "Invalid", "bad"),)
    with pytest.raises(ValueError):
        validate_external_mapping(bad_id)


def test_discover_belgiumtsc_samples_mapped_unmapped_empty_and_missing(tmp_path: Path) -> None:
    root = tmp_path / "Testing"
    _create_dummy_ppm(root / "00019" / "img1.ppm", size=(40, 44))  # mapped -> 13 Yield
    _create_dummy_ppm(root / "00021" / "img2.ppm", size=(52, 50))  # mapped -> 14 Stop
    _create_dummy_ppm(root / "00032" / "img3.ppm", size=(36, 36))  # excluded speed super-class
    (root / "00009").mkdir(parents=True, exist_ok=True)  # empty folder

    samples, inv = discover_belgiumtsc_samples(root, BELGIUMTSC_MAPPING_SPECS)
    assert inv["total_images"] == 3
    assert inv["retained_images"] == 2
    assert inv["excluded_images"] == 1
    assert inv["empty_folders"] == 1
    assert inv["mapped_class_count"] == 2
    assert sorted(s["gtsrb_id"] for s in samples) == [13, 14]

    # Empty testing dir -> ValueError
    empty_root = tmp_path / "EmptyTesting"
    empty_root.mkdir()
    with pytest.raises(ValueError):
        discover_belgiumtsc_samples(empty_root, BELGIUMTSC_MAPPING_SPECS)

    # Missing dir -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        discover_belgiumtsc_samples(tmp_path / "MissingTesting", BELGIUMTSC_MAPPING_SPECS)

    # Bad folder name -> ValueError
    bad_root = tmp_path / "BadTesting"
    _create_dummy_ppm(bad_root / "not_an_id" / "img.ppm")
    with pytest.raises(ValueError):
        discover_belgiumtsc_samples(bad_root, BELGIUMTSC_MAPPING_SPECS)


def test_preprocessing_tensor_shape_and_determinism(tmp_path: Path) -> None:
    root = tmp_path / "Testing"
    _create_dummy_ppm(root / "00019" / "a.ppm", size=(64, 58), color=(200, 30, 30))
    _create_dummy_ppm(root / "00021" / "b.ppm", size=(28, 30), color=(30, 180, 30))
    samples, _ = discover_belgiumtsc_samples(root, BELGIUMTSC_MAPPING_SPECS)

    ds = ExternalMappedDataset(samples)
    assert len(ds) == 2
    x0, y0 = ds[0]
    assert x0.shape == (3, 32, 32)
    assert x0.dtype == torch.float32
    assert -1.01 <= float(x0.min()) <= float(x0.max()) <= 1.01
    assert y0 in (13, 14)

    # Deterministic model forward pass on CPU
    torch.manual_seed(0)
    m = TrafficSignCNN(num_classes=43)
    m.eval()
    with torch.inference_mode():
        out1 = m(x0.unsqueeze(0))
        out2 = m(x0.unsqueeze(0))
    assert torch.allclose(out1, out2)

    # Missing file inside dataset raises FileNotFoundError
    Path(samples[0]["image_path"]).unlink()
    with pytest.raises(FileNotFoundError):
        _ = ds[0]


def test_subset_metrics_confusion_matrices_and_bootstrap_reproducibility() -> None:
    # Active mapped ground-truth IDs = [13, 14], while predictions also spill into unmapped ID 2
    y_true = np.array([13, 13, 13, 14, 14, 14, 13, 14], dtype=np.int64)
    y_pred_a = np.array([13, 13, 13, 14, 14, 2, 13, 14], dtype=np.int64)  # 7/8 right, 1 unmapped spill (2)
    y_pred_b = np.array([13, 14, 2, 14, 13, 2, 13, 14], dtype=np.int64)   # 5/8 right, 2 unmapped spills

    res = compute_subset_classification_metrics(y_true, y_pred_a, eval_class_ids=[13, 14], num_output_classes=43)
    sk_p, sk_r, sk_f1, _ = precision_recall_fscore_support(
        y_true, y_pred_a, labels=[13, 14], average="macro", zero_division=0
    )
    assert np.isclose(res["accuracy"], accuracy_score(y_true, y_pred_a))
    assert np.isclose(res["macro_precision"], sk_p)
    assert np.isclose(res["macro_recall"], sk_r)
    assert np.isclose(res["macro_f1"], sk_f1)
    assert res["out_of_taxonomy_pred_count"] == 1
    assert np.isclose(res["out_of_taxonomy_pred_rate"], 1.0 / 8.0)
    assert res["cm_mapped_vs_all43"].shape == (2, 43)
    assert res["cm_mapped_square"].shape == (2, 2)

    variants = (
        ModelVariantSpec("v1_baseline", "Baseline (V1)", Path("v1.pt"), None),
        ModelVariantSpec("v2_augmented", "Standard Aug (V2)", Path("v2.pt"), None),
        ModelVariantSpec("v3_illumination", "Illum-Aware Aug (V3)", Path("v3.pt"), None),
    )
    preds = {"v1_baseline": y_pred_b, "v2_augmented": y_pred_a, "v3_illumination": y_pred_a}
    ci1, p1 = compute_subset_bootstrap_cis(y_true, preds, [13, 14], variants, n_bootstrap=200, seed=42)
    ci2, p2 = compute_subset_bootstrap_cis(y_true, preds, [13, 14], variants, n_bootstrap=200, seed=42)
    assert len(p1) == 9  # 3 contrasts x 3 metrics
    for a, b in zip(ci1, ci2):
        assert np.isclose(a["observed"], b["observed"])
        assert np.isclose(a["ci_low"], b["ci_low"])
        assert np.isclose(a["ci_high"], b["ci_high"])


def test_invalid_metric_and_dataset_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compute_subset_classification_metrics([], [0], eval_class_ids=[0])
    with pytest.raises(ValueError):
        compute_subset_classification_metrics([13, 14], [13], eval_class_ids=[13, 14])
    with pytest.raises(ValueError):
        compute_subset_classification_metrics([13, 99], [13, 14], eval_class_ids=[13, 14])
    with pytest.raises(ValueError):
        compute_subset_classification_metrics([13, 14], [13, 99], eval_class_ids=[13, 14], num_output_classes=43)
    with pytest.raises(ValueError):
        ExternalMappedDataset([])
