"""Unit tests for confidence calibration and selective prediction metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ml.evaluation.calibration import (
    analyze_confident_incorrect,
    compute_ece_and_mce,
    compute_multiclass_brier_score,
    compute_nll,
    compute_risk_coverage_curve,
    compute_threshold_metrics,
    evaluate_calibration_from_logits,
    extract_probabilities_and_correctness,
)


def test_probability_and_confidence_extraction() -> None:
    logits = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]])
    targets = np.array([0, 1, 0])
    probs, preds, confs, corr = extract_probabilities_and_correctness(logits, targets)

    assert probs.shape == (3, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.array_equal(preds, np.array([0, 1, 2]))
    assert np.allclose(confs, probs[np.arange(3), preds])
    assert np.array_equal(corr, np.array([1.0, 1.0, 0.0]))


def test_ece_mce_and_empty_bin_behavior() -> None:
    # Two samples in bin 9 [0.9, 1.0]: confs=[0.95, 0.95], corr=[1, 0] -> acc=0.5, gap=0.45
    # Two samples in bin 0 [0.0, 0.1]: confs=[0.05, 0.05], corr=[0, 0] -> acc=0.0, gap=0.05
    # Middle bins 1..8 are completely empty!
    confs = np.array([0.95, 0.95, 0.05, 0.05])
    corr = np.array([1.0, 0.0, 0.0, 0.0])
    res = compute_ece_and_mce(confs, corr, num_bins=10)

    assert res["num_bins"] == 10
    assert res["non_empty_bins"] == 2
    assert res["empty_bins"] == 8
    assert np.isclose(res["ece"], 0.5 * 0.45 + 0.5 * 0.05, atol=1e-12)
    assert np.isclose(res["mce"], 0.45, atol=1e-12)
    assert res["reliability_bins"][5]["is_empty"] is True
    assert res["reliability_bins"][5]["avg_confidence"] is None


def test_brier_and_nll_numerical_stability() -> None:
    # Extreme logits that would overflow naive exp() without log-sum-exp stability
    logits = np.array([[1000.0, 0.0, -1000.0], [-500.0, 500.0, 0.0]])
    targets = np.array([0, 1])
    nll_logits = compute_nll(logits, targets, from_logits=True)
    assert np.isfinite(nll_logits)
    assert np.isclose(nll_logits, 0.0, atol=1e-9)

    probs = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    brier = compute_multiclass_brier_score(probs, targets)
    expected_brier = 0.5 * ((0.2**2 + 0.1**2 + 0.1**2) + (0.2**2 + 0.3**2 + 0.1**2))
    assert np.isclose(brier, expected_brier, atol=1e-12)
    assert np.isfinite(compute_nll(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1, 1]), from_logits=False))


def test_threshold_coverage_selective_accuracy_and_risk_coverage() -> None:
    confs = np.array([0.96, 0.92, 0.85, 0.55])
    corr = np.array([1.0, 1.0, 0.0, 0.0])

    trows = compute_threshold_metrics(confs, corr, thresholds=(0.60, 0.90, 0.99))
    by_t = {r["threshold"]: r for r in trows}

    assert by_t[0.60]["accepted_count"] == 3
    assert np.isclose(by_t[0.60]["coverage"], 0.75)
    assert np.isclose(by_t[0.60]["selective_accuracy"], 2.0 / 3.0)
    assert np.isclose(by_t[0.60]["selective_risk"], 1.0 / 3.0)

    assert by_t[0.90]["accepted_count"] == 2
    assert np.isclose(by_t[0.90]["selective_accuracy"], 1.0)
    assert np.isclose(by_t[0.90]["selective_risk"], 0.0)

    # Zero coverage threshold safely returns None for selective accuracy/risk
    assert by_t[0.99]["accepted_count"] == 0
    assert by_t[0.99]["coverage"] == 0.0
    assert by_t[0.99]["selective_accuracy"] is None
    assert by_t[0.99]["selective_risk"] is None

    rc = compute_risk_coverage_curve(confs, corr, coverage_grid=(0.25, 0.50, 0.75, 1.0))
    assert np.isfinite(rc["aurc"])
    assert rc["points"][0]["selective_risk"] == 0.0
    assert np.isclose(rc["points"][1]["selective_risk"], 0.0)
    assert np.isclose(rc["points"][3]["selective_risk"], 0.5)


def test_edge_cases_all_correct_all_incorrect_and_determinism() -> None:
    logits_ok = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    targets_ok = np.array([0, 1, 2])
    res_ok1 = evaluate_calibration_from_logits(logits_ok, targets_ok, num_bins=10)
    res_ok2 = evaluate_calibration_from_logits(logits_ok, targets_ok, num_bins=10)

    assert res_ok1["accuracy"] == 1.0
    assert np.isclose(res_ok1["aurc"], 0.0)
    assert res_ok1["confident_incorrect"]["incorrect_count"] == 0
    assert res_ok1["confident_incorrect"]["mean_conf_incorrect"] is None
    assert res_ok1["ece"] == res_ok2["ece"]
    assert res_ok1["brier_score"] == res_ok2["brier_score"]

    # All incorrect
    targets_bad = np.array([1, 2, 0])
    res_bad = evaluate_calibration_from_logits(logits_ok, targets_bad, num_bins=10)
    assert res_bad["accuracy"] == 0.0
    assert np.isclose(res_bad["ece"], res_bad["mean_confidence"], atol=1e-12)
    assert np.isclose(res_bad["aurc"], 1.0, atol=1e-12)
    assert res_bad["confident_incorrect"]["correct_count"] == 0
    assert res_bad["confident_incorrect"]["mean_conf_correct"] is None

    # Confident incorrect counts
    ce = analyze_confident_incorrect(
        np.array([0.96, 0.85, 0.99]),
        np.array([0.0, 1.0, 0.0]),
        np.array([2, 1, 3]),
        np.array([0, 1, 1]),
    )
    assert ce["high_confidence_errors"]["ge_0.90"]["count"] == 2
    assert ce["high_confidence_errors"]["ge_0.99"]["count"] == 1


def test_calibration_input_validation() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        extract_probabilities_and_correctness(np.array([[np.nan, 1.0]]), np.array([0]))

    with pytest.raises(ValueError, match="outside"):
        extract_probabilities_and_correctness(np.array([[1.0, 2.0]]), np.array([5]))

    with pytest.raises(ValueError, match="num_bins"):
        compute_ece_and_mce(np.array([0.5]), np.array([1.0]), num_bins=0)

    with pytest.raises(ValueError, match="within \\[0.0, 1.0\\]"):
        compute_ece_and_mce(np.array([1.5]), np.array([1.0]), num_bins=10)

    with pytest.raises(ValueError, match="Thresholds must lie in"):
        compute_threshold_metrics(np.array([0.5]), np.array([1.0]), thresholds=(1.2,))
