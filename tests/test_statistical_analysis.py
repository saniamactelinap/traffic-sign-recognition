"""Unit tests for statistical uncertainty, bootstrap CIs, McNemar, and Holm correction."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)

from ml.evaluation.statistical_analysis import (
    compute_classification_bootstrap_cis,
    compute_classification_metrics,
    compute_per_class_recall_cis,
    generate_bootstrap_indices,
    holm_bonferroni_correction,
    mcnemar_test,
    paired_bootstrap_comparison,
)


def test_metrics_match_sklearn_exactly() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 1, 2, 2, 2, 0, 2])

    res = compute_classification_metrics(y_true, y_pred, num_classes=3)
    sk_p, sk_r, sk_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    assert np.isclose(res["accuracy"], accuracy_score(y_true, y_pred))
    assert np.isclose(res["macro_precision"], sk_p)
    assert np.isclose(res["macro_recall"], sk_r)
    assert np.isclose(res["macro_f1"], sk_f1)
    assert np.isclose(res["balanced_accuracy"], balanced_accuracy_score(y_true, y_pred))


def test_bootstrap_reproducibility_bounds_and_stratification() -> None:
    rng = np.random.default_rng(10)
    y_true = np.repeat(np.arange(4), 25)
    y_pred = y_true.copy()
    flip = rng.choice(len(y_true), size=15, replace=False)
    y_pred[flip] = (y_pred[flip] + 1) % 4

    r1 = compute_classification_bootstrap_cis(
        y_true, y_pred, n_bootstrap=300, confidence_level=0.95, seed=42, stratified=True
    )
    r2 = compute_classification_bootstrap_cis(
        y_true, y_pred, n_bootstrap=300, confidence_level=0.95, seed=42, stratified=True
    )

    for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy"):
        assert np.allclose(r1["replicates"][m], r2["replicates"][m])
        d = r1["metrics"][m]
        assert 0.0 <= d["ci_low"] <= d["bootstrap_mean"] <= d["ci_high"] <= 1.0
        assert d["ci_low"] <= d["observed"] <= d["ci_high"]
        assert np.isclose(d["ci_width"], d["ci_high"] - d["ci_low"])

    # Stratified index matrix keeps exact support per class in every replicate
    idx = generate_bootstrap_indices(y_true, n_bootstrap=50, seed=42, stratified=True)
    assert idx.shape == (50, 100)
    for b in range(50):
        _, counts = np.unique(y_true[idx[b]], return_counts=True)
        assert np.array_equal(counts, [25, 25, 25, 25])


def test_paired_bootstrap_comparisons() -> None:
    y_true = np.repeat(np.arange(3), 40)
    # Model A gets 95% right; Model B gets 70% right
    rng = np.random.default_rng(99)
    yp_a = y_true.copy()
    err_a = rng.choice(120, size=6, replace=False)
    yp_a[err_a] = (yp_a[err_a] + 1) % 3

    yp_b = y_true.copy()
    err_b = rng.choice(120, size=36, replace=False)
    yp_b[err_b] = (yp_b[err_b] + 1) % 3

    comp = paired_bootstrap_comparison(
        y_true, yp_a, yp_b, model_a_label="A", model_b_label="B", n_bootstrap=400, seed=7
    )
    for m in ("accuracy", "macro_f1", "balanced_accuracy"):
        d = comp["metrics"][m]
        assert d["observed"] > 0.0
        assert d["ci_low"] > 0.0
        assert d["ci_includes_zero"] is False

    # Identical predictions produce 0 difference and CI includes zero
    same = paired_bootstrap_comparison(y_true, yp_a, yp_a, n_bootstrap=200, seed=7)
    for m in ("accuracy", "macro_f1", "balanced_accuracy"):
        assert same["metrics"][m]["observed"] == 0.0
        assert same["metrics"][m]["ci_includes_zero"] is True


def test_mcnemar_test_exact_chi2_and_zero_discordant() -> None:
    # Case 1: discordant >= 25 -> continuity-corrected chi2
    y_true = np.zeros(100, dtype=np.int64)
    yp_a = np.zeros(100, dtype=np.int64)
    yp_b = np.zeros(100, dtype=np.int64)
    # n11=50, n10=30 (A right, B wrong), n01=10 (A wrong, B right), n00=10
    yp_b[50:80] = 1
    yp_a[80:90] = 1
    yp_a[90:] = 1
    yp_b[90:] = 1

    res = mcnemar_test(y_true, yp_a, yp_b, model_a_label="A", model_b_label="B")
    assert res["both_correct"] == 50
    assert res["a_correct_b_incorrect"] == 30
    assert res["a_incorrect_b_correct"] == 10
    assert res["both_incorrect"] == 10
    assert res["discordant_samples"] == 40
    assert res["method"] == "chi2_continuity_corrected"
    expected_chi2 = ((abs(30 - 10) - 1.0) ** 2) / 40.0
    assert np.isclose(res["chi2_statistic"], expected_chi2)
    assert np.isclose(res["p_value_raw"], stats.chi2.sf(expected_chi2, df=1))

    # Case 2: discordant < 25 -> exact binomial
    yt_small = np.zeros(20, dtype=np.int64)
    ya_small = np.zeros(20, dtype=np.int64)
    yb_small = np.zeros(20, dtype=np.int64)
    yb_small[:10] = 1  # n10=10, n01=0
    res_small = mcnemar_test(yt_small, ya_small, yb_small)
    assert res_small["method"] == "exact_binomial"
    expected_binom = stats.binomtest(0, 10, 0.5).pvalue
    assert np.isclose(res_small["p_value_raw"], expected_binom)

    # Case 3: discordant == 0 -> tie, p == 1.0
    res_tie = mcnemar_test(yt_small, ya_small, ya_small)
    assert res_tie["discordant_samples"] == 0
    assert res_tie["statistic"] == 0.0
    assert res_tie["p_value_raw"] == 1.0


def test_holm_bonferroni_correction_exact() -> None:
    raw = [0.04, 0.005, 0.03]
    out = holm_bonferroni_correction(raw, alpha=0.05)
    # Ordered raw: 0.005 (*3=0.015), 0.03 (*2=0.06), 0.04 (*1=0.04 -> enforced monotone max=0.06)
    assert len(out) == 3
    assert out[1]["holm_rank"] == 1 and np.isclose(out[1]["p_value_holm"], 0.015) and out[1]["significant_holm"] is True
    assert out[2]["holm_rank"] == 2 and np.isclose(out[2]["p_value_holm"], 0.06) and out[2]["significant_holm"] is False
    assert out[0]["holm_rank"] == 3 and np.isclose(out[0]["p_value_holm"], 0.06) and out[0]["significant_raw"] is True and out[0]["significant_holm"] is False


def test_per_class_recall_cis_and_single_class_edge_case() -> None:
    y_true = np.array([0] * 20 + [1] * 20)
    y_pred = np.array([0] * 18 + [1] * 2 + [1] * 15 + [0] * 5)
    rows = compute_per_class_recall_cis(y_true, y_pred, n_bootstrap=250, seed=42, class_ids=[0, 1])
    assert len(rows) == 2
    assert rows[0]["support"] == 20 and rows[0]["correct_count"] == 18 and np.isclose(rows[0]["recall"], 0.90)
    assert rows[1]["support"] == 20 and rows[1]["correct_count"] == 15 and np.isclose(rows[1]["recall"], 0.75)
    for r in rows:
        assert 0.0 <= r["ci_low"] <= r["recall"] <= r["ci_high"] <= 1.0

    # Single-class edge case
    yt_one = np.zeros(12, dtype=np.int64)
    yp_one = np.array([0] * 9 + [1] * 3, dtype=np.int64)
    one_res = compute_classification_bootstrap_cis(yt_one, yp_one, n_bootstrap=100, seed=42, num_classes=2)
    assert np.isclose(one_res["metrics"]["accuracy"]["observed"], 0.75)
    assert np.isclose(one_res["metrics"]["balanced_accuracy"]["observed"], 0.75)


def test_invalid_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError):
        compute_classification_metrics([], [])
    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        compute_classification_metrics([True, False], [1, 0])
    with pytest.raises(ValueError):
        compute_classification_metrics([0, -1], [0, 1])
    with pytest.raises(ValueError):
        compute_classification_metrics([0.5, 1.0], [0, 1])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        compute_classification_bootstrap_cis([0, 1], [0, 1], n_bootstrap=0)
    with pytest.raises(ValueError):
        compute_classification_bootstrap_cis([0, 1], [0, 1], confidence_level=1.2)
    with pytest.raises(ValueError):
        mcnemar_test([0, 1], [0, 1], [0])
    with pytest.raises(ValueError):
        holm_bonferroni_correction([])
    with pytest.raises(ValueError):
        holm_bonferroni_correction([0.2, 1.5])
