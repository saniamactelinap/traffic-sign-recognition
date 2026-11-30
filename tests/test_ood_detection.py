"""Unit tests for exploratory Out-of-Distribution (OOD) detection utilities."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from ml.evaluation.ood_detection import (
    DETECTOR_NAMES,
    MahalanobisOODDetector,
    _extract_features_and_logits,
    compute_all_ood_scores,
    compute_energy_scores,
    compute_logit_margin_scores,
    compute_msp_scores,
    compute_negative_entropy_scores,
    compute_ood_metrics,
    compute_predictive_entropy,
    evaluate_ood_threshold,
    select_ood_threshold,
)
from ml.models.cnn import TrafficSignCNN


def test_msp_scores_accuracy_and_bounds() -> None:
    logits = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0],
            [-2.0, 3.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    scores = compute_msp_scores(logits)
    assert scores.shape == (3,)
    assert scores.dtype == np.float64
    assert np.isclose(scores[0], 0.25)
    assert scores[1] > 0.999
    assert np.isclose(scores[2], np.exp(3.0) / np.sum(np.exp(logits[2])))


def test_entropy_and_negative_entropy_consistency() -> None:
    uniform = np.zeros((2, 5), dtype=np.float64)
    peaked = np.array([[12.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    ent_uniform = compute_predictive_entropy(uniform)
    ent_peaked = compute_predictive_entropy(peaked)
    neg_ent_uniform = compute_negative_entropy_scores(uniform)
    neg_ent_peaked = compute_negative_entropy_scores(peaked)

    assert np.allclose(ent_uniform, np.log(5.0), atol=1e-6)
    assert ent_peaked[0] < 1e-3
    assert np.allclose(neg_ent_uniform, -ent_uniform)
    assert np.allclose(neg_ent_peaked, -ent_peaked)
    # Higher neg_entropy indicates more confident / in-domain
    assert neg_ent_peaked[0] > neg_ent_uniform[0]


def test_energy_and_logit_margin_scores() -> None:
    id_logits = torch.tensor([[8.0, 1.0, 0.0], [1.0, 7.0, 0.5]], dtype=torch.float32)
    ood_logits = torch.tensor([[0.1, 0.0, -0.1], [1.0, 1.0, 0.9]], dtype=torch.float32)

    id_energy = compute_energy_scores(id_logits, temperature=1.0)
    ood_energy = compute_energy_scores(ood_logits, temperature=1.0)
    id_energy_t2 = compute_energy_scores(id_logits, temperature=2.0)

    assert id_energy.shape == (2,)
    assert np.all(id_energy > ood_energy)
    assert np.allclose(
        id_energy_t2,
        2.0 * np.log(np.sum(np.exp(id_logits.numpy() / 2.0), axis=1)),
        atol=1e-6,
    )

    id_margin = compute_logit_margin_scores(id_logits)
    ood_margin = compute_logit_margin_scores(ood_logits)
    assert np.allclose(id_margin, [7.0, 6.0])
    assert np.allclose(ood_margin, [0.1, 0.0])
    assert np.all(id_margin > ood_margin)


def test_mahalanobis_detector_fit_and_score_direction() -> None:
    rng = np.random.default_rng(7)
    n_per_class = 30
    dim = 8
    num_classes = 3

    centers = np.eye(num_classes, dim, dtype=np.float64) * 5.0
    feats = []
    targets = []
    for cid in range(num_classes):
        feats.append(centers[cid] + rng.normal(0.0, 0.25, size=(n_per_class, dim)))
        targets.append(np.full(n_per_class, cid, dtype=np.int64))
    train_feats = np.vstack(feats)
    train_targets = np.concatenate(targets)

    detector = MahalanobisOODDetector.fit(
        train_feats, train_targets, num_classes=num_classes, shrinkage=1e-4
    )
    id_test = centers[0:2] + rng.normal(0.0, 0.1, size=(2, dim))
    ood_test = np.full((2, dim), -4.0, dtype=np.float64)

    id_scores = detector.score(id_test)
    ood_scores = detector.score(ood_test)
    assert id_scores.shape == (2,)
    assert ood_scores.shape == (2,)
    assert np.all(id_scores <= 0.0)
    assert np.all(id_scores > ood_scores)


def test_compute_all_ood_scores_uniform_direction() -> None:
    rng = np.random.default_rng(123)
    train_feats = np.vstack(
        [
            rng.normal([3.0, 0.0, 0.0, 0.0], 0.2, size=(20, 4)),
            rng.normal([0.0, 3.0, 0.0, 0.0], 0.2, size=(20, 4)),
            rng.normal([0.0, 0.0, 3.0, 0.0], 0.2, size=(20, 4)),
        ]
    )
    train_targets = np.repeat([0, 1, 2], 20)
    maha = MahalanobisOODDetector.fit(train_feats, train_targets, num_classes=3)

    id_logits = np.array([[6.0, 0.5, 0.1], [0.2, 5.5, 0.3], [0.1, 0.2, 6.2]])
    ood_logits = np.array([[0.2, 0.1, 0.0], [0.5, 0.4, 0.3], [-0.1, 0.0, 0.1]])
    id_feats = np.array([[3.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]])
    ood_feats = np.full((3, 4), -3.0)

    id_scores = compute_all_ood_scores(id_logits, features=id_feats, mahalanobis=maha)
    ood_scores = compute_all_ood_scores(ood_logits, features=ood_feats, mahalanobis=maha)

    assert tuple(id_scores.keys()) == DETECTOR_NAMES
    for name in DETECTOR_NAMES:
        assert id_scores[name].mean() > ood_scores[name].mean()


def test_compute_ood_metrics_perfect_inverted_and_overlap() -> None:
    id_high = np.array([0.95, 0.90, 0.85, 0.80, 0.75])
    ood_low = np.array([0.10, 0.20, 0.30, 0.40, 0.50])

    perfect = compute_ood_metrics(id_high, ood_low)
    assert np.isclose(perfect["auroc"], 1.0)
    assert np.isclose(perfect["aupr_in"], 1.0)
    assert np.isclose(perfect["aupr_out"], 1.0)
    assert np.isclose(perfect["fpr_at_95_tpr"], 0.0)
    assert np.isclose(perfect["best_detection_accuracy"], 1.0)

    inverted = compute_ood_metrics(ood_low, id_high)
    assert np.isclose(inverted["auroc"], 0.0)
    assert np.isclose(inverted["fpr_at_95_tpr"], 1.0)

    # Single-sample edge case still produces valid finite metrics
    single = compute_ood_metrics([0.8], [0.2])
    assert single["n_id"] == 1 and single["n_ood"] == 1
    assert np.isclose(single["auroc"], 1.0)


def test_threshold_selection_and_evaluation() -> None:
    id_dev = np.linspace(0.50, 0.99, 100)
    ood_dev = np.linspace(0.10, 0.60, 100)

    t_frr5 = select_ood_threshold(id_dev, ood_dev, strategy="target_frr_5pct")
    t_frr10 = select_ood_threshold(id_dev, ood_dev, strategy="target_frr_10pct")
    t_youden = select_ood_threshold(id_dev, ood_dev, strategy="dev_youden_j")

    assert t_frr10 >= t_frr5
    assert np.isfinite(t_youden)

    # Held-out evaluation with classification correctness flags
    id_eval = np.array([0.90, 0.80, 0.70, 0.40])
    ood_eval = np.array([0.30, 0.50, 0.65, 0.20])
    id_correct = np.array([True, True, False, False])

    res = evaluate_ood_threshold(id_eval, ood_eval, threshold=0.60, id_correct=id_correct)
    assert res["id_accepted_count"] == 3
    assert res["ood_rejected_count"] == 3
    assert np.isclose(res["id_acceptance_rate"], 0.75)
    assert np.isclose(res["id_false_rejection_rate"], 0.25)
    assert np.isclose(res["ood_rejection_rate"], 0.75)
    assert np.isclose(res["ood_false_acceptance_rate"], 0.25)
    assert np.isclose(res["balanced_detection_accuracy"], 0.75)
    assert np.isclose(res["overall_id_classification_accuracy"], 0.50)
    assert np.isclose(res["id_accepted_classification_accuracy"], 2.0 / 3.0)

    # Threshold rejecting all ID yields None for accepted classification accuracy
    res_none = evaluate_ood_threshold(id_eval, ood_eval, threshold=2.0, id_correct=id_correct)
    assert res_none["id_accepted_count"] == 0
    assert res_none["id_accepted_classification_accuracy"] is None


def test_invalid_inputs_and_edge_cases_raise() -> None:
    with pytest.raises(ValueError):
        compute_msp_scores(np.empty((0, 4)))
    with pytest.raises(ValueError):
        compute_msp_scores(np.array([1.0, 2.0]))  # 1D
    with pytest.raises(ValueError):
        compute_msp_scores(np.array([[1.0], [2.0]]))  # C < 2
    with pytest.raises(ValueError):
        compute_logit_margin_scores(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        compute_energy_scores(np.array([[1.0, 2.0]]), temperature=0.0)
    with pytest.raises(ValueError):
        compute_energy_scores(np.array([[1.0, 2.0]]), temperature=True)  # bool rejected
    with pytest.raises(ValueError):
        compute_ood_metrics([], [0.1])
    with pytest.raises(ValueError):
        compute_ood_metrics([np.inf], [0.1])
    with pytest.raises(ValueError):
        select_ood_threshold([0.5], [0.1], strategy="unknown_strategy")
    with pytest.raises(ValueError):
        evaluate_ood_threshold([0.5], [0.1], threshold=np.nan)
    with pytest.raises(ValueError):
        MahalanobisOODDetector.fit(
            features=np.ones((4, 3)),
            targets=np.array([0, 0, 1, 1]),
            num_classes=3,  # class 2 missing
        )


def test_cpu_feature_extraction_is_deterministic() -> None:
    torch.manual_seed(0)
    model = TrafficSignCNN(num_classes=43)
    model.eval()
    x = torch.randn(6, 3, 32, 32)
    y = torch.arange(6)
    loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)

    f1, l1, t1 = _extract_features_and_logits(model, loader, torch.device("cpu"))
    f2, l2, t2 = _extract_features_and_logits(model, loader, torch.device("cpu"))

    assert f1.shape == (6, 128)
    assert l1.shape == (6, 43)
    assert np.array_equal(t1, t2)
    assert np.allclose(f1, f2, atol=1e-7)
    assert np.allclose(l1, l2, atol=1e-7)
