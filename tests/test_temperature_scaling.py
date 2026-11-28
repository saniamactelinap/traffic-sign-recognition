"""Unit tests for post-hoc temperature scaling calibration utilities."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.evaluation.calibration import evaluate_calibration_from_logits
from ml.evaluation.temperature_scaling import (
    TemperatureOptimizerConfig,
    TemperatureScaler,
    apply_temperature_to_logits,
    fit_temperature,
    scale_logits,
    validate_temperature,
)


def test_temperature_validation_and_input_validation() -> None:
    assert validate_temperature(1.5) == 1.5
    for bad_t in (0.0, -1.0, float("nan"), float("inf"), True, "1.0"):  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="temperature"):
            validate_temperature(bad_t)  # type: ignore[arg-type]

    # Empty input
    with pytest.raises(ValueError, match="non-empty"):
        fit_temperature(np.empty((0, 3)), np.empty((0,), dtype=np.int64))

    with pytest.raises(ValueError, match="non-finite"):
        scale_logits(np.array([[np.nan, 1.0]]), 1.0)

    with pytest.raises(ValueError, match="outside"):
        fit_temperature(np.array([[1.0, 2.0]]), np.array([2]))


def test_scale_logits_normalization_and_argmax_invariance() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 3.0, size=(32, 10))
    raw_preds = logits.argmax(axis=1)

    for temp in (0.1, 0.5, 1.0, 2.5, 10.0):
        out = apply_temperature_to_logits(logits, temp)
        probs = out["probabilities"]
        assert probs.shape == (32, 10)
        assert np.all(np.isfinite(probs))
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
        assert np.array_equal(out["predictions"], raw_preds)


def test_fit_temperature_overconfident_underconfident_and_determinism() -> None:
    rng = np.random.default_rng(42)
    targets = np.repeat(np.arange(4), 25)
    # Mix confident correct logits with ~20% confident wrong logits so raw logits are overconfident
    base_logits = rng.normal(0.0, 0.3, size=(100, 4))
    pred_labels = targets.copy()
    pred_labels[::5] = (targets[::5] + 1) % 4  # 20% confident errors
    base_logits[np.arange(100), pred_labels] += 1.5

    # 1. Overconfident logits -> optimal T should be > 1.0 and reduce NLL & ECE
    overconf_logits = base_logits * 4.0
    res1 = fit_temperature(overconf_logits, targets, device="cpu")
    res2 = fit_temperature(overconf_logits, targets, device="cpu")
    assert res1.temperature > 1.2
    assert res1.nll_after < res1.nll_before
    assert res1.argmax_preserved is True
    assert res1.temperature == res2.temperature
    assert res1.nll_after == res2.nll_after

    # Verify calibration improvement via Task 28 metrics
    raw_cal = evaluate_calibration_from_logits(overconf_logits, targets, num_bins=10)
    sc_cal = evaluate_calibration_from_logits(
        scale_logits(overconf_logits, res1.temperature), targets, num_bins=10
    )
    assert sc_cal["accuracy"] == raw_cal["accuracy"]
    assert sc_cal["nll"] <= raw_cal["nll"]
    assert sc_cal["ece"] < raw_cal["ece"]

    # 2. Underconfident logits (all-correct small margins) -> optimal T should be < 1.0
    correct_logits = rng.normal(0.0, 0.2, size=(100, 4))
    correct_logits[np.arange(100), targets] += 2.0
    underconf_logits = correct_logits * 0.25
    res_under = fit_temperature(underconf_logits, targets, device="cpu")
    assert 0.0 < res_under.temperature < 0.8
    assert res_under.nll_after < res_under.nll_before


def test_numerical_stability_and_scaler_module() -> None:
    extreme_logits = torch.tensor(
        [[500.0, -500.0, 0.0], [-400.0, 400.0, 0.0], [10.0, 20.0, 0.0]],
        dtype=torch.float64,
    )
    targets = torch.tensor([0, 1, 1], dtype=torch.long)

    scaler = TemperatureScaler(temperature=1.25)
    assert np.isclose(scaler.temperature, 1.25)
    scaled = scaler(extreme_logits)
    assert bool(torch.isfinite(scaled).all())

    fit_res = fit_temperature(
        extreme_logits,
        targets,
        config=TemperatureOptimizerConfig(max_iter=50),
        device="cpu",
    )
    assert np.isfinite(fit_res.nll_after)
    assert fit_res.nll_after <= fit_res.nll_before + 1e-9
    assert fit_res.argmax_preserved is True
