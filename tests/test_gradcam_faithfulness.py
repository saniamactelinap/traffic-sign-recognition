"""Unit tests for quantitative Grad-CAM faithfulness evaluation utilities."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.data.class_mapping import NUM_CLASSES
from ml.evaluation.gradcam_faithfulness import (
    STRATIFIED_CLASSES,
    build_perturbation_mask,
    compute_curve_auc,
    compute_region_scores,
    evaluate_perturbation_curves,
    rank_regions_for_strategy,
    select_stratified_test_samples,
    summarize_metric_distribution,
)
from ml.models.cnn import TrafficSignCNN
from ml.preprocessing.transforms import get_eval_transforms


class _SyntheticGTSRBDataset(Dataset):
    """Minimal PIL RGB dataset covering all 43 classes for deterministic sampling tests."""

    def __init__(self, samples_per_class: int = 4) -> None:
        self.targets: list[int] = []
        self._images: list[Image.Image] = []
        rng = np.random.default_rng(101)
        for cid in range(NUM_CLASSES):
            for _ in range(samples_per_class):
                arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                self._images.append(Image.fromarray(arr, mode="RGB"))
                self.targets.append(cid)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        return self._images[index], self.targets[index]


def test_deterministic_stratified_sample_selection() -> None:
    ds = _SyntheticGTSRBDataset(samples_per_class=4)
    torch.manual_seed(0)
    model = TrafficSignCNN().to("cpu").eval()
    tf = get_eval_transforms()

    specs_a = select_stratified_test_samples(
        ds, {"v1": model}, tf, samples_per_class=2, misclassified_quota=5, seed=42, device="cpu"
    )
    specs_b = select_stratified_test_samples(
        ds, {"v1": model}, tf, samples_per_class=2, misclassified_quota=5, seed=42, device="cpu"
    )
    assert specs_a == specs_b
    assert len(specs_a) == len(STRATIFIED_CLASSES) * 2 + 5
    groups = {s.robustness_group for s in specs_a}
    assert {"resilient", "vulnerable"}.issubset(groups)
    assert any(s.selection_stratum == "clean_misclassified_pool" for s in specs_a)


def test_attribution_ranking_and_random_reproducibility() -> None:
    heatmap = np.zeros((32, 32), dtype=np.float32)
    heatmap[0:4, 0:4] = 0.2
    heatmap[4:8, 4:8] = 0.9  # region index 1*8 + 1 = 9
    heatmap[28:32, 28:32] = 0.6  # region index 63

    scores = compute_region_scores(heatmap, patch_size=4)
    assert scores.shape == (64,)
    assert np.isclose(scores[9], 0.9)
    assert np.isclose(scores[63], 0.6)
    assert np.isclose(scores[0], 0.2)

    high_order = rank_regions_for_strategy(scores, (8, 8), "high_gradcam", seed=42)
    low_order = rank_regions_for_strategy(scores, (8, 8), "low_gradcam", seed=42)
    unif_order = rank_regions_for_strategy(scores, (8, 8), "uniform_spatial", seed=42)
    rand_1 = rank_regions_for_strategy(scores, (8, 8), "random", seed=42)
    rand_2 = rank_regions_for_strategy(scores, (8, 8), "random", seed=42)
    rand_diff = rank_regions_for_strategy(scores, (8, 8), "random", seed=99)

    assert high_order[0] == 9 and high_order[1] == 63 and high_order[2] == 0
    assert low_order[-1] == 9 and low_order[-2] == 63
    assert set(unif_order.tolist()) == set(range(64))
    assert np.array_equal(rand_1, rand_2)
    assert not np.array_equal(rand_1, rand_diff)


def test_perturbation_mask_correctness() -> None:
    order = np.arange(64, dtype=np.int64)
    del_mask = build_perturbation_mask(order, num_selected=4, image_shape=(32, 32), patch_size=4, mode="deletion")
    ins_mask = build_perturbation_mask(order, num_selected=4, image_shape=(32, 32), patch_size=4, mode="insertion")

    assert del_mask.shape == (1, 1, 32, 32)
    assert ins_mask.shape == (1, 1, 32, 32)
    # 4 regions * (4x4 = 16 pixels) = 64 pixels masked out in deletion, retained in insertion
    assert int((del_mask == 0.0).sum()) == 64
    assert int((del_mask == 1.0).sum()) == 1024 - 64
    assert int((ins_mask == 1.0).sum()) == 64
    assert torch.equal(del_mask + ins_mask, torch.ones_like(del_mask))
    assert float(del_mask[0, 0, 0:4, 0:16].max()) == 0.0
    assert float(ins_mask[0, 0, 0:4, 0:16].min()) == 1.0


def test_progressive_deletion_metrics_finite_cpu_and_param_preservation() -> None:
    torch.manual_seed(11)
    model = TrafficSignCNN().to("cpu")
    model.train()  # Verify mode preservation
    sentinel = torch.full_like(model.block1[0].weight, 1.5)
    model.block1[0].weight.grad = sentinel.clone()
    param_snap = {n: p.detach().clone() for n, p in model.named_parameters()}

    x = torch.randn(1, 3, 32, 32, device="cpu")
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred_cls = int(probs.argmax(dim=1).item())
        orig_prob = float(probs[0, pred_cls].item())
        orig_logit = float(logits[0, pred_cls].item())

        base_logits = model(torch.zeros_like(x))
        base_prob = float(torch.softmax(base_logits, dim=1)[0, pred_cls].item())
    model.train()

    order = np.arange(64, dtype=np.int64)
    res_del = evaluate_perturbation_curves(
        model, x, pred_cls, orig_prob, orig_logit, order, mode="deletion", patch_size=4
    )
    res_ins = evaluate_perturbation_curves(
        model, x, pred_cls, orig_prob, orig_logit, order, mode="insertion", patch_size=4
    )

    assert len(res_del["prob_curve"]) == 11
    assert np.isclose(res_del["prob_curve"][0], orig_prob, atol=1e-6)
    assert np.isclose(res_del["prob_curve"][-1], base_prob, atol=1e-6)
    assert np.isclose(res_ins["prob_curve"][0], base_prob, atol=1e-6)
    assert np.isclose(res_ins["prob_curve"][-1], orig_prob, atol=1e-6)
    assert np.isclose(res_del["prob_drop_auc"], orig_prob - res_del["auc"], atol=1e-6)
    assert np.isfinite(res_del["auc"]) and np.isfinite(res_ins["auc"])
    assert model.training is True
    assert torch.equal(model.block1[0].weight.grad, sentinel)
    for n, p in model.named_parameters():
        assert torch.equal(p, param_snap[n])

    # Exact trapezoidal AUC + statistical summary check
    assert np.isclose(compute_curve_auc([0.0, 0.5, 1.0], [1.0, 0.5, 0.0]), 0.5)
    stats = summarize_metric_distribution([0.1, 0.2, 0.3, 0.4, 0.5], seed=42)
    assert stats["n"] == 5
    assert np.isclose(stats["mean"], 0.3)
    assert np.isclose(stats["median"], 0.3)
    assert stats["ci95"][0] <= stats["mean"] <= stats["ci95"][1]


def test_invalid_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="divisible"):
        compute_region_scores(np.zeros((32, 32), dtype=np.float32), patch_size=5)

    bad_heat = np.zeros((32, 32), dtype=np.float32)
    bad_heat[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_region_scores(bad_heat, patch_size=4)

    with pytest.raises(ValueError, match="Unsupported perturbation strategy"):
        rank_regions_for_strategy(np.zeros(64, dtype=np.float32), (8, 8), "bad_strat")

    with pytest.raises(ValueError, match="out of"):
        build_perturbation_mask(np.arange(64), num_selected=65, image_shape=(32, 32), patch_size=4)

    with pytest.raises(ValueError, match="mode must be"):
        build_perturbation_mask(np.arange(64), num_selected=4, image_shape=(32, 32), patch_size=4, mode="bad")

    with pytest.raises(ValueError, match="length >= 2"):
        compute_curve_auc([0.0], [1.0])
