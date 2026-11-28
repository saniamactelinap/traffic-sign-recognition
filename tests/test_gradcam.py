"""Unit tests for reusable Grad-CAM explainability module."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from ml.evaluation.gradcam import (
    GradCAM,
    build_default_gradcam,
    create_gradcam_overlay,
    normalize_cam_heatmap,
    resolve_target_conv_layer,
)
from ml.models.cnn import TrafficSignCNN


def test_gradcam_dimensions_normalization_finiteness_and_cpu() -> None:
    torch.manual_seed(42)
    model = TrafficSignCNN(num_classes=43, dropout_rate=0.3).to("cpu").eval()
    x = torch.randn(1, 3, 32, 32, device="cpu")

    explainer = build_default_gradcam(model)
    assert explainer.target_layer_name == "block3.3"

    res = explainer.explain(x)
    assert res.heatmap.shape == (32, 32)
    assert res.heatmap.dtype == np.float32
    assert bool(np.isfinite(res.heatmap).all())
    assert float(res.heatmap.min()) >= 0.0
    assert float(res.heatmap.max()) <= 1.0
    if not res.is_zero_attribution:
        assert np.isclose(float(res.heatmap.max()), 1.0, atol=1e-6)
    assert 0 <= res.predicted_class < 43
    assert res.target_class == res.predicted_class

    # Explicit target class explanation
    other_target = (res.predicted_class + 1) % 43
    res_other = explainer.explain(x, target_class=other_target)
    assert res_other.target_class == other_target
    assert res_other.heatmap.shape == (32, 32)
    assert bool(np.isfinite(res_other.heatmap).all())

    # Overlay rendering
    rgb = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8), mode="RGB")
    overlay = create_gradcam_overlay(rgb, res.heatmap, alpha=0.45)
    assert overlay.shape == (32, 32, 3)
    assert overlay.dtype == np.uint8


def test_gradcam_determinism() -> None:
    torch.manual_seed(123)
    model = TrafficSignCNN().eval()
    x = torch.randn(1, 3, 32, 32)
    explainer = GradCAM(model)

    res1 = explainer.explain(x, target_class=14)
    res2 = explainer.explain(x, target_class=14)
    assert np.array_equal(res1.heatmap, res2.heatmap)
    assert np.array_equal(res1.logits, res2.logits)
    assert res1.predicted_class == res2.predicted_class


def test_gradcam_hook_cleanup_normal_and_on_error() -> None:
    torch.manual_seed(7)
    model = TrafficSignCNN().eval()
    layer = model.block3[3]
    explainer = GradCAM(model, target_layer=layer)

    _ = explainer.explain(torch.randn(1, 3, 32, 32))
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._forward_pre_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0

    # Trigger an invalid target_class error inside explain and verify hooks still removed
    with pytest.raises(ValueError, match="out of range"):
        explainer.explain(torch.randn(1, 3, 32, 32), target_class=999)
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0


def test_gradcam_invalid_target_class_and_invalid_inputs() -> None:
    model = TrafficSignCNN().eval()
    explainer = GradCAM(model)
    x = torch.randn(1, 3, 32, 32)

    for bad_cls in (-1, 43, True, "1"):  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            explainer.explain(x, target_class=bad_cls)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="shape \\(1, C, H, W\\)"):
        explainer.explain(torch.randn(2, 3, 32, 32))

    bad_nan = x.clone()
    bad_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        explainer.explain(bad_nan)


def test_gradcam_invalid_layer_validation() -> None:
    model = TrafficSignCNN().eval()
    other_model = TrafficSignCNN().eval()

    with pytest.raises(ValueError, match="nn.Conv2d"):
        GradCAM(model, target_layer=model.classifier[3])

    with pytest.raises(ValueError, match="nn.Conv2d"):
        GradCAM(model, target_layer="classifier")

    with pytest.raises(ValueError, match="not found"):
        GradCAM(model, target_layer="does_not_exist")

    with pytest.raises(ValueError, match="does not belong"):
        GradCAM(model, target_layer=other_model.block3[3])

    no_conv = nn.Sequential(nn.Flatten(), nn.Linear(10, 2))
    with pytest.raises(ValueError, match="does not contain any nn.Conv2d"):
        resolve_target_conv_layer(no_conv)


def test_gradcam_zero_gradient_and_missing_gradient_behavior() -> None:
    # 1. Zero gradients via zeroed classifier weights -> finite all-zero heatmap
    torch.manual_seed(9)
    model = TrafficSignCNN().eval()
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.zero_()
    explainer = GradCAM(model)
    res = explainer.explain(torch.randn(1, 3, 32, 32), target_class=0)
    assert res.is_zero_attribution is True
    assert res.heatmap.shape == (32, 32)
    assert bool(np.isfinite(res.heatmap).all())
    assert float(res.heatmap.max()) == 0.0

    # Unit check on normalize_cam_heatmap with zero tensor
    zeros, raw_max, zero_flag = normalize_cam_heatmap(torch.zeros((8, 8)))
    assert zero_flag is True
    assert raw_max == 0.0
    assert zeros.shape == (8, 8)
    assert float(zeros.max()) == 0.0

    # 2. Disconnected conv layer (unused in forward) -> missing activation/gradient error
    class _UnusedConvModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_used = nn.Conv2d(3, 4, 3, padding=1)
            self.conv_unused = nn.Conv2d(4, 4, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(4, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.pool(torch.relu(self.conv_used(x))).flatten(1))

    broken = _UnusedConvModel().eval()
    with pytest.raises(RuntimeError, match="did not execute"):
        GradCAM(broken, target_layer=broken.conv_unused).explain(torch.randn(1, 3, 16, 16))


def test_gradcam_preserves_predictions_parameters_and_gradients() -> None:
    torch.manual_seed(21)
    model = TrafficSignCNN()
    model.train()  # Intentionally start in train mode to ensure restoration
    x = torch.randn(1, 3, 32, 32)

    # Set a sentinel gradient and mixed requires_grad state before explain()
    sentinel = torch.full_like(model.block1[0].weight, 2.5)
    model.block1[0].weight.grad = sentinel.clone()
    model.block1[0].bias.requires_grad_(False)

    param_snapshot = {n: p.detach().clone() for n, p in model.named_parameters()}
    req_snapshot = {n: p.requires_grad for n, p in model.named_parameters()}
    buf_snapshot = {n: b.detach().clone() for n, b in model.named_buffers()}

    # Baseline eval prediction
    model.eval()
    with torch.inference_mode():
        ref_logits = model(x).cpu().numpy()
        ref_pred = int(ref_logits.argmax(axis=1)[0])
    model.train()

    res = GradCAM(model).explain(x)

    assert res.predicted_class == ref_pred
    assert np.allclose(res.logits, ref_logits[0], atol=1e-6)
    assert model.training is True
    assert model.block1[0].bias.requires_grad is False
    assert model.block1[0].weight.grad is not None
    assert torch.equal(model.block1[0].weight.grad, sentinel)
    assert model.classifier[3].weight.grad is None

    for n, p in model.named_parameters():
        assert torch.equal(p, param_snapshot[n])
        assert p.requires_grad == req_snapshot[n]
    for n, b in model.named_buffers():
        assert torch.equal(b, buf_snapshot[n])
