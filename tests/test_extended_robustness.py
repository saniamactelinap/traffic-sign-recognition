"""Unit tests for extended realistic and compound GTSRB robustness evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.evaluation.extended_robustness import (
    EXTENDED_CORRUPTION_SPECS,
    ExtendedCorruptedDataset,
    ExtendedCorruptionSpec,
    apply_color_saturation,
    apply_downscale_upscale,
    apply_extended_corruption,
    apply_haze_fog,
    apply_jpeg_compression,
    apply_low_contrast,
    apply_motion_blur,
    apply_perspective_distortion,
    apply_rain_streaks,
    apply_shadow_overlay,
    apply_snow_particles,
    evaluate_extended_condition_shared,
)
from ml.evaluation.robustness import CORRUPTION_SPECS as BASE_CORRUPTION_SPECS
from ml.models.cnn import TrafficSignCNN


def _make_patterned_rgb(size: tuple[int, int] = (48, 36)) -> Image.Image:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = ((xx * 5 + 40) % 256).astype(np.uint8)
    arr[..., 1] = ((yy * 7 + 80) % 256).astype(np.uint8)
    arr[..., 2] = (((xx + yy) * 4 + 30) % 256).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_extended_specs_registry_uniqueness_and_non_duplication() -> None:
    names = [s.condition_name for s in EXTENDED_CORRUPTION_SPECS]
    assert len(names) == len(set(names))
    assert len(EXTENDED_CORRUPTION_SPECS) == 38

    base_types = {s.corruption_type for s in BASE_CORRUPTION_SPECS if s.corruption_type != "clean"}
    extended_single_types = {
        s.corruption_type
        for s in EXTENDED_CORRUPTION_SPECS
        if not s.is_compound and s.corruption_type != "clean"
    }
    # Extended single corruptions must not duplicate baseline corruption types
    assert base_types.isdisjoint(extended_single_types)

    compound_specs = [s for s in EXTENDED_CORRUPTION_SPECS if s.is_compound]
    assert len(compound_specs) == 10
    for sp in compound_specs:
        assert len(sp.component_types) >= 2
        assert sp.severity in (1, 2)


@pytest.mark.parametrize("spec", EXTENDED_CORRUPTION_SPECS, ids=lambda s: s.condition_name)
def test_all_corruptions_preserve_rgb_dimensions_and_determinism(
    spec: ExtendedCorruptionSpec,
) -> None:
    src = _make_patterned_rgb((48, 36))
    src_copy = np.asarray(src).copy()

    out1 = apply_extended_corruption(src, spec, sample_index=5, seed=42)
    out2 = apply_extended_corruption(src, spec, sample_index=5, seed=42)

    assert out1.mode == "RGB"
    assert out1.size == (48, 36)
    assert np.array_equal(np.asarray(src), src_copy)
    assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_grayscale_and_tiny_edge_case_images_handled_cleanly() -> None:
    gray = _make_patterned_rgb((32, 32)).convert("L")
    tiny = _make_patterned_rgb((4, 4))

    for spec in EXTENDED_CORRUPTION_SPECS:
        g_out = apply_extended_corruption(gray, spec, sample_index=1, seed=7)
        t_out = apply_extended_corruption(tiny, spec, sample_index=1, seed=7)
        assert g_out.mode == "RGB" and g_out.size == (32, 32)
        assert t_out.mode == "RGB" and t_out.size == (4, 4)


def test_severity_progression_and_compound_behavior() -> None:
    src = _make_patterned_rgb((40, 40))
    arr_src = np.asarray(src, dtype=np.float32)

    # Atmospheric haze increases mean luminance distance toward fog veil monotonically
    h1 = np.asarray(apply_haze_fog(src, 0.25), dtype=np.float32)
    h2 = np.asarray(apply_haze_fog(src, 0.45), dtype=np.float32)
    h3 = np.asarray(apply_haze_fog(src, 0.65), dtype=np.float32)
    assert np.mean(np.abs(h1 - arr_src)) < np.mean(np.abs(h2 - arr_src)) < np.mean(np.abs(h3 - arr_src))

    # Compound rain + low light is strictly darker on average than rain alone
    rain_only = np.asarray(apply_rain_streaks(src, 24, 0.55, sample_index=3, seed=42), dtype=np.float32)
    comp_spec = next(s for s in EXTENDED_CORRUPTION_SPECS if s.condition_name == "rain_plus_low_light_s2")
    comp_out = np.asarray(apply_extended_corruption(src, comp_spec, sample_index=3, seed=42), dtype=np.float32)
    assert comp_out.mean() < rain_only.mean()

    # Different sample indices produce distinct seeded variations for random-pattern corruptions
    r_a = np.asarray(apply_rain_streaks(src, 24, 0.55, sample_index=0, seed=42))
    r_b = np.asarray(apply_rain_streaks(src, 24, 0.55, sample_index=9, seed=42))
    assert not np.array_equal(r_a, r_b)


def test_invalid_inputs_and_parameters_raise_clear_errors() -> None:
    src = _make_patterned_rgb((32, 32))
    with pytest.raises(TypeError):
        apply_haze_fog("not_an_image", 0.3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_rain_streaks(src, num_streaks=-1, alpha=0.5)
    with pytest.raises(ValueError):
        apply_snow_particles(src, density=1.5, alpha=0.5)
    with pytest.raises(ValueError):
        apply_shadow_overlay(src, shadow_factor=0.0)
    with pytest.raises(ValueError):
        apply_jpeg_compression(src, quality=0)
    with pytest.raises(ValueError):
        apply_downscale_upscale(src, scale_factor=1.2)
    with pytest.raises(ValueError):
        apply_perspective_distortion(src, distortion_scale=0.9)
    with pytest.raises(ValueError):
        apply_motion_blur(src, kernel_size=4)
    with pytest.raises(ValueError):
        apply_color_saturation(src, saturation_factor=-0.1)
    with pytest.raises(ValueError):
        apply_low_contrast(src, contrast_factor=-0.5)

    bad_spec = ExtendedCorruptionSpec(
        condition_name="bad",
        category="weather_environment",
        corruption_type="unknown_type",
        severity=1,
        parameter_label="bad",
        parameters={},
        is_compound=False,
        component_types=("unknown_type",),
        description="invalid",
    )
    with pytest.raises(ValueError):
        apply_extended_corruption(src, bad_spec)


class _DummyPILDataset(Dataset):
    def __init__(self, num_samples: int = 8) -> None:
        self.images = [_make_patterned_rgb((36, 36)) for _ in range(num_samples)]
        self.targets = [i % 43 for i in range(num_samples)]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        return self.images[index].copy(), self.targets[index]


def test_shared_evaluation_pipeline_determinism_and_metrics() -> None:
    torch.manual_seed(0)
    m1 = TrafficSignCNN(num_classes=43)
    m2 = TrafficSignCNN(num_classes=43)
    spec = next(s for s in EXTENDED_CORRUPTION_SPECS if s.condition_name == "haze_plus_low_contrast_s1")

    ds1 = ExtendedCorruptedDataset(_DummyPILDataset(8), spec=spec, seed=42)
    ds2 = ExtendedCorruptedDataset(_DummyPILDataset(8), spec=spec, seed=42)
    loader1 = DataLoader(ds1, batch_size=4, shuffle=False, num_workers=0)
    loader2 = DataLoader(ds2, batch_size=4, shuffle=False, num_workers=0)

    res1 = evaluate_extended_condition_shared(
        {"v1": m1, "v2": m2}, loader1, device=torch.device("cpu"), num_classes=43
    )
    res2 = evaluate_extended_condition_shared(
        {"v1": m1, "v2": m2}, loader2, device=torch.device("cpu"), num_classes=43
    )

    for key in ("v1", "v2"):
        assert res1[key]["num_samples"] == 8
        assert 0.0 <= res1[key]["accuracy"] <= 1.0
        assert 0.0 <= res1[key]["macro_f1"] <= 1.0
        assert 0.0 <= res1[key]["mean_confidence"] <= 1.0
        assert np.isclose(res1[key]["accuracy"], res2[key]["accuracy"])
        assert np.isclose(res1[key]["mean_confidence"], res2[key]["mean_confidence"])
        assert res1[key]["confusion_matrix"].shape == (43, 43)
