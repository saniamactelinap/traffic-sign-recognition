"""Extended realistic and compound corruption robustness benchmark on GTSRB."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from ml.data.class_mapping import NUM_CLASSES, get_class_name
from ml.data.dataset import get_test_dataset
from ml.data.validation import validate_dataset
from ml.evaluation.class_robustness import DEFAULT_MODEL_VARIANTS, ModelVariantSpec
from ml.evaluation.error_analysis import CLASS_TO_CATEGORY
from ml.evaluation.evaluate import DEFAULT_REPORTS_DIR, load_checkpoint_model
from ml.evaluation.robustness import (
    DEFAULT_SEED,
    apply_gaussian_noise,
    apply_low_light,
)
from ml.models.cnn import DEFAULT_DROPOUT_RATE
from ml.preprocessing.transforms import get_eval_transforms

DEFAULT_EXTENDED_ROBUSTNESS_DIR: Path = DEFAULT_REPORTS_DIR / "extended_robustness"

CATEGORY_LABELS: dict[str, str] = {
    "clean": "Clean Reference",
    "weather_environment": "Weather & Environment",
    "image_quality_camera": "Image Quality & Camera",
    "compound": "Compound Corruptions",
}

CORRUPTION_TYPE_LABELS: dict[str, str] = {
    "clean": "Clean",
    "rain_streaks": "Rain Streaks",
    "snow_particles": "Snow Particles",
    "shadow_overlay": "Shadow Overlay",
    "haze_fog": "Haze / Fog",
    "jpeg_compression": "JPEG Compression",
    "pixelation_resample": "Downscale-Upscale",
    "perspective_warp": "Perspective Warp",
    "motion_blur": "Motion Blur",
    "color_saturation": "Saturation Shift",
    "rain_plus_low_light": "Rain + Low Light",
    "shadow_plus_low_light": "Shadow + Low Light",
    "motion_blur_plus_jpeg": "Motion Blur + JPEG",
    "haze_plus_low_contrast": "Haze + Low Contrast",
    "downscale_plus_noise": "Downscale + Noise",
}


@dataclass(frozen=True)
class ExtendedCorruptionSpec:
    """Configuration for a single realistic or compound evaluation condition."""

    condition_name: str
    category: str
    corruption_type: str
    severity: int
    parameter_label: str
    parameters: dict[str, Any]
    is_compound: bool
    component_types: tuple[str, ...]
    description: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _validate_pil_rgb(image: Image.Image) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}.")
    if image.width <= 0 or image.height <= 0:
        raise ValueError(f"Image must have positive dimensions, got {image.size}.")
    return image.convert("RGB")


def _sample_rng(seed: int, sample_index: int, salt: int) -> np.random.Generator:
    mixed_seed = (int(seed) * 1000003 + int(sample_index) * 97 + int(salt)) & 0xFFFFFFFF
    return np.random.default_rng(mixed_seed)


def apply_rain_streaks(
    image: Image.Image,
    num_streaks: int,
    alpha: float,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Overlay deterministic semi-transparent diagonal rain streaks preserving RGB and dimensions."""
    if num_streaks < 0 or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"Invalid rain parameters: num_streaks={num_streaks}, alpha={alpha}.")
    rgb = _validate_pil_rgb(image)
    w, h = rgb.size
    rng = _sample_rng(seed, sample_index, salt=11)

    overlay = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(overlay)
    scale = max(1.0, min(w, h) / 32.0)
    streak_len_min = max(4, int(round(5 * scale)))
    streak_len_max = max(streak_len_min + 1, int(round(12 * scale)))
    line_w = max(1, int(round(scale)))
    # Slant angle deterministic per sample (around 72 to 82 deg from horizontal)
    dx_ratio = float(rng.uniform(-0.32, -0.14)) if rng.random() < 0.5 else float(rng.uniform(0.14, 0.32))

    for _ in range(int(num_streaks)):
        x0 = int(rng.integers(0, max(1, w)))
        y0 = int(rng.integers(-h // 4, h))
        length = int(rng.integers(streak_len_min, streak_len_max + 1))
        x1 = int(round(x0 + dx_ratio * length))
        y1 = y0 + length
        intensity = int(rng.integers(180, 256))
        draw.line([(x0, y0), (x1, y1)], fill=intensity, width=line_w)

    mask = np.asarray(overlay, dtype=np.float32) / 255.0
    blend_alpha = (mask * float(alpha))[..., None]
    rain_color = np.array([220.0, 228.0, 240.0], dtype=np.float32)
    base_arr = np.asarray(rgb, dtype=np.float32)
    out = np.clip(base_arr * (1.0 - blend_alpha) + rain_color * blend_alpha, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_snow_particles(
    image: Image.Image,
    density: float,
    alpha: float,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Overlay deterministic snow-like particles and subtle winter glare."""
    if not (0.0 <= float(density) <= 1.0) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"Invalid snow parameters: density={density}, alpha={alpha}.")
    rgb = _validate_pil_rgb(image)
    w, h = rgb.size
    rng = _sample_rng(seed, sample_index, salt=23)

    overlay = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(overlay)
    n_flakes = max(1, int(round(float(density) * w * h / 4.0))) if density > 0 else 0
    max_r = max(1, int(round(max(1.0, min(w, h) / 24.0))))

    for _ in range(n_flakes):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rad = int(rng.integers(0, max_r + 1))
        bright = int(rng.integers(205, 256))
        if rad <= 0:
            draw.point((cx, cy), fill=bright)
        else:
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=bright)

    if w >= 5 and h >= 5:
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.6))

    mask = np.asarray(overlay, dtype=np.float32) / 255.0
    flake_alpha = np.clip(mask * float(alpha) + float(alpha) * 0.10, 0.0, 1.0)[..., None]
    snow_color = np.array([242.0, 246.0, 252.0], dtype=np.float32)
    base_arr = np.asarray(rgb, dtype=np.float32)
    out = np.clip(base_arr * (1.0 - flake_alpha) + snow_color * flake_alpha, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_shadow_overlay(
    image: Image.Image,
    shadow_factor: float,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Apply a deterministic soft-edged directional cast shadow across part of the sign."""
    if not (0.0 < float(shadow_factor) <= 1.0):
        raise ValueError(f"shadow_factor must be in (0, 1], got {shadow_factor!r}.")
    rgb = _validate_pil_rgb(image)
    w, h = rgb.size
    rng = _sample_rng(seed, sample_index, salt=37)

    # Create linear half-plane signed distance with random angle and offset covering ~35-65%
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    offset = float(rng.uniform(-0.18, 0.18))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1)) - 0.5
    ny = (yy / max(1, h - 1)) - 0.5
    proj = nx * np.cos(theta) + ny * np.sin(theta) - offset

    # Smooth transition across width ~0.12 of image
    soft_mask = 1.0 / (1.0 + np.exp(-proj / 0.045))
    factor_map = (1.0 - soft_mask) + soft_mask * float(shadow_factor)
    base_arr = np.asarray(rgb, dtype=np.float32)
    out = np.clip(base_arr * factor_map[..., None], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_haze_fog(
    image: Image.Image,
    veil_alpha: float,
    atmospheric_rgb: tuple[float, float, float] = (225.0, 228.0, 232.0),
) -> Image.Image:
    """Apply uniform atmospheric scattering haze/fog veil preserving RGB and dimensions."""
    if not (0.0 <= float(veil_alpha) <= 1.0):
        raise ValueError(f"veil_alpha must be in [0, 1], got {veil_alpha!r}.")
    rgb = _validate_pil_rgb(image)
    base_arr = np.asarray(rgb, dtype=np.float32)
    atmo = np.array(atmospheric_rgb, dtype=np.float32)
    a = float(veil_alpha)
    out = np.clip((1.0 - a) * base_arr + a * atmo, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def apply_jpeg_compression(image: Image.Image, quality: int) -> Image.Image:
    """Simulate lossy JPEG compression artifacts via in-memory encode/decode."""
    q = int(quality)
    if not (1 <= q <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality!r}.")
    rgb = _validate_pil_rgb(image)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def apply_downscale_upscale(image: Image.Image, scale_factor: float) -> Image.Image:
    """Simulate spatial resolution loss via bilinear downscale followed by bilinear upscale."""
    sf = float(scale_factor)
    if not (0.0 < sf <= 1.0):
        raise ValueError(f"scale_factor must be in (0, 1], got {scale_factor!r}.")
    rgb = _validate_pil_rgb(image)
    w, h = rgb.size
    low_w = max(2, int(round(w * sf)))
    low_h = max(2, int(round(h * sf)))
    down = rgb.resize((low_w, low_h), resample=Image.Resampling.BILINEAR)
    up = down.resize((w, h), resample=Image.Resampling.BILINEAR)
    down.close()
    return up


def apply_perspective_distortion(
    image: Image.Image,
    distortion_scale: float,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Apply deterministic projective perspective warp while keeping exact image size."""
    ds = float(distortion_scale)
    if not (0.0 <= ds <= 0.6):
        raise ValueError(f"distortion_scale must be in [0, 0.6], got {distortion_scale!r}.")
    rgb = _validate_pil_rgb(image)
    if ds == 0.0 or min(rgb.size) < 4:
        return rgb.copy()
    w, h = rgb.size
    rng = _sample_rng(seed, sample_index, salt=53)
    half_w = ds * 0.5 * w
    half_h = ds * 0.5 * h
    startpoints = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
    endpoints = [
        [int(round(rng.uniform(0, half_w))), int(round(rng.uniform(0, half_h)))],
        [int(round(w - 1 - rng.uniform(0, half_w))), int(round(rng.uniform(0, half_h)))],
        [int(round(w - 1 - rng.uniform(0, half_w))), int(round(h - 1 - rng.uniform(0, half_h)))],
        [int(round(rng.uniform(0, half_w))), int(round(h - 1 - rng.uniform(0, half_h)))],
    ]
    warped = TF.perspective(
        rgb,
        startpoints=startpoints,
        endpoints=endpoints,
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )
    return warped.convert("RGB")


def apply_motion_blur(
    image: Image.Image,
    kernel_size: int,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Apply deterministic directional linear motion blur kernel scaled cleanly to odd size."""
    k_base = int(kernel_size)
    if k_base < 1 or k_base % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size!r}.")
    rgb = _validate_pil_rgb(image)
    if k_base == 1:
        return rgb.copy()

    w, h = rgb.size
    scale = max(1.0, min(w, h) / 36.0)
    k = max(3, int(round(k_base * scale)))
    if k % 2 == 0:
        k += 1

    rng = _sample_rng(seed, sample_index, salt=71)
    angle_deg = float(rng.uniform(0.0, 180.0))

    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot_mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot_mat, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    else:
        kernel[k // 2, :] = 1.0 / k

    arr = np.asarray(rgb, dtype=np.uint8)
    blurred = cv2.filter2D(arr, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    return Image.fromarray(blurred, mode="RGB")


def apply_color_saturation(image: Image.Image, saturation_factor: float) -> Image.Image:
    """Adjust RGB color saturation (0.0 = grayscale, 1.0 = original)."""
    sf = float(saturation_factor)
    if sf < 0.0:
        raise ValueError(f"saturation_factor must be >= 0, got {saturation_factor!r}.")
    rgb = _validate_pil_rgb(image)
    return ImageEnhance.Color(rgb).enhance(sf)


def apply_low_contrast(image: Image.Image, contrast_factor: float) -> Image.Image:
    """Reduce RGB contrast via PIL ImageEnhance.Contrast."""
    cf = float(contrast_factor)
    if cf < 0.0:
        raise ValueError(f"contrast_factor must be >= 0, got {contrast_factor!r}.")
    rgb = _validate_pil_rgb(image)
    return ImageEnhance.Contrast(rgb).enhance(cf)


EXTENDED_CORRUPTION_SPECS: tuple[ExtendedCorruptionSpec, ...] = (
    ExtendedCorruptionSpec(
        condition_name="clean",
        category="clean",
        corruption_type="clean",
        severity=0,
        parameter_label="none",
        parameters={},
        is_compound=False,
        component_types=("clean",),
        description="Unperturbed GTSRB test images (clean reference).",
    ),
    # A. Weather & Environmental Conditions
    ExtendedCorruptionSpec(
        condition_name="rain_streaks_s1",
        category="weather_environment",
        corruption_type="rain_streaks",
        severity=1,
        parameter_label="streaks=12, alpha=0.35",
        parameters={"num_streaks": 12, "alpha": 0.35},
        is_compound=False,
        component_types=("rain_streaks",),
        description="Light synthetic diagonal rain streaks (12 streaks, alpha=0.35).",
    ),
    ExtendedCorruptionSpec(
        condition_name="rain_streaks_s2",
        category="weather_environment",
        corruption_type="rain_streaks",
        severity=2,
        parameter_label="streaks=24, alpha=0.55",
        parameters={"num_streaks": 24, "alpha": 0.55},
        is_compound=False,
        component_types=("rain_streaks",),
        description="Moderate synthetic diagonal rain streaks (24 streaks, alpha=0.55).",
    ),
    ExtendedCorruptionSpec(
        condition_name="rain_streaks_s3",
        category="weather_environment",
        corruption_type="rain_streaks",
        severity=3,
        parameter_label="streaks=40, alpha=0.75",
        parameters={"num_streaks": 40, "alpha": 0.75},
        is_compound=False,
        component_types=("rain_streaks",),
        description="Heavy synthetic diagonal rain streaks (40 streaks, alpha=0.75).",
    ),
    ExtendedCorruptionSpec(
        condition_name="snow_particles_s1",
        category="weather_environment",
        corruption_type="snow_particles",
        severity=1,
        parameter_label="density=0.025, alpha=0.55",
        parameters={"density": 0.025, "alpha": 0.55},
        is_compound=False,
        component_types=("snow_particles",),
        description="Light synthetic snow particles (density=0.025, alpha=0.55).",
    ),
    ExtendedCorruptionSpec(
        condition_name="snow_particles_s2",
        category="weather_environment",
        corruption_type="snow_particles",
        severity=2,
        parameter_label="density=0.060, alpha=0.72",
        parameters={"density": 0.060, "alpha": 0.72},
        is_compound=False,
        component_types=("snow_particles",),
        description="Moderate synthetic snow particles (density=0.060, alpha=0.72).",
    ),
    ExtendedCorruptionSpec(
        condition_name="snow_particles_s3",
        category="weather_environment",
        corruption_type="snow_particles",
        severity=3,
        parameter_label="density=0.110, alpha=0.88",
        parameters={"density": 0.110, "alpha": 0.88},
        is_compound=False,
        component_types=("snow_particles",),
        description="Heavy synthetic snow particles (density=0.110, alpha=0.88).",
    ),
    ExtendedCorruptionSpec(
        condition_name="shadow_overlay_s1",
        category="weather_environment",
        corruption_type="shadow_overlay",
        severity=1,
        parameter_label="shadow_factor=0.55",
        parameters={"shadow_factor": 0.55},
        is_compound=False,
        component_types=("shadow_overlay",),
        description="Mild directional cast shadow darkening half-plane to factor 0.55.",
    ),
    ExtendedCorruptionSpec(
        condition_name="shadow_overlay_s2",
        category="weather_environment",
        corruption_type="shadow_overlay",
        severity=2,
        parameter_label="shadow_factor=0.38",
        parameters={"shadow_factor": 0.38},
        is_compound=False,
        component_types=("shadow_overlay",),
        description="Moderate directional cast shadow darkening half-plane to factor 0.38.",
    ),
    ExtendedCorruptionSpec(
        condition_name="shadow_overlay_s3",
        category="weather_environment",
        corruption_type="shadow_overlay",
        severity=3,
        parameter_label="shadow_factor=0.22",
        parameters={"shadow_factor": 0.22},
        is_compound=False,
        component_types=("shadow_overlay",),
        description="Severe directional cast shadow darkening half-plane to factor 0.22.",
    ),
    ExtendedCorruptionSpec(
        condition_name="haze_fog_s1",
        category="weather_environment",
        corruption_type="haze_fog",
        severity=1,
        parameter_label="veil_alpha=0.25",
        parameters={"veil_alpha": 0.25},
        is_compound=False,
        component_types=("haze_fog",),
        description="Light atmospheric fog veil (veil_alpha=0.25).",
    ),
    ExtendedCorruptionSpec(
        condition_name="haze_fog_s2",
        category="weather_environment",
        corruption_type="haze_fog",
        severity=2,
        parameter_label="veil_alpha=0.45",
        parameters={"veil_alpha": 0.45},
        is_compound=False,
        component_types=("haze_fog",),
        description="Moderate atmospheric fog veil (veil_alpha=0.45).",
    ),
    ExtendedCorruptionSpec(
        condition_name="haze_fog_s3",
        category="weather_environment",
        corruption_type="haze_fog",
        severity=3,
        parameter_label="veil_alpha=0.65",
        parameters={"veil_alpha": 0.65},
        is_compound=False,
        component_types=("haze_fog",),
        description="Dense atmospheric fog veil (veil_alpha=0.65).",
    ),
    # B. Image Quality & Camera Conditions
    ExtendedCorruptionSpec(
        condition_name="jpeg_compression_s1",
        category="image_quality_camera",
        corruption_type="jpeg_compression",
        severity=1,
        parameter_label="quality=50",
        parameters={"quality": 50},
        is_compound=False,
        component_types=("jpeg_compression",),
        description="Mild lossy JPEG compression (quality=50).",
    ),
    ExtendedCorruptionSpec(
        condition_name="jpeg_compression_s2",
        category="image_quality_camera",
        corruption_type="jpeg_compression",
        severity=2,
        parameter_label="quality=25",
        parameters={"quality": 25},
        is_compound=False,
        component_types=("jpeg_compression",),
        description="Moderate lossy JPEG compression (quality=25).",
    ),
    ExtendedCorruptionSpec(
        condition_name="jpeg_compression_s3",
        category="image_quality_camera",
        corruption_type="jpeg_compression",
        severity=3,
        parameter_label="quality=10",
        parameters={"quality": 10},
        is_compound=False,
        component_types=("jpeg_compression",),
        description="Aggressive lossy JPEG compression (quality=10).",
    ),
    ExtendedCorruptionSpec(
        condition_name="pixelation_resample_s1",
        category="image_quality_camera",
        corruption_type="pixelation_resample",
        severity=1,
        parameter_label="scale=0.70",
        parameters={"scale_factor": 0.70},
        is_compound=False,
        component_types=("pixelation_resample",),
        description="Mild bilinear downscale (0.70x) followed by upscale.",
    ),
    ExtendedCorruptionSpec(
        condition_name="pixelation_resample_s2",
        category="image_quality_camera",
        corruption_type="pixelation_resample",
        severity=2,
        parameter_label="scale=0.50",
        parameters={"scale_factor": 0.50},
        is_compound=False,
        component_types=("pixelation_resample",),
        description="Moderate bilinear downscale (0.50x) followed by upscale.",
    ),
    ExtendedCorruptionSpec(
        condition_name="pixelation_resample_s3",
        category="image_quality_camera",
        corruption_type="pixelation_resample",
        severity=3,
        parameter_label="scale=0.30",
        parameters={"scale_factor": 0.30},
        is_compound=False,
        component_types=("pixelation_resample",),
        description="Severe bilinear downscale (0.30x) followed by upscale.",
    ),
    ExtendedCorruptionSpec(
        condition_name="perspective_warp_s1",
        category="image_quality_camera",
        corruption_type="perspective_warp",
        severity=1,
        parameter_label="distortion=0.10",
        parameters={"distortion_scale": 0.10},
        is_compound=False,
        component_types=("perspective_warp",),
        description="Mild deterministic projective perspective warp (scale=0.10).",
    ),
    ExtendedCorruptionSpec(
        condition_name="perspective_warp_s2",
        category="image_quality_camera",
        corruption_type="perspective_warp",
        severity=2,
        parameter_label="distortion=0.20",
        parameters={"distortion_scale": 0.20},
        is_compound=False,
        component_types=("perspective_warp",),
        description="Moderate deterministic projective perspective warp (scale=0.20).",
    ),
    ExtendedCorruptionSpec(
        condition_name="perspective_warp_s3",
        category="image_quality_camera",
        corruption_type="perspective_warp",
        severity=3,
        parameter_label="distortion=0.30",
        parameters={"distortion_scale": 0.30},
        is_compound=False,
        component_types=("perspective_warp",),
        description="Strong deterministic projective perspective warp (scale=0.30).",
    ),
    ExtendedCorruptionSpec(
        condition_name="motion_blur_s1",
        category="image_quality_camera",
        corruption_type="motion_blur",
        severity=1,
        parameter_label="kernel=3",
        parameters={"kernel_size": 3},
        is_compound=False,
        component_types=("motion_blur",),
        description="Mild directional motion blur (base kernel_size=3, scaled to native resolution).",
    ),
    ExtendedCorruptionSpec(
        condition_name="motion_blur_s2",
        category="image_quality_camera",
        corruption_type="motion_blur",
        severity=2,
        parameter_label="kernel=5",
        parameters={"kernel_size": 5},
        is_compound=False,
        component_types=("motion_blur",),
        description="Moderate directional motion blur (base kernel_size=5, scaled to native resolution).",
    ),
    ExtendedCorruptionSpec(
        condition_name="motion_blur_s3",
        category="image_quality_camera",
        corruption_type="motion_blur",
        severity=3,
        parameter_label="kernel=7",
        parameters={"kernel_size": 7},
        is_compound=False,
        component_types=("motion_blur",),
        description="Severe directional motion blur (base kernel_size=7, scaled to native resolution).",
    ),
    ExtendedCorruptionSpec(
        condition_name="color_saturation_s1",
        category="image_quality_camera",
        corruption_type="color_saturation",
        severity=1,
        parameter_label="saturation=0.60",
        parameters={"saturation_factor": 0.60},
        is_compound=False,
        component_types=("color_saturation",),
        description="Mild color desaturation (factor=0.60).",
    ),
    ExtendedCorruptionSpec(
        condition_name="color_saturation_s2",
        category="image_quality_camera",
        corruption_type="color_saturation",
        severity=2,
        parameter_label="saturation=0.25",
        parameters={"saturation_factor": 0.25},
        is_compound=False,
        component_types=("color_saturation",),
        description="Heavy color desaturation (factor=0.25).",
    ),
    ExtendedCorruptionSpec(
        condition_name="color_saturation_s3",
        category="image_quality_camera",
        corruption_type="color_saturation",
        severity=3,
        parameter_label="saturation=0.05",
        parameters={"saturation_factor": 0.05},
        is_compound=False,
        component_types=("color_saturation",),
        description="Near-achromatic washed-out color saturation (factor=0.05).",
    ),
    # C. Compound Corruptions (2 severity levels)
    ExtendedCorruptionSpec(
        condition_name="rain_plus_low_light_s1",
        category="compound",
        corruption_type="rain_plus_low_light",
        severity=1,
        parameter_label="rain(12,0.35)+bright(0.65)",
        parameters={"num_streaks": 12, "alpha": 0.35, "brightness_factor": 0.65},
        is_compound=True,
        component_types=("rain_streaks", "low_light"),
        description="Moderate compound rain streaks followed by low-light dimming (brightness=0.65).",
    ),
    ExtendedCorruptionSpec(
        condition_name="rain_plus_low_light_s2",
        category="compound",
        corruption_type="rain_plus_low_light",
        severity=2,
        parameter_label="rain(24,0.55)+bright(0.40)",
        parameters={"num_streaks": 24, "alpha": 0.55, "brightness_factor": 0.40},
        is_compound=True,
        component_types=("rain_streaks", "low_light"),
        description="Severe compound rain streaks followed by strong low-light dimming (brightness=0.40).",
    ),
    ExtendedCorruptionSpec(
        condition_name="shadow_plus_low_light_s1",
        category="compound",
        corruption_type="shadow_plus_low_light",
        severity=1,
        parameter_label="shadow(0.55)+bright(0.70)",
        parameters={"shadow_factor": 0.55, "brightness_factor": 0.70},
        is_compound=True,
        component_types=("shadow_overlay", "low_light"),
        description="Compound partial shadow overlay (0.55) combined with ambient dimming (0.70).",
    ),
    ExtendedCorruptionSpec(
        condition_name="shadow_plus_low_light_s2",
        category="compound",
        corruption_type="shadow_plus_low_light",
        severity=2,
        parameter_label="shadow(0.38)+bright(0.45)",
        parameters={"shadow_factor": 0.38, "brightness_factor": 0.45},
        is_compound=True,
        component_types=("shadow_overlay", "low_light"),
        description="Severe partial shadow overlay (0.38) combined with strong dimming (0.45).",
    ),
    ExtendedCorruptionSpec(
        condition_name="motion_blur_plus_jpeg_s1",
        category="compound",
        corruption_type="motion_blur_plus_jpeg",
        severity=1,
        parameter_label="motion(3)+jpeg(35)",
        parameters={"kernel_size": 3, "quality": 35},
        is_compound=True,
        component_types=("motion_blur", "jpeg_compression"),
        description="Compound mild motion blur (kernel=3) followed by JPEG compression (q=35).",
    ),
    ExtendedCorruptionSpec(
        condition_name="motion_blur_plus_jpeg_s2",
        category="compound",
        corruption_type="motion_blur_plus_jpeg",
        severity=2,
        parameter_label="motion(5)+jpeg(15)",
        parameters={"kernel_size": 5, "quality": 15},
        is_compound=True,
        component_types=("motion_blur", "jpeg_compression"),
        description="Severe motion blur (kernel=5) followed by aggressive JPEG compression (q=15).",
    ),
    ExtendedCorruptionSpec(
        condition_name="haze_plus_low_contrast_s1",
        category="compound",
        corruption_type="haze_plus_low_contrast",
        severity=1,
        parameter_label="haze(0.25)+contrast(0.75)",
        parameters={"veil_alpha": 0.25, "contrast_factor": 0.75},
        is_compound=True,
        component_types=("haze_fog", "low_contrast"),
        description="Compound atmospheric haze (0.25) combined with contrast loss (0.75).",
    ),
    ExtendedCorruptionSpec(
        condition_name="haze_plus_low_contrast_s2",
        category="compound",
        corruption_type="haze_plus_low_contrast",
        severity=2,
        parameter_label="haze(0.45)+contrast(0.50)",
        parameters={"veil_alpha": 0.45, "contrast_factor": 0.50},
        is_compound=True,
        component_types=("haze_fog", "low_contrast"),
        description="Severe atmospheric haze (0.45) combined with heavy contrast loss (0.50).",
    ),
    ExtendedCorruptionSpec(
        condition_name="downscale_plus_noise_s1",
        category="compound",
        corruption_type="downscale_plus_noise",
        severity=1,
        parameter_label="scale(0.60)+noise(12)",
        parameters={"scale_factor": 0.60, "std": 12.0},
        is_compound=True,
        component_types=("pixelation_resample", "gaussian_noise"),
        description="Compound bilinear downscale (0.60x) followed by Gaussian sensor noise (std=12).",
    ),
    ExtendedCorruptionSpec(
        condition_name="downscale_plus_noise_s2",
        category="compound",
        corruption_type="downscale_plus_noise",
        severity=2,
        parameter_label="scale(0.40)+noise(25)",
        parameters={"scale_factor": 0.40, "std": 25.0},
        is_compound=True,
        component_types=("pixelation_resample", "gaussian_noise"),
        description="Severe bilinear downscale (0.40x) followed by Gaussian sensor noise (std=25).",
    ),
)


def apply_extended_corruption(
    image: Image.Image,
    spec: ExtendedCorruptionSpec,
    sample_index: int = 0,
    seed: int = DEFAULT_SEED,
) -> Image.Image:
    """Apply a realistic single or compound corruption spec deterministically."""
    rgb = _validate_pil_rgb(image)
    p = spec.parameters
    ctype = spec.corruption_type

    if ctype == "clean":
        return rgb.copy()
    if ctype == "rain_streaks":
        return apply_rain_streaks(rgb, p["num_streaks"], p["alpha"], sample_index=sample_index, seed=seed)
    if ctype == "snow_particles":
        return apply_snow_particles(rgb, p["density"], p["alpha"], sample_index=sample_index, seed=seed)
    if ctype == "shadow_overlay":
        return apply_shadow_overlay(rgb, p["shadow_factor"], sample_index=sample_index, seed=seed)
    if ctype == "haze_fog":
        return apply_haze_fog(rgb, p["veil_alpha"])
    if ctype == "jpeg_compression":
        return apply_jpeg_compression(rgb, p["quality"])
    if ctype == "pixelation_resample":
        return apply_downscale_upscale(rgb, p["scale_factor"])
    if ctype == "perspective_warp":
        return apply_perspective_distortion(rgb, p["distortion_scale"], sample_index=sample_index, seed=seed)
    if ctype == "motion_blur":
        return apply_motion_blur(rgb, p["kernel_size"], sample_index=sample_index, seed=seed)
    if ctype == "color_saturation":
        return apply_color_saturation(rgb, p["saturation_factor"])

    # Compound corruptions
    if ctype == "rain_plus_low_light":
        step1 = apply_rain_streaks(rgb, p["num_streaks"], p["alpha"], sample_index=sample_index, seed=seed)
        try:
            return apply_low_light(step1, factor=p["brightness_factor"])
        finally:
            step1.close()
    if ctype == "shadow_plus_low_light":
        step1 = apply_shadow_overlay(rgb, p["shadow_factor"], sample_index=sample_index, seed=seed)
        try:
            return apply_low_light(step1, factor=p["brightness_factor"])
        finally:
            step1.close()
    if ctype == "motion_blur_plus_jpeg":
        step1 = apply_motion_blur(rgb, p["kernel_size"], sample_index=sample_index, seed=seed)
        try:
            return apply_jpeg_compression(step1, quality=p["quality"])
        finally:
            step1.close()
    if ctype == "haze_plus_low_contrast":
        step1 = apply_haze_fog(rgb, p["veil_alpha"])
        try:
            return apply_low_contrast(step1, contrast_factor=p["contrast_factor"])
        finally:
            step1.close()
    if ctype == "downscale_plus_noise":
        step1 = apply_downscale_upscale(rgb, p["scale_factor"])
        try:
            return apply_gaussian_noise(step1, std=p["std"], sample_index=sample_index, seed=seed)
        finally:
            step1.close()

    raise ValueError(f"Unsupported extended corruption_type: {ctype!r}.")


class ExtendedCorruptedDataset(Dataset):
    """Dataset wrapper applying a deterministic extended PIL corruption before evaluation transforms."""

    def __init__(
        self,
        base_dataset: Dataset,
        spec: ExtendedCorruptionSpec,
        eval_transform: Optional[Callable[[Any], Any]] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.base_dataset = base_dataset
        self.spec = spec
        self.eval_transform = get_eval_transforms() if eval_transform is None else eval_transform
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image, target = self.base_dataset[index]
        corrupted: Optional[Image.Image] = None
        try:
            corrupted = apply_extended_corruption(
                image=image,
                spec=self.spec,
                sample_index=index,
                seed=self.seed,
            )
            tensor = self.eval_transform(corrupted)
        finally:
            if corrupted is not None and corrupted is not image and hasattr(corrupted, "close"):
                corrupted.close()
            if hasattr(image, "close") and callable(image.close):
                image.close()
        return tensor, int(target)


def evaluate_extended_condition_shared(
    models: Mapping[str, nn.Module],
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
) -> dict[str, dict[str, Any]]:
    """Evaluate multiple model variants on one shared deterministic DataLoader."""
    if len(dataloader) == 0:
        raise ValueError("Evaluation DataLoader is empty (0 batches).")
    if not models:
        raise ValueError("At least one model must be supplied for evaluation.")

    criterion = nn.CrossEntropyLoss()
    non_blocking = device.type == "cuda"

    all_targets: list[int] = []
    preds_by_key: dict[str, list[int]] = {k: [] for k in models}
    conf_by_key: dict[str, list[float]] = {k: [] for k in models}
    true_conf_by_key: dict[str, list[float]] = {k: [] for k in models}
    loss_sum_by_key: dict[str, float] = {k: 0.0 for k in models}
    time_by_key: dict[str, float] = {k: 0.0 for k in models}

    for model in models.values():
        model.eval()

    total_samples = 0
    with torch.inference_mode():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)
            batch_size = int(targets.size(0))
            total_samples += batch_size
            all_targets.extend(int(x) for x in targets.detach().cpu().tolist())

            for key, model in models.items():
                t0 = time.perf_counter()
                logits = model(images)
                loss = criterion(logits, targets)
                probs = torch.softmax(logits, dim=1)
                confs, preds = probs.max(dim=1)
                true_confs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                time_by_key[key] += time.perf_counter() - t0

                loss_sum_by_key[key] += float(loss.item()) * batch_size
                preds_by_key[key].extend(int(x) for x in preds.detach().cpu().tolist())
                conf_by_key[key].extend(float(x) for x in confs.detach().cpu().tolist())
                true_conf_by_key[key].extend(float(x) for x in true_confs.detach().cpu().tolist())

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader yielded 0 samples.")

    y_true = np.asarray(all_targets, dtype=np.int64)
    labels = list(range(num_classes))
    results: dict[str, dict[str, Any]] = {}

    for key in models:
        y_pred = np.asarray(preds_by_key[key], dtype=np.int64)
        confs_np = np.asarray(conf_by_key[key], dtype=np.float64)
        true_confs_np = np.asarray(true_conf_by_key[key], dtype=np.float64)
        correct_mask = y_true == y_pred
        incorrect_mask = ~correct_mask

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
        per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )

        correct_samples = int(np.sum(correct_mask))
        overconf_err = int(np.sum(incorrect_mask & (confs_np >= 0.90)))
        results[key] = {
            "num_samples": total_samples,
            "num_classes": num_classes,
            "correct_samples": correct_samples,
            "incorrect_samples": int(total_samples - correct_samples),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "test_loss": float(loss_sum_by_key[key] / total_samples),
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_p),
            "weighted_recall": float(weighted_r),
            "weighted_f1": float(weighted_f1),
            "mean_confidence": float(np.mean(confs_np)),
            "std_confidence": float(np.std(confs_np, ddof=1)) if total_samples > 1 else 0.0,
            "mean_true_class_confidence": float(np.mean(true_confs_np)),
            "mean_correct_confidence": float(np.mean(confs_np[correct_mask])) if np.any(correct_mask) else None,
            "mean_incorrect_confidence": float(np.mean(confs_np[incorrect_mask])) if np.any(incorrect_mask) else None,
            "overconfident_error_count_ge90": overconf_err,
            "overconfident_error_rate_ge90": float(overconf_err / total_samples),
            "inference_seconds": float(time_by_key[key]),
            "per_precision": [float(x) for x in per_p],
            "per_recall": [float(x) for x in per_r],
            "per_f1": [float(x) for x in per_f1],
            "per_support": [int(x) for x in per_support],
            "confusion_matrix": cm,
        }
    return results


def _cross_check_reference_clean(
    clean_by_model: Mapping[str, Mapping[str, Any]],
    reports_dir: Path,
) -> dict[str, Any]:
    ref_files = {
        "v1_baseline": reports_dir / "test_metrics.json",
        "v2_augmented": reports_dir / "augmented_test_metrics.json",
        "v3_illumination": reports_dir / "illumination_test_test_metrics.json",
    }
    checks: dict[str, Any] = {}
    for key, ref_path in ref_files.items():
        if not ref_path.is_file():
            checks[key] = {"reference_found": False}
            continue
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_acc = float(ref["test_accuracy"])
        meas_acc = float(clean_by_model[key]["accuracy"])
        diff = abs(meas_acc - ref_acc)
        if diff > 1e-6:
            raise RuntimeError(
                f"Clean GTSRB test accuracy mismatch for {key}: measured={meas_acc:.8f}, "
                f"reference {ref_path.name}={ref_acc:.8f} (diff={diff:.8e})."
            )
        checks[key] = {
            "reference_found": True,
            "reference_path": str(ref_path),
            "reference_accuracy": ref_acc,
            "measured_accuracy": meas_acc,
            "abs_diff": diff,
        }
    return checks


def _save_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> str:
    if not rows:
        raise ValueError(f"Cannot write empty CSV table '{path}'.")
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _plot_condition_comparison(
    condition_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[ExtendedCorruptionSpec],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot max-severity accuracy per corruption family across V1, V2, and V3."""
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    by_cond = {r["condition_name"]: r for r in condition_rows}
    # Order: Clean followed by worst severity of each corruption type
    family_reps: list[ExtendedCorruptionSpec] = []
    seen_types: dict[str, ExtendedCorruptionSpec] = {}
    for sp in specs:
        prev = seen_types.get(sp.corruption_type)
        if prev is None or sp.severity > prev.severity:
            seen_types[sp.corruption_type] = sp
    for ctype in CORRUPTION_TYPE_LABELS:
        if ctype in seen_types:
            family_reps.append(seen_types[ctype])

    x = np.arange(len(family_reps))
    w = 0.26
    fig, ax = plt.subplots(figsize=(16.5, 6.2))
    try:
        for idx, v in enumerate(variants):
            vals = [by_cond[sp.condition_name][f"{v.key}_accuracy"] * 100.0 for sp in family_reps]
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=colors[v.key], label=v.label)
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.9,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )

        tick_labels = [
            "Clean" if sp.severity == 0 else f"{CORRUPTION_TYPE_LABELS[sp.corruption_type]} (S{sp.severity})"
            for sp in family_reps
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, rotation=28, ha="right", fontsize=8.8)
        ax.set_ylim(0.0, 114.0)
        ax.set_ylabel("GTSRB Test Accuracy (%)")
        ax.set_title("Extended & Compound Robustness: Highest Severity Comparison Across Variants", fontsize=12.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=9.2)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_severity_curves(
    summary_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot Clean (S0) -> S1 -> S2 -> S3 severity-response curves across the 9 new single corruptions."""
    single_types = [
        "rain_streaks",
        "snow_particles",
        "shadow_overlay",
        "haze_fog",
        "jpeg_compression",
        "pixelation_resample",
        "perspective_warp",
        "motion_blur",
        "color_saturation",
    ]
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    markers = {"v1_baseline": "o", "v2_augmented": "s", "v3_illumination": "^"}
    clean_acc = {
        r["model_key"]: r["accuracy"] * 100.0 for r in summary_rows if r["condition_name"] == "clean"
    }

    fig, axes = plt.subplots(3, 3, figsize=(15.0, 11.5), sharex=True, sharey=True)
    try:
        for ax, ctype in zip(axes.flat, single_types):
            for v in variants:
                sub = sorted(
                    (r for r in summary_rows if r["model_key"] == v.key and r["corruption_type"] == ctype),
                    key=lambda x: x["severity"],
                )
                sevs = [0] + [int(r["severity"]) for r in sub]
                accs = [clean_acc[v.key]] + [r["accuracy"] * 100.0 for r in sub]
                ax.plot(
                    sevs,
                    accs,
                    marker=markers[v.key],
                    linewidth=2.0,
                    color=colors[v.key],
                    label=v.label,
                )
            ax.set_title(CORRUPTION_TYPE_LABELS[ctype], fontsize=10.5, fontweight="bold")
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels(["Clean", "S1", "S2", "S3"], fontsize=8.8)
            ax.set_ylim(0.0, 105.0)
            ax.grid(True, linestyle=":", alpha=0.5)

        for ax in axes[:, 0]:
            ax.set_ylabel("Accuracy (%)")
        for ax in axes[2, :]:
            ax.set_xlabel("Severity Level")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle("Severity-Response Curves Across 9 New Single Corruptions (Clean -> S3)", fontsize=13.5, fontweight="bold", y=0.985)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=3, frameon=True, fontsize=9.5)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.915))
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_compound_comparison(
    condition_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot compound corruption Accuracy and Macro F1 across V1, V2, and V3."""
    comp_rows = [r for r in condition_rows if r["is_compound"]]
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    x = np.arange(len(comp_rows))
    w = 0.25

    fig, (ax_a, ax_f) = plt.subplots(1, 2, figsize=(16.5, 5.8))
    try:
        for idx, v in enumerate(variants):
            accs = [r[f"{v.key}_accuracy"] * 100.0 for r in comp_rows]
            f1s = [r[f"{v.key}_macro_f1"] * 100.0 for r in comp_rows]
            b1 = ax_a.bar(x + (idx - 1) * w, accs, width=w, color=colors[v.key], label=v.label)
            b2 = ax_f.bar(x + (idx - 1) * w, f1s, width=w, color=colors[v.key], label=v.label)
            for bar, val in zip(b1, accs):
                ax_a.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.5, rotation=90)
            for bar, val in zip(b2, f1s):
                ax_f.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.5, rotation=90)

        labels_x = [f"{CORRUPTION_TYPE_LABELS[r['corruption_type']]} S{r['severity']}" for r in comp_rows]
        for ax, ylabel, title in (
            (ax_a, "Accuracy (%)", "Compound Corruptions — Test Accuracy"),
            (ax_f, "Macro F1 (%)", "Compound Corruptions — Macro F1"),
        ):
            ax.set_xticks(x)
            ax.set_xticklabels(labels_x, rotation=28, ha="right", fontsize=8.5)
            ax.set_ylim(0.0, 114.0)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)

        handles, labels = ax_a.get_legend_handles_labels()
        fig.suptitle("Compound Corruption Performance Across All Three Model Variants", fontsize=13.5, fontweight="bold", y=0.99)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True, fontsize=9.5)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_category_comparison(
    per_model_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot category-level Mean Accuracy and Mean Macro F1 across V1, V2, and V3."""
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    cats = [
        ("Clean Reference", "clean_accuracy", "clean_macro_f1"),
        ("Weather & Environment", "weather_mean_accuracy", "weather_mean_macro_f1"),
        ("Image Quality & Camera", "quality_mean_accuracy", "quality_mean_macro_f1"),
        ("Compound Corruptions", "compound_mean_accuracy", "compound_mean_macro_f1"),
        ("All Extended (Mean)", "mean_corrupted_accuracy", "mean_corrupted_macro_f1"),
    ]
    by_model = {r["model_key"]: r for r in per_model_rows}
    x = np.arange(len(cats))
    w = 0.25

    fig, (ax_a, ax_f) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    try:
        for idx, v in enumerate(variants):
            r = by_model[v.key]
            accs = [r[k_acc] * 100.0 for _, k_acc, _ in cats]
            f1s = [r[k_f1] * 100.0 for _, _, k_f1 in cats]
            b1 = ax_a.bar(x + (idx - 1) * w, accs, width=w, color=colors[v.key], label=v.label)
            b2 = ax_f.bar(x + (idx - 1) * w, f1s, width=w, color=colors[v.key], label=v.label)
            for bar, val in zip(b1, accs):
                ax_a.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)
            for bar, val in zip(b2, f1s):
                ax_f.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)

        for ax, ylabel, title in (
            (ax_a, "Mean Accuracy (%)", "Mean Accuracy by Corruption Category"),
            (ax_f, "Mean Macro F1 (%)", "Mean Macro F1 by Corruption Category"),
        ):
            ax.set_xticks(x)
            ax.set_xticklabels([c[0] for c in cats], rotation=20, ha="right", fontsize=8.8)
            ax.set_ylim(0.0, 114.0)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle=":", alpha=0.5)

        handles, labels = ax_a.get_legend_handles_labels()
        fig.suptitle("Extended Robustness Summary by Condition Category (GTSRB Test, n=12,630)", fontsize=13.5, fontweight="bold", y=0.99)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True, fontsize=9.5)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_degradation_heatmap(
    summary_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot Clean vs Corrupted accuracy degradation heatmap across all 37 corrupted conditions."""
    corrupted_names = [sp.condition_name for sp in EXTENDED_CORRUPTION_SPECS if sp.condition_name != "clean"]
    lookup = {(r["model_key"], r["condition_name"]): r for r in summary_rows}
    # Sort descending by average degradation across variants (most damaging on top)
    corrupted_names.sort(
        key=lambda cname: np.mean([lookup[(v.key, cname)]["accuracy_drop_pp"] for v in variants]),
        reverse=True,
    )

    mat = np.zeros((len(corrupted_names), len(variants)), dtype=np.float64)
    for row_i, cname in enumerate(corrupted_names):
        for col_j, v in enumerate(variants):
            mat[row_i, col_j] = lookup[(v.key, cname)]["accuracy_drop_pp"]

    fig, ax = plt.subplots(figsize=(10.5, 13.0))
    try:
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(60.0, float(np.max(mat))))
        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels([v.label for v in variants], fontsize=10, fontweight="bold")
        ax.set_yticks(np.arange(len(corrupted_names)))
        ax.set_yticklabels(corrupted_names, fontsize=8.3)

        thresh = 0.55 * float(np.max(mat))
        for r_i in range(len(corrupted_names)):
            for c_j in range(len(variants)):
                val = mat[r_i, c_j]
                txt_col = "white" if val > thresh else "black"
                ax.text(c_j, r_i, f"{-val:+.1f} pp", ha="center", va="center", color=txt_col, fontsize=7.8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
        cbar.set_label("Accuracy Drop From Clean (percentage points)")
        ax.set_title("Accuracy Degradation vs. Clean Reference (Sorted Most -> Least Damaging)", fontsize=12, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _plot_model_ranking_and_confidence(
    condition_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    variants: Sequence[ModelVariantSpec],
    out_path: Path,
) -> Path:
    """Plot pairwise deltas vs V1 baseline + win counts (left) and confidence behavior (right)."""
    colors = {"v1_baseline": "#4C72B0", "v2_augmented": "#DD8452", "v3_illumination": "#55A868"}
    corrupted = [r for r in condition_rows if r["condition_name"] != "clean"]
    n_cond = len(corrupted)
    wins = {v.key: 0 for v in variants}
    for r in corrupted:
        best_k = max(variants, key=lambda v: r[f"{v.key}_accuracy"]).key
        wins[best_k] += 1

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    try:
        # Left: Win count across 37 corrupted conditions + Mean Gain over V1
        x = np.arange(len(variants))
        win_vals = [wins[v.key] for v in variants]
        mean_gains = [
            float(np.mean([(r[f"{v.key}_accuracy"] - r["v1_baseline_accuracy"]) * 100.0 for r in corrupted]))
            for v in variants
        ]
        bars = ax_l.bar(x, win_vals, width=0.52, color=[colors[v.key] for v in variants])
        for bar, wv, mg in zip(bars, win_vals, mean_gains):
            ax_l.text(
                bar.get_x() + bar.get_width() / 2,
                wv + 0.6,
                f"{wv}/{n_cond} wins\n({mg:+.2f} pp vs V1)",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
            )
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([v.label for v in variants], fontsize=9.8)
        ax_l.set_ylim(0.0, max(38.0, max(win_vals) + 8.0))
        ax_l.set_ylabel(f"Condition Wins (Out of {n_cond} Corrupted Conditions)")
        ax_l.set_title("Model Ranking: Best-Accuracy Wins & Mean Gain vs. V1", fontsize=11, fontweight="bold")
        ax_l.grid(axis="y", linestyle=":", alpha=0.5)

        # Right: Clean Mean Conf, Extended Corrupted Mean Conf, and Mean Overconfident Error Rate (>=0.90)
        metrics_labels = ["Clean Mean\nConfidence", "Corrupted Mean\nConfidence", "Overconfident Errors\n(Conf>=0.90)"]
        xr = np.arange(len(metrics_labels))
        wr = 0.25
        for idx, v in enumerate(variants):
            c_clean = next(r for r in summary_rows if r["model_key"] == v.key and r["condition_name"] == "clean")
            c_corr = [r for r in summary_rows if r["model_key"] == v.key and r["condition_name"] != "clean"]
            vals = [
                c_clean["mean_confidence"] * 100.0,
                float(np.mean([r["mean_confidence"] for r in c_corr])) * 100.0,
                float(np.mean([r["overconfident_error_rate_ge90"] for r in c_corr])) * 100.0,
            ]
            b = ax_r.bar(xr + (idx - 1) * wr, vals, width=wr, color=colors[v.key], label=v.label)
            for bar, val in zip(b, vals):
                ax_r.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, rotation=90)

        ax_r.set_xticks(xr)
        ax_r.set_xticklabels(metrics_labels, fontsize=9.2)
        ax_r.set_ylim(0.0, 115.0)
        ax_r.set_ylabel("Percentage (%)")
        ax_r.set_title("Confidence & Overconfident Error Rate (Clean vs. Extended)", fontsize=11, fontweight="bold")
        ax_r.grid(axis="y", linestyle=":", alpha=0.5)
        ax_r.legend(loc="upper right", fontsize=8.8, frameon=True)

        fig.suptitle("Model Variant Ranking & Calibration-Relevant Confidence Shift Under Extended Corruptions", fontsize=13.0, fontweight="bold", y=0.99)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def _build_markdown_report(payload: Mapping[str, Any]) -> str:
    meta = payload["metadata"]
    per_model = payload["per_model_summary"]
    cond_rows = payload["per_condition_comparison"]
    worst_rows = payload["most_damaging_conditions"]
    comp_analysis = payload["compound_vs_constituent_analysis"]

    lines = [
        "# Extended Realistic & Compound Traffic Sign Robustness Report (Task 31)",
        "",
        f"> **Research Integrity & Split-Reuse Disclosure**: Evaluated on the `{meta['num_samples']:,}`-image official GTSRB **test** split using fixed seed `{meta['seed']}` without retraining or tuning parameters on test outcomes. The official GTSRB test split has been repeatedly reused across Tasks 16–30; therefore these results are **exploratory** benchmarks rather than unbiased real-world generalization estimates. Synthetic PIL/OpenCV corruptions approximate visual degradations and are **not** equivalent to real-world driving capture.",
        "",
        "## 1. Objective",
        "",
        "Extend existing GTSRB robustness testing beyond clean, uniform low-light, Gaussian blur, Gaussian noise, center occlusion, and rotation (`Task 19/23`) by evaluating `Baseline (V1)`, `Standard Aug (V2)`, and `Illum-Aware Aug (V3)` under **37 new realistic and compound visual corruptions** spanning weather/environment, camera/compression quality, and multi-factor compound shifts.",
        "",
        "---",
        "",
        "## 2. Checkpoints & Evaluation Protocol",
        "",
        "| Variant | Checkpoint Path | SHA-256 |",
        "|---|---|---|",
    ]
    for v_key, h in meta["checkpoint_sha256_pre"].items():
        lines.append(f"| `{v_key}` | `{meta['checkpoints'][v_key]['checkpoint_path']}` | `{h}` |")

    lines.extend([
        "",
        f"- **Dataset Split**: GTSRB official test split (`{meta['num_samples']:,}` images, `43` classes).",
        f"- **Preprocessing**: Deterministic corruption applied to loaded PIL image (preserving RGB & native `(W, H)`), followed by shared `get_eval_transforms()` (`Resize(32, 32)`, `ToTensor`, `Normalize(0.5, 0.5)`).",
        f"- **Evaluation Symmetry**: All three models run on identical corrupted batch tensors (`batch_size={meta['batch_size']}`, `device={meta['device']}`, `seed={meta['seed']}`).",
        "",
        "---",
        "",
        "## 3. Extended & Compound Corruption Suite (`38` Total Conditions)",
        "",
        "| Category | Corruption Type | Severities | Parameters | Description |",
        "|---|---|---:|---|---|",
    ])
    for sp in EXTENDED_CORRUPTION_SPECS:
        if sp.condition_name == "clean":
            continue
        if sp.severity == 1:
            type_specs = [x for x in EXTENDED_CORRUPTION_SPECS if x.corruption_type == sp.corruption_type]
            sev_str = ", ".join(f"S{x.severity}: `{x.parameter_label}`" for x in type_specs)
            lines.append(
                f"| `{sp.category}` | `{sp.corruption_type}` | {len(type_specs)} | {sev_str} | {sp.description} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Overall Model Summary Across Categories",
        "",
        "| Variant | Clean Acc | Extended Mean Acc | Rel Drop | Clean Macro F1 | Extended Mean Macro F1 | Weather Mean Acc | Quality/Cam Mean Acc | Compound Mean Acc | Mean Corrupted Conf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in per_model:
        lines.append(
            f"| {r['model_label']} | {r['clean_accuracy']*100:.2f}% | {r['mean_corrupted_accuracy']*100:.2f}% | "
            f"{r['mean_relative_degradation_pct']:.2f}% | {r['clean_macro_f1']*100:.2f}% | {r['mean_corrupted_macro_f1']*100:.2f}% | "
            f"{r['weather_mean_accuracy']*100:.2f}% | {r['quality_mean_accuracy']*100:.2f}% | "
            f"{r['compound_mean_accuracy']*100:.2f}% | {r['mean_corrupted_confidence']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Full Per-Condition Comparison (`V1` vs. `V2` vs. `V3`)",
        "",
        "| Condition | Category | V1 Acc | V2 Acc | V3 Acc | V2-V1 | V3-V1 | V3-V2 | Best Variant |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in cond_rows:
        lines.append(
            f"| `{r['condition_name']}` | `{r['category']}` | {r['v1_baseline_accuracy']*100:.2f}% | "
            f"{r['v2_augmented_accuracy']*100:.2f}% | {r['v3_illumination_accuracy']*100:.2f}% | "
            f"{r['delta_v2_minus_v1_acc_pp']:+.2f} pp | {r['delta_v3_minus_v1_acc_pp']:+.2f} pp | "
            f"{r['delta_v3_minus_v2_acc_pp']:+.2f} pp | {r['best_accuracy_variant']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Most Damaging Conditions",
        "",
        "| Rank | Condition | Mean Acc Across Models | Mean Drop From Clean | V1 Acc | V2 Acc | V3 Acc |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for idx, r in enumerate(worst_rows, start=1):
        lines.append(
            f"| {idx} | `{r['condition_name']}` | {r['mean_accuracy']*100:.2f}% | -{r['mean_drop_pp']:.2f} pp | "
            f"{r['v1_baseline_accuracy']*100:.2f}% | {r['v2_augmented_accuracy']*100:.2f}% | {r['v3_illumination_accuracy']*100:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 7. Compound Corruption Findings",
        "",
        "| Compound Condition | Mean Acc (V1/V2/V3) | V1 Acc | V2 Acc | V3 Acc | Best Single Constituent Reference (Mean Acc) | Additional Compound Drop |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for row in comp_analysis:
        lines.append(
            f"| `{row['condition_name']}` | {row['mean_accuracy']*100:.2f}% | "
            f"{row['v1_accuracy']*100:.2f}% | {row['v2_accuracy']*100:.2f}% | {row['v3_accuracy']*100:.2f}% | "
            f"{row['reference_single_note']} | {row['compound_extra_drop_note']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 8. Key Takeaways & Generalization Analysis",
        "",
        f"1. **Augmentation Generalization**: Across the `37` corrupted conditions, `Standard Aug (V2)` achieved mean accuracy `{per_model[1]['mean_corrupted_accuracy']*100:.2f}%` and `Illum-Aware Aug (V3)` achieved `{per_model[2]['mean_corrupted_accuracy']*100:.2f}%` compared to `Baseline (V1)` `{per_model[0]['mean_corrupted_accuracy']*100:.2f}%`.",
        "2. **Unseen Domain Shifts**: Neither `V2` nor `V3` was trained with JPEG compression, perspective warps, directional motion blur, snow, rain, or cast shadows; gains on illumination/contrast compound shifts reflect transfer from brightness/contrast/gamma jitter, whereas unseen geometric/frequency corruptions still produce sharp degradation at higher severity.",
        f"3. **Confidence Under Extended Shift**: Average softmax confidence on corrupted inputs remained high (`V1`: `{per_model[0]['mean_corrupted_confidence']*100:.2f}%`, `V2`: `{per_model[1]['mean_corrupted_confidence']*100:.2f}%`, `V3`: `{per_model[2]['mean_corrupted_confidence']*100:.2f}%`), reinforcing prior calibration findings that misclassified severe corruptions often retain >=0.90 confidence.",
        "",
        "---",
        "",
        "## 9. Limitations",
        "",
        "- **Repeated Test Split Reuse**: All evaluations use the official GTSRB test split (`n=12,630`), which has been repeatedly analyzed across Tasks 16–30.",
        "- **Synthetic Approximations**: Algorithmic PIL/OpenCV rain, snow, haze, shadow, motion blur, JPEG, and projective warps are controlled proxies and do not model physically accurate lens optics, motion-sensor rolling shutter, wet specular reflections, or real weather precipitation.",
        "- **Low Native Crop Resolution**: Many GTSRB crops are near `32x32` pixels before evaluation resizing, which constrains fine high-frequency texture details under downscaling or aggressive compression.",
        "",
    ])
    return "\n".join(lines)


def run_extended_robustness_evaluation(
    output_dir: Union[str, Path] = DEFAULT_EXTENDED_ROBUSTNESS_DIR,
    variants: Sequence[ModelVariantSpec] = DEFAULT_MODEL_VARIANTS,
    dataset_root: Optional[Union[str, Path]] = None,
    batch_size: int = 64,
    device: Optional[Union[str, torch.device]] = "cpu",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run Task 31 extended realistic and compound corruption benchmark across V1, V2, and V3."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    pre_hashes = {
        v.key: _sha256_file(v.checkpoint_path) if v.checkpoint_path.is_file() else None
        for v in variants
    }
    loaded_models: dict[str, nn.Module] = {}
    ckpt_meta: dict[str, Any] = {}
    resolved_device: Optional[torch.device] = None
    for v in variants:
        model, meta, dev = load_checkpoint_model(
            checkpoint_path=v.checkpoint_path,
            device=device,
            num_classes=NUM_CLASSES,
            dropout_rate=DEFAULT_DROPOUT_RATE,
        )
        loaded_models[v.key] = model
        ckpt_meta[v.key] = meta
        resolved_device = dev
    assert resolved_device is not None

    base_test_raw = get_test_dataset(root=dataset_root, transform=None, download=False)
    validate_dataset(base_test_raw, expected_num_classes=NUM_CLASSES)
    eval_tf = get_eval_transforms()

    summary_rows: list[dict[str, Any]] = []
    condition_rows: list[dict[str, Any]] = []
    clean_metrics_by_model: dict[str, dict[str, Any]] = {}
    raw_results_cache: dict[str, dict[str, dict[str, Any]]] = {}

    for spec in EXTENDED_CORRUPTION_SPECS:
        ds = ExtendedCorruptedDataset(
            base_dataset=base_test_raw,
            spec=spec,
            eval_transform=eval_tf,
            seed=seed,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        cond_res = evaluate_extended_condition_shared(
            models=loaded_models,
            dataloader=loader,
            device=resolved_device,
            num_classes=NUM_CLASSES,
        )
        raw_results_cache[spec.condition_name] = cond_res

        if spec.condition_name == "clean":
            clean_metrics_by_model = cond_res
            clean_cross_check = _cross_check_reference_clean(cond_res, DEFAULT_REPORTS_DIR)

        cond_entry: dict[str, Any] = {
            "condition_name": spec.condition_name,
            "category": spec.category,
            "corruption_type": spec.corruption_type,
            "severity": spec.severity,
            "parameter_label": spec.parameter_label,
            "is_compound": spec.is_compound,
            "component_types": "+".join(spec.component_types),
            "num_samples": cond_res[variants[0].key]["num_samples"],
        }

        for v in variants:
            m = cond_res[v.key]
            c_ref = clean_metrics_by_model[v.key]
            c_acc = float(c_ref["accuracy"])
            c_f1 = float(c_ref["macro_f1"])
            acc_drop_pp = (c_acc - float(m["accuracy"])) * 100.0
            rel_acc_drop = ((c_acc - float(m["accuracy"])) / c_acc * 100.0) if c_acc > 0 else 0.0
            f1_drop_pp = (c_f1 - float(m["macro_f1"])) * 100.0
            rel_f1_drop = ((c_f1 - float(m["macro_f1"])) / c_f1 * 100.0) if c_f1 > 0 else 0.0

            summary_rows.append(
                {
                    "model_key": v.key,
                    "model_label": v.label,
                    "condition_name": spec.condition_name,
                    "category": spec.category,
                    "corruption_type": spec.corruption_type,
                    "severity": spec.severity,
                    "parameter_label": spec.parameter_label,
                    "is_compound": spec.is_compound,
                    "num_samples": m["num_samples"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "weighted_f1": m["weighted_f1"],
                    "test_loss": m["test_loss"],
                    "accuracy_drop_pp": acc_drop_pp,
                    "relative_accuracy_degradation_pct": rel_acc_drop,
                    "macro_f1_drop_pp": f1_drop_pp,
                    "relative_macro_f1_degradation_pct": rel_f1_drop,
                    "mean_confidence": m["mean_confidence"],
                    "std_confidence": m["std_confidence"],
                    "mean_true_class_confidence": m["mean_true_class_confidence"],
                    "mean_correct_confidence": m["mean_correct_confidence"],
                    "mean_incorrect_confidence": m["mean_incorrect_confidence"],
                    "overconfident_error_rate_ge90": m["overconfident_error_rate_ge90"],
                }
            )
            cond_entry[f"{v.key}_accuracy"] = m["accuracy"]
            cond_entry[f"{v.key}_macro_f1"] = m["macro_f1"]
            cond_entry[f"{v.key}_mean_confidence"] = m["mean_confidence"]
            cond_entry[f"{v.key}_overconfident_error_rate_ge90"] = m["overconfident_error_rate_ge90"]

        v1_acc = cond_entry["v1_baseline_accuracy"]
        v2_acc = cond_entry["v2_augmented_accuracy"]
        v3_acc = cond_entry["v3_illumination_accuracy"]
        cond_entry["delta_v2_minus_v1_acc_pp"] = (v2_acc - v1_acc) * 100.0
        cond_entry["delta_v3_minus_v1_acc_pp"] = (v3_acc - v1_acc) * 100.0
        cond_entry["delta_v3_minus_v2_acc_pp"] = (v3_acc - v2_acc) * 100.0
        cond_entry["mean_accuracy"] = float(np.mean([v1_acc, v2_acc, v3_acc]))
        cond_entry["mean_drop_pp"] = float(
            np.mean([(clean_metrics_by_model[v.key]["accuracy"] - cond_entry[f"{v.key}_accuracy"]) * 100.0 for v in variants])
        )
        best_v = max(variants, key=lambda v: cond_entry[f"{v.key}_accuracy"])
        cond_entry["best_accuracy_variant"] = best_v.label
        condition_rows.append(cond_entry)

    # Per-model aggregate summary
    per_model_rows: list[dict[str, Any]] = []
    for v in variants:
        m_rows = [r for r in summary_rows if r["model_key"] == v.key]
        c_row = next(r for r in m_rows if r["condition_name"] == "clean")
        corr_rows = [r for r in m_rows if r["condition_name"] != "clean"]
        w_rows = [r for r in corr_rows if r["category"] == "weather_environment"]
        q_rows = [r for r in corr_rows if r["category"] == "image_quality_camera"]
        cmp_rows = [r for r in corr_rows if r["category"] == "compound"]
        worst_r = min(corr_rows, key=lambda r: r["accuracy"])
        per_model_rows.append(
            {
                "model_key": v.key,
                "model_label": v.label,
                "clean_accuracy": c_row["accuracy"],
                "clean_macro_f1": c_row["macro_f1"],
                "clean_mean_confidence": c_row["mean_confidence"],
                "mean_corrupted_accuracy": float(np.mean([r["accuracy"] for r in corr_rows])),
                "mean_corrupted_macro_f1": float(np.mean([r["macro_f1"] for r in corr_rows])),
                "mean_relative_degradation_pct": float(np.mean([r["relative_accuracy_degradation_pct"] for r in corr_rows])),
                "mean_accuracy_drop_pp": float(np.mean([r["accuracy_drop_pp"] for r in corr_rows])),
                "weather_mean_accuracy": float(np.mean([r["accuracy"] for r in w_rows])),
                "weather_mean_macro_f1": float(np.mean([r["macro_f1"] for r in w_rows])),
                "quality_mean_accuracy": float(np.mean([r["accuracy"] for r in q_rows])),
                "quality_mean_macro_f1": float(np.mean([r["macro_f1"] for r in q_rows])),
                "compound_mean_accuracy": float(np.mean([r["accuracy"] for r in cmp_rows])),
                "compound_mean_macro_f1": float(np.mean([r["macro_f1"] for r in cmp_rows])),
                "mean_corrupted_confidence": float(np.mean([r["mean_confidence"] for r in corr_rows])),
                "mean_overconfident_error_rate_ge90": float(np.mean([r["overconfident_error_rate_ge90"] for r in corr_rows])),
                "worst_condition": worst_r["condition_name"],
                "worst_condition_accuracy": worst_r["accuracy"],
            }
        )

    # Identify top 8 most damaging conditions across the 3 variants
    corrupted_conds = [r for r in condition_rows if r["condition_name"] != "clean"]
    most_damaging = sorted(corrupted_conds, key=lambda r: r["mean_accuracy"])[:8]

    # Per-class CSV for clean + top 6 most damaging conditions across all 3 variants
    focus_conditions = ["clean"] + [r["condition_name"] for r in most_damaging[:6]]
    per_class_rows: list[dict[str, Any]] = []
    for cname in focus_conditions:
        cond_cache = raw_results_cache[cname]
        for v in variants:
            eval_r = cond_cache[v.key]
            clean_r = raw_results_cache["clean"][v.key]
            cm = eval_r["confusion_matrix"]
            for cid in range(NUM_CLASSES):
                support = int(eval_r["per_support"][cid])
                pred_cnt = int(cm[:, cid].sum())
                rec = float(eval_r["per_recall"][cid])
                clean_rec = float(clean_r["per_recall"][cid])
                per_class_rows.append(
                    {
                        "condition_name": cname,
                        "model_key": v.key,
                        "model_label": v.label,
                        "class_id": cid,
                        "class_name": get_class_name(cid),
                        "visual_category": CLASS_TO_CATEGORY.get(cid, "other"),
                        "support": support,
                        "predicted_count": pred_cnt,
                        "zero_predictions": pred_cnt == 0,
                        "recall": rec,
                        "precision": float(eval_r["per_precision"][cid]),
                        "f1_score": float(eval_r["per_f1"][cid]),
                        "clean_recall": clean_rec,
                        "recall_drop_pp": (clean_rec - rec) * 100.0,
                    }
                )

    # Compound vs constituent comparison table
    by_cond_name = {r["condition_name"]: r for r in condition_rows}
    compound_analysis: list[dict[str, Any]] = []
    single_ref_map = {
        "rain_plus_low_light_s1": "rain_streaks_s1",
        "rain_plus_low_light_s2": "rain_streaks_s2",
        "shadow_plus_low_light_s1": "shadow_overlay_s1",
        "shadow_plus_low_light_s2": "shadow_overlay_s2",
        "motion_blur_plus_jpeg_s1": "motion_blur_s1",
        "motion_blur_plus_jpeg_s2": "motion_blur_s2",
        "haze_plus_low_contrast_s1": "haze_fog_s1",
        "haze_plus_low_contrast_s2": "haze_fog_s2",
        "downscale_plus_noise_s1": "pixelation_resample_s2",
        "downscale_plus_noise_s2": "pixelation_resample_s3",
    }
    for r in corrupted_conds:
        if not r["is_compound"]:
            continue
        ref_name = single_ref_map[r["condition_name"]]
        ref_r = by_cond_name[ref_name]
        extra_drop_pp = (ref_r["mean_accuracy"] - r["mean_accuracy"]) * 100.0
        compound_analysis.append(
            {
                "condition_name": r["condition_name"],
                "mean_accuracy": r["mean_accuracy"],
                "v1_accuracy": r["v1_baseline_accuracy"],
                "v2_accuracy": r["v2_augmented_accuracy"],
                "v3_accuracy": r["v3_illumination_accuracy"],
                "reference_single_condition": ref_name,
                "reference_single_mean_accuracy": ref_r["mean_accuracy"],
                "reference_single_note": f"`{ref_name}` ({ref_r['mean_accuracy']*100:.2f}%)",
                "compound_extra_drop_pp": extra_drop_pp,
                "compound_extra_drop_note": f"{extra_drop_pp:+.2f} pp vs `{ref_name}`",
            }
        )

    post_hashes = {
        v.key: _sha256_file(v.checkpoint_path) if v.checkpoint_path.is_file() else None
        for v in variants
    }
    if pre_hashes != post_hashes:
        raise RuntimeError("Checkpoint SHA-256 hash changed during evaluation!")

    plots = {
        "condition_comparison_png": str(
            _plot_condition_comparison(
                condition_rows, EXTENDED_CORRUPTION_SPECS, variants, out_dir / "extended_robustness_condition_comparison.png"
            )
        ),
        "severity_curves_png": str(
            _plot_severity_curves(
                summary_rows, variants, out_dir / "extended_robustness_severity_curves.png"
            )
        ),
        "compound_comparison_png": str(
            _plot_compound_comparison(
                condition_rows, variants, out_dir / "extended_robustness_compound_comparison.png"
            )
        ),
        "category_comparison_png": str(
            _plot_category_comparison(
                per_model_rows, variants, out_dir / "extended_robustness_category_comparison.png"
            )
        ),
        "degradation_heatmap_png": str(
            _plot_degradation_heatmap(
                summary_rows, variants, out_dir / "extended_robustness_degradation_heatmap.png"
            )
        ),
        "model_ranking_confidence_png": str(
            _plot_model_ranking_and_confidence(
                condition_rows, summary_rows, variants, out_dir / "extended_robustness_model_ranking_confidence.png"
            )
        ),
    }

    artifacts = {
        "extended_robustness_summary_csv": _save_csv(out_dir / "extended_robustness_summary.csv", summary_rows),
        "extended_robustness_per_model_csv": _save_csv(out_dir / "extended_robustness_per_model.csv", per_model_rows),
        "extended_robustness_per_condition_csv": _save_csv(out_dir / "extended_robustness_per_condition.csv", condition_rows),
        "extended_robustness_per_class_csv": _save_csv(out_dir / "extended_robustness_per_class.csv", per_class_rows),
        "plots": plots,
    }

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset_split": "GTSRB official test split",
            "num_samples": len(base_test_raw),
            "num_classes": NUM_CLASSES,
            "num_total_conditions": len(EXTENDED_CORRUPTION_SPECS),
            "num_corrupted_conditions": len(corrupted_conds),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "device": str(resolved_device),
            "checkpoint_sha256_pre": pre_hashes,
            "checkpoint_sha256_post": post_hashes,
            "checkpoints": ckpt_meta,
            "clean_reference_cross_check": clean_cross_check,
            "reused_split_disclosure": (
                "Official GTSRB test split (n=12,630) was repeatedly evaluated in prior Tasks 16-30; "
                "results are exploratory and parameters were fixed prior to inference without test-set tuning."
            ),
            "realism_caveat": "Synthetic PIL/OpenCV corruptions approximate visual degradations and are not equivalent to real-world driving conditions.",
        },
        "corruption_specs": [
            {
                **asdict(sp),
                "component_types": list(sp.component_types),
            }
            for sp in EXTENDED_CORRUPTION_SPECS
        ],
        "per_model_summary": per_model_rows,
        "per_condition_comparison": condition_rows,
        "most_damaging_conditions": most_damaging,
        "compound_vs_constituent_analysis": compound_analysis,
        "summary_records": summary_rows,
        "artifacts": artifacts,
    }

    report_md = out_dir / "EXTENDED_ROBUSTNESS_REPORT.md"
    report_md.write_text(_build_markdown_report(payload), encoding="utf-8")
    artifacts["extended_robustness_report_md"] = str(report_md)

    summary_json = out_dir / "extended_robustness_summary.json"
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    artifacts["extended_robustness_summary_json"] = str(summary_json)
    return payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task 31 extended realistic and compound robustness evaluation across V1, V2, and V3."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXTENDED_ROBUSTNESS_DIR)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--v1-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[0].checkpoint_path)
    parser.add_argument("--v2-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[1].checkpoint_path)
    parser.add_argument("--v3-checkpoint", type=Path, default=DEFAULT_MODEL_VARIANTS[2].checkpoint_path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    variants = (
        ModelVariantSpec("v1_baseline", "Baseline (V1)", args.v1_checkpoint, None),
        ModelVariantSpec("v2_augmented", "Standard Aug (V2)", args.v2_checkpoint, None),
        ModelVariantSpec("v3_illumination", "Illum-Aware Aug (V3)", args.v3_checkpoint, None),
    )
    try:
        payload = run_extended_robustness_evaluation(
            output_dir=args.output_dir,
            variants=variants,
            dataset_root=args.dataset_root,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Extended robustness evaluation failed: {exc}", file=sys.stderr)
        return 1

    print("Completed Task 31 Extended Robustness Benchmark (GTSRB Test n=12,630):")
    for row in payload["per_model_summary"]:
        print(
            f"  {row['model_label']:<22} Clean={row['clean_accuracy']*100:.2f}% "
            f"ExtMean={row['mean_corrupted_accuracy']*100:.2f}% "
            f"ExtF1={row['mean_corrupted_macro_f1']*100:.2f}% "
            f"Worst={row['worst_condition']} ({row['worst_condition_accuracy']*100:.2f}%)"
        )
    print(f"Saved summary JSON: {payload['artifacts']['extended_robustness_summary_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
