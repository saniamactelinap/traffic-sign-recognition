"""Reusable image preprocessing and training augmentation transforms for traffic signs."""

from __future__ import annotations

import random
from typing import Sequence, Tuple

from torchvision import transforms as T
from torchvision.transforms import functional as F

IMAGE_SIZE: Tuple[int, int] = (32, 32)
NORMALIZE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
NORMALIZE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)

# Conservative training-only augmentation parameters tuned for 32x32 traffic signs.
AUGMENT_ROTATION_DEGREES: float = 10.0
AUGMENT_TRANSLATE: Tuple[float, float] = (0.08, 0.08)
AUGMENT_BRIGHTNESS: float = 0.25
AUGMENT_CONTRAST: float = 0.25
AUGMENT_BLUR_PROB: float = 0.2
AUGMENT_BLUR_KERNEL_SIZE: int = 3
AUGMENT_BLUR_SIGMA: Tuple[float, float] = (0.3, 1.0)
AUGMENT_ERASE_PROB: float = 0.2
AUGMENT_ERASE_SCALE: Tuple[float, float] = (0.03, 0.12)
AUGMENT_ERASE_RATIO: Tuple[float, float] = (0.5, 2.0)

# Illumination-aware augmentation parameters (Variant 3): broader darker range + mild gamma.
ILLUM_BRIGHTNESS: Tuple[float, float] = (0.40, 1.20)
ILLUM_CONTRAST: Tuple[float, float] = (0.70, 1.30)
ILLUM_GAMMA_RANGE: Tuple[float, float] = (0.80, 1.35)
ILLUM_GAMMA_PROB: float = 0.30


class RandomGamma:
    """Stochastically apply mild gamma correction to a PIL image without clipping extremes."""

    def __init__(self, gamma_range: Tuple[float, float] = ILLUM_GAMMA_RANGE) -> None:
        if (
            not isinstance(gamma_range, tuple)
            or len(gamma_range) != 2
            or gamma_range[0] <= 0.0
            or gamma_range[0] > gamma_range[1]
        ):
            raise ValueError(
                f"gamma_range must be a valid positive (min, max) tuple, got {gamma_range!r}."
            )
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))

    def __call__(self, image: object) -> object:
        gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
        return F.adjust_gamma(image, gamma=gamma, gain=1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(gamma_range={self.gamma_range})"


def _validate_image_size(image_size: Tuple[int, int]) -> Tuple[int, int]:
    """Validate that ``image_size`` is a 2-tuple of positive integers."""
    if (
        not isinstance(image_size, tuple)
        or len(image_size) != 2
        or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in image_size)
    ):
        raise ValueError(
            f"image_size must be a 2-tuple of positive integers, got {image_size!r}."
        )
    return image_size


def _build_eval_transforms(
    image_size: Tuple[int, int] = IMAGE_SIZE,
    mean: Tuple[float, float, float] = NORMALIZE_MEAN,
    std: Tuple[float, float, float] = NORMALIZE_STD,
) -> T.Compose:
    """Build deterministic resize, tensor conversion, and RGB normalization pipeline.

    Maps RGB pixel values from ``[0, 1]`` approximately to ``[-1, 1]`` using
    ``(pixel - mean) / std`` with ``mean=(0.5, 0.5, 0.5)`` and
    ``std=(0.5, 0.5, 0.5)``.
    """
    validated_size = _validate_image_size(image_size)
    return T.Compose(
        [
            T.Resize(validated_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def _build_augmented_transforms(
    image_size: Tuple[int, int],
    illumination_transforms: Sequence[object],
) -> T.Compose:
    """Build shared spatial, illumination, blur, normalization, and erasing pipeline."""
    validated_size = _validate_image_size(image_size)
    return T.Compose(
        [
            T.Resize(validated_size),
            T.RandomAffine(
                degrees=AUGMENT_ROTATION_DEGREES,
                translate=AUGMENT_TRANSLATE,
                interpolation=T.InterpolationMode.BILINEAR,
                fill=0,
            ),
            *illumination_transforms,
            T.RandomApply(
                [
                    T.GaussianBlur(
                        kernel_size=AUGMENT_BLUR_KERNEL_SIZE,
                        sigma=AUGMENT_BLUR_SIGMA,
                    )
                ],
                p=AUGMENT_BLUR_PROB,
            ),
            T.ToTensor(),
            T.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
            T.RandomErasing(
                p=AUGMENT_ERASE_PROB,
                scale=AUGMENT_ERASE_SCALE,
                ratio=AUGMENT_ERASE_RATIO,
                value=0.0,
            ),
        ]
    )


def get_train_transforms(image_size: Tuple[int, int] = IMAGE_SIZE) -> T.Compose:
    """Return the stochastic preprocessing and augmentation pipeline for training images.

    Applies deterministic resizing to ``image_size`` followed by conservative,
    semantics-preserving augmentations (no horizontal/vertical flips or perspective
    warps): small random rotation/translation, moderate brightness/contrast jitter,
    occasional mild Gaussian blur, tensor conversion, RGB normalization to ``[-1, 1]``,
    and occasional small random tensor erasing.

    Args:
        image_size: Target ``(height, width)`` spatial dimensions.
            Defaults to ``(32, 32)``.

    Returns:
        Composed ``torchvision.transforms.Compose`` pipeline for training.
    """
    return _build_augmented_transforms(
        image_size=image_size,
        illumination_transforms=[
            T.ColorJitter(
                brightness=AUGMENT_BRIGHTNESS,
                contrast=AUGMENT_CONTRAST,
            ),
        ],
    )


def get_train_transforms_illumination(
    image_size: Tuple[int, int] = IMAGE_SIZE,
) -> T.Compose:
    """Return the illumination-aware stochastic augmentation pipeline (Variant 3).

    Retains the spatial, blur, normalization, and random-erasing behaviour of
    :func:`get_train_transforms` while expanding brightness jitter into darker
    conditions ``(0.40, 1.20)``, moderate contrast ``(0.70, 1.30)``, and
    occasional mild gamma adjustment ``(0.80, 1.35)`` without altering hue or
    saturation.

    Args:
        image_size: Target ``(height, width)`` spatial dimensions.
            Defaults to ``(32, 32)``.

    Returns:
        Composed ``torchvision.transforms.Compose`` pipeline for training.
    """
    return _build_augmented_transforms(
        image_size=image_size,
        illumination_transforms=[
            T.ColorJitter(
                brightness=ILLUM_BRIGHTNESS,
                contrast=ILLUM_CONTRAST,
            ),
            T.RandomApply(
                [RandomGamma(gamma_range=ILLUM_GAMMA_RANGE)],
                p=ILLUM_GAMMA_PROB,
            ),
        ],
    )


def get_eval_transforms(image_size: Tuple[int, int] = IMAGE_SIZE) -> T.Compose:
    """Return the deterministic preprocessing transform pipeline for evaluation/inference.

    Args:
        image_size: Target ``(height, width)`` spatial dimensions.
            Defaults to ``(32, 32)``.

    Returns:
        Composed ``torchvision.transforms.Compose`` pipeline.
    """
    return _build_eval_transforms(image_size=image_size)


__all__ = [
    "AUGMENT_BLUR_KERNEL_SIZE",
    "AUGMENT_BLUR_PROB",
    "AUGMENT_BLUR_SIGMA",
    "AUGMENT_BRIGHTNESS",
    "AUGMENT_CONTRAST",
    "AUGMENT_ERASE_PROB",
    "AUGMENT_ERASE_RATIO",
    "AUGMENT_ERASE_SCALE",
    "AUGMENT_ROTATION_DEGREES",
    "AUGMENT_TRANSLATE",
    "ILLUM_BRIGHTNESS",
    "ILLUM_CONTRAST",
    "ILLUM_GAMMA_PROB",
    "ILLUM_GAMMA_RANGE",
    "IMAGE_SIZE",
    "NORMALIZE_MEAN",
    "NORMALIZE_STD",
    "RandomGamma",
    "get_eval_transforms",
    "get_train_transforms",
    "get_train_transforms_illumination",
]
