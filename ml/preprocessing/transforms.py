"""Reusable image preprocessing transforms for traffic sign recognition."""

from __future__ import annotations

from typing import Tuple

from torchvision import transforms as T

IMAGE_SIZE: Tuple[int, int] = (32, 32)
NORMALIZE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
NORMALIZE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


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


def _build_base_transforms(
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


def get_train_transforms(image_size: Tuple[int, int] = IMAGE_SIZE) -> T.Compose:
    """Return the preprocessing transform pipeline for training images.

    Currently matches :func:`get_eval_transforms` (deterministic resize to
    ``(32, 32)``, tensor conversion, and ``[-1, 1]`` normalization) with no
    random augmentation.

    Args:
        image_size: Target ``(height, width)`` spatial dimensions.
            Defaults to ``(32, 32)``.

    Returns:
        Composed ``torchvision.transforms.Compose`` pipeline.
    """
    return _build_base_transforms(image_size=image_size)


def get_eval_transforms(image_size: Tuple[int, int] = IMAGE_SIZE) -> T.Compose:
    """Return the deterministic preprocessing transform pipeline for evaluation/inference.

    Args:
        image_size: Target ``(height, width)`` spatial dimensions.
            Defaults to ``(32, 32)``.

    Returns:
        Composed ``torchvision.transforms.Compose`` pipeline.
    """
    return _build_base_transforms(image_size=image_size)


__all__ = [
    "IMAGE_SIZE",
    "NORMALIZE_MEAN",
    "NORMALIZE_STD",
    "get_eval_transforms",
    "get_train_transforms",
]
