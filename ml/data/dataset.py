"""Reusable PyTorch dataset creation utilities for the GTSRB dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Union

from torchvision.datasets import GTSRB

from ml.data.class_mapping import NUM_CLASSES, get_all_class_names, get_class_name
from ml.data.download import VALID_SPLITS, download_gtsrb, get_raw_data_dir

TransformFn = Callable[[Any], Any]


def _validate_split(split: str) -> str:
    """Validate and normalize a GTSRB dataset split name."""
    normalized = split.strip().lower() if isinstance(split, str) else ""
    if normalized not in VALID_SPLITS:
        valid = ", ".join(repr(item) for item in VALID_SPLITS)
        raise ValueError(
            f"Invalid GTSRB split {split!r}. Expected one of: {valid}."
        )
    return normalized


def _attach_class_metadata(dataset: GTSRB) -> GTSRB:
    """Attach canonical GTSRB class-name metadata to a torchvision GTSRB dataset."""
    class_names = get_all_class_names()
    dataset.classes = class_names
    dataset.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    dataset.num_classes = NUM_CLASSES
    return dataset


def get_gtsrb_dataset(
    split: str = "train",
    root: Optional[Union[str, Path]] = None,
    transform: Optional[TransformFn] = None,
    target_transform: Optional[TransformFn] = None,
    download: bool = False,
) -> GTSRB:
    """Create a PyTorch-compatible GTSRB dataset for the requested split.

    Args:
        split: Dataset split to load. Must be ``"train"`` or ``"test"``.
        root: Optional dataset root directory. Defaults to the project's
            ``data/raw`` directory via :func:`ml.data.download.get_raw_data_dir`.
        transform: Optional callable applied to each input PIL image.
        target_transform: Optional callable applied to each integer label.
        download: Whether to download the dataset split if it is not present.
            Defaults to ``False``.

    Returns:
        Configured ``torchvision.datasets.GTSRB`` instance with ``classes``,
        ``class_to_idx``, and ``num_classes`` metadata attached.

    Raises:
        ValueError: If ``split`` is not ``"train"`` or ``"test"``.
        FileNotFoundError: If ``download`` is ``False`` and the dataset files
            are not found under ``root``.
        RuntimeError: If downloading or initializing the dataset fails.
    """
    normalized_split = _validate_split(split)
    target_dir = get_raw_data_dir(root)

    if download:
        download_gtsrb(split=normalized_split, root=target_dir)

    try:
        dataset = GTSRB(
            root=str(target_dir),
            split=normalized_split,
            transform=transform,
            target_transform=target_transform,
            download=False,
        )
    except RuntimeError as exc:
        if "Dataset not found" in str(exc):
            raise FileNotFoundError(
                f"GTSRB '{normalized_split}' split not found in '{target_dir}'. "
                f"Run 'python -m ml.data.download --split {normalized_split}' "
                "or pass download=True."
            ) from exc
        raise

    return _attach_class_metadata(dataset)


def get_train_dataset(
    root: Optional[Union[str, Path]] = None,
    transform: Optional[TransformFn] = None,
    target_transform: Optional[TransformFn] = None,
    download: bool = False,
) -> GTSRB:
    """Create the GTSRB training dataset.

    Args:
        root: Optional dataset root directory (defaults to ``data/raw``).
        transform: Optional callable applied to each training image.
        target_transform: Optional callable applied to each training label.
        download: Whether to download the training split if missing
            (defaults to ``False``).

    Returns:
        Configured ``torchvision.datasets.GTSRB`` training dataset.
    """
    return get_gtsrb_dataset(
        split="train",
        root=root,
        transform=transform,
        target_transform=target_transform,
        download=download,
    )


def get_test_dataset(
    root: Optional[Union[str, Path]] = None,
    transform: Optional[TransformFn] = None,
    target_transform: Optional[TransformFn] = None,
    download: bool = False,
) -> GTSRB:
    """Create the GTSRB testing dataset.

    Args:
        root: Optional dataset root directory (defaults to ``data/raw``).
        transform: Optional callable applied to each test image.
        target_transform: Optional callable applied to each test label.
        download: Whether to download the testing split if missing
            (defaults to ``False``).

    Returns:
        Configured ``torchvision.datasets.GTSRB`` testing dataset.
    """
    return get_gtsrb_dataset(
        split="test",
        root=root,
        transform=transform,
        target_transform=target_transform,
        download=download,
    )


__all__ = [
    "NUM_CLASSES",
    "get_class_name",
    "get_gtsrb_dataset",
    "get_test_dataset",
    "get_train_dataset",
]
