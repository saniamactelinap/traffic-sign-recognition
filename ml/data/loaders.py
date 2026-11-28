"""PyTorch DataLoader pipeline for stratified GTSRB training and validation splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

from ml.data.dataset import get_train_dataset
from ml.data.splits import stratified_train_val_split
from ml.preprocessing.transforms import get_eval_transforms, get_train_transforms

TransformFn = Callable[[Any], Any]


class TransformedSubset(Dataset):
    """Dataset subset wrapper applying independent transforms without mutating the base dataset."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        transform: Optional[TransformFn] = None,
        target_transform: Optional[TransformFn] = None,
    ) -> None:
        """Initialize a subset view with optional per-subset transforms.

        Args:
            dataset: Underlying base PyTorch dataset returning ``(image, label)``.
            indices: Sample indices selected for this subset.
            transform: Optional transform applied to each fetched image.
            target_transform: Optional transform applied to each fetched target.
        """
        self.dataset = dataset
        self.indices = [int(idx) for idx in indices]
        self.transform = transform
        self.target_transform = target_transform

        for attr in ("classes", "class_to_idx", "num_classes"):
            if hasattr(dataset, attr):
                setattr(self, attr, getattr(dataset, attr))

    def __len__(self) -> int:
        """Return the number of samples in this subset."""
        return len(self.indices)

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """Fetch an item by subset index and apply subset-specific transforms."""
        sample, target = self.dataset[self.indices[index]]
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_non_negative_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-negative integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _resolve_pin_memory(pin_memory: Optional[bool]) -> bool:
    """Resolve ``pin_memory`` setting, defaulting to CUDA availability."""
    if pin_memory is None:
        return torch.cuda.is_available()
    if not isinstance(pin_memory, bool):
        raise ValueError(
            f"pin_memory must be a bool or None, got {pin_memory!r} "
            f"({type(pin_memory).__name__})."
        )
    return pin_memory


def build_train_val_loaders(
    dataset: Dataset,
    validation_size: float = 0.2,
    random_state: int = 42,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    train_transform: Optional[TransformFn] = None,
    eval_transform: Optional[TransformFn] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Build stratified training and validation DataLoaders from an existing dataset.

    Args:
        dataset: Base dataset returning raw ``(image, label)`` pairs.
        validation_size: Fraction of samples allocated to the validation split.
        random_state: Seed for the stratified split.
        batch_size: Mini-batch size for both DataLoaders (must be ``>= 1``).
        num_workers: Number of DataLoader worker processes (must be ``>= 0``).
        pin_memory: Whether to pin host memory for faster GPU transfer.
            Defaults to ``torch.cuda.is_available()`` when ``None``.
        train_transform: Optional training transform override. Defaults to
            :func:`ml.preprocessing.transforms.get_train_transforms`.
        eval_transform: Optional validation transform override. Defaults to
            :func:`ml.preprocessing.transforms.get_eval_transforms`.

    Returns:
        Tuple ``(train_loader, val_loader)`` with independent subset transforms,
        ``shuffle=True`` on ``train_loader``, and ``shuffle=False`` on ``val_loader``.
    """
    validated_batch_size = _validate_positive_int(batch_size, "batch_size")
    validated_num_workers = _validate_non_negative_int(num_workers, "num_workers")
    resolved_pin_memory = _resolve_pin_memory(pin_memory)

    resolved_train_tf = (
        get_train_transforms() if train_transform is None else train_transform
    )
    resolved_eval_tf = (
        get_eval_transforms() if eval_transform is None else eval_transform
    )

    train_indices, val_indices = stratified_train_val_split(
        dataset,
        validation_size=validation_size,
        random_state=random_state,
    )

    train_subset = TransformedSubset(
        dataset=dataset,
        indices=train_indices,
        transform=resolved_train_tf,
    )
    val_subset = TransformedSubset(
        dataset=dataset,
        indices=val_indices,
        transform=resolved_eval_tf,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=validated_batch_size,
        shuffle=True,
        num_workers=validated_num_workers,
        pin_memory=resolved_pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=validated_batch_size,
        shuffle=False,
        num_workers=validated_num_workers,
        pin_memory=resolved_pin_memory,
    )
    return train_loader, val_loader


def create_train_val_loaders(
    root: Optional[Union[str, Path]] = None,
    validation_size: float = 0.2,
    random_state: int = 42,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    train_transform: Optional[TransformFn] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Load the local GTSRB training split and return stratified train/val DataLoaders.

    Does not download the dataset; requires local files under ``data/raw`` (or
    ``root``).

    Args:
        root: Optional dataset root directory (defaults to ``data/raw``).
        validation_size: Fraction of training samples reserved for validation
            in ``(0, 1)`` (defaults to ``0.2``).
        random_state: Integer seed for reproducible stratified splitting
            (defaults to ``42``).
        batch_size: Batch size for both loaders (defaults to ``64``).
        num_workers: Worker process count for both loaders (defaults to ``0``).
        pin_memory: Whether to enable pinned memory. When ``None``, defaults to
            ``torch.cuda.is_available()``.

    Returns:
        Tuple ``(train_loader, val_loader)``.
    """
    base_dataset = get_train_dataset(root=root, transform=None, download=False)
    return build_train_val_loaders(
        dataset=base_dataset,
        validation_size=validation_size,
        random_state=random_state,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        train_transform=train_transform,
    )


__all__ = [
    "TransformedSubset",
    "build_train_val_loaders",
    "create_train_val_loaders",
]
