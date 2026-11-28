"""Reproducible stratified train/validation splitting utilities."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Tuple

from sklearn.model_selection import train_test_split

from ml.data.analysis import extract_targets


def _validate_validation_size(validation_size: float) -> float:
    """Validate that ``validation_size`` is a finite float strictly in (0, 1)."""
    if (
        isinstance(validation_size, bool)
        or not isinstance(validation_size, (int, float))
        or not math.isfinite(validation_size)
    ):
        raise ValueError(
            f"validation_size must be a finite number in (0, 1), got {validation_size!r}."
        )
    value = float(validation_size)
    if not (0.0 < value < 1.0):
        raise ValueError(
            f"validation_size must be strictly between 0 and 1, got {validation_size!r}."
        )
    return value


def _validate_random_state(random_state: int) -> int:
    """Validate that ``random_state`` is an integer seed."""
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(
            f"random_state must be an integer, got {random_state!r} "
            f"({type(random_state).__name__})."
        )
    return random_state


def stratified_train_val_split(
    dataset: Any,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[list[int], list[int]]:
    """Split dataset sample indices into reproducible stratified train and validation sets.

    Args:
        dataset: PyTorch-compatible or mock dataset whose labels can be extracted
            via :func:`ml.data.analysis.extract_targets`.
        validation_size: Fraction of samples allocated to the validation split.
            Must be strictly between ``0`` and ``1`` (defaults to ``0.2``).
        random_state: Integer seed controlling split reproducibility
            (defaults to ``42``).

    Returns:
        A tuple ``(train_indices, val_indices)`` containing disjoint integer
        sample indices covering the entire dataset.

    Raises:
        ValueError: If ``dataset`` is empty, ``validation_size`` is out of
            ``(0, 1)``, ``random_state`` is invalid, or class counts do not
            permit a stratified split.
    """
    validated_val_size = _validate_validation_size(validation_size)
    validated_seed = _validate_random_state(random_state)

    targets = extract_targets(dataset)
    total_samples = len(targets)
    if total_samples == 0:
        raise ValueError("Cannot perform stratified split on an empty dataset (0 samples).")

    class_counts = Counter(targets)
    undersized_classes = sorted(
        class_id for class_id, count in class_counts.items() if count < 2
    )
    if undersized_classes:
        raise ValueError(
            "Stratified split requires at least 2 samples per class; "
            f"classes with < 2 samples: {undersized_classes}."
        )

    indices = list(range(total_samples))
    try:
        train_indices, val_indices = train_test_split(
            indices,
            test_size=validated_val_size,
            random_state=validated_seed,
            stratify=targets,
        )
    except ValueError as exc:
        raise ValueError(
            f"Unable to perform stratified split with validation_size={validated_val_size} "
            f"on {total_samples} samples across {len(class_counts)} classes: {exc}"
        ) from exc

    return [int(idx) for idx in train_indices], [int(idx) for idx in val_indices]


__all__ = ["stratified_train_val_split"]
