"""Dataset integrity validation and summary utilities for GTSRB."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ml.data.class_mapping import NUM_CLASSES


def _validate_expected_num_classes(expected_num_classes: int) -> int:
    """Validate that ``expected_num_classes`` is a positive integer."""
    if (
        isinstance(expected_num_classes, bool)
        or not isinstance(expected_num_classes, int)
        or expected_num_classes <= 0
    ):
        raise ValueError(
            f"expected_num_classes must be a positive integer, got {expected_num_classes!r}."
        )
    return expected_num_classes


def _get_dataset_length(dataset: Any) -> int:
    """Return the sample count of a dataset, raising a clear error if unsupported."""
    if dataset is None:
        raise ValueError("Dataset cannot be None.")
    try:
        length = len(dataset)
    except TypeError as exc:
        raise ValueError(
            f"Dataset of type '{type(dataset).__name__}' does not support len()."
        ) from exc
    if length < 0:
        raise ValueError(f"Dataset returned negative length: {length}.")
    return length


def _validate_class_count_config(dataset: Any, expected_num_classes: int) -> None:
    """Validate optional class-count metadata attributes when present on a dataset."""
    num_classes_attr = getattr(dataset, "num_classes", None)
    if num_classes_attr is not None:
        if (
            isinstance(num_classes_attr, bool)
            or not isinstance(num_classes_attr, int)
            or num_classes_attr != expected_num_classes
        ):
            raise ValueError(
                f"Dataset num_classes configuration mismatch: expected {expected_num_classes}, "
                f"got {num_classes_attr!r}."
            )

    classes_attr = getattr(dataset, "classes", None)
    if classes_attr is not None:
        try:
            classes_count = len(classes_attr)
        except TypeError as exc:
            raise ValueError(
                f"Dataset 'classes' attribute must be sized, got {type(classes_attr).__name__}."
            ) from exc
        if classes_count != expected_num_classes:
            raise ValueError(
                f"Dataset classes count mismatch: expected {expected_num_classes}, "
                f"got {classes_count}."
            )

    class_to_idx_attr = getattr(dataset, "class_to_idx", None)
    if class_to_idx_attr is not None:
        try:
            mapping_count = len(class_to_idx_attr)
        except TypeError as exc:
            raise ValueError(
                "Dataset 'class_to_idx' attribute must be sized, "
                f"got {type(class_to_idx_attr).__name__}."
            ) from exc
        if mapping_count != expected_num_classes:
            raise ValueError(
                f"Dataset class_to_idx count mismatch: expected {expected_num_classes}, "
                f"got {mapping_count}."
            )


def _extract_targets(dataset: Any, total_samples: int) -> list[Any]:
    """Extract target labels from a PyTorch or mock dataset without modifying it."""
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        parent_samples = _get_dataset_length(dataset.dataset)
        parent_targets = _extract_targets(dataset.dataset, parent_samples)
        targets = [parent_targets[idx] for idx in dataset.indices]
    elif hasattr(dataset, "targets"):
        raw_targets = dataset.targets
        if raw_targets is None:
            raise ValueError("Dataset targets are missing (dataset.targets is None).")
        targets = list(raw_targets)
    elif hasattr(dataset, "labels"):
        raw_labels = dataset.labels
        if raw_labels is None:
            raise ValueError("Dataset targets are missing (dataset.labels is None).")
        targets = list(raw_labels)
    elif hasattr(dataset, "_samples"):
        raw_samples = dataset._samples
        if raw_samples is None:
            raise ValueError("Dataset targets are missing (dataset._samples is None).")
        targets = []
        for idx, entry in enumerate(raw_samples):
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                raise ValueError(
                    f"Malformed entry in dataset._samples at index {idx}: {entry!r}."
                )
            targets.append(entry[1])
    elif total_samples == 0:
        return []
    elif callable(getattr(dataset, "__getitem__", None)):
        targets = []
        for idx in range(total_samples):
            item = dataset[idx]
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                raise ValueError(
                    "Dataset targets are unavailable: no 'targets', 'labels', "
                    "'_samples', or (sample, target) items found."
                )
            targets.append(item[1])
    else:
        raise ValueError(
            "Dataset targets are unavailable: dataset has no 'targets', "
            "'labels', or '_samples' attribute."
        )

    if total_samples > 0 and len(targets) == 0:
        raise ValueError(
            f"Dataset targets are empty while dataset reports {total_samples} samples."
        )

    if len(targets) != total_samples:
        raise ValueError(
            f"Dataset length ({total_samples}) does not match number of targets "
            f"({len(targets)})."
        )

    return targets


def _validate_labels(targets: list[Any], expected_num_classes: int) -> list[int]:
    """Validate that every label is a standard int within [0, expected_num_classes)."""
    invalid_type_examples: list[str] = []
    out_of_range_examples: list[str] = []
    validated: list[int] = []

    for idx, label in enumerate(targets):
        if isinstance(label, bool) or not isinstance(label, int):
            if len(invalid_type_examples) < 5:
                invalid_type_examples.append(
                    f"index {idx}: {label!r} ({type(label).__name__})"
                )
            continue

        if label < 0 or label >= expected_num_classes:
            if len(out_of_range_examples) < 5:
                out_of_range_examples.append(f"index {idx}: {label}")
            continue

        validated.append(label)

    if invalid_type_examples:
        details = "; ".join(invalid_type_examples)
        raise ValueError(
            "Dataset contains invalid non-integer label(s): "
            f"{details}."
        )

    if out_of_range_examples:
        details = "; ".join(out_of_range_examples)
        raise ValueError(
            f"Dataset contains class ID(s) outside valid range "
            f"[0, {expected_num_classes - 1}]: {details}."
        )

    return validated


def get_dataset_summary(
    dataset: Any,
    expected_num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Summarize sample counts, class distribution, and missing classes for a dataset.

    Args:
        dataset: PyTorch-compatible or mock dataset containing traffic sign labels.
        expected_num_classes: Total expected number of classes (defaults to ``43``).

    Returns:
        Dictionary containing ``total_samples``, ``num_unique_classes``,
        ``class_distribution``, ``missing_classes``, ``min_label``, and
        ``max_label``.

    Raises:
        ValueError: If ``expected_num_classes`` is invalid, targets are missing
            for a non-empty dataset, or labels contain invalid types/values.
    """
    num_classes = _validate_expected_num_classes(expected_num_classes)
    total_samples = _get_dataset_length(dataset)

    if total_samples == 0:
        return {
            "total_samples": 0,
            "num_unique_classes": 0,
            "class_distribution": {},
            "missing_classes": list(range(num_classes)),
            "min_label": None,
            "max_label": None,
        }

    targets = _extract_targets(dataset, total_samples)
    validated_labels = _validate_labels(targets, num_classes)

    counts = Counter(validated_labels)
    distribution = {class_id: counts[class_id] for class_id in sorted(counts)}
    missing_classes = [
        class_id for class_id in range(num_classes) if class_id not in counts
    ]

    return {
        "total_samples": total_samples,
        "num_unique_classes": len(distribution),
        "class_distribution": distribution,
        "missing_classes": missing_classes,
        "min_label": min(validated_labels),
        "max_label": max(validated_labels),
    }


def validate_dataset(
    dataset: Any,
    expected_num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Validate dataset integrity, target availability, and GTSRB label ranges.

    Args:
        dataset: PyTorch-compatible or mock dataset to validate.
        expected_num_classes: Expected number of traffic sign classes
            (defaults to ``43``).

    Returns:
        Structured validation result dictionary containing ``is_valid``,
        ``expected_num_classes``, and summary statistics from
        :func:`get_dataset_summary`.

    Raises:
        ValueError: If the dataset is empty, class configuration does not match
            ``expected_num_classes``, targets are missing, or any label is invalid.
    """
    num_classes = _validate_expected_num_classes(expected_num_classes)
    total_samples = _get_dataset_length(dataset)
    if total_samples == 0:
        raise ValueError("Dataset is empty (0 samples).")

    _validate_class_count_config(dataset, num_classes)
    summary = get_dataset_summary(dataset, expected_num_classes=num_classes)

    return {
        "is_valid": True,
        "expected_num_classes": num_classes,
        **summary,
    }


__all__ = [
    "get_dataset_summary",
    "validate_dataset",
]
