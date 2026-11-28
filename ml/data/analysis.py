"""Reusable exploratory data analysis utilities for traffic sign datasets."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from ml.data.class_mapping import NUM_CLASSES, get_class_name, validate_class_id
from ml.data.dataset import get_train_dataset


def _is_valid_int(value: Any) -> bool:
    """Return True if ``value`` is a standard int (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _get_dataset_length(dataset: Any) -> int:
    """Return sample count for a dataset after validating it supports len()."""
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


def extract_targets(dataset: Any) -> list[int]:
    """Extract integer class targets from a dataset without unnecessary image decoding.

    Inspects ``Subset`` wrappers, ``targets``, ``labels``, and ``_samples``
    attributes before falling back to safe item indexing.

    Args:
        dataset: PyTorch-compatible or mock dataset.

    Returns:
        List of integer class labels, one per sample.

    Raises:
        ValueError: If the dataset is invalid, targets are missing/mismatched,
            or any target label is not an integer.
    """
    total_samples = _get_dataset_length(dataset)
    if total_samples == 0:
        return []

    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        parent_targets = extract_targets(dataset.dataset)
        raw_targets: list[Any] = [parent_targets[idx] for idx in dataset.indices]
    elif hasattr(dataset, "targets"):
        if dataset.targets is None:
            raise ValueError("Dataset targets are missing (dataset.targets is None).")
        raw_targets = list(dataset.targets)
    elif hasattr(dataset, "labels"):
        if dataset.labels is None:
            raise ValueError("Dataset targets are missing (dataset.labels is None).")
        raw_targets = list(dataset.labels)
    elif hasattr(dataset, "_samples"):
        if dataset._samples is None:
            raise ValueError("Dataset targets are missing (dataset._samples is None).")
        raw_targets = []
        for idx, entry in enumerate(dataset._samples):
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                raise ValueError(
                    f"Malformed entry in dataset._samples at index {idx}: {entry!r}."
                )
            raw_targets.append(entry[1])
    elif callable(getattr(dataset, "__getitem__", None)):
        raw_targets = []
        for idx in range(total_samples):
            item = dataset[idx]
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                raise ValueError(
                    "Dataset targets are unavailable: expected (sample, target) "
                    f"pairs when indexing, got {type(item).__name__} at index {idx}."
                )
            raw_targets.append(item[1])
    else:
        raise ValueError(
            "Dataset targets are unavailable: no 'targets', 'labels', "
            "'_samples', or indexable (sample, target) pairs found."
        )

    if len(raw_targets) != total_samples:
        raise ValueError(
            f"Dataset length ({total_samples}) does not match number of targets "
            f"({len(raw_targets)})."
        )

    validated: list[int] = []
    for idx, label in enumerate(raw_targets):
        if not _is_valid_int(label):
            raise ValueError(
                f"Invalid label at index {idx}: {label!r} ({type(label).__name__}). "
                "Expected an integer class ID."
            )
        if label < 0:
            raise ValueError(
                f"Invalid negative class ID at index {idx}: {label}."
            )
        validated.append(label)

    return validated


def _resolve_expected_num_classes(
    dataset: Any,
    expected_num_classes: Optional[int],
    class_names: Optional[Union[Mapping[int, str], Sequence[str]]] = None,
) -> Optional[int]:
    """Determine the expected number of classes from arguments or dataset metadata."""
    if expected_num_classes is not None:
        if not _is_valid_int(expected_num_classes) or expected_num_classes <= 0:
            raise ValueError(
                "expected_num_classes must be a positive integer, "
                f"got {expected_num_classes!r}."
            )
        return expected_num_classes

    num_classes_attr = getattr(dataset, "num_classes", None)
    if _is_valid_int(num_classes_attr) and num_classes_attr > 0:
        return int(num_classes_attr)

    classes_attr = getattr(dataset, "classes", None)
    if classes_attr is not None:
        try:
            count = len(classes_attr)
        except TypeError:
            count = 0
        if count > 0:
            return count

    if class_names is not None:
        return len(class_names)

    return None


def _resolve_class_name(
    class_id: int,
    dataset: Any,
    resolved_num_classes: Optional[int],
    class_names: Optional[Union[Mapping[int, str], Sequence[str]]] = None,
) -> Optional[str]:
    """Resolve a human-readable class name when mapping metadata is available."""
    if class_names is not None:
        if isinstance(class_names, Mapping):
            return class_names.get(class_id)
        if 0 <= class_id < len(class_names):
            return str(class_names[class_id])
        return None

    classes_attr = getattr(dataset, "classes", None)
    if isinstance(classes_attr, Sequence) and 0 <= class_id < len(classes_attr):
        return str(classes_attr[class_id])

    if (
        resolved_num_classes in (None, NUM_CLASSES)
        and validate_class_id(class_id)
    ):
        return get_class_name(class_id)

    return None


def get_class_distribution(
    dataset: Any,
    num_classes: Optional[int] = None,
    include_missing: bool = False,
) -> dict[int, int]:
    """Compute sample counts keyed by integer class ID.

    Args:
        dataset: PyTorch-compatible or mock dataset.
        num_classes: Optional expected class count. When ``include_missing`` is
            ``True``, keys ``0`` through ``num_classes - 1`` are populated with
            ``0`` for any absent class.
        include_missing: Whether to include zero-count entries for missing
            classes when ``num_classes`` is known or inferable.

    Returns:
        Dictionary mapping sorted integer class IDs to sample counts.
    """
    resolved_num_classes = _resolve_expected_num_classes(dataset, num_classes)
    targets = extract_targets(dataset)
    counts = Counter(targets)

    if include_missing and resolved_num_classes is not None:
        all_ids = sorted(set(range(resolved_num_classes)) | set(counts.keys()))
        return {class_id: counts.get(class_id, 0) for class_id in all_ids}

    return {class_id: counts[class_id] for class_id in sorted(counts)}


def get_dataset_statistics(
    dataset: Any,
    expected_num_classes: Optional[int] = None,
    class_names: Optional[Union[Mapping[int, str], Sequence[str]]] = None,
) -> dict[str, Any]:
    """Compute class distribution and imbalance statistics for a dataset.

    Args:
        dataset: PyTorch-compatible or mock dataset.
        expected_num_classes: Optional expected number of classes. When ``None``,
            inferred from ``dataset.num_classes``, ``dataset.classes``,
            ``class_names``, or the observed label range ``0..max_label``.
        class_names: Optional mapping or sequence of readable class names.
            Falls back to ``dataset.classes`` or GTSRB class names when applicable.

    Returns:
        Dictionary containing:
        - ``total_samples``
        - ``num_classes_present``
        - ``expected_num_classes``
        - ``min_class_count``
        - ``max_class_count``
        - ``mean_class_count``
        - ``median_class_count``
        - ``most_populated_class``
        - ``least_populated_class``
        - ``imbalance_ratio``
        - ``missing_classes``
        - ``class_distribution``
    """
    resolved_num_classes = _resolve_expected_num_classes(
        dataset, expected_num_classes, class_names=class_names
    )
    distribution = get_class_distribution(
        dataset, num_classes=resolved_num_classes, include_missing=False
    )
    total_samples = sum(distribution.values())
    num_classes_present = len(distribution)

    if num_classes_present == 0:
        missing_classes = (
            list(range(resolved_num_classes))
            if resolved_num_classes is not None
            else []
        )
        return {
            "total_samples": 0,
            "num_classes_present": 0,
            "expected_num_classes": resolved_num_classes,
            "min_class_count": None,
            "max_class_count": None,
            "mean_class_count": None,
            "median_class_count": None,
            "most_populated_class": None,
            "least_populated_class": None,
            "imbalance_ratio": None,
            "missing_classes": missing_classes,
            "class_distribution": {},
        }

    counts_list = list(distribution.values())
    most_id, max_count = max(
        distribution.items(), key=lambda item: (item[1], -item[0])
    )
    least_id, min_count = min(
        distribution.items(), key=lambda item: (item[1], item[0])
    )

    if resolved_num_classes is not None:
        missing_classes = [
            cid for cid in range(resolved_num_classes) if cid not in distribution
        ]
    else:
        max_label = max(distribution.keys())
        missing_classes = [
            cid for cid in range(max_label + 1) if cid not in distribution
        ]

    return {
        "total_samples": total_samples,
        "num_classes_present": num_classes_present,
        "expected_num_classes": resolved_num_classes,
        "min_class_count": min_count,
        "max_class_count": max_count,
        "mean_class_count": float(statistics.mean(counts_list)),
        "median_class_count": float(statistics.median(counts_list)),
        "most_populated_class": {
            "class_id": most_id,
            "class_name": _resolve_class_name(
                most_id, dataset, resolved_num_classes, class_names=class_names
            ),
            "count": max_count,
        },
        "least_populated_class": {
            "class_id": least_id,
            "class_name": _resolve_class_name(
                least_id, dataset, resolved_num_classes, class_names=class_names
            ),
            "count": min_count,
        },
        "imbalance_ratio": round(max_count / min_count, 4),
        "missing_classes": missing_classes,
        "class_distribution": distribution,
    }


def _format_statistics_report(stats: dict[str, Any]) -> str:
    """Format dataset statistics as a readable terminal summary."""
    lines = [
        "GTSRB Training Dataset Analysis",
        "=" * 40,
        f"Total samples        : {stats['total_samples']}",
        f"Classes present      : {stats['num_classes_present']}",
        f"Expected classes     : {stats['expected_num_classes']}",
        f"Missing classes      : {stats['missing_classes']}",
        f"Min class count      : {stats['min_class_count']}",
        f"Max class count      : {stats['max_class_count']}",
        f"Mean class count     : {stats['mean_class_count']:.2f}"
        if stats["mean_class_count"] is not None
        else "Mean class count     : None",
        f"Median class count   : {stats['median_class_count']:.2f}"
        if stats["median_class_count"] is not None
        else "Median class count   : None",
        f"Imbalance ratio      : {stats['imbalance_ratio']:.4f}"
        if stats["imbalance_ratio"] is not None
        else "Imbalance ratio      : None",
    ]

    most_pop = stats["most_populated_class"]
    least_pop = stats["least_populated_class"]
    if most_pop is not None:
        lines.append(
            f"Most populated class : {most_pop['class_id']} "
            f"({most_pop['class_name']}) -> {most_pop['count']}"
        )
    if least_pop is not None:
        lines.append(
            f"Least populated class: {least_pop['class_id']} "
            f"({least_pop['class_name']}) -> {least_pop['count']}"
        )

    lines.append("")
    lines.append("Class Distribution (ID | Name | Count):")
    for class_id, count in stats["class_distribution"].items():
        name = (
            get_class_name(class_id)
            if validate_class_id(class_id)
            else "Unknown"
        )
        lines.append(f"  {class_id:>2}: {name:<50} {count}")

    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for GTSRB training dataset analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze class distribution of the downloaded GTSRB training split."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional dataset root directory (defaults to data/raw).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output dataset statistics as formatted JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint to analyze the locally downloaded GTSRB training split."""
    args = parse_args(argv)
    try:
        dataset = get_train_dataset(root=args.root, download=False)
        stats = get_dataset_statistics(dataset, expected_num_classes=NUM_CLASSES)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(_format_statistics_report(stats))
    return 0


__all__ = [
    "extract_targets",
    "get_class_distribution",
    "get_dataset_statistics",
]


if __name__ == "__main__":
    raise SystemExit(main())
