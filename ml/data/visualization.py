"""Visualization utilities for exploring the GTSRB traffic sign dataset."""

from __future__ import annotations

import argparse
import math
import random
import sys
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ml.data.analysis import extract_targets, get_class_distribution
from ml.data.class_mapping import NUM_CLASSES, get_class_name, validate_class_id
from ml.data.dataset import get_train_dataset

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR: Path = PROJECT_ROOT / "artifacts" / "reports"

DatasetOrDistribution = Union[Any, Mapping[int, int]]


def get_reports_dir(output_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve and create the output directory for generated visualization files.

    Args:
        output_dir: Optional directory path. When ``None``, defaults to
            ``<project_root>/artifacts/reports``.

    Returns:
        Resolved ``Path`` to the reports directory.
    """
    target = (
        DEFAULT_REPORTS_DIR
        if output_dir is None
        else Path(output_dir).expanduser().resolve()
    )
    target.mkdir(parents=True, exist_ok=True)
    return target


def _resolve_output_path(
    output_path: Optional[Union[str, Path]],
    default_filename: str,
) -> Path:
    """Resolve a target image file path and ensure its parent directory exists."""
    if output_path is None:
        return get_reports_dir() / default_filename
    resolved = Path(output_path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _normalize_distribution(
    dataset_or_distribution: DatasetOrDistribution,
    num_classes: int = NUM_CLASSES,
) -> dict[int, int]:
    """Normalize a dataset or class-count mapping into a full 0..N-1 dictionary."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError(f"num_classes must be a positive integer, got {num_classes!r}.")

    if isinstance(dataset_or_distribution, Mapping):
        raw_counts: dict[int, int] = {}
        for key, value in dataset_or_distribution.items():
            if isinstance(key, bool) or not isinstance(key, int) or key < 0:
                raise ValueError(f"Invalid class ID key in distribution: {key!r}.")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"Invalid sample count for class {key}: {value!r}."
                )
            raw_counts[key] = value
    else:
        raw_counts = get_class_distribution(
            dataset_or_distribution,
            num_classes=num_classes,
            include_missing=True,
        )

    all_ids = sorted(set(range(num_classes)) | set(raw_counts.keys()))
    return {class_id: raw_counts.get(class_id, 0) for class_id in all_ids}


def _resolve_label_name(class_id: int, dataset: Any = None) -> str:
    """Return a readable class name from dataset metadata or GTSRB class mapping."""
    if dataset is not None:
        classes_attr = getattr(dataset, "classes", None)
        if isinstance(classes_attr, Sequence) and 0 <= class_id < len(classes_attr):
            return str(classes_attr[class_id])
    if validate_class_id(class_id):
        return get_class_name(class_id)
    return f"Class {class_id}"


def _prepare_image_array(image: Any) -> np.ndarray:
    """Convert a PIL image or tensor/array into a matplotlib-ready RGB array."""
    try:
        if hasattr(image, "detach") and hasattr(image, "cpu"):
            arr = image.detach().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            return np.clip(arr, 0, 255) if arr.dtype != np.float32 and arr.dtype != np.float64 else np.clip(arr, 0.0, 1.0)
        return np.asarray(image)
    finally:
        if hasattr(image, "close") and callable(image.close):
            image.close()


def _select_sample_indices(
    dataset: Any,
    count: int,
    seed: int,
) -> list[int]:
    """Select up to ``count`` deterministic, class-diverse indices from ``dataset``."""
    total = len(dataset)
    if count >= total:
        return list(range(total))

    rng = random.Random(seed)
    try:
        targets = extract_targets(dataset)
    except ValueError:
        return rng.sample(range(total), count)

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        by_class[label].append(idx)

    class_ids = sorted(by_class.keys())
    rng.shuffle(class_ids)
    for indices in by_class.values():
        rng.shuffle(indices)

    selected: list[int] = []
    pos = 0
    while len(selected) < count:
        added_in_round = False
        for cid in class_ids:
            bucket = by_class[cid]
            if pos < len(bucket):
                selected.append(bucket[pos])
                added_in_round = True
                if len(selected) == count:
                    break
        if not added_in_round:
            break
        pos += 1

    return selected


def plot_class_distribution(
    dataset_or_distribution: DatasetOrDistribution,
    output_path: Optional[Union[str, Path]] = None,
    num_classes: int = NUM_CLASSES,
    title: str = "GTSRB Training Class Distribution",
    figsize: tuple[float, float] = (16.0, 6.0),
    dpi: int = 150,
) -> Path:
    """Plot and save sample counts for all classes (0 to ``num_classes - 1``).

    Args:
        dataset_or_distribution: PyTorch dataset or class-ID count mapping.
        output_path: Destination PNG path. Defaults to
            ``artifacts/reports/gtsrb_class_distribution.png``.
        num_classes: Expected number of classes (defaults to ``43``).
        title: Chart title.
        figsize: Matplotlib figure size in inches.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved ``Path`` of the saved PNG figure.
    """
    distribution = _normalize_distribution(dataset_or_distribution, num_classes=num_classes)
    save_path = _resolve_output_path(output_path, "gtsrb_class_distribution.png")

    class_ids = list(distribution.keys())
    counts = [distribution[cid] for cid in class_ids]
    present_counts = [c for c in counts if c > 0]
    mean_count = float(np.mean(present_counts)) if present_counts else 0.0
    missing_ids = [cid for cid, count in distribution.items() if count == 0]

    colors = ["#2563eb" if count > 0 else "#dc2626" for count in counts]

    fig, ax = plt.subplots(figsize=figsize)
    try:
        ax.bar(class_ids, counts, color=colors, edgecolor="#1e3a8a", linewidth=0.5, width=0.78)
        if present_counts:
            ax.axhline(
                mean_count,
                color="#d97706",
                linestyle="--",
                linewidth=1.5,
                label=f"Mean count (present classes): {mean_count:.1f}",
            )

        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Traffic Sign Class ID", fontsize=11, labelpad=8)
        ax.set_ylabel("Number of Samples", fontsize=11, labelpad=8)
        ax.set_xticks(class_ids)
        ax.set_xticklabels([str(cid) for cid in class_ids], fontsize=8)
        ax.set_xlim(-0.8, max(class_ids) + 0.8)
        ax.set_ylim(0, max(counts, default=1) * 1.12)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)

        if missing_ids:
            missing_note = f"Missing classes (0 samples): {', '.join(map(str, missing_ids))}"
            ax.text(
                0.01,
                0.96,
                missing_note,
                transform=ax.transAxes,
                fontsize=9,
                color="#b91c1c",
                verticalalignment="top",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fee2e2", "edgecolor": "#fca5a5"},
            )

        if present_counts:
            ax.legend(loc="upper right", frameon=True)

        fig.tight_layout()
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return save_path


def plot_sample_images(
    dataset: Any,
    output_path: Optional[Union[str, Path]] = None,
    num_samples: int = 16,
    cols: int = 4,
    seed: int = 42,
    title: str = "GTSRB Actual Sample Images",
    dpi: int = 150,
) -> Path:
    """Plot and save a grid of actual sample images with class IDs and names.

    Args:
        dataset: Indexable PyTorch dataset returning ``(image, label)`` pairs.
        output_path: Destination PNG path. Defaults to
            ``artifacts/reports/gtsrb_sample_images.png``.
        num_samples: Maximum number of real samples to display.
        cols: Number of columns in the subplot grid.
        seed: Random seed used when sampling indices from ``dataset``.
        title: Figure suptitle.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved ``Path`` of the saved PNG figure.

    Raises:
        ValueError: If ``dataset`` is empty or ``num_samples`` / ``cols`` <= 0.
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}.")
    if isinstance(cols, bool) or not isinstance(cols, int) or cols <= 0:
        raise ValueError(f"cols must be a positive integer, got {cols!r}.")

    total = len(dataset)
    if total == 0:
        raise ValueError("Cannot plot sample images from an empty dataset.")

    actual_count = min(num_samples, total)
    actual_cols = min(cols, actual_count)
    rows = math.ceil(actual_count / actual_cols)

    indices = _select_sample_indices(dataset, count=actual_count, seed=seed)
    save_path = _resolve_output_path(output_path, "gtsrb_sample_images.png")

    fig, axes = plt.subplots(
        rows,
        actual_cols,
        figsize=(actual_cols * 3.2, rows * 3.6 + 0.8),
        squeeze=False,
    )
    try:
        flat_axes = axes.ravel()
        for plot_idx, sample_idx in enumerate(indices):
            ax = flat_axes[plot_idx]
            image, label = dataset[sample_idx]
            img_array = _prepare_image_array(image)
            class_id = int(label)
            class_name = _resolve_label_name(class_id, dataset=dataset)
            wrapped_name = textwrap.fill(class_name, width=24)

            ax.imshow(img_array, cmap="gray" if img_array.ndim == 2 else None)
            ax.set_title(f"ID {class_id}: {wrapped_name}", fontsize=9, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])

        for unused_idx in range(actual_count, len(flat_axes)):
            flat_axes[unused_idx].axis("off")

        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.2)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return save_path


def plot_class_imbalance(
    dataset_or_distribution: DatasetOrDistribution,
    output_path: Optional[Union[str, Path]] = None,
    top_k: int = 10,
    num_classes: int = NUM_CLASSES,
    title: str = "GTSRB Most vs. Least Populated Classes",
    figsize: tuple[float, float] = (14.0, 7.5),
    dpi: int = 150,
) -> Path:
    """Plot and save a comparison of majority and minority classes.

    Args:
        dataset_or_distribution: PyTorch dataset or class-ID count mapping.
        output_path: Destination PNG path. Defaults to
            ``artifacts/reports/gtsrb_class_imbalance.png``.
        top_k: Number of lowest-count and highest-count classes to display
            side by side.
        num_classes: Expected number of classes (defaults to ``43``).
        title: Chart title.
        figsize: Matplotlib figure size in inches.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved ``Path`` of the saved PNG figure.

    Raises:
        ValueError: If ``top_k <= 0`` or no classes are available to plot.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

    distribution = _normalize_distribution(dataset_or_distribution, num_classes=num_classes)
    if not distribution:
        raise ValueError("Cannot plot class imbalance for an empty distribution.")

    dataset_ref = None if isinstance(dataset_or_distribution, Mapping) else dataset_or_distribution
    save_path = _resolve_output_path(output_path, "gtsrb_class_imbalance.png")

    sorted_asc = sorted(distribution.items(), key=lambda item: (item[1], item[0]))
    sorted_desc = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))

    k = min(top_k, len(distribution))
    minority_items = sorted_asc[:k]
    majority_items = list(reversed(sorted_desc[:k]))

    present_counts = [count for count in distribution.values() if count > 0]
    imbalance_text = (
        f"Imbalance Ratio (Max / Min present): {max(present_counts) / min(present_counts):.2f}x"
        if present_counts
        else "No populated classes"
    )

    fig, (ax_min, ax_maj) = plt.subplots(1, 2, figsize=figsize, sharex=False)
    try:
        min_labels = [
            f"{cid}: {_resolve_label_name(cid, dataset=dataset_ref)}"
            for cid, _ in minority_items
        ]
        min_counts = [count for _, count in minority_items]
        min_colors = ["#dc2626" if count == 0 else "#f59e0b" for count in min_counts]

        ax_min.barh(min_labels, min_counts, color=min_colors, edgecolor="#92400e", linewidth=0.5)
        ax_min.set_title(f"Least Populated ({k} Classes)", fontsize=12, fontweight="bold")
        ax_min.set_xlabel("Sample Count", fontsize=10)
        ax_min.grid(axis="x", linestyle=":", alpha=0.6)
        ax_min.set_axisbelow(True)
        ax_min.set_xlim(0, max(max(min_counts, default=1) * 1.22, 1))
        for bar, count in zip(ax_min.patches, min_counts):
            ax_min.text(
                bar.get_width() + max(max(min_counts, default=1) * 0.02, 0.2),
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
                fontsize=9,
            )

        maj_labels = [
            f"{cid}: {_resolve_label_name(cid, dataset=dataset_ref)}"
            for cid, _ in majority_items
        ]
        maj_counts = [count for _, count in majority_items]

        ax_maj.barh(maj_labels, maj_counts, color="#16a34a", edgecolor="#166534", linewidth=0.5)
        ax_maj.set_title(f"Most Populated ({k} Classes)", fontsize=12, fontweight="bold")
        ax_maj.set_xlabel("Sample Count", fontsize=10)
        ax_maj.grid(axis="x", linestyle=":", alpha=0.6)
        ax_maj.set_axisbelow(True)
        ax_maj.set_xlim(0, max(max(maj_counts, default=1) * 1.18, 1))
        for bar, count in zip(ax_maj.patches, maj_counts):
            ax_maj.text(
                bar.get_width() + max(max(maj_counts, default=1) * 0.02, 0.2),
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
                fontsize=9,
            )

        fig.suptitle(f"{title} — {imbalance_text}", fontsize=13, fontweight="bold", y=0.98)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return save_path


def generate_dataset_visualizations(
    root: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    num_samples: int = 16,
    cols: int = 4,
    top_k: int = 10,
    seed: int = 42,
) -> dict[str, Path]:
    """Load the local GTSRB training split and generate all dataset report figures."""
    dataset = get_train_dataset(root=root, download=False)
    reports_dir = get_reports_dir(output_dir)

    dist_path = plot_class_distribution(
        dataset,
        output_path=reports_dir / "gtsrb_class_distribution.png",
    )
    samples_path = plot_sample_images(
        dataset,
        output_path=reports_dir / "gtsrb_sample_images.png",
        num_samples=num_samples,
        cols=cols,
        seed=seed,
    )
    imbalance_path = plot_class_imbalance(
        dataset,
        output_path=reports_dir / "gtsrb_class_imbalance.png",
        top_k=top_k,
    )

    return {
        "class_distribution": dist_path,
        "sample_images": samples_path,
        "class_imbalance": imbalance_path,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for generating GTSRB dataset visualizations."""
    parser = argparse.ArgumentParser(
        description="Generate GTSRB training dataset visualizations in artifacts/reports/."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional dataset root directory (defaults to data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Optional output directory (defaults to {DEFAULT_REPORTS_DIR}).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=16,
        help="Number of sample images to display in the grid (default: 16).",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=4,
        help="Number of columns in the sample image grid (default: 4).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of minority/majority classes to compare (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sample image selection (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint to generate GTSRB dataset visualizations without downloading."""
    args = parse_args(argv)
    try:
        outputs = generate_dataset_visualizations(
            root=args.root,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
            cols=args.cols,
            top_k=args.top_k,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Generated GTSRB dataset visualizations:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
    return 0


__all__ = [
    "DEFAULT_REPORTS_DIR",
    "generate_dataset_visualizations",
    "get_reports_dir",
    "plot_class_distribution",
    "plot_class_imbalance",
    "plot_sample_images",
]


if __name__ == "__main__":
    raise SystemExit(main())
