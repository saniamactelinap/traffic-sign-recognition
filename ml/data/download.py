"""Utility for downloading the GTSRB dataset into the project's raw data directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence, Union

from torchvision.datasets import GTSRB

VALID_SPLITS: tuple[str, ...] = ("train", "test")
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"


def get_raw_data_dir(root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the target directory for storing raw GTSRB dataset files.

    Args:
        root: Optional custom root directory. When ``None``, defaults to
            ``<project_root>/data/raw`` regardless of the current working directory.

    Returns:
        Resolved ``Path`` to the raw dataset directory.
    """
    if root is None:
        return DEFAULT_RAW_DATA_DIR
    return Path(root).expanduser().resolve()


def download_gtsrb(
    split: str = "train",
    root: Optional[Union[str, Path]] = None,
) -> Path:
    """Download a GTSRB dataset split using ``torchvision.datasets.GTSRB``.

    Args:
        split: Dataset split to download. Must be ``"train"`` or ``"test"``.
        root: Optional destination root directory. Defaults to
            ``<project_root>/data/raw``.

    Returns:
        Resolved ``Path`` where the raw GTSRB files are stored.

    Raises:
        ValueError: If ``split`` is not one of ``"train"`` or ``"test"``.
        RuntimeError: If directory creation or dataset download fails.
    """
    normalized_split = split.strip().lower() if isinstance(split, str) else ""
    if normalized_split not in VALID_SPLITS:
        valid = ", ".join(repr(item) for item in VALID_SPLITS)
        raise ValueError(
            f"Invalid GTSRB split {split!r}. Expected one of: {valid}."
        )

    target_dir = get_raw_data_dir(root)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Unable to create dataset directory '{target_dir}': {exc}"
        ) from exc

    try:
        GTSRB(root=str(target_dir), split=normalized_split, download=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download GTSRB '{normalized_split}' split into '{target_dir}': {exc}"
        ) from exc

    return target_dir


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for manual GTSRB dataset download."""
    parser = argparse.ArgumentParser(
        description="Download the GTSRB dataset into data/raw/ using torchvision."
    )
    parser.add_argument(
        "--split",
        choices=(*VALID_SPLITS, "all"),
        default="all",
        help="Dataset split to download ('train', 'test', or 'all'; default: 'all').",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "Optional target directory for raw dataset files "
            f"(defaults to {DEFAULT_RAW_DATA_DIR})."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint to trigger GTSRB dataset download manually."""
    args = parse_args(argv)
    splits = VALID_SPLITS if args.split == "all" else (args.split,)

    for split in splits:
        try:
            destination = download_gtsrb(split=split, root=args.root)
        except (ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"GTSRB '{split}' split ready at: {destination}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
