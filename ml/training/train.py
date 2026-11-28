"""Reproducible training orchestrator and CLI for GTSRB traffic sign recognition."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from ml.data.class_mapping import NUM_CLASSES
from ml.data.loaders import create_train_val_loaders
from ml.models.cnn import DEFAULT_DROPOUT_RATE, TrafficSignCNN
from ml.preprocessing.transforms import (
    get_train_transforms,
    get_train_transforms_illumination,
)
from ml.training.engine import select_device, train_model

VALID_TRAIN_TRANSFORM_VARIANTS: tuple[str, ...] = ("default", "illumination")

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_DIR: Path = PROJECT_ROOT / "artifacts" / "checkpoints"
DEFAULT_HISTORY_PATH: Path = PROJECT_ROOT / "artifacts" / "reports" / "training_history.json"


def set_seed(random_state: int = 42) -> int:
    """Set Python, NumPy, and PyTorch (CPU and CUDA) random seeds for reproducibility.

    Args:
        random_state: Integer seed value.

    Returns:
        Validated integer seed.

    Raises:
        ValueError: If ``random_state`` is not an integer (excluding ``bool``).
    """
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(
            f"random_state must be an integer, got {random_state!r} "
            f"({type(random_state).__name__})."
        )

    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_state)
        torch.cuda.manual_seed_all(random_state)

    return random_state


def _to_json_compatible(value: Any) -> Any:
    """Recursively convert values (Paths, NumPy/PyTorch scalars) to JSON-serializable types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        return value.item()
    return value


def save_training_history(
    history: Mapping[str, Any],
    history_path: Union[str, Path] = DEFAULT_HISTORY_PATH,
) -> Path:
    """Serialize and save training history metrics as formatted JSON.

    Args:
        history: Training history dictionary returned by :func:`train_model` or
            :func:`run_training`.
        history_path: Destination JSON file path. Parent directories are created
            automatically.

    Returns:
        Resolved ``Path`` of the saved JSON file.

    Raises:
        ValueError: If ``history_path`` is empty or ``history`` is not a mapping.
    """
    if not isinstance(history, Mapping):
        raise ValueError(
            f"history must be a mapping, got {type(history).__name__}."
        )
    if isinstance(history_path, str) and not history_path.strip():
        raise ValueError("history_path cannot be empty.")

    resolved_path = Path(history_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    payload = _to_json_compatible(dict(history))
    with resolved_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, allow_nan=False)
        fp.write("\n")

    return resolved_path


def _validate_training_args(
    epochs: int,
    learning_rate: float,
    validation_size: float,
    batch_size: int,
    num_workers: int,
    random_state: int,
    device: Optional[Union[str, torch.device]],
) -> None:
    """Validate orchestrator parameters upfront before loading data or training."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or float(learning_rate) <= 0.0
    ):
        raise ValueError(
            f"learning_rate must be a finite positive number, got {learning_rate!r}."
        )
    if (
        isinstance(validation_size, bool)
        or not isinstance(validation_size, (int, float))
        or not math.isfinite(validation_size)
        or not (0.0 < float(validation_size) < 1.0)
    ):
        raise ValueError(
            f"validation_size must be strictly between 0 and 1, got {validation_size!r}."
        )
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError(
            f"num_workers must be a non-negative integer, got {num_workers!r}."
        )
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(
            f"random_state must be an integer, got {random_state!r}."
        )
    select_device(device)


def _resolve_train_transform(variant: str) -> Any:
    """Resolve the requested training augmentation variant cleanly."""
    if variant == "default":
        return get_train_transforms()
    if variant == "illumination":
        return get_train_transforms_illumination()
    raise ValueError(
        f"Invalid train_transform_variant {variant!r}. "
        f"Expected one of: {VALID_TRAIN_TRANSFORM_VARIANTS}."
    )


def run_training(
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    validation_size: float = 0.2,
    random_state: int = 42,
    num_workers: int = 0,
    device: Optional[Union[str, torch.device]] = None,
    checkpoint_dir: Optional[Union[str, Path]] = DEFAULT_CHECKPOINT_DIR,
    history_path: Optional[Union[str, Path]] = DEFAULT_HISTORY_PATH,
    root: Optional[Union[str, Path]] = None,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    train_transform_variant: str = "default",
) -> dict[str, Any]:
    """Orchestrate reproducible GTSRB CNN training using existing pipeline modules.

    Loads the locally stored GTSRB training split (never downloads datasets),
    creates stratified train/validation DataLoaders, instantiates
    ``TrafficSignCNN(num_classes=43)``, runs ``train_model()``, and persists
    the resulting training history to JSON when ``history_path`` is set.

    Args:
        epochs: Number of training epochs (defaults to ``20``).
        batch_size: Mini-batch size for DataLoaders (defaults to ``64``).
        learning_rate: Adam optimizer learning rate (defaults to ``0.001``).
        validation_size: Stratified validation fraction in ``(0, 1)``
            (defaults to ``0.2``).
        random_state: Seed for Python, NumPy, PyTorch, CUDA, and splitting
            (defaults to ``42``).
        num_workers: Number of DataLoader worker processes (defaults to ``0``).
        device: Optional PyTorch device (defaults to auto-selection).
        checkpoint_dir: Directory for saving ``best_model.pt`` (defaults to
            ``artifacts/checkpoints``). Pass ``None`` to disable checkpointing.
        history_path: Destination JSON file for training history (defaults to
            ``artifacts/reports/training_history.json``). Pass ``None`` to skip
            writing JSON.
        root: Optional raw dataset root directory (defaults to ``data/raw``).
        dropout_rate: Classifier dropout rate for ``TrafficSignCNN``
            (defaults to ``0.3``).

    Returns:
        Training history dictionary containing metrics, best epoch details,
        and configuration metadata.
    """
    _validate_training_args(
        epochs=epochs,
        learning_rate=learning_rate,
        validation_size=validation_size,
        batch_size=batch_size,
        num_workers=num_workers,
        random_state=random_state,
        device=device,
    )
    resolved_train_transform = _resolve_train_transform(train_transform_variant)
    set_seed(random_state)

    train_loader, val_loader = create_train_val_loaders(
        root=root,
        validation_size=validation_size,
        random_state=random_state,
        batch_size=batch_size,
        num_workers=num_workers,
        train_transform=resolved_train_transform,
    )

    model = TrafficSignCNN(num_classes=NUM_CLASSES, dropout_rate=dropout_rate)

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
        checkpoint_dir=checkpoint_dir,
    )

    history["config"] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": float(learning_rate),
        "validation_size": float(validation_size),
        "random_state": random_state,
        "num_workers": num_workers,
        "num_classes": NUM_CLASSES,
        "dropout_rate": float(dropout_rate),
        "train_transform_variant": train_transform_variant,
    }

    if history_path is not None:
        saved_history_path = save_training_history(history, history_path=history_path)
        history["history_path"] = str(saved_history_path)
    else:
        history["history_path"] = None

    return history


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for launching GTSRB CNN training."""
    parser = argparse.ArgumentParser(
        description="Train TrafficSignCNN on the local GTSRB training split."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional dataset root directory (defaults to data/raw).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs (default: 20).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for train/val DataLoaders (default: 64).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam optimizer learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Fraction of training data reserved for validation (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes (default: 0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Execution device, e.g. 'cpu' or 'cuda' (default: auto).",
    )
    parser.add_argument(
        "--dropout-rate",
        type=float,
        default=DEFAULT_DROPOUT_RATE,
        help=f"Dropout rate for TrafficSignCNN (default: {DEFAULT_DROPOUT_RATE}).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help=f"Directory to store best model checkpoint (default: {DEFAULT_CHECKPOINT_DIR}).",
    )
    parser.add_argument(
        "--history-path",
        type=Path,
        default=DEFAULT_HISTORY_PATH,
        help=f"Output JSON path for training history (default: {DEFAULT_HISTORY_PATH}).",
    )
    parser.add_argument(
        "--train-transform-variant",
        choices=VALID_TRAIN_TRANSFORM_VARIANTS,
        default="default",
        help="Training augmentation variant ('default' or 'illumination'; default: 'default').",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for reproducible GTSRB model training."""
    args = parse_args(argv)
    try:
        history = run_training(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_size=args.validation_size,
            random_state=args.random_state,
            num_workers=args.num_workers,
            device=args.device,
            checkpoint_dir=args.checkpoint_dir,
            history_path=args.history_path,
            root=args.root,
            dropout_rate=args.dropout_rate,
            train_transform_variant=args.train_transform_variant,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Training finished | best_epoch={history['best_epoch']} | "
        f"best_val_loss={history['best_val_loss']:.4f} | "
        f"best_val_acc={history['best_val_accuracy']:.4f}"
    )
    if history.get("checkpoint_path"):
        print(f"Best checkpoint: {history['checkpoint_path']}")
    if history.get("history_path"):
        print(f"Training history: {history['history_path']}")
    return 0


__all__ = [
    "DEFAULT_CHECKPOINT_DIR",
    "DEFAULT_HISTORY_PATH",
    "run_training",
    "save_training_history",
    "set_seed",
]


if __name__ == "__main__":
    raise SystemExit(main())
