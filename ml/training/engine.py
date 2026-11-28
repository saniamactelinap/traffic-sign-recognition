"""Reusable PyTorch training and validation engine for traffic sign models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Union

import torch
from torch import nn
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader


def select_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Select and validate a PyTorch execution device (CPU or CUDA).

    Args:
        device: Optional target device (e.g. ``"cpu"``, ``"cuda"``, ``"cuda:0"``,
            or ``torch.device``). When ``None``, automatically selects CUDA if
            available, otherwise CPU.

    Returns:
        Validated ``torch.device`` instance.

    Raises:
        ValueError: If an explicitly provided device is malformed, unsupported,
            or CUDA is requested when unavailable.
    """
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(device, str):
        stripped = device.strip()
        if not stripped:
            raise ValueError("device string cannot be empty.")
        try:
            resolved = torch.device(stripped)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid device specification {device!r}: {exc}") from exc
    elif isinstance(device, torch.device):
        resolved = device
    else:
        raise ValueError(
            f"device must be a str, torch.device, or None, got {device!r} "
            f"({type(device).__name__})."
        )

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"CUDA device {str(resolved)!r} requested, but CUDA is not available."
            )
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {resolved.index} out of range "
                f"(available devices: {torch.cuda.device_count()})."
            )

    return resolved


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_positive_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite strictly positive float (excluding bool)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}.")
    return float(value)


def _validate_loader(loader: Any, name: str) -> None:
    """Validate that ``loader`` is a non-empty DataLoader or batch iterable."""
    if loader is None:
        raise ValueError(f"{name} cannot be None.")
    try:
        num_batches = len(loader)
    except TypeError as exc:
        raise ValueError(
            f"{name} must support len(), got {type(loader).__name__}."
        ) from exc
    if num_batches <= 0:
        raise ValueError(f"{name} is empty (0 batches).")

    dataset = getattr(loader, "dataset", None)
    if dataset is not None:
        try:
            if len(dataset) <= 0:
                raise ValueError(f"{name} dataset is empty (0 samples).")
        except TypeError:
            pass


def _run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[Optimizer] = None,
) -> dict[str, float]:
    """Execute one training or validation pass and compute sample-weighted metrics."""
    is_training = optimizer is not None
    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    non_blocking = device.type == "cuda"

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, targets in dataloader:
            images = images.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = int(targets.size(0))
            running_loss += float(loss.item()) * batch_size
            predictions = logits.argmax(dim=1)
            correct_predictions += int((predictions == targets).sum().item())
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader yielded 0 samples during epoch execution.")

    return {
        "loss": running_loss / total_samples,
        "accuracy": correct_predictions / total_samples,
    }


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Run one complete training epoch with weight updates.

    Args:
        model: PyTorch model to train.
        dataloader: Non-empty training DataLoader yielding ``(images, targets)``.
        criterion: Loss module (e.g. ``nn.CrossEntropyLoss``).
        optimizer: PyTorch optimizer used to update model weights.
        device: Target ``torch.device`` for model and batch tensors.

    Returns:
        Dictionary with sample-weighted ``"loss"`` and ``"accuracy"``.

    Raises:
        ValueError: If ``optimizer`` is ``None`` or ``dataloader`` is empty/invalid.
    """
    if optimizer is None:
        raise ValueError("optimizer cannot be None for training.")
    _validate_loader(dataloader, "train_loader")
    return _run_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
    )


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Run one complete evaluation epoch without gradient tracking or weight updates.

    Args:
        model: PyTorch model to evaluate.
        dataloader: Non-empty validation DataLoader yielding ``(images, targets)``.
        criterion: Loss module (e.g. ``nn.CrossEntropyLoss``).
        device: Target ``torch.device`` for model and batch tensors.

    Returns:
        Dictionary with sample-weighted ``"loss"`` and ``"accuracy"``.

    Raises:
        ValueError: If ``dataloader`` is empty or invalid.
    """
    _validate_loader(dataloader, "val_loader")
    return _run_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        optimizer=None,
    )


def _save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    best_val_loss: float,
    val_accuracy: float,
) -> None:
    """Persist a state_dict-based model and optimizer checkpoint."""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "val_accuracy": val_accuracy,
        },
        checkpoint_path,
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 20,
    learning_rate: float = 0.001,
    device: Optional[Union[str, torch.device]] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Train and validate a PyTorch model using Adam and CrossEntropyLoss.

    Args:
        model: ``torch.nn.Module`` instance to train.
        train_loader: Non-empty training DataLoader.
        val_loader: Non-empty validation DataLoader.
        epochs: Number of training epochs (must be ``>= 1``).
        learning_rate: Positive learning rate for Adam (defaults to ``0.001``).
        device: Optional target device (defaults to CUDA if available, else CPU).
        checkpoint_dir: Optional directory where ``best_model.pt`` (lowest
            validation loss) is saved. No checkpoint is written if ``None``.

    Returns:
        Training history dictionary containing per-epoch metrics
        (``train_loss``, ``train_accuracy``, ``val_loss``, ``val_accuracy``)
        along with ``best_epoch``, ``best_val_loss``, ``best_val_accuracy``,
        ``checkpoint_path``, and ``device``.
    """
    if not isinstance(model, nn.Module):
        raise ValueError(
            f"model must be a torch.nn.Module, got {type(model).__name__}."
        )
    validated_epochs = _validate_positive_int(epochs, "epochs")
    validated_lr = _validate_positive_float(learning_rate, "learning_rate")
    _validate_loader(train_loader, "train_loader")
    _validate_loader(val_loader, "val_loader")
    resolved_device = select_device(device)

    resolved_checkpoint_dir: Optional[Path] = None
    best_checkpoint_path: Optional[Path] = None
    if checkpoint_dir is not None:
        resolved_checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
        resolved_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = resolved_checkpoint_dir / "best_model.pt"

    model.to(resolved_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=validated_lr)

    history: dict[str, Any] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "best_epoch": None,
        "best_val_loss": None,
        "best_val_accuracy": None,
        "checkpoint_path": None,
        "device": str(resolved_device),
    }

    best_val_loss = float("inf")

    for epoch in range(1, validated_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=resolved_device,
        )
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=resolved_device,
        )

        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        is_best = val_metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["loss"]
            history["best_epoch"] = epoch
            history["best_val_loss"] = best_val_loss
            history["best_val_accuracy"] = val_metrics["accuracy"]
            if best_checkpoint_path is not None:
                _save_checkpoint(
                    checkpoint_path=best_checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    val_accuracy=val_metrics["accuracy"],
                )
                history["checkpoint_path"] = str(best_checkpoint_path)

        marker = " *" if is_best else ""
        print(
            f"Epoch [{epoch}/{validated_epochs}] - "
            f"train_loss: {train_metrics['loss']:.4f}, "
            f"train_acc: {train_metrics['accuracy']:.4f} | "
            f"val_loss: {val_metrics['loss']:.4f}, "
            f"val_acc: {val_metrics['accuracy']:.4f}{marker}"
        )

    return history


__all__ = [
    "select_device",
    "train_model",
    "train_one_epoch",
    "validate_one_epoch",
]
