"""Modular Convolutional Neural Network architecture for traffic sign recognition."""

from __future__ import annotations

import math

import torch
from torch import nn

DEFAULT_NUM_CLASSES: int = 43
DEFAULT_DROPOUT_RATE: float = 0.3
DEFAULT_IN_CHANNELS: int = 3


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_dropout_rate(dropout_rate: float) -> float:
    """Validate that ``dropout_rate`` is a finite float in [0.0, 1.0)."""
    if (
        isinstance(dropout_rate, bool)
        or not isinstance(dropout_rate, (int, float))
        or not math.isfinite(dropout_rate)
    ):
        raise ValueError(
            f"dropout_rate must be a finite float in [0.0, 1.0), got {dropout_rate!r}."
        )
    rate = float(dropout_rate)
    if not (0.0 <= rate < 1.0):
        raise ValueError(
            f"dropout_rate must be in [0.0, 1.0), got {dropout_rate!r}."
        )
    return rate


def _make_conv_block(
    in_channels: int,
    out_channels: int,
    *,
    with_pool: bool = True,
) -> nn.Sequential:
    """Build a two-layer 3x3 Conv-BatchNorm-ReLU block with optional 2x2 MaxPool."""
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if with_pool:
        layers.append(nn.MaxPool2d(kernel_size=2))
    return nn.Sequential(*layers)


class TrafficSignCNN(nn.Module):
    """Modular CNN for 32x32 RGB traffic sign classification returning raw logits."""

    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        dropout_rate: float = DEFAULT_DROPOUT_RATE,
        in_channels: int = DEFAULT_IN_CHANNELS,
    ) -> None:
        """Initialize the traffic sign CNN layers.

        Args:
            num_classes: Number of target traffic sign classes (defaults to ``43``).
            dropout_rate: Dropout probability before the final linear classifier
                in ``[0.0, 1.0)`` (defaults to ``0.3``).
            in_channels: Number of input image channels (defaults to ``3`` for RGB).

        Raises:
            ValueError: If ``num_classes``, ``in_channels``, or ``dropout_rate``
                are outside their valid ranges.
        """
        super().__init__()
        self.num_classes = _validate_positive_int(num_classes, "num_classes")
        self.in_channels = _validate_positive_int(in_channels, "in_channels")
        self.dropout_rate = _validate_dropout_rate(dropout_rate)

        self.block1 = _make_conv_block(self.in_channels, 32, with_pool=True)
        self.block2 = _make_conv_block(32, 64, with_pool=True)
        self.block3 = _make_conv_block(64, 128, with_pool=False)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(128, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits for an input batch ``(N, C, H, W)``.

        Args:
            x: 4D input tensor of shape ``(batch_size, 3, 32, 32)``.

        Returns:
            2D raw logits tensor of shape ``(batch_size, num_classes)``.
        """
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D input tensor (N, C, H, W), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}."
            )

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


__all__ = [
    "DEFAULT_DROPOUT_RATE",
    "DEFAULT_IN_CHANNELS",
    "DEFAULT_NUM_CLASSES",
    "TrafficSignCNN",
]
