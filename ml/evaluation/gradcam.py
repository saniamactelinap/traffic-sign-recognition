"""Reusable Grad-CAM explainability utilities for PyTorch CNN classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")

from matplotlib import colormaps
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ml.models.cnn import TrafficSignCNN


@dataclass(frozen=True)
class GradCAMResult:
    """Container for a single Grad-CAM explanation and associated model outputs."""

    heatmap: np.ndarray
    raw_cam_max: float
    is_zero_attribution: bool
    predicted_class: int
    predicted_confidence: float
    target_class: int
    target_confidence: float
    target_logit: float
    logits: np.ndarray
    probabilities: np.ndarray
    target_layer_name: str


def resolve_target_conv_layer(
    model: nn.Module,
    target_layer: Optional[Union[str, nn.Module]] = None,
) -> Tuple[str, nn.Conv2d]:
    """Validate and return the target ``nn.Conv2d`` module and its dotted name.

    If ``target_layer`` is ``None``, selects the final ``nn.Conv2d`` layer in
    ``model`` (``block3.3`` for ``TrafficSignCNN``).
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}.")

    named_modules = list(model.named_modules())
    module_to_name = {mod: name for name, mod in named_modules}

    if target_layer is None:
        conv_layers = [
            (name, mod) for name, mod in named_modules if isinstance(mod, nn.Conv2d)
        ]
        if not conv_layers:
            raise ValueError(
                f"Model {type(model).__name__} does not contain any nn.Conv2d layers."
            )
        return conv_layers[-1]

    if isinstance(target_layer, str):
        try:
            resolved = model.get_submodule(target_layer)
        except AttributeError as exc:
            raise ValueError(
                f"Target layer '{target_layer}' was not found in {type(model).__name__}."
            ) from exc
        layer_name = target_layer
    elif isinstance(target_layer, nn.Module):
        if target_layer not in module_to_name:
            raise ValueError(
                "Provided target_layer module does not belong to the supplied model."
            )
        resolved = target_layer
        layer_name = module_to_name[resolved]
    else:
        raise TypeError(
            "target_layer must be None, a module name string, or an nn.Module, "
            f"got {type(target_layer).__name__}."
        )

    if not isinstance(resolved, nn.Conv2d):
        raise ValueError(
            f"Grad-CAM requires an nn.Conv2d target layer, got "
            f"{type(resolved).__name__} at '{layer_name}'."
        )

    return layer_name, resolved


def _validate_input_tensor(input_tensor: torch.Tensor) -> torch.Tensor:
    """Validate single-image 4D finite input tensor ``(1, C, H, W)``."""
    if not isinstance(input_tensor, torch.Tensor):
        raise TypeError(
            f"input_tensor must be a torch.Tensor, got {type(input_tensor).__name__}."
        )
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(
            "Grad-CAM expects a single-image 4D tensor with shape (1, C, H, W), "
            f"got {tuple(input_tensor.shape)}."
        )
    if input_tensor.shape[2] <= 0 or input_tensor.shape[3] <= 0:
        raise ValueError(
            f"input_tensor must have positive spatial dimensions, got {tuple(input_tensor.shape)}."
        )
    if not bool(torch.isfinite(input_tensor).all()):
        raise ValueError("input_tensor contains non-finite values (NaN or Inf).")
    return input_tensor


def _validate_target_class(target_class: Optional[int], num_classes: int) -> Optional[int]:
    """Validate optional integer class index within ``[0, num_classes - 1]``."""
    if target_class is None:
        return None
    if isinstance(target_class, bool) or not isinstance(target_class, int):
        raise ValueError(
            f"target_class must be an integer or None, got {target_class!r}."
        )
    if target_class < 0 or target_class >= num_classes:
        raise ValueError(
            f"target_class {target_class} is out of range for {num_classes} classes."
        )
    return int(target_class)


def normalize_cam_heatmap(cam: torch.Tensor) -> Tuple[np.ndarray, float, bool]:
    """Normalize a 2D ReLU-activated CAM tensor safely into ``[0.0, 1.0]``.

    Handles zero-gradient / zero-activation maps without division by zero or
    non-finite values.
    """
    if cam.ndim != 2:
        raise ValueError(f"Expected 2D CAM tensor, got shape {tuple(cam.shape)}.")
    if not bool(torch.isfinite(cam).all()):
        raise RuntimeError("Grad-CAM raw attribution contains non-finite values (NaN or Inf).")

    cam_pos = torch.clamp(cam.detach().to(dtype=torch.float32), min=0.0)
    max_val = float(cam_pos.max().item())
    if max_val <= 1e-12:
        zeros = np.zeros(tuple(cam_pos.shape), dtype=np.float32)
        return zeros, max_val, True

    normalized = torch.clamp(cam_pos / max_val, min=0.0, max=1.0)
    return normalized.cpu().numpy().astype(np.float32), max_val, False


def create_gradcam_overlay(
    rgb_image: Union[Image.Image, np.ndarray],
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a normalized ``[0, 1]`` Grad-CAM heatmap over an RGB image.

    Args:
        rgb_image: Original RGB ``PIL.Image.Image`` or ``(H, W, 3)`` array.
        heatmap: 2D float array matching the image spatial dimensions with values
            in ``[0.0, 1.0]``.
        alpha: Overlay blending weight for the heatmap in ``[0.0, 1.0]``.
        colormap: Matplotlib colormap name (defaults to ``"jet"``).

    Returns:
        ``uint8`` RGB ``numpy.ndarray`` of shape ``(H, W, 3)``.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}.")

    if isinstance(rgb_image, Image.Image):
        base_arr = np.asarray(rgb_image.convert("RGB"), dtype=np.float32) / 255.0
    elif isinstance(rgb_image, np.ndarray):
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(
                f"rgb_image array must have shape (H, W, 3), got {rgb_image.shape}."
            )
        if np.issubdtype(rgb_image.dtype, np.floating):
            base_arr = np.clip(rgb_image.astype(np.float32), 0.0, 1.0)
        else:
            base_arr = np.clip(rgb_image.astype(np.float32) / 255.0, 0.0, 1.0)
    else:
        raise TypeError(
            f"rgb_image must be PIL.Image.Image or numpy.ndarray, got {type(rgb_image).__name__}."
        )

    heat = np.asarray(heatmap, dtype=np.float32)
    if heat.ndim != 2:
        raise ValueError(f"heatmap must be a 2D array, got shape {heat.shape}.")
    if heat.shape != base_arr.shape[:2]:
        raise ValueError(
            f"heatmap shape {heat.shape} must match rgb_image spatial dimensions "
            f"{base_arr.shape[:2]}."
        )
    if not bool(np.isfinite(heat).all()):
        raise ValueError("heatmap contains non-finite values.")

    clipped_heat = np.clip(heat, 0.0, 1.0)
    cmap = colormaps.get_cmap(colormap)
    colored = cmap(clipped_heat)[..., :3].astype(np.float32)

    blended = (1.0 - float(alpha)) * base_arr + float(alpha) * colored
    return np.clip(np.round(blended * 255.0), 0.0, 255.0).astype(np.uint8)


class GradCAM:
    """Reusable Grad-CAM explainer with safe per-call hook and gradient cleanup."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[Union[str, nn.Module]] = None,
    ) -> None:
        self.model = model
        self.target_layer_name, self.target_layer = resolve_target_conv_layer(
            model, target_layer=target_layer
        )

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def _infer_model_device(self) -> torch.device:
        for param in self.model.parameters():
            return param.device
        for buf in self.model.buffers():
            return buf.device
        return torch.device("cpu")

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> GradCAMResult:
        """Compute deterministic Grad-CAM heatmap for ``target_class`` (or top prediction).

        Leaves model weights, parameters' ``requires_grad`` flags, existing parameter
        ``.grad`` buffers, and active hook registries unchanged after completion.
        """
        validated = _validate_input_tensor(input_tensor)
        model_device = self._infer_model_device()

        was_training = self.model.training
        orig_requires_grad = {
            name: param.requires_grad for name, param in self.model.named_parameters()
        }

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _forward_hook(
            _module: nn.Module,
            _inputs: Tuple[torch.Tensor, ...],
            output: Any,
        ) -> None:
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    f"Target layer '{self.target_layer_name}' produced non-tensor output "
                    f"{type(output).__name__}."
                )
            activations.append(output.detach())

        def _backward_hook(
            _module: nn.Module,
            _grad_inputs: Tuple[Optional[torch.Tensor], ...],
            grad_outputs: Tuple[Optional[torch.Tensor], ...],
        ) -> None:
            if grad_outputs and grad_outputs[0] is not None:
                gradients.append(grad_outputs[0].detach())

        fwd_handle = self.target_layer.register_forward_hook(_forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(_backward_hook)

        try:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)

            x_work = validated.detach().to(device=model_device).clone().requires_grad_(True)
            logits = self.model(x_work)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise RuntimeError(
                    f"Expected model logits shape (1, num_classes), got {tuple(logits.shape)}."
                )

            num_classes = int(logits.shape[1])
            probs = torch.softmax(logits.detach(), dim=1)
            pred_class = int(probs.argmax(dim=1).item())
            resolved_target = _validate_target_class(target_class, num_classes)
            effective_target = pred_class if resolved_target is None else resolved_target

            if not activations:
                raise RuntimeError(
                    f"Target layer '{self.target_layer_name}' did not execute during forward pass."
                )

            target_logit = logits[0, effective_target]
            if not target_logit.requires_grad:
                raise RuntimeError(
                    f"Missing gradient graph for target layer '{self.target_layer_name}'; "
                    "cannot compute Grad-CAM."
                )

            target_logit.backward()

            if not gradients:
                raise RuntimeError(
                    f"No gradients captured at target layer '{self.target_layer_name}'."
                )

            act = activations[-1]
            grad = gradients[-1]
            if act.ndim != 4 or grad.ndim != 4 or act.shape != grad.shape:
                raise RuntimeError(
                    f"Incompatible 4D activation {tuple(act.shape)} and gradient "
                    f"{tuple(grad.shape)} shapes at '{self.target_layer_name}'."
                )
            if not bool(torch.isfinite(act).all()) or not bool(torch.isfinite(grad).all()):
                raise RuntimeError(
                    f"Non-finite activation or gradient encountered at '{self.target_layer_name}'."
                )

            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * act).sum(dim=1, keepdim=True)
            cam = torch.relu(cam)
            upsampled = F.interpolate(
                cam,
                size=(int(x_work.shape[2]), int(x_work.shape[3])),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

            heatmap, raw_max, is_zero = normalize_cam_heatmap(upsampled)

            return GradCAMResult(
                heatmap=heatmap,
                raw_cam_max=raw_max,
                is_zero_attribution=is_zero,
                predicted_class=pred_class,
                predicted_confidence=float(probs[0, pred_class].item()),
                target_class=effective_target,
                target_confidence=float(probs[0, effective_target].item()),
                target_logit=float(target_logit.detach().item()),
                logits=logits.detach()[0].cpu().numpy().astype(np.float32),
                probabilities=probs[0].cpu().numpy().astype(np.float32),
                target_layer_name=self.target_layer_name,
            )
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            for name, param in self.model.named_parameters():
                if name in orig_requires_grad:
                    param.requires_grad_(orig_requires_grad[name])
            self.model.train(was_training)


def build_default_gradcam(model: TrafficSignCNN) -> GradCAM:
    """Construct a Grad-CAM explainer targeting ``TrafficSignCNN.block3[3]``."""
    return GradCAM(model=model, target_layer=model.block3[3])


__all__ = [
    "GradCAM",
    "GradCAMResult",
    "build_default_gradcam",
    "create_gradcam_overlay",
    "normalize_cam_heatmap",
    "resolve_target_conv_layer",
]
