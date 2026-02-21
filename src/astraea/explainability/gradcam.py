from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNN-based detectors.
    Generates heatmaps showing which regions most influenced the prediction.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._gradients: torch.Tensor | None = None
        self._activations: torch.Tensor | None = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: int = 0) -> np.ndarray:
        """
        Generate GradCAM heatmap.

        Args:
            input_tensor: preprocessed input (B, C, H, W)
            target_class: class index for gradient computation

        Returns:
            heatmap as numpy array (H, W) normalized to [0, 1]
        """
        self.model.eval()
        output = self.model(input_tensor)

        self.model.zero_grad()
        if output.dim() == 1:
            target = output[target_class]
        else:
            target = output[0, target_class] if output.shape[-1] > 1 else output[0, 0]
        target.backward(retain_graph=True)

        if self._gradients is None or self._activations is None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))

        weights = self._gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


def overlay_heatmap(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    """
    Overlay GradCAM heatmap on original image.

    Args:
        image: original image (H, W, 3) in uint8
        heatmap: GradCAM heatmap (H, W) in [0, 1]
        alpha: blending factor

    Returns:
        overlayed image (H, W, 3) in uint8
    """
    import cv2

    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_colored = cv2.applyColorMap(
        (heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    overlayed = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    return overlayed
