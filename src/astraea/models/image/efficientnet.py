from __future__ import annotations

import time

import numpy as np
import timm
import torch
from torchvision import transforms

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class EfficientNetDetector(BaseDetector):
    """Advanced deepfake detector using EfficientNet-B4 (DFDC winner architecture)."""

    TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="efficientnet_b4_v1", model_version="v1", device=device)

    def load_model(self) -> None:
        model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=1)
        model.eval()
        self._model = model.to(self.device)

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        tensor = self.TRANSFORM(image)
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        start = time.perf_counter_ns()
        with torch.no_grad():
            logit = self._model(tensor).squeeze()
            score = torch.sigmoid(logit).item()
        elapsed = (time.perf_counter_ns() - start) // 1_000_000
        if score >= 0.7:
            pred, conf = "manipulated", score
        elif score <= 0.3:
            pred, conf = "authentic", 1.0 - score
        else:
            pred, conf = "uncertain", 1.0 - 2 * abs(score - 0.5)
        return DetectionResult(
            raw_score=score, calibrated_score=score, prediction=pred,
            confidence=conf, processing_time_ms=elapsed,
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        self.ensure_loaded()
        from astraea.explainability.gradcam import GradCAM
        # Last conv layer in EfficientNet-B4
        target_layer = self._model.conv_head
        cam = GradCAM(self._model, target_layer)
        heatmap = cam.generate(tensor)
        return ExplainabilityResult(heatmap=heatmap, decision_log={"method": "gradcam_efficientnet"})
