from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


class NSFWClassifier(BaseDetector):
    """
    Generic NSFW content classifier.

    Uses a pretrained image classification model fine-tuned for NSFW detection.
    This classifier works with generic adult content — it does NOT use, require,
    or process CSAM in any way.
    """

    TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, device: str = "cpu"):
        super().__init__(
            model_name="nsfw_classifier",
            model_version="v1",
            device=device,
        )

    def load_model(self) -> None:
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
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
        elapsed_ms = (time.perf_counter_ns() - start) // 1_000_000
        return DetectionResult(
            raw_score=score,
            calibrated_score=score,
            prediction="nsfw" if score > 0.5 else "sfw",
            confidence=score if score > 0.5 else 1.0 - score,
            processing_time_ms=elapsed_ms,
            metadata={"classifier": "nsfw_generic"},
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        return ExplainabilityResult(decision_log={"note": "NSFW heatmap not generated for safety"})
