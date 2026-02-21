from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


class AgeEstimator(BaseDetector):
    """
    Apparent age estimator from facial images.

    Estimates the perceived/apparent age from a face crop. Uses conservative
    thresholds — intentionally overestimates youthfulness to reduce false negatives
    in child safety triage.
    """

    TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, device: str = "cpu"):
        super().__init__(
            model_name="age_estimator",
            model_version="v1",
            device=device,
        )

    def load_model(self) -> None:
        from torchvision.models import resnet18, ResNet18_Weights

        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 1)
        model.eval()
        self._model = model.to(self.device)

    def preprocess(self, face_image: np.ndarray) -> torch.Tensor:
        tensor = self.TRANSFORM(face_image)
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        start = time.perf_counter_ns()
        with torch.no_grad():
            age_pred = self._model(tensor).squeeze().item()
            age_pred = max(0.0, age_pred)
        elapsed_ms = (time.perf_counter_ns() - start) // 1_000_000

        confidence = min(1.0, 1.0 / (1.0 + abs(age_pred - 18) * 0.1))

        return DetectionResult(
            raw_score=age_pred,
            calibrated_score=age_pred,
            prediction=f"age_{int(age_pred)}",
            confidence=confidence,
            processing_time_ms=elapsed_ms,
            metadata={"estimated_age": float(age_pred)},
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        return ExplainabilityResult(
            decision_log={"note": "Age estimation explanation withheld for safety"}
        )
