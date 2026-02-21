from __future__ import annotations

import io
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


def compute_ela(image: np.ndarray, quality: int = 90) -> np.ndarray:
    """Compute Error Level Analysis by re-saving at given quality and comparing."""
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    resaved = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    ela = cv2.absdiff(image, resaved).astype(np.float32)
    ela = ela / ela.max() if ela.max() > 0 else ela
    return ela


class ELACnn(nn.Module):
    """Simple CNN classifier for ELA maps."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(-1)


class ELADetector(BaseDetector):
    """Forensic detector using Error Level Analysis."""

    TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="ela_v1", model_version="v1", device=device)

    def load_model(self) -> None:
        self._model = ELACnn().to(self.device)
        self._model.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        ela_map = compute_ela(image)
        ela_uint8 = (ela_map * 255).astype(np.uint8)
        tensor = self.TRANSFORM(ela_uint8)
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        start = time.perf_counter_ns()
        with torch.no_grad():
            score = torch.sigmoid(self._model(tensor)).item()
        elapsed = (time.perf_counter_ns() - start) // 1_000_000
        pred = "manipulated" if score >= 0.5 else "authentic"
        return DetectionResult(
            raw_score=score, calibrated_score=score, prediction=pred,
            confidence=abs(score - 0.5) * 2, processing_time_ms=elapsed,
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        return ExplainabilityResult(decision_log={"method": "ela"})
