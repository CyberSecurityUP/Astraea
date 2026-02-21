from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


def estimate_noise_variance(image: np.ndarray, patch_size: int = 8) -> np.ndarray:
    """
    Estimate local noise variance across image patches.

    Manipulated regions often have different noise profiles than authentic regions.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    gray = gray.astype(np.float64)
    h, w = gray.shape
    rows = h // patch_size
    cols = w // patch_size
    variance_map = np.zeros((rows, cols))

    for i in range(rows):
        for j in range(cols):
            patch = gray[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
            variance_map[i, j] = patch.var()

    if variance_map.max() > 0:
        variance_map = variance_map / variance_map.max()
    return variance_map


class NoiseAnalysisDetector(BaseDetector):
    """Forensic detector based on noise inconsistency analysis."""

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="noise_v1", model_version="v1", device=device)

    def load_model(self) -> None:
        self._model = True  # Heuristic-based

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image).float()

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        start = time.perf_counter_ns()
        image = tensor.numpy().astype(np.uint8)
        variance_map = estimate_noise_variance(image)

        # Inconsistency metric: std of local variances
        # High std suggests regions with different noise levels (manipulation)
        inconsistency = float(variance_map.std())
        score = min(1.0, inconsistency * 5)
        elapsed = (time.perf_counter_ns() - start) // 1_000_000

        pred = "manipulated" if score >= 0.5 else "authentic"
        return DetectionResult(
            raw_score=score, calibrated_score=score, prediction=pred,
            confidence=abs(score - 0.5) * 2, processing_time_ms=elapsed,
            metadata={"noise_inconsistency": inconsistency},
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        image = tensor.numpy().astype(np.uint8)
        vmap = estimate_noise_variance(image)
        return ExplainabilityResult(
            heatmap=vmap, decision_log={"method": "noise_variance"}
        )
