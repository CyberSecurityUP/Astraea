from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


def compute_jpeg_ghost(
    image: np.ndarray, qualities: list[int] | None = None
) -> tuple[np.ndarray, int]:
    """
    Detect double JPEG compression artifacts.

    Re-saves image at multiple quality levels and finds the quality
    that produces the minimum difference (indicates original quality).
    """
    if qualities is None:
        qualities = list(range(50, 100, 5))

    min_diff = float("inf")
    best_quality = qualities[0]
    ghost_map = np.zeros_like(image, dtype=np.float32)

    for q in qualities:
        _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, q])
        resaved = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        diff = cv2.absdiff(image, resaved).astype(np.float32)
        mean_diff = diff.mean()
        if mean_diff < min_diff:
            min_diff = mean_diff
            best_quality = q
            ghost_map = diff

    if ghost_map.max() > 0:
        ghost_map = ghost_map / ghost_map.max()
    return ghost_map, best_quality


class JPEGGhostDetector(BaseDetector):
    """Forensic detector for double JPEG compression artifacts."""

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="jpeg_ghost_v1", model_version="v1", device=device)

    def load_model(self) -> None:
        self._model = True  # Heuristic, no trained model needed

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image).float()

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        start = time.perf_counter_ns()
        image = tensor.numpy().astype(np.uint8)
        ghost_map, best_q = compute_jpeg_ghost(image)

        # Heuristic: high variance in ghost map suggests manipulation
        variance = float(ghost_map.var())
        score = min(1.0, variance * 10)  # scale to [0, 1]
        elapsed = (time.perf_counter_ns() - start) // 1_000_000

        pred = "manipulated" if score >= 0.5 else "authentic"
        return DetectionResult(
            raw_score=score, calibrated_score=score, prediction=pred,
            confidence=abs(score - 0.5) * 2, processing_time_ms=elapsed,
            metadata={"estimated_original_quality": best_q},
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        image = tensor.numpy().astype(np.uint8)
        ghost_map, _ = compute_jpeg_ghost(image)
        gray_ghost = cv2.cvtColor((ghost_map * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) if ghost_map.ndim == 3 else ghost_map
        return ExplainabilityResult(
            heatmap=gray_ghost.astype(np.float32) / 255.0,
            decision_log={"method": "jpeg_ghost"},
        )
