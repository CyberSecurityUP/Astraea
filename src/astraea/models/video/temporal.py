from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TemporalHead(nn.Module):
    """BiLSTM temporal consistency head over frame embeddings."""

    def __init__(self, embed_dim: int = 1792, hidden_dim: int = 256):
        super().__init__()
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        output, _ = self.lstm(x)
        pooled = output.mean(dim=1)  # average over time
        return self.classifier(pooled).squeeze(-1)


class TemporalDetector(BaseDetector):
    """Video deepfake detector: EfficientNet-B4 backbone + BiLSTM temporal head."""

    FRAME_TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="temporal_v1", model_version="v1", device=device)
        self._backbone = None
        self._temporal_head = None

    def load_model(self) -> None:
        import timm

        backbone = timm.create_model("efficientnet_b4", pretrained=True, num_classes=0)
        backbone.eval()
        self._backbone = backbone.to(self.device)
        self._temporal_head = TemporalHead(embed_dim=1792).to(self.device)
        self._temporal_head.eval()
        self._model = self._temporal_head

    def preprocess(self, frames: list[np.ndarray]) -> torch.Tensor:
        tensors = [self.FRAME_TRANSFORM(f) for f in frames]
        return torch.stack(tensors).to(self.device)  # (N, C, H, W)

    def _extract_embeddings(self, frames_tensor: torch.Tensor) -> torch.Tensor:
        self.ensure_loaded()
        with torch.no_grad():
            embeddings = self._backbone(frames_tensor)  # (N, embed_dim)
        return embeddings.unsqueeze(0)  # (1, N, embed_dim)

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        start = time.perf_counter_ns()
        embeddings = self._extract_embeddings(tensor)
        with torch.no_grad():
            logit = self._temporal_head(embeddings).squeeze()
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
            metadata={"num_frames": tensor.shape[0]},
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        # Per-frame scores as explanation
        self.ensure_loaded()
        per_frame = []
        with torch.no_grad():
            for i in range(tensor.shape[0]):
                emb = self._backbone(tensor[i:i+1]).unsqueeze(0)
                s = torch.sigmoid(self._temporal_head(emb)).item()
                per_frame.append(s)
        return ExplainabilityResult(
            decision_log={"per_frame_scores": per_frame, "method": "temporal_per_frame"}
        )
