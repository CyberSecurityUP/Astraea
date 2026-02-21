from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        s = x.mean(dim=2)
        s = self.fc(s).unsqueeze(2)
        return x * s


class Res2Block(nn.Module):
    """Multi-scale feature extraction block (Res2Net-style)."""

    def __init__(self, channels: int, kernel_size: int = 3, scale: int = 4, dilation: int = 1):
        super().__init__()
        self.scale = scale
        width = channels // scale
        self.convs = nn.ModuleList([
            nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=dilation * (kernel_size - 1) // 2)
            for _ in range(scale - 1)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(scale - 1)])
        self.se = SEBlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        width = x.shape[1] // self.scale
        splits = torch.split(x, width, dim=1)
        outputs = [splits[0]]
        for i in range(1, self.scale):
            sp = splits[i] + outputs[-1] if i > 1 else splits[i]
            outputs.append(F.relu(self.bns[i-1](self.convs[i-1](sp))))
        out = torch.cat(outputs, dim=1)
        return self.se(out) + x


class ECAPATDNN(nn.Module):
    """ECAPA-TDNN architecture for anti-spoofing."""

    def __init__(self, input_dim: int = 80, channels: int = 512, num_classes: int = 1):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv1d(input_dim, channels, 5, padding=2),
            nn.BatchNorm1d(channels), nn.ReLU(),
        )
        self.layer2 = Res2Block(channels, dilation=2)
        self.layer3 = Res2Block(channels, dilation=3)
        self.layer4 = Res2Block(channels, dilation=4)
        self.conv = nn.Conv1d(channels * 3, channels, 1)
        # Attentive stat pooling
        self.attention = nn.Sequential(
            nn.Conv1d(channels, 128, 1), nn.ReLU(),
            nn.Conv1d(128, channels, 1), nn.Softmax(dim=2),
        )
        self.bn = nn.BatchNorm1d(channels * 2)
        self.fc = nn.Linear(channels * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim, T)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x = self.conv(torch.cat([x2, x3, x4], dim=1))

        # Attentive stat pooling
        attn = self.attention(x)
        mean = (attn * x).sum(dim=2)
        std = torch.sqrt(((attn * (x ** 2)).sum(dim=2) - mean ** 2).clamp(min=1e-8))
        x = self.bn(torch.cat([mean, std], dim=1))
        return self.fc(x).squeeze(-1)


class ECAPATDNNDetector(BaseDetector):
    """Audio anti-spoofing using ECAPA-TDNN."""

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="ecapa_tdnn_v1", model_version="v1", device=device)

    def load_model(self) -> None:
        self._model = ECAPATDNN(input_dim=80, channels=512, num_classes=1).to(self.device)
        self._model.eval()

    def preprocess(self, audio: np.ndarray, sr: int = 16000) -> torch.Tensor:
        import librosa
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=80, n_fft=512, hop_length=160)
        log_mel = np.log(mel + 1e-8)
        tensor = torch.FloatTensor(log_mel).unsqueeze(0)  # (1, 80, T)
        return tensor.to(self.device)

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        start = time.perf_counter_ns()
        with torch.no_grad():
            logit = self._model(tensor).squeeze()
            score = torch.sigmoid(logit).item()
        elapsed = (time.perf_counter_ns() - start) // 1_000_000
        pred = "manipulated" if score >= 0.5 else "authentic"
        conf = score if score >= 0.5 else 1.0 - score
        return DetectionResult(
            raw_score=score, calibrated_score=score, prediction=pred,
            confidence=conf, processing_time_ms=elapsed,
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        return ExplainabilityResult(decision_log={"method": "ecapa_tdnn"})
