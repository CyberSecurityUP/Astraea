from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult


class MaxFeatureMap(nn.Module):
    """Max-Feature-Map activation (splits channels in half, takes element-wise max)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        return torch.max(x[:, :c//2], x[:, c//2:])


class LightCNN(nn.Module):
    """Light CNN for audio anti-spoofing with Max-Feature-Map activations."""

    def __init__(self, input_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 64, 5, padding=2), MaxFeatureMap(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 96, 3, padding=1), MaxFeatureMap(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(48, 128, 3, padding=1), MaxFeatureMap(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 64, 3, padding=1), MaxFeatureMap(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x).squeeze(-1)


def extract_lfcc(audio: np.ndarray, sr: int = 16000, n_lfcc: int = 60) -> np.ndarray:
    """Extract Linear Frequency Cepstral Coefficients."""
    import librosa

    S = np.abs(librosa.stft(audio, n_fft=512, hop_length=160))
    n_filters = 128
    fmin, fmax = 0, sr // 2
    freqs = np.linspace(fmin, fmax, n_filters + 2)
    filterbank = np.zeros((n_filters, S.shape[0]))
    for i in range(n_filters):
        low, center, high = freqs[i], freqs[i + 1], freqs[i + 2]
        freq_bins = np.linspace(0, sr // 2, S.shape[0])
        for j, f in enumerate(freq_bins):
            if low <= f <= center:
                filterbank[i, j] = (f - low) / (center - low + 1e-8)
            elif center < f <= high:
                filterbank[i, j] = (high - f) / (high - center + 1e-8)
    filtered = filterbank @ S
    log_filtered = np.log(filtered + 1e-8)
    from scipy.fft import dct
    lfcc = dct(log_filtered, type=2, axis=0, norm="ortho")[:n_lfcc]
    return lfcc


class LFCCLCNNDetector(BaseDetector):
    """Audio anti-spoofing: LFCC features + Light CNN (ASVspoof 2019 baseline)."""

    def __init__(self, device: str = "cpu"):
        super().__init__(model_name="lfcc_lcnn_v1", model_version="v1", device=device)

    def load_model(self) -> None:
        self._model = LightCNN(input_channels=1).to(self.device)
        self._model.eval()

    def preprocess(self, audio: np.ndarray, sr: int = 16000) -> torch.Tensor:
        lfcc = extract_lfcc(audio, sr)  # (n_lfcc, time)
        tensor = torch.FloatTensor(lfcc).unsqueeze(0).unsqueeze(0)  # (1, 1, freq, time)
        return tensor.to(self.device)

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        start = time.perf_counter_ns()
        with torch.no_grad():
            logit = self._model(tensor).squeeze()
            score = torch.sigmoid(logit).item()
        elapsed = (time.perf_counter_ns() - start) // 1_000_000
        if score >= 0.5:
            pred, conf = "manipulated", score
        else:
            pred, conf = "authentic", 1.0 - score
        return DetectionResult(
            raw_score=score, calibrated_score=score, prediction=pred,
            confidence=conf, processing_time_ms=elapsed,
        )

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        return ExplainabilityResult(decision_log={"method": "lfcc_lcnn", "note": "Audio models use spectral features"})
