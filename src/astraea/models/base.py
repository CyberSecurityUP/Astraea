from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class DetectionResult:
    raw_score: float
    calibrated_score: float = 0.0
    prediction: str = "uncertain"  # authentic | manipulated | uncertain
    confidence: float = 0.0
    processing_time_ms: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class ExplainabilityResult:
    heatmap: np.ndarray | None = None
    spectral_map: np.ndarray | None = None
    decision_log: dict = field(default_factory=dict)


class BaseDetector(ABC):
    def __init__(self, model_name: str, model_version: str, device: str = "cpu"):
        self.model_name = model_name
        self.model_version = model_version
        self.device = torch.device(device)
        self._model: torch.nn.Module | None = None

    @abstractmethod
    def load_model(self) -> None: ...

    @abstractmethod
    def preprocess(self, data: Any) -> torch.Tensor: ...

    @abstractmethod
    def predict(self, tensor: torch.Tensor) -> DetectionResult: ...

    @abstractmethod
    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult: ...

    def ensure_loaded(self) -> None:
        if self._model is None:
            self.load_model()
