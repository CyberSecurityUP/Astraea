"""Tests for base detector and model registry."""

import numpy as np
import pytest
import torch

from astraea.models.base import BaseDetector, DetectionResult, ExplainabilityResult
from astraea.models.registry import ModelRegistry


# ---------------------------------------------------------------------------
# Concrete stub detector for testing
# ---------------------------------------------------------------------------

class StubDetector(BaseDetector):
    def load_model(self) -> None:
        self._model = torch.nn.Linear(1, 1)

    def preprocess(self, data):
        return torch.FloatTensor([data])

    def predict(self, tensor: torch.Tensor) -> DetectionResult:
        self.ensure_loaded()
        return DetectionResult(raw_score=0.7, prediction="manipulated", confidence=0.7)

    def explain(self, tensor: torch.Tensor) -> ExplainabilityResult:
        return ExplainabilityResult(decision_log={"stub": True})


# ---------------------------------------------------------------------------
# DetectionResult / ExplainabilityResult
# ---------------------------------------------------------------------------

class TestDetectionResult:
    def test_defaults(self):
        r = DetectionResult(raw_score=0.5)
        assert r.calibrated_score == 0.0
        assert r.prediction == "uncertain"
        assert r.metadata == {}

    def test_custom_fields(self):
        r = DetectionResult(raw_score=0.9, prediction="manipulated", confidence=0.9)
        assert r.prediction == "manipulated"
        assert r.confidence == 0.9


class TestExplainabilityResult:
    def test_defaults(self):
        r = ExplainabilityResult()
        assert r.heatmap is None
        assert r.spectral_map is None
        assert r.decision_log == {}

    def test_with_heatmap(self):
        hm = np.zeros((8, 8))
        r = ExplainabilityResult(heatmap=hm)
        assert r.heatmap is not None


# ---------------------------------------------------------------------------
# BaseDetector
# ---------------------------------------------------------------------------

class TestBaseDetector:
    def test_ensure_loaded(self):
        d = StubDetector("stub", "v1")
        assert d._model is None
        d.ensure_loaded()
        assert d._model is not None

    def test_predict(self):
        d = StubDetector("stub", "v1")
        t = d.preprocess(1.0)
        result = d.predict(t)
        assert result.raw_score == 0.7
        assert result.prediction == "manipulated"

    def test_explain(self):
        d = StubDetector("stub", "v1")
        result = d.explain(torch.zeros(1))
        assert result.decision_log["stub"] is True


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------

class TestModelRegistry:
    def test_register_and_list(self):
        reg = ModelRegistry()
        reg.register("test_stub", StubDetector, model_name="s", model_version="v1")
        assert "test_stub" in reg.list_models()

    def test_get_creates_instance(self):
        reg = ModelRegistry()
        reg.register("test_stub2", StubDetector, model_name="s", model_version="v1")
        instance = reg.get("test_stub2")
        assert isinstance(instance, StubDetector)
        assert instance._model is not None  # ensure_loaded called

    def test_get_returns_same_instance(self):
        reg = ModelRegistry()
        reg.register("test_stub3", StubDetector, model_name="s", model_version="v1")
        a = reg.get("test_stub3")
        b = reg.get("test_stub3")
        assert a is b

    def test_get_unknown_raises(self):
        reg = ModelRegistry()
        with pytest.raises(KeyError, match="not registered"):
            reg.get("nonexistent")
