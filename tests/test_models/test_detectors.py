"""Tests for individual detection models — smoke tests on CPU with random data."""

import numpy as np
import pytest
import torch

from astraea.models.base import DetectionResult


# ---------------------------------------------------------------------------
# Image detectors
# ---------------------------------------------------------------------------

class TestXceptionDetector:
    def test_load_and_predict(self):
        from astraea.models.image.xception import XceptionDetector
        d = XceptionDetector(device="cpu")
        d.load_model()
        # XceptionNet expects (1, 3, 299, 299)
        tensor = torch.randn(1, 3, 299, 299)
        result = d.predict(tensor)
        assert isinstance(result, DetectionResult)
        assert 0.0 <= result.raw_score <= 1.0
        assert result.prediction in ("authentic", "manipulated")

    def test_explain_returns_heatmap(self):
        from astraea.models.image.xception import XceptionDetector
        d = XceptionDetector(device="cpu")
        d.load_model()
        tensor = torch.randn(1, 3, 299, 299)
        expl = d.explain(tensor)
        assert expl.heatmap is not None or expl.decision_log is not None


class TestEfficientNetDetector:
    def test_load_and_predict(self):
        from astraea.models.image.efficientnet import EfficientNetDetector
        d = EfficientNetDetector(device="cpu")
        d.load_model()
        tensor = torch.randn(1, 3, 380, 380)
        result = d.predict(tensor)
        assert isinstance(result, DetectionResult)
        assert 0.0 <= result.raw_score <= 1.0

    def test_explain(self):
        from astraea.models.image.efficientnet import EfficientNetDetector
        d = EfficientNetDetector(device="cpu")
        d.load_model()
        tensor = torch.randn(1, 3, 380, 380)
        expl = d.explain(tensor)
        assert expl.heatmap is not None or expl.decision_log is not None


# ---------------------------------------------------------------------------
# Audio detectors
# ---------------------------------------------------------------------------

class TestLFCCLCNNDetector:
    def test_load_and_predict(self):
        from astraea.models.audio.lfcc_lcnn import LFCCLCNNDetector
        d = LFCCLCNNDetector(device="cpu")
        d.load_model()
        # LFCC features: (1, 1, freq_bins, time_frames)
        tensor = torch.randn(1, 1, 20, 200)
        result = d.predict(tensor)
        assert isinstance(result, DetectionResult)
        assert 0.0 <= result.raw_score <= 1.0


class TestECAPATDNNDetector:
    def test_load_and_predict(self):
        from astraea.models.audio.ecapa_tdnn import ECAPATDNNDetector
        d = ECAPATDNNDetector(device="cpu")
        d.load_model()
        # Log-mel: (1, 80, T)
        tensor = torch.randn(1, 80, 200)
        result = d.predict(tensor)
        assert isinstance(result, DetectionResult)
        assert 0.0 <= result.raw_score <= 1.0


# ---------------------------------------------------------------------------
# Forensic detectors
# ---------------------------------------------------------------------------

class TestELADetector:
    def test_load_and_predict(self):
        from astraea.models.forensic.ela import ELADetector
        d = ELADetector(device="cpu")
        d.load_model()
        # ELA CNN expects (1, 3, 256, 256)
        tensor = torch.randn(1, 3, 256, 256)
        result = d.predict(tensor)
        assert isinstance(result, DetectionResult)
        assert 0.0 <= result.raw_score <= 1.0


class TestTemporalDetector:
    def test_load_and_predict(self):
        from astraea.models.video.temporal import TemporalDetector
        d = TemporalDetector(device="cpu")
        d.load_model()
        # Batch of frame sequences: (1, num_frames, 3, 380, 380)
        tensor = torch.randn(1, 8, 3, 380, 380)
        result = d.predict(tensor)
        assert isinstance(result, DetectionResult)
        assert 0.0 <= result.raw_score <= 1.0
