"""Tests for late fusion module."""

import numpy as np
import pytest

from astraea.models.fusion.late_fusion import (
    FusionConfig,
    default_fusion_config,
    late_fusion,
    logit,
    sigmoid,
)


class TestLogitSigmoid:
    def test_logit_of_half(self):
        assert abs(logit(0.5)) < 1e-5

    def test_sigmoid_of_zero(self):
        assert abs(sigmoid(0.0) - 0.5) < 1e-5

    def test_round_trip(self):
        p = 0.8
        assert abs(sigmoid(logit(p)) - p) < 1e-5

    def test_logit_clamps_extremes(self):
        # Should not raise even for 0.0 or 1.0
        l0 = logit(0.0)
        l1 = logit(1.0)
        assert l0 < -10
        assert l1 > 10


class TestLateFusion:
    def test_empty_scores_returns_uncertain(self):
        config = FusionConfig()
        prob, pred, conf = late_fusion({}, config)
        assert prob == 0.5
        assert pred == "uncertain"
        assert conf == 0.0

    def test_single_high_score(self):
        config = FusionConfig(weights={"model_a": 1.0})
        prob, pred, conf = late_fusion({"model_a": 0.95}, config)
        assert prob > 0.7
        assert pred == "manipulated"

    def test_single_low_score(self):
        config = FusionConfig(weights={"model_a": 1.0})
        prob, pred, conf = late_fusion({"model_a": 0.05}, config)
        assert prob < 0.3
        assert pred == "authentic"

    def test_uncertain_range(self):
        config = FusionConfig(
            weights={"a": 1.0},
            threshold_uncertain_low=0.3,
            threshold_uncertain_high=0.7,
        )
        prob, pred, conf = late_fusion({"a": 0.5}, config)
        assert pred == "uncertain"

    def test_multiple_models_fusion(self):
        config = FusionConfig(weights={"a": 1.0, "b": 1.0, "c": 1.0})
        scores = {"a": 0.9, "b": 0.85, "c": 0.8}
        prob, pred, _ = late_fusion(scores, config)
        assert pred == "manipulated"
        assert prob > 0.7

    def test_conflicting_scores(self):
        config = FusionConfig(weights={"a": 1.0, "b": 1.0})
        scores = {"a": 0.9, "b": 0.1}
        prob, pred, _ = late_fusion(scores, config)
        # With equal weights, should be near 0.5
        assert 0.3 <= prob <= 0.7

    def test_unregistered_model_gets_weight_one(self):
        config = FusionConfig(weights={"a": 2.0})
        scores = {"a": 0.9, "unknown_model": 0.9}
        prob, _, _ = late_fusion(scores, config)
        assert prob > 0.7  # both high → still high


class TestDefaultFusionConfig:
    def test_has_all_expected_models(self):
        config = default_fusion_config()
        expected = [
            "xception_v1", "efficientnet_b4_v1", "temporal_v1",
            "lfcc_lcnn_v1", "ecapa_tdnn_v1", "ela_v1",
            "jpeg_ghost_v1", "noise_v1",
        ]
        for name in expected:
            assert name in config.weights

    def test_weights_are_positive(self):
        config = default_fusion_config()
        for w in config.weights.values():
            assert w > 0

    def test_thresholds_are_ordered(self):
        config = default_fusion_config()
        assert config.threshold_uncertain_low < config.threshold_uncertain_high
