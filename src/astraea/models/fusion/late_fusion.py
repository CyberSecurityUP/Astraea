from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FusionConfig:
    weights: dict[str, float] = field(default_factory=dict)
    bias: float = 0.0
    threshold_manipulated: float = 0.5
    threshold_uncertain_low: float = 0.3
    threshold_uncertain_high: float = 0.7


def logit(p: float, eps: float = 1e-7) -> float:
    """Safe logit transform."""
    p = np.clip(p, eps, 1 - eps)
    return float(np.log(p / (1 - p)))


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def late_fusion(
    scores: dict[str, float],
    config: FusionConfig,
) -> tuple[float, str, float]:
    """
    Weighted late fusion of calibrated scores.

    Args:
        scores: dict mapping model_name -> calibrated probability
        config: fusion configuration with weights

    Returns:
        (fused_probability, prediction, confidence)
    """
    if not scores:
        return 0.5, "uncertain", 0.0

    weighted_logit_sum = config.bias
    total_weight = 0.0

    for model_name, score in scores.items():
        weight = config.weights.get(model_name, 1.0)
        weighted_logit_sum += weight * logit(score)
        total_weight += weight

    if total_weight > 0:
        weighted_logit_sum /= total_weight

    fused_prob = sigmoid(weighted_logit_sum)

    if fused_prob >= config.threshold_uncertain_high:
        prediction = "manipulated"
        confidence = fused_prob
    elif fused_prob <= config.threshold_uncertain_low:
        prediction = "authentic"
        confidence = 1.0 - fused_prob
    else:
        prediction = "uncertain"
        confidence = 1.0 - 2.0 * abs(fused_prob - 0.5)

    return fused_prob, prediction, confidence


def default_fusion_config() -> FusionConfig:
    """Default fusion weights for all modalities."""
    return FusionConfig(
        weights={
            "xception_v1": 0.8,
            "efficientnet_b4_v1": 1.0,
            "temporal_v1": 0.9,
            "lfcc_lcnn_v1": 0.7,
            "ecapa_tdnn_v1": 0.9,
            "ela_v1": 0.3,
            "jpeg_ghost_v1": 0.3,
            "noise_v1": 0.2,
        },
        bias=0.0,
        threshold_manipulated=0.5,
        threshold_uncertain_low=0.3,
        threshold_uncertain_high=0.7,
    )
