"""Cross-domain / out-of-distribution (OOD) evaluation protocol.

Tests that evaluate generalization across domains:
- Train domain vs. unseen manipulation types
- Audio anti-spoofing across recording conditions
- Fusion behavior when individual models disagree

These tests use synthetic data to validate the evaluation protocol itself.
Real OOD evaluation requires actual held-out datasets.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from astraea.models.fusion.calibration import expected_calibration_error
from astraea.models.fusion.late_fusion import FusionConfig, late_fusion


def simulate_detector_scores(
    n: int, in_domain_auc: float, ood_degradation: float, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate detector scores for in-domain and OOD scenarios.

    Returns:
        (in_domain_scores, in_domain_labels, ood_scores, ood_labels)
    """
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, 2, n)

    # In-domain: well-separated scores
    separation = 2.0 * in_domain_auc
    in_scores = labels * separation + rng.randn(n) * 0.5
    in_scores = 1.0 / (1.0 + np.exp(-in_scores))

    # OOD: degraded separation
    ood_sep = separation * (1 - ood_degradation)
    ood_scores = labels * ood_sep + rng.randn(n) * 0.8
    ood_scores = 1.0 / (1.0 + np.exp(-ood_scores))

    return in_scores, labels, ood_scores, labels.copy()


class TestOODProtocol:
    """Validate the cross-domain evaluation protocol."""

    def test_in_domain_higher_auc_than_ood(self):
        """In-domain performance should be better than OOD."""
        in_scores, in_labels, ood_scores, ood_labels = simulate_detector_scores(
            n=1000, in_domain_auc=0.9, ood_degradation=0.4,
        )
        in_auc = roc_auc_score(in_labels, in_scores)
        ood_auc = roc_auc_score(ood_labels, ood_scores)
        assert in_auc > ood_auc, f"In-domain AUC ({in_auc:.3f}) should exceed OOD AUC ({ood_auc:.3f})"

    def test_ood_degradation_proportional(self):
        """More degradation should produce lower OOD AUC."""
        _, _, ood_30, labels = simulate_detector_scores(1000, 0.9, 0.3)
        _, _, ood_60, _ = simulate_detector_scores(1000, 0.9, 0.6)
        auc_30 = roc_auc_score(labels, ood_30)
        auc_60 = roc_auc_score(labels, ood_60)
        assert auc_30 > auc_60, "Higher degradation should yield lower AUC"

    def test_ece_may_increase_ood(self):
        """Calibration error can increase out-of-domain."""
        in_scores, labels, ood_scores, ood_labels = simulate_detector_scores(
            1000, 0.9, 0.5,
        )
        ece_in = expected_calibration_error(in_scores, labels)
        ece_ood = expected_calibration_error(ood_scores, ood_labels)
        # Not a hard requirement, but ECE often increases OOD
        # We just verify both are valid floats in [0, 1]
        assert 0 <= ece_in <= 1
        assert 0 <= ece_ood <= 1


class TestFusionUnderDomainShift:
    """Test fusion behavior when models have different OOD robustness."""

    def test_fusion_with_mixed_quality(self):
        """Fusion should benefit from mixing robust and non-robust models."""
        rng = np.random.RandomState(42)
        n = 500
        labels = rng.randint(0, 2, n)

        # Model A: good in-domain, poor OOD
        a_scores = labels * 0.5 + rng.randn(n) * 0.8
        a_scores = 1.0 / (1.0 + np.exp(-a_scores))

        # Model B: moderate everywhere (more robust)
        b_scores = labels * 1.5 + rng.randn(n) * 0.5
        b_scores = 1.0 / (1.0 + np.exp(-b_scores))

        auc_a = roc_auc_score(labels, a_scores)
        auc_b = roc_auc_score(labels, b_scores)

        # Fusion
        config = FusionConfig(weights={"a": 1.0, "b": 1.0})
        fused = []
        for i in range(n):
            p, _, _ = late_fusion({"a": float(a_scores[i]), "b": float(b_scores[i])}, config)
            fused.append(p)
        auc_fused = roc_auc_score(labels, fused)

        # Fusion should be at least as good as the worst individual model
        assert auc_fused >= min(auc_a, auc_b) - 0.05

    def test_weighted_fusion_prefers_robust_model(self):
        """Higher weight on the robust model should improve OOD performance."""
        rng = np.random.RandomState(42)
        n = 500
        labels = rng.randint(0, 2, n)

        weak_scores = labels * 0.3 + rng.randn(n) * 1.0
        weak_scores = 1.0 / (1.0 + np.exp(-weak_scores))

        strong_scores = labels * 2.0 + rng.randn(n) * 0.4
        strong_scores = 1.0 / (1.0 + np.exp(-strong_scores))

        # Equal weights
        config_equal = FusionConfig(weights={"weak": 1.0, "strong": 1.0})
        fused_equal = []
        for i in range(n):
            p, _, _ = late_fusion(
                {"weak": float(weak_scores[i]), "strong": float(strong_scores[i])},
                config_equal,
            )
            fused_equal.append(p)

        # Weighted toward strong
        config_weighted = FusionConfig(weights={"weak": 0.3, "strong": 2.0})
        fused_weighted = []
        for i in range(n):
            p, _, _ = late_fusion(
                {"weak": float(weak_scores[i]), "strong": float(strong_scores[i])},
                config_weighted,
            )
            fused_weighted.append(p)

        auc_equal = roc_auc_score(labels, fused_equal)
        auc_weighted = roc_auc_score(labels, fused_weighted)

        # Weighting toward the strong model should help (or be similar)
        assert auc_weighted >= auc_equal - 0.03


class TestGeneralizationMetrics:
    """Protocol for measuring cross-domain generalization gap."""

    def test_generalization_gap_computation(self):
        """Compute and validate generalization gap metric."""
        in_scores, labels, ood_scores, ood_labels = simulate_detector_scores(
            1000, 0.95, 0.3,
        )
        in_auc = roc_auc_score(labels, in_scores)
        ood_auc = roc_auc_score(ood_labels, ood_scores)
        gap = in_auc - ood_auc
        assert gap >= 0, "Generalization gap should be non-negative for synthetic data"
        assert gap < 0.5, "Gap should be moderate for 30% degradation"

    def test_multiple_domain_shifts(self):
        """Evaluate across several OOD degradation levels."""
        degradations = [0.1, 0.2, 0.3, 0.5, 0.7]
        aucs = []
        for deg in degradations:
            _, _, ood_scores, ood_labels = simulate_detector_scores(1000, 0.95, deg)
            auc = roc_auc_score(ood_labels, ood_scores)
            aucs.append(auc)

        # AUCs should generally decrease with more degradation
        for i in range(len(aucs) - 1):
            assert aucs[i] >= aucs[i + 1] - 0.05, (
                f"AUC should decrease with degradation: {aucs}"
            )
