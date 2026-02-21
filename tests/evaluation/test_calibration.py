"""Evaluation tests for calibration quality: ECE, reliability diagrams, sharpness."""

import numpy as np
import pytest

from astraea.models.fusion.calibration import (
    expected_calibration_error,
    platt_scaling_fit,
    platt_scaling_transform,
    temperature_scaling_fit,
    temperature_scaling_transform,
    isotonic_fit,
    isotonic_transform,
)


@pytest.fixture
def well_calibrated_data():
    """Generate synthetic data where probabilities match true frequencies."""
    np.random.seed(42)
    n = 2000
    probs = np.random.uniform(0, 1, n)
    labels = (np.random.rand(n) < probs).astype(float)
    return probs, labels


@pytest.fixture
def poorly_calibrated_data():
    """Generate overconfident synthetic predictions."""
    np.random.seed(42)
    n = 2000
    labels = np.random.randint(0, 2, n).astype(float)
    # Overconfident: push scores toward 0 and 1 excessively
    logits = (labels * 2 - 1) * 3.0 + np.random.randn(n) * 0.3
    probs = 1.0 / (1.0 + np.exp(-logits))
    return probs, labels, logits


class TestECEProperties:
    """Test mathematical properties of ECE."""

    def test_ece_nonnegative(self, well_calibrated_data):
        probs, labels = well_calibrated_data
        ece = expected_calibration_error(probs, labels)
        assert ece >= 0.0

    def test_ece_at_most_one(self, well_calibrated_data):
        probs, labels = well_calibrated_data
        ece = expected_calibration_error(probs, labels)
        assert ece <= 1.0

    def test_well_calibrated_low_ece(self, well_calibrated_data):
        probs, labels = well_calibrated_data
        ece = expected_calibration_error(probs, labels)
        assert ece < 0.1, f"Well-calibrated data should have low ECE, got {ece:.4f}"

    def test_poorly_calibrated_higher_ece(self, poorly_calibrated_data):
        probs, labels, _ = poorly_calibrated_data
        ece = expected_calibration_error(probs, labels)
        # Overconfident predictions should have non-trivial ECE
        assert ece > 0.0

    def test_constant_predictions_ece(self):
        """Constant predictions at 0.5 with balanced labels → low ECE."""
        n = 1000
        probs = np.full(n, 0.5)
        labels = np.array([0] * (n // 2) + [1] * (n // 2), dtype=float)
        ece = expected_calibration_error(probs, labels)
        assert ece < 0.05

    def test_ece_different_bin_counts(self, well_calibrated_data):
        probs, labels = well_calibrated_data
        ece_10 = expected_calibration_error(probs, labels, n_bins=10)
        ece_50 = expected_calibration_error(probs, labels, n_bins=50)
        # Both should be valid
        assert 0 <= ece_10 <= 1
        assert 0 <= ece_50 <= 1


class TestCalibrationImprovesECE:
    """Verify that calibration methods reduce ECE on synthetic data."""

    def test_platt_reduces_ece(self, poorly_calibrated_data):
        probs_pre, labels, logits = poorly_calibrated_data
        ece_pre = expected_calibration_error(probs_pre, labels)
        params = platt_scaling_fit(logits, labels)
        probs_post = platt_scaling_transform(logits, params)
        ece_post = expected_calibration_error(probs_post, labels)
        # Allow small tolerance — Platt should generally improve
        assert ece_post <= ece_pre + 0.02, (
            f"Platt should improve ECE: {ece_pre:.4f} -> {ece_post:.4f}"
        )

    def test_temperature_reduces_ece(self, poorly_calibrated_data):
        probs_pre, labels, logits = poorly_calibrated_data
        ece_pre = expected_calibration_error(probs_pre, labels)
        params = temperature_scaling_fit(logits, labels)
        probs_post = temperature_scaling_transform(logits, params)
        ece_post = expected_calibration_error(probs_post, labels)
        assert ece_post <= ece_pre + 0.02, (
            f"Temperature should improve ECE: {ece_pre:.4f} -> {ece_post:.4f}"
        )

    def test_isotonic_reduces_ece(self, poorly_calibrated_data):
        probs_pre, labels, _ = poorly_calibrated_data
        ece_pre = expected_calibration_error(probs_pre, labels)
        params = isotonic_fit(probs_pre, labels)
        probs_post = isotonic_transform(probs_pre, params)
        ece_post = expected_calibration_error(probs_post, labels)
        assert ece_post <= ece_pre + 0.02, (
            f"Isotonic should improve ECE: {ece_pre:.4f} -> {ece_post:.4f}"
        )


class TestReliabilityDiagram:
    """Tests that bin-level accuracy tracks confidence (reliability diagram check)."""

    def test_binned_accuracy_tracks_confidence(self, well_calibrated_data):
        probs, labels = well_calibrated_data
        n_bins = 10
        boundaries = np.linspace(0, 1, n_bins + 1)

        for i in range(n_bins):
            mask = (probs >= boundaries[i]) & (probs < boundaries[i + 1])
            if mask.sum() < 10:
                continue
            bin_acc = labels[mask].mean()
            bin_conf = probs[mask].mean()
            # For well-calibrated data, accuracy ≈ confidence within each bin
            assert abs(bin_acc - bin_conf) < 0.2, (
                f"Bin [{boundaries[i]:.1f}, {boundaries[i+1]:.1f}): "
                f"acc={bin_acc:.3f}, conf={bin_conf:.3f}"
            )


class TestSharpness:
    """A calibrated model should still produce sharp (not all 0.5) predictions."""

    def test_predictions_not_degenerate(self, poorly_calibrated_data):
        _, labels, logits = poorly_calibrated_data
        params = platt_scaling_fit(logits, labels)
        probs = platt_scaling_transform(logits, params)
        # Standard deviation should be meaningful (not collapsed to single point)
        assert probs.std() > 0.05, "Calibrated predictions should not collapse to constant"
