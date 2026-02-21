"""Tests for calibration module."""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from astraea.models.fusion.calibration import (
    CalibrationParams,
    calibrate,
    expected_calibration_error,
    isotonic_fit,
    isotonic_transform,
    load_calibration,
    platt_scaling_fit,
    platt_scaling_transform,
    save_calibration,
    temperature_scaling_fit,
    temperature_scaling_transform,
)


@pytest.fixture
def synth_logits_labels():
    """Synthetic logits and labels for calibration tests."""
    np.random.seed(42)
    n = 500
    labels = np.random.randint(0, 2, size=n)
    logits = labels * 2.0 - 1.0 + np.random.randn(n) * 0.5
    return logits, labels


class TestPlattScaling:
    def test_fit_returns_params(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = platt_scaling_fit(logits, labels)
        assert params.method == "platt"
        assert "coef" in params.params
        assert "intercept" in params.params

    def test_transform_output_range(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = platt_scaling_fit(logits, labels)
        probs = platt_scaling_transform(logits, params)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)

    def test_platt_improves_calibration(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        probs_raw = 1.0 / (1.0 + np.exp(-logits))
        ece_raw = expected_calibration_error(probs_raw, labels)

        params = platt_scaling_fit(logits, labels)
        probs_cal = platt_scaling_transform(logits, params)
        ece_cal = expected_calibration_error(probs_cal, labels)
        # Calibrated ECE should be no worse than raw (with good data)
        assert ece_cal <= ece_raw + 0.05  # small tolerance


class TestIsotonicCalibration:
    def test_fit_returns_params(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        scores = 1.0 / (1.0 + np.exp(-logits))
        params = isotonic_fit(scores, labels)
        assert params.method == "isotonic"

    def test_transform_output_range(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        scores = 1.0 / (1.0 + np.exp(-logits))
        params = isotonic_fit(scores, labels)
        probs = isotonic_transform(scores, params)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


class TestTemperatureScaling:
    def test_fit_returns_params(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = temperature_scaling_fit(logits, labels)
        assert params.method == "temperature"
        assert params.params["temperature"] > 0

    def test_transform_output_range(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = temperature_scaling_fit(logits, labels)
        probs = temperature_scaling_transform(logits, params)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


class TestCalibrateDispatch:
    def test_dispatch_platt(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = platt_scaling_fit(logits, labels)
        probs = calibrate(logits, params)
        assert probs.shape == logits.shape

    def test_dispatch_isotonic(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        scores = 1.0 / (1.0 + np.exp(-logits))
        params = isotonic_fit(scores, labels)
        probs = calibrate(scores, params)
        assert probs.shape == scores.shape

    def test_dispatch_temperature(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = temperature_scaling_fit(logits, labels)
        probs = calibrate(logits, params)
        assert probs.shape == logits.shape

    def test_unknown_method_raises(self, synth_logits_labels):
        logits, _ = synth_logits_labels
        bad = CalibrationParams(method="unknown", params={})
        with pytest.raises(ValueError, match="Unknown calibration method"):
            calibrate(logits, bad)


class TestECE:
    def test_perfect_calibration(self):
        probs = np.array([0.0, 0.5, 1.0])
        labels = np.array([0, 0, 1])
        ece = expected_calibration_error(probs, labels)
        assert ece < 0.5  # Not perfectly 0 due to binning

    def test_worst_calibration(self):
        probs = np.ones(100)
        labels = np.zeros(100)
        ece = expected_calibration_error(probs, labels)
        assert ece > 0.5

    def test_ece_bounds(self):
        np.random.seed(0)
        probs = np.random.rand(200)
        labels = np.random.randint(0, 2, size=200)
        ece = expected_calibration_error(probs, labels)
        assert 0.0 <= ece <= 1.0


class TestSaveLoadCalibration:
    def test_round_trip(self, synth_logits_labels):
        logits, labels = synth_logits_labels
        params = platt_scaling_fit(logits, labels)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_cal.pkl"
            save_calibration(params, path)
            loaded = load_calibration(path)
            assert loaded.method == params.method
            assert loaded.params == params.params
