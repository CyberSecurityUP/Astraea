"""Tests for forensic analysis modules: ELA, JPEG ghost, noise analysis."""

import numpy as np
import pytest


class TestELA:
    def test_compute_ela(self):
        from astraea.models.forensic.ela import compute_ela
        # compute_ela expects a numpy array (BGR, cv2 format)
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        ela_map = compute_ela(img, quality=90)
        assert isinstance(ela_map, np.ndarray)
        assert ela_map.shape[:2] == (64, 64)

    def test_ela_output_normalized(self):
        from astraea.models.forensic.ela import compute_ela
        img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        ela_map = compute_ela(img)
        # Should be normalized to [0, 1] as float32
        assert ela_map.max() <= 1.0
        assert ela_map.min() >= 0.0


class TestJPEGGhost:
    def test_compute_jpeg_ghost(self):
        from astraea.models.forensic.jpeg_ghost import compute_jpeg_ghost
        # compute_jpeg_ghost expects numpy array (BGR), returns (ghost_map, best_quality)
        img = np.full((64, 64, 3), 200, dtype=np.uint8)
        ghost_map, best_q = compute_jpeg_ghost(img)
        assert isinstance(ghost_map, np.ndarray)
        assert ghost_map.shape[:2] == (64, 64)
        assert isinstance(best_q, int)

    def test_ghost_map_normalized(self):
        from astraea.models.forensic.jpeg_ghost import compute_jpeg_ghost
        img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        ghost_map, _ = compute_jpeg_ghost(img)
        assert ghost_map.max() <= 1.0
        assert ghost_map.min() >= 0.0


class TestNoiseAnalysis:
    def test_estimate_noise_variance(self):
        from astraea.models.forensic.noise import estimate_noise_variance
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        variance_map = estimate_noise_variance(arr)
        assert isinstance(variance_map, np.ndarray)
        assert variance_map.ndim == 2
        # Should be normalized to [0, 1]
        assert variance_map.max() <= 1.0
        assert variance_map.min() >= 0.0

    def test_clean_image_lower_noise(self):
        from astraea.models.forensic.noise import estimate_noise_variance
        clean = np.full((64, 64, 3), 128, dtype=np.uint8)
        noisy = clean.copy()
        noisy = (noisy.astype(np.float32) + np.random.randn(*noisy.shape) * 50).clip(0, 255).astype(np.uint8)
        v_clean = estimate_noise_variance(clean)
        v_noisy = estimate_noise_variance(noisy)
        # Noisy image should have higher variance values on average
        assert v_noisy.mean() > v_clean.mean()

    def test_grayscale_input(self):
        from astraea.models.forensic.noise import estimate_noise_variance
        gray = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        variance_map = estimate_noise_variance(gray)
        assert isinstance(variance_map, np.ndarray)
        assert variance_map.ndim == 2
