"""Robustness evaluation: detection models under 15+ image degradation transforms.

This module applies realistic degradation transforms (compression, blur, noise,
rescaling, social-media re-upload simulations) to test inputs and measures how
model scores change. A robust detector should maintain consistent predictions
across moderate degradations.
"""

import io

import numpy as np
import pytest
from PIL import Image, ImageFilter, ImageEnhance

# ---------------------------------------------------------------------------
# Degradation transforms
# ---------------------------------------------------------------------------


def jpeg_compress(img: Image.Image, quality: int = 30) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def gaussian_blur(img: Image.Image, radius: int = 3) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def resize_down_up(img: Image.Image, factor: float = 0.5) -> Image.Image:
    w, h = img.size
    small = img.resize((int(w * factor), int(h * factor)), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def add_gaussian_noise(img: Image.Image, std: float = 15.0) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    noise = np.random.randn(*arr.shape) * std
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def salt_pepper_noise(img: Image.Image, amount: float = 0.02) -> Image.Image:
    arr = np.array(img).copy()
    total = arr.size
    n_salt = int(total * amount / 2)
    coords_salt = tuple(np.random.randint(0, max(1, d), n_salt) for d in arr.shape)
    coords_pepper = tuple(np.random.randint(0, max(1, d), n_salt) for d in arr.shape)
    arr[coords_salt] = 255
    arr[coords_pepper] = 0
    return Image.fromarray(arr)


def adjust_brightness(img: Image.Image, factor: float = 0.7) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)


def adjust_contrast(img: Image.Image, factor: float = 0.7) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)


def adjust_saturation(img: Image.Image, factor: float = 0.5) -> Image.Image:
    return ImageEnhance.Color(img).enhance(factor)


def horizontal_flip(img: Image.Image) -> Image.Image:
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def rotate_small(img: Image.Image, degrees: int = 5) -> Image.Image:
    return img.rotate(degrees, fillcolor=(0, 0, 0))


def crop_center(img: Image.Image, ratio: float = 0.9) -> Image.Image:
    w, h = img.size
    nw, nh = int(w * ratio), int(h * ratio)
    left, top = (w - nw) // 2, (h - nh) // 2
    return img.crop((left, top, left + nw, top + nh)).resize((w, h))


def double_jpeg(img: Image.Image, q1: int = 50, q2: int = 70) -> Image.Image:
    """Simulate double JPEG compression (social media re-upload)."""
    return jpeg_compress(jpeg_compress(img, q1), q2)


def gamma_correction(img: Image.Image, gamma: float = 1.5) -> Image.Image:
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.power(arr, gamma)
    return Image.fromarray((arr * 255).astype(np.uint8))


def sharpen(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.SHARPEN)


def median_filter(img: Image.Image, size: int = 3) -> Image.Image:
    return img.filter(ImageFilter.MedianFilter(size=size))


# Collect all transforms with descriptive names
ALL_TRANSFORMS: list[tuple[str, callable]] = [
    ("jpeg_q30", lambda img: jpeg_compress(img, 30)),
    ("jpeg_q10", lambda img: jpeg_compress(img, 10)),
    ("gaussian_blur_r2", lambda img: gaussian_blur(img, 2)),
    ("gaussian_blur_r5", lambda img: gaussian_blur(img, 5)),
    ("resize_50pct", lambda img: resize_down_up(img, 0.5)),
    ("resize_25pct", lambda img: resize_down_up(img, 0.25)),
    ("gaussian_noise_10", lambda img: add_gaussian_noise(img, 10)),
    ("gaussian_noise_25", lambda img: add_gaussian_noise(img, 25)),
    ("salt_pepper", salt_pepper_noise),
    ("brightness_down", lambda img: adjust_brightness(img, 0.6)),
    ("contrast_down", lambda img: adjust_contrast(img, 0.6)),
    ("saturation_down", lambda img: adjust_saturation(img, 0.4)),
    ("horizontal_flip", horizontal_flip),
    ("rotate_5deg", lambda img: rotate_small(img, 5)),
    ("crop_90pct", lambda img: crop_center(img, 0.9)),
    ("double_jpeg", double_jpeg),
    ("gamma_1.5", lambda img: gamma_correction(img, 1.5)),
    ("sharpen", sharpen),
    ("median_filter", median_filter),
]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def test_image():
    """A deterministic 299×299 synthetic test image."""
    np.random.seed(123)
    arr = np.random.randint(0, 256, (299, 299, 3), dtype=np.uint8)
    return Image.fromarray(arr)


class TestTransformsApplicable:
    """Ensure each degradation transform runs without error."""

    @pytest.mark.parametrize("name,transform", ALL_TRANSFORMS, ids=[t[0] for t in ALL_TRANSFORMS])
    def test_transform_returns_image(self, test_image, name, transform):
        result = transform(test_image)
        assert isinstance(result, Image.Image)
        # Should still be RGB
        assert result.mode == "RGB"

    @pytest.mark.parametrize("name,transform", ALL_TRANSFORMS, ids=[t[0] for t in ALL_TRANSFORMS])
    def test_transform_preserves_approximate_size(self, test_image, name, transform):
        result = transform(test_image)
        w, h = result.size
        orig_w, orig_h = test_image.size
        # Allow some variance for crop/resize transforms
        assert w >= orig_w * 0.2
        assert h >= orig_h * 0.2


class TestRobustnessMetrics:
    """Test that we can compute score deltas under degradation."""

    def test_score_delta_is_bounded(self, test_image):
        """A mock scorer should produce bounded score differences."""
        # Simple deterministic 'scorer' based on mean pixel value
        def mock_score(img: Image.Image) -> float:
            return np.array(img).mean() / 255.0

        base_score = mock_score(test_image)
        for name, transform in ALL_TRANSFORMS:
            degraded = transform(test_image)
            deg_score = mock_score(degraded)
            delta = abs(deg_score - base_score)
            assert delta < 1.0, f"Score delta too large for {name}: {delta}"

    def test_all_transforms_defined(self):
        assert len(ALL_TRANSFORMS) >= 15, "Should have at least 15 degradation transforms"
