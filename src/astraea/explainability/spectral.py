from __future__ import annotations

import numpy as np


def compute_fft_magnitude(image_gray: np.ndarray) -> np.ndarray:
    """
    Compute 2D FFT magnitude spectrum (log-scaled) of a grayscale image.

    Deepfakes often exhibit artifacts in the frequency domain — particularly
    in the high-frequency region — that are invisible in the spatial domain.

    Args:
        image_gray: grayscale image (H, W)

    Returns:
        log-magnitude spectrum (H, W) shifted so DC is centered
    """
    f_transform = np.fft.fft2(image_gray.astype(np.float64))
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)
    log_magnitude = np.log1p(magnitude)
    # Normalize to [0, 1]
    lm_min, lm_max = log_magnitude.min(), log_magnitude.max()
    if lm_max - lm_min > 1e-8:
        log_magnitude = (log_magnitude - lm_min) / (lm_max - lm_min)
    return log_magnitude


def azimuthal_average(spectrum: np.ndarray) -> np.ndarray:
    """
    Compute azimuthal (radial) average of a 2D spectrum.

    Useful for comparing real vs fake power spectral density profiles.

    Args:
        spectrum: 2D magnitude spectrum (H, W)

    Returns:
        1D array of radially averaged values
    """
    h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    max_r = min(cy, cx)
    radial_mean = np.zeros(max_r)
    for i in range(max_r):
        mask = r == i
        if mask.any():
            radial_mean[i] = spectrum[mask].mean()
    return radial_mean


def spectral_analysis(image_gray: np.ndarray) -> dict:
    """
    Full spectral analysis of an image for forensic purposes.

    Returns:
        dict with 'magnitude_spectrum', 'azimuthal_profile', 'high_freq_energy_ratio'
    """
    spectrum = compute_fft_magnitude(image_gray)
    radial = azimuthal_average(spectrum)

    # High-frequency energy ratio (outer 25% of spectrum vs total)
    total_energy = radial.sum()
    high_freq_start = int(len(radial) * 0.75)
    high_freq_energy = radial[high_freq_start:].sum()
    hf_ratio = float(high_freq_energy / total_energy) if total_energy > 0 else 0.0

    return {
        "magnitude_spectrum": spectrum,
        "azimuthal_profile": radial,
        "high_freq_energy_ratio": hf_ratio,
    }
