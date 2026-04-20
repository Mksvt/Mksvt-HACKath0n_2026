from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt  # type: ignore[import-untyped]


def estimate_sample_rate_hz(timestamps: np.ndarray) -> float:
    """Estimate sample rate from timestamp differences."""
    if timestamps.size < 2:
        return 0.0
    dt = np.diff(timestamps)
    dt = dt[dt > 0.0]
    if dt.size == 0:
        return 0.0
    return float(1.0 / np.median(dt))


def _interpolate_nans(values: np.ndarray) -> np.ndarray:
    indices = np.arange(values.size)
    mask = np.isfinite(values)
    if mask.sum() < 2:
        return np.zeros_like(values)
    output = values.copy()
    output[~mask] = np.interp(indices[~mask], indices[mask], values[mask])
    return output


def lowpass_filter(
    values: np.ndarray,
    sample_rate_hz: float,
    cutoff_hz: float,
    order: int = 2,
) -> np.ndarray:
    """Apply Butterworth low-pass filtering with safe fallback for short vectors."""
    if values.size < max(8, 3 * order):
        return values
    if sample_rate_hz <= 0.0:
        return values

    nyquist = 0.5 * sample_rate_hz
    normalized_cutoff = cutoff_hz / nyquist
    if normalized_cutoff >= 1.0:
        return values
    if normalized_cutoff <= 0.0:
        return values

    prepared = _interpolate_nans(values.astype(float))
    b_coeff, a_coeff = butter(order, normalized_cutoff, btype="low", analog=False)
    return filtfilt(b_coeff, a_coeff, prepared)


def exponential_smoothing(values: np.ndarray, alpha: float) -> np.ndarray:
    """Apply first-order IIR smoothing."""
    if values.size == 0:
        return values
    output = values.astype(float).copy()
    for idx in range(1, len(output)):
        output[idx] = alpha * output[idx] + (1.0 - alpha) * output[idx - 1]
    return output
