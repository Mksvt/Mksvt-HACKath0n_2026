from __future__ import annotations

import numpy as np


def _enforce_min_duration(mask: np.ndarray, min_samples: int) -> np.ndarray:
    output = np.zeros_like(mask, dtype=bool)
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        if not value and start is not None:
            if idx - start >= min_samples:
                output[start:idx] = True
            start = None
    if start is not None and len(mask) - start >= min_samples:
        output[start:] = True
    return output


def detect_stationary_from_fused(
    acc_norm: np.ndarray,
    gyr_norm: np.ndarray,
    gravity: float,
    acc_threshold: float,
    gyro_threshold: float,
    min_samples: int,
) -> np.ndarray:
    """Stationary detector for fused IMU stream."""
    raw = (np.abs(acc_norm - gravity) < acc_threshold) & (gyr_norm < gyro_threshold)
    return _enforce_min_duration(raw, min_samples=min_samples)


def apply_zupt(velocity: np.ndarray, gain: float) -> np.ndarray:
    """Zero-velocity update with configurable gain (1.0 = hard reset to zero)."""
    gain = min(max(gain, 0.0), 1.0)
    return velocity * (1.0 - gain)


def apply_zaru(gyro_bias: np.ndarray, gyro_measurement: np.ndarray, gain: float) -> np.ndarray:
    """Zero-angular-rate update for gyro bias adaptation during static windows."""
    gain = min(max(gain, 0.0), 1.0)
    return (1.0 - gain) * gyro_bias + gain * gyro_measurement
