from __future__ import annotations

import numpy as np
import pandas as pd


def hampel_filter(values: np.ndarray, window_size: int = 11, n_sigmas: float = 3.0) -> np.ndarray:
    """Replace local outliers with local median using Hampel filter."""
    if values.size < window_size or window_size < 3:
        return values

    k = window_size // 2
    output = values.astype(float).copy()
    scale = 1.4826

    for idx in range(k, len(values) - k):
        window = values[idx - k : idx + k + 1]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        threshold = n_sigmas * scale * mad
        if mad > 0 and abs(values[idx] - median) > threshold:
            output[idx] = median

    return output


def robust_zscore_mask(values: np.ndarray, sigma_threshold: float = 6.0) -> np.ndarray:
    """Return mask of values considered outliers by robust z-score."""
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad <= 1e-12:
        # Mostly flat series: MAD vanishes but isolated spikes (e.g. 0,0,0,100,0) must still flag.
        ptp = float(np.ptp(values))
        if ptp <= 1e-12:
            return np.zeros_like(values, dtype=bool)
        scale = ptp / (2.0 * max(sigma_threshold, 1e-9))
        return np.abs(values - median) > sigma_threshold * scale
    z = 0.6745 * (values - median) / mad
    return np.abs(z) > sigma_threshold


def reject_outliers_dataframe(
    df: pd.DataFrame,
    columns: list[str],
    sigma_threshold: float,
) -> tuple[pd.DataFrame, int]:
    """Replace outliers with NaN for each listed column."""
    cleaned = df.copy()
    total_outliers = 0

    for column in columns:
        values = cleaned[column].to_numpy(dtype=float).copy()
        mask = robust_zscore_mask(values, sigma_threshold=sigma_threshold)
        total_outliers += int(mask.sum())
        values[mask] = np.nan
        cleaned[column] = values

    return cleaned, total_outliers
