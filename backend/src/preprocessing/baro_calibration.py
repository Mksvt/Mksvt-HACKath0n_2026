from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.preprocessing.filters import estimate_sample_rate_hz, exponential_smoothing, lowpass_filter
from src.preprocessing.outlier_rejection import reject_outliers_dataframe


@dataclass(slots=True)
class BaroCalibrationSummary:
    baro_id: int
    sample_rate_hz: float
    altitude_offset_m: float
    outlier_count: int


def pressure_to_altitude_m(pressure_pa: np.ndarray, sea_level_pressure_pa: float) -> np.ndarray:
    """Convert pressure to altitude using ISA barometric approximation."""
    pressure = np.maximum(pressure_pa, 1.0)
    return 44330.0 * (1.0 - (pressure / sea_level_pressure_pa) ** 0.190263)


def calibrate_single_barometer(stream: pd.DataFrame, cfg: AppConfig) -> tuple[pd.DataFrame, BaroCalibrationSummary]:
    """Calibrate one barometer stream and output stable relative altitude."""
    stream = stream.sort_values("timestamp").reset_index(drop=True).copy()
    baro_id = int(stream["baro_id"].iloc[0])

    cleaned, outlier_count = reject_outliers_dataframe(
        stream,
        columns=["pressure_pa", "altitude_m", "temperature_c"],
        sigma_threshold=cfg.filters.outlier_sigma,
    )

    if cleaned["altitude_m"].isna().all():
        cleaned["altitude_m"] = pressure_to_altitude_m(
            cleaned["pressure_pa"].to_numpy(dtype=float),
            sea_level_pressure_pa=cfg.baro_fusion.sea_level_pressure_pa,
        )

    cleaned["altitude_m"] = cleaned["altitude_m"].interpolate(limit_direction="both")
    cleaned["temperature_c"] = cleaned["temperature_c"].interpolate(limit_direction="both")
    cleaned["pressure_pa"] = cleaned["pressure_pa"].interpolate(limit_direction="both")

    sample_rate = estimate_sample_rate_hz(cleaned["timestamp"].to_numpy(dtype=float))
    if sample_rate <= 0.0:
        raise ValueError(f"BARO {baro_id}: sample rate could not be estimated")

    filtered = lowpass_filter(
        cleaned["altitude_m"].to_numpy(dtype=float),
        sample_rate_hz=sample_rate,
        cutoff_hz=cfg.filters.baro_lowpass_hz,
        order=cfg.filters.butterworth_order,
    )
    filtered = exponential_smoothing(filtered, alpha=cfg.baro_fusion.smoothing_alpha)
    cleaned["altitude_m"] = filtered

    start_ts = float(cleaned["timestamp"].iloc[0])
    align_end = start_ts + cfg.stationary.initial_alignment_s
    base_window = cleaned.loc[cleaned["timestamp"] <= align_end, "altitude_m"]
    base_alt = float(base_window.mean()) if not base_window.empty else float(cleaned["altitude_m"].iloc[0])
    cleaned["altitude_m"] = cleaned["altitude_m"] - base_alt

    rolling_std_series = cleaned["altitude_m"].rolling(
        window=max(3, int(round(sample_rate))), min_periods=3
    ).std()
    rolling_std_series = rolling_std_series.interpolate(limit_direction="both").fillna(0.5)
    rolling_std = rolling_std_series.to_numpy(dtype=float)
    cleaned["altitude_var"] = np.maximum(rolling_std**2, 1e-3)

    summary = BaroCalibrationSummary(
        baro_id=baro_id,
        sample_rate_hz=sample_rate,
        altitude_offset_m=base_alt,
        outlier_count=outlier_count,
    )
    return cleaned, summary


def calibrate_all_barometers(baro_df: pd.DataFrame, cfg: AppConfig) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Calibrate each barometer stream independently."""
    calibrated: list[pd.DataFrame] = []
    summaries: list[BaroCalibrationSummary] = []

    for baro_id, stream in baro_df.groupby("baro_id"):
        if len(stream) < 10:
            continue
        calibrated_stream, summary = calibrate_single_barometer(stream.copy(), cfg)
        calibrated.append(calibrated_stream)
        summaries.append(summary)

    if not calibrated:
        raise ValueError("No BARO streams survived calibration")

    summary_df = pd.DataFrame([asdict(summary) for summary in summaries])
    return calibrated, summary_df
