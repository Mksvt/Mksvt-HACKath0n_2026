from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.preprocessing.filters import estimate_sample_rate_hz, lowpass_filter
from src.preprocessing.outlier_rejection import hampel_filter, reject_outliers_dataframe


@dataclass(slots=True)
class ImuCalibrationSummary:
    imu_id: int
    sample_rate_hz: float
    gyro_bias_x: float
    gyro_bias_y: float
    gyro_bias_z: float
    acc_bias_x: float
    acc_bias_y: float
    acc_bias_z: float
    stationary_fraction: float
    outlier_count: int


def _enforce_min_stationary_duration(mask: np.ndarray, min_samples: int) -> np.ndarray:
    if mask.size == 0:
        return mask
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


def detect_stationary_samples(
    acc_xyz: np.ndarray,
    gyr_xyz: np.ndarray,
    gravity: float,
    acc_threshold: float,
    gyro_threshold: float,
    min_samples: int,
) -> np.ndarray:
    """Detect stationary points based on accel and gyro norms."""
    acc_norm = np.linalg.norm(acc_xyz, axis=1)
    gyr_norm = np.linalg.norm(gyr_xyz, axis=1)

    acc_ok = np.abs(acc_norm - gravity) < acc_threshold
    gyro_ok = gyr_norm < gyro_threshold
    raw = acc_ok & gyro_ok
    return _enforce_min_stationary_duration(raw, min_samples=min_samples)


def _estimate_biases(initial_window: pd.DataFrame, gravity: float) -> tuple[np.ndarray, np.ndarray]:
    if initial_window.empty:
        return np.zeros(3), np.zeros(3)

    gyro_bias = initial_window[["gyr_x", "gyr_y", "gyr_z"]].mean().to_numpy(dtype=float)
    acc_mean = initial_window[["acc_x", "acc_y", "acc_z"]].mean().to_numpy(dtype=float)
    acc_norm = np.linalg.norm(acc_mean)
    if acc_norm < 1e-6:
        return gyro_bias, np.zeros(3)

    expected_gravity_vector = acc_mean / acc_norm * gravity
    acc_bias = acc_mean - expected_gravity_vector
    return gyro_bias, acc_bias


def calibrate_single_imu(stream: pd.DataFrame, cfg: AppConfig) -> tuple[pd.DataFrame, ImuCalibrationSummary]:
    """Calibrate one IMU stream (bias estimation, denoising, outlier rejection)."""
    stream = stream.sort_values("timestamp").reset_index(drop=True).copy()
    imu_id = int(stream["imu_id"].iloc[0])

    working, outlier_count = reject_outliers_dataframe(
        stream,
        columns=["gyr_x", "gyr_y", "gyr_z"],
        sigma_threshold=cfg.filters.outlier_sigma,
    )

    for axis in ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]:
        values = working[axis].to_numpy(dtype=float)
        values = hampel_filter(values, window_size=cfg.filters.hampel_window, n_sigmas=3.0)
        working[axis] = pd.Series(values).interpolate(limit_direction="both")

    timestamps = working["timestamp"].to_numpy(dtype=float)
    sample_rate = estimate_sample_rate_hz(timestamps)
    if sample_rate <= 0.0:
        raise ValueError(f"IMU {imu_id}: sample rate could not be estimated")

    for axis in ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]:
        working[axis] = lowpass_filter(
            working[axis].to_numpy(dtype=float),
            sample_rate_hz=sample_rate,
            cutoff_hz=cfg.filters.imu_lowpass_hz,
            order=cfg.filters.butterworth_order,
        )

    start_ts = float(working["timestamp"].iloc[0])
    align_end = start_ts + cfg.stationary.initial_alignment_s
    initial_window = working.loc[working["timestamp"] <= align_end]
    gyro_bias, acc_bias = _estimate_biases(initial_window, gravity=cfg.navigation.gravity_mps2)

    working["gyr_x"] -= gyro_bias[0]
    working["gyr_y"] -= gyro_bias[1]
    working["gyr_z"] -= gyro_bias[2]
    working["acc_x"] -= acc_bias[0]
    working["acc_y"] -= acc_bias[1]
    working["acc_z"] -= acc_bias[2]

    min_samples = max(1, int(round(cfg.stationary.min_duration_s * sample_rate)))

    stationary = detect_stationary_samples(
        working[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float),
        working[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(dtype=float),
        gravity=cfg.navigation.gravity_mps2,
        acc_threshold=cfg.stationary.accel_norm_threshold_mps2,
        gyro_threshold=cfg.stationary.gyro_norm_threshold_rps,
        min_samples=min_samples,
    )

    working["acc_norm"] = np.linalg.norm(
        working[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float), axis=1
    )
    working["gyr_norm"] = np.linalg.norm(
        working[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(dtype=float), axis=1
    )
    working["is_stationary"] = stationary

    summary = ImuCalibrationSummary(
        imu_id=imu_id,
        sample_rate_hz=sample_rate,
        gyro_bias_x=float(gyro_bias[0]),
        gyro_bias_y=float(gyro_bias[1]),
        gyro_bias_z=float(gyro_bias[2]),
        acc_bias_x=float(acc_bias[0]),
        acc_bias_y=float(acc_bias[1]),
        acc_bias_z=float(acc_bias[2]),
        stationary_fraction=float(stationary.mean()) if len(stationary) else 0.0,
        outlier_count=outlier_count,
    )
    return working, summary


def calibrate_all_imus(imu_df: pd.DataFrame, cfg: AppConfig) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Calibrate each IMU stream independently."""
    calibrated: list[pd.DataFrame] = []
    summaries: list[ImuCalibrationSummary] = []

    for imu_id, stream in imu_df.groupby("imu_id"):
        if len(stream) < 100:
            continue
        calibrated_stream, summary = calibrate_single_imu(stream.copy(), cfg)
        calibrated.append(calibrated_stream)
        summaries.append(summary)

    if not calibrated:
        raise ValueError("No IMU streams survived calibration")

    summary_df = pd.DataFrame([asdict(summary) for summary in summaries])
    return calibrated, summary_df
