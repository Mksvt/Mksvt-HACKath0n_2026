from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.navigation.attitude import (
    correct_attitude_with_accel,
    initialize_attitude_from_accel,
    integrate_quaternion,
    rotate_body_to_nav,
    rotate_nav_to_body,
)
from src.navigation.ekf import VerticalEkf
from src.navigation.gravity import gravity_vector_nav
from src.navigation.zupt import apply_zaru, apply_zupt, detect_stationary_from_fused


@dataclass(slots=True)
class NavigationResult:
    trajectory: pd.DataFrame
    state_history: pd.DataFrame
    summary: dict[str, float]


def _merge_baro_to_imu_timeline(imu_df: pd.DataFrame, baro_df: pd.DataFrame) -> pd.DataFrame:
    if np.array_equal(
        imu_df["timestamp"].to_numpy(dtype=float),
        baro_df["timestamp"].to_numpy(dtype=float),
    ):
        merged = imu_df.copy()
        merged = merged.join(
            baro_df[["z_baro_m", "z_baro_var", "z_confidence", "baro_disagreement_m"]]
        )
        return merged

    merged = pd.merge_asof(
        imu_df.sort_values("timestamp"),
        baro_df[["timestamp", "z_baro_m", "z_baro_var", "z_confidence", "baro_disagreement_m"]].sort_values(
            "timestamp"
        ),
        on="timestamp",
        direction="nearest",
    )
    return merged


def run_navigation(fused_imu: pd.DataFrame, fused_baro: pd.DataFrame, cfg: AppConfig) -> NavigationResult:
    """Run strapdown INS with ZUPT/ZARU and mandatory barometric Z correction."""
    if fused_imu.empty:
        raise ValueError("Fused IMU stream is empty")
    if fused_baro.empty:
        raise ValueError("Fused BARO stream is empty")

    merged = _merge_baro_to_imu_timeline(fused_imu, fused_baro)
    if merged["z_baro_m"].notna().sum() == 0:
        raise ValueError("BARO fusion produced no valid altitude updates")

    timestamps = merged["timestamp"].to_numpy(dtype=float)
    acc_body = merged[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float)
    gyr_body = merged[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(dtype=float)

    dt = np.diff(timestamps, prepend=timestamps[0])
    dt[0] = np.median(dt[1:]) if len(dt) > 1 else 1.0 / cfg.timestamp.resample_hz
    dt = np.clip(dt, 1e-4, 0.5)

    sample_rate = float(1.0 / np.median(dt[1:])) if len(dt) > 1 else cfg.timestamp.resample_hz
    min_samples_static = max(1, int(round(cfg.stationary.min_duration_s * sample_rate)))
    stationary_mask = detect_stationary_from_fused(
        acc_norm=merged["acc_norm"].to_numpy(dtype=float),
        gyr_norm=merged["gyr_norm"].to_numpy(dtype=float),
        gravity=cfg.navigation.gravity_mps2,
        acc_threshold=cfg.stationary.accel_norm_threshold_mps2,
        gyro_threshold=cfg.stationary.gyro_norm_threshold_rps,
        min_samples=min_samples_static,
    )

    q = initialize_attitude_from_accel(acc_body[0])
    gyro_bias = np.zeros(3, dtype=float)
    acc_bias = np.zeros(3, dtype=float)
    position = np.zeros(3, dtype=float)
    velocity = np.zeros(3, dtype=float)

    first_valid_baro = merged["z_baro_m"].dropna()
    initial_z = float(first_valid_baro.iloc[0]) if not first_valid_baro.empty else 0.0
    ekf = VerticalEkf(cfg.ekf, initial_z=initial_z)

    gravity_nav = gravity_vector_nav(cfg.navigation.gravity_mps2, frame=cfg.frame.convention)

    pos_hist = np.zeros((len(merged), 3), dtype=float)
    vel_hist = np.zeros((len(merged), 3), dtype=float)
    quat_hist = np.zeros((len(merged), 4), dtype=float)

    for idx in range(len(merged)):
        gyro_measurement = gyr_body[idx]
        acc_measurement = acc_body[idx] - acc_bias
        gyro_corrected = gyro_measurement - gyro_bias
        q = integrate_quaternion(q, gyro_corrected, dt[idx])
        q = correct_attitude_with_accel(
            q_body_to_nav=q,
            acc_body=acc_measurement,
            gravity_mps2=cfg.navigation.gravity_mps2,
            gain=cfg.navigation.attitude_accel_gain,
            acc_gate_mps2=cfg.navigation.attitude_accel_gate_mps2,
        )

        nav_acc = rotate_body_to_nav(q, acc_measurement) + gravity_nav
        velocity = velocity + nav_acc * dt[idx]

        if stationary_mask[idx]:
            velocity = apply_zupt(velocity, gain=cfg.navigation.zupt_gain)
            if cfg.navigation.enable_zaru:
                gyro_bias = apply_zaru(
                    gyro_bias=gyro_bias,
                    gyro_measurement=gyro_measurement,
                    gain=cfg.navigation.zaru_gain,
                )
            expected_specific_force = rotate_nav_to_body(q, -gravity_nav)
            acc_error = acc_measurement - expected_specific_force
            acc_bias = acc_bias + cfg.navigation.acc_bias_adapt_gain * acc_error

        ekf.predict(a_z_nav=float(nav_acc[2]), dt=float(dt[idx]))
        baro_z = merged["z_baro_m"].iloc[idx]
        baro_var = merged["z_baro_var"].iloc[idx]
        if np.isfinite(baro_z):
            measurement_var = float(baro_var) if np.isfinite(baro_var) else cfg.ekf.r_baro
            ekf.update(float(baro_z), measurement_var=measurement_var)

        velocity[2] = ekf.vz
        position = position + velocity * dt[idx]
        position[2] = ekf.z

        pos_hist[idx] = position
        vel_hist[idx] = velocity
        quat_hist[idx] = q

    trajectory = pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": pos_hist[:, 0],
            "y": pos_hist[:, 1],
            "z": pos_hist[:, 2],
        }
    )

    state_history = pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": pos_hist[:, 0],
            "y": pos_hist[:, 1],
            "z": pos_hist[:, 2],
            "vx": vel_hist[:, 0],
            "vy": vel_hist[:, 1],
            "vz": vel_hist[:, 2],
            "qw": quat_hist[:, 0],
            "qx": quat_hist[:, 1],
            "qy": quat_hist[:, 2],
            "qz": quat_hist[:, 3],
            "is_stationary": stationary_mask.astype(int),
        }
    )

    summary = {
        "samples": float(len(trajectory)),
        "duration_s": float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0,
        "sample_rate_hz": sample_rate,
        "stationary_fraction": float(np.mean(stationary_mask)),
        "final_x_m": float(trajectory["x"].iloc[-1]),
        "final_y_m": float(trajectory["y"].iloc[-1]),
        "final_z_m": float(trajectory["z"].iloc[-1]),
    }

    return NavigationResult(trajectory=trajectory, state_history=state_history, summary=summary)
