from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import AppConfig

IMU_AXES = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]


@dataclass(slots=True)
class ImuFusionResult:
    fused: pd.DataFrame
    sensor_diagnostics: pd.DataFrame


def _interp_with_gap_limit(
    sensor_timestamps: np.ndarray,
    sensor_values: np.ndarray,
    timeline: np.ndarray,
    max_gap_s: float,
) -> np.ndarray:
    if sensor_timestamps.size < 2:
        return np.full_like(timeline, np.nan, dtype=float)

    interpolation = np.interp(timeline, sensor_timestamps, sensor_values)
    idx = np.searchsorted(sensor_timestamps, timeline)
    idx = np.clip(idx, 1, len(sensor_timestamps) - 1)

    left = sensor_timestamps[idx - 1]
    right = sensor_timestamps[idx]
    nearest_distance = np.minimum(np.abs(timeline - left), np.abs(right - timeline))
    in_range = (timeline >= sensor_timestamps[0]) & (timeline <= sensor_timestamps[-1])
    valid = in_range & (nearest_distance <= max_gap_s)

    output = np.full_like(timeline, np.nan, dtype=float)
    output[valid] = interpolation[valid]
    return output


def _sensor_weight(sensor_id: int, configured_weights: dict[str, float]) -> float:
    return float(configured_weights.get(str(sensor_id), 1.0))


def _build_sensor_axis_matrix(
    streams: list[pd.DataFrame],
    timeline: np.ndarray,
    axis: str,
    max_gap_s: float,
) -> tuple[np.ndarray, list[int]]:
    values: list[np.ndarray] = []
    sensor_ids: list[int] = []

    for stream in streams:
        sensor_id = int(stream["imu_id"].iloc[0])
        ts = stream["timestamp"].to_numpy(dtype=float)
        axis_values = stream[axis].to_numpy(dtype=float)
        interpolated = _interp_with_gap_limit(ts, axis_values, timeline, max_gap_s=max_gap_s)
        values.append(interpolated)
        sensor_ids.append(sensor_id)

    matrix = np.vstack(values)
    return matrix, sensor_ids


def _fuse_axis_weighted_mean(axis_matrix: np.ndarray, sensor_weights: np.ndarray) -> np.ndarray:
    valid = np.isfinite(axis_matrix)
    weighted_matrix = np.where(valid, axis_matrix * sensor_weights[:, None], 0.0)
    denominator = np.where(valid, sensor_weights[:, None], 0.0).sum(axis=0)
    fused = weighted_matrix.sum(axis=0)
    fused = np.divide(
        fused,
        denominator,
        out=np.full_like(fused, np.nan, dtype=float),
        where=denominator > 0.0,
    )
    return fused


def _fuse_axis_median(axis_matrix: np.ndarray) -> np.ndarray:
    return np.nanmedian(axis_matrix, axis=0)


def fuse_imus(streams: list[pd.DataFrame], timeline: np.ndarray, cfg: AppConfig) -> ImuFusionResult:
    """Fuse multiple IMU streams into one robust inertial stream."""
    if not streams:
        raise ValueError("No IMU streams provided for fusion")

    axis_matrices: dict[str, np.ndarray] = {}
    sensor_ids: list[int] | None = None
    for axis in IMU_AXES:
        axis_matrix, ids = _build_sensor_axis_matrix(
            streams,
            timeline,
            axis,
            max_gap_s=cfg.timestamp.interpolation_limit_s,
        )
        axis_matrices[axis] = axis_matrix
        if sensor_ids is None:
            sensor_ids = ids

    if sensor_ids is None:
        raise ValueError("No IMU sensor IDs found during fusion")

    sensor_weights = np.array(
        [_sensor_weight(sensor_id, cfg.imu_fusion.weights) for sensor_id in sensor_ids],
        dtype=float,
    )
    if np.all(sensor_weights == 0.0):
        sensor_weights[:] = 1.0

    fused_columns: dict[str, np.ndarray] = {}
    for axis in IMU_AXES:
        axis_matrix = axis_matrices[axis]
        if cfg.imu_fusion.mode == "weighted_mean":
            fused = _fuse_axis_weighted_mean(axis_matrix, sensor_weights=sensor_weights)
        elif cfg.imu_fusion.mode == "median":
            fused = _fuse_axis_median(axis_matrix)
        else:
            raise ValueError(f"Unsupported IMU fusion mode: {cfg.imu_fusion.mode}")
        fused_columns[axis] = fused

    active_mask = np.ones((len(sensor_ids), len(timeline)), dtype=bool)
    for axis in IMU_AXES:
        active_mask &= np.isfinite(axis_matrices[axis])
    n_active = active_mask.sum(axis=0)

    acc_stack = np.stack([axis_matrices[axis] for axis in ["acc_x", "acc_y", "acc_z"]], axis=-1)
    gyr_stack = np.stack([axis_matrices[axis] for axis in ["gyr_x", "gyr_y", "gyr_z"]], axis=-1)
    acc_disagreement = np.nanmean(np.nanstd(acc_stack, axis=0), axis=1)
    gyr_disagreement = np.nanmean(np.nanstd(gyr_stack, axis=0), axis=1)
    disagreement_score = acc_disagreement + gyr_disagreement

    fused_df = pd.DataFrame(
        {
            "timestamp": timeline,
            **fused_columns,
            "n_active_imu": n_active,
            "imu_disagreement_score": disagreement_score,
        }
    )
    fused_df["acc_norm"] = np.linalg.norm(
        fused_df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float), axis=1
    )
    fused_df["gyr_norm"] = np.linalg.norm(
        fused_df[["gyr_x", "gyr_y", "gyr_z"]].to_numpy(dtype=float), axis=1
    )

    sensor_diagnostics_rows: list[dict[str, float]] = []
    for sensor_index, sensor_id in enumerate(sensor_ids):
        row: dict[str, float] = {
            "imu_id": float(sensor_id),
            "drop_rate": 1.0 - float(active_mask[sensor_index].mean()),
        }
        residual_acc: list[float] = []
        residual_gyr: list[float] = []
        for axis in ["acc_x", "acc_y", "acc_z"]:
            sensor_values = axis_matrices[axis][sensor_index]
            fused_values = fused_df[axis].to_numpy(dtype=float)
            valid = np.isfinite(sensor_values) & np.isfinite(fused_values)
            if valid.any():
                residual_acc.append(float(np.sqrt(np.mean((sensor_values[valid] - fused_values[valid]) ** 2))))
        for axis in ["gyr_x", "gyr_y", "gyr_z"]:
            sensor_values = axis_matrices[axis][sensor_index]
            fused_values = fused_df[axis].to_numpy(dtype=float)
            valid = np.isfinite(sensor_values) & np.isfinite(fused_values)
            if valid.any():
                residual_gyr.append(float(np.sqrt(np.mean((sensor_values[valid] - fused_values[valid]) ** 2))))

        row["residual_acc_rms"] = float(np.mean(residual_acc)) if residual_acc else float("nan")
        row["residual_gyr_rms"] = float(np.mean(residual_gyr)) if residual_gyr else float("nan")
        row["disagreement_mean"] = float(np.nanmean(disagreement_score))
        sensor_diagnostics_rows.append(row)

    sensor_diagnostics = pd.DataFrame(sensor_diagnostics_rows)
    return ImuFusionResult(fused=fused_df, sensor_diagnostics=sensor_diagnostics)
