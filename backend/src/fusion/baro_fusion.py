from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.preprocessing.filters import exponential_smoothing


@dataclass(slots=True)
class BaroFusionResult:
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


def _safe_interp(values: np.ndarray) -> np.ndarray:
    output = values.copy()
    mask = np.isfinite(output)
    if mask.sum() < 2:
        return output
    indices = np.arange(len(output))
    output[~mask] = np.interp(indices[~mask], indices[mask], output[mask])
    return output


def fuse_barometers(streams: list[pd.DataFrame], timeline: np.ndarray, cfg: AppConfig) -> BaroFusionResult:
    """Fuse two barometers into a stable altitude observation stream."""
    if not streams:
        raise ValueError("No barometer streams provided for fusion")

    sensor_ids: list[int] = []
    alt_matrix: list[np.ndarray] = []
    var_matrix: list[np.ndarray] = []

    for stream in streams:
        sensor_id = int(stream["baro_id"].iloc[0])
        sensor_ids.append(sensor_id)

        ts = stream["timestamp"].to_numpy(dtype=float)
        altitude = stream["altitude_m"].to_numpy(dtype=float)
        altitude_var = stream["altitude_var"].to_numpy(dtype=float)

        alt_matrix.append(
            _interp_with_gap_limit(ts, altitude, timeline, max_gap_s=cfg.timestamp.max_gap_s)
        )
        var_matrix.append(
            _interp_with_gap_limit(ts, altitude_var, timeline, max_gap_s=cfg.timestamp.max_gap_s)
        )

    altitude_stack = np.vstack(alt_matrix)
    variance_stack = np.vstack(var_matrix)

    if cfg.baro_fusion.mode == "weighted_mean":
        sensor_weights = np.array(
            [_sensor_weight(sensor_id, cfg.baro_fusion.weights) for sensor_id in sensor_ids],
            dtype=float,
        )
        if np.all(sensor_weights == 0.0):
            sensor_weights[:] = 1.0

        valid = np.isfinite(altitude_stack)
        weighted = np.where(valid, altitude_stack * sensor_weights[:, None], 0.0)
        denominator = np.where(valid, sensor_weights[:, None], 0.0).sum(axis=0)
        fused_raw = np.divide(
            weighted.sum(axis=0),
            denominator,
            out=np.full(len(timeline), np.nan, dtype=float),
            where=denominator > 0.0,
        )
    elif cfg.baro_fusion.mode == "median":
        fused_raw = np.nanmedian(altitude_stack, axis=0)
    else:
        raise ValueError(f"Unsupported BARO fusion mode: {cfg.baro_fusion.mode}")

    disagreement = np.nanstd(altitude_stack, axis=0)
    median_fallback = np.nanmedian(altitude_stack, axis=0)
    disagreement_mask = disagreement > cfg.baro_fusion.max_disagreement_m
    fused_raw[disagreement_mask] = median_fallback[disagreement_mask]

    smoothed = _safe_interp(fused_raw)
    smoothed = exponential_smoothing(smoothed, alpha=cfg.baro_fusion.smoothing_alpha)
    smoothed[~np.isfinite(fused_raw)] = np.nan

    variance = np.nanmean(variance_stack, axis=0)
    variance = np.where(np.isfinite(variance), variance, cfg.ekf.r_baro)
    variance = variance + disagreement**2
    confidence = 1.0 / np.maximum(variance, 1e-6)

    n_active = np.isfinite(altitude_stack).sum(axis=0)
    fused_df = pd.DataFrame(
        {
            "timestamp": timeline,
            "z_baro_raw_m": fused_raw,
            "z_baro_m": smoothed,
            "z_baro_var": variance,
            "z_confidence": confidence,
            "n_active_baro": n_active,
            "baro_disagreement_m": disagreement,
        }
    )

    diagnostics_rows: list[dict[str, float]] = []
    for sensor_index, sensor_id in enumerate(sensor_ids):
        sensor_values = altitude_stack[sensor_index]
        valid = np.isfinite(sensor_values) & np.isfinite(smoothed)
        residual_rms = (
            float(np.sqrt(np.mean((sensor_values[valid] - smoothed[valid]) ** 2)))
            if valid.any()
            else float("nan")
        )
        diagnostics_rows.append(
            {
                "baro_id": float(sensor_id),
                "drop_rate": 1.0 - float(np.isfinite(sensor_values).mean()),
                "residual_rms_m": residual_rms,
                "disagreement_mean_m": float(np.nanmean(disagreement)),
            }
        )

    sensor_diagnostics = pd.DataFrame(diagnostics_rows)
    return BaroFusionResult(fused=fused_df, sensor_diagnostics=sensor_diagnostics)
