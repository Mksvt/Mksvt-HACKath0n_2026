from __future__ import annotations

import math

import numpy as np
import pandas as pd


def align_trajectories_by_timestamp(
    estimated: pd.DataFrame,
    reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align estimated and reference trajectories on common timestamps via interpolation."""
    if estimated.empty or reference.empty:
        raise ValueError("Cannot align empty trajectories")

    start = max(float(estimated["timestamp"].min()), float(reference["timestamp"].min()))
    end = min(float(estimated["timestamp"].max()), float(reference["timestamp"].max()))
    if end <= start:
        raise ValueError("No temporal overlap between estimated and reference trajectories")

    ref = reference.sort_values("timestamp").copy()
    est = estimated.sort_values("timestamp").copy()

    target_ts = ref.loc[(ref["timestamp"] >= start) & (ref["timestamp"] <= end), "timestamp"].to_numpy(
        dtype=float
    )
    if target_ts.size < 2:
        raise ValueError("Not enough overlapping samples for evaluation")

    aligned_est = pd.DataFrame({"timestamp": target_ts})
    aligned_ref = ref.loc[(ref["timestamp"] >= start) & (ref["timestamp"] <= end), ["timestamp", "x", "y", "z"]].copy()

    for axis in ["x", "y", "z"]:
        aligned_est[axis] = np.interp(
            target_ts,
            est["timestamp"].to_numpy(dtype=float),
            est[axis].to_numpy(dtype=float),
        )

    aligned_ref.reset_index(drop=True, inplace=True)
    aligned_est.reset_index(drop=True, inplace=True)
    return aligned_est, aligned_ref


def endpoint_error_m(estimated_xyz: np.ndarray, reference_xyz: np.ndarray) -> float:
    """Compute final-point Euclidean endpoint error."""
    if estimated_xyz.shape[0] == 0 or reference_xyz.shape[0] == 0:
        return float("nan")
    return float(np.linalg.norm(estimated_xyz[-1] - reference_xyz[-1]))


def _point_to_segment_distance_2d(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    segment = b - a
    denom = float(np.dot(segment, segment))
    if denom <= 1e-12:
        return float(np.linalg.norm(point - a))
    t = float(np.dot(point - a, segment) / denom)
    t = max(0.0, min(1.0, t))
    projection = a + t * segment
    return float(np.linalg.norm(point - projection))


def rms_crosstrack_error_m(estimated_xy: np.ndarray, reference_xy: np.ndarray) -> float:
    """Compute RMS cross-track error as distance to nearest reference polyline segment."""
    if estimated_xy.shape[0] == 0 or reference_xy.shape[0] < 2:
        return float("nan")

    squared_distances: list[float] = []
    for point in estimated_xy:
        min_distance = float("inf")
        for idx in range(reference_xy.shape[0] - 1):
            distance = _point_to_segment_distance_2d(point, reference_xy[idx], reference_xy[idx + 1])
            if distance < min_distance:
                min_distance = distance
        squared_distances.append(min_distance**2)

    return float(math.sqrt(np.mean(squared_distances)))


def compute_metrics(estimated: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    """Compute endpoint and crosstrack metrics on aligned trajectories."""
    est_xyz = estimated[["x", "y", "z"]].to_numpy(dtype=float)
    ref_xyz = reference[["x", "y", "z"]].to_numpy(dtype=float)
    est_xy = estimated[["x", "y"]].to_numpy(dtype=float)
    ref_xy = reference[["x", "y"]].to_numpy(dtype=float)

    return {
        "endpoint_error_m": endpoint_error_m(est_xyz, ref_xyz),
        "rms_crosstrack_error_m": rms_crosstrack_error_m(est_xy, ref_xy),
    }
