from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class StreamTimingReport:
    sensor_type: str
    sensor_id: int
    samples: int
    duration_s: float
    sample_rate_hz: float
    duplicate_count: int
    out_of_order_count: int
    gap_count: int
    max_gap_s: float


@dataclass(slots=True)
class TimestampDiagnostics:
    reports: list[StreamTimingReport]


def _safe_int(value: object) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value)
    return int(str(value))


def sort_and_deduplicate(df: pd.DataFrame, id_col: str) -> tuple[pd.DataFrame, int]:
    """Sort by sensor and timestamp, remove duplicate timestamps per sensor."""
    if id_col not in df.columns:
        raise ValueError(f"Missing id column: {id_col}")
    if "timestamp" not in df.columns:
        raise ValueError("Missing timestamp column")

    ordered = df.sort_values([id_col, "timestamp"]).copy()
    duplicate_mask = ordered.duplicated(subset=[id_col, "timestamp"], keep="first")
    duplicates = int(duplicate_mask.sum())
    cleaned = ordered.loc[~duplicate_mask].reset_index(drop=True)
    return cleaned, duplicates


def _sample_rate_from_timestamps(timestamps: np.ndarray) -> float:
    if len(timestamps) < 2:
        return 0.0
    dt = np.diff(timestamps)
    dt = dt[dt > 0.0]
    if len(dt) == 0:
        return 0.0
    return float(1.0 / np.median(dt))


def detect_timestamp_anomalies(
    df: pd.DataFrame,
    id_col: str,
    sensor_type: str,
    max_gap_s: float,
) -> TimestampDiagnostics:
    """Detect timing anomalies and estimate sample rates for each sensor stream."""
    reports: list[StreamTimingReport] = []
    for sensor_id, group in df.groupby(id_col):
        ts = group["timestamp"].to_numpy(dtype=float)
        if len(ts) == 0:
            continue
        dt = np.asarray(np.diff(ts), dtype=float)
        duplicates = int(np.count_nonzero(dt == 0.0))
        out_of_order = int(np.count_nonzero(dt < 0.0))
        gaps = int(np.count_nonzero(dt > max_gap_s))
        duration = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
        sample_rate = _sample_rate_from_timestamps(ts)
        max_gap = float(np.max(dt)) if len(dt) > 0 else 0.0

        reports.append(
            StreamTimingReport(
                sensor_type=sensor_type,
                sensor_id=_safe_int(sensor_id),
                samples=len(group),
                duration_s=duration,
                sample_rate_hz=sample_rate,
                duplicate_count=duplicates,
                out_of_order_count=out_of_order,
                gap_count=gaps,
                max_gap_s=max_gap,
            )
        )

    return TimestampDiagnostics(reports=reports)


def build_common_timeline(
    imu_df: pd.DataFrame,
    resample_hz: float,
    id_col: str = "imu_id",
    mode: str = "overlap",
) -> np.ndarray:
    """Build a uniform timeline in seconds for downstream multi-sensor fusion."""
    if imu_df.empty:
        raise ValueError("Cannot build timeline from empty IMU dataframe")
    if mode not in {"overlap", "union"}:
        raise ValueError(f"Unsupported timeline mode: {mode}")

    starts = []
    ends = []
    for _, group in imu_df.groupby(id_col):
        starts.append(float(group["timestamp"].min()))
        ends.append(float(group["timestamp"].max()))

    if mode == "overlap":
        start = max(starts)
        end = min(ends)
    else:
        start = min(starts)
        end = max(ends)

    if end <= start:
        raise ValueError(
            "Timeline window is invalid. Check timestamp overlap or switch timeline_mode to 'union'."
        )

    step = 1.0 / resample_hz
    # Use round + inclusive grid so float span (e.g. 0.03−0.01) does not lose the final sample.
    n_steps = max(0, int(np.round((end - start) / step)))
    count = n_steps + 1
    timeline = start + np.arange(count, dtype=float) * step
    return timeline
