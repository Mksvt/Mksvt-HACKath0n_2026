from __future__ import annotations

import numpy as np
import pandas as pd


def imu_axis_consistency_report(
    imu_streams: list[pd.DataFrame],
    initial_duration_s: float,
) -> pd.DataFrame:
    """Detect likely axis/sign inconsistencies across IMUs using the initial static window."""
    rows: list[dict[str, float]] = []
    reference_axis: int | None = None
    reference_sign: int | None = None

    for stream in imu_streams:
        imu_id = int(stream["imu_id"].iloc[0])
        t0 = float(stream["timestamp"].iloc[0])
        static_window = stream.loc[stream["timestamp"] <= t0 + initial_duration_s]
        if static_window.empty:
            static_window = stream.iloc[: min(len(stream), 100)]

        acc_mean = static_window[["acc_x", "acc_y", "acc_z"]].mean().to_numpy(dtype=float)
        dominant_axis = int(np.argmax(np.abs(acc_mean)))
        axis_sign = int(np.sign(acc_mean[dominant_axis])) if acc_mean[dominant_axis] != 0 else 0

        if reference_axis is None:
            reference_axis = dominant_axis
            reference_sign = axis_sign

        rows.append(
            {
                "imu_id": float(imu_id),
                "dominant_gravity_axis": float(dominant_axis),
                "dominant_axis_sign": float(axis_sign),
                "axis_mismatch": float(dominant_axis != reference_axis),
                "sign_mismatch": float(axis_sign != reference_sign),
            }
        )

    return pd.DataFrame(rows)
