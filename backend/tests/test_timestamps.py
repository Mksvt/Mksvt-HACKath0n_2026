from __future__ import annotations

import pandas as pd

from src.preprocessing.timestamps import build_common_timeline, detect_timestamp_anomalies, sort_and_deduplicate


def test_sort_and_build_timeline():
    imu_df = pd.DataFrame(
        {
            "timestamp": [0.02, 0.01, 0.01, 0.03, 0.02, 0.03],
            "imu_id": [0, 0, 0, 0, 1, 1],
            "acc_x": [0, 0, 0, 0, 0, 0],
            "acc_y": [0, 0, 0, 0, 0, 0],
            "acc_z": [9.8, 9.8, 9.8, 9.8, 9.8, 9.8],
            "gyr_x": [0, 0, 0, 0, 0, 0],
            "gyr_y": [0, 0, 0, 0, 0, 0],
            "gyr_z": [0, 0, 0, 0, 0, 0],
        }
    )

    cleaned, duplicates = sort_and_deduplicate(imu_df, id_col="imu_id")
    assert duplicates >= 1

    diagnostics = detect_timestamp_anomalies(cleaned, id_col="imu_id", sensor_type="IMU", max_gap_s=0.1)
    assert len(diagnostics.reports) == 2

    timeline = build_common_timeline(cleaned, resample_hz=100.0, id_col="imu_id", mode="union")
    assert timeline.size > 1
    assert timeline[0] <= cleaned["timestamp"].min()
    assert timeline[-1] >= cleaned["timestamp"].max() - 1e-6
