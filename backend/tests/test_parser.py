from __future__ import annotations

import pandas as pd

from src.io.parser import parse_sensor_inputs


def test_parse_sensor_inputs_csv(tmp_path):
    imu = pd.DataFrame(
        {
            "timestamp": [0.0, 0.01, 0.02, 0.0, 0.01, 0.02],
            "imu_id": [0, 0, 0, 1, 1, 1],
            "acc_x": [0, 0, 0, 0, 0, 0],
            "acc_y": [0, 0, 0, 0, 0, 0],
            "acc_z": [9.81, 9.81, 9.81, 9.8, 9.8, 9.8],
            "gyr_x": [0, 0, 0, 0, 0, 0],
            "gyr_y": [0, 0, 0, 0, 0, 0],
            "gyr_z": [0, 0, 0, 0, 0, 0],
        }
    )
    baro = pd.DataFrame(
        {
            "timestamp": [0.0, 0.1, 0.2],
            "baro_id": [0, 0, 0],
            "pressure_pa": [101325, 101324, 101323],
            "altitude_m": [0.0, 0.1, 0.2],
            "temperature_c": [20.0, 20.0, 20.0],
        }
    )

    imu_path = tmp_path / "imu.csv"
    baro_path = tmp_path / "baro.csv"
    imu.to_csv(imu_path, index=False)
    baro.to_csv(baro_path, index=False)

    imu_df, baro_df = parse_sensor_inputs(
        imu_paths=[str(imu_path)],
        baro_paths=[str(baro_path)],
        timestamp_unit="s",
    )

    assert not imu_df.empty
    assert not baro_df.empty
    assert set(["timestamp", "imu_id", "acc_x", "gyr_z"]).issubset(imu_df.columns)
    assert set(["timestamp", "baro_id", "altitude_m"]).issubset(baro_df.columns)
