from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


IMU_REQUIRED_COLUMNS = [
    "timestamp",
    "imu_id",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "gyr_z",
]

BARO_REQUIRED_COLUMNS = [
    "timestamp",
    "baro_id",
    "pressure_pa",
    "altitude_m",
    "temperature_c",
]


@dataclass(slots=True)
class SchemaValidationResult:
    name: str
    rows: int
    columns: list[str]


def _coerce_numeric(df: pd.DataFrame, columns: Iterable[str], stream_name: str) -> pd.DataFrame:
    converted = df.copy()
    for column in columns:
        converted[column] = pd.to_numeric(converted[column], errors="coerce")
        invalid_count = int(converted[column].isna().sum())
        if invalid_count > 0:
            raise ValueError(
                f"{stream_name}: column '{column}' contains {invalid_count} non-numeric or NaN values"
            )
    return converted


def _ensure_columns(df: pd.DataFrame, required: list[str], stream_name: str) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{stream_name}: missing required columns: {missing}")


def normalize_timestamps(df: pd.DataFrame, timestamp_unit: str, stream_name: str) -> pd.DataFrame:
    """Convert timestamp column to float seconds."""
    unit_map = {
        "s": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "ns": 1e-9,
    }
    if timestamp_unit not in unit_map:
        raise ValueError(f"{stream_name}: unsupported timestamp unit '{timestamp_unit}'")

    output = df.copy()
    output["timestamp"] = output["timestamp"].astype(float) * unit_map[timestamp_unit]
    return output


def validate_imu_dataframe(df: pd.DataFrame, timestamp_unit: str) -> SchemaValidationResult:
    if df.empty:
        raise ValueError("IMU stream is empty")

    _ensure_columns(df, IMU_REQUIRED_COLUMNS, "IMU")
    numeric_cols = [column for column in IMU_REQUIRED_COLUMNS]
    validated = _coerce_numeric(df, numeric_cols, "IMU")
    validated = normalize_timestamps(validated, timestamp_unit=timestamp_unit, stream_name="IMU")
    validated.sort_values(["timestamp", "imu_id"], inplace=True)
    validated.reset_index(drop=True, inplace=True)

    imu_diff = validated.groupby("imu_id")["timestamp"].diff().fillna(0.0)
    if imu_diff.lt(0.0).any():
        raise ValueError("IMU stream still contains out-of-order samples after sorting")

    df.drop(df.index, inplace=True)
    for column in validated.columns:
        df[column] = validated[column]

    return SchemaValidationResult(name="imu", rows=len(validated), columns=list(validated.columns))


def validate_baro_dataframe(df: pd.DataFrame, timestamp_unit: str) -> SchemaValidationResult:
    if df.empty:
        raise ValueError("BARO stream is empty")

    _ensure_columns(df, BARO_REQUIRED_COLUMNS, "BARO")

    numeric_cols = ["timestamp", "baro_id", "pressure_pa", "temperature_c"]
    validated = _coerce_numeric(df, numeric_cols, "BARO")
    validated["altitude_m"] = pd.to_numeric(validated["altitude_m"], errors="coerce")
    validated = normalize_timestamps(validated, timestamp_unit=timestamp_unit, stream_name="BARO")
    validated.sort_values(["timestamp", "baro_id"], inplace=True)
    validated.reset_index(drop=True, inplace=True)

    if validated["altitude_m"].isna().all() and validated["pressure_pa"].isna().all():
        raise ValueError("BARO: both altitude_m and pressure_pa are empty")

    baro_diff = validated.groupby("baro_id")["timestamp"].diff().fillna(0.0)
    if baro_diff.lt(0.0).any():
        raise ValueError("BARO stream still contains out-of-order samples after sorting")

    df.drop(df.index, inplace=True)
    for column in validated.columns:
        df[column] = validated[column]

    return SchemaValidationResult(name="baro", rows=len(validated), columns=list(validated.columns))
