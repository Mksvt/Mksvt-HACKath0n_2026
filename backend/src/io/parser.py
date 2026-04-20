from __future__ import annotations

import logging
import importlib
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .schemas import validate_baro_dataframe, validate_imu_dataframe

LOGGER = logging.getLogger(__name__)

_IMU_ALIASES = {
    "time": "timestamp",
    "timestamp": "timestamp",
    "timeus": "timestamp",
    "timems": "timestamp",
    "imu": "imu_id",
    "imu_id": "imu_id",
    "instance": "imu_id",
    "i": "imu_id",
    "acc_x": "acc_x",
    "accx": "acc_x",
    "acc_y": "acc_y",
    "acc_z": "acc_z",
    "accz": "acc_z",
    "accx_mps2": "acc_x",
    "accy": "acc_y",
    "accy_mps2": "acc_y",
    "accz_mps2": "acc_z",
    "gyro_x": "gyr_x",
    "gyro_y": "gyr_y",
    "gyro_z": "gyr_z",
    "gyrx": "gyr_x",
    "gyry": "gyr_y",
    "gyrz": "gyr_z",
    "gyr_x": "gyr_x",
    "gyr_y": "gyr_y",
    "gyr_z": "gyr_z",
}

_BARO_ALIASES = {
    "time": "timestamp",
    "timestamp": "timestamp",
    "timeus": "timestamp",
    "timems": "timestamp",
    "baro": "baro_id",
    "baro_id": "baro_id",
    "instance": "baro_id",
    "i": "baro_id",
    "press": "pressure_pa",
    "pressure": "pressure_pa",
    "pressure_pa": "pressure_pa",
    "alt": "altitude_m",
    "altitude": "altitude_m",
    "altitude_m": "altitude_m",
    "temp": "temperature_c",
    "temperature": "temperature_c",
    "temperature_c": "temperature_c",
}


def _sanitize_columns(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    renamed = {}
    for column in df.columns:
        key = column.strip().lower().replace(" ", "_")
        key = key.replace("-", "_")
        renamed[column] = aliases.get(key, key)
    return df.rename(columns=renamed)


def _expand_paths(path_args: Iterable[str]) -> list[Path]:
    resolved: list[Path] = []
    for raw in path_args:
        path = Path(raw)
        if path.is_dir():
            resolved.extend(sorted(item for item in path.glob("*.csv") if item.is_file()))
            resolved.extend(sorted(item for item in path.glob("*.BIN") if item.is_file()))
            resolved.extend(sorted(item for item in path.glob("*.bin") if item.is_file()))
            continue
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        resolved.append(path)
    if not resolved:
        raise ValueError("No input files found")
    return resolved


def _infer_sensor_id(file_path: Path, sensor_prefix: str, fallback_id: int) -> int:
    pattern = re.compile(rf"{sensor_prefix}[\-_]?(\d+)", re.IGNORECASE)
    match = pattern.search(file_path.stem)
    if not match:
        return fallback_id
    return int(match.group(1))


def _extract_timestamp_s(record: dict) -> float | None:
    for key, scale in (("TimeUS", 1e-6), ("TimeMS", 1e-3), ("time_us", 1e-6), ("time_ms", 1e-3)):
        value = record.get(key)
        if value is not None:
            return float(value) * scale
    raw_ts = record.get("timestamp")
    if raw_ts is not None:
        return float(raw_ts)
    return None


def _extract_suffix_id(msg_type: str, base: str) -> int:
    upper = msg_type.upper()
    if upper == base:
        return 0
    suffix = "".join(ch for ch in upper.replace(base, "", 1) if ch.isdigit())
    if not suffix:
        return 0
    value = int(suffix)
    return max(0, value - 1)


def _extract_instance_id(record: dict, fallback_id: int) -> int:
    instance = record.get("I")
    if instance is None:
        instance = record.get("Instance")
    if instance is None:
        return fallback_id
    try:
        return int(instance)
    except (TypeError, ValueError):
        return fallback_id


def _parse_ardupilot_bin(bin_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        mavutil = importlib.import_module("pymavlink.mavutil")
    except ImportError as exc:
        raise ImportError(
            "pymavlink is required to parse .BIN files. Install it via requirements.txt"
        ) from exc

    imu_rows: list[dict[str, float]] = []
    baro_rows: list[dict[str, float]] = []
    connection = mavutil.mavlink_connection(str(bin_path))

    while True:
        message = connection.recv_match(blocking=False)
        if message is None:
            break

        msg_type = message.get_type()
        data = message.to_dict()
        timestamp_s = _extract_timestamp_s(data)
        if timestamp_s is None:
            continue

        if msg_type.upper().startswith("IMU"):
            required = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"]
            if not all(key in data for key in required):
                continue
            fallback_imu_id = _extract_suffix_id(msg_type, "IMU")
            imu_rows.append(
                {
                    "timestamp": timestamp_s,
                    "imu_id": _extract_instance_id(data, fallback_id=fallback_imu_id),
                    "acc_x": float(data["AccX"]),
                    "acc_y": float(data["AccY"]),
                    "acc_z": float(data["AccZ"]),
                    "gyr_x": float(np.deg2rad(float(data["GyrX"]))),
                    "gyr_y": float(np.deg2rad(float(data["GyrY"]))),
                    "gyr_z": float(np.deg2rad(float(data["GyrZ"]))),
                }
            )
            continue

        if msg_type.upper().startswith("BAR"):
            pressure = data.get("Press") or data.get("pressure")
            altitude = data.get("Alt")
            temperature = data.get("Temp")
            if pressure is None and altitude is None:
                continue
            if temperature is None:
                temperature = 20.0
            fallback_baro_id = _extract_suffix_id(msg_type, "BAR")
            baro_rows.append(
                {
                    "timestamp": timestamp_s,
                    "baro_id": _extract_instance_id(data, fallback_id=fallback_baro_id),
                    "pressure_pa": float(pressure) if pressure is not None else float("nan"),
                    "altitude_m": float(altitude) if altitude is not None else float("nan"),
                    "temperature_c": float(temperature),
                }
            )

    if not imu_rows:
        raise ValueError(f"No IMU messages were parsed from {bin_path}")
    if not baro_rows:
        raise ValueError(f"No BARO messages were parsed from {bin_path}")

    return pd.DataFrame(imu_rows), pd.DataFrame(baro_rows)


def _load_imu_csv(files: list[Path]) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for file_index, file_path in enumerate(files):
        if file_path.suffix.lower() == ".bin":
            continue
        frame = pd.read_csv(file_path)
        frame = _sanitize_columns(frame, _IMU_ALIASES)
        if "imu_id" not in frame.columns:
            frame["imu_id"] = _infer_sensor_id(file_path, "imu", file_index)
        chunks.append(frame)
    if not chunks:
        raise ValueError("No CSV IMU files found")
    return pd.concat(chunks, ignore_index=True)


def _load_baro_csv(files: list[Path]) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for file_index, file_path in enumerate(files):
        if file_path.suffix.lower() == ".bin":
            continue
        frame = pd.read_csv(file_path)
        frame = _sanitize_columns(frame, _BARO_ALIASES)
        if "baro_id" not in frame.columns:
            frame["baro_id"] = _infer_sensor_id(file_path, "baro", file_index)
        chunks.append(frame)
    if not chunks:
        raise ValueError("No CSV BARO files found")
    return pd.concat(chunks, ignore_index=True)


def parse_sensor_inputs(
    imu_paths: Iterable[str],
    baro_paths: Iterable[str] | None,
    timestamp_unit: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse and validate IMU and barometer streams from CSV or ArduPilot BIN files."""
    imu_files = _expand_paths(imu_paths)
    baro_files = _expand_paths(baro_paths) if baro_paths else []

    bin_files = [item for item in imu_files if item.suffix.lower() == ".bin"]
    if bin_files:
        if len(bin_files) > 1:
            raise ValueError("Only one .BIN input is supported per run")
        imu_df, baro_df = _parse_ardupilot_bin(bin_files[0])
        if baro_files:
            csv_baro = _load_baro_csv(baro_files)
            baro_df = pd.concat([baro_df, csv_baro], ignore_index=True)
    else:
        imu_df = _load_imu_csv(imu_files)
        if not baro_files:
            raise ValueError("BARO input is required unless parsing from a .BIN file")
        baro_df = _load_baro_csv(baro_files)

    imu_result = validate_imu_dataframe(imu_df, timestamp_unit=timestamp_unit)
    baro_result = validate_baro_dataframe(baro_df, timestamp_unit=timestamp_unit)

    LOGGER.info("Loaded IMU rows: %d, columns: %s", imu_result.rows, imu_result.columns)
    LOGGER.info("Loaded BARO rows: %d, columns: %s", baro_result.rows, baro_result.columns)

    return imu_df, baro_df
