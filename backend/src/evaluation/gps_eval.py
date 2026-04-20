from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import align_trajectories_by_timestamp, compute_metrics


def _load_pyplot() -> object:
    module_name = "matplotlib" + ".pyplot"
    return importlib.import_module(module_name)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {column: column.strip().lower() for column in df.columns}
    normalized = df.rename(columns=mapping).copy()

    aliases = {
        "time": "timestamp",
        "lat": "latitude",
        "lon": "longitude",
        "lng": "longitude",
        "alt": "altitude",
        "h": "altitude",
    }
    normalized = normalized.rename(columns={key: aliases.get(key, key) for key in normalized.columns})
    return normalized


def _to_seconds(series: pd.Series, timestamp_unit: str) -> pd.Series:
    scale = {
        "s": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "ns": 1e-9,
    }.get(timestamp_unit)
    if scale is None:
        raise ValueError(f"Unsupported timestamp unit for GPS: {timestamp_unit}")
    return series.astype(float) * scale


def _llh_to_local_enu(latitude_deg: np.ndarray, longitude_deg: np.ndarray, altitude_m: np.ndarray) -> np.ndarray:
    radius_earth = 6378137.0
    lat0 = np.deg2rad(latitude_deg[0])
    lon0 = np.deg2rad(longitude_deg[0])

    lat = np.deg2rad(latitude_deg)
    lon = np.deg2rad(longitude_deg)

    east = (lon - lon0) * np.cos(lat0) * radius_earth
    north = (lat - lat0) * radius_earth
    up = altitude_m - altitude_m[0]
    return np.column_stack([east, north, up])


def load_gps_ground_truth(gps_path: str | Path, timestamp_unit: str) -> pd.DataFrame:
    """Load GPS ground truth and convert to local ENU trajectory."""
    gps_file = Path(gps_path)
    if not gps_file.exists():
        raise FileNotFoundError(f"GPS ground truth file not found: {gps_file}")

    raw = pd.read_csv(gps_file)
    frame = _normalize_columns(raw)

    if "timestamp" not in frame.columns:
        raise ValueError("GPS file must contain a timestamp column")

    frame["timestamp"] = _to_seconds(frame["timestamp"], timestamp_unit=timestamp_unit)

    if {"x", "y", "z"}.issubset(frame.columns):
        output = frame[["timestamp", "x", "y", "z"]].copy()
        return output.sort_values("timestamp").reset_index(drop=True)

    required_geo = {"latitude", "longitude"}
    if not required_geo.issubset(frame.columns):
        raise ValueError("GPS file must contain either x/y/z or latitude/longitude columns")

    if "altitude" not in frame.columns:
        frame["altitude"] = 0.0

    enu = _llh_to_local_enu(
        frame["latitude"].to_numpy(dtype=float),
        frame["longitude"].to_numpy(dtype=float),
        frame["altitude"].to_numpy(dtype=float),
    )

    output = pd.DataFrame(
        {
            "timestamp": frame["timestamp"].to_numpy(dtype=float),
            "x": enu[:, 0],
            "y": enu[:, 1],
            "z": enu[:, 2],
        }
    )
    output = output.sort_values("timestamp").reset_index(drop=True)
    return output


def _save_overlay_plot(estimated: pd.DataFrame, reference: pd.DataFrame, out_path: Path) -> None:
    plt = _load_pyplot()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(reference["x"], reference["y"], label="GPS ground truth", linewidth=2.0)
    ax.plot(estimated["x"], estimated["y"], label="INS estimate", linewidth=1.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Trajectory Overlay")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_against_gps(
    estimated_trajectory: pd.DataFrame,
    gps_path: str | Path,
    output_dir: str | Path,
    timestamp_unit: str,
) -> dict[str, float]:
    """Evaluate estimated trajectory against GPS ground truth after estimation is complete."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    gps_df = load_gps_ground_truth(gps_path, timestamp_unit=timestamp_unit)
    aligned_est, aligned_ref = align_trajectories_by_timestamp(estimated_trajectory, gps_df)
    metrics = compute_metrics(aligned_est, aligned_ref)

    aligned_est.to_csv(output_path / "trajectory_est_aligned.csv", index=False)
    aligned_ref.to_csv(output_path / "trajectory_gps_aligned.csv", index=False)

    with (output_path / "evaluation_metrics.json").open("w", encoding="utf-8") as file_obj:
        json.dump(metrics, file_obj, indent=2)

    report = [
        "# Evaluation Report",
        "",
        f"- Endpoint Error (m): {metrics['endpoint_error_m']:.3f}",
        f"- RMS Crosstrack Error (m): {metrics['rms_crosstrack_error_m']:.3f}",
        "",
        "GPS is used only in this post-estimation evaluation module.",
    ]
    (output_path / "evaluation_report.md").write_text("\n".join(report), encoding="utf-8")

    _save_overlay_plot(aligned_est, aligned_ref, output_path / "overlay_xy.png")
    return metrics
