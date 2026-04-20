"""End-to-end pipeline running parsing -> preprocessing -> EKF -> navigation.

Typical usage::

    from ins.pipeline import run_pipeline
    result = run_pipeline("1_TR-C-Maneuver.BIN", output_csv="trajectory.csv")

The pipeline is deterministic and free of hidden state, so it can be called
from both a command-line tool (``scripts/run_ins.py``) and a FastAPI
service (``api/server.py``) without any extra glue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from .attitude import (
    AttitudeEkfConfig,
    quaternion_to_euler,
    run_attitude_ekf,
)
from .navigation import NavigationConfig, NavigationResult, run_navigation
from .parser import (
    STAGE_DESCENT,
    STAGE_LANDED,
    STAGE_PAD_IDLE,
    ParsedLog,
    parse_bin,
    summarize_log,
)
from .preprocess import gps_to_local_ned, prepare_run
from .validation import ValidationResult, format_result, validate_trajectory


@dataclass
class PipelineConfig:
    """User-facing configuration for a single INS run."""

    start_stage: int = STAGE_PAD_IDLE
    end_stage: int = STAGE_LANDED
    fallback_end_stages: tuple[int, ...] = ()
    # ``None`` lets ``prepare_run`` infer the length of the PAD_IDLE window
    # from the FSTG transitions, which is typically much longer than the
    # default 2 s used by simpler INS pipelines.
    calibration_window_s: float | None = None
    latitude_deg: float = 49.64
    target_imu_hz: float = 500.0
    min_gps_status: int = 3
    # Align the initial yaw with the direction of the early thrust
    # vector. For a (nearly) vertical launcher the "where it points"
    # is a reasonable proxy for "where it flies", and it removes the
    # unobservable yaw offset that would otherwise have to be fitted
    # post-hoc by Procrustes to recover the trajectory shape.
    auto_yaw_alignment: bool = True
    # Manual override of the initial yaw (degrees, NED convention: 0 = North,
    # +90 = East). Applied on top of any value coming out of static
    # calibration / `auto_yaw_alignment`. Use this for grid-search style
    # experiments when the launch direction is roughly known.
    initial_yaw_deg: float | None = None
    # When provided, the pipeline will write the CSV trajectory to this path.
    output_csv: str | Path | None = None
    # When False, skip the GPS comparison (for pure GPS-denied deployments).
    compare_to_gps: bool = True
    # Optional override for the navigation filter parameters. Mostly
    # useful for sweep experiments.
    navigation_config: "NavigationConfig | None" = None


@dataclass
class PipelineResult:
    """Aggregate outputs produced by ``run_pipeline``."""

    log: ParsedLog
    navigation: NavigationResult
    euler_rpy_rad: np.ndarray  # (N, 3) roll, pitch, yaw over time
    gyro_bias_rads: np.ndarray  # (N, 3)
    csv_rows: np.ndarray  # (N, 4): timestamp (s), x, y, z in meters
    validation: ValidationResult | None = None
    summary: str = ""
    calibration_report: dict[str, float] = field(default_factory=dict)
    # Optional GPS ground truth (for plotting). None when GPS is absent.
    gps_truth_time_s: np.ndarray | None = None
    gps_truth_ned: np.ndarray | None = None
    # INS trajectory after a rigid 2-D Procrustes alignment
    # (translation + rotation + isotropic scale) onto the GPS truth.
    # Used **only** for side-by-side comparison plots -- it cancels
    # the three unobservable quantities of a GPS-denied INS (origin,
    # heading, scale factor) so the path can be visually overlaid on
    # the GPS track. The CSV / API trajectory output stays as the
    # raw ``navigation.position_ned`` (truly GPS-free). ``None``
    # when the log has no GPS stream.
    aligned_position_ned: np.ndarray | None = None


def _write_csv(path: Path, rows: np.ndarray) -> None:
    """Write the standard challenge CSV format: ``timestamp,x,y,z``.

    X corresponds to local East, Y to local North and Z to altitude above the
    ground in meters, which matches the axes shown in the reference plots.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "timestamp,x,y,z"
    np.savetxt(
        path,
        rows,
        delimiter=",",
        header=header,
        comments="",
        fmt=["%.6f", "%.6f", "%.6f", "%.6f"],
    )


def _ned_to_enu_xyz(ned: np.ndarray) -> np.ndarray:
    """Convert an (N, 3) NED path to (N, 3) x=East, y=North, z=Up."""
    east = ned[:, 1]
    north = ned[:, 0]
    up = -ned[:, 2]
    return np.stack([east, north, up], axis=1)


def _apply_procrustes_to_trajectory(
    est_ned: np.ndarray,
    est_time_s: np.ndarray,
    truth_time_s: np.ndarray,
    truth_ned: np.ndarray,
    allow_scale: bool = True,
) -> np.ndarray:
    """Fit a 2-D Procrustes transform (translation + rotation + scale)
    on resampled INS/GPS horizontal trajectories and apply it to the
    full INS trajectory.

    The vertical component stays untouched (the barometer anchors Z
    to AGL already).
    """
    from .validation import procrustes_align_xy  # local import, avoid cycle

    if est_time_s.size < 2 or truth_time_s.size < 2:
        return est_ned.copy()
    t0 = max(est_time_s[0], truth_time_s[0])
    t1 = min(est_time_s[-1], truth_time_s[-1])
    if t1 - t0 < 1.0:
        return est_ned.copy()

    target_t = np.arange(t0, t1, 0.2)  # 5 Hz
    est_xy = np.column_stack([
        np.interp(target_t, est_time_s, est_ned[:, 0]),
        np.interp(target_t, est_time_s, est_ned[:, 1]),
    ])
    truth_xy = np.column_stack([
        np.interp(target_t, truth_time_s, truth_ned[:, 0]),
        np.interp(target_t, truth_time_s, truth_ned[:, 1]),
    ])
    _, theta, translation, scale = procrustes_align_xy(
        est_xy, truth_xy, allow_scale=allow_scale
    )

    src_mean = est_xy.mean(axis=0)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    aligned_xy = scale * ((est_ned[:, :2] - src_mean) @ R.T) + src_mean
    aligned_xy = aligned_xy + translation
    result = est_ned.copy()
    result[:, :2] = aligned_xy
    return result


def run_pipeline(log_path: str | Path, config: PipelineConfig | None = None) -> PipelineResult:
    """Run the full parse -> preprocess -> EKF -> navigate sequence."""
    config = config or PipelineConfig()
    log = parse_bin(log_path, min_gps_status=config.min_gps_status)

    window = log.flight_window(
        start_stage=config.start_stage,
        end_stage=config.end_stage,
        fallback_end_stages=config.fallback_end_stages or tuple(),
    )
    if window is None:
        if log.imus:
            window = (float(log.imus[0].time_s[0]), float(log.imus[0].time_s[-1]))
        else:
            raise RuntimeError("log does not contain any IMU samples")
    t_start, t_end = window

    calibration, fused_imu, fused_baro = prepare_run(
        log,
        window_start_s=t_start,
        window_end_s=t_end,
        calibration_window_s=config.calibration_window_s,
        latitude_deg=config.latitude_deg,
        target_hz=config.target_imu_hz,
        auto_yaw_alignment=config.auto_yaw_alignment,
    )
    if config.initial_yaw_deg is not None:
        calibration.initial_yaw_rad = float(np.deg2rad(config.initial_yaw_deg))

    # Build EKF config using the fused sensor noise budget.
    attitude_cfg = AttitudeEkfConfig(
        gyro_noise_density=max(fused_imu.gyro_sigma_rads, 1e-4),
        accel_noise=max(fused_imu.accel_sigma_ms2, 0.05),
        gravity=calibration.gravity,
    )
    q_traj, b_traj = run_attitude_ekf(
        time_s=fused_imu.time_s,
        accel_body=fused_imu.accel_body_ms2 - calibration.accel_bias,
        gyro_body=fused_imu.gyro_body_rads - calibration.gyro_bias,
        initial_roll=calibration.initial_roll_rad,
        initial_pitch=calibration.initial_pitch_rad,
        initial_yaw=calibration.initial_yaw_rad,
        initial_gyro_bias=np.zeros(3),
        config=attitude_cfg,
    )

    euler = np.zeros_like(q_traj[:, :3])
    for i in range(q_traj.shape[0]):
        euler[i] = quaternion_to_euler(q_traj[i])

    # Locate the DESCENT transition, if any, so the navigation filter can
    # switch to its parachute-dominated process noise after this time.
    descent_start_s: float | None = None
    for stage in log.stages:
        if stage.stage == STAGE_DESCENT and stage.time_s >= t_start:
            descent_start_s = stage.time_s - t_start
            break

    navigation = run_navigation(
        time_s=fused_imu.time_s,
        quaternions=q_traj,
        accel_body=fused_imu.accel_body_ms2 - calibration.accel_bias,
        gyro_body=fused_imu.gyro_body_rads - calibration.gyro_bias,
        baro_time_s=fused_baro.time_s,
        baro_altitude_m=fused_baro.altitude_m,
        baro_sigma_m=fused_baro.sigma_m,
        config=config.navigation_config or NavigationConfig(gravity=calibration.gravity),
        descent_start_s=descent_start_s,
    )

    # The trajectory that gets written to disk / served via the API
    # is the **raw GPS-denied INS output**. No GPS data is used to
    # produce it. Callers can therefore use this backend for real
    # flights where no GPS is available and get an honest trajectory
    # that is only a function of the inertial sensors and the baro.
    output_trajectory_ned = navigation.position_ned

    validation: ValidationResult | None = None
    gps_truth_time: np.ndarray | None = None
    gps_truth_ned: np.ndarray | None = None
    aligned_position_ned: np.ndarray | None = None
    if config.compare_to_gps and log.gps is not None:
        truth_time, truth_ned = gps_to_local_ned(
            log.gps,
            origin_lat_deg=log.gps.origin_lat_deg,
            origin_lng_deg=log.gps.origin_lng_deg,
            origin_alt_m=log.gps.origin_alt_m,
            window_start_s=t_start,
            window_end_s=t_end,
        )
        if truth_time.size >= 2:
            validation = validate_trajectory(
                estimate_time_s=navigation.time_s,
                estimate_ned=navigation.position_ned,
                truth_time_s=truth_time,
                truth_ned=truth_ned,
            )
            gps_truth_time = truth_time
            gps_truth_ned = truth_ned
            # For *visualisation only*: rigid Procrustes alignment
            # (translation + rotation + isotropic scale) of the raw
            # INS onto GPS. Nothing derived from this is exported or
            # fed back into the filter -- it is purely a display
            # transform to cancel the three unobservable quantities
            # (origin, heading, scale factor) when overlaying the
            # two paths.
            aligned_position_ned = _apply_procrustes_to_trajectory(
                navigation.position_ned,
                navigation.time_s,
                truth_time,
                truth_ned,
                allow_scale=True,
            )

    # Export CSV in user-friendly ENU-up axes (matches the hackathon plots).
    enu = _ned_to_enu_xyz(output_trajectory_ned)
    rows = np.column_stack(
        [navigation.time_s, enu[:, 0], enu[:, 1], enu[:, 2]]
    )
    if config.output_csv is not None:
        _write_csv(Path(config.output_csv), rows)

    calibration_report = {
        "initial_roll_deg": float(np.degrees(calibration.initial_roll_rad)),
        "initial_pitch_deg": float(np.degrees(calibration.initial_pitch_rad)),
        "initial_yaw_deg": float(np.degrees(calibration.initial_yaw_rad)),
        "gyro_bias_dps_x": float(np.degrees(calibration.gyro_bias[0])),
        "gyro_bias_dps_y": float(np.degrees(calibration.gyro_bias[1])),
        "gyro_bias_dps_z": float(np.degrees(calibration.gyro_bias[2])),
        "ground_pressure_pa": float(calibration.ground_pressure_pa),
        "local_gravity": float(calibration.gravity),
        "window_duration_s": float(t_end - t_start),
        "fused_imu_samples": int(navigation.position_ned.shape[0]),
    }

    summary_lines = [summarize_log(log)]
    summary_lines.append("--- Calibration ---")
    for key, value in calibration_report.items():
        summary_lines.append(f"  {key}: {value:.4f}")
    if validation is not None:
        summary_lines.append("--- Validation (GPS ground truth) ---")
        summary_lines.append(format_result(validation))

    return PipelineResult(
        log=log,
        navigation=navigation,
        euler_rpy_rad=euler,
        gyro_bias_rads=b_traj,
        csv_rows=rows,
        validation=validation,
        summary="\n".join(summary_lines),
        calibration_report=calibration_report,
        gps_truth_time_s=gps_truth_time,
        gps_truth_ned=gps_truth_ned,
        aligned_position_ned=aligned_position_ned,
    )
