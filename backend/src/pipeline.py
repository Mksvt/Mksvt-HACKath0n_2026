from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.config import AppConfig
from src.evaluation.gps_eval import evaluate_against_gps
from src.fusion.baro_fusion import fuse_barometers
from src.fusion.imu_fusion import fuse_imus
from src.io.parser import parse_sensor_inputs
from src.navigation.frames import imu_axis_consistency_report
from src.navigation.strapdown import run_navigation
from src.preprocessing.baro_calibration import calibrate_all_barometers
from src.preprocessing.imu_calibration import calibrate_all_imus
from src.preprocessing.timestamps import build_common_timeline, detect_timestamp_anomalies, sort_and_deduplicate
from src.visualization.diagnostics import save_disagreement_plots
from src.visualization.plots_2d import save_core_2d_plots
from src.visualization.plots_3d import save_3d_trajectory_plot

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineOutputs:
    trajectory_path: Path
    run_report_path: Path
    output_dir: Path
    evaluation_metrics: dict[str, float] | None


def _count_stationary_intervals(state_history: pd.DataFrame) -> int:
    mask = state_history["is_stationary"].to_numpy(dtype=int)
    intervals = 0
    in_segment = False
    for value in mask:
        if value == 1 and not in_segment:
            in_segment = True
            intervals += 1
        elif value == 0:
            in_segment = False
    return intervals


def _write_run_report(
    cfg: AppConfig,
    output_dir: Path,
    imu_rows: int,
    baro_rows: int,
    imu_timing: pd.DataFrame,
    baro_timing: pd.DataFrame,
    state_history: pd.DataFrame,
    trajectory_path: Path,
    fused_imu_path: Path,
    fused_baro_path: Path,
    evaluation_metrics: dict[str, float] | None,
) -> Path:
    report_lines = [
        "# INS Run Report",
        "",
        "## Input Summary",
        f"- IMU samples: {imu_rows}",
        f"- BARO samples: {baro_rows}",
        "",
        "## Detected Sensor Rates",
    ]

    for _, row in imu_timing.iterrows():
        report_lines.append(
            f"- IMU {int(row['sensor_id'])}: {row['sample_rate_hz']:.3f} Hz, gaps={int(row['gap_count'])}, max_gap={row['max_gap_s']:.4f}s"
        )
    for _, row in baro_timing.iterrows():
        report_lines.append(
            f"- BARO {int(row['sensor_id'])}: {row['sample_rate_hz']:.3f} Hz, gaps={int(row['gap_count'])}, max_gap={row['max_gap_s']:.4f}s"
        )

    stationary_intervals = _count_stationary_intervals(state_history)
    stationary_fraction = float(state_history["is_stationary"].mean())

    report_lines.extend(
        [
            "",
            "## Estimation Settings",
            f"- Frame: {cfg.frame.convention}",
            f"- IMU fusion mode: {cfg.imu_fusion.mode}",
            f"- BARO fusion mode: {cfg.baro_fusion.mode}",
            f"- Resample frequency: {cfg.timestamp.resample_hz} Hz",
            f"- IMU low-pass cutoff: {cfg.filters.imu_lowpass_hz} Hz",
            f"- BARO low-pass cutoff: {cfg.filters.baro_lowpass_hz} Hz",
            f"- Stationary thresholds: |acc|-g<{cfg.stationary.accel_norm_threshold_mps2}, |gyro|<{cfg.stationary.gyro_norm_threshold_rps}",
            f"- EKF noise (q_z, q_vz, q_ba, r_baro): ({cfg.ekf.q_z}, {cfg.ekf.q_vz}, {cfg.ekf.q_ba}, {cfg.ekf.r_baro})",
            "",
            "## Stationary Detection",
            f"- Stationary intervals: {stationary_intervals}",
            f"- Stationary fraction: {stationary_fraction:.3f}",
            "",
            "## Outputs",
            f"- Trajectory CSV: {trajectory_path}",
            f"- Fused IMU diagnostics CSV: {fused_imu_path}",
            f"- Fused BARO diagnostics CSV: {fused_baro_path}",
        ]
    )

    if evaluation_metrics:
        report_lines.extend(
            [
                "",
                "## GPS Evaluation",
                f"- Endpoint Error (m): {evaluation_metrics['endpoint_error_m']:.3f}",
                f"- RMS Crosstrack Error (m): {evaluation_metrics['rms_crosstrack_error_m']:.3f}",
            ]
        )

    report_path = output_dir / cfg.output.run_report_name
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return report_path


def run_pipeline(
    cfg: AppConfig,
    imu_paths: list[str],
    baro_paths: list[str],
    output_dir: str | Path,
    timestamp_unit: str,
    gps_ground_truth: str | None = None,
) -> PipelineOutputs:
    """Run full inertial pipeline (INS + BARO) and optional post-hoc GPS evaluation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imu_df, baro_df = parse_sensor_inputs(imu_paths=imu_paths, baro_paths=baro_paths, timestamp_unit=timestamp_unit)

    imu_df, imu_dupes = sort_and_deduplicate(imu_df, id_col="imu_id")
    baro_df, baro_dupes = sort_and_deduplicate(baro_df, id_col="baro_id")
    LOGGER.info("Removed duplicates: IMU=%d BARO=%d", imu_dupes, baro_dupes)

    imu_diag = detect_timestamp_anomalies(
        imu_df,
        id_col="imu_id",
        sensor_type="IMU",
        max_gap_s=cfg.timestamp.max_gap_s,
    )
    baro_diag = detect_timestamp_anomalies(
        baro_df,
        id_col="baro_id",
        sensor_type="BARO",
        max_gap_s=cfg.timestamp.max_gap_s,
    )

    imu_timing_df = pd.DataFrame([asdict(report) for report in imu_diag.reports])
    baro_timing_df = pd.DataFrame([asdict(report) for report in baro_diag.reports])

    calibrated_imus, imu_calib_summary = calibrate_all_imus(imu_df, cfg=cfg)
    calibrated_baros, baro_calib_summary = calibrate_all_barometers(baro_df, cfg=cfg)

    axis_report = imu_axis_consistency_report(
        calibrated_imus,
        initial_duration_s=cfg.stationary.initial_alignment_s,
    )

    merged_imu_calibrated = pd.concat(calibrated_imus, ignore_index=True)
    timeline = build_common_timeline(
        merged_imu_calibrated,
        resample_hz=cfg.timestamp.resample_hz,
        mode=cfg.timestamp.timeline_mode,
    )

    imu_fusion = fuse_imus(calibrated_imus, timeline=timeline, cfg=cfg)
    baro_fusion = fuse_barometers(calibrated_baros, timeline=timeline, cfg=cfg)

    navigation = run_navigation(imu_fusion.fused, baro_fusion.fused, cfg=cfg)

    trajectory_path = out_dir / "trajectory.csv"
    fused_imu_path = out_dir / "fused_imu.csv"
    fused_baro_path = out_dir / "fused_baro.csv"
    state_path = out_dir / "state_history.csv"

    navigation.trajectory.to_csv(trajectory_path, index=False, columns=["timestamp", "x", "y", "z"])
    imu_fusion.fused.to_csv(fused_imu_path, index=False)
    baro_fusion.fused.to_csv(fused_baro_path, index=False)
    navigation.state_history.to_csv(state_path, index=False)

    if cfg.output.save_diagnostics:
        imu_fusion.sensor_diagnostics.to_csv(out_dir / "imu_sensor_diagnostics.csv", index=False)
        baro_fusion.sensor_diagnostics.to_csv(out_dir / "baro_sensor_diagnostics.csv", index=False)
        imu_calib_summary.to_csv(out_dir / "imu_calibration_summary.csv", index=False)
        baro_calib_summary.to_csv(out_dir / "baro_calibration_summary.csv", index=False)
        imu_timing_df.to_csv(out_dir / "imu_timing_diagnostics.csv", index=False)
        baro_timing_df.to_csv(out_dir / "baro_timing_diagnostics.csv", index=False)
        axis_report.to_csv(out_dir / "imu_axis_consistency.csv", index=False)

    if cfg.output.save_plots:
        save_core_2d_plots(navigation.trajectory, navigation.state_history, out_dir)
        save_3d_trajectory_plot(navigation.trajectory, out_dir)
        save_disagreement_plots(imu_fusion.fused, baro_fusion.fused, out_dir)

    evaluation_metrics: dict[str, float] | None = None
    if gps_ground_truth:
        evaluation_metrics = evaluate_against_gps(
            estimated_trajectory=navigation.trajectory,
            gps_path=gps_ground_truth,
            output_dir=out_dir,
            timestamp_unit=timestamp_unit,
        )

    run_report_path = _write_run_report(
        cfg=cfg,
        output_dir=out_dir,
        imu_rows=len(imu_df),
        baro_rows=len(baro_df),
        imu_timing=imu_timing_df,
        baro_timing=baro_timing_df,
        state_history=navigation.state_history,
        trajectory_path=trajectory_path,
        fused_imu_path=fused_imu_path,
        fused_baro_path=fused_baro_path,
        evaluation_metrics=evaluation_metrics,
    )

    return PipelineOutputs(
        trajectory_path=trajectory_path,
        run_report_path=run_report_path,
        output_dir=out_dir,
        evaluation_metrics=evaluation_metrics,
    )
