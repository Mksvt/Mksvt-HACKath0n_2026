#!/usr/bin/env python3
"""Command-line entry point for the INS pipeline.

Usage::

    python scripts/run_ins.py path/to/log.BIN --output outputs/log.csv
    python scripts/run_ins.py path/to/log.BIN --start-stage PAD_IDLE --end-stage DESCENT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ins.parser import STAGE_NAMES, parse_bin
from ins.pipeline import PipelineConfig, run_pipeline


def _stage_id(value: str) -> int:
    upper = value.strip().upper()
    if upper.isdigit():
        return int(upper)
    for stage_id, name in STAGE_NAMES.items():
        if name == upper:
            return stage_id
    raise argparse.ArgumentTypeError(f"Unknown stage: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inertial Navigation System for ArduPilot DataFlash logs"
    )
    parser.add_argument("log_path", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write the resulting trajectory CSV (timestamp,x,y,z).",
    )
    parser.add_argument(
        "--start-stage",
        type=_stage_id,
        default=_stage_id("PAD_IDLE"),
        help="Flight stage defining t=0 (PAD_IDLE/BOOST/COAST/APOGEE/DESCENT/LANDED).",
    )
    parser.add_argument(
        "--end-stage",
        type=_stage_id,
        default=_stage_id("LANDED"),
        help="Flight stage defining the end of the processed window.",
    )
    parser.add_argument(
        "--fallback-end-stage",
        type=_stage_id,
        default=None,
        help="Fallback end stage if --end-stage is missing (default: DESCENT).",
    )
    parser.add_argument(
        "--calibration-window",
        type=float,
        default=2.0,
        help="Duration (s) of the static pre-flight window for gyro bias.",
    )
    parser.add_argument(
        "--latitude",
        type=float,
        default=49.64,
        help="Latitude of the launch site in degrees (default: Ukraine ~49.64°).",
    )
    parser.add_argument(
        "--target-hz",
        type=float,
        default=500.0,
        help="Target re-sampled IMU rate (default: 500 Hz).",
    )
    parser.add_argument(
        "--no-gps",
        action="store_true",
        help="Skip post-processing comparison to GPS ground truth.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write a JSON summary with validation metrics.",
    )
    args = parser.parse_args()

    fallback = tuple()
    if args.fallback_end_stage is not None:
        fallback = (args.fallback_end_stage,)
    else:
        fallback = (_stage_id("DESCENT"),)

    config = PipelineConfig(
        start_stage=args.start_stage,
        end_stage=args.end_stage,
        fallback_end_stages=fallback,
        calibration_window_s=args.calibration_window,
        latitude_deg=args.latitude,
        target_imu_hz=args.target_hz,
        output_csv=args.output,
        compare_to_gps=not args.no_gps,
    )

    result = run_pipeline(args.log_path, config)
    print(result.summary)

    if args.summary_json is not None:
        import json

        payload: dict[str, object] = {
            "calibration": result.calibration_report,
            "trajectory_csv": str(args.output) if args.output else None,
            "samples": int(result.navigation.time_s.size),
        }
        if result.validation is not None:
            v = result.validation
            payload["validation"] = {
                "shape_error_xy_m": v.shape_error_xy_m,
                "shape_endpoint_m": v.shape_endpoint_m,
                "shape_rotation_deg": v.shape_rotation_deg,
                "shape_scale": v.shape_scale,
                "turning_count_truth": v.turning_count_truth,
                "turning_count_estimate": v.turning_count_estimate,
                "turning_count_error": v.turning_count_error,
                "path_length_ratio": v.path_length_ratio,
                "speed_correlation": v.speed_correlation,
                "speed_profile_rms_ms": v.speed_profile_rms_ms,
                "mean_absolute_z_error_m": v.mean_absolute_z_error_m,
                "max_absolute_z_error_m": v.max_absolute_z_error_m,
            }
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
