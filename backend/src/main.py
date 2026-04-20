from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.config import AppConfig, load_config
from src.pipeline import run_pipeline


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="INS + BARO trajectory reconstruction in GPS-denied mode",
    )
    parser.add_argument(
        "--imu",
        nargs="+",
        required=True,
        help="Path(s) to IMU CSV files, directory, or one ArduPilot .BIN file",
    )
    parser.add_argument(
        "--baro",
        nargs="*",
        default=[],
        help="Path(s) to BARO CSV files or directory. Optional when --imu points to .BIN",
    )
    parser.add_argument(
        "--out",
        default="data/outputs",
        help="Output directory for trajectories, diagnostics and plots",
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--gps-ground-truth",
        default=None,
        help="Optional GPS CSV for post-estimation evaluation only",
    )
    parser.add_argument(
        "--timestamp-unit",
        default="s",
        choices=["s", "ms", "us", "ns"],
        help="Timestamp unit in input files",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging level from config",
    )
    return parser


def _setup_logging(cfg: AppConfig, cli_level: str | None) -> None:
    level_name = cli_level or cfg.logging.level
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()

    cfg = load_config(args.config)
    _setup_logging(cfg, args.log_level)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = run_pipeline(
            cfg=cfg,
            imu_paths=args.imu,
            baro_paths=args.baro,
            output_dir=output_dir,
            timestamp_unit=args.timestamp_unit,
            gps_ground_truth=args.gps_ground_truth,
        )
    except Exception as exc:  # pylint: disable=broad-except
        logging.getLogger(__name__).exception("Pipeline failed: %s", exc)
        return 1

    logging.getLogger(__name__).info("Trajectory saved to: %s", result.trajectory_path)
    logging.getLogger(__name__).info("Run report saved to: %s", result.run_report_path)

    if result.evaluation_metrics:
        logging.getLogger(__name__).info("Evaluation metrics: %s", result.evaluation_metrics)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
