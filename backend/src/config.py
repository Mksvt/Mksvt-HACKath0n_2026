from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, Field, model_validator


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class FrameConfig(BaseModel):
    convention: Literal["ENU"] = "ENU"


class TimestampConfig(BaseModel):
    resample_hz: float = Field(default=200.0, gt=0.0)
    timeline_mode: Literal["overlap", "union"] = "overlap"
    interpolation_limit_s: float = Field(default=0.03, gt=0.0)
    max_gap_s: float = Field(default=0.25, gt=0.0)


class FilterConfig(BaseModel):
    imu_lowpass_hz: float = Field(default=45.0, gt=0.0)
    baro_lowpass_hz: float = Field(default=1.0, gt=0.0)
    butterworth_order: int = Field(default=2, ge=1, le=6)
    hampel_window: int = Field(default=11, ge=3)
    outlier_sigma: float = Field(default=6.0, gt=0.0)


class StationaryConfig(BaseModel):
    initial_alignment_s: float = Field(default=2.0, gt=0.0)
    accel_norm_threshold_mps2: float = Field(default=0.30, gt=0.0)
    gyro_norm_threshold_rps: float = Field(default=0.04, gt=0.0)
    min_duration_s: float = Field(default=0.15, gt=0.0)


class ImuFusionConfig(BaseModel):
    mode: Literal["weighted_mean", "median"] = "weighted_mean"
    weights: dict[str, float] = Field(default_factory=lambda: {"0": 1.0, "1": 1.0, "2": 1.0})


class BaroFusionConfig(BaseModel):
    mode: Literal["weighted_mean", "median"] = "weighted_mean"
    weights: dict[str, float] = Field(default_factory=lambda: {"0": 1.0, "1": 1.0})
    smoothing_alpha: float = Field(default=0.25, gt=0.0, le=1.0)
    max_disagreement_m: float = Field(default=6.0, gt=0.0)
    sea_level_pressure_pa: float = Field(default=101325.0, gt=50000.0)


class NavigationConfig(BaseModel):
    gravity_mps2: float = Field(default=9.80665, gt=9.0, lt=10.0)
    zupt_gain: float = Field(default=1.0, ge=0.0, le=1.0)
    zaru_gain: float = Field(default=0.03, ge=0.0, le=1.0)
    attitude_accel_gain: float = Field(default=0.18, ge=0.0, le=1.0)
    attitude_accel_gate_mps2: float = Field(default=1.5, gt=0.0)
    acc_bias_adapt_gain: float = Field(default=0.02, ge=0.0, le=1.0)
    enable_zaru: bool = True


class EkfConfig(BaseModel):
    q_z: float = Field(default=0.05, gt=0.0)
    q_vz: float = Field(default=0.6, gt=0.0)
    q_ba: float = Field(default=0.002, gt=0.0)
    r_baro: float = Field(default=2.0, gt=0.0)


class OutputConfig(BaseModel):
    save_plots: bool = True
    save_plotly_html: bool = False
    save_diagnostics: bool = True
    run_report_name: str = "run_report.md"


class AppConfig(BaseModel):
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    frame: FrameConfig = Field(default_factory=FrameConfig)
    timestamp: TimestampConfig = Field(default_factory=TimestampConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    stationary: StationaryConfig = Field(default_factory=StationaryConfig)
    imu_fusion: ImuFusionConfig = Field(default_factory=ImuFusionConfig)
    baro_fusion: BaroFusionConfig = Field(default_factory=BaroFusionConfig)
    navigation: NavigationConfig = Field(default_factory=NavigationConfig)
    ekf: EkfConfig = Field(default_factory=EkfConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _validate_weights(self) -> "AppConfig":
        for key, value in self.imu_fusion.weights.items():
            if value < 0:
                raise ValueError(f"IMU weight for {key} must be non-negative")
        for key, value in self.baro_fusion.weights.items():
            if value < 0:
                raise ValueError(f"BARO weight for {key} must be non-negative")
        return self


def load_config(path: str | Path) -> AppConfig:
    """Load YAML config into a strongly-typed config object."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}

    return AppConfig.model_validate(raw)
