from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.fusion.imu_fusion import fuse_imus


def _make_imu(imu_id: int, bias: float) -> pd.DataFrame:
    t = np.linspace(0.0, 1.0, 201)
    return pd.DataFrame(
        {
            "timestamp": t,
            "imu_id": imu_id,
            "acc_x": np.zeros_like(t),
            "acc_y": np.zeros_like(t),
            "acc_z": np.full_like(t, 9.80665 + bias),
            "gyr_x": np.zeros_like(t),
            "gyr_y": np.zeros_like(t),
            "gyr_z": np.zeros_like(t),
        }
    )


def test_imu_fusion_weighted_mean_basic():
    cfg = AppConfig()
    cfg.imu_fusion.mode = "weighted_mean"
    cfg.imu_fusion.weights = {"0": 1.0, "1": 1.0, "2": 1.0}

    streams = [_make_imu(0, 0.0), _make_imu(1, 0.1), _make_imu(2, -0.1)]
    timeline = np.linspace(0.0, 1.0, 201)

    result = fuse_imus(streams, timeline, cfg)

    assert not result.fused.empty
    mean_acc_z = result.fused["acc_z"].mean()
    assert abs(mean_acc_z - 9.80665) < 0.02
    assert "imu_disagreement_score" in result.fused.columns
