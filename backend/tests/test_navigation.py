from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.navigation.strapdown import run_navigation


def test_navigation_static_case_stays_near_origin():
    cfg = AppConfig()
    t = np.linspace(0.0, 5.0, 1001)

    fused_imu = pd.DataFrame(
        {
            "timestamp": t,
            "acc_x": np.zeros_like(t),
            "acc_y": np.zeros_like(t),
            "acc_z": np.full_like(t, cfg.navigation.gravity_mps2),
            "gyr_x": np.zeros_like(t),
            "gyr_y": np.zeros_like(t),
            "gyr_z": np.zeros_like(t),
            "acc_norm": np.full_like(t, cfg.navigation.gravity_mps2),
            "gyr_norm": np.zeros_like(t),
        }
    )

    fused_baro = pd.DataFrame(
        {
            "timestamp": t,
            "z_baro_raw_m": np.zeros_like(t),
            "z_baro_m": np.zeros_like(t),
            "z_baro_var": np.full_like(t, 0.5),
            "z_confidence": np.full_like(t, 2.0),
            "n_active_baro": np.ones_like(t),
            "baro_disagreement_m": np.zeros_like(t),
        }
    )

    result = run_navigation(fused_imu, fused_baro, cfg)
    final = result.trajectory.iloc[-1]

    assert abs(final["x"]) < 0.5
    assert abs(final["y"]) < 0.5
    assert abs(final["z"]) < 0.5
