from __future__ import annotations

import numpy as np

from src.config import EkfConfig


class VerticalEkf:
    """Minimal 1D vertical EKF over state [z, vz, b_az]."""

    def __init__(self, cfg: EkfConfig, initial_z: float = 0.0) -> None:
        self.cfg = cfg
        self.x = np.array([initial_z, 0.0, 0.0], dtype=float)
        self.p = np.diag([20.0, 10.0, 1.0]).astype(float)

    @property
    def z(self) -> float:
        return float(self.x[0])

    @property
    def vz(self) -> float:
        return float(self.x[1])

    @property
    def ba(self) -> float:
        return float(self.x[2])

    def predict(self, a_z_nav: float, dt: float) -> None:
        if dt <= 0.0:
            return

        a_corr = a_z_nav - self.x[2]
        self.x[0] += self.x[1] * dt + 0.5 * a_corr * dt * dt
        self.x[1] += a_corr * dt

        f = np.array(
            [
                [1.0, dt, -0.5 * dt * dt],
                [0.0, 1.0, -dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        q = np.diag(
            [
                self.cfg.q_z * dt,
                self.cfg.q_vz * dt,
                self.cfg.q_ba * dt,
            ]
        )
        self.p = f @ self.p @ f.T + q

    def update(self, z_baro: float, measurement_var: float | None = None) -> None:
        if not np.isfinite(z_baro):
            return

        h = np.array([[1.0, 0.0, 0.0]], dtype=float)
        r = self.cfg.r_baro if measurement_var is None else max(float(measurement_var), 1e-6)

        innovation = np.array([z_baro], dtype=float) - h @ self.x
        s = h @ self.p @ h.T + np.array([[r]], dtype=float)
        k = self.p @ h.T @ np.linalg.inv(s)

        self.x = self.x + (k @ innovation).reshape(-1)
        identity = np.eye(3, dtype=float)
        self.p = (identity - k @ h) @ self.p
