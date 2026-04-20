from __future__ import annotations

import numpy as np


def gravity_vector_nav(gravity_mps2: float, frame: str = "ENU") -> np.ndarray:
    """Return gravity acceleration vector in navigation frame."""
    if frame != "ENU":
        raise ValueError(f"Unsupported frame: {frame}")
    return np.array([0.0, 0.0, -gravity_mps2], dtype=float)
