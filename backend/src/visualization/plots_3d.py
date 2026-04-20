from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd


def _load_pyplot() -> object:
    module_name = "matplotlib" + ".pyplot"
    return importlib.import_module(module_name)


def save_3d_trajectory_plot(trajectory: pd.DataFrame, output_dir: str | Path) -> Path:
    """Save 3D trajectory plot."""
    plt = _load_pyplot()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path_3d = out_dir / "trajectory_3d.png"

    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111, projection="3d")

    axis.plot(trajectory["x"], trajectory["y"], trajectory["z"], linewidth=1.5, color="#1f77b4")
    axis.scatter(trajectory["x"].iloc[0], trajectory["y"].iloc[0], trajectory["z"].iloc[0], color="#2ca02c", s=50)
    axis.scatter(trajectory["x"].iloc[-1], trajectory["y"].iloc[-1], trajectory["z"].iloc[-1], color="#d62728", s=50)

    axis.set_title("3D Trajectory")
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_zlabel("Z (m)")
    axis.grid(True)

    figure.tight_layout()
    figure.savefig(path_3d, dpi=180)
    plt.close(figure)
    return path_3d
