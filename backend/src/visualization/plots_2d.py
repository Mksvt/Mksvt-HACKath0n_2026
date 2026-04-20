from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd


def _load_pyplot() -> object:
    module_name = "matplotlib" + ".pyplot"
    return importlib.import_module(module_name)


def _new_figure() -> tuple[object, object]:
    plt = _load_pyplot()
    fig, ax = plt.subplots(figsize=(9, 6))
    return fig, ax


def save_core_2d_plots(
    trajectory: pd.DataFrame,
    state_history: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save required 2D plots: XY, Z(t), and velocity(t)."""
    plt = _load_pyplot()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}

    fig, ax = _new_figure()
    ax.plot(trajectory["x"], trajectory["y"], linewidth=1.5, color="#1f77b4")
    ax.scatter(trajectory["x"].iloc[0], trajectory["y"].iloc[0], color="#2ca02c", label="start")
    ax.scatter(trajectory["x"].iloc[-1], trajectory["y"].iloc[-1], color="#d62728", label="finish")
    ax.set_title("Trajectory XY")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    path_xy = out_dir / "trajectory_xy.png"
    fig.savefig(path_xy, dpi=180)
    plt.close(fig)
    saved["xy"] = path_xy

    fig, ax = _new_figure()
    ax.plot(trajectory["timestamp"], trajectory["z"], color="#ff7f0e")
    ax.set_title("Z vs Time")
    ax.set_xlabel("Timestamp (s)")
    ax.set_ylabel("Z (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    path_z = out_dir / "z_vs_time.png"
    fig.savefig(path_z, dpi=180)
    plt.close(fig)
    saved["z_time"] = path_z

    fig, ax = _new_figure()
    ax.plot(state_history["timestamp"], state_history["vx"], label="vx")
    ax.plot(state_history["timestamp"], state_history["vy"], label="vy")
    ax.plot(state_history["timestamp"], state_history["vz"], label="vz")
    ax.set_title("Velocity vs Time")
    ax.set_xlabel("Timestamp (s)")
    ax.set_ylabel("Velocity (m/s)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    path_v = out_dir / "velocity_vs_time.png"
    fig.savefig(path_v, dpi=180)
    plt.close(fig)
    saved["velocity_time"] = path_v

    return saved
