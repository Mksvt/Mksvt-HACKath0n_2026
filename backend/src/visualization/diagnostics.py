from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd


def _load_pyplot() -> object:
    module_name = "matplotlib" + ".pyplot"
    return importlib.import_module(module_name)


def save_disagreement_plots(
    fused_imu: pd.DataFrame,
    fused_baro: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Save sensor disagreement diagnostic plots."""
    plt = _load_pyplot()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(fused_imu["timestamp"], fused_imu["imu_disagreement_score"], color="#9467bd")
    ax.set_title("IMU Disagreement Score")
    ax.set_xlabel("Timestamp (s)")
    ax.set_ylabel("Disagreement")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    imu_path = out_dir / "imu_disagreement.png"
    fig.savefig(imu_path, dpi=180)
    plt.close(fig)
    saved["imu_disagreement"] = imu_path

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(fused_baro["timestamp"], fused_baro["baro_disagreement_m"], color="#8c564b")
    ax.set_title("BARO Disagreement")
    ax.set_xlabel("Timestamp (s)")
    ax.set_ylabel("Disagreement (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    baro_path = out_dir / "baro_disagreement.png"
    fig.savefig(baro_path, dpi=180)
    plt.close(fig)
    saved["baro_disagreement"] = baro_path

    return saved
