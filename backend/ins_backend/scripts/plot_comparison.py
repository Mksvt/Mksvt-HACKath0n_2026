"""Render INS vs GPS comparison plots using shape-invariant alignment.

The challenge is GPS-denied, so we cannot observe absolute position or
absolute yaw from IMU + barometer alone. This means the *shape* of the
flown trajectory is what matters -- not the NED coordinates.

Each log produces four panels:

    1. **INS raw vs GPS** - horizontal path in the local NED frame as
       it comes out of the filter. The unobservable origin+yaw are
       visible as a rigid offset + rotation. Provided for reference.
    2. **INS shape-aligned vs GPS** - INS path after a 2-D Procrustes
       alignment (translation + rotation + isotropic scale) onto the
       GPS truth. If the filter followed the right track, the two
       lines should nearly overlap.
    3. **Speed profile** - magnitude of the horizontal velocity vs
       time, GPS vs INS. Shape-invariant: no rotation / translation /
       scale can change a speed profile.
    4. **Altitude vs time** - barometer-fused Z channel, directly
       comparable without alignment.

The header of the figure reports the shape-invariant metrics we now
use as the success criterion (shape error, path length ratio, turning
event count, speed correlation).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

_CACHE = Path(".matplotlib-cache")
_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE.resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ins.parser import STAGE_NAMES
from ins.pipeline import PipelineConfig, run_pipeline


def _stage_id(value: str) -> int:
    upper = value.strip().upper()
    if upper.isdigit():
        return int(upper)
    for stage_id, name in STAGE_NAMES.items():
        if name == upper:
            return stage_id
    raise argparse.ArgumentTypeError(f"Unknown stage: {value}")


def _ned_to_xy(ned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (East, North) for plotting with East on the X axis."""
    return ned[:, 1], ned[:, 0]


def _set_equal_xy(ax, *xy_pairs: tuple[np.ndarray, np.ndarray]) -> None:
    xs = np.concatenate([p[0] for p in xy_pairs])
    ys = np.concatenate([p[1] for p in xy_pairs])
    cx, cy = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.55 + 1.0
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")


def _plot_xy(ax, gps_xy, est_xy, title, label_est="INS", launch_note: str = "") -> None:
    g_x, g_y = gps_xy
    e_x, e_y = est_xy
    ax.plot(g_x, g_y, color="#2ca02c", linewidth=2.4, label="GPS ground truth", alpha=0.9)
    ax.plot(e_x, e_y, color="#d62728", linewidth=1.8, label=label_est, alpha=0.85)
    ax.scatter([g_x[0]], [g_y[0]], color="#2ca02c", s=80,
               edgecolors="black", zorder=5, label="GPS start")
    ax.scatter([e_x[0]], [e_y[0]], color="#d62728", s=80,
               edgecolors="black", marker="^", zorder=5, label=f"{label_est} start")
    ax.scatter([g_x[-1]], [g_y[-1]], color="#1f77b4", s=80,
               edgecolors="black", zorder=5, label="GPS end")
    ax.scatter([e_x[-1]], [e_y[-1]], color="#ff7f0e", s=80,
               edgecolors="black", marker="^", zorder=5, label=f"{label_est} end")
    _set_equal_xy(ax, gps_xy, est_xy)
    ax.set_title(title)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    if launch_note:
        ax.text(0.02, 0.98, launch_note, transform=ax.transAxes,
                fontsize=7, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))


def _speed_profile(time_s: np.ndarray, ned: np.ndarray, hz: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (time_s, |v_horizontal|) resampled to a regular grid.

    We resample onto a fixed-rate grid before differentiating so that
    irregular-sample jitter (common in the raw IMU stream) does not
    produce huge spikes in the finite-difference estimate.
    """
    if time_s.size < 2 or time_s[-1] <= time_s[0]:
        return time_s, np.zeros_like(time_s)
    t_uniform = np.arange(time_s[0], time_s[-1], 1.0 / hz)
    if t_uniform.size < 2:
        return time_s, np.zeros_like(time_s)
    n = np.interp(t_uniform, time_s, ned[:, 0])
    e = np.interp(t_uniform, time_s, ned[:, 1])
    dt = 1.0 / hz
    vN = np.gradient(n, dt)
    vE = np.gradient(e, dt)
    return t_uniform, np.sqrt(vN * vN + vE * vE)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-stage", type=_stage_id, default=_stage_id("PAD_IDLE"))
    parser.add_argument("--end-stage", type=_stage_id, default=_stage_id("LANDED"))
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    fallback = (_stage_id("DESCENT"),)
    cfg = PipelineConfig(
        start_stage=args.start_stage,
        end_stage=args.end_stage,
        fallback_end_stages=fallback,
        output_csv=args.csv,
    )
    res = run_pipeline(args.log_path, cfg)
    if res.validation is None or res.gps_truth_ned is None:
        raise RuntimeError("Log has no GPS ground truth; nothing to compare.")

    gps_xy = _ned_to_xy(res.gps_truth_ned)
    ins_xy = _ned_to_xy(res.navigation.position_ned)
    aligned_xy = (
        _ned_to_xy(res.aligned_position_ned)
        if res.aligned_position_ned is not None
        else ins_xy
    )

    v = res.validation
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    ax_raw, ax_aligned = axes[0, 0], axes[0, 1]
    ax_speed, ax_z = axes[1, 0], axes[1, 1]

    # -- 1. Raw (pre-alignment) --
    raw_note = (
        "Raw INS output.\n"
        "Origin and yaw are unobservable\n"
        "from IMU+barometer only, so a\n"
        "rigid offset+rotation w.r.t. GPS\n"
        "is expected and meaningless."
    )
    _plot_xy(
        ax_raw, gps_xy, ins_xy,
        f"Raw INS vs GPS\nraw endpoint = {v.endpoint_error_xy_m:.0f} m, "
        f"raw RMS XY = {v.rms_crosstrack_xy_m:.0f} m",
        launch_note=raw_note,
    )

    # -- 2. Shape-aligned --
    shape_note = (
        f"Procrustes alignment:\n"
        f"rotation  = {v.shape_rotation_deg:+.1f} deg\n"
        f"scale     = {v.shape_scale:.3f}\n"
        f"translate = ({v.shape_translation_m[0]:+.0f}, {v.shape_translation_m[1]:+.0f}) m"
    )
    _plot_xy(
        ax_aligned, gps_xy, aligned_xy,
        f"Shape-aligned INS vs GPS\nshape error = {v.shape_error_xy_m:.0f} m, "
        f"endpoint after align = {v.shape_endpoint_m:.0f} m",
        label_est="INS (aligned)",
        launch_note=shape_note,
    )

    # -- 3. Speed profile --
    # GPS: derive from resampled position (GPS has no velocity channel
    # in our parsed log). INS: take the filter's velocity directly to
    # avoid artificial spikes from per-sample position jumps caused by
    # the baro Kalman update.
    g_t, g_v = _speed_profile(res.gps_truth_time_s, res.gps_truth_ned)
    # Resample the INS velocity (already smoothed by the filter) onto
    # a 5 Hz grid so the two traces share a comparable visual density.
    t0 = res.navigation.time_s[0]
    t1 = res.navigation.time_s[-1]
    i_t = np.arange(t0, t1, 0.2)
    vN = np.interp(i_t, res.navigation.time_s, res.navigation.velocity_ned[:, 0])
    vE = np.interp(i_t, res.navigation.time_s, res.navigation.velocity_ned[:, 1])
    i_v = np.sqrt(vN * vN + vE * vE)
    ax_speed.plot(g_t, g_v, color="#2ca02c", linewidth=2.2, label="GPS speed")
    ax_speed.plot(i_t, i_v, color="#d62728", linewidth=1.5, label="INS speed")
    ax_speed.set_title(
        f"Horizontal speed profile (shape-invariant)\n"
        f"speed correlation = {v.speed_correlation:.2f}, "
        f"path length ratio = {v.path_length_ratio:.2f}"
    )
    ax_speed.set_xlabel("Time (s)")
    ax_speed.set_ylabel("|v_horizontal| (m/s)")
    ax_speed.grid(True, linestyle="--", alpha=0.4)
    ax_speed.legend(loc="best")

    # -- 4. Altitude --
    ax_z.plot(res.gps_truth_time_s, -res.gps_truth_ned[:, 2],
              color="#2ca02c", linewidth=2.2, label="GPS altitude")
    ax_z.plot(res.navigation.time_s, -res.navigation.position_ned[:, 2],
              color="#d62728", linewidth=1.5, label="INS altitude")
    ax_z.set_title(f"Altitude vs time (barometer-fused)\n"
                   f"mean Z err = {v.mean_absolute_z_error_m:.1f} m, "
                   f"max = {v.max_absolute_z_error_m:.1f} m")
    ax_z.set_xlabel("Time (s)")
    ax_z.set_ylabel("Up (m)")
    ax_z.grid(True, linestyle="--", alpha=0.4)
    ax_z.legend(loc="best")

    header = (
        f"{args.log_path.name}   |   "
        f"shape error = {v.shape_error_xy_m:.0f} m   |   "
        f"turning events = {v.turning_count_estimate} "
        f"(truth {v.turning_count_truth})   |   "
        f"length ratio = {v.path_length_ratio:.2f}   |   "
        f"speed corr = {v.speed_correlation:.2f}"
    )
    fig.suptitle(header, fontsize=13, y=0.995)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved comparison plot to {args.output}")
    print(f"  shape error    : {v.shape_error_xy_m:.1f} m")
    print(f"  shape rotation : {v.shape_rotation_deg:+.1f} deg")
    print(f"  shape scale    : {v.shape_scale:.3f}")
    print(f"  length ratio   : {v.path_length_ratio:.3f}")
    print(f"  turning events : INS={v.turning_count_estimate}, truth={v.turning_count_truth}")
    print(f"  speed corr.    : {v.speed_correlation:.2f}")
    print(f"  mean Z error   : {v.mean_absolute_z_error_m:.2f} m")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
