"""Post-processing metrics comparing the INS trajectory to GPS ground truth.

The challenge is GPS-denied, which means the filter cannot observe:

    * the absolute **position** of the launch pad (the pad is the local
      origin, but there is no way to peg that origin to a geographic
      reference from the IMU + barometer alone);
    * the absolute **heading** (yaw) of the local frame (no magnetometer
      in the real-time loop, no GPS velocity);
    * any systematic **speed scale** bias that may come from accelerometer
      calibration residuals.

For validation we therefore compare the **shape** of the flown path,
not the raw NED coordinates. Concretely we apply a Procrustes-style
2-D alignment between INS and GPS that finds the translation, rotation
and (optionally) isotropic scale which minimises the sum of squared
errors, then report the residual as the "shape error":

    x_aligned = scale * R(yaw) * (x - x_mean) + y_mean

The vertical channel is handled separately (the barometer anchors it
to AGL so translation-only alignment is sufficient for Z).

Beyond that we also expose **shape-invariant features** that do not
depend on translation/rotation/scale at all:
    * number of turning events (direction reversals)
    * cumulative turning angle (how "wiggly" the path is)
    * normalised speed profile similarity
    * path-length ratio vs GPS

These features answer the question *"did my INS fly the SAME path,
just from a different starting point / rotation?"* rather than
*"did my INS match the GPS coordinates?"*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ValidationResult:
    """Shape-invariant validation metrics.

    Most consumers only need the four top-level numbers:
        - ``shape_error_xy_m`` : RMS distance between the two horizontal
          trajectories AFTER removing translation + rotation (+ optional
          scale). This is the "did we fly the same path" number.
        - ``shape_endpoint_m`` : Endpoint distance after the same
          alignment.
        - ``turning_count_error`` : Absolute difference in number of
          direction reversals (>60 deg turn events).
        - ``speed_profile_rms_ms`` : RMS difference between normalised
          speed profiles (resampled to the same time grid).

    The full raw metrics (pre-alignment) are still reported for
    completeness but should not be used as a success criterion because
    they mix in the unobservable yaw / origin.
    """

    # Pre-alignment (raw NED-frame) metrics, kept for backwards compat:
    endpoint_error_m: float
    endpoint_error_xy_m: float
    endpoint_error_z_m: float
    rms_crosstrack_m: float
    rms_crosstrack_xy_m: float
    mean_absolute_z_error_m: float
    max_absolute_z_error_m: float
    ground_truth_distance_m: float
    estimated_distance_m: float

    # Post-alignment (shape-only) metrics:
    shape_error_xy_m: float  # RMS distance after Procrustes alignment
    shape_endpoint_m: float  # endpoint distance after alignment
    shape_rotation_deg: float  # yaw that best aligns INS with GPS
    shape_translation_m: tuple[float, float]  # (dx_N, dy_E) translation
    shape_scale: float  # isotropic scale factor (1.0 = no scale)

    # Pure shape-invariant features:
    turning_count_truth: int
    turning_count_estimate: int
    turning_count_error: int
    cumulative_turning_truth_deg: float
    cumulative_turning_estimate_deg: float
    cumulative_turning_error_deg: float
    path_length_ratio: float  # estimated / truth
    speed_profile_rms_ms: float  # RMS of (|v_est|(t) - |v_truth|(t))
    speed_correlation: float  # Pearson correlation between speed profiles


# ---------------------------------------------------------------------------
# Core geometric utilities
# ---------------------------------------------------------------------------


def _polyline_distance(point: np.ndarray, polyline: np.ndarray) -> float:
    if polyline.shape[0] < 2:
        diffs = polyline - point
        return float(np.linalg.norm(diffs, axis=1).min())
    p0 = polyline[:-1]
    p1 = polyline[1:]
    segment = p1 - p0
    denom = (segment * segment).sum(axis=1)
    denom_safe = np.where(denom > 0, denom, 1.0)
    t = ((point - p0) * segment).sum(axis=1) / denom_safe
    t = np.clip(t, 0.0, 1.0)
    closest = p0 + (t[:, None] * segment)
    distances = np.linalg.norm(closest - point, axis=1)
    return float(distances.min())


def _distance_to_polyline_many(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    if polyline.shape[0] < 2:
        return np.array([], dtype=np.float64)
    p0 = polyline[:-1]
    p1 = polyline[1:]
    segment = p1 - p0
    denom = (segment * segment).sum(axis=1)
    denom_safe = np.where(denom > 0.0, denom, 1.0)
    distances = np.zeros(points.shape[0])
    for i, point in enumerate(points):
        t = ((point - p0) * segment).sum(axis=1) / denom_safe
        t = np.clip(t, 0.0, 1.0)
        closest = p0 + (t[:, None] * segment)
        diffs = closest - point
        distances[i] = np.min(np.linalg.norm(diffs, axis=1))
    return distances


def _resample_polyline(
    time_s: np.ndarray,
    xy: np.ndarray,
    target_time: np.ndarray,
) -> np.ndarray:
    """Linear interpolation of a 2-D polyline onto a common time grid."""
    out = np.zeros((target_time.size, xy.shape[1]))
    for k in range(xy.shape[1]):
        out[:, k] = np.interp(target_time, time_s, xy[:, k])
    return out


# ---------------------------------------------------------------------------
# Procrustes alignment (translation + rotation + optional scale)
# ---------------------------------------------------------------------------


def procrustes_align_xy(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    allow_scale: bool = True,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Rigidly (+ optional scale) align ``src_xy`` onto ``dst_xy``.

    Both inputs must have the same shape ``(N, 2)`` and be sampled on
    the same (virtual) time grid. Returns ``(aligned, theta_rad,
    translation, scale)``.

    Uses the closed-form SVD solution for the orthogonal Procrustes
    problem (Umeyama, 1991).
    """
    if src_xy.shape != dst_xy.shape:
        raise ValueError("src and dst must have the same shape")
    if src_xy.shape[0] < 2:
        return src_xy.copy(), 0.0, np.zeros(2), 1.0

    src_mean = src_xy.mean(axis=0)
    dst_mean = dst_xy.mean(axis=0)
    src_centered = src_xy - src_mean
    dst_centered = dst_xy - dst_mean

    # Cross-covariance matrix
    H = src_centered.T @ dst_centered
    U, S, Vt = np.linalg.svd(H)

    # Ensure a proper rotation (det = +1). If the log contains a
    # "mirror image" of the reference, SVD would return det = -1;
    # flipping the last singular vector keeps us in SO(2).
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1.0
    R = Vt.T @ D @ U.T
    theta = float(np.arctan2(R[1, 0], R[0, 0]))

    if allow_scale:
        src_var = float(np.sum(src_centered**2))
        if src_var <= 0:
            scale = 1.0
        else:
            scale = float(np.sum(S * np.diag(D))) / src_var
    else:
        scale = 1.0

    translation = dst_mean - scale * (R @ src_mean)
    aligned = scale * (src_centered @ R.T) + dst_mean
    return aligned, theta, translation, scale


# ---------------------------------------------------------------------------
# Shape-invariant features: turning count, cumulative turn, speed profile
# ---------------------------------------------------------------------------


def _turning_features(
    time_s: np.ndarray,
    xy: np.ndarray,
    min_segment_m: float = 5.0,
    min_turn_deg: float = 30.0,
) -> tuple[int, float]:
    """Count direction-reversal events and cumulative turning angle.

    The trajectory is decimated to segments of at least ``min_segment_m``
    so that tiny GPS / IMU jitter is ignored. A "turn" is a direction
    change of at least ``min_turn_deg`` between consecutive segments.
    """
    if xy.shape[0] < 3:
        return 0, 0.0

    # Keep only vertices that are at least min_segment_m apart.
    keep_idx = [0]
    for i in range(1, xy.shape[0]):
        if np.linalg.norm(xy[i] - xy[keep_idx[-1]]) >= min_segment_m:
            keep_idx.append(i)
    if len(keep_idx) < 3:
        return 0, 0.0

    pts = xy[keep_idx]
    seg = np.diff(pts, axis=0)
    angles = np.arctan2(seg[:, 1], seg[:, 0])
    turns = np.diff(np.unwrap(angles))
    turn_deg = np.degrees(turns)

    turn_events = int(np.sum(np.abs(turn_deg) > min_turn_deg))
    cumulative_deg = float(np.sum(np.abs(turn_deg)))
    return turn_events, cumulative_deg


def _speed_profile(
    time_s: np.ndarray,
    xy: np.ndarray,
    resample_hz: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal speed resampled to a common grid."""
    if xy.shape[0] < 2 or time_s[-1] <= time_s[0]:
        return np.zeros(0), np.zeros(0)
    target_t = np.arange(time_s[0], time_s[-1], 1.0 / resample_hz)
    if target_t.size < 2:
        return np.zeros(0), np.zeros(0)

    resampled = _resample_polyline(time_s, xy, target_t)
    dt = np.gradient(target_t)
    dxy = np.gradient(resampled, axis=0)
    speed = np.linalg.norm(dxy / dt[:, None], axis=1)
    return target_t, speed


def _speed_similarity(
    truth_time: np.ndarray,
    truth_xy: np.ndarray,
    est_time: np.ndarray,
    est_xy: np.ndarray,
) -> tuple[float, float]:
    """Return (RMS difference, Pearson correlation) of speed profiles.

    Both trajectories are resampled to a common 5 Hz grid over their
    overlapping time window before the comparison.
    """
    t0 = max(truth_time[0], est_time[0])
    t1 = min(truth_time[-1], est_time[-1])
    if t1 - t0 <= 1.0:
        return float("nan"), float("nan")

    target_t = np.arange(t0, t1, 0.2)  # 5 Hz
    truth_resampled = _resample_polyline(truth_time, truth_xy, target_t)
    est_resampled = _resample_polyline(est_time, est_xy, target_t)

    _, v_truth = _speed_profile(target_t, truth_resampled, resample_hz=5.0)
    _, v_est = _speed_profile(target_t, est_resampled, resample_hz=5.0)
    if v_truth.size == 0 or v_est.size == 0:
        return float("nan"), float("nan")

    n = min(v_truth.size, v_est.size)
    v_truth = v_truth[:n]
    v_est = v_est[:n]
    rms = float(np.sqrt(np.mean((v_est - v_truth) ** 2)))
    if v_truth.std() > 1e-6 and v_est.std() > 1e-6:
        corr = float(np.corrcoef(v_truth, v_est)[0, 1])
    else:
        corr = float("nan")
    return rms, corr


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------


def validate_trajectory(
    estimate_time_s: np.ndarray,
    estimate_ned: np.ndarray,
    truth_time_s: np.ndarray,
    truth_ned: np.ndarray,
    allow_scale: bool = True,
) -> ValidationResult:
    """Compute pre- and post-alignment validation metrics.

    Parameters
    ----------
    estimate_time_s, estimate_ned:
        INS trajectory (time in seconds, position in local NED meters).
    truth_time_s, truth_ned:
        GPS ground truth (same frame and units).
    allow_scale:
        If True, the Procrustes alignment also fits an isotropic scale.
        Leaving this on is usually the right choice because the
        magnitude of the integrated velocity depends on the unobservable
        accelerometer scale factor.
    """
    if estimate_ned.size == 0 or truth_ned.size == 0:
        raise ValueError("validation requires non-empty trajectories")

    # -- raw (pre-alignment) metrics -------------------------------------
    end_time = float(min(estimate_time_s[-1], truth_time_s[-1]))
    truth_idx_end = int(np.searchsorted(truth_time_s, end_time))
    truth_idx_end = max(0, min(truth_idx_end, truth_ned.shape[0] - 1))
    truth_end = truth_ned[truth_idx_end]
    est_idx_end = int(np.searchsorted(estimate_time_s, end_time))
    est_idx_end = max(0, min(est_idx_end, estimate_ned.shape[0] - 1))
    est_end = estimate_ned[est_idx_end]
    endpoint_diff = est_end - truth_end
    endpoint_error = float(np.linalg.norm(endpoint_diff))
    endpoint_error_xy = float(np.linalg.norm(endpoint_diff[:2]))
    endpoint_error_z = float(abs(endpoint_diff[2]))

    distances_3d = _distance_to_polyline_many(estimate_ned, truth_ned)
    distances_xy = _distance_to_polyline_many(estimate_ned[:, :2], truth_ned[:, :2])
    rms_3d = float(np.sqrt(np.mean(distances_3d**2))) if distances_3d.size else float("nan")
    rms_xy = float(np.sqrt(np.mean(distances_xy**2))) if distances_xy.size else float("nan")

    z_truth_interp = np.interp(estimate_time_s, truth_time_s, truth_ned[:, 2])
    z_error = np.abs(estimate_ned[:, 2] - z_truth_interp)
    mean_z = float(z_error.mean())
    max_z = float(z_error.max())

    truth_distance = float(np.sum(np.linalg.norm(np.diff(truth_ned, axis=0), axis=1)))
    est_distance = float(np.sum(np.linalg.norm(np.diff(estimate_ned, axis=0), axis=1)))

    # -- Procrustes alignment in XY --------------------------------------
    # Resample both onto a shared time grid (5 Hz) inside the overlap
    # window, so that the alignment weight is uniform in time rather
    # than biased towards the higher-rate stream.
    t0 = max(estimate_time_s[0], truth_time_s[0])
    t1 = min(estimate_time_s[-1], truth_time_s[-1])
    shape_error = float("nan")
    shape_endpoint = float("nan")
    theta = 0.0
    translation = np.zeros(2)
    scale = 1.0
    if t1 - t0 > 1.0:
        target_t = np.arange(t0, t1, 0.2)  # 5 Hz
        est_resampled = _resample_polyline(estimate_time_s, estimate_ned[:, :2], target_t)
        truth_resampled = _resample_polyline(truth_time_s, truth_ned[:, :2], target_t)
        aligned, theta, translation, scale = procrustes_align_xy(
            est_resampled, truth_resampled, allow_scale=allow_scale
        )
        diffs = aligned - truth_resampled
        shape_error = float(np.sqrt(np.mean(np.sum(diffs**2, axis=1))))
        shape_endpoint = float(np.linalg.norm(aligned[-1] - truth_resampled[-1]))

    # -- Shape-invariant features ----------------------------------------
    t_count, cum_turn = _turning_features(truth_time_s, truth_ned[:, :2])
    e_count, cum_turn_e = _turning_features(estimate_time_s, estimate_ned[:, :2])
    speed_rms, speed_corr = _speed_similarity(
        truth_time_s, truth_ned[:, :2],
        estimate_time_s, estimate_ned[:, :2],
    )

    length_ratio = est_distance / truth_distance if truth_distance > 0 else float("nan")

    return ValidationResult(
        endpoint_error_m=endpoint_error,
        endpoint_error_xy_m=endpoint_error_xy,
        endpoint_error_z_m=endpoint_error_z,
        rms_crosstrack_m=rms_3d,
        rms_crosstrack_xy_m=rms_xy,
        mean_absolute_z_error_m=mean_z,
        max_absolute_z_error_m=max_z,
        ground_truth_distance_m=truth_distance,
        estimated_distance_m=est_distance,
        shape_error_xy_m=shape_error,
        shape_endpoint_m=shape_endpoint,
        shape_rotation_deg=float(np.degrees(theta)),
        shape_translation_m=(float(translation[0]), float(translation[1])),
        shape_scale=float(scale),
        turning_count_truth=int(t_count),
        turning_count_estimate=int(e_count),
        turning_count_error=int(abs(e_count - t_count)),
        cumulative_turning_truth_deg=float(cum_turn),
        cumulative_turning_estimate_deg=float(cum_turn_e),
        cumulative_turning_error_deg=float(abs(cum_turn_e - cum_turn)),
        path_length_ratio=float(length_ratio),
        speed_profile_rms_ms=float(speed_rms),
        speed_correlation=float(speed_corr),
    )


def format_result(result: ValidationResult) -> str:
    return (
        "Shape error (aligned)   : {:.2f} m   <- primary metric (rotation-invariant)\n"
        "Shape endpoint          : {:.2f} m\n"
        "Best-fit rotation       : {:+.1f} deg\n"
        "Best-fit scale          : {:.3f}\n"
        "Best-fit translation    : ({:+.1f}, {:+.1f}) m\n"
        "Turning events          : estimate={}, truth={} (delta={})\n"
        "Cumulative turning      : estimate={:.0f} deg, truth={:.0f} deg (delta={:.0f})\n"
        "Path length ratio (E/T) : {:.3f}\n"
        "Speed profile RMS       : {:.2f} m/s (correlation={:.2f})\n"
        "Mean Z error            : {:.2f} m (max={:.2f} m)\n"
        "Raw endpoint (NED)      : {:.2f} m (xy={:.2f} m, z={:.2f} m)\n"
        "Raw RMS crosstrack XY   : {:.2f} m\n"
    ).format(
        result.shape_error_xy_m,
        result.shape_endpoint_m,
        result.shape_rotation_deg,
        result.shape_scale,
        result.shape_translation_m[0],
        result.shape_translation_m[1],
        result.turning_count_estimate,
        result.turning_count_truth,
        result.turning_count_error,
        result.cumulative_turning_estimate_deg,
        result.cumulative_turning_truth_deg,
        result.cumulative_turning_error_deg,
        result.path_length_ratio,
        result.speed_profile_rms_ms,
        result.speed_correlation,
        result.mean_absolute_z_error_m,
        result.max_absolute_z_error_m,
        result.endpoint_error_m,
        result.endpoint_error_xy_m,
        result.endpoint_error_z_m,
        result.rms_crosstrack_xy_m,
    )
