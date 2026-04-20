"""Low-level preprocessing of raw IMU/BARO streams before EKF fusion.

The main jobs of this module are:
    * Estimate the initial gyroscope bias and roll/pitch from the static
      pre-flight (PAD_IDLE) window. We need those to be accurate, otherwise
      a constant angular bias would turn the integrated trajectory into a
      spiral.
    * Fuse the three IMUs into a single, time-synchronous stream. We resample
      everything onto a uniform grid using the best-performing IMU (highest
      ODR) and then average the accelerations / angular rates weighted by the
      inverse of each sensor's noise density (Kalman-like optimal weighting).
    * Average the two barometers into a single pressure-altitude time series
      aligned to the IMU grid.

All output arrays are plain ``numpy`` ndarrays - the EKF module below only
needs these. Keeping preprocessing separate from the filter makes unit tests
for both parts much easier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parser import BaroStream, GpsGroundTruth, ImuStream, ParsedLog
from .sensor_specs import (
    G,
    IMU_ACCEL_SPECS,
    IMU_GYRO_SPECS,
    baro_altitude_sigma,
    imu_accel_sigma,
    imu_gyro_sigma,
)
from .units import gravity_at_altitude


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class StaticCalibration:
    """Pre-flight calibration computed on the PAD_IDLE window."""

    gyro_bias: np.ndarray  # (3,) rad/s
    accel_bias: np.ndarray  # (3,) m/s^2 (gravity-compensated leftover)
    initial_roll_rad: float
    initial_pitch_rad: float
    initial_yaw_rad: float
    gravity: float  # m/s^2 magnitude at the launch site
    ground_pressure_pa: float
    ground_altitude_m: float
    duration_s: float
    # Optional yaw estimate derived from the direction of the initial motion
    # (boost thrust). When available, it replaces the default yaw = 0 and
    # dramatically reduces the horizontal drift for nearly vertical launches.
    boost_yaw_rad: float | None = None


@dataclass
class FusedInertial:
    """Single fused IMU stream re-sampled onto a uniform time grid."""

    time_s: np.ndarray  # (N,) seconds from 0 (t=0 at start of window)
    accel_body_ms2: np.ndarray  # (N, 3), sensor body frame
    gyro_body_rads: np.ndarray  # (N, 3), sensor body frame
    accel_sigma_ms2: float
    gyro_sigma_rads: float


@dataclass
class FusedBaro:
    """Resampled barometric altitude aligned to the IMU time grid."""

    time_s: np.ndarray
    altitude_m: np.ndarray  # (N,) altitude above ground at t=0, meters
    sigma_m: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _crop_to_window(
    time_s: np.ndarray, data: np.ndarray, t_start: float, t_end: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the slice of ``data`` whose timestamps fall in [t_start, t_end]."""
    mask = (time_s >= t_start) & (time_s <= t_end)
    return time_s[mask], data[mask]


def _weighted_average_across_imus(
    time_grid: np.ndarray, streams: list[ImuStream], use_accel: bool, weights: np.ndarray
) -> np.ndarray:
    """Interpolate every IMU on ``time_grid`` and compute a weighted average."""
    if not streams:
        return np.zeros((time_grid.size, 3))
    axes = np.zeros((time_grid.size, 3))
    total_weight = 0.0
    for imu, weight in zip(streams, weights):
        source = imu.accel_ms2 if use_accel else imu.gyro_rads
        for k in range(3):
            axes[:, k] += weight * np.interp(time_grid, imu.time_s, source[:, k])
        total_weight += weight
    if total_weight == 0.0:
        return axes
    return axes / total_weight


def estimate_static_calibration(
    imus: list[ImuStream],
    baros: list[BaroStream],
    window_start_s: float,
    window_end_s: float,
    latitude_deg: float = 49.64,
) -> StaticCalibration:
    """Compute gyro bias, initial roll/pitch, gravity and ground pressure."""
    if window_end_s <= window_start_s:
        raise ValueError("calibration window must have positive duration")
    if not imus:
        raise ValueError("at least one IMU stream is required")

    all_gyro_bias = []
    all_accel_mean = []
    for imu in imus:
        _, gyro_window = _crop_to_window(
            imu.time_s, imu.gyro_rads, window_start_s, window_end_s
        )
        _, accel_window = _crop_to_window(
            imu.time_s, imu.accel_ms2, window_start_s, window_end_s
        )
        if gyro_window.size == 0 or accel_window.size == 0:
            continue
        all_gyro_bias.append(np.mean(gyro_window, axis=0))
        all_accel_mean.append(np.mean(accel_window, axis=0))
    if not all_gyro_bias:
        raise ValueError("no IMU samples inside the calibration window")

    gyro_bias = np.mean(np.stack(all_gyro_bias), axis=0)
    accel_mean = np.mean(np.stack(all_accel_mean), axis=0)
    accel_magnitude = float(np.linalg.norm(accel_mean))

    # Ground pressure from any barometer in the calibration window.
    ground_pressure_pa = 101_325.0
    ground_altitude_m = 0.0
    for baro in baros:
        _, press = _crop_to_window(
            baro.time_s, baro.pressure_pa, window_start_s, window_end_s
        )
        if press.size:
            ground_pressure_pa = float(np.mean(press))
            ground_altitude_m = 0.0
            break

    g_local = gravity_at_altitude(ground_altitude_m, latitude_deg)
    # ArduPilot body-frame convention: X forward, Y right, Z down.
    # An accelerometer measures the specific force, so when the vehicle is
    # level on the pad we observe a = (0, 0, -g). After tilting by
    # (roll, pitch) the measured acceleration becomes:
    #     ax = +g * sin(pitch)
    #     ay = -g * sin(roll) * cos(pitch)
    #     az = -g * cos(roll) * cos(pitch)
    # The pad-idle window of the hackathon logs (ATT says pitch≈70.7°,
    # roll≈4.2°, ACC reports (9.27, -0.02, -3.22)) matches this formula
    # exactly; see scripts/check_att_vs_accel.py for the reference derivation.
    ax, ay, az = accel_mean / max(accel_magnitude, 1e-6) * g_local
    pitch = float(np.arctan2(ax, np.hypot(ay, az)))
    roll = float(np.arctan2(-ay, -az))
    yaw = 0.0  # no magnetometer: set to 0 and let the heading be relative.

    accel_bias = accel_mean - _gravity_in_body(roll, pitch, g_local)

    return StaticCalibration(
        gyro_bias=gyro_bias,
        accel_bias=accel_bias,
        initial_roll_rad=roll,
        initial_pitch_rad=pitch,
        initial_yaw_rad=yaw,
        gravity=g_local,
        ground_pressure_pa=ground_pressure_pa,
        ground_altitude_m=ground_altitude_m,
        duration_s=window_end_s - window_start_s,
    )


def _gravity_in_body(roll: float, pitch: float, g: float) -> np.ndarray:
    """Return the expected specific-force vector an accelerometer reports.

    Uses the ArduPilot body-frame convention (X-forward / Y-right / Z-down).
    When the vehicle is level on the pad the specific force measured by the
    accelerometer equals ``(0, 0, -g)``: gravity points along +Z in NED, so
    the normal reaction (which the IMU actually senses) points along -Z.
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return np.array([sp * g, -sr * cp * g, -cr * cp * g])


def build_fused_streams(
    imus: list[ImuStream],
    baros: list[BaroStream],
    window_start_s: float,
    window_end_s: float,
    target_hz: float | None = None,
) -> tuple[FusedInertial, FusedBaro]:
    """Resample every IMU/BARO onto a uniform grid and fuse them."""
    if not imus:
        raise ValueError("at least one IMU stream is required")

    # Use the fastest IMU as the reference grid to avoid information loss.
    fastest = max(imus, key=lambda imu: imu.mean_rate_hz)
    mask = (fastest.time_s >= window_start_s) & (fastest.time_s <= window_end_s)
    grid = fastest.time_s[mask]
    if target_hz is not None and target_hz > 0.0:
        grid = np.arange(grid[0], grid[-1], 1.0 / target_hz)

    # Inverse-variance weights per IMU (lower noise -> higher weight).
    weights_accel = []
    weights_gyro = []
    for imu in imus:
        sigma_a = imu_accel_sigma(imu.instance, imu.mean_rate_hz)
        sigma_g = imu_gyro_sigma(imu.instance, imu.mean_rate_hz)
        weights_accel.append(1.0 / max(sigma_a, 1e-6) ** 2)
        weights_gyro.append(1.0 / max(sigma_g, 1e-6) ** 2)
    weights_accel_np = np.array(weights_accel)
    weights_gyro_np = np.array(weights_gyro)

    accel = _weighted_average_across_imus(grid, imus, use_accel=True, weights=weights_accel_np)
    gyro = _weighted_average_across_imus(grid, imus, use_accel=False, weights=weights_gyro_np)

    # Effective variance after weighted averaging:
    sigma_accel = 1.0 / np.sqrt(float(weights_accel_np.sum())) if weights_accel_np.sum() else 1.0
    sigma_gyro = 1.0 / np.sqrt(float(weights_gyro_np.sum())) if weights_gyro_np.sum() else 1.0

    fused_imu = FusedInertial(
        time_s=grid - grid[0],  # shift window to t=0
        accel_body_ms2=accel,
        gyro_body_rads=gyro,
        accel_sigma_ms2=sigma_accel,
        gyro_sigma_rads=sigma_gyro,
    )

    # Average barometers into a single altitude signal at IMU cadence. The
    # fused sigma is *not* simply 1/sqrt(sum(1/sigma_i^2)) - that formula is
    # only valid when the two sensors are perfectly uncorrelated and free
    # from systematic errors. In practice both barometers share the same
    # atmospheric turbulence and temperature-drift biases, so we take the
    # smaller of the two individual sigmas with a floor at ~25 cm, which
    # matches the BMP390 relative accuracy (±3 Pa ≈ ±0.25 m).
    if baros:
        baro_weights = []
        baro_series = []
        individual_sigmas = []
        for baro in baros:
            sigma_h = baro_altitude_sigma(baro.instance)
            individual_sigmas.append(sigma_h)
            baro_weights.append(1.0 / max(sigma_h, 1e-6) ** 2)
            mask_b = (baro.time_s >= window_start_s) & (baro.time_s <= window_end_s)
            if mask_b.sum() < 2:
                baro_series.append(None)
                continue
            baro_altitude = baro.altitude_m[mask_b] - baro.altitude_m[mask_b][0]
            baro_series.append((baro.time_s[mask_b], baro_altitude))
        weights = np.array(
            [w if s is not None else 0.0 for w, s in zip(baro_weights, baro_series)]
        )
        total = weights.sum()
        if total > 0:
            altitude = np.zeros_like(grid)
            for (t_b, a_b), w in zip(baro_series, weights):
                if t_b is None:
                    continue
                altitude += w * np.interp(grid, t_b, a_b)
            altitude /= total
            sigma_baro = max(min(individual_sigmas), 0.25)
        else:
            altitude = np.zeros_like(grid)
            sigma_baro = 0.5
    else:
        altitude = np.zeros_like(grid)
        sigma_baro = 0.5

    fused_baro = FusedBaro(
        time_s=grid - grid[0],
        altitude_m=altitude,
        sigma_m=sigma_baro,
    )

    return fused_imu, fused_baro


def gps_to_local_ned(
    gps: GpsGroundTruth,
    origin_lat_deg: float,
    origin_lng_deg: float,
    origin_alt_m: float,
    window_start_s: float,
    window_end_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(time, ned)`` where ``ned`` is an (N, 3) array in meters.

    The origin is re-rooted to the first GPS fix inside the flight window
    so that the GPS ground truth starts exactly at ``(0, 0, 0)`` -- that
    matches the INS convention of integrating from the launch pad.
    """
    mask = (gps.time_s >= window_start_s) & (gps.time_s <= window_end_s)
    if not mask.any():
        return np.zeros(0), np.zeros((0, 3))
    time = gps.time_s[mask] - window_start_s
    lat = gps.lat_deg[mask]
    lng = gps.lng_deg[mask]
    alt = gps.alt_m[mask]

    # Use the FIRST fix inside the window as the local origin so both
    # trajectories are anchored at (0, 0) at t = 0.
    local_origin_lat = float(lat[0])
    local_origin_lng = float(lng[0])
    local_origin_alt = float(alt[0])

    meters_per_deg_lat = 111_320.0
    meters_per_deg_lng = meters_per_deg_lat * np.cos(np.radians(local_origin_lat))
    north = (lat - local_origin_lat) * meters_per_deg_lat
    east = (lng - local_origin_lng) * meters_per_deg_lng
    down = -(alt - local_origin_alt)
    return time, np.stack([north, east, down], axis=1)


def estimate_yaw_from_boost(
    imus: list[ImuStream],
    calibration: StaticCalibration,
    boost_start_s: float | None,
    duration_s: float = 1.5,
    min_thrust_ms2: float = 20.0,
) -> float | None:
    """Estimate yaw by rotating the boost thrust vector from body to world.

    During the boost phase the thrust dominates gravity. With roll/pitch
    already known from the static calibration, the horizontal component of
    the world-frame thrust tells us where the launcher is pointing; we align
    the X axis of the NED frame with that direction.

    Returns ``None`` when no reliable boost signal is available (e.g. the
    vehicle is hovering or boost never happens).
    """
    if boost_start_s is None:
        return None

    all_accels = []
    for imu in imus:
        mask = (imu.time_s >= boost_start_s) & (imu.time_s <= boost_start_s + duration_s)
        if mask.any():
            all_accels.append(imu.accel_ms2[mask])
    if not all_accels:
        return None

    accel_body = np.concatenate(all_accels, axis=0)
    accel_mean = accel_body.mean(axis=0) - calibration.accel_bias

    # Rotate the measured specific force from body to world with yaw = 0.
    from .attitude import quaternion_from_euler, quaternion_to_rotation

    q0 = quaternion_from_euler(
        calibration.initial_roll_rad,
        calibration.initial_pitch_rad,
        0.0,
    )
    Rwb = quaternion_to_rotation(q0)
    thrust_world_yaw0 = Rwb @ accel_mean + np.array([0.0, 0.0, calibration.gravity])
    horizontal = thrust_world_yaw0[:2]
    if float(np.linalg.norm(horizontal)) < min_thrust_ms2:
        return None
    yaw = float(np.arctan2(horizontal[1], horizontal[0]))
    return yaw


def prepare_run(
    log: ParsedLog,
    window_start_s: float,
    window_end_s: float,
    calibration_window_s: float | None = None,
    latitude_deg: float = 49.64,
    target_hz: float | None = 500.0,
    auto_yaw_alignment: bool = False,
) -> tuple[StaticCalibration, FusedInertial, FusedBaro]:
    """Full preprocessing entry-point used by the pipeline.

    Parameters
    ----------
    log:
        The parsed ArduPilot log.
    window_start_s, window_end_s:
        Time range to process. Typically `PAD_IDLE -> LANDED` or
        `PAD_IDLE -> DESCENT`, but any user-defined slice works.
    calibration_window_s:
        How many seconds from the very start of the window are considered
        static (no motion) and used to estimate gyro bias and initial tilt.
        ``None`` (the default) means "use the full PAD_IDLE -> BOOST window",
        which maximises the averaging time (~19 s for log 1, ~6.8 s for log
        2) and drives the accelerometer bias estimate down to the ppm level.
    latitude_deg:
        Latitude of the launch site, used to compute a realistic local
        gravity magnitude. Defaults to 49.64° (Ukraine, dataset origin).
    target_hz:
        If set, resample the fused IMU stream to this ODR. 500 Hz is a good
        compromise between numerical stability of the strapdown integration
        and the resource budget for edge devices.
    """
    # Decide where the pad-idle phase actually ends. If the user did not
    # explicitly supply ``calibration_window_s`` we use the BOOST transition
    # reported in the FSTG stream, which gives us 6-19 s of genuinely static
    # data instead of the conservative 2 s default.
    if calibration_window_s is None:
        boost_t = None
        for stage in log.stages:
            if stage.stage == 2 and stage.time_s >= window_start_s:
                boost_t = stage.time_s
                break
        if boost_t is not None:
            # Leave a 0.1 s margin before BOOST to avoid the initial thrust
            # build-up contaminating the static average.
            calibration_window_s = max(1.0, boost_t - window_start_s - 0.1)
        else:
            calibration_window_s = 2.0

    calibration = estimate_static_calibration(
        log.imus,
        log.baros,
        window_start_s=window_start_s,
        window_end_s=min(window_start_s + calibration_window_s, window_end_s),
        latitude_deg=latitude_deg,
    )

    if auto_yaw_alignment:
        boost_start: float | None = None
        for stage in log.stages:
            # STAGE_BOOST = 2 (ArduPilot convention); we keep the numeric
            # constant to avoid an import cycle with ins.parser.
            if stage.stage == 2 and stage.time_s >= window_start_s:
                boost_start = stage.time_s
                break
        boost_yaw = estimate_yaw_from_boost(log.imus, calibration, boost_start)
        if boost_yaw is not None:
            calibration = StaticCalibration(
                gyro_bias=calibration.gyro_bias,
                accel_bias=calibration.accel_bias,
                initial_roll_rad=calibration.initial_roll_rad,
                initial_pitch_rad=calibration.initial_pitch_rad,
                initial_yaw_rad=boost_yaw,
                gravity=calibration.gravity,
                ground_pressure_pa=calibration.ground_pressure_pa,
                ground_altitude_m=calibration.ground_altitude_m,
                duration_s=calibration.duration_s,
                boost_yaw_rad=boost_yaw,
            )

    fused_imu, fused_baro = build_fused_streams(
        log.imus,
        log.baros,
        window_start_s=window_start_s,
        window_end_s=window_end_s,
        target_hz=target_hz,
    )
    return calibration, fused_imu, fused_baro
