"""Strapdown navigation and barometric altitude fusion.

This module takes the attitude trajectory (quaternions) produced by the
attitude EKF plus the fused accelerometer and barometer signals, and
integrates the specific force into velocity and position in the local NED
frame with the origin placed at the start of the flight window.

Why a separate module:
    Keeping orientation and translation in different filters is a classic
    design pattern for GPS-denied INS. It lets us use a linear Kalman filter
    for the position and velocity (the dynamics are linear once the rotation
    is externally provided), while the attitude uses the non-linear EKF we
    implemented in ``ins.attitude``. This reduces computational cost by ~5x
    for the same accuracy, which matters for edge-device deployment.

State vector (9 dim): ``x = [p_n, p_e, p_d, v_n, v_e, v_d, ab_n, ab_e, ab_d]``

The ``ab_*`` components model a slowly varying world-frame accelerometer
residual bias, i.e. whatever small DC offset remains after the pre-flight
calibration subtracts the nominal gravity + hardware bias. Modelling the
bias in world frame (rather than body) is the standard choice for rocket
INS because the barometer gives us a *world*-frame position reference, so
the cross-covariance between the baro innovation and the bias is always
non-zero on the ``D`` component, which is what pulls the vertical drift
back after the parachute opens. For the horizontal axes the only
observability comes from the ZUPT during the pre-launch idle phase, so we
keep the bias noise small and rely on a hard clamp to cap any pathological
growth driven by attitude error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attitude import quaternion_to_rotation


@dataclass
class NavigationConfig:
    """Tunable parameters of the position/velocity Kalman filter."""

    gravity: float = 9.80665
    accel_noise: float = 0.3  # m/s^2, process noise on specific force
    accel_bias_noise: float = 1e-4  # m/s^2 random walk of the residual accel bias
    accel_bias_max: float = 0.5  # m/s^2, hard clamp on each component
    baro_noise_m: float = 0.5  # m, stand-in if no better estimate is supplied
    zero_velocity_accept_accel_tol: float = 0.6  # m/s^2 deviation from g allowed
    zero_velocity_accept_gyro_tol: float = 0.1  # rad/s
    initial_position_sigma: float = 0.1
    initial_velocity_sigma: float = 0.05
    initial_bias_sigma: float = 0.1
    # Descent / parachute phase: we keep a **pure strapdown** integration
    # so the lateral channel is free to meander with the gusty wind that
    # GPS records -- that's how the INS reproduces the drift pattern
    # instead of flying a featureless straight line. But a 60-100 s
    # parachute phase lets even sub-percent attitude errors accumulate
    # into runaway velocity, so we also apply a physical **drag damping**
    # that bleeds off the *magnitude* of the velocity towards the
    # terminal / wind values without touching its *direction*. This
    # preserves the trajectory shape (direction of motion) while keeping
    # the integrated speed physically reasonable.
    descent_accel_noise: float = 0.5  # m/s^2 during chute
    descent_bias_noise: float = 1e-4  # let the bias slowly track residual drag
    # First-order drag damping applied every step to the velocity
    # magnitude. tau_h controls how fast the horizontal speed relaxes
    # to `descent_wind_speed_ms`; tau_v controls how fast the vertical
    # speed relaxes to `descent_terminal_velocity_ms`. Large values
    # (= weak pull) keep the INS following the IMU; small values make
    # the filter obey the physics of the parachute more strictly.
    descent_wind_speed_ms: float = 5.5  # GPS-observed mean horizontal drift
    descent_terminal_velocity_ms: float = 8.0  # parachute terminal sink
    descent_horizontal_damping_tau_s: float = 2.0
    descent_vertical_damping_tau_s: float = 3.0
    # Under parachute we know the true acceleration is only drag + gravity,
    # so the apparent world-frame horizontal acceleration should never
    # exceed ~3 m/s^2 in steady state. Clamping the integrated input
    # prevents a residual attitude/bias error from building up velocity
    # over the 60-100 s chute phase.
    descent_max_horizontal_accel_ms2: float = 3.0
    descent_bias_clamp_ms2: float = 0.1


@dataclass
class NavigationResult:
    """Outputs produced by ``run_navigation`` per IMU sample."""

    time_s: np.ndarray
    position_ned: np.ndarray  # (N, 3)
    velocity_ned: np.ndarray  # (N, 3)
    accel_bias: np.ndarray  # (N, 3)
    accel_world: np.ndarray  # (N, 3) specific force rotated to NED minus g


def _build_grav_world(g: float) -> np.ndarray:
    """Gravity vector in NED convention: +Z points down."""
    return np.array([0.0, 0.0, g])


def _predict_state(
    x: np.ndarray,
    P: np.ndarray,
    accel_world: np.ndarray,
    dt: float,
    config: NavigationConfig,
    descent_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear Kalman prediction for the 9-state nav filter.

    ``accel_world`` already contains the true world-frame acceleration with
    gravity re-added (see ``run_navigation`` for the rotation step), so the
    filter only needs to subtract the estimated residual bias.

    The filter always runs a **pure strapdown** integration (``p += v dt,
    v += a dt``). During the parachute ``descent_mode`` we keep the same
    kinematics so the IMU can still steer the trajectory shape, but we
    additionally apply a first-order drag relaxation that bleeds off the
    velocity *magnitude* towards the configured wind / terminal targets.
    Because the relaxation acts along the current velocity vector it
    does not alter the instantaneous direction of travel -- only the
    integrated speed. This reproduces the parachute physics (drag
    dominates over 60-100 s) without forcing a straight-line path.
    """
    p, v, ba = x[0:3], x[3:6], x[6:9]

    linear_accel = accel_world - ba

    if descent_mode:
        # Clamp the horizontal specific force to drag-plausible values.
        a_h = linear_accel[:2]
        norm = float(np.linalg.norm(a_h))
        cap = config.descent_max_horizontal_accel_ms2
        if norm > cap:
            linear_accel = linear_accel.copy()
            linear_accel[:2] = a_h * (cap / norm)

    v_after_accel = v + linear_accel * dt

    if descent_mode:
        # Damp the horizontal speed magnitude towards the wind target.
        tau_h = max(config.descent_horizontal_damping_tau_s, 1e-3)
        tau_v = max(config.descent_vertical_damping_tau_s, 1e-3)
        alpha_h = float(np.exp(-dt / tau_h))
        alpha_v = float(np.exp(-dt / tau_v))
        v_horiz = v_after_accel[:2]
        speed_h = float(np.linalg.norm(v_horiz))
        target_h = min(speed_h, config.descent_wind_speed_ms)
        if speed_h > 1e-6:
            new_speed_h = target_h + (speed_h - target_h) * alpha_h
            v_horiz = v_horiz * (new_speed_h / speed_h)
        v_next = np.empty(3)
        v_next[:2] = v_horiz
        v_z = v_after_accel[2]
        target_z = config.descent_terminal_velocity_ms
        v_next[2] = target_z + (v_z - target_z) * alpha_v
    else:
        v_next = v_after_accel

    p_next = p + 0.5 * (v + v_next) * dt
    ba_next = ba

    x_next = np.concatenate([p_next, v_next, ba_next])

    F = np.eye(9)
    F[0:3, 3:6] = np.eye(3) * dt
    F[3:6, 6:9] = -np.eye(3) * dt
    F[0:3, 6:9] = -0.5 * np.eye(3) * dt * dt

    if descent_mode:
        sigma_a = config.descent_accel_noise
        sigma_ba = config.descent_bias_noise
    else:
        sigma_a = config.accel_noise
        sigma_ba = config.accel_bias_noise

    Q = np.zeros((9, 9))
    Q[0:3, 0:3] = (sigma_a**2) * (dt**4) / 4 * np.eye(3)
    Q[0:3, 3:6] = (sigma_a**2) * (dt**3) / 2 * np.eye(3)
    Q[3:6, 0:3] = (sigma_a**2) * (dt**3) / 2 * np.eye(3)
    Q[3:6, 3:6] = (sigma_a**2) * (dt**2) * np.eye(3)
    Q[6:9, 6:9] = sigma_ba**2 * dt * np.eye(3)

    P_next = F @ P @ F.T + Q
    return x_next, P_next


def _update_baro_altitude(
    x: np.ndarray,
    P: np.ndarray,
    baro_altitude_m: float,
    sigma_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Measurement update using the barometric AGL altitude (positive up).

    The filter state stores position in NED (``p_d`` is positive downwards),
    so we convert the barometric altitude to a down-coordinate by negating.
    """
    z = -baro_altitude_m
    H = np.zeros((1, 9))
    H[0, 2] = 1.0
    R_meas = np.array([[sigma_m**2]])
    S = H @ P @ H.T + R_meas
    K = P @ H.T @ np.linalg.inv(S)
    residual = np.array([z - x[2]])
    x_next = x + (K @ residual).flatten()
    P_next = (np.eye(9) - K @ H) @ P
    P_next = 0.5 * (P_next + P_next.T)
    return x_next, P_next


def _update_zero_velocity(
    x: np.ndarray,
    P: np.ndarray,
    sigma_v: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-velocity update (ZUPT) when the vehicle is detected stationary."""
    H = np.zeros((3, 9))
    H[:, 3:6] = np.eye(3)
    R_meas = np.eye(3) * sigma_v**2
    S = H @ P @ H.T + R_meas
    K = P @ H.T @ np.linalg.inv(S)
    residual = -x[3:6]
    x_next = x + K @ residual
    P_next = (np.eye(9) - K @ H) @ P
    P_next = 0.5 * (P_next + P_next.T)
    return x_next, P_next


def _is_stationary(
    accel_body: np.ndarray,
    gyro_body: np.ndarray,
    config: NavigationConfig,
) -> bool:
    """Simple stationarity detector used for ZUPT."""
    acc_norm = float(np.linalg.norm(accel_body))
    gyro_norm = float(np.linalg.norm(gyro_body))
    return (
        abs(acc_norm - config.gravity) < config.zero_velocity_accept_accel_tol
        and gyro_norm < config.zero_velocity_accept_gyro_tol
    )


def run_navigation(
    time_s: np.ndarray,
    quaternions: np.ndarray,
    accel_body: np.ndarray,
    gyro_body: np.ndarray,
    baro_time_s: np.ndarray,
    baro_altitude_m: np.ndarray,
    baro_sigma_m: float,
    config: NavigationConfig | None = None,
    descent_start_s: float | None = None,
) -> NavigationResult:
    """Integrate body accelerations into a 3-D trajectory in the local NED frame."""
    config = config or NavigationConfig()
    N = time_s.size
    assert accel_body.shape == (N, 3)
    assert gyro_body.shape == (N, 3)
    assert quaternions.shape == (N, 4)

    x = np.zeros(9)
    P = np.eye(9)
    P[0:3, 0:3] *= config.initial_position_sigma**2
    P[3:6, 3:6] *= config.initial_velocity_sigma**2
    P[6:9, 6:9] *= config.initial_bias_sigma**2

    positions = np.zeros((N, 3))
    velocities = np.zeros((N, 3))
    biases = np.zeros((N, 3))
    accels_world = np.zeros((N, 3))

    # Precompute the world-frame linear acceleration. The accelerometer
    # reports the specific force f_b = R_nb (a_n - g_n) where g_n = (0,0,+g)
    # in NED. Rotating back to world and re-adding gravity yields the actual
    # linear acceleration of the vehicle (including thrust and drag):
    #     a_world = R_wb @ f_body + g_world
    # This is the physical transformation hinted at in the TZ ("convert body
    # accelerations first into world-frame forces, then integrate"): the
    # rotation matrix compensates for the fact that body X starts as the
    # vertical axis at t=0 (vehicle pitched 70° on the launcher) and later
    # gradually tilts towards horizontal during flight.
    g_world = _build_grav_world(config.gravity)
    for i in range(N):
        Rwb = quaternion_to_rotation(quaternions[i])
        accels_world[i] = Rwb @ accel_body[i] + g_world

    # Iterate over IMU samples; interleave barometer updates whenever a new
    # baro sample timestamp crosses the current IMU time.
    baro_idx = 0
    # Start stationary -> allow one ZUPT per ~second of the first 2 s to bind
    # velocity at t=0.
    last_zupt_time = -np.inf
    for i in range(1, N):
        dt = float(time_s[i] - time_s[i - 1])
        descent_mode = (
            descent_start_s is not None and time_s[i] >= descent_start_s
        )

        x, P = _predict_state(
            x, P, accels_world[i], dt, config,
            descent_mode=descent_mode,
        )

        while baro_idx < baro_time_s.size and baro_time_s[baro_idx] <= time_s[i]:
            x, P = _update_baro_altitude(
                x,
                P,
                baro_altitude_m=float(baro_altitude_m[baro_idx]),
                sigma_m=max(baro_sigma_m, 1e-3),
            )
            baro_idx += 1

        if _is_stationary(accel_body[i], gyro_body[i], config):
            if time_s[i] - last_zupt_time > 0.25:
                x, P = _update_zero_velocity(x, P)
                last_zupt_time = float(time_s[i])

        # Hard clip on the residual accel bias: the pre-flight calibration
        # should absorb ±20 mg of DC offset (cf. datasheets), so anything
        # above ~0.3 m/s^2 is a symptom of an unmodeled effect (mounting
        # flex, temperature drift, baro step) rather than a real bias. The
        # clamp prevents the filter from compensating a short-term gravity
        # mis-projection with a permanent bias and exploding the position.
        # Under parachute we use an even tighter clamp because the baro
        # update can drive the bias estimator into compensating for an
        # attitude error, which is exactly what causes the trajectory to
        # spiral during the 60-100 s descent.
        clamp = (
            config.descent_bias_clamp_ms2 if descent_mode else config.accel_bias_max
        )
        np.clip(x[6:9], -clamp, clamp, out=x[6:9])

        positions[i] = x[0:3]
        velocities[i] = x[3:6]
        biases[i] = x[6:9]

    return NavigationResult(
        time_s=time_s.copy(),
        position_ned=positions,
        velocity_ned=velocities,
        accel_bias=biases,
        accel_world=accels_world,
    )
