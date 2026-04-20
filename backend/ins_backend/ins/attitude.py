"""Quaternion-based Error-State Kalman Filter for attitude estimation.

Why an EKF rather than a complementary filter?
    * We need to track the gyroscope bias online. In the hackathon logs we
      only have ~2 s of pad-idle data to estimate the static bias, but the
      bias drifts with temperature during the boost phase, so we must let
      the filter continue updating it whenever the platform is close to
      static equilibrium.
    * We want the noise covariance of the estimated orientation for the
      downstream navigation filter - a complementary filter cannot provide
      that.

State vector (7 dim):
    x = [q_wxyz (4), bias_gyro (3)]

The quaternion is the attitude rotating body -> world (NED).
We integrate the gyro in the predict step, and update roll/pitch from the
specific-force measurement whenever the measured norm is close to local
gravity (meaning the vehicle is quasi-static and not boosting).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R


# ---------------------------------------------------------------------------
# Quaternion helpers (w, x, y, z convention)
# ---------------------------------------------------------------------------


def quaternion_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Build a w-x-y-z quaternion from intrinsic roll/pitch/yaw (rad)."""
    return R.from_euler("xyz", [roll, pitch, yaw]).as_quat(scalar_first=True)


def quaternion_to_euler(q: np.ndarray) -> np.ndarray:
    """Return intrinsic roll, pitch, yaw (rad) from a w-x-y-z quaternion."""
    return R.from_quat(q, scalar_first=True).as_euler("xyz")


def quaternion_to_rotation(q: np.ndarray) -> np.ndarray:
    """Return the 3x3 rotation matrix corresponding to q (body -> world)."""
    return R.from_quat(q, scalar_first=True).as_matrix()


def quaternion_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n == 0.0:
        return q
    return q / n


def quaternion_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product of two w-x-y-z quaternions."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ]
    )


def _skew(v: np.ndarray) -> np.ndarray:
    """3x3 cross-product matrix."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


@dataclass
class AttitudeEkfConfig:
    """Tunable parameters of the error-state attitude EKF."""

    gyro_noise_density: float  # rad/s/sqrt(Hz)
    gyro_bias_instability: float = 1e-5  # rad/s per second (random walk of bias)
    accel_noise: float = 0.3  # m/s^2, base measurement noise
    # Adaptive gravity update: scale the measurement noise with the
    # deviation of |a| from local g. When |a| is close to g the update
    # is confident, when |a| departs (thrust, turbulence) the noise
    # grows so that the update becomes a gentle nudge rather than a
    # hard reset.
    accel_noise_scale_per_ms2: float = 2.0
    # Strict outer cutoff. Above this ratio the specific-force vector
    # is dominated by thrust, not gravity, so using it to correct tilt
    # would actively corrupt the estimate.
    accel_norm_reject_ratio: float = 1.25  # 1.25 g covers quasi-static only
    # Lower cutoff (free fall / terminal glide). No gravity information.
    accel_norm_accept_min_ratio: float = 0.4
    # Freeze the gyro bias update when |a| departs significantly from
    # g (boost, apogee free-fall, chute shock, etc). A biased gyro
    # cannot be distinguished from a genuine attitude rotation when
    # there is no gravity reference, so driving the bias to explain
    # the residual just bakes in the mis-estimation.
    freeze_bias_ratio: float = 1.15
    # Additionally freeze the bias when the vehicle is rapidly
    # rotating: the residual from a brief attitude mismatch looks
    # identical to the residual from a genuine spin, and pouring it
    # into the bias channel causes runaway.
    freeze_bias_angular_rate_dps: float = 30.0
    initial_attitude_sigma_rad: float = np.radians(3.0)
    initial_bias_sigma: float = np.radians(2.0)
    gravity: float = 9.80665


@dataclass
class AttitudeEkfState:
    """Mutable state tracked by the attitude EKF."""

    quaternion: np.ndarray
    gyro_bias: np.ndarray
    covariance: np.ndarray  # 6x6 (3 tilt error + 3 bias)


def initialize_state(
    roll: float,
    pitch: float,
    yaw: float,
    gyro_bias: np.ndarray,
    config: AttitudeEkfConfig,
) -> AttitudeEkfState:
    q = quaternion_from_euler(roll, pitch, yaw)
    cov = np.zeros((6, 6))
    cov[0:3, 0:3] = np.eye(3) * config.initial_attitude_sigma_rad**2
    cov[3:6, 3:6] = np.eye(3) * config.initial_bias_sigma**2
    return AttitudeEkfState(
        quaternion=q,
        gyro_bias=gyro_bias.copy(),
        covariance=cov,
    )


def predict(state: AttitudeEkfState, omega_body: np.ndarray, dt: float, config: AttitudeEkfConfig) -> None:
    """Propagate the attitude with the measured body angular rate."""
    if dt <= 0.0:
        return

    omega = omega_body - state.gyro_bias
    angle = float(np.linalg.norm(omega) * dt)
    if angle > 1e-8:
        axis = omega / np.linalg.norm(omega)
        dq = np.empty(4)
        dq[0] = np.cos(0.5 * angle)
        dq[1:] = np.sin(0.5 * angle) * axis
        state.quaternion = quaternion_normalize(quaternion_multiply(state.quaternion, dq))

    # Error-state transition F and process noise Q using the discrete
    # van Loan / Phi Q formulation simplified for a tilt-bias filter:
    #   F = [[ I - skew(omega*dt),   -I*dt ],
    #        [  0,                    I    ]]
    F = np.eye(6)
    F[0:3, 0:3] -= _skew(omega * dt)
    F[0:3, 3:6] = -np.eye(3) * dt

    sigma_g = config.gyro_noise_density
    sigma_bg = config.gyro_bias_instability
    q_g = sigma_g**2 * dt
    q_bg = sigma_bg**2 * dt
    Q = np.zeros((6, 6))
    Q[0:3, 0:3] = np.eye(3) * q_g
    Q[3:6, 3:6] = np.eye(3) * q_bg

    state.covariance = F @ state.covariance @ F.T + Q


def _mahalanobis_accept(residual: np.ndarray, S: np.ndarray, threshold: float = 25.0) -> bool:
    """Gate the measurement update with a simple Mahalanobis chi-square test."""
    try:
        inv_s = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return False
    d = float(residual.T @ inv_s @ residual)
    return d < threshold


def update_with_gravity(
    state: AttitudeEkfState,
    accel_body: np.ndarray,
    config: AttitudeEkfConfig,
    gyro_body: np.ndarray | None = None,
) -> bool:
    """Update tilt + bias using the specific-force vector as a gravity cue.

    The filter treats the accelerometer as a gravity reference with an
    adaptive measurement noise: when ``|a|`` is close to local gravity the
    noise is small and the update is confident, when ``|a|`` departs (thrust,
    turbulence) the noise scales up so the update becomes a gentle nudge
    rather than a hard reset. Samples with ``|a|`` above three times the
    gravity magnitude are rejected outright because the gravity direction is
    effectively lost in the residual.
    """
    norm = float(np.linalg.norm(accel_body))
    if norm < 1e-6:
        return False
    ratio = norm / config.gravity
    if ratio > config.accel_norm_reject_ratio:
        return False
    if ratio < config.accel_norm_accept_min_ratio:
        # Accelerometer reports near-zero specific force (free fall / coast
        # phase / terminal glide) -- it no longer points along the gravity
        # vector so using it as a tilt reference would bias the filter.
        return False

    # Adaptive noise: base accel_noise + extra uncertainty when we are far
    # from the static assumption.
    deviation = abs(norm - config.gravity)
    adaptive_noise = config.accel_noise + deviation * config.accel_noise_scale_per_ms2

    Rwb = quaternion_to_rotation(state.quaternion)
    # Gravity in NED is (0, 0, +g) (down). The accelerometer measures the
    # specific force which equals the normal reaction minus the inertial
    # acceleration, so in static free-flight the expected body reading is
    # ``-R_b_n @ g_ned`` (see ArduPilot AP_InertialSensor and the docstring
    # of ``ins.preprocess._gravity_in_body`` for the full derivation).
    g_world = np.array([0.0, 0.0, config.gravity])
    predicted_accel_body = -Rwb.T @ g_world

    residual = accel_body - predicted_accel_body

    H = np.zeros((3, 6))
    # dR/dtheta projected onto g: H = [ skew(R^T g), 0 ]
    H[:, 0:3] = _skew(predicted_accel_body)

    R_meas = np.eye(3) * adaptive_noise**2
    S = H @ state.covariance @ H.T + R_meas
    if not _mahalanobis_accept(residual, S):
        return False

    try:
        K = state.covariance @ H.T @ np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return False

    delta = K @ residual  # 6-vector: (d_theta, d_bias)
    d_theta = delta[0:3]
    d_bias = delta[3:6]

    # Apply the small-angle correction to the quaternion.
    dq = np.empty(4)
    angle = float(np.linalg.norm(d_theta))
    if angle > 1e-8:
        axis = d_theta / angle
        dq[0] = np.cos(0.5 * angle)
        dq[1:] = np.sin(0.5 * angle) * axis
    else:
        dq[0] = 1.0
        dq[1:] = 0.5 * d_theta
    state.quaternion = quaternion_normalize(quaternion_multiply(dq, state.quaternion))

    # Only update the gyro bias when we are confident the residual
    # really reflects a tilt error, not a transient thrust or spin.
    bias_updatable = ratio <= config.freeze_bias_ratio
    if bias_updatable and gyro_body is not None:
        rate_dps = float(np.degrees(np.linalg.norm(gyro_body - state.gyro_bias)))
        if rate_dps > config.freeze_bias_angular_rate_dps:
            bias_updatable = False
    if bias_updatable:
        state.gyro_bias = state.gyro_bias + d_bias

    I6 = np.eye(6)
    state.covariance = (I6 - K @ H) @ state.covariance
    # Symmetrize to counter floating-point drift:
    state.covariance = 0.5 * (state.covariance + state.covariance.T)
    return True


def run_attitude_ekf(
    time_s: np.ndarray,
    accel_body: np.ndarray,
    gyro_body: np.ndarray,
    initial_roll: float,
    initial_pitch: float,
    initial_yaw: float,
    initial_gyro_bias: np.ndarray,
    config: AttitudeEkfConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the quaternion trajectory and the gyro bias trajectory."""
    state = initialize_state(
        roll=initial_roll,
        pitch=initial_pitch,
        yaw=initial_yaw,
        gyro_bias=initial_gyro_bias,
        config=config,
    )
    N = time_s.size
    q_traj = np.zeros((N, 4))
    b_traj = np.zeros((N, 3))
    q_traj[0] = state.quaternion
    b_traj[0] = state.gyro_bias
    for i in range(1, N):
        dt = float(time_s[i] - time_s[i - 1])
        predict(state, gyro_body[i], dt, config)
        update_with_gravity(state, accel_body[i], config, gyro_body=gyro_body[i])
        q_traj[i] = state.quaternion
        b_traj[i] = state.gyro_bias
    return q_traj, b_traj
