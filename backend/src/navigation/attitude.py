from __future__ import annotations

import math

import numpy as np


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / norm


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for quaternions in [w, x, y, z] convention."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(q)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotate_body_to_nav(q_body_to_nav: np.ndarray, vector_body: np.ndarray) -> np.ndarray:
    rotation = quaternion_to_rotation_matrix(q_body_to_nav)
    return rotation @ vector_body


def rotate_nav_to_body(q_body_to_nav: np.ndarray, vector_nav: np.ndarray) -> np.ndarray:
    rotation = quaternion_to_rotation_matrix(q_body_to_nav)
    return rotation.T @ vector_nav


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    return normalize_quaternion(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=float,
        )
    )


def quaternion_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    q = normalize_quaternion(q)
    w, x, y, z = q

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = min(max(sinp, -1.0), 1.0)
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def integrate_quaternion(q: np.ndarray, omega_body_rps: np.ndarray, dt: float) -> np.ndarray:
    """Integrate orientation using body angular-rate increment."""
    omega_norm = float(np.linalg.norm(omega_body_rps))
    if omega_norm < 1e-12 or dt <= 0.0:
        return normalize_quaternion(q)

    angle = omega_norm * dt
    axis = omega_body_rps / omega_norm
    half = 0.5 * angle
    delta_q = np.array(
        [math.cos(half), *(axis * math.sin(half))],
        dtype=float,
    )
    return normalize_quaternion(quaternion_multiply(q, delta_q))


def initialize_attitude_from_accel(acc_body: np.ndarray) -> np.ndarray:
    """Initialize roll/pitch from gravity direction. Yaw is unobservable and set to zero."""
    ax, ay, az = acc_body
    roll = math.atan2(ay, az)
    pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
    yaw = 0.0
    return euler_to_quaternion(roll, pitch, yaw)


def correct_attitude_with_accel(
    q_body_to_nav: np.ndarray,
    acc_body: np.ndarray,
    gravity_mps2: float,
    gain: float,
    acc_gate_mps2: float,
) -> np.ndarray:
    """Apply complementary roll/pitch correction from accelerometer while preserving yaw."""
    gain = float(min(max(gain, 0.0), 1.0))
    if gain <= 0.0:
        return normalize_quaternion(q_body_to_nav)

    acc_norm = float(np.linalg.norm(acc_body))
    if not np.isfinite(acc_norm) or acc_norm < 1e-6:
        return normalize_quaternion(q_body_to_nav)
    if abs(acc_norm - gravity_mps2) > acc_gate_mps2:
        return normalize_quaternion(q_body_to_nav)

    ax, ay, az = acc_body
    roll_acc = math.atan2(ay, az)
    pitch_acc = math.atan2(-ax, math.sqrt(ay * ay + az * az))

    roll_pred, pitch_pred, yaw_pred = quaternion_to_euler(q_body_to_nav)
    roll = (1.0 - gain) * roll_pred + gain * roll_acc
    pitch = (1.0 - gain) * pitch_pred + gain * pitch_acc

    return euler_to_quaternion(roll, pitch, yaw_pred)
