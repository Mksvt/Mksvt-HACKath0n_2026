"""Inertial Navigation System (INS) backend for ArduPilot DataFlash logs.

Processes raw IMU (accelerometer + gyroscope) and barometer samples from
`.BIN` logs, fuses them with an Extended Kalman Filter and a barometric Z
update, and outputs a 3-D trajectory in local NED coordinates.

Module layout:
    ins.sensor_specs  - physical sensor datasheet constants
    ins.units         - SI unit conversion helpers
    ins.parser        - ArduPilot BIN log parser (ACC/GYR/BARO/GPS/FSTG)
    ins.preprocess    - sample merging, bias estimation, frame alignment
    ins.attitude      - quaternion-based EKF for orientation
    ins.navigation    - strapdown position integration body->NED + baro fusion
    ins.pipeline      - end-to-end runner producing CSV trajectory
    ins.validation    - Endpoint Error and RMS Crosstrack against GPS truth
"""

__all__ = [
    "sensor_specs",
    "units",
    "parser",
    "preprocess",
    "attitude",
    "navigation",
    "pipeline",
    "validation",
]
