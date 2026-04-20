"""Helpers for bringing raw sensor outputs into a common SI representation.

ArduPilot `.BIN` logs always store ACC in m/s^2, GYR in rad/s, BARO pressure
in Pa and BARO altitude in m (see the UNIT/MULT tables inside the log and the
ArduPilot message definitions for `ACC`/`GYR`/`BARO`). The helpers in this
module nonetheless perform explicit rescaling whenever we work with raw
sensor counts (e.g. if a bootloader configuration changes the FS range) and
also normalize timestamps from microseconds to seconds.

Exposed functions:
    * acc_raw_to_si       - LSB -> m/s^2 given a sensitivity
    * gyr_raw_to_si       - LSB -> rad/s given a sensitivity
    * pressure_to_altitude - Pa -> m using the international barometric formula
    * gravity_at_altitude  - WGS84 height-corrected gravity in m/s^2
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .sensor_specs import DEG2RAD, G


US_PER_SECOND = 1_000_000


def us_to_s(time_us: int | float) -> float:
    """Convert ArduPilot micro-second timestamps to seconds."""
    return float(time_us) / US_PER_SECOND


def s_to_us(time_s: float) -> int:
    """Convert seconds back to ArduPilot micro-second timestamps."""
    return int(round(time_s * US_PER_SECOND))


def acc_raw_to_si(raw_lsb: float, sensitivity_lsb_per_g: float) -> float:
    """Convert an accelerometer LSB value to m/s^2."""
    return raw_lsb / sensitivity_lsb_per_g * G


def gyr_raw_to_si(raw_lsb: float, sensitivity_lsb_per_dps: float) -> float:
    """Convert a gyroscope LSB value to rad/s."""
    return raw_lsb / sensitivity_lsb_per_dps * DEG2RAD


# International Standard Atmosphere constants (up to 11 km tropopause):
#   P0 = 101_325 Pa, T0 = 288.15 K, L = 0.0065 K/m,
#   R = 287.05287 J/(kg*K), g = 9.80665 m/s^2
_P0 = 101_325.0
_T0 = 288.15
_L = 0.0065
_R = 287.05287
_EXP = G / (_R * _L)  # ≈ 5.25588


def pressure_to_altitude(pressure_pa: float, sea_level_pa: float = _P0) -> float:
    """Convert absolute pressure to ISA altitude in meters above sea level."""
    if pressure_pa <= 0.0:
        raise ValueError("pressure must be positive")
    ratio = pressure_pa / sea_level_pa
    return _T0 / _L * (1.0 - ratio ** (1.0 / _EXP))


def altitude_to_pressure(altitude_m: float, sea_level_pa: float = _P0) -> float:
    """Invert ``pressure_to_altitude`` assuming a constant ISA lapse rate."""
    return sea_level_pa * (1.0 - _L * altitude_m / _T0) ** _EXP


def gravity_at_altitude(altitude_m: float, latitude_deg: float = 49.64) -> float:
    """Return the WGS84 gravity magnitude (m/s^2) at altitude and latitude.

    Uses Somigliana's formula for gravity on the reference ellipsoid plus the
    free-air correction. Defaults to the latitude of the provided logs
    (Ukraine, ≈ 49.64°), but the caller can override for other regions.
    """
    phi = math.radians(latitude_deg)
    sin2 = math.sin(phi) ** 2
    sin22 = math.sin(2.0 * phi) ** 2
    g0 = 9.780327 * (1 + 0.0053024 * sin2 - 0.0000058 * sin22)
    return g0 - 3.086e-6 * altitude_m


@dataclass(frozen=True)
class UnitReport:
    """Summary of the unit table declared inside a BIN log."""

    accel: str = "m/s^2"
    gyro: str = "rad/s"
    pressure: str = "Pa"
    altitude: str = "m"
    time: str = "s (converted from us)"

    def as_dict(self) -> dict[str, str]:
        return {
            "accel": self.accel,
            "gyro": self.gyro,
            "pressure": self.pressure,
            "altitude": self.altitude,
            "time": self.time,
        }
