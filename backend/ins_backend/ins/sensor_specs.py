"""Physical constants and datasheet parameters for the on-board sensor array.

All values are taken from the official datasheets of each sensor and are used
downstream by the EKF to build realistic noise covariance matrices instead of
hand-tuned magic numbers.

References:
    * ICM-42688-P, TDK InvenSense, DS-000347 rev. 1.7 / 1.8
      https://invensense.tdk.com/wp-content/uploads/2022/12/DS-000347-ICM-42688-P-v1.7.pdf
    * BMI270, Bosch Sensortec, BST-BMI270-DS000-07 rev. 1.5
      https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi270-ds000.pdf
    * DPS310, Infineon, v1.2 (2020-10-15)
      https://www.infineon.com/assets/row/public/documents/24/49/infineon-dps310-datasheet-en.pdf
    * BMP390, Bosch Sensortec, BST-BMP390-DS002-07 rev. 1.7
      https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmp390-ds002.pdf

In an ArduPilot `.BIN` log the raw IMU samples are already scaled into SI
units by the flight controller driver (m/s^2 for accelerometer, rad/s for
gyroscope, Pa for barometer). The datasheet values below are therefore used
only for building process/measurement noise matrices and sanity-checking the
incoming ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi


G = 9.80665  # m/s^2, standard gravity (ISO 80000-3)
DEG2RAD = pi / 180.0
RAD2DEG = 180.0 / pi
UG = 1e-6 * G  # 1 micro-g in m/s^2 (~9.80665e-6 m/s^2)


@dataclass(frozen=True)
class AccelerometerSpec:
    """Static datasheet description of a 3-axis MEMS accelerometer."""

    model: str
    full_scale_g: float  # chosen or maximum full-scale range [g]
    sensitivity_lsb_per_g: float  # LSB per g at the chosen full-scale range
    noise_density_ug_rthz: float  # accelerometer noise spectral density [ug/sqrt(Hz)]
    zero_g_offset_mg: float  # typical zero-g offset [mg]

    @property
    def noise_density_si(self) -> float:
        """Noise density in m/s^2 per sqrt(Hz)."""
        return self.noise_density_ug_rthz * UG

    @property
    def zero_g_offset_si(self) -> float:
        """Static bias of the accelerometer in m/s^2."""
        return self.zero_g_offset_mg * 1e-3 * G


@dataclass(frozen=True)
class GyroscopeSpec:
    """Static datasheet description of a 3-axis MEMS gyroscope."""

    model: str
    full_scale_dps: float  # full-scale range [deg/s]
    sensitivity_lsb_per_dps: float
    noise_density_mdps_rthz: float  # gyro noise density [mdps/sqrt(Hz)]
    zero_rate_offset_dps: float  # typical zero-rate offset [deg/s]

    @property
    def noise_density_si(self) -> float:
        """Noise density in rad/s per sqrt(Hz)."""
        return self.noise_density_mdps_rthz * 1e-3 * DEG2RAD

    @property
    def zero_rate_offset_si(self) -> float:
        """Static bias of the gyroscope in rad/s."""
        return self.zero_rate_offset_dps * DEG2RAD


@dataclass(frozen=True)
class BarometerSpec:
    """Static datasheet description of a pressure / altitude sensor."""

    model: str
    range_hpa: tuple[float, float]
    relative_accuracy_pa: float  # typical short-window noise + drift [Pa]
    absolute_accuracy_pa: float  # calibrated absolute error [Pa]
    rms_noise_pa: float  # RMS pressure noise in best-resolution mode [Pa]
    resolution_pa: float  # LSB in highest resolution mode [Pa]

    @property
    def rms_altitude_m(self) -> float:
        """Approximate altitude noise at 1 atm assuming -12 Pa/m lapse."""
        pa_per_meter = 12.0
        return self.rms_noise_pa / pa_per_meter


# ---------------------------------------------------------------------------
# Fixed datasheet values for the sensors used on the launcher platform
# (TZ: IMU1/2 = ICM-42688-P, IMU3 = BMI270, BARO1 = DPS310, BARO2 = BMP390).
# ArduPilot driver config on this board uses the ~16g / ~2000dps full-scale
# settings which match the defaults in ArduPilot/libraries/AP_InertialSensor.
# ---------------------------------------------------------------------------

ICM42688P_ACCEL = AccelerometerSpec(
    model="ICM-42688-P",
    full_scale_g=16.0,
    sensitivity_lsb_per_g=2048.0,
    noise_density_ug_rthz=70.0,
    zero_g_offset_mg=25.0,
)

ICM42688P_GYRO = GyroscopeSpec(
    model="ICM-42688-P",
    full_scale_dps=2000.0,
    sensitivity_lsb_per_dps=16.4,
    noise_density_mdps_rthz=2.8,
    zero_rate_offset_dps=0.5,
)

BMI270_ACCEL = AccelerometerSpec(
    model="BMI270",
    full_scale_g=16.0,
    sensitivity_lsb_per_g=2048.0,
    noise_density_ug_rthz=160.0,
    zero_g_offset_mg=20.0,
)

BMI270_GYRO = GyroscopeSpec(
    model="BMI270",
    full_scale_dps=2000.0,
    sensitivity_lsb_per_dps=16.384,
    noise_density_mdps_rthz=8.0,
    zero_rate_offset_dps=0.5,
)

DPS310 = BarometerSpec(
    model="DPS310",
    range_hpa=(300.0, 1200.0),
    relative_accuracy_pa=6.0,
    absolute_accuracy_pa=100.0,
    rms_noise_pa=0.2,
    resolution_pa=0.06,
)

BMP390 = BarometerSpec(
    model="BMP390",
    range_hpa=(300.0, 1250.0),
    relative_accuracy_pa=3.0,
    absolute_accuracy_pa=50.0,
    rms_noise_pa=0.9,  # 25 Hz ODR, 32xOSR_P, 2xOSR_T - realistic flight mode
    resolution_pa=0.016,
)


# Mapping from ArduPilot ACC/GYR/BARO instance id -> physical sensor spec.
# Order on this board (confirmed from the flight logs):
#   instance 0 -> ICM-42688-P #1
#   instance 1 -> ICM-42688-P #2
#   instance 2 -> BMI270
#   baro 0     -> DPS310
#   baro 1     -> BMP390
IMU_ACCEL_SPECS: dict[int, AccelerometerSpec] = {
    0: ICM42688P_ACCEL,
    1: ICM42688P_ACCEL,
    2: BMI270_ACCEL,
}

IMU_GYRO_SPECS: dict[int, GyroscopeSpec] = {
    0: ICM42688P_GYRO,
    1: ICM42688P_GYRO,
    2: BMI270_GYRO,
}

BARO_SPECS: dict[int, BarometerSpec] = {
    0: DPS310,
    1: BMP390,
}


def imu_accel_sigma(instance: int, sampling_hz: float) -> float:
    """Expected white-noise sigma on a single accelerometer sample [m/s^2]."""
    spec = IMU_ACCEL_SPECS.get(instance, ICM42688P_ACCEL)
    bandwidth = max(sampling_hz * 0.5, 1.0)
    return spec.noise_density_si * bandwidth**0.5


def imu_gyro_sigma(instance: int, sampling_hz: float) -> float:
    """Expected white-noise sigma on a single gyroscope sample [rad/s]."""
    spec = IMU_GYRO_SPECS.get(instance, ICM42688P_GYRO)
    bandwidth = max(sampling_hz * 0.5, 1.0)
    return spec.noise_density_si * bandwidth**0.5


def baro_altitude_sigma(instance: int) -> float:
    """Expected 1-sigma altitude error of a barometer sample [m]."""
    spec = BARO_SPECS.get(instance, BMP390)
    return max(spec.rms_altitude_m, spec.relative_accuracy_pa / 12.0)
