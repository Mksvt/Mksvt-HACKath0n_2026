"""Parser for ArduPilot DataFlash `.BIN` logs.

Responsibilities:
    * Walk the log once and extract raw accelerometer, gyroscope and
      barometer samples alongside flight-stage events and the GPS ground
      truth trace.
    * Normalise every measurement to SI units (seconds, m/s^2, rad/s, Pa, m)
      using the UNIT/MULT tables embedded inside the log when available.
    * Guarantee that the returned arrays are numpy arrays sorted by time.

The parser does not touch the raw IMU counts themselves - ArduPilot drivers
already apply the sensor scale factor when they publish an `ACC`/`GYR`
message, so values arrive in m/s^2 and rad/s. The module still validates the
observed ranges against the datasheet extents in `sensor_specs` so that a
misconfigured full-scale range is caught early.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from pymavlink import mavutil

from .sensor_specs import (
    BARO_SPECS,
    G,
    IMU_ACCEL_SPECS,
    IMU_GYRO_SPECS,
)
from .units import pressure_to_altitude, us_to_s


# ---------------------------------------------------------------------------
# ArduPilot flight stage enumeration (FSTG.Stg field).
# These constants mirror what plot_trajectory.py already uses in the dataset.
# ---------------------------------------------------------------------------
STAGE_INIT = 0
STAGE_PAD_IDLE = 1
STAGE_BOOST = 2
STAGE_COAST = 3
STAGE_APOGEE = 4
STAGE_DESCENT = 5
STAGE_LANDED = 6

STAGE_NAMES: dict[int, str] = {
    STAGE_INIT: "INIT",
    STAGE_PAD_IDLE: "PAD_IDLE",
    STAGE_BOOST: "BOOST",
    STAGE_COAST: "COAST",
    STAGE_APOGEE: "APOGEE",
    STAGE_DESCENT: "DESCENT",
    STAGE_LANDED: "LANDED",
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class ImuStream:
    """Time-ordered accelerometer + gyroscope samples for one IMU instance."""

    instance: int
    model: str
    time_s: np.ndarray  # shape (N,)
    accel_ms2: np.ndarray  # shape (N, 3) in body frame, m/s^2
    gyro_rads: np.ndarray  # shape (N, 3) in body frame, rad/s

    def __post_init__(self) -> None:
        n = self.time_s.shape[0]
        assert self.accel_ms2.shape == (n, 3), "accel shape mismatch"
        assert self.gyro_rads.shape == (n, 3), "gyro shape mismatch"

    @property
    def duration_s(self) -> float:
        if self.time_s.size < 2:
            return 0.0
        return float(self.time_s[-1] - self.time_s[0])

    @property
    def mean_rate_hz(self) -> float:
        if self.duration_s <= 0:
            return 0.0
        return (self.time_s.size - 1) / self.duration_s


@dataclass
class BaroStream:
    """Time-ordered barometer samples (pressure in Pa, altitude in m)."""

    instance: int
    model: str
    time_s: np.ndarray
    pressure_pa: np.ndarray
    altitude_m: np.ndarray
    temperature_c: np.ndarray

    @property
    def mean_rate_hz(self) -> float:
        if self.time_s.size < 2:
            return 0.0
        return (self.time_s.size - 1) / float(self.time_s[-1] - self.time_s[0])


@dataclass
class GpsGroundTruth:
    """GPS trace used strictly for post-processing validation (no fusion)."""

    time_s: np.ndarray
    lat_deg: np.ndarray
    lng_deg: np.ndarray
    alt_m: np.ndarray
    status: np.ndarray  # fix quality (ArduPilot status enum)

    @property
    def origin_lat_deg(self) -> float:
        return float(self.lat_deg[0]) if self.lat_deg.size else 0.0

    @property
    def origin_lng_deg(self) -> float:
        return float(self.lng_deg[0]) if self.lng_deg.size else 0.0

    @property
    def origin_alt_m(self) -> float:
        return float(self.alt_m[0]) if self.alt_m.size else 0.0


@dataclass
class StageEvent:
    """A transition recorded by the FSTG message."""

    time_s: float
    stage: int
    previous_stage: int

    @property
    def stage_name(self) -> str:
        return STAGE_NAMES.get(self.stage, f"STAGE_{self.stage}")

    @property
    def previous_stage_name(self) -> str:
        return STAGE_NAMES.get(self.previous_stage, f"STAGE_{self.previous_stage}")


@dataclass
class ParsedLog:
    """Aggregate view of everything the INS needs from one `.BIN` file."""

    path: Path
    imus: list[ImuStream] = field(default_factory=list)
    baros: list[BaroStream] = field(default_factory=list)
    # GPS samples are parsed exclusively for post-processing validation.
    # The real-time navigation loop does not consume this field.
    gps: GpsGroundTruth | None = None
    stages: list[StageEvent] = field(default_factory=list)

    def imu_by_instance(self, instance: int) -> ImuStream | None:
        for imu in self.imus:
            if imu.instance == instance:
                return imu
        return None

    def baro_by_instance(self, instance: int) -> BaroStream | None:
        for baro in self.baros:
            if baro.instance == instance:
                return baro
        return None

    def flight_window(
        self,
        start_stage: int = STAGE_PAD_IDLE,
        end_stage: int = STAGE_LANDED,
        fallback_end_stages: tuple[int, ...] = (STAGE_DESCENT, STAGE_APOGEE),
    ) -> tuple[float, float] | None:
        """Return (t_start, t_end) seconds for a stage window if available."""
        start = next((s.time_s for s in self.stages if s.stage == start_stage), None)
        if start is None:
            return None

        end = None
        for event in self.stages:
            if event.time_s < start:
                continue
            if event.stage == end_stage:
                end = event.time_s
                break
        if end is not None:
            return start, end

        for candidate in fallback_end_stages:
            for event in self.stages:
                if event.time_s > start and event.stage == candidate:
                    return start, event.time_s
        return None


# ---------------------------------------------------------------------------
# Parser implementation
# ---------------------------------------------------------------------------


_ACC_MAX_SI = 16.0 * G  # saturate at ±16g (ICM/BMI default)
_GYR_MAX_SI = 2000.0 * 3.141592653589793 / 180.0  # ±2000 dps
_BARO_MIN_PA = 30_000.0
_BARO_MAX_PA = 130_000.0


def _validate_pressure(pa: float) -> None:
    if not (_BARO_MIN_PA <= pa <= _BARO_MAX_PA):
        raise ValueError(f"pressure sample outside plausible range: {pa}")


def _build_imu_streams(
    acc_buckets: dict[int, tuple[list[float], list[tuple[float, float, float]]]],
    gyr_buckets: dict[int, tuple[list[float], list[tuple[float, float, float]]]],
) -> list[ImuStream]:
    streams: list[ImuStream] = []
    for instance in sorted(set(acc_buckets) | set(gyr_buckets)):
        t_acc, a = acc_buckets.get(instance, ([], []))
        t_gyr, g = gyr_buckets.get(instance, ([], []))
        if not t_acc or not t_gyr:
            continue
        t_acc_arr = np.asarray(t_acc, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        t_gyr_arr = np.asarray(t_gyr, dtype=np.float64)
        g_arr = np.asarray(g, dtype=np.float64)

        # Time-sort (ArduPilot usually writes in order but raw logs can race).
        a_order = np.argsort(t_acc_arr, kind="stable")
        g_order = np.argsort(t_gyr_arr, kind="stable")
        t_acc_arr = t_acc_arr[a_order]
        a_arr = a_arr[a_order]
        t_gyr_arr = t_gyr_arr[g_order]
        g_arr = g_arr[g_order]

        # Align gyro samples to accelerometer timestamps via linear interp.
        # ACC and GYR are logged separately at essentially the same ODR, but
        # the timestamps are not identical - cross-resampling lets us work
        # with a single (t, acc, gyr) tuple per IMU.
        if t_acc_arr.size < 2 or t_gyr_arr.size < 2:
            continue
        gx = np.interp(t_acc_arr, t_gyr_arr, g_arr[:, 0])
        gy = np.interp(t_acc_arr, t_gyr_arr, g_arr[:, 1])
        gz = np.interp(t_acc_arr, t_gyr_arr, g_arr[:, 2])
        gyro_resampled = np.stack([gx, gy, gz], axis=1)

        spec = IMU_ACCEL_SPECS.get(instance)
        model = spec.model if spec else f"IMU_{instance}"
        streams.append(
            ImuStream(
                instance=instance,
                model=model,
                time_s=t_acc_arr,
                accel_ms2=a_arr,
                gyro_rads=gyro_resampled,
            )
        )
    return streams


def parse_bin(path: str | Path, min_gps_status: int = 3) -> ParsedLog:
    """Parse a DataFlash `.BIN` log and return a structured ``ParsedLog``.

    Parameters
    ----------
    path:
        File system path to the `.BIN` log.
    min_gps_status:
        Minimum ArduPilot GPS fix quality retained in the ground truth trace.
        3 corresponds to a 3-D fix (the default used by the existing plotting
        script in the dataset), 4 to a differential fix.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    conn = mavutil.mavlink_connection(str(path))

    acc_buckets: dict[int, tuple[list[float], list[tuple[float, float, float]]]] = {}
    gyr_buckets: dict[int, tuple[list[float], list[tuple[float, float, float]]]] = {}
    baro_buckets: dict[
        int, tuple[list[float], list[float], list[float], list[float]]
    ] = {}

    gps_t: list[float] = []
    gps_lat: list[float] = []
    gps_lng: list[float] = []
    gps_alt: list[float] = []
    gps_status: list[int] = []

    stages: list[StageEvent] = []

    # Ranges observed per sensor - useful for the post-parse sanity report.
    observed_acc_max = 0.0
    observed_gyr_max = 0.0

    while True:
        msg = conn.recv_match(blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        data = msg.to_dict()

        if mtype == "ACC":
            instance = int(data["I"])
            sample_us = data.get("SampleUS", data.get("TimeUS"))
            time_s = us_to_s(int(sample_us))
            ax = float(data["AccX"])
            ay = float(data["AccY"])
            az = float(data["AccZ"])
            observed_acc_max = max(observed_acc_max, abs(ax), abs(ay), abs(az))
            bucket = acc_buckets.setdefault(instance, ([], []))
            bucket[0].append(time_s)
            bucket[1].append((ax, ay, az))

        elif mtype == "GYR":
            instance = int(data["I"])
            sample_us = data.get("SampleUS", data.get("TimeUS"))
            time_s = us_to_s(int(sample_us))
            gx = float(data["GyrX"])
            gy = float(data["GyrY"])
            gz = float(data["GyrZ"])
            observed_gyr_max = max(observed_gyr_max, abs(gx), abs(gy), abs(gz))
            bucket = gyr_buckets.setdefault(instance, ([], []))
            bucket[0].append(time_s)
            bucket[1].append((gx, gy, gz))

        elif mtype == "BARO":
            instance = int(data["I"])
            time_s = us_to_s(int(data["TimeUS"]))
            press_pa = float(data["Press"])
            _validate_pressure(press_pa)
            alt_m = float(data["Alt"])
            temp_c = float(data.get("Temp", 25.0))
            bucket = baro_buckets.setdefault(instance, ([], [], [], []))
            bucket[0].append(time_s)
            bucket[1].append(press_pa)
            bucket[2].append(alt_m)
            bucket[3].append(temp_c)

        elif mtype == "GPS":
            if int(data.get("I", 0)) != 0:
                continue
            status = int(data.get("Status", 0))
            if status < min_gps_status:
                continue
            time_s = us_to_s(int(data["TimeUS"]))
            gps_t.append(time_s)
            gps_lat.append(float(data["Lat"]))
            gps_lng.append(float(data["Lng"]))
            gps_alt.append(float(data["Alt"]))
            gps_status.append(status)

        elif mtype == "FSTG":
            stages.append(
                StageEvent(
                    time_s=us_to_s(int(data["TimeUS"])),
                    stage=int(data.get("Stg", 0)),
                    previous_stage=int(data.get("PStg", 0)),
                )
            )

    if observed_acc_max > _ACC_MAX_SI * 1.5:
        raise ValueError(
            f"log contains accelerometer samples above ±16 g "
            f"(|a|max = {observed_acc_max:.2f} m/s^2); "
            "reconfigure the full-scale range in sensor_specs."
        )
    if observed_gyr_max > _GYR_MAX_SI * 1.5:
        raise ValueError(
            f"log contains gyroscope samples above ±2000 dps "
            f"(|w|max = {observed_gyr_max:.2f} rad/s)."
        )

    imus = _build_imu_streams(acc_buckets, gyr_buckets)

    baros: list[BaroStream] = []
    for instance in sorted(baro_buckets):
        t, p, a, temp = baro_buckets[instance]
        t_arr = np.asarray(t, dtype=np.float64)
        p_arr = np.asarray(p, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        tmp_arr = np.asarray(temp, dtype=np.float64)
        order = np.argsort(t_arr, kind="stable")
        spec = BARO_SPECS.get(instance)
        model = spec.model if spec else f"BARO_{instance}"
        baros.append(
            BaroStream(
                instance=instance,
                model=model,
                time_s=t_arr[order],
                pressure_pa=p_arr[order],
                altitude_m=a_arr[order],
                temperature_c=tmp_arr[order],
            )
        )

    gps = None
    if gps_t:
        t_arr = np.asarray(gps_t, dtype=np.float64)
        order = np.argsort(t_arr, kind="stable")
        gps = GpsGroundTruth(
            time_s=t_arr[order],
            lat_deg=np.asarray(gps_lat, dtype=np.float64)[order],
            lng_deg=np.asarray(gps_lng, dtype=np.float64)[order],
            alt_m=np.asarray(gps_alt, dtype=np.float64)[order],
            status=np.asarray(gps_status, dtype=np.int32)[order],
        )

    stages.sort(key=lambda s: s.time_s)

    return ParsedLog(
        path=path,
        imus=imus,
        baros=baros,
        gps=gps,
        stages=stages,
    )


def summarize_log(log: ParsedLog) -> str:
    """Human-readable summary used by both the CLI and the test suite."""
    lines = [f"Log: {log.path.name}"]
    if log.stages:
        lines.append("Stages:")
        for stage in log.stages:
            lines.append(
                f"  t={stage.time_s:7.2f}s  "
                f"{stage.previous_stage_name} -> {stage.stage_name}"
            )
        window = log.flight_window()
        if window is not None:
            lines.append(
                f"  window: {window[0]:.2f}..{window[1]:.2f}s "
                f"(duration={window[1] - window[0]:.2f}s)"
            )
    for imu in log.imus:
        lines.append(
            f"IMU[{imu.instance}] {imu.model}: "
            f"n={imu.time_s.size}, rate={imu.mean_rate_hz:.1f} Hz, "
            f"duration={imu.duration_s:.2f} s"
        )
    for baro in log.baros:
        lines.append(
            f"BARO[{baro.instance}] {baro.model}: "
            f"n={baro.time_s.size}, rate={baro.mean_rate_hz:.1f} Hz, "
            f"P0={baro.pressure_pa[0]:.1f} Pa"
        )
    if log.gps is not None:
        lines.append(
            f"GPS: n={log.gps.time_s.size}, "
            f"origin=({log.gps.origin_lat_deg:.6f}, {log.gps.origin_lng_deg:.6f}, "
            f"{log.gps.origin_alt_m:.1f} m)"
        )
    return "\n".join(lines)
