"""Quick CLI: pass a .BIN path and print the ParsedLog summary."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ins.parser import parse_bin, summarize_log


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=Path)
    parser.add_argument("--min-gps-status", type=int, default=3)
    args = parser.parse_args()

    log = parse_bin(args.log_path, min_gps_status=args.min_gps_status)
    print(summarize_log(log))

    for imu in log.imus:
        mean_accel = imu.accel_ms2.mean(axis=0)
        mean_gyro = imu.gyro_rads.mean(axis=0)
        print(
            f"  IMU[{imu.instance}] mean a=({mean_accel[0]:.3f},{mean_accel[1]:.3f},{mean_accel[2]:.3f}) m/s^2, "
            f"|a|={float((mean_accel**2).sum()**0.5):.3f}, "
            f"mean w=({mean_gyro[0]:.4f},{mean_gyro[1]:.4f},{mean_gyro[2]:.4f}) rad/s"
        )
    for baro in log.baros:
        mean_p = baro.pressure_pa.mean()
        print(
            f"  BARO[{baro.instance}] mean P={mean_p:.1f} Pa, "
            f"dAlt={baro.altitude_m.max() - baro.altitude_m.min():.2f} m, "
            f"T={baro.temperature_c.mean():.1f} °C"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
