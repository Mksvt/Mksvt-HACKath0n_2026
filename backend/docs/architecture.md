# Architecture

## Objective

Reconstruct a continuous 3D trajectory `(x, y, z, t)` in a GPS-denied estimator pipeline using only:

- 3 IMU streams
- 2 barometer streams

GPS is explicitly excluded from estimation and allowed only in the final evaluation module.

## Why GPS Is Excluded From Estimation

The challenge requires inertial/barometric navigation behavior independent of external position aiding.
Using GPS inside prediction/correction would hide drift behavior and violate the problem statement.

Therefore:

- Estimator modules (`preprocessing`, `fusion`, `navigation`, `pipeline`) do not import GPS logic.
- GPS handling exists only in `src/evaluation/gps_eval.py`.

## End-to-End Pipeline

1. Parse and validate raw logs

- `src/io/parser.py`
- `src/io/schemas.py`
- Reads CSV or ArduPilot BIN, normalizes column names, validates schema, converts timestamps to seconds.

2. Timestamp conditioning

- `src/preprocessing/timestamps.py`
- Sort by timestamp, remove duplicates, detect gaps/out-of-order points, estimate rates.
- Build common fusion timeline with configurable overlap/union strategy.

3. Per-IMU preprocessing

- `src/preprocessing/imu_calibration.py`
- Outlier rejection (robust z-score + Hampel)
- Low-pass denoising
- Initial bias estimation from static window
- Stationary flagging diagnostics

4. Multi-IMU fusion

- `src/fusion/imu_fusion.py`
- Interpolate each IMU to common timeline with max-gap validity limits.
- Fusion modes:
  - weighted mean
  - coordinate-wise median
- Diagnostics:
  - residual to fused stream
  - drop rate
  - disagreement score

5. Per-BARO preprocessing and BARO fusion

- `src/preprocessing/baro_calibration.py`
- `src/fusion/baro_fusion.py`
- Convert pressure to altitude if needed.
- Smooth and fuse 2 barometers.
- Reject temporary disagreement spikes.
- Output fused `z` measurement + confidence/variance.

6. INS state estimation

- `src/navigation/strapdown.py`
- Quaternion attitude integration from fused gyro.
- Rotate body specific force to navigation frame.
- Gravity compensation.
- Integrate acceleration -> velocity -> position.
- Maintain state history: `x,y,z,vx,vy,vz,qw,qx,qy,qz`.

7. Vertical correction and drift mitigation

- `src/navigation/ekf.py` for 1D vertical EKF (`z, vz, b_az`)
- Mandatory BARO updates applied only to vertical channel.
- `src/navigation/zupt.py`:
  - stationary detection
  - ZUPT for velocity suppression
  - optional ZARU for gyro-bias adaptation in static windows

8. Outputs and diagnostics

- `src/pipeline.py`
- Saves trajectory CSV, fused diagnostics CSVs, run report, and plots.

9. Optional post-hoc GPS evaluation

- `src/evaluation/gps_eval.py`
- If a GPS file is supplied, compute endpoint and RMS crosstrack errors.
- No feedback path to estimator.

## Async Sensor Handling

The implementation explicitly supports asynchronous sensor streams:

- independent per-sensor timestamp sorting/validation
- interpolation to common timeline with max-gap constraints to avoid long extrapolation
- per-sample active sensor counts and drop diagnostics

## Robustness and Graceful Degradation

If one IMU degrades or drops out:

- fusion continues with remaining sensors
- drop rate and residual diagnostics are logged
- no hard failure unless all sensors become invalid

If one barometer is unstable:

- fusion falls back toward robust combination behavior
- disagreement and confidence values expose quality degradation

## Frame Convention

- Navigation frame: ENU
- Positive `z`: up
- Gravity in nav frame: `[0, 0, -g]`

Frame assumptions and limits are explicit in code and config.
