# INS + BARO Navigation MVP (GPS-Denied)

This project reconstructs a continuous 3D trajectory `(timestamp, x, y, z)` from asynchronous onboard sensor streams in a GPS-denied estimation mode.

The estimator core uses only:

- 3 IMU streams
- 2 barometer streams

GPS is supported only in a separate post-estimation evaluation module.

## Hard Constraint Compliance

- GPS is never used for state propagation, drift correction, fusion, filtering, smoothing, or coordinate reconstruction.
- GPS is loaded only in `src/evaluation/gps_eval.py` after trajectory estimation is complete.
- The main pipeline is INS + barometric vertical correction.

## Features

- Robust parsing of CSV logs and optional ArduPilot `.BIN`
- Strict schema validation with clear failure messages
- Asynchronous timestamp handling and common-timeline interpolation
- Independent IMU calibration (biases, denoising, outlier rejection)
- Multi-IMU fusion with configurable strategies:
  - weighted mean
  - coordinate-wise median
- Dual-barometer fusion with disagreement rejection and confidence output
- Quaternion strapdown INS
- Vertical EKF correction with barometer updates
- Drift mitigation via stationary detection + ZUPT + optional ZARU
- Final outputs:
  - `trajectory.csv` with `timestamp,x,y,z`
  - fused diagnostics CSVs
  - plots and run report
- Optional GPS evaluation:
  - endpoint error
  - RMS crosstrack error

## Project Structure

```text
project_root/
  README.md
  .gitignore
  frontend/          # React + Vite UI
  backend/
    pyproject.toml
    requirements.txt
    ins_backend/     # FastAPI service + challenge pipeline
    main_task_challenge/
    config/
      default.yaml
    data/
      raw/
      processed/
      outputs/
    docs/
      architecture.md
      math_notes.md
    src/
      __init__.py
      main.py
      pipeline.py
      config.py
      io/
        __init__.py
        parser.py
        schemas.py
      preprocessing/
        __init__.py
        timestamps.py
        imu_calibration.py
        baro_calibration.py
        filters.py
        outlier_rejection.py
      fusion/
        __init__.py
        imu_fusion.py
        baro_fusion.py
      navigation/
        __init__.py
        frames.py
        attitude.py
        gravity.py
        strapdown.py
        zupt.py
        ekf.py
      evaluation/
        __init__.py
        metrics.py
        gps_eval.py
      visualization/
        __init__.py
        plots_2d.py
        plots_3d.py
        diagnostics.py
    notebooks/
      quick_debug.ipynb
    tests/
      test_parser.py
      test_timestamps.py
      test_filters.py
      test_fusion.py
      test_navigation.py
```

## Setup

Python 3.11+ is required.

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

## Input Expectations

IMU expected columns:

- `timestamp, imu_id, acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z`

BARO expected columns:

- `timestamp, baro_id, pressure_pa, altitude_m, temperature_c`

The parser supports common aliases (`time`, `lat/lon`, `press`, etc.) and normalizes column names.

## Run

Without GPS evaluation:

```bash
cd backend
python -m src.main \
  --imu data/raw/imu.csv \
  --baro data/raw/baro.csv \
  --out data/outputs \
  --config config/default.yaml \
  --timestamp-unit us
```

With optional post-hoc GPS evaluation:

```bash
cd backend
python -m src.main \
  --imu data/raw/imu.csv \
  --baro data/raw/baro.csv \
  --out data/outputs \
  --config config/default.yaml \
  --timestamp-unit us \
  --gps-ground-truth data/raw/gps_ground_truth.csv
```

ArduPilot BIN shortcut (if IMU/BARO are in one BIN):

```bash
cd backend
python -m src.main \
  --imu 1_TR-C-Maneuver.BIN \
  --out data/outputs \
  --config config/default.yaml \
  --timestamp-unit s
```

## Outputs

Main files in `data/outputs`:

- `trajectory.csv` (mandatory final output)
- `state_history.csv`
- `fused_imu.csv`
- `fused_baro.csv`
- calibration and timing diagnostics CSVs
- plots (`trajectory_xy.png`, `z_vs_time.png`, `velocity_vs_time.png`, `trajectory_3d.png`)
- `run_report.md`

If GPS is provided:

- `evaluation_metrics.json`
- `evaluation_report.md`
- `overlay_xy.png`

## Configuration

See `backend/config/default.yaml` for all tunables:

- frame convention
- fusion modes and weights
- filter cutoffs
- stationary thresholds
- EKF noise terms
- resample frequency
- initial alignment duration
- gravity constant
- plotting and diagnostics switches

## Assumptions

- Navigation frame is ENU (`z` positive up)
- Initial yaw is unobservable from IMU+BARO and set to zero
- Initial static window exists (recommended) for better bias estimates
- Sensor clocks are asynchronous and handled via interpolation with max-gap guards

## Limitations

- No magnetometer, no GNSS aiding in estimator: long-horizon horizontal drift remains possible
- Current vertical correction is 1D EKF (practical MVP)
- Crosstrack computation is geometric (nearest polyline segment), not map-matched

## Tests

```bash
cd backend
pytest -q
```

## Design Notes

- GPS exclusion from estimator is deliberate and enforced by module boundaries.
- Evaluation code is isolated in `src/evaluation`.
- The pipeline is deterministic for fixed input and config.
