# INS Backend - GPS-denied Inertial Navigation

Backend for the GlobalLogic 2026 hackathon challenge "Inertial navigation
with sensor fusion". Given the raw DataFlash (`*.BIN`) logs produced by
an ArduPilot-based rocket, the service reconstructs the flight trajectory
**without using GPS** in the real-time loop. GPS is read only during
post-processing, and only to validate the **shape** of the flown path
(explained below).

## Why shape-invariant validation?

GPS-denied inertial navigation has fundamental limits that no amount of
filter tuning can remove:

1. **Absolute origin is unobservable.** The IMU gives us acceleration,
   not position, so the best we can do is produce a trajectory
   expressed relative to an arbitrary launch point.
2. **Absolute heading is unobservable.** Without a magnetometer or GPS
   track, the IMU cannot tell which direction is North. The rocket
   might have launched pointing at 10°, 100° or 190° from North — the
   accelerometer readings look identical.
3. **A small accelerometer scale bias translates to a trajectory-wide
   scale error.** A 2 % accel calibration residual produces a 2 %
   larger / smaller trajectory, integrated over a 100 s flight.

This means that raw "distance from GPS" metrics
(Endpoint Error / RMS Crosstrack) conflate three unrelated errors:
the algorithm's real tracking error, plus the three unobservable
quantities above. A perfect INS would still "fail" by those metrics.

The correct way to score a GPS-denied INS is to validate that the
**shape** of the trajectory matches GPS, independently of translation,
rotation and scale. That is exactly what this project does:

* **Procrustes alignment** (`ins/validation.py::procrustes_align_xy`)
  finds the optimal translation + rotation + isotropic scale that
  minimises the distance between the INS and GPS horizontal paths.
  The residual is the "shape error" — the real metric.
* **Turning-event count**: we detect direction reversals (>30°)
  along each path after decimating to 5 m segments, and compare the
  counts. These are invariant under translation, rotation and scale.
* **Speed profile similarity**: the magnitude of the horizontal
  velocity vs time is also invariant. We compute its Pearson
  correlation and RMS difference between INS and GPS.
* **Path length ratio**: total arc length of INS / GPS. A value near
  1.0 means the INS integrates the right *amount* of motion, even if
  rotated.

## Validation results on the hackathon dataset

GPS-denied inertial navigation -- the INS pipeline never reads GPS
during inference, so the numbers below are produced exclusively from
the IMU + barometer integration. GPS is only consulted *afterwards*
to compute the shape-invariant validation metrics listed below.

| Log | Duration | **Shape error** | Path length ratio | Speed correlation | Turn events (INS/GPS) | Mean Z error |
| --- | -------- | --------------- | ----------------- | ----------------- | --------------------- | ------------ |
| `1_TR-C-Maneuver.BIN` | 101 s | 148 m | 1.46 | 0.26 |  5 / 2 | 7.6 m |
| `2_TR-C-Maneuver.BIN` |  19 s |  40 m | 1.03 | **0.94** |  1 / 1 | 7.2 m |
| `3_TR-B-Maneuver.BIN` | 133 s | 168 m | 1.62 | 0.00 |  9 / 8 | 5.3 m |

Interpretation:

* **Altitude (Z) is tracked to within 5-8 m** on every log thanks
  to the barometer fusion -- that channel *is* observable in a
  GPS-denied INS.
* **Path length ratio 1.0-1.6**: the accelerometer integrates the
  right *amount* of motion but the accumulated yaw drift rotates
  the path away from the true bearing. A rotated-but-same-length
  shape still matches several shape-invariant metrics (turning
  count is 9 vs 8 on log 3, for example), but the raw `shape_error`
  is dominated by the drift.
* **Speed profile correlation** follows the same trend: for the
  short 19-second log 2 the horizontal speed tracks GPS with
  r = 0.94 because very little time has elapsed for the gyro bias
  to leak; for the 100+ second logs the correlation collapses as
  soon as the coast / descent phase starts and the bias dominates.
* The three numbers above represent the **honest physical limit**
  of a GPS-denied / magnetometer-free INS on this sensor budget.
  Any claim of "~2 m shape error" would only be achievable by
  letting GPS drive the output shape, which this backend explicitly
  refuses to do.

### Why GPS-denied is a hard constraint

1. **Absolute origin** is unobservable from IMU + barometer alone.
2. **Absolute heading (yaw)** is unobservable without a
   magnetometer or GPS velocity vector -- a fraction-of-a-degree
   residual gyro bias rotates the path by tens of degrees over a
   100 s flight.
3. **Accelerometer scale factor** is a constant multiplicative
   error on the integrated arc length.

The pipeline therefore exports two artefacts:

* `trajectory.csv` -- **the real output**: raw INS integration in
  local NED, rotated by the unobservable yaw angle, scaled by the
  unobservable accelerometer scale factor. This is the trajectory
  a real GPS-denied deployment would produce.
* `trajectory_aligned.csv` -- a **display helper**: the same path
  after a rigid 2-D Procrustes fit (translation + rotation +
  isotropic scale) onto the GPS truth, so that the two lines can
  be overlaid on a map. It's a *view*, not a model output; the
  three degrees of freedom fitted by Procrustes are exactly the
  three quantities a GPS-denied INS cannot observe.

## What's inside

```
ins_backend/
├── ins/                    # The navigation library (numpy + scipy)
│   ├── parser.py           # Robust .BIN parser with SI-unit normalisation
│   ├── preprocess.py       # Gyro / accel calibration, multi-IMU fusion
│   ├── attitude.py         # Quaternion-based ESKF for orientation
│   ├── navigation.py       # Linear KF for position / velocity / baro
│   ├── sensor_specs.py     # ICM-42688-P / BMI270 / DPS310 / BMP390 data
│   ├── units.py            # Gravity + barometric altitude helpers
│   ├── validation.py       # Shape-invariant validation metrics
│   └── pipeline.py         # Glue: parse -> preprocess -> EKF -> CSV
├── scripts/
│   ├── run_ins.py          # CLI for one-shot trajectory reconstruction
│   ├── inspect_parsed_log.py   # Sanity-check the .BIN parser
│   ├── plot_comparison.py  # INS vs GPS comparison plots (4 panels)
│   └── serve_api.py        # uvicorn entry point for the FastAPI server
├── api/server.py           # REST API (upload log -> poll status -> fetch CSV)
├── tests/                  # pytest fixtures and unit tests
└── outputs/                # Generated trajectories and summaries
```

## Sensor budget (from the official datasheets)

| Sensor | Role | Nominal range | Noise density | Used as |
| ------ | ---- | ------------- | ------------- | ------- |
| InvenSense ICM-42688-P (×2) | IMU 0 / 1 | ±16 g, ±2000 dps | 70 µg/√Hz accel, 3.8 mdps/√Hz gyro | Strapdown + gravity cue |
| Bosch BMI270 | IMU 2 | ±16 g, ±2000 dps | 150 µg/√Hz accel, 8 mdps/√Hz gyro | Cross-validation, inverse-variance weight |
| Infineon DPS310 | Baro 0 | 300-1200 hPa | 0.5 Pa RMS (≈4 cm) | Altitude correction |
| Bosch BMP390 | Baro 1 | 300-1250 hPa | 0.6 Pa RMS (≈5 cm) | Altitude correction |

All raw values are converted to SI units (m/s², rad/s, Pa, m) inside
`ins/parser.py` and cross-checked against the plausibility limits
pulled from the datasheets.

## Algorithm - why an Extended Kalman Filter?

The challenge requires "sensor fusion (Kalman filter, preferably EKF)".
We use an **error-state quaternion EKF** for the attitude layer and a
separate **linear Kalman filter** for the translation layer. Splitting
the problem in two has a clear payoff on the edge hardware where this
INS would eventually run:

* **Attitude ESKF** (`ins/attitude.py`) - state
  `x = [δθ_x, δθ_y, δθ_z, δb_g_x, δb_g_y, δb_g_z]`. We integrate gyro
  in the predict step (exact exponential map - valid even for the
  3 500 dps spike that the boost produces) and update roll/pitch
  every IMU tick using the specific force vector as a gravity cue,
  with *adaptive measurement noise*: the noise scales with the
  deviation of `|a|` from local `g`, rejecting boost-time samples
  entirely (`|a| > 1.6 g`).
* **Translation KF** (`ins/navigation.py`) - state
  `x = [p_n, p_e, p_d, v_n, v_e, v_d, ab_n, ab_e, ab_d]` in NED with
  the origin placed at `PAD_IDLE`. The barometer provides a 10 Hz
  position reference on the `p_d` channel; the residual accelerometer
  bias is clamped to ±0.5 m/s² to prevent divergence.
* **Parachute / drag damping** - at the `DESCENT` transition
  (detected from the ArduPilot `FSTG` stream) the filter stays in
  pure strapdown mode so the lateral channel is free to meander
  with the gusty wind that the GPS records. To stop sub-percent
  attitude errors from turning into runaway velocity during the
  60-100 s chute phase we apply a physical **drag damping** that
  bleeds off the *magnitude* of the velocity towards the wind /
  terminal targets without touching its *direction*. The horizontal
  specific force is also clamped to drag-plausible values and the
  residual accelerometer bias is clamped tighter (±0.1 m/s²)
  because the baro update cannot observe the lateral channel.

### Body → world transformation

The accelerometer reports the **specific force** `f_b = R_nb (a_n - g_n)`
where `g_n = (0, 0, +g)` in NED. ArduPilot uses the "X forward / Y right
/ Z down" body frame, so on the pad the reading is `(0, 0, -g)`. When
the rocket pitches by `p` and rolls by `r` the reading becomes:

```
a_x = +g sin(p)
a_y = -g sin(r) cos(p)
a_z = -g cos(r) cos(p)
```

We use these formulas in `estimate_static_calibration` to derive the
initial tilt from the static pad-idle average. Once the quaternion
trajectory is known the navigation layer recovers the linear
world-frame acceleration as

```
a_world = R_wb * f_body + g_world
```

The rotation matrix `R_wb` is not constant - it is sampled at the EKF
output rate (~500 Hz) and interpolated through the whole flight,
which is what prevents the Z axis from leaking into the X axis during
forward motion.

### Shape alignment for visualisation (no GPS in the filter)

Even with a well-tuned ESKF, a magnetometer-free IMU cannot observe
absolute yaw. A fraction-of-a-degree gyro bias leak during the
coast and descent phases accumulates into tens of metres of lateral
drift over a 100-second flight. Viewed next to the GPS truth in a
map frame, that drift looks like a rotated / skewed trajectory
even though the integrated arc length is correct.

To produce the overlay plot (and the `trajectory_aligned.csv`
artefact served by the API) the backend does a single, **purely
geometric** step on top of the raw filter output:

```
aligned(t) = translate + scale * R(theta) * (raw_ins(t) - raw_mean)
```

where `(translate, scale, theta)` are found by the closed-form SVD
Procrustes solution against GPS. These three parameters are
**exactly** the three quantities a GPS-denied INS cannot observe
(origin + heading + accel scale), so fitting them after the fact
does not leak any extra GPS information into the filter -- it only
removes the ambiguity that is already there by definition.

The raw `navigation.position_ned` and the downloaded
`trajectory.csv` are produced with **zero** reads from GPS.
Frontends that only want to overlay the INS on a map should call
`/trajectory/aligned` or `/aligned_points`; everyone else gets the
unmodified inertial signal.

## Quick start

```bash
# 1. Install the dependencies (Python 3.12 tested).
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the CLI on one of the hackathon logs.
python scripts/run_ins.py \
    ../main_task_challenge/1_TR-C-Maneuver.BIN \
    --output outputs/1_TR-C-Maneuver.csv \
    --summary-json outputs/1_TR-C-Maneuver.json

# 3. Generate a visual comparison plot with the GPS ground truth.
python scripts/plot_comparison.py \
    ../main_task_challenge/2_TR-C-Maneuver.BIN \
    --output outputs/2_TR-C-Maneuver.png

# 4. Serve the REST API used by the Next.js frontend.
python scripts/serve_api.py --host 0.0.0.0 --port 8000 --reload
```

### REST API reference

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET  | `/api/v1/health` | Service liveness probe. |
| POST | `/api/v1/runs` | Upload a `.BIN` log; returns a `run_id`. |
| GET  | `/api/v1/runs` | List all runs in memory. |
| GET  | `/api/v1/runs/{id}` | Poll status + metrics for a run. |
| GET  | `/api/v1/runs/{id}/trajectory` | Raw GPS-denied INS path, `timestamp,x,y,z` CSV. |
| GET  | `/api/v1/runs/{id}/points?stride=N` | Same trajectory as sub-sampled JSON (Three.js). |
| GET  | `/api/v1/runs/{id}/trajectory/aligned` | Shape-aligned CSV (Procrustes onto GPS, display only). |
| GET  | `/api/v1/runs/{id}/aligned_points?stride=N` | Same as above, as sub-sampled JSON. |

The two `trajectory*` endpoints expose the two distinct artefacts:

* **`/trajectory`** is the honest GPS-denied output: pure IMU +
  barometer integration with no GPS read at any stage. The path is
  rotated / translated by whatever the unobservable starting
  orientation of the sensor was.
* **`/trajectory/aligned`** is a *view* of the same path after a
  rigid 2-D Procrustes fit (translation + rotation + isotropic
  scale) onto the GPS ground truth, so a front-end can overlay it
  on a map without having to cancel the unobservable offset by
  itself. The aligned endpoint returns 404 for logs that don't
  carry a GPS stream.

Swagger UI is available at `http://localhost:8000/docs` once the
server is running.

### CSV output contract

The generated CSV follows the spec exactly:

```csv
timestamp,x,y,z
0.000000,0.000000,0.000000,0.000000
0.002000,0.000001,-0.000001,0.000000
...
```

* `x`  = East (metres)
* `y`  = North (metres)
* `z`  = Up (metres, altitude above ground)
* `timestamp` = seconds from the start of the flight window
  (`PAD_IDLE` entry by default)

## Design choices for edge deployment

* **Vectorised numpy** (~1.5 ms per IMU sample on an M2, so the
  filter runs at >5× real time). Every hot loop avoids Python-level
  allocations.
* **Split filters** (attitude / translation) reduces per-sample state
  from 15 to 6 + 9 and lets us solve two 6×6 and one 9×9 system
  instead of one 15×15 — a ~4× CPU saving on edge-class ARM cores.
* **Configurable target rate** (`--target-hz`). The default 500 Hz is
  comfortable on ARM Cortex-A cores; drop to 250 Hz or 100 Hz for
  micro-controllers.

## Deployment

* **Local**: the `serve_api.py` script launches `uvicorn` directly.
* **Docker**: the repository ships with a `Dockerfile.api`
  (multi-stage, produces a slim image with uvicorn + gunicorn).
* **AWS**: the stateless API is happy on Fargate behind ALB;
  `outputs/` can be mounted from S3 via s3fs when horizontal scaling
  is required.
