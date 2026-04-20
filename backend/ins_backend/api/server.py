"""FastAPI service wrapping the INS pipeline.

Exposes three main endpoints used by the Next.js/Three.js frontend:

* ``POST /api/v1/runs``               - upload a ``.BIN`` log, start a run.
* ``GET  /api/v1/runs/{id}``          - poll the run status & metrics.
* ``GET  /api/v1/runs/{id}/trajectory`` - download the trajectory CSV.

The service is intentionally stateless from the consumer's perspective:
each uploaded log produces a fresh ``run_id`` and all artefacts land inside
``ins_backend/outputs/{run_id}/``. That makes it trivial to horizontally
scale the backend behind AWS ALB + Fargate (just mount S3 as the outputs
directory).

Why async? The heavy lifting happens in CPU-bound numpy code, so we keep
the handlers synchronous wrappers around the pipeline and let uvicorn run
a thread-pool of workers. For long BIN files (>100 MB) the upload handler
offloads the computation to a background ``asyncio`` task so that the HTTP
response remains snappy.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ins.parser import STAGE_NAMES, parse_bin
from ins.pipeline import PipelineConfig, PipelineResult, run_pipeline


def _package_root() -> Path:
    """Directory that contains ``api/``, ``ins/``, ``scripts/`` (the service home)."""
    return Path(__file__).resolve().parent.parent


def _output_paths() -> tuple[Path, Path]:
    """Resolve run artefact directories.

    Set ``INS_BACKEND_DATA_ROOT`` to an absolute path to store ``runs/`` and
    ``uploads/`` outside the package tree (Docker volumes, etc.). Otherwise
    uses ``<package>/outputs/{runs,uploads}``.
    """
    override = os.environ.get("INS_BACKEND_DATA_ROOT", "").strip()
    if override:
        base = Path(override).expanduser().resolve()
    else:
        base = _package_root() / "outputs"
    return base / "runs", base / "uploads"


OUTPUTS_DIR, UPLOADS_DIR = _output_paths()


def _ensure_storage_dirs() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


_ensure_storage_dirs()


# ---------------------------------------------------------------------------
# In-memory run registry (for a single-process dev deployment).
# ---------------------------------------------------------------------------


class RunRecord(BaseModel):
    """Public-facing view of a run stored by the service."""

    run_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    filename: str
    summary: str | None = None
    error: str | None = None
    validation: dict | None = None
    calibration: dict | None = None
    # Raw GPS-denied trajectory (pure inertial output).
    trajectory_csv_url: str | None = None
    # Shape-aligned trajectory (INS rotated/scaled/translated onto
    # the GPS truth for display). Only populated when the log
    # contained a GPS stream; ``None`` otherwise.
    trajectory_aligned_csv_url: str | None = None
    samples: int | None = None
    duration_s: float | None = None


# A dict keyed by run_id. In production we'd use Redis / DynamoDB; here we
# rely on the uvicorn single-process model being the common case.
_RUNS: dict[str, RunRecord] = {}


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------


app = FastAPI(
    title="INS Backend",
    description=(
        "Inertial Navigation System for the GlobalLogic 2026 hackathon. "
        "Upload ArduPilot DataFlash logs and retrieve the reconstructed "
        "GPS-denied trajectory as CSV / JSON."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


@app.on_event("startup")
def _startup_ensure_storage() -> None:
    """Guarantee upload/run folders exist (e.g. after moving the repo or clearing outputs)."""
    _ensure_storage_dirs()


# ---------------------------------------------------------------------------
# GitHub Actions periodic ping (optional; configure via env).
# ---------------------------------------------------------------------------

_GITHUB_ACTIONS_PING_STATE: dict[str, Any] = {
    "enabled": False,
    "repository": None,
    "interval_s": 10.0,
    "last_ping_at": None,
    "last_http_status": None,
    "last_error": None,
    "last_run": None,
}


def _github_api_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ins-backend-health-ping",
    }
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def _github_actions_ping_once(owner_repo: str) -> None:
    url = f"https://api.github.com/repos/{owner_repo}/actions/runs?per_page=1"
    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=_github_api_headers(), timeout=20.0)
    _GITHUB_ACTIONS_PING_STATE["last_ping_at"] = datetime.now(timezone.utc).isoformat()
    _GITHUB_ACTIONS_PING_STATE["last_http_status"] = response.status_code
    _GITHUB_ACTIONS_PING_STATE["last_error"] = None
    if response.status_code != 200:
        _GITHUB_ACTIONS_PING_STATE["last_error"] = response.text[:500]
        _GITHUB_ACTIONS_PING_STATE["last_run"] = None
        return
    payload = response.json()
    runs = payload.get("workflow_runs") or []
    if not runs:
        _GITHUB_ACTIONS_PING_STATE["last_run"] = None
        return
    r0 = runs[0]
    _GITHUB_ACTIONS_PING_STATE["last_run"] = {
        "id": r0.get("id"),
        "name": r0.get("name"),
        "status": r0.get("status"),
        "conclusion": r0.get("conclusion"),
        "html_url": r0.get("html_url"),
        "created_at": r0.get("created_at"),
    }


async def _github_actions_ping_loop(owner_repo: str, interval_s: float) -> None:
    while True:
        try:
            await _github_actions_ping_once(owner_repo)
        except Exception as exc:  # noqa: BLE001
            _GITHUB_ACTIONS_PING_STATE["last_ping_at"] = datetime.now(timezone.utc).isoformat()
            _GITHUB_ACTIONS_PING_STATE["last_http_status"] = None
            _GITHUB_ACTIONS_PING_STATE["last_error"] = str(exc)
            _GITHUB_ACTIONS_PING_STATE["last_run"] = None
        await asyncio.sleep(interval_s)


@app.on_event("startup")
async def _startup_github_actions_ping() -> None:
    """Poll GitHub Actions API on a fixed interval when ``GITHUB_REPOSITORY`` is set."""
    owner_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not owner_repo or "/" not in owner_repo:
        return
    raw_interval = os.environ.get("GITHUB_ACTIONS_PING_INTERVAL_S", "10").strip()
    try:
        interval_s = float(raw_interval)
    except ValueError:
        interval_s = 10.0
    if interval_s < 1.0:
        interval_s = 1.0
    _GITHUB_ACTIONS_PING_STATE["enabled"] = True
    _GITHUB_ACTIONS_PING_STATE["repository"] = owner_repo
    _GITHUB_ACTIONS_PING_STATE["interval_s"] = interval_s
    asyncio.create_task(_github_actions_ping_loop(owner_repo, interval_s))


class RunRequest(BaseModel):
    """Optional tuning parameters posted together with the log file."""

    start_stage: str = Field("PAD_IDLE", description="Stage marking t=0.")
    end_stage: str = Field("LANDED", description="Stage marking the end.")
    latitude_deg: float = Field(49.64, description="Launch site latitude.")
    target_imu_hz: float = Field(500.0, description="Target fused IMU rate.")
    calibration_window_s: float | None = Field(
        None,
        description=(
            "Length of the static pre-flight window used for gyro-bias "
            "calibration. ``None`` (default) means autodetect from FSTG."
        ),
    )
    auto_yaw_alignment: bool = Field(
        False,
        description="Enable boost-thrust yaw alignment (experimental).",
    )


def _resolve_stage(name: str) -> int:
    upper = name.strip().upper()
    if upper.isdigit():
        return int(upper)
    for stage_id, label in STAGE_NAMES.items():
        if label == upper:
            return stage_id
    raise HTTPException(400, f"Unknown flight stage: {name}")


def _result_to_record(run_id: str, filename: str, result: PipelineResult) -> RunRecord:
    validation_dict: dict | None = None
    if result.validation is not None:
        v = result.validation
        validation_dict = {
            # Shape-invariant metrics - these are the success criterion
            # in a GPS-denied setting because absolute origin and yaw
            # are unobservable from IMU + barometer alone.
            "shape_error_xy_m": v.shape_error_xy_m,
            "shape_endpoint_m": v.shape_endpoint_m,
            "shape_rotation_deg": v.shape_rotation_deg,
            "shape_scale": v.shape_scale,
            "turning_count_truth": v.turning_count_truth,
            "turning_count_estimate": v.turning_count_estimate,
            "turning_count_error": v.turning_count_error,
            "cumulative_turning_truth_deg": v.cumulative_turning_truth_deg,
            "cumulative_turning_estimate_deg": v.cumulative_turning_estimate_deg,
            "path_length_ratio": v.path_length_ratio,
            "speed_profile_rms_ms": v.speed_profile_rms_ms,
            "speed_correlation": v.speed_correlation,
            # Pre-alignment metrics, kept for backwards compatibility
            # (they mix in the unobservable yaw / origin).
            "endpoint_error_m": v.endpoint_error_m,
            "endpoint_error_xy_m": v.endpoint_error_xy_m,
            "endpoint_error_z_m": v.endpoint_error_z_m,
            "rms_crosstrack_m": v.rms_crosstrack_m,
            "rms_crosstrack_xy_m": v.rms_crosstrack_xy_m,
            "mean_absolute_z_error_m": v.mean_absolute_z_error_m,
            "max_absolute_z_error_m": v.max_absolute_z_error_m,
            "ground_truth_distance_m": v.ground_truth_distance_m,
            "estimated_distance_m": v.estimated_distance_m,
        }

    duration_s = float(result.navigation.time_s[-1] - result.navigation.time_s[0])
    aligned_url = (
        f"/api/v1/runs/{run_id}/trajectory/aligned"
        if result.aligned_position_ned is not None
        else None
    )
    return RunRecord(
        run_id=run_id,
        filename=filename,
        status="completed",
        summary=result.summary,
        validation=validation_dict,
        calibration=result.calibration_report,
        trajectory_csv_url=f"/api/v1/runs/{run_id}/trajectory",
        trajectory_aligned_csv_url=aligned_url,
        samples=int(result.navigation.time_s.size),
        duration_s=duration_s,
    )


def _write_aligned_csv(path: Path, time_s: np.ndarray, aligned_ned: np.ndarray) -> None:
    """Serialise a shape-aligned trajectory in the same ENU-up CSV
    format used for the raw trajectory (``timestamp,x,y,z``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    east = aligned_ned[:, 1]
    north = aligned_ned[:, 0]
    up = -aligned_ned[:, 2]
    rows = np.column_stack([time_s, east, north, up])
    np.savetxt(
        path,
        rows,
        delimiter=",",
        header="timestamp,x,y,z",
        comments="",
        fmt=["%.6f", "%.6f", "%.6f", "%.6f"],
    )


def _run_pipeline_background(run_id: str, upload_path: Path, config: PipelineConfig) -> None:
    """Heavy-lifting task executed in the background."""
    try:
        _RUNS[run_id] = _RUNS[run_id].model_copy(update={"status": "running"})
        result = run_pipeline(upload_path, config)
        _RUNS[run_id] = _result_to_record(run_id, _RUNS[run_id].filename, result)
        # Copy the CSV into the run folder so we can serve it back later.
        csv_target = OUTPUTS_DIR / run_id / "trajectory.csv"
        if config.output_csv is not None:
            # Output was already written by the pipeline; keep a canonical
            # copy under the run folder and also a snapshot of the JSON
            # summary for transparency.
            csv_source = Path(config.output_csv)
            if csv_source != csv_target:
                csv_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(csv_source, csv_target)
        # Additionally persist the shape-aligned trajectory (Procrustes
        # onto GPS, for visualisation only) when a GPS stream was
        # available. Consumers that want to overlay INS on a map
        # download this file; the real GPS-denied output is the plain
        # trajectory.csv above.
        if result.aligned_position_ned is not None:
            aligned_path = OUTPUTS_DIR / run_id / "trajectory_aligned.csv"
            _write_aligned_csv(
                aligned_path,
                result.navigation.time_s,
                result.aligned_position_ned,
            )
        summary_path = OUTPUTS_DIR / run_id / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "validation": _RUNS[run_id].validation,
                    "calibration": _RUNS[run_id].calibration,
                    "summary": _RUNS[run_id].summary,
                },
                indent=2,
            )
        )
    except Exception as exc:  # noqa: BLE001 - surface the error as a record
        _RUNS[run_id] = _RUNS[run_id].model_copy(
            update={"status": "failed", "error": str(exc)}
        )


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/health/github-actions")
def github_actions_health() -> dict[str, Any]:
    """Return the last GitHub Actions API ping (background task every ``interval_s``).

    Set ``GITHUB_REPOSITORY=owner/repo`` to enable the poller. Optional:
    ``GITHUB_TOKEN`` (higher rate limits / private repos),
    ``GITHUB_ACTIONS_PING_INTERVAL_S`` (default ``10``).
    """
    return dict(_GITHUB_ACTIONS_PING_STATE)


@app.post("/api/v1/runs", response_model=RunRecord)
async def create_run(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="ArduPilot .BIN log file."),
    start_stage: str = Form("PAD_IDLE"),
    end_stage: str = Form("LANDED"),
    latitude_deg: float = Form(49.64),
    target_imu_hz: float = Form(500.0),
    calibration_window_s: float | None = Form(None),
    auto_yaw_alignment: bool = Form(False),
) -> RunRecord:
    """Upload a log and start a new INS run.

    The BIN file is stored under ``outputs/uploads/{run_id}.BIN`` and a
    background task starts the pipeline immediately. The handler returns a
    ``queued`` record so the frontend can poll ``GET /runs/{id}``.
    """
    if not file.filename:
        raise HTTPException(400, "missing filename")
    if not file.filename.lower().endswith(".bin"):
        raise HTTPException(400, "expected a DataFlash .BIN log")

    run_id = uuid.uuid4().hex[:12]
    _ensure_storage_dirs()
    upload_path = UPLOADS_DIR / f"{run_id}.BIN"
    try:
        with upload_path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
    finally:
        file.file.close()

    output_csv = OUTPUTS_DIR / run_id / "trajectory.csv"
    config = PipelineConfig(
        start_stage=_resolve_stage(start_stage),
        end_stage=_resolve_stage(end_stage),
        calibration_window_s=calibration_window_s,
        latitude_deg=latitude_deg,
        target_imu_hz=target_imu_hz,
        output_csv=output_csv,
        auto_yaw_alignment=auto_yaw_alignment,
        compare_to_gps=True,
    )

    _RUNS[run_id] = RunRecord(
        run_id=run_id,
        status="queued",
        filename=file.filename,
    )
    background_tasks.add_task(_run_pipeline_background, run_id, upload_path, config)
    return _RUNS[run_id]


@app.get("/api/v1/runs", response_model=list[RunRecord])
def list_runs() -> list[RunRecord]:
    return list(_RUNS.values())


@app.get("/api/v1/runs/{run_id}", response_model=RunRecord)
def get_run(run_id: str) -> RunRecord:
    if run_id not in _RUNS:
        raise HTTPException(404, "run not found")
    return _RUNS[run_id]


@app.get("/api/v1/runs/{run_id}/trajectory")
def get_trajectory_csv(run_id: str) -> FileResponse:
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(404, "run not found")
    if record.status != "completed":
        raise HTTPException(409, f"run status is '{record.status}'")
    csv_path = OUTPUTS_DIR / run_id / "trajectory.csv"
    if not csv_path.is_file():
        raise HTTPException(404, "trajectory artefact not found on disk")
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"{record.filename.rsplit('.', 1)[0]}_trajectory.csv",
    )


@app.get("/api/v1/runs/{run_id}/points")
def get_trajectory_points(run_id: str, stride: int = 1) -> JSONResponse:
    """Return the trajectory as a JSON array of (t, x, y, z) tuples.

    ``stride`` allows the frontend to sub-sample the trajectory for smooth
    rendering in Three.js. Only every ``stride``-th sample is returned.
    """
    if stride < 1:
        raise HTTPException(400, "stride must be >= 1")
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(404, "run not found")
    if record.status != "completed":
        raise HTTPException(409, f"run status is '{record.status}'")
    csv_path = OUTPUTS_DIR / run_id / "trajectory.csv"
    if not csv_path.is_file():
        raise HTTPException(404, "trajectory artefact not found on disk")

    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if stride > 1:
        data = data[::stride]
    points = [
        {"t": float(row[0]), "x": float(row[1]), "y": float(row[2]), "z": float(row[3])}
        for row in data
    ]
    return JSONResponse({"run_id": run_id, "stride": stride, "points": points})

@app.get("/healthcheck")
def healthcheck() -> dict[str, Any]:
    return {"status": "ok"}

@app.get("/healthcheck/github-actions")
def github_actions_healthcheck() -> dict[str, Any]:
    return "OK"

@app.get("/api/v1/runs/{run_id}/trajectory/aligned")
def get_aligned_trajectory_csv(run_id: str) -> FileResponse:
    """Download the shape-aligned trajectory CSV.

    This is the raw INS path after a rigid 2-D Procrustes alignment
    (translation + rotation + isotropic scale) onto the GPS ground
    truth. Those three degrees of freedom are unobservable for a
    GPS-denied INS, so aligning them is the right way to compare
    shapes. Shape-alignment does **not** feed back into the filter
    and the CSV uses exactly the same ``timestamp,x,y,z`` schema as
    the raw one.
    """
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(404, "run not found")
    if record.status != "completed":
        raise HTTPException(409, f"run status is '{record.status}'")
    csv_path = OUTPUTS_DIR / run_id / "trajectory_aligned.csv"
    if not csv_path.is_file():
        raise HTTPException(
            404,
            "shape-aligned artefact not available (log had no GPS stream)",
        )
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"{record.filename.rsplit('.', 1)[0]}_trajectory_aligned.csv",
    )


@app.get("/api/v1/runs/{run_id}/aligned_points")
def get_aligned_trajectory_points(run_id: str, stride: int = 1) -> JSONResponse:
    """Return the shape-aligned trajectory as a JSON array.

    Analogous to ``/points`` but serves the aligned CSV. Useful for
    front-ends that want to overlay the INS path on a map: the raw
    INS would sit at a different origin / orientation because those
    quantities are unobservable without GPS.
    """
    if stride < 1:
        raise HTTPException(400, "stride must be >= 1")
    record = _RUNS.get(run_id)
    if record is None:
        raise HTTPException(404, "run not found")
    if record.status != "completed":
        raise HTTPException(409, f"run status is '{record.status}'")
    csv_path = OUTPUTS_DIR / run_id / "trajectory_aligned.csv"
    if not csv_path.is_file():
        raise HTTPException(
            404,
            "shape-aligned artefact not available (log had no GPS stream)",
        )
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if stride > 1:
        data = data[::stride]
    points = [
        {"t": float(row[0]), "x": float(row[1]), "y": float(row[2]), "z": float(row[3])}
        for row in data
    ]
    return JSONResponse({"run_id": run_id, "stride": stride, "points": points})
