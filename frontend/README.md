# INS Navigator — Frontend

React + TypeScript + Vite frontend for the GPS-denied INS backend. Uses
**Three.js** (via `@react-three/fiber` and `@react-three/drei`) for the 3D
trajectory viewer and **recharts** for the 2D plots.

## Layout

- One main window with a full 3D trajectory (orbit controls, animated
  rocket marker, start / apogee / end labels).
- Below the 3D view: two primary graphs — altitude vs time and speed vs
  time.
- A **More…** button opens a modal with the full analytics dashboard:
  vertical speed, horizontal speed, XY top-down, XZ/YZ side views,
  cumulative ground distance, and calibration + validation metrics.

## Running

From the **repository root** (parent of `frontend/`):

```bash
# 1. API on :8000
cd backend/ins_backend
uvicorn api.server:app --reload --port 8000
```

In a second terminal, again from the repo root:

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api/*` to `http://127.0.0.1:8000`, so the frontend talks to
the backend without CORS headaches.

## Flow

1. Click **Upload .BIN** and pick an ArduPilot DataFlash log.
2. The app uploads the file to `POST /api/v1/runs`, polls
   `GET /api/v1/runs/{id}` until status is `completed`, then loads the
   trajectory via `GET /api/v1/runs/{id}/points?stride=2`.
3. The 3D scene auto-frames the flight path. The two primary charts and
   the **More…** modal use the same points stream (no extra network
   round-trips).
