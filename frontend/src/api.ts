export type RunStatus = 'queued' | 'running' | 'completed' | 'failed';

export interface RunRecord {
  run_id: string;
  status: RunStatus;
  filename: string;
  summary: string | null;
  error: string | null;
  validation: Record<string, number> | null;
  calibration: Record<string, number> | null;
  trajectory_csv_url: string | null;
  trajectory_aligned_csv_url: string | null;
  samples: number | null;
  duration_s: number | null;
}

export interface TrajectoryPoint {
  t: number;
  x: number;
  y: number;
  z: number;
}

export interface PointsResponse {
  run_id: string;
  stride: number;
  points: TrajectoryPoint[];
}

const BASE = '/api/v1';

function isBackendDownStatus(status: number): boolean {
  // Vite dev-proxy surfaces ECONNREFUSED as 500 with an empty body.
  // Production reverse proxies typically use 502/503/504 for the same.
  return status === 500 || status === 502 || status === 503 || status === 504;
}

async function jsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    if (isBackendDownStatus(res.status) && !text) {
      throw new Error(
        'Backend is not reachable on http://127.0.0.1:8000. Start it with ' +
          '`python backend/ins_backend/scripts/serve_api.py --port 8000` ' +
          'and retry.',
      );
    }
    throw new Error(`${res.status} ${res.statusText}${text ? ' — ' + text : ''}`);
  }
  return (await res.json()) as T;
}

export async function uploadRun(
  file: File,
  opts: {
    start_stage?: string;
    end_stage?: string;
    latitude_deg?: number;
    target_imu_hz?: number;
    auto_yaw_alignment?: boolean;
  } = {},
): Promise<RunRecord> {
  const fd = new FormData();
  fd.append('file', file);
  if (opts.start_stage) fd.append('start_stage', opts.start_stage);
  if (opts.end_stage) fd.append('end_stage', opts.end_stage);
  if (opts.latitude_deg != null) fd.append('latitude_deg', String(opts.latitude_deg));
  if (opts.target_imu_hz != null) fd.append('target_imu_hz', String(opts.target_imu_hz));
  if (opts.auto_yaw_alignment != null)
    fd.append('auto_yaw_alignment', String(opts.auto_yaw_alignment));

  const res = await fetch(`${BASE}/runs`, { method: 'POST', body: fd });
  return jsonOrThrow<RunRecord>(res);
}

export async function getRun(runId: string): Promise<RunRecord> {
  const res = await fetch(`${BASE}/runs/${runId}`);
  return jsonOrThrow<RunRecord>(res);
}

export async function getPoints(runId: string, stride = 1): Promise<PointsResponse> {
  const res = await fetch(`${BASE}/runs/${runId}/points?stride=${stride}`);
  return jsonOrThrow<PointsResponse>(res);
}

export async function getAlignedPoints(
  runId: string,
  stride = 1,
): Promise<PointsResponse | null> {
  const res = await fetch(`${BASE}/runs/${runId}/aligned_points?stride=${stride}`);
  if (res.status === 404) return null;
  return jsonOrThrow<PointsResponse>(res);
}

export async function health(): Promise<boolean> {
  try {
    const res = await fetch(`${BASE}/health`);
    return res.ok;
  } catch {
    return false;
  }
}
