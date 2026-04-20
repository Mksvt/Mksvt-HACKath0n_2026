import type { TrajectoryPoint } from './api';

export interface DerivedSeries {
  t: number[];
  alt: number[];           // up (m)
  horizSpeed: number[];    // sqrt(vx^2 + vy^2) m/s
  vertSpeed: number[];     // vz m/s
  speed: number[];         // full 3D m/s
  x: number[];
  y: number[];
  z: number[];
  distance: number[];      // cumulative 2D distance
  apogee: number;
  maxSpeed: number;
  totalDistance: number;
  duration: number;
  /** Number of samples that were flagged as outliers and smoothed. */
  outliersRejected: number;
}

// ---- Filters ---------------------------------------------------------------

/** Physical cap — anything faster than this is treated as INS drift noise.
 *  Agricultural-drone / hobbyist-rocket regime; far above normal but tight
 *  enough to kill 250 m/s spikes that otherwise break the speed chart scale. */
const MAX_PLAUSIBLE_SPEED_MS = 120;

/** Hampel filter: replace samples that are > k*MAD from the rolling median
 *  with the median value. Classic robust outlier suppressor. */
function hampel(arr: number[], w = 9, k = 3.5): { cleaned: number[]; rejected: number } {
  const half = Math.floor(w / 2);
  const out = arr.slice();
  const buf: number[] = [];
  let rejected = 0;
  for (let i = 0; i < arr.length; i++) {
    buf.length = 0;
    const lo = Math.max(0, i - half);
    const hi = Math.min(arr.length - 1, i + half);
    for (let j = lo; j <= hi; j++) buf.push(arr[j]);
    buf.sort((a, b) => a - b);
    const med = buf[Math.floor(buf.length / 2)];
    const dev = buf.map((v) => Math.abs(v - med));
    dev.sort((a, b) => a - b);
    const mad = dev[Math.floor(dev.length / 2)];
    // 1.4826 is the MAD→σ factor for Gaussian data.
    const sigma = 1.4826 * mad;
    if (sigma > 0 && Math.abs(arr[i] - med) > k * sigma) {
      out[i] = med;
      rejected++;
    }
  }
  return { cleaned: out, rejected };
}

function medianDt(t: number[]): number {
  const dts: number[] = [];
  for (let i = 1; i < t.length; i++) dts.push(t[i] - t[i - 1]);
  dts.sort((a, b) => a - b);
  return dts[dts.length >> 1] || 0.004;
}

function forceOdd(n: number): number {
  return n % 2 === 0 ? n + 1 : n;
}

/** Gaussian moving average (same kernel as flightPath). */
function gaussian(arr: number[], w: number): number[] {
  const half = w >> 1;
  const sigma = Math.max(0.5, half / 2);
  const weights = new Array<number>(w);
  let s = 0;
  for (let i = 0; i < w; i++) {
    const d = i - half;
    weights[i] = Math.exp(-(d * d) / (2 * sigma * sigma));
    s += weights[i];
  }
  for (let i = 0; i < w; i++) weights[i] /= s;

  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    let sum = 0;
    let wsum = 0;
    for (let k = -half; k <= half; k++) {
      const j = i + k;
      if (j < 0 || j >= arr.length) continue;
      const wk = weights[k + half];
      sum += arr[j] * wk;
      wsum += wk;
    }
    out[i] = sum / wsum;
  }
  return out;
}

function rollingMean(arr: number[], w: number): number[] {
  const out = new Array<number>(arr.length);
  const half = Math.floor(w / 2);
  for (let i = 0; i < arr.length; i++) {
    let s = 0;
    let c = 0;
    const lo = Math.max(0, i - half);
    const hi = Math.min(arr.length - 1, i + half);
    for (let j = lo; j <= hi; j++) {
      s += arr[j];
      c++;
    }
    out[i] = s / c;
  }
  return out;
}

// ---- Main entry ------------------------------------------------------------

export function derive(points: TrajectoryPoint[]): DerivedSeries {
  const n = points.length;
  const t = new Array<number>(n);
  const x = new Array<number>(n);
  const y = new Array<number>(n);
  const z = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    t[i] = points[i].t;
    x[i] = points[i].x;
    y[i] = points[i].y;
    z[i] = points[i].z;
  }

  if (n < 2) {
    return {
      t,
      alt: z.slice(),
      horizSpeed: new Array(n).fill(0),
      vertSpeed: new Array(n).fill(0),
      speed: new Array(n).fill(0),
      x,
      y,
      z: z.slice(),
      distance: new Array(n).fill(0),
      apogee: n ? z[0] : 0,
      maxSpeed: 0,
      totalDistance: 0,
      duration: 0,
      outliersRejected: 0,
    };
  }

  const dtMed = medianDt(t);
  const hWin = forceOdd(Math.max(7, Math.min(201, Math.round(0.55 / dtMed))));
  const gWinLong = forceOdd(Math.max(15, Math.min(401, Math.round(1.2 / dtMed))));
  const gWinShort = forceOdd(Math.max(9, Math.min(201, Math.round(0.45 / dtMed))));
  const meanWin = forceOdd(Math.max(11, Math.min(151, Math.round(0.35 / dtMed))));

  // (1) Aggressive position cleanup first — speeds are derived from smoothed XYZ
  //     so dz/dt noise and end-of-log spikes don't pollute the charts.
  let rejected = 0;
  const hx1 = hampel(x, hWin, 2.0);
  const hy1 = hampel(y, hWin, 2.0);
  const hz1 = hampel(z, hWin, 2.0);
  rejected += hx1.rejected + hy1.rejected + hz1.rejected;
  const hx2 = hampel(hx1.cleaned, hWin, 2.0);
  const hy2 = hampel(hy1.cleaned, hWin, 2.0);
  const hz2 = hampel(hz1.cleaned, hWin, 2.0);
  rejected += hx2.rejected + hy2.rejected + hz2.rejected;
  let sx = hx2.cleaned;
  let sy = hy2.cleaned;
  let sz = hz2.cleaned;

  sx = gaussian(sx, gWinLong);
  sy = gaussian(sy, gWinLong);
  sz = gaussian(sz, gWinLong);
  sx = gaussian(sx, gWinLong);
  sy = gaussian(sy, gWinLong);
  sz = gaussian(sz, gWinLong);
  sx = gaussian(sx, gWinShort);
  sy = gaussian(sy, gWinShort);
  sz = gaussian(sz, gWinShort);

  const rawHoriz = new Array<number>(n).fill(0);
  const rawVert = new Array<number>(n).fill(0);
  const rawSpeed = new Array<number>(n).fill(0);
  for (let i = 1; i < n; i++) {
    const dt = Math.max(1e-6, t[i] - t[i - 1]);
    const dx = sx[i] - sx[i - 1];
    const dy = sy[i] - sy[i - 1];
    const dz = sz[i] - sz[i - 1];
    rawHoriz[i] = Math.hypot(dx, dy) / dt;
    rawVert[i] = dz / dt;
    rawSpeed[i] = Math.hypot(dx, dy, dz) / dt;
  }

  const clamp = (v: number, lim: number) =>
    v > lim ? lim : v < -lim ? -lim : v;
  for (let i = 0; i < n; i++) {
    rawSpeed[i] = clamp(rawSpeed[i], MAX_PLAUSIBLE_SPEED_MS);
    rawHoriz[i] = clamp(rawHoriz[i], MAX_PLAUSIBLE_SPEED_MS);
    rawVert[i] = clamp(rawVert[i], MAX_PLAUSIBLE_SPEED_MS);
  }

  const speedH = hampel(rawSpeed, hWin, 2.0);
  const horizH = hampel(rawHoriz, hWin, 2.0);
  const vertH = hampel(rawVert, hWin, 2.0);
  rejected += speedH.rejected + horizH.rejected + vertH.rejected;

  let speed = rollingMean(speedH.cleaned, meanWin);
  let horizSpeed = rollingMean(horizH.cleaned, meanWin);
  let vertSpeed = rollingMean(vertH.cleaned, meanWin);
  speed = gaussian(speed, meanWin);
  horizSpeed = gaussian(horizSpeed, meanWin);
  vertSpeed = gaussian(vertSpeed, meanWin);
  speed = rollingMean(speed, meanWin);
  horizSpeed = rollingMean(horizSpeed, meanWin);
  vertSpeed = rollingMean(vertSpeed, meanWin);

  const alt = gaussian(sz, gWinShort);

  const distance = new Array<number>(n);
  distance[0] = 0;
  for (let i = 1; i < n; i++) {
    distance[i] = distance[i - 1] + Math.hypot(sx[i] - sx[i - 1], sy[i] - sy[i - 1]);
  }

  const p99 = percentile(speed, 99);
  const apogee = Math.max(...alt);

  return {
    t,
    alt,
    horizSpeed,
    vertSpeed,
    speed,
    x: sx,
    y: sy,
    z: alt,
    distance,
    apogee: isFinite(apogee) ? apogee : 0,
    maxSpeed: p99,
    totalDistance: distance[n - 1] ?? 0,
    duration: n > 0 ? t[n - 1] - t[0] : 0,
    outliersRejected: rejected,
  };
}

// Helpers ------------------------------------------------------------------

function percentile(arr: number[], p: number): number {
  if (arr.length === 0) return 0;
  const sorted = arr.slice().sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * (sorted.length - 1)));
  return sorted[idx];
}

/** Downsample to ~`max` points for faster chart rendering. */
export function downsample<T>(arr: T[], max: number): T[] {
  if (arr.length <= max) return arr;
  const step = Math.ceil(arr.length / max);
  const out: T[] = [];
  for (let i = 0; i < arr.length; i += step) out.push(arr[i]);
  return out;
}

/** Format pretty numbers for metric cards. */
export function fmt(value: number | null | undefined, unit = '', digits = 2): string {
  if (value == null || !isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs >= 1e4) return `${(value / 1000).toFixed(digits)} k${unit}`;
  return `${value.toFixed(digits)}${unit ? ' ' + unit : ''}`;
}

/** Format seconds as `mm:ss.s`. */
export function fmtTime(seconds: number): string {
  if (!isFinite(seconds)) return '—';
  const s = Math.max(0, seconds);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${m}:${rem.toFixed(1).padStart(4, '0')}`;
}

/** Binary search for the sample index whose t is nearest `target`. */
export function nearestIndex(times: number[], target: number): number {
  if (times.length === 0) return 0;
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(times[lo - 1] - target) < Math.abs(times[lo] - target)) {
    return lo - 1;
  }
  return lo;
}
