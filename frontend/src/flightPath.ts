/**
 * Flight-path preprocessing for the 3D viewer.
 *
 * Raw INS output is noisy (impulsive spikes) AND suffers from sustained
 * drift bursts near the end of long logs. Animating the drone directly
 * from those points makes it teleport / zip through non-physical loops.
 *
 * This module turns the raw backend trajectory into a smooth, uniformly
 * resampled `FlightSample[]` with per-sample position, velocity and a
 * drone-like attitude (yaw / pitch / roll). Consumers call `sampleAt` to
 * interpolate continuously in time — no nearest-neighbour snapping.
 *
 * Pipeline (flight-time, not wall-clock):
 *   1. ENU → Three.js frame.
 *   2. Hampel spike rejection on each axis twice (~0.55 s, 2.0·MAD) — very
 *      aggressive so long logs with drift bursts still animate cleanly.
 *   3. Uniform resample at 25 Hz (dt = 0.04 s) for extra temporal averaging.
 *   4. Physical speed clamp: successive samples cannot move faster than
 *      `MAX_SPEED_MS`. Anything exceeding that is INS drift and gets
 *      clipped to a plausible displacement. This kills the "drone flies
 *      through 5 sharp turns in a split-second" artefact at end-of-log.
 *   5. Triple Gaussian low-pass on positions (~1.4 s effective) to kill
 *      residual jitter before attitude is derived.
 *   6. Centred-difference velocity.
 *   7. Drone attitude:
 *        - yaw = atan2(-vx, -vz)  (drone's visual forward is -Z)
 *        - pitch = asin(vy / speed), capped at ±45° so the model tilts
 *          like a multirotor, not like a rocket;
 *        - roll = atan(v·ω/g)  (coordinated-turn banking), capped at 60°.
 *      Each channel is separately smoothed so sudden manoeuvres don't
 *      translate to jitter.
 */

import type { TrajectoryPoint } from './api';

export interface FlightSample {
  t: number;
  /** Three.js world position (x, y=up, z). */
  pos: [number, number, number];
  /** Three.js world velocity (m/s). */
  vel: [number, number, number];
  speed: number;
  /** Rotation around world +Y. Yaw = 0 ⇒ drone faces -Z. */
  yaw: number;
  /** Climb angle (positive = nose up), capped at ±45°. */
  pitch: number;
  /** Banking roll (positive = right), capped at ±60°. */
  roll: number;
}

/** Agricultural / hobby-drone plausibility cap. */
const MAX_SPEED_MS = 120;
const MAX_PITCH_RAD = (45 * Math.PI) / 180;
const MAX_ROLL_RAD = (60 * Math.PI) / 180;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

export function buildFlightPath(points: TrajectoryPoint[]): FlightSample[] {
  const n = points.length;
  if (n < 2) return [];

  // 1. ENU (x=East, y=North, z=Up) → Three.js (x, y=up, z=-North).
  const t = new Array<number>(n);
  const x0 = new Array<number>(n);
  const y0 = new Array<number>(n);
  const z0 = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const p = points[i];
    t[i] = p.t;
    x0[i] = p.x;
    y0[i] = p.z;
    z0[i] = -p.y;
  }

  const dtMed = medianDt(t);
  const hWin = forceOdd(Math.max(7, Math.min(201, Math.round(0.55 / dtMed))));

  // 2. Hampel spike rejection — two passes catch bursts the first pass softens.
  const x1 = hampel(hampel(x0, hWin, 2.0), hWin, 2.0);
  const y1 = hampel(hampel(y0, hWin, 2.0), hWin, 2.0);
  const z1 = hampel(hampel(z0, hWin, 2.0), hWin, 2.0);

  // 3. Resample at 25 Hz (fewer points + interpolation ⇒ smoother path).
  const DT = 0.04;
  const t0 = t[0];
  const tEnd = t[n - 1];
  const m = Math.max(2, Math.floor((tEnd - t0) / DT) + 1);
  const tt = new Array<number>(m);
  const xx = new Array<number>(m);
  const yy = new Array<number>(m);
  const zz = new Array<number>(m);
  let j = 0;
  for (let i = 0; i < m; i++) {
    const tq = t0 + i * DT;
    while (j < n - 1 && t[j + 1] < tq) j++;
    const k = Math.min(n - 1, j + 1);
    const span = Math.max(1e-9, t[k] - t[j]);
    const a = Math.min(1, Math.max(0, (tq - t[j]) / span));
    tt[i] = tq;
    xx[i] = x1[j] + (x1[k] - x1[j]) * a;
    yy[i] = y1[j] + (y1[k] - y1[j]) * a;
    zz[i] = z1[j] + (z1[k] - z1[j]) * a;
  }

  // 4. Physical speed clamp. If the drift says the drone moved 40 m in
  //    20 ms (= 2 km/s) we shorten that jump to what MAX_SPEED_MS·DT
  //    allows, preserving the direction of motion. Accumulates naturally:
  //    subsequent samples continue from the clamped position.
  const maxStep = MAX_SPEED_MS * DT;
  let clamped = 0;
  for (let i = 1; i < m; i++) {
    const dx = xx[i] - xx[i - 1];
    const dy = yy[i] - yy[i - 1];
    const dz = zz[i] - zz[i - 1];
    const dist = Math.hypot(dx, dy, dz);
    if (dist > maxStep) {
      const k = maxStep / dist;
      xx[i] = xx[i - 1] + dx * k;
      yy[i] = yy[i - 1] + dy * k;
      zz[i] = zz[i - 1] + dz * k;
      clamped++;
    }
  }
  if (clamped > 0) {
    // eslint-disable-next-line no-console
    console.debug(
      `[flightPath] speed-clamped ${clamped} / ${m} samples (>${MAX_SPEED_MS} m/s)`,
    );
  }

  // 5. Heavy Gaussian stack on positions (three passes ≈ very soft trajectory).
  const gWinPos = forceOdd(Math.max(9, Math.min(151, Math.round(1.4 / DT))));
  let xs = gaussian(xx, gWinPos);
  let ys = gaussian(yy, gWinPos);
  let zs = gaussian(zz, gWinPos);
  xs = gaussian(xs, gWinPos);
  ys = gaussian(ys, gWinPos);
  zs = gaussian(zs, gWinPos);
  xs = gaussian(xs, forceOdd(Math.max(7, Math.round(0.5 / DT))));
  ys = gaussian(ys, forceOdd(Math.max(7, Math.round(0.5 / DT))));
  zs = gaussian(zs, forceOdd(Math.max(7, Math.round(0.5 / DT))));

  // Second clamp after smoothing (rare overshoots from convolution edges).
  for (let i = 1; i < m; i++) {
    const dx = xs[i] - xs[i - 1];
    const dy = ys[i] - ys[i - 1];
    const dz = zs[i] - zs[i - 1];
    const dist = Math.hypot(dx, dy, dz);
    if (dist > maxStep) {
      const k = maxStep / dist;
      xs[i] = xs[i - 1] + dx * k;
      ys[i] = ys[i - 1] + dy * k;
      zs[i] = zs[i - 1] + dz * k;
    }
  }

  // 6. Centred-difference velocity.
  const vx = new Array<number>(m);
  const vy = new Array<number>(m);
  const vz = new Array<number>(m);
  for (let i = 0; i < m; i++) {
    const ip = Math.max(0, i - 1);
    const iN = Math.min(m - 1, i + 1);
    const dt = Math.max(1e-6, tt[iN] - tt[ip]);
    vx[i] = (xs[iN] - xs[ip]) / dt;
    vy[i] = (ys[iN] - ys[ip]) / dt;
    vz[i] = (zs[iN] - zs[ip]) / dt;
  }

  // 7. Attitude.
  const speed = new Array<number>(m);
  const yaw = new Array<number>(m);
  const pitch = new Array<number>(m);
  let lastYaw = 0;
  for (let i = 0; i < m; i++) {
    const horiz = Math.hypot(vx[i], vz[i]);
    speed[i] = Math.hypot(vx[i], vy[i], vz[i]);
    // Yaw: drone model's visual forward is -Z, so to point -Z at
    // (vx, _, vz) we need rotation atan2(-vx, -vz) around +Y.
    if (horiz > 0.4) {
      lastYaw = Math.atan2(-vx[i], -vz[i]);
    }
    yaw[i] = lastYaw;
    // Pitch: climb angle, but cap at ±45° for drone-like looks.
    const fpa = speed[i] > 0.2 ? Math.asin(vy[i] / Math.max(0.2, speed[i])) : 0;
    pitch[i] = clamp(fpa, -MAX_PITCH_RAD, MAX_PITCH_RAD);
  }
  const yawU = unwrap(yaw);

  // Coordinated-turn roll.
  const g = 9.81;
  const rollRaw = new Array<number>(m);
  for (let i = 0; i < m; i++) {
    const ip = Math.max(0, i - 1);
    const iN = Math.min(m - 1, i + 1);
    const dt = Math.max(1e-6, tt[iN] - tt[ip]);
    const omega = (yawU[iN] - yawU[ip]) / dt;
    rollRaw[i] = clamp(
      Math.atan2(speed[i] * omega, g),
      -MAX_ROLL_RAD,
      MAX_ROLL_RAD,
    );
  }

  // Per-channel low-pass so the rotation is always smooth.
  const rollSm = gaussian(rollRaw, forceOdd(Math.max(7, Math.min(101, Math.round(0.9 / DT)))));
  const pitchSm = gaussian(pitch, forceOdd(Math.max(7, Math.min(101, Math.round(0.65 / DT)))));
  const yawSm = gaussian(yawU, forceOdd(Math.max(7, Math.min(101, Math.round(0.55 / DT)))));

  const out = new Array<FlightSample>(m);
  for (let i = 0; i < m; i++) {
    out[i] = {
      t: tt[i],
      pos: [xs[i], ys[i], zs[i]],
      vel: [vx[i], vy[i], vz[i]],
      speed: speed[i],
      yaw: yawSm[i],
      pitch: pitchSm[i],
      roll: rollSm[i],
    };
  }
  return out;
}

/** Continuously interpolate a FlightSample at an arbitrary flight time. */
export function sampleAt(samples: FlightSample[], time: number): FlightSample {
  if (samples.length === 0) {
    return {
      t: 0,
      pos: [0, 0, 0],
      vel: [0, 0, 0],
      speed: 0,
      yaw: 0,
      pitch: 0,
      roll: 0,
    };
  }
  if (time <= samples[0].t) return samples[0];
  const last = samples[samples.length - 1];
  if (time >= last.t) return last;

  // Uniform grid → O(1) index.
  const dt = samples[1].t - samples[0].t;
  const f = (time - samples[0].t) / dt;
  const lo = Math.max(0, Math.min(samples.length - 2, Math.floor(f)));
  const hi = lo + 1;
  const u = f - lo;

  const a = samples[lo];
  const b = samples[hi];
  return {
    t: time,
    pos: [lerp(a.pos[0], b.pos[0], u), lerp(a.pos[1], b.pos[1], u), lerp(a.pos[2], b.pos[2], u)],
    vel: [lerp(a.vel[0], b.vel[0], u), lerp(a.vel[1], b.vel[1], u), lerp(a.vel[2], b.vel[2], u)],
    speed: lerp(a.speed, b.speed, u),
    yaw: lerp(a.yaw, b.yaw, u),
    pitch: lerp(a.pitch, b.pitch, u),
    roll: lerp(a.roll, b.roll, u),
  };
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

function medianDt(t: number[]): number {
  const dts: number[] = [];
  for (let i = 1; i < t.length; i++) dts.push(t[i] - t[i - 1]);
  dts.sort((a, b) => a - b);
  return dts[dts.length >> 1] || 0.004;
}

function forceOdd(n: number): number {
  return n % 2 === 0 ? n + 1 : n;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, u: number): number {
  return a + (b - a) * u;
}

function hampel(arr: number[], w: number, k: number): number[] {
  const half = w >> 1;
  const out = arr.slice();
  const buf: number[] = [];
  for (let i = 0; i < arr.length; i++) {
    buf.length = 0;
    const lo = Math.max(0, i - half);
    const hi = Math.min(arr.length - 1, i + half);
    for (let j = lo; j <= hi; j++) buf.push(arr[j]);
    buf.sort((a, b) => a - b);
    const med = buf[buf.length >> 1];
    const devs = buf.map((v) => Math.abs(v - med));
    devs.sort((a, b) => a - b);
    const mad = 1.4826 * devs[devs.length >> 1];
    if (mad > 0 && Math.abs(arr[i] - med) > k * mad) {
      out[i] = med;
    }
  }
  return out;
}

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

function unwrap(a: number[]): number[] {
  const out = a.slice();
  for (let i = 1; i < out.length; i++) {
    let d = out[i] - out[i - 1];
    while (d > Math.PI) {
      out[i] -= 2 * Math.PI;
      d = out[i] - out[i - 1];
    }
    while (d < -Math.PI) {
      out[i] += 2 * Math.PI;
      d = out[i] - out[i - 1];
    }
  }
  return out;
}
