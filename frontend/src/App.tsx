import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  getPoints,
  getRun,
  health as apiHealth,
  uploadRun,
  type RunRecord,
  type TrajectoryPoint,
} from './api';
import { derive, fmt } from './trajectoryMath';
import { TrajectoryViewer } from './components/TrajectoryViewer';
import { ViewerStage } from './components/ViewerStage';
import { AltitudeChart, SpeedChart } from './components/Charts';
import { MoreSection } from './components/MoreSection';
import { Timeline } from './components/Timeline';

type AppState = 'idle' | 'uploading' | 'processing' | 'ready' | 'error';

export default function App() {
  const [state, setState] = useState<AppState>('idle');
  const [run, setRun] = useState<RunRecord | null>(null);
  const [points, setPoints] = useState<TrajectoryPoint[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const [moreOpen, setMoreOpen] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const ok = await apiHealth();
      if (!cancelled) setBackendOk(ok);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const series = useMemo(() => (points ? derive(points) : null), [points]);

  // Duration of the flight in "flight seconds" (trajectory time axis).
  const duration = series?.duration ?? 0;

  // When a new trajectory is loaded, reset the scrubber to start.
  useEffect(() => {
    setCurrentTime(0);
  }, [points]);

  const pollRun = useCallback(async (runId: string) => {
    const maxAttempts = 600;
    for (let i = 0; i < maxAttempts; i++) {
      const r = await getRun(runId);
      setRun(r);
      if (r.status === 'completed') return r;
      if (r.status === 'failed') throw new Error(r.error ?? 'pipeline failed');
      await new Promise((res) => setTimeout(res, 1000));
    }
    throw new Error('timeout waiting for pipeline to finish');
  }, []);

  const handleFile = useCallback(
    async (file: File) => {
      setError(null);
      setMoreOpen(false);
      setPoints(null);
      setRun(null);
      setState('uploading');
      try {
        const initial = await uploadRun(file);
        setRun(initial);
        setState('processing');
        const completed = await pollRun(initial.run_id);
        const payload = await getPoints(completed.run_id, 2);
        setPoints(payload.points);
        setState('ready');
      } catch (e: unknown) {
        const msg = e instanceof Error ? e.message : String(e);
        setError(msg);
        setState('error');
      }
    },
    [pollRun],
  );

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = '';
  };

  const openPicker = () => fileInput.current?.click();

  const handleTick = useCallback(
    (dt: number) => {
      setCurrentTime((prev) => Math.min(duration, prev + dt));
    },
    [duration],
  );

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="logo">N</div>
          <span>INS Navigator</span>
          <span className="subtitle">· GPS-denied trajectory reconstruction</span>
        </div>
        <div className="spacer" />

        <div className="status" title={backendOk ? 'Backend reachable' : 'Backend offline'}>
          <span
            className={
              'dot ' +
              (state === 'processing' || state === 'uploading'
                ? 'busy'
                : backendOk
                  ? 'ok'
                  : backendOk === false
                    ? 'err'
                    : '')
            }
          />
          {statusLabel(state, run)}
        </div>

        <input
          ref={fileInput}
          type="file"
          accept=".bin,.BIN"
          className="hidden-file"
          onChange={onFileChange}
        />
        <button
          className="primary"
          onClick={openPicker}
          disabled={state === 'uploading' || state === 'processing'}
        >
          {state === 'uploading' || state === 'processing' ? 'Working…' : 'Upload .BIN'}
        </button>
      </header>

      <main className="main">
        <ViewerStage state={state} backendOk={backendOk} run={run} series={series}>
          <section className="viewer3d">
            {points && series ? (
              <>
                <TrajectoryViewer points={points} currentTime={currentTime} />
                <div className="viewer-metrics-hud" role="status" aria-live="polite">
                  <div className="metric-hud-pill metric-hud-pill--hero">
                    <span className="metric-hud-label">Apogee</span>
                    <span className="metric-hud-value">{fmt(series.apogee, 'm')}</span>
                  </div>
                  <div className="metric-hud-pill metric-hud-pill--hero">
                    <span className="metric-hud-label">Max speed</span>
                    <span className="metric-hud-value">{fmt(series.maxSpeed, 'm/s')}</span>
                  </div>
                  <div className="metric-hud-pill metric-hud-pill--hero">
                    <span className="metric-hud-label">Ground distance</span>
                    <span className="metric-hud-value">{fmt(series.totalDistance, 'm')}</span>
                  </div>
                  <div className="metric-hud-pill">
                    <span className="metric-hud-label">Duration</span>
                    <span className="metric-hud-value">{fmt(run?.duration_s, 's')}</span>
                  </div>
                  {series.outliersRejected > 0 && (
                    <div
                      className="metric-hud-pill metric-hud-pill--subtle"
                      title="Spikes suppressed by the Hampel outlier filter."
                    >
                      <span className="metric-hud-label">Denoised</span>
                      <span className="metric-hud-value">{series.outliersRejected}</span>
                    </div>
                  )}
                </div>
                <Timeline
                  duration={duration}
                  currentTime={currentTime}
                  onSeek={setCurrentTime}
                  onTick={handleTick}
                />
              </>
            ) : (
              <div className="empty-state">
                <h2>
                  {state === 'uploading'
                    ? 'Uploading…'
                    : state === 'processing'
                      ? 'Reconstructing trajectory…'
                      : 'Drop a flight log to begin'}
                </h2>
                <p>
                  {state === 'processing'
                    ? 'The pipeline is fusing IMU + barometer streams, calibrating biases and integrating the strapdown INS. This takes 10–30 s depending on log size.'
                    : 'Upload an ArduPilot .BIN log. The backend fuses redundant IMUs (Kalman), baro-aids attitude, and integrates a GPS-denied trajectory you can rotate, orbit, and inspect below.'}
                </p>
                {(state === 'idle' || state === 'error') && (
                  <button className="primary" onClick={openPicker}>
                    {state === 'error' ? 'Try another file' : 'Choose a .BIN file'}
                  </button>
                )}
                {error && (
                  <div className="banner error" style={{ marginTop: 14, maxWidth: 620 }}>
                    <span>⚠</span>
                    <span>{error}</span>
                  </div>
                )}
              </div>
            )}
          </section>
        </ViewerStage>

        {series && (
          <>
            <section className="charts-row">
              <AltitudeChart series={series} compact />
              <SpeedChart series={series} compact />
            </section>
            <div className="more-row">
              <button className="ghost" onClick={() => setMoreOpen((v) => !v)}>
                {moreOpen ? 'Hide details ↑' : 'More ↓'}
              </button>
            </div>
            {moreOpen && run && (
              <MoreSection
                series={series}
                run={run}
                onClose={() => setMoreOpen(false)}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}

function statusLabel(state: AppState, run: RunRecord | null): string {
  switch (state) {
    case 'idle':
      return 'ready';
    case 'uploading':
      return 'uploading file';
    case 'processing':
      return run?.status === 'running' ? 'running INS pipeline' : 'queued';
    case 'ready':
      return `run ${run?.run_id?.slice(0, 8) ?? ''}`;
    case 'error':
      return 'error';
  }
}
