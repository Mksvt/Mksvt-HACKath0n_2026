import type { ReactNode } from 'react';
import type { RunRecord } from '../api';
import type { DerivedSeries } from '../trajectoryMath';
import { fmt } from '../trajectoryMath';

type AppState = 'idle' | 'uploading' | 'processing' | 'ready' | 'error';

interface Props {
  children: ReactNode;
  state: AppState;
  backendOk: boolean | null;
  run: RunRecord | null;
  series: DerivedSeries | null;
}

export function ViewerStage({ children, state, backendOk, run, series }: Props) {
  const hasData = series != null && run != null;

  return (
    <div className="viewer-stage">
      <aside className="viewer-rail viewer-rail--left" aria-label="Session panel">
        <div className="rail-card rail-card--accent">
          <h3 className="rail-title">Session</h3>
          <div className="rail-row rail-row--large">
            <span className="rail-label">API</span>
            <span className={`rail-value rail-value--large ${backendOk ? 'rail-ok' : backendOk === false ? 'rail-bad' : ''}`}>
              {backendOk === null ? '…' : backendOk ? 'Connected' : 'Offline'}
            </span>
          </div>
          <div className="rail-row rail-row--large">
            <span className="rail-label">State</span>
            <span className="rail-value rail-value--large">{state}</span>
          </div>
          {run && (
            <>
              <div className="rail-divider" />
              <div className="rail-row rail-row--stack">
                <span className="rail-label">File</span>
                <span className="rail-filename rail-filename--present" title={run.filename}>
                  {run.filename}
                </span>
              </div>
              {run.run_id && (
                <div className="rail-row rail-row--stack rail-row--tight">
                  <span className="rail-label">Run ID</span>
                  <span className="rail-mono rail-mono--large">{run.run_id}</span>
                </div>
              )}
            </>
          )}
        </div>

        {hasData && (
          <div className="rail-card rail-card--stats rail-card--present">
            <h3 className="rail-title">Log & timing</h3>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Duration</span>
              <span className="rail-stat-num">{fmt(run.duration_s, 's')}</span>
            </div>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Samples (points)</span>
              <span className="rail-stat-num">{run.samples != null ? String(run.samples) : '—'}</span>
            </div>
            {series.outliersRejected > 0 && (
              <div className="rail-stat rail-stat--hero">
                <span className="rail-stat-label">Denoised samples</span>
                <span className="rail-stat-num">{String(series.outliersRejected)}</span>
              </div>
            )}
          </div>
        )}

        <div className="rail-card">
          <h3 className="rail-title">Axes (ENU → scene)</h3>
          <ul className="rail-axes rail-axes--large">
            <li>
              <span className="axis-swatch axis-x" /> East → <strong>+X</strong>
            </li>
            <li>
              <span className="axis-swatch axis-y" /> Up → <strong>+Y</strong>
            </li>
            <li>
              <span className="axis-swatch axis-z" /> North → <strong>−Z</strong>
            </li>
          </ul>
        </div>

        {!hasData && (
          <div className="rail-card rail-card--hint">
            <p className="rail-hint rail-hint--large">
              Upload a <code>.BIN</code> log to reconstruct the trajectory. Processing usually takes 10–30&nbsp;s.
            </p>
          </div>
        )}
      </aside>

      <div className="viewer-center">{children}</div>

      <aside className="viewer-rail viewer-rail--right" aria-label="Legend and metrics">
        <div className="rail-card">
          <h3 className="rail-title">Legend</h3>
          <ul className="rail-legend rail-legend--large">
            <li>
              <span className="leg-dot leg-full" /> Full path (faded)
            </li>
            <li>
              <span className="leg-dot leg-done" /> Flown so far
            </li>
            <li>
              <span className="leg-dot leg-start" /> Start
            </li>
            <li>
              <span className="leg-dot leg-apex" /> Apogee
            </li>
            <li>
              <span className="leg-dot leg-end" /> End
            </li>
          </ul>
        </div>

        {hasData && (
          <div className="rail-card rail-card--stats rail-card--present">
            <h3 className="rail-title">Flight metrics</h3>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Apogee</span>
              <span className="rail-stat-num rail-stat-num--accent">{fmt(series.apogee, 'm')}</span>
            </div>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Max speed</span>
              <span className="rail-stat-num rail-stat-num--accent">{fmt(series.maxSpeed, 'm/s')}</span>
            </div>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Ground distance</span>
              <span className="rail-stat-num rail-stat-num--accent">{fmt(series.totalDistance, 'm')}</span>
            </div>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Duration</span>
              <span className="rail-stat-num">{fmt(run.duration_s, 's')}</span>
            </div>
            <div className="rail-stat rail-stat--hero">
              <span className="rail-stat-label">Samples</span>
              <span className="rail-stat-num">{run.samples != null ? String(run.samples) : '—'}</span>
            </div>
            {series.outliersRejected > 0 && (
              <div className="rail-stat rail-stat--hero">
                <span className="rail-stat-label">Denoised</span>
                <span className="rail-stat-num">{String(series.outliersRejected)}</span>
              </div>
            )}
          </div>
        )}

        <div className="rail-card rail-card--hint">
          <h3 className="rail-title">Controls</h3>
          <ul className="rail-tips rail-tips--large">
            <li>Drag to orbit · scroll to zoom</li>
            <li>Use the timeline to scrub playback</li>
          </ul>
        </div>
      </aside>
    </div>
  );
}
