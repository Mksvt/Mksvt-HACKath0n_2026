import type { DerivedSeries } from '../trajectoryMath';
import { fmt } from '../trajectoryMath';
import type { RunRecord } from '../api';
import {
  AltitudeChart,
  SpeedChart,
  VerticalSpeedChart,
  HorizontalSpeedChart,
  TopDownChart,
  SideXZChart,
  SideYZChart,
  DistanceChart,
} from './Charts';

interface Props {
  series: DerivedSeries;
  run: RunRecord;
  onClose: () => void;
}

export function MoreSection({ series, run, onClose }: Props) {
  const validation = run.validation ?? {};
  const calibration = run.calibration ?? {};

  return (
    <section className="more-section">
      <div className="more-header">
        <h3>Flight analysis — {run.filename}</h3>
        <span className="chip">
          duration <strong>{fmt(run.duration_s, 's')}</strong>
        </span>
        <span className="chip">
          samples <strong>{run.samples ?? '—'}</strong>
        </span>
        {series.outliersRejected > 0 && (
          <span className="chip" title="Samples replaced by Hampel filter">
            noise removed <strong>{series.outliersRejected}</strong>
          </span>
        )}
        <div className="spacer" />
        <button className="ghost" onClick={onClose}>
          Collapse
        </button>
      </div>

      <div className="section-title">Key metrics</div>
      <div className="grid-3">
        <MetricCard label="Apogee" value={fmt(series.apogee, 'm')} />
        <MetricCard label="Max speed (p99)" value={fmt(series.maxSpeed, 'm/s')} />
        <MetricCard label="Ground distance" value={fmt(series.totalDistance, 'm')} />
        <MetricCard
          label="Shape error (aligned XY)"
          value={fmt(validation.shape_error_xy_m, 'm')}
        />
        <MetricCard
          label="Shape endpoint"
          value={fmt(validation.shape_endpoint_m, 'm')}
        />
        <MetricCard
          label="Best-fit rotation"
          value={fmt(validation.shape_rotation_deg, '°')}
        />
      </div>

      <div className="section-title">All plots</div>
      <div className="grid-2">
        <VerticalSpeedChart series={series} />
        <HorizontalSpeedChart series={series} />
        <TopDownChart series={series} />
        <DistanceChart series={series} />
        <SideXZChart series={series} />
        <SideYZChart series={series} />
        <AltitudeChart series={series} />
        <SpeedChart series={series} />
      </div>

      {Object.keys(calibration).length > 0 && (
        <>
          <div className="section-title" style={{ marginTop: 22 }}>
            Calibration
          </div>
          <div className="grid-3">
            {Object.entries(calibration).map(([k, v]) => (
              <MetricCard key={k} label={k} value={fmt(v)} small />
            ))}
          </div>
        </>
      )}

      {run.summary && (
        <>
          <div className="section-title" style={{ marginTop: 22 }}>
            Pipeline summary
          </div>
          <pre className="summary">{run.summary}</pre>
        </>
      )}
    </section>
  );
}

function MetricCard({
  label,
  value,
  small,
}: {
  label: string;
  value: string;
  small?: boolean;
}) {
  return (
    <div className="metric-card">
      <div className="label">{label}</div>
      <div className={small ? 'value small' : 'value'}>{value}</div>
    </div>
  );
}
