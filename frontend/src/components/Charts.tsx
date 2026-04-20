import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  ReferenceDot,
  ScatterChart,
  Scatter,
  ZAxis,
} from 'recharts';
import type { DerivedSeries } from '../trajectoryMath';
import { downsample, fmt } from '../trajectoryMath';

const TOOLTIP_STYLE = {
  backgroundColor: '#121b30',
  border: '1px solid #2c3a5d',
  borderRadius: 6,
  fontSize: 12,
} as const;

interface ChartProps {
  series: DerivedSeries;
  compact?: boolean;
}

function timeSeries(t: number[], y: number[]) {
  const data = t.map((tt, i) => ({ t: tt, y: y[i] }));
  return downsample(data, 1200);
}

export function AltitudeChart({ series, compact }: ChartProps) {
  const data = timeSeries(series.t, series.alt);
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Altitude (Up) vs Time</span>
        <span className="metric">apogee {fmt(series.apogee, 'm')}</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={compact ? 170 : 280}>
          <LineChart data={data} margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis
              dataKey="t"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={(v) => `${v.toFixed(0)}s`}
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
            />
            <YAxis
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
              tickFormatter={(v) => `${v.toFixed(0)}`}
            />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(v) => `t = ${Number(v).toFixed(2)} s`}
              formatter={(v: number) => [`${v.toFixed(2)} m`, 'altitude']}
            />
            <Line
              type="monotone"
              dataKey="y"
              stroke="#7dd3fc"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function SpeedChart({ series, compact }: ChartProps) {
  const data = timeSeries(series.t, series.speed);
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Speed vs Time</span>
        <span className="metric">max {fmt(series.maxSpeed, 'm/s')}</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={compact ? 170 : 280}>
          <LineChart data={data} margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis
              dataKey="t"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={(v) => `${v.toFixed(0)}s`}
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
            />
            <YAxis
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
              tickFormatter={(v) => `${v.toFixed(0)}`}
            />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(v) => `t = ${Number(v).toFixed(2)} s`}
              formatter={(v: number) => [`${v.toFixed(2)} m/s`, 'speed']}
            />
            <Line
              type="monotone"
              dataKey="y"
              stroke="#fbbf24"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function VerticalSpeedChart({ series }: ChartProps) {
  const data = timeSeries(series.t, series.vertSpeed);
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Vertical speed (dz/dt)</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={data} margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis
              dataKey="t"
              type="number"
              tickFormatter={(v) => `${v.toFixed(0)}s`}
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
            />
            <YAxis tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(v) => `t = ${Number(v).toFixed(2)} s`}
              formatter={(v: number) => [`${v.toFixed(2)} m/s`, 'vz']}
            />
            <Line
              type="monotone"
              dataKey="y"
              stroke="#a78bfa"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function HorizontalSpeedChart({ series }: ChartProps) {
  const data = timeSeries(series.t, series.horizSpeed);
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Horizontal speed</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={data} margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis
              dataKey="t"
              type="number"
              tickFormatter={(v) => `${v.toFixed(0)}s`}
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
            />
            <YAxis tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(v) => `t = ${Number(v).toFixed(2)} s`}
              formatter={(v: number) => [`${v.toFixed(2)} m/s`, 'horiz']}
            />
            <Line
              type="monotone"
              dataKey="y"
              stroke="#34d399"
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function TopDownChart({ series }: ChartProps) {
  const data = downsample(
    series.x.map((xv, i) => ({ x: xv, y: series.y[i] })),
    1200,
  );
  const last = data[data.length - 1];
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Top-down XY (East ↔ North)</span>
        <span className="metric">end ({fmt(last?.x, 'm')}, {fmt(last?.y, 'm')})</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={280}>
          <ScatterChart margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis
              type="number"
              dataKey="x"
              name="East"
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
              tickFormatter={(v) => `${v.toFixed(0)}`}
            />
            <YAxis
              type="number"
              dataKey="y"
              name="North"
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
              tickFormatter={(v) => `${v.toFixed(0)}`}
            />
            <ZAxis range={[8, 8]} />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              formatter={(v: number) => [`${v.toFixed(2)} m`]}
              cursor={{ stroke: '#7dd3fc' }}
            />
            <Scatter data={data} fill="#7dd3fc" line={{ stroke: '#7dd3fc', strokeWidth: 2 }} shape={() => <g />} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function SideXZChart({ series }: ChartProps) {
  const data = downsample(
    series.x.map((xv, i) => ({ x: xv, y: series.z[i] })),
    1200,
  );
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Side view XZ (East ↔ Up)</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={240}>
          <ScatterChart margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis type="number" dataKey="x" tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <YAxis type="number" dataKey="y" tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v: number) => [`${v.toFixed(2)} m`]} />
            <Scatter data={data} fill="#fbbf24" line={{ stroke: '#fbbf24', strokeWidth: 2 }} shape={() => <g />} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function SideYZChart({ series }: ChartProps) {
  const data = downsample(
    series.y.map((yv, i) => ({ x: yv, y: series.z[i] })),
    1200,
  );
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Side view YZ (North ↔ Up)</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={240}>
          <ScatterChart margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis type="number" dataKey="x" tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <YAxis type="number" dataKey="y" tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v: number) => [`${v.toFixed(2)} m`]} />
            <Scatter data={data} fill="#a78bfa" line={{ stroke: '#a78bfa', strokeWidth: 2 }} shape={() => <g />} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function DistanceChart({ series }: ChartProps) {
  const data = timeSeries(series.t, series.distance);
  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>Cumulative ground distance</span>
        <span className="metric">total {fmt(series.totalDistance, 'm')}</span>
      </div>
      <div className="chart-body">
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={data} margin={{ top: 8, right: 14, left: -10, bottom: 8 }}>
            <CartesianGrid stroke="#1f2a44" strokeDasharray="3 3" />
            <XAxis
              dataKey="t"
              type="number"
              tickFormatter={(v) => `${v.toFixed(0)}s`}
              tick={{ fill: '#8a98b4', fontSize: 11 }}
              stroke="#2c3a5d"
            />
            <YAxis tick={{ fill: '#8a98b4', fontSize: 11 }} stroke="#2c3a5d" />
            <Tooltip
              contentStyle={TOOLTIP_STYLE}
              labelFormatter={(v) => `t = ${Number(v).toFixed(2)} s`}
              formatter={(v: number) => [`${v.toFixed(2)} m`, 'distance']}
            />
            <Line type="monotone" dataKey="y" stroke="#34d399" strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

// Silence unused-import warnings for `ReferenceDot`, which we keep exported for
// future marker overlays (apogee point, etc.).
export const _unused = ReferenceDot;
