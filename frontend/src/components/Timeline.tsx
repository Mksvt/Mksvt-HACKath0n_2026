import { useEffect, useRef, useState } from 'react';
import { fmtTime } from '../trajectoryMath';

interface Props {
  duration: number; // seconds
  currentTime: number;
  onSeek: (t: number) => void;
  /** Called with a wall-clock delta every animation tick while playing.
   *  The parent owns the current time so it stays the source of truth. */
  onTick: (dtSeconds: number) => void;
}

const SPEED_OPTIONS = [0.5, 1, 2, 5, 10];

export function Timeline({ duration, currentTime, onSeek, onTick }: Props) {
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const rafRef = useRef<number | null>(null);
  const lastTsRef = useRef<number | null>(null);

  // Auto-stop at the end.
  useEffect(() => {
    if (playing && currentTime >= duration - 1e-3) {
      setPlaying(false);
    }
  }, [playing, currentTime, duration]);

  // RAF loop: feed (wall-clock dt) * speed to the parent.
  useEffect(() => {
    if (!playing) {
      lastTsRef.current = null;
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      return;
    }
    const tick = (ts: number) => {
      const prev = lastTsRef.current ?? ts;
      const dt = Math.max(0, (ts - prev) / 1000) * speed;
      lastTsRef.current = ts;
      onTick(dt);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      lastTsRef.current = null;
    };
  }, [playing, speed, onTick]);

  const togglePlay = () => {
    if (currentTime >= duration - 1e-3) onSeek(0);
    setPlaying((p) => !p);
  };

  const step = (delta: number) => {
    setPlaying(false);
    onSeek(Math.max(0, Math.min(duration, currentTime + delta)));
  };

  return (
    <div className="timeline">
      <div className="timeline-row">
        <button className="tl-btn" onClick={() => step(-1)} title="-1 s">
          <TriangleLeft />1s
        </button>
        <button
          className="tl-btn primary round"
          onClick={togglePlay}
          title={playing ? 'Pause' : 'Play'}
        >
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <button className="tl-btn" onClick={() => step(1)} title="+1 s">
          1s<TriangleRight />
        </button>
        <div className="tl-time">
          <strong>{fmtTime(currentTime)}</strong>
          <span>/ {fmtTime(duration)}</span>
        </div>
        <div className="tl-speed">
          {SPEED_OPTIONS.map((s) => (
            <button
              key={s}
              className={s === speed ? 'tl-speed-btn active' : 'tl-speed-btn'}
              onClick={() => setSpeed(s)}
            >
              {s}×
            </button>
          ))}
        </div>
      </div>
      <input
        className="tl-slider"
        type="range"
        min={0}
        max={Math.max(0.001, duration)}
        step={duration > 60 ? 0.1 : 0.02}
        value={Math.min(currentTime, duration)}
        onChange={(e) => {
          setPlaying(false);
          onSeek(parseFloat(e.target.value));
        }}
      />
    </div>
  );
}

// --- tiny inline icons ------------------------------------------------------
function PlayIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor">
      <path d="M3 2l9 5-9 5V2z" />
    </svg>
  );
}
function PauseIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor">
      <rect x="3" y="2" width="3" height="10" rx="0.6" />
      <rect x="8" y="2" width="3" height="10" rx="0.6" />
    </svg>
  );
}
function TriangleLeft() {
  return (
    <svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor">
      <path d="M8 1L2 5l6 4V1z" />
    </svg>
  );
}
function TriangleRight() {
  return (
    <svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor">
      <path d="M2 1l6 4-6 4V1z" />
    </svg>
  );
}
