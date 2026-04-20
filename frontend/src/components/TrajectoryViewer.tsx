import { Suspense, useMemo, useRef } from 'react';
import { Canvas, useFrame, useLoader } from '@react-three/fiber';
import {
  OrbitControls,
  Grid,
  Line,
  Sphere,
  Billboard,
  Text,
  useTexture,
} from '@react-three/drei';
import { FBXLoader } from 'three-stdlib';
import * as THREE from 'three';
import type { TrajectoryPoint } from '../api';
import { buildFlightPath, sampleAt, type FlightSample } from '../flightPath';

interface Props {
  points: TrajectoryPoint[];
  currentTime: number;
  alignedPoints?: TrajectoryPoint[] | null;
}

/** Convert backend ENU points (x=East, y=North, z=Up) → Three.js Y-up. */
function toThree(p: TrajectoryPoint): [number, number, number] {
  return [p.x, p.z, -p.y];
}

/** Lift paths slightly on +Y so lines never z-fight with the infinite grid at y≈0. */
function liftY(p: [number, number, number], lift: number): [number, number, number] {
  return [p[0], p[1] + lift, p[2]];
}

// ---- Framing helper --------------------------------------------------------

function useFraming(samples: FlightSample[]) {
  return useMemo(() => {
    if (samples.length === 0) {
      return {
        center: [0, 0, 0] as [number, number, number],
        distance: 100,
        span: 100,
      };
    }
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity,
      minZ = Infinity,
      maxZ = -Infinity;
    for (const s of samples) {
      const [x, y, z] = s.pos;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const cz = (minZ + maxZ) / 2;
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 10);
    return {
      center: [cx, cy, cz] as [number, number, number],
      distance: span * 1.3,
      span,
    };
  }, [samples]);
}

// ---- Lines -----------------------------------------------------------------

function PathLine({
  positions,
  color,
  lineWidth = 2.5,
}: {
  positions: [number, number, number][];
  color: string;
  lineWidth?: number;
}) {
  if (positions.length < 2) return null;
  /* Opaque line + depth write: no per-frame transparency sort = stable when orbiting. */
  return <Line points={positions} color={color} lineWidth={lineWidth} depthWrite />;
}

/** Bright section showing the path traversed up to `currentTime`, computed
 *  from the smoothed samples so it matches the drone's motion exactly. */
function TraversedLine({
  samples,
  currentTime,
  color,
  pathLift,
}: {
  samples: FlightSample[];
  currentTime: number;
  color: string;
  pathLift: number;
}) {
  const positions = useMemo(() => {
    if (samples.length < 2) return [] as [number, number, number][];
    const dt = samples[1].t - samples[0].t;
    const idx = Math.max(
      0,
      Math.min(
        samples.length - 1,
        Math.floor((currentTime - samples[0].t) / dt),
      ),
    );
    const out: [number, number, number][] = [];
    for (let i = 0; i <= idx; i++) out.push(liftY(samples[i].pos as [number, number, number], pathLift));
    if (idx < samples.length - 1) {
      const s = sampleAt(samples, currentTime);
      out.push(liftY(s.pos as [number, number, number], pathLift));
    }
    return out;
  }, [samples, currentTime, pathLift]);

  return <PathLine positions={positions} color={color} lineWidth={5} />;
}

// ---- Drone model -----------------------------------------------------------

const DRONE_FBX_PATH = '/drone/source/Spreader01.fbx';
const DRONE_BASECOLOR = '/drone/textures/Spreader01_Drone_BaseColor01.png';
const DRONE_NORMAL = '/drone/textures/Spreader01_Drone_Normal.png';
const DRONE_ROUGHNESS = '/drone/textures/Spreader01_Drone_Roughness.png';

function useDroneModel(modelScale: number) {
  const fbx = useLoader(FBXLoader, DRONE_FBX_PATH);
  const [baseColor, normal, roughness] = useTexture([
    DRONE_BASECOLOR,
    DRONE_NORMAL,
    DRONE_ROUGHNESS,
  ]);

  return useMemo(() => {
    const cloned = fbx.clone(true) as THREE.Group;

    const box = new THREE.Box3().setFromObject(cloned);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const modelMax = Math.max(size.x, size.y, size.z) || 1;
    const normalise = 1 / modelMax;
    cloned.position.sub(center.multiplyScalar(normalise));
    cloned.scale.setScalar(normalise * modelScale);

    baseColor.colorSpace = THREE.SRGBColorSpace;
    baseColor.flipY = false;
    normal.flipY = false;
    roughness.flipY = false;

    cloned.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        mesh.material = new THREE.MeshStandardMaterial({
          map: baseColor,
          normalMap: normal,
          roughnessMap: roughness,
          metalness: 0.12,
          roughness: 0.88,
        });
      }
    });

    return cloned;
  }, [fbx, baseColor, normal, roughness, modelScale]);
}

/**
 * Physically-flying drone:
 *   - position / velocity come from pre-smoothed, uniformly resampled
 *     `FlightSample`s (so no mid-air teleports);
 *   - orientation is built from the velocity vector (pitch + yaw for free
 *     via `lookAt`) plus a banking roll about the local forward axis;
 *   - rotation is slerped using a framerate-independent critically-damped
 *     coefficient so sudden turns are absorbed smoothly.
 */
function DroneModel({
  samples,
  currentTime,
  modelScale,
  pathLift,
}: {
  samples: FlightSample[];
  currentTime: number;
  modelScale: number;
  pathLift: number;
}) {
  const drone = useDroneModel(modelScale);
  const groupRef = useRef<THREE.Group>(null!);
  const qCurrent = useRef(new THREE.Quaternion());
  const hasInit = useRef(false);
  const wobbleRef = useRef(0);

  useFrame((_, delta) => {
    if (!groupRef.current || samples.length === 0) return;
    wobbleRef.current += delta;

    const s = sampleAt(samples, currentTime);
    // Tiny wobble only — large amplitude reads as flicker under moving lights.
    const wobbleY = Math.sin(wobbleRef.current * 1.4) * modelScale * 0.006;
    groupRef.current.position.set(s.pos[0], s.pos[1] + pathLift + wobbleY, s.pos[2]);

    // Build target orientation from the pre-smoothed, pre-clamped Euler
    // angles computed by `flightPath`. Using explicit Euler (rather than
    // a raw `lookAt(velocity)`) guarantees the pitch stays within ±45°
    // even when the INS briefly reports straight-up velocities.
    const euler = new THREE.Euler(s.pitch, s.yaw, s.roll, 'YXZ');
    const qTarget = new THREE.Quaternion().setFromEuler(euler);

    if (!hasInit.current) {
      qCurrent.current.copy(qTarget);
      hasInit.current = true;
    } else {
      // Framerate-independent critically-damped slerp (τ ≈ 110 ms).
      const alpha = Math.min(1, 1 - Math.exp(-delta * 9));
      qCurrent.current.slerp(qTarget, alpha);
    }
    groupRef.current.setRotationFromQuaternion(qCurrent.current);
  });

  return (
    <group ref={groupRef}>
      <primitive object={drone} />
    </group>
  );
}

// ---- Markers ---------------------------------------------------------------

function Markers({
  points,
  markerScale,
  pathLift,
}: {
  points: TrajectoryPoint[];
  markerScale: number;
  pathLift: number;
}) {
  const start = liftY(toThree(points[0]), pathLift);
  const end = liftY(toThree(points[points.length - 1]), pathLift);
  let apogeeIdx = 0;
  let maxZ = -Infinity;
  for (let i = 0; i < points.length; i++) {
    if (points[i].z > maxZ) {
      maxZ = points[i].z;
      apogeeIdx = i;
    }
  }
  const apogee = liftY(toThree(points[apogeeIdx]), pathLift);
  const r = markerScale;

  const fs = Math.max(2.5, markerScale * 0.42);
  const fsSmall = Math.max(2, markerScale * 0.32);
  const yOff = r * 1.65;

  return (
    <>
      <Sphere args={[r * 0.9, 32, 32]} position={start}>
        <meshStandardMaterial color="#34d399" roughness={0.55} metalness={0.05} />
      </Sphere>
      <Billboard position={[start[0], start[1] + yOff, start[2]]} follow lockX={false} lockY={false} lockZ={false}>
        <Text
          fontSize={fs}
          color="#6ee7b7"
          outlineWidth={fs * 0.12}
          outlineColor="#020617"
          anchorX="center"
          anchorY="middle"
        >
          START
        </Text>
      </Billboard>

      <Sphere args={[r, 32, 32]} position={apogee}>
        <meshStandardMaterial color="#7dd3fc" roughness={0.55} metalness={0.05} />
      </Sphere>
      <Billboard position={[apogee[0], apogee[1] + yOff, apogee[2]]} follow lockX={false} lockY={false} lockZ={false}>
        <Text
          fontSize={fsSmall}
          color="#bae6fd"
          outlineWidth={fsSmall * 0.12}
          outlineColor="#020617"
          anchorX="center"
          anchorY="middle"
          maxWidth={Math.max(40, markerScale * 28)}
        >
          {`APOGEE ${points[apogeeIdx].z.toFixed(0)} m`}
        </Text>
      </Billboard>

      <Sphere args={[r * 0.9, 32, 32]} position={end}>
        <meshStandardMaterial color="#7f1515" roughness={0.55} metalness={0.05} />
      </Sphere>
      <Billboard position={[end[0], end[1] + yOff, end[2]]} follow lockX={false} lockY={false} lockZ={false}>
        <Text
          fontSize={fs}
          color="#b42323"
          outlineWidth={fs * 0.12}
          outlineColor="#020617"
          anchorX="center"
          anchorY="middle"
        >
          END
        </Text>
      </Billboard>
    </>
  );
}

// ---- Scene -----------------------------------------------------------------

function Scene({ points, alignedPoints, currentTime }: Props) {
  const samples = useMemo(() => buildFlightPath(points), [points]);
  const framing = useFraming(samples);
  const modelScale = Math.max(8, framing.span * 0.06);
  const markerScale = Math.max(3, framing.span * 0.02);
  /** Keeps polylines above the ground grid — kills z-fighting shimmer. */
  const pathLift = Math.max(0.65, Math.min(6, framing.span * 0.0018));

  const fullPositions = useMemo(
    () => samples.map((s) => liftY(s.pos as [number, number, number], pathLift)),
    [samples, pathLift],
  );
  const alignedPositions = useMemo(
    () =>
      alignedPoints
        ? alignedPoints.map((p) => liftY(toThree(p), pathLift))
        : null,
    [alignedPoints, pathLift],
  );

  return (
    <>
      <color attach="background" args={['#070b15']} />
      <fog attach="fog" args={['#070b15', framing.distance * 2, framing.distance * 8]} />

      <hemisphereLight args={['#c8f5e0', '#0b1120', 0.58]} />
      <ambientLight intensity={0.14} />
      <directionalLight
        position={[framing.span * 2, framing.span * 3, framing.span * 2]}
        intensity={0.95}
      />
      <directionalLight
        position={[-framing.span, framing.span * 2, -framing.span]}
        intensity={0.38}
        color="#a5d8ff"
      />

      {/*
        Finite grid (not infinite): fewer shader edge cases when the camera
        orbits. No IBL / env map: removes reflection shimmer while dragging.
      */}
      <Grid
        position={[framing.center[0], 0, framing.center[2]]}
        args={[framing.distance * 14, framing.distance * 14]}
        cellSize={Math.max(1, framing.span / 40)}
        /* Thick lines — previous values were ~invisible on projectors. */
        cellThickness={1.15}
        cellColor="#5ee9a8"
        sectionSize={Math.max(10, framing.span / 8)}
        sectionThickness={2.35}
        sectionColor="#b6f5d6"
        fadeDistance={framing.distance * 8}
        fadeStrength={1.15}
        infiniteGrid={false}
        side={THREE.DoubleSide}
      />

      <PathLine positions={fullPositions} color="#ff2d2d" lineWidth={2.5} />
      <TraversedLine
        samples={samples}
        currentTime={currentTime}
        color="#ff5252"
        pathLift={pathLift}
      />
      {alignedPositions && alignedPositions.length > 1 && (
        <PathLine positions={alignedPositions} color="#fbbf24" lineWidth={2} />
      )}

      <Suspense fallback={null}>
        <Markers points={points} markerScale={markerScale} pathLift={pathLift} />
      </Suspense>

      <Suspense fallback={null}>
        <DroneModel
          samples={samples}
          currentTime={currentTime}
          modelScale={modelScale}
          pathLift={pathLift}
        />
      </Suspense>

      <OrbitControls
        target={framing.center}
        makeDefault
        enableDamping
        dampingFactor={0.08}
        maxDistance={framing.distance * 10}
      />
    </>
  );
}

export function TrajectoryViewer({ points, alignedPoints, currentTime }: Props) {
  const samples = useMemo(() => buildFlightPath(points), [points]);
  const framing = useFraming(samples);
  const cameraPos: [number, number, number] = useMemo(() => {
    const [cx, cy, cz] = framing.center;
    const d = framing.distance;
    return [cx + d * 0.55, cy + d * 0.45, cz + d * 0.55];
  }, [framing]);

  return (
    <Canvas
      className="r3f-canvas"
      camera={{ position: cameraPos, fov: 55, near: 0.1, far: framing.distance * 20 }}
      /* dpr=1: thin WebGL lines + MSAA alias much less on retina when orbiting. */
      dpr={1}
      gl={{
        antialias: true,
        alpha: false,
        logarithmicDepthBuffer: false,
        powerPreference: 'high-performance',
        stencil: false,
      }}
      shadows={false}
      onCreated={({ gl }) => {
        gl.setClearColor('#070b15', 1);
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.toneMappingExposure = 1;
        gl.outputColorSpace = THREE.SRGBColorSpace;
      }}
    >
      <Scene points={points} alignedPoints={alignedPoints} currentTime={currentTime} />
    </Canvas>
  );
}
