import type { FullBodyEngine } from '../fullbody/engine';
import type { AnatomyView } from './anatomy';
import { posePreset, STOOP_POSE, type CheckRow } from './selftest';

/**
 * Checks of the anatomy skinning, run on the CPU copy of the vertex shader:
 * - at the neutral pose the muscles sit exactly where the fit put them (nothing moves that should not);
 * - in a stoop, how much the mesh stretches (triangle edges) and how far vertices drift from their path,
 *   which is where tearing would show.
 */
export function anatomyChecks(e: FullBodyEngine, a: AnatomyView): CheckRow[] {
  const rows: CheckRow[] = [];
  const add = (name: string, value: string, expect: string, pass: boolean | null) => rows.push({ name, value, expect, pass });
  const zero = new Float32Array(e.nu), rest = a.restPositions(), tri = a.triangles;
  e.staticPose(e.neutral()); a.update(zero);
  const n0 = a.cpuSkin();
  // compare shapes, not the placement on the floor: relative to vertex 0
  let err = 0;
  for (let v = 0; v < rest.length / 3; v++) for (let i = 0; i < 3; i++) err = Math.max(err, Math.abs((n0.pos[3 * v + i] - n0.pos[i]) - (rest[3 * v + i] - rest[i])));
  add('Anatomy at the neutral pose vs the fitted mesh', `${(err * 1000).toFixed(2)} mm max`, 'under 0.5 mm', err < 5e-4);
  e.staticPose(posePreset(e, STOOP_POSE)); a.update(zero);
  const s = a.cpuSkin();
  const ratios: number[] = [];
  for (let t = 0; t < tri.length; t += 3) for (const [p, q] of [[tri[t], tri[t + 1]], [tri[t + 1], tri[t + 2]], [tri[t + 2], tri[t]]]) {
    const l0 = Math.hypot(rest[3 * p] - rest[3 * q], rest[3 * p + 1] - rest[3 * q + 1], rest[3 * p + 2] - rest[3 * q + 2]);
    if (l0 < 1e-5) continue;
    ratios.push(Math.hypot(s.pos[3 * p] - s.pos[3 * q], s.pos[3 * p + 1] - s.pos[3 * q + 1], s.pos[3 * p + 2] - s.pos[3 * q + 2]) / l0);
  }
  ratios.sort((x, y) => x - y);
  const p99 = ratios[Math.floor(ratios.length * 0.99)], over2 = ratios.filter((r) => r > 2).length / ratios.length;
  add('Stoop: triangle edge stretch, 99th percentile', `${p99.toFixed(2)}×`, 'under 1.6× (no tearing)', p99 < 1.6);
  add('Stoop: edges stretched over 2×', `${(over2 * 100).toFixed(2)}%`, 'under 0.5%', over2 < 0.005);
  const drift: number[] = [];
  for (let v = 0; v < n0.dist.length; v++) if (n0.dist[v] > 0.004) drift.push(s.dist[v] / n0.dist[v]);
  drift.sort((x, y) => x - y);
  add('Stoop: distance from the muscle\'s path, 5th–95th percentile of change', `${drift[Math.floor(drift.length * 0.05)].toFixed(2)}–${drift[Math.floor(drift.length * 0.95)].toFixed(2)}×`, 'about 0.9–1.2× (bulge only)', null);
  add('Anatomy mesh', `${a.stats.verts.toLocaleString('en-US')} vertices, ${a.stats.tris.toLocaleString('en-US')} triangles (LOD ${a.stats.lod})`, 'Z-Anatomy, CC BY-SA 4.0', null);
  return rows;
}
