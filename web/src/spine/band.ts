import type { SpineLoads } from './loads';

/**
 * Ranges for the disc loads (docs/SPINE_ARCHITECTURE.md 4.4). The frame is re-solved with one input changed at a
 * time; each change's effect on the load is kept, and the effects are combined by root-sum-square, up and down
 * separately. This is a sensitivity range, NOT a statistical confidence interval.
 *
 *  - trunk angle: the upper body is rotated about L5/S1 by +/- TRUNK_SIGMA_DEG (the camera's trunk-angle error;
 *    5 deg is a placeholder until the pilot measures it). The hands move with the trunk.
 *  - lumbopelvic split: the lumbar flexion the passive tissue sees is scaled to the reported range of lumbar motion in
 *    forward bending, 23.9-60 deg against the mean 41.6 (Esola et al. 1996, abstract), which moves the passive moment
 *    and with it how much the muscles carry.
 *  - bracing: every muscle crossing the lower back held at >= BRACE_FLOOR of its capacity (co-contraction); the
 *    least-effort sharing leaves it out, so this only raises the load (upper bound).
 *  - held load: +/- 10 % of the entered mass (only when something is held).
 * Not covered: model error (muscle strengths, geometry, passive-curve scatter), tracking dropouts, backrest or arm support.
 */
export const TRUNK_SIGMA_DEG = 5;
export const BRACE_FLOOR = 0.10;
export const LUMBAR_SCALE_LO = 23.9 / 41.6, LUMBAR_SCALE_HI = 60 / 41.6;
export const LOAD_FRACTION = 0.10;

export interface Metric { nominal: number; lo: number; hi: number }
export interface BandResult {
  l5c: Metric; l5s: Metric; l4c: Metric;
  /** Effect of each factor on L5/S1 compression (N): down and up from nominal. */
  factors: { name: string; down: number; up: number }[];
  /** L5/S1 compression (N) in each scenario, by name, for comparing two lifts scenario by scenario. */
  runs: Record<string, number>;
  ms: number;
  /** Frame time (s) it was computed for. */
  t: number;
}

export class Band {
  trunkSigmaDeg = TRUNK_SIGMA_DEG;
  braceFloor = BRACE_FLOOR;
  last: BandResult | null = null;
  constructor(private readonly s: SpineLoads) {}

  /** Compute the ranges around the engine's current solution (leaves the engine as it found it). */
  compute(t: number): BandResult {
    const s = this.s, e = s.e, t0 = performance.now();
    const read = () => { const o = s.compute(); return [o[0].compression, o[0].shearAP, o[1].compression]; };
    const nominal = read();
    const q0 = e.snapshot(), kg = e.heldKg, hands = e.heldHands;
    e.holdShare = true;
    const runs: { name: string; v: number[] }[] = [];
    const scenario = (name: string, setup: () => void, undo: () => void) => { setup(); e.resolve(); runs.push({ name, v: read() }); undo(); };
    const dq = (this.trunkSigmaDeg * Math.PI / 180) / s.trunkPerRad();
    scenario('trunk angle +', () => e.nudge('flex_extension', -dq), () => e.restore(q0));
    scenario('trunk angle −', () => e.nudge('flex_extension', dq), () => e.restore(q0));
    scenario('lumbar share low', () => { s.lumbarScale = LUMBAR_SCALE_LO; }, () => { s.lumbarScale = 1; });
    scenario('lumbar share high', () => { s.lumbarScale = LUMBAR_SCALE_HI; }, () => { s.lumbarScale = 1; });
    const floor = new Float32Array(e.nu); for (const i of s.crossing) floor[i] = this.braceFloor;
    scenario('bracing', () => { e.actFloor = floor; }, () => { e.actFloor = null; });
    if (kg > 0) {
      scenario('held load +10%', () => e.setHeldLoad(kg * (1 + LOAD_FRACTION), hands), () => e.setHeldLoad(kg, hands));
      scenario('held load −10%', () => e.setHeldLoad(kg * (1 - LOAD_FRACTION), hands), () => e.setHeldLoad(kg, hands));
    }
    e.holdShare = false;
    e.resolve(); s.compute();   // back to the nominal solution (activations, passive state)
    const metric = (k: number): Metric => {
      let up = 0, dn = 0;
      for (const r of runs) { const d = r.v[k] - nominal[k]; if (d > 0) up += d * d; else dn += d * d; }
      return { nominal: nominal[k], lo: nominal[k] - Math.sqrt(dn), hi: nominal[k] + Math.sqrt(up) };
    };
    // per factor (pairs share a name stem)
    const stems = ['trunk angle', 'lumbar share', 'bracing', 'held load'];
    const factors = stems.map((st) => {
      const ds = runs.filter((r) => r.name.startsWith(st)).map((r) => r.v[0] - nominal[0]);
      return { name: st, down: Math.min(0, ...ds), up: Math.max(0, ...ds) };
    }).filter((f) => f.down !== 0 || f.up !== 0 || f.name !== 'held load');
    const byName: Record<string, number> = {}; for (const r of runs) byName[r.name] = r.v[0];
    this.last = { l5c: metric(0), l5s: metric(1), l4c: metric(2), factors, runs: byName, ms: performance.now() - t0, t };
    return this.last;
  }
}
