import type { FullBodyEngine } from '../fullbody/engine';
import type { TwinMeta } from '../live/assets';
import { Demo, LIFT_T, type DemoMove } from '../live/demo';
import { Band } from './band';
import { LiftLog, compareLifts, type Lift } from './lift';
import { LandmarkSmoother } from '../live/filters';
import type { SpineLoads } from './loads';
import { lumbarFromTrunk } from './rhythm';
import { passiveFlexionMoment } from './passive';

/**
 * V1 self-tests for the disc-load engine (docs/SPINE_ARCHITECTURE.md, section 5). Each row has a value, what it
 * should be, and pass/fail where there is an exact expectation; the rest are reported, not judged.
 */
export interface CheckRow { name: string; value: string; expect: string; pass: boolean | null }

/** A pose: joint angles (deg) plus the pelvis pitched forward by `pitch` (deg) about the body's left-right axis. */
export function posePreset(e: FullBodyEngine, set: Record<string, number>) {
  const q = e.neutral();
  for (const [n, v] of Object.entries(set)) if (n !== 'pitch') q[e.qIndex(n)] = v * Math.PI / 180;
  const th = (set.pitch ?? 0) * Math.PI / 180;
  if (th) quatPre(q, 3, Math.cos(th / 2), Math.sin(th / 2));   // rotation about +x tips the top toward -y (forward)
  return q;
}
/** Stoop: pelvis 35 deg forward with the thighs kept vertical, lumbar 15 deg flexed, arms hanging forward. */
export const STOOP_POSE = { pitch: 35, flex_extension: -15, hip_flexion_r: 35, hip_flexion_l: 35, knee_angle_r: 10, knee_angle_l: 10, elv_angle_r: 90, elv_angle_l: 90, shoulder_elv_r: 50, shoulder_elv_l: 50 };

export function spineSelfTest(e: FullBodyEngine, s: SpineLoads, meta: TwinMeta) {
  const rows: CheckRow[] = [];
  const add = (name: string, value: string, expect: string, pass: boolean | null) => rows.push({ name, value, expect, pass });
  const keep = { h: e.heightM, m: e.massKg, load: e.heldKg, hands: e.heldHands, share: e.fixedShare };
  e.setPerson(1.75, 70); e.setHeldLoad(0);
  const g = 9.81, BW = 70 * g;
  const L5 = s.levels[0].body;
  const mj = e.mj, m = e.m, d = e.d;

  // explicit static Newton-Euler sums over the bodies above L5/S1 (person's units)
  const explicit = () => {
    const bm = m.body_mass as Float64Array, xi = d.xipos as Float64Array, xp = d.xpos as Float64Array, R = (d.xmat as Float64Array).subarray(9 * L5, 9 * L5 + 9);
    const rgt = [R[2], R[5], R[8]];
    let Fz = 0, M = 0;
    for (let b = 0; b < m.nbody; b++) {
      if (!s.levels[0].upper[b]) continue;
      const W = bm[b] * g;                                  // weight in the person's units, acting -z
      Fz += W;
      const r = [(xi[3 * b] - xp[3 * L5]) * e.k, (xi[3 * b + 1] - xp[3 * L5 + 1]) * e.k, (xi[3 * b + 2] - xp[3 * L5 + 2]) * e.k];
      // the joint must supply the opposite of gravity's moment: -(r x (0,0,-W)) = (r_y W, -r_x W, 0)
      M += r[1] * W * rgt[0] - r[0] * W * rgt[1];
    }
    return { Fz, M };
  };
  const pose = (set: Record<string, number>) => posePreset(e, set);
  const fwd = STOOP_POSE;
  const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-9);

  // (a) quiet standing
  e.fixedShare = 0.5;
  e.staticPose(pose({}));
  let o = s.compute()[0];
  const ex = explicit(), Fz = (d.cfrc_int as Float64Array)[6 * L5 + 5] * e.k;
  add('Standing: net vertical force on L5/S1 vs weight above', `${Fz.toFixed(2)} N`, `${ex.Fz.toFixed(2)} N (exact)`, rel(Fz, ex.Fz) < 1e-6);
  add('Standing: net moment at L5/S1 vs explicit sum', `${o.moment.toFixed(3)} N m`, `${ex.M.toFixed(3)} N m (exact)`, Math.abs(o.moment - ex.M) < 1e-3);
  add('Standing: L5/S1 compression', `${o.compression.toFixed(0)} N (${(o.compression / BW).toFixed(2)} BW)`, 'reported; muscles ' + o.fromMuscle.toFixed(0) + ' N', null);
  add('Standing: L5/S1 shear (AP / lateral)', `${o.shearAP.toFixed(0)} / ${o.shearLat.toFixed(0)} N`, 'reported (lateral ~0 by symmetry)', Math.abs(o.shearLat) < 5);

  // (b) static forward bend, with and without a 10 kg load in both hands: the load's effect is exact
  e.staticPose(pose(fwd));
  const b0 = { ...s.compute()[0] }, x0 = explicit();
  add('Forward bend: net moment vs explicit sum', `${b0.moment.toFixed(2)} N m`, `${x0.M.toFixed(2)} N m (exact)`, Math.abs(b0.moment - x0.M) < 1e-2);
  const grips = (['R', 'L'] as const).map((sd) => e.gripWorld(sd));
  const R = (d.xmat as Float64Array).subarray(9 * L5, 9 * L5 + 9), xp = d.xpos as Float64Array;
  let dMexp = 0;
  for (const gp of grips) { const r = [(gp[0] - xp[3 * L5]) * e.k, (gp[1] - xp[3 * L5 + 1]) * e.k]; dMexp += 5 * g * (r[1] * R[2] - r[0] * R[5]); }
  e.setHeldLoad(10, 'both'); e.staticPose(pose(fwd));
  const b1 = { ...s.compute()[0] };
  add('10 kg held: added moment at L5/S1 vs load x lever', `${(b1.moment - b0.moment).toFixed(2)} N m`, `${dMexp.toFixed(2)} N m (exact)`, Math.abs(b1.moment - b0.moment - dMexp) < 0.02);
  add('Stoop (pelvis 35 deg, lumbar 15 deg): L5/S1 compression', `${b0.compression.toFixed(0)} N (${(b0.compression / BW).toFixed(2)} BW)`, 'reported', null);
  add('  ... holding 10 kg', `${b1.compression.toFixed(0)} N (${(b1.compression / BW).toFixed(2)} BW)`, 'reported; must rise', b1.compression > b0.compression);
  add('Stoop: moment carried by muscles + passive tissue vs net (no load)', `${(b0.momentMuscle + b0.momentPassive).toFixed(1)} of ${b0.moment.toFixed(1)} N m`, 'within 2 N m', Math.abs(b0.momentMuscle + b0.momentPassive - b0.moment) < 2);
  add('  ... with 10 kg: muscles / passive / reserve', `${b1.momentMuscle.toFixed(1)} / ${b1.momentPassive.toFixed(1)} / ${b1.momentReserve.toFixed(1)} N m of ${b1.moment.toFixed(1)}`, 'reported; reserve > 0 only when muscles are at capacity', null);
  add('  ... compression parts: net / muscles / passive / reserve', `${b1.fromNet.toFixed(0)} / ${b1.fromMuscle.toFixed(0)} / ${b1.fromPassive.toFixed(0)} / ${b1.fromReserve.toFixed(0)} N`, 'reported', null);
  add('  ... hands in front of L5/S1 (horizontal lever of the load)', `${(dMexp / (10 * g)).toFixed(3)} m`, '> 0 (forward)', dMexp > 0);

  // (c) top-down: moving ground force between the feet leaves the net load unchanged
  e.fixedShare = 0.8; e.staticPose(pose(fwd));
  const c1 = { ...s.compute()[0] };
  add('Foot share 50% -> 80%: net load at L5/S1 unchanged', `${(c1.fromNet - b1.fromNet).toFixed(4)} N, ${(c1.moment - b1.moment).toFixed(4)} N m`, '0 (exact)', Math.abs(c1.fromNet - b1.fromNet) < 1e-6 && Math.abs(c1.moment - b1.moment) < 1e-6);
  add('  ... compression change (muscles crossing hip and spine)', `${(100 * (c1.compression - b1.compression) / b1.compression).toFixed(1)}%`, 'reported', null);
  e.setHeldLoad(0); e.fixedShare = null;

  // (d) moving: the net force from MuJoCo vs the subtree's mass x centre-of-mass acceleration, on the squat performer
  const demo = new Demo(meta, 'squat'), sm = new LandmarkSmoother();
  e.reset();
  let worst = 0, n = 0, msSum = 0, lumErr = 0, nl = 0;
  const jac = new mj.DoubleBuffer(3 * e.nv);
  for (let t = 0; t < 6.8; t += 1 / 30) {
    const f = sm.apply(demo.frame(t).frame);
    e.update({ world: f.world, visibility: f.visibility, lift: f.lift, t });
    if (!e.calibrated && t > 0.4) e.calibrate();
    const t0 = performance.now(); s.compute(); msSum += performance.now() - t0;
    if (t < 1) continue;
    lumErr += Math.abs(s.lumbarDeg - s.lumbarTargetDeg); nl++;
    if (Math.round(t * 30) % 10) continue;
    const aCom = comAccel(e, L5, 1e-4);
    const Msub = (m.body_subtreemass as Float64Array)[L5], gz = -9.81 / e.k, cf = d.cfrc_int as Float64Array;
    const Fexp = [Msub * aCom[0], Msub * aCom[1], Msub * (aCom[2] - gz)], Fmj = [cf[6 * L5 + 3], cf[6 * L5 + 4], cf[6 * L5 + 5]];
    worst = Math.max(worst, Math.hypot(Fexp[0] - Fmj[0], Fexp[1] - Fmj[1], Fexp[2] - Fmj[2]) / Math.hypot(...Fmj)); n++;
  }
  void jac;
  add('Squat: MuJoCo net force vs mass x COM acceleration (worst of ' + n + ')', `${(worst * 100).toFixed(3)}%`, '< 0.5%', worst < 0.005);
  add('Squat: lumbar flexion vs lumbopelvic prior (mean gap)', `${(lumErr / Math.max(nl, 1)).toFixed(1)} deg`, 'reported (prior is soft)', null);
  add('Passive curve: moment at 10 / 20 / 41.6 deg lumbar flexion', [10, 20, 41.6].map((x) => passiveFlexionMoment(x, s.passiveMaxDeg).toFixed(1)).join(' / ') + ' N m', 'Watt et al. 2022 quartiles', null);
  add('Rhythm: lumbar flexion at 30 / 60 / 111 deg trunk lean', [30, 60, 111].map((x) => lumbarFromTrunk(x).toFixed(1)).join(' / ') + ' deg', '41.6 at 111 (Esola et al. 1996)', Math.abs(lumbarFromTrunk(111) - 41.6) < 1e-6);
  add('Disc-load computation time per frame', `${(msSum / Math.max(1, Math.round(6.8 * 30))).toFixed(3)} ms`, '< 1 ms', msSum / Math.round(6.8 * 30) < 1);

  // (e) band and lift log on the two lift demos (10 kg box)
  const band = new Band(s), log = new LiftLog(), got: Record<string, Lift[]> = {};
  let bandChecked = false;
  for (const move of ['liftSquat', 'liftStoop'] as DemoMove[]) {
    const dm = new Demo(meta, move), sm2 = new LandmarkSmoother();
    e.reset(); e.setPerson(1.75, 70); e.setHeldLoad(10); log.clear(); log.heightScale = 1;
    for (let t = 0; t < LIFT_T * 3; t += 1 / 30) {
      const f = sm2.apply(dm.frame(t).frame);
      e.update({ world: f.world, visibility: f.visibility, lift: f.lift, t });
      if (!e.calibrated && t > 0.4) e.calibrate();
      const o = s.compute()[0];
      const hand = ((['R', 'L'] as const).reduce((a, sd) => a + e.gripWorld(sd)[2], 0) / 2) * e.k;
      log.update({ t, hand, knee: (e.angle('knee_angle_r') + e.angle('knee_angle_l')) / 2, trunk: s.trunkDeg, lumbar: s.lumbarDeg, c: o.compression, shear: o.shearAP, moment: o.moment }, 10, (force) => (force || !band.last ? band.compute(t) : band.last));
      if (!bandChecked && s.trunkDeg > 25 && move === 'liftStoop') {
        const before = s.out[0].compression, b = band.compute(t);
        bandChecked = true;
        add('Band: nominal inside the range, solution restored afterwards', `${b.l5c.lo.toFixed(0)} / ${b.l5c.nominal.toFixed(0)} / ${b.l5c.hi.toFixed(0)} N`, 'lo <= nominal <= hi, nominal unchanged', b.l5c.lo <= b.l5c.nominal && b.l5c.nominal <= b.l5c.hi && Math.abs(s.out[0].compression - before) < 1e-6);
        add('Band: bracing only raises the load; trunk lean forward raises it', b.factors.map((x) => `${x.name} ${x.down.toFixed(0)}/+${x.up.toFixed(0)}`).join(', '), 'bracing down = 0; trunk angle spans both signs', b.factors.find((x) => x.name === 'bracing')!.down === 0 && b.factors.find((x) => x.name === 'trunk angle')!.up > 0 && b.factors.find((x) => x.name === 'trunk angle')!.down < 0);
        add('Band: time for all scenarios', `${b.ms.toFixed(1)} ms`, 'reported (runs about 3-4 times a second)', null);
      }
    }
    got[move] = [...log.lifts];
  }
  const sq = got.liftSquat.filter((l) => l.at > LIFT_T), st = got.liftStoop.filter((l) => l.at > LIFT_T);
  add('Lift log: lifts found in 3 squat-lift and 3 stoop-lift cycles', `${got.liftSquat.length} / ${got.liftStoop.length}`, '3 / 3 (first cycle may be the calibration standing)', got.liftSquat.length >= 2 && got.liftStoop.length >= 2);
  add('Lift log: technique read from the knees', `${sq[0]?.kind} (knee ${sq[0]?.kneeBottom.toFixed(0)}°) / ${st[0]?.kind} (knee ${st[0]?.kneeBottom.toFixed(0)}°)`, 'squat / stoop', sq[0]?.kind === 'squat' && st[0]?.kind === 'stoop');
  if (sq[0] && st[0]) {
    const c = compareLifts(sq[0], st[0]);
    add('Compare: stoop vs squat peak L5/S1 compression', `${sq[0].peakC.toFixed(0)} -> ${st[0].peakC.toFixed(0)} N, x${c.ratio.toFixed(2)} (${c.lo.toFixed(2)}-${c.hi.toFixed(2)} over ${c.scenarios} scenarios)`, 'reported; stoop must be higher', c.ratio > 1);
  }

  e.reset(); e.setPerson(keep.h, keep.m); e.setHeldLoad(keep.load, keep.hands); e.fixedShare = keep.share;
  return rows;
}

/**
 * Acceleration (model space) of a subtree's centre of mass along the current motion: the second difference of its
 * position along q(s) = q + s qvel + s^2/2 qacc (the root's rotation integrated in its local frame).
 */
function comAccel(e: FullBodyEngine, body: number, h: number) {
  const { mj, m, d } = e, q = d.qpos as Float64Array, keep = Float64Array.from(q), v = e.qvel, a = e.qacc;
  const at = (sv: number) => {
    q.set(keep);
    for (let i = 0; i < 3; i++) q[i] += sv * v[i] + 0.5 * sv * sv * a[i];
    quatStep(q, 3, [0, 1, 2].map((i) => sv * v[3 + i] + 0.5 * sv * sv * a[3 + i]));
    for (let i = 6; i < e.nv; i++) q[i + 1] += sv * v[i] + 0.5 * sv * sv * a[i];
    mj.mj_kinematics(m, d); mj.mj_comPos(m, d);
    const sc = d.subtree_com as Float64Array; return [sc[3 * body], sc[3 * body + 1], sc[3 * body + 2]];
  };
  const p = at(h), z = at(0), n = at(-h);
  q.set(keep); mj.mj_kinematics(m, d); mj.mj_comPos(m, d);
  return [0, 1, 2].map((i) => (p[i] - 2 * z[i] + n[i]) / (h * h));
}
/** q <- (cos, sin * x-axis) * q at offset o (world-frame rotation about x). */
function quatPre(q: Float64Array, o: number, c: number, sn: number) {
  const [qw, qx, qy, qz] = [q[o], q[o + 1], q[o + 2], q[o + 3]];
  q[o] = c * qw - sn * qx; q[o + 1] = c * qx + sn * qw; q[o + 2] = c * qy - sn * qz; q[o + 3] = c * qz + sn * qy;
}
function quatStep(q: Float64Array, o: number, w: number[]) {
  const ang = Math.hypot(w[0], w[1], w[2]); if (ang < 1e-15) return;
  const s = Math.sin(ang / 2) / ang, dw = Math.cos(ang / 2), dx = w[0] * s, dy = w[1] * s, dz = w[2] * s;
  const [qw, qx, qy, qz] = [q[o], q[o + 1], q[o + 2], q[o + 3]];
  q[o] = qw * dw - qx * dx - qy * dy - qz * dz; q[o + 1] = qw * dx + qx * dw + qy * dz - qz * dy;
  q[o + 2] = qw * dy - qx * dz + qy * dw + qz * dx; q[o + 3] = qw * dz + qx * dy - qy * dx + qz * dw;
}
