import type { EngineFrame, FullBodyEngine } from '../fullbody/engine';
import { LUMBAR_FULL_DEG, lumbarFromTrunk, trunkInclination } from './rhythm';
import { PASSIVE_LEVER_M, passiveFlexionMoment } from './passive';

/**
 * When the model's muscles cannot carry a level's sagittal moment (they are at capacity), the remainder is carried
 * by a reserve: an equivalent extensor 5 cm behind the joint centre (or flexor 10 cm in front), so it still
 * compresses the disc. Assumed levers; the reserve is shown, never hidden.
 */
export const RESERVE_EXT_LEVER_M = 0.05, RESERVE_FLEX_LEVER_M = 0.10;
/** Residual allowance (N m) on the lumbar rows of the muscle sharing in spine mode: muscles first. */
export const LUMBAR_SIGMA = 1;

/**
 * Lower-back disc loads on the full-body model (MyoFullBody, Christophy-type lumbar spine).
 *
 * For a level (L5/S1 = sacrum -> lumbar5, L4/L5 = lumbar5 -> lumbar4), with "upper" = the subtree above it:
 *  1. net load: the wrench the joint and everything crossing it must supply to the upper subtree, from MuJoCo's
 *     body interaction force (cfrc_int, after inverse dynamics; gravity, inertia and any held load included).
 *     It is computed top-down: foot and seat forces act below the level and do not enter.
 *  2. muscles crossing the level: each tendon path segment that runs from the upper subtree to the rest of the
 *     body pulls the upper side along that segment with the muscle's force (static optimisation).
 *  3. passive tissue: the passive flexion moment (passive.ts) carried as a tension along the spine at
 *     PASSIVE_LEVER_M behind the joint centre.
 *  4. joint reaction R (force on the upper vertebra from the lower one) = net - muscles - passive tension;
 *     compression = R along the upper vertebra's superior axis; shear = the applied load across it.
 * Frames: the upper vertebra's body frame (x anterior, y superior, z right), as OpenSim JointReaction does.
 * Units: N, N m, in the person's size (model space x k for forces, x k^2 for moments).
 */
export interface LevelLoad {
  name: string;
  /** Compression (N, + = pressed together). */
  compression: number;
  /** Shear load on the upper vertebra (N): anterior + / right +. */
  shearAP: number; shearLat: number;
  /** Net extension moment the level must carry (N m, extension +) and its shares. */
  moment: number; momentMuscle: number; momentPassive: number;
  /** Moment left after muscles and passive tissue (N m, extension +), carried by the reserve. */
  momentReserve: number;
  /** Compression parts (N): from the net load, from the muscles, from passive tissue, from the reserve. */
  fromNet: number; fromMuscle: number; fromPassive: number; fromReserve: number;
  /** Muscles crossing the level, their summed force along the spine (N), and the 5 largest contributors. */
  muscles: { i: number; along: number }[];
}

interface Level { name: string; body: number; upper: Uint8Array; acts: number[] }

export class SpineLoads {
  readonly levels: Level[];
  readonly out: LevelLoad[];
  /** Trunk inclination from the landmarks (deg, forward +) relative to calibration, and the prior's lumbar target. */
  trunkDeg = NaN; trunk0 = 0; lumbarTargetDeg = 0;
  /** Lumbar flexion (deg, L1-S1, forward +) in the fitted pose, and the passive moment (N m). */
  lumbarDeg = 0; passiveM = 0;
  /** Assumed maximum lumbar flexion for the passive curve (deg). */
  passiveMaxDeg = LUMBAR_FULL_DEG;
  passiveLever = PASSIVE_LEVER_M;
  /** Scale on the lumbar flexion the passive curve sees (the lumbopelvic split uncertainty); 1 = the Esola mean. */
  lumbarScale = 1;
  /** Union of the muscles crossing either level. */
  get crossing() { return [...new Set(this.levels.flatMap((l) => l.acts))]; }
  /** Lumbopelvic prior weight (same scale as the engine's priors) and whether it is on. */
  rhythmWeight = 0.15; useRhythm = true; usePassive = true;
  ms = 0;
  private readonly siteSeq: Int32Array[];
  private readonly feDofs: number[];
  private readonly fe: number; private readonly feQ: number; private readonly feQ0: number;
  /** Lumbar coupled dofs balanced level by level in the muscle sharing (see FullBodyEngine.unfold). */
  readonly levelDofs: number[] = [];
  private lastTrunk = 0;

  constructor(readonly e: FullBodyEngine) {
    const m = e.m, par = m.body_parentid as Int32Array;
    const inSubtree = (root: number) => {
      const u = new Uint8Array(m.nbody);
      for (let b = 0; b < m.nbody; b++) { let x = b; while (x > 0 && x !== root) x = par[x]; u[b] = x === root ? 1 : 0; }
      return u;
    };
    // tendon path sites in order (data path: -1 = a site, >= 0 a wrap geom's tangent point)
    const ta = m.tendon_adr as Int32Array, tn = m.tendon_num as Int32Array, wt = m.wrap_type as Int32Array, wo = m.wrap_objid as Int32Array;
    const SITE = e.mj.mjtWrap.mjWRAP_SITE.value;
    this.siteSeq = [];
    for (let t = 0; t < m.ntendon; t++) {
      const s: number[] = [];
      for (let k = 0; k < tn[t]; k++) if (wt[ta[t] + k] === SITE) s.push(wo[ta[t] + k]);
      this.siteSeq.push(Int32Array.from(s));
    }
    const sb = m.site_bodyid as Int32Array, gb = m.geom_bodyid as Int32Array, trn = m.actuator_trnid as Int32Array;
    const mk = (name: string, body: string): Level => {
      const b = e.body(body), upper = inSubtree(b), acts: number[] = [];
      for (let i = 0; i < e.nu; i++) {
        const t = trn[2 * i]; let up = false, lo = false;
        for (let k = 0; k < tn[t]; k++) {
          const ty = wt[ta[t] + k], o = wo[ta[t] + k];
          const bb = ty === SITE ? sb[o] : o >= 0 ? gb[o] : -1;
          if (bb < 0) continue;
          if (upper[bb]) up = true; else lo = true;
        }
        if (up && lo) acts.push(i);
      }
      return { name, body: b, upper, acts };
    };
    this.levels = [mk('L5/S1', 'lumbar5'), mk('L4/L5', 'lumbar4')];
    this.out = this.levels.map((l) => ({ name: l.name, compression: 0, shearAP: 0, shearLat: 0, moment: 0, momentMuscle: 0, momentPassive: 0, momentReserve: 0, fromNet: 0, fromMuscle: 0, fromPassive: 0, fromReserve: 0, muscles: [] }));
    this.fe = e.dIndex('flex_extension'); this.feQ = e.qIndex('flex_extension');
    this.feDofs = [this.fe];
    for (let v = 0; v < e.nv; v++) if (/^L\d_L\d_FE$/.test(e.dofName[v])) this.feDofs.push(v);
    for (let v = 0; v < e.nv; v++) if (/^L\d_L\d_(FE|LB|AR)$/.test(e.dofName[v])) this.levelDofs.push(v);
    this.feQ0 = e.neutral()[this.feQ];
  }

  /** Lumbar flexion per unit of the flex_extension coordinate (1 + the coupled levels' slopes). */
  private chainGain() { let s = 1; for (const v of this.feDofs) if (v !== this.fe) s += this.e.couplingSlope(v); return s; }

  /** Install the lumbopelvic prior and the passive tissue moment on the engine. */
  install() {
    const e = this.e;
    e.unfold = new Set(this.levelDofs);
    e.sigmaOverride = new Map([...this.levelDofs, this.fe, e.dIndex('lat_bending'), e.dIndex('axial_rotation')].map((v) => [v, LUMBAR_SIGMA]));
    // the abdomen body rides on L5 (its coupled rotation is a routing device for the abdominal muscles): muscle
    // pull on it is carried by L5, consistent with the disc-load accounting below
    e.lockDeps = new Set([e.dIndex('Abs_r3')]);
    e.hooks = {
      prepare: (f: EngineFrame) => {
        const t = trunkInclination(f.world);
        if (Number.isFinite(t)) this.lastTrunk = t;
        this.trunkDeg = this.lastTrunk - this.trunk0;
        this.lumbarTargetDeg = lumbarFromTrunk(this.trunkDeg);
      },
      prior: (v) => {
        if (!this.useRhythm || v !== this.fe) return undefined;
        // forward flexion is negative flex_extension; the coupled levels take their share of it
 const q0 = this.feQ0;
        return { target: q0 - (this.lumbarTargetDeg * Math.PI / 180) / this.chainGain(), w: this.rhythmWeight };
      },
      passive: (gen) => {
        const q = e.d.qpos as Float64Array, q0 = this.feQ0;
        this.lumbarDeg = -(q[this.feQ] - q0) * this.chainGain() * 180 / Math.PI;
        this.passiveM = this.usePassive ? passiveFlexionMoment(this.lumbarDeg * this.lumbarScale, this.passiveMaxDeg) : 0;
        // every level carries the same passive moment (in series): on each level's own dof when the levels are
        // balanced separately, else folded onto flex_extension
        if (e.unfold.size) for (const v of this.feDofs) gen[v] += this.passiveM;
        else gen[this.fe] += this.passiveM * this.chainGain();
      },
    };
    const calibrate = e.calibrate.bind(e), reset = e.reset.bind(e);
    e.calibrate = () => { this.trunk0 = Math.max(-15, Math.min(15, this.lastTrunk)); calibrate(); };
    e.reset = () => { this.trunk0 = 0; reset(); };
  }

  /** Disc loads for the engine's current solve (call after engine.update / staticPose). */
  compute() {
    const t0 = performance.now();
    const e = this.e, m = e.m, d = e.d, k = e.k, k2 = k * k;
    const xp = d.xpos as Float64Array, xm = d.xmat as Float64Array, cf = d.cfrc_int as Float64Array, sc = d.subtree_com as Float64Array;
    const root = m.body_rootid as Int32Array, trn = m.actuator_trnid as Int32Array, sb = m.site_bodyid as Int32Array, gb = m.geom_bodyid as Int32Array;
    const wadr = d.ten_wrapadr as Int32Array, wnum = d.ten_wrapnum as Int32Array, wobj = d.wrap_obj as Int32Array, wx = d.wrap_xpos as Float64Array;
    this.levels.forEach((L, li) => {
      const b = L.body, R = xm.subarray(9 * b, 9 * b + 9);
      const ant = [R[0], R[3], R[6]], sup = [R[1], R[4], R[7]], rgt = [R[2], R[5], R[8]];
      const p = [xp[3 * b], xp[3 * b + 1], xp[3 * b + 2]];
      const r0 = root[b], c = [sc[3 * r0], sc[3 * r0 + 1], sc[3 * r0 + 2]];
      // 1. net wrench on the upper subtree (person's units), moment about the joint centre
      const fl = [cf[6 * b + 3], cf[6 * b + 4], cf[6 * b + 5]], tq = [cf[6 * b], cf[6 * b + 1], cf[6 * b + 2]];
      const cp = [c[0] - p[0], c[1] - p[1], c[2] - p[2]];
      const Fnet = fl.map((v) => v * k);
      const Mnet = cross(cp, fl).map((v, a) => (tq[a] + v) * k2);
      // 2. muscles: force on the upper side along each crossing segment
      const Fm = [0, 0, 0], Mm = [0, 0, 0], list: { i: number; along: number }[] = [];
      for (const i of L.acts) {
        const F = e.force[i]; if (!(F > 0)) continue;
        const t = trn[2 * i], a = wadr[t], n = wnum[t], seq = this.siteSeq[t];
        let si = 0, prevUp = -1, px = 0, py = 0, pz = 0;
        const fi = [0, 0, 0];
        for (let j = 0; j < n; j++) {
          const o = wobj[a + j];
          const bb = o >= 0 ? gb[o] : o === -1 ? sb[seq[Math.min(si++, seq.length - 1)]] : -1;
          const x = wx[3 * (a + j)], y = wx[3 * (a + j) + 1], z = wx[3 * (a + j) + 2];
          const up = bb >= 0 ? L.upper[bb] : prevUp;
          if (j > 0 && up !== prevUp && up >= 0 && prevUp >= 0) {
            // segment (px,py,pz) -> (x,y,z) crosses the level; the upper end is pulled toward the lower end
            const [ux, uy, uz, lx, ly, lz] = up ? [x, y, z, px, py, pz] : [px, py, pz, x, y, z];
            const dx = lx - ux, dy = ly - uy, dz = lz - uz, len = Math.hypot(dx, dy, dz) || 1;
            const f = [F * dx / len, F * dy / len, F * dz / len];
            fi[0] += f[0]; fi[1] += f[1]; fi[2] += f[2];
            const mo = cross([(ux - p[0]) * k, (uy - p[1]) * k, (uz - p[2]) * k], f);
            Mm[0] += mo[0]; Mm[1] += mo[1]; Mm[2] += mo[2];
          }
          prevUp = up; px = x; py = y; pz = z;
        }
        Fm[0] += fi[0]; Fm[1] += fi[1]; Fm[2] += fi[2];
        list.push({ i, along: -dot(fi, sup) });
      }
      // 3. passive tissue: tension T behind the joint, pulling the upper vertebra down along its axis
      const Mp = this.usePassive ? this.passiveM : 0, T = Mp / this.passiveLever;
      // reserve: the sagittal moment muscles and passive tissue leave, as an equivalent muscle along the spine
      const moment = dot(Mnet, rgt), momentMuscle = dot(Mm, rgt), gap = moment - momentMuscle - Mp;
      const Tr = gap > 0 ? gap / RESERVE_EXT_LEVER_M : -gap / RESERVE_FLEX_LEVER_M;
      // 4. reaction on the upper vertebra
      const Rv = [0, 1, 2].map((a) => Fnet[a] - Fm[a] + (T + Tr) * sup[a]);
      const o = this.out[li];
      o.compression = dot(Rv, sup); o.shearAP = -dot(Rv, ant); o.shearLat = -dot(Rv, rgt);
      o.fromNet = dot(Fnet, sup); o.fromMuscle = -dot(Fm, sup); o.fromPassive = T; o.fromReserve = Tr;
      o.moment = moment; o.momentMuscle = momentMuscle; o.momentPassive = Mp; o.momentReserve = gap;
      o.muscles = list.sort((x, y) => y.along - x.along);
    });
    this.ms = performance.now() - t0;
    return this.out;
  }

  /** Flexion per unit of flex_extension (for scenario nudges): degrees of trunk per radian of the coordinate. */
  trunkPerRad() { return this.chainGain(); }

  /** Weight (N) of everything above a level, for checks. */
  weightAbove(level = 0) {
    const L = this.levels[level], bm = this.e.m.body_mass as Float64Array;
    let s = 0; for (let b = 0; b < bm.length; b++) if (L.upper[b]) s += bm[b];
    return s * 9.81;
  }
}

function cross(a: number[], b: number[]) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function dot(a: number[], b: number[]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
