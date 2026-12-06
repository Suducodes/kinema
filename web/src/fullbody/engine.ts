import * as THREE from 'three';
import type { FullBodyModel } from './load';
import { QuadFit } from '../live/filters';

/**
 * Full-body twin on MuJoCo: MyoFullBody (MuscleMimic; 416 Hill-type muscles, 123 joints) driven by the
 * 33 body landmarks of the camera (or the demo performer), every frame:
 *  1. pose: damped least-squares inverse kinematics of the model's joint centres onto the landmarks
 *     (scaled to the model's size), over the 37 independent motions; the other 51 joints follow their
 *     couplings (spine, shoulder girdle, knee/patella) as the model defines them;
 *  2. velocities and accelerations: a causal quadratic fit over the recent poses;
 *  3. ground force: the whole-body external wrench MuJoCo's inverse dynamics needs at the root, put on
 *     the feet (centre of pressure from the moment balance, shared by where the centre of mass sits);
 *  4. joint torques: MuJoCo inverse dynamics with that ground force on the feet;
 *  5. muscles: static optimisation over all 416 muscles (min sum a^2 + sum (residual/sigma)^2) with the
 *     model's own moment arms and MuJoCo's muscle force-length curve (passive force optional, off).
 * Sizes: the model keeps its own geometry; the person's height scales results (lengths k, gravity g/k in
 * model space, forces x k, torques x k^2), and their mass sets segment masses. Units out: N, N m.
 *
 * Frames: landmarks come y-up, facing +z, the person's right at -x (MediaPipe world, hips at the origin).
 * The model is z-up, facing -y, right at -x: mj = (x, -z, y).
 */
export interface EngineFrame { world: THREE.Vector3[]; visibility: number[]; lift: number | null; t: number }
export type Side = 'R' | 'L';

const DEG = 180 / Math.PI;
const toMj = (v: THREE.Vector3, out: Float64Array, o = 0) => { out[o] = v.x; out[o + 1] = -v.z; out[o + 2] = v.y; };

/**
 * Optional add-ons (the spine page installs these): a pose prior target per dof, extra passive generalised
 * forces the muscles do not have to produce, and a call before each pose fit with the frame.
 */
export interface EngineHooks {
  /** Called once per frame before the pose fit. */
  prepare?: (f: EngineFrame) => void;
  /** Prior target (qpos value) and weight for a dof, or undefined to keep the default (neutral). */
  prior?: (dof: number, name: string) => { target: number; w: number } | undefined;
  /** Add passive generalised forces (N m, person's units, independent dofs) into gen; called after inverse dynamics. */
  passive?: (gen: Float64Array) => void;
}

interface Coupling { dep: number; ind: number; c: Float64Array; x0: number; y0: number; depQ: number; indQ: number }
interface Target { lm: number; body: number; off: Float64Array<ArrayBufferLike>; w: number; name: string }

/** Residual allowance (N m, in the person's units) on each motion the muscles are asked to produce. */
function sigmaFor(name: string) {
  if (/^hip_flexion|^knee_angle_[rl]$|^ankle_angle/.test(name)) return 2;
  if (/^hip_adduction/.test(name)) return 4;
  if (/^hip_rotation|^subtalar|^mtp/.test(name)) return 10;
  if (/^flex_extension|^lat_bending|^axial_rotation|^L\d_L\d_(FE|LB|AR)$/.test(name)) return 5;
  if (/^elv_angle|^shoulder_elv|^shoulder_rot/.test(name)) return 3;
  if (/^elbow_flex/.test(name)) return 2;
  if (/^pro_sup|^deviation|^flexion_/.test(name)) return 3;
  return 0.5;   // fingers and thumb
}

/** Motions the camera does not see well get pulled toward the neutral pose (and the previous frame). */
function priorFor(name: string) {
  // one camera cannot split trunk lean between pelvis tilt and the lumbar spine (pelvis tilt is not pinned by the
  // hip joint centres): the spine is held near neutral so the pelvis carries most of the lean
  if (/^flex_extension|^lat_bending/.test(name)) return 0.15;
  if (/^pro_sup|^deviation|^flexion_|^subtalar|^mtp|^axial_rotation|^shoulder_rot|^hip_rotation/.test(name)) return 0.02;
  return 0.002;
}

export class FullBodyEngine {
  readonly mj; readonly m; readonly d;
  readonly nv: number; readonly nu: number;
  readonly jointName: string[] = [];
  readonly dofName: string[] = [];
  readonly actName: string[] = [];
  readonly actSide: Side[] = [];
  /** dof index -> joint id (single-dof joints) */
  private readonly dofJoint: Int32Array;
  readonly couplings: Coupling[] = [];
  /** Independent non-root dofs the muscles must balance (fingers included). */
  readonly soDofs: number[] = [];
  /** dofs the camera pose fits (root + spine + arms + legs; fingers stay neutral). */
  readonly ikDofs: number[] = [];
  private readonly targets: Target[] = [];
  private readonly q0: Float64Array;
  private readonly modelMass: number;
  private readonly baseMass: Float64Array; private readonly baseInertia: Float64Array;
  readonly modelHeight: number;
  /** Lowest point of each foot (heel, toe tip) as body-local offsets, for floor contact. */
  private readonly footPts: { body: number; off: Float64Array<ArrayBufferLike>; side: Side }[] = [];
  private readonly calcn: Record<Side, number>;
  private readonly baseIpos: Float64Array;
  private readonly hand: Record<Side, number>;
  /** Grip point of each hand (body-local, model space): the middle of the palm. */
  private gripLocal: Record<Side, Float64Array> | null = null;
  private readonly bodyId: (n: string) => number;

  // person
  heightM = 1.72; massKg = 70; k = 1;
  /** Landmark metres -> model metres (MediaPipe's scale is approximate; estimated from bone lengths). */
  lmScale = 1;
  private scaleSamples: number[] = [];
  calibrated = false;
  private standPelvisZ = 0;

  // state
  private readonly qHist: { t: number; q: Float64Array }[] = [];
  private readonly vFit: QuadFit;
  private readonly pAcc: Float64Array;
  readonly qvel: Float64Array; readonly qacc: Float64Array;
  /** Net generalised forces in the person's units (N m), folded onto the independent motions. */
  readonly tau: Float64Array;
  /** Muscle activations (0-1), forces (N), unsmoothed. */
  readonly act: Float32Array; readonly force: Float32Array;
  readonly residual: Float64Array;
  readonly grf: Record<Side, { F: THREE.Vector3; cop: THREE.Vector3; contact: boolean }> = {
    R: { F: new THREE.Vector3(), cop: new THREE.Vector3(), contact: true }, L: { F: new THREE.Vector3(), cop: new THREE.Vector3(), contact: true } };
  readonly com = new THREE.Vector3();
  rootResidual = 0;
  ikError = 0;
  soCost = 0;
  readonly ms = { ik: 0, dyn: 0, so: 0 };
  private share = 0.5;
  /** Fix the right foot's share of the ground force (0-1) instead of following the centre of mass (tests). */
  fixedShare: number | null = null;
  private lastT = -1;
  hooks: EngineHooks = {};
  /** Passive generalised forces from hooks (person's units), per dof; muscles produce tau - passiveGen. */
  readonly passiveGen: Float64Array;
  /**
   * Coupled dofs the muscles must balance on their own instead of folded onto their independent dof. The
   * couplings fix how the joints move together; they cannot carry load, so a joint's moment must come from muscles
   * (and passive tissue) at that joint. Empty = all folded (the original sharing).
   */
  unfold = new Set<number>();
  /** Coupled dofs treated as locked in the muscle sharing: neither folded nor balanced (their body moves rigidly with its parent). */
  lockDeps = new Set<number>();
  /** Keep the smoothed foot share fixed (re-solving scenarios of one frame must not advance it). */
  holdShare = false;
  /** Add `dq` (rad) to a joint's coordinate, then apply couplings and limits (uncertainty scenarios; the feet stay put). */
  nudge(name: string, dq: number) {
    const q = this.d.qpos as Float64Array; q[this.qIndex(name)] += dq;
    this.applyCouplings(q); this.clampLimits(q); this.mj.mj_kinematics(this.m, this.d);
  }
  /** Copy of the current pose, and putting one back. */
  snapshot() { return Float64Array.from(this.d.qpos as Float64Array); }
  restore(q: Float64Array) { (this.d.qpos as Float64Array).set(q); this.mj.mj_kinematics(this.m, this.d); }
  /** Minimum activation per muscle (0-1) the sharing must respect (co-contraction/bracing), or null. */
  actFloor: Float32Array | null = null;
  /** Per-dof residual allowance (N m) overriding the defaults in the muscle sharing. */
  sigmaOverride = new Map<number, number>();
  /** Net generalised forces per dof (person's units), not folded. */
  readonly tauRaw: Float64Array;
  /** Held load (kg) and the hands holding it. */
  heldKg = 0; heldHands: 'both' | 'R' | 'L' = 'both';

  constructor(readonly fb: FullBodyModel) {
    const { mj, model: m, data: d } = fb;
    this.mj = mj; this.m = m; this.d = d;
    this.nv = m.nv; this.nu = m.nu;
    const OBJ = mj.mjtObj;
    const nm = (t: number, i: number) => mj.mj_id2name(m, t, i) ?? '';
    this.bodyId = (n: string) => { const id = mj.mj_name2id(m, OBJ.mjOBJ_BODY.value, n); if (id < 0) throw new Error(`body ${n} missing`); return id; };
    const jt = m.jnt_type as Int32Array, jd = m.jnt_dofadr as Int32Array, jq = m.jnt_qposadr as Int32Array;
    this.dofJoint = new Int32Array(this.nv).fill(-1);
    for (let j = 0; j < m.njnt; j++) {
      this.jointName.push(nm(OBJ.mjOBJ_JOINT.value, j));
      if (jt[j] === 2 || jt[j] === 3) this.dofJoint[jd[j]] = j;
    }
    for (let v = 0; v < this.nv; v++) this.dofName.push(this.dofJoint[v] >= 0 ? this.jointName[this.dofJoint[v]] : `root${v}`);
    for (let i = 0; i < this.nu; i++) {
      const n = nm(OBJ.mjOBJ_ACTUATOR.value, i);
      this.actName.push(n);
      this.actSide.push(/_l$|_left$/.test(n) ? 'L' : 'R');
    }
    // couplings: y - y0 = c0 + c1 (x - x0) + ... + c4 (x - x0)^4 (MuJoCo joint equality)
    m.opt.disableflags = m.opt.disableflags | mj.mjtDisableBit.mjDSBL_CONSTRAINT.value | mj.mjtDisableBit.mjDSBL_CONTACT.value
      | mj.mjtDisableBit.mjDSBL_SPRING.value | mj.mjtDisableBit.mjDSBL_DAMPER.value;
    const et = m.eq_type as Int32Array, e1 = m.eq_obj1id as Int32Array, e2 = m.eq_obj2id as Int32Array, ed = m.eq_data as Float64Array, ea = m.eq_active0 as Uint8Array;
    const NEQ = ed.length / Math.max(m.neq, 1), qpos0 = m.qpos0 as Float64Array;
    const dependent = new Set<number>();
    for (let i = 0; i < m.neq; i++) {
      if (et[i] !== mj.mjtEq.mjEQ_JOINT.value || !ea[i]) continue;
      const dj = e1[i], ij = e2[i];
      const c = Float64Array.from(ed.slice(i * NEQ, i * NEQ + 5));
      this.couplings.push({ dep: jd[dj], ind: ij >= 0 ? jd[ij] : -1, c, x0: ij >= 0 ? qpos0[jq[ij]] : 0, y0: qpos0[jq[dj]], depQ: jq[dj], indQ: ij >= 0 ? jq[ij] : -1 });
      dependent.add(jd[dj]);
    }
    for (let v = 6; v < this.nv; v++) {
      if (dependent.has(v)) continue;
      this.soDofs.push(v);
      if (!/^(cmc_|mp_|ip_|mcp\d|pm\d|md\d)/.test(this.dofName[v])) this.ikDofs.push(v);
    }
    this.ikDofs.unshift(0, 1, 2, 3, 4, 5);
    this.q0 = Float64Array.from(qpos0);
    // masses (scaled to the person later) and the model's standing height and feet
    this.baseMass = Float64Array.from(m.body_mass as Float64Array);
    this.baseInertia = Float64Array.from(m.body_inertia as Float64Array);
    this.baseIpos = Float64Array.from(m.body_ipos as Float64Array);
    this.hand = { R: this.bodyId('lunate_r'), L: this.bodyId('lunate_l') };
    this.modelMass = this.baseMass.reduce((a, b) => a + b, 0);
    mj.mj_resetData(m, d); mj.mj_kinematics(m, d);
    const { min, max } = this.meshBounds();
    this.modelHeight = max - min;
    const lowest = (body: number, pick: (p: THREE.Vector3) => number) => {
      let best: THREE.Vector3 | null = null, bv = -Infinity;
      this.forMeshVerts(body, (p) => { const s = pick(p); if (s > bv) { bv = s; best = p.clone(); } });
      return this.toLocal(body, best!);
    };
    this.calcn = { R: this.bodyId('calcn_r'), L: this.bodyId('calcn_l') };
    const heel = {} as Record<Side, Float64Array>, toe = {} as Record<Side, Float64Array>;
    for (const s of ['R', 'L'] as Side[]) {
      const c = this.calcn[s], t = this.bodyId(s === 'R' ? 'toes_r' : 'toes_l');
      heel[s] = lowest(c, (p) => p.y - 3 * p.z);          // backmost, low (forward is -y)
      toe[s] = lowest(t, (p) => -p.y - 3 * p.z);          // frontmost, low
      this.footPts.push({ body: c, off: heel[s], side: s }, { body: t, off: toe[s], side: s });
    }
    // landmark -> model correspondences (joint centres are the body origins of this OpenSim-derived model)
    const T = (lm: number, body: string, w: number, off: Float64Array<ArrayBufferLike> = new Float64Array(3)) => this.targets.push({ lm, body: this.bodyId(body), off, w, name: body });
    for (const [s, sl, L] of [['R', 'r', 0], ['L', 'l', 1]] as const) {
      T([24, 23][L], `femur_${sl}`, 3); T([26, 25][L], `tibia_${sl}`, 2); T([28, 27][L], `talus_${sl}`, 2);
      T([30, 29][L], `calcn_${sl}`, 1, heel[s]); T([32, 31][L], `toes_${sl}`, 1, toe[s]);
      T([12, 11][L], `humerus_${sl}`, 2); T([14, 13][L], `ulna_${sl}`, 1.5); T([16, 15][L], `lunate_${sl}`, 1);
      T([20, 19][L], `2proxph_${sl}`, 0.4); T([18, 17][L], `5proxph_${sl}`, 0.4);
    }
    {
      const xp = d.xpos as Float64Array, P = (b: string) => { const i = this.bodyId(b); return new THREE.Vector3(xp[3 * i], xp[3 * i + 1], xp[3 * i + 2]); };
      const W = (b: string, off: Float64Array<ArrayBufferLike>) => { const o = new Float64Array(3); this.worldPoint(this.bodyId(b), off, o); return new THREE.Vector3(o[0], o[1], o[2]); };
      const hipM = P('femur_r').add(P('femur_l')).multiplyScalar(0.5), shM = P('humerus_r').add(P('humerus_l')).multiplyScalar(0.5);
      this.len = {
        hipHalf: P('femur_r').distanceTo(P('femur_l')) / 2, thigh: P('femur_r').distanceTo(P('tibia_r')), shank: P('tibia_r').distanceTo(P('talus_r')),
        heel: P('talus_r').distanceTo(W('calcn_r', heel.R)), toe: P('talus_r').distanceTo(W('toes_r', toe.R)),
        trunk: hipM.distanceTo(shM), shHalf: P('humerus_r').distanceTo(P('humerus_l')) / 2, upper: P('humerus_r').distanceTo(P('ulna_r')),
        fore: P('ulna_r').distanceTo(P('lunate_r')), idx: P('lunate_r').distanceTo(P('2proxph_r')), pk: P('lunate_r').distanceTo(P('5proxph_r')),
      };
    }
    this.qvel = new Float64Array(this.nv); this.qacc = new Float64Array(this.nv);
    this.tau = new Float64Array(this.nv); this.residual = new Float64Array(this.nv); this.passiveGen = new Float64Array(this.nv); this.tauRaw = new Float64Array(this.nv);
    this.act = new Float32Array(this.nu); this.force = new Float32Array(this.nu);
    this.vFit = new QuadFit(this.nv, 0.26, 16);
    this.pAcc = new Float64Array(this.nv);
    this.jp = new mj.DoubleBuffer(3 * this.nv); this.jr = new mj.DoubleBuffer(3 * this.nv);
    this.setPerson(this.heightM, this.massKg);
  }
  private readonly jp; private readonly jr;

  /** The person: height (m) sets the length scale k, mass (kg) the segment masses. */
  setPerson(heightM: number, massKg: number) {
    this.heightM = heightM; this.massKg = massKg;
    this.k = heightM / this.modelHeight;
    const r = massKg / this.modelMass, bm = this.m.body_mass as Float64Array, bi = this.m.body_inertia as Float64Array;
    for (let i = 0; i < bm.length; i++) bm[i] = this.baseMass[i] * r;
    for (let i = 0; i < bi.length; i++) bi[i] = this.baseInertia[i] * r;
    (this.m.body_ipos as Float64Array).set(this.baseIpos);
    this.addHeldLoad();
    this.updateSubtreeMass();
    // geometry stays the model's: in model space gravity is g / k, so forces come out / k and torques / k^2
    (this.m.opt.gravity as Float64Array)[2] = -9.81 / this.k;
    this.strength = Math.pow(massKg / this.modelMass, 2 / 3);
  }
  private strength = 1;

  /** A held object (kg) as a point mass at the palm of the holding hand(s); the camera cannot weigh it. */
  setHeldLoad(kg: number, hands: 'both' | 'R' | 'L' = 'both') {
    this.heldKg = Math.max(0, kg); this.heldHands = hands;
    this.setPerson(this.heightM, this.massKg);
  }
  private addHeldLoad() {
    if (this.heldKg <= 0) return;
    const bm = this.m.body_mass as Float64Array, ip = this.m.body_ipos as Float64Array;
    if (!this.gripLocal) this.gripLocal = this.findGrips();
    const sides: Side[] = this.heldHands === 'both' ? ['R', 'L'] : [this.heldHands];
    for (const s of sides) {
      const b = this.hand[s], add = this.heldKg / sides.length, g = this.gripLocal[s], m0 = bm[b];
      // the body's centre of mass moves toward the grip; inertia of the load about it is neglected (point mass)
      for (let a = 0; a < 3; a++) ip[3 * b + a] = (ip[3 * b + a] * m0 + g[a] * add) / (m0 + add);
      bm[b] = m0 + add;
    }
  }
  /** Palm centre: halfway between the wrist (lunate origin) and the knuckle line (index and little finger bases). */
  private findGrips() {
    const { mj, m, d } = this, keep = Float64Array.from(d.qpos as Float64Array);
    (d.qpos as Float64Array).set(this.q0); mj.mj_kinematics(m, d);
    const out = {} as Record<Side, Float64Array>, xp = d.xpos as Float64Array;
    for (const [s, sl] of [['R', 'r'], ['L', 'l']] as const) {
      const a = this.bodyId(`2proxph_${sl}`), b = this.bodyId(`5proxph_${sl}`), h = this.hand[s];
      const p = new THREE.Vector3((xp[3 * a] + xp[3 * b]) / 2, (xp[3 * a + 1] + xp[3 * b + 1]) / 2, (xp[3 * a + 2] + xp[3 * b + 2]) / 2);
      const w = new THREE.Vector3(xp[3 * h], xp[3 * h + 1], xp[3 * h + 2]);
      out[s] = this.toLocal(h, w.lerp(p, 0.5));
    }
    (d.qpos as Float64Array).set(keep); mj.mj_kinematics(m, d);
    return out;
  }
  /** World position (model space) of a hand's grip point. */
  gripWorld(s: Side) { if (!this.gripLocal) this.gripLocal = this.findGrips(); return this.worldPoint(this.hand[s], this.gripLocal[s], new Float64Array(3)); }
  /** MuJoCo caches subtree masses at compile time (mj_setConst); they must follow mass changes or subtree_com is wrong. */
  private updateSubtreeMass() {
    const m = this.m, bm = m.body_mass as Float64Array, sm = m.body_subtreemass as Float64Array, par = m.body_parentid as Int32Array;
    sm.set(bm);
    for (let b = m.nbody - 1; b > 0; b--) sm[par[b]] += sm[b];
  }
  /**
   * Passive muscle force is left out of the sharing by default: in this model several muscles are passively
   * stretched at neutral standing (rectus abdominis ~300 N), which MuscleMimic balances with joint springs
   * (switched off here so the torques are the muscles' own); unbalanced, it makes the back extensors fight it.
   */
  includePassive = false;

  // ---------------------------------------------------------------- geometry helpers
  private forMeshVerts(body: number, fn: (p: THREE.Vector3) => void) {
    const m = this.m, d = this.d, gb = m.geom_bodyid as Int32Array, gt = m.geom_type as Int32Array, gid = m.geom_dataid as Int32Array;
    const va = m.mesh_vertadr as Int32Array, vn = m.mesh_vertnum as Int32Array, vert = m.mesh_vert as Float32Array, gx = d.geom_xpos as Float64Array, gm = d.geom_xmat as Float64Array;
    const p = new THREE.Vector3();
    for (let g = 0; g < m.ngeom; g++) {
      if (gt[g] !== 7 || (body >= 0 && gb[g] !== body)) continue;
      const mesh = gid[g];
      for (let k = va[mesh]; k < va[mesh] + vn[mesh]; k++) {
        const x = vert[3 * k], y = vert[3 * k + 1], z = vert[3 * k + 2], R = gm.subarray(9 * g, 9 * g + 9), o = 3 * g;
        p.set(gx[o] + R[0] * x + R[1] * y + R[2] * z, gx[o + 1] + R[3] * x + R[4] * y + R[5] * z, gx[o + 2] + R[6] * x + R[7] * y + R[8] * z);
        fn(p);
      }
    }
  }
  private meshBounds() { let min = Infinity, max = -Infinity; this.forMeshVerts(-1, (p) => { min = Math.min(min, p.z); max = Math.max(max, p.z); }); return { min, max }; }
  private toLocal(body: number, p: THREE.Vector3) {
    const x = this.d.xpos as Float64Array, R = (this.d.xmat as Float64Array).subarray(9 * body, 9 * body + 9), dx = p.x - x[3 * body], dy = p.y - x[3 * body + 1], dz = p.z - x[3 * body + 2];
    return Float64Array.from([R[0] * dx + R[3] * dy + R[6] * dz, R[1] * dx + R[4] * dy + R[7] * dz, R[2] * dx + R[5] * dy + R[8] * dz]);
  }
  private worldPoint(body: number, off: Float64Array<ArrayBufferLike>, out: Float64Array) {
    const x = this.d.xpos as Float64Array, R = (this.d.xmat as Float64Array).subarray(9 * body, 9 * body + 9);
    out[0] = x[3 * body] + R[0] * off[0] + R[1] * off[1] + R[2] * off[2];
    out[1] = x[3 * body + 1] + R[3] * off[0] + R[4] * off[1] + R[5] * off[2];
    out[2] = x[3 * body + 2] + R[6] * off[0] + R[7] * off[1] + R[8] * off[2];
    return out;
  }

  /** Coupled joints follow their independent joint (and the locked ones stay put). */
  private applyCouplings(q: Float64Array) {
    for (const c of this.couplings) {
      const x = c.indQ >= 0 ? q[c.indQ] - c.x0 : 0;
      q[c.depQ] = c.y0 + c.c[0] + x * (c.c[1] + x * (c.c[2] + x * (c.c[3] + x * c.c[4])));
    }
  }
  private dCoupling(c: Coupling, q: Float64Array) {
    const x = q[c.indQ] - c.x0;
    return c.c[1] + x * (2 * c.c[2] + x * (3 * c.c[3] + x * 4 * c.c[4]));
  }
  private clampLimits(q: Float64Array) {
    const m = this.m, jl = m.jnt_limited as Uint8Array, jr = m.jnt_range as Float64Array, jq = m.jnt_qposadr as Int32Array, jt = m.jnt_type as Int32Array;
    for (let j = 0; j < m.njnt; j++) if (jl[j] && jt[j] >= 2) q[jq[j]] = Math.min(Math.max(q[jq[j]], jr[2 * j]), jr[2 * j + 1]);
  }

  // ---------------------------------------------------------------- 1. pose
  /** Fit the model to one frame of landmarks; returns the mean target distance (m, model space). */
  private fitPose(f: EngineFrame, iters: number) {
    const { mj, m, d } = this, q = d.qpos as Float64Array, nI = this.ikDofs.length;
    // targets in model space: the landmarks' directions rebuilt with the model's own bone lengths
    const tgt = this.retarget(f.world);
    const H = new Float64Array(nI * nI), g = new Float64Array(nI), dq = new Float64Array(nI), col = new Int32Array(this.nv).fill(-1);
    this.ikDofs.forEach((v, i) => (col[v] = i));
    const prev = Float64Array.from(q);
    let err = 0;
    for (let it = 0; it < iters; it++) {
      mj.mj_kinematics(m, d); mj.mj_comPos(m, d);
      // translate so the model's hip midpoint lines up with the landmarks' (the landmarks are hip-centred)
      const xp = d.xpos as Float64Array, fr = this.bodyId('femur_r'), fl = this.bodyId('femur_l');
      const hx = (xp[3 * fr] + xp[3 * fl]) / 2, hy = (xp[3 * fr + 1] + xp[3 * fl + 1]) / 2, hz = (xp[3 * fr + 2] + xp[3 * fl + 2]) / 2;
      H.fill(0); g.fill(0); err = 0;
      const pt = new Float64Array(3);
      // how the hip midpoint moves with the root's rotation (errors are measured relative to it)
      const Jh = new Float64Array(9);
      for (const b of [fr, fl]) {
        mj.mj_jac(m, d, this.jp, this.jr, [xp[3 * b], xp[3 * b + 1], xp[3 * b + 2]], b);
        const J = this.jp.GetView() as Float64Array;
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Jh[r * 3 + c] += 0.5 * J[r * this.nv + 3 + c];
      }
      for (let i = 0; i < this.targets.length; i++) {
        const tg = this.targets[i], vis = Math.min(Math.max((f.visibility[tg.lm] - 0.2) / 0.5, 0.05), 1), w = tg.w * vis;
        this.worldPoint(tg.body, tg.off, pt);
        const e0 = tgt[3 * i] - (pt[0] - hx), e1 = tgt[3 * i + 1] - (pt[1] - hy), e2 = tgt[3 * i + 2] - (pt[2] - hz);
        err += Math.hypot(e0, e1, e2) * tg.w;
        mj.mj_jac(m, d, this.jp, this.jr, Array.from(pt), tg.body);
        const J = this.jp.GetView() as Float64Array;
        // reduced Jacobian: dependent joints fold onto their independent joint
        const Jr = new Float64Array(3 * nI);
        for (let r = 0; r < 3; r++) for (let v = 6; v < this.nv; v++) { const c = col[v]; if (c >= 0) Jr[r * nI + c] += J[r * this.nv + v]; }
        for (const c of this.couplings) {
          if (c.ind < 0 || col[c.ind] < 0) continue;
          const dyx = this.dCoupling(c, q);
          for (let r = 0; r < 3; r++) Jr[r * nI + col[c.ind]] += J[r * this.nv + c.dep] * dyx;
        }
        // the root's translation does not move points relative to the hip midpoint; its rotation does
        for (let r = 0; r < 3; r++) for (let c = 3; c < 6; c++) Jr[r * nI + c] = J[r * this.nv + c] - Jh[r * 3 + c - 3];
        const e = [e0, e1, e2];
        for (let a = 0; a < nI; a++) {
          const ja0 = Jr[a], ja1 = Jr[nI + a], ja2 = Jr[2 * nI + a];
          if (!ja0 && !ja1 && !ja2) continue;
          g[a] += w * (ja0 * e[0] + ja1 * e[1] + ja2 * e[2]);
          for (let b = a; b < nI; b++) H[a * nI + b] += w * (ja0 * Jr[b] + ja1 * Jr[nI + b] + ja2 * Jr[2 * nI + b]);
        }
      }
      for (let a = 0; a < nI; a++) for (let b = 0; b < a; b++) H[a * nI + b] = H[b * nI + a];
      // priors: stay near the last frame, unobserved motions drift to neutral
      for (let a = 0; a < nI; a++) {
        const v = this.ikDofs[a];
        if (v < 6) { H[a * nI + a] += v < 3 ? 1e6 : 1e-4; continue; }   // root translation is set by the hips, not fitted here
        const qi = this.qposOf(v), hp = this.hooks.prior?.(v, this.dofName[v]);
        const pr = hp ? hp.w : priorFor(this.dofName[v]), tq = hp ? hp.target : this.q0[qi];
        H[a * nI + a] += 0.002 + pr;
        g[a] += -pr * (q[qi] - tq) - 0.002 * (q[qi] - prev[qi]);
      }
      solveSPD(H, g, dq, nI);
      // apply: root rotation in the root's local frame (quaternion), hinges additive
      const wq = [dq[3], dq[4], dq[5]];
      quatIntegrateLocal(q, 3, wq);
      for (let a = 6; a < nI; a++) q[this.qposOf(this.ikDofs[a])] += dq[a];
      this.applyCouplings(q); this.clampLimits(q);
    }
    mj.mj_kinematics(m, d);
    return err / this.targets.reduce((a, t) => a + t.w, 0);
  }
  /**
   * Target joint centres, about the hip midpoint: each bone of the model laid along the direction the
   * camera sees it (hip -> knee -> ankle -> heel / toe, hips -> shoulders -> elbow -> wrist -> knuckles).
   * Landmark spacing never matches the model's proportions, so only directions are taken from it.
   */
  private retarget(lm: THREE.Vector3[]) {
    const L = this.len, dir = (a: THREE.Vector3, b: THREE.Vector3) => b.clone().sub(a).normalize();
    const hipM = lm[23].clone().add(lm[24]).multiplyScalar(0.5);
    const lat = dir(lm[23], lm[24]);                                   // toward the person's right
    const pts: Record<string, THREE.Vector3> = {};
    const shM = lm[11].clone().add(lm[12]).multiplyScalar(0.5), up = dir(hipM, shM);
    const shLat = dir(lm[11], lm[12]); shLat.addScaledVector(up, -shLat.dot(up)).normalize();
    const shMid = up.clone().multiplyScalar(L.trunk);
    for (const [sl, iHip, iKnee, iAnk, iHeel, iToe, iSh, iEl, iWr, iIdx, iPk, sg] of [
      ['r', 24, 26, 28, 30, 32, 12, 14, 16, 20, 18, 1], ['l', 23, 25, 27, 29, 31, 11, 13, 15, 19, 17, -1]] as const) {
      const hip = lat.clone().multiplyScalar(sg * L.hipHalf);
      const knee = hip.clone().addScaledVector(dir(lm[iHip], lm[iKnee]), L.thigh);
      const ank = knee.clone().addScaledVector(dir(lm[iKnee], lm[iAnk]), L.shank);
      pts[`femur_${sl}`] = hip; pts[`tibia_${sl}`] = knee; pts[`talus_${sl}`] = ank;
      pts[`calcn_${sl}`] = ank.clone().addScaledVector(dir(lm[iAnk], lm[iHeel]), L.heel);
      pts[`toes_${sl}`] = ank.clone().addScaledVector(dir(lm[iAnk], lm[iToe]), L.toe);
      const sh = shMid.clone().addScaledVector(shLat, sg * L.shHalf);
      const el = sh.clone().addScaledVector(dir(lm[iSh], lm[iEl]), L.upper);
      const wr = el.clone().addScaledVector(dir(lm[iEl], lm[iWr]), L.fore);
      pts[`humerus_${sl}`] = sh; pts[`ulna_${sl}`] = el; pts[`lunate_${sl}`] = wr;
      pts[`2proxph_${sl}`] = wr.clone().addScaledVector(dir(lm[iWr], lm[iIdx]), L.idx);
      pts[`5proxph_${sl}`] = wr.clone().addScaledVector(dir(lm[iWr], lm[iPk]), L.pk);
    }
    const tgt = new Float64Array(3 * this.targets.length), tmp = new Float64Array(3);
    this.targets.forEach((tg, i) => { toMj(pts[tg.name], tmp); tgt.set(tmp, 3 * i); });
    void hipM;
    return tgt;
  }
  /** The model's bone lengths (m), measured in its default pose. */
  private readonly len: Record<'hipHalf' | 'thigh' | 'shank' | 'heel' | 'toe' | 'trunk' | 'shHalf' | 'upper' | 'fore' | 'idx' | 'pk', number>;

  private qposOf(v: number) { return v + 1; }   // after the free root (7 qpos, 6 dof), qpos = dof + 1

  /** Landmark-to-model scale from bone lengths (thighs, shanks, upper arms, forearms). */
  private estimateScale(f: EngineFrame) {
    const w = f.world, d = this.d, xp = d.xpos as Float64Array;
    const P = (b: string) => { const i = this.bodyId(b); return new THREE.Vector3(xp[3 * i], xp[3 * i + 1], xp[3 * i + 2]); };
    const pairs: [number, number, string, string][] = [[24, 26, 'femur_r', 'tibia_r'], [23, 25, 'femur_l', 'tibia_l'], [26, 28, 'tibia_r', 'talus_r'], [25, 27, 'tibia_l', 'talus_l'],
      [12, 14, 'humerus_r', 'ulna_r'], [11, 13, 'humerus_l', 'ulna_l'], [14, 16, 'ulna_r', 'lunate_r'], [13, 15, 'ulna_l', 'lunate_l']];
    const r: number[] = [];
    for (const [a, b, ba, bb] of pairs) {
      if (f.visibility[a] < 0.6 || f.visibility[b] < 0.6) continue;
      const lmL = w[a].distanceTo(w[b]), mL = P(ba).distanceTo(P(bb));
      if (lmL > 0.05) r.push(mL / lmL);
    }
    if (r.length < 3) return null;
    r.sort((x, y) => x - y);
    return r[Math.floor(r.length / 2)];
  }

  // ---------------------------------------------------------------- per frame
  update(f: EngineFrame) {
    const { mj, m, d } = this, q = d.qpos as Float64Array;
    const t0 = performance.now();
    if (this.lastT < 0) { mj.mj_resetData(m, d); q.set(this.q0); }
    // scale: track the bone-length ratio until calibrated
    if (!this.calibrated) {
      mj.mj_kinematics(m, d);
      const s = this.estimateScale(f);
      if (s) { this.scaleSamples.push(s); if (this.scaleSamples.length > 90) this.scaleSamples.shift(); const sorted = [...this.scaleSamples].sort((a, b) => a - b); this.lmScale = sorted[Math.floor(sorted.length / 2)]; }
    }
    this.hooks.prepare?.(f);
    this.ikError = this.fitPose(f, this.lastT < 0 ? 25 : 4);
    this.placeOnFloor(f);
    this.ms.ik = performance.now() - t0;
    // ---- 2. velocities and accelerations
    const t1 = performance.now();
    const qc = Float64Array.from(q);
    const prev = this.qHist[this.qHist.length - 1];
    if (prev && f.t > prev.t) {
      const dt = f.t - prev.t, v = new Float64Array(this.nv);
      for (let i = 0; i < 3; i++) v[i] = (qc[i] - prev.q[i]) / dt;
      const w = quatDiffLocal(prev.q, qc, 3);
      for (let i = 0; i < 3; i++) v[3 + i] = w[i] / dt;
      for (let i = 6; i < this.nv; i++) v[i] = (qc[i + 1] - prev.q[i + 1]) / dt;
      // integrate to a position-like signal (the root's rotation has no global angle), then fit it
      for (let i = 0; i < this.nv; i++) this.pAcc[i] += v[i] * dt;
      this.vFit.push(f.t, this.pAcc);
      this.vFit.derivatives(this.qvel, this.qacc);
    }
    this.qHist.push({ t: f.t, q: qc }); if (this.qHist.length > 4) this.qHist.shift();
    this.lastT = f.t;
    this.ms.dyn = performance.now() - t1;
    this.solveLoads();
  }

  /** Redo inverse dynamics, ground force and muscle sharing for the current qpos, qvel and qacc (uncertainty scenarios). */
  resolve() { this.solveLoads(); }

  /** Steps 3-5 for the current qpos, qvel and qacc (this.qvel / this.qacc). */
  private solveLoads() {
    const { mj, m, d } = this, q = d.qpos as Float64Array;
    const t1 = performance.now();
    (d.qvel as Float64Array).set(this.qvel); (d.qacc as Float64Array).set(this.qacc);
    // ---- 3. inverse dynamics: the total external force the motion needs; 4. the ground supplies it at the
    // feet, and what is left on each joint is the joints' own (muscle) torque
    mj.mj_fwdPosition(m, d);
    mj.mj_inverse(m, d);
    const qi = Float64Array.from(d.qfrc_inverse as Float64Array), k2 = this.k * this.k;
    this.groundForce(qi);
    this.rootResidual = Math.hypot(qi[0], qi[1], qi[2]) * this.k;
    this.tau.fill(0);
    for (let v = 6; v < this.nv; v++) this.tau[v] = this.tauRaw[v] = qi[v] * k2;
    for (const c of this.couplings) if (c.ind >= 0) this.tau[c.ind] += this.dCoupling(c, q) * qi[c.dep] * k2;
    const sc = d.subtree_com as Float64Array;
    this.com.set(sc[3], sc[5], -sc[4]).multiplyScalar(1);   // body 1 (the whole body), back to y-up (model space)
    mj.mj_rnePostConstraint(m, d);   // body interaction forces (cfrc_int), for joint loads
    this.passiveGen.fill(0);
    this.hooks.passive?.(this.passiveGen);
    this.ms.dyn += performance.now() - t1;
    // ---- 5. muscles
    const t2 = performance.now();
    this.shareMuscles();
    this.ms.so = performance.now() - t2;
  }

  /** Feet on the floor (or the image-measured lift when airborne). */
  private placeOnFloor(f: EngineFrame) {
    const { mj, m, d } = this, q = d.qpos as Float64Array, pt = new Float64Array(3);
    const low: Record<Side, number> = { R: Infinity, L: Infinity };
    for (const fp of this.footPts) { this.worldPoint(fp.body, fp.off, pt); low[fp.side] = Math.min(low[fp.side], pt[2]); }
    let dz = -Math.min(low.R, low.L);
    if (this.needStand) { this.standPelvisZ = q[2] + dz; this.needStand = false; }
    else if (this.calibrated && f.lift !== null && f.lift > 0.05) {
      const fromLift = this.standPelvisZ + f.lift / this.k;
      if (fromLift > q[2] + dz + 0.05) dz = fromLift - q[2];
    }
    q[2] += dz;
    for (const s of ['R', 'L'] as Side[]) this.grf[s].contact = low[s] + dz < 0.06;
    mj.mj_kinematics(m, d);
  }
  private needStand = false;

  /**
   * A held still pose (tests, what-if): qpos as given (couplings and limits applied), feet on the floor,
   * zero velocity and acceleration, then inverse dynamics and muscles.
   */
  staticPose(qpos: Float64Array) {
    const { mj, m, d } = this, q = d.qpos as Float64Array;
    q.set(qpos); this.applyCouplings(q); this.clampLimits(q); mj.mj_kinematics(m, d);
    this.placeOnFloor({ world: [], visibility: [], lift: null, t: 0 });
    this.qvel.fill(0); this.qacc.fill(0);
    this.ms.dyn = 0;
    this.solveLoads();
  }
  /** The model's neutral pose (qpos). */
  neutral() { return Float64Array.from(this.q0); }
  /** qpos index of a joint by name. */
  qIndex(name: string) { const j = this.jointName.indexOf(name); if (j < 0) throw new Error(`joint ${name} missing`); return (this.m.jnt_qposadr as Int32Array)[j]; }
  /** dof index of a joint by name. */
  dIndex(name: string) { const j = this.jointName.indexOf(name); if (j < 0) throw new Error(`joint ${name} missing`); return (this.m.jnt_dofadr as Int32Array)[j]; }
  body(name: string) { return this.bodyId(name); }
  /** Coupling slope d(dep)/d(ind) at the current pose for a dependent dof, or 0. */
  couplingSlope(dep: number) { const c = this.couplings.find((x) => x.dep === dep); return c && c.ind >= 0 ? this.dCoupling(c, this.d.qpos as Float64Array) : 0; }

  /** Freeze the landmark scale and record the standing pelvis height (stand tall for this). */
  calibrate() { this.calibrated = true; this.needStand = true; }
  reset() { this.calibrated = false; this.scaleSamples = []; this.qHist.length = 0; this.vFit.reset(); this.pAcc.fill(0); this.qvel.fill(0); this.qacc.fill(0); this.lastT = -1; }

  private groundForce(qi: Float64Array) {
    const { mj, m } = this, d = this.d, xp = d.xpos as Float64Array, xm = d.xmat as Float64Array, k = this.k;
    const F = new THREE.Vector3(qi[0], qi[1], qi[2]);                 // world (model space), what the ground must supply
    const R = xm.subarray(9, 18);                                       // the root body ("Full Body", id 1)
    const Ml = [qi[3], qi[4], qi[5]];
    const M = new THREE.Vector3(R[0] * Ml[0] + R[1] * Ml[1] + R[2] * Ml[2], R[3] * Ml[0] + R[4] * Ml[1] + R[5] * Ml[2], R[6] * Ml[0] + R[7] * Ml[1] + R[8] * Ml[2]);
    const o = new THREE.Vector3(xp[3], xp[4], xp[5]);
    const cR = this.grf.R.contact, cL = this.grf.L.contact;
    if (!cR && !cL) F.set(0, 0, 0);
    F.z = Math.max(F.z, 0);
    // centre of pressure on the floor (z = 0): M = (cop - o) x F + free moment about z
    const cop = new THREE.Vector3(o.x, o.y, 0);
    if (F.z > 1e-3) { const rz = -o.z; cop.x = o.x + (rz * F.x - M.y) / F.z; cop.y = o.y + (M.x + rz * F.y) / F.z; }
    // share between the feet by where the centre of mass sits between them (smoothed)
    const foot = (s: Side) => { const a = new Float64Array(3), b = new Float64Array(3); this.worldPoint(this.footPts[s === 'R' ? 0 : 2].body, this.footPts[s === 'R' ? 0 : 2].off, a); this.worldPoint(this.footPts[s === 'R' ? 1 : 3].body, this.footPts[s === 'R' ? 1 : 3].off, b); return [new THREE.Vector3(a[0], a[1], 0), new THREE.Vector3(b[0], b[1], 0)]; };
    const fr = foot('R'), fl = foot('L');
    const sc = d.subtree_com as Float64Array, com = new THREE.Vector3(sc[3], sc[4], 0);
    let wR = cR ? 1 : 0;
    if (cR && cL) {
      const mR = fr[0].clone().add(fr[1]).multiplyScalar(0.5), mL = fl[0].clone().add(fl[1]).multiplyScalar(0.5), dv = mR.clone().sub(mL);
      const target = THREE.MathUtils.clamp(com.clone().sub(mL).dot(dv) / Math.max(dv.lengthSq(), 1e-6), 0, 1);
      if (!this.holdShare) this.share += (target - this.share) * 0.25;
      wR = this.fixedShare ?? this.share;
    }
    for (const s of ['R', 'L'] as Side[]) {
      const w = s === 'R' ? wR : 1 - wR, Fs = F.clone().multiplyScalar(w), [h, t] = s === 'R' ? fr : fl;
      const dv = t.clone().sub(h), u = THREE.MathUtils.clamp(cop.clone().sub(h).dot(dv) / Math.max(dv.lengthSq(), 1e-6), 0.03, 0.97);
      const p = h.clone().addScaledVector(dv, u);
      // remove this foot's ground force from the generalised forces: qfrc -= J(p)' F
      mj.mj_jac(m, d, this.jp, this.jr, [p.x, p.y, p.z], this.calcn[s]);
      const J = this.jp.GetView() as Float64Array;
      for (let v = 0; v < this.nv; v++) qi[v] -= J[v] * Fs.x + J[this.nv + v] * Fs.y + J[2 * this.nv + v] * Fs.z;
      // report in the person's units and the page's frame (y-up)
      this.grf[s].F.set(Fs.x, Fs.z, -Fs.y).multiplyScalar(k);
      this.grf[s].cop.set(p.x, 0, -p.y);
    }
  }

  // ---------------------------------------------------------------- 5. static optimisation
  private shareMuscles() {
    const m = this.m, d = this.d, nu = this.nu, S = this.unfold.size ? [...this.soDofs, ...this.unfold] : this.soDofs, nd = S.length;
    const col = new Int32Array(this.nv).fill(-1); S.forEach((v, i) => (col[v] = i));
    const q = d.qpos as Float64Array;
    const dydx = new Map<number, { ind: number; f: number }>();
    for (const c of this.couplings) if (c.ind >= 0 && !this.unfold.has(c.dep) && !this.lockDeps.has(c.dep)) dydx.set(c.dep, { ind: c.ind, f: this.dCoupling(c, q) });
    const mom = d.actuator_moment as Float64Array, rn = d.moment_rownnz as Int32Array, ra = d.moment_rowadr as Int32Array, ci = d.moment_colind as Int32Array;
    const len = d.actuator_length as Float64Array, lr = m.actuator_lengthrange as Float64Array, gp = m.actuator_gainprm as Float64Array, NG = gp.length / nu;
    const k = this.k;
    // per muscle: effective moment arms on the independent dofs (person's units: x k), capacity and passive force
    const arms: { idx: Int32Array; val: Float64Array }[] = [], cap = new Float64Array(nu), capS = new Float64Array(nu), target = new Float64Array(nd);
    if (!this.unfold.size) for (let j = 0; j < nd; j++) target[j] = this.tau[S[j]] - this.passiveGen[S[j]];
    else {
      for (let j = 0; j < nd; j++) target[j] = this.tauRaw[S[j]] - this.passiveGen[S[j]];
      for (const [dep, { ind, f }] of dydx) if (col[ind] >= 0) target[col[ind]] += f * this.tauRaw[dep];
    }
    for (let i = 0; i < nu; i++) {
      const acc = new Map<number, number>();
      for (let p = ra[i]; p < ra[i] + rn[i]; p++) {
        let v = ci[p], val = -mom[p] * k;                    // muscles pull: force = -F along the length gradient
        const dep = dydx.get(v); if (dep) { val *= dep.f; v = dep.ind; }
        const c = col[v]; if (c >= 0) acc.set(c, (acc.get(c) ?? 0) + val);
      }
      arms.push({ idx: Int32Array.from(acc.keys()), val: Float64Array.from(acc.values()) });
      const P = gp.subarray(i * NG, i * NG + 10);
      const L0 = (lr[2 * i + 1] - lr[2 * i]) / (P[1] - P[0]), L = P[0] + (len[i] - lr[2 * i]) / L0;
      const F0 = P[2] * this.strength;
      cap[i] = F0 * gainLength(L, P[4], P[5]);
      const fl = this.actFloor ? this.actFloor[i] : 0;
      if (fl > 0) {   // a muscle held at its floor activation: that force is given, the sharing works on the rest
        const ff = cap[i] * fl;
        for (let a = 0; a < arms[i].idx.length; a++) target[arms[i].idx[a]] -= arms[i].val[a] * ff;
        capS[i] = cap[i] * (1 - fl);
      } else capS[i] = cap[i];
      if (this.includePassive) {
        const fp = F0 * passive(L, P[5], P[7]);
        for (let a = 0; a < arms[i].idx.length; a++) target[arms[i].idx[a]] -= arms[i].val[a] * fp;   // passive force helps (or hinders)
      }
    }
    // active-set dual solve of min sum a^2 + sum (res/sigma)^2, 0 <= a <= 1
    const sig = S.map((v) => this.sigmaOverride.get(v) ?? sigmaFor(this.dofName[v]));
    const K = new Float64Array(nd * nd), rhs = new Float64Array(nd), y = new Float64Array(nd), a = new Float64Array(nu), state = new Int8Array(nu);
    for (let it = 0; it < 16; it++) {
      K.fill(0);
      for (let j = 0; j < nd; j++) { K[j * nd + j] = sig[j] * sig[j]; rhs[j] = target[j]; }
      for (let i = 0; i < nu; i++) {
        const A = arms[i], c = capS[i];
        if (state[i] === 1) { for (let p = 0; p < A.idx.length; p++) rhs[A.idx[p]] -= A.val[p] * c; continue; }
        if (state[i] === -1 || c <= 0) continue;
        for (let p = 0; p < A.idx.length; p++) { const vp = A.val[p] * c; for (let r = 0; r < A.idx.length; r++) K[A.idx[p] * nd + A.idx[r]] += vp * A.val[r] * c; }
      }
      solveSPD(K, rhs, y, nd);
      let changed = false;
      for (let i = 0; i < nu; i++) {
        if (state[i] !== 0) { a[i] = state[i] === 1 ? 1 : 0; continue; }
        const A = arms[i]; let v = 0;
        for (let p = 0; p < A.idx.length; p++) v += A.val[p] * capS[i] * y[A.idx[p]];
        a[i] = v;
        if (v < 0) { state[i] = -1; changed = true; } else if (v > 1) { state[i] = 1; changed = true; }
      }
      if (!changed) break;
    }
    let cost = 0;
    const produced = new Float64Array(nd);
    for (let i = 0; i < nu; i++) {
      const fl = this.actFloor ? this.actFloor[i] : 0, v = fl + Math.min(Math.max(a[i], 0), 1) * (1 - fl);
      this.act[i] = v; this.force[i] = v * cap[i]; cost += v * v;
      const A = arms[i]; for (let p = 0; p < A.idx.length; p++) produced[A.idx[p]] += A.val[p] * cap[i] * v;
    }
    this.residual.fill(0);
    for (let j = 0; j < nd; j++) { this.residual[S[j]] = target[j] - produced[j]; cost += (this.residual[S[j]] / sig[j]) ** 2; }
    this.soCost = cost;
  }

  /** Joint angle (degrees) by joint name. */
  angle(name: string) { const j = this.jointName.indexOf(name); return j < 0 ? NaN : (this.d.qpos as Float64Array)[(this.m.jnt_qposadr as Int32Array)[j]] * DEG; }
  /** Net joint torque (N m, person's units) by joint name, folded onto the independent motions. */
  torque(name: string) { const j = this.jointName.indexOf(name); return j < 0 ? NaN : this.tau[(this.m.jnt_dofadr as Int32Array)[j]]; }
}

// ---------------------------------------------------------------- MuJoCo's muscle curves (mju_muscleGain / mju_muscleBias)
export function gainLength(L: number, lmin: number, lmax: number) {
  if (L < lmin || L > lmax) return 0;
  const a = 0.5 * (lmin + 1), b = 0.5 * (1 + lmax);
  if (L <= a) { const x = (L - lmin) / Math.max(1e-15, a - lmin); return 0.5 * x * x; }
  if (L <= 1) { const x = (1 - L) / Math.max(1e-15, 1 - a); return 1 - 0.5 * x * x; }
  if (L <= b) { const x = (L - 1) / Math.max(1e-15, b - 1); return 1 - 0.5 * x * x; }
  const x = (lmax - L) / Math.max(1e-15, lmax - b); return 0.5 * x * x;
}
export function passive(L: number, lmax: number, fpmax: number) {
  const b = 0.5 * (1 + lmax);
  if (L <= 1) return 0;
  if (L <= b) { const x = (L - 1) / (b - 1); return 0.5 * fpmax * x * x; }
  const x = (L - b) / (b - 1); return fpmax * (0.5 + x);
}

// ---------------------------------------------------------------- small numerics
/** Solve the symmetric positive-definite system A x = b (Cholesky; A is overwritten). */
export function solveSPD(A: Float64Array, b: Float64Array, x: Float64Array, n: number) {
  for (let j = 0; j < n; j++) {
    let s = A[j * n + j];
    for (let k = 0; k < j; k++) s -= A[j * n + k] * A[j * n + k];
    const dj = Math.sqrt(Math.max(s, 1e-12));
    A[j * n + j] = dj;
    for (let i = j + 1; i < n; i++) {
      let t = A[i * n + j];
      for (let k = 0; k < j; k++) t -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = t / dj;
    }
  }
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= A[i * n + k] * x[k]; x[i] = s / A[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let k = i + 1; k < n; k++) s -= A[k * n + i] * x[k]; x[i] = s / A[i * n + i]; }
}

/** q (w,x,y,z at offset o) <- q * exp(w) with w in the body's local frame. */
function quatIntegrateLocal(q: Float64Array, o: number, w: number[]) {
  const ang = Math.hypot(w[0], w[1], w[2]);
  if (ang < 1e-12) return;
  const s = Math.sin(ang / 2) / ang, dw = Math.cos(ang / 2), dx = w[0] * s, dy = w[1] * s, dz = w[2] * s;
  const [qw, qx, qy, qz] = [q[o], q[o + 1], q[o + 2], q[o + 3]];
  const rw = qw * dw - qx * dx - qy * dy - qz * dz, rx = qw * dx + qx * dw + qy * dz - qz * dy, ry = qw * dy - qx * dz + qy * dw + qz * dx, rz = qw * dz + qx * dy - qy * dx + qz * dw;
  const n = Math.hypot(rw, rx, ry, rz);
  q[o] = rw / n; q[o + 1] = rx / n; q[o + 2] = ry / n; q[o + 3] = rz / n;
}

/** Rotation vector (local frame) taking quaternion a to b at offset o: log(a^-1 b) * 2. */
function quatDiffLocal(a: Float64Array, b: Float64Array, o: number) {
  const aw = a[o], ax = -a[o + 1], ay = -a[o + 2], az = -a[o + 3], bw = b[o], bx = b[o + 1], by = b[o + 2], bz = b[o + 3];
  let w = aw * bw - ax * bx - ay * by - az * bz, x = aw * bx + ax * bw + ay * bz - az * by, y = aw * by - ax * bz + ay * bw + az * bx, z = aw * bz + ax * by - ay * bx + az * bw;
  if (w < 0) { w = -w; x = -x; y = -y; z = -z; }
  const sn = Math.hypot(x, y, z), ang = 2 * Math.atan2(sn, w);
  return sn < 1e-12 ? [0, 0, 0] : [(x / sn) * ang, (y / sn) * ang, (z / sn) * ang];
}
