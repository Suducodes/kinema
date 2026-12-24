import * as THREE from 'three';
import { SIDES, type SegPose, type Side } from './body';

/**
 * X-ray mirror fit: bends the twin onto the person in the image, limb by limb. Each joint has a displacement (where the
 * tracked joint is, minus where the twin's is, in the image plane). A segment moves by the displacement interpolated along
 * its bone, so both ends land on the tracked joints in any orientation, also when the limb points at the camera. That is an
 * affine map per segment, so bones and the four-bone muscle skin follow without knowing about it. Display only: joint
 * angles and forces never see it.
 */
export interface ImagePoint { x: number; y: number; v: number }

const MAX = 0.4;   // m: a larger jump is a tracking error, not a difference in build
const smooth = (e0: number, e1: number, x: number) => { const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1); return t * t * (3 - 2 * t); };
const mid = (a: THREE.Vector3, b: THREE.Vector3) => a.clone().add(b).multiplyScalar(0.5);

/** x' = x + d0 + sum of g_i (n_i . (x - p)): `terms` are [g, n] pairs. */
function affine(p: THREE.Vector3, d0: THREE.Vector3, terms: [THREE.Vector3, THREE.Vector3][]) {
  const m = [1, 0, 0, 0, 1, 0, 0, 0, 1], t = d0.clone();
  for (const [g, n] of terms) {
    const G = g.toArray(), N = n.toArray();
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) m[3 * i + j] += G[i] * N[j];
    t.addScaledVector(g, -n.dot(p));
  }
  return new THREE.Matrix4().set(m[0], m[1], m[2], t.x, m[3], m[4], m[5], t.y, m[6], m[7], m[8], t.z, 0, 0, 0, 1);
}

/** Bone from a to b whose ends move by da and db. */
export function boneWarp(a: THREE.Vector3, b: THREE.Vector3, da: THREE.Vector3, db: THREE.Vector3) {
  const ax = b.clone().sub(a);
  return affine(a, da, [[db.clone().sub(da), ax.multiplyScalar(1 / Math.max(ax.lengthSq(), 1e-6))]]);
}

/** Trunk part: moves along its long axis like a bone, and also takes the width of the line r-l. */
function trunkWarp(a: THREE.Vector3, b: THREE.Vector3, da: THREE.Vector3, db: THREE.Vector3, r: THREE.Vector3, l: THREE.Vector3, dr: THREE.Vector3, dl: THREE.Vector3) {
  const ax = b.clone().sub(a), n = ax.clone().multiplyScalar(1 / Math.max(ax.lengthSq(), 1e-6)), g = db.clone().sub(da);
  const lat = r.clone().sub(l), along = lat.dot(n);
  lat.addScaledVector(ax, -along);
  const gl = dr.clone().sub(dl).addScaledVector(g, -along);
  return affine(a, da, [[g, n], [gl, lat.multiplyScalar(1 / Math.max(lat.lengthSq(), 1e-3))]]);
}

/** Set every segment's warp. `j`: the twin's joints (unwarped); `lm`: the 33 pose landmarks in the twin's image plane (m). */
export function warpToImage(seg: Record<string, SegPose>, j: Record<string, THREE.Vector3>, lm: ImagePoint[]) {
  // a joint the camera sees badly moves with the joint above it
  const disp = (at: THREE.Vector3, i: number, parent: THREE.Vector3) =>
    parent.clone().lerp(new THREE.Vector3(lm[i].x - at.x, lm[i].y - at.y, 0).clampLength(0, MAX), smooth(0.3, 0.65, lm[i].v));
  const O = new THREE.Vector3(), R = (s: Side) => (s === 'R' ? 1 : 0);
  const sh = { R: disp(j.shoulder_R, 12, O), L: disp(j.shoulder_L, 11, O) }, dSh = mid(sh.R, sh.L);
  const hp = { R: disp(j.hip_R, 24, dSh), L: disp(j.hip_L, 23, dSh) }, dHp = mid(hp.R, hp.L);
  const cH = mid(j.hip_R, j.hip_L), cS = mid(j.shoulder_R, j.shoulder_L);
  const torso = trunkWarp(cH, cS, dHp, dSh, j.shoulder_R, j.shoulder_L, sh.R, sh.L);
  const set = (k: string, m: THREE.Matrix4) => { if (seg[k]) seg[k].warp = m; };
  set('torso', torso);
  set('pelvis', trunkWarp(cH, cS, dHp, dSh, j.hip_R, j.hip_L, hp.R, hp.L));
  const dNeck = j.neck.clone().applyMatrix4(torso).sub(j.neck);
  const ear = { x: (lm[7].x + lm[8].x) / 2, y: (lm[7].y + lm[8].y) / 2, v: Math.max(lm[7].v, lm[8].v) };
  const dHead = dNeck.clone().lerp(new THREE.Vector3(ear.x - j.headC.x, ear.y - j.headC.y, 0).clampLength(0, MAX), smooth(0.3, 0.65, ear.v));
  set('head', boneWarp(j.neck, j.headC, dNeck, dHead));
  for (const s of SIDES) {
    const r = R(s), knee = disp(j[`knee_${s}`], 25 + r, hp[s]), ank = disp(j[`ankle_${s}`], 27 + r, knee), toe = disp(j[`toe_${s}`], 31 + r, ank);
    const thigh = boneWarp(j[`hip_${s}`], j[`knee_${s}`], hp[s], knee);
    set(`femur_${s}`, thigh); set(`patella_${s}`, thigh);
    set(`tibia_${s}`, boneWarp(j[`knee_${s}`], j[`ankle_${s}`], knee, ank));
    set(`foot_${s}`, boneWarp(j[`ankle_${s}`], j[`toe_${s}`], ank, toe));
    const el = disp(j[`elbow_${s}`], 13 + r, sh[s]), wr = disp(j[`wrist_${s}`], 15 + r, el);
    set(`humerus_${s}`, boneWarp(j[`shoulder_${s}`], j[`elbow_${s}`], sh[s], el));
    const fore = boneWarp(j[`elbow_${s}`], j[`wrist_${s}`], el, wr);
    set(`forearm_${s}`, fore); set(`radius_${s}`, fore);
    // the hand and its fingers are carried by the wrist
    const hand = new THREE.Matrix4().makeTranslation(wr.x, wr.y, wr.z);
    for (const k of Object.keys(seg)) if (k.endsWith(`_${s}`) && !/^(femur|patella|tibia|foot|humerus|forearm|radius)_/.test(k)) seg[k].warp = hand;
  }
}

/** The person's outline in the image: 0-255, row by row from the top. */
export interface Mask { data: Uint8Array<ArrayBuffer>; w: number; h: number }
// joint, the joints before and after it along the limb, and the widest cut (m, clothes included) that can still be one limb
const CENTRED: [number, number, number | null, number][] = [0, 1].flatMap((r) => [[25 + r, 23 + r, 27 + r, 0.26], [27 + r, 25 + r, null, 0.2],
  [13 + r, 11 + r, 15 + r, 0.18], [15 + r, 13 + r, null, 0.14]] as [number, number, number | null, number][]);

/**
 * Landmarks wander sideways off the limb, above all in loose clothes. Cut the outline across the limb at each joint and move
 * the joint to the middle of the cut. A cut too wide to be one limb (folded arms, legs together) leaves the landmark alone.
 * `lm` in image fractions; the image is `vw` x `vh` pixels, `k` pixels per metre.
 */
export function centreOnOutline(lm: ImagePoint[], mask: Mask, vw: number, vh: number, k: number): ImagePoint[] {
  const inside = (x: number, y: number) => {
    const i = Math.floor((x / vw) * mask.w), j = Math.floor((y / vh) * mask.h);
    return i >= 0 && j >= 0 && i < mask.w && j < mask.h && mask.data[j * mask.w + i] > 127;
  };
  const out = lm.map((p) => ({ ...p })), step = Math.max(k * 0.005, 1);
  const unit = (a: number, b: number) => { const x = (lm[b].x - lm[a].x) * vw, y = (lm[b].y - lm[a].y) * vh, l = Math.hypot(x, y) || 1; return [x / l, y / l]; };
  for (const [i, before, after, widest] of CENTRED) {
    const u = unit(before, i), v = after === null ? u : unit(i, after), tx = u[0] + v[0], ty = u[1] + v[1], l = Math.hypot(tx, ty);
    if (l < 0.3) continue;   // folded back on itself: no direction to cut across
    const nx = -ty / l, ny = tx / l, x = lm[i].x * vw, y = lm[i].y * vh;
    const at = (s: number) => inside(x + nx * s, y + ny * s);
    let s0 = 0;   // the nearest point on the person, within 10 cm
    while (!at(s0) && !at(-s0) && s0 < 0.1 * k) s0 += step;
    if (!at(s0)) s0 = -s0;
    if (!at(s0)) continue;
    let a = s0, b = s0; const max = widest * k;
    while (b - a <= max && at(a - step)) a -= step;
    while (b - a <= max && at(b + step)) b += step;
    const w = 1 - smooth(0.7, 1, (b - a) / max), s = w * (a + b) / 2;
    out[i].x = (x + nx * s) / vw; out[i].y = (y + ny * s) / vh;
  }
  return out;
}
