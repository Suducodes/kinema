// The mirror warp must put the ends of every bone on the tracked joints, in any orientation. Run: npm run warp-test
import * as THREE from 'three';
import { boneWarp, centreOnOutline, warpToImage } from '../src/live/warp';
import type { SegPose } from '../src/live/body';

const V = (x: number, y: number, z = 0) => new THREE.Vector3(x, y, z);
const near = (a: THREE.Vector3, b: THREE.Vector3, what: string) => { if (!(a.distanceTo(b) < 1e-6)) throw new Error(`${what}: ${a.toArray()} is not ${b.toArray()}`); };
// a thigh pointing straight at the camera still reaches both joints
const a = V(0, 1, 0), b = V(0, 1, 0.4), da = V(0.05, 0.02), db = V(-0.1, 0.07), W = boneWarp(a, b, da, db);
near(a.clone().applyMatrix4(W), a.clone().add(da), 'near end'); near(b.clone().applyMatrix4(W), b.clone().add(db), 'far end');

const j: Record<string, THREE.Vector3> = { neck: V(0, 1.45), headC: V(0, 1.6, 0.02) };
const seg: Record<string, SegPose> = {};
const at: Record<string, [number, THREE.Vector3]> = {};
for (const [s, x, o] of [['R', -1, 1], ['L', 1, 0]] as const) {
  Object.assign(at, { [`shoulder_${s}`]: [11 + o, V(0.18 * x, 1.4)], [`elbow_${s}`]: [13 + o, V(0.3 * x, 1.15, 0.05)], [`wrist_${s}`]: [15 + o, V(0.32 * x, 1.1, 0.3)],
    [`hip_${s}`]: [23 + o, V(0.09 * x, 0.9)], [`knee_${s}`]: [25 + o, V(0.12 * x, 0.7, 0.35)], [`ankle_${s}`]: [27 + o, V(0.12 * x, 0.1, 0.1)], [`toe_${s}`]: [31 + o, V(0.14 * x, 0, 0.25)] });
  for (const k of ['femur', 'tibia', 'foot', 'humerus', 'forearm', 'hand', 'patella', 'radius']) seg[`${k}_${s}`] = { pos: V(0, 0), quat: new THREE.Quaternion(), scale: 1 };
}
for (const k of ['pelvis', 'torso', 'head']) seg[k] = { pos: V(0, 0), quat: new THREE.Quaternion(), scale: 1 };
const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 1.7, v: 1 }));
Object.entries(at).forEach(([k, [i, p]], n) => { j[k] = p; lm[i] = { x: p.x * 1.2 + 0.03 * Math.sin(n), y: p.y * 0.95 + 0.03 * Math.cos(n), v: 1 }; });
warpToImage(seg, j, lm);
const lands = (sg: string, k: string) => near(j[k].clone().applyMatrix4(seg[sg].warp!), V(lm[at[k][0]].x, lm[at[k][0]].y, j[k].z), `${sg} at ${k}`);
for (const s of ['R', 'L']) {
  for (const [sg, ks] of Object.entries({ femur: ['hip', 'knee'], tibia: ['knee', 'ankle'], foot: ['ankle', 'toe'], humerus: ['shoulder', 'elbow'], forearm: ['elbow', 'wrist'], hand: ['wrist'] }))
    for (const k of ks) lands(`${sg}_${s}`, `${k}_${s}`);
  lands('torso', `shoulder_${s}`); lands('pelvis', `hip_${s}`);
}
// unseen legs move with the hips instead of following guesses
for (const i of [25, 26, 27, 28, 31, 32]) lm[i] = { x: 9, y: 9, v: 0 };
warpToImage(seg, j, lm);
const hip = j.hip_R.clone().applyMatrix4(seg.pelvis.warp!).sub(j.hip_R);
near(j.ankle_R.clone().applyMatrix4(seg.tibia_R.warp!), j.ankle_R.clone().add(hip), 'unseen ankle');
// a knee and ankle beside a straight leg slide to its middle; with legs together (one wide cut) they stay
const W0 = 200, leg = (x0: number, x1: number) => { const d = new Uint8Array(W0 * W0); for (let y = 0; y < W0; y++) d.fill(255, y * W0 + x0, y * W0 + x1); return { data: d, w: W0, h: W0 }; };
const pose = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, v: 1 }));
pose[23] = { x: 0.5, y: 0.2, v: 1 }; pose[25] = { x: 0.44, y: 0.5, v: 1 }; pose[27] = { x: 0.5, y: 0.8, v: 1 };
const one = centreOnOutline(pose, leg(90, 110), W0, W0, 100), wide = centreOnOutline(pose, leg(60, 140), W0, W0, 100);
if (Math.abs(one[25].x - 0.5) > 0.01) throw new Error(`knee not centred: ${one[25].x}`);
if (wide[25].x !== 0.44) throw new Error(`knee moved in a merged outline: ${wide[25].x}`);
console.log('warp ok: every joint lands on its landmark');
