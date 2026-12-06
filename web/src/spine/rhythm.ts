import * as THREE from 'three';

/**
 * Lumbopelvic rhythm: how forward trunk lean is shared between the lumbar spine and the hips (pelvis tilt).
 * One camera sees the shoulder-hip line but not the lumbar curve, so the split is a prior, not a measurement.
 *
 * Source: Esola MA, McClure PW, Fitzgerald GK, Siegler S. Analysis of lumbar spine and hip motion during
 * forward bending in subjects with and without a history of low back pain. Spine 1996;21(1):71-78.
 * Mean total forward bending 111 deg: 41.6 deg lumbar, 69.4 deg hips (all subjects); mean lumbar-to-hip
 * ratios in early, middle and late forward bending 1.9, 0.9, 0.4.
 *
 * Model (assumptions, stated in the UI): the three phases are equal thirds of the 111 deg bend; within each,
 * the lumbar share of trunk lean follows r / (1 + r), scaled by one factor so the totals are the paper's
 * (41.6 deg lumbar at 111 deg). Backward lean is lumbar extension at the early-phase share.
 */
export const TRUNK_FULL_DEG = 111;
export const LUMBAR_AT_FULL_DEG = 41.6;
export const RHYTHM_RATIOS = [1.9, 0.9, 0.4] as const;
const RAW = RHYTHM_RATIOS.map((r) => r / (1 + r));
const SHARE = RAW.map((s) => s * LUMBAR_AT_FULL_DEG / (RAW.reduce((a, b) => a + b, 0) * TRUNK_FULL_DEG / 3));

/** Lumbar flexion (deg, L1-S1, forward +) for a trunk inclination change (deg, forward +) from standing. */
export function lumbarFromTrunk(trunkDeg: number) {
  if (trunkDeg <= 0) return trunkDeg * SHARE[0];
  const third = TRUNK_FULL_DEG / 3;
  let left = trunkDeg, out = 0;
  for (let p = 0; p < 3 && left > 0; p++) {
    const span = p < 2 ? Math.min(left, third) : left;   // past full flexion the late share continues
    out += span * SHARE[p]; left -= span;
  }
  return out;
}

/** Lumbar flexion at a full forward bend under this rhythm (deg). */
export const LUMBAR_FULL_DEG = lumbarFromTrunk(TRUNK_FULL_DEG);

/**
 * Sagittal trunk inclination (deg, forward +) from MediaPipe world landmarks (y up, person facing +z,
 * right at -x): the hip-midpoint -> shoulder-midpoint line against vertical, in the body's sagittal plane.
 */
export function trunkInclination(lm: THREE.Vector3[]) {
  if (lm.length < 25) return NaN;
  const hip = lm[23].clone().add(lm[24]).multiplyScalar(0.5), sh = lm[11].clone().add(lm[12]).multiplyScalar(0.5);
  const up = sh.sub(hip).normalize();
  const lat = lm[24].clone().sub(lm[23]); lat.y = 0; lat.normalize();           // toward the person's right
  const fwd = new THREE.Vector3(0, 1, 0).cross(lat).normalize();                // the way the pelvis faces
  return Math.atan2(up.dot(fwd), up.y) * 180 / Math.PI;
}
