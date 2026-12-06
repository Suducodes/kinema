/**
 * Passive lumbar flexion moment (ligaments, discs, fascia, passive muscle): the model has no spine stiffness.
 *
 * Source: Watt AA, Callaway AJ, Williams JM. In vivo through-range passive stiffness of the lumbar spine: a
 * meta-analysis of measurements and methods. Med Biol Eng Comput 2022;60(8):2133-2157. Table 5, flexion:
 * weighted mean stiffness per quartile of the range, 0.34, 0.65, 1.28, 2.36 N m/deg.
 *
 * Assumptions (stated in the UI): the quartiles span 0 to `maxDeg` of lumbar flexion (default: the lumbar
 * flexion of a full forward bend under the lumbopelvic rhythm); past it the last quartile's stiffness
 * continues; extension, lateral bending and axial rotation carry no passive moment here.
 */
export const QUARTILE_STIFFNESS = [0.34, 0.65, 1.28, 2.36] as const;   // N m / deg

/** Passive extension moment (N m, >= 0) resisting lumbar flexion `flexDeg` (L1-S1, forward +). */
export function passiveFlexionMoment(flexDeg: number, maxDeg: number) {
  if (!(flexDeg > 0)) return 0;
  const w = maxDeg / 4;
  let left = flexDeg, M = 0;
  for (let q = 0; q < 4 && left > 0; q++) {
    const span = q < 3 ? Math.min(left, w) : left;
    M += span * QUARTILE_STIFFNESS[q]; left -= span;
  }
  return M;
}

/**
 * Lever arm (m) of the passive tissues' tension behind the disc centre. The passive moment is carried as a
 * tension along the spine at this distance, so it also compresses the disc (M / lever). Assumed: 5 cm.
 */
export const PASSIVE_LEVER_M = 0.05;
