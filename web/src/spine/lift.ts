import type { BandResult } from './band';

/**
 * Lift Lab: finds lifts in the live signal, logs each with its peak loads, and compares two.
 *
 * A lift is one cycle of the hands going from carrying height down to the load and back up. Hand height is measured
 * from the model's hands (the box is held in them), carrying height h0 is the median hand height while standing
 * fairly upright. A cycle starts when the hands drop under START_FRAC of h0 and ends when they come back above it;
 * it counts as a lift if they went under MIN_FRAC of h0 and it lasted at least 1 s. The technique is read at the
 * lowest hand position: knees bent 70 degrees or more = squat, 45 or less = stoop, between = mixed.
 */
export const START_FRAC = 0.88, MIN_FRAC = 0.65;
export const NIOSH_AL = 3400;

export interface LiftSample { t: number; hand: number; knee: number; trunk: number; lumbar: number; c: number; shear: number; moment: number }
export interface Lift {
  id: number; kind: 'squat' | 'stoop' | 'mixed'; kg: number; dur: number; at: number;
  peakC: number; lo: number; hi: number; peakShear: number; peakMoment: number; secAbove: number;
  peakTrunk: number; peakLumbar: number; kneeBottom: number;
  /** L5/S1 compression in each uncertainty scenario at the peak (plus 'nominal'), N */
  runs: Record<string, number>;
  /** compression against progress through the lift: 61 points, 0..100 % */
  curve: number[];
}

export class LiftLog {
  lifts: Lift[] = [];
  heightScale = 1;
  private h0 = NaN;
  private recent: number[] = [];
  private cur: LiftSample[] = [];
  private inLift = false;
  private peak = { c: 0, band: null as BandResult | null, at: -1e9 };
  /** Called with the new lift when one finishes. */
  onLift: (l: Lift) => void = () => {};
  reset() { this.cur = []; this.inLift = false; this.recent = []; this.h0 = NaN; this.peak = { c: 0, band: null, at: -1e9 }; }
  clear() { this.lifts = []; this.reset(); }

  /** Carrying height now (m): the median of recent upright hand heights. */
  get carry() { return Number.isFinite(this.h0) ? this.h0 : 0.8 * this.heightScale; }

  /** One engine step. `band(force)` returns the current band, computing it if forced or due. */
  update(s: LiftSample, kg: number, band: (force: boolean) => BandResult | null) {
    if (Math.abs(s.trunk) < 12 && s.hand > 0.3 * this.heightScale) {
      this.recent.push(s.hand); if (this.recent.length > 120) this.recent.shift();
      if (this.recent.length >= 20) { const a = [...this.recent].sort((x, y) => x - y); this.h0 = a[a.length >> 1]; }
    }
    const h0 = this.carry;
    if (!this.inLift) {
      if (s.hand < START_FRAC * h0 && s.t > 0) { this.inLift = true; this.cur = [s]; this.peak = { c: s.c, band: null, at: -1e9 }; }
      return;
    }
    this.cur.push(s);
    if (s.c > this.peak.c * 1.02 && s.t - this.peak.at > 0.12) { this.peak = { c: s.c, band: band(true), at: s.t }; }
    else if (s.c > this.peak.c) this.peak.c = s.c;
    if (s.hand > START_FRAC * h0 && s.t - this.cur[0].t > 0.3) this.finish(kg, h0, band);
    else if (s.t - this.cur[0].t > 20) { this.inLift = false; this.cur = []; }   // stuck low: not a lift
  }

  private finish(kg: number, h0: number, band: (force: boolean) => BandResult | null) {
    this.inLift = false;
    const c = this.cur; this.cur = [];
    const dur = c[c.length - 1].t - c[0].t;
    const low = c.reduce((a, b) => (b.hand < a.hand ? b : a));
    if (dur < 1 || low.hand > MIN_FRAC * h0) return;
    let pk = c[0], above = 0;
    for (let i = 0; i < c.length; i++) {
      if (c[i].c > pk.c) pk = c[i];
      if (c[i].c > NIOSH_AL && i > 0) above += c[i].t - c[i - 1].t;
    }
    const b = this.peak.band ?? band(true);
    const rel = (v: number) => (b && b.l5c.nominal > 0 ? v / b.l5c.nominal : 1);
    const runs: Record<string, number> = { nominal: pk.c };
    if (b) for (const [k, v] of Object.entries(b.runs)) runs[k] = pk.c * rel(v);
    const curve: number[] = [];
    for (let i = 0; i <= 60; i++) {
      const tt = c[0].t + (dur * i) / 60; let j = 0; while (j < c.length - 1 && c[j + 1].t < tt) j++;
      const a = c[j], z = c[Math.min(j + 1, c.length - 1)], f = z.t > a.t ? (tt - a.t) / (z.t - a.t) : 0;
      curve.push(a.c + (z.c - a.c) * Math.min(Math.max(f, 0), 1));
    }
    const kind = low.knee >= 70 ? 'squat' : low.knee <= 45 ? 'stoop' : 'mixed';
    const lift: Lift = {
      id: (this.lifts[this.lifts.length - 1]?.id ?? 0) + 1, kind, kg, dur, at: c[0].t, peakC: pk.c,
      lo: b ? pk.c * rel(b.l5c.lo) : pk.c, hi: b ? pk.c * rel(b.l5c.hi) : pk.c,
      peakShear: Math.max(...c.map((x) => x.shear)), peakMoment: Math.max(...c.map((x) => x.moment)), secAbove: above,
      peakTrunk: Math.max(...c.map((x) => x.trunk)), peakLumbar: Math.max(...c.map((x) => x.lumbar)), kneeBottom: low.knee, runs, curve,
    };
    this.lifts.push(lift); this.onLift(lift);
  }
}

/** Ratio of two lifts' peak compression (b over a): the central value and its spread over the uncertainty scenarios. */
export function compareLifts(a: Lift, b: Lift) {
  const r = [b.peakC / a.peakC];
  for (const k of Object.keys(a.runs)) if (k in b.runs && a.runs[k] > 0) r.push(b.runs[k] / a.runs[k]);
  return { ratio: b.peakC / a.peakC, lo: Math.min(...r), hi: Math.max(...r), scenarios: r.length - 1 };
}

export function liftsCsv(lifts: Lift[]) {
  const head = 'lift,technique,box_kg,duration_s,peak_L5S1_compression_N,range_low_N,range_high_N,peak_L5S1_shear_N,peak_L5S1_moment_Nm,seconds_above_3400N,peak_trunk_lean_deg,peak_lumbar_flexion_deg,knee_flexion_at_bottom_deg';
  const rows = lifts.map((l) => [l.id, l.kind, l.kg, l.dur.toFixed(2), l.peakC.toFixed(0), l.lo.toFixed(0), l.hi.toFixed(0), l.peakShear.toFixed(0), l.peakMoment.toFixed(1), l.secAbove.toFixed(2), l.peakTrunk.toFixed(0), l.peakLumbar.toFixed(0), l.kneeBottom.toFixed(0)].join(','));
  return [head, ...rows].join('\n') + '\n';
}
