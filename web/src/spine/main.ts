// KINEMA Spine: the full-body twin plus live lower-back disc loads (docs/SPINE_ARCHITECTURE.md).
import './spine.css';
import * as THREE from 'three';
import { runFullBody, type FullBodyContext } from '../fullbody/app';
import { prettyName } from '../fullbody/regions';
import { SpineLoads, type LevelLoad } from './loads';
import { Band, type BandResult, type Metric } from './band';
import { LiftLog, NIOSH_AL, compareLifts, liftsCsv, type Lift } from './lift';
import { spineSelfTest } from './selftest';
import { AnatomyView, fullBodySource, type AnatomyLook } from './anatomy';
import { anatomyChecks } from './anatomy_check';

/** NIOSH compression reference lines (N): action limit and maximum permissible limit. */
const NIOSH_MPL = 6400;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const nf = (v: number) => Math.round(v).toLocaleString('en-US');

let spine: SpineLoads, band: Band, anatomy: AnatomyView | null = null;
const log = new LiftLog();
const picked: number[] = [];   // lift ids chosen for comparison: [reference, other]
const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.009, 32), new THREE.MeshBasicMaterial({ color: 0x7fd6a0, transparent: true, opacity: 0.92 }));
disc.matrixAutoUpdate = false;
const shown = new Map<string, number>();
const ease = (key: string, v: number, k = 0.35) => { const p = shown.get(key); const s = p === undefined || !Number.isFinite(p) ? v : p + (v - p) * k; shown.set(key, s); return s; };
const loadColor = (n: number) => new THREE.Color().setHSL(THREE.MathUtils.clamp(0.36 - 0.36 * (n / NIOSH_AL), 0, 0.36), 0.75, 0.55);
const BAND_EVERY_S = 0.3, BAND_MIN_GAP_S = 0.12;

/** The band, recomputed when due (live display) or when forced (a lift's peak), never more often than the minimum gap. */
function getBand(force: boolean, now: number): BandResult | null {
  const last = band.last;
  if (last && now - last.t < (force ? BAND_MIN_GAP_S : BAND_EVERY_S)) return last;
  return band.compute(now);
}

/** The anatomical muscles, bones and discs (M3); until they arrive the full-body tubes stand in. */
function loadAnatomy(ctx: FullBodyContext) {
  const lod = matchMedia('(max-width: 900px), (pointer: coarse)').matches ? 1 : 0;
  const a = new AnatomyView(fullBodySource(ctx.engine));
  ctx.view.group.add(a.group);
  a.load(import.meta.env.BASE_URL, lod).then(() => {
    anatomy = a;
    disc.visible = false;
    ctx.view.tubesOff = true;
    for (const b of a.boneBodies) ctx.view.hiddenBodies.add(b);
    ctx.view.setLook(ctx.view.look);
    a.setLook(ctx.view.look as AnatomyLook);
    a.update(ctx.engine.act);
  }).catch((err) => { console.error(err); ctx.toast('Anatomy could not load; showing the simple muscle view.'); ctx.view.group.remove(a.group); });
  document.querySelectorAll<HTMLButtonElement>('#look button').forEach((b) => b.addEventListener('click', () => anatomy?.setLook(b.dataset.look as AnatomyLook)));
  (window as unknown as { __anatomy: () => AnatomyView | null }).__anatomy = () => anatomy;
}

runFullBody({
  setup(ctx) {
    const e = ctx.engine;
    spine = new SpineLoads(e);
    spine.install();
    band = new Band(spine);
    ctx.view.group.add(disc);
    // the lift detector restarts with the engine (source change, calibration), its log stays
    const reset = e.reset.bind(e);
    e.reset = () => { reset(); log.reset(); band.last = null; };
    const saved = (() => { try { return JSON.parse(localStorage.getItem('kinema-spine') ?? '{}'); } catch { return {}; } })();
    e.setHeldLoad(Number(saved.kg) || 0, saved.hands === 'R' || saved.hands === 'L' ? saved.hands : 'both');
    log.onLift = () => renderLifts(ctx);
    // the lift demos carry a box: give them one if none is set
    document.querySelectorAll<HTMLButtonElement>('#move button[data-move^="lift"]').forEach((b) => b.addEventListener('click', () => {
      if (e.heldKg <= 0) { setHeld(ctx, 10, e.heldHands); ctx.toast('A 10 kg box is set for this demo. Change it in the Spine tab.'); }
    }));
    buildSpinePane(ctx);
    buildLiftsPane(ctx);
    loadAnatomy(ctx);
  },
  frame(ctx) {
    const e = ctx.engine, now = performance.now() / 1000;
    const o = spine.compute();
    // the L5/S1 disc: at the joint centre, in the L5 frame (its y axis along the spine), coloured by compression
    const b = spine.levels[0].body, xp = e.d.xpos as Float64Array, R = (e.d.xmat as Float64Array).subarray(9 * b, 9 * b + 9);
    disc.matrix.set(R[0], R[1], R[2], xp[3 * b], R[3], R[4], R[5], xp[3 * b + 1], R[6], R[7], R[8], xp[3 * b + 2], 0, 0, 0, 1);
    (disc.material as THREE.MeshBasicMaterial).color.copy(loadColor(o[0].compression));
    if (anatomy?.ready) { anatomy.update(e.act); anatomy.setDiscLoads({ 'L5-S1': o[0].compression, 'L4-L5': o[1].compression }); }
    // lifts
    log.heightScale = e.heightM / 1.75;
    const hand = (['R', 'L'] as const).reduce((a, s) => a + e.gripWorld(s)[2], 0) / 2 * e.k;
    log.update({ t: now, hand, knee: (e.angle('knee_angle_r') + e.angle('knee_angle_l')) / 2, trunk: spine.trunkDeg, lumbar: spine.lumbarDeg, c: o[0].compression, shear: o[0].shearAP, moment: o[0].moment },
      e.heldKg, (force) => getBand(force, now));
    // keep the live range fresh (it also leaves the engine on the nominal solution each time)
    if (ctx.engine.calibrated || ctx.source() === 'demo') getBand(false, now);
  },
  ui(ctx) { renderPane(ctx); },
});

function setHeld(ctx: FullBodyContext, kg: number, hands: 'both' | 'R' | 'L') {
  ctx.engine.setHeldLoad(kg, hands);
  localStorage.setItem('kinema-spine', JSON.stringify({ kg, hands }));
  ($('sp-kg') as HTMLInputElement).value = String(kg);
  band.last = null;
}

function buildSpinePane(ctx: FullBodyContext) {
  const e = ctx.engine, alPct = (100 * NIOSH_AL / NIOSH_MPL).toFixed(1);
  $('tab-spine').innerHTML = `
    <div class="sp-hero">
      <div class="sp-k">L5/S1 compression</div>
      <div class="sp-big"><b id="sp-c">–</b><span>N</span><em id="sp-bw">– × body weight</em></div>
      <div class="sp-range" id="sp-range">range –</div>
      <div class="sp-gauge"><u id="sp-band"></u><i id="sp-fill"></i><span class="al" style="left:${alPct}%" title="NIOSH action limit 3,400 N"></span></div>
      <div class="sp-scale"><span>0</span><span style="left:${alPct}%">3,400 N action limit</span><span class="r">6,400 N</span></div>
    </div>
    <div class="fb-group">Disc loads</div>
    <div class="fb-row sp-row"><span>L5/S1 shear<small>anterior +</small></span><b id="sp-s5"></b></div>
    <div class="fb-row sp-row"><span>L4/L5 compression</span><b id="sp-c4"></b></div>
    <div class="fb-row sp-row"><span>L4/L5 shear<small>anterior +</small></span><b id="sp-s4"></b></div>
    <div class="fb-group">What moves the L5/S1 number</div>
    <div id="sp-factors" class="sp-factors"></div>
    <div class="fb-group">What holds the trunk up at L5/S1</div>
    <div class="sp-split"><i class="mu" id="sp-mu"></i><i class="pa" id="sp-pa"></i><i class="re" id="sp-re"></i></div>
    <div class="sp-legend"><span><i class="mu"></i>muscles <b id="sp-mu-n"></b></span><span><i class="pa"></i>passive tissue <b id="sp-pa-n"></b></span><span><i class="re"></i>reserve <b id="sp-re-n"></b></span></div>
    <p class="sp-warn" id="sp-warn" hidden></p>
    <ol class="fb-top" id="sp-top"></ol>
    <div class="fb-group">Posture</div>
    <div class="fb-row sp-row"><span>Trunk lean<small>from the camera, vs standing</small></span><b id="sp-tr"></b></div>
    <div class="fb-row sp-row"><span>Lumbar flexion<small>L1–S1, estimated split</small></span><b id="sp-lf"></b></div>
    <div class="fb-group">Held load</div>
    <div class="sp-load">
      <label><input id="sp-kg" type="number" min="0" max="40" step="0.5" value="${e.heldKg}"> kg</label>
      <div class="seg" id="sp-hands">${(['both', 'R', 'L'] as const).map((h) => `<button data-h="${h}" aria-pressed="${e.heldHands === h}">${h === 'both' ? 'Both hands' : h === 'R' ? 'Right' : 'Left'}</button>`).join('')}</div>
    </div>
    <p class="fb-small sp-note">Entered by you: the camera cannot weigh what you hold.</p>
    <details class="sp-about"><summary>How this is estimated</summary>
      <p>Everything above the disc (trunk, head, arms, the held load) is weighed and its motion taken into account; then the force of every muscle crossing the disc (shared by least effort) and the passive tissue tension are added. Foot forces act below the disc and do not enter.</p>
      <p><b>The range</b> is a sensitivity range, not a confidence interval. The frame is re-solved with one input changed at a time: trunk angle ±5° (a placeholder for the camera's error until the pilot measures it), the lumbar-to-hip split at the ends of the reported range (23.9–60° lumbar in a forward bend, Esola et al. 1996), muscles braced at 10% of their strength (this only raises the load), and the held load ±10%. The effects are combined as root-sum-square. It does not cover model error, tracking dropouts, or backrest and arm support.</p>
      <p>The central value uses least-effort muscle sharing, which leaves out bracing and abdominal pressure and tends to under-estimate compression. The camera sees the shoulder-hip line, not the lumbar curve: the lumbar-hip split follows Esola et al. 1996 (41.6° lumbar of a 111° forward bend). Passive tissue: Watt et al. 2022 flexion stiffness, as a tension 5 cm behind the disc. When the model's back muscles are at capacity, the rest is carried by a reserve extensor 5 cm behind the disc. Assumes no backrest and no arm support. The NIOSH lines are context, not a verdict.</p>
      <p><b>The anatomy</b> (Z-Anatomy meshes, CC BY-SA 4.0) is fitted to the model's skeleton and moves along the model's own muscle paths: each muscle shortens, bulges and glows with the simulated activation. Muscles drawn without colour (trapezius, serratus, rhomboids, transversus abdominis and others) are not in the model: they carry no force here and only follow the bones. Only the L5/S1 and L4/L5 discs are coloured by computed load.</p>
      <p>Model estimate for research use; not a diagnostic measurement.</p>
    </details>
    <div class="fb-group">Self-test</div>
    <button class="pill" id="sp-check">Run spine self-test</button>
    <div id="sp-check-out"></div>`;
  const apply = () => {
    const kg = Math.max(0, Math.min(40, Number(($('sp-kg') as HTMLInputElement).value) || 0));
    const h = (document.querySelector('#sp-hands [aria-pressed="true"]') as HTMLElement | null)?.dataset.h as 'both' | 'R' | 'L' ?? 'both';
    setHeld(ctx, kg, h);
  };
  $('sp-kg').addEventListener('change', apply);
  document.querySelectorAll<HTMLButtonElement>('#sp-hands button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('#sp-hands button').forEach((o) => o.setAttribute('aria-pressed', String(o === b))); apply();
  }));
  $('sp-check').onclick = () => {
    if (ctx.source() === 'camera') { ctx.toast('Stop the camera first: the self-test uses the same model.'); return; }
    const rows = spineSelfTest(e, spine, ctx.twinMeta);
    if (anatomy?.ready) rows.push(...anatomyChecks(e, anatomy));
    band.last = null; log.clear(); renderLifts(ctx);
    $('sp-check-out').innerHTML = `<table class="sp-table">${rows.map((r) => `<tr class="${r.pass === null ? '' : r.pass ? 'ok' : 'bad'}"><td>${r.name}<small>${r.expect}</small></td><td>${r.value}</td><td>${r.pass === null ? '' : r.pass ? 'pass' : 'FAIL'}</td></tr>`).join('')}</table>`;
    (window as unknown as { __spinecheck: unknown }).__spinecheck = rows;
  };
}

function buildLiftsPane(ctx: FullBodyContext) {
  $('tab-lifts').innerHTML = `
    <p class="fb-small">Each time the hands go down to a load and come back up, that is one lift. Choose two to compare: the first you click is the reference.</p>
    <div class="sp-lifthead"><span id="lf-count">No lifts yet</span><span><button class="pill small" id="lf-csv" disabled>CSV</button> <button class="pill small" id="lf-clear" disabled>Clear</button></span></div>
    <ol class="sp-lifts" id="lf-list"></ol>
    <div id="lf-compare" hidden>
      <div class="fb-group">Compare</div>
      <div class="sp-ratio" id="lf-ratio"></div>
      <canvas id="lf-chart" width="600" height="240"></canvas>
      <div class="sp-legend" id="lf-key"></div>
    </div>
    <p class="fb-small sp-note">Try it: pick <b>Lift: squat</b> and <b>Lift: stoop</b> above (a 10 kg box). With a camera, hold a box and lift it from low down; the tool needs the whole body in view from the side.</p>`;
  $('lf-clear').onclick = () => { log.clear(); picked.length = 0; renderLifts(ctx); };
  $('lf-csv').onclick = () => {
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([liftsCsv(log.lifts)], { type: 'text/csv' }));
    a.download = 'kinema-lifts.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  };
  $('lf-list').addEventListener('click', (ev) => {
    const li = (ev.target as HTMLElement).closest<HTMLElement>('li[data-id]'); if (!li) return;
    const id = Number(li.dataset.id), i = picked.indexOf(id);
    if (i >= 0) picked.splice(i, 1); else { picked.push(id); if (picked.length > 2) picked.shift(); }
    renderLifts(ctx);
  });
  renderLifts(ctx);
}

const KIND_COLOR = { A: '#e07a5f', B: '#8fe3ff' };

function renderLifts(ctx: FullBodyContext) {
  void ctx;
  const L = log.lifts;
  for (let i = picked.length - 1; i >= 0; i--) if (!L.some((l) => l.id === picked[i])) picked.splice(i, 1);
  $('lf-count').textContent = L.length ? `${L.length} lift${L.length > 1 ? 's' : ''}` : 'No lifts yet';
  ($('lf-clear') as HTMLButtonElement).disabled = ($('lf-csv') as HTMLButtonElement).disabled = !L.length;
  $('lf-list').innerHTML = L.slice().reverse().map((l) => {
    const tag = picked[0] === l.id ? 'A' : picked[1] === l.id ? 'B' : '';
    return `<li data-id="${l.id}" class="${tag ? 'sel' : ''}"><i class="tag ${tag}">${tag}</i><span><b>#${l.id} ${l.kind}</b><small>${l.kg ? `${l.kg} kg` : 'no load'} · trunk ${l.peakTrunk.toFixed(0)}° · ${l.dur.toFixed(1)} s</small></span><em>${nf(l.peakC)} N<small>${nf(l.lo)}–${nf(l.hi)}</small></em></li>`;
  }).join('');
  const cmp = $('lf-compare');
  const a = L.find((l) => l.id === picked[0]), b = L.find((l) => l.id === picked[1]);
  cmp.hidden = !(a && b);
  if (!a || !b) return;
  const c = compareLifts(a, b);
  $('lf-ratio').innerHTML = `<b>${c.ratio >= 1 ? '' : ''}${c.ratio.toFixed(2)}×</b><span>Lift #${b.id} (${b.kind}) peaks at ${c.ratio >= 1 ? 'about ' + c.ratio.toFixed(2) + ' times' : c.ratio.toFixed(2) + ' of'} lift #${a.id} (${a.kind}) at L5/S1. Across ${c.scenarios} sensitivity scenarios the ratio stays between ${c.lo.toFixed(2)}× and ${c.hi.toFixed(2)}×.</span>`;
  $('lf-key').innerHTML = `<span><i style="background:${KIND_COLOR.A}"></i>#${a.id} ${a.kind} ${nf(a.peakC)} N</span><span><i style="background:${KIND_COLOR.B}"></i>#${b.id} ${b.kind} ${nf(b.peakC)} N</span>`;
  drawChart($('lf-chart') as HTMLCanvasElement, a, b);
}

function drawChart(cv: HTMLCanvasElement, a: Lift, b: Lift) {
  const g = cv.getContext('2d')!, W = cv.width, H = cv.height, padL = 44, padB = 22, padT = 8, padR = 8;
  const ymax = Math.max(NIOSH_AL * 1.15, a.hi, b.hi) * 1.05;
  const X = (i: number) => padL + (i / 60) * (W - padL - padR), Y = (v: number) => H - padB - (v / ymax) * (H - padB - padT);
  g.clearRect(0, 0, W, H);
  g.font = '12px "JetBrains Mono", monospace'; g.fillStyle = '#7d8a8e'; g.strokeStyle = 'rgba(214,222,226,.12)'; g.lineWidth = 1;
  for (let v = 0; v <= ymax; v += 1000) { g.beginPath(); g.moveTo(padL, Y(v)); g.lineTo(W - padR, Y(v)); g.stroke(); g.fillText(String(v), 4, Y(v) + 4); }
  g.strokeStyle = '#f0c674'; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(padL, Y(NIOSH_AL)); g.lineTo(W - padR, Y(NIOSH_AL)); g.stroke(); g.setLineDash([]);
  g.fillStyle = '#f0c674'; g.fillText('3,400 N', W - padR - 58, Y(NIOSH_AL) - 5);
  g.fillStyle = '#7d8a8e'; g.fillText('start', padL, H - 5); g.fillText('end of lift', W - padR - 76, H - 5);
  for (const [l, col] of [[a, KIND_COLOR.A], [b, KIND_COLOR.B]] as const) {
    g.strokeStyle = col; g.lineWidth = 2.4; g.beginPath();
    l.curve.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke();
    // range at the peak
    const pi = l.curve.indexOf(Math.max(...l.curve)); g.lineWidth = 3; g.globalAlpha = 0.55;
    g.beginPath(); g.moveTo(X(pi), Y(l.lo)); g.lineTo(X(pi), Y(l.hi)); g.stroke(); g.globalAlpha = 1;
  }
}

const range = (m: Metric | undefined, d = 0) => (m ? `${m.lo.toFixed(d)} to ${m.hi.toFixed(d)}` : '–');

function renderPane(ctx: FullBodyContext) {
  const e = ctx.engine, [l5, l4] = spine.out as [LevelLoad, LevelLoad], BW = e.massKg * 9.81, bd = band.last;
  const c = ease('c', l5.compression);
  $('sp-c').textContent = nf(c);
  $('sp-bw').textContent = `${(c / BW).toFixed(2)} × body weight`;
  const fill = $('sp-fill');
  fill.style.width = `${Math.min(100, Math.max(0, 100 * c / NIOSH_MPL))}%`;
  fill.style.background = `#${loadColor(c).getHexString()}`;
  if (bd) {
    // the band is computed a few times a second; carry its proportions onto the current frame's value
    const rel = (m: Metric, now: number) => (Math.abs(m.nominal) > 1 ? { lo: now * m.lo / m.nominal, hi: now * m.hi / m.nominal } : { lo: m.lo, hi: m.hi });
    // (about the smoothed values shown, so the shown value always sits inside its range)
    const s5 = ease('s5', l5.shearAP), c4 = ease('c4', l4.compression);
    const r5 = rel(bd.l5c, c), rs = rel(bd.l5s, s5), r4 = rel(bd.l4c, c4);
    const lo = Math.min(r5.lo, r5.hi), hi = Math.max(r5.lo, r5.hi);
    $('sp-range').textContent = `range ${nf(lo)}–${nf(hi)} N`;
    const bnd = $('sp-band'); bnd.style.left = `${Math.max(0, 100 * lo / NIOSH_MPL)}%`; bnd.style.width = `${Math.max(0.5, 100 * (hi - lo) / NIOSH_MPL)}%`;
    $('sp-s5').innerHTML = `${nf(s5)} N<small>${nf(Math.min(rs.lo, rs.hi))} to ${nf(Math.max(rs.lo, rs.hi))}</small>`;
    $('sp-c4').innerHTML = `${nf(c4)} N<small>${nf(Math.min(r4.lo, r4.hi))} to ${nf(Math.max(r4.lo, r4.hi))}</small>`;
    $('sp-factors').innerHTML = bd.factors.map((f) => `<div><span>${f.name}</span><b>${f.down < -0.5 ? '−' + nf(-f.down) : '0'}</b><b>${f.up > 0.5 ? '+' + nf(f.up) : '0'}</b></div>`).join('');
  }
  void range;
  $('sp-s4').textContent = `${nf(ease('s4', l4.shearAP))} N`;
  // moment split (extension side)
  const mu = Math.max(0, ease('mu', l5.momentMuscle)), pa = Math.max(0, ease('pa', l5.momentPassive)), re = Math.max(0, ease('re', l5.momentReserve)), tot = Math.max(mu + pa + re, 1e-6);
  $('sp-mu').style.width = `${100 * mu / tot}%`; $('sp-pa').style.width = `${100 * pa / tot}%`; $('sp-re').style.width = `${100 * re / tot}%`;
  $('sp-mu-n').textContent = `${mu.toFixed(0)} N·m`; $('sp-pa-n').textContent = `${pa.toFixed(0)} N·m`; $('sp-re-n').textContent = `${re.toFixed(0)} N·m`;
  const warn = $('sp-warn');
  warn.hidden = re < 5;
  if (re >= 5) warn.textContent = `The model's back muscles are at capacity: ${re.toFixed(0)} N·m is carried by a reserve extensor (adds ${nf(l5.fromReserve)} N of compression).`;
  $('sp-top').innerHTML = l5.muscles.slice(0, 5).filter((x) => x.along > 1).map((x) => `<li><span>${prettyName(e.actName[x.i])}<small>${e.actSide[x.i] === 'R' ? 'right' : 'left'}</small></span><i><b style="width:${Math.min(x.along / 400, 1) * 100}%"></b></i><em>${Math.round(x.along)} N</em></li>`).join('');
  $('sp-tr').textContent = Number.isFinite(spine.trunkDeg) ? `${ease('tr', spine.trunkDeg).toFixed(0)}°` : '–';
  $('sp-lf').textContent = `${ease('lf', spine.lumbarDeg).toFixed(0)}°`;
}
