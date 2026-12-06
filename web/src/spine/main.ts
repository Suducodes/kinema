// KINEMA Spine: the full-body twin plus live lower-back disc loads (docs/SPINE_ARCHITECTURE.md).
import './spine.css';
import * as THREE from 'three';
import { runFullBody, type FullBodyContext } from '../fullbody/app';
import { prettyName } from '../fullbody/regions';
import { SpineLoads, type LevelLoad } from './loads';
import { spineSelfTest } from './selftest';

/** NIOSH compression reference lines (N): action limit and maximum permissible limit. */
const NIOSH_AL = 3400, NIOSH_MPL = 6400;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

let spine: SpineLoads;
const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.009, 32), new THREE.MeshBasicMaterial({ color: 0x7fd6a0, transparent: true, opacity: 0.92 }));
disc.matrixAutoUpdate = false;
const shown = new Map<string, number>();
const ease = (key: string, v: number, k = 0.35) => { const p = shown.get(key); const s = p === undefined || !Number.isFinite(p) ? v : p + (v - p) * k; shown.set(key, s); return s; };
const loadColor = (n: number) => new THREE.Color().setHSL(THREE.MathUtils.clamp(0.36 - 0.36 * (n / NIOSH_AL), 0, 0.36), 0.75, 0.55);

runFullBody({
  setup(ctx) {
    spine = new SpineLoads(ctx.engine);
    spine.install();
    ctx.view.group.add(disc);
    // held load, kept between visits
    const saved = (() => { try { return JSON.parse(localStorage.getItem('kinema-spine') ?? '{}'); } catch { return {}; } })();
    ctx.engine.setHeldLoad(Number(saved.kg) || 0, saved.hands === 'R' || saved.hands === 'L' ? saved.hands : 'both');
    buildPane(ctx);
  },
  frame(ctx) {
    spine.compute();
    // the L5/S1 disc: at the joint centre, in the L5 frame (its y axis along the spine), coloured by compression
    const e = ctx.engine, b = spine.levels[0].body, xp = e.d.xpos as Float64Array, R = (e.d.xmat as Float64Array).subarray(9 * b, 9 * b + 9);
    disc.matrix.set(R[0], R[1], R[2], xp[3 * b], R[3], R[4], R[5], xp[3 * b + 1], R[6], R[7], R[8], xp[3 * b + 2], 0, 0, 0, 1);
    (disc.material as THREE.MeshBasicMaterial).color.copy(loadColor(spine.out[0].compression));
  },
  ui(ctx) { renderPane(ctx); },
});

function buildPane(ctx: FullBodyContext) {
  const e = ctx.engine;
  $('tab-spine').innerHTML = `
    <div class="sp-hero">
      <div class="sp-k">L5/S1 compression</div>
      <div class="sp-big"><b id="sp-c">–</b><span>N</span><em id="sp-bw">– × body weight</em></div>
      <div class="sp-gauge"><i id="sp-fill"></i><span class="al" style="left:${(100 * NIOSH_AL / NIOSH_MPL).toFixed(1)}%" title="NIOSH action limit 3,400 N"></span></div>
      <div class="sp-scale"><span>0</span><span style="left:${(100 * NIOSH_AL / NIOSH_MPL).toFixed(1)}%">3,400 N action limit</span><span class="r">6,400 N</span></div>
    </div>
    <div class="fb-group">Disc loads</div>
    <div class="fb-row sp-row"><span>L5/S1 shear<small>anterior +</small></span><b id="sp-s5"></b></div>
    <div class="fb-row sp-row"><span>L4/L5 compression</span><b id="sp-c4"></b></div>
    <div class="fb-row sp-row"><span>L4/L5 shear<small>anterior +</small></span><b id="sp-s4"></b></div>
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
      <p><b>Central estimate only:</b> ranges arrive in the next update. Least-effort sharing leaves out bracing and intra-abdominal pressure, which tends to under-estimate compression. The camera sees the shoulder-hip line, not the lumbar curve: the split between lumbar spine and hips follows Esola et al. 1996 (41.6° lumbar of a 111° forward bend). Passive tissue: Watt et al. 2022 flexion stiffness, as a tension 5 cm behind the disc. When the model's back muscles are at capacity, the rest is carried by a reserve extensor 5 cm behind the disc. Assumes no backrest and no arm support. The NIOSH lines are context, not a verdict.</p>
      <p>Model estimate for research use; not a diagnostic measurement.</p>
    </details>
    <div class="fb-group">Self-test</div>
    <button class="pill" id="sp-check">Run spine self-test</button>
    <div id="sp-check-out"></div>`;
  const apply = () => {
    const kg = Math.max(0, Math.min(40, Number(($('sp-kg') as HTMLInputElement).value) || 0));
    const h = (document.querySelector('#sp-hands [aria-pressed="true"]') as HTMLElement | null)?.dataset.h as 'both' | 'R' | 'L' ?? 'both';
    e.setHeldLoad(kg, h);
    localStorage.setItem('kinema-spine', JSON.stringify({ kg, hands: h }));
  };
  $('sp-kg').addEventListener('change', apply);
  document.querySelectorAll<HTMLButtonElement>('#sp-hands button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('#sp-hands button').forEach((o) => o.setAttribute('aria-pressed', String(o === b))); apply();
  }));
  $('sp-check').onclick = () => {
    if (ctx.source() === 'camera') { ctx.toast('Stop the camera first: the self-test uses the same model.'); return; }
    const rows = spineSelfTest(e, spine, ctx.twinMeta);
    $('sp-check-out').innerHTML = `<table class="sp-table">${rows.map((r) => `<tr class="${r.pass === null ? '' : r.pass ? 'ok' : 'bad'}"><td>${r.name}<small>${r.expect}</small></td><td>${r.value}</td><td>${r.pass === null ? '' : r.pass ? 'pass' : 'FAIL'}</td></tr>`).join('')}</table>`;
    (window as unknown as { __spinecheck: unknown }).__spinecheck = rows;
  };
}

function renderPane(ctx: FullBodyContext) {
  const e = ctx.engine, [l5, l4] = spine.out as [LevelLoad, LevelLoad], BW = e.massKg * 9.81;
  const c = ease('c', l5.compression);
  $('sp-c').textContent = Math.round(c).toLocaleString();
  $('sp-bw').textContent = `${(c / BW).toFixed(2)} × body weight`;
  const fill = $('sp-fill');
  fill.style.width = `${Math.min(100, Math.max(0, 100 * c / NIOSH_MPL))}%`;
  fill.style.background = `#${loadColor(c).getHexString()}`;
  $('sp-s5').textContent = `${Math.round(ease('s5', l5.shearAP))} N`;
  $('sp-c4').textContent = `${Math.round(ease('c4', l4.compression))} N`;
  $('sp-s4').textContent = `${Math.round(ease('s4', l4.shearAP))} N`;
  // moment split (extension side)
  const mu = Math.max(0, ease('mu', l5.momentMuscle)), pa = Math.max(0, ease('pa', l5.momentPassive)), re = Math.max(0, ease('re', l5.momentReserve)), tot = Math.max(mu + pa + re, 1e-6);
  $('sp-mu').style.width = `${100 * mu / tot}%`; $('sp-pa').style.width = `${100 * pa / tot}%`; $('sp-re').style.width = `${100 * re / tot}%`;
  $('sp-mu-n').textContent = `${mu.toFixed(0)} N·m`; $('sp-pa-n').textContent = `${pa.toFixed(0)} N·m`; $('sp-re-n').textContent = `${re.toFixed(0)} N·m`;
  const warn = $('sp-warn');
  warn.hidden = re < 5;
  if (re >= 5) warn.textContent = `The model's back muscles are at capacity: ${re.toFixed(0)} N·m is carried by a reserve extensor (adds ${Math.round(l5.fromReserve)} N of compression).`;
  $('sp-top').innerHTML = l5.muscles.slice(0, 5).filter((x) => x.along > 1).map((x) => `<li><span>${prettyName(e.actName[x.i])}<small>${e.actSide[x.i] === 'R' ? 'right' : 'left'}</small></span><i><b style="width:${Math.min(x.along / 400, 1) * 100}%"></b></i><em>${Math.round(x.along)} N</em></li>`).join('');
  $('sp-tr').textContent = Number.isFinite(spine.trunkDeg) ? `${ease('tr', spine.trunkDeg).toFixed(0)}°` : '–';
  $('sp-lf').textContent = `${ease('lf', spine.lumbarDeg).toFixed(0)}°`;
}
