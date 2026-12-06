import '../app.css';
import './fullbody.css';
import * as THREE from 'three';
import { Stage } from '../stage';
import { softboxEnvironment, sky } from '../studio';
import type { TwinMeta } from '../live/assets';
import { Demo, type DemoMove } from '../live/demo';
import { LandmarkSmoother } from '../live/filters';
import { Tracker } from '../live/pose';
import { loadFullBody } from './load';
import { FullBodyEngine, type Side } from './engine';
import { FullBodyView, type Look } from './view';
import { REGIONS, prettyName, regionOf } from './regions';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const SIDES: Side[] = ['R', 'L'];

/** What a page built on the full-body twin gets to work with. */
export interface FullBodyContext {
  engine: FullBodyEngine; view: FullBodyView; stage: Stage; twinMeta: TwinMeta;
  toast: (text: string) => void;
  /** 'demo' or 'camera' */
  source: () => 'demo' | 'camera';
}
/** Add-ons for the full-body page (the spine page is one). */
export interface FullBodyPlugin {
  /** After the engine and scene exist, before the first frame. */
  setup?: (ctx: FullBodyContext) => void;
  /** Every frame the engine stepped. */
  frame?: (ctx: FullBodyContext) => void;
  /** About 15 times a second, with the other readouts. */
  ui?: (ctx: FullBodyContext) => void;
}

/** Build and run the full-body page; `plugin` adds to it. */
export function runFullBody(plugin: FullBodyPlugin = {}) {
  main(plugin).catch((e) => {
    console.error(e);
    const l = document.getElementById('loading');
    if (l) l.innerHTML = `<span>Could not load: ${String((e as Error).message ?? e)}</span>`;
  });
}

async function main(plugin: FullBodyPlugin) {
  const base = import.meta.env.BASE_URL;
  const status = (s: string) => { $('loading-text').textContent = s; };
  const [fb, twinMeta] = await Promise.all([loadFullBody(base, status), fetch(`${base}live/twin.json`).then((r) => r.json() as Promise<TwinMeta>)]);
  const engine = new FullBodyEngine(fb);
  const stage = new Stage($('stage'));
  stage.scene.environment = softboxEnvironment(stage.renderer);
  stage.scene.background = new THREE.Color(0.030, 0.035, 0.039);
  stage.scene.fog = new THREE.FogExp2(0x080a0b, 0.05);
  const floor = new THREE.Mesh(new THREE.CircleGeometry(40, 96).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x15191b, roughness: 0.9 }));
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.93, 0.95, 96).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x4f8ea6 }));
  ring.position.y = 0.002;
  stage.scene.add(sky(), floor, ring);
  const view = new FullBodyView(engine);
  stage.scene.add(view.group);
  // ground force arrows and the centre of mass
  const arrowMat = new THREE.MeshBasicMaterial({ color: 0x8fe3ff, transparent: true, opacity: 0.9 });
  const arrows = SIDES.map(() => { const g = new THREE.Group(); const s = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.007, 1, 10).translate(0, 0.5, 0), arrowMat); const t = new THREE.Mesh(new THREE.ConeGeometry(0.022, 0.06, 14), arrowMat); g.add(s, t); stage.scene.add(g); return { g, s, t }; });
  const comDot = new THREE.Mesh(new THREE.SphereGeometry(0.024, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffe6a8 }));
  stage.scene.add(comDot);

  // camera views
  const target = new THREE.Vector3(0, 0.92, 0);
  const VIEWS: Record<string, [number, number, number]> = { front: [0, 1.1, 4.4], side: [4.4, 1.05, 0.02], three: [2.9, 1.3, 3.2] };
  if (matchMedia('(max-width: 900px)').matches) {
    // phones: the data panel covers the lower part, so aim low (the body sits high) and come closer
    target.set(0, 0.25, 0);
    Object.assign(VIEWS, { front: [0, 0.7, 3.6], side: [3.6, 0.7, 0.02], three: [2.3, 0.9, 2.6] });
  }
  const setView = (v: string) => { stage.camera.position.set(...VIEWS[v]); stage.controls.target.copy(target); };
  setView('three');
  segment('view', (b) => setView(b.dataset.view!));
  segment('look', (b) => view.setLook(b.dataset.look as Look));

  // ---------- sources ----------
  let source: 'demo' | 'camera' = 'demo';
  let demo = new Demo(twinMeta, 'squat'), demoT = 0, calibUntil = 0;
  const smoother = new LandmarkSmoother(), tracker = new Tracker(), video = $<HTMLVideoElement>('video');
  engine.setPerson(1.75, 70);
  const startDemo = (move: DemoMove) => {
    if (tracker.running) tracker.stop();
    source = 'demo'; demo = new Demo(twinMeta, move); demoT = 0; smoother.reset(); engine.reset(); engine.setPerson(1.75, 70);
    $('pip').hidden = true; $('st-src').textContent = `Demo · ${move}`; $('st-src').classList.remove('live');
    $('btn-camera').textContent = 'Use my camera';
  };
  segment('move', (b) => startDemo(b.dataset.move as DemoMove));
  $('btn-camera').onclick = async () => {
    if (source === 'camera') { startDemo('squat'); return; }
    try {
      $('st-src').textContent = 'Starting camera';
      await tracker.init(base, (s) => ($('st-src').textContent = s));
      await tracker.start(video);
      source = 'camera'; engine.reset();
      const saved = (() => { try { return JSON.parse(localStorage.getItem('kinema-live') ?? '{}'); } catch { return {}; } })();
      engine.setPerson((Number(saved.height) || 172) / 100, Number(saved.mass) || 70);
      tracker.userHeight = engine.heightM;
      $('pip').hidden = false; $('st-src').textContent = 'Camera · live'; $('st-src').classList.add('live');
      $('btn-camera').textContent = 'Stop camera';
      calibUntil = performance.now() / 1000 + 3; $('calib').hidden = false;
    } catch (e) { toast(`Camera could not start: ${(e as Error).message}`); startDemo('squat'); }
  };

  const ctx: FullBodyContext = { engine, view, stage, twinMeta, toast, source: () => source };
  plugin.setup?.(ctx);

  // ---------- readouts ----------
  type RowDef = { label: string; unit?: string; get: (s: Side) => number; fmt?: (v: number) => string; single?: boolean };
  const sl = (s: Side) => (s === 'R' ? 'r' : 'l');
  const kg = () => engine.massKg;
  const angleRows: RowDef[] = [
    { label: 'Hip flexion', get: (s) => engine.angle(`hip_flexion_${sl(s)}`) },
    { label: 'Hip adduction', get: (s) => engine.angle(`hip_adduction_${sl(s)}`) },
    { label: 'Knee flexion', get: (s) => engine.angle(`knee_angle_${sl(s)}`) },
    { label: 'Ankle dorsiflexion', get: (s) => engine.angle(`ankle_angle_${sl(s)}`) },
    { label: 'Shoulder elevation', get: (s) => engine.angle(`shoulder_elv_${sl(s)}`) },
    { label: 'Elbow flexion', get: (s) => engine.angle(`elbow_flex_${sl(s)}`) },
    { label: 'Trunk flexion', unit: 'lumbar, forward +', get: () => -engine.angle('flex_extension'), single: true },
  ];
  const f2 = (v: number) => v.toFixed(2);
  const momentRows: RowDef[] = [
    { label: 'Hip extension', get: (s) => -engine.torque(`hip_flexion_${sl(s)}`) / kg(), fmt: f2 },
    { label: 'Knee extension', get: (s) => -engine.torque(`knee_angle_${sl(s)}`) / kg(), fmt: f2 },
    { label: 'Ankle plantarflexion', get: (s) => -engine.torque(`ankle_angle_${sl(s)}`) / kg(), fmt: f2 },
    { label: 'Shoulder elevation', get: (s) => engine.torque(`shoulder_elv_${sl(s)}`) / kg(), fmt: f2 },
    { label: 'Elbow flexion', get: (s) => engine.torque(`elbow_flex_${sl(s)}`) / kg(), fmt: f2 },
    { label: 'Trunk extension', get: () => engine.torque('flex_extension') / kg(), fmt: f2, single: true },
    { label: 'Ground force', unit: 'body weights', get: (s) => engine.grf[s].F.y / (kg() * 9.81), fmt: f2 },
  ];
  const cells: { el: HTMLElement[]; row: RowDef }[] = [];
  const addRows = (title: string, list: RowDef[]) => {
    $('rows').insertAdjacentHTML('beforeend', `<div class="fb-group">${title}</div>`);
    for (const r of list) {
      const row = document.createElement('div'); row.className = 'fb-row';
      row.innerHTML = `<span>${r.label}${r.unit ? `<small>${r.unit}</small>` : ''}</span><b></b><b></b>`;
      $('rows').appendChild(row);
      cells.push({ el: [row.children[1] as HTMLElement, row.children[2] as HTMLElement], row: r });
    }
  };
  addRows('Joint angles · degrees', angleRows);
  addRows('Joint moments · N·m/kg', momentRows);
  // regions
  const regionIdx: Record<string, number[]> = {};
  engine.actName.forEach((n, i) => (regionIdx[regionOf(n)] ??= []).push(i));
  const gp = engine.m.actuator_gainprm as Float64Array, NG = gp.length / engine.nu, F0 = (i: number) => gp[i * NG + 2];
  const regionNames = REGIONS.map(([n]) => n).filter((n) => regionIdx[n]);
  $('regions').innerHTML = regionNames.map((n, k) => `<div class="fb-reg"><span>${n}</span><i class="r"><b id="rg-r-${k}"></b></i><i class="l"><b id="rg-l-${k}"></b></i></div>`).join('');
  const regionEffort = (n: string, s: Side) => { let a = 0, w = 0; for (const i of regionIdx[n]) if (engine.actSide[i] === s) { a += engine.act[i] * F0(i); w += F0(i); } return w ? a / w : 0; };
  // tabs
  $('tabs').addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-tab]'); if (!b) return;
    document.querySelectorAll('#tabs button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    document.querySelectorAll('.fb-pane').forEach((p) => p.classList.toggle('on', p.id === `tab-${b.dataset.tab}`));
  });

  // ---------- hover a muscle ----------
  const tip = $('tip'), ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  let hoverAt: PointerEvent | null = null;
  stage.renderer.domElement.addEventListener('pointermove', (e) => { hoverAt = e.pointerType === 'mouse' ? e : null; });
  stage.renderer.domElement.addEventListener('pointerleave', () => { hoverAt = null; tip.hidden = true; });
  const hover = () => {
    if (!hoverAt || hoverAt.buttons || view.look === 'bones') { tip.hidden = true; return; }
    const r = stage.renderer.domElement.getBoundingClientRect();
    ndc.set(((hoverAt.clientX - r.left) / r.width) * 2 - 1, -((hoverAt.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, stage.camera);
    view.group.updateMatrixWorld();
    const i = view.pick(ray.ray);
    if (i < 0) { tip.hidden = true; return; }
    const n = engine.actName[i];
    tip.innerHTML = `<b>${prettyName(n)} · ${engine.actSide[i] === 'R' ? 'right' : 'left'}</b><span>${regionOf(n)} · effort ${(engine.act[i] * 100).toFixed(0)}% · force ${engine.force[i].toFixed(0)} N</span>`;
    tip.style.left = `${hoverAt.clientX}px`; tip.style.top = `${hoverAt.clientY}px`; tip.hidden = false;
  };

  // ---------- frame loop ----------
  const fps: number[] = [];
  let uiTick = 0, viewMs = 0;
  const ease = new Map<HTMLElement, number>();
  stage.onFrame((dt) => {
    const now = performance.now() / 1000;
    let stepped = false;
    if (source === 'demo') {
      demoT += dt;
      const f = smoother.apply(demo.frame(demoT).frame);
      engine.update({ world: f.world, visibility: f.visibility, lift: f.lift, t: demoT });
      if (!engine.calibrated && demoT > 0.4) engine.calibrate();
      stepped = true;
    } else {
      const tr = tracker.detect(video, performance.now());
      if (tr) {
        engine.update({ world: tr.frame.world, visibility: tr.frame.visibility, lift: tr.frame.lift, t: tr.frame.t });
        stepped = true;
        if (calibUntil) {
          const left = calibUntil - now; $('calib-n').textContent = String(Math.max(1, Math.ceil(left)));
          if (left <= 0) { engine.calibrate(); tracker.calibrateImage(tr.image); calibUntil = 0; $('calib').hidden = true; toast('Calibrated. Move freely.'); }
        }
      }
    }
    if (stepped) {
      fps.push(now); while (fps.length && now - fps[0] > 1) fps.shift();
      const t0 = performance.now();
      view.update(engine.act);
      viewMs = performance.now() - t0;
      SIDES.forEach((s, i) => {
        const g = engine.grf[s], len = g.F.length() * 0.55 / (engine.massKg * 9.81), a = arrows[i];
        a.g.visible = len > 0.03;
        if (!a.g.visible) return;
        a.g.position.copy(g.cop).setY(0.004);
        a.g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), g.F.clone().normalize());
        a.s.scale.set(1, Math.max(len - 0.06, 0.001), 1); a.t.position.y = Math.max(len - 0.06, 0.001) + 0.03;
      });
      comDot.position.copy(engine.com);
      plugin.frame?.(ctx);
    }
    if ((uiTick = (uiTick + 1) % 4) === 0) {
      for (const c of cells) SIDES.forEach((s, k) => {
        const el = c.el[k];
        if (c.row.single && s === 'L') { el.textContent = ''; return; }
        const v = c.row.get(s), prev = ease.get(el), sm = prev === undefined || !Number.isFinite(prev) ? v : prev + (v - prev) * 0.45;
        ease.set(el, sm);
        el.textContent = Number.isFinite(sm) ? (c.row.fmt ?? ((x: number) => `${x.toFixed(0)}°`))(sm) : '–';
      });
      regionNames.forEach((n, k) => { $(`rg-r-${k}`).style.width = `${Math.min(regionEffort(n, 'R') / 0.4, 1) * 100}%`; $(`rg-l-${k}`).style.width = `${Math.min(regionEffort(n, 'L') / 0.4, 1) * 100}%`; });
      const top = Array.from(engine.act, (a, i) => ({ a, i })).sort((x, y) => y.a - x.a).slice(0, 8);
      $('top').innerHTML = top.map(({ a, i }) => `<li><span>${prettyName(engine.actName[i])}<small>${engine.actSide[i] === 'R' ? 'right' : 'left'}</small></span><i><b style="width:${Math.min(a / 0.6, 1) * 100}%"></b></i><em>${(a * 100).toFixed(0)}%</em></li>`).join('');
      $('st-fps').textContent = `${fps.length} fps`;
      $('st-ms').textContent = `pose ${engine.ms.ik.toFixed(1)} · physics ${engine.ms.dyn.toFixed(1)} · muscles ${engine.ms.so.toFixed(1)} · draw ${viewMs.toFixed(1)} ms`;
      hover();
      plugin.ui?.(ctx);
    }
  });

  // ---------- self-check: the squat performer, known angles, through the whole pipeline ----------
  $('btn-check').onclick = () => {
    const keepSrc = source;
    if (keepSrc === 'camera') { toast('Stop the camera first: the check uses the same model.'); return; }
    const d = new Demo(twinMeta, 'squat'), sm = new LandmarkSmoother();
    engine.reset(); engine.setPerson(1.75, 70);
    const err = { knee: [] as number[], hip: [] as number[], ankle: [] as number[] }, stand: number[] = [], bottom: number[] = [], fit: number[] = [], resid: number[] = [], ms: number[] = [];
    for (let t = 0; t < 6.8; t += 1 / 30) {
      const { frame, truth } = d.frame(t);
      const f = sm.apply(frame);
      const t0 = performance.now();
      engine.update({ world: f.world, visibility: f.visibility, lift: f.lift, t });
      ms.push(performance.now() - t0);
      if (!engine.calibrated && t > 0.4) engine.calibrate();
      if (t < 0.5) continue;
      err.knee.push(Math.abs(engine.angle('knee_angle_r') - truth.knee[0]));
      err.hip.push(Math.abs(engine.angle('hip_flexion_r') - truth.hip[0]));
      err.ankle.push(Math.abs(engine.angle('ankle_angle_r') - truth.ankle[0]));
      fit.push(engine.ikError * 1000); resid.push(engine.rootResidual / (70 * 9.81));
      const u = (t % 3.4) / 3.4;
      if (u < 0.1 || u > 0.93) stand.push((engine.grf.R.F.y + engine.grf.L.F.y) / (70 * 9.81));
      if (u > 0.48 && u < 0.54) bottom.push(-(engine.torque('knee_angle_r') + engine.torque('knee_angle_l')) / 2 / 70);
    }
    const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / Math.max(a.length, 1);
    $('check').innerHTML = `<table>
      <tr><td>Knee flexion error, mean</td><td>${mean(err.knee).toFixed(1)}°</td></tr>
      <tr><td>Hip flexion error, mean</td><td>${mean(err.hip).toFixed(1)}°</td></tr>
      <tr><td>Ankle dorsiflexion error, mean</td><td>${mean(err.ankle).toFixed(1)}°</td></tr>
      <tr><td>Pose fit, mean landmark distance</td><td>${mean(fit).toFixed(0)} mm</td></tr>
      <tr><td>Ground force standing (should be 1.00)</td><td>${mean(stand).toFixed(2)} BW</td></tr>
      <tr><td>Unexplained force (root residual)</td><td>${(mean(resid) * 100).toFixed(1)}% BW</td></tr>
      <tr><td>Knee extensor moment at the bottom</td><td>${mean(bottom).toFixed(2)} N·m/kg</td></tr>
      <tr><td>Time per frame (pose + physics + muscles)</td><td>${mean(ms).toFixed(1)} ms</td></tr></table>
      <p class="fb-small" style="margin-top:10px">The performer's landmarks come from a different skeleton (Lenhart 2015), so part of the angle error is the two models' different bone proportions, not tracking.</p>`;
    (window as unknown as { __fbcheck: unknown }).__fbcheck = { knee: mean(err.knee), hip: mean(err.hip), ankle: mean(err.ankle), fit: mean(fit), stand: mean(stand), resid: mean(resid), bottom: mean(bottom), ms: mean(ms) };
    startDemo('squat');
  };

  (window as unknown as { __fb: unknown }).__fb = { engine, view, stage, fb };
  stage.settle();
  const veil = $('loading'); veil.classList.add('gone'); setTimeout(() => veil.remove(), 900);
}

function segment(id: string, onPick: (b: HTMLButtonElement) => void) {
  const root = document.getElementById(id)!;
  root.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    root.querySelectorAll('button').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    onPick(b);
  }));
}

function toast(text: string) {
  const el = document.getElementById('toast')!;
  el.textContent = text; el.classList.add('on');
  clearTimeout((el as unknown as { _t: number })._t);
  (el as unknown as { _t: number })._t = window.setTimeout(() => el.classList.remove('on'), 4200);
}

