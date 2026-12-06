import * as THREE from 'three';
import type { LiveScene } from './scene';
import type { Stage } from '../stage';

/**
 * The cut-open knee page: switches the scene into the sagittal slice, keeps the camera on the knee from the lateral side,
 * and draws labelled leader lines plus a live angle readout over it. It follows the smoothed twin (the scene's `shown` pose),
 * never raw landmarks, so tracking jitter does not shake the anatomy.
 */

interface Tag { part: string; text: string; schematic?: boolean }
// parts the slice shows, in the build's names; `schematic` ones are drawn by KINEMA, not taken from a scan
const TAGS: Tag[] = [
  { part: 'Quadriceps tendon', text: 'Quadriceps tendon', schematic: true },
  { part: 'Patella', text: 'Kneecap (patella)' },
  { part: 'Patellar ligament', text: 'Patellar ligament', schematic: true },
  { part: 'Infrapatellar fat pad', text: 'Fat pad' },
  { part: 'Femur', text: 'Femur' },
  { part: 'Femoral cartilage', text: 'Joint cartilage', schematic: true },
  { part: 'Anterior cruciate ligament', text: 'ACL' },
  { part: 'Posterior cruciate ligament', text: 'PCL' },
  { part: 'Medial meniscus', text: 'Medial meniscus' },
  { part: 'Tibia', text: 'Tibia' },
  { part: 'Popliteal artery', text: 'Popliteal artery', schematic: true },
  { part: 'Tibial nerve', text: 'Tibial nerve', schematic: true },
];

export interface CutawayDeps {
  scene: LiveScene;
  stage: Stage;
  host: HTMLElement;
  /** Right knee flexion now, degrees. */
  angle: () => number;
  /** Tracking quality 0..1 while a camera is the source, null otherwise. */
  quality: () => number | null;
}

export function createCutaway(d: CutawayDeps) {
  const { scene, stage, host } = d;
  const root = document.createElement('div');
  root.className = 'cut-ui'; root.hidden = true;
  root.innerHTML = `<svg class="cut-lines" aria-hidden="true"></svg>
    <div class="cut-head"><b>Right knee, cut open</b><span class="cut-angle">flexion – °</span></div>
    <div class="cut-warn" hidden>Tracking is weak: the knee is the model's best estimate, not a measurement.</div>
    <div class="cut-note">Muscle, bone, ligament and meniscus shapes: Z-Anatomy (CC BY-SA 4.0). * Cartilage, tendons, vessels and nerves are schematic, drawn by KINEMA, not from a scan. Model estimate for research use; not a diagnostic measurement.</div>`;
  host.appendChild(root);
  const svg = root.querySelector('svg')!, angleEl = root.querySelector('.cut-angle') as HTMLElement, warn = root.querySelector('.cut-warn') as HTMLElement;
  const labels = TAGS.map((t) => {
    const el = document.createElement('div'); el.className = 'cut-tag'; el.textContent = t.text + (t.schematic ? ' *' : '');
    root.appendChild(el);
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line'); line.setAttribute('class', 'cut-line'); svg.appendChild(line);
    const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle'); dot.setAttribute('r', '2.6'); dot.setAttribute('class', 'cut-dot'); svg.appendChild(dot);
    return { t, el, line, dot, p: new THREE.Vector3() };
  });

  let active = false;
  const saved = { pos: new THREE.Vector3(), target: new THREE.Vector3(), min: 0.8, max: 12, polar: Math.PI * 0.55, rotate: false };
  const c = new THREE.Vector3(), lat = new THREE.Vector3(), tmp = new THREE.Vector3(), centre = new THREE.Vector3();
  let seeded = false;
  // the view the chips asked for: which side of the knee the camera swings to (null = leave the camera where the user put it)
  let want: 'side' | 'front' | 'three' | null = null;
  const dir = new THREE.Vector3(), off = new THREE.Vector3();

  const place = (snap: boolean, dt: number) => {
    if (!scene.kneeFrame(c, lat)) return;
    const cam = stage.camera, ctl = stage.controls;
    if (snap || !seeded) {
      const tv = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
      const dist = Math.max(0.2 / tv, 0.2 / (tv * cam.aspect)) * 1.05;
      ctl.target.copy(c);
      cam.position.copy(c).addScaledVector(lat, dist).add(tmp.set(0, 0.03, 0));
      seeded = true;
    } else {
      const k = 1 - Math.exp(-Math.max(dt, 0) / 0.12);
      tmp.copy(c).sub(ctl.target).multiplyScalar(k);
      ctl.target.add(tmp); cam.position.add(tmp);
      if (want) {
        // swing round the knee at the current distance
        if (want === 'side') dir.copy(lat); else if (want === 'front') dir.set(0, 0, 1); else dir.copy(lat).add(tmp.set(0, 0, 1)).normalize();
        off.copy(cam.position).sub(ctl.target);
        const len = off.length(); off.normalize();
        if (off.dot(dir) > 0.9995) want = null;
        else { off.lerp(dir, 1 - Math.exp(-Math.max(dt, 0) / 0.15)).normalize(); cam.position.copy(ctl.target).addScaledVector(off, len); }
      }
    }
  };

  const layout = () => {
    const el = stage.renderer.domElement, w = el.clientWidth, h = el.clientHeight, cam = stage.camera;
    const proj = labels.map((l) => {
      const got = scene.kneePart(l.t.part, l.p);
      if (!got) return null;
      const q = tmp.copy(l.p).project(cam);
      return { l, x: (q.x * 0.5 + 0.5) * w, y: (-q.y * 0.5 + 0.5) * h, ok: q.z < 1 };
    });
    scene.kneePart('Tibial cartilage', centre); centre.project(cam);
    const cx = (centre.x * 0.5 + 0.5) * w;
    for (const side of [-1, 1]) {
      const col = proj.filter((p): p is NonNullable<typeof p> => !!p && p.ok && (side < 0 ? p.x < cx : p.x >= cx)).sort((a, b) => a.y - b.y);
      const gap = 24; let prev = 56;
      for (const p of col) {
        const ly = Math.max(p.y, prev + gap); prev = ly;
        const lx = side < 0 ? 14 : w - 14;
        p.l.el.style.transform = `translate(${lx}px, ${ly}px) translate(${side < 0 ? '0' : '-100%'}, -50%)`;
        p.l.el.style.display = '';
        const ex = side < 0 ? lx + p.l.el.offsetWidth + 4 : lx - p.l.el.offsetWidth - 4;
        p.l.line.setAttribute('x1', String(ex)); p.l.line.setAttribute('y1', String(ly)); p.l.line.setAttribute('x2', String(p.x)); p.l.line.setAttribute('y2', String(p.y));
        p.l.dot.setAttribute('cx', String(p.x)); p.l.dot.setAttribute('cy', String(p.y));
        p.l.line.style.display = p.l.dot.style.display = '';
      }
    }
    const shown = new Set(proj.filter((p) => p && p.ok).map((p) => p!.l));
    for (const l of labels) if (!shown.has(l)) { l.el.style.display = 'none'; l.line.style.display = l.dot.style.display = 'none'; }
  };

  return {
    get active() { return active; },
    /** Returns whether the view is on afterwards (false when the anatomy has not loaded). */
    async set(on: boolean) {
      if (on === active) return active;
      if (on) {
        if (!(await scene.setCutaway(true))) return false;
        const ctl = stage.controls;
        saved.pos.copy(stage.camera.position); saved.target.copy(ctl.target); saved.min = ctl.minDistance; saved.max = ctl.maxDistance; saved.polar = ctl.maxPolarAngle; saved.rotate = ctl.autoRotate;
        ctl.autoRotate = false; ctl.minDistance = 0.22; ctl.maxDistance = 3; ctl.maxPolarAngle = Math.PI;
        active = true; seeded = false; want = null; root.hidden = false;
        place(true, 0);
      } else {
        await scene.setCutaway(false);
        const ctl = stage.controls;
        ctl.minDistance = saved.min; ctl.maxDistance = saved.max; ctl.maxPolarAngle = saved.polar; ctl.autoRotate = saved.rotate;
        active = false; root.hidden = true;
      }
      return active;
    },
    /** The Front / Side / 3/4 / Orbit chips while cut open: swing round the knee instead of going back to the whole body. */
    look(v: string) {
      stage.controls.autoRotate = v === 'orbit';
      want = v === 'front' ? 'front' : v === 'side' ? 'side' : v === 'three' ? 'three' : null;
    },
    /** Each frame, after the scene has been updated. */
    update(dt: number) {
      if (!active) return;
      place(false, dt);
      layout();
      const a = d.angle();
      angleEl.textContent = `flexion ${Number.isFinite(a) ? a.toFixed(0) : '–'}°`;
      const q = d.quality();
      warn.hidden = q === null || q >= 0.6;
    },
  };
}
