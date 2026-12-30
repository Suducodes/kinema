import * as THREE from 'three';
import { boxOf, send } from './bodymodel';
import { Tracker } from './pose';
import type { Answer } from './samworker';

/**
 * Live body test (local only, needs studio/live_server.py). Two ways to put a 3D body on every camera picture:
 * - live: a small fast model (InstantHMR) measures every picture, and SAM 3D Body, more exact but only 4 to 6 times a second, corrects it.
 *   The answer is the body for that very picture, so it is drawn as it comes.
 * - tight fit: the picture is shown late enough that SAM has measured the body before and after it; MediaPipe only fills in between.
 * The muscles and bones are standard anatomy (Z-Anatomy, OpenSim) shaped once to the measured body, then posed with it by the
 * tracker and moved to the joints here exactly like the skin.
 */
const SERVER = 'http://localhost:8799';
const FOLLOW = 0.7;           // tight fit: how much of MediaPipe's movement between two SAM bodies to believe
const STRETCH = 0.12;         // a limb may look at most this much longer or shorter than SAM's
const STALE = 1000;           // ms after which a body is too old to draw
const GLANCE = 300;           // live: ms between MediaPipe's looks: is the person there, and which arms can be seen
const REST = 350;             // live: least ms between SAM's corrections, so it leaves room for the small model
const MISSES = 10;            // live: looks in a row without a person before MediaPipe is believed: it blinks on fast moves
const LOST = 2500;            // live: ms the last picture is held for a late answer: a plain picture in between would flicker
const MEASURE = 16;           // as in studio/live_server.py
/** Tracked joints as MediaPipe landmarks; order as HANDLES in studio/live_server.py. */
const HANDLES = [[11], [12], [13], [14], [15], [16], [23], [24], [25], [26], [27], [28], [31], [32], [0, 7, 8]];
const NH = HANDLES.length;
/** Limbs as [near joint, far joint]; order as PARTS in studio/live_server.py, where the trunk and head follow. */
const LIMBS = [[0, 2], [2, 4], [6, 8], [8, 10], [10, 12], [1, 3], [3, 5], [7, 9], [9, 11], [11, 13]], NL = LIMBS.length, NP = NL + 2;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('view'), video = $<HTMLVideoElement>('cam'), msg = $('msg'), hud = $('hud');
const tracker = new Tracker();
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.autoClear = false;
const cam = new THREE.Camera();

let W = 0, H = 0, focal = 1, tight = false, muscles = true, live = false;
let frameTex: THREE.CanvasTexture | null = null;
const back = new THREE.Scene(), front = new THREE.Scene(), inside = new THREE.Scene(), glass = new THREE.Scene();   // drawn in this order
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false, toneMapped: false }));
quad.frustumCulled = false; back.add(quad);

const uniforms = { uFromA: { value: new Float32Array(2 * NH) }, uFromB: { value: new Float32Array(2 * NH) }, uTo: { value: new Float32Array(2 * NH) },
  uTurnA: { value: new Float32Array(2 * NL) }, uTurnB: { value: new Float32Array(2 * NL) }, uMix: { value: 1 }, uArm: { value: new THREE.Vector2(1, 1) }, uClear: { value: 0 }, uFace: { value: 1 }, uPic: { value: null as THREE.Texture | null }, uView: { value: new THREE.Vector3() } };
const vertexShader = /* glsl */`
  attribute vec3 posA, norA; attribute vec4 trunk, part, share, look; attribute float bone;
  uniform vec2 uFromA[${NH}], uFromB[${NH}], uTo[${NH}], uTurnA[${NL}], uTurnB[${NL}]; uniform float uMix; uniform vec2 uArm; uniform vec3 uView;
  varying vec3 vN, vP; varying vec4 vLook; varying float vBone, vHead, vShow, vEye;
  const int NEAR[${NL}] = int[${NL}](${LIMBS.map((l) => l[0])}), FAR[${NL}] = int[${NL}](${LIMBS.map((l) => l[1])});
  // along the limb: keep the place between its two joints. Across it, and past its ends: turn with the limb, keeping the thickness.
  vec2 limb(vec2 p, vec2 a, vec2 b, vec2 a2, vec2 b2, vec2 turn) {
    vec2 d = b - a; float t = clamp(dot(p - a, d) / max(dot(d, d), 1.0), 0.0, 1.0);
    vec2 off = p - a - t * d;
    return mix(a2, b2, t) + vec2(turn.x * off.x - turn.y * off.y, turn.y * off.x + turn.x * off.y);
  }
  vec2 at(vec3 q, vec2 from[${NH}], vec2 turn[${NL}]) {
    vec2 p = q.xy / q.z * uView.z + 0.5 * uView.xy, m = vec2(0.0);
    for (int i = 0; i < 4; i++) {
      int k = int(part[i]);
      if (k < ${NL}) { int a = NEAR[k], b = FAR[k]; m += share[i] * limb(p, from[a], from[b], uTo[a], uTo[b], turn[k]); }
      else if (k == ${NL}) m += share[i] * (p + mix(mix(uTo[7] - from[7], uTo[6] - from[6], trunk.y), mix(uTo[1] - from[1], uTo[0] - from[0], trunk.y), trunk.x));
      else m += share[i] * (p + uTo[14] - from[14]);
    }
    return m;
  }
  void main() {
    vec2 px = mix(at(posA, uFromA, uTurnA), at(position, uFromB, uTurnB), uMix);
    vN = mix(normalize(norA), normalize(normal), uMix); vP = mix(posA, position, uMix);
    vLook = look; vBone = bone; vHead = trunk.z; vEye = trunk.w; vShow = 1.0;
    for (int i = 0; i < 4; i++) {               // an arm the camera cannot see fades: its place is only a guess
      int k = int(part[i]);
      if (k < 2) vShow -= share[i] * (1.0 - uArm.x); else if (k == 5 || k == 6) vShow -= share[i] * (1.0 - uArm.y);
    }
    gl_Position = vec4(px.x / uView.x * 2.0 - 1.0, 1.0 - 2.0 * px.y / uView.y, clamp((mix(posA.z, position.z, uMix) - 0.3) / 12.0, 0.0, 1.0) * 2.0 - 1.0, 1.0);
  }`;
const depthOnly = new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader: 'void main() { gl_FragColor = vec4(0.0); }', colorWrite: false, side: THREE.DoubleSide });
/** Behind the anatomy: darkens the person's clothes inside the outline. The head stays theirs, unless the face muscles are on; the ears always do. */
const fill = new THREE.ShaderMaterial({ uniforms, vertexShader, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  fragmentShader: 'uniform float uFace; varying float vHead, vShow, vEye; void main() { if (vShow < 0.02 || uFace * vEye < 0.0) discard; gl_FragColor = vec4(0.035, 0.045, 0.07, 0.9 * vShow * max(uFace, 1.0 - smoothstep(0.05, 0.35, vHead))); }' });
/** The person's own eyes, looking out through the muscles: the camera picture again, inside the eye openings, darker toward the lids. The offset (about 2.5 cm) keeps the eye sockets behind them, but not a hand in front. */
const eyes = new THREE.ShaderMaterial({ uniforms, vertexShader, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetUnits: -35000, fragmentShader: /* glsl */`
  uniform float uFace; uniform vec3 uView; uniform sampler2D uPic; varying vec3 vN, vP; varying float vEye;
  void main() {
    if (uFace < 0.5 || vEye > 1.0 || vEye < 0.0 || dot(vN, vP) > 0.0) discard;
    gl_FragColor = vec4(texture2D(uPic, gl_FragCoord.xy / uView.xy).rgb * (1.0 - 0.8 * vEye * vEye), 1.0 - smoothstep(0.7, 1.0, vEye));
    #include <colorspace_fragment>
  }` });
const rim = new THREE.ShaderMaterial({ uniforms, vertexShader, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetUnits: -35000, side: THREE.DoubleSide, fragmentShader: /* glsl */`
  uniform float uClear; varying vec3 vN, vP; varying float vHead, vShow;
  void main() {
    float f = -dot(normalize(vN), normalize(vP));
    if (f < 0.0) discard;                       // the far side of the glass
    float e = pow(1.0 - f, 2.0 + uClear);
    float a = mix(0.22 + 0.78 * e, 0.6 * e * (1.0 - smoothstep(0.05, 0.35, vHead)), uClear);
    gl_FragColor = vec4(mix(vec3(0.15, 0.5, 0.95), vec3(0.75, 0.93, 1.0), e), a * vShow);
  }` });
const flesh = new THREE.ShaderMaterial({ uniforms, vertexShader, transparent: true, side: THREE.DoubleSide, fragmentShader: /* glsl */`
  uniform float uFace; varying vec3 vN, vP; varying vec4 vLook; varying float vBone, vHead, vShow;
  float hash(vec3 p) { p = fract(p * 0.3183 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
  }
  void main() {
    float show = vShow * max(uFace, 1.0 - smoothstep(0.02, 0.3, vHead));
    if (show < 0.02) discard;
    vec3 toEye = -normalize(vP), n = normalize(vN);
    if (dot(n, toEye) < 0.0) n = -n;
    vec3 q = vLook.xyz * 200.0;
    float strand = mix(noise(q), 0.5, clamp(length(fwidth(q)) - 0.6, 0.0, 1.0));   // strands thinner than a pixel would shimmer
    vec3 c = mix(mix(vec3(0.20, 0.012, 0.014), vec3(0.66, 0.085, 0.06), smoothstep(0.15, 0.8, strand)), vec3(0.78, 0.64, 0.52), vLook.w);
    c = mix(c, vec3(0.80, 0.72, 0.58), vBone);
    vec3 key = normalize(vec3(-0.45, -0.75, -0.6));                                 // up, left and toward the camera
    float d = max(dot(n, key), 0.0), side = max(dot(n, normalize(vec3(0.9, -0.1, -0.3))), 0.0), gloss = pow(max(dot(n, normalize(key + toEye)), 0.0), 40.0);
    float face = max(dot(n, toEye), 0.0);
    c = c * (0.22 + 1.15 * d + 0.25 * side * vec3(0.7, 0.85, 1.2)) * (0.45 + 0.55 * face) + 0.22 * gloss * (1.0 - 0.5 * vBone);
    gl_FragColor = vec4(pow(c, vec3(1.0 / 2.2)), show);
  }` });
const body = new THREE.BufferGeometry(), anatomy = new THREE.BufferGeometry();
/** Room on the graphics card for the last few bodies, so each is sent there only once: [points, normals] of the skin and of the anatomy. */
type Slot = Record<'skin' | 'anatomy', [THREE.BufferAttribute, THREE.BufferAttribute] | null>;
const slots: Slot[] = Array.from({ length: 14 }, () => ({ skin: null, anatomy: null }));
let slot = 0, turn = 0, skinPoints = 0, anatomyPoints = 0, fit = 0;      // fit: which person's anatomy is loaded

type Px = Float32Array;   // 15 joints x, y in pixels
/** One camera frame: its picture, where MediaPipe saw the joints (null: nobody there), and how well it sees the left and right forearm (0..1). */
interface Shown { t: number; shot: number; pic: HTMLCanvasElement; raw: Px | null; seen: number[] }
/** One measured body, and how far its joints were from MediaPipe's on the same frame. */
interface Body { t: number; got: number; at: Px; gap: Px; fit: number; slot: Slot }
let frames: Shown[] = [], bodies: Body[] = [], latest: Body | null = null, pair: [Body, Body] | null = null, shown: Shown | null = null, late = 400, pairFit = 0;
const spare: HTMLCanvasElement[] = [];
const stat = { cam: 0, mp: 0, sam: 0, delay: 0, server: 0, late: 0, n: 0 };
const ease = (k: keyof typeof stat, v: number) => { stat[k] = stat[k] ? stat[k] * 0.9 + v * 0.1 : v; };
/** What was drawn, for checking against a clip with a known answer. */
const log: { v: number; p: number[] }[] = [];
const rawLog: { t: number; v: number; p: number[] }[] = [], samLog: { t: number; got: number; at: number[] }[] = [];
const test = { log, stat, rawLog, samLog, grab: null as HTMLCanvasElement | null, renderer, front, inside, glass, cam, drawn: null as ((frame: number) => void) | null };
(window as unknown as Record<string, unknown>).samlive = test;
const note = <T,>(list: T[], x: T) => { list.push(x); if (list.length > 3000) list.shift(); };

/** A surface from the tracker: its faces, and per point the body parts it follows. Returns what is left of the file. */
async function load(path: string, geometry: THREE.BufferGeometry) {
  const res = await fetch(SERVER + path);
  if (!res.ok) throw new Error(`the tracker has no ${path}`);
  const buf = await res.arrayBuffer(), n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as { points: number; faces: number; joints?: string[]; parts?: string[]; fit?: number };
  let o = 4 + n;
  const next = (k: number) => { const a = new Float32Array(buf, o, k); o += 4 * k; return a; };
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, o, head.faces * 3), 1)); o += head.faces * 12;
  const info = new THREE.InterleavedBuffer(next(head.points * 12), 12);
  ([['part', 4, 0], ['share', 4, 4], ['trunk', 4, 8]] as const).forEach(([k, size, at]) => geometry.setAttribute(k, new THREE.InterleavedBufferAttribute(info, size, at)));
  return { head, next };
}
async function loadBody() {
  const { head } = await load('/body', body);
  if (head.joints?.length !== NH || head.parts?.length !== NP) throw new Error('the page and the tracker program are different versions');
  skinPoints = head.points;
  sam.postMessage({ server: SERVER }); quick.forEach((w) => w.postMessage({ server: SERVER }));
  const add = (scene: THREE.Scene, g: THREE.BufferGeometry, m: THREE.Material, order = 0) => { const o = new THREE.Mesh(g, m); o.frustumCulled = false; o.renderOrder = order; scene.add(o); };
  add(front, body, depthOnly); add(front, body, fill, 1); add(inside, anatomy, flesh); add(inside, body, eyes, 1); add(glass, body, rim);
}
let loading = 0;
async function loadAnatomy(which: number) {
  if (loading === which) return;
  loading = which;
  try {
    const { head, next } = await load('/anatomy', anatomy);
    anatomy.setAttribute('look', new THREE.BufferAttribute(next(head.points * 4), 4));
    anatomy.setAttribute('bone', new THREE.BufferAttribute(next(head.points), 1));
    anatomyPoints = head.points; fit = head.fit!;
  } catch (e) { loading = 0; console.error(e); }
}
/** Put one surface of an answer in its slot. */
function store(s: Slot, key: 'skin' | 'anatomy', points: Float32Array<ArrayBuffer>, normals: Int8Array<ArrayBuffer>) {
  const a = s[key] ??= [new THREE.BufferAttribute(points, 3).setUsage(THREE.DynamicDrawUsage), new THREE.BufferAttribute(normals, 4, true).setUsage(THREE.DynamicDrawUsage)];
  a[0].array = points; a[1].array = normals; a[0].needsUpdate = a[1].needsUpdate = true;
}

/** MediaPipe's joints on frame i, averaged with the frames next to it: steadier, and without lag. */
function steady(i: number): Px {
  const near = [frames[i - 1]?.raw, frames[i].raw, frames[i + 1]?.raw].filter((x) => !!x) as Px[];
  return near[0].map((_, k) => near.reduce((s, q) => s + q[k], 0) / near.length);
}
/** SAM and the small model each have their own line to the tracker, so neither waits for the other. */
const line = (heard: (a: Answer) => void) => {
  const w = new Worker(new URL('./samworker.ts', import.meta.url), { type: 'module' });
  w.onmessage = (e: MessageEvent<Answer | { error: string; offline: boolean }>) => {
    if ('error' in e.data) msg.textContent = e.data.offline ? 'The local body tracker is not running. Start studio/live_server.py, then reload.' : `Tracker: ${e.data.error}`;
    else heard(e.data);
  };
  return w;
};
/** Read a body out of an answer and put its surfaces in the next slot. */
function unpack(a: Answer): Omit<Body, 'gap'> {
  const person = new Float32Array(a.data, 0, 2)[1], at = new Float32Array(a.data, 8, 2 * NH), start = 8 + 8 * NH;
  const s = slots[slot++ % slots.length], more = start + 16 * skinPoints, count = (a.data.byteLength - more) / 16;
  store(s, 'skin', new Float32Array(a.data, start, 3 * skinPoints), new Int8Array(a.data, start + 12 * skinPoints, 4 * skinPoints));
  if (person) { store(s, 'anatomy', new Float32Array(a.data, more, 3 * count), new Int8Array(a.data, more + 12 * count, 4 * count)); if (person !== fit) void loadAnatomy(person); }
  return { t: a.t, got: performance.now(), at, fit: person, slot: s };
}
let samAt = 0, samSent = 0;       // pictures of SAM's last answer and last question
const sam = line((a) => {
  const [measured, person] = new Float32Array(a.data, 0, 2), got = performance.now();
  if (samAt && a.t - samAt < 2000) ease('sam', a.t - samAt);
  samAt = a.t; ease('delay', got - a.t); ease('server', a.ms); stat.n = measured;
  msg.textContent = measured < MEASURE ? `Measuring your body: step back until head and ankles are in view, then stand still (${measured} of ${MEASURE})`
    : person || !muscles ? '' : 'Fitting the muscles to your body: about 20 seconds, move as you like';
  if (a.data.byteLength < 16) return;            // live: SAM only corrects the small model, inside the tracker
  const i = frames.findIndex((f) => f.t === a.t);
  if (i < 0 || !frames[i].raw) return;
  const mp = steady(i), b = unpack(a);
  bodies.push({ ...b, gap: b.at.map((x, k) => x - mp[k]) });
  if (bodies.length > 12) bodies.shift();
  note(samLog, { t: a.t, got, at: Array.from(b.at) });
});
/** Two lines, taking turns: while one picture is measured the next is already on its way. */
const quick = [0, 1].map(() => line((a) => { if (!tight && a.t > (latest?.t ?? 0)) latest = { ...unpack(a), gap: new Float32Array(2 * NH) }; }));

function resize() {
  W = video.videoWidth; H = video.videoHeight; frames = []; bodies = []; latest = null; spare.length = 0; shown = null; person.box = null; focal = 0.65 * Math.hypot(W, H);
  renderer.setPixelRatio(1); renderer.setSize(W, H, false);
  uniforms.uView.value.set(W, H, focal);
}

/** Test clips carry their frame number as 8 black or white squares in the top left corner. */
const stamp = new URLSearchParams(location.search).has('stamp');
const readStamp = (g: CanvasRenderingContext2D) => { const d = g.getImageData(0, 0, 128, 16).data; let n = 0; for (let b = 0; b < 8; b++) if (d[4 * (8 * 128 + b * 16 + 8)] > 128) n |= 1 << b; return n; };

/** How far each limb has turned in the image, as cos and sin. A limb pointing at the camera has no clear direction, so it turns less. */
function turns(from: Px, to: Px, out: Float32Array) {
  const size = Math.hypot(from[0] + from[2] - from[12] - from[14], from[1] + from[3] - from[13] - from[15]) / 2;   // shoulders to hips
  LIMBS.forEach(([a, b], k) => {
    const x = from[2 * b] - from[2 * a], y = from[2 * b + 1] - from[2 * a + 1], u = to[2 * b] - to[2 * a], v = to[2 * b + 1] - to[2 * a + 1];
    const clear = Math.min(Math.max(Math.min(Math.hypot(x, y), Math.hypot(u, v)) / size / 0.2 - 0.5, 0), 1);
    const r = clear * Math.atan2(x * v - y * u, x * u + y * v);
    out[2 * k] = Math.cos(r); out[2 * k + 1] = Math.sin(r);
  });
}

/** Whether the muscles are there for both bodies. */
const dressed = (A: Body, B: Body) => fit > 0 && A.fit === fit && B.fit === fit && anatomyPoints > 0;
/** Put bodies A and B on the graphics card (B is what is drawn when uMix is 1). */
function use(A: Body, B: Body) {
  if (pair?.[0] === A && pair[1] === B && pairFit === fit) return;
  pair = [A, B]; pairFit = fit;
  const set = (g: THREE.BufferGeometry, key: 'skin' | 'anatomy') => {
    const a = A.slot[key]!, b = B.slot[key]!;
    g.setAttribute('posA', a[0]); g.setAttribute('norA', a[1]); g.setAttribute('position', b[0]); g.setAttribute('normal', b[1]);
  };
  set(body, 'skin');
  if (dressed(A, B)) set(anatomy, 'anatomy');
}

const ABOVE = [-1, -1, 0, 1, 2, 3, -1, -1, 6, 7, 8, 9, 10, 11, -1];   // each joint's neighbour toward the trunk
/** Move the body's joints `from` toward `want` the way a body can: the trunk keeps its width, limbs turn but keep their length. */
function follow(from: ArrayLike<number>, want: ArrayLike<number>, share: number, seen: number[], out: Px) {
  for (let c = 0; c < 2; c++) {
    const pull = (a: number, b: number) => share * (want[2 * a + c] - from[2 * a + c] + want[2 * b + c] - from[2 * b + c]) / 2;
    const top = pull(0, 1), low = pull(6, 7);
    for (const [h, by] of [[0, top], [1, top], [6, low], [7, low], [14, pull(14, 14)]]) out[2 * h + c] = from[2 * h + c] + by;
  }
  ABOVE.forEach((a, h) => {
    if (a < 0) return;
    const part = h <= 5 ? share * Math.min(Math.max((seen[h % 2] - 0.2) / 0.4, 0), 1) : share;   // a hidden arm goes with SAM alone
    const long = Math.hypot(from[2 * h] - from[2 * a], from[2 * h + 1] - from[2 * a + 1]);
    const x = from[2 * h] + part * (want[2 * h] - from[2 * h]) - out[2 * a], y = from[2 * h + 1] + part * (want[2 * h + 1] - from[2 * h + 1]) - out[2 * a + 1];
    const now = Math.max(Math.hypot(x, y), 1e-6), k = Math.min(Math.max(now, long * (1 - STRETCH)), long * (1 + STRETCH)) / now;
    out[2 * h] = out[2 * a] + x * k; out[2 * h + 1] = out[2 * a + 1] + y * k;
  });
}

/** Choose the bodies and joint places for frame i; false when there is none to draw. */
function place(i: number): boolean {
  const f = frames[i], to = uniforms.uTo.value;
  if (!f.raw) return false;
  let A: Body, B: Body;
  if (!tight) {
    if (latest?.t !== f.t) return false;
    A = B = latest; uniforms.uMix.value = 1; to.set(B.at);
  } else {
    if (!bodies.length) return false;
    B = bodies[bodies.length - 1];
    const j = bodies.findIndex((b) => b.t >= f.t), mp = steady(i);
    if (j > 0 && bodies[j].t - bodies[j - 1].t < 1000) {
      A = bodies[j - 1]; B = bodies[j];
      const u = uniforms.uMix.value = (f.t - A.t) / (B.t - A.t);
      const mix = (a: Px, b: Px) => a.map((x, k) => x + (b[k] - x) * u), g = mix(A.gap, B.gap);
      follow(mix(A.at, B.at), mp.map((x, k) => x + g[k]), FOLLOW, f.seen, to);
    } else {   // SAM is late or has just started: go on from the nearest body
      if (j >= 0) B = bodies[j];
      if (Math.abs(B.t - f.t) > STALE) return false;   // that was another pose: better the plain picture
      A = B; uniforms.uMix.value = 1;
      follow(B.at, mp.map((x, k) => x + B.gap[k]), 1, f.seen, to);
    }
  }
  const near = frames.slice(Math.max(i - 3, 0), i + 4).filter((x) => x.raw), arm = uniforms.uArm.value;   // over half a second, so it does not flicker
  const sure = [0, 1].map((k) => Math.min(Math.max((near.reduce((q, x) => q + x.seen[k], 0) / near.length - 0.15) / 0.2, 0), 1));
  arm.set(sure[0], sure[1]);
  use(A, B);
  uniforms.uFromA.value.set(A.at); uniforms.uFromB.value.set(B.at);
  turns(A.at, to, uniforms.uTurnA.value); turns(B.at, to, uniforms.uTurnB.value);
  return true;
}

/** The camera is often slower than the screen. Only a new picture counts, at the time it was taken: moving the body on while the
 *  picture stands still made it slip on fast moves. */
let fresh = 0, shift: number | null = null;     // time of a picture not yet taken in; page time minus video time
function onPicture(now: number, meta: VideoFrameCallbackMetadata) {
  const at = 1000 * meta.mediaTime;
  if (shift === null || Math.abs(now - at - shift) > 300) shift = now - at; else shift += 0.05 * (now - at - shift);
  fresh = Math.max(at + shift, lastFrame + 1);
  video.requestVideoFrameCallback(onPicture);
}
video.requestVideoFrameCallback(onPicture);

let lastFrame = 0, glanced = 0, missed = 0, person: Pick<Shown, 'raw' | 'seen'> & { box: number[] | null } = { raw: null, seen: [1, 1], box: null };
/** Take the newest camera picture: find the person, and offer it to the models. */
function take() {
  if (!fresh) return;
  const t = fresh, began = performance.now(), pic = spare.pop() ?? Object.assign(document.createElement('canvas'), { width: W, height: H });
  let shot = 0;
  const frame = new VideoFrame(video, { timestamp: 1000 * t });      // the camera's own memory: no detour over the graphics chip
  const grab = () => { const g = pic.getContext('2d')!; g.drawImage(frame, 0, 0, W, H); shot = stamp ? readStamp(g) : video.currentTime; return pic; };
  if (tight || !person.box || latest === null || t - glanced > GLANCE) {
    const got = tracker.detect(video, t, grab);
    if (got === undefined) { spare.push(pic); frame.close(); return; }
    ease('mp', performance.now() - began);
    missed = got ? 0 : missed + 1;
    if (got) glanced = t;                        // after a miss it looks again on the next picture
    if (!got && (tight || missed >= MISSES)) person = { raw: null, seen: [1, 1], box: null };
    if (got) {
      const im = got.image, raw = Float32Array.from({ length: 2 * NH }, (_, k) => HANDLES[k >> 1].reduce((s, i) => s + (k & 1 ? im[i].y * H : im[i].x * W), 0) / HANDLES[k >> 1].length);
      person = { raw, seen: [[13, 15], [14, 16]].map(([a, b]) => (im[a].v + im[b].v) / 2), box: boxOf(im.map((q) => q.x * W), im.map((q) => q.y * H), 0.1, W, H) };
      note(rawLog, { t, v: shot, p: Array.from(raw) });
    }
  } else {     // in between, the last body shows where to look
    const at = Array.from(latest.at);
    grab(); person.box = boxOf(at.filter((_, k) => !(k & 1)), at.filter((_, k) => k & 1), 0.15, W, H);
  }
  if (lastFrame) ease('cam', t - lastFrame);
  lastFrame = t; fresh = 0;
  const { raw, seen, box } = person;
  if (box) {
    if (!tight) send(quick[turn++ % 2], '/follow?', 448, t, frame.clone(), box, W, H);
    if (samAt >= samSent ? tight || t - samSent > REST : t - samSent > 2000) {      // SAM is free, or has not answered for long
      send(sam, tight ? '/track?' : '/track?live=1&', 640, t, frame.clone(), box, W, H); samSent = t; }
  }
  frame.close();
  frames.push({ t, shot, pic, raw, seen });
  while (frames.length > 2 && t - frames[0].t > 2200) spare.push(frames.shift()!.pic);
  // tight fit: late enough for the slowest recent answer, changing slowly so that the picture keeps its pace
  let need = 0;
  for (let i = Math.max(bodies.length - 8, 1); i < bodies.length; i++) if (bodies[i].t - bodies[i - 1].t < 1000) need = Math.max(need, bodies[i].got - bodies[i - 1].t);
  if (need) late += 0.05 * (Math.min(need + 20, 1500) - late);
}

function tick() {
  requestAnimationFrame(tick);
  if (!live || video.readyState < 2) return;
  if (video.videoWidth !== W || video.videoHeight !== H) resize();
  take();
  const now = performance.now();
  let i = frames.length - 1;
  if (tight) while (i > 0 && frames[i].t > now - late) i--;
  else {   // the newest picture with its body; without one (nobody there, or the tracker stopped) the plain picture
    const k = frames.findIndex((x) => x.t === latest?.t);
    if (k >= 0 && now - frames[k].t < LOST && person.raw) i = k; else if (frames[i]?.raw && shown && now - shown.t < LOST) return;
  }
  const f = frames[i];
  if (!f || f === shown || (shown && f.t < shown.t)) return;
  shown = f; ease('late', now - f.t);
  if (!frameTex || frameTex.image.width !== W || frameTex.image.height !== H) {
    frameTex?.dispose(); frameTex = new THREE.CanvasTexture(f.pic); frameTex.colorSpace = THREE.SRGBColorSpace;
    const m = quad.material as THREE.MeshBasicMaterial; m.map = frameTex; m.needsUpdate = true;
  }
  uniforms.uPic.value = frameTex; frameTex.image = test.grab = f.pic; frameTex.needsUpdate = true;
  renderer.clear(); renderer.render(back, cam);
  if (place(i)) {
    const meat = muscles && dressed(...pair!);
    uniforms.uClear.value = meat ? 1 : 0;
    if (meat) { renderer.render(front, cam); renderer.clearDepth(); renderer.render(inside, cam); }
    renderer.render(glass, cam);
    note(log, { v: f.shot, p: Array.from(uniforms.uTo.value) });
    test.drawn?.(f.shot);
  }
  if (!f.raw && !msg.textContent) msg.textContent = 'Step into view';
  if (f.raw && msg.textContent === 'Step into view') msg.textContent = '';
}

setInterval(() => {
  if (stat.cam) hud.textContent = `${(1000 / stat.cam).toFixed(0)} frames/s · body measured ${stat.sam ? (1000 / stat.sam).toFixed(1) : '-'} times/s · picture ${(stat.late / 1000).toFixed(2)} s late`;
}, 500);

$('tight').onclick = (e) => { tight = !tight; shown = latest = null; bodies = []; stat.late = 0; (e.currentTarget as HTMLElement).setAttribute('aria-pressed', String(tight)); };
$('muscles').onclick = (e) => { muscles = !muscles; if (!muscles) msg.textContent = ''; (e.currentTarget as HTMLElement).setAttribute('aria-pressed', String(muscles)); };
$('face').onclick = (e) => { uniforms.uFace.value = 1 - uniforms.uFace.value; (e.currentTarget as HTMLElement).setAttribute('aria-pressed', String(uniforms.uFace.value > 0)); };
$('again').onclick = () => { void fetch(`${SERVER}/reset`, { method: 'POST' }); bodies = []; latest = null; };
$('start').onclick = async () => {
  if (tracker.running) { tracker.stop(); live = false; $('start').textContent = 'Start camera'; return; }
  try {
    await tracker.start(video, 'user', 1280, 720);
    canvas.classList.add('flip'); live = true; msg.textContent = 'Step back until your whole body is in view'; $('start').textContent = 'Stop camera';
  } catch (e) { msg.textContent = `Camera: ${(e as Error).message}`; }
};

try {
  await tracker.init(import.meta.env.BASE_URL, (s) => { msg.textContent = s; });
  await loadBody();
  msg.textContent = 'Ready. Press Start camera.';
  const clip = new URLSearchParams(location.search).get('clip');   // a file in web/public instead of the camera, for testing
  if (clip && /^[\w.-]+\.mp4$/.test(clip)) { video.src = import.meta.env.BASE_URL + clip; video.loop = true; await video.play(); live = true; }
  requestAnimationFrame(tick);
} catch (e) {
  msg.textContent = e instanceof TypeError ? 'The local body tracker is not running. Start studio/live_server.py, then reload.' : (e as Error).message;
}
