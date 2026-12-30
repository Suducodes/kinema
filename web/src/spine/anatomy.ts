import * as THREE from 'three';
import type { FullBodyEngine } from '../fullbody/engine';

/**
 * Anatomical muscles that move with the simulation (docs/SPINE_ARCHITECTURE.md 4.6).
 *
 * Assets (web/public/anatomy, built by blender/anatomy/extract.py + web/scripts/anatomy/build.ts): Z-Anatomy muscle,
 * bone and disc meshes (CC BY-SA 4.0, from BodyParts3D), fitted onto MyoFullBody's neutral skeleton. Each muscle
 * vertex is bound to the two nearest tendon paths of that muscle's actuators (which path, where along it, weight) and
 * to the two bodies the path runs between there.
 *
 * Per frame, on the GPU: the vertex moves with the blend of those two bodies, plus the path's own displacement away
 * from that rigid motion (wrapping, sliding), then bulges about the path: thicker when the fibres are shorter and
 * with activation. So a muscle stays on its line of action and shortens as the model's muscle does.
 * Muscles the model does not have (trapezius, serratus, transversus abdominis, ...) follow the nearest bones and
 * are drawn neutral: they carry no force in this model.
 */
export type AnatomyLook = 'muscles' | 'xray' | 'bones';

/**
 * What the anatomy follows: the skeleton's bodies and the muscles' current paths. The full-body twin gives them from
 * MuJoCo; the Motion Twin from its segment poses and muscle routes (web/src/live/anatomy.ts).
 */
export interface AnatomySource {
  /** Actuator names in the build's order (checked against the assets). */
  names: string[];
  /** Called once with the build's body order. */
  bind(bodyNames: string[]): void;
  /** Every body's world transform, 3x4 row-major [R|p] (scale included), in the build's body order. */
  bodies(out: Float32Array): void;
  /** World polyline of actuator k into `out` (x, y, z, ...); returns the number of points. */
  path(k: number, out: Float64Array): number;
  /** Body size now (the twin's scale); path lengths are compared with the build's at its own scale. */
  scale(): number;
}

/** The full-body twin: bodies and tendon paths straight from MuJoCo (model space, the page's group turns it upright). */
export function fullBodySource(e: FullBodyEngine): AnatomySource {
  const trn = e.m.actuator_trnid as Int32Array;
  return {
    names: e.actName.slice(),
    bind() { /* MuJoCo's body order is the build's */ },
    bodies(out) {
      const xp = e.d.xpos as Float64Array, xm = e.d.xmat as Float64Array;
      for (let b = 0; b < xp.length / 3; b++) for (let i = 0; i < 3; i++) { out[12 * b + 4 * i] = xm[9 * b + 3 * i]; out[12 * b + 4 * i + 1] = xm[9 * b + 3 * i + 1]; out[12 * b + 4 * i + 2] = xm[9 * b + 3 * i + 2]; out[12 * b + 4 * i + 3] = xp[3 * b + i]; }
    },
    path(k, out) {
      const d = e.d, wa = d.ten_wrapadr as Int32Array, wn = d.ten_wrapnum as Int32Array, wo = d.wrap_obj as Int32Array, wx = d.wrap_xpos as Float64Array;
      const t = trn[2 * k], a0 = wa[t], n = wn[t];
      let np = 0;
      for (let q = a0; q < a0 + n; q++) { if (wo[q] === -2) { if (np >= 2) break; continue; } if (np >= 64) break; out[3 * np] = wx[3 * q]; out[3 * np + 1] = wx[3 * q + 1]; out[3 * np + 2] = wx[3 * q + 2]; np++; }
      return np;
    },
    scale: () => 1,
  };
}
const NIOSH_AL = 3400, NIOSH_MPL = 6400;

interface Header { arrays: Record<string, { off: number; len: number; type: string }>; [k: string]: unknown }
/** Bump when a muscles_lod*.bin changes: browsers keep the old file by its address and would show it with the new code. */
const MUSCLES_V = 3;
async function fetchBin(url: string) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const all = await res.arrayBuffer(), h = new Uint8Array(all, 0, 2);
  const buf = h[0] === 0x1f && h[1] === 0x8b ? await new Response(new Blob([all]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : all;
  const hl = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))) as Header;
  const base = 4 + hl + ((4 - ((4 + hl) % 4)) % 4);
  const T: Record<string, new (b: ArrayBuffer, o: number, n: number) => ArrayBufferView> = { Float32Array, Uint32Array, Uint16Array, Int8Array, Uint8Array };
  const get = <A extends ArrayBufferView>(name: string) => {
    const a = head.arrays[name], C = T[a.type] as unknown as { BYTES_PER_ELEMENT: number; new (b: ArrayBuffer, o: number, n: number): A };
    return new C(buf, base + a.off, a.len / C.BYTES_PER_ELEMENT);
  };
  return { head, get };
}

/** Shared by every material in the cut-open view: the slice plane (normal points to the discarded, lateral side), the window sphere and the medial bound. */
const CUT_FRAG = /* glsl */`
  uniform float uCutOn; uniform vec3 uCutPt; uniform vec3 uCutN; uniform vec3 uCutC; uniform vec2 uCutR; uniform vec3 uCutPt2; uniform vec3 uCutN2; uniform vec3 uCutW; varying vec3 vCutP;
  /* the slice is two planes, thigh side (femur) and shank side (tibia), blended across the joint so it bends with the knee */
  bool cutAway(vec3 p) {
    if (uCutOn < 0.5) return false;
    float sF = smoothstep(-0.025, 0.025, dot(p - uCutC, uCutW));
    float d = mix(dot(p - uCutPt, uCutN), dot(p - uCutPt2, uCutN2), sF);
    return d > 0.0 || d < -uCutR.y || length(p - uCutC) > uCutR.x;
  }
  float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float vnoise(vec3 x) {
    vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
  }
  /* the cut face of a muscle: dark red with fine fibre bundles and pale connective lines */
  vec3 muscleCap(vec3 p, float u) {
    float n = vnoise(p * 700.0), m = vnoise(p * 170.0 + 3.0);
    vec3 c = mix(vec3(0.30, 0.025, 0.03), vec3(0.55, 0.075, 0.07), 0.3 + 0.7 * n);
    float line = smoothstep(0.70, 0.76, m);
    return mix(c, vec3(0.72, 0.42, 0.34), 0.28 * line);
  }
`;

export class AnatomyView {
  readonly group = new THREE.Group();
  look: AnatomyLook = 'muscles';
  ready = false;
  /** Four-bone (Blender-rigged) skin: the vertices already follow the bones, so the path adds no displacement. */
  private skin4 = false;
  readonly boneBodies = new Set<number>();          // bodies drawn with Z-Anatomy bones (hide the model's own there)
  private ns = 16; private nu = 0; private nbody = 0;
  private bodyNeutralInv = new Float32Array(0);     // per body: 3x4 inverse of the neutral transform
  private bodyM = new Float32Array(0);              // per body, then per pull: current * neutral^-1, 3x4 row-major
  /** Tendon pulls (scripts/anatomy/build.ts): move with `from`, carried along by the travel of the point `at` on `to`; with `axis`, turned half as far as `to` about the joint `at`. */
  private pulls: { from: number; to: number; at: number[]; axis?: number[] }[] = [];
  private half = { F: new THREE.Matrix3(), T: new THREE.Matrix3(), R: new THREE.Matrix4(), q: new THREE.Quaternion(), a: new THREE.Vector3(), d: new THREE.Vector3() };
  private bodyTex!: THREE.DataTexture; private pathTex!: THREE.DataTexture;
  private pathP0: Float32Array<ArrayBufferLike> = new Float32Array(0); private pathBa: Uint8Array<ArrayBufferLike> = new Uint8Array(0); private pathBb: Uint8Array<ArrayBufferLike> = new Uint8Array(0); private pathAl: Float32Array<ArrayBufferLike> = new Float32Array(0); private pathL: Float32Array<ArrayBufferLike> = new Float32Array(0);
  private muscles!: THREE.Mesh; private mat!: THREE.MeshPhysicalMaterial; private glass!: THREE.ShaderMaterial;
  private bones: { mesh: THREE.Mesh; body: number }[] = [];
  private discs: { name: string; mesh: THREE.Mesh; lower: number; upper: number; p0: Float32Array; al: Float32Array }[] = [];
  private discMat = new Map<string, THREE.MeshPhysicalMaterial>();
  private boneMat = new THREE.MeshPhysicalMaterial({ color: 0xece3d0, roughness: 0.48, clearcoat: 0.2, clearcoatRoughness: 0.5, sheen: 0.3, sheenColor: new THREE.Color(0xfff2dc) });
  private spineMat = new THREE.MeshPhysicalMaterial({ color: 0xece3d0, roughness: 0.45, clearcoat: 0.25, emissive: new THREE.Color(0x48ffb0), emissiveIntensity: 0 });
  private boneGlass = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { uColor: { value: new THREE.Color(0.75, 0.88, 1.0) } },
    vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix*vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }',
    fragmentShader: 'uniform vec3 uColor; varying vec3 vN; varying vec3 vV; void main(){ float rim = 1.0-abs(dot(normalize(vN),normalize(vV))); gl_FragColor = vec4(uColor, 0.05+0.55*pow(rim,2.0)); }',
  });
  /** Names of the muscles (Z-Anatomy) with their model actuators. */
  muscleInfo: { name: string; acts: string[] }[] = [];
  stats = { verts: 0, tris: 0, bytes: 0, lod: 0 };

  /** The names of the bodies whose bones are drawn here (hide the model's own there). */
  boneBodyNames = new Set<string>();
  private bodyNames: string[] = [];
  /** Cut-open view of one joint: a sagittal slice through the knee, the lateral half and the far leg cut away. All in group-local space. */
  private cut = { uCutOn: { value: 0 }, uCutPt: { value: new THREE.Vector3() }, uCutN: { value: new THREE.Vector3(-1, 0, 0) }, uCutC: { value: new THREE.Vector3() }, uCutPt2: { value: new THREE.Vector3() }, uCutN2: { value: new THREE.Vector3(-1, 0, 0) }, uCutW: { value: new THREE.Vector3(0, 1, 0) }, uCutR: { value: new THREE.Vector2(0.16, 0.075) } };
  cutaway = false;
  private knee: THREE.Mesh | null = null;
  private kneeAnchors: Record<string, [number, number, number]> = {};
  private lenScale0 = 1;
  private worldM = new Float32Array(0);
  private uTime = { value: 0 }; private uFire = { value: 0 };

  constructor(private readonly src: AnatomySource) {}

  /** Travelling light along the fibres, faster with activation (the Motion Twin's "firing"). */
  setFire(on: boolean, t: number) { this.uFire.value = on ? 1 : 0; this.uTime.value = t; }

  /** `dir`: the folder of the assets under `base` ('anatomy', or 'anatomy/live' for the Motion Twin). */
  async load(base: string, lod: 0 | 1, dir = 'anatomy') {
    const [sh, ml] = await Promise.all([fetchBin(`${base}${dir}/shared.bin`), fetchBin(`${base}${dir}/muscles_lod${lod}.bin?v=${MUSCLES_V}`)]);
    const H = sh.head as Header & { ns: number; nbody: number; nu: number; acts: string[]; box: { lo: number[]; size: number[] }; discs: string[]; muscles: { name: string; acts: string[] }[]; bodyNames: string[]; boneBodies: string[]; scaleK?: number };
    this.ns = H.ns; this.nbody = H.nbody; this.nu = H.nu; this.muscleInfo = H.muscles;
    this.bodyNames = H.bodyNames; this.boneBodyNames = new Set(H.boneBodies); this.lenScale0 = H.scaleK ?? 1;
    if (this.nu !== this.src.names.length) throw new Error('anatomy: actuator count does not match the model');
    // actuator order must match: check names
    for (let i = 0; i < this.nu; i++) if (H.acts[i] !== this.src.names[i]) throw new Error(`anatomy: actuator ${i} is ${H.acts[i]}, model has ${this.src.names[i]}`);
    this.src.bind(H.bodyNames);
    this.worldM = new Float32Array(12 * this.nbody);
    this.pathP0 = sh.get<Float32Array>('pathP'); this.pathBa = sh.get<Uint8Array>('pathBa'); this.pathBb = sh.get<Uint8Array>('pathBb'); this.pathAl = sh.get<Float32Array>('pathAl'); this.pathL = sh.get<Float32Array>('pathL');
    const bn = sh.get<Float32Array>('bodyNeutral');
    this.bodyNeutralInv = new Float32Array(12 * this.nbody); this.pulls = (ml.head.pulls as typeof this.pulls | undefined) ?? [];
    const rows = this.nbody + this.pulls.length;
    this.bodyM = new Float32Array(12 * rows);
    for (let b = 0; b < this.nbody; b++) {
      const p = bn.subarray(12 * b, 12 * b + 3), R = bn.subarray(12 * b + 3, 12 * b + 12), o = this.bodyNeutralInv.subarray(12 * b, 12 * b + 12);
      // inverse of [R p] (R may carry a scale): [R^-1, -R^-1 p]
      const c0 = R[4] * R[8] - R[5] * R[7], c1 = R[2] * R[7] - R[1] * R[8], c2 = R[1] * R[5] - R[2] * R[4];
      const det = R[0] * c0 + R[3] * c1 + R[6] * c2 || 1;
      const I = [c0, c1, c2, R[5] * R[6] - R[3] * R[8], R[0] * R[8] - R[2] * R[6], R[2] * R[3] - R[0] * R[5], R[3] * R[7] - R[4] * R[6], R[1] * R[6] - R[0] * R[7], R[0] * R[4] - R[1] * R[3]].map((v) => v / det);
      for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) o[4 * i + j] = I[3 * i + j]; o[4 * i + 3] = -(I[3 * i] * p[0] + I[3 * i + 1] * p[1] + I[3 * i + 2] * p[2]); }
    }
    // textures
    this.bodyTex = new THREE.DataTexture(this.bodyData = new Float32Array(4 * 3 * rows), 3, rows, THREE.RGBAFormat, THREE.FloatType);
    this.pathTex = new THREE.DataTexture(this.pathData = new Float32Array(4 * 2 * this.ns * this.nu), 2 * this.ns, this.nu, THREE.RGBAFormat, THREE.FloatType);
    for (const t of [this.bodyTex, this.pathTex]) { t.magFilter = t.minFilter = THREE.NearestFilter; t.generateMipmaps = false; t.needsUpdate = true; }
    this.buildMuscles(ml, H.box, lod);
    this.buildBones(sh, H.box);
    this.buildDiscs(sh, H.discs);
    this.stats.bytes = 0;
    this.ready = true;
    this.setLook(this.look);
  }

  private buildMuscles(ml: Awaited<ReturnType<typeof fetchBin>>, box: { lo: number[]; size: number[] }, lod: number) {
    const pos = ml.get<Uint16Array>('pos'), nrm = ml.get<Int8Array>('nrm'), k = ml.get<Uint16Array>('k'), u = ml.get<Uint16Array>('u'), w = ml.get<Uint8Array>('w'), b = ml.get<Uint8Array>('b');
    const idx16 = ml.get<Uint16Array>('idx'), ranges = ml.get<Uint32Array>('ranges');
    const nm = ranges.length / 4, idx = new Uint32Array(idx16.length), mid = new Float32Array(pos.length / 3);
    for (let m = 0; m < nm; m++) {
      const v0 = ranges[4 * m], nv = ranges[4 * m + 1], i0 = ranges[4 * m + 2], ni = ranges[4 * m + 3];
      for (let i = 0; i < ni; i++) idx[i0 + i] = idx16[i0 + i] + v0;
      mid.fill(m, v0, v0 + nv);
    }
    this.attr = { pos, k, u, w, b, idx, box };
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3, true));
    g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3, true));
    g.setAttribute('aK', new THREE.BufferAttribute(k, 2, false));
    g.setAttribute('aU', new THREE.BufferAttribute(u, 2, true));
    g.setAttribute('aW', new THREE.BufferAttribute(w, 1, true));
    g.setAttribute('aB', new THREE.BufferAttribute(b, 4, false));
    // four-bone skin weights (made in Blender) when the asset has them, else the two-body blend in aB
    const skin4 = !!ml.head.arrays.sb;
    this.skin4 = skin4;
    if (skin4) { g.setAttribute('aS', new THREE.BufferAttribute(ml.get<Uint8Array>('sb'), 4, false)); g.setAttribute('aSW', new THREE.BufferAttribute(ml.get<Uint8Array>('sw'), 4, true)); }
    g.setAttribute('aM', new THREE.BufferAttribute(mid, 1));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    this.stats = { verts: pos.length / 3, tris: idx.length / 3, bytes: 0, lod };
    const uniforms = this.uniforms = {
      uBody: { value: this.bodyTex }, uPath: { value: this.pathTex }, uNS: { value: this.ns },
      uBoxLo: { value: new THREE.Vector3(...box.lo) }, uBoxSize: { value: new THREE.Vector3(...box.size) },
      uXray: { value: 0 }, uHi: { value: -1 }, uTime: this.uTime, uFire: this.uFire, ...this.cut,
    };
    const SKIN = /* glsl */`
      uniform highp sampler2D uBody; uniform highp sampler2D uPath; uniform float uNS; uniform vec3 uBoxLo; uniform vec3 uBoxSize; uniform float uHi;
      attribute vec2 aK; attribute vec2 aU; attribute float aW; attribute vec4 aB; attribute float aM;
      ${skin4 ? 'attribute vec4 aS; attribute vec4 aSW;' : ''}
      varying float vAct; varying float vU; varying float vMapped; varying float vHi; varying vec3 vCutP;
      mat4 bodyMat(float b) {
        int i = int(b + 0.5);
        vec4 r0 = texelFetch(uBody, ivec2(0, i), 0), r1 = texelFetch(uBody, ivec2(1, i), 0), r2 = texelFetch(uBody, ivec2(2, i), 0);
        return mat4(r0.x, r1.x, r2.x, 0.0, r0.y, r1.y, r2.y, 0.0, r0.z, r1.z, r2.z, 0.0, r0.w, r1.w, r2.w, 1.0);
      }
      void pathAt(float k, float u, out vec3 P, out vec3 D, out float bul, out float act) {
        float s = clamp(u, 0.0, 1.0) * (uNS - 1.0); float i0 = min(floor(s), uNS - 2.0); float f = s - i0; int i = int(i0); int row = int(k + 0.5);
        vec4 a0 = texelFetch(uPath, ivec2(2 * i, row), 0), a1 = texelFetch(uPath, ivec2(2 * i + 2, row), 0);
        vec4 d0 = texelFetch(uPath, ivec2(2 * i + 1, row), 0), d1 = texelFetch(uPath, ivec2(2 * i + 3, row), 0);
        P = mix(a0.xyz, a1.xyz, f); bul = mix(a0.w, a1.w, f); D = mix(d0.xyz, d1.xyz, f); act = mix(d0.w, d1.w, f);
      }`;
    const BEGIN = /* glsl */`
      vec3 p0 = uBoxLo + position * uBoxSize;
      ${skin4 ? 'mat4 Mb = (bodyMat(aS.x) * aSW.x + bodyMat(aS.y) * aSW.y + bodyMat(aS.z) * aSW.z + bodyMat(aS.w) * aSW.w) / max(aSW.x + aSW.y + aSW.z + aSW.w, 1e-4);' : 'float al = aB.z / 255.0; mat4 Mb = bodyMat(aB.x) * (1.0 - al) + bodyMat(aB.y) * al;'}
      vec3 transformed = (Mb * vec4(p0, 1.0)).xyz;
      vAct = 0.0; vMapped = 0.0; vU = aU.x; vHi = abs(aM - uHi) < 0.5 ? 1.0 : 0.0;
      if (aW > 0.0) {
        vec3 P1, D1, P2, D2; float b1, b2, a1, a2;
        pathAt(aK.x, aU.x, P1, D1, b1, a1); pathAt(aK.y, aU.y, P2, D2, b2, a2);
        float w1 = aW, w2 = 1.0 - aW;
        transformed += w1 * D1 + w2 * D2;
        vec3 c = w1 * P1 + w2 * P2;
        transformed = c + (transformed - c) * (w1 * b1 + w2 * b2);
        vMapped = aB.w > 0.5 ? 0.0 : 1.0; vAct = (w1 * a1 + w2 * a2) * vMapped;
      }
      vCutP = transformed;`;
    const NORMAL = /* glsl */`
      ${skin4 ? 'mat4 MbN = (bodyMat(aS.x) * aSW.x + bodyMat(aS.y) * aSW.y + bodyMat(aS.z) * aSW.z + bodyMat(aS.w) * aSW.w) / max(aSW.x + aSW.y + aSW.z + aSW.w, 1e-4);' : 'float alN = aB.z / 255.0; mat4 MbN = bodyMat(aB.x) * (1.0 - alN) + bodyMat(aB.y) * alN;'}
      vec3 objectNormal = normalize(mat3(MbN) * normal);
      #ifdef USE_TANGENT
      vec3 objectTangent = vec3(1.0, 0.0, 0.0);
      #endif`;
    const HEAT = /* glsl */`vec3 heat(float t){ return t < 0.33 ? mix(vec3(0.02,0.05,0.14), vec3(0.1,0.25,0.7), t/0.33) : t < 0.66 ? mix(vec3(0.1,0.25,0.7), vec3(0.95,0.3,0.08), (t-0.33)/0.33) : mix(vec3(0.95,0.3,0.08), vec3(1.0,0.92,0.7), (t-0.66)/0.34); }`;
    this.mat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.55, sheen: 0.8, sheenColor: new THREE.Color(0.95, 0.6, 0.55), sheenRoughness: 0.4, clearcoat: 0.15, clearcoatRoughness: 0.6 });
    this.mat.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, uniforms);
      s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\n${SKIN}`)
        .replace('#include <beginnormal_vertex>', NORMAL).replace('#include <begin_vertex>', BEGIN);
      s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying float vAct; varying float vU; varying float vMapped; varying float vHi; uniform float uTime; uniform float uFire;\n${HEAT}\n${CUT_FRAG}`)
        .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>\n if (cutAway(vCutP)) discard;`)
        .replace('#include <color_fragment>', `#include <color_fragment>
          float w = clamp(vAct / 0.45, 0.0, 1.0);
          float fibre = 0.9 + 0.1 * sin(vU * 260.0);
          vec3 rest = mix(vec3(0.55, 0.42, 0.40), vec3(0.42, 0.11, 0.09), vMapped);
          diffuseColor.rgb = mix(rest, vec3(0.95, 0.26, 0.12), w * vMapped) * fibre;
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 1.0, 0.8), 0.55 * vHi);
          if (uCutOn > 0.5 && !gl_FrontFacing) diffuseColor.rgb = muscleCap(vCutP, vU);`)
        .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
          float band = pow(0.5 + 0.5 * sin((vU * 3.0 - uTime * (0.8 + 3.5 * w)) * 6.2832), 14.0);
          totalEmissiveRadiance += vec3(0.95, 0.26, 0.1) * 0.45 * w * w * vMapped + vec3(0.2, 0.9, 0.6) * 0.5 * vHi + vec3(1.0, 0.42, 0.14) * uFire * w * band * vMapped * 0.9;`);
    };
    this.glass = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms,
      vertexShader: `${SKIN}\nvarying vec3 vN; varying vec3 vV;\nvoid main(){\n${BEGIN}\n${NORMAL}\n vec4 mv = modelViewMatrix * vec4(transformed, 1.0); vN = normalize(normalMatrix * objectNormal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `varying float vAct; varying float vU; varying float vMapped; varying float vHi; varying vec3 vN; varying vec3 vV;\n${HEAT}\nvoid main(){
        float rim = 1.0 - abs(dot(normalize(vN), normalize(vV)));
        float t = clamp(vAct / 0.5, 0.0, 1.0) * vMapped;
        vec3 c = mix(vec3(0.16, 0.3, 0.42), heat(0.82 * t), smoothstep(0.02, 0.15, t));
        c = mix(c, vec3(0.4, 1.0, 0.75), vHi);
        gl_FragColor = vec4(c * (0.04 + 0.5 * pow(rim, 2.2) + 0.22 * t), 1.0); }`,
    });
    this.muscles = new THREE.Mesh(g, this.mat);
    this.muscles.frustumCulled = false;
    this.group.add(this.muscles);
  }

  private buildBones(sh: Awaited<ReturnType<typeof fetchBin>>, box: { lo: number[]; size: number[] }) {
    const pos = sh.get<Uint16Array>('bonePos'), nrm = sh.get<Int8Array>('boneNrm'), idx = sh.get<Uint16Array>('boneIdx'), r = sh.get<Uint32Array>('boneRanges');
    const names = (sh.head as unknown as { bones: string[] }).bones;
    const SPINE = /^(Vertebra L|Sacrum|Coccyx)/;
    for (let i = 0; i < r.length / 5; i++) {
      const v0 = r[5 * i], nv = r[5 * i + 1], i0 = r[5 * i + 2], ni = r[5 * i + 3], body = r[5 * i + 4];
      const p = new Float32Array(3 * nv);
      for (let v = 0; v < 3 * nv; v++) { const a = v % 3; p[v] = box.lo[a] + (pos[3 * v0 + v] / 65535) * box.size[a]; }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(p, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(Float32Array.from(nrm.subarray(3 * v0, 3 * (v0 + nv)), (x) => x / 127), 3));
      g.setIndex(new THREE.BufferAttribute(Uint32Array.from(idx.subarray(i0, i0 + ni)), 1));
      const mesh = new THREE.Mesh(g, SPINE.test(names[i]) ? this.spineMat : this.boneMat);
      mesh.matrixAutoUpdate = false; mesh.userData.spine = SPINE.test(names[i]);
      this.bones.push({ mesh, body }); this.boneBodies.add(body); this.group.add(mesh);
    }
  }

  private buildDiscs(sh: Awaited<ReturnType<typeof fetchBin>>, names: string[]) {
    const pos = sh.get<Float32Array>('discPos'), nrm = sh.get<Int8Array>('discNrm'), idx = sh.get<Uint16Array>('discIdx'), al = sh.get<Float32Array>('discAl'), r = sh.get<Uint32Array>('discRanges');
    names.forEach((name, i) => {
      const v0 = r[6 * i], nv = r[6 * i + 1], i0 = r[6 * i + 2], ni = r[6 * i + 3];
      const g = new THREE.BufferGeometry();
      const p0 = Float32Array.from(pos.subarray(3 * v0, 3 * (v0 + nv)));
      g.setAttribute('position', new THREE.BufferAttribute(p0.slice(), 3).setUsage(THREE.DynamicDrawUsage));
      g.setAttribute('normal', new THREE.BufferAttribute(Float32Array.from(nrm.subarray(3 * v0, 3 * (v0 + nv)), (x) => x / 127), 3));
      g.setIndex(new THREE.BufferAttribute(Uint32Array.from(idx.subarray(i0, i0 + ni)), 1));
      const mat = new THREE.MeshPhysicalMaterial({ color: 0xbfd7cf, roughness: 0.35, clearcoat: 0.6, transmission: 0, emissive: new THREE.Color(0), emissiveIntensity: 1 });
      this.discMat.set(name, mat);
      const mesh = new THREE.Mesh(g, mat); mesh.frustumCulled = false;
      this.discs.push({ name, mesh, lower: r[6 * i + 4], upper: r[6 * i + 5], p0, al: Float32Array.from(al.subarray(v0, v0 + nv)) });
      this.group.add(mesh);
    });
  }

  setLook(l: AnatomyLook) {
    this.look = l;
    if (!this.ready) return;
    this.muscles.visible = l !== 'bones';
    this.muscles.material = l === 'xray' ? this.glass : this.mat;
    this.muscles.renderOrder = l === 'xray' ? 2 : 0;
    for (const b of this.bones) b.mesh.material = l === 'xray' ? (b.mesh.userData.spine ? this.spineMat : this.boneGlass) : (b.mesh.userData.spine ? this.spineMat : this.boneMat);
    this.spineMat.emissiveIntensity = l === 'xray' ? 0.35 : 0;
    // in x-ray the discs draw over the bones so the loaded ones read at a glance
    for (const d of this.discs) { const m = d.mesh.material as THREE.MeshPhysicalMaterial; m.depthTest = l !== 'xray'; m.transparent = l === 'xray'; m.opacity = l === 'xray' ? 0.92 : 1; d.mesh.renderOrder = l === 'xray' ? 5 : 0; m.needsUpdate = true; }
    if (this.cutaway) {   // the cut-open view draws its own, finer bones and joint parts
      this.muscles.visible = true; this.muscles.material = this.mat; this.muscles.renderOrder = 0;
      for (const b of this.bones) b.mesh.visible = false;
      for (const d of this.discs) d.mesh.visible = false;
    } else { for (const b of this.bones) b.mesh.visible = true; for (const d of this.discs) d.mesh.visible = true; }
  }

  // ---- cut-open joint view (knee) ----

  /** A point given in a body's neutral frame, where the body is now (group-local). */
  private bodyPoint(name: string, p: ArrayLike<number>, out = new THREE.Vector3()) {
    const b = this.bodyNames.indexOf(name); if (b < 0) return out.set(p[0], p[1], p[2]);
    const o = 12 * b, M = this.bodyM;
    return out.set(M[o] * p[0] + M[o + 1] * p[1] + M[o + 2] * p[2] + M[o + 3], M[o + 4] * p[0] + M[o + 5] * p[1] + M[o + 6] * p[2] + M[o + 7], M[o + 8] * p[0] + M[o + 9] * p[1] + M[o + 10] * p[2] + M[o + 11]);
  }
  private bodyDir(name: string, d: ArrayLike<number>, out = new THREE.Vector3()) {
    const b = this.bodyNames.indexOf(name); if (b < 0) return out.set(d[0], d[1], d[2]);
    const o = 12 * b, M = this.bodyM;
    return out.set(M[o] * d[0] + M[o + 1] * d[1] + M[o + 2] * d[2], M[o + 4] * d[0] + M[o + 5] * d[1] + M[o + 6] * d[2], M[o + 8] * d[0] + M[o + 9] * d[1] + M[o + 10] * d[2]).normalize();
  }
  /** Where a knee part (by its name) is now, for labels; null when the knee assets are not loaded. */
  kneePoint(part: string, out = new THREE.Vector3()): THREE.Vector3 | null {
    const a = this.kneeAnchors[part]; if (!a) return null;
    const body = /^(Femur|Femoral|Quadriceps|Popliteal)/.test(part) ? 'femur_R' : /^Patella/.test(part) ? 'patella_R' : 'tibia_R';
    return this.bodyPoint(body, a, out);
  }
  get kneeLoaded() { return !!this.knee; }
  /** Unit normal of the cut plane, pointing to the lateral (removed) side. */
  cutNormal(out: THREE.Vector3) { return out.copy(this.cut.uCutN.value); }

  /** Fetch the knee parts (bone, cartilage, menisci, ligaments, fat pad, tendons, vessels, nerves) and skin them to femur / patella / tibia. */
  async loadKnee(base: string, dir = 'anatomy/live') {
    const kb = await fetchBin(`${base}${dir}/knee.bin`);
    const H = kb.head as unknown as { box: { lo: number[]; size: number[] }; anchors: Record<string, [number, number, number]> };
    this.kneeAnchors = H.anchors;
    const pos = kb.get<Uint16Array>('pos'), nrm = kb.get<Int8Array>('nrm'), sb = kb.get<Uint8Array>('sb'), sw = kb.get<Uint8Array>('sw'), cls = kb.get<Uint8Array>('cls'), li = kb.get<Uint16Array>('idx'), r = kb.get<Uint32Array>('ranges');
    const idx = new Uint32Array(li.length);
    for (let p = 0; p < r.length / 4; p++) { const v0 = r[4 * p], i0 = r[4 * p + 2], ni = r[4 * p + 3]; for (let i = 0; i < ni; i++) idx[i0 + i] = li[i0 + i] + v0; }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3, true));
    g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3, true));
    g.setAttribute('aS', new THREE.BufferAttribute(sb, 4, false));
    g.setAttribute('aSW', new THREE.BufferAttribute(sw, 4, true));
    g.setAttribute('aC', new THREE.BufferAttribute(cls, 1, false));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const u = { uBody: { value: this.bodyTex }, uKBoxLo: { value: new THREE.Vector3(...H.box.lo) }, uKBoxSize: { value: new THREE.Vector3(...H.box.size) }, ...this.cut };
    const mat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.5, side: THREE.DoubleSide });
    mat.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, u);
      const MB = 'mat4 Mb = (bodyMat(aS.x) * aSW.x + bodyMat(aS.y) * aSW.y + bodyMat(aS.z) * aSW.z + bodyMat(aS.w) * aSW.w) / max(aSW.x + aSW.y + aSW.z + aSW.w, 1e-4);';
      s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>
        uniform highp sampler2D uBody; uniform vec3 uKBoxLo; uniform vec3 uKBoxSize; attribute vec4 aS; attribute vec4 aSW; attribute float aC; varying float vC; varying vec3 vCutP;
        mat4 bodyMat(float b) {
          int i = int(b + 0.5);
          vec4 r0 = texelFetch(uBody, ivec2(0, i), 0), r1 = texelFetch(uBody, ivec2(1, i), 0), r2 = texelFetch(uBody, ivec2(2, i), 0);
          return mat4(r0.x, r1.x, r2.x, 0.0, r0.y, r1.y, r2.y, 0.0, r0.z, r1.z, r2.z, 0.0, r0.w, r1.w, r2.w, 1.0);
        }`)
        .replace('#include <beginnormal_vertex>', `${MB} vec3 objectNormal = normalize(mat3(Mb) * normal);`)
        .replace('#include <begin_vertex>', `vec3 transformed = (Mb * vec4(uKBoxLo + position * uKBoxSize, 1.0)).xyz; vC = aC; vCutP = transformed;`)
        // the joint parts sit inside the muscle meshes' own volume: pull them ~3 cm toward the camera in depth only, so the exposed cut shows them, not the muscle surface hugging them
        .replace('#include <project_vertex>', `#include <project_vertex>\n gl_Position.z -= 0.003 / gl_Position.w;`);
      s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying float vC;\n${CUT_FRAG}`)
        .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>\n if (cutAway(vCutP)) discard;`)
        .replace('#include <color_fragment>', `#include <color_fragment>
          int kc = int(vC + 0.5);
          bool back = uCutOn > 0.5 && !gl_FrontFacing;
          float nz = vnoise(vCutP * 360.0), nz2 = vnoise(vCutP * 90.0);
          vec3 col;
          if (kc == 0) col = back ? mix(vec3(0.90, 0.84, 0.70), vec3(0.99, 0.96, 0.88), 0.35 + 0.65 * nz) * (1.0 - 0.18 * smoothstep(0.55, 0.8, nz2)) : vec3(0.90, 0.85, 0.72);              // bone: cut face is cancellous
          else if (kc == 1) col = vec3(0.70, 0.86, 0.92);                                                                                         // articular cartilage, glassy blue-white
          else if (kc == 2) col = vec3(0.88, 0.80, 0.55) * (0.9 + 0.1 * nz2);                                                                     // ligament
          else if (kc == 3) col = vec3(0.93, 0.90, 0.80);                                                                                         // tendon
          else if (kc == 4) col = vec3(0.86, 0.78, 0.64);                                                                                         // meniscus
          else if (kc == 5) col = back ? vec3(0.95, 0.74, 0.26) : vec3(0.97, 0.80, 0.34) * (0.92 + 0.08 * nz2);                                  // fat pad
          else if (kc == 6) col = vec3(0.78, 0.05, 0.06);                                                                                         // artery
          else if (kc == 7) col = vec3(0.20, 0.27, 0.62);                                                                                         // vein
          else col = vec3(0.96, 0.82, 0.18);                                                                                                      // nerve
          diffuseColor.rgb = col;`)
        .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
          roughnessFactor = kc == 1 ? 0.18 : kc == 4 ? 0.34 : kc == 6 || kc == 7 ? 0.28 : kc == 5 ? 0.5 : 0.46;`);
    };
    this.knee = new THREE.Mesh(g, mat);
    this.knee.frustumCulled = false; this.knee.visible = this.cutaway;
    this.group.add(this.knee);
  }

  /** Switch the cut-open knee view on or off (needs `loadKnee` first). */
  setCutaway(on: boolean) {
    if (on && !this.knee) return;
    this.cutaway = on; this.cut.uCutOn.value = on ? 1 : 0;
    this.mat.side = on ? THREE.DoubleSide : THREE.FrontSide; this.mat.needsUpdate = true;
    if (this.knee) this.knee.visible = on;
    this.setLook(this.look);
    if (on) this.updateCut();
  }

  /** The slice follows the tibia: through the knee's middle, normal along the tibia's lateral axis. */
  private updateCut() {
    const c = this.kneeAnchors['Tibial cartilage'], a = this.kneeAnchors['Anterior cruciate ligament']; if (!c || !a) return;
    this.bodyPoint('tibia_R', a, this.cut.uCutPt.value);
    this.bodyPoint('tibia_R', c, this.cut.uCutC.value);
    this.bodyDir('tibia_R', [-1, 0, 0], this.cut.uCutN.value);
    this.bodyPoint('femur_R', a, this.cut.uCutPt2.value);
    this.bodyDir('femur_R', [-1, 0, 0], this.cut.uCutN2.value);
    // thigh side of the joint: along (hip direction - ankle direction); standing, that is straight up
    this.bodyDir('femur_R', [0, 1, 0], this.cut.uCutW.value);
    const dT = this.bodyDir('tibia_R', [0, -1, 0], new THREE.Vector3());
    this.cut.uCutW.value.sub(dT);
    if (this.cut.uCutW.value.lengthSq() < 1e-6) this.cut.uCutW.value.set(0, 1, 0); else this.cut.uCutW.value.normalize();
  }

  /** Highlight one muscle (index into muscleInfo) or none (-1). */
  highlight(m: number) { if (this.uniforms) this.uniforms.uHi.value = m; }
  private uniforms: { uHi: { value: number } } & Record<string, { value: unknown }> | null = null;

  /** Colour the discs whose compression (N) is known; the others stay neutral. */
  setDiscLoads(loads: Record<string, number>) {
    for (const [name, mat] of this.discMat) {
      const n = loads[name];
      if (n === undefined || !Number.isFinite(n)) { mat.color.setHex(0xbfd7cf); mat.emissive.setHex(this.look === 'xray' ? 0x30403c : 0); continue; }
      const c = discColor(n);
      mat.color.copy(c); mat.emissive.copy(c).multiplyScalar(this.look === 'xray' ? 1.4 : 0.45);
    }
  }

  /** Per frame, after the engine step: body transforms, tendon paths, activations. */
  update(act: Float32Array) {
    if (!this.ready) return;
    const M = this.bodyM, Ni = this.bodyNeutralInv, W = this.worldM, bt = this.bodyData;
    this.src.bodies(W);
    for (let b = 0; b < this.nbody; b++) {
      const w = 12 * b;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 4; j++) M[w + 4 * i + j] = W[w + 4 * i] * Ni[w + j] + W[w + 4 * i + 1] * Ni[w + 4 + j] + W[w + 4 * i + 2] * Ni[w + 8 + j];
        M[w + 4 * i + 3] += W[w + 4 * i + 3];
      }
    }
    this.pulls.forEach(({ from, to, at, axis }, k) => {
      const f = 12 * from, t = 12 * to, o = 12 * (this.nbody + k);
      if (axis) {
        const { F, T, R, q, a, d } = this.half;
        F.set(M[f], M[f + 1], M[f + 2], M[f + 4], M[f + 5], M[f + 6], M[f + 8], M[f + 9], M[f + 10]);
        T.set(M[t], M[t + 1], M[t + 2], M[t + 4], M[t + 5], M[t + 6], M[t + 8], M[t + 9], M[t + 10]);
        a.fromArray(axis); d.copy(a).applyMatrix3(T).applyMatrix3(F.clone().invert()).normalize();   // the arm's direction now, seen from the trunk
        const up = 1 - a.dot(d);   // straight up, half-way is undefined: lean it outward and a little forward
        d.add(a); d.x += 0.2 * up * Math.sign(at[0]); d.z += 0.07 * up;
        R.makeRotationFromQuaternion(q.setFromUnitVectors(a, d.normalize()));
        T.setFromMatrix4(R).premultiply(F);
        const e = T.elements, short = -0.3 * up;   // and it shortens along the arm as the arm rises
        for (let i = 0; i < 3; i++) { const g = short * (e[i] * a.x + e[3 + i] * a.y + e[6 + i] * a.z); e[i] += g * a.x; e[3 + i] += g * a.y; e[6 + i] += g * a.z; }
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) M[o + 4 * i + j] = e[3 * j + i];
          M[o + 4 * i + 3] = M[f + 4 * i + 3] + (M[f + 4 * i] - e[i]) * at[0] + (M[f + 4 * i + 1] - e[3 + i]) * at[1] + (M[f + 4 * i + 2] - e[6 + i]) * at[2];
        }
        return;
      }
      for (let i = 0; i < 12; i++) M[o + i] = M[f + i];
      for (let i = 0; i < 12; i += 4) M[o + i + 3] += (M[t + i] - M[f + i]) * at[0] + (M[t + i + 1] - M[f + i + 1]) * at[1] + (M[t + i + 2] - M[f + i + 2]) * at[2] + M[t + i + 3] - M[f + i + 3];
    });
    bt.set(M);
    this.bodyTex.needsUpdate = true;
    if (this.cutaway) this.updateCut();
    // tendon paths, resampled like the build, and their displacement from the blended bone motion
    const pt = this.pathData, NS = this.ns, path = this.path, cum = this.cum, ls = this.src.scale() / this.lenScale0;
    for (let k = 0; k < this.nu; k++) {
      const np = this.src.path(k, path);
      cum[0] = 0;
      for (let q = 1; q < np; q++) cum[q] = cum[q - 1] + Math.hypot(path[3 * q] - path[3 * q - 3], path[3 * q + 1] - path[3 * q - 2], path[3 * q + 2] - path[3 * q - 1]);
      const L = np > 1 ? cum[np - 1] : this.pathL[k] * ls;
      const bul = Math.min(Math.max(Math.sqrt(this.pathL[k] * ls / Math.max(L, 1e-4)), 0.9), 1.18) * (1 + 0.14 * Math.min(act[k], 1));
      let seg = 1;
      for (let s = 0; s < NS; s++) {
        const row = 4 * (k * 2 * NS + 2 * s), j = k * NS + s;
        let px: number, py: number, pz: number;
        if (np > 1) {
          const tgt = (s / (NS - 1)) * L; while (seg < np - 1 && cum[seg] < tgt) seg++;
          const w = Math.min(Math.max((tgt - cum[seg - 1]) / Math.max(cum[seg] - cum[seg - 1], 1e-9), 0), 1), o0 = 3 * (seg - 1), o1 = 3 * seg;
          px = path[o0] + (path[o1] - path[o0]) * w; py = path[o0 + 1] + (path[o1 + 1] - path[o0 + 1]) * w; pz = path[o0 + 2] + (path[o1 + 2] - path[o0 + 2]) * w;
        } else { px = this.pathP0[3 * j]; py = this.pathP0[3 * j + 1]; pz = this.pathP0[3 * j + 2]; }
        // rigid prediction of the neutral sample by its two bodies
        const al = this.pathAl[j], A = 12 * this.pathBa[j], B = 12 * this.pathBb[j], x0 = this.pathP0[3 * j], y0 = this.pathP0[3 * j + 1], z0 = this.pathP0[3 * j + 2];
        let rx = 0, ry = 0, rz = 0;
        for (let i = 0; i < 3; i++) {
          const va = M[A + 4 * i] * x0 + M[A + 4 * i + 1] * y0 + M[A + 4 * i + 2] * z0 + M[A + 4 * i + 3];
          const vb = M[B + 4 * i] * x0 + M[B + 4 * i + 1] * y0 + M[B + 4 * i + 2] * z0 + M[B + 4 * i + 3];
          const v = va + (vb - va) * al; if (i === 0) rx = v; else if (i === 1) ry = v; else rz = v;
        }
        pt[row + 3] = bul; pt[row + 7] = act[k];
        if (this.skin4) {   // rigged skin: bulge about where the bones carry the path sample, no extra displacement
          pt[row] = rx; pt[row + 1] = ry; pt[row + 2] = rz; pt[row + 4] = pt[row + 5] = pt[row + 6] = 0;
        } else { pt[row] = px; pt[row + 1] = py; pt[row + 2] = pz; pt[row + 4] = px - rx; pt[row + 5] = py - ry; pt[row + 6] = pz - rz; }
      }
    }
    this.pathTex.needsUpdate = true;
    // bones: rigid on their body
    for (const { mesh, body } of this.bones) {
      const o = 12 * body;
      mesh.matrix.set(M[o], M[o + 1], M[o + 2], M[o + 3], M[o + 4], M[o + 5], M[o + 6], M[o + 7], M[o + 8], M[o + 9], M[o + 10], M[o + 11], 0, 0, 0, 1);
    }
    // discs: blend from the lower to the upper vertebra by height in the disc
    for (const dsc of this.discs) {
      const P = dsc.mesh.geometry.attributes.position.array as Float32Array, A = 12 * dsc.lower, B = 12 * dsc.upper, p0 = dsc.p0;
      for (let v = 0; v < p0.length / 3; v++) {
        const x = p0[3 * v], y = p0[3 * v + 1], z = p0[3 * v + 2], w = dsc.al[v];
        for (let i = 0; i < 3; i++) {
          const va = M[A + 4 * i] * x + M[A + 4 * i + 1] * y + M[A + 4 * i + 2] * z + M[A + 4 * i + 3];
          const vb = M[B + 4 * i] * x + M[B + 4 * i + 1] * y + M[B + 4 * i + 2] * z + M[B + 4 * i + 3];
          P[3 * v + i] = va + (vb - va) * w;
        }
      }
      dsc.mesh.geometry.attributes.position.needsUpdate = true;
      dsc.mesh.geometry.computeVertexNormals();
    }
  }
  private path = new Float64Array(3 * 64); private cum = new Float64Array(64);
  private attr: { pos: Uint16Array; k: Uint16Array; u: Uint16Array; w: Uint8Array; b: Uint8Array; idx: Uint32Array; box: { lo: number[]; size: number[] } } | null = null;

  /** Muscle triangles (global vertex indices). */
  get triangles() { return this.attr!.idx; }
  /** Fitted rest positions of the muscle vertices (model space, neutral pose). */
  restPositions() {
    const { pos, box } = this.attr!, out = new Float32Array(pos.length);
    for (let i = 0; i < pos.length; i++) { const a = i % 3; out[i] = box.lo[a] + (pos[i] / 65535) * box.size[a]; }
    return out;
  }
  /**
   * The vertex shader's skinning on the CPU, for the self-test (call update() first). Also returns, per vertex,
   * its distance from the path centre it bulges about (or -1 for vertices without paths).
   */
  cpuSkin() {
    const { k, u, w, b } = this.attr!, rest = this.restPositions(), n = rest.length / 3;
    const out = new Float32Array(3 * n), dist = new Float32Array(n), M = this.bodyM, pt = this.pathData, NS = this.ns;
    const at = (kk: number, uu: number, o: Float32Array) => {   // P(3), bulge, D(3), act
      const s = Math.min(Math.max(uu, 0), 1) * (NS - 1), i0 = Math.min(Math.floor(s), NS - 2), f = s - i0;
      for (let c = 0; c < 8; c++) { const a = pt[4 * (kk * 2 * NS + 2 * i0) + c], z = pt[4 * (kk * 2 * NS + 2 * i0 + 2) + c]; o[c] = a + (z - a) * f; }
    };
    const A = new Float32Array(8), B = new Float32Array(8);
    for (let v = 0; v < n; v++) {
      const al = b[4 * v + 2] / 255, b1 = 12 * b[4 * v], b2 = 12 * b[4 * v + 1], x = rest[3 * v], y = rest[3 * v + 1], z = rest[3 * v + 2];
      const p = [0, 0, 0];
      for (let i = 0; i < 3; i++) {
        const va = M[b1 + 4 * i] * x + M[b1 + 4 * i + 1] * y + M[b1 + 4 * i + 2] * z + M[b1 + 4 * i + 3];
        const vb = M[b2 + 4 * i] * x + M[b2 + 4 * i + 1] * y + M[b2 + 4 * i + 2] * z + M[b2 + 4 * i + 3];
        p[i] = va + (vb - va) * al;
      }
      dist[v] = -1;
      if (w[v] > 0) {
        const w1 = w[v] / 255, w2 = 1 - w1;
        at(k[2 * v], u[2 * v] / 65535, A); at(k[2 * v + 1], u[2 * v + 1] / 65535, B);
        const c = [0, 0, 0], bul = w1 * A[3] + w2 * B[3];
        for (let i = 0; i < 3; i++) { p[i] += w1 * A[4 + i] + w2 * B[4 + i]; c[i] = w1 * A[i] + w2 * B[i]; p[i] = c[i] + (p[i] - c[i]) * bul; }
        dist[v] = Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
      }
      out[3 * v] = p[0]; out[3 * v + 1] = p[1]; out[3 * v + 2] = p[2];
    }
    return { pos: out, dist };
  }
  private bodyData = new Float32Array(0); private pathData = new Float32Array(0);
}

/** Disc colour by compression: calm teal below about half the NIOSH action limit, amber at it, red at the maximum. */
export function discColor(n: number) {
  const c = new THREE.Color();
  const a = new THREE.Color(0x4fd1a5), b = new THREE.Color(0xf0c674), r = new THREE.Color(0xff5a4a);
  if (n <= NIOSH_AL * 0.5) return c.copy(a);
  if (n <= NIOSH_AL) return c.copy(a).lerp(b, (n - NIOSH_AL * 0.5) / (NIOSH_AL * 0.5));
  return c.copy(b).lerp(r, Math.min((n - NIOSH_AL) / (NIOSH_MPL - NIOSH_AL), 1));
}
