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
const NIOSH_AL = 3400, NIOSH_MPL = 6400;

interface Header { arrays: Record<string, { off: number; len: number; type: string }>; [k: string]: unknown }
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

export class AnatomyView {
  readonly group = new THREE.Group();
  look: AnatomyLook = 'muscles';
  ready = false;
  readonly boneBodies = new Set<number>();          // bodies drawn with Z-Anatomy bones (hide the model's own there)
  private ns = 16; private nu = 0; private nbody = 0;
  private bodyNeutralInv = new Float32Array(0);     // per body: 3x4 inverse of the neutral transform
  private bodyM = new Float32Array(0);              // per body: current * neutral^-1, 3x4 row-major
  private bodyTex!: THREE.DataTexture; private pathTex!: THREE.DataTexture;
  private pathP0: Float32Array<ArrayBufferLike> = new Float32Array(0); private pathBa: Uint8Array<ArrayBufferLike> = new Uint8Array(0); private pathBb: Uint8Array<ArrayBufferLike> = new Uint8Array(0); private pathAl: Float32Array<ArrayBufferLike> = new Float32Array(0); private pathL: Float32Array<ArrayBufferLike> = new Float32Array(0);
  private tendonOf = new Int32Array(0);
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

  constructor(private readonly e: FullBodyEngine) {}

  async load(base: string, lod: 0 | 1) {
    const [sh, ml] = await Promise.all([fetchBin(`${base}anatomy/shared.bin`), fetchBin(`${base}anatomy/muscles_lod${lod}.bin`)]);
    const H = sh.head as Header & { ns: number; nbody: number; nu: number; acts: string[]; box: { lo: number[]; size: number[] }; discs: string[]; muscles: { name: string; acts: string[] }[] };
    this.ns = H.ns; this.nbody = H.nbody; this.nu = H.nu; this.muscleInfo = H.muscles;
    if (this.nu !== this.e.nu) throw new Error('anatomy: actuator count does not match the model');
    // actuator order must match: check names
    for (let i = 0; i < this.nu; i++) if (H.acts[i] !== this.e.actName[i]) throw new Error(`anatomy: actuator ${i} is ${H.acts[i]}, model has ${this.e.actName[i]}`);
    this.pathP0 = sh.get<Float32Array>('pathP'); this.pathBa = sh.get<Uint8Array>('pathBa'); this.pathBb = sh.get<Uint8Array>('pathBb'); this.pathAl = sh.get<Float32Array>('pathAl'); this.pathL = sh.get<Float32Array>('pathL');
    const bn = sh.get<Float32Array>('bodyNeutral');
    this.bodyNeutralInv = new Float32Array(12 * this.nbody); this.bodyM = new Float32Array(12 * this.nbody);
    for (let b = 0; b < this.nbody; b++) {
      const p = bn.subarray(12 * b, 12 * b + 3), R = bn.subarray(12 * b + 3, 12 * b + 12), o = this.bodyNeutralInv.subarray(12 * b, 12 * b + 12);
      // inverse of [R p]: [R^T, -R^T p]
      for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) o[4 * i + j] = R[3 * j + i]; o[4 * i + 3] = -(R[i] * p[0] + R[3 + i] * p[1] + R[6 + i] * p[2]); }
    }
    this.tendonOf = new Int32Array(this.nu); const trn = this.e.m.actuator_trnid as Int32Array; for (let i = 0; i < this.nu; i++) this.tendonOf[i] = trn[2 * i];
    // textures
    this.bodyTex = new THREE.DataTexture(this.bodyData = new Float32Array(4 * 3 * this.nbody), 3, this.nbody, THREE.RGBAFormat, THREE.FloatType);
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
    g.setAttribute('aM', new THREE.BufferAttribute(mid, 1));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    this.stats = { verts: pos.length / 3, tris: idx.length / 3, bytes: 0, lod };
    const uniforms = this.uniforms = {
      uBody: { value: this.bodyTex }, uPath: { value: this.pathTex }, uNS: { value: this.ns },
      uBoxLo: { value: new THREE.Vector3(...box.lo) }, uBoxSize: { value: new THREE.Vector3(...box.size) },
      uXray: { value: 0 }, uHi: { value: -1 },
    };
    const SKIN = /* glsl */`
      uniform highp sampler2D uBody; uniform highp sampler2D uPath; uniform float uNS; uniform vec3 uBoxLo; uniform vec3 uBoxSize; uniform float uHi;
      attribute vec2 aK; attribute vec2 aU; attribute float aW; attribute vec4 aB; attribute float aM;
      varying float vAct; varying float vU; varying float vMapped; varying float vHi;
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
      float al = aB.z / 255.0;
      mat4 Mb = bodyMat(aB.x) * (1.0 - al) + bodyMat(aB.y) * al;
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
      }`;
    const NORMAL = /* glsl */`
      float alN = aB.z / 255.0;
      mat4 MbN = bodyMat(aB.x) * (1.0 - alN) + bodyMat(aB.y) * alN;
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
      s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying float vAct; varying float vU; varying float vMapped; varying float vHi;\n${HEAT}`)
        .replace('#include <color_fragment>', `#include <color_fragment>
          float w = clamp(vAct / 0.45, 0.0, 1.0);
          float fibre = 0.9 + 0.1 * sin(vU * 260.0);
          vec3 rest = mix(vec3(0.55, 0.42, 0.40), vec3(0.42, 0.11, 0.09), vMapped);
          diffuseColor.rgb = mix(rest, vec3(0.95, 0.26, 0.12), w * vMapped) * fibre;
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 1.0, 0.8), 0.55 * vHi);`)
        .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
          totalEmissiveRadiance += vec3(0.95, 0.26, 0.1) * 0.45 * w * w * vMapped + vec3(0.2, 0.9, 0.6) * 0.5 * vHi;`);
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
    const d = this.e.d, xp = d.xpos as Float64Array, xm = d.xmat as Float64Array, M = this.bodyM, Ni = this.bodyNeutralInv;
    const bt = this.bodyData;
    for (let b = 0; b < this.nbody; b++) {
      const R = xm.subarray(9 * b, 9 * b + 9), p = xp.subarray(3 * b, 3 * b + 3), n = Ni.subarray(12 * b, 12 * b + 12), o = M.subarray(12 * b, 12 * b + 12);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 4; j++) o[4 * i + j] = R[3 * i] * n[j] + R[3 * i + 1] * n[4 + j] + R[3 * i + 2] * n[8 + j];
        o[4 * i + 3] += p[i];
      }
      bt.set(o, 12 * b);
    }
    this.bodyTex.needsUpdate = true;
    // tendon paths, resampled like the build, and their displacement from the blended bone motion
    const wa = d.ten_wrapadr as Int32Array, wn = d.ten_wrapnum as Int32Array, wo = d.wrap_obj as Int32Array, wx = d.wrap_xpos as Float64Array;
    const pt = this.pathData, NS = this.ns, path = this.path, cum = this.cum;
    for (let k = 0; k < this.nu; k++) {
      const t = this.tendonOf[k], a0 = wa[t], n = wn[t];
      let np = 0;
      for (let q = a0; q < a0 + n; q++) { if (wo[q] === -2) { if (np >= 2) break; continue; } if (np >= 64) break; path[3 * np] = wx[3 * q]; path[3 * np + 1] = wx[3 * q + 1]; path[3 * np + 2] = wx[3 * q + 2]; np++; }
      cum[0] = 0;
      for (let q = 1; q < np; q++) cum[q] = cum[q - 1] + Math.hypot(path[3 * q] - path[3 * q - 3], path[3 * q + 1] - path[3 * q - 2], path[3 * q + 2] - path[3 * q - 1]);
      const L = np > 1 ? cum[np - 1] : this.pathL[k];
      const bul = Math.min(Math.max(Math.sqrt(this.pathL[k] / Math.max(L, 1e-4)), 0.9), 1.18) * (1 + 0.14 * Math.min(act[k], 1));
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
        pt[row] = px; pt[row + 1] = py; pt[row + 2] = pz; pt[row + 3] = bul;
        pt[row + 4] = px - rx; pt[row + 5] = py - ry; pt[row + 6] = pz - rz; pt[row + 7] = act[k];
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
