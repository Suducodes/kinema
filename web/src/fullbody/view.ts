import * as THREE from 'three';
import type { FullBodyEngine } from './engine';

/**
 * Drawing the full-body twin: the model's 102 bone meshes placed from MuJoCo every frame, and all 416
 * muscles as one merged mesh of bellies along their MuJoCo paths (wrapping included), coloured by
 * activation with pale tendon ends. Everything sits in a group turned from MuJoCo's z-up to y-up.
 */
const NP = 12, RAD = 7;   // samples along each muscle, sides around it
const BONE = new THREE.MeshPhysicalMaterial({ color: 0xeee5d3, roughness: 0.5, clearcoat: 0.18, clearcoatRoughness: 0.55, sheen: 0.3, sheenColor: new THREE.Color(0xfff2dc), sheenRoughness: 0.6 });
const GLASS = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { uColor: { value: new THREE.Color(0.78, 0.9, 1.0) } },
  vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix*vec4(position,1.0); vN = normalize(normalMatrix*normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix*mv; }',
  fragmentShader: 'uniform vec3 uColor; varying vec3 vN; varying vec3 vV; void main(){ float rim = 1.0-abs(dot(normalize(vN),normalize(vV))); gl_FragColor = vec4(uColor, 0.03+0.6*pow(rim,2.3)); }',
});

export type Look = 'muscles' | 'xray' | 'bones';

export class FullBodyView {
  readonly group = new THREE.Group();
  private readonly bones: { mesh: THREE.Mesh; geom: number }[] = [];
  private readonly muscle: THREE.Mesh;
  private readonly pos: Float32Array; private readonly nrm: Float32Array; private readonly actAttr: Float32Array;
  private readonly radius: Float32Array;
  private readonly tendonOf: Int32Array;
  readonly muscleMat: THREE.MeshPhysicalMaterial;
  look: Look = 'muscles';
  /** Another view draws the muscles (the spine page's anatomy): no tubes. */
  tubesOff = false;
  /** Bodies whose bones another view draws. */
  readonly hiddenBodies = new Set<number>();

  constructor(private readonly e: FullBodyEngine) {
    const m = e.m;
    this.group.rotation.x = -Math.PI / 2;
    // bones: one geometry per mesh, one Mesh per visual geom
    const gt = m.geom_type as Int32Array, gg = m.geom_group as Int32Array, gid = m.geom_dataid as Int32Array;
    const va = m.mesh_vertadr as Int32Array, vn = m.mesh_vertnum as Int32Array, vert = m.mesh_vert as Float32Array;
    const fa = m.mesh_faceadr as Int32Array, fn = m.mesh_facenum as Int32Array, face = m.mesh_face as Int32Array;
    const cache = new Map<number, THREE.BufferGeometry>();
    for (let g = 0; g < m.ngeom; g++) {
      if (gt[g] !== 7 || gg[g] !== 0) continue;
      const id = gid[g];
      let geo = cache.get(id);
      if (!geo) {
        geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(vert.subarray(3 * va[id], 3 * (va[id] + vn[id]))), 3));
        geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(face.subarray(3 * fa[id], 3 * (fa[id] + fn[id]))), 1));
        geo.computeVertexNormals();
        cache.set(id, geo);
      }
      const mesh = new THREE.Mesh(geo, BONE);
      mesh.matrixAutoUpdate = false;
      this.bones.push({ mesh, geom: g });
      this.group.add(mesh);
    }
    // muscles: merged tubes
    const nu = e.nu, nvPer = NP * (RAD + 1);
    this.pos = new Float32Array(nu * nvPer * 3); this.nrm = new Float32Array(nu * nvPer * 3); this.actAttr = new Float32Array(nu * nvPer);
    const uAttr = new Float32Array(nu * nvPer), idx: number[] = [];
    for (let i = 0; i < nu; i++) for (let s = 0; s < NP; s++) for (let r = 0; r <= RAD; r++) {
      const v = i * nvPer + s * (RAD + 1) + r;
      uAttr[v] = s / (NP - 1);
      if (s < NP - 1 && r < RAD) { const a = v, b = v + RAD + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('normal', new THREE.BufferAttribute(this.nrm, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('aAct', new THREE.BufferAttribute(this.actAttr, 1).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('aU', new THREE.BufferAttribute(uAttr, 1));
    geo.setIndex(idx);
    this.muscleMat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.6, sheen: 0.7, sheenColor: new THREE.Color(0.95, 0.55, 0.5), sheenRoughness: 0.45 });
    this.muscleMat.onBeforeCompile = (sh) => {
      sh.uniforms.uXray = { value: 0 };
      (this.muscleMat.userData as { sh?: typeof sh }).sh = sh;
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute float aAct; attribute float aU; varying float vAct; varying float vU;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvAct = aAct; vU = aU;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
        varying float vAct; varying float vU; uniform float uXray;
        vec3 heat(float t){ return t < 0.33 ? mix(vec3(0.02,0.05,0.14), vec3(0.1,0.25,0.7), t/0.33) : t < 0.66 ? mix(vec3(0.1,0.25,0.7), vec3(0.95,0.3,0.08), (t-0.33)/0.33) : mix(vec3(0.95,0.3,0.08), vec3(1.0,0.92,0.7), (t-0.66)/0.34); }`)
        .replace('#include <color_fragment>', `#include <color_fragment>
        float tendon = 1.0 - smoothstep(0.08, 0.2, vU) + smoothstep(0.8, 0.92, vU);
        float w = clamp(vAct / 0.45, 0.0, 1.0);
        vec3 c = mix(mix(vec3(0.32, 0.08, 0.07), vec3(0.95, 0.24, 0.1), w), heat(clamp(vAct / 0.5, 0.0, 1.0)), uXray);
        diffuseColor.rgb = mix(c, vec3(0.86, 0.85, 0.82), tendon * 0.85 * (1.0 - uXray));`)
        .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        totalEmissiveRadiance += mix(vec3(0.95, 0.24, 0.1) * 0.5 * w * w, heat(clamp(vAct / 0.5, 0.0, 1.0)) * 0.9, uXray) * (1.0 - tendon * 0.8);`);
    };
    this.muscle = new THREE.Mesh(geo, this.muscleMat);
    this.muscle.frustumCulled = false;
    this.group.add(this.muscle);
    // belly thickness from maximum force, and the tendon each muscle pulls on
    const gp = m.actuator_gainprm as Float64Array, NG = gp.length / nu, trn = m.actuator_trnid as Int32Array;
    this.radius = new Float32Array(nu); this.tendonOf = new Int32Array(nu);
    for (let i = 0; i < nu; i++) { this.radius[i] = 0.0016 + 0.00022 * Math.sqrt(gp[i * NG + 2]); this.tendonOf[i] = trn[2 * i]; }
  }

  setLook(l: Look) {
    this.look = l;
    for (const b of this.bones) { b.mesh.material = l === 'xray' ? GLASS : BONE; b.mesh.visible = !this.hiddenBodies.has((this.e.m.geom_bodyid as Int32Array)[b.geom]); }
    this.muscle.visible = l !== 'bones' && !this.tubesOff;
    const sh = (this.muscleMat.userData as { sh?: { uniforms: { uXray: { value: number } } } }).sh;
    if (sh) sh.uniforms.uXray.value = l === 'xray' ? 1 : 0;
    this.xray = l === 'xray';
  }
  private xray = false;

  update(act: Float32Array) {
    const d = this.e.d, gx = d.geom_xpos as Float64Array, gm = d.geom_xmat as Float64Array, M = new THREE.Matrix4();
    for (const { mesh, geom: g } of this.bones) {
      const R = gm.subarray(9 * g, 9 * g + 9);
      M.set(R[0], R[1], R[2], gx[3 * g], R[3], R[4], R[5], gx[3 * g + 1], R[6], R[7], R[8], gx[3 * g + 2], 0, 0, 0, 1);
      mesh.matrix.copy(M);
    }
    const sh = (this.muscleMat.userData as { sh?: { uniforms: { uXray: { value: number } } } }).sh;
    if (sh) sh.uniforms.uXray.value = this.xray ? 1 : 0;
    if (!this.muscle.visible) return;
    this.updateMuscles(act);
  }

  private updateMuscles(act: Float32Array) {
    const e = this.e, d = e.d, wa = d.ten_wrapadr as Int32Array, wn = d.ten_wrapnum as Int32Array, wo = d.wrap_obj as Int32Array, wx = d.wrap_xpos as Float64Array;
    const nvPer = NP * (RAD + 1), path: number[] = [], cum: number[] = [];
    const T = new THREE.Vector3(), N = new THREE.Vector3(), B = new THREE.Vector3(), P = new THREE.Vector3(), up = new THREE.Vector3();
    for (let i = 0; i < e.nu; i++) {
      const t = this.tendonOf[i], a0 = wa[t], n = wn[t];
      path.length = 0;
      for (let k = a0; k < a0 + n; k++) { if (wo[k] === -2) { if (path.length >= 6) break; continue; } path.push(wx[3 * k], wx[3 * k + 1], wx[3 * k + 2]); }
      const np = path.length / 3, base = i * nvPer;
      this.actAttr.fill(act[i], base, base + nvPer);
      if (np < 2) { this.pos.fill(0, 3 * base, 3 * (base + nvPer)); continue; }
      cum.length = 0; cum.push(0);
      for (let k = 1; k < np; k++) cum.push(cum[k - 1] + Math.hypot(path[3 * k] - path[3 * k - 3], path[3 * k + 1] - path[3 * k - 2], path[3 * k + 2] - path[3 * k - 1]));
      const L = cum[np - 1] || 1;
      let seg = 1;
      for (let s = 0; s < NP; s++) {
        const target = (s / (NP - 1)) * L;
        while (seg < np - 1 && cum[seg] < target) seg++;
        const w = Math.min(Math.max((target - cum[seg - 1]) / Math.max(cum[seg] - cum[seg - 1], 1e-9), 0), 1);
        const o0 = 3 * (seg - 1), o1 = 3 * seg;
        P.set(path[o0] + (path[o1] - path[o0]) * w, path[o0 + 1] + (path[o1 + 1] - path[o0 + 1]) * w, path[o0 + 2] + (path[o1 + 2] - path[o0 + 2]) * w);
        T.set(path[o1] - path[o0], path[o1 + 1] - path[o0 + 1], path[o1 + 2] - path[o0 + 2]).normalize();
        up.set(Math.abs(T.z) < 0.9 ? 0 : 1, 0, Math.abs(T.z) < 0.9 ? 1 : 0);
        N.crossVectors(T, up).normalize(); B.crossVectors(T, N);
        const u = s / (NP - 1), vb = Math.min(Math.max((u - 0.1) / 0.8, 0), 1);
        const r = this.radius[i] * (0.18 + 0.82 * Math.sin(Math.PI * vb) ** 0.7) * (1 + 0.12 * act[i]);
        for (let k = 0; k <= RAD; k++) {
          const ang = (k / RAD) * Math.PI * 2, c = Math.cos(ang), sn = Math.sin(ang), v = base + s * (RAD + 1) + k;
          const nx = N.x * c + B.x * sn, ny = N.y * c + B.y * sn, nz = N.z * c + B.z * sn;
          this.pos[3 * v] = P.x + nx * r; this.pos[3 * v + 1] = P.y + ny * r; this.pos[3 * v + 2] = P.z + nz * r;
          this.nrm[3 * v] = nx; this.nrm[3 * v + 1] = ny; this.nrm[3 * v + 2] = nz;
        }
      }
    }
    const g = this.muscle.geometry;
    g.attributes.position.needsUpdate = true; g.attributes.normal.needsUpdate = true; g.attributes.aAct.needsUpdate = true;
  }

  /** Muscle index under a ray (for hover), or -1: nearest path point within its radius. */
  pick(ray: THREE.Ray) {
    const inv = new THREE.Matrix4().copy(this.group.matrixWorld).invert(), r = ray.clone().applyMatrix4(inv);
    const e = this.e, d = e.d, wa = d.ten_wrapadr as Int32Array, wn = d.ten_wrapnum as Int32Array, wo = d.wrap_obj as Int32Array, wx = d.wrap_xpos as Float64Array;
    let best = -1, bd = Infinity;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), pr = new THREE.Vector3(), ps = new THREE.Vector3();
    for (let i = 0; i < e.nu; i++) {
      const t = this.tendonOf[i];
      for (let k = wa[t]; k < wa[t] + wn[t] - 1; k++) {
        if (wo[k] === -2 || wo[k + 1] === -2) continue;
        a.set(wx[3 * k], wx[3 * k + 1], wx[3 * k + 2]); b.set(wx[3 * k + 3], wx[3 * k + 4], wx[3 * k + 5]);
        const dist2 = r.distanceSqToSegment(a, b, pr, ps), lim = (this.radius[i] * 1.3) ** 2;
        if (dist2 < lim) { const along = pr.distanceTo(r.origin); if (along < bd) { bd = along; best = i; } }
      }
    }
    return best;
  }
}
