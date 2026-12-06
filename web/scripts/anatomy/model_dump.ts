// Dump MyoFullBody at its neutral pose for the anatomy build: bodies, bone mesh vertices (world), actuator paths.
// Usage (from web/): see package.json "anatomy-dump". Writes ../.zanatomy/model.json and model_bones.bin.
import { nodeModel } from '../spine/node_model';
import { writeFileSync } from 'node:fs';
import { FullBodyEngine } from '../../src/fullbody/engine';
const fb = await nodeModel(process.argv[2]);
const out = process.argv[3];
const { mj, model: m, data: d } = fb;
const O = mj.mjtObj, nm = (t: number, i: number) => mj.mj_id2name(m, t, i) ?? '';
// the neutral pose exactly as the app sees it: couplings applied (the patellae follow the knees), feet on the floor
const eng = new FullBodyEngine(fb);
eng.staticPose(eng.neutral());
mj.mj_forward(m, d);
const xp = d.xpos as Float64Array, xm = d.xmat as Float64Array, par = m.body_parentid as Int32Array;
const bodies = [] as { name: string; parent: number; pos: number[]; mat: number[] }[];
for (let b = 0; b < m.nbody; b++) bodies.push({ name: nm(O.mjOBJ_BODY.value, b), parent: par[b], pos: Array.from(xp.subarray(3 * b, 3 * b + 3)), mat: Array.from(xm.subarray(9 * b, 9 * b + 9)) });
// bone meshes (visual group 0) in world
const gt = m.geom_type as Int32Array, gg = m.geom_group as Int32Array, gid = m.geom_dataid as Int32Array, gb = m.geom_bodyid as Int32Array;
const va = m.mesh_vertadr as Int32Array, vn = m.mesh_vertnum as Int32Array, vert = m.mesh_vert as Float32Array;
const gx = d.geom_xpos as Float64Array, gm = d.geom_xmat as Float64Array;
const meshes = [] as { body: number; mesh: string; off: number; n: number }[]; const pts: number[] = [];
for (let g = 0; g < m.ngeom; g++) {
  if (gt[g] !== 7 || gg[g] !== 0) continue;
  const id = gid[g], R = gm.subarray(9 * g, 9 * g + 9);
  meshes.push({ body: gb[g], mesh: nm(O.mjOBJ_MESH.value, id), off: pts.length / 3, n: vn[id] });
  for (let k = va[id]; k < va[id] + vn[id]; k++) {
    const x = vert[3 * k], y = vert[3 * k + 1], z = vert[3 * k + 2];
    pts.push(gx[3 * g] + R[0] * x + R[1] * y + R[2] * z, gx[3 * g + 1] + R[3] * x + R[4] * y + R[5] * z, gx[3 * g + 2] + R[6] * x + R[7] * y + R[8] * z);
  }
}
// actuator paths: points with their bodies (sites: site body; wrap geoms: geom body)
const trn = m.actuator_trnid as Int32Array, wa = d.ten_wrapadr as Int32Array, wn = d.ten_wrapnum as Int32Array, wo = d.wrap_obj as Int32Array, wx = d.wrap_xpos as Float64Array;
const sb = m.site_bodyid as Int32Array, tw = m.wrap_objid as Int32Array, tadr = m.tendon_adr as Int32Array, tnum = m.tendon_num as Int32Array, wtype = m.wrap_type as Int32Array;
const acts = [] as { name: string; tendon: number; pts: number[]; bodies: number[]; fmax: number }[];
const gp = m.actuator_gainprm as Float64Array, NG = gp.length / m.nu;
for (let i = 0; i < m.nu; i++) {
  const t = trn[2 * i], a0 = wa[t], n = wn[t];
  // model-side site list for body lookup (path points that are sites, in order)
  const siteBodies: number[] = [];
  for (let k = tadr[t]; k < tadr[t] + tnum[t]; k++) if (wtype[k] === 3) siteBodies.push(sb[tw[k]]);
  const P: number[] = [], B: number[] = [];
  let si = 0;
  for (let k = a0; k < a0 + n; k++) {
    if (wo[k] === -2) { if (P.length >= 6) break; continue; }
    P.push(wx[3 * k], wx[3 * k + 1], wx[3 * k + 2]);
    if (wo[k] === -1) { B.push(siteBodies[Math.min(si, siteBodies.length - 1)]); si++; }
    else B.push(gb[wo[k]]);
  }
  acts.push({ name: nm(O.mjOBJ_ACTUATOR.value, i), tendon: t, pts: P, bodies: B, fmax: gp[i * NG + 2] });
}
writeFileSync(out + '/model.json', JSON.stringify({ bodies, meshes, acts }));
writeFileSync(out + '/model_bones.bin', new Float32Array(pts));
console.log('bodies', bodies.length, 'meshes', meshes.length, 'bone pts', pts.length / 3, 'acts', acts.length);
