/** Development helper: dump the model's structure (joints, couplings, bodies, muscles) to window.__inspect. */
import { loadFullBody, name } from './load';

async function main() {
  const fb = await loadFullBody();
  const { mj, model: m, data: d } = fb;
  const OBJ = { body: mj.mjtObj.mjOBJ_BODY.value, joint: mj.mjtObj.mjOBJ_JOINT.value, act: mj.mjtObj.mjOBJ_ACTUATOR.value, eq: mj.mjtObj.mjOBJ_EQUALITY.value, site: mj.mjtObj.mjOBJ_SITE.value, tendon: mj.mjtObj.mjOBJ_TENDON.value, mesh: mj.mjtObj.mjOBJ_MESH.value, geom: mj.mjtObj.mjOBJ_GEOM.value };
  mj.mj_resetData(m, d); mj.mj_forward(m, d);
  const jt = m.jnt_type as Int32Array, jr = m.jnt_range as Float64Array, jl = m.jnt_limited as Uint8Array, jb = m.jnt_bodyid as Int32Array, ja = m.jnt_axis as Float64Array, jq = m.jnt_qposadr as Int32Array, jd = m.jnt_dofadr as Int32Array;
  const joints = Array.from({ length: m.njnt }, (_, j) => ({ j, n: name(fb, OBJ.joint, j), t: jt[j], body: name(fb, OBJ.body, jb[j]), q: jq[j], dof: jd[j], ax: Array.from(ja.slice(3 * j, 3 * j + 3)).map((v) => +v.toFixed(3)), r: jl[j] ? [+jr[2 * j].toFixed(3), +jr[2 * j + 1].toFixed(3)] : null }));
  const et = m.eq_type as Int32Array, e1 = m.eq_obj1id as Int32Array, e2 = m.eq_obj2id as Int32Array, ed = m.eq_data as Float64Array, ea = m.eq_active0 as Uint8Array;
  const NEQ = ed.length / Math.max(m.neq, 1);
  const eqs = Array.from({ length: m.neq }, (_, i) => ({ i, n: name(fb, OBJ.eq, i), t: et[i], a: ea[i], o1: et[i] === 2 ? name(fb, OBJ.joint, e1[i]) : e1[i], o2: et[i] === 2 ? (e2[i] >= 0 ? name(fb, OBJ.joint, e2[i]) : null) : e2[i], poly: Array.from(ed.slice(i * NEQ, i * NEQ + 5)).map((v) => +v.toPrecision(4)) }));
  const xpos = d.xpos as Float64Array;
  const bodies = Array.from({ length: m.nbody }, (_, b) => ({ b, n: name(fb, OBJ.body, b), p: Array.from(xpos.slice(3 * b, 3 * b + 3)).map((v) => +v.toFixed(3)), m: +(m.body_mass as Float64Array)[b].toFixed(3) }));
  const gp = m.actuator_gainprm as Float64Array, NG = gp.length / m.nu, tr = m.actuator_trnid as Int32Array, ttype = m.actuator_trntype as Int32Array, dyn = m.actuator_dyntype as Int32Array, gtype = m.actuator_gaintype as Int32Array;
  const acts = Array.from({ length: m.nu }, (_, i) => ({ i, n: name(fb, OBJ.act, i), trn: ttype[i], tendon: name(fb, OBJ.tendon, tr[2 * i]), dyn: dyn[i], gain: gtype[i], prm: Array.from(gp.slice(i * NG, i * NG + 9)).map((v) => +v.toPrecision(4)) }));
  const sites = Array.from({ length: m.nsite }, (_, s) => name(fb, OBJ.site, s));
  const totalMass = (m.body_mass as Float64Array).reduce((a, b) => a + b, 0);
  const opt = m.opt;
  (window as unknown as { __inspect: unknown }).__inspect = { counts: { nq: m.nq, nv: m.nv, nu: m.nu, njnt: m.njnt, neq: m.neq, nbody: m.nbody, nsite: m.nsite, ntendon: m.ntendon, nmesh: m.nmesh, ngeom: m.ngeom, nwrap: m.nwrap }, totalMass, gravity: Array.from(opt.gravity as Float64Array), timestep: opt.timestep, disableflags: opt.disableflags, joints, eqs, bodies, acts, sites, fb };
  document.getElementById('out')!.textContent = 'inspect ready';
}
main().catch((e) => { console.error(e); document.getElementById('out')!.textContent = 'FAILED ' + e; });
