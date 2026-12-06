import { nodeModel } from './node_model';
const fb = await nodeModel(process.argv[2]);
const { mj, model: m } = fb;
const O = mj.mjtObj, nm = (t: number, i: number) => mj.mj_id2name(m, t, i) ?? '';
const par = m.body_parentid as Int32Array;
const spineNames = /sacrum|lumbar|thorax|torso|Abdomen|pelvis|Full|head|clav|scap|humerus_r$/;
for (let b = 0; b < m.nbody; b++) { const n = nm(O.mjOBJ_BODY.value, b); if (spineNames.test(n)) console.log('body', b, n, '<-', nm(O.mjOBJ_BODY.value, par[b]), 'mass', (m.body_mass as Float64Array)[b].toFixed(3)); }
const jb = m.jnt_bodyid as Int32Array, jt = m.jnt_type as Int32Array, ax = m.jnt_axis as Float64Array, jp = m.jnt_pos as Float64Array;
for (let j = 0; j < m.njnt; j++) { const n = nm(O.mjOBJ_JOINT.value, j); if (/L\d|flex_ext|lat_bend|axial|Abs/.test(n)) console.log('joint', j, n, 'body', nm(O.mjOBJ_BODY.value, jb[j]), 'type', jt[j], 'axis', Array.from(ax.slice(3*j,3*j+3)).map(v=>v.toFixed(2)).join(','), 'pos', Array.from(jp.slice(3*j,3*j+3)).map(v=>v.toFixed(3)).join(',')); }
const et = m.eq_type as Int32Array, e1 = m.eq_obj1id as Int32Array, e2 = m.eq_obj2id as Int32Array, ed = m.eq_data as Float64Array, ea = m.eq_active0 as Uint8Array; const NEQ = ed.length / m.neq;
for (let i = 0; i < m.neq; i++) { const a = nm(O.mjOBJ_JOINT.value, e1[i]); if (/L\d|flex_ext|lat_bend|axial|Abs/.test(a)) console.log('eq', et[i], ea[i], a, '<=', e2[i] >= 0 ? nm(O.mjOBJ_JOINT.value, e2[i]) : '-', Array.from(ed.slice(i*NEQ, i*NEQ+5)).map(v=>v.toFixed(4)).join(',')); }
console.log('wrap types', [...new Set(Array.from(m.wrap_type as Int32Array))], 'trntype', [...new Set(Array.from(m.actuator_trntype as Int32Array))], 'ntendon', m.ntendon, 'nu', m.nu);
console.log('fns', ['mj_rnePostConstraint','mj_objectAcceleration','mj_jacSubtreeCom'].map(f=>f+':'+typeof (mj as any)[f]).join(' '));
