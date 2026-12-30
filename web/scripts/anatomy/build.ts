// Build web/public/anatomy/*.bin from the Z-Anatomy extract and the MyoFullBody neutral dump.
//   1. fit: one similarity transform per model body (bone ICP, model -> Z-Anatomy, inverted), blended near the bones
//   2. map: Z-Anatomy muscle -> the model's actuators of that muscle (name table, side aware)
//   3. bind: each vertex -> its two nearest tendon paths (actuator, position u along it, weight) and the two bodies
//      the path runs between at u (linear blend), or the nearest bodies for muscles the model does not have
// Inputs: ../.zanatomy/{extract.json,extract.bin,model.json,model_bones.bin}. Usage: npm run anatomy-build
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';

// twin: 'full' = MyoFullBody on MuJoCo (spine page), 'live' = the Motion Twin (Lenhart skeleton, 44 muscles per side)
const TWIN = (process.argv[2] ?? 'full') as 'full' | 'live';
const SRC = '../.zanatomy', MSRC = TWIN === 'live' ? `${SRC}/live` : SRC, OUT = TWIN === 'live' ? 'public/anatomy/live' : 'public/anatomy';
const NS = 16;                                    // samples along each tendon path (runtime uses the same)

type V3 = [number, number, number];
type Sim = { s: number; R: number[]; t: V3 };      // x' = s R x + t (R row-major 3x3)
const ex = JSON.parse(readFileSync(`${SRC}/extract.json`, 'utf8'));
const exBuf = readFileSync(`${SRC}/extract.bin`);
const md = JSON.parse(readFileSync(`${MSRC}/model.json`, 'utf8')) as {
  bodies: { name: string; parent: number; pos: number[]; mat: number[] }[];
  meshes: { body: number; mesh: string; off: number; n: number }[];
  acts: { name: string; pts: number[]; bodies: number[]; fmax: number }[];
};
const mb = readFileSync(`${MSRC}/model_bones.bin`); const modelPts = new Float32Array(mb.buffer, mb.byteOffset, mb.byteLength / 4);
const bodyIx = new Map(md.bodies.map((b, i) => [b.name, i]));

function geom(e: { off: number; nv: number; ni: number }) {
  const pos = new Float32Array(exBuf.buffer.slice(exBuf.byteOffset + e.off, exBuf.byteOffset + e.off + e.nv * 12));
  const idx = new Uint32Array(exBuf.buffer.slice(exBuf.byteOffset + e.off + e.nv * 12, exBuf.byteOffset + e.off + e.nv * 12 + e.ni * 4));
  return { pos, idx };
}
const apply = (S: Sim, x: number[] | Float32Array, o = 0): V3 => {
  const R = S.R, a = x[o], b = x[o + 1], c = x[o + 2];
  return [S.s * (R[0] * a + R[1] * b + R[2] * c) + S.t[0], S.s * (R[3] * a + R[4] * b + R[5] * c) + S.t[1], S.s * (R[6] * a + R[7] * b + R[8] * c) + S.t[2]];
};
const invert = (S: Sim): Sim => {
  const R = S.R, Rt = [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]], s = 1 / S.s;
  const t = S.t; return { s, R: Rt, t: [-(Rt[0] * t[0] + Rt[1] * t[1] + Rt[2] * t[2]) * s, -(Rt[3] * t[0] + Rt[4] * t[1] + Rt[5] * t[2]) * s, -(Rt[6] * t[0] + Rt[7] * t[1] + Rt[8] * t[2]) * s] };
};

// ---- small linear algebra: Umeyama similarity from point pairs (3x3 SVD via Jacobi on A^T A) ----
function svd3(A: number[]) {
  // A = U S V^T; eigen-decompose A^T A with Jacobi
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { let s = 0; for (let k = 0; k < 3; k++) s += A[3 * k + i] * A[3 * k + j]; M[3 * i + j] = s; }
  const V = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  for (let sweep = 0; sweep < 30; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      const apq = M[3 * p + q]; if (Math.abs(apq) < 1e-15) continue;
      const th = 0.5 * Math.atan2(2 * apq, M[3 * q + q] - M[3 * p + p]), c = Math.cos(th), s = Math.sin(th);
      for (let k = 0; k < 3; k++) { const mkp = M[3 * k + p], mkq = M[3 * k + q]; M[3 * k + p] = c * mkp - s * mkq; M[3 * k + q] = s * mkp + c * mkq; }
      for (let k = 0; k < 3; k++) { const mpk = M[3 * p + k], mqk = M[3 * q + k]; M[3 * p + k] = c * mpk - s * mqk; M[3 * q + k] = s * mpk + c * mqk; }
      for (let k = 0; k < 3; k++) { const vkp = V[3 * k + p], vkq = V[3 * k + q]; V[3 * k + p] = c * vkp - s * vkq; V[3 * k + q] = s * vkp + c * vkq; }
    }
  }
  const ev = [M[0], M[4], M[8]], order = [0, 1, 2].sort((a, b) => ev[b] - ev[a]);
  const Vs = [0, 0, 0, 0, 0, 0, 0, 0, 0], S = [0, 0, 0], U = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  order.forEach((o, j) => { for (let k = 0; k < 3; k++) Vs[3 * k + j] = V[3 * k + o]; S[j] = Math.sqrt(Math.max(ev[o], 0)); });
  for (let j = 0; j < 3; j++) {
    const u = [0, 0, 0]; for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) u[i] += A[3 * i + k] * Vs[3 * k + j];
    const n = Math.hypot(u[0], u[1], u[2]);
    if (n > 1e-12) for (let i = 0; i < 3; i++) U[3 * i + j] = u[i] / n;
  }
  if (S[2] < 1e-9 * S[0]) { // complete U's last column
    const a = [U[0], U[3], U[6]], b = [U[1], U[4], U[7]];
    const c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    U[2] = c[0]; U[5] = c[1]; U[8] = c[2];
  }
  return { U, S, V: Vs };
}
function umeyama(src: number[], dst: number[], w: number[], sRange: [number, number] = [0, Infinity]): Sim {
  const n = w.length; let W = 0; const ms = [0, 0, 0], mdv = [0, 0, 0];
  for (let i = 0; i < n; i++) { W += w[i]; for (let a = 0; a < 3; a++) { ms[a] += w[i] * src[3 * i + a]; mdv[a] += w[i] * dst[3 * i + a]; } }
  for (let a = 0; a < 3; a++) { ms[a] /= W; mdv[a] /= W; }
  const C = [0, 0, 0, 0, 0, 0, 0, 0, 0]; let vs = 0;
  for (let i = 0; i < n; i++) {
    const x = [src[3 * i] - ms[0], src[3 * i + 1] - ms[1], src[3 * i + 2] - ms[2]], y = [dst[3 * i] - mdv[0], dst[3 * i + 1] - mdv[1], dst[3 * i + 2] - mdv[2]];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[3 * a + b] += w[i] * y[a] * x[b];
    vs += w[i] * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
  }
  for (let k = 0; k < 9; k++) C[k] /= W; vs /= W;
  const { U, S, V } = svd3(C);
  const det = (M: number[]) => M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
  const d = det(U) * det(V) < 0 ? -1 : 1, D = [1, 1, d];
  const R = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { let s = 0; for (let k = 0; k < 3; k++) s += U[3 * i + k] * D[k] * V[3 * j + k]; R[3 * i + j] = s; }
  const s = Math.min(Math.max((S[0] + S[1] + d * S[2]) / vs, sRange[0]), sRange[1]);
  const Rm = [R[0] * ms[0] + R[1] * ms[1] + R[2] * ms[2], R[3] * ms[0] + R[4] * ms[1] + R[5] * ms[2], R[6] * ms[0] + R[7] * ms[1] + R[8] * ms[2]];
  return { s, R, t: [mdv[0] - s * Rm[0], mdv[1] - s * Rm[1], mdv[2] - s * Rm[2]] };
}

// ---- uniform grid nearest neighbour ----
class Grid {
  private cells = new Map<number, number[]>();
  constructor(readonly pts: Float32Array | number[], readonly h = 0.01) {
    for (let i = 0; i < pts.length / 3; i++) { const k = this.key(pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]); let c = this.cells.get(k); if (!c) this.cells.set(k, c = []); c.push(i); }
  }
  private key(x: number, y: number, z: number) { return ((Math.floor(x / this.h) + 512) * 1024 + (Math.floor(y / this.h) + 512)) * 1024 + (Math.floor(z / this.h) + 512); }
  nearest(x: number, y: number, z: number, maxR = 0.3) {
    const cx = Math.floor(x / this.h), cy = Math.floor(y / this.h), cz = Math.floor(z / this.h);
    let best = -1, bd = Infinity;
    for (let r = 0; r * this.h <= maxR; r++) {
      for (let i = cx - r; i <= cx + r; i++) for (let j = cy - r; j <= cy + r; j++) for (let k = cz - r; k <= cz + r; k++) {
        if (Math.max(Math.abs(i - cx), Math.abs(j - cy), Math.abs(k - cz)) !== r) continue;
        const c = this.cells.get(((i + 512) * 1024 + (j + 512)) * 1024 + (k + 512)); if (!c) continue;
        for (const p of c) { const dx = this.pts[3 * p] - x, dy = this.pts[3 * p + 1] - y, dz = this.pts[3 * p + 2] - z, d = dx * dx + dy * dy + dz * dz; if (d < bd) { bd = d; best = p; } }
      }
      if (best >= 0 && Math.sqrt(bd) < r * this.h) break;
    }
    return { i: best, d: Math.sqrt(bd) };
  }
}

// ---- 1. fit ----
// which model body each Z-Anatomy bone moves with (null: the model's own bone stays: hands, feet, patellae)
function boneBody(b: { body: string; name: string }): string | null {
  if (TWIN === 'full') return b.body;
  const n = b.name, sd = n.endsWith('.l') ? 'L' : n.endsWith('.r') ? 'R' : '';
  if (/^(Hip bone|Sacrum|Coccyx)/.test(n)) return 'pelvis';
  if (/^Vertebra [LT]|rib\.|^Costal cartilage|sternum|^Clavicle|^Scapula/.test(n)) return 'torso';
  if (/^Vertebra C|^(Frontal|Occipital|Parietal|Temporal|Sphenoid|Maxilla|Zygomatic)|^Mandible/.test(n)) return 'head';
  if (/^Femur/.test(n)) return `femur_${sd}`;
  if (/^(Tibia|Fibula)/.test(n)) return `tibia_${sd}`;
  if (/^Humerus/.test(n)) return `humerus_${sd}`;
  if (/^Ulna/.test(n)) return `forearm_${sd}`;
  if (/^Radius/.test(n)) return `radius_${sd}`;
  return null;
}
const zBones = new Map<string, number[]>();          // body -> Z-Anatomy bone points (full)
const zShow = new Map<string, { name: string; pos: Float32Array; idx: Uint32Array }[]>();
for (const b of ex.bones) {
  const body = boneBody(b); if (!body) continue;
  const g = geom(b.full); const arr = zBones.get(body) ?? []; for (const v of g.pos) arr.push(v); zBones.set(body, arr);
  const s = geom(b.show); (zShow.get(body) ?? zShow.set(body, []).get(body)!).push({ name: b.name, pos: s.pos, idx: s.idx });
}
const modelOf = (body: string) => { const bi = bodyIx.get(body)!; const out: number[] = []; for (const m of md.meshes) if (m.body === bi) for (let k = 0; k < 3 * m.n; k++) out.push(modelPts[3 * m.off + k]); return out; };
// global similarity from centroids of the registered bodies (both atlases stand upright, z up, facing -y)
const bodiesFit = [...zBones.keys()];
const cz: number[] = [], cm: number[] = [];
for (const b of bodiesFit) {
  const Z = zBones.get(b)!, M = modelOf(b); const c = (P: number[]) => { const o = [0, 0, 0]; for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) o[a] += P[i + a]; return o.map((v) => v / (P.length / 3)); };
  cm.push(...c(M)); cz.push(...c(Z));
}
const G = umeyama(cm, cz, bodiesFit.map(() => 1), [0.7, 1.4]);       // model -> Z, global
console.log('global fit: scale', G.s.toFixed(3));
const fitZ2M = new Map<string, Sim>(); const fitErr: Record<string, string> = {};
for (const b of bodiesFit) {
  const Z = zBones.get(b)!, M = modelOf(b), grid = new Grid(Z, 0.008);
  let S = G;
  for (let it = 0; it < 60; it++) {
    const src: number[] = [], dst: number[] = [], ds: number[] = [];
    for (let i = 0; i < M.length; i += 3) { const p = apply(S, M, i); const n = grid.nearest(p[0], p[1], p[2], 0.15); if (n.i < 0) continue; src.push(M[i], M[i + 1], M[i + 2]); dst.push(Z[3 * n.i], Z[3 * n.i + 1], Z[3 * n.i + 2]); ds.push(n.d); }
    if (ds.length < 12) throw new Error(`fit ${b}: no correspondences at iteration ${it}`);
    const med = [...ds].sort((a, b) => a - b)[ds.length >> 1];
    const w = ds.map((d) => (d < 2.5 * med + 0.002 ? 1 : 0));
    // the scale is kept near the global one: bones of the two atlases differ in shape, not in the person's size
    S = umeyama(src, dst, w, [G.s * 0.85, G.s * 1.15]);
    if (it === 59) fitErr[b] = (1000 * med).toFixed(1) + ' mm';
  }
  fitZ2M.set(b, invert(S));
}
console.log('fit median residual', JSON.stringify(fitErr));

// warp of a Z-Anatomy point into model space: blend of the nearby bodies' transforms (Gaussian in distance excess)
const segPts = bodiesFit.map((b) => { const Z = zBones.get(b)!; const step = Math.max(1, Math.floor(Z.length / 3 / 700)); const P: number[] = []; for (let i = 0; i < Z.length; i += 3 * step) P.push(Z[i], Z[i + 1], Z[i + 2]); return P; });
const segBox = segPts.map((P) => { const lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[i + a]); hi[a] = Math.max(hi[a], P[i + a]); } return { lo, hi }; });
const segSim = bodiesFit.map((b) => fitZ2M.get(b)!);
const SIG = 0.025;
function warp(x: number, y: number, z: number): V3 {
  const dl: number[] = new Array(bodiesFit.length).fill(Infinity);
  let dmin = Infinity;
  const boxD = segBox.map(({ lo, hi }) => Math.hypot(Math.max(lo[0] - x, 0, x - hi[0]), Math.max(lo[1] - y, 0, y - hi[1]), Math.max(lo[2] - z, 0, z - hi[2])));
  const order = boxD.map((d, i) => i).sort((a, b) => boxD[a] - boxD[b]);
  for (const s of order) {
    if (boxD[s] > dmin + 3 * SIG) break;
    const P = segPts[s]; let best = Infinity;
    for (let i = 0; i < P.length; i += 3) { const dx = P[i] - x, dy = P[i + 1] - y, dz = P[i + 2] - z, d = dx * dx + dy * dy + dz * dz; if (d < best) best = d; }
    dl[s] = Math.sqrt(best); dmin = Math.min(dmin, dl[s]);
  }
  const out: V3 = [0, 0, 0]; let W = 0;
  for (let s = 0; s < dl.length; s++) {
    if (!isFinite(dl[s])) continue; const e = (dl[s] - dmin) / SIG; if (e > 3) continue;
    const w = Math.exp(-e * e), p = apply(segSim[s], [x, y, z]); out[0] += w * p[0]; out[1] += w * p[1]; out[2] += w * p[2]; W += w;
  }
  return [out[0] / W, out[1] / W, out[2] / W];
}

// ---- 2. map muscles to actuators ----
const ARM: [RegExp, string[]][] = [
  [/^Clavicular part of deltoid/, ['DELT1']], [/^Acromial part of deltoid/, ['DELT2']], [/^Scapular spinal part of deltoid/, ['DELT3']],
  [/^Supraspinatus/, ['SUPSP']], [/^Infraspinatus/, ['INFSP']], [/^Subscapularis/, ['SUBSC']], [/^Teres minor/, ['TMIN']], [/^Teres major/, ['TMAJ']],
  [/^Clavicular head of pectoralis major/, ['PECM1']], [/^Sternocostal head of pectoralis major/, ['PECM2']], [/^\(Abdominal part of pectoralis major/, ['PECM3']],
  [/^Latissimus dorsi/, ['LAT1', 'LAT2', 'LAT3']], [/^Coracobrachialis/, ['CORB']],
  [/^Long head of triceps/, ['TRIlong']], [/^Lateral head of triceps/, ['TRIlat']], [/^Medial head of triceps/, ['TRImed']], [/^Anconeus/, ['ANC']], [/^Supinator/, ['SUP']],
  [/^Long head of biceps brachii/, ['BIClong']], [/^Short head of biceps brachii/, ['BICshort']], [/^Brachialis/, ['BRA']], [/^Brachioradialis/, ['BRD']],
  [/^Extensor carpi radialis longus/, ['ECRL']], [/^Extensor carpi radialis brevis/, ['ECRB']], [/extensor carpi ulnaris/, ['ECU']],
  [/^Flexor carpi radialis/, ['FCR']], [/flexor carpi ulnaris/, ['FCU']], [/^Palmaris longus/, ['PL']], [/pronator teres/, ['PT']], [/^Pronator quadratus/, ['PQ']],
  [/flexor digitorum superficialis/, ['FDS2', 'FDS3', 'FDS4', 'FDS5']], [/^Flexor digitorum profundus/, ['FDP2', 'FDP3', 'FDP4', 'FDP5']],
  [/^Extensor digitorum$|^Extensor digitorum muscle/, ['EDC2', 'EDC3', 'EDC4', 'EDC5']], [/^Extensor indicis/, ['EIP']], [/^Extensor pollicis longus/, ['EPL']],
  [/^Abductor pollicis longus/, ['APL']], [/^Flexor pollicis longus/, ['FPL']],
];
const LEG: [RegExp, string[]][] = [
  [/^Adductor brevis/, ['addbrev']], [/^Adductor longus/, ['addlong']], [/^Adductor magnus/, ['addmagDist', 'addmagIsch', 'addmagMid']], [/^\(Adductor minimus/, ['addmagProx']],
  [/^Gracilis/, ['grac']], [/^Long head of biceps femoris/, ['bflh']], [/^Short head of biceps femoris/, ['bfsh']],
  [/^Extensor digitorum longus/, ['edl']], [/^Extensor hallucis longus/, ['ehl']], [/^Flexor digitorum longus/, ['fdl']], [/^Flexor hallucis longus/, ['fhl']],
  [/^Lateral head of gastrocnemius/, ['gaslat']], [/^Medial head of gastrocnemius/, ['gasmed']], [/^Gluteus maximus/, ['glmax1', 'glmax2', 'glmax3']],
  [/^Gluteus medius/, ['glmed1', 'glmed2', 'glmed3']], [/^Gluteus minimus/, ['glmin1', 'glmin2', 'glmin3']], [/^Iliacus/, ['iliacus']], [/^Piriformis/, ['piri']],
  [/^Rectus femoris/, ['recfem']], [/^Sartorius/, ['sart']], [/^Semimembranosus/, ['semimem']], [/^Semitendinosus/, ['semiten']], [/^Soleus/, ['soleus']],
  [/^Tensor fasciae latae/, ['tfl']], [/^Tibialis anterior/, ['tibant']], [/^Tibialis posterior/, ['tibpost']], [/^Vastus intermedius/, ['vasint']],
  [/^Vastus lateralis/, ['vaslat']], [/^Vastus medialis/, ['vasmed']], [/^Fibularis brevis/, ['perbrev']], [/^Fibularis longus/, ['perlong']],
  [/gemellus/, ['gem']], [/^Pectineus/, ['pect']], [/^Quadratus femoris/, ['quadfem']], [/^Fibularis tertius/, ['pertert']],
];
const TRUNK: [RegExp, RegExp][] = [
  [/^Psoas major/, /^(Ps_|psoas_)/], [/^Rectus abdominis/, /^rect_abd_/], [/^Iliocostalis lumborum/, /^IL_L/], [/^Iliocostalis thoracis/, /^IL_R/],
  [/^Longissimus thoracis/, /^LTp[TL]_/], [/^Quadratus lumborum/, /^QL_/], [/^Multifidus (lumborum|thoracis)/, /^MF_/],
  [/^External abdominal oblique/, /^EO\d/], [/^Internal abdominal oblique/, /^IO\d/],
];
const actIx = new Map(md.acts.map((a, i) => [a.name, i]));
// muscles the model does not have, moved by a neighbour's paths (motion only: drawn as carrying no force)
const SURROGATE: [RegExp, RegExp][] = [
  [/^Transversus abdominis/, /^IO\d/], [/^(Spinalis|Semispinalis) thoracis/, /^(LTpT_T|MF_m1)/], [/^Serratus posterior inferior/, /^IL_R/],
];
function surrogateFor(zname: string): number[] {
  const side = /\.l$/.test(zname) ? '_l' : '_r', base = zname.replace(/\.(l|r)$/, '');
  for (const [re, are] of SURROGATE) if (re.test(base)) return md.acts.map((a, i) => (are.test(a.name) && a.name.endsWith(side) ? i : -1)).filter((i) => i >= 0);
  return [];
}
function actuatorsFor(zname: string): number[] {
  const side = /\.l$/.test(zname) ? 'L' : /\.r$/.test(zname) ? 'R' : '';
  const base = zname.replace(/\.(l|r)$/, '');
  for (const [re, names] of ARM) if (re.test(base)) return names.map((n) => actIx.get(side === 'L' ? `${n}_left` : n)!).filter((i) => i !== undefined);
  for (const [re, names] of LEG) if (re.test(base)) return names.map((n) => actIx.get(`${n}_${side === 'L' ? 'l' : 'r'}`)!).filter((i) => i !== undefined);
  for (const [re, are] of TRUNK) if (re.test(base)) return md.acts.map((a, i) => (are.test(a.name) && a.name.endsWith(side === 'L' ? '_l' : '_r') ? i : -1)).filter((i) => i >= 0);
  return [];
}

// ---- tendon paths at neutral, resampled to NS points (same rule as the runtime) ----
type Samp = { P: Float32Array; ba: Uint8Array; bb: Uint8Array; al: Float32Array; L: number };
const samples: Samp[] = md.acts.map((a) => {
  const n = a.pts.length / 3, cum = [0];
  for (let k = 1; k < n; k++) cum.push(cum[k - 1] + Math.hypot(a.pts[3 * k] - a.pts[3 * k - 3], a.pts[3 * k + 1] - a.pts[3 * k - 2], a.pts[3 * k + 2] - a.pts[3 * k - 1]));
  const L = cum[n - 1] || 1, P = new Float32Array(3 * NS), ba = new Uint8Array(NS), bb = new Uint8Array(NS), al = new Float32Array(NS);
  let seg = 1;
  for (let s = 0; s < NS; s++) {
    const tgt = (s / (NS - 1)) * L; while (seg < n - 1 && cum[seg] < tgt) seg++;
    const w = Math.min(Math.max((tgt - cum[seg - 1]) / Math.max(cum[seg] - cum[seg - 1], 1e-9), 0), 1);
    for (let c = 0; c < 3; c++) P[3 * s + c] = a.pts[3 * (seg - 1) + c] + (a.pts[3 * seg + c] - a.pts[3 * (seg - 1) + c]) * w;
    ba[s] = a.bodies[seg - 1]; bb[s] = a.bodies[seg]; al[s] = ba[s] === bb[s] ? 0 : w;
  }
  return { P, ba, bb, al, L };
});
// closest point on a resampled path: distance and u in [0, 1]
function onPath(k: number, x: number, y: number, z: number) {
  const P = samples[k].P; let bd = Infinity, bu = 0;
  for (let s = 0; s < NS - 1; s++) {
    const ax = P[3 * s], ay = P[3 * s + 1], az = P[3 * s + 2], dx = P[3 * s + 3] - ax, dy = P[3 * s + 4] - ay, dz = P[3 * s + 5] - az;
    const L2 = dx * dx + dy * dy + dz * dz || 1e-12, t = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / L2, 0), 1);
    const ex2 = ax + t * dx - x, ey = ay + t * dy - y, ez = az + t * dz - z, d = ex2 * ex2 + ey * ey + ez * ez;
    if (d < bd) { bd = d; bu = (s + t) / (NS - 1); }
  }
  return { d: Math.sqrt(bd), u: bu };
}
// nearest model bodies (for muscles with no actuator): distance to each body's bone vertices
const bodyPts = md.bodies.map((_, bi) => { const P: number[] = []; for (const m of md.meshes) if (m.body === bi) { const step = Math.max(1, Math.floor(m.n / 400)); for (let k = 0; k < m.n; k += step) P.push(modelPts[3 * (m.off + k)], modelPts[3 * (m.off + k) + 1], modelPts[3 * (m.off + k) + 2]); } return P; });
const skipBodies = TWIN === 'live' ? /^(patella|thumb|index|middle|ring|little)/ : /lunate|scaphoid|pisiform|triquetrum|capitate|trapez|hamate|mc_|mc$|ph_|thumb|toes|patella/;
const FINGERM = /digitorum|pollicis|indicis|digiti/i;
const ARMLIKE = /deltoid|pectoralis|latissimus|teres|supraspinatus|infraspinatus|subscapularis|brachii|brachialis|brachioradialis|coracobrachialis|anconeus|carpi|pronator|supinator|palmaris|pollicis|indicis|digiti|opponens|^(Extensor|Flexor) digitorum(?! longus)|digitorum (profundus|superficialis)/i;
function allowBody(zname: string, body: string) {
  if (TWIN === 'live') {
    const sd = zname.endsWith('.l') ? 'L' : 'R';
    if (/^(pelvis|torso|head)$/.test(body)) return !(LIMB_MUSCLE.test(zname) && body !== 'pelvis') && !(ARMLIKE.test(zname) && body === 'head');
    if (FINGERM.test(zname) && new RegExp(`^(thumb|index|middle|ring|little)_[pmd]_${sd}$`).test(body)) return true;   // finger tendons follow the finger segments
    if (ARMLIKE.test(zname)) return new RegExp(`^(humerus|forearm|radius|hand)_${sd}$`).test(body);
    if (LIMB_MUSCLE.test(zname)) return new RegExp(`^(femur|tibia)_${sd}$`).test(body);
    return false;
  }
  return (LIMB_MUSCLE.test(zname) ? LIMB_BODIES : TRUNK_BODIES).test(body);
}
// which bones a muscle without paths may follow: the trunk and girdle ones never follow the arm or leg bones
const TRUNK_BODIES = /^(torso|neck|head|scapula_[rl]|clavicle_[rl]|lumbar\d|sacrum|pelvis)$/, LIMB_BODIES = /^(pelvis|femur|tibia|talus|calcn|humerus|ulna|radius)/;
const LIMB_MUSCLE = /gemellus|obturator|quadratus femoris|pectineus|popliteus|plantaris|fibularis/i;
function nearBodies(x: number, y: number, z: number, zname = '', allow?: RegExp, eps = 4e-4) {
  const ds = bodyPts.map((P, bi) => { if (!P.length || (skipBodies.test(md.bodies[bi].name) && !(TWIN === 'live' && FINGERM.test(zname) && /^(thumb|index|middle|ring|little)/.test(md.bodies[bi].name))) || !(allow ? allow.test(md.bodies[bi].name) : allowBody(zname, md.bodies[bi].name))) return Infinity; let b = Infinity; for (let i = 0; i < P.length; i += 3) { const d = (P[i] - x) ** 2 + (P[i + 1] - y) ** 2 + (P[i + 2] - z) ** 2; if (d < b) b = d; } return Math.sqrt(b); });
  const o = ds.map((d, i) => i).sort((a, b) => ds[a] - ds[b]);
  // Shepard weights on the two nearest bodies: smooth across a sheet spanning two bones
  const w1 = 1 / (ds[o[0]] ** 2 + eps) ** 2, w2 = 1 / (ds[o[1]] ** 2 + eps) ** 2;
  return { b1: o[0], b2: o[1], al: w2 / (w1 + w2) };
}

// ---- finger tendons (live twin) ----
// The atlas hand hangs flat and straight; the twin's fingers rest curled forward and are shorter. A tendon distal of the knuckles
// is laid along the chain of its finger's segments (distance past the knuckle scaled into the finger, lateral position mapped from
// the atlas hand's width onto the four fingers, a small offset kept), so it ends where the finger ends and folds with it.
const FINGER_TENDON = /digitorum(?! longus)|pollicis|indicis|digiti minimi/i;
const subV = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dotV = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const crossV = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unitV = (a: V3): V3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const clampV = (x: number, m: number) => Math.max(-m, Math.min(m, x));
type Hand = { hand: V3; cen: V3; a: V3; e1: V3; e2: V3; tK: number; smax: number; lMid: number; scale: number; twMid: number; tw: number[]; chains: V3[][]; len: number[][] };
const HF: Record<string, Hand> = {};
function prepFingers() {
  for (const sd of ['R', 'L']) {
    const bp = (n: string): V3 => md.bodies[bodyIx.get(n)!].pos as V3, hand = bp(`hand_${sd}`);
    const pts: V3[] = [];
    for (const m of ex.muscles) {
      if (!FINGER_TENDON.test(m.name) || /pollicis|hallucis/i.test(m.name) || m.name.endsWith(sd === 'L' ? '.r' : '.l')) continue;
      const g = geom(m.lod1); for (let v = 0; v < g.pos.length / 3; v++) { const P = warp(g.pos[3 * v], g.pos[3 * v + 1], g.pos[3 * v + 2]); if (P[1] < hand[1] - 0.01) pts.push(P); }
    }
    const cen: V3 = [0, 0, 0]; for (const P of pts) for (let a = 0; a < 3; a++) cen[a] += P[a] / pts.length;
    let a: V3 = unitV([0.1, -1, 0.3]);   // principal direction of the strands below the wrist (power iteration)
    for (let it = 0; it < 30; it++) { const n: V3 = [0, 0, 0]; for (const P of pts) { const d = subV(P, cen), k = dotV(d, a); for (let c = 0; c < 3; c++) n[c] += d[c] * k; } a = unitV(n); }
    if (a[1] > 0) a = [-a[0], -a[1], -a[2]];
    const e1 = unitV(crossV(a, [0, 0, 1])), e2 = crossV(e1, a);
    const tt = pts.map((P) => dotV(subV(P, hand), a)), tmax = Math.max(...tt), tK = 0.085;
    const ls = pts.filter((_, i) => tt[i] > tK).map((P) => dotV(subV(P, cen), e1)).sort((x, y) => x - y);
    const lo = ls[Math.floor(ls.length * 0.05)], hi = ls[Math.floor(ls.length * 0.95)];
    const tw = ['index', 'middle', 'ring', 'little', 'thumb'].map((f) => dotV(subV(bp(`${f}_p_${sd}`), hand), e1));
    const twMid = (tw[0] + tw[3]) / 2, chains: V3[][] = [], len: number[][] = [];
    for (const f of ['index', 'middle', 'ring', 'little', 'thumb']) {
      const J0 = bp(`${f}_p_${sd}`), J1 = bp(`${f}_m_${sd}`), J2 = bp(`${f}_d_${sd}`);
      const tip: V3 = [J2[0] + 0.85 * (J2[0] - J1[0]), J2[1] + 0.85 * (J2[1] - J1[1]), J2[2] + 0.85 * (J2[2] - J1[2])], j = [J0, J1, J2, tip];
      chains.push(j); len.push([0, 1, 2].map((i) => Math.hypot(...subV(j[i + 1], j[i]))));
    }
    HF[sd] = { hand, cen, a, e1, e2, tK, smax: Math.max(tmax - tK, 0.02), lMid: (lo + hi) / 2, scale: Math.abs(tw[3] - tw[0]) / (hi - lo || 1), twMid, tw, chains, len };
    console.log('fingers', sd, 'axis', a.map((x) => x.toFixed(2)).join(','), 'strand pts', pts.length, 'reach', tmax.toFixed(3), 'width', (hi - lo).toFixed(3), '-> twin', Math.abs(tw[3] - tw[0]).toFixed(3));
  }
}
if (TWIN === 'live') prepFingers();
function relayFinger(P: V3, zname: string): V3 {
  if (TWIN !== 'live' || !FINGER_TENDON.test(zname) || /hallucis/i.test(zname)) return P;
  const F = HF[zname.endsWith('.l') ? 'L' : 'R']; if (!F) return P;
  const t = dotV(subV(P, F.hand), F.a), w = Math.min(Math.max((t - (F.tK - 0.03)) / 0.03, 0), 1);   // blend in over the 3 cm before the knuckle
  if (w <= 0) return P;
  const thumb = /pollicis/i.test(zname), l = dotV(subV(P, F.cen), F.e1), tgt = F.twMid + (l - F.lMid) * F.scale;
  let best = 0, bd = Infinity; if (thumb) best = 4; else for (let i = 0; i < 4; i++) { const d = Math.abs(tgt - F.tw[i]); if (d < bd) { bd = d; best = i; } }
  const j = F.chains[best], len = F.len[best], total = len[0] + len[1] + len[2];
  let sd = Math.min(Math.max(t - F.tK, 0) * (total / F.smax), total), seg = 0;
  while (seg < 2 && sd > len[seg]) { sd -= len[seg]; seg++; }
  const f = len[seg] ? sd / len[seg] : 0, A = j[seg], B = j[seg + 1];
  const pt: V3 = [A[0] + (B[0] - A[0]) * f, A[1] + (B[1] - A[1]) * f, A[2] + (B[2] - A[2]) * f];
  const o1 = thumb ? 0 : clampV(tgt - F.tw[best], 0.012), o2 = clampV(dotV(subV(P, F.cen), F.e2), 0.012);
  const off: V3 = [F.e1[0] * o1 + F.e2[0] * o2, F.e1[1] * o1 + F.e2[1] * o2, F.e1[2] * o1 + F.e2[2] * o2];
  const d = unitV(subV(B, A)), k = crossV(F.a, d), c = dotV(F.a, d), sn = Math.hypot(...k) || 1e-9, kn = unitV(k), kxv = crossV(kn, off), kd = dotV(kn, off);
  const R: V3 = [0, 1, 2].map((i) => off[i] * c + kxv[i] * sn + kn[i] * kd * (1 - c)) as V3;
  return [P[0] + (pt[0] + R[0] - P[0]) * w, P[1] + (pt[1] + R[1] - P[1]) * w, P[2] + (pt[2] + R[2] - P[2]) * w];
}

// ---- 3. bind and write ----
type Lod = { pos: number[]; nrm: number[]; k1: number[]; k2: number[]; u1: number[]; u2: number[]; w: number[]; b1: number[]; b2: number[]; al: number[]; fl: number[]; idx: number[]; ranges: number[]; sb: number[]; sw: number[] };
const newLod = (): Lod => ({ pos: [], nrm: [], k1: [], k2: [], u1: [], u2: [], w: [], b1: [], b2: [], al: [], fl: [], idx: [], ranges: [], sb: [], sw: [] });
const lods = [newLod(), newLod()];
const muscles: { name: string; acts: string[] }[] = [];
const normalsOf = (pos: number[], idx: Uint32Array | number[], v0: number, nv: number) => {
  const n = new Float32Array(3 * nv);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    const A = 3 * (v0 + a), B = 3 * (v0 + b), C = 3 * (v0 + c);
    const e1 = [pos[B] - pos[A], pos[B + 1] - pos[A + 1], pos[B + 2] - pos[A + 2]], e2 = [pos[C] - pos[A], pos[C + 1] - pos[A + 1], pos[C + 2] - pos[A + 2]];
    const cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz2 = e1[0] * e2[1] - e1[1] * e2[0];
    for (const v of [a, b, c]) { n[3 * v] += cx; n[3 * v + 1] += cy; n[3 * v + 2] += cz2; }
  }
  for (let v = 0; v < nv; v++) { const l = Math.hypot(n[3 * v], n[3 * v + 1], n[3 * v + 2]) || 1; n[3 * v] /= l; n[3 * v + 1] /= l; n[3 * v + 2] /= l; }
  return n;
};
// weights made in Blender (blender/anatomy/rig.py): four bones per vertex, masked to the bones a muscle can plausibly follow
const RIGW = [0, 1].map((L) => { const f = `${MSRC}/rig_lod${L}_w.bin`; if (TWIN !== 'live' || !existsSync(f)) return null; const b = readFileSync(f), n = b.length / 20; return { i: new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + 4 * n)), w: new Float32Array(b.buffer.slice(b.byteOffset + 4 * n, b.byteOffset + 20 * n)) }; });
function rigAllow(zname: string, hasActs: boolean): RegExp {
  const sd = zname.endsWith('.l') ? 'L' : 'R';
  if (hasActs || LIMB_MUSCLE.test(zname)) return new RegExp(`^(pelvis|(femur|tibia|foot)_${sd})$`);
  if (/pectoralis minor/i.test(zname)) return /^torso$/;   // ribs to shoulder blade: never on the arm
  if (ARMLIKE.test(zname)) return new RegExp(`^(torso|(humerus|forearm|radius|hand|(thumb|index|middle|ring|little)_[pmd])_${sd})$`);
  if (/masseter|temporalis|pterygoid/i.test(zname)) return /^head$/;
  if (/sternocleido|scalen|splenius|longus colli|capitis/i.test(zname)) return /^(torso|head)$/;
  return /^(pelvis|torso|head)$/;
}
// ---- muscles that cross the shoulder (live twin) ----
// Skinned to the arm by weights alone, a vertex far from the joint swings with the arm: the latissimus opened like a wing. A muscle is pulled at
// its tendon instead: it stays on one bone and only shares, fading with distance, the travel of its attachment point on the other. Each pull is
// one extra matrix at run time: `from`'s motion, carried along by how far `at` moved with `to` (indices from md.bodies.length on).
// The deltoid caps the joint instead: its middle turns half as far as the arm about the shoulder (`axis`: along the arm at rest), so it stays round.
type Pull = { from: number; to: number; at: V3; axis?: V3 };
type Cross = { arm: boolean; end: 'near' | 'low' | 'high'; fade: number; rigid: number };   // arm: lies on the arm, pulled by the trunk
const CAP = /deltoid/i;
const pulls: Pull[][] = [[], []];
function crosses(zname: string): Cross | null {
  if (TWIN !== 'live') return null;
  if (/latissimus/i.test(zname)) return { arm: false, end: 'near', fade: 0.24, rigid: 0.035 };
  if (/pectoralis major|^Teres|spinatus|subscapularis/i.test(zname)) return { arm: false, end: 'near', fade: 0.17, rigid: 0.03 };
  if (CAP.test(zname)) return { arm: false, end: 'low', fade: 0, rigid: 0 };   // weighted between its two ends below
  if (/biceps brachii|Long head of triceps|coracobrachialis/i.test(zname)) return { arm: true, end: 'high', fade: 0.12, rigid: 0.02 };
  return null;
}
const ramp = (x: number) => { const t = Math.min(Math.max(x, 0), 1); return t * t * (3 - 2 * t); };
const bonePts = new Map<string, V3[]>();
const bonePtsOf = (body: string) => { let P = bonePts.get(body); if (!P) { P = []; for (const b of zShow.get(body)!) for (let v = 0; v < b.pos.length; v += 3) P.push(apply(fitZ2M.get(body)!, b.pos, v)); bonePts.set(body, P); } return P; };
/** The vertices of a muscle's end on the bone it is pulled by. */
function attachment(P: number[], v0: number, nv: number, c: Cross, to: string): V3[] {
  const V = Array.from({ length: nv }, (_, v) => P.slice(3 * (v0 + v), 3 * (v0 + v) + 3) as V3);
  const B = c.end === 'near' ? bonePtsOf(to) : [];
  const d = V.map((p) => c.end === 'low' ? p[1] : c.end === 'high' ? -p[1] : Math.min(...B.map((b) => Math.hypot(b[0] - p[0], b[1] - p[1], b[2] - p[2]))));
  const lim = Math.min(...d) + (c.end === 'near' ? 0.005 : 0.012);
  return V.filter((_, v) => d[v] < lim);
}
const t0 = Date.now();
let unmappedNames: string[] = [];
for (const m of ex.muscles) {
  const own = actuatorsFor(m.name), sur = own.length ? [] : surrogateFor(m.name), acts = own.length ? own : sur;
  const flag = own.length ? 0 : 1;   // 1: no force in this model (drawn neutral)
  if (!own.length) unmappedNames.push(m.name + (sur.length ? ' (moved by neighbours)' : ''));
  muscles.push({ name: m.name, acts: own.map((k) => md.acts[k].name) });
  for (const L of [0, 1]) {
    const g = geom(m[`lod${L}`]), D = lods[L], v0 = D.pos.length / 3, nv = g.pos.length / 3;
    D.ranges.push(v0, nv, D.idx.length, g.idx.length);
    for (let v = 0; v < nv; v++) D.pos.push(...relayFinger(warp(g.pos[3 * v], g.pos[3 * v + 1], g.pos[3 * v + 2]), m.name));
    for (const i of g.idx) D.idx.push(i);
    const N = normalsOf(D.pos, g.idx, v0, nv);
    const cr = crosses(m.name), arm = bodyIx.get(`humerus_${m.name.endsWith('.l') ? 'L' : 'R'}`)!, trunk = bodyIx.get('torso')!;
    const from = cr?.arm ? arm : trunk, to = cr?.arm ? trunk : arm, att = cr ? attachment(D.pos, v0, nv, cr, md.bodies[to].name) : [];
    const cap = CAP.test(m.name) && cr ? attachment(D.pos, v0, nv, { ...cr, end: 'near' }, 'torso') : null;
    if (cap) { const S = md.bodies[arm].pos as V3; pulls[L].push({ from, to, at: S, axis: unitV(subV(md.bodies[bodyIx.get(`forearm_${m.name.endsWith('.l') ? 'L' : 'R'}`)!].pos as V3, S)) }); }
    else if (cr) pulls[L].push({ from, to, at: [0, 1, 2].map((a) => att.reduce((q, p) => q + p[a], 0) / att.length) as V3 });
    for (let v = 0; v < nv; v++) {
      const x = D.pos[3 * (v0 + v)], y = D.pos[3 * (v0 + v) + 1], z = D.pos[3 * (v0 + v) + 2];
      D.nrm.push(N[3 * v], N[3 * v + 1], N[3 * v + 2]); D.fl.push(flag);
      if (acts.length) {
        const c = acts.map((k) => ({ k, ...onPath(k, x, y, z) })).sort((a, b) => a.d - b.d);
        const p1 = c[0], p2 = c[1] ?? c[0];
        const w1 = 1 / (p1.d + 0.004) ** 2, w2 = p2 === p1 ? 0 : 1 / (p2.d + 0.004) ** 2;
        const s1 = Math.round(p1.u * (NS - 1)), S1 = samples[p1.k];
        D.k1.push(p1.k); D.k2.push(p2.k); D.u1.push(p1.u); D.u2.push(p2.u); D.w.push(w1 / (w1 + w2));
        // bodies the primary path runs between at u (interpolated blend along that segment)
        const sA = Math.min(Math.floor(p1.u * (NS - 1)), NS - 2), f = p1.u * (NS - 1) - sA;
        void s1;
        const ba = S1.ba[sA], bb = S1.bb[sA], al0 = S1.al[sA], al1 = S1.bb[sA + 1] === bb && S1.ba[sA + 1] === ba ? S1.al[sA + 1] : (S1.ba[sA + 1] === bb ? 1 : al0);
        if (TWIN === 'live') {
          // the belly follows the bone it lies on (femur, tibia, foot); the path's own blend ran pelvis to patella along the chord
          const sd = m.name.endsWith('.l') ? 'L' : 'R', nb = nearBodies(x, y, z, m.name, new RegExp(`^(pelvis|(femur|tibia|foot)_${sd})$`), 9e-4);
          D.b1.push(nb.b1); D.b2.push(nb.b2); D.al.push(nb.al);
        } else { D.b1.push(ba); D.b2.push(bb); D.al.push(Math.min(Math.max(al0 + (al1 - al0) * f, 0), 1)); }
      } else {
        const nb = nearBodies(x, y, z, m.name);
        D.k1.push(0xffff); D.k2.push(0xffff); D.u1.push(0); D.u2.push(0); D.w.push(0); D.b1.push(nb.b1); D.b2.push(nb.b2); D.al.push(nb.al);
      }
      {   // four-bone skin weights from the Blender rig, masked; vertices the rig cannot place keep the two-body blend
        const R = RIGW[L]; let allow = rigAllow(m.name, acts.length > 0 && own.length > 0);
        if (cr) allow = cr.arm ? new RegExp(`^(humerus|forearm|radius)_${m.name.endsWith('.l') ? 'L' : 'R'}$`) : /^(torso|pelvis)$/;
        const ids = [0, 0, 0, 0], ws = [0, 0, 0, 0]; let tot = 0;
        if (R) for (let k = 0; k < 4; k++) { const bi = R.i[4 * (v0 + v) + k], wk = R.w[4 * (v0 + v) + k]; if (wk > 0 && allow.test(md.bodies[bi].name)) { ids[k] = bi; ws[k] = wk; tot += wk; } }
        if (!R || tot < 0.35) { const nb = nearBodies(x, y, z, m.name, allow, 9e-4); ids[0] = nb.b1; ids[1] = nb.b2; ws[0] = 1 - nb.al; ws[1] = nb.al; ws[2] = ws[3] = 0; tot = 1; }
        if (cr) {
          const gap = (Q: V3[]) => Math.min(...Q.map((p) => Math.hypot(p[0] - x, p[1] - y, p[2] - z)));
          const d = gap(att), t = cap ? gap(cap) / (gap(cap) + d) : 0;
          const pull = cap ? Math.min(2 * t, 1) : 1 - ramp(d / cr.fade), fast = cap ? Math.max(2 * t - 1, 0) : 1 - ramp(d / cr.rigid);
          const [i, j] = [0, 1, 2, 3].sort((a, b) => ws[b] - ws[a]), own2 = (1 - pull) / (ws[i] + ws[j]), a = ids[i], b = ids[j], wa = ws[i] * own2, wb = ws[j] * own2;
          ids.splice(0, 4, a, b, md.bodies.length + pulls[L].length - 1, to); ws.splice(0, 4, wa, wb, pull * (1 - fast), pull * fast); tot = 1;
        }
        for (let k = 0; k < 4; k++) { D.sb.push(ids[k]); D.sw.push(ws[k] / tot); }
      }
    }
  }
}
// ---- hand the fitted meshes and the skeleton to Blender (blender/anatomy/rig.py makes the weights; read back below) ----
if (TWIN === 'live') {
  const bp = (n: string): V3 => md.bodies[bodyIx.get(n)!].pos as V3;
  const parentOf = (n: string): string | null => {
    const sd = n.slice(-1);
    if (n === 'pelvis') return null; if (n === 'torso') return 'pelvis'; if (n === 'head') return 'torso';
    if (/^humerus/.test(n)) return 'torso'; if (/^forearm/.test(n)) return `humerus_${sd}`; if (/^radius/.test(n)) return `forearm_${sd}`; if (/^hand/.test(n)) return `radius_${sd}`;
    const f = n.match(/^(thumb|index|middle|ring|little)_([pmd])_/); if (f) return f[2] === 'p' ? `hand_${sd}` : `${f[1]}_${f[2] === 'm' ? 'p' : 'm'}_${sd}`;
    if (/^femur/.test(n)) return 'pelvis'; if (/^(tibia|patella)/.test(n)) return `femur_${sd}`; if (/^foot/.test(n)) return `tibia_${sd}`;
    return null;
  };
  const kids = new Map<string, string[]>(); for (const b of md.bodies) { const pa = parentOf(b.name); if (pa) (kids.get(pa) ?? kids.set(pa, []).get(pa)!).push(b.name); }
  const bones = md.bodies.map((b) => {
    const head = b.pos as V3, ch = (kids.get(b.name) ?? []).filter((c) => !/^patella/.test(c)); let tail: V3;
    if (ch.length) { tail = [0, 0, 0]; for (const c of ch) { const q = bp(c); for (let a = 0; a < 3; a++) tail[a] += q[a] / ch.length; } }
    else if (/^foot/.test(b.name)) tail = [head[0], head[1] + 0.02, head[2] + 0.2];
    else if (/^head/.test(b.name)) tail = [head[0], head[1] + 0.2, head[2]];
    else if (/_d_/.test(b.name)) { const pa = bp(parentOf(b.name)!); tail = [head[0] + 0.85 * (head[0] - pa[0]), head[1] + 0.85 * (head[1] - pa[1]), head[2] + 0.85 * (head[2] - pa[2])]; }
    else tail = [head[0], head[1] - 0.05, head[2]];
    if (Math.hypot(tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]) < 0.01) tail = [head[0], head[1] - 0.02, head[2]];
    return { name: b.name, parent: parentOf(b.name), head, tail };
  });
  writeFileSync(`${MSRC}/rig_in.json`, JSON.stringify({ bones, muscles: ex.muscles.map((m: { name: string }) => m.name), ranges: lods.map((D) => D.ranges) }));
  lods.forEach((D, L) => { writeFileSync(`${MSRC}/rig_lod${L}_pos.f32`, Buffer.from(new Float32Array(D.pos).buffer)); writeFileSync(`${MSRC}/rig_lod${L}_idx.u32`, Buffer.from(new Uint32Array(D.idx).buffer)); });
}
console.log('bound', ex.muscles.length, 'muscles in', ((Date.now() - t0) / 1000).toFixed(1), 's; no actuator:', [...new Set(unmappedNames.map((n) => n.replace(/\.(l|r)$/, '')))].join(', '));

// bones (Z-Anatomy display meshes, rigid on their model body) and discs (between two vertebrae)
const boneOut: { body: number; name: string; pos: number[]; idx: number[]; nrm: number[] }[] = [];
for (const [body, list] of zShow) {
  const S = fitZ2M.get(body)!;
  for (const b of list) { const pos: number[] = []; for (let v = 0; v < b.pos.length; v += 3) pos.push(...apply(S, b.pos, v)); boneOut.push({ body: bodyIx.get(body)!, name: b.name, pos, idx: Array.from(b.idx), nrm: Array.from(normalsOf(pos, b.idx, 0, pos.length / 3)) }); }
}
const DISC_BODIES: Record<string, [string, string]> = { 'T12-L1': ['lumbar1', 'torso'], 'L1-L2': ['lumbar2', 'lumbar1'], 'L2-L3': ['lumbar3', 'lumbar2'], 'L3-L4': ['lumbar4', 'lumbar3'], 'L4-L5': ['lumbar5', 'lumbar4'], 'L5-S1': ['sacrum', 'lumbar5'] };
const discOut: { name: string; lower: number; upper: number; pos: number[]; idx: number[]; nrm: number[]; al: number[] }[] = [];
for (const dsc of TWIN === 'full' ? ex.discs : []) {
  const lvl = dsc.name.replace('Intervertebral disc ', ''), [lo, up] = DISC_BODIES[lvl], g = geom(dsc.mesh);
  const pos: number[] = []; for (let v = 0; v < g.pos.length; v += 3) pos.push(...warp(g.pos[v], g.pos[v + 1], g.pos[v + 2]));
  // blend from the lower vertebra (0) to the upper (1) by height along the line between the two body origins
  const A = md.bodies[bodyIx.get(lo)!].pos, B = md.bodies[bodyIx.get(up)!].pos;
  const ax = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], an = Math.hypot(ax[0], ax[1], ax[2]); for (let a = 0; a < 3; a++) ax[a] /= an;
  const h = []; for (let v = 0; v < pos.length; v += 3) h.push(pos[v] * ax[0] + pos[v + 1] * ax[1] + pos[v + 2] * ax[2]);
  const hmin = Math.min(...h), hmax = Math.max(...h);
  discOut.push({ name: lvl, lower: bodyIx.get(lo)!, upper: bodyIx.get(up)!, pos, idx: Array.from(g.idx), nrm: Array.from(normalsOf(pos, g.idx, 0, pos.length / 3)), al: h.map((x) => (x - hmin) / (hmax - hmin || 1)) });
}

// ---- knee cutaway parts (blender/anatomy/knee_build.py): fitted like the muscles, skinned to femur / patella / tibia ----
const KNEE_CLS = ['bone', 'cartilage', 'ligament', 'tendon', 'meniscus', 'fat', 'artery', 'vein', 'nerve'];
let kneeOut: { pos: number[]; nrm: number[]; sb: number[]; sw: number[]; cls: number[]; idx: number[]; ranges: number[]; parts: { name: string; cls: string }[]; anchors: Record<string, V3> } | null = null;
if (TWIN === 'live' && existsSync(`${SRC}/knee_parts.json`)) {
  const kj = JSON.parse(readFileSync(`${SRC}/knee_parts.json`, 'utf8')) as { zj: number; parts: { name: string; cls: string; off: number; nv: number; ni: number }[] };
  const kb = readFileSync(`${SRC}/knee_parts.bin`);
  const F = bodyIx.get('femur_R')!, T = bodyIx.get('tibia_R')!, P = bodyIx.get('patella_R')!;
  const K = { pos: [] as number[], nrm: [] as number[], sb: [] as number[], sw: [] as number[], cls: [] as number[], idx: [] as number[], ranges: [] as number[], parts: [] as { name: string; cls: string }[], anchors: {} as Record<string, V3> };
  const ramp = (z: number, z0: number, z1: number) => { const t = Math.min(Math.max((z - z0) / (z1 - z0 || 1), 0), 1); return t * t * (3 - 2 * t); };   // 0 at z0 .. 1 at z1
  for (const e of kj.parts) {
    // knee_parts.bin: per part float32 positions, then uint32 indices (offsets in bytes)
    const g = { pos: new Float32Array(kb.buffer.slice(kb.byteOffset + e.off, kb.byteOffset + e.off + e.nv * 12)), idx: new Uint32Array(kb.buffer.slice(kb.byteOffset + e.off + e.nv * 12, kb.byteOffset + e.off + e.nv * 12 + e.ni * 4)) };
    const nv = e.nv, v0 = K.pos.length / 3, zs: number[] = []; for (let v = 0; v < nv; v++) zs.push(g.pos[3 * v + 2]);
    let zmin = Math.min(...zs), zmax = Math.max(...zs);
    const nm = e.name, own = (b: number) => [b, b, b, b];
    for (let v = 0; v < nv; v++) {
      const w = warp(g.pos[3 * v], g.pos[3 * v + 1], g.pos[3 * v + 2]); K.pos.push(w[0], w[1], w[2]); K.cls.push(KNEE_CLS.indexOf(e.cls));
      const z = g.pos[3 * v + 2]; let ids = own(F), ws = [1, 0, 0, 0];
      const two = (a: number, b: number, t: number) => { ids = [a, b, a, a]; ws = [1 - t, t, 0, 0]; };   // t = share of b
      if (/^Femur|^Femoral cartilage/.test(nm)) two(F, F, 0);
      else if (/^(Tibia|Fibula|Tibial cartilage)/.test(nm)) two(T, T, 0);
      else if (/^Patella|^Patellar cartilage/.test(nm)) two(P, P, 0);
      else if (/meniscus/i.test(nm)) two(T, F, 0.15);
      else if (/meniscotibial|Transverse ligament/i.test(nm)) two(T, T, 0);
      else if (/Patellar ligament/.test(nm)) two(P, T, ramp(z, zmax, zmin));          // patella above, tibia below
      else if (/Quadriceps tendon/.test(nm)) two(F, P, ramp(z, zmax, zmin));           // femur (muscle) above, patella below
      else if (/fat/i.test(nm)) two(P, T, ramp(z, zmax, zmin));
      else if (e.cls === 'ligament') two(F, T, ramp(z, zmax, zmin));
      else two(F, T, ramp(z, kj.zj + 0.03, kj.zj - 0.03));                              // vessels and nerves: thigh above, leg below
      for (let k = 0; k < 4; k++) { K.sb.push(ids[k]); K.sw.push(ws[k]); }
    }
    for (let i = 0; i < e.ni; i++) K.idx.push(g.idx[i]);
    const N = normalsOf(K.pos, g.idx, v0, nv); for (let i = 0; i < N.length; i++) K.nrm.push(N[i]);
    K.ranges.push(v0, nv, K.idx.length - e.ni, e.ni); K.parts.push({ name: nm, cls: e.cls });
    const c: V3 = [0, 0, 0]; for (let v = 0; v < nv; v++) for (let a2 = 0; a2 < 3; a2++) c[a2] += K.pos[3 * (v0 + v) + a2] / nv; K.anchors[nm] = c;
  }
  kneeOut = K;
  console.log('knee parts', K.parts.length, 'verts', K.pos.length / 3, 'tris', K.idx.length / 3);
}

// neutral path samples for the runtime (path displacement against the blended bone motion)
const pathBlock = { P: new Float32Array(md.acts.length * NS * 3), ba: new Uint8Array(md.acts.length * NS), bb: new Uint8Array(md.acts.length * NS), al: new Float32Array(md.acts.length * NS), L: new Float32Array(md.acts.length) };
samples.forEach((s, k) => { pathBlock.P.set(s.P, k * NS * 3); pathBlock.ba.set(s.ba, k * NS); pathBlock.bb.set(s.bb, k * NS); pathBlock.al.set(s.al, k * NS); pathBlock.L[k] = s.L; });
const bodyNeutral = new Float32Array(md.bodies.length * 12);
md.bodies.forEach((b, i) => { bodyNeutral.set(b.pos, 12 * i); bodyNeutral.set(b.mat, 12 * i + 3); });

// ---- write: one file per level of detail, plus a shared file (bones, discs, paths) ----
class Writer {
  parts: Buffer[] = []; at = 0; meta: Record<string, unknown> = {};
  add(name: string, arr: ArrayBufferView) {
    const pad = (4 - (this.at % 4)) % 4; if (pad) { this.parts.push(Buffer.alloc(pad)); this.at += pad; }
    this.meta[name] = { off: this.at, len: arr.byteLength, type: arr.constructor.name };
    this.parts.push(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength)); this.at += arr.byteLength;
  }
  write(file: string, extra: Record<string, unknown>) {
    const head = Buffer.from(JSON.stringify({ ...extra, arrays: this.meta }));
    const len = Buffer.alloc(4); len.writeUInt32LE(head.length);
    const body = Buffer.concat([len, head, Buffer.alloc((4 - ((4 + head.length) % 4)) % 4), ...this.parts]);
    const gz = gzipSync(body, { level: 9 }); writeFileSync(file, gz); return gz.length;
  }
}
// positions quantised to 16 bits over the model's bounding box
// the twin's own axes: MuJoCo model space is z up; the Motion Twin is y up (and a little larger)
const BOX = TWIN === 'live' ? { lo: [-0.5, -0.06, -0.45], size: [1.0, 2.0, 0.9] } : { lo: [-0.4, -0.25, -0.02], size: [0.8, 0.7, 1.84] };
const q16 = (pos: number[]) => { const o = new Uint16Array(pos.length); for (let i = 0; i < pos.length; i++) { const a = i % 3; o[i] = Math.round(Math.min(Math.max((pos[i] - BOX.lo[a]) / BOX.size[a], 0), 1) * 65535); } return o; };
const s8 = (n: number[]) => Int8Array.from(n, (v) => Math.round(Math.max(-1, Math.min(1, v)) * 127));
mkdirSync(OUT, { recursive: true });
const sizes: string[] = [];
lods.forEach((D, L) => {
  const w = new Writer();
  w.add('pos', q16(D.pos)); w.add('nrm', s8(D.nrm));
  w.add('k', Uint16Array.from(D.k1.flatMap((k, i) => [k, D.k2[i]])));
  w.add('u', Uint16Array.from(D.u1.flatMap((u, i) => [Math.round(u * 65535), Math.round(D.u2[i] * 65535)])));
  w.add('w', Uint8Array.from(D.w, (v) => Math.round(v * 255)));
  if (RIGW[L]) { w.add('sb', Uint8Array.from(D.sb)); w.add('sw', Uint8Array.from(D.sw, (v) => Math.round(v * 255))); }
  w.add('b', Uint8Array.from(D.b1.flatMap((b, i) => [b, D.b2[i], Math.round(D.al[i] * 255), D.fl[i]])));
  // indices local to each muscle (uint16), offsets in ranges
  w.add('idx', Uint16Array.from(D.idx)); w.add('ranges', Uint32Array.from(D.ranges));
  sizes.push(`lod${L}: ${D.pos.length / 3} verts, ${D.idx.length / 3} tris, ${(w.write(`${OUT}/muscles_lod${L}.bin`, { box: BOX, muscles: muscles.map((m) => m.name), pulls: pulls[L] }) / 1e6).toFixed(2)} MB`);
});
{
  const w = new Writer();
  const bp: number[] = [], bn: number[] = [], bi: number[] = [], bb: number[] = [], br: number[] = [];
  for (const b of boneOut) { const v0 = bp.length / 3; br.push(v0, b.pos.length / 3, bi.length, b.idx.length, b.body); bp.push(...b.pos); bn.push(...b.nrm); bi.push(...b.idx); for (let v = 0; v < b.pos.length / 3; v++) bb.push(b.body); }
  w.add('bonePos', q16(bp)); w.add('boneNrm', s8(bn)); w.add('boneIdx', Uint16Array.from(bi)); w.add('boneRanges', Uint32Array.from(br));
  const dp: number[] = [], dn: number[] = [], di: number[] = [], da: number[] = [], dr: number[] = [];
  for (const d of discOut) { dr.push(dp.length / 3, d.pos.length / 3, di.length, d.idx.length, d.lower, d.upper); dp.push(...d.pos); dn.push(...d.nrm); di.push(...d.idx); da.push(...d.al); }
  w.add('discPos', Float32Array.from(dp)); w.add('discNrm', s8(dn)); w.add('discIdx', Uint16Array.from(di)); w.add('discAl', Float32Array.from(da)); w.add('discRanges', Uint32Array.from(dr));
  w.add('pathP', pathBlock.P); w.add('pathBa', pathBlock.ba); w.add('pathBb', pathBlock.bb); w.add('pathAl', pathBlock.al); w.add('pathL', pathBlock.L);
  w.add('bodyNeutral', bodyNeutral);
  const size = w.write(`${OUT}/shared.bin`, {
    twin: TWIN, scaleK: (md as { scaleK?: number }).scaleK ?? 1, ns: NS, box: BOX, nbody: md.bodies.length, nu: md.acts.length, acts: md.acts.map((a) => a.name), bodyNames: md.bodies.map((b) => b.name),
    bones: boneOut.map((b) => b.name), boneBodies: [...new Set(boneOut.map((b) => md.bodies[b.body].name))], discs: discOut.map((d) => d.name),
    muscles, fit: fitErr,
    source: 'Z-Anatomy (CC BY-SA 4.0), models from BodyParts3D (DBCLS, CC BY-SA 2.1 JP); fitted to MyoFullBody by KINEMA',
  });
  sizes.push(`shared: ${boneOut.length} bones, ${discOut.length} discs, ${(size / 1e6).toFixed(2)} MB`);
}
if (kneeOut) {
  const w = new Writer();
  w.add('pos', q16(kneeOut.pos)); w.add('nrm', s8(kneeOut.nrm)); w.add('sb', Uint8Array.from(kneeOut.sb)); w.add('sw', Uint8Array.from(kneeOut.sw, (v) => Math.round(v * 255)));
  w.add('cls', Uint8Array.from(kneeOut.cls)); w.add('idx', Uint16Array.from(kneeOut.idx)); w.add('ranges', Uint32Array.from(kneeOut.ranges));
  sizes.push(`knee: ${kneeOut.parts.length} parts, ${kneeOut.pos.length / 3} verts, ${kneeOut.idx.length / 3} tris, ${(w.write(`${OUT}/knee.bin`, { box: BOX, parts: kneeOut.parts, classes: KNEE_CLS, anchors: kneeOut.anchors, source: 'Z-Anatomy (CC BY-SA 4.0) refined, plus procedural cartilage, vessels, nerves and tendons made by KINEMA (schematic)' }) / 1e6).toFixed(2)} MB`);
}
console.log(sizes.join('\n'));
