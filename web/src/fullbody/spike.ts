/**
 * Feasibility test: can the MyoFullBody model (MuscleMimic, ~290 muscles) run per camera frame in the
 * browser with MuJoCo WASM? Times the pieces a live full-body twin would need every frame:
 *   1. kinematics + muscle paths + moment arms (mj_fwdPosition)
 *   2. inverse dynamics (mj_inverse)
 *   3. static optimisation: share the joint torques across all muscles (min sum a^2 + residuals)
 * Results are written to the page and to window.__spike.
 */
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';

const out = document.getElementById('out')!;
const log = (s: string) => { out.textContent = (out.textContent === 'Loading…' ? '' : out.textContent + '\n') + s; };

async function main() {
  const t0 = performance.now();
  const mj = await loadMujoco({ locateFile: (f: string) => (f.endsWith('.wasm') ? wasmUrl : f) });
  const tWasm = performance.now() - t0;

  // model files into the in-memory filesystem, keeping their relative paths (the XML includes use ../)
  const base = import.meta.env.BASE_URL + 'fullbody/';
  const files = (await (await fetch(base + 'files.txt')).text()).split('\n').map((s) => s.trim()).filter(Boolean);
  const FS = (mj as unknown as { FS: { mkdirTree(p: string): void; writeFile(p: string, d: Uint8Array): void } }).FS;
  const t1 = performance.now();
  let bytes = 0;
  await Promise.all(files.map(async (f) => {
    const buf = new Uint8Array(await (await fetch(base + f)).arrayBuffer());
    bytes += buf.length;
    FS.mkdirTree('/work/' + f.split('/').slice(0, -1).join('/'));
    FS.writeFile('/work/' + f, buf);
  }));
  const tFetch = performance.now() - t1;

  const t2 = performance.now();
  const model = mj.MjModel.from_xml_path('/work/model/body/myofullbody.xml');
  const data = new mj.MjData(model);
  const tCompile = performance.now() - t2;
  const nq = model.nq, nv = model.nv, nu = model.nu;
  log(`MuJoCo WASM loaded in ${tWasm.toFixed(0)} ms; model files ${(bytes / 1e6).toFixed(1)} MB fetched in ${tFetch.toFixed(0)} ms; compiled in ${tCompile.toFixed(0)} ms`);
  log(`Model: nq ${nq}, nv ${nv} (6 of them the free root), actuators (muscles) ${nu}, tendons ${model.ntendon}, bodies ${model.nbody}, joints ${model.njnt}`);

  // a plausible pose: keyframe 0 if there is one, else the default, plus small joint changes each frame
  mj.mj_resetData(model, data);
  const qpos = data.qpos as Float64Array, qvel = data.qvel as Float64Array, qacc = data.qacc as Float64Array;
  const q0 = Float64Array.from(qpos);
  const jntType = model.jnt_type as Int32Array, jntQ = model.jnt_qposadr as Int32Array, jntRange = model.jnt_range as Float64Array, jntLimited = model.jnt_limited as Uint8Array;
  const setPose = (k: number) => {
    qpos.set(q0);
    for (let j = 0; j < model.njnt; j++) {
      if (jntType[j] !== 3) continue;   // hinge joints only (slides and the free root keep their default)
      const lo = jntLimited[j] ? jntRange[2 * j] : -0.5, hi = jntLimited[j] ? jntRange[2 * j + 1] : 0.5;
      const mid = Math.min(Math.max(0, lo), hi);
      qpos[jntQ[j]] = mid + 0.25 * (hi - lo) * Math.sin(0.7 * k + j) * 0.5;
    }
    for (let i = 0; i < nv; i++) { qvel[i] = 0.3 * Math.sin(k + i); qacc[i] = 2 * Math.cos(0.5 * k + i); }
  };

  const N = 120;
  const time = (fn: (k: number) => void) => {
    fn(0);   // warm up
    const s = performance.now();
    for (let k = 1; k <= N; k++) fn(k);
    return (performance.now() - s) / N;
  };

  const tPos = time((k) => { setPose(k); mj.mj_fwdPosition(model, data); });
  const tInv = time((k) => { setPose(k); mj.mj_inverse(model, data); });

  // moment arms: sparse actuator_moment rows (one per muscle), columns = dofs
  const rownnz = data.moment_rownnz as Int32Array, rowadr = data.moment_rowadr as Int32Array, colind = data.moment_colind as Int32Array;
  const gainprm = model.actuator_gainprm as Float64Array;   // muscle: [range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax, ...] (10 per actuator)
  const NG = gainprm.length / nu;
  const sigma = 2;   // residual allowance (N m) on every non-root dof
  const nd = nv - 6;
  const K = new Float64Array(nd * nd), rhs = new Float64Array(nd), y = new Float64Array(nd);
  const a = new Float64Array(nu), state = new Int8Array(nu);
  let lastIters = 0, lastNonzero = 0;
  const so = () => {
    const mom = data.actuator_moment as Float64Array, tau = data.qfrc_inverse as Float64Array;
    state.fill(0);
    let iters = 0;
    for (; iters < 14; iters++) {
      K.fill(0);
      for (let r = 0; r < nd; r++) { K[r * nd + r] = sigma * sigma; rhs[r] = tau[r + 6]; }
      for (let i = 0; i < nu; i++) {
        const cap = gainprm[i * NG + 2], ad = rowadr[i], n = rownnz[i];
        if (state[i] === 1) { for (let p = 0; p < n; p++) { const c = colind[ad + p] - 6; if (c >= 0) rhs[c] -= mom[ad + p] * cap; } continue; }
        if (state[i] === -1) continue;
        for (let p = 0; p < n; p++) {
          const c = colind[ad + p] - 6; if (c < 0) continue;
          const vc = mom[ad + p] * cap;
          for (let q = 0; q < n; q++) { const d = colind[ad + q] - 6; if (d >= 0) K[c * nd + d] += vc * mom[ad + q] * cap; }
        }
      }
      cholSolve(K, rhs, y, nd);
      let changed = false;
      for (let i = 0; i < nu; i++) {
        if (state[i] !== 0) { a[i] = state[i] === 1 ? 1 : 0; continue; }
        const cap = gainprm[i * NG + 2], ad = rowadr[i], n = rownnz[i];
        let v = 0;
        for (let p = 0; p < n; p++) { const c = colind[ad + p] - 6; if (c >= 0) v += mom[ad + p] * cap * y[c]; }
        a[i] = v;
        if (v < 0) { state[i] = -1; changed = true; } else if (v > 1) { state[i] = 1; changed = true; }
      }
      if (!changed) break;
    }
    lastIters = iters + 1;
    lastNonzero = 0; for (let i = 0; i < nu; i++) if (a[i] > 1e-3) lastNonzero++;
  };
  const tSO = time((k) => { setPose(k); mj.mj_inverse(model, data); so(); }) - tInv;
  let nnz = 0; for (let i = 0; i < nu; i++) nnz += rownnz[i];

  const total = tInv + tSO;
  log('');
  log(`Per frame, laptop (this browser):`);
  log(`  kinematics + muscle paths + moment arms   ${tPos.toFixed(2)} ms`);
  log(`  inverse dynamics (includes the above)     ${tInv.toFixed(2)} ms`);
  log(`  static optimisation over ${nu} muscles      ${tSO.toFixed(2)} ms  (${lastIters} active-set passes, ${lastNonzero} muscles active, ${nnz} moment-arm entries)`);
  log(`  TOTAL                                     ${total.toFixed(2)} ms  -> budget at 30 fps is 33 ms`);
  log('');
  log(`Phone estimate (typically 3-5x slower than a laptop for WASM): ${(total * 3).toFixed(1)} to ${(total * 5).toFixed(1)} ms per frame`);
  (window as unknown as { __spike: unknown }).__spike = { tWasm, tFetch, tCompile, bytes, nq, nv, nu, ntendon: model.ntendon, tPos, tInv, tSO, total, lastIters, lastNonzero, nnz };
}

/** In-place Cholesky solve of the symmetric positive-definite n x n system K y = b. */
function cholSolve(K: Float64Array, b: Float64Array, y: Float64Array, n: number) {
  for (let j = 0; j < n; j++) {
    let s = K[j * n + j];
    for (let k = 0; k < j; k++) s -= K[j * n + k] * K[j * n + k];
    const d = Math.sqrt(Math.max(s, 1e-12));
    K[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = K[i * n + j];
      for (let k = 0; k < j; k++) t -= K[i * n + k] * K[j * n + k];
      K[i * n + j] = t / d;
    }
  }
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= K[i * n + k] * y[k]; y[i] = s / K[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= K[k * n + i] * y[k]; y[i] = s / K[i * n + i]; }
}

main().catch((e) => { console.error(e); log('FAILED: ' + String(e?.message ?? e)); (window as unknown as { __spike: unknown }).__spike = { error: String(e?.message ?? e) }; });
