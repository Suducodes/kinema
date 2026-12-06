import loadMujoco, { type MainModule, type MjModel, type MjData } from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';

/**
 * MuJoCo (official WebAssembly build) and the MuscleMimic MyoFullBody model: 416 Hill-type muscles,
 * legs, pelvis, lumbar spine, shoulder girdles, arms and hands. The model's files are fetched into
 * MuJoCo's in-memory file system with their relative paths (its XML includes use ../).
 */
export type Mj = MainModule;
export interface FullBodyModel { mj: Mj; model: MjModel; data: MjData; bytes: number; ms: { wasm: number; fetch: number; compile: number } }

export async function loadFullBody(base = import.meta.env.BASE_URL, onStatus: (s: string) => void = () => {}): Promise<FullBodyModel> {
  const t0 = performance.now();
  onStatus('Loading the physics engine');
  const mj = await loadMujoco({ locateFile: (f: string) => (f.endsWith('.wasm') ? wasmUrl : f) });
  const t1 = performance.now();
  onStatus('Loading the full-body model');
  const root = `${base}fullbody/`;
  const FS = (mj as unknown as { FS: { mkdirTree(p: string): void; writeFile(p: string, d: Uint8Array): void } }).FS;
  let bytes = 0;
  const put = (f: string, buf: Uint8Array) => {
    bytes += buf.length;
    FS.mkdirTree('/work/' + f.split('/').slice(0, -1).join('/'));
    FS.writeFile('/work/' + f, buf);
  };
  const packed = await fetchPack(root);
  if (packed) packed.forEach((buf, f) => put(f, buf));
  else {   // no pack or no DecompressionStream: the individual files
    const files = (await (await fetch(root + 'files.txt')).text()).split('\n').map((s) => s.trim()).filter(Boolean);
    await Promise.all(files.map(async (f) => put(f, new Uint8Array(await (await fetch(root + f)).arrayBuffer()))));
  }
  const t2 = performance.now();
  onStatus('Building the body');
  const model = mj.MjModel.from_xml_path('/work/model/body/myofullbody.xml');
  const data = new mj.MjData(model);
  const t3 = performance.now();
  return { mj, model, data, bytes, ms: { wasm: t1 - t0, fetch: t2 - t1, compile: t3 - t2 } };
}

/** Name of object `id` of MuJoCo object type `type` (mjtObj value). */
export function name(fb: FullBodyModel, type: number, id: number) { return fb.mj.mj_id2name(fb.model, type, id) ?? ''; }

/**
 * pack.bin (web/scripts/pack_fullbody.mjs): every model file in one gzip; STL meshes are stored as unique
 * vertices + indices and rebuilt here as binary STL with the same float32 triangles. Null if unavailable.
 */
async function fetchPack(root: string): Promise<Map<string, Uint8Array> | null> {
  if (typeof DecompressionStream === 'undefined') return null;
  const res = await fetch(root + 'pack.bin');
  if (!res.ok) return null;
  // gzip payload; if a server already undid it (Content-Encoding) the bytes are plain
  const all = await res.arrayBuffer();
  const gz = new Uint8Array(all, 0, 2);
  const buf = gz[0] === 0x1f && gz[1] === 0x8b
    ? await new Response(new Blob([all]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : all;
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const entries = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl))) as
    { p: string; k: 'raw' | 'stl'; o: number; n: number; nT?: number; nV?: number; w?: number }[];
  const base = 4 + hl;
  const out = new Map<string, Uint8Array>();
  for (const e of entries) {
    const src = new Uint8Array(buf, base + e.o, e.n);
    if (e.k === 'raw') { out.set(e.p, src); continue; }
    const nT = e.nT!, nV = e.nV!;
    const verts = new Uint8Array(buf, base + e.o, nV * 12);
    const idxAt = base + e.o + nV * 12;
    const stl = new Uint8Array(84 + 50 * nT);
    new DataView(stl.buffer).setUint32(80, nT, true);
    for (let t = 0; t < nT; t++) {
      for (let v = 0; v < 3; v++) {
        const i = e.w === 2 ? dv.getUint16(idxAt + (t * 3 + v) * 2, true) : dv.getUint32(idxAt + (t * 3 + v) * 4, true);
        stl.set(verts.subarray(i * 12, i * 12 + 12), 84 + t * 50 + 12 + v * 12);
      }
    }
    out.set(e.p, stl);
  }
  return out;
}
