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
  const files = (await (await fetch(root + 'files.txt')).text()).split('\n').map((s) => s.trim()).filter(Boolean);
  const FS = (mj as unknown as { FS: { mkdirTree(p: string): void; writeFile(p: string, d: Uint8Array): void } }).FS;
  let bytes = 0;
  await Promise.all(files.map(async (f) => {
    const buf = new Uint8Array(await (await fetch(root + f)).arrayBuffer());
    bytes += buf.length;
    FS.mkdirTree('/work/' + f.split('/').slice(0, -1).join('/'));
    FS.writeFile('/work/' + f, buf);
  }));
  const t2 = performance.now();
  onStatus('Building the body');
  const model = mj.MjModel.from_xml_path('/work/model/body/myofullbody.xml');
  const data = new mj.MjData(model);
  const t3 = performance.now();
  return { mj, model, data, bytes, ms: { wasm: t1 - t0, fetch: t2 - t1, compile: t3 - t2 } };
}

/** Name of object `id` of MuJoCo object type `type` (mjtObj value). */
export function name(fb: FullBodyModel, type: number, id: number) { return fb.mj.mj_id2name(fb.model, type, id) ?? ''; }
