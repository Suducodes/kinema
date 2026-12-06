// Node harness: load MyoFullBody into MuJoCo WASM from web/public/fullbody (individual files).
import loadMujoco from '@mujoco/mujoco';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { FullBodyModel } from '../../src/fullbody/load';

export async function nodeModel(root: string): Promise<FullBodyModel> {
  const mj = await loadMujoco({ locateFile: (f: string) => (f.endsWith('.wasm') ? join(process.cwd(), 'node_modules/@mujoco/mujoco/mujoco.wasm') : f) } as never);
  const files = readFileSync(join(root, 'files.txt'), 'utf8').split('\n').map((s) => s.trim()).filter(Boolean);
  const FS = (mj as unknown as { FS: { mkdirTree(p: string): void; writeFile(p: string, d: Uint8Array): void } }).FS;
  for (const f of files) { FS.mkdirTree('/work/' + f.split('/').slice(0, -1).join('/')); FS.writeFile('/work/' + f, new Uint8Array(readFileSync(join(root, f)))); }
  const model = mj.MjModel.from_xml_path('/work/model/body/myofullbody.xml');
  const data = new mj.MjData(model);
  return { mj, model, data, bytes: 0, ms: { wasm: 0, fetch: 0, compile: 0 } } as FullBodyModel;
}
