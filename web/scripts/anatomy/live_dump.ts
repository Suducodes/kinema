// Dump the Motion Twin (Lenhart 2015 skeleton, 44 muscles per side) at its standing pose for the anatomy build:
// segments (poses), bone meshes in world space, muscle routes. Same output shape as model_dump.ts.
// Usage: npm run anatomy-dump-live  -> ../.zanatomy/live/{model.json,model_bones.bin}
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { TwinMeta } from '../../src/live/assets';
import { Body, SIDES } from '../../src/live/body';
import { Demo } from '../../src/live/demo';

const root = process.argv[2], out = process.argv[3];
mkdirSync(out, { recursive: true });
const meta = JSON.parse(readFileSync(`${root}/twin.json`, 'utf8')) as TwinMeta;
const glb = readFileSync(`${root}/twin.glb`);
const gltf = await new GLTFLoader().parseAsync(glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.byteLength) as ArrayBuffer, '');
const geo = new Map<string, THREE.BufferGeometry>();
gltf.scene.traverse((o) => { if ((o as THREE.Mesh).isMesh) geo.set(o.name, (o as THREE.Mesh).geometry); });

// the standing pose exactly as the page's demo calibrates it
const body = new Body(meta), demo = new Demo(meta, 'squat');
for (let t = 0; t < 0.3; t += 1 / 30) body.addCalibrationSample(demo.frame(t).frame);
body.finishCalibration(1.75);
body.update(demo.frame(0.4).frame);

const keys = Object.keys(body.seg);
const bodies = keys.map((k) => {
  const p = body.seg[k], R = new THREE.Matrix4().compose(new THREE.Vector3(), p.quat, new THREE.Vector3(p.scale, p.scale, p.scale));
  const e = R.elements;   // column-major; keep the scale in the matrix (the runtime inverts a general 3x3)
  return { name: k, parent: -1, pos: [p.pos.x, p.pos.y, p.pos.z], mat: [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]] };
});
const bodyIx = new Map(keys.map((k, i) => [k, i]));
const meshes: { body: number; mesh: string; off: number; n: number }[] = [], pts: number[] = [];
const v = new THREE.Vector3(), miss: string[] = [];
for (const [name, g] of geo) {
  const bi = bodyIx.get(name);
  if (bi === undefined) { miss.push(name); continue; }
  const p = body.seg[name], pos = g.attributes.position, off = pts.length / 3;
  for (let i = 0; i < pos.count; i++) { v.fromBufferAttribute(pos, i).multiplyScalar(p.scale).applyQuaternion(p.quat).add(p.pos); pts.push(v.x, v.y, v.z); }
  meshes.push({ body: bi, mesh: name, off, n: pos.count });
}
// muscles: left side keeps the model's z, right side mirrors it, exactly as LiveScene builds them
const acts: { name: string; tendon: number; pts: number[]; bodies: number[]; fmax: number }[] = [];
for (const s of SIDES) for (const name of meta.muscles.names) {
  const P: number[] = [], B: number[] = [];
  for (const [seg, x, y, z] of meta.muscles.routes[name]) {
    const key = seg === 'pelvis' ? 'pelvis' : `${seg}_${s}`, p = body.seg[key];
    v.set(x, y, s === 'R' ? z : -z).multiplyScalar(p.scale).applyQuaternion(p.quat).add(p.pos);
    P.push(v.x, v.y, v.z); B.push(bodyIx.get(key)!);
  }
  acts.push({ name: `${name}_${s === 'R' ? 'r' : 'l'}`, tendon: 0, pts: P, bodies: B, fmax: meta.muscles.params[name].fmax });
}
writeFileSync(`${out}/model.json`, JSON.stringify({ bodies, meshes, acts, scaleK: body.seg.pelvis.scale }));
writeFileSync(`${out}/model_bones.bin`, new Float32Array(pts));
console.log('segments', keys.length, 'meshes', meshes.length, 'unmatched geometry', miss.join(','), 'bone pts', pts.length / 3, 'acts', acts.length, 'scale', body.seg.pelvis.scale.toFixed(3));
console.log(meshes.map((m) => `${m.mesh}:${m.n}`).join(' '));
