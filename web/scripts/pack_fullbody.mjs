// Packs web/public/fullbody (files.txt) into pack.bin.
// STL meshes are stored as unique vertices + indices (lossless: the same float32 triangles),
// everything else as raw bytes. Run: node scripts/pack_fullbody.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', 'public', 'fullbody');
const files = readFileSync(join(root, 'files.txt'), 'utf8').split('\n').map((s) => s.trim()).filter(Boolean);

const entries = []; const chunks = []; let off = 0;
const push = (buf) => { chunks.push(buf); const o = off; off += buf.length; return o; };

for (const f of files) {
  const raw = readFileSync(join(root, f));
  const isStl = f.endsWith('.stl') && raw.length >= 84 && raw.length === 84 + 50 * raw.readUInt32LE(80);
  if (!isStl) { entries.push({ p: f, k: 'raw', o: push(raw), n: raw.length }); continue; }
  const nT = raw.readUInt32LE(80);
  const map = new Map(); const verts = []; const idx = new Uint32Array(nT * 3);
  for (let t = 0; t < nT; t++) for (let v = 0; v < 3; v++) {
    const at = 84 + t * 50 + 12 + v * 12;
    const key = raw.toString('latin1', at, at + 12);
    let i = map.get(key);
    if (i === undefined) { i = map.size; map.set(key, i); verts.push(raw.subarray(at, at + 12)); }
    idx[t * 3 + v] = i;
  }
  const nV = verts.length;
  const vb = Buffer.concat(verts);
  const ib = Buffer.from(nV < 65536 ? Uint16Array.from(idx).buffer : idx.buffer);
  entries.push({ p: f, k: 'stl', nT, nV, w: nV < 65536 ? 2 : 4, o: push(Buffer.concat([vb, ib])), n: vb.length + ib.length });
}
const head = Buffer.from(JSON.stringify(entries));
const hl = Buffer.alloc(4); hl.writeUInt32LE(head.length);
const out = gzipSync(Buffer.concat([hl, head, ...chunks]), { level: 9 });
writeFileSync(join(root, 'pack.bin'), out);
const rawTotal = files.reduce((s, f) => s + readFileSync(join(root, f)).length, 0);
console.log(`files ${files.length}, raw ${(rawTotal / 1e6).toFixed(2)} MB -> pack.bin ${(out.length / 1e6).toFixed(2)} MB`);
