// Node runner for the spine V1 self-tests: node scripts/spine/.v1.mjs public/fullbody
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { nodeModel } from './node_model';
import { FullBodyEngine } from '../../src/fullbody/engine';
import { SpineLoads } from '../../src/spine/loads';
import { spineSelfTest } from '../../src/spine/selftest';
const root = process.argv[2];
const fb = await nodeModel(root);
const meta = JSON.parse(readFileSync(join(root, '..', 'live', 'twin.json'), 'utf8'));
const e = new FullBodyEngine(fb), s = new SpineLoads(e);
console.log('crossing muscles L5/S1', s.levels[0].acts.length, 'L4/L5', s.levels[1].acts.length);
s.install();
for (const r of spineSelfTest(e, s, meta)) console.log(`${r.pass === null ? '  .  ' : r.pass ? ' PASS' : ' FAIL'}  ${r.name}: ${r.value}   [${r.expect}]`);

