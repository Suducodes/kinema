import * as THREE from 'three';
import type { TwinMeta } from './assets';
import { SIDES, type SegPose } from './body';
import type { AnatomySource } from '../spine/anatomy';

/**
 * The Motion Twin as an anatomy source: its segment poses are the bodies, its 44 muscle routes per side (points
 * fixed in segments, as LiveScene draws them) are the paths. The anatomy assets are built for this skeleton by
 * `npm run anatomy-dump-live` and `npm run anatomy-build-live` (web/public/anatomy/live).
 */
export function liveSource(meta: TwinMeta, seg: () => Record<string, SegPose>): AnatomySource {
  const names = meta.muscles.names, nm = names.length;
  const act: { key: string; local: THREE.Vector3 }[][] = [], actNames: string[] = [];
  for (const s of SIDES) for (const n of names) {
    actNames.push(`${n}_${s === 'R' ? 'r' : 'l'}`);
    act.push(meta.muscles.routes[n].map(([sg, x, y, z]) => ({ key: sg === 'pelvis' ? 'pelvis' : `${sg}_${s}`, local: new THREE.Vector3(x, y, s === 'R' ? z : -z) })));
  }
  void nm;
  let order: string[] = [];
  const v = new THREE.Vector3(), M = new THREE.Matrix4(), sc = new THREE.Vector3();
  return {
    names: actNames,
    bind(bodyNames) { order = bodyNames; },
    bodies(out) {
      const S = seg();
      for (let b = 0; b < order.length; b++) {
        const p = S[order[b]];
        if (!p) { out.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], 12 * b); continue; }
        M.compose(p.pos, p.quat, sc.setScalar(p.scale));
        if (p.warp) M.premultiply(p.warp);
        const e = M.elements;
        out[12 * b] = e[0]; out[12 * b + 1] = e[4]; out[12 * b + 2] = e[8]; out[12 * b + 3] = e[12];
        out[12 * b + 4] = e[1]; out[12 * b + 5] = e[5]; out[12 * b + 6] = e[9]; out[12 * b + 7] = e[13];
        out[12 * b + 8] = e[2]; out[12 * b + 9] = e[6]; out[12 * b + 10] = e[10]; out[12 * b + 11] = e[14];
      }
    },
    path(k, out) {
      const S = seg(), route = act[k];
      for (let i = 0; i < route.length; i++) {
        const p = S[route[i].key];
        v.copy(route[i].local).multiplyScalar(p.scale).applyQuaternion(p.quat).add(p.pos);
        if (p.warp) v.applyMatrix4(p.warp);
        out[3 * i] = v.x; out[3 * i + 1] = v.y; out[3 * i + 2] = v.z;
      }
      return route.length;
    },
    scale: () => seg().pelvis?.scale ?? 1,
  };
}
