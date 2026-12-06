# Rig the fitted muscle meshes to the Motion Twin's skeleton in Blender and write per-vertex skin weights.
#
#   blender -b --python blender/anatomy/rig.py -- ../.zanatomy/live [lod ...]
#
# Inputs (written by `npm run anatomy-build-live`): rig_in.json (bones with head/tail, muscle names, per-LOD ranges),
# rig_lod{L}_pos.f32 / rig_lod{L}_idx.u32 (the muscle meshes already fitted to the twin's neutral pose).
# Output: rig_lod{L}_w.bin = per vertex 4 x uint8 bone index + 4 x float32 weight (largest four, normalised).
#
# The weights come from Blender's automatic weights (bone heat diffusion), the same as rigging by hand with "With Automatic
# Weights", then smoothed. Vertices the solver cannot reach (it fails on some thin or open meshes) fall back to a capsule distance
# weighting to the nearest bones, and are counted in the log.
import sys, os, json, time
import numpy as np
import bpy, bmesh

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
root = argv[0] if argv else '../.zanatomy/live'
lods = [int(a) for a in argv[1:]] or [1]
meta = json.load(open(f'{root}/rig_in.json'))
bones = meta['bones']; bix = {b['name']: i for i, b in enumerate(bones)}


def seg_dist(P, a, b):
    ab = b - a; L2 = float(ab @ ab) or 1e-12
    t = np.clip(((P - a) @ ab) / L2, 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def fallback(P, allowed):
    """Capsule-distance weights over the allowed bones, Shepard-style, largest four."""
    D = np.stack([seg_dist(P, np.array(bones[i]['head']), np.array(bones[i]['tail'])) for i in allowed], axis=1)
    W = 1.0 / (D ** 2 + 4e-4) ** 2
    return W / W.sum(axis=1, keepdims=True)


def make_armature():
    bpy.ops.object.armature_add(enter_editmode=True)
    arm = bpy.context.object; arm.name = 'twin_rig'
    eb = arm.data.edit_bones
    for e in list(eb): eb.remove(e)
    made = {}
    for b in bones:
        e = eb.new(b['name']); e.head = b['head']; e.tail = b['tail']; made[b['name']] = e
    for b in bones:
        if b['parent']: made[b['name']].parent = made[b['parent']]
    bpy.ops.object.mode_set(mode='OBJECT')
    return arm


def run(L):
    t0 = time.time()
    P = np.fromfile(f'{root}/rig_lod{L}_pos.f32', dtype=np.float32).reshape(-1, 3)
    I = np.fromfile(f'{root}/rig_lod{L}_idx.u32', dtype=np.uint32)
    ranges = np.array(meta['ranges'][L], dtype=np.int64).reshape(-1, 4)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = make_armature()
    objs = []
    for m, (v0, nv, i0, ni) in enumerate(ranges):
        me = bpy.data.meshes.new(f'm{m}')
        me.from_pydata(P[v0:v0 + nv].tolist(), [], I[i0:i0 + ni].reshape(-1, 3).tolist())
        me.update()
        ob = bpy.data.objects.new(f'm{m}', me); bpy.context.scene.collection.objects.link(ob); objs.append(ob)
    bpy.ops.object.select_all(action='DESELECT')
    for ob in objs: ob.select_set(True)
    arm.select_set(True); bpy.context.view_layer.objects.active = arm
    print(f'lod{L}: {len(objs)} meshes, {len(P)} vertices; parenting with automatic weights ...', flush=True)
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    print(f'  solved in {time.time() - t0:.0f} s', flush=True)

    out_i = np.zeros((len(P), 4), dtype=np.uint8); out_w = np.zeros((len(P), 4), dtype=np.float32)
    nfall = 0; nfall_m = []
    for m, (v0, nv, i0, ni) in enumerate(ranges):
        ob = objs[m]; me = ob.data
        gname = {g.index: g.name for g in ob.vertex_groups}
        W = np.zeros((nv, len(bones)), dtype=np.float32)
        for v in me.vertices:
            for g in v.groups:
                n = gname.get(g.group)
                if n in bix: W[v.index, bix[n]] = g.weight
        dead = W.sum(axis=1) < 1e-6
        if dead.any():
            allb = list(range(len(bones)))
            W[dead] = 0; W[np.ix_(dead, allb)] = fallback(P[v0:v0 + nv][dead], allb)
            nfall += int(dead.sum()); nfall_m.append(meta['muscles'][m])
        top = np.argsort(-W, axis=1)[:, :4]
        w4 = np.take_along_axis(W, top, axis=1); w4 /= np.maximum(w4.sum(axis=1, keepdims=True), 1e-9)
        out_i[v0:v0 + nv] = top; out_w[v0:v0 + nv] = w4
    with open(f'{root}/rig_lod{L}_w.bin', 'wb') as f:
        f.write(out_i.tobytes()); f.write(out_w.tobytes())
    print(f'  wrote rig_lod{L}_w.bin; fallback vertices {nfall}/{len(P)} in {len(set(nfall_m))} muscles {sorted(set(nfall_m))[:12]}; {time.time() - t0:.0f} s', flush=True)


for L in lods: run(L)
