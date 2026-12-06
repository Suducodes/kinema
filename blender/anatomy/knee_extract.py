# Extract the right-knee structures from the Z-Anatomy atlas at full detail (CC BY-SA 4.0) for the KINEMA knee cutaway.
# Headless:  blender -b .zanatomy/blend/Startup.blend --python blender/anatomy/knee_extract.py -- <outdir>
# Writes <outdir>/knee.json + knee.bin (world space, metres, z up, same as extract.py). The atlas has no leg vessels or nerves
# and only crude menisci/collaterals; knee_build.py makes those procedurally from these bones.
import bpy, bmesh, json, sys, struct

out = sys.argv[sys.argv.index('--') + 1]
blob = bytearray(); index = {'objects': []}
dg = bpy.context.evaluated_depsgraph_get()

def mesh_of(o, ratio):
    ev = o.evaluated_get(dg); me = ev.to_mesh()
    bm = bmesh.new(); bm.from_mesh(me); ev.to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.transform(o.matrix_world)
    if ratio < 0.999:
        tmp = bpy.data.meshes.new('tmp'); bm.to_mesh(tmp); bm.free()
        ob = bpy.data.objects.new('tmp', tmp); bpy.context.scene.collection.objects.link(ob)
        mod = ob.modifiers.new('d', 'DECIMATE'); mod.ratio = max(ratio, 0.002); mod.use_collapse_triangulate = True
        ev2 = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); me2 = ev2.to_mesh()
        bm = bmesh.new(); bm.from_mesh(me2); ev2.to_mesh_clear()
        bpy.data.objects.remove(ob); bpy.data.meshes.remove(tmp)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    flip = o.matrix_world.determinant() < 0
    bm.verts.index_update()
    pos = [c for v in bm.verts for c in v.co]
    idx = []
    for f in bm.faces:
        a, b, c = (v.index for v in f.verts)
        idx += [a, c, b] if flip else [a, b, c]
    bm.free()
    return pos, idx

def put(pos, idx):
    off = len(blob)
    blob.extend(struct.pack(f'<{len(pos)}f', *pos)); blob.extend(struct.pack(f'<{len(idx)}I', *idx))
    return {'off': off, 'nv': len(pos) // 3, 'ni': len(idx)}


NAMES = ['Femur.r', 'Tibia.r', 'Fibula.r', 'Patella.r', 'Anterior cruciate ligament.r', 'Posterior cruciate ligament.r', 'Medial meniscus.r', 'Lateral meniscus.r', 'Articular capsule of knee joint.r', 'Superficial part of tibial collateral ligament.r', 'Deep part of tibial collateral ligament.r', 'Fibular collateral ligament.r', 'Oblique popliteal ligament.r', 'Arcuate popliteal ligament.r', 'Popliteofibular ligament.r', 'Transverse ligament of knee.r', 'Infrapatellar fat pad.r', 'Anterior meniscotibial ligament (Lateral meniscus).r', 'Posterior meniscotibial ligament (Lateral meniscus).r', 'Anterior meniscotibial ligament (Medial meniscus).r', 'Posterior meniscotibial ligament (Medial meniscus).r', 'Patellar ligament.er', 'Patellar ligament.or', 'Quadriceps femoris muscle.er', 'Suprapatellar bursa.r', 'Deep infrapatellar bursa.r', 'Popliteal fascia.r']
for n in NAMES:
    o = bpy.data.objects.get(n)
    if o is None: print('MISSING', n); continue
    pos, idx = mesh_of(o, 1.0)
    e = put(pos, idx); e['name'] = n; index['objects'].append(e)
    print('KNEE', n, len(pos) // 3, 'verts', len(idx) // 3, 'tris')
open(out + '/knee.bin', 'wb').write(blob)
json.dump(index, open(out + '/knee.json', 'w'))
