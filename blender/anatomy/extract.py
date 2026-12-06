# Extract muscles, bones and discs from the Z-Anatomy atlas (CC BY-SA 4.0, models from BodyParts3D) for KINEMA Spine.
# Headless:  blender -b .zanatomy/blend/Startup.blend --python blender/anatomy/extract.py -- <outdir>
# Writes <outdir>/extract.json (index) and extract.bin (float32 positions, uint32 indices), world space, metres, z up.
# Each muscle gets two decimated levels (LOD0 laptop, LOD1 phone) with a triangle budget shared by surface area.
import bpy, bmesh, json, sys, re, struct

out = sys.argv[sys.argv.index('--') + 1]
MUSCLE_COL = '4: Muscular system'
SKIP = re.compile(r'fascia\b|aponeuros|sheath|septum|ligament|tract|laryng|pharyng|arytenoid|thyroid|hyoid|glossus|digastric|stylo|facial|'
                  r'oculi|\boris\b|nasal|procerus|risorius|zygomatic|labii|anguli|bucinator|rectus muscle|^(inferior|superior) oblique muscle|levator palpebrae|'
                  r'epicranial|frontalis|occipitalis|temporoparietalis|pterygoid|of hand|of foot|pollicis brevis|adductor pollicis|lumbrical|'
                  r'interossei|digiti minimi|hallucis brevis|abductor hallucis|adductor hallucis|digitorum brevis|quadratus plantae|opponens|platysma|coccyg|levator ani|pubo|ilio?coccyg|'
                  r'diaphragm|transversus thoracis|innermost|internal intercostal|cruciform|calcaneal tendon|tendon of|capitis|colli|suboccipital|'
                  r'rotatores|interspinales|intertransversarii|levatores|pyramidalis|inguinal|subclavius|obliquus', re.I)
BUDGET = {0: 260000, 1: 80000}   # triangles over all muscles

BONES = {  # model body <- Z-Anatomy bone names (registration and display)
  'pelvis': ['Hip bone.l', 'Hip bone.r'], 'sacrum': ['Sacrum', 'Coccyx'],
  'lumbar5': ['Vertebra L5'], 'lumbar4': ['Vertebra L4'], 'lumbar3': ['Vertebra L3'], 'lumbar2': ['Vertebra L2'], 'lumbar1': ['Vertebra L1'],
  'torso': [f'Vertebra T{i}' for i in range(1, 13)] + [f'{n} rib.{s}' for n in ['First','Second','Third','Fourth','Fifth','Sixth','Seventh','Eighth','Ninth','Tenth','Eleventh','Twelfth'] for s in 'lr']
           + ['Body of sternum', 'Manubrium of sternum'] + [f'Costal cartilage of {n} rib.{s}' for n in ['first','second','third','fourth','fifth','sixth','seventh','eighth','ninth'] for s in 'lr'],
  'neck': ['Vertebra C3', 'Vertebra C4', 'Vertebra C5', 'Vertebra C6', 'Vertebra C7'],
  'head': ['Frontal bone', 'Occipital bone', 'Mandible', 'Parietal bone.l', 'Parietal bone.r', 'Temporal bone.l', 'Temporal bone.r', 'Sphenoid bone', 'Maxilla.l', 'Maxilla.r', 'Zygomatic bone.l', 'Zygomatic bone.r'],
  'clavicle_r': ['Clavicle.r'], 'clavicle_l': ['Clavicle.l'], 'scapula_r': ['Scapula.r'], 'scapula_l': ['Scapula.l'],
  'humerus_r': ['Humerus.r'], 'humerus_l': ['Humerus.l'], 'ulna_r': ['Ulna.r'], 'ulna_l': ['Ulna.l'], 'radius_r': ['Radius.r'], 'radius_l': ['Radius.l'],
  'femur_r': ['Femur.r'], 'femur_l': ['Femur.l'], 'tibia_r': ['Tibia.r', 'Fibula.r'], 'tibia_l': ['Tibia.l', 'Fibula.l'],
  'talus_r': ['Talus.r'], 'talus_l': ['Talus.l'], 'calcn_r': ['Calcaneus.r', 'Navicular bone.r', 'Cuboid bone.r', 'Medial cuneiform bone.r', 'Intermediate cuneiform bone.r', 'Lateral cuneiform bone.r'] + [f'{n} metatarsal bone.r' for n in ['First', 'Second', 'Third', 'Fourth', 'Fifth']], 'calcn_l': ['Calcaneus.l', 'Navicular bone.l', 'Cuboid bone.l', 'Medial cuneiform bone.l', 'Intermediate cuneiform bone.l', 'Lateral cuneiform bone.l'] + [f'{n} metatarsal bone.l' for n in ['First', 'Second', 'Third', 'Fourth', 'Fifth']],
}
DISCS = ['Intervertebral disc T12-L1', 'Intervertebral disc L1-L2', 'Intervertebral disc L2-L3', 'Intervertebral disc L3-L4',
         'Intervertebral disc L4-L5', 'Intervertebral disc L5-S1']

dg = bpy.context.evaluated_depsgraph_get()
blob = bytearray(); index = {'muscles': [], 'bones': [], 'discs': []}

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

def tris_area(o):
    me = o.data
    return sum(p.area for p in me.polygons) * abs(o.matrix_world.determinant()) ** (2 / 3), sum(len(p.vertices) - 2 for p in me.polygons)

col = bpy.data.collections[MUSCLE_COL]
cands = []
for o in col.all_objects:
    if o.type != 'MESH' or re.search(r'\.(j\d*|[oe]\d*[lr]?|g)$', o.name) or SKIP.search(o.name) or len(o.data.vertices) < 200: continue
    cands.append(o)
areas = {o.name: tris_area(o) for o in cands}
A = sum(a for a, _ in areas.values())
for o in sorted(cands, key=lambda o: o.name):
    a, t = areas[o.name]
    ent = {'name': o.name, 'cols': [c.name for c in o.users_collection], 'area': a}
    for lod, B in BUDGET.items():
        target = max(60, B * a / A); ratio = min(1.0, target / max(t, 1))
        ent[f'lod{lod}'] = put(*mesh_of(o, ratio))
    index['muscles'].append(ent)
for body, names in BONES.items():
    for n in names:
        o = bpy.data.objects.get(n)
        if o is None: print('MISSING', n); continue
        _, t = tris_area(o)
        index['bones'].append({'body': body, 'name': n, 'full': put(*mesh_of(o, min(1.0, 6000 / max(t, 1)))), 'show': put(*mesh_of(o, min(1.0, (300 if re.search(r'rib|cartilage|cuneiform|metatarsal|navicular|cuboid', n) else 800) / max(t, 1))))})
for n in DISCS:
    o = bpy.data.objects[n]; _, t = tris_area(o)
    index['discs'].append({'name': n, 'mesh': put(*mesh_of(o, min(1.0, 900 / max(t, 1))))})
open(out + '/extract.bin', 'wb').write(blob)
json.dump(index, open(out + '/extract.json', 'w'))
print('EXTRACT muscles', len(index['muscles']), 'bones', len(index['bones']), 'discs', len(index['discs']), 'bytes', len(blob))
