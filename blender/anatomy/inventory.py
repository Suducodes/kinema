# Inventory of Z-Anatomy Startup.blend: collections and mesh objects (name, verts, bbox). Run headless:
#   blender -b .zanatomy/blend/Startup.blend --python blender/anatomy/inventory.py -- out.json
import bpy, json, sys
out = sys.argv[sys.argv.index('--') + 1]
cols = {}
def walk(c, path):
    cols['/'.join(path)] = [o.name for o in c.objects]
    for ch in c.children: walk(ch, path + [ch.name])
walk(bpy.context.scene.collection, ['root'])
objs = []
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    mw = o.matrix_world
    bb = [mw @ __import__('mathutils').Vector(c) for c in o.bound_box]
    lo = [min(v[i] for v in bb) for i in range(3)]; hi = [max(v[i] for v in bb) for i in range(3)]
    objs.append({'n': o.name, 'v': len(o.data.vertices), 'lo': lo, 'hi': hi,
                 'c': [c.name for c in o.users_collection], 'parent': o.parent.name if o.parent else None})
json.dump({'collections': {k: len(v) for k, v in cols.items()}, 'objects': objs, 'unit': bpy.context.scene.unit_settings.scale_length}, open(out, 'w'))
print('INVENTORY', len(objs))
