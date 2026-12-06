# Preview of knee_parts with a sagittal cut. blender -b --python blender/anatomy/knee_preview2.py -- <abs dir> <out.png> [azimuth deg] [cut x]
import bpy, bmesh, json, sys, math, numpy as np
a = sys.argv[sys.argv.index('--') + 1:]; root, outp = a[0], a[1]; az = float(a[2]) if len(a) > 2 else 0; cutx = float(a[3]) if len(a) > 3 else -0.0837
J = json.load(open(f'{root}/knee_parts.json')); B = open(f'{root}/knee_parts.bin', 'rb').read()
bpy.ops.wm.read_factory_settings(use_empty=True)
COL = {'bone': (0.93, 0.87, 0.72), 'cartilage': (0.75, 0.85, 0.95), 'ligament': (0.95, 0.9, 0.7), 'tendon': (0.97, 0.93, 0.8), 'meniscus': (0.85, 0.7, 0.55), 'fat': (1.0, 0.85, 0.35), 'artery': (0.85, 0.1, 0.1), 'vein': (0.2, 0.25, 0.7), 'nerve': (0.95, 0.85, 0.2)}
for e in J['parts']:
    nv, ni = e['nv'], e['ni']
    pos = np.frombuffer(B, dtype='<f4', count=nv * 3, offset=e['off']).reshape(-1, 3)
    idx = np.frombuffer(B, dtype='<u4', count=ni, offset=e['off'] + nv * 12).reshape(-1, 3)
    me = bpy.data.meshes.new(e['name']); me.from_pydata(pos.tolist(), [], idx.tolist()); me.update()
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(cutx, 0, 0), plane_no=(1, 0, 0), clear_inner=True)
    bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(e['name'], me); bpy.context.scene.collection.objects.link(ob); ob.color = (*COL[e['cls']], 1)
c = np.array([cutx, 0.03, 0.43])
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); bpy.context.scene.collection.objects.link(cam); cam.data.type = 'ORTHO'; cam.data.ortho_scale = 0.30
cam.location = (c[0] - 1.0, c[1], c[2]); cam.rotation_euler = (math.radians(90), 0, math.radians(-90))
bpy.context.scene.camera = cam
s = bpy.context.scene; s.render.engine = 'BLENDER_WORKBENCH'; s.render.resolution_x = 900; s.render.resolution_y = 900
s.display.shading.light = 'STUDIO'; s.display.shading.color_type = 'OBJECT'; s.display.shading.show_cavity = True; s.display.shading.show_backface_culling = False
s.world = bpy.data.worlds.new('w'); s.world.color = (0.03, 0.03, 0.035)
s.render.filepath = outp; bpy.ops.render.render(write_still=True)
