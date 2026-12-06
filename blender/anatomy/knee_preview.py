# Quick look at the extracted knee parts (workbench render). blender -b --python blender/anatomy/knee_preview.py -- .zanatomy out.png [azimuth]
import bpy, json, sys, struct, math, numpy as np
a = sys.argv[sys.argv.index('--') + 1:]; root, outp = a[0], a[1]; az = float(a[2]) if len(a) > 2 else 90
J = json.load(open(f'{root}/knee.json')); B = open(f'{root}/knee.bin', 'rb').read()
bpy.ops.wm.read_factory_settings(use_empty=True)
COL = {'Femur': (0.9, 0.85, 0.7), 'Tibia': (0.9, 0.85, 0.7), 'Fibula': (0.9, 0.85, 0.7), 'Patella': (0.95, 0.9, 0.75), 'cruciate': (0.9, 0.3, 0.3), 'meniscus': (0.3, 0.6, 0.9), 'collateral': (0.9, 0.7, 0.2), 'fat': (1, 0.9, 0.3)}
SHOW = ['Femur', 'Tibia', 'Fibula', 'Patella', 'cruciate', 'meniscus', 'collateral', 'fat pad', 'Patellar ligament', 'Oblique', 'Arcuate', 'Popliteofibular', 'Transverse', 'meniscotibial']
for e in J['objects']:
    n = e['name']
    if not any(s in n for s in SHOW): continue
    pos = np.frombuffer(B, dtype='<f4', count=e['nv'] * 3, offset=e['off']).reshape(-1, 3)
    idx = np.frombuffer(B, dtype='<u4', count=e['ni'], offset=e['off'] + e['nv'] * 12).reshape(-1, 3)
    me = bpy.data.meshes.new(n); me.from_pydata(pos.tolist(), [], idx.tolist()); me.update()
    ob = bpy.data.objects.new(n, me); bpy.context.scene.collection.objects.link(ob)
    col = next((c for k, c in COL.items() if k in n), (0.7, 0.7, 0.7))
    ob.color = (*col, 1)
    for p in me.polygons: p.use_smooth = True
c = np.array([-0.085, 0.02, 0.43]); 
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); bpy.context.scene.collection.objects.link(cam); cam.data.type = 'ORTHO'; cam.data.ortho_scale = 0.32
r = 1.0; cam.location = (c[0] - r * math.sin(math.radians(az)) * -1 * 0 + r * math.cos(math.radians(az - 90)), c[1] + r * math.sin(math.radians(az - 90)), c[2])
d = c - np.array(cam.location); cam.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]) , 0, math.atan2(d[1], d[0]) - math.pi / 2 if False else math.atan2(-d[0], d[1]))
cam.rotation_euler = (math.radians(90), 0, math.atan2(-d[0], d[1]))
bpy.context.scene.camera = cam
s = bpy.context.scene; s.render.engine = 'BLENDER_WORKBENCH'; s.render.resolution_x = 900; s.render.resolution_y = 900
s.display.shading.light = 'STUDIO'; s.display.shading.color_type = 'OBJECT'; s.display.shading.show_cavity = True
s.world = bpy.data.worlds.new('w'); s.world.color = (0.05, 0.05, 0.06)
s.render.filepath = outp; bpy.ops.render.render(write_still=True)
