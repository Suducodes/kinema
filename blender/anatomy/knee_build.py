# Build the knee cutaway parts: the atlas bones/ligaments/menisci smoothed, plus what the atlas lacks, made procedurally from its bones:
# articular cartilage, patellar ligament and quadriceps tendon, popliteal artery and vein, tibial and common fibular nerves.
# These procedural parts are schematic (placed from the bones, not from a scan) and are labelled as such in the app.
#   blender -b --python blender/anatomy/knee_build.py -- <abs .zanatomy dir>
# Reads knee.json/knee.bin (knee_extract.py); writes knee_parts.json/knee_parts.bin (world space, metres, z up, Z-Anatomy frame).
import bpy, bmesh, json, sys, struct, math
import numpy as np
from mathutils import Vector

root = sys.argv[sys.argv.index('--') + 1]
J = json.load(open(f'{root}/knee.json')); B = open(f'{root}/knee.bin', 'rb').read()
bpy.ops.wm.read_factory_settings(use_empty=True)
obj = {}
for e in J['objects']:
    pos = np.frombuffer(B, dtype='<f4', count=e['nv'] * 3, offset=e['off']).reshape(-1, 3)
    idx = np.frombuffer(B, dtype='<u4', count=e['ni'], offset=e['off'] + e['nv'] * 12).reshape(-1, 3)
    me = bpy.data.meshes.new(e['name']); me.from_pydata(pos.tolist(), [], idx.tolist()); me.update()
    ob = bpy.data.objects.new(e['name'], me); bpy.context.scene.collection.objects.link(ob); obj[e['name']] = ob

out = []   # {name, cls, pos, idx}
dg = lambda: bpy.context.evaluated_depsgraph_get()


def evaluated(ob):
    ev = ob.evaluated_get(dg()); me = ev.to_mesh()
    bm = bmesh.new(); bm.from_mesh(me); ev.to_mesh_clear()
    return bm


def smooth_bm(bm, level):
    for _ in range(level):
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True, use_smooth_triangle=True, smooth=1.0)
    return bm


def add(name, cls, bm):
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.index_update()
    pos = np.array([v.co[:] for v in bm.verts], dtype=np.float32); idx = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.uint32)
    out.append({'name': name, 'cls': cls, 'pos': pos, 'idx': idx}); bm.free()
    print('PART', name, cls, len(pos), 'verts', len(idx), 'tris')


def subsurf(ob, level):
    for m0 in list(ob.modifiers): ob.modifiers.remove(m0)
    m = ob.modifiers.new('s', 'SUBSURF'); m.levels = level; m.render_levels = level
    return evaluated(ob)


def crop(bm, zlo, zhi):
    kill = [f for f in bm.faces if not (zlo <= f.calc_center_median().z <= zhi)]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    return bm


ZJ = obj['Tibia.r'].data.vertices[0].co.z   # placeholder, replaced below
tib_z = np.array([v.co.z for v in obj['Tibia.r'].data.vertices]); ZJ = float(tib_z.max())          # tibial plateau height
print('joint line z', ZJ)

# --- bones, cropped to the knee and smoothed --------------------------------------------------------------------------------
for n, cls, lo, hi, lev in [('Femur.r', 'bone', ZJ - 0.03, ZJ + 0.17, 2), ('Tibia.r', 'bone', ZJ - 0.17, ZJ + 0.03, 2), ('Fibula.r', 'bone', ZJ - 0.17, ZJ + 0.03, 1), ('Patella.r', 'bone', 0, 9, 2)]:
    bm = subsurf(obj[n], lev); add(n.replace('.r', ''), cls, crop(bm, lo, hi))

# --- articular cartilage: a shell offset from the bone faces that bear load ----------------------------------------------------
def cartilage(name, bone, pick, thick=0.0030):
    """Cartilage: faces of the (coarse) bone that bear load, lifted a hair off the surface, thickened, then smoothed."""
    ob = obj[bone]
    for m0 in list(ob.modifiers): ob.modifiers.remove(m0)
    bm = evaluated(ob); bm.normal_update()
    faces = [f for f in bm.faces if pick(f.calc_center_median(), f.normal)]
    if not faces: print('NO CARTILAGE FACES', name); bm.free(); return
    keep = set(faces); bm2 = bmesh.new(); mp = {}
    for f in faces:
        for v in f.verts:
            if v not in mp: mp[v] = bm2.verts.new(v.co + v.normal * 0.0004)
    for f in faces: bm2.faces.new([mp[v] for v in f.verts])
    bm.free()
    me = bpy.data.meshes.new(name + 'c'); bm2.to_mesh(me); bm2.free()
    o2 = bpy.data.objects.new(name + 'c', me); bpy.context.scene.collection.objects.link(o2)
    m = o2.modifiers.new('sol', 'SOLIDIFY'); m.thickness = thick; m.offset = 1.0
    m2 = o2.modifiers.new('s', 'SUBSURF'); m2.levels = 2; m2.render_levels = 2; m2.boundary_smooth = 'ALL'
    add(name, 'cartilage', evaluated(o2))

cartilage('Femoral cartilage', 'Femur.r', lambda c, n: ZJ - 0.035 < c.z < ZJ + 0.045 and n.z < 0.35 and not (c.y < -0.012 and c.z < ZJ - 0.0))
cartilage('Tibial cartilage', 'Tibia.r', lambda c, n: ZJ - 0.012 < c.z and n.z > 0.6)
cartilage('Patellar cartilage', 'Patella.r', lambda c, n: n.y > 0.25)

# --- menisci, ligaments, fat pad from the atlas, smoothed ----------------------------------------------------------------------
for n, cls, lev in [('Medial meniscus.r', 'meniscus', 2), ('Lateral meniscus.r', 'meniscus', 2), ('Anterior cruciate ligament.r', 'ligament', 1), ('Posterior cruciate ligament.r', 'ligament', 1),
                    ('Superficial part of tibial collateral ligament.r', 'ligament', 1), ('Deep part of tibial collateral ligament.r', 'ligament', 1), ('Fibular collateral ligament.r', 'ligament', 1),
                    ('Oblique popliteal ligament.r', 'ligament', 1), ('Arcuate popliteal ligament.r', 'ligament', 1), ('Popliteofibular ligament.r', 'ligament', 1), ('Transverse ligament of knee.r', 'ligament', 1),
                    ('Infrapatellar fat pad.r', 'fat', 2)]:
    add(n.replace('.r', ''), cls, subsurf(obj[n], lev))


# --- procedural parts -------------------------------------------------------------------------------------------------------------
def tube(name, cls, pts, radius, flat=1.0, seg=10, res=14):
    """A smooth tube (or flat band with flat<1 along the first normal axis) through the points: Catmull-Rom, constant radius."""
    P = np.array(pts, dtype=float)
    t = np.linspace(0, 1, len(P)); tt = np.linspace(0, 1, (len(P) - 1) * res + 1)
    S = np.stack([np.interp(tt, t, P[:, a]) for a in range(3)], axis=1)
    # smooth with a moving average (keeps the ends)
    for _ in range(6):
        S[1:-1] = (S[:-2] + 2 * S[1:-1] + S[2:]) / 4
    T = np.gradient(S, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    ref = np.array([0, 1, 0.0]); ref = ref if abs(T[0] @ ref) < 0.9 else np.array([1, 0, 0.0])
    verts = []; ring = []
    N = None
    for i in range(len(S)):
        N = np.cross(T[i], ref) if N is None else N - T[i] * (N @ T[i])
        N /= np.linalg.norm(N); Bn = np.cross(T[i], N)
        taper = 1.0
        if i < 3: taper = 0.55 + 0.15 * i
        if i > len(S) - 4: taper = 0.55 + 0.15 * (len(S) - 1 - i)
        for k in range(seg):
            a = 2 * math.pi * k / seg
            r = radius * taper
            verts.append(S[i] + r * (math.cos(a) * N * flat + math.sin(a) * Bn))
    faces = []
    for i in range(len(S) - 1):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg
            faces.append([a, b, b + seg]); faces.append([a, b + seg, a + seg])
    bm = bmesh.new()
    vs = [bm.verts.new(v.tolist()) for v in verts]
    for f in faces: bm.faces.new([vs[j] for j in f])
    cap0 = bm.faces.new([vs[k] for k in range(seg)][::-1]); cap1 = bm.faces.new([vs[(len(S) - 1) * seg + k] for k in range(seg)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    add(name, cls, bm)


fem = np.array([v.co[:] for v in obj['Femur.r'].data.vertices]); pat = np.array([v.co[:] for v in obj['Patella.r'].data.vertices]); tib = np.array([v.co[:] for v in obj['Tibia.r'].data.vertices])
# tibial tuberosity: the most anterior (lowest y) point of the proximal tibia, 2-4 cm below the plateau
prox = tib[(tib[:, 2] > ZJ - 0.05) & (tib[:, 2] < ZJ - 0.015)]; tub = prox[np.argmin(prox[:, 1])]
apex = pat[np.argmin(pat[:, 2])]; base = pat[np.argmax(pat[:, 2])]
ant_pat = pat[pat[:, 1] < pat[:, 1].min() + 0.004].mean(axis=0)
print('patella apex', apex, 'base', base, 'tuberosity', tub)
# patellar ligament: a band from the patellar apex to the tuberosity (3 cm wide, 4 mm thick)
tube('Patellar ligament', 'ligament', [apex + [0, 0.002, 0.004], (apex + tub) / 2 + [0, -0.004, 0], tub + [0, 0.001, 0]], 0.0145, flat=0.16, seg=10)
# quadriceps tendon: from the patellar base up the front of the femur (about 7 cm), flat
tube('Quadriceps tendon', 'tendon', [base + [0, 0.001, -0.004], base + [0, -0.004, 0.035], base + [0, -0.004, 0.075]], 0.017, flat=0.20, seg=10)

# vessels and nerves (schematic): behind the femoral condyles and the tibia, in the popliteal fossa
cx = float(fem[:, 0].mean()) * 0.5 + float(tib[:, 0].mean()) * 0.5      # knee centre x (right knee, x<0)
yb = max(float(fem[:, 1].max()), float(tib[:, 1].max()))                  # back of the joint
print('knee centre x', cx, 'back y', yb)
tube('Popliteal artery', 'artery', [[cx + 0.012, yb - 0.012, ZJ + 0.17], [cx + 0.008, yb + 0.004, ZJ + 0.07], [cx + 0.004, yb + 0.006, ZJ + 0.005], [cx + 0.003, yb + 0.005, ZJ - 0.07], [cx + 0.004, yb + 0.004, ZJ - 0.15]], 0.0042, seg=10)
tube('Popliteal vein', 'vein', [[cx + 0.002, yb - 0.006, ZJ + 0.17], [cx - 0.001, yb + 0.009, ZJ + 0.07], [cx - 0.004, yb + 0.012, ZJ + 0.005], [cx - 0.003, yb + 0.010, ZJ - 0.07], [cx - 0.002, yb + 0.010, ZJ - 0.15]], 0.0052, seg=10)
tube('Tibial nerve', 'nerve', [[cx - 0.010, yb + 0.002, ZJ + 0.20], [cx - 0.009, yb + 0.013, ZJ + 0.07], [cx - 0.008, yb + 0.017, ZJ + 0.005], [cx - 0.006, yb + 0.014, ZJ - 0.07], [cx - 0.004, yb + 0.014, ZJ - 0.16]], 0.0038, seg=10)
tube('Common fibular nerve', 'nerve', [[cx - 0.011, yb + 0.004, ZJ + 0.115], [cx - 0.028, yb + 0.020, ZJ + 0.05], [cx - 0.042, yb + 0.014, ZJ + 0.0], [cx - 0.046, yb - 0.002, ZJ - 0.035], [cx - 0.040, yb - 0.018, ZJ - 0.07]], 0.0030, seg=10)

# --- write ----------------------------------------------------------------------------------------------------------------------
blob = bytearray(); meta = []
for p in out:
    off = len(blob); blob.extend(p['pos'].astype('<f4').tobytes()); blob.extend(p['idx'].astype('<u4').tobytes())
    meta.append({'name': p['name'], 'cls': p['cls'], 'off': off, 'nv': int(len(p['pos'])), 'ni': int(p['idx'].size)})
open(f'{root}/knee_parts.bin', 'wb').write(blob); json.dump({'zj': ZJ, 'parts': meta}, open(f'{root}/knee_parts.json', 'w'))
print('WROTE', len(meta), 'parts', len(blob), 'bytes')
