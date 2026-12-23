"""Blender Cycles render of an exported MuJoCo scene (runs INSIDE Blender 5.x; job made by export_walk.py):
  blender -b --factory-startup --python blend_walk.py -- JOB.json OUTDIR W H SAMPLES [FRAMES "0 1 2 ..."]
Lights: env ROOM_LIGHTS (area lights at the scene's own MJCF ceiling lights), else key + fill + rim area lights placed from the camera and
the look-at point; grey world ambient. Materials = export_walk.py's (the scene's own).
Camera = the recorded MuJoCo free camera (lookat, distance, azimuth, elevation) with the recorded HORIZONTAL field of view kept (a taller
panel shows more above / below, never less at the sides), or CAM_PATH / CAM_C2W_PATH = one camera per output frame.
env: SHOW_POINTS=1 draws the scan points (job 'points') as dots; DOF=1 mild depth of field at the look-at point."""
import os, sys, json, math, time
import bpy
import numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index('--') + 1:]
job = json.load(open(a[0])); OUT = a[1]; W, H, SPP = int(a[2]), int(a[3]), int(a[4])
FR = [int(x) for x in a[5].split()] if len(a) > 5 and a[5].strip() else list(range(job['nframes']))
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
for kind in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = kind; prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices: d.use = d.type == kind
            sc.cycles.device = 'GPU'; break
    except Exception:
        continue
print('device', sc.cycles.device, flush=True)
sc.cycles.samples = SPP; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.02
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception: pass
sc.cycles.max_bounces = 6; sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
sc.cycles.sample_clamp_indirect = 3.0; sc.cycles.seed = 0
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.image_settings.file_format = 'PNG'
try:
    sc.view_settings.view_transform = os.environ.get('VT', 'Khronos PBR Neutral')   # keeps base colours (AgX washes dull colours out)
except Exception:
    try: sc.view_settings.view_transform = 'Filmic'
    except Exception: pass
sc.view_settings.exposure = float(os.environ.get('EXPOSURE', 0.0))
world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.82, 0.83, 0.85, 1); bg.inputs[1].default_value = float(os.environ.get('AMB', 0.25))
if os.environ.get('BG_BLACK') == '1':   # camera sees pure black outside the cut-away room, ambient light unchanged
    nt = world.node_tree; lp = nt.nodes.new('ShaderNodeLightPath'); blk = nt.nodes.new('ShaderNodeBackground'); blk.inputs[0].default_value = (0, 0, 0, 1)
    mix = nt.nodes.new('ShaderNodeMixShader'); out_ = nt.nodes['World Output']
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0]); nt.links.new(bg.outputs[0], mix.inputs[1]); nt.links.new(blk.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out_.inputs['Surface'])

npz = np.load(job['scene_npz'])
# ---------- materials ----------
MATS = []
for k, md in enumerate(job['materials']):
    mt = bpy.data.materials.new(f'm{k}'); mt.use_nodes = True; nt = mt.node_tree
    b = nt.nodes['Principled BSDF']
    col = (*md['albedo'], 1.0)
    b.inputs['Base Color'].default_value = col
    b.inputs['Roughness'].default_value = md['roughness']
    b.inputs['Metallic'].default_value = md.get('metallic', 0.0)
    for key in ('Specular IOR Level', 'Specular'):
        if key in b.inputs: b.inputs[key].default_value = md.get('specular', 0.5); break
    if md.get('cloth'):
        for key in ('Sheen Weight', 'Sheen'):
            if key in b.inputs: b.inputs[key].default_value = 0.6; break
    if md.get('tex'):
        im = bpy.data.images.load(md['tex']); tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = im
        uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'; nt.links.new(uvn.outputs[0], tn.inputs[0])
        mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'; mix.inputs['Factor'].default_value = 1.0
        mix.inputs['A'].default_value = col; nt.links.new(tn.outputs['Color'], mix.inputs['B'])
        nt.links.new(mix.outputs['Result'], b.inputs['Base Color'])
    if md.get('alpha', 1.0) < 0.999:
        b.inputs['Alpha'].default_value = md['alpha']
    MATS.append(mt)


def mesh_obj(name, V, F, mat, smooth, uv=None):
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F.tolist())
    me.polygons.foreach_set('use_smooth', np.full(len(F), bool(smooth)))
    if uv is not None:
        lay = me.uv_layers.new(name='UVMap'); lay.data.foreach_set('uv', uv.astype(np.float32).ravel())
    me.materials.append(MATS[mat]); me.update()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob


DYN, FLX = [], []
for s in job['surfaces']:
    i = s['i']; V, F = npz[f'v{i}'], npz[f'f{i}']
    uv = npz[f'uv{i}'] if s.get('uv') and f'uv{i}' in npz else None
    ob = mesh_obj(s['name'][:60], V, F, s['mat'], s['smooth'], uv)
    if s['kind'] == 'dyn':
        DYN.append((ob, npz[f'm{i}']))
    elif s['kind'] == 'flex':
        FLX.append((ob, npz[f'fv{i}']))
        if s.get('two_sided'):
            mod = ob.modifiers.new('solid', 'SOLIDIFY'); mod.thickness = 0.004; mod.offset = 0.0

GHOST = os.environ.get('GHOST')     # start pose of one flex (e.g. the pillow) drawn as a see-through red ghost, so a few-cm carry reads
if GHOST:
    gm = bpy.data.materials.new('ghost'); gm.use_nodes = True; gb = gm.node_tree.nodes['Principled BSDF']
    gb.inputs['Base Color'].default_value = (0.9, 0.1, 0.05, 1); gb.inputs['Alpha'].default_value = 0.35
    for s in job['surfaces']:
        if s['kind'] == 'flex' and s['name'] == GHOST:
            i = s['i']; me = bpy.data.meshes.new('ghost'); me.from_pydata(npz[f'fv{i}'][0].tolist(), [], npz[f'f{i}'].tolist())
            me.polygons.foreach_set('use_smooth', np.ones(len(npz[f'f{i}']), bool)); me.materials.append(gm); me.update()
            gob = bpy.data.objects.new('ghost', me); sc.collection.objects.link(gob)
            try: gob.visible_shadow = False
            except Exception: pass
if os.environ.get('SHOW_POINTS') == '1' and job.get('points'):
    P = npz['points']
    me = bpy.data.meshes.new('scanpts'); me.from_pydata(P.tolist(), [], []); me.update()
    ob = bpy.data.objects.new('scanpts', me); sc.collection.objects.link(ob)
    ng = bpy.data.node_groups.new('pts', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = ng.nodes.new('NodeGroupInput'); go = ng.nodes.new('NodeGroupOutput')
    m2p = ng.nodes.new('GeometryNodeMeshToPoints'); m2p.inputs['Radius'].default_value = float(os.environ.get('PT_R', 0.006))
    sm = ng.nodes.new('GeometryNodeSetMaterial')
    pm = bpy.data.materials.new('pts'); pm.use_nodes = True; pb = pm.node_tree.nodes['Principled BSDF']
    pb.inputs['Base Color'].default_value = (0.02, 0.35, 1.0, 1)
    for key in ('Emission Color', 'Emission'):
        if key in pb.inputs: pb.inputs[key].default_value = (0.02, 0.35, 1.0, 1); break
    if 'Emission Strength' in pb.inputs: pb.inputs['Emission Strength'].default_value = 0.8
    sm.inputs['Material'].default_value = pm
    ng.links.new(gi.outputs[0], m2p.inputs['Mesh']); ng.links.new(m2p.outputs[0], sm.inputs['Geometry']); ng.links.new(sm.outputs[0], go.inputs[0])
    mod = ob.modifiers.new('pts', 'NODES'); mod.node_group = ng

# ---------- camera (MuJoCo free camera) ----------
c = job['cam']; look = np.array(c['lookat'])
if os.environ.get('LOOK_MIX') and c.get('sheet_c'):   # move the look-at toward the sheet centre 
    look = (1 - float(os.environ['LOOK_MIX'])) * look + float(os.environ['LOOK_MIX']) * np.array(c['sheet_c'])
if os.environ.get('CAM_LOOK'):
    look = np.array([float(v) for v in os.environ['CAM_LOOK'].split(',')])
az, el = math.radians(float(os.environ.get('CAM_AZ', c['azimuth']))), math.radians(float(os.environ.get('CAM_EL', c['elevation'])))
dist = float(os.environ.get('CAM_DIST', c['distance']))
fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]); pos = look - fwd * dist
right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
cd = bpy.data.cameras.new('cam'); cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0
w0, h0 = c.get('wh', [960, 640]); hfov = 2 * math.atan(math.tan(math.radians(c['fovy']) / 2) * w0 / h0)
cd.lens = 18.0 / math.tan(hfov / 2); cd.clip_start, cd.clip_end = 0.05, 100.0   # near-clip rule applied as whole-geom cut-away in export_walk.py
if os.environ.get('DOF') == '1':
    cd.dof.use_dof = True; cd.dof.focus_distance = dist; cd.dof.aperture_fstop = 4.0
cob = bpy.data.objects.new('cam', cd); sc.collection.objects.link(cob); sc.camera = cob
M = np.eye(4); M[:3, :3] = np.stack([right, up, -fwd], 1); M[:3, 3] = pos
if os.environ.get('CAM_C2W_JSON'):        # the scan photo's own camera (c2w OpenGL, vertical fov), roll included
    cj = json.load(open(os.environ['CAM_C2W_JSON'])); M = np.array(cj['c2w'], float)
    cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 24.0; cd.lens = 12.0 / math.tan(math.radians(cj['fovy']) / 2)
    pos = M[:3, 3]; fwd = -M[:3, 2]
cob.matrix_world = Matrix(M.tolist())


# ---------- lights: one rule (key 40 deg left + 1.0 m up, fill 35 deg right, rim behind + 1.6 m up) ----------
def area(name, p, power, size):
    ld = bpy.data.lights.new(name, 'AREA'); ld.energy = power; ld.size = size; ld.color = ((1.0, 0.82, 0.62) if name == 'key' else (1.0, 0.9, 0.8)) if os.environ.get('WARM') == '1' else ((1.0, 0.97, 0.93) if name == 'key' else (0.95, 0.97, 1.0))
    ob = bpy.data.objects.new(name, ld); sc.collection.objects.link(ob); ob.location = Vector(p.tolist())
    ob.rotation_euler = Vector((look - p).tolist()).to_track_quat('-Z', 'Y').to_euler()


def around(deg, r, dz):
    v = pos - look; v[2] = 0; v /= np.linalg.norm(v) + 1e-9; t = math.radians(deg)
    R = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    return look + (R @ v) * r + np.r_[0, 0, dz]


KP = float(os.environ.get('KEY_W', 55.0))
if os.environ.get('ROOM_LIGHTS'):   # area lights facing down at the scene's own MJCF ceiling lights (x,y,z;...), same power each
    for k_, xyz in enumerate(os.environ['ROOM_LIGHTS'].split(';')):
        ld = bpy.data.lights.new(f'room{k_}', 'AREA'); ld.energy = KP; ld.size = float(os.environ.get('ROOM_LIGHT_SIZE', 1.0)); ld.color = (1.0, 0.95, 0.88)
        ob = bpy.data.objects.new(f'room{k_}', ld); sc.collection.objects.link(ob); ob.location = Vector([float(v) for v in xyz.split(',')])
else:
    area('key', around(40, 1.8, 1.4), KP, 1.2)
    area('fill', around(-35, 2.0, 0.6), 0.35 * KP, 1.8)
    area('rim', around(180, 1.6, 1.8), 0.5 * KP, 1.0)

PATH = json.load(open(os.environ['CAM_PATH'])) if os.environ.get('CAM_PATH') else None   # [{f, lookat, azimuth, elevation, distance}] per output frame
if PATH is not None:
    FR = list(range(len(PATH))) if not (len(a) > 5 and a[5].strip()) else FR


def set_cam(e):
    lk = np.array(e['lookat'], float); az_, el_ = math.radians(e['azimuth']), math.radians(e['elevation'])
    fw = np.array([math.cos(el_) * math.cos(az_), math.cos(el_) * math.sin(az_), math.sin(el_)]); ps = lk - fw * e['distance']
    rt = np.cross(fw, [0, 0, 1.0]); rt /= np.linalg.norm(rt); upv = np.cross(rt, fw)
    M_ = np.eye(4); M_[:3, :3] = np.stack([rt, upv, -fw], 1); M_[:3, 3] = ps
    cob.matrix_world = Matrix(M_.tolist())


C2WP = json.load(open(os.environ['CAM_C2W_PATH'])) if os.environ.get('CAM_C2W_PATH') else None   # per frame the scan photo's own camera [{c2w, fovy}]
if C2WP is not None:
    FR = list(range(len(C2WP))) if not (len(a) > 5 and a[5].strip()) else FR
for oi in FR:
    f = oi
    if PATH is not None:
        e = PATH[oi]; f = int(e['f']); set_cam(e)
    if C2WP is not None:
        e = C2WP[oi]; f = 0; cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 24.0; cd.lens = 12.0 / math.tan(math.radians(e['fovy']) / 2)
        cob.matrix_world = Matrix(np.array(e['c2w'], float).tolist())
    t0 = time.time()
    for ob, Ms in DYN:
        ob.matrix_world = Matrix(Ms[f].tolist())
    for ob, Vt in FLX:
        ob.data.vertices.foreach_set('co', Vt[f].ravel()); ob.data.update()
    sc.render.filepath = f'{OUT}/{oi:04d}.png'
    bpy.ops.render.render(write_still=True)
    print('frame', f, round(time.time() - t0, 2), flush=True)
print('replay done', flush=True)
