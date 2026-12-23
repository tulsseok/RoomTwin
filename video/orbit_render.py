"""Orbit video of one room state, the same camera path for every state (Blender 5.x, Cycles; 0 model calls).

usage: blender -b -P orbit_render.py -- --out <dir> --cam <cam_orbit.json> [--make-cam] [--label TEXT]
         (--points cloud_xyz.npy cloud_rgb.npy [--arkit]) | (--glb room.glb [--glb ...]) | (--boxes boxes.json)
         [--seconds 24] [--fps 30] [--wh 1280x720] [--samples 16] [--gpu 0]
- states: points = coloured point cloud (each point an emissive sphere, colour = photo colour); glb = mesh room (final twin export);
  boxes = seed boxes json {"boxes": [{"center": [x,y,z], "size": [sx,sy,sz], "yaw_deg": a, "label": str}], "frame": "zup"} drawn as
  semi-transparent boxes with edges.
- coordinates: Blender world is Z-up; --arkit converts ARKit / scan coordinates (Y-up) by (x, y, z) -> (x, -z, y) (the same rule as the
  stage-1 adapter's ARKit -> Z-up conversion; checked by overlaying states).
- --make-cam writes the orbit (centre, radius, height from the state's bounds: centre = mid of the 2-98 % box, radius = 0.75 x the larger
  half-extent + 1 m, height = floor + 0.9 x half-extent + 2 m (about 45 deg down), look-at = room centre 0.5 m above the floor; one full
  turn; --cut-above-floor 2.2 m dollhouse cut of the points so the inside is visible [arbitrary]) to --cam; without it the path is READ, so
  all states share one path. Frames: <out>/frames/NNNN.png, then ffmpeg -> <out>/orbit.mp4 (not done here).
- label: a small text in the bottom-left corner (only text on the frame).
"""
import argparse, json, math, sys
from pathlib import Path
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--cam", required=True); ap.add_argument("--make-cam", action="store_true")
ap.add_argument("--points", nargs=2); ap.add_argument("--arkit", action="store_true"); ap.add_argument("--glb", nargs="*")
ap.add_argument("--boxes"); ap.add_argument("--label", default=""); ap.add_argument("--seconds", type=float, default=24)
ap.add_argument("--fps", type=int, default=30); ap.add_argument("--wh", default="1280x720"); ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--point-radius", type=float, default=0.012)
ap.add_argument("--max-points", type=int, default=6000000)
ap.add_argument("--cut-above-floor", type=float, default=2.2)   # dollhouse cut [arbitrary]: points / geometry higher than floor + this are not
                                                                 # drawn so the inside is visible from the orbit (floor = 2nd percentile height)
a = ap.parse_args(argv)
out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
W, H = map(int, a.wh.split("x"))


def to_z(p):
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) if a.arkit else p


def emissive(name, attr=None, rgba=(0.8, 0.8, 0.8, 1), alpha=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); e = nt.nodes.new("ShaderNodeEmission"); e.inputs["Strength"].default_value = 1.0
    if attr:
        at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = attr; nt.links.new(at.outputs["Color"], e.inputs["Color"])
    else:
        e.inputs["Color"].default_value = rgba
    if alpha < 1:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); mx.inputs[0].default_value = alpha
        nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(e.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs["Surface"])
    else:
        nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


bounds = []
if a.points:
    P = to_z(np.load(a.points[0]).astype(np.float32)); C = np.load(a.points[1])
    if a.cut_above_floor > 0:
        fz = float(np.percentile(P[:, 2], 2)); keep = P[:, 2] <= fz + a.cut_above_floor; P, C = P[keep], C[keep]
    if len(P) > a.max_points:
        idx = np.random.default_rng(0).choice(len(P), a.max_points, replace=False); P, C = P[idx], C[idx]
    me = bpy.data.meshes.new("cloud"); me.vertices.add(len(P)); me.vertices.foreach_set("co", P.reshape(-1))
    col = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([(C.astype(np.float32) / 255.0) ** 2.2, np.ones((len(C), 1), np.float32)], 1)
    col.data.foreach_set("color", rgba.reshape(-1))
    ob = bpy.data.objects.new("cloud", me); sc.collection.objects.link(ob)
    gn = ob.modifiers.new("pts", "NODES"); ng = bpy.data.node_groups.new("pts", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput"); go = ng.nodes.new("NodeGroupOutput"); mp = ng.nodes.new("GeometryNodeMeshToPoints")
    mp.inputs["Radius"].default_value = a.point_radius; sm = ng.nodes.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = emissive("cloud_m", attr="Col")
    ng.links.new(gi.outputs[0], mp.inputs["Mesh"]); ng.links.new(mp.outputs[0], sm.inputs["Geometry"]); ng.links.new(sm.outputs[0], go.inputs[0])
    gn.node_group = ng
    bounds.append(P)
for g in a.glb or []:
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=g)
    for o in set(bpy.data.objects) - before:
        if o.type == "MESH":
            bounds.append(np.array([o.matrix_world @ v.co for v in o.data.vertices[:: max(1, len(o.data.vertices) // 2000)]]))
if a.boxes:
    doc = json.load(open(a.boxes)); edge = emissive("edge", rgba=(0.05, 0.05, 0.05, 1))
    pal = [(0.90, 0.45, 0.20), (0.25, 0.55, 0.90), (0.35, 0.75, 0.40), (0.85, 0.75, 0.25), (0.65, 0.40, 0.80), (0.30, 0.75, 0.75)]
    labs = sorted({b.get("label", "") for b in doc["boxes"]})
    for k, b in enumerate(doc["boxes"]):
        c = np.array(b["center"], float); s = np.array(b["size"], float)
        if doc.get("frame") == "arkit":
            c = to_z(c[None])[0]; s = np.array([s[0], s[2], s[1]])
        bpy.ops.mesh.primitive_cube_add(size=1, location=c.tolist()); o = bpy.context.object
        o.scale = s.tolist(); o.rotation_euler[2] = math.radians(b.get("yaw_deg", 0.0))
        o.data.materials.append(emissive(f"box{k}", rgba=pal[labs.index(b.get("label", "")) % len(pal)] + (1,), alpha=0.55))
        w = o.modifiers.new("wf", "WIREFRAME"); w.thickness = 0.015; w.use_replace = False; w.material_offset = 1
        o.data.materials.append(edge)
        corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s
        cz, sz = math.cos(math.radians(b.get("yaw_deg", 0))), math.sin(math.radians(b.get("yaw_deg", 0)))
        bounds.append(corners @ np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]]) + c)
camf = Path(a.cam)
if a.make_cam:
    B = np.concatenate(bounds); lo = np.percentile(B, 2, 0); hi = np.percentile(B, 98, 0); c = (lo + hi) / 2
    half = max(hi[0] - lo[0], hi[1] - lo[1]) / 2
    cam = {"centre": c.tolist(), "radius": float(0.75 * half + 1.0), "height": float(lo[2] + 0.9 * half + 2.0),
           "look_z": float(lo[2] + 0.5), "turns": 1.0, "bounds_lo": lo.tolist(), "bounds_hi": hi.tolist(), "lens_mm": 24,
           "cut_above_floor": a.cut_above_floor}
    camf.write_text(json.dumps(cam, indent=1))
cam = json.loads(camf.read_text())
cd = bpy.data.cameras.new("cam"); cd.lens = cam["lens_mm"]; co = bpy.data.objects.new("cam", cd); sc.collection.objects.link(co); sc.camera = co
tgt = bpy.data.objects.new("tgt", None); sc.collection.objects.link(tgt)
tgt.location = (cam["centre"][0], cam["centre"][1], cam["look_z"])
tc = co.constraints.new("TRACK_TO"); tc.target = tgt; tc.track_axis = "TRACK_NEGATIVE_Z"; tc.up_axis = "UP_Y"
N = int(a.seconds * a.fps)
for f in range(N):
    t = 2 * math.pi * cam["turns"] * f / N
    co.location = (cam["centre"][0] + cam["radius"] * math.cos(t), cam["centre"][1] + cam["radius"] * math.sin(t), cam["height"])
    co.keyframe_insert("location", frame=f + 1)
sc.frame_start, sc.frame_end = 1, N
sc.world = bpy.data.worlds.new("w"); sc.world.use_nodes = True; sc.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
if a.glb:   # mesh states need light: sun + white world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sun.data.energy = 3.0; sun.rotation_euler = (0.6, 0.2, 0.8)
    sc.collection.objects.link(sun)
sc.render.engine = "CYCLES"; sc.cycles.samples = a.samples; sc.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences; prefs.compute_device_type = "CUDA"; prefs.get_devices()
for i, d in enumerate([d for d in prefs.devices if d.type == "CUDA"]):
    d.use = True
sc.cycles.device = "GPU"
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"; sc.render.filepath = str(out / "frames") + "/"
if a.label:
    sc.render.use_stamp = True; sc.render.use_stamp_date = sc.render.use_stamp_time = sc.render.use_stamp_render_time = False
    sc.render.use_stamp_frame = sc.render.use_stamp_camera = sc.render.use_stamp_lens = sc.render.use_stamp_scene = False
    sc.render.use_stamp_filename = sc.render.use_stamp_memory = sc.render.use_stamp_hostname = sc.render.use_stamp_frame_range = False
    sc.render.use_stamp_marker = sc.render.use_stamp_sequencer_strip = False
    sc.render.use_stamp_note = True; sc.render.stamp_note_text = a.label; sc.render.stamp_font_size = 18
sc.render.fps = a.fps
bpy.ops.render.render(animation=True)
print("orbit frames", N, "->", out / "frames")
