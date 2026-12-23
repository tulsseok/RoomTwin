"""harness/skills/s11_light_colour/blend_render.py - runs INSIDE Blender (Cycles), called by look.render_jobs:
    blender -b --factory-startup --python blend_render.py -- JOB.json
JOB.json = {"scene_npz": path (arrays v<i>, f<i> per surface), "surfaces": [{"i", "name", "albedo", "roughness",
"transmission", "emission", "smooth", "specular", "metallic", "face_albedo": true = colours per triangle in array c<i>}], "lights": [{"name", "type": "point" | "spot" | "sun" | "ambient" |
"emission", "pos", "dir", "radius", "cutoff_deg", "colour", "shadow"}],
"cameras": [{"name", "pos", "R" (3x3 world-from-camera, camera looks -z, y up), "fov_y_deg", "wh", "shift": [sx, sy]}],
"samples", "device": "GPU" | "CPU", "jobs": [{"camera", "mode": "rgb" | "id", "powers": {light: W}, "out": npy path}]}
rgb -> float32 (H, W, 3) scene-linear radiance (no view transform, no exposure); id -> int32 (H, W) surface index
(-1 = nothing). Units: point / spot light power_W = Blender light Watts (a spot = the same lamp cut to its cone);
sun = W/m^2; ambient = world strength; emission = factor on every surface's own "emission" (strength x base colour).
"shadow": false = the lamp casts no shadow (MJCF castshadow); "smooth" = smooth-shaded surface (cloth, cushions).
One source of geometry and look for every job (lights / materials are never edited in two places)."""
import json
import os
import sys

import bpy
import numpy as np

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = int(job.get("samples", 64))
sc.cycles.use_denoising = bool(job.get("denoise", False))   # on for picture renders only (closed room = indirect light = grain)
if sc.cycles.use_denoising:
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:  # noqa: BLE001 - the Blender default denoiser is used
        pass
sc.cycles.max_bounces = 6
sc.cycles.sample_clamp_indirect = 0.0
sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
sc.cycles.use_adaptive_sampling = False
sc.cycles.seed = 0
sc.render.use_persistent_data = True          # one scene build for all jobs of this call
sc.view_settings.view_transform = "Raw"
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.render.film_transparent = False
if job.get("device", "GPU") == "GPU":
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == kind]
                if devs:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    sc.cycles.device = "GPU"
                    break
            except Exception:
                continue
    except Exception as e:
        print("GPU not set:", e)
print("S11 device:", sc.cycles.device)

world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (1, 1, 1, 1)
bg.inputs[1].default_value = 0.0

# ONE mesh and ONE material for the whole room: per-face attributes carry colour, roughness, transmission, emission
# and the surface index (a mesh + material per surface made every render re-sync thousands of objects: ~6 s each)
npz = np.load(job["scene_npz"])
Vs, Fs, fcol, fsid, frou, ftra, femi, fsmo, fspe, fmet, off = [], [], [], [], [], [], [], [], [], [], 0
foff = {}
nfa = 0
for s in job["surfaces"]:
    i = s["i"]
    V, F = npz[f"v{i}"], npz[f"f{i}"]
    n = len(F)
    foff[i] = nfa; nfa += n
    Vs.append(V); Fs.append(F + off); off += len(V)
    if s.get("face_albedo") and f"c{i}" in npz:              # one colour per triangle (texture of a generated mesh)
        fcol.append(np.concatenate([npz[f"c{i}"].astype(np.float32), np.ones((n, 1), np.float32)], 1))
    else:
        fcol.append(np.tile(np.array([*s["albedo"], 1.0], np.float32), (n, 1)))
    fspe.append(np.full(n, float(s.get("specular", 0.0)), np.float32))
    fmet.append(np.full(n, float(s.get("metallic", 0.0)), np.float32))
    fsid.append(np.full(n, i + 1, np.float32))
    frou.append(np.full(n, float(s.get("roughness", 1.0)), np.float32))
    ftra.append(np.full(n, float(s.get("transmission", 0.0)), np.float32))
    femi.append(np.full(n, float(s.get("emission", 0.0)), np.float32))
    fsmo.append(np.full(n, bool(s.get("smooth", False))))
me = bpy.data.meshes.new("room")
me.from_pydata(np.concatenate(Vs).tolist(), [], np.concatenate(Fs).tolist())
me.polygons.foreach_set("use_smooth", np.concatenate(fsmo))
for name, kind, key, arr in (("col", "FLOAT_COLOR", "color", np.concatenate(fcol).ravel()), ("sid", "FLOAT", "value", np.concatenate(fsid)),
                             ("rough", "FLOAT", "value", np.concatenate(frou)), ("trans", "FLOAT", "value", np.concatenate(ftra)),
                             ("emis", "FLOAT", "value", np.concatenate(femi)), ("spec", "FLOAT", "value", np.concatenate(fspe)),
                             ("metal", "FLOAT", "value", np.concatenate(fmet))):
    me.attributes.new(name, kind, "FACE").data.foreach_set(key, arr)
me.update()
room = bpy.data.objects.new("room", me)
sc.collection.objects.link(room)
# an image texture per textured surface (UV per corner from the MJCF mesh texcoords); every other face keeps the
# per-face attribute colour. One material per texture image; set_mode relinks every material.
MATS = []


def make_material(name, image=None, normal=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    def attr(name):
        n = nt.nodes.new("ShaderNodeAttribute")
        n.attribute_type = "GEOMETRY"
        n.attribute_name = name
        return n
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if image is not None:
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = bpy.data.images.load(image)
        ti.image.colorspace_settings.name = "sRGB"
        ti.interpolation = "Linear"
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "uv"
        nt.links.new(uvn.outputs["UV"], ti.inputs["Vector"])
        colsock = ti.outputs["Color"]
        if normal:                                                  # tangent-space normal map (OpenGL) on the same UV
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = bpy.data.images.load(normal)
            tn.image.colorspace_settings.name = "Non-Color"
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.uv_map = "uv"
            nt.links.new(uvn.outputs["UV"], tn.inputs["Vector"])
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        colsock = attr("col").outputs["Color"]
    nt.links.new(colsock, bsdf.inputs["Base Color"])
    nt.links.new(attr("rough").outputs["Fac"], bsdf.inputs["Roughness"])
    for key in ("Specular IOR Level", "Specular"):
        if key in bsdf.inputs:
            nt.links.new(attr("spec").outputs["Fac"], bsdf.inputs[key])
            break
    if "Metallic" in bsdf.inputs:
        nt.links.new(attr("metal").outputs["Fac"], bsdf.inputs["Metallic"])
    for key in ("Transmission Weight", "Transmission"):
        if key in bsdf.inputs:
            nt.links.new(attr("trans").outputs["Fac"], bsdf.inputs[key])
            break
    for key in ("Emission Color", "Emission"):
        if key in bsdf.inputs:
            nt.links.new(colsock, bsdf.inputs[key])
            break
    EMIT = nt.nodes.new("ShaderNodeMath")
    EMIT.operation = "MULTIPLY"
    nt.links.new(attr("emis").outputs["Fac"], EMIT.inputs[0])
    EMIT.inputs[1].default_value = 0.0
    if "Emission Strength" in bsdf.inputs:
        nt.links.new(EMIT.outputs[0], bsdf.inputs["Emission Strength"])
    emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs[0].default_value = (1.0, 0.0, 0.0, 1.0)
    nt.links.new(attr("sid").outputs["Fac"], emi.inputs[1])
    me.materials.append(mat)
    MATS.append({"nt": nt, "out": out, "bsdf": bsdf, "emi": emi, "EMIT": EMIT})


make_material("room")
texs = sorted({s["texture"] for s in job["surfaces"] if s.get("texture")})
if texs:
    uvl = me.uv_layers.new(name="uv")
    UV = np.zeros((nfa * 3, 2), np.float32)
    MI = np.zeros(nfa, np.int32)
    for s in job["surfaces"]:
        if s.get("texture") and f"u{s['i']}" in npz:
            i = s["i"]
            n = len(npz[f"f{i}"])
            UV[3 * foff[i]:3 * (foff[i] + n)] = npz[f"u{i}"].reshape(-1, 2)
            MI[foff[i]:foff[i] + n] = 1 + texs.index(s["texture"])
    uvl.data.foreach_set("uv", UV.ravel())
    nrm_of = {s["texture"]: s.get("normal") for s in job["surfaces"] if s.get("texture")}
    for t in texs:
        make_material("tex_" + os.path.basename(t), t, nrm_of.get(t))
    me.polygons.foreach_set("material_index", MI)
    me.update()
    print("textured materials:", len(texs), "textured faces:", int((MI > 0).sum()))

lights = {}
for L in job["lights"]:
    if L["type"] in ("ambient", "emission"):
        lights[L["name"]] = (L["type"], None)
        continue
    kind = {"sun": "SUN", "spot": "SPOT"}.get(L["type"], "POINT")
    ld = bpy.data.lights.new(L["name"], kind)
    ld.color = tuple(float(v) for v in L.get("colour", (1, 1, 1)))
    if kind != "SUN":
        ld.shadow_soft_size = float(L.get("radius", 0.03))
    if kind == "SPOT":
        ld.spot_size = float(np.radians(min(2.0 * float(L.get("cutoff_deg", 90.0)), 180.0)))
        ld.spot_blend = 0.0
    if L.get("shadow") is False:
        for key in ("use_shadow",):
            if hasattr(ld, key):
                setattr(ld, key, False)
        if hasattr(ld, "cycles") and hasattr(ld.cycles, "cast_shadow"):
            ld.cycles.cast_shadow = False
    ob = bpy.data.objects.new(L["name"], ld)
    ob.location = L.get("pos", (0, 0, 0))
    if kind in ("SUN", "SPOT"):
        d = np.asarray(L["dir"], float)
        d /= np.linalg.norm(d)
        from mathutils import Vector
        ob.rotation_euler = Vector(d).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(ob)
    lights[L["name"]] = (kind, ld)

cams = {}
for c in job["cameras"]:
    cd = bpy.data.cameras.new(c["name"])
    W, H = c["wh"]
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 24.0
    cd.lens = 12.0 / np.tan(np.radians(c["fov_y_deg"]) / 2.0)
    cd.shift_x, cd.shift_y = c.get("shift", (0.0, 0.0))
    cd.clip_start, cd.clip_end = float(c.get("clip_start", 0.01)), 200.0
    ob = bpy.data.objects.new(c["name"], cd)
    from mathutils import Matrix
    M = np.eye(4)
    M[:3, :3] = np.asarray(c["R"], float)
    M[:3, 3] = c["pos"]
    ob.matrix_world = Matrix(M.tolist())
    sc.collection.objects.link(ob)
    cams[c["name"]] = (ob, W, H)


MODE = [None]


def set_mode(mode):
    if MODE[0] == mode:
        return
    MODE[0] = mode
    for M in MATS:
        for l in list(M["out"].inputs[0].links):
            M["nt"].links.remove(l)
        M["nt"].links.new((M["emi"] if mode == "id" else M["bsdf"]).outputs[0], M["out"].inputs[0])
    sc.cycles.samples = 1 if mode == "id" else int(job.get("samples", 64))
    sc.cycles.filter_width = 0.01 if mode == "id" else 1.5
    sc.cycles.max_bounces = 0 if mode == "id" else 6


tmp = job["jobs"][0]["out"] + ".tmp.exr"
for j in job["jobs"]:
    ob, W, H = cams[j["camera"]]
    sc.camera = ob
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    set_mode(j["mode"])
    pw = j.get("powers", {}) if j["mode"] == "rgb" else {}
    for name, (kind, ld) in lights.items():
        if kind == "ambient":
            bg.inputs[1].default_value = float(pw.get(name, 0.0))
        elif kind == "emission":
            for M in MATS:
                if M["EMIT"].inputs[1].default_value != float(pw.get(name, 0.0)):
                    M["EMIT"].inputs[1].default_value = float(pw.get(name, 0.0))
        else:
            ld.energy = float(pw.get(name, 0.0))
    if j["mode"] == "id":
        bg.inputs[1].default_value = 0.0
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(tmp)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)[::-1]
    bpy.data.images.remove(img)
    if j["mode"] == "id":
        np.save(j["out"], np.rint(px[:, :, 0]).astype(np.int32) - 1)
    else:
        np.save(j["out"], px[:, :, :3].copy())
if os.path.exists(tmp):
    os.remove(tmp)
print("S11 jobs done:", len(job["jobs"]))
