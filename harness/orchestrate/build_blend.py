"""harness/orchestrate/build_blend.py - the Blender build of one room version (reader id "build_blend"): MJCF and .blend
are both outputs of the source; P4 / P5 render only the version physics settled.

Geometry = the scene.xml build_mjcf wrote for this version, posed at the settled qpos, handed to Cycles through S11's
render_jobs (skills/s11_light_colour, NOT admitted - every image made
here is marked so). S11's scene_from_mujoco exports the flex surfaces itself since its version 2;
surfaces() below only adds a flex an older S11 left out (never a second copy).
Colour of record: the LINEAR colour program.finish wrote next to the scene (look_linear.json), never the
MJCF rgba (MuJoCo's display encoding). Walls / floor / ceiling take this version's fit colour and the lamps the fit's
own powers when the fit ran with the lamps not fitted (fit_lighting: one condition for fit and render). Flex surfaces
are drawn Loop-subdivided (smooth_flex; physics grid unchanged).
Colour: the object's ONE fitted albedo goes on the surfaces of its main material (S11 main_material: the material
that shows most in the fit views; no fit file -> largest area); a surface of another material (basin, hob, tap,
door of another finish) takes its own fitted colour from this version's fit file (evidence/look/fit_v<v>/look.json)
or, without one, keeps the part library's colour.
Refuses (BlendRefused) unless settled.on_version == room.version == mjcf_version and the scene file is the one
build_mjcf recorded for this version (BUILD.json scene_sha256) - so MJCF and Blender come from ONE version.
A generated mesh is drawn with its own texture (one colour per triangle, _mesh_face_colours), screens and
mirrors get a material class by label (MATERIAL_CLASS), and a light fit of a NOT admitted S11 version is not applied
(base lighting, base_powers).
Reads from the state: room id / version / frame / units / room_axes_T, settled on_version, objects id + label + look
(albedo, roughness, transmission, fitted_on_version, stale: a stale look is NOT used - the object is drawn in its
part colour and listed), lights (type, pose, power_W, colour, fitted_on_version, stale).
Output: <room>/build/v<version>/blend/{<name>.png (sRGB), BLEND.json}; record_build('blend', version).
0 model calls. Blender runs as a child process: call inside a systemd-run memory scope.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from harness.state import store


class BlendRefused(RuntimeError):
    pass


def _look():
    from harness.skills.s11_light_colour import look
    return look


def surfaces(scene_xml, qpos=None):
    """S11 scene_from_mujoco + flex surfaces. Same return keys; a flex surface has geom id -1."""
    import mujoco as mj
    lk = _look()
    sc = _S11_SCENE(scene_xml, qpos)
    m = sc["model"]
    d = mj.MjData(m)
    if qpos is not None:
        d.qpos[:] = qpos
    mj.mj_forward(m, d)
    have = {s["name"] for s in sc["surfaces"]}
    for i in range(m.nflex):
        if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i) or f"flex{i}") in have:
            continue                                            # S11 exported it already
        a, n = int(m.flex_vertadr[i]), int(m.flex_vertnum[i])
        V = np.asarray(d.flexvert_xpos[a:a + n], float)
        dim = int(m.flex_dim[i])
        if dim == 2:
            e0, en = int(m.flex_elemdataadr[i]), int(m.flex_elemnum[i])
            F = np.asarray(m.flex_elem[e0:e0 + 3 * en], int).reshape(-1, 3)
        else:
            s0, sn = int(m.flex_shelldataadr[i]), int(m.flex_shellnum[i])
            F = np.asarray(m.flex_shell[s0:s0 + 3 * sn], int).reshape(-1, 3)
        rgba = (m.mat_rgba[m.flex_matid[i]] if m.flex_matid[i] >= 0 else m.flex_rgba[i]).astype(float)
        sc["surfaces"].append({"name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i) or f"flex{i}", "V": V, "F": F,
                               "albedo": [float(v) for v in np.clip(rgba[:3], *lk.ALBEDO_RANGE)],
                               "transmission": 0.0, "roughness": 0.9, "two_sided": dim == 2})
        sc["geom_ids"].append(-1)
    sc["look_record"] = _linear_colours(scene_xml, sc)
    for s, g in zip(sc["surfaces"], sc["geom_ids"]):
        if g == -1:                                             # every flex surface (cloth sheet, soft-volume shell)
            s["V"], s["F"] = smooth_flex(s["V"], s["F"])
    _mesh_face_colours(scene_xml, sc["surfaces"])
    for s in sc["surfaces"]:                                    # a photo-textured mesh is drawn with its image texture
        if s.get("texture"):
            s.pop("face_albedo", None)
    return sc


def _linear_colours(scene_xml, sc):
    """Every surface takes its colour from the scene's linear colour record (program.LOOK_RECORD, written by
    program.finish with the scene) by its MJCF material name (a flex: by the record's flex -> material row), times the
    material's mean texture colour as S11 reads it; emission from the record too. The MJCF rgba is never read as a
    colour (it is mj_rgb(linear), MuJoCo's display encoding: read as linear it makes every dark colour light and milky).
    A surface whose material has no record keeps S11's value and is listed (BLEND.json)."""
    import mujoco as mj
    lk = _look()
    rec_p = Path(scene_xml).parent / "look_linear.json"
    if not rec_p.is_file():
        return {"file": None, "not_in_record": sorted(s["name"] for s in sc["surfaces"])}
    rec = json.loads(rec_p.read_text())
    mats, flexes = rec.get("materials") or {}, rec.get("flexes") or {}
    m = sc["model"]
    missing = []
    for s, g in zip(sc["surfaces"], sc["geom_ids"]):
        if g >= 0:
            mid = int(m.geom_matid[g])
            mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mid) if mid >= 0 else None
        else:
            mname = flexes.get(s["name"])
            mid = -1
        if mname and mname.startswith("pbr/") and mats.get(mname[4:], {}).get("texture"):
            # a textured row (program.mjcf_textures): image + UV come from the compiled MJCF (look._uv_texture),
            # normal map and roughness from the same record row
            mt = mats[mname[4:]]
            s["albedo"] = [float(v) for v in np.clip(np.asarray(mt["rgb_linear"], float), *lk.ALBEDO_RANGE)]
            s["normal"] = mt["texture"].get("normal")
            if mt["texture"].get("roughness") is not None:
                s["roughness"] = float(mt["texture"]["roughness"])
            s["albedo_from"] = "record texture"
            continue
        mt = mats.get(mname) if mname else None
        if mt is None:
            missing.append(s["name"])
            continue
        tex = _tex_mean(m, mid, lk) if mid >= 0 else 1.0
        s["albedo"] = [float(v) for v in np.clip(np.asarray(mt["rgb_linear"], float) * tex, *lk.ALBEDO_RANGE)]
        s["emission"] = float(mt.get("emission", 0.0))
        s["albedo_from"] = "record"
    return {"file": str(rec_p), "not_in_record": missing}


def _tex_mean(m, mat, lk):
    """Mean linear texture colour of a material (1.0 without a texture) - S11 scene_from_mujoco's tex_mean."""
    try:
        t = np.asarray(m.mat_texid[mat]).ravel()
        tid = int(t[1 if t.size > 1 else 0])
        if tid < 0:
            return 1.0
        n = int(m.tex_height[tid]) * int(m.tex_width[tid]) * int(m.tex_nchannel[tid])
        tex = m.tex_data[m.tex_adr[tid]:m.tex_adr[tid] + n].reshape(-1, int(m.tex_nchannel[tid]))[:, :3]
        return lk.srgb_decode(tex).mean(0)
    except Exception:  # noqa: BLE001
        return 1.0


# A flex surface drawn as its raw physics grid (5-20 cm spacing, coarse on purpose for the settle: kinds/candidates.py
# DETAIL) shows cloth, pillow, mattress and cushions with straight edges and flat facets. The DRAWN surface is the Loop
# subdivision of the settled grid; the physics grid, MJCF and P3 are unchanged. Loop (not Blender's Catmull-Clark): flex surfaces
# are triangles, the room is ONE Blender mesh (blend_render.py), and the S11 fit / judge walk / build all read
# surfaces(), so they see the same drawn geometry. No builder fine mesh exists for flex-only parts (S2 api writes
# none), so skinning a fine mesh to the grid is not available in general.
FLEX_DRAW_EDGE_M = 0.02      # [arbitrary] target drawn edge length: levels = ceil(log2(median grid edge / this))
FLEX_DRAW_LEVELS_MAX = 3     # [arbitrary] at most 64x the triangles of one flex surface
FLEX_CORNER_COS = float(np.cos(np.radians(135.0)))   # [arbitrary] a sheet border vertex whose two border edges meet
#                              at under 135 deg is a corner and stays (a rectangle's corner = 90 deg; a straight border = 180)


def flex_levels(V, F):
    """Subdivision levels of one flex surface from its own grid spacing (median edge length); 0 for a fine grid."""
    V, F = np.asarray(V, float), np.asarray(F, int)
    if len(F) == 0:
        return 0
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    med = float(np.median(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)))
    if med <= FLEX_DRAW_EDGE_M:
        return 0
    return int(min(FLEX_DRAW_LEVELS_MAX, np.ceil(np.log2(med / FLEX_DRAW_EDGE_M))))


def loop_subdivide(V, F):
    """One step of Loop subdivision of a triangle surface (closed shell or open sheet). Interior: the Loop masks
    (edge 3/8-3/8-1/8-1/8; vertex weight beta(n), Loop 1987). Boundary: cubic B-spline (edge 1/2-1/2, vertex
    3/4 + 1/8 + 1/8); a boundary vertex of one face only (a sheet's corner) stays where it is. A non-manifold edge
    (> 2 faces) is treated as a boundary (not seen on MuJoCo flex grids).
    -> (V', F'): the first len(V) vertices of V' are the moved old vertices, then one vertex per unique edge."""
    V, F = np.asarray(V, float), np.asarray(F, int)
    nv, nf = len(V), len(F)
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])           # half-edges, row k * nf + f
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])                          # vertex opposite each half-edge
    E, inv, cnt = np.unique(np.sort(he, 1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    inner = cnt == 2
    opp_sum = np.zeros((len(E), 3))
    np.add.at(opp_sum, inv, V[opp])
    mid = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
    Ve = np.where(inner[:, None], 0.75 * mid + 0.125 * opp_sum, mid)
    nb_sum, val, bnb_sum, bval = np.zeros((nv, 3)), np.zeros(nv), np.zeros((nv, 3)), np.zeros(nv)
    bd = ~inner
    for a, b in ((0, 1), (1, 0)):
        np.add.at(nb_sum, E[:, a], V[E[:, b]])
        np.add.at(val, E[:, a], 1)
        np.add.at(bnb_sum, E[bd, a], V[E[bd, b]])
        np.add.at(bval, E[bd, a], 1)
    n = np.maximum(val, 1)
    beta = (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / n)) ** 2) / n
    Vo = (1 - n * beta)[:, None] * V + beta[:, None] * nb_sum
    on_bd = bval > 0
    Vo[on_bd] = np.where((bval[on_bd] == 2)[:, None], 0.75 * V[on_bd] + 0.125 * bnb_sum[on_bd], V[on_bd])
    keep = (on_bd & (np.bincount(F.ravel(), minlength=nv) == 1)) | (val == 0)  # one face only / a loose vertex
    bE = E[bd]
    d1, d2 = np.zeros((nv, 3)), np.zeros((nv, 3))                              # the two boundary edges at a vertex
    first = np.zeros(nv, bool)
    for a, b in ((0, 1), (1, 0)):
        for va, vb in zip(bE[:, a], bE[:, b]):
            (d2 if first[va] else d1)[va] = V[vb] - V[va]
            first[va] = True
    cosang = np.einsum("ij,ij->i", d1, d2) / np.maximum(np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-12)
    keep |= (bval == 2) & (cosang > FLEX_CORNER_COS)                            # a sheet's corner: its border turns
    Vo[keep] = V[keep]
    m = nv + inv.reshape(3, nf)                                                 # new vertex on edge (0,1), (1,2), (2,0)
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    F2 = np.concatenate([np.stack([a, m[0], m[2]], 1), np.stack([b, m[1], m[0]], 1),
                         np.stack([c, m[2], m[1]], 1), np.stack([m[0], m[1], m[2]], 1)])
    return np.concatenate([Vo, Ve]), F2


def smooth_flex(V, F, levels=None):
    """The drawn surface of one flex (see FLEX_DRAW_EDGE_M): Loop subdivision, levels from its own grid spacing."""
    V, F = np.asarray(V, float), np.asarray(F, int)
    for _ in range(flex_levels(V, F) if levels is None else int(levels)):
        V, F = loop_subdivide(V, F)
    return V, F




def _mesh_face_colours(scene_xml, surfaces_):
    """A generated mesh (S14) carries its texture as one colour per triangle in <mesh file>.facecol.npy (uint8 sRGB,
    the OBJ's face order = MuJoCo's mesh face order; written by s14_mesh_asset.fit / face_colours). The surface of
    the geom that shows that mesh gets "face_albedo" (linear, n x 3) and its "albedo" becomes their mean. Without it
    the mesh would be drawn in the scene file's grey. A count mismatch = no texture (listed)."""
    import xml.etree.ElementTree as ET
    lk = _look()
    root = ET.parse(str(scene_xml)).getroot()
    files = {m_.get("name"): m_.get("file") for m_ in root.iter("mesh") if m_.get("file")}
    geom_mesh = {g.get("name"): g.get("mesh") for g in root.iter("geom") if g.get("mesh") and g.get("name")}
    base_dir = Path(scene_xml).parent
    for s in surfaces_:
        f = files.get(geom_mesh.get(s["name"]))
        if not f:
            continue
        fp = Path(f) if Path(f).is_absolute() else base_dir / f
        side = fp.with_suffix(".facecol.npy")
        if not side.is_file():
            continue
        col = np.load(side)
        if len(col) != len(s["F"]):
            s["face_albedo_refused"] = f"{side.name}: {len(col)} colours for {len(s['F'])} faces"
            continue
        lin = np.clip(lk.srgb_decode(col[:, :3]), *lk.ALBEDO_RANGE)
        s["face_albedo"] = lin.astype(np.float32)
        s["albedo"] = [float(v) for v in lin.mean(0)]


# material classes by the object's label (closed table; reader: build -> render job keys "specular" / "metallic").
# Numbers [arbitrary], stated estimates: a switched-off screen is a dark glossy panel, a mirror a near-perfect metal
MATERIAL_CLASS = {"screen": {"labels": ("television", "tv", "monitor", "screen", "display"), "roughness": 0.15, "specular": 0.5},
                  "mirror": {"labels": ("mirror",), "roughness": 0.03, "metallic": 1.0, "albedo": [0.9, 0.9, 0.9], "texture": False}}


def material_class(label):
    lab = str(label or "").lower()
    return next((k for k, v in MATERIAL_CLASS.items() if lab in v["labels"]), None)


def job_surfaces(surfaces_, job):
    """The surfaces of scene.xml (surfaces()) with the look a Blender job stored per surface name - the ONE place that
    merges them (reader: tools/visual_judge.py harness-render, so the walk frames show what build() drew)."""
    look_of = {s["name"]: s for s in job["surfaces"]}
    out = []
    for s in surfaces_:
        j = look_of.get(s["name"])
        if j is None:                                           # added after the job by s2.apply_blend_look
            out.append(s)                                       # (fixture emitter, "<name>__pbr" texture mesh): its own look
            continue
        d = dict(s, **{k: j[k] for k in ("albedo", "roughness", "transmission", "specular", "metallic") if k in j})
        if not j.get("face_albedo", False):
            d.pop("face_albedo", None)                          # the job drew this surface without a texture
        out.append(d)
    return out


def scan_photos(cameras_json, frames, wh):
    """{camera name: linear photo at the render size} for base_powers (same loader as the S11 fit)."""
    from litereality_agent.twin.look.cameras import load_cameras, load_photo
    lk = _look()
    want = {str(int(f)) for f in frames}
    scans = [c for c in load_cameras(cameras_json) if str(int(c.frame)) in want]
    sc = lk.cameras_from_scan(scans, wh)                       # each photo at its camera's own "wh" (photo aspect)
    return {cs["name"]: lk.display_decode(load_photo(c, *cs["wh"])) for cs, c in zip(sc, scans)}   # display transform


EXPO_FRAMES_MAX = 60       # [arbitrary] scan frames used for the MJCF exposure statistics (evenly thinned)
EXPO_WH = (320, 240)       # [arbitrary] photo size for those statistics


def photo_stats(linear_images) -> dict:
    """Display-luminance statistics (sRGB-encoded, Rec.709 weights, 0..1) pooled over images: mean, std, quantiles p5
    (black level) / p25 / p50 / p75 / p95 (contrast), share of blown pixels (>= 0.98). Reader: s2 api._mjcf_exposure
    (MJCF lamps / ambient fitted to these), the look check."""
    lk = _look()
    v = np.concatenate([(np.asarray(lk.display_encode(np.asarray(im, float)))[..., :3] @ [0.2126, 0.7152, 0.0722]).ravel() for im in linear_images])
    v = np.clip(v, 0.0, 1.0)
    out = {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4), "blown": round(float((v >= 0.98).mean()), 4)}
    for q in (5, 25, 50, 75, 95):
        out[f"p{q}"] = round(float(np.percentile(v, q)), 4)
    return out


def level_frames(cameras_json):
    """The ONE frame set of every whole-room light level (a level set on a few fit frames in one corner of a room blew the
    whole render white: whole-scan ratio 0.085): every scan
    frame, evenly thinned to EXPO_FRAMES_MAX. Readers: level_input (S11 fit level + base_powers) and build() (MJCF
    exposure statistics). -> (frames as str, step, number of scan frames)."""
    bad = _look().unreliable_frames(cameras_json)          # frames the scan flags pose_unreliable never set a level
    allf = [str(int(c["frame"])) for c in json.loads(Path(cameras_json).read_text())["cameras"] if str(int(c["frame"])) not in bad]
    step = max(1, -(-len(allf) // EXPO_FRAMES_MAX))
    return allf[::step], step, len(allf)


def level_input(cameras_json):
    """{"cameras", "photos", "cameras_json", "frames"} of level_frames at EXPO_WH: the level of the S11 colour fit
    (look.fit_scene level=) and of the base lighting (base_powers) - the whole room, not the fit frames."""
    ef, _, _ = level_frames(cameras_json)
    return {"cameras": scan_cameras(cameras_json, ef, EXPO_WH), "photos": scan_photos(cameras_json, ef, EXPO_WH),
            "cameras_json": str(cameras_json), "frames": ef}


def base_powers(sc, look, level, work, samples=16):
    """Base lighting = every light of the source at S11's unit power x ONE common factor that gives the renders the
    photos' median level at the level frames (photo exposure is unknown; the same rule as the start of the S11 fit).
    No per-light fit. -> ({light: power}, factor)."""
    lk = _look()
    unit = {l["name"]: lk._unit(l) for l in sc["lights"]}
    cams = level["cameras"]
    imgs = lk.render_jobs(dict(sc, cameras=cams), look, [{"camera": c["name"], "mode": "rgb", "powers": unit} for c in cams], work, samples, tag="lvl")
    k = lk.level_ratio([level["photos"][c["name"]] for c in cams], imgs)      # same rule as the S11 fit level
    # an emissive surface's light is its own radiance in the photos' linear units (emission 1 = its colour at
    # full brightness), not a lamp of unknown exposure: the emission term keeps its unit value
    return {n: (v if n == "emission" else v * k) for n, v in unit.items()}, k


def fit_lighting(fit, sc):
    """Fit and render under the same conditions: when this version's S11 fit ran with the lamps
    NOT fitted (look.fit_scene fit_lights=False: the source's lamps at one common level, the condition of a not
    admitted S11), its colours were fitted under exactly its own powers -> the render uses those powers. None when the
    fit fitted the lamps (not admitted: not applied) or names other lights."""
    if not fit or fit.get("lights_fitted", True):
        return None
    pw = {l["name"]: float(l["power_W"]) for l in fit.get("lights") or []}
    return pw if set(pw) == {l["name"] for l in sc["lights"]} else None


_S11_SCENE = None


def install_flex_export():
    """fit_scene calls look.scene_from_mujoco: point it at surfaces() so the fit sees the cloth too (this process
    only; the skill folder is not edited)."""
    global _S11_SCENE
    lk = _look()
    if _S11_SCENE is None:
        _S11_SCENE = lk.scene_from_mujoco
        lk.scene_from_mujoco = surfaces


def object_of(name, ids):
    """Surface / geom name '<object id>/...' -> object id (None for the shell)."""
    head = name.split("/")[0]
    return head if head in ids else None


def scan_cameras(cameras_json, frames, wh):
    from litereality_agent.twin.look.cameras import load_cameras
    lk = _look()
    want = {str(int(f)) for f in frames}
    cams = [c for c in load_cameras(cameras_json) if str(int(c.frame)) in want]
    return lk.cameras_from_scan(cams, wh)


def extra_camera(name, pos, target, fov_y_deg, wh):
    lk = _look()
    return {"name": name, "pos": [float(v) for v in pos], "R": lk.look_at(pos, target).tolist(), "fov_y_deg": float(fov_y_deg),
            "wh": [int(wh[0]), int(wh[1])], "shift": (0.0, 0.0)}


def build(room_dir, scene_xml, qpos, cameras, exposure=1.0, samples=48, default_powers=None, tag="blend", fitted_lights=True, level=None):
    """fitted_lights False (the caller's S11 version is not admitted): the state's fitted light powers are NOT used -
    base lighting (base_powers with level = {"cameras", "photos"}; without level: S11 unit powers)."""
    lk = _look()
    state = store.load(room_dir)
    room = state["room"]
    v = room["version"]
    st = state.get("settled") or {}
    if room["frame"] != "scan" or room["units"] != "m/kg/s/W":
        raise BlendRefused("frame / units are not scan and m/kg/s/W")
    if not (st.get("on_version") == v == room.get("mjcf_version")):
        raise BlendRefused(f"build_blend refused: settled.on_version {st.get('on_version')} / mjcf_version "
                           f"{room.get('mjcf_version')} / room.version {v} are not one version")
    bj = Path(room_dir) / "build" / f"v{v}" / "mjcf" / "BUILD.json"
    sha = hashlib.sha256(Path(scene_xml).read_bytes()).hexdigest()
    rec = json.loads(bj.read_text()) if bj.is_file() else {}
    if rec.get("scene_sha256") != sha:
        raise BlendRefused("build_blend refused: scene.xml is not the file build_mjcf recorded for this version")
    sc = surfaces(scene_xml, qpos)
    sc.pop("model")
    sc.pop("geom_ids")
    rec = sc.pop("look_record", None)
    ids = {o["id"] for o in state.get("objects", [])}
    labels = {o["id"]: o.get("label") for o in state.get("objects", [])}
    looks, stale_unused = {}, []
    for o in state.get("objects", []):
        lo = o.get("look") or {}
        if not lo:
            continue
        if lo.get("stale") or lo.get("fitted_on_version") != v:
            stale_unused.append(o["id"])
            continue
        looks[o["id"]] = {"albedo": lo.get("albedo"), "roughness": lo.get("roughness"), "transmission": lo.get("transmission")}
    alb, tra, rou, spe, met, classes, textured = {}, {}, {}, {}, {}, {}, []
    fitp = Path(room_dir) / "evidence" / "look" / f"fit_v{v}" / "look.json"
    fit = json.loads(fitp.read_text()) if fitp.is_file() else {}
    main = _main_materials(sc["surfaces"], ids, fit, lk)
    for s in sc["surfaces"]:
        obj = object_of(s["name"], ids)
        lo = looks.get(obj)
        cls = material_class(labels.get(obj)) if obj else None
        mc = MATERIAL_CLASS.get(cls) or {}
        big = not _keeps_part_colour(s)
        if cls and big and mc.get("texture") is False:
            s.pop("face_albedo", None)
        if s.get("face_albedo") is not None:
            textured.append(s["name"])                          # the mesh's own texture: no single fitted colour on top
        elif cls and big and mc.get("albedo"):
            alb[s["name"]] = mc["albedo"]
        elif lo and lo["albedo"] is not None and big:
            if s.get("mat", -1) == main.get(obj, s.get("mat", -1)):
                alb[s["name"]] = lo["albedo"]
            elif s["name"] in (fit.get("albedo") or {}):       # another material than the main one: own fitted colour
                alb[s["name"]] = fit["albedo"][s["name"]]
        if lo and lo.get("roughness") is not None:
            rou[s["name"]] = lo["roughness"]
        if cls and big:
            classes.setdefault(cls, set()).add(obj)
            rou[s["name"]] = mc["roughness"]
            if mc.get("specular"):
                spe[s["name"]] = mc["specular"]
            if mc.get("metallic"):
                met[s["name"]] = mc["metallic"]
    shell_fit = []
    for s in sc["surfaces"]:                                    # walls / floor / ceiling take this version's fit colour
        if object_of(s["name"], ids) is None and s.get("face_albedo") is None and s["name"] in (fit.get("albedo") or {}) \
                and s["name"] not in (fit.get("unseen_surfaces") or []) and fit_lighting(fit, sc) is not None:
            alb[s["name"]] = fit["albedo"][s["name"]]
            shell_fit.append(s["name"])
    look = {"albedo": alb, "roughness": rou, "transmission": tra, "specular": spe, "metallic": met}
    sc["cameras"] = cameras
    out = Path(room_dir) / "build" / f"v{v}" / "blend"
    out.mkdir(parents=True, exist_ok=True)
    pw, lights_used, level_factor = dict(default_powers or {}), [], None
    by_pos = {}
    for li in state.get("lights", []) if fitted_lights else []:
        if li.get("stale") or li.get("fitted_on_version") != v:
            continue
        key = tuple(round(float(li["pose"][i][3]), 3) for i in range(3)) if li.get("pose") else None
        by_pos[(li["type"], key)] = float(li["power_W"]) * float(np.mean(li.get("colour") or [1, 1, 1]))
    same_as_fit = fit_lighting(fit, sc) if not fitted_lights and not default_powers else None
    if same_as_fit is not None:
        pw = dict(same_as_fit)                                  # the powers the colours were fitted under
    elif not fitted_lights and level and not default_powers:
        pw, level_factor = base_powers(sc, look, level, out / "work", max(8, int(samples) // 4))   # the level render reads medians only
    for l in sc["lights"]:
        key = (l["type"], tuple(round(float(x), 3) for x in l["pos"]) if l.get("pos") and l["type"] != "ambient" else None)
        if key in by_pos:
            pw[l["name"]] = by_pos[key]
            lights_used.append(l["name"])
        else:
            pw.setdefault(l["name"], lk._unit(l))
    # the colours / finish / powers this render uses, by surface name, for the
    # MJCF of the same version (reader: s2 api.apply_blend_look, called by run.p4 after this build)
    look_file = out / f"LOOK_{tag}.json"
    # the S11 fit's white anchor divides EVERY albedo by one factor and multiplies every lamp by it, and the MJCF lamps
    # are normalized to the colour of record's level: without taking the factor back the MuJoCo view after P4 is darker
    # than the photos. "albedo_scale" = that common factor; reader: program.mjcf_finish_look (MJCF colour = albedo x it).
    alb_scale = float(fit.get("white_anchor_scale") or 1.0) if fit else 1.0
    # the MJCF exposure is fitted to the PHOTOS' image statistics (taking the white-anchor factor back alone blew a floor
    # white) (s2 apply_blend_look
    # -> _mjcf_exposure; reader of "level"): the level frames' scan cameras + their display-luminance statistics
    lvl = None
    if level and level.get("cameras_json"):
        # exposure is a whole-room statistic: EVERY scan frame (evenly thinned to EXPO_FRAMES_MAX), not the 6 fit frames
        # (seen in a test: fitted on the fit frames, the figure frames came out 0.05-0.16 darker than their photos)
        ef, step, nall = level_frames(level["cameras_json"])
        allf = range(nall)
        ecams = scan_cameras(level["cameras_json"], ef, EXPO_WH)
        eph = scan_photos(level["cameras_json"], ef, EXPO_WH)
        lvl = {"cameras_json": level["cameras_json"], "frames": ef, "photo": photo_stats([eph[c["name"]] for c in ecams]),
               "rule": f"every scan frame, every {step}th ({len(ef)} of {len(allf)}), photos at {EXPO_WH}"}
    look_file.write_text(json.dumps(dict(look, powers=pw, version=v, scene_sha256=sha, albedo_scale=alb_scale, level=lvl), sort_keys=True, default=float) + "\n")
    jobs = [{"camera": c["name"], "mode": "rgb", "powers": pw} for c in cameras]
    sc["denoise"] = True        # these are pictures (figure, walk, judge), not a fit; the level render above ran without it
    imgs = lk.render_jobs(sc, look, jobs, out / "work", samples, tag=tag)
    files = {}
    for c, im in zip(cameras, imgs):
        p = out / f"{tag}_{c['name']}.png"
        lk.write_png(p, im, exposure)
        files[c["name"]] = str(p)
    doc = {"producer": "harness.orchestrate.build_blend (renderer = S11 render_jobs, Blender Cycles; S11 NOT admitted)",
           "version": v, "room": room["id"], "room_axes_T": room.get("room_axes_T"), "scene_sha256": sha,
           "settled_on_version": st.get("on_version"),
           "surfaces": len(sc["surfaces"]), "flex_surfaces": sum(1 for s in sc["surfaces"] if s.get("two_sided") is not None),
           "objects_with_fitted_look": sorted(looks), "stale_look_not_used": stale_unused, "lights_from_state": lights_used,
           "lighting": "fitted lights of the state" if fitted_lights else ("base lighting: the source's lamps at one common level"
                       + (" = the powers of this version's S11 colour fit (lamps not fitted there; same condition as the fit)" if same_as_fit is not None else
                          (f" (factor {level_factor:.4g} to the photos' median at the level frames)" if level_factor is not None else " (unit powers)"))
                       + "; the S11 light fit is not admitted and not applied"),
           "shell_from_fit": shell_fit, "colour_record": rec,
           "flex_drawn": {"rule": f"Loop subdivision, levels from grid spacing (edge {FLEX_DRAW_EDGE_M} m, cap {FLEX_DRAW_LEVELS_MAX})"},
           "textured_surfaces": textured, "texture_refused": {s["name"]: s["face_albedo_refused"] for s in sc["surfaces"] if s.get("face_albedo_refused")},
           "material_classes": {k: sorted(x for x in v_ if x) for k, v_ in classes.items()},
           "powers": pw, "images": files, "exposure": exposure, "samples": samples, "look_file": str(look_file)}
    (out / f"BLEND_{tag}.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    store.record_build(room_dir, "blend", v)
    return doc


def _main_materials(surfaces, ids, fit, lk):
    """{object id: material id of its main material}. With this version's fit file: S11 main_material (most pixels
    in the fit views); else the material with the largest surface area in the scene."""
    per = {}
    for s in surfaces:
        o = object_of(s["name"], ids)
        if o:
            per.setdefault(o, []).append(s)
    out = {}
    for o, ss in per.items():
        mm = lk.main_material(fit, [s["name"] for s in ss]) if fit.get("surface_units") and hasattr(lk, "main_material") else None
        if mm is None:
            area = {}
            for s in ss:
                V, F = np.asarray(s["V"], float), np.asarray(s["F"], int)
                a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
                area[s.get("mat", -1)] = area.get(s.get("mat", -1), 0.0) + float(a)
            mm = max(area, key=area.get)
        out[o] = mm
    return out


def _keeps_part_colour(s):
    """Small dark / metal details (handles, feet) keep the part library's colour; the object's fitted albedo is one
    mean value for the object (S11 state_patch) and goes on the large surfaces."""
    V = np.asarray(s["V"], float)
    ext = V.max(0) - V.min(0)
    return float(np.sort(ext)[1]) < 0.06           # [arbitrary] second-largest extent under 6 cm = a detail
