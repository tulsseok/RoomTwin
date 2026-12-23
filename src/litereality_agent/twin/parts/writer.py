"""MJCF writer: room_params.json -> scene.xml (+ objects.json, links.json).

Two steps, kept apart so the same room_params can later feed a Blender output too (this writer does NOT own the room state):
    build_room(params)            -> RoomModel (backend-neutral: placed library Parts, shell, materials, lights, cameras)
    emit_mjcf(room, out_dir)      -> scene.xml, objects.json, links.json
    write_scene(params, out_dir)  = both.

room_params.json (schema "twin.room_params/1"; section owner after the dash):
  "objects":   [{"id", "part": <library function name>, "args": {...}, "pos": [x, y, z], "yaw_deg", "free": null|bool,
                 "stage1_id": null|str}]                                  — agent (room.py)
  "shell":     {"floor": {"z", "phys", "size": [hx, hy]}, "walls": [{"name", "center", "size", "yaw_deg"}]}  — agent
  "settled":   {<id>: {"pos": [...], "quat": [w, x, y, z]}}               — actions bake, code only
  "materials": {<name>: {"rgb_linear": [r, g, b], "alpha", "specular", "shininess"}}  — look
  "lights":    [{"name", "type", "pos", "dir", "diffuse", ..., "attach": "<id>/<site>"}]  — look
  "cameras":   {"file": <cameras.json of twin/measure, schema twin.measure.cameras/2>} | that file's camera rows inline — twin/measure
  "physics":   {"timestep", "integrator"}                                 — optional
Deterministic: the same params give a byte-identical scene.xml (fixed float format, input order, no time stamps).
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from litereality_agent.room_ops.export.mujoco_scene import (MATERIALS, TIMESTEP, _emit_soft, mj_rgb)

from .library import PARTS
from .model import Part, compute_inertial, qmat, qz

SCHEMA = "twin.room_params/1"
LIGHT_KEYS = ("type", "pos", "dir", "diffuse", "specular", "ambient", "castshadow", "cutoff", "exponent", "attenuation",
              "intensity", "range", "directional", "active")

# look defaults of the library materials (linear RGB, stated); room_params "materials" (look) overrides by name
MATERIAL_DEFAULTS = {
    "carcass": ([0.80, 0.80, 0.78], 1.0), "front": ([0.83, 0.83, 0.81], 1.0), "appliance": ([0.86, 0.86, 0.86], 1.0),
    "steel": ([0.55, 0.56, 0.58], 1.0), "chrome": ([0.70, 0.71, 0.73], 1.0), "glass": ([0.70, 0.80, 0.85], 0.25),
    "rubber": ([0.03, 0.03, 0.03], 1.0), "dark": ([0.04, 0.04, 0.045], 1.0), "handle": ([0.60, 0.60, 0.62], 1.0),
    "fabric": ([0.40, 0.40, 0.43], 1.0), "plate": ([0.88, 0.88, 0.86], 1.0), "shade": ([0.85, 0.80, 0.70], 1.0),
    "bulb": ([1.0, 0.95, 0.85], 1.0), "wall": ([0.82, 0.82, 0.80], 1.0), "floor": ([0.45, 0.42, 0.38], 1.0),
}


def f6(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        return " ".join(f6(x) for x in np.asarray(v, float).reshape(-1))
    x = float(v)
    s = f"{x:.6g}"
    return "0" if s in ("-0", "0") else s


@dataclass
class PlacedObject:
    id: str
    part: Part
    pos: tuple
    quat: tuple
    free: bool
    stage1_id: str | None
    yaw_deg: float
    settled: bool


@dataclass
class RoomModel:
    name: str
    objects: list
    shell: dict
    materials: dict
    lights: list
    cameras: list
    physics: dict
    notes: list = field(default_factory=list)


def load_params(params) -> dict:
    if isinstance(params, (str, Path)):
        params = json.loads(Path(params).read_text())
    if params.get("schema") != SCHEMA:
        raise ValueError(f"room_params schema {params.get('schema')!r} != {SCHEMA!r}")
    return params


def build_room(params, extra_parts: dict | None = None) -> RoomModel:
    """room_params -> RoomModel. `extra_parts` = name -> function returning a Part (composites the agent writes in
    room.py from library functions); a name clash with the library is refused."""
    params = load_params(params)
    reg = dict(PARTS)
    for k, fn in (extra_parts or {}).items():
        if k in reg:
            raise ValueError(f"extra part {k!r} shadows a library part")
        reg[k] = fn
    settled = params.get("settled") or {}
    objs, seen = [], set()
    for o in params.get("objects", []):
        oid = str(o["id"])
        if oid in seen or "/" in oid:
            raise ValueError(f"object id {oid!r} duplicate or contains '/'")
        seen.add(oid)
        if o["part"] not in reg:
            raise ValueError(f"{oid}: unknown part {o['part']!r}")
        part = reg[o["part"]](**(o.get("args") or {}))
        yaw = float(o.get("yaw_deg", 0.0))
        pos, quat = tuple(float(x) for x in o.get("pos", (0, 0, 0))), qz(yaw)
        st = settled.get(oid)
        if st:
            pos, quat = tuple(float(x) for x in st["pos"]), tuple(float(x) for x in st["quat"])
        free = part.free if o.get("free") is None else bool(o["free"])
        objs.append(PlacedObject(oid, part, pos, quat, free, o.get("stage1_id"), yaw, bool(st)))
    cams = params.get("cameras") or []
    if isinstance(cams, dict) and "file" in cams:
        doc = json.loads(Path(cams["file"]).read_text())
        if isinstance(doc, dict):
            if doc.get("schema") not in CAMERA_SCHEMAS:
                raise ValueError(f"cameras.json schema {doc.get('schema')!r} not in {CAMERA_SCHEMAS}")
            doc = doc["cameras"]
        cams = doc
    return RoomModel(str(params.get("name", "room")), objs, params.get("shell") or {}, params.get("materials") or {},
                     list(params.get("lights") or []), list(cams), params.get("physics") or {})


# ── MJCF emission ───────────────────────────────────────────────────────────────────────────────────────────────────


def _material_rgba(name: str, overrides: dict) -> tuple[str, dict]:
    o = overrides.get(name, {})
    rgb_lin, alpha = MATERIAL_DEFAULTS.get(name, ([0.7, 0.7, 0.7], 1.0))
    rgb_lin = o.get("rgb_linear", rgb_lin)
    alpha = float(o.get("alpha", alpha))
    return f6(list(mj_rgb(rgb_lin)) + [alpha]), o


def _friction(phys: str | None) -> str | None:
    if phys and phys in MATERIALS:
        return f"{f6(MATERIALS[phys][2])} 0.005 0.0001"
    return None


def _emit_body(parent_el, body, path: str, used_mats: set, sources: dict, free_root: bool, root_pos=None,
               root_quat=None):
    pos = root_pos if root_pos is not None else body.pos
    quat = root_quat if root_quat is not None else body.quat
    el = ET.SubElement(parent_el, "body", name=path, pos=f6(pos), quat=f6(quat))
    if free_root:
        ET.SubElement(el, "freejoint", name=f"{path}/free")
    m, com, inert, why = compute_inertial(body)
    body.mass_source = why
    if m > 0:
        inert = 0.5 * (inert + inert.T) + np.eye(3) * 1e-9
        ET.SubElement(el, "inertial", pos=f6(com), mass=f6(m),
                      fullinertia=f6([inert[0, 0], inert[1, 1], inert[2, 2], inert[0, 1], inert[0, 2], inert[1, 2]]))
    sources.setdefault("bodies", {})[path] = {"mass_kg": round(m, 4), "mass": why}
    for j in body.joints:
        a = {"name": f"{path}/{j.name}", "type": j.type, "axis": f6(j.axis), "pos": f6(j.pos),
             "damping": f6(j.damping), "frictionloss": f6(j.frictionloss), "armature": f6(j.armature)}
        if j.range is not None:
            a["range"] = f6(j.range)
        else:
            a["limited"] = "false"
        ET.SubElement(el, "joint", a)
        sources.setdefault("joints", {})[a["name"]] = j.source
    for g in body.geoms:
        a = {"name": f"{path}/{g.name}", "type": g.type, "size": f6(g.size), "pos": f6(g.pos), "quat": f6(g.quat),
             "material": g.mat}
        used_mats.add(g.mat)
        if g.collide:
            fr = _friction(g.phys)
            if fr:
                a["friction"] = fr
        else:
            a.update(contype="0", conaffinity="0", group="1")
        ET.SubElement(el, "geom", a)
    for name, p in body.sites:
        ET.SubElement(el, "site", name=f"{path}/{name}", pos=f6(p), size="0.005")
    for c in body.children:
        _emit_body(el, c, f"{path}/{c.name}", used_mats, sources, False)
    return el


def _transform(pts, pos, quat):
    return np.asarray(pts, float) @ qmat(quat).T + np.asarray(pos, float)


def _emit_flex(world, o: PlacedObject, f, used_mats: set, overrides: dict, stats: dict) -> dict:
    props = f.props
    name = f"{o.id}/{f.name}"
    rgba, _ = _material_rgba(f.mat, overrides)
    used_mats.add(f.mat)
    if "grid" in props:
        # one regular grid: flat rectangular sheet (dim 2) or box volume (dim 3), MuJoCo 4 flexcomp type grid placed by
        # pos / quat (grid centre; a volume's centre is lifted by its half height so its bottom sits at the part origin)
        g = props["grid"]
        ctr = np.asarray(o.pos, float) + qmat(o.quat) @ np.array([0.0, 0.0, g.get("center_z", 0.0)])
        fc = ET.SubElement(world, "flexcomp", {
            "name": name, "type": "grid", "dim": str(g["dim"]), "count": f6(g["count"]), "spacing": f6(g["spacing"]),
            "pos": f6(ctr), "quat": f6(o.quat), "radius": f6(props["radius"]), "mass": f6(props["mass_kg"]),
            "rgba": rgba})
        if props.get("edge_equality"):
            ET.SubElement(fc, "edge", equality="true")
        el = {"young": f6(props["young_pa"]), "poisson": "0" if g["dim"] == 2 else "0.3"}
        if g["dim"] == 2:
            el.update(thickness=f6(props["thickness_m"]), elastic2d=props["elastic2d"])
        else:
            el["damping"] = f6(props["damping"])
        ET.SubElement(fc, "elasticity", el)
        ca = {"selfcollide": "none", "margin": f6(props["margin"]), "friction": f"{f6(props['friction'])} 0.005 0.0001"}
        if props.get("solref"):
            ca["solref"] = f6(props["solref"])
        ET.SubElement(fc, "contact", ca)
        stats.setdefault("soft", []).append({"handle": name, "kind": f.kind, "type": "grid", "dim": g["dim"],
                                             "count": g["count"], "radius_m": props["radius"],
                                             "margin_m": props["margin"]})
        return {"emitted": f"flexcomp grid dim {g['dim']}"}
    import trimesh  # noqa: PLC0415 — MuJoCo venv

    mesh = trimesh.Trimesh(_transform(f.surface_vertices, o.pos, o.quat), f.surface_faces, process=False)
    rest = None
    if f.points is not None and f.elements is not None and len(f.elements):
        rest = (_transform(f.points, o.pos, o.quat), np.asarray(f.elements, int))
    ok = _emit_soft(world, name, mesh, props, stats, rest=rest, rgba=rgba)
    return {"emitted": "mujoco_scene._emit_soft" if ok else "FAILED (no well-conditioned flex)"}


def emit_mjcf(room: RoomModel, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    has_flex = any(o.part.flexes for o in room.objects)
    root = ET.Element("mujoco", model=room.name)
    ET.SubElement(root, "compiler", angle="degree", autolimits="true")
    integ = room.physics.get("integrator") or ("discrete" if has_flex else "implicitfast")
    ET.SubElement(root, "option", timestep=f6(room.physics.get("timestep", TIMESTEP)), integrator=integ)
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1440")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    used: set = {"floor"}
    sh = room.shell
    fl = sh.get("floor", {"z": 0.0})
    if fl is not None:
        hs = fl.get("size", [20.0, 20.0])
        ET.SubElement(world, "geom", name="shell/floor", type="plane", pos=f6([0, 0, fl.get("z", 0.0)]),
                      size=f6([hs[0], hs[1], 0.1]), material="floor",
                      friction=_friction(fl.get("phys", "stone_ceramic")) or "1 0.005 0.0001")
    for wdef in sh.get("walls", []):
        used.add("wall")
        ET.SubElement(world, "geom", name=f"shell/{wdef['name']}", type="box", pos=f6(wdef["center"]),
                      size=f6(np.asarray(wdef["size"], float) / 2), quat=f6(qz(float(wdef.get("yaw_deg", 0.0)))),
                      material="wall")
    objects, links, stats = [], {}, {}
    for o in room.objects:
        src = {"args": o.part.sources.get("args", {})}
        if o.part.root is not None:
            _emit_body(world, o.part.root, o.id, used, src, o.free, root_pos=o.pos, root_quat=o.quat)
        flex_out = [_emit_flex(world, o, f, used, room.materials, stats) for f in o.part.flexes]
        summ = o.part.summary()
        objects.append({"id": o.id, "part": o.part.kind, "body": o.id if o.part.root is not None else None,
                        "free": o.free, "pos": [round(v, 6) for v in o.pos], "yaw_deg": o.yaw_deg,
                        "settled_pose_used": o.settled, "stage1_id": o.stage1_id, "args": o.part.args,
                        "summary": summ, "flex": flex_out,
                        "flex_props": [{k: v for k, v in f.props.items() if k != "flags"} | {"flags": f.props.get("flags")}
                                       for f in o.part.flexes],
                        "sources": src, "notes": o.part.notes})
        links[o.id] = o.stage1_id
    for li in room.lights:
        attrs = {k: (f6(v) if not isinstance(v, str) else v) for k, v in li.items() if k in LIGHT_KEYS}
        attrs["name"] = f"light/{li['name']}"
        att = li.get("attach")
        parent = world
        if att:
            oid, sname = att.split("/", 1)
            hit = [el for el in world.iter("body")
                   if (el.get("name") == oid or el.get("name", "").startswith(oid + "/"))
                   and any(s.get("name") == f"{el.get('name')}/{sname}" for s in el.findall("site"))]
            if not hit:
                raise ValueError(f"light {li['name']}: site {att!r} not found")
            parent = hit[0]
            site = [s for s in parent.findall("site") if s.get("name") == f"{parent.get('name')}/{sname}"][0]
            attrs.setdefault("pos", site.get("pos"))
        ET.SubElement(parent, "light", attrs)
    for c in room.cameras:
        ET.SubElement(world, "camera", _camera_attrs(c))
    for name in sorted(used):
        rgba, o = _material_rgba(name, room.materials)
        a = {"name": name, "rgba": rgba}
        for k in ("specular", "shininess", "reflectance"):
            if k in o:
                a[k] = f6(o[k])
        ET.SubElement(asset, "material", a)
    ET.indent(root, space=" ")
    xml = ET.tostring(root, encoding="unicode") + "\n"
    (out / "scene.xml").write_text(xml)
    (out / "objects.json").write_text(json.dumps({"objects": objects, "stats": stats}, indent=1, sort_keys=True,
                                                 default=_json_default) + "\n")
    (out / "links.json").write_text(json.dumps(links, indent=1, sort_keys=True) + "\n")
    return {"scene": str(out / "scene.xml"), "objects": str(out / "objects.json"), "links": str(out / "links.json"),
            "sha256": hashlib.sha256(xml.encode()).hexdigest(), "stats": stats}


def _json_default(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return str(v)


CAMERA_SCHEMAS = ("twin.measure.cameras/2",)


def _camera_attrs(c: dict) -> dict:
    """One camera row of twin/measure cameras.json /2 (format = twin/look/cameras.py docstring): frame, width, height,
    pose {"c2w": 4x4, "convention": opengl|arkit|mujoco|opencv} or {"pos", "quat", "convention": "mujoco"}, intrinsics
    {fx, fy, cx, cy} (pixels of width x height) or "fovy". -> MJCF <camera>, exact pinhole as twin/measure documents it
    (measure/cameras.py "mujoco": resolution = sensorsize = (W, H), focalpixel = (fx, fy), principalpixel = (W/2 - cx,
    H/2 - cy), sign measured in MuJoCo 4.0.1). Positions are taken as world coordinates of scene.xml."""
    p = c["pose"]
    conv = str(p.get("convention", "mujoco")).lower()
    if "c2w" in p:
        T = np.asarray(p["c2w"], float).reshape(4, 4)
        R, t = T[:3, :3].copy(), T[:3, 3]
        if conv == "opencv":
            R = R @ np.diag([1.0, -1.0, -1.0])
        elif conv not in ("opengl", "arkit", "mujoco"):
            raise ValueError(f"camera {c.get('frame')}: unknown convention {conv!r}")
    else:
        if conv != "mujoco":
            raise ValueError(f"camera {c.get('frame')}: pos/quat pose must use convention 'mujoco'")
        R, t = qmat(np.asarray(p["quat"], float) / np.linalg.norm(p["quat"])), np.asarray(p["pos"], float)
    a = {"name": f"cam/{c['frame']}", "pos": f6(t), "xyaxes": f6(np.concatenate([R[:, 0], R[:, 1]]))}
    k = c.get("intrinsics") or {}
    W, H = int(c["width"]), int(c["height"])
    if all(k.get(x) is not None for x in ("fx", "fy", "cx", "cy")):
        a.update(resolution=f6([W, H]), sensorsize=f6([W, H]), focalpixel=f6([k["fx"], k["fy"]]),
                 principalpixel=f6([W / 2 - float(k["cx"]), H / 2 - float(k["cy"])]))
    elif c.get("fovy") is not None:
        a.update(fovy=f6(c["fovy"]), resolution=f6([W, H]))
    else:
        raise ValueError(f"camera {c.get('frame')}: neither intrinsics fx/fy/cx/cy nor fovy (no default field of view)")
    return a


def write_scene(params, out_dir, extra_parts: dict | None = None) -> dict:
    return emit_mjcf(build_room(params, extra_parts), out_dir)
