"""S4 entry: run(request, work_dir) -> dict.
op "colliders": {"visual_xml": scene whose object geoms are visual only, "objects": [{"body", "parts": [{"geom":
visual geom name, "functional": bool[, "decorative": bool, "sites": [[name, lo, hi]]]}]}]} -> {"scene_xml": the same
scene with collision geoms added to the same bodies, "report": path of collider_report.json}.
Collision geoms: contype = conaffinity = 1, group 3, named <visual geom name>_c<i> (so a handle's colliders keep
"handle" in their name), mass 0 when the body already has mass. Visual geoms, bodies, joints and names are untouched.
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collider as C  # noqa: E402


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_quat(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def _prim_mesh(gtype, size, mj):
    """Triangle mesh of a primitive visual geom in its own frame (only to derive its collider)."""
    T = mj.mjtGeom
    if gtype == int(T.mjGEOM_BOX):
        V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * size[:3]
    elif gtype in (int(T.mjGEOM_SPHERE), int(T.mjGEOM_ELLIPSOID)):
        r = size[:3] if gtype == int(T.mjGEOM_ELLIPSOID) else np.full(3, size[0])
        u, v = np.meshgrid(np.linspace(0, np.pi, 13), np.linspace(0, 2 * np.pi, 24, endpoint=False), indexing="ij")
        V = np.c_[(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()] * r
    elif gtype in (int(T.mjGEOM_CYLINDER), int(T.mjGEOM_CAPSULE)):
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[np.cos(a) * size[0], np.sin(a) * size[0]]
        V = np.r_[np.c_[ring, np.full(24, -size[1])], np.c_[ring, np.full(24, size[1])]]
        if gtype == int(T.mjGEOM_CAPSULE):
            V = np.r_[V, [[0, 0, -size[1] - size[0]], [0, 0, size[1] + size[0]]]]
    else:
        raise ValueError(f"visual geom type {gtype} has no collider rule")
    h = C.hull_of(V)
    return h["vertices"], h["faces"]


def _geom_mesh(m, g, mj):
    if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
        i = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[i]), int(m.mesh_vertnum[i])
        fa, fn = int(m.mesh_faceadr[i]), int(m.mesh_facenum[i])
        return m.mesh_vert[va:va + vn].astype(float), m.mesh_face[fa:fa + fn].astype(int)
    return _prim_mesh(int(m.geom_type[g]), m.geom_size[g].astype(float), mj)


def run(request, work_dir):
    import mujoco as mj
    if request.get("op") != "colliders":
        raise ValueError(f"unknown op {request.get('op')!r}")
    src = Path(request["visual_xml"])
    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = mj.MjModel.from_xml_path(str(src))
    tree = ET.parse(src)
    root = tree.getroot()
    bodies = {b.get("name"): b for b in root.iter("body")}
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    comp = root.find("compiler")                            # relative asset paths must keep working from work_dir
    if comp is None:
        comp = ET.Element("compiler")
        root.insert(0, comp)
    for key in ("meshdir", "texturedir", "assetdir"):
        if comp.get(key) and not Path(comp.get(key)).is_absolute():
            comp.set(key, str((src.parent / comp.get(key)).resolve()))
    if not any(comp.get(k) for k in ("meshdir", "assetdir")):
        comp.set("meshdir", str(src.parent.resolve()))
    if not any(comp.get(k) for k in ("texturedir", "assetdir")):
        comp.set("texturedir", str(src.parent.resolve()))
    report = {"objects": {}}
    for obj in request["objects"]:
        bname = obj["body"]
        rep_o = report["objects"].setdefault(bname, {})
        for part in obj["parts"]:
            gname = part["geom"]
            g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, gname)
            if g < 0:
                raise KeyError(f"visual geom '{gname}' not in the scene")
            b = int(m.geom_bodyid[g])
            body_el = bodies.get(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b))
            if body_el is None:
                raise KeyError(f"geom '{gname}': its body has no name in the XML")
            V, F = _geom_mesh(m, g, mj)
            sites = [(s[0], s[1], s[2]) for s in part.get("sites", [])]
            geoms, rep = C.build_part(V, F, bool(part.get("functional")), bool(part.get("decorative")), sites)
            rep_o[gname] = rep
            R, p = _quat_mat(m.geom_quat[g]), m.geom_pos[g].astype(float)
            massless = float(m.body_mass[b]) > 1e-9
            for i, cg in enumerate(geoms):
                cname = f"{gname}_c{i}"
                attr = {"name": cname, "contype": "1", "conaffinity": "1", "group": "3", "rgba": "0 1 0 0.3"}
                if massless:
                    attr["mass"] = "0"
                if cg["type"] == "box":
                    attr.update(type="box", size=C._f(cg["half"]), pos=C._f(p + R @ cg["center"]),
                                quat=C._f(_mat_quat(R @ cg["R"])))
                else:
                    Vb = cg["vertices"] @ R.T + p               # hull in the body frame
                    f = out / f"{cname}.obj"
                    f.write_text("".join(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in Vb) +
                                 "".join(f"f {a + 1} {b2 + 1} {c + 1}\n" for a, b2, c in cg["faces"]), encoding="utf-8")
                    ET.SubElement(asset, "mesh", {"name": cname, "file": str(f.resolve())})
                    attr.update(type="mesh", mesh=cname, pos="0 0 0", quat="1 0 0 0")
                ET.SubElement(body_el, "geom", attr)
    scene = out / "scene_colliders.xml"
    tree.write(scene, encoding="unicode")
    mj.MjModel.from_xml_path(str(scene))                    # must compile; an error here is this draw's FAIL
    rp = out / "collider_report.json"
    rp.write_text(json.dumps(report, sort_keys=True, indent=1, default=C._js) + "\n", encoding="utf-8")
    return {"scene_xml": str(scene), "report": str(rp),
            "n_collision_geoms": int(sum(r.get("n_geoms", 0) for o in report["objects"].values() for r in o.values())),
            "all_parts_pass": bool(all(r.get("pass") for o in report["objects"].values() for r in o.values()))}
