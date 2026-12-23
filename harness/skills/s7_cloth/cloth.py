"""harness/skills/s7_cloth/cloth.py - S7 cloth.

support + scan drape points -> ONE FLAT RECTANGULAR flex sheet (size, place, friction, bending), released flat above
its support and settled by MuJoCo: real cloth is a rectangle, so no shell is made from
scan depth points. Same recipe values as twin/parts/library.py soft_drape (the part owner); size = top extent +
measured hang per edge; dropped from just above the support. Known FAILs, not solved: rest (stacked bedding creeps
1-2 mm/s at 15 s), pulling the middle sheet out of a stack.
The kind "cloth" is NOT chosen here: this builds the cloth variant; S3 tests it against the photo.
0 model calls; mujoco (4.x flexcomp) + numpy + scipy.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

G = 9.81
# recipe tested on a layered bed
RADIUS, MARGIN = 0.008, 0.005            # collision radius + margin = the bed setting with 0 pass-through
YOUNG, POISSON, THICK = 3e4, 0.2, 0.0015
DAMP = 2.0                               # elasticity (bending) damping. The first recipe used 0.002 + post-compile air damping; air
#                                          cannot be written in MJCF (MuJoCo refuses joint damping on flex vertices),
#                                          and with 0.002 alone a pinned strip / a draped sheet swings for good
#                                          (0.2 m/s at 6-8 s). 2.0: strip at rest in 3 s with the SAME static shape,
#                                          sheet 0.03 m/s at 6 s (air: 0.06). [POST-HOC: chosen after the first
#                                          version failed its own rest test]
AIR = 1.0                                # N s / m^3: per-vertex linear damping = AIR x sheet area / n vertices
MU_SHEET = 0.6
SPACING = 0.10                           # cloth grid 10 cm unless a test needs finer
DROP = 0.05                              # release height above the support top
AREAL_DEFAULT = 0.25                     # kg / m^2 [prior] when no mass is given -> provenance prior_estimated
REST_V, REST_WIN = 0.01, 1.0             # rest = every vertex < 1 cm/s for 1 s (testlib rest.speed)
PEN = 0.005                              # a vertex deeper than 5 mm inside a support box = pass-through


# ---------------------------------------------------------------- size / place from the scan
def size_from_drape(points, top_center, top_half, top_z, yaw=0.0, floor_z=0.0, band=0.06, zbin=0.02):
    """size = support top extent + measured hang on each edge; centre = top centre shifted by half the
    hang difference per axis. points (n,3) = scan points of the cloth in the room frame; the support top is a
    rectangle (centre xy, half sizes, height top_z, yaw). hang per edge = how far below top_z the cloth points within
    `band` outside that edge reach (5th percentile of z, capped at the floor); fewer than 20 points -> 0, marked
    'unseen' (the value is then an estimate). -> {"w", "d", "center", "yaw", "hang": {edge: {...}}, "estimated"}"""
    P = np.asarray(points, float)
    c, s = math.cos(-yaw), math.sin(-yaw)
    L = (P[:, :2] - np.asarray(top_center, float)) @ np.array([[c, -s], [s, c]]).T
    hx, hy = float(top_half[0]), float(top_half[1])
    hang, est = {}, False
    for e, ax, sign, h, ho in (("+x", 0, 1, hx, hy), ("-x", 0, -1, hx, hy), ("+y", 1, 1, hy, hx), ("-y", 1, -1, hy, hx)):
        out = sign * L[:, ax] - h
        sel = (out > -0.01) & (out < band) & (np.abs(L[:, 1 - ax]) < ho) & (P[:, 2] < top_z - zbin)
        if sel.sum() < 20:
            hang[e] = {"hang_m": 0.0, "n": int(sel.sum()), "state": "unseen"}
            est = True
            continue
        low = float(np.percentile(P[sel, 2], 5))
        hang[e] = {"hang_m": round(min(top_z - low, top_z - floor_z), 4), "n": int(sel.sum()), "state": "measured",
                   "reaches_floor": bool(low <= floor_z + 0.05)}
    w = 2 * hx + hang["+x"]["hang_m"] + hang["-x"]["hang_m"]
    d = 2 * hy + hang["+y"]["hang_m"] + hang["-y"]["hang_m"]
    off = np.array([(hang["+x"]["hang_m"] - hang["-x"]["hang_m"]) / 2, (hang["+y"]["hang_m"] - hang["-y"]["hang_m"]) / 2])
    cy, sy = math.cos(yaw), math.sin(yaw)
    centre = np.asarray(top_center, float) + np.array([[cy, -sy], [sy, cy]]) @ off
    return {"w": round(w, 4), "d": round(d, 4), "center": [round(float(v), 4) for v in centre], "yaw": yaw,
            "hang": hang, "estimated": est}


# ---------------------------------------------------------------- bending
def bend_from_length(bending_length_m, areal_kg_m2, thickness=THICK, poisson=POISSON):
    """Peirce: bending length c = (D / w)^(1/3), D = flexural rigidity per unit width (N m), w = areal weight
    (N / m^2); plate: D = E t^3 / (12 (1 - nu^2)). -> Young modulus (Pa) for the given drawn thickness."""
    D = (bending_length_m ** 3) * areal_kg_m2 * G
    return 12.0 * (1 - poisson ** 2) * D / thickness ** 3


def bending_length(young, areal_kg_m2, thickness=THICK, poisson=POISSON):
    return (young * thickness ** 3 / (12 * (1 - poisson ** 2)) / (areal_kg_m2 * G)) ** (1 / 3)


# ---------------------------------------------------------------- MJCF
def sheet_fragment(name, w, d, pos, yaw=0.0, mass=None, friction=MU_SHEET, young=YOUNG, thickness=THICK,
                   poisson=POISSON, damping=DAMP, spacing=SPACING, radius=RADIUS, margin=MARGIN,
                   rgba="0.8 0.8 0.85 1", pins=()):
    """-> (flexcomp XML string, meta). pos = sheet centre (x, y, z) in the room frame, laid flat. meta is what the
    state / the air sidecar need: n vertices, mass, areal mass, provenance of each value."""
    nx, ny = max(2, int(round(w / spacing)) + 1), max(2, int(round(d / spacing)) + 1)
    prov = {"mass": "measured" if mass is not None else "prior_estimated"}
    sp_min = min(w / (nx - 1), d / (ny - 1))
    if 2 * (radius + margin) >= sp_min:                             # MuJoCo: spacing must exceed the contact size
        radius, margin = min(radius, 0.25 * sp_min), min(margin, 0.2 * sp_min)
    mass = AREAL_DEFAULT * w * d if mass is None else float(mass)
    q = f' quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"' if yaw else ""
    pin = f'<pin id="{" ".join(str(int(i)) for i in pins)}"/>' if len(pins) else ""
    xml = (f'<flexcomp name="{name}" type="grid" dim="2" count="{nx} {ny} 1" '
           f'spacing="{w / (nx - 1):.6f} {d / (ny - 1):.6f} 0.05" radius="{radius}" mass="{mass:.6g}" '
           f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}"{q} rgba="{rgba}">{pin}<edge equality="true"/>'
           f'<elasticity young="{young:g}" poisson="{poisson}" thickness="{thickness}" damping="{damping}" elastic2d="bend"/>'
           f'<contact condim="3" margin="{margin}" selfcollide="none" friction="{friction} 0.005 0.0001"/></flexcomp>')
    meta = {"name": name, "w": w, "d": d, "count": [nx, ny], "n_vert": nx * ny, "mass_kg": mass,
            "areal_kg_m2": mass / (w * d), "friction": friction, "young_Pa": young, "thickness_m": thickness,
            "bending_length_m": bending_length(young, mass / (w * d), thickness, poisson),
            "air_coeff": AIR, "air_per_vertex": AIR * w * d / (nx * ny), "radius": radius, "margin": margin,
            "provenance": prov}
    return xml, meta


def add_to_scene(scene_xml, fragment, timestep=None):
    """Insert the flexcomp into <worldbody> of a scene MJCF string -> new MJCF string."""
    root = ET.fromstring(scene_xml)
    root.find("worldbody").append(ET.fromstring(fragment))
    if timestep:
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("timestep", str(timestep))
    return ET.tostring(root, encoding="unicode")


def write_variant(out_dir, scene_xml, fragment, meta):
    """Write <out>/scene_cloth.xml + <out>/<name>.cloth.json (the air sidecar; reader: load_model here, which S3 /
    build_mjcf call instead of MjModel.from_xml_path - per-vertex air damping is not expressible in flexcomp XML)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene_cloth.xml").write_text(add_to_scene(scene_xml, fragment), encoding="utf-8")
    (out / f"{meta['name']}.cloth.json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return str(out / "scene_cloth.xml")


def flex_index(m, name):
    import mujoco
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
    if f < 0:
        raise KeyError(f"flex '{name}' not in the model")
    a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
    dofs = []
    for k in range(n):
        b = int(m.flex_vertbodyid[a + k])
        dofs.append(int(m.jnt_dofadr[int(m.body_jntadr[b])]) if int(m.body_jntnum[b]) == 3 else -1)   # -1 = pinned
    dim = int(m.flex_dim[f]); en = int(m.flex_elemnum[f]); ea = int(m.flex_elemdataadr[f])
    return {"id": f, "adr": a, "n": n, "dof": np.array(dofs),
            "faces": m.flex_elem[ea:ea + (dim + 1) * en].reshape(-1, dim + 1).copy()}


def apply_air(m, name, air_per_vertex):
    """Air damping: linear damping on the 3 dofs of every free vertex (kills the long swing)."""
    fx = flex_index(m, name)
    for dof in fx["dof"]:
        if dof >= 0:
            m.dof_damping[dof:dof + 3] = air_per_vertex
    return fx


def load_model(xml_path):
    """MjModel of a scene written by write_variant, with every *.cloth.json sidecar next to it applied."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    for side in sorted(Path(xml_path).parent.glob("*.cloth.json")):
        meta = json.loads(side.read_text())
        apply_air(m, meta["name"], meta["air_per_vertex"])
    return m


# ---------------------------------------------------------------- settle + measures (tools for S3 and the tests)
def _sdf_boxes(P, boxes):
    out = np.full(len(P), np.inf)
    for c, h in boxes:
        q = np.abs(P - np.asarray(c, float)) - np.asarray(h, float)
        out = np.minimum(out, np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0))
    return out


def settle(m, name, t_end=8.0, boxes=(), floor_z=None, threads=4, every=10):
    """Step the model and measure the sheet. boxes = [(centre, half sizes)] of axis-aligned static supports for the
    pass-through count. -> {"max_speed_last_1s_mps", "rest", "t_rest_s", "pass_through_n", "below_floor_n", "verts",
    "faces", "nan"}; rest = the testlib rest.speed line (every vertex < 1 cm/s for the last 1 s). A FAIL is returned
    as measured (creep of stacked bedding is a known FAIL)."""
    import mujoco
    d = mujoco.MjData(m)
    if threads > 1:
        mujoco.mju_threadpool(d, threads)
    fx = flex_index(m, name)
    dof = fx["dof"][fx["dof"] >= 0]
    n = int(round(t_end / m.opt.timestep))
    tr_t, tr_v, calm_since, t_rest = [], [], None, None
    for i in range(n):
        mujoco.mj_step(m, d)
        if i % every == 0:
            v = float(np.sqrt(d.qvel[dof] ** 2 + d.qvel[dof + 1] ** 2 + d.qvel[dof + 2] ** 2).max()) if len(dof) else 0.0
            tr_t.append(d.time); tr_v.append(v)
            if not np.isfinite(v):
                break
            if v < REST_V:
                calm_since = d.time if calm_since is None else calm_since
                if t_rest is None and d.time - calm_since >= REST_WIN:
                    t_rest = d.time
            else:
                calm_since = None
    V = d.flexvert_xpos[fx["adr"]:fx["adr"] + fx["n"]].copy()
    tr_t, tr_v = np.array(tr_t), np.array(tr_v)
    last = tr_v[tr_t >= tr_t[-1] - REST_WIN]
    vlast = float(last.max()) if np.isfinite(last).all() else float("inf")
    sd = _sdf_boxes(V, boxes) if len(boxes) else np.full(len(V), np.inf)
    return {"max_speed_last_1s_mps": vlast, "rest": bool(vlast < REST_V), "t_rest_s": t_rest,
            "pass_through_n": int((sd < -PEN).sum()),
            "below_floor_n": int((V[:, 2] < floor_z - PEN).sum()) if floor_z is not None else 0,
            "verts": V, "faces": fx["faces"], "nan": bool(not np.isfinite(V).all()), "t_end": float(d.time)}


def surface_samples(V, T, k=4):
    bc = np.array([[1 - u / k - v / k, u / k, v / k] for u in range(k + 1) for v in range(k + 1 - u)])
    return np.einsum("sk,tkd->tsd", bc, V[T]).reshape(-1, 3)


def compare_to_scan(V, T, scan_points):
    """mean distance scan -> settled sheet and sheet -> scan (m)."""
    from scipy.spatial import cKDTree
    S = surface_samples(np.asarray(V, float), np.asarray(T, int))
    P = np.asarray(scan_points, float)
    return {"scan_to_sheet_m": float(cKDTree(S).query(P)[0].mean()), "sheet_to_scan_m": float(cKDTree(P).query(S)[0].mean())}


# ---------------------------------------------------------------- closed-form fixtures
def cantilever_xml(length, width, young, areal_kg_m2, thickness=THICK, poisson=POISSON, spacing=0.02, damping=0.02):
    """Peirce cantilever fixture: a strip clamped along one short edge (2 pinned rows), free length `length`, under
    gravity. Not a room part. Answer: the chord angle theta of the tip satisfies c = L (cos(theta/2) / (8 tan theta))^(1/3)."""
    nx, ny = int(round(length / spacing)) + 2, max(2, int(round(width / spacing)) + 1)
    L = (nx - 1) * spacing
    pins = [i * ny + j for i in (0, 1) for j in range(ny)]          # grid index order: x outer, y inner
    frag, meta = sheet_fragment("strip", L, width, (L / 2 - spacing, 0, 1.0), mass=areal_kg_m2 * L * width,
                                young=young, thickness=thickness, poisson=poisson, damping=damping, spacing=spacing,
                                radius=0.002, margin=0.0, pins=pins)
    xml = (f'<mujoco model="s7_cantilever"><option timestep="0.001" integrator="discrete"/>'
           f'<worldbody>{frag}</worldbody></mujoco>')
    return xml, {"free_length_m": length, "pins": pins, **meta}


def peirce_angle(bending_length_m, length):
    """Chord angle (rad, below horizontal) of a cantilever of free length L and bending length c (Peirce 1930),
    by bisection of c^3 = L^3 cos(theta/2) / (8 tan theta)."""
    lo, hi = 1e-6, math.pi / 2 - 1e-6
    f = lambda th: length ** 3 * math.cos(th / 2) / (8 * math.tan(th)) - bending_length_m ** 3   # noqa: E731
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def cantilever_measure(xml, meta, t_end=6.0):
    """Run the fixture -> {"theta_rad", "bending_length_m" (Peirce inverse of the measured angle), "max_speed"}."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    apply_air(m, "strip", 0.5 * meta["air_per_vertex"])
    r = settle(m, "strip", t_end=t_end, threads=1)
    V = r["verts"]
    x0 = V[meta["pins"][-1], 0]
    tip = V[V[:, 0] >= V[:, 0].max() - 1e-6].mean(0) if not r["nan"] else np.full(3, np.nan)
    free = V[np.setdiff1d(np.arange(len(V)), meta["pins"])]
    far = free[np.argsort(np.hypot(free[:, 0] - x0, free[:, 2] - 1.0))[-meta["count"][1]:]].mean(0)
    th = math.atan2(1.0 - far[2], far[0] - x0)
    L = meta["free_length_m"]
    c = L * (math.cos(th / 2) / (8 * math.tan(th))) ** (1 / 3) if 0 < th < math.pi / 2 else float("nan")
    return {"theta_rad": th, "bending_length_m": c, "max_speed_last_1s_mps": r["max_speed_last_1s_mps"], "tip": tip.tolist()}


# ---------------------------------------------------------------- state
def state_patch(object_id, meta, evidence_id=None):
    """Patch for store.apply_patch(room, "physics", ...): the cloth VARIANT of the object - kind cloth with
    kind_status candidate (S3 sets chosen_by_test), physics values with provenance."""
    def val(v, p):
        r = {"v": float(v), "provenance": p}
        if evidence_id:
            r["evidence_id"] = evidence_id
        return r
    phys = {"mass": val(meta["mass_kg"], meta["provenance"]["mass"]),
            "friction": val(meta["friction"], meta["provenance"].get("friction", "prior_estimated")),
            "bend": val(meta["young_Pa"], meta["provenance"].get("bend", "prior_estimated")),
            "thickness": val(meta["thickness_m"], "prior_estimated")}
    return [{"path": ["objects", object_id, "kind"], "value": "cloth"},
            {"path": ["objects", object_id, "kind_status"], "value": "candidate"},
            {"path": ["objects", object_id, "physics"], "value": phys}]
