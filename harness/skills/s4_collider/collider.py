"""harness/skills/s4_collider/collider.py - S4 collider simplification.

visual mesh + parts -> collider set + report. Two failures it must prevent: a collision set of too many small
pieces (slow simulation) and a handle whose loop is filled in. Target lines T1-T8 below; the CoACD rule is the one of
room_ops/export/mujoco_scene.py (6 % convex tolerance, bbox diagonal < 0.30 m -> one hull, 45 s timeout -> hull).
Per part, by code:
  decorative part                         -> no collider                       (T4: 0 colliders on decoration)
  thinnest extent < 1 cm, not functional  -> no collider                       (T4: 0 colliders < 1 cm)
  box-like (fills >= 92 % of its oriented box and stays within 10 mm of it) -> one box primitive
  small (diagonal < 0.30 m) or convex within 6 % -> one convex hull
  else convex decomposition (CoACD), <= 8 parts, <= 24 only for large concave furniture (diagonal >= 1 m)
then the checks decide: T6 shape (p95 collider <-> visual <= 10 mm both ways), M3 topology (Betti numbers of the
voxelised collider = those of the voxelised visual mesh: a handle loop must stay a loop), T5 open sites the caller
declares (>= 2 cm^3 of declared-open space filled = blocked). A one-hull / box result that fails T6 or topology is
replaced by a decomposition once; what still fails is REPORTED as failed (never hidden).
A collider is a collision shape, not a drawn prop: box primitives here do not break the rule "no primitives as props".
NOT measured here (whole-room or robot lines, run by S3 or a robot test): T1 speed, T2 options, T3 contact load,
T7 Panda pinch / hook. T8 rest is offered for one object alone (rest_check).
0 model calls; numpy + scipy + trimesh (+ coacd for decomposition, + mujoco for rest_check).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CONVEX_TOL = 0.06            # same value as room_ops/export/mujoco_scene.py
MIN_DECOMP_DIAGONAL = 0.30   # same value as room_ops/export/mujoco_scene.py
DECOMP_TIMEOUT = 45.0        # same value as room_ops/export/mujoco_scene.py
MAX_PARTS, MAX_PARTS_LARGE, LARGE_DIAGONAL = 8, 24, 1.0     # T4 (LARGE_DIAGONAL [arbitrary])
MIN_THICK = 0.01             # T4
BOX_FILL = 0.92              # [arbitrary]
DEV_P95 = 0.010              # T6
SITE_FILL_M3 = 2e-6          # T5 (2 cm^3)
HULL_DIRS = 256              # [arbitrary]
PITCH, MAX_GRID = 0.005, 128  # voxel pitch (a 5 mm probe); grid capped -> pitch grows on large parts (reported)


# ---------------------------------------------------------------- geometry helpers
def hull_of(points, dirs=None):
    from scipy.spatial import ConvexHull
    P = np.asarray(points, float)
    nd = int(dirs or HULL_DIRS)                             # vertex cap of this hull (detail budget: fewer for low ranks)
    if len(P) > 4 * nd:                              # a collider hull keeps <= nd vertices: the points
        k = np.arange(nd) + 0.5                      # extreme along a Fibonacci sphere of directions (a hull of
        ph, th = np.arccos(1 - 2 * k / nd), np.pi * (1 + 5 ** 0.5) * k   # a dense mesh has 10^4 facets: slow
        D = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]  # to test and to simulate)
        idx = np.unique(np.concatenate([np.argmax(P[a:a + 200000] @ D.T, axis=0) + a for a in range(0, len(P), 200000)]))
        best = P[idx]
        best = best[np.unique(np.argmax(best @ D.T, axis=0))]
        P = best
    h = ConvexHull(P)
    idx = np.unique(h.simplices)
    remap = -np.ones(len(P), int)
    remap[idx] = np.arange(len(idx))
    V, F = P[idx], remap[h.simplices]
    c = V.mean(0)                                           # orient faces outward
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, V[F[:, 0]] - c) < 0
    F[flip] = F[flip][:, ::-1]
    return {"type": "mesh", "vertices": V, "faces": F, "eq": h.equations, "volume": float(h.volume)}


def box_geom(center, half, R):
    return {"type": "box", "center": np.asarray(center, float), "half": np.asarray(half, float), "R": np.asarray(R, float)}


def inside(g, P):
    P = np.asarray(P, float)
    if g["type"] == "box":
        L = (P - g["center"]) @ g["R"]
        return (np.abs(L) <= g["half"] + 1e-9).all(1)
    eq, out = g["eq"], np.empty(len(P), bool)
    step = max(1000, int(4e6 // max(1, len(eq))))           # points x facets kept under ~32 MB per block (a hull of
    for a in range(0, len(P), step):                        # a dense mesh has thousands of facets: the unchunked
        out[a:a + step] = (P[a:a + step] @ eq[:, :3].T + eq[:, 3] <= 1e-9).all(1)   # product was 8 G -> OOM kill)
    return out


def geom_mesh(g):
    """(V, F) of a collider geom (box -> its 12 triangles)."""
    if g["type"] == "mesh":
        return g["vertices"], g["faces"]
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * g["half"]
    V = s @ g["R"].T + g["center"]
    h = hull_of(V)
    return h["vertices"], h["faces"]


def sample_surface(V, F, spacing, cap=120000, seed=0):
    V, F = np.asarray(V, float), np.asarray(F, int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = int(min(cap, max(2000, area.sum() / spacing ** 2)))
    rng = np.random.default_rng(seed)
    t = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    return a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t])


def cover_surface(V, F, step):
    """Deterministic surface points no further apart than `step` (regular barycentric grid per triangle), so the
    voxelised surface has no pinholes (random samples left empty cells -> false through-holes)."""
    V, F = np.asarray(V, float), np.asarray(F, int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    longest = np.maximum.reduce([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)])
    k = np.maximum(1, np.ceil(longest / step).astype(int))
    out = []
    for kk in np.unique(k):
        t = k == kk
        bc = np.array([[1 - (u + v) / kk, u / kk, v / kk] for u in range(kk + 1) for v in range(kk + 1 - u)])
        out.append(np.einsum("sk,tkd->tsd", bc, np.stack([a[t], b[t], c[t]], 1)).reshape(-1, 3))
    return np.concatenate(out)


def oriented_box(V):
    """PCA box of the points -> (center, half, R (columns = axes))."""
    V = np.asarray(V, float)
    c = V.mean(0)
    _, _, vt = np.linalg.svd(np.cov((V - c).T))
    R = vt.T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    L = (V - c) @ R
    lo, hi = L.min(0), L.max(0)
    return c + R @ ((lo + hi) / 2), (hi - lo) / 2, R


# ---------------------------------------------------------------- voxels + Betti numbers (M3)
def grid_for(V, pitch=PITCH, pad=2):
    lo, hi = np.asarray(V).min(0), np.asarray(V).max(0)
    pitch = max(pitch, float((hi - lo).max()) / MAX_GRID)
    n = np.ceil((hi - lo) / pitch).astype(int) + 2 * pad
    return {"lo": lo - pad * pitch, "pitch": pitch, "n": n}


def voxel_centres(grid):
    ax = [grid["lo"][i] + (np.arange(grid["n"][i]) + 0.5) * grid["pitch"] for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    return np.c_[X.ravel(), Y.ravel(), Z.ravel()]


def voxelise_visual(V, F, grid):
    """Solid occupancy of the visual mesh: surface samples -> cells, then enclosed space filled."""
    from scipy import ndimage
    S = cover_surface(V, F, grid["pitch"] / 2.0)
    ijk = np.clip(((S - grid["lo"]) / grid["pitch"]).astype(int), 0, grid["n"] - 1)
    occ = np.zeros(grid["n"], bool)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return ndimage.binary_fill_holes(occ)


def voxelise_colliders(geoms, grid):
    occ = np.zeros(int(np.prod(grid["n"])), bool)
    C = voxel_centres(grid)
    for g in geoms:
        gv, _ = geom_mesh(g)
        box = ((C >= gv.min(0) - grid["pitch"]) & (C <= gv.max(0) + grid["pitch"])).all(1)
        idx = np.nonzero(box)[0]
        occ[idx[inside(g, C[idx])]] = True
    return occ.reshape(grid["n"])


def betti(occ):
    """Betti numbers (b0, b1, b2) of a solid voxel set (closed cubes): b0 = pieces, b1 = through-holes (a handle
    loop = 1), b2 = sealed inner voids. b1 = b0 + b2 - Euler characteristic of the cubical complex."""
    from scipy import ndimage
    o = np.pad(np.asarray(occ, bool), 1)
    b0 = ndimage.label(o, structure=np.ones((3, 3, 3)))[1]
    b2 = ndimage.label(~o)[1] - 1
    def any_shift(shifts):
        out = np.zeros(tuple(s - 1 for s in o.shape), bool)
        for dx, dy, dz in shifts:
            out |= o[dx:o.shape[0] - 1 + dx, dy:o.shape[1] - 1 + dy, dz:o.shape[2] - 1 + dz]
        return out
    cubes = int(o.sum())
    faces = sum(int((np.diff(o.astype(np.int8), axis=a) != 0).sum() + (o.take(range(1, o.shape[a]), a) & o.take(range(o.shape[a] - 1), a)).sum())
                for a in range(3))
    edges = 0
    for a in range(3):                                      # edges along axis a: shared by 4 cubes in the other 2 axes
        b, c = [x for x in range(3) if x != a]
        m = np.moveaxis(o, (a, b, c), (0, 1, 2))
        edges += int((m[:, :-1, :-1] | m[:, 1:, :-1] | m[:, :-1, 1:] | m[:, 1:, 1:]).sum())
    verts = int(any_shift([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]).sum())
    chi = verts - edges + faces - cubes
    return int(b0), int(b0 + b2 - chi), int(b2)


# ---------------------------------------------------------------- checks
def deviation(V, F, geoms, spacing=0.004):
    """T6: p95 distance visual -> collider surface and collider (outer surface) -> visual, metres."""
    from scipy.spatial import cKDTree
    A = sample_surface(V, F, spacing)
    B = []
    for i, g in enumerate(geoms):
        gv, gf = geom_mesh(g)
        s = sample_surface(gv, gf, spacing, seed=i + 1)
        keep = np.ones(len(s), bool)
        for j, o in enumerate(geoms):                       # drop samples buried inside another collider
            if j != i:
                keep &= ~inside({**o, "half": o["half"] - 1e-4} if o["type"] == "box" else
                                {**o, "eq": o["eq"] + np.array([0, 0, 0, 1e-4])}, s)
        B.append(s[keep])
    B = np.concatenate(B) if B else np.zeros((0, 3))
    if not len(B):
        return {"vis_to_col_p95": math.inf, "col_to_vis_p95": math.inf}
    return {"vis_to_col_p95": float(np.percentile(cKDTree(B).query(A)[0], 95)),
            "col_to_vis_p95": float(np.percentile(cKDTree(A).query(B)[0], 95))}


def open_sites(vis_occ, col_occ, grid, sites):
    """T5: per declared open site (name, lo, hi in the mesh frame): volume of space that is open in the visual mesh
    but filled by the collider. blocked = >= 2 cm^3."""
    C = voxel_centres(grid).reshape(tuple(grid["n"]) + (3,))
    out = []
    for name, lo, hi in sites:
        box = ((C >= np.asarray(lo, float)) & (C <= np.asarray(hi, float))).all(-1)
        vol = float((box & col_occ & ~vis_occ).sum()) * grid["pitch"] ** 3
        out.append({"site": name, "filled_m3": vol, "blocked": bool(vol >= SITE_FILL_M3)})
    return out


# ---------------------------------------------------------------- build
def decompose(V, F, max_parts, timeout=DECOMP_TIMEOUT, hull_dirs=None):
    """Convex decomposition in a child interpreter (coacd_worker.py) with a timeout -> (hull geoms | None, note)."""
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.npz", Path(td) / "out.npz"
        np.savez(fin, V=np.asarray(V, float), F=np.asarray(F, np.int32))
        try:
            p = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "coacd_worker.py"), str(fin),
                                str(fout), str(int(max_parts))], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, f"decomposition timeout {timeout:g} s"
        if p.returncode != 0 or not fout.exists():
            return None, f"decomposition failed: {(p.stderr or '').strip().splitlines()[-1:] or p.returncode}"
        d = np.load(fout)
        pts = [d[k] for k in sorted(d.files, key=lambda k: int(k[1:]))]
    geoms = [hull_of(x, hull_dirs) for x in pts if len(x) >= 4]
    return (geoms[:max_parts], f"coacd {len(geoms)} parts") if geoms else (None, "decomposition returned no part")


def _check(V, F, geoms, sites, grid, vis_occ, vis_betti):
    col_occ = voxelise_colliders(geoms, grid)
    rep = {"n_geoms": len(geoms), **deviation(V, F, geoms), "betti_collider": list(betti(col_occ)),
           "betti_visual": list(vis_betti), "sites": open_sites(vis_occ, col_occ, grid, sites)}
    rep["T6_shape"] = bool(max(rep["vis_to_col_p95"], rep["col_to_vis_p95"]) <= DEV_P95)
    rep["M3_topology"] = bool(rep["betti_collider"][:2] == rep["betti_visual"][:2])     # pieces + through-holes
    rep["T5_sites"] = bool(not any(s["blocked"] for s in rep["sites"]))
    return rep


def build_part(V, F, functional=False, decorative=False, sites=(), allow_decomp=True, timeout=DECOMP_TIMEOUT,
               max_parts=None, hull_dirs=None):
    """One rigid part -> (geoms, report). V, F = the visual mesh of the part in its body frame (metres).
    max_parts / hull_dirs = the detail budget of the object's interaction rank (harness/kinds/candidates.DETAIL):
    at most that many convex pieces (1 = one box or one hull, no decomposition) and that many
    vertices per hull; None = this skill's own limits. A cap is written into the report ("rank_cap")."""
    V, F = np.asarray(V, float), np.asarray(F, int)
    ext = V.max(0) - V.min(0)
    diag = float(np.linalg.norm(ext))
    rep = {"diagonal_m": diag, "functional": functional, "decorative": decorative, "tries": []}
    if decorative:
        return [], {**rep, "rule": "decorative: no collider", "n_geoms": 0, "pass": True}
    c, half, R = oriented_box(V)
    if 2 * half.min() < MIN_THICK and not functional:
        return [], {**rep, "rule": f"thinner than {MIN_THICK} m and not functional: no collider", "n_geoms": 0, "pass": True}
    grid = grid_for(V)
    vis_occ = voxelise_visual(V, F, grid)
    vb = betti(vis_occ)
    vol = float(vis_occ.sum()) * grid["pitch"] ** 3
    hull = hull_of(V, hull_dirs)
    rep.update(pitch_m=grid["pitch"], visual_volume_m3=vol, hull_volume_m3=hull["volume"])
    limit = MAX_PARTS_LARGE if diag >= LARGE_DIAGONAL else MAX_PARTS
    if max_parts is not None or hull_dirs is not None:
        rep["rank_cap"] = {"max_parts": max_parts, "hull_dirs": hull_dirs, "skill_limit": limit}
    if max_parts is not None:
        limit = max(1, min(limit, int(max_parts)))
        allow_decomp = allow_decomp and limit > 1
    cands = []
    if vol >= BOX_FILL * float(np.prod(2 * half)):
        cands.append(("box", [box_geom(c, half, R)]))
    if diag < MIN_DECOMP_DIAGONAL or abs(hull["volume"] - vol) <= CONVEX_TOL * hull["volume"]:
        cands.append(("hull", [hull]))
    cands.append(("decomp", None))
    if not any(n == "hull" for n, _ in cands):
        cands.append(("hull", [hull]))                      # last resort when decomposition is unavailable
    best = None
    for name, geoms in cands:
        note = name
        if name == "decomp":
            if not allow_decomp:
                rep["tries"].append({"rule": "decomp", "skipped": "allow_decomp False"})
                continue
            geoms, note = decompose(V, F, limit, timeout, hull_dirs)
            if geoms is None:
                rep["tries"].append({"rule": "decomp", "failed": note})
                continue
        r = _check(V, F, geoms, sites, grid, vis_occ, vb)
        r["rule"], r["pass"] = note, bool(r["T6_shape"] and r["M3_topology"] and r["T5_sites"] and r["n_geoms"] <= limit)
        rep["tries"].append({k: r[k] for k in ("rule", "n_geoms", "vis_to_col_p95", "col_to_vis_p95", "betti_collider",
                                                "T6_shape", "M3_topology", "T5_sites", "pass")})
        score = (r["pass"], r["M3_topology"] and r["T5_sites"], -max(r["vis_to_col_p95"], r["col_to_vis_p95"]))
        if best is None or score > best[0]:
            best = (score, geoms, r)
        if r["pass"]:
            break
    _, geoms, r = best
    return geoms, {**rep, **r, "T4_count": bool(len(geoms) <= limit), "count_limit": limit}


def build_object(parts, out_dir, object_id="object", allow_decomp=True, max_parts=None, hull_dirs=None):
    """parts = [{"name", "vertices", "faces", "functional"?, "decorative"?, "sites"?: [(name, lo, hi)]}] ->
    writes <out>/colliders.json (the collider set), <out>/<part>_c<i>.obj (hulls), <out>/colliders.xml (MJCF
    <asset> + <geom> lines per part, class "collision"), <out>/collider_report.json. Returns the report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cset, report, assets, lines = {"object": object_id, "parts": []}, {"object": object_id, "parts": {}}, [], []
    for p in parts:
        geoms, rep = build_part(p["vertices"], p["faces"], p.get("functional", False), p.get("decorative", False),
                                p.get("sites", ()), allow_decomp, max_parts=max_parts, hull_dirs=hull_dirs)
        rows = []
        for i, g in enumerate(geoms):
            gname = f"{object_id}_{p['name']}_c{i}"
            if g["type"] == "box":
                from scipy.spatial.transform import Rotation
                qx, qy, qz, qw = Rotation.from_matrix(g["R"]).as_quat()
                rows.append({"name": gname, "type": "box", "pos": g["center"].tolist(), "size": g["half"].tolist(),
                             "quat": [float(qw), float(qx), float(qy), float(qz)]})
                lines.append((p["name"], f'<geom name="{gname}" class="collision" type="box" pos="{_f(g["center"])}" '
                                         f'size="{_f(g["half"])}" quat="{_f([qw, qx, qy, qz])}"/>'))
            else:
                f = out / f"{gname}.obj"
                f.write_text("".join(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in g["vertices"]) +
                             "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in g["faces"]), encoding="utf-8")
                rows.append({"name": gname, "type": "mesh", "file": f.name})
                assets.append(f'<mesh name="{gname}" file="{f.name}"/>')
                lines.append((p["name"], f'<geom name="{gname}" class="collision" type="mesh" mesh="{gname}"/>'))
        cset["parts"].append({"name": p["name"], "geoms": rows})
        report["parts"][p["name"]] = rep
    report["n_geoms"] = sum(len(p["geoms"]) for p in cset["parts"])
    report["pass"] = bool(all(r["pass"] for r in report["parts"].values()))
    report["not_measured_here"] = ["T1 speed", "T2 options", "T3 contact load", "T7 robot pinch / hook"]
    (out / "colliders.json").write_text(json.dumps(cset, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    (out / "collider_report.json").write_text(json.dumps(report, sort_keys=True, indent=1, default=_js) + "\n", encoding="utf-8")
    xml = ["<!-- S4 collider set: paste <asset> lines into <asset>, each part's geoms into that part's <body>; "
           'needs <default class="collision"><geom group="3" rgba="0 1 0 0.3"/></default> and the visual geoms '
           'set contype="0" conaffinity="0" -->', "<asset>"] + assets + ["</asset>"]
    for part in [p["name"] for p in parts]:
        xml += [f"<!-- part {part} -->"] + [ln for pn, ln in lines if pn == part]
    (out / "colliders.xml").write_text("\n".join(xml) + "\n", encoding="utf-8")
    return report


def _f(v):
    return " ".join(f"{float(x):.6f}" for x in v)


def _js(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.bool_):
        return bool(v)
    raise TypeError(type(v))


def rest_check(out_dir, mass=1.0, t_end=2.0):
    """T8 for one object alone: its collider set as one free body dropped 1 cm onto a plane; at rest (< 1 cm/s,
    < 0.1 rad/s) within 2 s? -> {"rest", "t_rest_s", "contacts", "max_speed"}."""
    import mujoco
    out = Path(out_dir)
    cset = json.loads((out / "colliders.json").read_text())
    assets, geoms, zmin = [], [], math.inf
    for p in cset["parts"]:
        for g in p["geoms"]:
            if g["type"] == "box":
                geoms.append(f'<geom type="box" pos="{_f(g["pos"])}" size="{_f(g["size"])}" quat="{_f(g["quat"])}"/>')
                zmin = min(zmin, g["pos"][2] - float(np.linalg.norm(g["size"])))
            else:
                assets.append(f'<mesh name="{g["name"]}" file="{(out / g["file"]).as_posix()}"/>')
                geoms.append(f'<geom type="mesh" mesh="{g["name"]}"/>')
                V = np.array([ln.split()[1:] for ln in (out / g["file"]).read_text().splitlines() if ln.startswith("v ")], float)
                zmin = min(zmin, float(V[:, 2].min()))
    if not geoms:
        return {"rest": True, "t_rest_s": 0.0, "contacts": 0, "max_speed": 0.0, "note": "no collider"}
    gm = f'<geom mass="{mass / len(geoms):.6f}" '
    xml = (f'<mujoco><option timestep="0.002"/><asset>{"".join(assets)}</asset><worldbody><geom type="plane" size="5 5 .1"/>'
           f'<body pos="0 0 {0.01 - zmin:.5f}"><freejoint/>{"".join(g.replace("<geom ", gm, 1) for g in geoms)}</body>'
           f'</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    t_rest, calm = None, None
    for _ in range(int(t_end / m.opt.timestep)):
        mujoco.mj_step(m, d)
        still = np.abs(d.qvel[:3]).max() < 0.01 and np.abs(d.qvel[3:]).max() < 0.1
        calm = (d.time if calm is None else calm) if still else None
        if still and t_rest is None and d.time - calm >= 0.5:
            t_rest = float(calm)
    return {"rest": t_rest is not None, "t_rest_s": t_rest, "contacts": int(d.ncon), "max_speed": float(np.abs(d.qvel[:3]).max())}


def state_patch(object_id, out_dir, evidence_id=None):
    """Patch for store.apply_patch(room, "builder", ...): objects[].collider {set_ref, report_id} (readers:
    build_mjcf, S4)."""
    out = Path(out_dir)
    return [{"path": ["objects", object_id, "collider"],
             "value": {"set_ref": str(out / "colliders.json"), "report_id": evidence_id or str(out / "collider_report.json")}}]
