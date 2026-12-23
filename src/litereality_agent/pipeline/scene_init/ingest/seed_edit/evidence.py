"""seed_edit evidence only. Computation, no model calls.

Points of frame-A depth that no seed box and no shell plane explains, clustered into regions.

Frame: everything is in the layout SHELL's Z-up world (same as layout_shell.json):
- pcd_A = the A copy's pointcloud.pcd from frame_split mode `a` (owner of pcd_A), read with
  `Scan.pcd_blender`; TEMP fallback `Scan.unproject_depth` (see `pcd_a`). Blender Z-up = ARKIT_TO_Z_UP.
- seed boxes = `layout.adapter.object_from_entry` (the pkl's ARKit centre/bbox/unity yaw put through
  the layout's own change of basis, so the yaw sign cannot drift from what layout uses).
- walls / floor_z / ceiling_z = `layout.adapter.shell_from_scene_data`.
Order: voxel first, then removal: same result as the reverse up to voxel boundaries,
~50x fewer point-in-box tests. "n_points" are 2 cm voxels, not raw depth pixels.
Read-only: never writes objects.pkl (write.py does).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# Every value here is arbitrary unless noted; one dict so the output records exactly what ran.
DEFAULT_PARAMS: dict[str, Any] = {
    "min_conf": 1,              # ARKit confidence >= 1
    "voxel_m": 0.02,  # lower bound; voxel used = max(voxel_m, pcd_A's own voxel)
    "box_dilate_m": 0.05,  # δ, seed box dilation
    # measured shell bands. Per RoomPlan plane: signed residual r (+ = into the
    # room) of points OUTSIDE every dilated seed box. Iterative sigma-clipping: window starts at
    # ±plane_window_m; mode = centre of the fullest histogram bin (bin <= voxel used), spread =
    # mad_scale * median|r - mode| over the window; window -> (window ∩ mode ± band_k*spread); stop when both
    # edges move < clip_tol_m or after clip_max_iter. Remove r inside the final window (= band).
    # spread > misfit_spread_m -> logged "plane misfit" (RoomPlan vs depth disagree), band used anyway.
    # Fewer window points than the DBSCAN min_samples -> plane skipped and logged.
    "plane_window_m": 0.5,
    "band_k": 3.0,
    "mad_scale": 1.4826,        # MAD -> sigma for a normal distribution (constant)
    "clip_tol_m": 0.005,
    "clip_max_iter": 5,
    "misfit_spread_m": 0.10,  # logging only, never caps a band
    # DBSCAN relative to the voxel used: eps = dbscan_eps_vox * voxel;
    # min_samples = ceil(n0 * (eps/voxel)^2 / (e0/v0)^2) with (n0, e0, v0) = dbscan_ref = 30 points at
    # eps 0.10 m on 2 cm voxels: the same share of a fully covered surface disc
    # (pi*(eps/voxel)^2 points) at every voxel. eps_vox 2.5 -> ceil(30 * 6.25 / 25) = 8 at any voxel.
    "dbscan_eps_vox": 2.5,
    "dbscan_ref": [30, 0.10, 0.02],
    "min_long_side_m": 0.5,  # scope: OBB longest side, "large object"
    "overlap_grid": 8,  # samples per OBB axis for the overlap fraction (computation resolution)
}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pcd_sha256(raw: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(raw, dtype=np.float32).tobytes()).hexdigest()


def source_key(objects_sha: str, pcd_sha: str, params: dict) -> str:
    """Idempotency key: objects.pkl sha256 + pcd_A hash + params."""
    blob = json.dumps({"objects": objects_sha, "pcd_A": pcd_sha, "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


FRAME_SETS = ("A", "ALL")  # ALL = a copy of every captured frame


def _frames_json(scan_dir: Path) -> dict | None:
    """frame_split's record, kept OUTSIDE the copy: <parent>/<scan>__frames/frames_<SET>.json for a copy named <scan>__<SET>.
    SET A = frame_split's A copy; SET ALL = a copy of every captured frame (its manifest lists them, no B segment).
    Any other name -> None."""
    base, sep, fset = scan_dir.name.rpartition("__")
    if not sep or not base or fset not in FRAME_SETS:
        return None
    path = scan_dir.parent / (base + "__frames") / f"frames_{fset}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def pcd_a(scan_dir: str | Path, min_conf: int = 1) -> tuple[np.ndarray, dict]:
    """pcd_A in the Z-up world + where it came from.

    Owner of pcd_A = frame_split mode `a`: the A copy's pointcloud.pcd fused from A frames only, its
    sha256 recorded in frames_A.json. Read it with `Scan.pcd_blender` (ARKit -> Z-up). A pointcloud.pcd
    under any other mode (keep = full trajectory, which would leak held-out frames) is never read.
    TEMP fallback: unproject every frame in `scan_dir` with `Scan.unproject_depth` (depth K = RGB K
    scaled to the depth map, 1/7.5; conf >= min_conf).
    """
    from litereality_agent.evidence_kit.read_scan import Scan

    scan_dir = Path(scan_dir)
    scan = Scan(str(scan_dir))
    rec = _frames_json(scan_dir) or {}
    mode = (rec.get("params") or {}).get("pcd_mode")
    pcd_file = scan_dir / "pointcloud.pcd"
    if mode == "a":
        if not pcd_file.is_file():
            raise FileNotFoundError(f"pcd_mode a but no {pcd_file}")
        file_sha = sha256_file(pcd_file)
        # expected key: frames_A.json["pcd_A"]["sha256"]
        recorded = (rec.get("pcd_A") or {}).get("sha256")
        if recorded is not None and recorded != file_sha:
            raise ValueError(f"{pcd_file} sha256 {file_sha[:12]} != frames_A.json {recorded[:12]}")
        pts = scan.pcd_blender().astype(np.float32)
        return pts, {"source": "frame_split mode a pointcloud.pcd", "sha256": file_sha,
                     "recorded_sha256": recorded, "pcd_mode": mode,
                     "voxel_m": (rec.get("pcd_A") or {}).get("voxel_m")}
    # TEMP fallback (see docstring)
    ids = scan.indices()
    if not ids:
        raise FileNotFoundError(f"no frame_*.json in {scan_dir}")
    pts = np.concatenate([scan.unproject_depth(i, min_conf=min_conf) for i in ids], axis=0)
    pts = pts.astype(np.float32)
    return pts, {"source": "TEMP unproject_depth (frame_split mode a not available)",
                 "sha256": pcd_sha256(pts), "recorded_sha256": None, "pcd_mode": mode,
                 "n_frames": len(ids)}


def voxel_down(pts: np.ndarray, voxel: float) -> np.ndarray:
    """Voxel centroids, sorted by voxel key (deterministic order for DBSCAN)."""
    k = np.floor(pts / voxel).astype(np.int64)
    k -= k.min(axis=0)
    dims = k.max(axis=0) + 1
    key = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 3), dtype=np.float64)
    for a in range(3):
        out[:, a] = np.bincount(inv, weights=pts[:, a], minlength=len(cnt)) / cnt
    return out


def seed_boxes(entries: list[dict]) -> dict[str, dict]:
    from litereality_agent.pipeline.scene_init.layout.adapter import object_from_entry

    boxes = {}
    for e in entries:
        name = e.get("object_type") or e.get("mesh_id")
        if name:
            boxes[name] = object_from_entry({**e, "object_type": name})
    return boxes


def _local(pts: np.ndarray, box: dict) -> np.ndarray:
    c = np.asarray(box["center"], dtype=np.float64)
    y = math.radians(box["yaw"])
    d = pts - c
    return np.stack([d[:, 0] * math.cos(y) + d[:, 1] * math.sin(y),
                     -d[:, 0] * math.sin(y) + d[:, 1] * math.cos(y), d[:, 2]], axis=1)


def in_box(pts: np.ndarray, box: dict, pad: float = 0.0) -> np.ndarray:
    half = np.asarray(box["size"], dtype=np.float64) / 2.0 + pad
    return np.all(np.abs(_local(pts, box)) <= half, axis=1)


def box_gap(pts: np.ndarray, box: dict) -> float:
    """Smallest distance from any of `pts` to the (undilated) box; 0 if a point is inside."""
    half = np.asarray(box["size"], dtype=np.float64) / 2.0
    out = np.maximum(np.abs(_local(pts, box)) - half, 0.0)
    return float(np.sqrt((out ** 2).sum(axis=1)).min())


def floor_mask(xy: np.ndarray, shell: dict) -> np.ndarray | None:
    """Points over the RoomPlan floor plate (layout shell triangles); None if the shell declined the plate."""
    v = np.asarray(shell["floor"]["verts"], float)
    if not len(v):
        return None
    xy = np.atleast_2d(xy)
    out = np.zeros(len(xy), dtype=bool)
    for f in shell["floor"]["faces"]:
        a, b, c = v[f[0], :2], v[f[1], :2], v[f[2], :2]
        d = [(q[0] - o[0]) * (xy[:, 1] - o[1]) - (q[1] - o[1]) * (xy[:, 0] - o[0])
             for o, q in ((a, b), (b, c), (c, a))]
        out |= ((d[0] >= 0) & (d[1] >= 0) & (d[2] >= 0)) | ((d[0] <= 0) & (d[1] <= 0) & (d[2] <= 0))
    return out


def footprint(pts: np.ndarray, shell: dict) -> tuple[np.ndarray, str]:
    """In scope = over the floor plate and strictly between RoomPlan floor and ceiling. Points
    beyond walls (doors, windows, glass) are out of scope. No plate -> wall-endpoint bounds (logged)."""
    inside = floor_mask(pts[:, :2], shell)
    how = "floor plate"
    if inside is None:
        ends = np.array([p for w in shell["walls"].values() for p in (w["start"], w["end"])], float)
        inside = np.all((pts[:, :2] >= ends.min(axis=0)) & (pts[:, :2] <= ends.max(axis=0)), axis=1)
        how = "wall-endpoint bounds (LR-A declined the floor plate)"
    z = pts[:, 2]
    return inside & (z > shell["floor_z"]) & (z < shell["ceiling_z"]), how


def derived(p: dict, pcd_info: dict) -> dict:
    """Voxel actually used and the DBSCAN values derived from it (formula in DEFAULT_PARAMS)."""
    v = max(float(p["voxel_m"]), float(pcd_info.get("voxel_m") or 0.0))
    eps = p["dbscan_eps_vox"] * v
    n0, e0, v0 = p["dbscan_ref"]
    return {"voxel_m": v, "dbscan_eps_m": round(eps, 6),
            "dbscan_min_samples": int(math.ceil(n0 * (eps / v) ** 2 / (e0 / v0) ** 2 - 1e-9))}


def _plane_band(r: np.ndarray, p: dict, d: dict) -> dict:
    """Iterative sigma-clipped dominant peak (mode) and MAD spread of signed residuals r."""
    lo, hi = -p["plane_window_m"], p["plane_window_m"]
    out: dict[str, Any] = {"n_window": int(((r >= lo) & (r <= hi)).sum())}
    if out["n_window"] < d["dbscan_min_samples"]:
        return {**out, "skipped": "too few points"}
    fit = None
    for it in range(p["clip_max_iter"]):
        w = r[(r >= lo) & (r <= hi)]
        if len(w) < d["dbscan_min_samples"]:
            out["stopped"] = "too few points in the clipped window"
            break
        hist, edges = np.histogram(w, bins=max(1, int(math.ceil((hi - lo) / d["voxel_m"]))),
                                   range=(lo, hi))
        i = int(np.argmax(hist))
        mode = float((edges[i] + edges[i + 1]) / 2)
        spread = float(p["mad_scale"] * np.median(np.abs(w - mode)))
        # shrink only (to mode ± 3·spread): the window never grows past the
        # previous one, so a plane without a clear peak keeps the ±plane_window_m start window
        nlo, nhi = max(lo, mode - p["band_k"] * spread), min(hi, mode + p["band_k"] * spread)
        moved = max(abs(nlo - lo), abs(nhi - hi))
        lo, hi, fit = nlo, nhi, (mode, spread, it + 1)
        if moved < p["clip_tol_m"]:
            break
    if fit is None:
        return {**out, "skipped": out.get("stopped", "no fit")}
    mode, spread, iters = fit
    out.update({"mode": round(mode, 4), "spread": round(spread, 4), "band": [round(lo, 4), round(hi, 4)],
                "iters": iters, "n_band": int(((r >= lo) & (r <= hi)).sum())})
    if spread > p["misfit_spread_m"]:
        out["plane_misfit"] = True
    return out


def _wall_frames(shell: dict, p: dict) -> dict:
    """Per wall: start, unit direction, length, interior normal (side where midpoint + window*n is
    over the floor plate; plate missing/ambiguous -> side facing the wall-endpoint centroid)."""
    ends = np.array([q for w in shell["walls"].values() for q in (w["start"], w["end"])], float)
    out = {}
    for name, w in shell["walls"].items():
        a, b = np.asarray(w["start"], float), np.asarray(w["end"], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            continue
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        mid = (a + b) / 2
        side = floor_mask(np.array([mid + p["plane_window_m"] * n, mid - p["plane_window_m"] * n]), shell)
        if side is not None and side[0] != side[1]:
            n = n if side[0] else -n
        elif (ends.mean(axis=0) - mid) @ n < 0:
            n = -n
        out[name] = (a, u, L, n)
    return out


def _residuals(pts: np.ndarray, shell: dict, frames: dict) -> dict:
    """Signed residual (+ = into the room) and domain mask per plane."""
    z = pts[:, 2]
    res = {"floor": (z - shell["floor_z"], np.ones(len(pts), bool)),
           "ceiling": (shell["ceiling_z"] - z, np.ones(len(pts), bool))}
    for name, (a, u, L, n) in frames.items():
        rel = pts[:, :2] - a
        t = rel @ u
        res[name] = (rel @ n, (t >= 0) & (t <= L))
    return res


def measure_shell(pts: np.ndarray, shell: dict, p: dict, d: dict, free: np.ndarray) -> dict:
    """Measured band per RoomPlan plane, from `free` points only (outside every dilated seed box).
    Floor first; ceiling; then walls on points between the measured floor and ceiling bands
    (so floor/ceiling points near a wall do not widen it)."""
    frames = _wall_frames(shell, p)
    res = _residuals(pts, shell, frames)
    over = floor_mask(pts[:, :2], shell)
    over = np.ones(len(pts), bool) if over is None else over
    bands = {}
    for name in ("floor", "ceiling"):
        r, _ = res[name]
        bands[name] = _plane_band(r[over & free], p, d)
    lo_ok = _outside_band(res["floor"][0], bands["floor"])
    hi_ok = _outside_band(res["ceiling"][0], bands["ceiling"])
    for name in frames:
        r, dom = res[name]
        bands[name] = _plane_band(r[dom & lo_ok & hi_ok & free], p, d)
    return bands


def _outside_band(r: np.ndarray, band: dict) -> np.ndarray:
    """r beyond the band's interior edge (skipped plane -> r > 0)."""
    edge = band["band"][1] if "band" in band else 0.0
    return r > edge


def shell_mask(pts: np.ndarray, shell: dict, bands: dict, p: dict) -> np.ndarray:
    """True = explained by a measured plane band (|r - mode| <= band_k * spread within its domain)."""
    res = _residuals(pts, shell, _wall_frames(shell, p))
    hit = np.zeros(len(pts), dtype=bool)
    for name, (r, dom) in res.items():
        b = bands.get(name, {})
        if "band" in b:
            hit |= dom & (r >= b["band"][0]) & (r <= b["band"][1])
    return hit


def _cross2(a, b) -> float:
    """z of the 2D cross product (numpy 2 rejects 2-vectors in cross)."""
    return float(a[0] * b[1] - a[1] * b[0])


def _hull(xy: np.ndarray) -> np.ndarray:
    """2D convex hull (Andrew's monotone chain)."""
    p = np.unique(np.round(xy, 4), axis=0)
    if len(p) < 3:
        return p

    def half(seq):
        h: list = []
        for q in seq:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def yaw_obb(pts: np.ndarray) -> dict:
    """Gravity-aligned OBB: min-area footprint rectangle over hull-edge angles, z from min/max.
    size = [along, across, height], along = the longer horizontal side, yaw in [0, 180)."""
    hull = _hull(pts[:, :2])
    angles = [0.0]
    if len(hull) >= 3:
        e = np.roll(hull, -1, axis=0) - hull
        angles = list(np.arctan2(e[:, 1], e[:, 0]))
    best = None
    for a in angles:
        c, s = math.cos(a), math.sin(a)
        u = hull[:, 0] * c + hull[:, 1] * s
        v = -hull[:, 0] * s + hull[:, 1] * c
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best[0] - 1e-12:
            best = (area, a, u.min(), u.max(), v.min(), v.max())
    _, a, u0, u1, v0, v1 = best
    su, sv = u1 - u0, v1 - v0
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    cx, cy = cu * math.cos(a) - cv * math.sin(a), cu * math.sin(a) + cv * math.cos(a)
    if sv > su:                                   # make "along" the long side
        a, su, sv = a + math.pi / 2, sv, su
    yaw = math.degrees(a) % 180.0
    z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
    return {"center": [cx, cy, (z0 + z1) / 2], "size": [su, sv, z1 - z0], "yaw": yaw}


def overlap_frac(obb: dict, boxes: dict, g: int) -> float:
    """Fraction of the region OBB's volume inside any (undilated) seed box, by a g^3 cell-centre grid."""
    t = (np.arange(g) + 0.5) / g - 0.5
    lu, lv, lz = np.meshgrid(*(t * s for s in obb["size"]), indexing="ij")
    y = math.radians(obb["yaw"])
    c = np.asarray(obb["center"])
    pts = np.stack([c[0] + lu.ravel() * math.cos(y) - lv.ravel() * math.sin(y),
                    c[1] + lu.ravel() * math.sin(y) + lv.ravel() * math.cos(y),
                    c[2] + lz.ravel()], axis=1)
    inside = np.zeros(len(pts), dtype=bool)
    for b in boxes.values():
        inside |= in_box(pts, b)
    return float(inside.mean())


def to_arkit(obb: dict) -> dict:
    """Z-up OBB -> objects.pkl fields (inverse of adapter._world_matrix for a yaw-only box):
    position [x, z, -y], bbox [w, h, d], rotation = unity yaw deg. Checked by a round trip."""
    (x, y, z), (w, d, h) = obb["center"], obb["size"]
    return {"position": [x, z, -y], "bbox": [w, h, d], "rotation": obb["yaw"]}


def measure(raw: np.ndarray, pcd_info: dict, scene_data_dir: str | Path, objects_pkl: str | Path,
            params: dict | None = None) -> dict:
    """Voxelised pcd_A + layout shell + seed boxes + measured plane bands + derived DBSCAN values
    (bands and derived values go into params / source_key)."""
    import pickle

    from litereality_agent.pipeline.scene_init.layout.adapter import shell_from_scene_data

    p = {**DEFAULT_PARAMS, **(params or {})}
    d = derived(p, pcd_info)
    pts = voxel_down(raw, d["voxel_m"])
    shell = shell_from_scene_data(scene_data_dir)
    boxes = seed_boxes(pickle.load(open(objects_pkl, "rb")))
    in_seed = np.zeros(len(pts), dtype=bool)
    for b in boxes.values():
        in_seed |= in_box(pts, b, p["box_dilate_m"])
    return {"pts": pts, "shell": shell, "boxes": boxes, "in_seed": in_seed, "derived": d,
            "bands": measure_shell(pts, shell, p, d, ~in_seed)}


def compute(raw: np.ndarray, pcd_info: dict, scan_dir: str | Path, scene_data_dir: str | Path,
            objects_pkl: str | Path, params: dict | None = None, measured: dict | None = None) -> dict:
    """Regions of frame-A points (`raw`, `pcd_info` = pcd_a(...)) unexplained by seed boxes and shell.
    The caller owns source_key (it also covers the ranking params and the measured bands)."""
    import open3d as o3d

    p = {**DEFAULT_PARAMS, **(params or {})}
    m = measured or measure(raw, pcd_info, scene_data_dir, objects_pkl, p)
    pts, shell, bands, boxes, d = m["pts"], m["shell"], m["bands"], m["boxes"], m["derived"]
    obj_sha = sha256_file(objects_pkl)

    n_vox = len(pts)
    in_room, room_rule = footprint(pts, shell)
    in_shell = shell_mask(pts, shell, bands, p) & in_room
    in_seed = m["in_seed"] & in_room & ~in_shell
    # floor first: nothing at floor height goes to DBSCAN (cut = measured floor band top)
    fb = bands["floor"]
    cut = shell["floor_z"] + (fb["band"][1] if "band" in fb else 0.0)
    left = in_room & ~in_shell & ~in_seed
    low = left & (pts[:, 2] <= cut)
    rest = pts[left & ~low]

    labels = np.full(len(rest), -1)
    if len(rest):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rest))
        labels = np.asarray(cloud.cluster_dbscan(eps=d["dbscan_eps_m"],
                                                 min_points=d["dbscan_min_samples"]))
    n_clusters = int(labels.max() + 1) if len(labels) else 0

    regions, small = [], 0
    for lab in range(n_clusters):
        q = rest[labels == lab]
        obb = yaw_obb(q)
        if max(obb["size"]) < p["min_long_side_m"]:
            small += 1
            continue
        gaps = {n: box_gap(q, b) for n, b in boxes.items()}
        near = min(gaps, key=gaps.get) if gaps else None
        over = floor_mask(np.asarray(obb["center"][:2]), shell)
        regions.append({
            "n_points": int(len(q)),
            "center": [round(v, 4) for v in obb["center"]],
            "size": [round(v, 4) for v in obb["size"]],
            "yaw": round(obb["yaw"], 2),
            "z_range": [round(float(q[:, 2].min()), 4), round(float(q[:, 2].max()), 4)],
            "z_above_floor": [round(float(q[:, 2].min()) - shell["floor_z"], 4),
                              round(float(q[:, 2].max()) - shell["floor_z"], 4)],
            "nearest_seed": {"name": near, "gap_m": round(gaps[near], 4) if near else None},
            "overlap_frac": round(overlap_frac(obb, boxes, p["overlap_grid"]), 4),
            "inside_floor": None if over is None else bool(over[0]),
            "arkit": {k: ([round(v, 4) for v in val] if isinstance(val, list) else round(val, 2))
                      for k, val in to_arkit(obb).items()},
            "_points": q,                             # stripped before writing
        })
    regions.sort(key=lambda r: (-r["n_points"], r["center"]))
    for i, r in enumerate(regions):
        r["id"] = f"R{i:03d}"

    return {
        "params": p,
        "frame": "layout SHELL Z-up world (x, y horizontal, z up); size = [along yaw, across, height]",
        "inputs": {"scan_dir": str(scan_dir), "pcd_A": pcd_info,
                   "objects_pkl": str(objects_pkl), "objects_sha256": obj_sha,
                   "n_pcd_A_points": int(len(raw)),
                   # walls/floor enter the key through the measured bands
                   "walls_sha256": sha256_file(Path(scene_data_dir) / "walls.pkl"),
                   "floor_sha256": (sha256_file(Path(scene_data_dir) / "floor.pkl")
                                    if (Path(scene_data_dir) / "floor.pkl").is_file() else None)},
        "seed_boxes": sorted(boxes),
        "room_rule": room_rule,
        "measured_bands": bands,
        "derived": d,
        "plane_misfit": sorted(k for k, b in bands.items() if b.get("plane_misfit")),
        "plane_skipped": sorted(k for k, b in bands.items() if "skipped" in b),
        "floor_cut_z": round(cut, 4),
        "counts": {"voxels": n_vox, "out_of_room": int((~in_room).sum()),
                   "in_shell_bands": int(in_shell.sum()), "in_seed_boxes": int(in_seed.sum()),
                   "floor_height_left": int(low.sum()), "unexplained": int(len(rest)),
                   "dbscan_noise": int((labels < 0).sum()), "clusters": n_clusters,
                   "clusters_below_size": small, "regions": len(regions)},
        "floor_z": shell["floor_z"], "ceiling_z": shell["ceiling_z"],
        "regions": regions,
        # for the CLI's plot, not written: in-room points that no shell band explains
        "_shell": shell, "_boxes": boxes, "_voxels": pts[in_room & ~in_shell],
    }
