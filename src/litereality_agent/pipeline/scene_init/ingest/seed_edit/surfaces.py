"""seed_edit surfaces: desk-top depth measurements on the seed boxes. MEASUREMENT ONLY.

No model calls. objects.pkl is never written.
  add    = empty desk tops no seed box covers
  extent = two-sided desk-top extent per seed table, ends cut where the scanned top stops (L-shaped groups)

"Legacy" below = the project's earlier standalone depth tools; the functions here are copies of them (bodies kept; adaptations to
this pipeline marked `# LR-A:`). RD / RA / AR / MA / MSt in comments = the steps of that older add chain.
Frame: layout SHELL Z-up world (= seed_edit.evidence).
Depth: the frame-A copy only (frames_a: frames_A.json must list exactly the copy's ids, none in a B segment / buffer).

  PYTHONPATH=<clone>/src python -m litereality_agent.pipeline.scene_init.ingest.seed_edit.surfaces \\
      <scan>__A <scene_data_dir> <out_dir> [--objects objects.pre_layout.pkl] [--png P]
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

# ---- legacy parameters, values unchanged (source lines) ----
VOXEL_M = 0.02          # TSDF voxel
SDF_TRUNC_M = 0.08
DEPTH_MAX_M = 5.0
FREE_TOL_M = 0.10       # free / occupied tolerance of query()
F_CV = np.diag([1.0, -1.0, -1.0])   # GL camera -> OpenCV camera
NORMAL_RADIUS_VOX, NORMAL_MAX_NN = 3, 30   # estimate_normals(radius=3 * voxel, max_nn=30)
TT_UP_NZ = 0.9
TT_Z_MIN_ABOVE_FLOOR_M = 0.30
TT_SEARCH_M = 0.30
TT_SLAB_M = 0.03
TT_EDGE_FRAC = 0.5
TT_MIN_PTS = 30
STRIP_ROW_M = VOXEL_M
STRIP_COL_M = 0.05
CAP_Z_FRACS = (0.25, 0.5, 0.75, 0.95)   # (recorded only; free_cap not ported)
TT_PARAMS = {k: globals()[k] for k in ("TT_UP_NZ", "TT_Z_MIN_ABOVE_FLOOR_M", "TT_SEARCH_M", "TT_SLAB_M", "TT_EDGE_FRAC", "TT_MIN_PTS",
                                         "STRIP_ROW_M", "STRIP_COL_M", "CAP_Z_FRACS", "FREE_TOL_M")}
FS_TOL_M = 1e-4
CLUSTER_VOXEL_M = 0.05  # region voxel
CLUSTER_MIN_EXTENT_M = 0.20  # noise size
# Small adds were floating points, hence the judge's missing-cluster keep rule
TOL_REL = 0.05          # tol = TOL_REL x sensor depth
TOL_MIN_M = 0.03        # tol floor
EDGE_OPEN_PX = 1        # binary opening radius on the per-frame mask (silhouette / flying-pixel bands)
CLUSTER_MIN_FRAMES = 2  # a kept voxel is seen in >= 2 frames (single-frame noise out)
PUSH_EPS = 5e-4         # row-gap inset (numeric, not a margin)
FLUSH_Z_TOL = 0.05  # z-interval overlap tolerance of _z_overlap (legacy_drop)
# Used by legacy_drop: True = an add whose slot overlaps an existing box is dropped (False would send it to a VLM same-object
# pair check).
LEGACY_DROP_NO_SLOT_OVERLAP = True
_CANON ={"table": "table", "desk": "table"}  # subset (seed categories are already canonical names)
TOP_SURFACE_CANON = "table"


def _canon_of(cat: str) -> str:
    """reduced: RD.canon (longest-substring over RD.CANON) on the table/desk keys only, else lower-case."""
    p = str(cat or "").lower()
    hits = [(len(k), v) for k, v in _CANON.items() if k in p]
    return max(hits)[1] if hits else p


def is_top_surface(entry: dict) -> bool:
    return _canon_of((entry or {}).get("category")) == TOP_SURFACE_CANON


# ---- frames / cameras / fusion ----
def frames_a(scan_dir) -> list[int]:
    """Ids of the frame-set copy. Its manifest frames_<SET>.json (seed_edit.evidence._frames_json; SET = the copy's name
    suffix: A = frame_split's A copy, ALL = every captured frame) must exist with that set and list exactly the copy's
    ids; no id may lie in a B segment (inclusive) or buffer the manifest names (an ALL manifest names none)."""
    from litereality_agent.evidence_kit.read_scan import Scan

    from .evidence import _frames_json
    rec = _frames_json(Path(scan_dir))
    if not rec:
        raise FileNotFoundError(f"no <scan>__frames/frames_<SET>.json beside {scan_dir} — frame-A copy required (or an all-frame <scan>__ALL "
                                "copy with its manifest)")
    ids = Scan(str(scan_dir)).indices()
    bad = {i for a, b in rec.get("b_segments_frame_ids") or [] for i in range(int(a), int(b) + 1)} | set(rec.get("buffer_frames") or [])
    fset = Path(scan_dir).name.rpartition("__")[2]
    if rec.get("set") != fset or sorted(rec.get("frames") or []) != ids or bad & set(ids):
        raise ValueError(f"{scan_dir}: frame ids are not exactly frames_{fset}.json's {fset} set (B/buffer in copy: {sorted(bad & set(ids))[:5]})")
    return ids


def load_cam(scan, f: int):
    """K = jpg intrinsics, R / C = A2R @ cameraPoseARFrame. LR-A: Scan.pose_blender (C_ARKIT_TO_BLENDER == A2R)."""
    T = scan.pose_blender(f)
    return scan.K(f), T[:3, :3], T[:3, 3]


def cam_depth(scan, f: int, h: int, w: int):
    """(K_depth 3x3, extrinsic 4x4 world->OpenCV cam), half-pixel-centre scaling (LR-A Scan.K_depth scales K
    directly: differs by ~0.43 depth px)."""
    from PIL import Image
    K, R, C = load_cam(scan, f)
    W, H = Image.open(scan.rgb_path(f)).size
    sx, sy = w / W, h / H
    Kd = np.array([[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5],
                   [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]], float)
    E = np.eye(4)
    E[:3, :3] = F_CV @ R.T
    E[:3, 3] = -F_CV @ R.T @ C
    return Kd, E


def masked_depth(scan, f: int) -> np.ndarray:   # (uint16 mm, conf 0 -> 0)
    from PIL import Image
    d = np.array(Image.open(Path(scan.dir) / f"depth_{f:05d}.png")).astype(np.uint16)
    cp = Path(scan.dir) / f"conf_{f:05d}.png"
    if cp.is_file():
        d[np.array(Image.open(cp)) == 0] = 0
    return d


def fuse(scan, ids: list[int], voxel: float = VOXEL_M, trunc: float = SDF_TRUNC_M, dmax: float = DEPTH_MAX_M, log=print):
    """LR-A: frame ids passed in (frames_a), no mesh extracted (unused), frames kept in memory (legacy frames.npz).
    -> P (N,3), normals (N,3), frames {K, E, depth}."""
    import open3d as o3d
    from PIL import Image
    d0 = masked_depth(scan, ids[0]); h, w = d0.shape
    vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=trunc,
                                                       color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    Ks, Es, Ds = [], [], []
    for f in ids:
        d = masked_depth(scan, f)
        Kd, E = cam_depth(scan, f, h, w)
        rgb = np.ascontiguousarray(np.array(Image.open(scan.rgb_path(f)).convert("RGB").resize((w, h), Image.BILINEAR)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(np.ascontiguousarray(d)), depth_scale=1000.0, depth_trunc=dmax,
            convert_rgb_to_intensity=False)
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, Kd[0, 0], Kd[1, 1], Kd[0, 2], Kd[1, 2])
        vol.integrate(rgbd, intr, E)
        Ks.append(Kd); Es.append(E); Ds.append(d)
    pcd = vol.extract_point_cloud()
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS_VOX * voxel, max_nn=NORMAL_MAX_NN))
    log(f"surfaces.fuse: {len(ids)} frames -> {len(pcd.points)} points")
    return np.asarray(pcd.points), np.asarray(pcd.normals), {"K": np.array(Ks), "E": np.array(Es), "depth": np.array(Ds)}


def query(points: np.ndarray, frames: dict, tol: float = FREE_TOL_M) -> dict:
    """LR-A: frames dict instead of frames.npz."""
    Ks, Es, Ds = frames["K"], frames["E"], frames["depth"]
    P = np.c_[points, np.ones(len(points))]
    nf = np.zeros(len(points), int); no = np.zeros(len(points), int)
    h, w = Ds.shape[1:]
    for K, E, D in zip(Ks, Es, Ds):
        pc = P @ E.T
        zc = pc[:, 2]
        ok = zc > 1e-3
        u = np.full(len(points), -1); v = np.full(len(points), -1)
        u[ok] = np.round(K[0, 0] * pc[ok, 0] / zc[ok] + K[0, 2]).astype(int)
        v[ok] = np.round(K[1, 1] * pc[ok, 1] / zc[ok] + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        m = np.zeros(len(points)); m[ok] = D[v[ok], u[ok]] / 1000.0
        ok &= m > 0
        nf += ok & (m - zc >= tol)
        no += ok & (np.abs(m - zc) < tol)
    seen = nf + no
    lab = np.where(seen == 0, "unknown", np.where(nf > no, "free", "occupied"))
    return {"n_free": nf, "n_occ": no, "n_seen": seen, "label": lab}


# ---- tabletop extent (copied; frames_npz -> frames) ----
def _loc(P, o):
    y = np.radians(float(o.get("yaw") or 0.0)); c, s_ = np.cos(y), np.sin(y)
    dx, dy = P[:, 0] - o["center"][0], P[:, 1] - o["center"][1]
    return dx * c + dy * s_, -dx * s_ + dy * c


def _world(o, lx, ly, z):
    y = np.radians(float(o.get("yaw") or 0.0)); c, s_ = np.cos(y), np.sin(y)
    return np.c_[o["center"][0] + lx * c - ly * s_, o["center"][1] + lx * s_ + ly * c, z]


# $LR_SEED_SEEN_SPAN (default off = legacy): "unseen is not evidence". When half of a desk top is outside every frame-A view,
# (1) the x/y swap test compares a half-length slab with a depth extent taken over the whole ±0.3 m search ring (neighbour /
# chair-back points at desk height) and gives up, (2) the depth-cut strip and (3) the kept-rectangle coverage average over the
# unseen half.
# On: (a) the swap test's short-axis extent, the short-axis cut strips and the coverage use only the samples inside the LENGTH
# interval where this top's slab was observed (the in-box slab edges of the longer side = the same `ext` the legacy end test already
# uses for its merged band `span`); (b) no swap verdict when short side + 2 x TT_SEARCH_M < long side (the search ring
# cannot reach the long side along the short axis -> the test cannot be decided). Same samples, no new constant, no names.
SEEN_SPAN_ENV = "LR_SEED_SEEN_SPAN"


def seen_span_on() -> bool:
    v = os.environ.get(SEEN_SPAN_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${SEEN_SPAN_ENV}={v!r} not in ('', '0', '1')")
    return v == "1"


def _span_cols(c: np.ndarray, span) -> np.ndarray:  # LR-A: the legacy sample columns inside span (LR_SEED_SEEN_SPAN)
    m = (c >= span[0]) & (c <= span[1])
    return c[m] if m.any() else np.array([(span[0] + span[1]) / 2])   # span narrower than one column: its middle (as rows below)


def _strip_labels(o, ax: int, lo: float, hi: float, zs, frames: dict, span=None) -> list:
    other = 1 - ax
    L = float(o["size"][other])
    across = np.arange(-L / 2 + STRIP_COL_M / 2, L / 2, STRIP_COL_M)
    if span is not None:  # LR-A LR_SEED_SEEN_SPAN: only the observed interval of the other axis; None = legacy
        across = _span_cols(across, span)
    rows =np.arange(lo + STRIP_ROW_M / 2, hi, STRIP_ROW_M) if hi - lo >= STRIP_ROW_M else np.array([(lo + hi) / 2])
    pts, rid = [], []
    for k, r in enumerate(rows):
        for z in zs:
            a = np.full(len(across), r)
            lx, ly = (a, across) if ax == 0 else (across, a)
            pts.append(_world(o, lx, ly, np.full(len(across), z))); rid += [k] * len(across)
    q = query(np.vstack(pts), frames)
    rid = np.array(rid); out = []
    for k, r in enumerate(rows):
        m = rid == k; seen = q["n_seen"][m] > 0; lab = q["label"][m]
        out.append({"at": round(float(r), 4), "seen": round(float(seen.mean()), 3), "n": int(m.sum()),
                    "free": bool((lab == "free").sum() > (lab == "occupied").sum())})
    return out


def _edges(v) -> list:
    b = np.arange(v.min(), v.max() + STRIP_ROW_M, STRIP_ROW_M)
    h, e = np.histogram(v, bins=b)
    ok = np.flatnonzero(h >= TT_EDGE_FRAC * np.median(h[h > 0]))
    return [float(e[ok[0]]), float(e[ok[-1] + 1])]


def tabletop_extent(P, N, o: dict, floor_z: float, frames: dict, zt: float | None = None) -> dict:
    lx, ly = _loc(P, o)
    W, D, top = float(o["size"][0]), float(o["size"][1]), o["center"][2] + o["size"][2] / 2
    up = np.abs(N[:, 2]) > TT_UP_NZ
    inb = (np.abs(lx) <= W / 2) & (np.abs(ly) <= D / 2)
    res = {"params": TT_PARAMS, "box_size": [W, D]}
    if zt is None:  # LR-A: a caller may pass the top height it measured itself (cells.fit_cells); None = legacy
        zs = P[inb & up & (P[:, 2] > floor_z + TT_Z_MIN_ABOVE_FLOOR_M) & (P[:, 2] < top + TT_SEARCH_M), 2]
        if len(zs) < TT_MIN_PTS:
            return {**res, "error": f"{len(zs)} horizontal points in the footprint (< {TT_MIN_PTS}) — unobserved"}
        h, e = np.histogram(zs, bins=np.arange(floor_z + TT_Z_MIN_ABOVE_FLOOR_M, top + TT_SEARCH_M + 0.01, 0.01))
        zt = float(e[h.argmax()] + 0.005)
    slab = up & (np.abs(P[:, 2] - zt) < TT_SLAB_M)
    sb = slab & inb
    res.update(z_top=round(zt, 4), z_top_rel_floor=round(zt - floor_z, 4), box_top_rel_floor=round(top - floor_z, 4), n_slab=int(sb.sum()))
    if sb.sum() < TT_MIN_PTS:
        return {**res, "error": f"{int(sb.sum())} slab points in the box (< {TT_MIN_PTS})"}
    ext = [_edges(v[sb]) for v in (lx, ly)]
    ext = [[max(ext[0][0], -W / 2), min(ext[0][1], W / 2)], [max(ext[1][0], -D / 2), min(ext[1][1], D / 2)]]
    ring = slab & (np.abs(lx) <= W / 2 + TT_SEARCH_M) & (np.abs(ly) <= D / 2 + TT_SEARCH_M)
    mx, my = [float(np.subtract(*_edges(v[ring])[::-1])) for v in (lx, ly)]
    res["ring_extent"] = [round(mx, 4), round(my, 4)]
    la = 0 if W >= D else 1  # LR-A: length axis (longer box side), used only under LR_SEED_SEEN_SPAN
    span_on = seen_span_on()
    if span_on:   # (a) short-axis ring extent over the observed length interval; (b) undecidable when the ring cannot reach
        lv = (lx, ly)[la]
        ms = float(np.subtract(*_edges((lx, ly)[1 - la][ring & (lv >= ext[la][0]) & (lv <= ext[la][1])])[::-1]))
        mx, my = (mx, ms) if la == 0 else (ms, my)
        dec = bool(min(W, D) + 2 * TT_SEARCH_M >= max(W, D))
        res["seen_span"] = {"length_axis": "xy"[la], "observed_local": [round(a, 4) for a in ext[la]],
                            "ring_extent_observed": [round(mx, 4), round(my, 4)], "swap_decidable": dec}
    res["swapped"] = bool(abs(W - D) > 2 * STRIP_ROW_M and abs(mx - D) + abs(my - W) < abs(mx - W) + abs(my - D))
    if span_on and not res["seen_span"]["swap_decidable"]:
        res["swapped"] = False
    cut, seen, keep = {}, {}, [[-W / 2, W / 2], [-D / 2, D / 2]]
    for ax, L in ((0, W), (1, D)):
        for side, lo, hi in (("-", -L / 2, ext[ax][0]), ("+", ext[ax][1], L / 2)):
            k = f"{side}{'xy'[ax]}"
            cut[k] = round(max(0.0, hi - lo), 4)
            if cut[k] < STRIP_ROW_M:
                continue
            rows = _strip_labels(o, ax, lo, hi, [zt], frames, span=ext[la] if span_on and ax != la else None)
            seen[k] = round(float(np.mean([r["seen"] for r in rows])), 3)
            if seen[k] >= 0.5:
                keep[ax][0 if side == "-" else 1] = ext[ax][0 if side == "-" else 1]
    res.update(ext_local=[[round(a, 4), round(b, 4)] for a, b in ext], cut_m=cut, strip_seen=seen,
               kept_local=[[round(a, 4), round(b, 4)] for a, b in keep],
               size_fused=[round(keep[0][1] - keep[0][0], 4), round(keep[1][1] - keep[1][0], 4)])
    return res


def _top_grid(P, N, o, zt, others: dict):
    from scipy import ndimage
    W, D, R, g = float(o["size"][0]), float(o["size"][1]), TT_SEARCH_M, STRIP_ROW_M
    lx, ly = _loc(P, o)
    sl = (np.abs(N[:, 2]) > TT_UP_NZ) & (np.abs(P[:, 2] - zt) < TT_SLAB_M) & (np.abs(lx) <= W / 2 + R) & (np.abs(ly) <= D / 2 + R)
    X, Y = lx[sl], ly[sl]
    nx, ny = int(np.ceil((W + 2 * R) / g)) + 1, int(np.ceil((D + 2 * R) / g)) + 1
    ix = np.clip(np.floor((X + W / 2 + R) / g).astype(int), 0, nx - 1); iy = np.clip(np.floor((Y + D / 2 + R) / g).astype(int), 0, ny - 1)
    occ = np.zeros((nx, ny), bool); occ[ix, iy] = True
    lab, nl = ndimage.label(occ, structure=np.ones((3, 3), bool))
    cx = (np.arange(nx) + 0.5) * g - W / 2 - R; cy = (np.arange(ny) + 0.5) * g - D / 2 - R
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    own = (np.abs(CX) <= W / 2) & (np.abs(CY) <= D / 2)
    Wc = _world(o, CX.ravel(), CY.ravel(), np.full(CX.size, zt))
    oth = {}
    for n2, o2 in others.items():
        a, b = _loc(Wc, o2)
        m = ((np.abs(a) <= o2["size"][0] / 2) & (np.abs(b) <= o2["size"][1] / 2)).reshape(nx, ny)
        if m.any():
            oth[n2] = m
    keep = []
    for k in range(1, nl + 1):
        c = lab == k
        n_own = int((c & own).sum())
        if n_own and all(int((c & m).sum()) <= n_own for m in oth.values()):
            keep.append(k)
    K = np.isin(lab, keep)
    anyo = np.zeros_like(K)
    for m in oth.values():
        anyo |= m
    return {"X": X, "Y": Y, "ix": ix, "iy": iy, "CX": CX, "CY": CY, "own": own, "K": K, "owned": K & ~anyo, "oth": oth,
            "n_comp": len(keep), "W": W, "D": D}


def _cells_in(G, o_ref, box) -> np.ndarray:
    Wc = _world(o_ref, G["CX"].ravel(), G["CY"].ravel(), np.zeros(G["CX"].size))
    a, b = _loc(Wc, box)
    return ((np.abs(a) <= box["size"][0] / 2) & (np.abs(b) <= box["size"][1] / 2)).reshape(G["CX"].shape)


def _other_tops(name: str, S: dict, zt: float) -> dict:
    return {n: o for n, o in S["objects"].items()
            if n != name and is_top_surface(o) and abs(o["center"][2] + o["size"][2] / 2 - zt) <= TT_SEARCH_M}


SWAPPED_ABSTAIN = "slab fits the box with x/y swapped — yaw suspect, no extent"


def tabletop_two_sided(P, N, name: str, S: dict, floor_z: float, frames: dict, cand_boxes: list | None = None,
                       zt: float | None = None, others: dict | None = None) -> dict:
    # LR-A (cells.fit_cells, split children): zt = the child's own measured top, others = the boxes whose top slab
    # can fuse with it (side-by-side siblings + _other_tops); both None = legacy (resize / add paths unchanged).
    o = S["objects"][name]
    base = tabletop_extent(P, N, o, floor_z, frames, zt=zt)
    res = {"params": TT_PARAMS, "box_size": base.get("box_size"), "z_top_rel_floor": base.get("z_top_rel_floor"),
           "box_top_rel_floor": base.get("box_top_rel_floor"), "fused_in_box_size": base.get("size_fused")}
    if base.get("seen_span"):  # LR-A LR_SEED_SEEN_SPAN only (off: key absent, record unchanged)
        res["swap_seen_span"] = base["seen_span"]
    if base.get("error"):
        return {**res, "abstain": f"tabletop: {base['error']}"}
    if base.get("swapped"):
        return {**res, "abstain": SWAPPED_ABSTAIN}
    zt = base["z_top"]
    G = _top_grid(P, N, o, zt, _other_tops(name, S, zt) if others is None else others)
    W, D, g = G["W"], G["D"], STRIP_ROW_M
    pin = G["owned"][G["ix"], G["iy"]] & (np.abs(G["X"]) <= W / 2) & (np.abs(G["Y"]) <= D / 2)
    res.update(n_components=G["n_comp"], n_owned_cells=int(G["owned"].sum()), n_owned_inbox_pts=int(pin.sum()))
    if pin.sum() < TT_MIN_PTS:
        return {**res, "abstain": f"{int(pin.sum())} owned slab points in the box (< {TT_MIN_PTS})"}
    ext = [_edges(G["X"][pin]), _edges(G["Y"][pin])]
    ext = [[max(ext[0][0], -W / 2), min(ext[0][1], W / 2)], [max(ext[1][0], -D / 2), min(ext[1][1], D / 2)]]
    la, span_on = (0 if W >= D else 1), seen_span_on()  # LR-A LR_SEED_SEEN_SPAN: observed length interval = ext[la]
    keep, ends = [[-W / 2, W / 2], [-D / 2, D / 2]], {}
    for ax, L in ((0, W), (1, D)):
        C1, C2 = (G["CX"], G["CY"]) if ax == 0 else (G["CY"], G["CX"])
        span = (C2 >= ext[1 - ax][0]) & (C2 <= ext[1 - ax][1])
        for side, lo, hi, edge in (("-", -L / 2, ext[ax][0], ext[ax][0]), ("+", ext[ax][1], L / 2, ext[ax][1])):
            k = f"{side}{'xy'[ax]}"
            band = span & G["K"] & ((C1 < edge) if side == "-" else (C1 > edge))
            merged = sorted(n2 for n2, m in G["oth"].items() if (band & m).any())
            beyond = int((band & G["owned"] & ((C1 < -L / 2) if side == "-" else (C1 > L / 2))).sum())
            e = {"cut_m": round(max(0.0, hi - lo), 4), "merged_with": merged, "owned_cells_past_box_end": beyond}
            if e["cut_m"] >= g:
                rows = _strip_labels(o, ax, lo, hi, [zt], frames, span=ext[la] if span_on and ax != la else None)
                e["seen"] = round(float(np.mean([r["seen"] for r in rows])), 3)
                far = [r for r in rows if abs(r["at"] - edge) > FREE_TOL_M and r["seen"] > 0]
                e["free_beyond_tol"] = round(float(np.mean([r["free"] for r in far])), 3) if far else None
                if merged:
                    e["decision"] = f"abstain: slab continues into {merged} (adjacent tops fused) — box end kept"
                elif e["seen"] < 0.5:
                    e["decision"] = "abstain: cut strip not seen by the majority of samples — box end kept"
                elif far and e["free_beyond_tol"] <= 0.5:
                    e["decision"] = "abstain: cut strip occupied at the top height (not observed free) — box end kept"
                else:
                    keep[ax][0 if side == "-" else 1] = edge
                    e["decision"] = "cut"
            else:
                e["decision"] = "no cut (edge at the box end)"
            ends[k] = e
    box = {"center": [float(v) for v in _world(o, np.array([(keep[0][0] + keep[0][1]) / 2]), np.array([(keep[1][0] + keep[1][1]) / 2]),
                                                np.array([o["center"][2]]))[0]],
           "size": [keep[0][1] - keep[0][0], keep[1][1] - keep[1][0], float(o["size"][2])], "yaw": float(o.get("yaw") or 0.0)}
    ra = np.arange(keep[0][0] + g / 2, keep[0][1], g); rb = np.arange(keep[1][0] + g / 2, keep[1][1], g)
    if span_on:  # LR-A LR_SEED_SEEN_SPAN: coverage over the observed length interval only (a kept unseen end is not counted)
        ra, rb = (_span_cols(ra, ext[0]), rb) if la == 0 else (ra, _span_cols(rb, ext[1]))
        res["seen_span"] = {"length_axis": "xy"[la], "observed_local": [round(a, 4) for a in ext[la]]}
    A, B = np.meshgrid(ra, rb, indexing="ij")
    q = query(_world(o, A.ravel(), B.ravel(), np.full(A.size, zt)), frames)
    cov = round(float((q["n_seen"] > 0).mean()), 3)
    res.update(z_top=zt, ext_owned_local=[[round(a, 4), round(b, 4)] for a, b in ext], ends=ends,
               kept_local=[[round(a, 4), round(b, 4)] for a, b in keep], size=[round(box["size"][0], 4), round(box["size"][1], 4)],
               box={"center": [round(v, 4) for v in box["center"]], "size": [round(v, 4) for v in box["size"]], "yaw": box["yaw"]},
               coverage_seen=cov)
    if cov < 0.5:
        res["abstain"] = f"low coverage: the kept top rectangle is seen by {cov} of its samples at the top height (< majority)"
    tot = int(G["owned"].sum())
    res["cand_scores"] = []
    for b in list(cand_boxes or []) + [res["box"]]:
        ins = _cells_in(G, o, b)
        n_in = int(ins.sum())
        res["cand_scores"].append({"fill": round(float((ins & G["owned"]).sum()) / n_in, 3) if n_in else None,
                                   "recall": round(float((ins & G["owned"]).sum()) / tot, 3) if tot else None})
    res["self_score"] = res["cand_scores"].pop()
    return res


def swapped_fit(P, N, name: str, boxes: dict, floor_z: float, frames: dict) -> dict:
    """$LR_SEED_SWAP_ASK: the x/y-swapped candidate of a top whose two-sided fit gave up with SWAPPED_ABSTAIN.
    The box turned 90 deg in place (size x <-> y, same centre and yaw) -> extent_fit on it (same measurement, no new value); its
    proposal box when the fit gives one, else the turned box itself. Measurement only: run._swap_questions decides, by code.
    -> {"box", "source", "height_rel_floor", "fit"}."""
    o = boxes[name]
    turned = {**o, "size": [float(o["size"][1]), float(o["size"][0]), float(o["size"][2])]}
    fit = extent_fit(P, N, name, {**boxes, name: turned}, floor_z, frames)
    prop = (fit.get("proposal") or {}).get("box")
    box = prop or {"center": [float(v) for v in turned["center"]], "size": turned["size"], "yaw": float(turned["yaw"])}
    return {"box": box, "source": "x/y-swapped tabletop2 extent" if prop else "x/y-swapped box (its own fit: "
            + str(fit.get("abstain") or fit.get("note") or fit.get("skipped") or "no proposal") + ")",
            "height_rel_floor": fit.get("z_top_rel_floor"), "fit": fit}


def _local_box(o: dict, ext: list) -> dict:
    yaw = math.radians(float(o.get("yaw") or 0.0))
    ox, oy = (ext[0][0] + ext[0][1]) / 2, (ext[1][0] + ext[1][1]) / 2
    c = [round(o["center"][0] + ox * math.cos(yaw) - oy * math.sin(yaw), 4),
         round(o["center"][1] + ox * math.sin(yaw) + oy * math.cos(yaw), 4), o["center"][2]]
    return {"center": c, "size": [round(ext[0][1] - ext[0][0], 4), round(ext[1][1] - ext[1][0], 4), o["size"][2]],
            "yaw": o.get("yaw", 0)}


def extent_fit(P, N, name: str, boxes: dict, floor_z: float, frames: dict) -> dict:
    """(_table_extent_step) reduced to its measurement: tabletop_two_sided + cut list + extent box (_local_box).
    LR-A: in-process (legacy ran it in a subprocess for its RLIMIT; main() sets it); the current box is the only other candidate at
    the seed stage, so the depth_evidence merge / column order is not ported. notch = the ends actually cut."""
    o = boxes[name]
    if not is_top_surface(o):
        return {"skipped": "not a top surface"}
    cur = {"center": list(o["center"]), "size": list(o["size"]), "yaw": o["yaw"]}
    te = tabletop_two_sided(P, N, name, {"objects": boxes}, floor_z, frames, [cur])
    rec = {"current": {k: [round(float(x), 4) for x in v] if isinstance(v, list) else round(float(v), 2) for k, v in cur.items()},
           **{k: te.get(k) for k in ("abstain", "size", "kept_local", "ends", "coverage_seen", "n_components", "z_top_rel_floor",
                                     "box_top_rel_floor", "self_score")},
           "current_top_evidence": (te.get("cand_scores") or [None])[0], "proposal": None,
           **{k: te[k] for k in ("swap_seen_span", "seen_span") if te.get(k)}}  # LR-A LR_SEED_SEEN_SPAN only
    if te.get("error") or te.get("abstain") or not te.get("box"):
        return rec
    full = [[-o["size"][0] / 2, o["size"][0] / 2], [-o["size"][1] / 2, o["size"][1] / 2]]
    keep = [list(v) for v in te["kept_local"]]
    cut = [f"{'-+'[k]}{'xy'[a]} {abs(keep[a][k] - full[a][k]):.2f}" for a in (0, 1) for k in (0, 1) if abs(keep[a][k] - full[a][k]) > FS_TOL_M]
    if not cut:
        rec["note"] = "two-sided scan extent fills the box — no candidate"
        return rec
    b = _local_box(o, keep)
    rec["proposal"] = {"label": f"scan tabletop, both ends: {b['size'][0]:.2f}x{b['size'][1]:.2f} (cut {', '.join(cut)} m)",
                       "box": b, "top_evidence": te.get("self_score")}
    rec["notch"] = {k: {"cut_m": round(abs(keep[a][s] - full[a][s]), 4), "seen": e.get("seen"), "free_beyond_tol": e.get("free_beyond_tol")}
                    for k, e in (te.get("ends") or {}).items() if e.get("decision") == "cut"
                    for a, s in [("xy".index(k[1]), 0 if k[0] == "-" else 1)]}
    return rec


# ---- empty desk tops (_split_region in_obb) ----
def in_obb(P: np.ndarray, o, grow: float = 0.0) -> np.ndarray:
    y = math.radians(o["yaw"]); c, s = math.cos(y), math.sin(y)
    q = P - np.asarray(o["center"], float)
    lx, ly = c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]
    hs = np.asarray(o["size"], float) / 2 + grow
    return (np.abs(lx) <= hs[0]) & (np.abs(ly) <= hs[1]) & (np.abs(q[:, 2]) <= hs[2])


def _split_region(K: np.ndarray, objs: dict, category: str, fz: float) -> tuple[dict | None, dict]:
    """body kept. LR-A: the region voxel keys K (CLUSTER_VOXEL_M grid) are passed in (legacy: frame_diff region npz +
    n_voxels check); every sub-region is returned in info['subregions'] (legacy [:6]) with its voxel mask '_mask'."""
    from collections import deque

    from scipy import ndimage
    info: dict = {}
    K = np.asarray(K, np.int64)
    VM = float(CLUSTER_VOXEL_M)
    V = (K + 0.5) * VM
    owned = np.zeros(len(V), bool); same = np.zeros(len(V), bool); by = {}
    for n, o in objs.items():
        m = in_obb(V, o, VM)
        if m.any():
            owned |= m; by[n] = int(m.sum())
            if _canon_of(str(o.get("category") or "")) == _canon_of(category):
                same |= m

    def ext(W):
        xy = W[:, :2]
        ax = np.array([1.0, 0.0])
        if len(W) >= 2:
            ev, evec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T) + 1e-12 * np.eye(2)); ax = evec[:, np.argmax(ev)]
        bx = np.array([-ax[1], ax[0]])
        pa, pb = xy @ ax, xy @ bx
        mid = ax * (pa.max() + pa.min()) / 2 + bx * (pb.max() + pb.min()) / 2
        return {"center_xy": [float(mid[0]), float(mid[1])], "footprint_m": [float(np.ptp(pa)) + VM, float(np.ptp(pb)) + VM],
                "axis_yaw_deg": math.degrees(math.atan2(ax[1], ax[0])),
                "z_above_floor_m": [float(W[:, 2].min() - VM / 2 - fz), float(W[:, 2].max() + VM / 2 - fz)]}
    free = np.flatnonzero(~owned)
    lab = np.zeros(len(V), int)
    if len(free):
        Kf = K[free]; lo = Kf.min(0)
        g = np.zeros(Kf.max(0) - lo + 1, bool); g[tuple((Kf - lo).T)] = True
        L, n = ndimage.label(g, structure=np.ones((3, 3, 3), bool))
        cf = L[tuple((Kf - lo).T)]
        for k in range(1, n + 1):
            vi = free[cf == k]
            if max(ext(V[vi])["footprint_m"] + [float(np.ptp(V[vi][:, 2])) + VM]) >= CLUSTER_MIN_EXTENT_M:
                lab[vi] = k
    seeds = sorted({int(k) for k in lab if k})
    if not seeds:
        return None, {**info, "abstain": "no unexplained voxels outside existing boxes (the region is existing objects' residual: "
                                         f"{dict(sorted(by.items(), key=lambda kv: -kv[1])[:6])})", "owned_by": by}
    zr = {k: (int(K[lab == k][:, 2].min()), int(K[lab == k][:, 2].max())) for k in seeds}
    idx = {tuple(k): i for i, k in enumerate(K.tolist())}
    q = deque(np.flatnonzero(lab > 0).tolist())
    nb = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    claimable = owned & ~same
    while q:
        i = q.popleft(); s_ = lab[i]; k0 = K[i]
        for d in nb:
            j = idx.get((int(k0[0]) + d[0], int(k0[1]) + d[1], int(k0[2]) + d[2]))
            if j is None or lab[j] or not claimable[j] or not (zr[s_][0] <= K[j][2] <= zr[s_][1]):
                continue
            lab[j] = s_; q.append(j)
    subs = []
    for k in seeds:
        m = lab == k
        e = ext(V[m])
        subs.append({"n_voxels": int(m.sum()), "n_free": int((m & ~owned).sum()),
                     "claimed_from": {n: int((m & in_obb(V, objs[n], VM)).sum()) for n in by if (m & owned).any()
                                      and (m & in_obb(V, objs[n], VM)).any()},
                     **{k_: ([round(x, 3) for x in v] if isinstance(v, list) else round(v, 1)) for k_, v in e.items()},
                     "_mask": m})   # LR-A
    subs.sort(key=lambda r: -r["n_voxels"])
    info.update(n_voxels=int(len(V)), owned_same_kind=int(same.sum()), owned_by=by, unassigned=int((lab == 0).sum()),
                subregions=subs)   # LR-A: all (legacy subs[:6])
    return subs[0], info


# ---- multi-view support of the region voxels (/ 462-490 missing-cluster keep rule, values unchanged) ----
def tolf(d):   # (scale 1)
    return np.maximum(TOL_MIN_M, TOL_REL * d)


def _enc(K: np.ndarray) -> np.ndarray:   # LR-A: int64 voxel key (|k| < 2**20 per axis) -> one int64, for set lookup
    K = np.asarray(K, np.int64) + (1 << 20)
    return (K[:, 0] << 42) | (K[:, 1] << 21) | K[:, 2]


def region_support(K: np.ndarray, frames: dict) -> dict:
    """body kept. LR-A (no render at the seed): the judge's FARTHER mask (scan surface the model does not explain) is
    'the pixel's sensor point falls in a region voxel K' (which of them a seed box owns is decided after, by _split_region, as legacy
    did on its frame_diff voxels). AGREE has no seed counterpart, so the majority half of the rule (nf > na) is NOT ported.
    Depth = fuse()'s conf-masked frames (CONF_MIN = 1 is the same rule).
      in_opened  some pixel of the EDGE_OPEN_PX-opened mask back-projects into the voxel (only those pixels make voxels)
      nf         frames whose sensor surface passes through the voxel centre (|g - z| <= tolf(g) + half voxel diagonal) at a mask
                 pixel
      keep       in_opened and nf >= CLUSTER_MIN_FRAMES
      nfm        (voxel, frame) support matrix (per-candidate view counts)."""
    from scipy import ndimage
    K = np.asarray(K, np.int64)
    VM = float(CLUSTER_VOXEL_M)
    enc = _enc(K); order = np.argsort(enc); es = enc[order]

    def lookup(Q):   # index into K, -1 if absent
        e = _enc(Q); i = np.clip(np.searchsorted(es, e), 0, len(es) - 1)
        return np.where(es[i] == e, order[i], -1)
    Ks, Es, Ds = frames["K"], frames["E"], frames["depth"]
    F, h, w = Ds.shape
    vv, uu = np.mgrid[0:h, 0:w]
    st = np.ones((2 * EDGE_OPEN_PX + 1,) * 2, bool)
    halfdiag = VM * math.sqrt(3) / 2
    Ph = np.c_[(K + 0.5) * VM, np.ones(len(K))]
    in_open = np.zeros(len(K), bool); nfm = np.zeros((len(K), F), bool)
    for j in range(F):
        Kd, E, D = Ks[j], Es[j], Ds[j].astype(np.float64) / 1000.0
        Xc = np.stack([(uu - Kd[0, 2]) * D / Kd[0, 0], (vv - Kd[1, 2]) * D / Kd[1, 1], D], -1).reshape(-1, 3)
        Xw = (Xc - E[:3, 3]) @ E[:3, :3]   # world = R^T (x_cam - t), E = world -> OpenCV camera (cam_depth)
        okf = (D > 0).ravel()
        idx = np.full(h * w, -1); idx[okf] = lookup(np.floor(Xw[okf] / VM).astype(np.int64))
        Fm = (idx >= 0).reshape(h, w)
        op = ndimage.binary_opening(Fm, structure=st).ravel()
        in_open[idx[op]] = True
        pc = Ph @ E.T; zc = pc[:, 2]; ok = zc > 1e-3            # (query() camera convention)
        u = np.full(len(K), -1); v = np.full(len(K), -1)
        u[ok] = np.round(Kd[0, 0] * pc[ok, 0] / zc[ok] + Kd[0, 2]).astype(int)
        v[ok] = np.round(Kd[1, 1] * pc[ok, 1] / zc[ok] + Kd[1, 2]).astype(int)
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        g = np.zeros(len(K)); c = np.zeros(len(K), bool)
        g[ok] = D[v[ok], u[ok]]; c[ok] = Fm[v[ok], u[ok]]
        nfm[:, j] = ok & (g > 0) & (np.abs(g - zc) <= tolf(g) + halfdiag) & c   # (raw mask, as legacy's raw cls)
    nf = nfm.sum(1)
    return {"in_opened": in_open, "nf": nf, "keep": in_open & (nf >= CLUSTER_MIN_FRAMES), "nfm": nfm}


# ---- legacy add-box geometry (floor path), bodies kept ----
# Desk adds came from this chain (yaw / width / height from the row-line donor, length = row gap) and then the measured size step.
def obb_corners(o: dict) -> list:
    yaw = math.radians(o.get("yaw", 0)); c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = o["size"][0] / 2, o["size"][1] / 2
    return [(o["center"][0] + x * c - y * s, o["center"][1] + x * s + y * c)
            for x, y in ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy))]


def footprint_contains(o: dict, x: float, y: float, margin: float = 0.0) -> bool:
    yaw = math.radians(o.get("yaw", 0)); dx, dy = x - o["center"][0], y - o["center"][1]
    lx = dx * math.cos(yaw) + dy * math.sin(yaw); ly = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return abs(lx) <= o["size"][0] / 2 + margin and abs(ly) <= o["size"][1] / 2 + margin


def horiz_footprint(size):
    try:
        w, d = float(size[0]), float(size[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if w <= 0 or d <= 0:
        return None
    return (max(w, d), min(w, d))


def same_cat_neighbour_choice(objs: dict, category: str, cx: float, cy: float, skip=None, footprint=None, has_asset=None):
    """Size-match neighbour (asset / provisional length source). LR-A: has_asset None (no assets exist at the seed)."""
    want = _canon_of(category)
    fp = horiz_footprint(footprint)
    pool = {n: o for n, o in objs.items() if n != skip and _canon_of(o.get("category")) == want}
    with_asset = {n: o for n, o in pool.items() if n in has_asset} if has_asset else {}
    asset_filtered = bool(with_asset)
    if asset_filtered:
        pool = with_asset
    cands = []
    for n, o in pool.items():
        ofp = horiz_footprint(o.get("size"))
        d = math.dist((float(o["center"][0]), float(o["center"][1])), (cx, cy))
        score = None if (fp is None or ofp is None) else round(abs(ofp[0] - fp[0]) + abs(ofp[1] - fp[1]), 4)
        cands.append(dict(name=n, size=[round(float(v), 4) for v in o["size"]], dist_m=round(d, 4), size_score=score))
    if not cands:
        return None, None
    scored = [c for c in cands if c["size_score"] is not None]
    if scored:
        best = min(c["size_score"] for c in scored)
        tied = [c for c in scored if c["size_score"] - best <= 1e-9]
        pick = min(tied, key=lambda c: c["dist_m"])
        crit = "size_match" if len(tied) == 1 else "size_match_tie_then_distance"
    else:
        pick = min(cands, key=lambda c: c["dist_m"])
        crit = "distance"
    return pick["name"], dict(chosen=pick["name"], criterion=crit, detected_footprint=([round(v, 4) for v in fp] if fp else None),
                              candidates=sorted(cands, key=lambda c: (c["size_score"] is None, c["size_score"], c["dist_m"])))


def _long_axis(o: dict) -> tuple:
    r = math.radians(float(o.get("yaw") or 0.0))
    return (math.cos(r), math.sin(r)) if o["size"][0] >= o["size"][1] else (-math.sin(r), math.cos(r))


def _perp(ax: tuple) -> tuple:
    return (-ax[1], ax[0])


def _proj_interval(o: dict, ax: tuple) -> tuple:
    p = [x * ax[0] + y * ax[1] for x, y in obb_corners(o)]
    return (min(p), max(p))


def _aabb_box(centre, size) -> dict:
    return dict(center=[float(centre[0]), float(centre[1]), 0.0], size=[float(size[0]), float(size[1]), 1.0], yaw=0.0)


def yaw_donor_choice(objs: dict, category: str, cx: float, cy: float, footprint=None, skip=None):
    """Yaw donor = the same-category box whose long-axis line (the row) passes closest to the detected centre; ties by distance."""
    want = _canon_of(category)
    cands = []
    for n, o in objs.items():
        if n == skip or _canon_of(o.get("category")) != want:
            continue
        v = _perp(_long_axis(o))
        v0 = float(o["center"][0]) * v[0] + float(o["center"][1]) * v[1]
        cands.append(dict(name=n, yaw=round(float(o.get("yaw") or 0.0), 2), line_offset_m=round(abs((cx * v[0] + cy * v[1]) - v0), 4),
                          dist_m=round(math.dist((float(o["center"][0]), float(o["center"][1])), (cx, cy)), 4)))
    if not cands:
        return None, None
    pick = min(cands, key=lambda c: (c["line_offset_m"], c["dist_m"]))
    return pick["name"], dict(chosen=pick["name"], yaw=pick["yaw"], criterion="row_line_offset", line_offset_m=pick["line_offset_m"],
                              detected_centre=[round(float(cx), 4), round(float(cy), 4)],
                              detected_footprint=([round(v, 4) for v in (horiz_footprint(footprint) or ())] or None),
                              candidates=sorted(cands, key=lambda c: (c["line_offset_m"], c["dist_m"])))


def same_cat_container(objs: dict, category: str, cx: float, cy: float, skip=None):
    want = _canon_of(category)
    return next((n for n, o in objs.items()
                 if n != skip and _canon_of(o.get("category")) == want and footprint_contains(o, cx, cy)), None)


def reuse_box(neighbour: dict, cx: float, cy: float, category=None, yaw_donor=None) -> dict:
    """Width (row-normal side), height, floor z and yaw from the row donor; provisional length = the size neighbour's long side."""
    size = [round(float(v), 4) for v in neighbour["size"]]
    src = neighbour if yaw_donor is None else yaw_donor
    cz = float(neighbour["center"][2])
    if yaw_donor is not None:
        lo = max(size[0], size[1])
        dw, dd = float(yaw_donor["size"][0]), float(yaw_donor["size"][1])
        wid = round(min(dw, dd), 4)
        size[0], size[1] = (lo, wid) if dw >= dd else (wid, lo)
        size[2] = round(float(yaw_donor["size"][2]), 4)
        cz = float(yaw_donor["center"][2])
    return dict(category=category or neighbour.get("category"), center=[round(float(cx), 4), round(float(cy), 4), round(cz, 4)],
                size=size, yaw=round(float(src.get("yaw") or 0.0), 2))


def row_members(objs: dict, category: str, donor_name: str, exclude=()) -> tuple:
    donor = objs[donor_name]
    u = _long_axis(donor); v = _perp(u)
    v0 = float(donor["center"][0]) * v[0] + float(donor["center"][1]) * v[1]
    want = _canon_of(category)
    members = {}
    for n, o in objs.items():
        if n in exclude or _canon_of(o.get("category")) != want:
            continue
        lo, hi = _proj_interval(o, v)
        if lo <= v0 <= hi:
            members[n] = _proj_interval(o, u)
    return u, v, v0, members


def row_blockers(objs: dict, category: str, u, v, v0: float, width: float, exclude=()) -> dict:
    want = _canon_of(category)
    lo_band, hi_band = v0 - abs(width) / 2.0, v0 + abs(width) / 2.0
    out = {}
    for n, o in objs.items():
        if n in exclude or _canon_of(o.get("category")) != want:
            continue
        lo, hi = _proj_interval(o, v)
        if hi >= lo_band and lo <= hi_band:
            out[n] = _proj_interval(o, u)
    return out


# $LR_SEED_ROW_IN_BAND (default off; read here only). row_align_fill projects ANY detected centre onto the yaw donor's
# row line, so points far off that line (e.g. 0.94 m, row half-width 0.29 m) were snapped into the row and became a fake desk
# away from their own points. On: snap / fill only when |lateral| <= width / 2 (the row band row_blockers itself uses); else
# the box stays at the detected spot (chain incomplete -> the VLM leftover path). No new constant. Off = legacy.
ROW_BAND_ENV = "LR_SEED_ROW_IN_BAND"


def row_in_band_on() -> bool:
    v = os.environ.get(ROW_BAND_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${ROW_BAND_ENV}={v!r} not in ('', '0', '1')")
    return v == "1"


def row_align_fill(objs: dict, new: dict, category: str, donor_name: str, det_centre, det_size, exclude=()) -> tuple:
    """Centre projected onto the donor's row line; length = the free interval between the nearest same-category boxes along the row
    (detected aabb end where none), capped at the longest row member. Body kept (comments dropped)."""
    warns = []
    fp = horiz_footprint(det_size)
    if donor_name not in objs or fp is None:
        return new, {}, ["row_fill not done: no yaw donor or detected footprint"]
    u, v, v0, members = row_members(objs, category, donor_name, exclude=exclude)
    if not members:
        return new, {}, ["row_fill not done: no same-category box on the row line"]
    r = math.radians(float(new.get("yaw") or 0.0))
    ax_i = 0 if abs(math.cos(r) * u[0] + math.sin(r) * u[1]) >= abs(-math.sin(r) * u[0] + math.cos(r) * u[1]) else 1
    width = float(new["size"][1 - ax_i])
    bounds = row_blockers(objs, category, u, v, v0, width, exclude=exclude)
    cx, cy = float(det_centre[0]), float(det_centre[1])
    t_det = cx * u[0] + cy * u[1]
    lateral = (cx * v[0] + cy * v[1]) - v0
    if row_in_band_on() and abs(lateral) > width / 2.0:  # $LR_SEED_ROW_IN_BAND: not in this row -> no snap, no fill
        return new, {"lateral_shift_m": round(abs(lateral), 4), "row_half_width_m": round(width / 2.0, 4), "donor": donor_name}, [
            f"row_fill not done: detected centre {abs(lateral):.3f} m off {donor_name}'s row line (> half its width "
            f"{width / 2.0:.3f} m, the row band row_blockers uses): not in that row, box kept at the detected spot"]
    inside = [n for n, (lo, hi) in bounds.items() if lo <= t_det <= hi]
    if inside:
        return new, {"row_occupied_by": inside[0]}, [f"row_fill not done: detected centroid inside {inside[0]}'s interval"]
    det_lo, det_hi = _proj_interval(_aabb_box((cx, cy), det_size), u)
    befores = {n: hi for n, (lo, hi) in bounds.items() if hi <= t_det}
    afters = {n: lo for n, (lo, hi) in bounds.items() if lo >= t_det}
    open_ends = []
    start_from = max(befores, key=befores.get) if befores else None
    end_from = min(afters, key=afters.get) if afters else None
    g_lo = befores[start_from] if start_from else det_lo
    g_hi = afters[end_from] if end_from else det_hi
    if not befores:
        open_ends.append("start")
    if not afters:
        open_ends.append("end")
    inset_ends = []
    if start_from:
        g_lo += PUSH_EPS; inset_ends.append("start")
    if end_from:
        g_hi -= PUSH_EPS; inset_ends.append("end")
    if g_hi <= g_lo:
        return new, {}, [f"row_fill not done: gap length {g_hi - g_lo:.3f} m (<= 0)"]
    row_cap_scope = "row_members" if len(members) > 1 else "scene_category"
    cap_pool = ([objs[n] for n in members] if len(members) > 1 else
                [o for n, o in objs.items() if n not in exclude and _canon_of(o.get("category")) == _canon_of(category)])
    cap = max((max(float(o["size"][0]), float(o["size"][1])) for o in cap_pool), default=None)
    length = g_hi - g_lo
    capped = False
    if cap is not None and length > cap:
        capped = True
        if (t_det - g_lo) <= (g_hi - t_det):
            g_hi = g_lo + cap
        else:
            g_lo = g_hi - cap
        length = cap
    t_c = (g_lo + g_hi) / 2.0
    out = dict(new)
    out["center"] = [round(t_c * u[0] + v0 * v[0], 4), round(t_c * u[1] + v0 * v[1], 4), round(float(new["center"][2]), 4)]
    size = [float(s) for s in new["size"]]
    length_before = round(size[ax_i], 4)
    size[ax_i] = round(length, 4)
    out["size"] = [round(s, 4) for s in size]
    info = dict(row_line=dict(donor=donor_name, axis_deg=round(math.degrees(math.atan2(u[1], u[0])), 2),
                              members={n: [round(lo, 4), round(hi, 4)] for n, (lo, hi) in sorted(members.items())},
                              blockers={n: [round(lo, 4), round(hi, 4)] for n, (lo, hi) in sorted(bounds.items())},
                              width_m=round(width, 4), offset_m=round(v0, 4)),
                gap_interval=dict(start=round(g_lo, 4), end=round(g_hi, 4), length=round(length, 4),
                                  start_from=(start_from or "detected_aabb"), end_from=(end_from or "detected_aabb"),
                                  open_ends=open_ends, detected_t=round(t_det, 4), inset_ends=inset_ends, inset_m=PUSH_EPS,
                                  length_cap=(round(cap, 4) if cap is not None else None), capped=capped, length_cap_scope=row_cap_scope),
                lateral_shift_m=round(abs(lateral), 4), length_before=length_before, length_after=round(length, 4), length_axis_index=ax_i)
    return out, info, warns


def legacy_add_box(boxes: dict, category: str, det_centre, det_size) -> tuple:
    """floor path (FLOOR_FURNITURE_CANON 'table' never takes the support branch), in legacy order:
    same_cat_container (re-detection: retired by legacy_drop, run.py) -> same_cat_neighbour_choice ->
    yaw_donor_choice -> reuse_box -> row_align_fill. LR-A: the box is measured against the seed boxes only (legacy inserted each
    VLM-accepted add before the next; at the seed none is accepted yet)."""
    cx, cy = float(det_centre[0]), float(det_centre[1])
    info = {"redetection_of": same_cat_container(boxes, category, cx, cy)}
    nb, choice = same_cat_neighbour_choice(boxes, category, cx, cy, footprint=det_size)
    if not nb:
        return None, {**info, "abstain": "no same-category seed box (no donor)"}
    yb, ych = yaw_donor_choice(boxes, category, cx, cy, footprint=det_size)
    new = reuse_box(boxes[nb], cx, cy, category, yaw_donor=(boxes[yb] if yb else None))
    new, row_info, warns = row_align_fill(boxes, new, category, yb or nb, det_centre, det_size)
    return new, {**info, "size_from": nb, "yaw_from": ych, "row": row_info, "warnings": warns}


def desk_chain(P, N, boxes: dict, floor_z: float, frames: dict, name: str, det_c, det_s, s3: dict | None = None) -> dict:
    """One candidate's legacy desk box (run_all re-runs it after an accepted
    desk is inserted, as legacy did): legacy_add_box at the region aabb (det_c / det_s), then extent_fit on that box; height =
    extent_fit z_top_rel_floor (MSt s3_sizes:116,135,163-164). -> {desk_box, desk_height_from, legacy_add, extent_fit}.
    s3 (run.py $LR_SEED_S3_NEIGHBOUR=1; None = off): {"measured": {top: z_top_rel_floor}, "plan": {top: its S3
    box}}; when extent_fit abstains, the legacy s3_sizes neighbour copy (s3_neighbour_copy) runs on box0 against
    `boxes` (the box list the chain read = legacy's pre-S3 state) before the row-donor height is kept."""
    box0, chain = legacy_add_box(boxes, "table", det_c, det_s)
    fit = extent_fit(P, N, name, {**boxes, name: box0}, floor_z, frames) if box0 else {"skipped": chain.get("abstain")}
    fin = {k: (list(v) if isinstance(v, list) else v) for k, v in
           ((fit["proposal"]["box"] if fit.get("proposal") else box0) or {}).items()}
    hsrc = None
    nbc = None
    if fin:
        fin.pop("category", None)
        if fit.get("z_top_rel_floor") is not None and not fit.get("abstain"):
            hm = float(fit["z_top_rel_floor"]); hsrc = HEIGHT_MEASURED
            fin["size"][2] = round(hm, 4); fin["center"][2] = round(floor_z + hm / 2, 4)
        elif s3 is not None:
            # legacy order s1_adds -> s3_sizes: an add whose own measurement abstains is an unmeasured top;
            # S3 step (3) copies depth + height from a touching measured same-category top (box0 = the add's pre-S3 box)
            nbc = s3_neighbour_copy(name, {**box0, "category": "table"}, boxes, s3["measured"], s3["plan"], floor_z)
            if nbc:
                fin = {k: (list(v) if isinstance(v, list) else v) for k, v in nbc["box"].items()}
                hsrc = HEIGHT_NEIGHBOUR + nbc["src"]
            else:
                hsrc = "row donor (extent_fit abstained; s3_sizes neighbour copy: no touching measured same-category top)"
        else:
            hsrc = "row donor (extent_fit abstained; s3_sizes neighbour-copy step not ported)"
    return {"desk_box": fin or None, "desk_height_from": hsrc, "legacy_add": {"box": box0, **chain}, "extent_fit": fit,
            **({"s3_neighbour": nbc} if nbc else {})}


HEIGHT_MEASURED = "extent_fit z_top_rel_floor (s3_sizes rule)"
HEIGHT_NEIGHBOUR = "s3_sizes neighbour copy (MSt:144-154): depth + height from touching measured "   # + neighbour name


def s3_measured(fits: dict) -> dict:
    """Tops the legacy S3 counts as measured (`ok`): no error / abstain / skipped and a z_top_rel_floor."""
    return {n: float(f["z_top_rel_floor"]) for n, f in fits.items()
            if not (f.get("error") or f.get("abstain") or f.get("skipped")) and f.get("z_top_rel_floor") is not None}


def s3_neighbour_copy(name: str, o: dict, objs: dict, measured: dict, plan: dict, floor_z: float) -> dict | None:
    """Legacy S3 step (3) for ONE unmeasured top `o` (category key required):
    touching = obb_penetration(neighbour, o) >= 0 on the pre-S3 boxes `objs`; only measured tops (`measured` = MSt `ok`, name ->
    z_top_rel_floor) of the SAME category string; several -> deepest contact, ties by name; the short axis of `o` takes
    min(xy size) of the neighbour's S3 box (`plan` = MSt plan[m][0]); height = the neighbour's measured height.
    LR-A: R2 end clips (MSt _clip_abstained_ends) are not ported, so `plan` holds the extent boxes without them.
    -> {"box", "src", "height_rel_floor", "candidates"} or None (no touching measured neighbour = MSt 'unmeasured')."""
    nb = sorted(((obb_penetration(objs[m], o), m) for m in measured if m != name and m in objs
                 and objs[m].get("category") == o.get("category") and obb_penetration(objs[m], o) >= 0),
                key=lambda t: (-t[0], t[1]))
    if not nb:
        return None
    m = nb[0][1]; mb = plan[m]
    box = {"center": list(o["center"]), "size": list(o["size"]), "yaw": o["yaw"]}
    d = min(mb["size"][:2]); ax = 0 if box["size"][0] <= box["size"][1] else 1
    box["size"][ax] = d
    h = measured[m]                                                                       # plan[m][2] = ok[m]
    box["size"] = [box["size"][0], box["size"][1], round(h, 4)]
    box["center"] = [box["center"][0], box["center"][1], round(floor_z + h / 2, 4)]
    return {"box": box, "src": m, "height_rel_floor": h,
            "candidates": [{"obj": mm, "penetration": round(p, 4)} for p, mm in nb]}      # row info


def chain_incomplete(cand: dict) -> str | None:
    """The legacy desk chain decides a Table add by itself when it runs to its end. None = it
    did: a same-category donor (reuse_box), a row gap closed by same-category boxes at BOTH ends (row_align_fill, open_ends []),
    and a measured top height (extent_fit, s3_sizes). Else the reason; the candidate is then a weak leftover for the VLM check.
    Structural only: no size / score threshold is added. run.py asks legacy_drop first (negative legacy outcomes)."""
    la = cand.get("legacy_add") or {}
    if not cand.get("desk_box") or la.get("abstain"):
        return f"no desk box: {la.get('abstain') or 'legacy_add_box gave none'}"
    gap = (la.get("row") or {}).get("gap_interval")
    if not gap:
        return "; ".join(la.get("warnings") or []) or "row_fill not done"
    if gap.get("open_ends"):
        return f"row gap open at {gap['open_ends']} (no same-category box there; length from the region, not the row)"
    # an S3 neighbour copy (only with $LR_SEED_S3_NEIGHBOUR=1) is the legacy chain's own height for an unmeasured top
    if cand.get("desk_height_from") != HEIGHT_MEASURED and not str(cand.get("desk_height_from") or "").startswith(HEIGHT_NEIGHBOUR):
        return f"height not measured: {cand.get('desk_height_from')} ({(cand.get('extent_fit') or {}).get('abstain')})"
    return None


# ---- the legacy add chain's own "do not insert" outcomes (copies; bodies kept) ----
def _z_overlap(a: dict, b: dict) -> bool:
    return not (a["center"][2] - a["size"][2] / 2 >= b["center"][2] + b["size"][2] / 2 - FLUSH_Z_TOL or
                a["center"][2] + a["size"][2] / 2 <= b["center"][2] - b["size"][2] / 2 + FLUSH_Z_TOL)


def obb_overlap_2d(a: dict, b: dict) -> bool:   # (SAT, yaw included)
    ca, cb = obb_corners(a), obb_corners(b)
    for yaw in (a.get("yaw", 0), b.get("yaw", 0)):
        r = math.radians(yaw)
        for ax in ((math.cos(r), math.sin(r)), (-math.sin(r), math.cos(r))):
            pa = [x * ax[0] + y * ax[1] for x, y in ca]; pb = [x * ax[0] + y * ax[1] for x, y in cb]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _axis_overlap(new: dict, o: dict, ax) -> float:
    pa = [x * ax[0] + y * ax[1] for x, y in obb_corners(new)]
    pb = [x * ax[0] + y * ax[1] for x, y in obb_corners(o)]
    return min(max(pa), max(pb)) - max(min(pa), min(pb))


def obb_penetration(a: dict, b: dict) -> float:   # (with_axis branch dropped)
    dz = (min(a["center"][2] + a["size"][2] / 2, b["center"][2] + b["size"][2] / 2)
          - max(a["center"][2] - a["size"][2] / 2, b["center"][2] - b["size"][2] / 2))
    axes = [ax for yaw in (a.get("yaw", 0), b.get("yaw", 0)) for r in (math.radians(yaw),)
            for ax in ((math.cos(r), math.sin(r)), (-math.sin(r), math.cos(r)))]
    return min([dz] + [_axis_overlap(a, b, ax) for ax in axes])


def same_cat_overlaps(objs: dict, new: dict, category: str, exclude=()) -> list:
    want = _canon_of(category)
    return [n for n, o in objs.items()
            if n not in exclude and _canon_of(o.get("category")) == want and _z_overlap(new, o) and obb_overlap_2d(new, o)]


def same_cat_penetrations(objs: dict, new: dict, category: str, exclude=()) -> list:
    want = _canon_of(category)
    hits = [(n, round(obb_penetration(new, o), 4)) for n, o in objs.items()
            if n not in exclude and _canon_of(o.get("category")) == want]
    return sorted([h for h in hits if h[1] > PUSH_EPS], key=lambda h: -h[1])


def legacy_drop(cand: dict, boxes: dict, shell: dict | None = None) -> dict | None:
    """The legacy chain's NEGATIVE outcomes for one candidate, in legacy order (with
    LEGACY_DROP_NO_SLOT_OVERLAP): a completed legacy decision (no Table add), not an incomplete chain. `boxes` = the list
    the candidate's chain ran against (seed boxes + desks accepted before it). -> {rule, against, why} | None.
      redetection_of   detected centre inside a same-category box footprint (same_cat_container) -> legacy retired it
      no_free_slot     detected centre inside a row member's interval AND the placed box overlaps a same-category box
      overlap_same_cat the placed (row-filled) box penetrates a same-category box -> legacy held it (never inserted)
    A row_occupied_by candidate whose placed box overlaps nothing was inserted by legacy; it stays a leftover here
    (chain_incomplete: no row gap) and goes to the VLM. Predicates are the legacy ones; no new number.
      layout_clash     (after the legacy rules) the add's own box (desk_box, else region_box = the box run.py would ask
                       and write) fails the layout validator's object clash check (layout_clashes) against a non-table box
                       -> not added, never asked. Tables stay with the legacy rules above. 'by' = layout_check (not a legacy
                       outcome).
      outside_room     (POST-HOC, one development room: an add whose desk-top points and
                       box lie past the wall, the layout validator's outside_room error no agent
                       move can fix) the add's own box centre is not over the floor plate (evidence.floor_mask, the in-room test
                       of the box-less add, surfaces.boxless_box) -> not added. Checked before layout_clash; needs `shell` (the
                       callers' layout shell); without one the rule is not evaluated. 'by' = layout_check."""
    la = cand.get("legacy_add") or {}
    red = la.get("redetection_of")
    if red:
        return {"rule": "redetection_of", "against": [red],
                "why": f"legacy: detected centre inside {red}'s footprint = re-detection of {red}, not added (RA:640-643)"}
    box = la.get("box")
    if box:
        occ = (la.get("row") or {}).get("row_occupied_by")
        if occ and LEGACY_DROP_NO_SLOT_OVERLAP:
            crowd = same_cat_overlaps(boxes, box, "table")
            if crowd:
                return {"rule": "no_free_slot", "against": list(dict.fromkeys([occ] + crowd)),
                        "why": f"legacy: no free row slot (detected centre inside {occ}'s interval) and the placed box overlaps "
                               f"same-category {crowd}, not added (RA:685-690)"}
        pen = same_cat_penetrations(boxes, box, "table") if LEGACY_DROP_NO_SLOT_OVERLAP else []
        if pen:
            return {"rule": "overlap_same_cat", "against": [n for n, _ in pen],
                    "why": f"legacy: placed box penetrates same-category {pen} (box depth m), held = not inserted (RA:694-704)"}
    own = cand.get("desk_box") or cand.get("region_box")  # the box run.py asks / writes for this add
    if own and shell is not None:  # outside_room (docstring)
        from .evidence import floor_mask
        fm = floor_mask(np.asarray(own["center"][:2], float), shell)
        if fm is not None and not bool(fm[0]):
            return {"rule": "outside_room", "by": "layout_check", "against": [],
                    "centre_xy": [round(float(x), 4) for x in own["center"][:2]],
                    "why": "layout validator outside_room: the add's box centre is not over the floor plate (evidence.floor_mask; "
                           "its points lie past a wall), not added"}
    hits = layout_clashes(own, boxes) if own else []
    if hits:
        return {"rule": "layout_clash", "by": "layout_check", "against": [n for n, _ in hits], "clash_m": hits,
                "why": f"layout validator object clash (layout/adjust.check, kind object_clash, CLASH_TOL / Z_BAND_TOL) of the add's "
                       f"box with non-table {hits} (clash depth m): the layout would reject it, not added"}
    return None


def _hull_xy(xy: np.ndarray) -> list:
    """Convex hull vertices of the region points (top-down xy, 1e-4 m rounding = the file precision). Every linear
    extreme of the points (face gap, reach, span in extend_of) is attained at a hull vertex. < 3 / collinear points -> all of them."""
    from scipy.spatial import ConvexHull, QhullError
    u = np.unique(np.round(np.asarray(xy, float), 4), axis=0)
    try:
        v = u[ConvexHull(u).vertices] if len(u) >= 3 else u
    except (QhullError, ValueError):
        v = u
    return [[float(a), float(b)] for a, b in v]


def extend_of(cand: dict, written: dict) -> dict | None:
    """A leftover Table add the VLM confirmed whose observed region continues a face of an existing same-category box is
    that box's own top running past its face (typically a 0.08-0.15 m strip past a table),
    so it CORRECTS that box instead of adding a new one. Called only after the VLM's yes (run.py reconcile): existence
    stays the VLM's, the geometry is the region's (depth).
    written = name -> box as it will be written (resize edit applied, accepted adds; "category" key). Region = the candidate's
    point hull (region.hull_xy). Per same-category box, per face: gap = how far the nearest region point lies past the face
    (negative = inside); the box's face = its largest gap, the box's separation = that gap; target = smallest separation (ties by
    name). Touch = separation <= merge_boxes.DEFAULT_VGAP (the touch distance correct.touch / merge_boxes.auto_groups use) AND every
    region point inside the face's span (|other-axis coordinate| <= half size) AND the farthest point past the face (reach) > 0.
    -> {"target", "axis", "side", "gap_m", "reach_m", "box_before", "box", "rule"}: the face moved out by reach (opposite face, the
    other axis, centre z and height kept = the box keeps its own measured top), else None. No new number."""
    from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
    H = np.asarray((cand.get("region") or {}).get("hull_xy") or [], float).reshape(-1, 2)
    if not len(H):
        return None
    best = None
    for n, b in sorted(written.items()):
        if n == cand.get("name") or _canon_of(str(b.get("category") or "")) != TOP_SURFACE_CANON:
            continue
        r = math.radians(float(b["yaw"])); ax = (np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)]))
        L = np.stack([(H - np.asarray(b["center"][:2], float)) @ a for a in ax], 1)
        h = (float(b["size"][0]) / 2, float(b["size"][1]) / 2)
        g, i, sg = max(((float((sg_ * L[:, i_]).min()) - h[i_], i_, sg_) for i_ in (0, 1) for sg_ in (1, -1)), key=lambda t: t[0])
        if best is None or g < best[0]:
            best = (g, n, i, sg, L, h, ax)
    if best is None:
        return None
    g, n, i, sg, L, h, ax = best
    j = 1 - i
    reach = float((sg * L[:, i]).max()) - h[i]
    if not (g <= MB.DEFAULT_VGAP and float(np.abs(L[:, j]).max()) <= h[j] and reach > 0):
        return None
    b = written[n]
    size = [float(v) for v in b["size"]]
    size[i] += reach
    c = np.asarray(b["center"][:2], float) + ax[i] * sg * reach / 2
    box = {"center": [round(float(c[0]), 4), round(float(c[1]), 4), round(float(b["center"][2]), 4)],
           "size": [round(v, 4) for v in size], "yaw": float(b["yaw"])}
    return {"target": n, "axis": i, "side": sg, "gap_m": round(g, 4), "reach_m": round(reach, 4),
            "box_before": {k: b[k] for k in ("center", "size", "yaw")}, "box": box,
            "rule": f"region points within merge_boxes.DEFAULT_VGAP ({MB.DEFAULT_VGAP} m) of {n}'s {'+-'[sg < 0]}{'xy'[i]} face and "
                    f"inside its span -> that face moved out to the farthest region point"}


def layout_clashes(box: dict, boxes: dict) -> list:
    """[(name, depth m)] of the non-table boxes in `boxes` that the layout validator's own clash check
    (layout/adjust.check -> Violation kind 'object_clash'; the same check layout/validation.inspect_layout runs) reports against
    `box` as a Table. Categories as the validator's shell sees them (rgbd_scene.layout_category; flag off = unchanged). Reuses
    the validator function and its tolerances; no new number."""
    from litereality_agent.pipeline.scene_init.layout.adjust import check
    from . import rgbd_scene as R
    me = "<add>"
    objs = {me: {"category": "table", **{k: box[k] for k in ("center", "size", "yaw")}}}
    objs.update({n: {**{k: o[k] for k in ("center", "size", "yaw")}, "category": R.layout_category(str(o.get("category") or ""))}
                 for n, o in boxes.items() if _canon_of(o.get("category")) != TOP_SURFACE_CANON})
    hits = {}
    for v in check({"objects": objs}):
        if v.kind == "object_clash" and me in (v.object, v.other):
            n = v.other if v.object == me else v.object
            hits[n] = max(hits.get(n, 0.0), round(float(v.magnitude), 4))
    return sorted(hits.items(), key=lambda h: (-h[1], h[0]))


def desk_band(fits: dict, floor_z: float) -> list | None:
    """LR-A (new composition, no new constant): desk-top band = [min, max] of the seed tables' measured top heights
    (tabletop_extent modal height) +- TT_SLAB_M. Tables whose tabletop_extent errored are not used."""
    zs = [r["z_top_rel_floor"] for r in fits.values()
          if r.get("z_top_rel_floor") is not None and not str(r.get("abstain") or "").startswith("tabletop:")]
    return [floor_z + min(zs) - TT_SLAB_M, floor_z + max(zs) + TT_SLAB_M] if zs else None


# $LR_SEED_DESK_BAND_TOPS (default off; read here only). desk_band is the ENVELOPE [min, max] of every seed table's measured top
# (+- TT_SLAB_M); one tall top (0.975 m) stretches it over a height range with no desk in it, so a window ledge can become an
# "empty desk top" region. On: a band point must lie within TT_SLAB_M of SOME measured
# seed top (union of per-top bands, desk_band_tops); no new constant. Off = the envelope.
DESK_TOPS_ENV = "LR_SEED_DESK_BAND_TOPS"


def desk_tops_on() -> bool:
    v = os.environ.get(DESK_TOPS_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${DESK_TOPS_ENV}={v!r} not in ('', '0', '1')")
    return v == "1"


def desk_band_tops(fits: dict, floor_z: float) -> list | None:
    """The same measured tops as desk_band, one [top - TT_SLAB_M, top + TT_SLAB_M] interval each (merged when they overlap)."""
    zs = sorted(r["z_top_rel_floor"] for r in fits.values()
                if r.get("z_top_rel_floor") is not None and not str(r.get("abstain") or "").startswith("tabletop:"))
    out = []
    for z in zs:
        lo, hi = floor_z + z - TT_SLAB_M, floor_z + z + TT_SLAB_M
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out or None


# $LR_SEED_DESK_PATCH (default off; read here only). False desk adds in empty spots came from two sources: ledges (window wall or a
# taller object: vertical surfaces rise above 64-100 % of their columns) and an existing table's own top past its seed box (80 %
# of the columns border a same-height top). True desk adds are open above (<= 6 %) and border an existing
# table on one edge only (<= 10 %). Rule: a candidate patch is not a new desk top when MOST of its columns
#   backed     have a vertical surface point within (top + TT_SLAB_M, top + PATCH_BACK_H_M] (sill / ledge / shelf of something taller)
#   edge_strip border (8-neighbour or same column) a band point within TT_SLAB_M of its top inside a seed table box (grown by
#              CLUSTER_VOXEL_M, the _split_region ownership) = that table's own top past its box (a resize matter, not an add).
# A removed candidate is recorded (info["desk_patch_removed"] -> run.py decisions rows), never dropped silently. Off = no test.
DESK_PATCH_ENV = "LR_SEED_DESK_PATCH"
PATCH_VERT_NZ = 0.3  # arbitrary: |n_z| below this = a vertical surface point
PATCH_BACK_H_M = 1.0  # arbitrary: height above the patch top searched for a vertical surface
PATCH_MAJORITY = 0.5  # arbitrary: "most of the patch's columns" = strictly more than this fraction


def desk_patch_on() -> bool:
    v = os.environ.get(DESK_PATCH_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${DESK_PATCH_ENV}={v!r} not in ('', '0', '1')")
    return v == "1"


def _col_key(ij) -> np.ndarray:   # LR-A: (n, 2) int column ids -> one int64 each (|i|, |j| < 2**20, as _enc)
    ij = np.asarray(ij, np.int64).reshape(-1, 2)
    return (ij[:, 0] + (1 << 20)) * (1 << 21) + (ij[:, 1] + (1 << 20))


def desk_patch_check(cols, top_z: float, pts_col, pts_z, pts_vert, tab_col, tab_z, tab_name) -> dict:
    """cols = the patch's xy column ids on the CLUSTER_VOXEL_M grid (unique, (n, 2)); top_z = its modal top (world z).
    pts_* = every fused point's column key / z / vertical flag; tab_* = band points inside a seed table box (column key, z, box name).
    -> {n_cols, backed_frac, edge_frac, edge_of, rule (None | 'backed' | 'edge_strip'), why}."""
    cols = np.asarray(cols, np.int64).reshape(-1, 2)
    ck = _col_key(cols)
    up = pts_vert & (pts_z > top_z + TT_SLAB_M) & (pts_z <= top_z + PATCH_BACK_H_M)
    backed = np.isin(ck, pts_col[up])
    same = np.abs(tab_z - top_z) <= TT_SLAB_M
    nbr = [_col_key(cols + np.array([a, b])) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    edge = np.zeros(len(cols), bool); edge_of = {}
    for n in sorted(set(tab_name[same].tolist())):
        tc = tab_col[same & (tab_name == n)]
        hit = np.any([np.isin(k, tc) for k in nbr], axis=0)
        if hit.any():
            edge |= hit; edge_of[n] = int(hit.sum())
    bf, ef = round(float(backed.mean()), 4), round(float(edge.mean()), 4)
    rule = "backed" if bf > PATCH_MAJORITY else ("edge_strip" if ef > PATCH_MAJORITY else None)
    why = None
    if rule == "backed":
        why = (f"desk patch rule: {bf:.0%} of its {len(cols)} columns have a vertical surface (|n_z| < {PATCH_VERT_NZ}) rising within "
               f"{PATCH_BACK_H_M} m above its top (> {PATCH_MAJORITY:.0%}): a ledge / sill of something taller, not a free desk top")
    elif rule == "edge_strip":
        why = (f"desk patch rule: {ef:.0%} of its {len(cols)} columns border a same-height (+-{TT_SLAB_M} m) top inside seed table(s) "
               f"{edge_of} (> {PATCH_MAJORITY:.0%}): that table's own top past its box, not a new desk")
    return {"n_cols": int(len(cols)), "backed_frac": bf, "edge_frac": ef, "edge_of": edge_of, "rule": rule, "why": why,
            "params": {"PATCH_VERT_NZ": PATCH_VERT_NZ, "PATCH_BACK_H_M": PATCH_BACK_H_M, "PATCH_MAJORITY": PATCH_MAJORITY,
                       "TT_SLAB_M": TT_SLAB_M, "CLUSTER_VOXEL_M": CLUSTER_VOXEL_M}}


def add_candidates(P, N, boxes: dict, floor_z: float, band: list, frames: dict, desks=(),
                   chain_boxes: dict | None = None, s3: dict | None = None, tops: list | None = None) -> tuple[list, dict, np.ndarray]:
    """chain_boxes (run.py $LR_SEED_ADD_AFTER_RESIZE): the box list desk_chain reads (None = `boxes`); the region split
    always reads `boxes`, so the candidate set and names do not change. s3 ($LR_SEED_S3_NEIGHBOUR): passed to desk_chain.
    LR-A: region = horizontal fused points (|n_z| > TT_UP_NZ) in the desk-top band, on the CLUSTER_VOXEL_M grid (legacy region
    = frame_diff voxels unexplained by the render; no render exists at the seed). _split_region with category 'table'.
    Per sub-region: n_points = fused points in its voxels, height = their modal top (1 cm bins), box grounded on
    the floor (_grounded with floor support; the legacy doctor's _support_under not ported), then extent_fit on that box."""
    sl = (np.abs(N[:, 2]) > TT_UP_NZ) & (P[:, 2] >= band[0]) & (P[:, 2] <= band[1])
    if tops is not None:  # $LR_SEED_DESK_BAND_TOPS: only points at the height of some measured seed top
        sl &= np.any([(P[:, 2] >= lo) & (P[:, 2] <= hi) for lo, hi in tops], axis=0)
    Ps = P[sl]
    K, inv = np.unique(np.floor(Ps / CLUSTER_VOXEL_M).astype(np.int64), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    # (1) noise: the judge's keep rule on the region voxels BEFORE the split.
    #     The unfiltered split (same ADD# names) is kept only to record where each went and by which rule.
    # (2) geometry: the legacy add chain (legacy_add_box) at the sub-region's world aabb, then extent_fit on that box;
    #     height = extent_fit's z_top_rel_floor.
    # No new accept / reject: every surviving sub-region is listed and ranked by n_views x area for the later VLM photo check.
    # Both boxes are kept per candidate: region_box (PCA footprint + yaw, region top) and desk_box (legacy table-add
    # chain). Which one is the candidate's box is a photo decision (VLM later; `desks` = names already judged desks on photos), not a rule.
    VM = float(CLUSTER_VOXEL_M)
    sup = region_support(K, frames)
    keep = sup["keep"]
    _, info0 = _split_region(K, boxes, "table", floor_z)
    olds = info0.get("subregions") or []
    lab_old = np.full(len(K), -1)
    for i, s in enumerate(olds):
        lab_old[s["_mask"]] = i
    kidx = np.flatnonzero(keep)
    _, info = _split_region(K[kidx], boxes, "table", floor_z)
    subs = info.get("subregions") or []
    lab_new = np.full(len(K), -1)
    names = {}   # new sub-region -> the 08 name holding most of its voxels (a second piece of one 08 candidate gets '.2')
    for j, s in enumerate(subs):
        lab_new[kidx[s["_mask"]]] = j
        ov = lab_old[kidx[s["_mask"]]]; ov = ov[ov >= 0]
        base = f"ADD{int(np.bincount(ov).argmax())}" if len(ov) else "ADDn"
        nm, k = base, 1
        while nm in names.values():
            k += 1; nm = f"{base}.{k}"
        names[j] = nm
    trace = []
    for i, s in enumerate(olds):
        m = s.pop("_mask")
        hit = sorted({names[int(x)] for x in lab_new[m] if x >= 0})
        rec = {"name08": f"ADD{i}", "center_xy": s["center_xy"], "footprint_m": s["footprint_m"], "n_voxels": int(m.sum()),
               "n_in_opened": int((m & sup["in_opened"]).sum()), "n_keep": int((m & keep).sum()), "max_nf": int(sup["nf"][m].max())}
        if hit:
            rec["kept_as"] = hit
        elif rec["n_in_opened"] == 0:
            rec["removed_by"] = "EDGE_OPEN_PX opening (SJ:100, SJ:462-465): no pixel of the opened per-frame mask lands in its voxels"
        elif rec["n_keep"] == 0:
            rec["removed_by"] = (f"CLUSTER_MIN_FRAMES (SJ:102, SJ:490): at most {rec['max_nf']} frame(s) support any of its voxels "
                                 f"(< {CLUSTER_MIN_FRAMES})")
        else:
            rec["removed_by"] = (f"CLUSTER_MIN_EXTENT_M (SJ:103 via MA:130): its {rec['n_keep']} kept voxel(s) form no unowned component "
                                 f">= {CLUSTER_MIN_EXTENT_M} m")
        trace.append(rec)
    out = []
    patch = desk_patch_on()  # $LR_SEED_DESK_PATCH: inputs of desk_patch_check, once per scan
    if patch:
        p_col = _col_key(np.floor(P[:, :2] / VM)); p_vert = np.abs(N[:, 2]) < PATCH_VERT_NZ
        t_in = {n: in_obb(Ps, o, VM) for n, o in boxes.items() if _canon_of(str(o.get("category") or "")) == TOP_SURFACE_CANON}
        t_idx = np.concatenate([np.flatnonzero(m) for m in t_in.values()]) if t_in else np.zeros(0, int)
        t_nm = np.concatenate([np.full(int(m.sum()), n, dtype=object) for n, m in t_in.items()]) if t_in else np.zeros(0, object)
        t_col = _col_key(np.floor(Ps[t_idx, :2] / VM)); t_z = Ps[t_idx, 2]
        removed = []
    for j, s in enumerate(subs):
        m = np.zeros(len(K), bool); m[kidx[s.pop("_mask")]] = True
        pts = m[inv]
        V = (K[m] + 0.5) * VM
        lo, hi = V.min(0) - VM / 2, V.max(0) + VM / 2
        det_c, det_s = [round(float(x), 4) for x in (lo + hi) / 2], [round(float(x), 4) for x in hi - lo]
        h, e = np.histogram(Ps[pts, 2], bins=np.arange(band[0], band[1] + 0.01, 0.01))
        hreg = float(e[h.argmax()] + 0.005) - floor_z
        n_views = int(sup["nfm"][m].any(0).sum())
        area = len(np.unique(K[m][:, :2], axis=0)) * VM * VM   # occupied CLUSTER_VOXEL_M columns (top-down)
        name = names[j]
        rbox = {"center": [s["center_xy"][0], s["center_xy"][1], round(floor_z + hreg / 2, 4)],   # 08 box (region measurement)
                "size": [s["footprint_m"][0], s["footprint_m"][1], round(hreg, 4)], "yaw": s["axis_yaw_deg"]}
        if patch:  # $LR_SEED_DESK_PATCH: a backed ledge / an existing table's edge strip is not a desk candidate
            dp = desk_patch_check(np.unique(K[m][:, :2], axis=0), floor_z + hreg, p_col, P[:, 2], p_vert, t_col, t_z, t_nm)
            if dp["rule"]:
                removed.append({"name": name, "region_box": rbox, "n_points": int(pts.sum()), "n_views": n_views,
                                "area_m2": round(area, 4), "top_rel_floor": round(hreg, 4), "desk_patch": dp})
                continue
        ch = desk_chain(P, N, boxes if chain_boxes is None else chain_boxes, floor_z, frames, name, det_c, det_s, s3=s3)
        fin = ch["desk_box"]
        shown = "desk" if (name in desks and fin) else "region"
        b = fin if shown == "desk" else rbox
        out.append({"name": name, "shown": shown, **{k: b[k] for k in ("center", "size", "yaw")},
                    "n_points": int(pts.sum()), "n_views": n_views, "area_m2": round(area, 4), "support_x_area": round(n_views * area, 4),
                    "region_box": rbox,
                    "region": {**{k: s[k] for k in ("center_xy", "footprint_m", "axis_yaw_deg", "z_above_floor_m", "n_voxels", "n_free",
                                                     "claimed_from")}, "top_rel_floor": round(hreg, 4), "aabb_centre": det_c, "aabb_size": det_s,
                               "hull_xy": _hull_xy(Ps[pts, :2])},  # the region points' extremes, read by extend_of
                    **({"desk_patch": dp} if patch else {}), **ch})
    out.sort(key=lambda a: -a["support_x_area"])
    for r, a in enumerate(out):
        a["rank"] = r
    info["subregions"] = [{k: v for k, v in s.items() if k != "_mask"} for s in subs]
    info["region_support"] = {"n_voxels": int(len(K)), "n_in_opened": int(sup["in_opened"].sum()), "n_keep": int(keep.sum()),
                              "rule": "SJ:462-490 keep rule (majority nf > na not ported: no render at the seed)"}
    info["candidates_08"] = trace
    if patch:  # recorded (run.py writes one decisions row each)
        info["desk_patch_removed"] = removed
    return out, info, Ps


def measure(scan_dir, scene_data_dir, objects_pkl, log=print, desks=()) -> dict:
    """Both measurements on one scan. Private arrays (_band_pts, _shell, _boxes) are for the plot only."""
    import pickle

    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.scene_init.layout.adapter import shell_from_scene_data

    from .evidence import seed_boxes, sha256_file
    ids = frames_a(scan_dir)
    scan = Scan(str(scan_dir))
    shell = shell_from_scene_data(scene_data_dir)
    fz = float(shell["floor_z"])
    boxes = seed_boxes(pickle.load(open(objects_pkl, "rb")))
    P, N, frames = fuse(scan, ids, log=log)
    fits = {n: extent_fit(P, N, n, boxes, fz, frames) for n, o in boxes.items() if is_top_surface(o)}
    band = desk_band(fits, fz)
    adds, info, Ps = add_candidates(P, N, boxes, fz, band, frames, desks,
                                    tops=desk_band_tops(fits, fz) if desk_tops_on() else None) if band else ([], {"abstain": "no seed table top measured"},
                                                                                np.zeros((0, 3)))
    return {"frame": "layout SHELL Z-up world (x, y horizontal, z up); size = [along yaw, across, height]; yaw deg",
            "sources": {"scan_a": str(Path(scan_dir).resolve()), "frame_ids": ids, "objects_pkl": str(objects_pkl),
                        "objects_sha256": sha256_file(objects_pkl), "scene_data": str(scene_data_dir)},
            "params": {**TT_PARAMS, "VOXEL_M": VOXEL_M, "SDF_TRUNC_M": SDF_TRUNC_M, "DEPTH_MAX_M": DEPTH_MAX_M,
                       "NORMAL_RADIUS_VOX": NORMAL_RADIUS_VOX, "NORMAL_MAX_NN": NORMAL_MAX_NN, "FS_TOL_M": FS_TOL_M,
                       "CLUSTER_VOXEL_M": CLUSTER_VOXEL_M, "CLUSTER_MIN_EXTENT_M": CLUSTER_MIN_EXTENT_M,
                       "TOL_REL": TOL_REL, "TOL_MIN_M": TOL_MIN_M, "EDGE_OPEN_PX": EDGE_OPEN_PX,
                       "CLUSTER_MIN_FRAMES": CLUSTER_MIN_FRAMES, "PUSH_EPS": PUSH_EPS},
            "floor_z": fz, "n_fused_points": int(len(P)),
            "desk_band_z": [round(b, 4) for b in band] if band else None,
            "desk_band_rel_floor": [round(b - fz, 4) for b in band] if band else None, "n_band_points": int(len(Ps)),
            "add_candidates": adds, "split_region_info": info, "extent_fits": fits,
            "_band_pts": Ps, "_shell": shell, "_boxes": boxes}


def plot(res: dict, path: Path) -> None:
    """Top-down, no text: light grey dots = horizontal fused points in the desk-top band, dark grey lines = RoomPlan walls,
    grey outlines = seed boxes, orange = add candidates, blue = extent-fit proposals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rect(c, s, yaw):
        y = math.radians(yaw)
        u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
        return np.array([np.asarray(c[:2]) + a * s[0] / 2 * u + b * s[1] / 2 * v for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]])

    fig, ax = plt.subplots(figsize=(10, 10), dpi=120)
    q = res["_band_pts"]
    ax.scatter(q[:, 0], q[:, 1], s=0.4, c="#c8c8c8", linewidths=0)
    for w in res["_shell"]["walls"].values():
        ax.plot([w["start"][0], w["end"][0]], [w["start"][1], w["end"][1]], c="#606060", lw=2)
    for b in res["_boxes"].values():
        r = rect(b["center"], b["size"], b["yaw"]); ax.plot(r[:, 0], r[:, 1], c="#8c8c8c", lw=1.2)
    for a in res["add_candidates"]:
        if a.get("center") is None:   # no legacy add box (no donor)
            continue
        r = rect(a["center"], a["size"], a["yaw"]); ax.plot(r[:, 0], r[:, 1], c="#ff7f0e", lw=2.5)
    for f in res["extent_fits"].values():
        if f.get("proposal"):
            b = f["proposal"]["box"]; r = rect(b["center"], b["size"], b["yaw"]); ax.plot(r[:, 0], r[:, 1], c="#1f77b4", lw=2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ── the box of a box-less add, measured by code ────────────────────────────────
# Input = the proposal question's rectangles (seed_edit/ask.py boxless_prompt: a pixel mark per photo, never a size). Reused,
# not copied: stage1/harness/measure.py (region_box: multi-view votes, voxels seen from >= 2 frames, yaw_obb, wall
# clip, floor snap inside the layout's support band; Frames = the capture depth grid with the conf / range rule; near_wall = the
# 5 cm wall band; floor_shift = the per-frame floor reference; NOT part of this release: a box-less add stops with
# FileNotFoundError) and stage1/rgbd_scene/build_inputs.py thin_wall_box (a wall-
# attached thing flush on the wall plane, depth = median of its room-facing points). Both are loaded from THIS code tree.
# The mark's points = valid depth inside the
# rectangle minus the shell bands (floor / ceiling within FREE_TOL_M, the 5 cm wall band) minus the points inside a box the
# pipeline already has (they are that box's object); those other-box points vote "out" (measure.view_votes rule).
BOXLESS_SIZE_RULE = ("estimated box (no multi-view depth evidence): anchor = the 3D point the photos agree on ("
                     "boxless_clusters: from a rectangle's own depth / rectangle depth / the named plane / two crossed centre "
                     "rays, seen inside >= 2 rectangles, not hidden, in the room scope; a depth point outside the room scope = seen "
                     "through glass, not a candidate [POST-HOC]); size per axis (points_size) = the "
                     "rectangle at the anchor depth for along / height, the percentile extent of the thing's own depth points "
                     "at the anchor depth across their main horizontal direction (floor-band points kept for a floor thing: a "
                     "flat thing's height = its points, flat stays flat); fewer points: the rectangle at the anchor depth with depth = min(width, "
                     "height) (arbitrary); bottom on the floor when it rests on the floor; every axis marked estimated")
_TOOLS: dict = {}


class NoPlace(Exception):
    """A box-less add with no rectangle that code can place (no usable depth and no plane hit in any photo).
    .record = the per-frame measurement record (kept by the caller on its no_place row)."""

    def __init__(self, msg: str, record: dict | None = None):
        super().__init__(msg)
        self.record = record


def stage1_tool(rel: str):
    """stage1/<rel> of THIS code tree, loaded once."""
    import importlib.util
    if rel not in _TOOLS:
        tool = Path(__file__).resolve().parents[6] / "stage1" / rel
        if not tool.is_file():
            raise FileNotFoundError(f"stage1 tool missing: {tool}")
        spec = importlib.util.spec_from_file_location("_lra_tool_" + rel.replace("/", "_").replace(".py", ""), tool)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TOOLS[rel] = mod
    return _TOOLS[rel]


def _ray(cam: dict, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """World ray (origin, unit dir) of jpg pixel (u, v): inverse of measure.project (Blender camera, z backward)."""
    d = np.array([(u - cam["cx"]) / cam["fx"], (cam["cy"] - v) / cam["fy"], -1.0])
    w = cam["M"][:3, :3] @ d
    return cam["M"][:3, 3].copy(), w / np.linalg.norm(w)


def _at_depth(cam: dict, u: float, v: float, z: float) -> np.ndarray:
    """World point of jpg pixel (u, v) at camera depth z (measure.Frames.points math)."""
    Pc = np.array([(u - cam["cx"]) / cam["fx"] * z, (cam["cy"] - v) / cam["fy"] * z, -z, 1.0])
    return (cam["M"] @ Pc)[:3]


def _plane_hit(o: np.ndarray, d: np.ndarray, rests: str, shell: dict) -> float | None:
    """Camera depth scale t (o + t d) of the ray's hit on the plane the answer names; None when it misses."""
    if rests in ("floor", "ceiling"):
        z = float(shell["floor_z"] if rests == "floor" else shell["ceiling_z"])
        return (z - o[2]) / d[2] if abs(d[2]) > 1e-6 and (z - o[2]) / d[2] > 0 else None
    if rests == "wall":
        best = None
        for w in (shell.get("walls") or {}).values():
            a, b = np.asarray(w["start"], float), np.asarray(w["end"], float)
            t_ = b - a
            n = np.array([-t_[1], t_[0]])
            den = float(d[:2] @ n)
            if abs(den) < 1e-9:
                continue
            t = float((a - o[:2]) @ n) / den
            q = o[:2] + t * d[:2]
            s = float((q - a) @ t_) / float(t_ @ t_)
            if t > 0 and 0.0 <= s <= 1.0 and (best is None or t < best):
                best = t
        return best
    return None


# The photos of one request must show the SAME thing.
# Each photo's rectangle gives 3D candidate points (its own depth points along the rectangle centre ray, else the rectangle's
# depth; the plane the answer names; two rectangle-centre rays that cross at >= AGREE_MIN_ANGLE_DEG). A candidate is seen by a
# photo when it projects inside that photo's rectangle (grown by AGREE_GROW of its size, >= AGREE_MIN_PX), in front of the
# camera, not hidden behind that photo's depth (nearer by > max(VIS_TOL_M, VIS_TOL_REL * z)) and inside the room scope
# (evidence.footprint; a wall item also within the wall band). The photos that see one common candidate form a group (>= 2
# photos = one thing, anchor = that candidate); no group -> no box (NoPlace with the record). The same check the person mask got in 3D (a mark is kept only where another view confirms it).
# LIMIT: with no valid depth in the photos, two centre rays that cross (>= AGREE_MIN_ANGLE_DEG) always agree, so two
# different things marked in two depth-less photos can still form a group.
# Values marked [arbitrary] were set before any test, not fitted.
AGREE_GROW = 0.25            # [arbitrary] rectangle growth per side, share of its size
AGREE_MIN_PX = 24.0          # [arbitrary] ... at least this many jpg pixels (1920 x 1440 photos)
AGREE_MIN_ANGLE_DEG = 15.0   # [arbitrary] two centre rays are crossed only above this angle (below: depth along them unbounded)
VIS_TOL_M, VIS_TOL_REL = 0.30, 0.15   # [arbitrary] hidden = the photo's depth there is nearer by more than max(these)


def _to_jpg(cam: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points -> jpg pixel (u, v) and camera depth z (inverse of _ray / _at_depth)."""
    Pc = (np.c_[X, np.ones(len(X))] @ np.linalg.inv(cam["M"]).T)[:, :3]
    z = -Pc[:, 2]
    zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return np.c_[cam["cx"] + cam["fx"] * Pc[:, 0] / zz, cam["cy"] - cam["fy"] * Pc[:, 1] / zz], z


def _sees(v: dict, X: np.ndarray) -> bool:
    """Photo v (per-frame dict of boxless_box) sees the 3D point X: inside its grown rectangle, in front, not hidden."""
    uv, z = _to_jpg(v["cam"], X[None])
    if z[0] <= 0.1:
        return False
    x0, y0, x1, y1 = v["rect"]
    gx, gy = max(AGREE_GROW * (x1 - x0), AGREE_MIN_PX), max(AGREE_GROW * (y1 - y0), AGREE_MIN_PX)
    u, vv = float(uv[0, 0]), float(uv[0, 1])
    if not (x0 - gx <= u <= x1 + gx and y0 - gy <= vv <= y1 + gy):
        return False
    dd = v["cam"]["depth"]
    h, w = dd.shape
    i, j = int(np.clip(vv * h / v["cam"]["H"], 0, h - 1)), int(np.clip(u * w / v["cam"]["W"], 0, w - 1))
    win = dd[max(0, i - 2):i + 3, max(0, j - 2):j + 3]
    win = win[win > 0]
    if not len(win):   # no depth at the point: the rectangle's own depth is the surface the photo shows there
        win = dd[v["inr"] & (dd > 0)]
    return not (len(win) and float(np.median(win)) < z[0] - max(VIS_TOL_M, VIS_TOL_REL * z[0]))


def _off_centre(v: dict, X: np.ndarray) -> float:
    """How far X projects from the rectangle centre, in rectangle half-sizes (0 = centre, 1 = edge)."""
    uv, _ = _to_jpg(v["cam"], X[None])
    x0, y0, x1, y1 = v["rect"]
    return float(max(abs(uv[0, 0] - (x0 + x1) / 2) / max((x1 - x0) / 2, 1.0), abs(uv[0, 1] - (y0 + y1) / 2) / max((y1 - y0) / 2, 1.0)))


def _candidates(per: dict, rests: str | None, shell: dict, support_tops=None) -> list[dict]:
    """3D candidate points of every photo's rectangle (module comment above) -> [{X, frame(s), how}]."""
    from .evidence import footprint
    out = []
    for f, v in per.items():
        cam, (x0, y0, x1, y1) = v["cam"], v["rect"]
        uc, vc = (x0 + x1) / 2, (y0 + y1) / 2
        o, d = _ray(cam, uc, vc)
        dd = cam["depth"]
        if v["mine"].any():
            mz = -((np.c_[v["P"][v["mine"]], np.ones(int(v["mine"].sum()))] @ np.linalg.inv(cam["M"]).T)[:, 2])
            out.append({"X": _at_depth(cam, uc, vc, float(np.median(mz))), "frames": [f], "how": "own points"})
        hz = dd[v["inr"] & (dd > 0)]
        if len(hz):
            out.append({"X": _at_depth(cam, uc, vc, float(np.median(hz))), "frames": [f], "how": "rectangle depth"})
        t = _plane_hit(o, d, rests or "", shell)
        if t is not None:
            out.append({"X": o + t * d, "frames": [f], "how": f"{rests} plane"})
        for nm, top in (support_tops or {}).items():   # set by the support rule (on_furniture), else empty
            t = top(o, d)
            if t is not None:
                out.append({"X": o + t * d, "frames": [f], "how": f"top of {nm}"})
    fs = sorted(per)
    for a_ in range(len(fs)):
        for b_ in range(a_ + 1, len(fs)):
            f, g = fs[a_], fs[b_]
            (o1, d1), (o2, d2) = (_ray(per[k]["cam"], (per[k]["rect"][0] + per[k]["rect"][2]) / 2,
                                       (per[k]["rect"][1] + per[k]["rect"][3]) / 2) for k in (f, g))
            b = float(d1 @ d2)
            if math.degrees(math.acos(min(1.0, abs(b)))) < AGREE_MIN_ANGLE_DEG:
                continue
            w0 = o1 - o2
            den = 1.0 - b * b
            t1, t2 = (b * float(d2 @ w0) - float(d1 @ w0)) / den, (float(d2 @ w0) - b * float(d1 @ w0)) / den
            if t1 > 0.2 and t2 > 0.2:
                out.append({"X": (o1 + t1 * d1 + o2 + t2 * d2) / 2, "frames": [f, g], "how": "crossed centre rays"})
    walls = shell.get("walls") or {}
    M = stage1_tool("harness/measure.py")
    for c in out:
        X = np.asarray(c["X"], float)
        ok = bool(footprint(X[None], shell)[0][0])
        if not ok and rests == "wall" and walls:   # a wall item sits on the wall line: the wall band counts as in the room
            ok = bool(M.near_wall(X[None, :2], walls).any()) and shell["floor_z"] < X[2] < shell["ceiling_z"]
        c["in_room"] = ok
        c["seen_by"] = sorted(f for f, v in per.items() if _sees(v, X)) if ok else []
    return out


_HOW_RANK = ("own points", "rectangle depth", "crossed centre rays")


def boxless_clusters(per: dict, rests: str | None, shell: dict, support_tops=None) -> tuple[list[dict], list[dict]]:
    """Groups of photos that see ONE common 3D point (>= 2 photos each), best first -> (groups [{frames, anchor, how, seen_by,
    off_centre}], candidates). Greedy: the candidate seen by most photos (then the smallest mean distance from the rectangle
    centres, then own points > rectangle depth > crossed rays > plane) makes a group of the photos that see it; those photos are
    taken out and the next group is formed from the rest. A chain (A sees B's point, B sees C's) is not one group."""
    cands = _candidates(per, rests, shell, support_tops)
    for c in cands:
        c["off_centre"] = round(float(np.mean([_off_centre(per[f], np.asarray(c["X"], float)) for f in c["seen_by"]])), 3) \
            if c["seen_by"] else None
    left, groups = set(per), []
    while True:
        pool = [c for c in cands if len(set(c["seen_by"]) & left) >= 2]
        if not pool:
            break
        best = max(pool, key=lambda c: (len(set(c["seen_by"]) & left), -float(np.mean([_off_centre(
            per[f], np.asarray(c["X"], float)) for f in set(c["seen_by"]) & left])),
            -(_HOW_RANK.index(c["how"]) if c["how"] in _HOW_RANK else len(_HOW_RANK)),
            sum(int(per[f]["mine"].sum()) for f in c["frames"])))
        fs = sorted(set(best["seen_by"]) & left)
        groups.append({"frames": fs, "anchor": [float(x) for x in best["X"]], "how": best["how"], "from_frames": best["frames"],
                       "seen_by": fs, "off_centre": round(float(np.mean([_off_centre(per[f], np.asarray(best["X"], float))
                                                                          for f in fs])), 3)})
        left -= set(fs)
    return groups, cands


# depth = min(width, height) makes a 0.81 m column of a partition and a 0.6 m block of a
# rug, so: size per axis from the thing's own depth points: the valid points inside the group's rectangles at the anchor's
# camera depth +- max(PTS_DEPTH_M, PTS_DEPTH_REL z) (not near a wall, not inside a box the pipeline has; for a thing resting
# on the floor the floor-band points are kept, so a flat thing measures flat). >= PTS_MIN points: yaw = their main horizontal
# direction (PCA, when the spread ratio > PTS_PCA_RATIO, else the rectangle direction); across = their PTS_LO..PTS_HI
# percentile extent on that axis; along / height = the rectangle at the anchor depth, except height of a flat floor thing =
# its points' extent; centre = the group's anchor (bottom on the floor for a floor thing). Fewer points: the rectangle rule
# (across = min(width, height), marked in the record). POST-HOC: taking all three axes and the centre from the
# points shrank fans / partitions whose depth misses glass and grilles. Every axis stays "estimated" (one face of a thing may be
# all the points see). [arbitrary] values set before the replay of this rule.
PTS_DEPTH_M, PTS_DEPTH_REL = 0.25, 0.15   # [arbitrary]
PTS_MIN = 30                              # [arbitrary]
PTS_PCA_RATIO = 1.5                       # [arbitrary]
PTS_LO, PTS_HI = 5, 95                    # [arbitrary]


def points_size(per: dict, anchor, rests: str | None, fz: float, yaw0_deg: float, rect_size) -> dict | None:
    """The per-axis size of the comment above -> {"box", "n_points", "frames", "pca"} or None (fewer than PTS_MIN points)."""
    A = np.asarray(anchor, float)
    pts, used = [], []
    for f, v in per.items():
        cam = v["cam"]
        za = float(_to_jpg(cam, A[None])[1][0])
        keep = v["mine"] | (v["band"] & ~v["other"] & (np.abs(v["P"][..., 2] - fz) <= FREE_TOL_M) if rests == "floor" else v["mine"])
        P = v["P"][keep]
        if not len(P):
            continue
        z = _to_jpg(cam, P)[1]
        P = P[np.abs(z - za) <= max(PTS_DEPTH_M, PTS_DEPTH_REL * za)]
        if len(P):
            pts.append(P)
            used.append(int(f))
    if not pts or sum(len(p) for p in pts) < PTS_MIN:
        return None
    P = np.concatenate(pts)
    # agreement decides where, the thing's own points of every photo its extent: a point
    # another photo of the group sees EMPTY (visible there, nothing in front, outside that photo's rectangle; measure.seen_empty)
    # is not the thing (glass background, clutter beside it). Kept when >= PTS_MIN points stay, else all (recorded).
    M = stage1_tool("harness/measure.py")
    emp = M.seen_empty(P, [(f, v["cam"], v["inr"], np.zeros_like(v["inr"])) for f, v in per.items()])
    n_all = int(len(P))
    if int((emp == 0).sum()) >= PTS_MIN:
        P = P[emp == 0]
    xy = P[:, :2] - P[:, :2].mean(0)
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    ratio = float(math.sqrt(max(ev[1], 1e-12) / max(ev[0], 1e-12)))
    yaw = math.degrees(math.atan2(evec[1, 1], evec[0, 1])) % 180.0 if ratio > PTS_PCA_RATIO else float(yaw0_deg)
    yr = math.radians(yaw)
    ax, ay = np.array([math.cos(yr), math.sin(yr)]), np.array([-math.sin(yr), math.cos(yr)])
    la, lb = P[:, :2] @ ax, P[:, :2] @ ay
    lo = [np.percentile(t, PTS_LO) for t in (la, lb, P[:, 2])]
    hi = [np.percentile(t, PTS_HI) for t in (la, lb, P[:, 2])]
    flat = rests == "floor" and float(np.percentile(P[:, 2], PTS_HI)) - fz <= FREE_TOL_M
    if rests == "floor":
        lo[2] = fz
    pts_size = [max(float(hi[k] - lo[k]), 0.02) for k in range(3)]
    # along = the rectangle's width at the anchor depth (the silhouette the photos show; depth points miss glass, grilles,
    # thin rods); height = the rectangle's height there, except a FLAT floor thing (its points all in the floor band), whose
    # rectangle height is only perspective; across = the points' extent (the axis no rectangle bounds): thin stays thin.
    size = [max(float(rect_size[0]), 0.02), pts_size[1], pts_size[2] if flat else max(float(rect_size[2]), 0.02)]
    A2 = np.asarray(anchor, float)
    cz = (fz + size[2] / 2) if rests == "floor" else float(A2[2])
    return {"box": {"center": [float(A2[0]), float(A2[1]), float(cz)], "size": size, "yaw": yaw}, "n_points": int(len(P)),
            "frames": used, "n_points_before_empty_check": n_all, "pca_ratio": round(ratio, 2), "points_extent": [round(x, 3) for x in pts_size], "flat": bool(flat),
            "axis_from": ["rectangle", "points", "points (flat)" if flat else "rectangle"]}


# A thing on furniture needs a plane to hit: for
# rests on_furniture the top face of every box the pipeline has is a plane (its ray hit inside the box's footprint), and the
# placed box stands on the support the parent placement uses (correct.support_levels: the floor and the tops of the boxes
# under its footprint; the highest one not above the anchor + SUPPORT_TOL_M).
SUPPORT_TOL_M = 0.05   # [arbitrary]


# A seat top (chair / sofa / stool / bench box) is never
# the support of a box-less add; the thing goes to the next support under it or stays at the photo place.
SEAT_CATEGORIES = ("chair", "sofa", "stool", "bench")


def _not_seats(seed_boxes: dict) -> dict:
    import re as _re
    return {n_: b for n_, b in seed_boxes.items() if _re.sub(r"\d+$", "", str(n_)).lower() not in SEAT_CATEGORIES}


def _top_hits(seed_boxes: dict) -> dict:
    """{box name: fn(o, d) -> ray scale t of the hit on that box's top face inside its footprint, or None}; seats left out."""
    out = {}
    for n_, b in _not_seats(seed_boxes).items():
        top = float(b["center"][2]) + float(b["size"][2]) / 2

        def hit(o, d, b=b, top=top):
            if abs(d[2]) < 1e-6:
                return None
            t = (top - o[2]) / d[2]
            if t <= 0:
                return None
            q = o + t * d
            return t if bool(in_obb(np.array([[q[0], q[1], float(b["center"][2])]]), b)[0]) else None
        out[n_] = hit
    return out


def support_under(anchor, seed_boxes: dict, floor_z: float) -> dict:
    """The level the thing at `anchor` stands on (correct.support_levels) and the box whose top it is (None = the floor)."""
    from .correct import support_levels
    seed_boxes = _not_seats(seed_boxes)  # a seat top is no support
    A = np.asarray(anchor, float)
    probe = {"center": [float(A[0]), float(A[1]), float(A[2])], "size": [0.05, 0.05, 0.05], "yaw": 0.0}
    lv = [l_ for l_ in support_levels(probe, [-0.025] * 3, [0.025] * 3, seed_boxes, floor_z) if l_ <= A[2] + SUPPORT_TOL_M]
    level = max(lv) if lv else float(floor_z)
    name = None
    for n_, b in seed_boxes.items():
        if abs(float(b["center"][2]) + float(b["size"][2]) / 2 - level) < 1e-6 and bool(
                in_obb(np.array([[A[0], A[1], float(b["center"][2])]]), b)[0]):
            name = n_
    return {"level": round(float(level), 4), "box": name}


# ── soft item on its host: measured axes used; an axis without own points is bounded by the class range AND the host; the
# relation decides the
# position, then the shape test (layout/graph.drape_rests_on) runs on the result. Why: a blanket on a bed took its along / height
# from the rectangle at the anchor depth and found no box top under its anchor -> a 0.87 m slab on the floor beside the bed; a
# pillow's list box ran from the floor to the bed top (0.92 m). A soft item (stage-1 VLM sim_role soft_item)
# that the VLM says rests on furniture (boxless rests on_furniture; a list prop has no rests answer = None) and whose box
# reaches the top of a soft-parent box (bed / sofa / couch / armchair / chair: graph.SOFT_PARENTS; its bottom below that top,
# its top at most HOST_GROW_M below it) within HOST_GROW_M of its footprint = on that host (code candidate; the largest footprint overlap wins). The new box: bottom on the host top, height
# = its own part above the host top clamped to the class range (the part inside the host box is the host), footprint axes
# kept when measured and inside the class range, else clamped to the range and to the host footprint, centre clamped into
# the host footprint; every changed axis is marked estimated. No host -> the box is unchanged (record says why).
# SOFT_CLASS_RANGE / HOST_GROW_M = stated estimates (arbitrary, set before the 0-call replay; a blanket can hang over the
# bed edge, so its footprint may reach the host's; a pillow lies flat, 0.08-0.35 m thick).
SOFT_CLASS_RANGE = {   # kind word -> {axis: (min, max) m}; along / across = footprint sides (long, short), height = vertical
    "blanket": {"along": (0.5, 2.6), "across": (0.4, 2.4), "height": (0.02, 0.15)},
    "pillow": {"along": (0.25, 0.9), "across": (0.2, 0.7), "height": (0.08, 0.35)},
}
SOFT_KIND_WORDS = {"blanket": ("blanket", "throw", "duvet", "quilt", "bedspread", "cover", "comforter"),
                   "pillow": ("pillow", "cushion")}
HOST_GROW_M = 0.30


def soft_kind_word(name: str | None) -> str | None:
    """The SOFT_CLASS_RANGE key of a soft item's name ("green bed blanket" -> blanket), else None."""
    import re as _re
    toks = set(_re.findall(r"[a-z]+", str(name or "").lower()))
    for k, ws in SOFT_KIND_WORDS.items():
        if toks & set(ws):
            return k
    return None


def _footprint_overlap_share(a: dict, b: dict, n: int = 15) -> float:
    """Share of a's footprint (n x n samples) inside b's footprint (both yawed boxes)."""
    ya = math.radians(float(a.get("yaw", 0.0)))
    ax, ay = np.array([math.cos(ya), math.sin(ya)]), np.array([-math.sin(ya), math.cos(ya)])
    g = (np.arange(n) + 0.5) / n - 0.5
    pts = [np.asarray(a["center"][:2], float) + u * float(a["size"][0]) * ax + v * float(a["size"][1]) * ay
           for u in g for v in g]
    P = np.array([[p[0], p[1], float(b["center"][2])] for p in pts])
    return float(in_obb(P, b).mean())


def soft_on_host(box: dict, size_source, name: str | None, rests: str | None, seed_boxes: dict) -> tuple[dict, list, dict]:
    """(box, size_source, record) of one soft item after the host rule above (unchanged box when no host / not soft)."""
    import re as _re
    from litereality_agent.pipeline.scene_init.layout.graph import SOFT_PARENTS
    src = list(size_source or ["estimated"] * 3)
    kw = soft_kind_word(name)
    rec = {"rule": "soft item on its host (surfaces.soft_on_host)", "kind_word": kw, "rests": rests}
    if rests not in (None, "on_furniture"):
        return box, src, {**rec, "applied": False, "why": f"rests {rests!r} (not on furniture)"}
    bot, top = float(box["center"][2]) - float(box["size"][2]) / 2, float(box["center"][2]) + float(box["size"][2]) / 2
    cands = []
    for n_, b in seed_boxes.items():
        toks = set(_re.findall(r"[a-z]+", _re.sub(r"\d+$", "", str(n_)).lower().replace("_", " ")))
        if not toks & SOFT_PARENTS:
            continue
        htop = float(b["center"][2]) + float(b["size"][2]) / 2
        if not (bot - 0.05 <= htop <= top + HOST_GROW_M):
            continue  # the item's box does not reach the host's top (an estimated box may end below it)
        grown = {**b, "size": [float(b["size"][0]) + 2 * HOST_GROW_M, float(b["size"][1]) + 2 * HOST_GROW_M, float(b["size"][2])]}
        sh = _footprint_overlap_share(box, grown)
        if sh > 0:
            cands.append((sh, n_, htop))
    rec["host_candidates"] = [{"id": n_, "share_grown": round(sh, 3), "top": round(t, 3)} for sh, n_, t in sorted(cands, reverse=True)]
    if not cands:
        return box, src, {**rec, "applied": False, "why": "no soft-parent box whose top the item's box straddles near it"}
    _sh, host, htop = max(cands)
    hb = seed_boxes[host]
    rng = SOFT_CLASS_RANGE.get(kw) or {}
    size = [float(v) for v in box["size"]]
    new_src = list(src)
    # footprint: long / short side against the class range; an estimated side also against the host footprint
    longi = 0 if size[0] >= size[1] else 1
    for i, axis in ((longi, "along"), (1 - longi, "across")):
        lo, hi = rng.get(axis, (0.0, 1e9))
        cap = hi if src[i] == "measured" else min(hi, max(float(hb["size"][0]), float(hb["size"][1])))
        v = min(max(size[i], lo), cap)
        if abs(v - size[i]) > 1e-6:
            size[i], new_src[i] = v, "estimated"
    lo, hi = rng.get("height", (0.0, 1e9))
    above = top - htop
    h = min(max(above, lo), hi)
    if abs(h - size[2]) > 1e-6:
        size[2], new_src[2] = h, "estimated"
    # centre: clamped into the host footprint (in the host's frame), bottom on the host top
    yh = math.radians(float(hb.get("yaw", 0.0)))
    hx, hy = np.array([math.cos(yh), math.sin(yh)]), np.array([-math.sin(yh), math.cos(yh)])
    d = np.asarray(box["center"][:2], float) - np.asarray(hb["center"][:2], float)
    u = float(np.clip(d @ hx, -float(hb["size"][0]) / 2, float(hb["size"][0]) / 2))
    v = float(np.clip(d @ hy, -float(hb["size"][1]) / 2, float(hb["size"][1]) / 2))
    cxy = np.asarray(hb["center"][:2], float) + u * hx + v * hy
    moved = float(np.linalg.norm(cxy - np.asarray(box["center"][:2], float)))
    new = {**box, "center": [float(cxy[0]), float(cxy[1]), htop + size[2] / 2], "size": size}
    if moved > 1e-6:
        new_src[0] = new_src[1] = "estimated"   # the position of both footprint axes now comes from the host
    return new, new_src, {**rec, "applied": True, "host": host, "host_top": round(htop, 4),
                          "height_above_host_m": round(above, 4), "class_range": rng or None,
                          "centre_moved_m": round(moved, 4), "before": {k: box[k] for k in ("center", "size", "yaw")},
                          "after": {k: new[k] for k in ("center", "size", "yaw")}, "size_source": new_src}


# Dropping every rectangle point that falls inside a kept box can lose the thing (a hoist in front of loose washer / fridge
# boxes lost 13 k of 19 k points). A point inside a kept box is that box's object when it
# lies on the box's own surface layer in that photo: its camera depth within CLAIM_FRONT_M of the median camera depth of that
# box's points in the rectangle. A point clearly IN FRONT of that layer is claimed for the new thing only when >= 2 photos of
# the group see it inside their rectangle (measure.view_votes over the rectangles, the agreement rule). [arbitrary] value set
# before the replay of this change.
CLAIM_FRONT_M = 0.15   # [arbitrary]


def _claim_boxed(per: dict, M) -> dict:
    """Moves the claimed in-box points of every photo of the group into its 'mine' (and out of 'other'). -> record."""
    out = {}
    views = [(f, v["cam"], v["inr"], np.zeros_like(v["inr"])) for f, v in per.items()]
    for f, v in per.items():
        cam = v["cam"]
        got = {}
        for n_, m in (v.get("boxed") or {}).items():
            P = v["P"][m]
            z = -((np.c_[P, np.ones(len(P))] @ np.linalg.inv(cam["M"]).T)[:, 2])
            front = z < float(np.median(z)) - CLAIM_FRONT_M
            if not front.any():
                continue
            vin, _, _ = M.view_votes(P[front], views)
            ok = np.zeros(len(P), bool)
            ok[np.flatnonzero(front)[vin >= 2]] = True
            if ok.any():
                mm = np.zeros_like(m)
                mm[np.flatnonzero(m.ravel())[ok] // m.shape[1], np.flatnonzero(m.ravel())[ok] % m.shape[1]] = True
                v["mine"] = v["mine"] | mm
                v["other"] = v["other"] & ~mm
                got[n_] = int(ok.sum())
        if got:
            out[int(f)] = got
    return out


# A thing that rests on the floor runs from
# the floor to the top the photos show. Flat or upright, per photo (rectangle top not cut by the photo border): the valid depth
# in the top FLOOR_TOP_BAND of the rectangle equals the camera depth where the top-edge ray meets the floor (within
# max(FLOOR_FLAT_M, FLOOR_FLAT_REL z)) -> the photo sees floor at the top edge = flat; the majority of the photos with a verdict
# decides. Upright: top = the median z of the crossing of two photos' top-edge centre rays (>= AGREE_MIN_ANGLE_DEG, gap <=
# FLOOR_TOP_GAP_M), else the median z of each photo's top-edge centre ray at the anchor's camera depth. [arbitrary] values set
# before the replay of this change.
FLOOR_TOP_BAND = 0.1          # [arbitrary] share of the rectangle height read at its top edge
FLOOR_FLAT_M, FLOOR_FLAT_REL = 0.15, 0.10   # [arbitrary]
FLOOR_TOP_GAP_M = 0.30        # [arbitrary]


def floor_top(per: dict, anchor, fz: float) -> dict:
    """The top of a floor-standing thing (comment above) -> {"top": z | None, "flat": bool | None, "how", "per_photo"}."""
    A = np.asarray(anchor, float)
    rays, verdicts, per_photo = {}, [], {}
    for f, v in per.items():
        cam, (x0, y0, x1, y1) = v["cam"], v["rect"]
        if y0 <= 0.01 * cam["H"]:
            per_photo[int(f)] = "top cut by the photo border"
            continue
        uc = (x0 + x1) / 2
        o, d = _ray(cam, uc, y0)
        rays[f] = (o, d)
        t = _plane_hit(o, d, "floor", {"floor_z": fz, "ceiling_z": fz + 10.0})
        dd = cam["depth"]
        h, w = dd.shape
        vv, uu = np.mgrid[0:h, 0:w]
        U, V = (uu + 0.5) * cam["W"] / w, (vv + 0.5) * cam["H"] / h
        band = (U >= x0) & (U <= x1) & (V >= y0) & (V <= y0 + FLOOR_TOP_BAND * (y1 - y0)) & (dd > 0)
        if t is None or not band.any():
            per_photo[int(f)] = "no verdict (top ray misses the floor or no depth at the top edge)"
            continue
        zf = float(_to_jpg(cam, (o + t * d)[None])[1][0])
        dt = float(np.median(dd[band]))
        flat = abs(dt - zf) <= max(FLOOR_FLAT_M, FLOOR_FLAT_REL * zf)
        verdicts.append(flat)
        per_photo[int(f)] = {"top_edge_depth_m": round(dt, 3), "floor_at_top_ray_m": round(zf, 3), "flat": bool(flat)}
    flat = (sum(verdicts) > len(verdicts) / 2) if verdicts else None
    if flat:
        return {"top": None, "flat": True, "how": "the photos see floor at the rectangle's top edge", "per_photo": per_photo}
    zs, fs = [], sorted(rays)
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            (o1, d1), (o2, d2) = rays[fs[i]], rays[fs[j]]
            b = float(d1 @ d2)
            if math.degrees(math.acos(min(1.0, abs(b)))) < AGREE_MIN_ANGLE_DEG:
                continue
            w0 = o1 - o2
            den = 1.0 - b * b
            t1, t2 = (b * float(d2 @ w0) - float(d1 @ w0)) / den, (float(d2 @ w0) - b * float(d1 @ w0)) / den
            p1, p2 = o1 + t1 * d1, o2 + t2 * d2
            if t1 > 0.2 and t2 > 0.2 and float(np.linalg.norm(p1 - p2)) <= FLOOR_TOP_GAP_M:
                zs.append(float((p1[2] + p2[2]) / 2))
    if zs:
        return {"top": float(np.median(zs)), "flat": flat, "how": f"crossed top-edge rays ({len(zs)} pair(s))", "per_photo": per_photo}
    za = []
    for f, (o, d) in rays.items():
        cam, (x0, y0, x1, y1) = per[f]["cam"], per[f]["rect"]
        z_a = float(_to_jpg(cam, A[None])[1][0])
        za.append(float(_at_depth(cam, (x0 + x1) / 2, y0, z_a)[2]))
    return {"top": float(np.median(za)) if za else None, "flat": flat,
            "how": "top-edge ray at the anchor depth" if za else "every top cut by the photo border", "per_photo": per_photo}


# Flat floor things (a rug came out 0.66 m tall: too few own points at a wrong anchor depth fell back to the
# rectangle rule, then one photo's top edge looked upright): a thing resting on the floor whose rectangles show floor-level
# depth (>= FLAT_SHARE of the valid depth pixels in the rectangle, outside the kept boxes, within FREE_TOL_M of the floor) in the majority of the group's
# photos with depth is FLAT: its footprint = the rectangle's corner rays on the floor plane (median size over the photos, mean
# centre, main direction), its thickness = the 95th percentile height of those floor-level points (>= 0.02 m). [arbitrary]
FLAT_SHARE = 0.6   # [arbitrary]


def floor_flat(per: dict, fz: float) -> dict | None:
    """The flat-floor-thing measure of the comment above -> {"flat", "box" (when flat), "per_photo"} or None (no photo has depth)."""
    votes, per_photo, feet, hts = [], {}, [], []
    for f, v in per.items():
        cam, (x0, y0, x1, y1) = v["cam"], v["rect"]
        m = v["inr"] & v["ok"] & ~v["other"]   # POST-HOC (first form counted the sofa / chair standing on the rug): not
        if not m.any():                        # the points inside a kept box (they are that box's object)
            per_photo[int(f)] = "no valid depth in the rectangle"
            continue
        z = v["P"][m][:, 2]
        low = np.abs(z - fz) <= FREE_TOL_M
        share = float(low.mean())
        votes.append(share >= FLAT_SHARE)
        per_photo[int(f)] = {"floor_level_share": round(share, 3), "n": int(m.sum())}
        if share >= FLAT_SHARE:
            hts.append(float(np.percentile(z[low] - fz, 95)))
            Q = []
            for a_, b_ in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                o, d = _ray(cam, a_, b_)
                t = _plane_hit(o, d, "floor", {"floor_z": fz, "ceiling_z": fz + 10.0})
                if t is not None:
                    Q.append((o + t * d)[:2])
            if len(Q) >= 3:
                feet.append(np.array(Q))
    if not votes:
        return None
    flat = sum(votes) > len(votes) / 2
    out = {"flat": bool(flat), "per_photo": per_photo, "rule": f"floor-level share >= {FLAT_SHARE} in most photos with depth"}
    if not flat or not feet:
        out["flat"] = bool(flat and feet)
        return out
    sizes, cents, yaws = [], [], []
    for Q in feet:
        c = Q.mean(0)
        e = Q[1] - Q[0] if np.linalg.norm(Q[1] - Q[0]) >= np.linalg.norm(Q[-1] - Q[0]) else Q[-1] - Q[0]
        yw = math.atan2(e[1], e[0])
        ax, ay = np.array([math.cos(yw), math.sin(yw)]), np.array([-math.sin(yw), math.cos(yw)])
        la, lb = (Q - c) @ ax, (Q - c) @ ay
        sizes.append([float(la.max() - la.min()), float(lb.max() - lb.min())])
        cents.append(c)
        yaws.append(math.degrees(yw) % 180.0)
    h = max(0.02, float(np.median(hts)) if hts else 0.02)
    sz = np.median(np.array(sizes), 0)
    c = np.mean(np.array(cents), 0)
    out["box"] = {"center": [float(c[0]), float(c[1]), fz + h / 2], "size": [float(sz[0]), float(sz[1]), h],
                  "yaw": float(np.median(yaws))}
    return out


def boxless_box(sightings: list[dict], capture_dir, shell: dict, seed_boxes: dict, rests: str | None) -> dict:
    """sightings [{frame, rect_px [x0, y0, x1, y1] (jpg pixels, capture orientation)}] -> {"box" {center, size [along, across,
    height], yaw}, "size_source" [3], "method", "majority": {id, share} | None, "record"}. Raises NoPlace. 0 calls.
    Only the photos that see one common thing are used (boxless_clusters; < 2 such photos -> NoPlace);
    measured = measure.region_box on those photos' own points; rests wall -> thin_wall_box on it; else BOXLESS_SIZE_RULE
    (every axis estimated) around the group's anchor."""
    from PIL import Image

    from .evidence import floor_mask
    M = stage1_tool("harness/measure.py")
    FR = M.Frames(capture_dir)
    walls, fz, cz = shell.get("walls") or {}, float(shell["floor_z"]), float(shell["ceiling_z"])
    per, rec = {}, {"frames": {}}
    for s in sightings:
        f = int(s["frame"])
        P, ok, (h, w), C, N = FR.points(f)
        W, H = Image.open(FR.dir / f"frame_{f:05d}.jpg").size
        vv, uu = np.mgrid[0:h, 0:w]
        U, V = (uu + 0.5) * W / w, (vv + 0.5) * H / h
        x0, y0, x1, y1 = (float(t) for t in s["rect_px"])
        inr = (U >= x0) & (U <= x1) & (V >= y0) & (V <= y1)
        z = P[..., 2]
        band = ok & ((np.abs(z - fz) <= FREE_TOL_M) | (np.abs(z - cz) <= FREE_TOL_M))
        nw = np.zeros((h, w), bool)
        nw[ok] = M.near_wall(P[ok][:, :2], walls) if walls else False
        cand = inr & ok & ~band & ~nw
        inbox = np.zeros((h, w), bool)
        counts = {}
        boxed = {}
        for n_, b in seed_boxes.items():
            m = np.zeros((h, w), bool)
            m[ok] = in_obb(P[ok], b)
            inbox |= m
            c = int((m & cand).sum())
            if c:
                counts[n_] = c
                boxed[n_] = m & cand
        mine = cand & ~inbox  # in-box points may be claimed back below (_claim_boxed)
        cam = FR.camera(f)
        per[f] = {"P": P, "N": N, "mine": mine, "other": ok & inbox, "ok": ok, "inr": inr, "cam": cam, "C": C,
                  "rect": [x0, y0, x1, y1], "counts": counts, "n_cand": int(cand.sum()), "band": band & inr,
                  "boxed": {n_: m_ for n_, m_ in boxed.items()}}
        rec["frames"][f] = {"rect_px": [round(x, 1) for x in (x0, y0, x1, y1)], "valid_in_rect": int((inr & ok).sum()),
                            "after_shell_bands": int(cand.sum()), "inside_seed_boxes": counts, "own_points": int(mine.sum())}
    # the photos that agree on one thing (boxless_clusters); the rest are not used for this box
    groups, cands = boxless_clusters(per, rests, shell, _top_hits(seed_boxes) if rests == "on_furniture" else None)
    rec["agreement"] = {"groups": groups, "candidates": [
        {"how": c["how"], "frames": c["frames"], "X": [round(float(x), 3) for x in c["X"]], "in_room": c["in_room"],
         "seen_by": c["seen_by"], "off_centre": c["off_centre"]} for c in cands],
        "rule": f"a 3D candidate is seen by a photo inside its rectangle grown {AGREE_GROW} (>= {AGREE_MIN_PX} px), in front, "
                f"not hidden (depth nearer by > max({VIS_TOL_M} m, {VIS_TOL_REL} z)), in the room scope; >= 2 photos per thing"}
    if not groups:
        raise NoPlace("the photos do not show one common thing: no 3D point of any rectangle (own depth, rectangle depth, the "
                      f"{rests!r} plane, crossed centre rays) is seen inside >= 2 of the rectangles; no box", record=rec)
    # one request per name can cover several things, so every group of
    # >= 2 agreeing photos is its own thing and gets its own box ("others", best group first); the caller adds each.
    import copy
    all_per, rec0 = per, rec

    def _one(grp):
        per, rec = dict(all_per), copy.deepcopy(rec0)
        rec["used_frames"] = grp["frames"]
        rec["dropped_frames"] = sorted(f for f in per if f not in grp["frames"])
        per = {f: dict(per[f]) for f in grp["frames"]}
        rec["claimed_from_boxes"] = _claim_boxed(per, M)
        # majority of the mark's non-shell points inside ONE box the pipeline has (then it is not an add)
        tot = sum(v["n_cand"] for v in per.values())
        agg: dict = {}
        for v in per.values():
            for n_, c in v["counts"].items():
                agg[n_] = agg.get(n_, 0) + c
        top = max(agg.items(), key=lambda kv: (kv[1], kv[0])) if agg else None
        majority = {"id": top[0], "share": round(top[1] / tot, 3)} if top and tot and top[1] / tot > 0.5 else None
        rec["majority_in_seed_box"] = majority
        # measured: region_box over the marks (multi-view)
        unexplained = {f: [{"mask": 0, "mask_row": f, "phrase": "boxless", "n_pts": int(v["mine"].sum()),
                            **M.point_box(v["P"][v["mine"]])}] for f, v in per.items() if int(v["mine"].sum()) >= M.MIN_PTS_FRAME}

        def points_of(f, it):
            return per[int(f)]["P"][per[int(f)]["mine"]]

        def votes_of(P0, used):
            return M.view_votes(P0, [(f, v["cam"], v["mine"], v["other"]) for f, v in per.items()])

        def floor_of(f, S):
            v = per[int(f)]
            Pf = v["P"][v["ok"]]
            return M.floor_shift(Pf[~M.near_wall(Pf[:, :2], walls)] if walls else Pf, S, fz)
        box, method, src = None, None, None
        try:
            if len(unexplained) < 2:
                raise M.NoEvidence(f"own points (>= {M.MIN_PTS_FRAME}) in {len(unexplained)} frame(s); region_box needs >= 2")
            row = M.region_box(unexplained, sorted(unexplained), [], {}, points_of, votes_of, shell, floor_of,
                               empty_of=lambda P0: M.seen_empty(P0, [(f, v["cam"], v["mine"], v["other"]) for f, v in per.items()]))
            box, method, src = dict(row["value"]), "region_box", ["measured"] * 3
            rec["region_box"] = {k: row[k] for k in ("frames", "n_points", "n_points_masks", "n_points_multiview",
                                                      "n_points_core", "n_points_extent", "extent_rule", "box_points",
                                                      "wall_clip", "floor_snap") if k in row}
            if rests == "floor":  # a floor thing stands on the floor up to the top the photos show
                ft = floor_top(per, np.asarray(box["center"], float), fz)
                rec["floor_top"] = ft
                bot = float(box["center"][2]) - float(box["size"][2]) / 2
                top = float(box["center"][2]) + float(box["size"][2]) / 2
                ntop = max(top, float(ft["top"])) if ft["top"] is not None and not ft["flat"] else top
                if bot > fz or ntop > top:
                    src = [src[0], src[1], "estimated"]   # the floor contact / top come from the answer + the photos
                    box = {**box, "size": [box["size"][0], box["size"][1], ntop - fz],
                           "center": [box["center"][0], box["center"][1], (fz + ntop) / 2]}
                    rec["floor_top"]["applied"] = {"bottom_was": round(bot, 3), "top_was": round(top, 3), "top": round(ntop, 3)}
        except M.NoEvidence as e:
            rec["region_box"] = {"no_evidence": str(e)[:400]}
        if box is None:   # estimated (BOXLESS_SIZE_RULE) around the group's anchor
            A = np.asarray(grp["anchor"], float)
            sz, yw = [], []
            for f, v in per.items():
                cam, (x0, y0, x1, y1) = v["cam"], v["rect"]
                zc = float(_to_jpg(cam, A[None])[1][0])
                Q = np.array([_at_depth(cam, a, b, zc) for a, b in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
                horiz = Q[:, :2] - Q[:, :2].mean(0)
                k = int(np.argmax(np.linalg.norm(horiz, axis=1)))
                wv = float(Q[:, 2].max() - Q[:, 2].min())
                hv = float(max(np.linalg.norm(Q[i, :2] - Q[j, :2]) for i in range(4) for j in range(4)))
                sz.append([max(hv, 0.02), max(min(hv, wv), 0.02), max(wv, 0.02)])
                yw.append(math.degrees(math.atan2(horiz[k, 1], horiz[k, 0])) % 180.0)
                rec["frames"][f]["estimate"] = {"camera_depth_m": round(zc, 3), "from": f"group anchor ({grp['how']})"}
            c = A.copy()
            size = np.median(np.array(sz), 0).tolist()
            if rests == "floor":
                c[2] = fz + size[2] / 2
            box, method, src = {"center": c.tolist(), "size": size, "yaw": float(np.median(yw))}, "estimated", ["estimated"] * 3
            ps = points_size(per, A, rests, fz, float(np.median(yw)), size)  # per axis from own points
            rec["size_from"] = {"points": ps, "rectangle_rule": dict(box)} if ps else {"rectangle_rule": dict(box), "points": (
                f"< {PTS_MIN} own points at the anchor depth: rectangle rule (across = min(width, height))")}
            if ps:
                box = dict(ps["box"])
            fl = floor_flat(per, fz) if rests == "floor" else None  # a flat floor thing
            if fl is not None:
                rec["floor_flat"] = {k: v for k, v in fl.items() if k != "box"}
            if fl and fl["flat"]:
                box = dict(fl["box"])
            if rests == "floor" and not (fl and fl["flat"]):  # floor to the top the photos show
                ft = floor_top(per, A, fz)
                rec["floor_top"] = ft
                if ft["top"] is not None and not ft["flat"] and ft["top"] - fz > float(box["size"][2]):
                    hh = float(ft["top"]) - fz
                    box = {**box, "size": [box["size"][0], box["size"][1], hh],
                           "center": [box["center"][0], box["center"][1], fz + hh / 2]}
            rec["estimate_rule"] = BOXLESS_SIZE_RULE
            if rests == "on_furniture":   # stands on the support under its anchor (the parent placement's support levels)
                sup = support_under(A, seed_boxes, fz)
                if sup["box"] is not None:
                    box["center"] = [box["center"][0], box["center"][1], sup["level"] + float(box["size"][2]) / 2]
                rec["support"] = {**sup, "applied": sup["box"] is not None,
                                  "rule": "highest of correct.support_levels (floor + tops of the boxes under the anchor) not above "
                                          f"the anchor + {SUPPORT_TOL_M} m; no box top under the anchor -> kept at the anchor (the "
                                          "answer says furniture, the floor is not its support) [POST-HOC: else one thing dropped "
                                          "to the floor]"}
        if rests == "wall" and walls:   # flush on the wall plane, depth from its room-facing points
            B = stage1_tool("rgbd_scene/build_inputs.py")
            ab = [(np.asarray(w_["start"], float), np.asarray(w_["end"], float)) for w_ in walls.values()]
            cams = np.array([v["C"][:2] for v in per.values()])
            Pm = np.concatenate([v["P"][v["mine"]] for v in per.values()]) if per else np.zeros((0, 3))
            Nm = np.concatenate([v["N"][v["mine"]] for v in per.values()]) if per else np.zeros((0, 3))
            fin = np.isfinite(Nm).all(1)
            try:
                new, r1 = B.thin_wall_box(box, ab, cams, Pm[fin], Nm[fin])
                box = {"center": [float(x) for x in new["c"]], "size": [float(x) for x in new["size"]], "yaw": float(new["yaw"])}
                method += "+F1"
                rec["F1"] = r1
            except B.NotMeasured as e:
                rec["F1"] = {"not_measured": str(e)}
        top_z = box["center"][2] + box["size"][2] / 2
        if top_z > cz:   # never through the ceiling
            bot = box["center"][2] - box["size"][2] / 2
            box["size"][2] = max(0.02, cz - bot)
            box["center"][2] = bot + box["size"][2] / 2
            rec["ceiling_clip_m"] = round(top_z - cz, 3)
        fm = floor_mask(np.asarray(box["center"][:2], float), shell)
        rec["centre_in_floor_plate"] = None if fm is None else bool(fm[0])
        # "hangs on a wall" measured by code for the name owner (write.open_category
        # on_wall): thin_wall_box measured the room-facing face on a wall, or the footprint corners touch the wall band (measure.near_wall,
        # WALL_M) while the bottom is above the floor band (FREE_TOL_M). The model's rests word is kept as the proposal.
        yr = math.radians(float(box["yaw"]))
        ax = np.array([math.cos(yr), math.sin(yr)])
        ay = np.array([-ax[1], ax[0]])
        hx, hy = float(box["size"][0]) / 2, float(box["size"][1]) / 2
        cxy = np.asarray(box["center"][:2], float)
        corners_xy = np.array([cxy + sx * hx * ax + sy * hy * ay for sx in (-1, 1) for sy in (-1, 1)])
        band = bool(M.near_wall(corners_xy, walls).any()) if walls else False
        bottom = float(box["center"][2]) - float(box["size"][2]) / 2
        f1_ok = isinstance((rec.get("F1") or {}).get("wall_index"), int)
        rec["on_wall"] = {"value": bool(f1_ok or (band and bottom - fz > FREE_TOL_M)), "F1_measured": f1_ok,
                          "footprint_in_wall_band": band, "bottom_above_floor_m": round(bottom - fz, 3), "rests_proposed": rests}
        # a wall outlet's centre lies on the wall line, not over
        # the floor plate: in the room = centre over the floor plate; a box code measured on a wall: its centre within its half
        # depth + the wall band (measure.WALL_M) of a wall segment (measure.seg_dist), between floor and ceiling.
        if rec["on_wall"]["value"] and walls:
            dw = min(float(M.seg_dist(cxy[None], w_["start"], w_["end"])[0]) for w_ in walls.values())
            lim = float(box["size"][1]) / 2 + M.WALL_M
            rec["in_room"] = {"value": bool(dw <= lim and fz < float(box["center"][2]) < cz),
                              "check": f"on a wall: centre {dw:.3f} m from the nearest wall line (<= half depth + {M.WALL_M} m)"}
        else:
            rec["in_room"] = {"value": rec["centre_in_floor_plate"], "check": "centre over the floor plate (evidence.floor_mask)"}
        box = {"center": [round(float(x), 4) for x in box["center"]], "size": [round(float(x), 4) for x in box["size"]],
               "yaw": round(float(box["yaw"]), 3)}
        return {"box": box, "size_source": src, "method": method, "majority": majority, "record": rec}
    res = _one(groups[0])
    res["others"] = [_one(g_) for g_ in groups[1:]]
    for k_, o_ in enumerate(res["others"]):
        o_["record"]["group_index"] = k_ + 1
    return res


def _js(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main(argv=None) -> int:
    import argparse
    import os
    import resource
    os.environ["CUDA_VISIBLE_DEVICES"] = ""            # open3d CPU only
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))   # 8 GB rule (set here, never on import)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scan_a", type=Path); ap.add_argument("scene_data", type=Path); ap.add_argument("out_dir", type=Path)
    ap.add_argument("--objects", default="objects.pre_layout.pkl"); ap.add_argument("--png", type=Path, default=None)
    ap.add_argument("--desks", default="", help="comma list of candidate names judged desks on photos; their legacy desk box is the shown box, others keep the region box. Both boxes are always in the JSON.")
    a = ap.parse_args(argv)
    jp = a.out_dir / "candidates.json"
    for p in (jp, a.png):
        if p is not None and p.exists():
            raise SystemExit(f"{p} exists — never overwritten (use a new dir / name)")
    res = measure(a.scan_a, a.scene_data, a.scene_data / a.objects, desks=tuple(x for x in a.desks.split(",") if x))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=1, default=_js))
    if a.png:
        plot(res, a.png)
    print(f"wrote {jp}" + (f" and {a.png}" if a.png else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
