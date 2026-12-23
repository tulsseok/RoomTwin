"""seed_edit audit: candidate set H. MEASUREMENT ONLY.

Built once from all of frame set A. No VLM input, no model call, objects.pkl never written.
Families built here:
  P  keep: every prior box as is. Prior = objects.pkl after merge_for_scan (flow.py) with the depth chain applied
     (seed_edit/run.py): a legacy_depth seed_resize box replaces its target's geometry.
  L  legacy_depth outputs. seed_add boxes: x fixed to 1. Resized Tables: pinned as a FAMILY, i.e. their atoms
     are never given to the background (the depth chain's decision "this table is here" is not re-judged), while keep and an S
     split stay open (a split of a resized Table takes the resized box as parent).
  U  members of each merged box (entry["merged_members"], merge_boxes.py), one candidate per member.
  S  VLM-free cut enumeration, depth cuts only: for every top-surface prior box (surfaces.is_top_surface)
     and both horizontal axes, cut positions = height steps + interior gaps seen free at the top height (+ hierarchy-node
     boundaries when evidence E exists: `node_cuts`, not built yet); S = every contiguous piece between two positions (or
     box ends) on one axis, the full box excluded (that is P). Tests and constants copied from cells.seam_cuts;
     seam_cuts itself is not used: its axis and unit order come from VLM lifts.
  background: one per atom.
  N  (with evidence E only) one candidate per mask-hierarchy node (export_e.py hierarchy, level >= 1, same point set =
     one candidate) whose box has a largest side >= SMALL_EXTENT_M; support = the fused atoms its E atoms cover
     (node_candidates). Box: yaw_obb of the node's points, extended down to its measured support (n_box="support",
     support_z: measured top of a prior box under it, else the depth floor) or not (n_box="thin",
     ablation). Atoms are then also cut at node boundaries. D_mask stays off until eps_s / eps_m are measured.
     Band keep all / hint (decisions.LR_AUDIT_BAND_KEEP, default off): a node that is a candidate only through the
     wall-band points a mask keeps gets the thin box (build keep_base -> node_candidates base_ids).
     Mask-count rule (decisions.LR_AUDIT_SINGLE_MASK = keep | drop, default keep): under "drop" a node
     held by fewer than 2 masks is no N candidate, MaskClustering's own instance rule (= MaskClustering
     post_process.py `if len(node.mask_list) < 2: continue`); every such node is listed (build -> H["n_dropped"]).
X (box x node): general box_node_candidates raises NotImplementedError; the chair X (audit/chairs.py add_x) is added by
build when E is given (x_family=False = without it, comparison rows only).

Atoms, depth-only form (points outside all fragments grouped into 5 cm voxel-connected components):
fused frame-A points the caller keeps (in room, not in a measured shell band) -> GRID_M voxel centroids -> 26-connected
components among voxels with the same region key (owner box, U member, S cell on x, S cell on y). Owner = the smallest
(volume) P or L box containing the voxel centre (ties -> smaller box), so P supports are disjoint and the unchanged
prior is always a feasible partition (tested). Since atoms are cut by every candidate box, no box candidate has a
support point outside its box (D_out = 0 for P / U / S up to rounding); D_out matters for the background label.
"Whole extent" of an atom (background cost 0 when < SMALL_EXTENT_M) = largest yaw_obb side of the
26-connected component it belongs to BEFORE region cuts (interpretation: an atom cut out of a desk by a piece boundary
is not a small item).

Parameters:
  GRID_M = surfaces.CLUSTER_VOXEL_M (5 cm), atom voxel (the existing voxel size).
  SMALL_EXTENT_M = evidence.DEFAULT_PARAMS["min_long_side_m"] = 0.5 m, (arbitrary).
  WINDOW_M = surfaces.STRIP_COL_M (5 cm), (arbitrary): width of the windows whose modal tops are compared for
            height steps (seam_cuts compared VLM units; without units a window is needed; no measured basis).
  TT_* / STRIP_ROW_M: legacy values in surfaces.py, unchanged.
"""
from __future__ import annotations

import numpy as np

from .. import cells
from .. import surfaces as S
from ..evidence import DEFAULT_PARAMS, _local, _residuals, _wall_frames, in_box, seed_boxes, yaw_obb
from . import blocks as B
from . import vsource as VS

GRID_M = S.CLUSTER_VOXEL_M
SMALL_EXTENT_M = DEFAULT_PARAMS["min_long_side_m"]  # (arbitrary) evidence.py
WINDOW_M = S.STRIP_COL_M                           # (arbitrary)  reused as window width
_BOX_KEYS = ("center", "size", "yaw")


# ---- prior ----
def prior(entries: list[dict], legacy_edits=()) -> dict:
    """objects.pkl entries (after merge_for_scan) + seed_edit edits -> prior boxes (Z-up, evidence.seed_boxes).
    Only decision_source == legacy_depth edits are applied (L); other edits are ignored here (they are VLM outputs)."""
    boxes = seed_boxes(entries)
    resized, adds = [], {}
    for e in legacy_edits or ():
        if e.get("decision_source") != "legacy_depth":
            continue
        if e["op"] == "seed_resize":
            if e["target"] not in boxes:
                raise KeyError(f"legacy resize target {e['target']} not in objects.pkl")
            boxes[e["target"]] = {**boxes[e["target"]], **{k: e["box"][k] for k in _BOX_KEYS}}
            resized.append(e["target"])
        elif e["op"] == "seed_add":
            name = str(e["candidate_id"]).split(":", 1)[-1]
            if name in boxes or name in adds:
                raise KeyError(f"legacy add name {name} already a box")
            adds[name] = {"category": str(e.get("category") or "Table"), **{k: e["box"][k] for k in _BOX_KEYS}}
        else:
            raise ValueError(f"unknown legacy_depth op {e['op']!r}")
    members = {}
    for e in entries:
        name = e.get("object_type") or e.get("mesh_id")
        if e.get("merged_members"):
            members[name] = seed_boxes(e["merged_members"])
    return {"boxes": boxes, "adds": adds, "resized": sorted(resized), "members": members}


# ---- S: VLM-free depth cuts ----
def _modal_top(zs: np.ndarray, zlo: float, zhi: float):
    """Modal 1 cm bin + 0.005; < TT_MIN_PTS points -> None."""
    if len(zs) < S.TT_MIN_PTS:
        return None
    h, e = np.histogram(zs, bins=np.arange(zlo, zhi + 0.01, 0.01))
    return round(float(e[h.argmax()] + 0.005), 4)


def depth_cuts(P: np.ndarray, N: np.ndarray, box: dict, floor_z: float, frames: dict | None, node_cuts: dict | None = None) -> dict:
    """Cut positions (box-local, metres from the centre) of one top-surface box on local x and y. No VLM input.
    Tests copied from cells.seam_cuts (constants surfaces.TT_*, STRIP_ROW_M):
      step  neighbouring windows' modal tops >= TT_SLAB_M apart -> the bin edge between the window centres that best separates
            the two slabs' points (argmax A-slab before + B-slab after; middle of a tied run) (cells.py)
      gap   slab points binned at STRIP_ROW_M; a bin is empty below TT_EDGE_FRAC x the median filled bin (legacy _edges); an
            empty run with slab on both sides (interior: "between two units") whose strip is seen (mean seen >= 0.5) and
            free (free rows > 0.5 of the seen rows) at the top heights (_strip_labels) -> BOTH run ends are positions, so a
            piece can stop at the gap (seam_cuts cut at the run middle: one unit per side, no gap-free piece needed)
      node  `node_cuts` {"x": [...], "y": [...]} = hierarchy-node boundaries inside the box (evidence E; None now).
    -> {"x": {"lo", "hi", "positions", "records"}, "y": {...}}"""
    W, Dp, H = (float(v) for v in box["size"])
    plo, phi = np.array([-W / 2, -Dp / 2, 0.0]), np.array([W / 2, Dp / 2, H])
    z0 = float(box["center"][2]) - H / 2
    P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3)
    Lp = cells.local(P, box)
    out = {}
    for ax in (0, 1):
        ot = 1 - ax
        lo, hi = float(plo[ax]), float(phi[ax])
        up = (np.abs(N[:, 2]) > S.TT_UP_NZ) & (np.abs(Lp[:, ot]) <= phi[ot]) & (Lp[:, ax] >= lo) & (Lp[:, ax] <= hi)
        zlo, zhi = floor_z + S.TT_Z_MIN_ABOVE_FLOOR_M - z0, H + S.TT_SEARCH_M
        win = up & (Lp[:, 2] > zlo) & (Lp[:, 2] < zhi)
        we = list(np.arange(lo, hi, WINDOW_M)) + [hi]
        wins = []
        for a, b in zip(we[:-1], we[1:]):
            if b - a <= 1e-9:
                continue
            t = _modal_top(Lp[win & (Lp[:, ax] >= a) & (Lp[:, ax] < b), 2], zlo, zhi)
            wins.append({"window_local": [round(float(a), 4), round(float(b), 4)], "centre": (a + b) / 2, "top": t})
        recs, pos = [], []
        edges_b = np.arange(lo, hi + S.STRIP_ROW_M, S.STRIP_ROW_M)
        known = [w for w in wins if w["top"] is not None]
        for w1, w2 in zip(known[:-1], known[1:]):   # step (cells.py)
            if abs(w1["top"] - w2["top"]) < S.TT_SLAB_M:
                continue
            ca, cb = w1["centre"], w2["centre"]
            m = (Lp[:, ax] >= ca) & (Lp[:, ax] <= cb) & up
            xa = Lp[m & (np.abs(Lp[:, 2] - w1["top"]) < S.TT_SLAB_M), ax]
            xb = Lp[m & (np.abs(Lp[:, 2] - w2["top"]) < S.TT_SLAB_M), ax]
            cand = edges_b[(edges_b >= ca) & (edges_b <= cb)]
            rec = {"test": "height step", "tops_local": [w1["top"], w2["top"]], "step_m": round(abs(w1["top"] - w2["top"]), 4),
                   "centres_local": [round(ca, 4), round(cb, 4)]}
            if len(xa) and len(xb) and len(cand):
                sc = np.array([(xa < c).sum() + (xb > c).sum() for c in cand])
                best = cand[sc == sc.max()]
                at = float((best.min() + best.max()) / 2)
                pos.append(at); recs.append({**rec, "at_local": round(at, 4), "slab_points": [int(len(xa)), int(len(xb))]})
            else:
                recs.append({**rec, "at_local": None, "step_unlocated": f"slab points between the centres: {len(xa)} / {len(xb)}"})
        slab_z = sorted({w["top"] for w in known})
        if slab_z:   # gap (cells.py)
            slab = up & np.any([np.abs(Lp[:, 2] - t) < S.TT_SLAB_M for t in slab_z], axis=0)
            hist = np.histogram(Lp[slab, ax], bins=edges_b)[0]
            med = float(np.median(hist[hist > 0])) if (hist > 0).any() else 0.0
            if med > 0:
                empty = hist < S.TT_EDGE_FRAC * med
                filled = np.flatnonzero(~empty)
                runs, s0 = [], None
                for b_ in range(len(hist) + 1):
                    inside = b_ < len(hist) and empty[b_]
                    if inside and s0 is None:
                        s0 = b_
                    elif not inside and s0 is not None:
                        if len(filled) and filled.min() < s0 and filled.max() >= b_:   # slab on both sides
                            runs.append((float(edges_b[s0]), float(min(edges_b[b_], hi))))
                        s0 = None
                for a, b in runs:
                    rows = S._strip_labels(box, ax, a, b, [z0 + t for t in slab_z], frames) if frames else []
                    seen = float(np.mean([r["seen"] for r in rows])) if rows else 0.0
                    sr = [r for r in rows if r["seen"] > 0]
                    free = float(np.mean([r["free"] for r in sr])) if sr else 0.0
                    ok = seen >= 0.5 and free > 0.5
                    recs.append({"test": "gap", "run_local": [round(a, 4), round(b, 4)], "seen": round(seen, 3), "free": round(free, 3),
                                 "cut": ok})
                    if ok:
                        pos += [a, b]
        for c in (node_cuts or {}).get("xy"[ax], []) or []:
            pos.append(float(c)); recs.append({"test": "node boundary", "at_local": round(float(c), 4)})
        ps = sorted({round(p, 4) for p in pos if lo + 1e-6 < p < hi - 1e-6})
        out["xy"[ax]] = {"lo": round(lo, 4), "hi": round(hi, 4), "positions": ps, "records": recs,
                         "windows": [{k: w[k] for k in ("window_local", "top")} for w in wins]}
    return out


def pieces(box: dict, cuts: dict) -> list[dict]:
    """Every contiguous piece between two positions (or ends) on one axis, the full box excluded. Box = cells._box (parent
    yaw; full extent on the other axes, as seam_cuts children)."""
    W, Dp, H = (float(v) for v in box["size"])
    out = []
    for ax, k in ((0, "x"), (1, "y")):
        c = cuts.get(k) or {}
        edges = [float(c.get("lo", -box["size"][ax] / 2))] + list(c.get("positions") or []) + [float(c.get("hi", box["size"][ax] / 2))]
        n = len(edges) - 1
        for i in range(n):
            for j in range(i + 1, n + 1):
                if i == 0 and j == n:
                    continue
                a, b = np.array([-W / 2, -Dp / 2, 0.0]), np.array([W / 2, Dp / 2, H])
                a[ax], b[ax] = edges[i], edges[j]
                out.append({"axis": k, "i": i, "j": j, "interval_local": [round(edges[i], 4), round(edges[j], 4)],
                            "box": {**cells._box(box, a, b), "category": box.get("category")}})
    return out


# ---- N: hierarchy nodes of evidence E (export_e.py); X: interface only ----
E_MATCH_M = GRID_M   # (arbitrary) an atom point takes the E label of the nearest E point within one atom voxel (5 cm)


def load_e(e_dir) -> dict:
    """E export dir: hierarchy.json + atoms.npz (export_e.py) + the mc_state.npz they were exported from (scene points);
    sha256.txt checked. E points = pcd_A (frame_split mode a, ARKit world) -> z-up with read_scan.C_ARKIT_TO_BLENDER."""
    import hashlib
    import json
    from pathlib import Path

    from litereality_agent.evidence_kit.read_scan import C_ARKIT_TO_BLENDER
    e_dir = Path(e_dir)
    want = {ln.split()[1]: ln.split()[0] for ln in (e_dir / "sha256.txt").read_text().splitlines() if ln.strip()}
    for f in ("hierarchy.json", "atoms.npz", "mc_state.npz", "pairs_per_frame.npz"):
        got = hashlib.sha256((e_dir / f).read_bytes()).hexdigest()
        if want.get(f) != got:
            raise ValueError(f"{e_dir / f}: sha256 {got[:12]} != sha256.txt {str(want.get(f))[:12]}")
    hj = json.load(open(e_dir / "hierarchy.json"))
    at = np.load(e_dir / "atoms.npz", allow_pickle=False)
    st = np.load(e_dir / "mc_state.npz", allow_pickle=False)
    pts = np.asarray(st["scene_points"], float) @ C_ARKIT_TO_BLENDER[:3, :3].T
    aop = np.asarray(at["atom_of_point"], np.int64)
    if len(pts) != len(aop):
        raise ValueError(f"{e_dir}: {len(pts)} scene points vs {len(aop)} atom labels")
    nodes = [(str(n["id"]), int(n["level"]), np.unique(np.asarray(n["atoms"], np.int64))) for n in hj["nodes"] if int(n["level"]) >= 1]
    # mask-count rule: masks per node = len(node.mask_list) (export_e.py "n_masks")
    n_masks = {str(n["id"]): int(n["n_masks"]) for n in hj["nodes"] if int(n["level"]) >= 1 and "n_masks" in n}
    cfg = json.load(open(e_dir / "config.json"))
    pp = np.load(e_dir / "pairs_per_frame.npz", allow_pickle=False)
    pairs = {"pairs": np.asarray(pp["pairs"], np.int64), "dmin_vox": np.asarray(pp["pair_dmin_vox"], np.int64),
             "rec_pair": np.asarray(pp["rec_pair"], np.int64), "rec_frame": np.asarray(pp["rec_frame"], np.int64),
             "rec_same": np.asarray(pp["rec_same_mask"], bool), "frames_src": [int(x) for x in pp["frames_src"]]}
    if len(pairs["rec_frame"]) and pairs["rec_frame"].max() >= len(pairs["frames_src"]):
        raise ValueError(f"{e_dir}: rec_frame is not an index into frames_src")
    return {"pts": pts, "atom_of_point": aop, "n_e_atoms": int(aop.max()) + 1 if len(aop) else 0, "nodes": nodes, "pairs": pairs,
            "n_masks": n_masks, "source": {"dir": str(e_dir), "sha256": want, "mask_source": cfg.get("mask_source"), "scene": hj.get("scene"),
                       "n_points": int(len(pts)), "n_nodes_level_ge1": len(nodes)}}


N_BOX_MODES = ("support", "thin", "vision")  # support = default; thin = node points only (ablation);
# vision = box from the node's multi-view masks (audit/vision.py hulls, visual-hull carving), then the same support extension (ablation)
SINGLE_MASK_MODES = ("keep", "drop")  # decisions.LR_AUDIT_SINGLE_MASK: keep = default; drop = MaskClustering rule
MC_MIN_MASKS = 2  # copied from MaskClustering post_process.py `len(node.mask_list) < 2`


def measured_top(P: np.ndarray, Nrm: np.ndarray, box: dict, floor_z: float):
    """Measured top of a box: modal 1 cm bin (+0.005) of the up-facing points (|nz| > TT_UP_NZ) in its footprint between
    max(floor + TT_Z_MIN_ABOVE_FLOOR_M, box bottom) and box top + TT_SEARCH_M.
    None when fewer than TT_MIN_PTS points (unmeasured)."""
    lx, ly = S._loc(P, box)
    W, D, H = (float(v) for v in box["size"])
    z0 = float(box["center"][2]) - H / 2; z1 = z0 + H
    inF = (np.abs(lx) <= W / 2) & (np.abs(ly) <= D / 2)
    up = np.abs(Nrm[:, 2]) > S.TT_UP_NZ
    zlo = max(floor_z + S.TT_Z_MIN_ABOVE_FLOOR_M, z0)
    zs = P[inF & up & (P[:, 2] > zlo) & (P[:, 2] < z1 + S.TT_SEARCH_M), 2]
    if len(zs) < S.TT_MIN_PTS:
        return None
    h, e = np.histogram(zs, bins=np.arange(zlo, z1 + S.TT_SEARCH_M + 0.01, 0.01))
    return float(e[h.argmax()] + 0.005)


def support_z(nbox: dict, node_bottom: float, priors: dict, tops: dict, floor_d: float) -> tuple[float, str]:
    """Height an N box stands on: the highest measured top of a prior box under it, else the depth floor.
    # copied rule from layout/graph.py (stacked on a lower object: the supporter's bottom is below ours, footprints
    overlap >= SUPPORT_OVERLAP of the smaller one, the highest top wins). Its gap test (SUPPORT_TOL around our underside) is
    replaced, because a node's underside is unknown: the supporter's MEASURED top must lie at least TT_SLAB_M ("tops
    closer than a slab are one surface", as cells.py) below the node's lowest point, so a node that IS a box's top
    surface is not stood on that box. Floor = blocks.floor_depth ."""
    from litereality_agent.pipeline.scene_init.layout.graph import SUPPORT_OVERLAP, footprint_overlap
    best = None
    for n in sorted(priors):
        b, t = priors[n], tops.get(n)
        if t is None:
            continue
        if float(b["center"][2]) - float(b["size"][2]) / 2 >= node_bottom - 1e-6:   # graph.py
            continue
        if t > node_bottom - S.TT_SLAB_M:
            continue
        if footprint_overlap(nbox, b) < SUPPORT_OVERLAP:   # graph.py
            continue
        if best is None or t > best[0]:
            best = (t, n)
    return (best[0], f"measured top of {best[1]}") if best else (float(floor_d), "depth floor")


def node_candidates(E: dict, apts: np.ndarray, n_box: str = "thin", P=None, Nrm=None, priors=None, tops=None,
                    floor_d: float | None = None, vision: dict | None = None, base_ids=None, single_mask: str = "keep") -> dict:
    """N family: hierarchy nodes (level >= 1) moved onto the fused atom points: an atom point takes the E atom of
    the nearest E point within E_MATCH_M (else none); a node's points = atom points whose E atom is in the node. Nodes with the
    same point set are one candidate (lowest level kept, the others listed as aliases); a node is a candidate when its fitted
    box (evidence.yaw_obb) has a largest side >= SMALL_EXTENT_M (the large-object size).
    Label of an atom point = class of E atoms with the same membership in the kept nodes (-1: none), so build() cuts atoms at
    node boundaries only (not at E's own prior-box cut). -> {"label", "nodes": [{"id", "aliases", "level", "box", "classes"}],
    "stats"}.
    base_ids (band keep all / hint; decisions.LR_AUDIT_BAND_KEEP): ids of the nodes that are candidates on the atom
    points WITHOUT the band-kept points (build keep_base); with n_box "support", a node not among them exists only through
    the band and gets the existing "thin" box (node points only, no support extension). None = every node uses n_box.
    single_mask (decisions.LR_AUDIT_SINGLE_MASK): "keep" = default; "drop" = after every rule above, a node whose
    point set no node with >= MC_MIN_MASKS masks holds is no candidate (MaskClustering's instance rule; nodes with the same
    point set are one candidate, so the largest mask count among them counts: a merged node's mask list is the union of its
    children's, MaskClustering cluster_into_new_nodes). Each dropped node goes to "dropped" (id, aliases, level, n_masks,
    reason "single_mask", the box this variant would have used), never silently; stats get single_mask_dropped."""
    from scipy.spatial import cKDTree
    if single_mask not in SINGLE_MASK_MODES:
        raise ValueError(f"single_mask {single_mask!r} not in {SINGLE_MASK_MODES}")
    if single_mask == "drop" and "n_masks" not in E:
        raise ValueError("single_mask 'drop' needs E['n_masks'] (load_e of a hierarchy.json with n_masks)")
    apts = np.asarray(apts, float).reshape(-1, 3)
    if not len(apts) or not len(E["pts"]):
        return {"label": np.full(len(apts), -1, np.int64), "nodes": [], "stats": {"matched_points": 0}, "dropped": []}
    d, j = cKDTree(E["pts"]).query(apts, k=1, distance_upper_bound=E_MATCH_M)
    ok = np.isfinite(d)
    ea = np.full(len(apts), -1, np.int64)
    ea[ok] = E["atom_of_point"][j[ok]]
    groups = {}
    for nid, lvl, at in sorted(E["nodes"], key=lambda t: (t[1], t[0])):
        groups.setdefault(at.tobytes(), []).append((nid, lvl, at))
    kept, small, empty, band_thin, dropped = [], 0, 0, [], []
    for g in groups.values():
        nid, lvl, at = g[0]
        m = np.isin(ea, at)
        thin_band = n_box == "support" and base_ids is not None and nid not in base_ids   # band keep: exists only via the band
        if n_box == "vision":    # box from the masks; points never required (a node without atom points has an empty support)
            vb = (vision or {}).get("boxes", {}).get(nid)
            if vb is None:
                empty += 1
                continue
            obb = {k: vb[k] for k in _BOX_KEYS}
        else:
            if m.sum() < 3:
                empty += 1
                continue
            obb = yaw_obb(apts[m])
        sup = None
        if n_box in ("support", "vision") and not thin_band:  # extend down to the measured support (a top-only node is not a furniture box)
            z0, z1 = obb["center"][2] - obb["size"][2] / 2, obb["center"][2] + obb["size"][2] / 2
            zs, sup = support_z(obb, z0, priors or {}, tops or {}, floor_d)
            zs = min(zs, z0)
            obb = {**obb, "center": [obb["center"][0], obb["center"][1], (zs + z1) / 2], "size": [obb["size"][0], obb["size"][1], z1 - zs]}
        elif n_box != "thin" and not thin_band:   # thin_band implies n_box "support" (valid)
            raise ValueError(f"n_box {n_box!r} not in {N_BOX_MODES}")
        # size rule on the box this variant uses: the candidate set aims at recall; errors are controlled
        # by selection (energy + CPSS + tau), not by pruning candidates, with ONE exception behind the
        # flag LR_AUDIT_SINGLE_MASK=drop (default keep): single-mask nodes, see the next block
        if max(obb["size"]) < SMALL_EXTENT_M:
            small += 1
            continue
        # exception to "recall, not pruning" (flag single_mask="drop", default keep): selection did NOT control
        # single-mask nodes. On the development rooms every false add at tau 0.9 was a node held by ONE mask, which
        # MaskClustering itself never makes an instance
        # (post_process.py); they pass because (A) a node on a box top is extended to
        # the floor (support_z) and so passes the size rule only through the extension, and (B) background D_out is capped
        # per point (energy.py) so a few points just outside a box outweigh one kappa. The copied rule
        # adds no number and no name; dropped nodes are listed with their box, never removed silently.
        if single_mask == "drop":
            nm = max(int(E["n_masks"].get(x[0], 0)) for x in g)
            if nm < MC_MIN_MASKS:
                dropped.append({"id": nid, "aliases": [x[0] for x in g[1:]], "level": lvl, "n_masks": nm, "reason": "single_mask",
                                "center": [round(float(v), 4) for v in obb["center"]], "size": [round(float(v), 4) for v in obb["size"]],
                                "yaw": round(float(obb["yaw"]), 4), "support": sup, "n_points": int(m.sum())})
                continue
        kept.append({"id": nid, "level": lvl, "aliases": [x[0] for x in g[1:]], "e_atoms": at, "support": sup,
                     "box": {"category": None, **{k: obb[k] for k in _BOX_KEYS}}})
        if thin_band:
            band_thin.append(nid)
    memb = np.zeros((E["n_e_atoms"], len(kept)), bool)
    for k, nd in enumerate(kept):
        memb[nd["e_atoms"], k] = True
    if len(kept):
        _, cls = np.unique(memb, axis=0, return_inverse=True)
        cls = np.asarray(cls).ravel().astype(np.int64)
        cls[~memb.any(axis=1)] = -1
    else:
        cls = np.full(E["n_e_atoms"], -1, np.int64)
    label = np.where(ea >= 0, cls[np.maximum(ea, 0)], -1)
    for nd in kept:
        nd["classes"] = np.unique(cls[nd["e_atoms"]])
        nd["classes"] = nd["classes"][nd["classes"] >= 0]
        del nd["e_atoms"]
    stats = {"matched_points": int(ok.sum()), "atom_points": int(len(apts)), "distinct_nodes": len(groups),
             "kept": len(kept), "below_size": small, "without_points": empty, "match_m": E_MATCH_M, "n_box": n_box,
             "on_box": sum(1 for nd in kept if (nd["support"] or "").startswith("measured top")),
             "on_floor": sum(1 for nd in kept if nd["support"] == "depth floor")}
    if base_ids is not None:   # band keep all / hint only (keys absent otherwise: stats of flag-off builds unchanged)
        stats.update(band_only_thin=len(band_thin), band_only_thin_ids=sorted(band_thin))
    if single_mask == "drop":   # mask-count rule only (keys absent otherwise: stats of flag-off builds unchanged)
        stats.update(single_mask_dropped=len(dropped), single_mask_rule="MaskClustering post_process.py:180-195 (run_masks.py:118)")
    return {"label": label, "nodes": kept, "e_atom": ea, "stats": stats, "dropped": dropped}


def box_node_candidates(E, atoms: dict, boxes: dict) -> list[dict]:
    """X family: for each prior box b and node n with atoms in b, the atoms of n inside b, box refit to them
    (yaw nearest the prior yaw mod 90 deg for chairs). Needs E."""
    raise NotImplementedError("X candidates need evidence E (mask-consensus hierarchy), not built yet (plan E1-E6)")


# ---- atoms ----
def voxelize(P: np.ndarray, v: float = GRID_M) -> tuple[np.ndarray, np.ndarray]:
    """-> (unique int voxel keys sorted lexicographically, centroids) (as evidence.voxel_down, keys kept)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if not len(P):
        return np.zeros((0, 3), np.int64), np.zeros((0, 3))
    k = np.floor(P / v).astype(np.int64)
    uk, inv = np.unique(k, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    cnt = np.bincount(inv, minlength=len(uk))
    cen = np.stack([np.bincount(inv, weights=P[:, a], minlength=len(uk)) / cnt for a in range(3)], axis=1)
    return uk, cen


def components(keys: np.ndarray, label: np.ndarray | None = None) -> np.ndarray:
    """26-connected components of voxel keys (unique, lexicographic order); with `label`, only equal labels connect.
    Component ids ordered by their first voxel (deterministic)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(keys)
    if n == 0:
        return np.zeros(0, np.int64)
    k = keys - keys.min(axis=0) + 1
    dims = k.max(axis=0) + 2
    code = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    if np.any(np.diff(code) <= 0):
        raise ValueError("voxel keys not unique / not lexicographically sorted")
    rows, cols = [np.arange(n)], [np.arange(n)]
    for o in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]:
        nc = ((k[:, 0] + o[0]) * dims[1] + (k[:, 1] + o[1])) * dims[2] + (k[:, 2] + o[2])
        j = np.minimum(np.searchsorted(code, nc), n - 1)
        hit = code[j] == nc
        if label is not None:
            hit &= label[j] == label
        rows.append(np.flatnonzero(hit)); cols.append(j[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    _, first = np.unique(lab, return_index=True)
    remap = np.empty(len(first), np.int64); remap[np.argsort(first)] = np.arange(len(first))
    return remap[lab]


def _vol(b: dict) -> float:
    return float(np.prod(np.asarray(b["size"], float)))


def shell_distance(pts: np.ndarray, shell: dict | None) -> np.ndarray:
    """Distance to the nearest RoomPlan plane (floor, ceiling, walls within their length): evidence._residuals."""
    if shell is None or not len(pts):
        return np.full(len(pts), np.inf)
    res = _residuals(np.asarray(pts, float), shell, _wall_frames(shell, DEFAULT_PARAMS))
    d = np.full(len(pts), np.inf)
    for r, dom in res.values():
        d = np.where(dom, np.minimum(d, np.abs(r)), d)
    return d


def _outside(pts: np.ndarray, box: dict) -> np.ndarray:
    """Per point distance outside the box (0 inside): evidence.box_gap (evidence.py) without the min over points."""
    half = np.asarray(box["size"], float) / 2.0
    return np.sqrt((np.maximum(np.abs(_local(np.asarray(pts, float), box)) - half, 0.0) ** 2).sum(axis=1))


def build(P: np.ndarray, N: np.ndarray, keep: np.ndarray, frames: dict | None, pr: dict, shell: dict | None, floor_z: float,
          floor_d: float, ceil: float, E=None, node_cuts: dict | None = None, log=print, n_box: str = "support",
          vision: dict | None = None, extra: list[dict] | None = None, x_family: bool = True,
          keep_base: np.ndarray | None = None, single_mask: str = "keep") -> dict:
    """H from the fused frame-A points P / normals N (surfaces.fuse), `keep` (points the caller keeps: in room, not in a
    measured shell band), `pr` = prior(...), E = load_e(...) or None (depth-only H; with E the N family and the X family
    (chairs.add_x; x_family=False leaves it out, comparison rows only) are added). -> H (arrays + candidate list), see module doc.
    keep_base (band keep all / hint; decisions.keep_mask mode "off"): the keep without the band points a mask
    holds; N nodes that are no candidate on it get the thin box (node_candidates base_ids). None = not used.
    single_mask (decisions.LR_AUDIT_SINGLE_MASK): node_candidates' mask-count rule; dropped nodes -> H["n_dropped"]."""
    from scipy import sparse
    P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3)
    boxes, adds, members = pr["boxes"], pr["adds"], pr["members"]
    owners = sorted(boxes) + sorted(adds)
    obox = {n: (boxes.get(n) or adds[n]) for n in owners}
    # S cuts (top-surface prior boxes, resized ones included; pinned adds excluded: their pieces could never be chosen)
    cuts = {n: depth_cuts(P, N, boxes[n], floor_z, frames, (node_cuts or {}).get(n)) for n in sorted(boxes) if S.is_top_surface(boxes[n])}
    # atoms
    keys, apts = voxelize(P[np.asarray(keep, bool)], GRID_M)
    comp = components(keys)
    comp_ext = np.zeros(int(comp.max()) + 1 if len(comp) else 0)
    order = np.argsort(comp, kind="stable"); bounds = np.searchsorted(comp[order], np.arange(len(comp_ext) + 1))
    for c in range(len(comp_ext)):
        q = apts[order[bounds[c]:bounds[c + 1]]]
        comp_ext[c] = max(yaw_obb(q)["size"]) if len(q) >= 3 else 0.0
    owner = np.full(len(apts), -1, np.int64); ovol = np.full(len(apts), np.inf)
    for oi, n in enumerate(owners):   # smallest containing box; ties -> earlier name (owners sorted)
        m = in_box(apts, obox[n]) & (_vol(obox[n]) < ovol)
        owner[m] = oi; ovol[m] = _vol(obox[n])
    member = np.full(len(apts), -1, np.int64); cx = np.zeros(len(apts), np.int64); cy = np.zeros(len(apts), np.int64)
    for oi, n in enumerate(owners):
        sel = np.flatnonzero(owner == oi)
        if not len(sel):
            continue
        if n in members:
            mv = np.full(len(sel), np.inf)
            for mi, mn in enumerate(sorted(members[n])):
                m = in_box(apts[sel], members[n][mn]) & (_vol(members[n][mn]) < mv)
                member[sel[m]] = mi; mv[m] = _vol(members[n][mn])
        if n in cuts:
            L = cells.local(apts[sel], obox[n])
            cx[sel] = np.searchsorted(cuts[n]["x"]["positions"], L[:, 0], side="right")
            cy[sel] = np.searchsorted(cuts[n]["y"]["positions"], L[:, 1], side="right")
    nc = None
    if E is not None:
        tops = {n: measured_top(P, N, obox[n], floor_z) for n in owners} if n_box in ("support", "vision") else {}
        base = None
        if keep_base is not None and n_box == "support":   # band keep: which nodes exist without the band points
            if np.any(np.asarray(keep_base, bool) & ~np.asarray(keep, bool)):
                raise ValueError("keep_base must be a subset of keep (keep without the band points)")
            _, abase = voxelize(P[np.asarray(keep_base, bool)], GRID_M)
            base = frozenset(nd["id"] for nd in node_candidates(E, abase, n_box, P, N, obox, tops, floor_d, vision,
                                                                single_mask=single_mask)["nodes"])
        nc = node_candidates(E, apts, n_box, P, N, obox, tops, floor_d, vision, base_ids=base, single_mask=single_mask)
    elab = nc["label"] if nc is not None else np.full(len(apts), -1, np.int64)
    # candidate source V (audit/vsource.py): extra=None -> constant -1 column, atoms unchanged
    xv = VS.box_labels(apts, extra) if extra else None
    xlab = xv["label"] if xv is not None else np.full(len(apts), -1, np.int64)
    region = (np.unique(np.c_[owner, member, cx, cy, elab, xlab], axis=0, return_inverse=True)[1].ravel() if len(apts)
              else np.zeros(0, int))
    atom_of = components(keys, region)
    n_atoms = int(atom_of.max()) + 1 if len(atom_of) else 0
    first = np.full(n_atoms, -1, np.int64)
    first[atom_of[::-1]] = np.arange(len(atom_of))[::-1]
    a_owner, a_member, a_cx, a_cy, a_cls = owner[first], member[first], cx[first], cy[first], elab[first]
    a_xcls = xlab[first]   # V membership class per atom (vsource)
    a_small = comp_ext[comp[first]] < SMALL_EXTENT_M if n_atoms else np.zeros(0, bool)
    a_npts = np.bincount(atom_of, minlength=n_atoms)
    # columns
    samples, col_of, ncol = [], [], 0
    own_cols = {}

    def add_cols(key, box):
        nonlocal ncol
        cs = B.column_samples(box, floor_d, ceil)
        samples.append(cs["samples"]); col_of.append(cs["col"] + ncol)
        own_cols[key] = (np.arange(cs["n_cols"]) + ncol, cs["local_xy"])
        ncol += cs["n_cols"]

    cands = []

    def add(cid, family, parent, box, support, cols, pinned=False):
        cands.append({"id": cid, "family": family, "parent": parent, "box": box, "support": np.asarray(support, np.int64),
                      "cols": np.asarray(cols, np.int64), "pinned": pinned, "object": family != "background"})

    for oi, n in enumerate(owners):
        add_cols(n, obox[n])
        fam = "L" if n in adds else "P"
        add(f"{fam}:{n}", fam, n, {k: obox[n][k] for k in ("category", *_BOX_KEYS)}, np.flatnonzero(a_owner == oi), own_cols[n][0],
            pinned=fam == "L")
    for oi, n in enumerate(owners):
        for mi, mn in enumerate(sorted(members.get(n, {}))):
            add_cols((n, mn), members[n][mn])
            add(f"U:{n}/{mn}", "U", n, {k: members[n][mn][k] for k in ("category", *_BOX_KEYS)},
                np.flatnonzero((a_owner == oi) & (a_member == mi)), own_cols[(n, mn)][0])
    for oi, n in enumerate(owners):
        if n not in cuts:
            continue
        cid, cxy = own_cols[n]
        for pc in pieces(obox[n], cuts[n]):
            ax = 0 if pc["axis"] == "x" else 1
            ac = a_cx if ax == 0 else a_cy
            sup = np.flatnonzero((a_owner == oi) & (ac >= pc["i"]) & (ac < pc["j"]))
            lo_, hi_ = pc["interval_local"]
            last = pc["j"] == len(cuts[n][pc["axis"]]["positions"]) + 1
            cm = (cxy[:, ax] >= lo_) & ((cxy[:, ax] <= hi_) if last else (cxy[:, ax] < hi_))
            add(f"S:{n}/{pc['axis']}/{pc['i']}-{pc['j']}", "S", n, pc["box"], sup, cid[cm])
    for nd in (nc["nodes"] if nc is not None else []):
        add_cols(("N", nd["id"]), nd["box"])
        add(f"N:{nd['id']}", "N", None, nd["box"], np.flatnonzero(np.isin(a_cls, nd["classes"])), own_cols[("N", nd["id"])][0])
        cands[-1]["aliases"] = nd["aliases"]
    for nd in (xv["nodes"] if xv is not None else []):   # V: N-type object candidates (vsource doc), marked source "V"
        add_cols(("N", nd["id"]), nd["box"])
        add(f"N:{nd['id']}", "N", None, nd["box"], np.flatnonzero(np.isin(a_xcls, nd["classes"])), own_cols[("N", nd["id"])][0])
        cands[-1]["source"] = "V"
    for a in range(n_atoms):
        add(f"B:{a}", "background", None, None, [a], [])
    M = len(cands)
    sup = sparse.csr_matrix((np.ones(sum(len(c["support"]) for c in cands), bool),
                             (np.repeat(np.arange(M), [len(c["support"]) for c in cands]),
                              np.concatenate([c["support"] for c in cands]) if M else np.zeros(0, int))), shape=(M, n_atoms))
    colm = sparse.csr_matrix((np.ones(sum(len(c["cols"]) for c in cands), bool),
                              (np.repeat(np.arange(M), [len(c["cols"]) for c in cands]),
                               np.concatenate([c["cols"] for c in cands]) if M else np.zeros(0, int))), shape=(M, max(ncol, 0)))
    # D_out geometry: per object candidate, distance outside its box of each support point (sparse, > 0 only)
    pt_rows, pt_cols, pt_d = [], [], []
    by_atom = np.argsort(atom_of, kind="stable"); starts = np.searchsorted(atom_of[by_atom], np.arange(n_atoms + 1))
    for i, c in enumerate(cands):
        if not c["object"] or not len(c["support"]):
            continue
        pi = np.concatenate([by_atom[starts[a]:starts[a + 1]] for a in c["support"]])
        d = _outside(apts[pi], c["box"])
        nz = d > 0
        pt_rows.append(np.full(int(nz.sum()), i)); pt_cols.append(pi[nz]); pt_d.append(d[nz])
    dout = sparse.csr_matrix((np.concatenate(pt_d) if pt_d else np.zeros(0),
                              (np.concatenate(pt_rows) if pt_rows else np.zeros(0, int),
                               np.concatenate(pt_cols) if pt_cols else np.zeros(0, int))), shape=(M, len(apts)))
    no_bg = np.zeros(n_atoms, bool)
    for n in pr["resized"]:
        no_bg[a_owner == owners.index(n)] = True
    smp = np.vstack(samples) if samples else np.zeros((0, 3))
    H = {"cands": cands, "support": sup, "cols": colm, "dout": dout, "owners": owners, "prior_names": sorted(boxes),
         "adds": sorted(adds), "resized": list(pr["resized"]), "members": {n: sorted(v) for n, v in members.items()},
         "cuts": cuts, "atom_pts": apts, "atom_of": atom_of, "n_atoms": n_atoms, "atom_small": a_small, "atom_npts": a_npts,
         "atom_owner": a_owner, "no_bg_atoms": no_bg, "pt_shell_d": shell_distance(apts, shell),
         "samples": smp, "col_of_sample": np.concatenate(col_of) if col_of else np.zeros(0, np.int64), "n_cols": ncol,
         "index": {c["id"]: i for i, c in enumerate(cands)},
         "floor_z": floor_z, "floor_d": floor_d, "ceil": ceil}
    H["e_source"] = E["source"] if E is not None else None
    H["pt_e_atom"] = nc["e_atom"] if nc is not None else None   # E atom of each atom point (-1: none), for blocks.mask_pairs
    H["n_stats"] = nc["stats"] if nc is not None else None
    H["n_dropped"] = nc["dropped"] if nc is not None else []   # mask-count rule: nodes dropped as single_mask (empty under keep)
    if E is not None and x_family:  # chair refit X (audit/chairs.py); keys = voxel keys of P[keep]
        from . import chairs as X
        X.add_x(H, keys, E, log=log)
    fam = {f: sum(c["family"] == f for c in cands) for f in ("P", "L", "U", "S", "N", "background")}
    log(f"audit.candidates: {len(apts)} atom points, {n_atoms} atoms, {ncol} columns ({len(smp)} samples), candidates {fam}")
    return H


def query_points(H: dict) -> np.ndarray:
    """Points the block cache counts: atom points, then column samples (energy.half_evidence splits at len(atom_pts))."""
    return np.vstack([H["atom_pts"], H["samples"]]) if len(H["samples"]) else H["atom_pts"]


def prior_assignment(H: dict) -> np.ndarray:
    """x of the unchanged prior: every P and L candidate, background for every atom outside P / L supports."""
    x = np.zeros(len(H["cands"]), bool)
    covered = np.zeros(H["n_atoms"], bool)
    for i, c in enumerate(H["cands"]):
        if c["family"] in ("P", "L"):
            x[i] = True; covered[c["support"]] = True
    for i, c in enumerate(H["cands"]):
        if c["family"] == "background" and not covered[c["support"][0]]:
            x[i] = True
    return x


def box_of(c: dict) -> dict | None:
    return None if c["box"] is None else {k: c["box"][k] for k in _BOX_KEYS}
