"""S1 room measurement: stage-1 pack -> objects[].pose / size / count_group /
frames, relation candidates checked by geometry, evidence/measure/*.json with the link-quality flag.

WRAPS litereality_agent/twin/measure (stage1_pack.load_pack / own_points / own_link / link_iou / box_corners / in_box;
nothing is copied). New here: the box-vs-own-points numbers per object, fit_box (size from points), the yaw
candidates, and the stage-1 relation word -> relation type rule (RELATION_RULE; reason in SKILL.md).
Numbers come from code only; no agent and no model is called. Every [arbitrary] number is chosen by hand.
Needs numpy + PIL; no pydantic import is needed to READ a pack.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

try:
    from . import _base
except ImportError:                                   # loaded by file path (a test-side measure.py)
    import importlib.util as _u
    _s = _u.spec_from_file_location("_s1_base", Path(__file__).with_name("_base.py"))
    _base = _u.module_from_spec(_s)
    _s.loader.exec_module(_base)

SKILL = "s1_room_measure"
EVIDENCE_SCHEMA = "harness.s1.measure/1"
SUPPORT_TOL_M = 0.05     # [arbitrary] |item bottom - host top| for a geometry-checked "supports"
INSIDE_MIN = 0.5         # [arbitrary] share of the item's box volume inside the host's box for a "contains" candidate
INSIDE_GRID = 5          # sample points per axis of the item's box for that share
MIN_POINTS = 50          # [arbitrary] own depth points (ok-link frames) below which pose / size are marked estimated
Q_LO, Q_HI = 0.01, 0.99  # [arbitrary] quantiles of the own points for the reported extents
TOP_MIN_POINTS = 200     # [arbitrary] own points needed to measure a top
TOP_Q = 0.98             # [arbitrary] the top of an object = this quantile of its own points' height
TOP_BAND_M = 0.03        # [arbitrary] points within 3 cm under that height = the top patch
TOP_CELL_M = 0.05        # [arbitrary] footprint cells for the patch coverage
TOP_COVER_MIN = 0.20     # [arbitrary] the top counts as SEEN when the patch covers >= 20 % of the box footprint cells
TOP_RECHECK_M = 0.30     # [arbitrary] a measured top this far from the stage-1 top is flagged for recheck_measure
EDGE_K, EDGE_TOL_M = 3, 0.03   # [arbitrary] an upper edge = 3 frames agree within 3 cm
RES_STRIDE = 4           # [arbitrary] every 4th depth pixel for the residual / free-space clouds
RES_VOX_M = 0.10         # [arbitrary] residual voxel
RES_BOX_MARGIN_M = 0.05  # = stage1_pack.BOX_MARGIN: points this close to an object box belong to it
RES_SHELL_M = 0.10       # [arbitrary = layout AGAINST_TOL] points this close to floor / ceiling / a wall plane are shell
RES_MIN_VOX = 8          # [arbitrary] voxels (each seen in >= 2 frames) a residual cluster needs
RES_MIN_FRAMES = 2       # an add needs mask + depth in >= 2 frames
RES_MASK_SHARE = 0.5     # [arbitrary] share of a cluster's points of a frame under ONE unlinked stage-1 mask
OVS_Q = (0.02, 0.98)     # [arbitrary] robust span of the own points
OVS_GAP_M, OVS_GAP_FRAC = 0.10, 0.15   # [arbitrary] an end is a shrink candidate when the box runs this far past the points
OVS_MARGIN_M = 0.03      # [arbitrary] proposed end = points end + this
OVS_MAX_CUT = 0.5        # [arbitrary] a trial that removes more than half of an extent is not applied (flag for recheck)
OVS_RECALL_DROP = 0.02   # [arbitrary] mask area left outside the shrunk box, per frame, that counts as 'worse'
RES_SEE_THROUGH = 2      # [arbitrary] frames whose rays pass THROUGH a cluster = glass / reflection, not an object
RES_SAME_MASK = 0.3      # [arbitrary] share of an existing object's projected box under the cluster's mask = that object's mask
RES_NEAR_M = 0.3         # [arbitrary] how near an existing box must be for that test
RES_SECOND_SHARE = 0.2   # [arbitrary] share of a second mask id in a cluster (>= 2 frames) = two items in one box
RES_MAX_SIDE_M = 3.0     # [arbitrary] a cluster wider than this is not one object (chained points). An absolute length chosen
                         # on one development room; settings key HARNESS_RES_MAX_SIDE_M (run.Run.__init__ sets it, default
                         # 3.0); also the props worker's LARGE_MAX_SIDE (props.start passes the key)
RES_GLASS_T_M = 0.12     # [arbitrary] a see-through cluster this thin in one horizontal direction ...
RES_GLASS_MIN_M = 0.40   # [arbitrary] ... and at least this wide and tall = a pane (part hint glass_partition)
RES_SURF_MIN_CELLS = 8   # [arbitrary] in-plane cells (RES_VOX_M) of a flat item on the floor / a wall (0.08 m^2)
OVS_MIN_RAYS, OVS_MIN_FRAMES = 20, 2   # [arbitrary] camera rays through the empty part per frame, frames needed
YAW_MARGIN = 0.05        # [arbitrary] a yaw candidate must beat the current mean IoU by this much ...
YAW_MIN_FRAMES = 2       # ... in at least this many frames

# stage-1 relation word -> what S1 does with it (SKILL.md "Relation mapping" gives the reason of each row)
RELATION_RULE = {
    "supported_by": "supports candidate when the host is an object; source = measure when |bottom - top| <= SUPPORT_TOL_M "
                    "and the item's centre lies over the host's footprint, else it stays the P0 stage1 candidate; "
                    "host = floor -> no relation row (the shell is not an object), kept in evidence as shell.floor_gap_m",
    "tucked_under": "contains candidate (host = the other object) only when >= INSIDE_MIN of the item's box volume lies "
                    "inside the host's box; else no relation row (near / under, not inside), kept in evidence",
    "against": "no relation row (the other end is a shell wall, not an object; touching a wall is not a coupling); kept "
               "in evidence as shell.wall / wall_gap_m",
    "belongs_to": "no relation row (a chair of a table setting: a grouping, no physical coupling); kept in evidence "
                  "as near[] for the place factor and the yaw candidates",
    "clashes": "no relation row (two stage-1 boxes overlap = a measurement conflict, not a coupling); kept in evidence "
               "as box_overlap[] -> start-overlap check and recheck_measure",
}
ATTACHED_RULE = ("attached_to: no stage-1 word states a fixing, so S1 writes no attached_to candidate; they are added "
                 "by the builder's structure unit (P2) or a set_relation op and decided by the S3 follow test")


def _tw():
    _base.setup()
    from litereality_agent.twin.measure import stage1_pack as SP
    return SP


def load_pack(pack_dir, expect_sha256=None):
    """The frozen pack (refuses a pack whose hash differs). -> twin.measure.stage1_pack.load_pack dict."""
    return _tw().load_pack(pack_dir, expect_sha256=expect_sha256)


def _R(yaw_deg):
    a = math.radians(float(yaw_deg))
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def box_pose(box) -> list:
    """stage-1 box {center, size, yaw_deg} -> 4x4 pose (scan frame, Z up, metres): rotation about z by yaw, origin =
    the box centre."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _R(box.get("yaw_deg", box.get("yaw", 0.0))), np.asarray(box["center"], float)
    return [[round(float(v), 6) for v in r] for r in T]


def _b(box):
    return {"center": box["center"], "size": box["size"], "yaw": box.get("yaw_deg", box.get("yaw", 0.0))}


def fit_box(points, yaw_deg=None, q: float = 0.0) -> dict:
    """Size of a box from its surface points (N,3), Z up. yaw given -> extents along that yaw; yaw None -> the yaw in
    [0, 90) with the smallest footprint area (0.25 deg scan, then 0.01 deg around the best; deterministic).
    q = quantile cut per side (0 = min / max). -> {"size": [sx, sy, sz], "center": [...], "yaw_deg", "n"}.
    Only surfaces the points cover are measured: a box seen from one side gives a short extent on the hidden axis."""
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError("fit_box needs >= 3 points")

    def ext(yaw):
        L = P @ _R(yaw)                                    # = R^T p
        lo = np.quantile(L, q, axis=0) if q > 0 else L.min(axis=0)
        hi = np.quantile(L, 1 - q, axis=0) if q > 0 else L.max(axis=0)
        return lo, hi

    if yaw_deg is None:
        best = None
        for step, span in ((0.25, None), (0.01, 0.25)):
            cands = np.arange(0.0, 90.0, step) if span is None else np.arange(best[1] - span, best[1] + span + 1e-9, step)
            for y in cands:
                lo, hi = ext(y)
                a = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
                if best is None or a < best[0] - 1e-12:
                    best = (a, float(y))
        yaw_deg = best[1] % 90.0
    lo, hi = ext(yaw_deg)
    c = _R(yaw_deg) @ ((lo + hi) / 2)
    return {"size": [round(float(v), 6) for v in hi - lo], "center": [round(float(v), 6) for v in c],
            "yaw_deg": round(float(yaw_deg), 4), "n": int(len(P))}


def reproject_iou(cam, box, mask, scale: int | None = None):
    """IoU of a photo mask (bool, jpg size) and the box projected into that camera (twin stage1_pack.link_iou).
    None when the box cannot be projected."""
    SP = _tw()
    s = SP.LINK_SCALE if scale is None else int(scale)
    m = np.asarray(mask, bool)[::s, ::s]
    return SP.link_iou(cam, _b(box), m, s)


def object_measure(pack, oid, ctx=None) -> dict:
    """One object's evidence document: box (pose / size source), own depth points of the ok-link frames compared with
    the box, link quality, and estimated = True when the box has no usable point support (a low-IoU link
    marks the value estimated, it does not refuse the object)."""
    SP = _tw()
    doc = pack["doc"]
    o = doc["objects"][oid]
    box = o["box"]
    c, R = np.asarray(box["center"], float), _R(box["yaw_deg"])
    frames = SP.object_frames(pack, oid)
    ok, low, nomask, pts = [], [], [], []
    for f in frames:
        P, link = SP.own_points(pack, oid, f)
        if link["kind"] != "mask":
            nomask.append(f)
        elif link["low_iou"]:
            low.append(f)
        else:
            ok.append(f)
            if len(P):
                pts.append(P)
    n = int(sum(len(p) for p in pts))
    ext = None
    if n >= 3:
        L = (np.concatenate(pts) - c) @ R
        lo, hi = np.quantile(L, Q_LO, axis=0), np.quantile(L, Q_HI, axis=0)
        half = np.asarray(box["size"], float) / 2
        ext = {"lo": [round(float(v), 4) for v in lo], "hi": [round(float(v), 4) for v in hi],
               "extent_over_box": [round(float((hi[i] - lo[i]) / (2 * half[i])), 4) if half[i] > 0 else None for i in range(3)],
               "top_gap_m": round(float(half[2] - hi[2]), 4), "quantiles": [Q_LO, Q_HI]}
    top = {"seen": False, "why": f"{n} own points < {TOP_MIN_POINTS}" if n < TOP_MIN_POINTS else None}
    mbox = {"center": [float(v) for v in box["center"]], "size": [float(v) for v in box["size"]], "yaw_deg": float(box["yaw_deg"])}
    if n >= TOP_MIN_POINTS:
        allp = np.concatenate(pts)
        z_top = float(np.quantile(allp[:, 2], TOP_Q))
        patch = (allp[allp[:, 2] >= z_top - TOP_BAND_M] - c) @ R
        half = np.asarray(box["size"], float) / 2
        nx, ny = max(1, int(round(2 * half[0] / TOP_CELL_M))), max(1, int(round(2 * half[1] / TOP_CELL_M)))
        ix = np.clip(((patch[:, 0] + half[0]) / (2 * half[0]) * nx).astype(int), 0, nx - 1)
        iy = np.clip(((patch[:, 1] + half[1]) / (2 * half[1]) * ny).astype(int), 0, ny - 1)
        cover = len(set(zip(ix.tolist(), iy.tolist()))) / float(nx * ny)
        bottom = float(box["center"][2] - half[2])
        s1_top = float(box["center"][2] + half[2])
        top = {"seen": bool(cover >= TOP_COVER_MIN), "z_q98": round(z_top, 4), "stage1_top_z": round(s1_top, 4),
               "cover": round(cover, 4), "delta_m": round(z_top - s1_top, 4), "why": None if cover >= TOP_COVER_MIN else
               f"top patch covers {cover:.2f} of the footprint < {TOP_COVER_MIN}: top not seen, stage-1 height kept"}
        if not top["seen"]:
            # upper-edge rule (a tall object shows its upper EDGE, never its top
            # face): the pooled height when EDGE_K frames agree with it, else the highest height EDGE_K frames agree on
            per = sorted((float(np.quantile(P_[:, 2], TOP_Q)) for P_ in pts if len(P_) >= 30), reverse=True)
            edge = None
            if sum(1 for v_ in per if abs(v_ - z_top) <= EDGE_TOL_M) >= EDGE_K:
                edge = z_top
            else:
                for i_ in range(len(per) - EDGE_K + 1):
                    if per[i_] - per[i_ + EDGE_K - 1] <= EDGE_TOL_M:
                        edge = sorted(per[i_:i_ + EDGE_K])[EDGE_K // 2]
                        break
            if edge is not None:
                z_top = float(edge)
                top.update(seen=True, how="upper edge agreed by frames", z_edge=round(z_top, 4), delta_m=round(z_top - s1_top, 4), why=None)
        if top["seen"] and z_top - bottom > 0.02:
            mbox["size"][2] = round(z_top - bottom, 6)
            mbox["center"][2] = round((z_top + bottom) / 2, 6)
            top["recheck"] = bool(abs(z_top - s1_top) > TOP_RECHECK_M)
    oversize = {"checked": False, "why": "no cameras given" if ctx is None else f"{n} own points < {MIN_POINTS}"}
    if ctx is not None and n >= MIN_POINTS:
        oversize = oversize_check(pack, oid, mbox, np.concatenate(pts), ok, ctx)
        if oversize.get("applied"):
            mbox = oversize["box_after"]
    why = []
    if not ok:
        why.append("no frame with an ok link (mask vs projected box IoU >= LINK_IOU_MIN)")
    if n < MIN_POINTS:
        why.append(f"{n} own depth points in ok-link frames < {MIN_POINTS}")
    shell, near, overlap, tucked = {}, [], [], []
    for r in o.get("relations", []):
        if r.get("role") != "source":
            continue
        a = r.get("attrs") or {}
        if r["relation"] == "supported_by" and r["other"] not in doc["objects"]:
            shell["floor_gap_m"] = a.get("gap")
        elif r["relation"] == "against":
            shell["wall"], shell["wall_gap_m"] = r["other"], a.get("gap")
        elif r["relation"] == "belongs_to":
            near.append({"other": r["other"], "gap_m": a.get("gap"), "facing_off_deg": a.get("facing_off_deg")})
        elif r["relation"] == "clashes":
            overlap.append({"other": r["other"], "depth_m": a.get("depth")})
        elif r["relation"] == "tucked_under":
            tucked.append({"other": r["other"], "depth_m": a.get("depth")})
    return {"schema": EVIDENCE_SCHEMA, "producer": SKILL, "inputs": {"pack_sha256": pack["sha256"]},
            "object": oid, "label": o.get("category"), "stage1_box": box, "box": mbox, "pose": box_pose(mbox),
            "size": [round(float(v), 6) for v in mbox["size"]], "top": top, "box_oversize": oversize,
            "frames": {"all": frames, "ok_link": ok, "low_iou": low, "no_mask": nomask, "best": o.get("best", [])},
            "link_quality": {"ok": len(ok), "low_iou": len(low), "no_mask": len(nomask)},
            "own_points": {"n_ok": n, "extent_in_box_axes": ext},
            "estimated": bool(why) or bool(oversize.get("size_estimated")),
            "estimated_why": why + (["box_oversize: " + oversize["size_estimated"]] if oversize.get("size_estimated") else []),
            "shell": shell, "near": near, "box_overlap": overlap, "tucked_under": tucked}


def _inside_share(item_box, host_box, SP) -> float:
    g = (np.arange(INSIDE_GRID) + 0.5) / INSIDE_GRID - 0.5
    loc = np.array([[x, y, z] for x in g for y in g for z in g]) * np.asarray(item_box["size"], float)
    P = loc @ _R(item_box["yaw_deg"]).T + np.asarray(item_box["center"], float)
    return float(SP.in_box(P, _b(host_box)).mean())


def relation_candidates(pack_doc) -> dict:
    """stage-1 relation words -> relation rows by RELATION_RULE. -> {"relations": [rows], "log": [one row per stage-1
    edge: word, item, other, mapped type or None, numbers, reason]} (nothing is dropped silently: every edge is in the
    log). Candidates only: status is always "candidate"; MuJoCo / photo checks decide (S3, S12)."""
    SP = _tw()
    objs = pack_doc["objects"]
    rows, log, contains = {}, [], {}
    for oid in sorted(objs):
        ib = objs[oid]["box"]
        for r in objs[oid].get("relations", []):
            if r.get("role") != "source":
                continue
            word, other = r["relation"], r["other"]
            e = {"word": word, "item": oid, "other": other, "type": None, "attrs": r.get("attrs") or {}}
            if word == "supported_by" and other in objs:
                hb = objs[other]["box"]
                gap = (ib["center"][2] - ib["size"][2] / 2) - (hb["center"][2] + hb["size"][2] / 2)
                over = bool(SP.in_box(np.array([[ib["center"][0], ib["center"][1], hb["center"][2]]]), _b(hb), SUPPORT_TOL_M)[0])
                good = abs(gap) <= SUPPORT_TOL_M and over
                rid = f"supports:{other}>{oid}"
                rows[rid] = {"id": rid, "type": "supports", "host": other, "item": oid,
                             "source": "measure" if good else "stage1", "status": "candidate",
                             "evidence_id": "measure/relations.json"}
                e.update(type="supports", bottom_minus_top_m=round(float(gap), 4), centre_over_host=over, geometry_ok=good,
                         reason="geometry checked" if good else "geometry check failed: kept as the stage-1 candidate")
            elif word == "tucked_under" and other in objs:
                share = _inside_share(ib, objs[other]["box"], SP)
                e.update(inside_share=round(share, 4))
                if share >= INSIDE_MIN:
                    contains.setdefault(oid, []).append((share, other))
                    e.update(type="contains", reason=f"inside share >= {INSIDE_MIN}")
                else:
                    e.update(reason=f"inside share < {INSIDE_MIN}: near / under, not inside")
            else:
                e.update(reason=RELATION_RULE.get(word, "word not in RELATION_RULE"))
            log.append(e)
    for oid, hosts in sorted(contains.items()):                       # one container per item: the largest share, then id
        share, host = sorted(hosts, key=lambda t: (-t[0], t[1]))[0]
        rid = f"contains:{host}>{oid}"
        rows[rid] = {"id": rid, "type": "contains", "host": host, "item": oid, "source": "measure",
                     "status": "candidate", "evidence_id": "measure/relations.json"}
        for e in log:
            if e["item"] == oid and e["type"] == "contains" and e["other"] != host:
                e.update(type=None, reason=f"inside {e['other']} too, but {host} holds the larger share (one container per item)")
    for rid in [k for k in rows if k.startswith("supports:")]:        # a contained item is not also 'supported by' its container
        h, it = rows[rid]["host"], rows[rid]["item"]
        if f"contains:{h}>{it}" in rows:
            del rows[rid]
            log.append({"word": "supported_by", "item": it, "other": h, "type": None, "replaced_by": "contains",
                        "reason": "same pair is a contains candidate: one relation per pair"})
    return {"relations": [rows[k] for k in sorted(rows)], "log": log,
            "rule": dict(RELATION_RULE, attached_to=ATTACHED_RULE),
            "params_arbitrary": {"SUPPORT_TOL_M": SUPPORT_TOL_M, "INSIDE_MIN": INSIDE_MIN, "INSIDE_GRID": INSIDE_GRID}}


def yaw_candidates(pack, oid, cams_by_frame) -> dict:
    """Yaw candidates = the measured box axes in 90 deg steps (a box is the same at +180, so two: the
    current yaw and +90 with the SAME size vector, i.e. the footprint turned a quarter), each scored by reprojection IoU
    against the frozen stage-1 masks in every frame of the object. change = True only when the other candidate beats
    the current one by YAW_MARGIN in >= YAW_MIN_FRAMES frames; an object whose current yaw wins is never touched.
    LIMIT: front vs back (the 180 deg case; seat / back part layout from masks) is NOT built here - a box cannot tell
    them apart. S1 reports the candidate; it never rotates an object (the patch is the planner's / P1 re-measure's)."""
    SP = _tw()
    box = pack["doc"]["objects"][oid]["box"]
    alt = {"center": box["center"], "size": box["size"], "yaw_deg": (box["yaw_deg"] + 90.0) % 360.0}
    per = []
    for f in SP.object_frames(pack, oid):
        m, cam = SP.object_mask(pack, oid, f), cams_by_frame.get(int(f))
        if m is None or cam is None:
            continue
        a, b = reproject_iou(cam, box, m), reproject_iou(cam, alt, m)
        if a is not None and b is not None:
            per.append({"frame": int(f), "current": round(a, 4), "plus90": round(b, 4)})
    wins = [p["frame"] for p in per if p["plus90"] - p["current"] >= YAW_MARGIN]
    return {"object": oid, "frames": per, "plus90_wins": wins, "change": len(wins) >= YAW_MIN_FRAMES,
            "params_arbitrary": {"YAW_MARGIN": YAW_MARGIN, "YAW_MIN_FRAMES": YAW_MIN_FRAMES}}


def _edge(coord, side: int) -> float:
    """Outer face position of noisy surface points along one axis (side +1 = high end, -1 = low end). A face seen
    from outside gives a density PEAK at the face (-> mean of the points around the peak); a face not seen leaves
    only the ends of the neighbouring faces = a density CLIFF (-> the half-height crossing). 1 mm bins, 5 mm box
    smoothing, 3 cm search band [all arbitrary]."""
    s = np.sort(side * np.asarray(coord, float))
    mx = float(np.quantile(s, 0.999))
    lo, hi = mx - 0.04, mx + 0.02
    h, edges = np.histogram(s, bins=60, range=(lo, hi))
    dens = np.convolve(h.astype(float), np.ones(5) / 5, mode="same")
    cen = (edges[:-1] + edges[1:]) / 2
    ref = float(np.median(dens[5:20])) if len(dens) > 20 else 0.0          # plateau 1.5 - 3.5 cm inside the end
    k = int(np.argmax(dens[20:])) + 20
    if dens[k] > 2.5 * max(ref, 1e-9):                                     # peak: a face
        w = (s > cen[k] - 0.008) & (s < cen[k] + 0.008)
        return side * float(s[w].mean())
    below = np.nonzero(dens[20:] < 0.5 * ref)[0]                           # cliff: first bin under half the plateau
    if len(below) == 0:
        return side * mx
    j = int(below[0]) + 20
    if j == 0 or dens[j - 1] == dens[j]:
        return side * float(cen[j])
    f = (dens[j - 1] - 0.5 * ref) / (dens[j - 1] - dens[j])
    return side * float(cen[j - 1] + f * (cen[j] - cen[j - 1]))


def box_from_points(points, floor_z=None) -> dict:
    """A box standing upright (z up) from noisy surface points: yaw by the sharpest face histograms, each face by
    _edge(). floor_z given and the lowest points within 3 cm of it -> the bottom is the floor. -> {"size": [a, b,
    height], "yaw_deg" in [0, 90), "center"} (size[0] along the yawed x, as stage1_pack.box_corners)."""
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 50:
        raise ValueError("box_from_points needs >= 50 points")
    coarse = fit_box(P, None, q=0.002)["yaw_deg"]

    def sharp(y):
        L = P[:, :2] @ _R(y)[:2, :2]
        v = 0.0
        for k in (0, 1):
            hh, _ = np.histogram(L[:, k], bins=np.arange(L[:, k].min() - 0.004, L[:, k].max() + 0.004, 0.002))
            v += float((hh.astype(float) ** 2).sum())
        return v

    best = (-1.0, coarse)
    for step, span in ((0.1, 1.5), (0.01, 0.1)):
        for y in np.arange(best[1] - span, best[1] + span + 1e-9, step):
            v = sharp(y)
            if v > best[0]:
                best = (v, float(y))
    yaw = best[1]
    L = P @ _R(yaw)
    x0, x1, y0, y1 = _edge(L[:, 0], -1), _edge(L[:, 0], 1), _edge(L[:, 1], -1), _edge(L[:, 1], 1)
    z1 = _edge(P[:, 2], 1)
    zmin = float(np.quantile(P[:, 2], 0.001))
    z0 = float(floor_z) if floor_z is not None and abs(zmin - float(floor_z)) <= 0.03 else _edge(P[:, 2], -1)
    size = [x1 - x0, y1 - y0, z1 - z0]
    c = _R(yaw) @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
    y90 = yaw % 90.0
    if round((yaw - y90) / 90.0) % 2:                                      # report yaw in [0, 90): a quarter turn swaps a / b
        size = [size[1], size[0], size[2]]
    return {"size": [round(float(v), 5) for v in size], "yaw_deg": round(float(y90), 3),
            "center": [round(float(c[0]), 5), round(float(c[1]), 5), round(float((z0 + z1) / 2), 5)], "n": int(len(P))}


def links_of(pack, oid, box, cams_by_frame=None) -> list:
    """Link flag of every frame of an object FOR THE GIVEN (measured) box: IoU of its stage-1 mask and the projected
    box (stage1_pack.link_iou at LINK_SCALE) -> ok / low_iou (< LINK_IOU_MIN) / unchecked (no mask, no camera, or
    not projectable). Without cameras the pack's own flags (computed for the stage-1 box) are returned."""
    SP = _tw()
    out = []
    for f in SP.object_frames(pack, oid):
        link = SP.own_link(pack, oid, f)
        if cams_by_frame is None:
            out.append({"frame": int(f), "flag": link["link"] or "unchecked", "iou": link["iou"]})
            continue
        m, cam = SP.object_mask(pack, oid, f), cams_by_frame.get(int(f))
        iou = reproject_iou(cam, box, m) if (m is not None and cam is not None) else None
        out.append({"frame": int(f), "iou": None if iou is None else round(float(iou), 4),
                    "flag": "unchecked" if iou is None else ("low_iou" if iou < SP.LINK_IOU_MIN else "ok")})
    return out


def frame_clouds(cams_by_frame, stride: int = RES_STRIDE) -> dict:
    """{frame: {"C": camera centre, "X": world points of every stride-th valid depth pixel NOT under the person mask,
    "uv": their jpg pixels}} (twin/measure/pixels.depth_points). Used by the free-space test and the residual check."""
    _base.setup()
    from litereality_agent.twin.measure import pixels as PX
    out = {}
    for f, cam in sorted(cams_by_frame.items()):
        if not cam.get("depth"):
            continue
        X, _, uv = PX.depth_points(cam, stride=stride)
        person = np.zeros((0, 2))
        if cam.get("person_mask"):
            pm = PX.load_bool_png(cam["person_mask"])
            iu = np.clip(uv[:, 0].astype(int), 0, pm.shape[1] - 1)
            iv = np.clip(uv[:, 1].astype(int), 0, pm.shape[0] - 1)
            keep = ~pm[iv, iu]
            person = uv[~keep]                                  # jpg pixels where a person stood in this frame
            X, uv = X[keep], uv[keep]
        out[int(f)] = {"C": np.asarray(cam["c2w_cv"], float)[:3, 3], "X": X, "uv": uv, "person_uv": person}
    return out


def rays_through(center, half, R, C, X) -> int:
    """How many camera rays C -> X pass THROUGH the oriented box (center, half sizes, rotation R) and end beyond it
    (the depth point lies behind the box, >= 2 cm of the ray inside): the 'observed free space' evidence."""
    o = (np.asarray(C, float) - center) @ R
    e = (np.asarray(X, float) - center) @ R
    d = e - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - o) / d, (half - o) / d
    lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    par = np.abs(d) < 1e-12
    inside = np.abs(o) <= half
    lo = np.where(par, np.where(inside, -np.inf, np.inf), lo)
    hi = np.where(par, np.where(inside, np.inf, -np.inf), hi)
    tmin, tmax = np.maximum(lo.max(axis=1), 0.0), hi.min(axis=1)
    L = np.linalg.norm(d, axis=1)
    return int(((tmax > tmin) & (tmax < 0.98) & ((tmax - tmin) * L >= 0.02)).sum())


def person_in_front(cam, box, person_uv) -> bool:
    """A person stood inside the image region of the box in this frame (any person pixel in the bounding rectangle of
    the projected box): such a frame cannot show that part of the box is empty (else chairs and
    desks with seated people get cut)."""
    if len(person_uv) == 0:
        return False
    SP = _tw()
    from litereality_agent.twin.measure.cameras import project
    uv, z = project(cam, SP.box_corners(_b(box)))
    if (z <= 0.05).all():
        return False
    uv = uv[z > 0.05]
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    return bool(((person_uv >= lo) & (person_uv <= hi)).all(axis=1).any())


def mask_recall(cam, box, mask, scale: int = 4):
    """Share of the mask's area that lies inside the projected box (same projection as stage1_pack.link_iou). Unlike
    IoU it cannot rise when a box shrinks towards a mask that covers only part of the object: a shrink can only keep
    or lose mask area, so 'lower' means the cut removed something the mask calls the object."""
    SP = _tw()
    from PIL import Image, ImageDraw
    from litereality_agent.twin.measure.cameras import project
    uv, z = project(cam, SP.box_corners(_b(box)))
    m = np.asarray(mask, bool)[::scale, ::scale]
    if (z <= SP.LINK_MIN_DEPTH_M).any() or not m.any():
        return None
    im = Image.new("L", (m.shape[1], m.shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(q) for q in SP._hull(uv / scale)], fill=1)
    return float((np.asarray(im, bool) & m).sum() / m.sum())


def oversize_check(pack, oid, box, P, ok_frames, ctx) -> dict:
    """Per horizontal axis end of the (measured) box: the box runs past the robust span of the
    object's own points by more than max(OVS_GAP_M, OVS_GAP_FRAC x extent) -> candidate. The end is shrunk to points
    end + OVS_MARGIN_M ONLY when camera rays pass through that empty part and hit something behind it in >=
    OVS_MIN_FRAMES frames (any frame of the scan); an end no ray sees is NOT shrunk and is listed 'unseen' (visible
    points alone under-measure a half-seen object). The shrink is a trial: kept only when the
    reprojected box matches the object's frozen masks at least as well (share of frames with IoU >= LINK_IOU_MIN not
    lower AND mean IoU not lower); otherwise reverted and the size is marked estimated."""
    SP = _tw()
    c, R = np.asarray(box["center"], float), _R(box["yaw_deg"])
    half = np.asarray(box["size"], float) / 2
    L = (P - c) @ R
    lo, hi = np.quantile(L, OVS_Q[0], axis=0), np.quantile(L, OVS_Q[1], axis=0)
    flags, new_lo, new_hi = [], -half.copy(), half.copy()
    for ax in (0, 1):
        ext = 2 * half[ax]
        for side, pend, bend in ((-1, lo[ax], -half[ax]), (1, hi[ax], half[ax])):
            gap = side * (bend - pend)
            if gap <= max(OVS_GAP_M, OVS_GAP_FRAC * ext):
                continue
            a0, a1 = sorted((pend + side * OVS_MARGIN_M, bend))
            sc, sh = np.zeros(3), half.copy()
            sc[ax], sh[ax] = (a0 + a1) / 2, (a1 - a0) / 2
            seen, occupied, person = [], [], []
            slab = {"center": (c + R @ sc).tolist(), "size": (2 * sh).tolist(), "yaw": box["yaw_deg"]}

            def filled(cl):
                """>= OVS_MIN_RAYS points of this frame inside the empty part. Points that fall in a NEIGHBOUR's
                overlapping box count too: without them two overlapping boxes
                each cut the shared zone with no way to tell whose it is -> an overlap zone is never shrunk by code."""
                return int(SP.in_box(cl["X"], slab).sum()) >= OVS_MIN_RAYS

            for f, cl in ctx["clouds"].items():
                through = rays_through(c + R @ sc, sh, R, cl["C"], cl["X"]) >= OVS_MIN_RAYS
                if filled(cl):
                    occupied.append(f)                          # something stood in that part of the box in this frame
                elif through and person_in_front(ctx["cams"][f], box, cl["person_uv"]):
                    person.append(f)
                elif through:
                    seen.append(f)
            fl = {"axis": "xy"[ax], "end": "-" if side < 0 else "+", "fill": round(float((hi[ax] - lo[ax]) / ext), 4),
                  "gap_m": round(float(gap), 4), "frames": seen[:20], "n_frames": len(seen), "occupied_frames": occupied[:20],
                  "person_frames": person[:20], "proposed_end_m": round(float(pend + side * OVS_MARGIN_M), 4),
                  # free = seen empty in >= 2 frames with nobody in front, and by more frames than see it filled. POST-HOC
                  # (one development room): 'never seen occupied' refused every shrink, because per-frame depth noise
                  # puts points into empty space in some frames.
                  "free_space_seen": len(seen) >= OVS_MIN_FRAMES and len(seen) > len(occupied)}
            if fl["free_space_seen"]:
                if side < 0:
                    new_lo[ax] = pend - OVS_MARGIN_M
                else:
                    new_hi[ax] = pend + OVS_MARGIN_M
            flags.append(fl)
    out = {"checked": True, "flags": flags, "applied": False,
           "params_arbitrary": {"OVS_Q": OVS_Q, "OVS_GAP_M": OVS_GAP_M, "OVS_GAP_FRAC": OVS_GAP_FRAC, "OVS_MARGIN_M": OVS_MARGIN_M,
                                "OVS_MIN_RAYS": OVS_MIN_RAYS, "OVS_MIN_FRAMES": OVS_MIN_FRAMES}}
    unseen = [f"{f['axis']}{f['end']}" for f in flags if not f["free_space_seen"]]
    if unseen:
        out["unseen_ends"] = unseen
        out["size_estimated"] = f"box end(s) {', '.join(unseen)} run past the points but no camera ray shows free space there: not shrunk"
    if not any(f["free_space_seen"] for f in flags):
        return out
    fixed = (ctx.get("no_shrink") or {}).get(oid)
    if fixed:                                                     # built-in / wall units and hosts are never shrunk by code
        out["not_shrunk"] = fixed
        out["size_estimated"] = "box_oversize flagged but not shrunk (" + fixed + ")" + ("; " + out["size_estimated"] if out.get("size_estimated") else "")
        return out
    for ib in (ctx.get("contains") or {}).get(oid, []):           # never below an object it contains
        cor = (SP.box_corners(_b(ib)) - c) @ R
        new_lo[:2], new_hi[:2] = np.minimum(new_lo[:2], cor[:, :2].min(axis=0)), np.maximum(new_hi[:2], cor[:, :2].max(axis=0))
    new_lo, new_hi = np.maximum(new_lo, -half), np.minimum(new_hi, half)
    if ((new_hi - new_lo)[:2] < OVS_MAX_CUT * 2 * half[:2]).any():
        out["not_shrunk"] = f"the trial would remove more than {OVS_MAX_CUT:.0%} of an extent: flag for recheck_measure, not applied"
        out["size_estimated"] = "box_oversize: " + out["not_shrunk"]
        return out
    cen = c + R @ ((new_lo + new_hi) / 2)
    trial = {"center": [round(float(v), 6) for v in cen], "size": [round(float(v), 6) for v in (new_hi - new_lo)],
             "yaw_deg": float(box["yaw_deg"])}

    def match(b):
        ious = []
        for f in SP.object_frames(pack, oid):
            m, cam = SP.object_mask(pack, oid, f), ctx["cams"].get(int(f))
            if m is None or cam is None:
                continue
            v = reproject_iou(cam, b, m)
            if v is not None:
                ious.append(v)
        if not ious:
            return None, None
        return float(np.mean([v >= SP.LINK_IOU_MIN for v in ious])), float(np.mean(ious))

    (s0, m0), (s1, m1) = match(box), match(trial)
    worse = []
    for f in SP.object_frames(pack, oid):                         # a check that can say 'worse' (mask_recall)
        m_, cam = SP.object_mask(pack, oid, f), ctx["cams"].get(int(f))
        if m_ is None or cam is None:
            continue
        r0, r1 = mask_recall(cam, box, m_), mask_recall(cam, trial, m_)
        if r0 is not None and r1 is not None and r1 < r0 - OVS_RECALL_DROP:
            worse.append({"frame": int(f), "recall_before": round(r0, 4), "recall_after": round(r1, 4)})
    out["trial"] = {"box": trial, "ok_share_before": s0, "ok_share_after": s1, "mean_iou_before": m0, "mean_iou_after": m1,
                    "mask_area_lost_in": worse[:10], "n_frames_worse": len(worse),
                    "rule": "kept only when no frame loses more than OVS_RECALL_DROP of its mask area (IoU is reported, not used: "
                            "it rises when a box shrinks towards a partial mask)"}
    if s0 is not None and not worse:
        out.update(applied=True, box_after=trial)
    else:
        out["reverted"] = True
        out["size_estimated"] = "box_oversize trial reverted: the shrunk box matches the masks worse" + \
            ("; " + out["size_estimated"] if out.get("size_estimated") else "")
    return out


def _label(png):
    from PIL import Image
    lab = np.asarray(Image.open(png))
    return lab[..., 0] if lab.ndim == 3 else lab


def _box_share_under(cam, box, mask, scale: int = 4):
    """Share of the projected box that lies under the mask (None when the box cannot be projected / is off the image)."""
    SP = _tw()
    from PIL import Image, ImageDraw
    from litereality_agent.twin.measure.cameras import project
    uv, z = project(cam, SP.box_corners(_b(box)))
    m = np.asarray(mask, bool)[::scale, ::scale]
    if (z <= SP.LINK_MIN_DEPTH_M).any():
        return None
    s_ = scale * cam["width"] / mask.shape[1]
    im = Image.new("L", (m.shape[1], m.shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(q) for q in SP._hull(uv / s_)], fill=1)
    poly = np.asarray(im, bool)
    return float((poly & m).sum() / poly.sum()) if poly.sum() >= 20 else None


def _surface_band(SP, X, uv, f, fz, cz, wall_named, boxes, mask_dir, own, cam) -> dict:
    """{surface name: points} of one frame for surface_items: within RES_SHELL_M of exactly one of floor / walls (not
    the ceiling band), in no object box (grown RES_BOX_MARGIN_M), under a non-zero stage-1 mask id of this frame that
    no listed object owns."""
    png = mask_dir / f"{f}.png" if mask_dir is not None else None
    if png is None or not png.is_file() or len(X) == 0:
        return {}
    near = {}
    if fz is not None:
        near["floor"] = np.abs(X[:, 2] - fz) <= RES_SHELL_M
    for wid, (nrm, d0) in wall_named.items():
        near[wid] = np.abs(X @ nrm - d0) <= RES_SHELL_M
    if not near:
        return {}
    cnt = np.sum(list(near.values()), axis=0)
    ok = cnt == 1
    if cz is not None:
        ok &= X[:, 2] < cz - RES_SHELL_M
    for b in boxes.values():
        if ok.any():
            idx = np.nonzero(ok)[0]
            ok[idx[SP.in_box(X[idx], _b(b), RES_BOX_MARGIN_M)]] = False
    if not ok.any():
        return {}
    lab = _label(png)
    iu = np.clip((uv[:, 0] * lab.shape[1] / cam["width"]).astype(int), 0, lab.shape[1] - 1)
    iv = np.clip((uv[:, 1] * lab.shape[0] / cam["height"]).astype(int), 0, lab.shape[0] - 1)
    ids = lab[iv, iu]
    ok &= (ids != 0) & ~np.isin(ids, np.fromiter(own.keys(), int, len(own)))
    return {name: X[m & ok] for name, m in near.items() if (m & ok).any()}


def residual_verdict(n_frames, n_mask_frames, n_through, under, same, size, two=None) -> dict:
    """The verdict of ONE residual cluster from its counts (pure; reader: residual_check, unit test).
    under / same = {object id: frames}; size = proposed box [x, y, z].
    (POST-HOC: in one development room a floor lamp and a glass partition were dropped as 'glass or a reflection' and
    owned by nobody.) Rays passing THROUGH a cluster's box are
    what a thin stand or a glass pane looks like, so a see-through cluster that an unlinked stage-1 mask localises in
    >= RES_MIN_FRAMES frames stays an add proposal, tagged "see_through": "pane" (thin, wide and tall: part hint
    glass_partition) or "thin" (a stand, a lamp). Without that mask evidence it is flagged only."""
    under, same = under or {}, same or {}
    st = n_through >= RES_SEE_THROUGH and n_through > n_frames
    if under and max(under.values()) >= RES_MIN_FRAMES:
        owner = max(sorted(under), key=lambda o_: under[o_])
        return dict(add_proposal=False, to="box_oversize / split check of " + owner, in_mask_of=owner,
                    why="lies under an existing object's stage-1 mask: part of a larger object, not an add")
    if max(size[:2]) > RES_MAX_SIDE_M:
        return dict(add_proposal=False, why=f"wider than {RES_MAX_SIDE_M} m: chained points, not one object (flag only)")
    if st and n_mask_frames < RES_MIN_FRAMES:
        # POST-HOC (one development room): 'through >= RES_SEE_THROUGH' alone also dropped things many frames DO see, so
        # st asks for more frames that see through it than see it
        return dict(add_proposal=False, why=f"{n_through} other frames see THROUGH this place (rays end behind it) and no unlinked mask "
                                            f"localises it in {RES_MIN_FRAMES} frames: glass or a reflection, depth not consistent across views - not an add")
    if same and max(same.values()) >= RES_MIN_FRAMES:
        owner = max(sorted(same), key=lambda o_: same[o_])
        return dict(add_proposal=False, to="recheck_measure of " + owner, same_mask_as=owner,
                    why="the unlinked mask that covers this cluster also covers that object's box: its mask was not linked "
                        "(box too small) - re-measure that object, not an add")
    if n_mask_frames >= RES_MIN_FRAMES:
        out = dict(add_proposal=True, why=f"depth cluster + an unlinked stage-1 mask in {n_mask_frames} frames")
        if st:
            thin, wide = min(size[:2]), max(size[:2])
            pane = thin <= RES_GLASS_T_M and wide >= RES_GLASS_MIN_M and size[2] >= RES_GLASS_MIN_M
            out.update(see_through="pane" if pane else "thin",
                       why=out["why"] + f"; {n_through} other frames see through its box: " +
                           ("a thin, wide and tall cluster = a glass pane candidate (library part glass_partition)" if pane else
                            "a thin object (stand, lamp, frame) candidate, not a solid box"))
            if pane:
                out["part_hint"] = "glass_partition"
        if two:
            out["split_proposal"] = {"op": "split", "status": "proposed", "why": "a second mask id shares the cluster in >= 2 frames: "
                                     "two items in one proposed box", "other_masks": two, "count_candidates": [2, 1 + len(two)]}
        return out
    return dict(add_proposal=False, why=f"mask + depth in {n_mask_frames} frame(s) < {RES_MIN_FRAMES}: flag only (reported as seen, not built)")


def surface_items(band, floor_z, walls) -> list:
    """Flat items lying on the floor or hanging on a wall (rug, mat, poster, picture). Without this every
    depth point within RES_SHELL_M of the floor / a wall plane is shell and such an item never becomes a candidate.
    band = {frame: {surface name: points (n, 3)}} - points within RES_SHELL_M of exactly ONE surface ("floor" or a
    wall id), in no object box, and under a stage-1 mask id that belongs to no listed object (the caller filters).
    Cells of RES_VOX_M in the surface's own plane that >= RES_MIN_FRAMES frames fill -> connected groups of
    >= RES_SURF_MIN_CELLS cells -> one row each (add_proposal True; wider than RES_MAX_SIDE_M = the surface's own
    mask, flag only). walls = {wall id: (normal (3,), plane d)}. Pure; reader: residual_check, unit test."""
    out = []
    names = sorted({k for per in band.values() for k in per})
    for name in names:
        if name == "floor":
            e1, e2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        else:
            n = np.asarray(walls[name][0], float)
            e1 = np.array([-n[1], n[0], 0.0]) / max(np.hypot(n[0], n[1]), 1e-9)
            e2 = np.array([0, 0, 1.0])
        cells, pts_of = {}, {}
        for f, per in sorted(band.items()):
            X = per.get(name)
            if X is None or len(X) == 0:
                continue
            key = np.floor(np.c_[X @ e1, X @ e2] / RES_VOX_M).astype(int)
            pts_of[f] = (X, key)
            for k in set(map(tuple, key.tolist())):
                cells.setdefault(k, set()).add(f)
        good = {k for k, fs in cells.items() if len(fs) >= RES_MIN_FRAMES}
        seen = set()
        for k0 in sorted(good):
            if k0 in seen:
                continue
            comp, stack = set(), [k0]
            seen.add(k0)
            while stack:
                k = stack.pop()
                comp.add(k)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nb = (k[0] + dx, k[1] + dy)
                    if nb in good and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            if len(comp) < RES_SURF_MIN_CELLS:
                continue
            frames, pts = {}, []
            for f, (X, key) in pts_of.items():
                sel = np.fromiter((tuple(k) in comp for k in key.tolist()), bool, len(key))
                if sel.sum() >= 10:
                    frames[f] = int(sel.sum())
                    pts.append(X[sel])
            if len(frames) < RES_MIN_FRAMES:
                continue
            fb = fit_box(np.concatenate(pts), None, q=0.01)
            row = {"frames": sorted(frames), "points_per_frame": frames, "cells": len(comp), "on_surface": name,
                   "proposed_box": {"center": fb["center"], "size": fb["size"], "yaw_deg": fb["yaw_deg"]}}
            if max(fb["size"]) > RES_MAX_SIDE_M:
                row.update(add_proposal=False, why=f"flat layer on {name} wider than {RES_MAX_SIDE_M} m: the surface's own mask, not an item (flag only)")
            else:
                row.update(add_proposal=True, why=f"flat layer within {RES_SHELL_M} m of {name} under an unlinked stage-1 mask in {len(frames)} frames: "
                                                  f"an item lying / hanging on that surface (rug, mat, poster, picture) - a candidate, not shell")
            out.append(row)
    return out


def residual_check(pack, ctx) -> dict:
    """The verdict per cluster = residual_verdict (see-through clusters with mask evidence stay
    candidates); flat items on the floor / a wall = surface_items (rows "surface<k>", "on_surface").
    Depth points that lie in NO object box (grown RES_BOX_MARGIN_M), not within RES_SHELL_M of
    the floor / ceiling / a wall plane and not under a person mask -> voxels seen in >= 2 frames -> connected
    clusters (>= RES_MIN_VOX voxels). A cluster only FLAGS. It becomes ONE add proposal only when it is localised by
    mask + depth in >= RES_MIN_FRAMES frames: in each such frame >= RES_MASK_SHARE of its points lie under one
    stage-1 mask id that belongs to no listed object of that frame. A cluster under an EXISTING object's mask is not
    an add ('part of a larger object'): it is handed to that object's
    box_oversize / split check. Nothing is added to state.objects, the cloud or any crop here; the proposal goes to the planner, S1 measures the object on the return."""
    SP = _tw()
    doc = pack["doc"]
    boxes = {oid: o["box"] for oid, o in doc["objects"].items()}
    fz, cz = doc.get("floor_z_stage1"), doc.get("ceiling_z_stage1")
    walls = [(np.asarray(w["normal_world"], float), float(w["plane_d_world"])) for w in doc.get("walls") or [] if w.get("normal_world")]
    mask_dir, own_ids = None, {}
    for oid, o in doc["objects"].items():
        for f, fe in o["frames"].items():
            for mrow in fe["masks"]:
                mask_dir = mask_dir or Path(mrow["png"]).parent
                own_ids.setdefault(int(f), {}).update({int(i): oid for i in mrow["ids"]})
    vox, per_frame, band = {}, {}, {}
    wall_named = {w["id"]: (np.asarray(w["normal_world"], float), float(w["plane_d_world"])) for w in doc.get("walls") or [] if w.get("normal_world")}
    for f, cl in sorted(ctx["clouds"].items()):
        X, uv = cl["X"], cl["uv"]
        band[f] = _surface_band(SP, X, uv, f, fz, cz, wall_named, boxes, mask_dir, own_ids.get(f, {}), ctx["cams"][f])
        keep = np.ones(len(X), bool)
        if fz is not None:
            keep &= X[:, 2] > fz + RES_SHELL_M
        if cz is not None:
            keep &= X[:, 2] < cz - RES_SHELL_M
        for nrm, d0 in walls:
            keep &= np.abs(X @ nrm - d0) > RES_SHELL_M
        for b in boxes.values():
            if keep.any():
                idx = np.nonzero(keep)[0]
                keep[idx[SP.in_box(X[idx], _b(b), RES_BOX_MARGIN_M)]] = False
        X, uv = X[keep], uv[keep]
        key = np.floor(X / RES_VOX_M).astype(int)
        per_frame[f] = (X, uv, key)
        for k in set(map(tuple, key.tolist())):
            vox.setdefault(k, set()).add(f)
    good = {k for k, fs in vox.items() if len(fs) >= RES_MIN_FRAMES}
    clusters, seen = [], set()
    for k0 in sorted(good):
        if k0 in seen:
            continue
        comp, stack = [], [k0]
        seen.add(k0)
        while stack:
            k = stack.pop()
            comp.append(k)
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nb = (k[0] + dx, k[1] + dy, k[2] + dz)
                if nb in good and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(comp) >= RES_MIN_VOX:
            clusters.append(set(comp))
    rows = []
    for ci, comp in enumerate(clusters):
        frames, pts, mask_frames, under, row_ids = {}, [], {}, {}, {}
        for f, (X, uv, key) in per_frame.items():
            sel = np.fromiter((tuple(k) in comp for k in key.tolist()), bool, len(key))
            if sel.sum() < 10:
                continue
            frames[f] = int(sel.sum())
            pts.append(X[sel])
            png = mask_dir / f"{f}.png" if mask_dir is not None else None
            if png is None or not png.is_file():
                continue
            from PIL import Image
            lab = np.asarray(Image.open(png))
            lab = lab[..., 0] if lab.ndim == 3 else lab
            cam = ctx["cams"][f]
            iu = np.clip((uv[sel, 0] * lab.shape[1] / cam["width"]).astype(int), 0, lab.shape[1] - 1)
            iv = np.clip((uv[sel, 1] * lab.shape[0] / cam["height"]).astype(int), 0, lab.shape[0] - 1)
            ids, cnt = np.unique(lab[iv, iu], return_counts=True)
            row_ids[f] = {int(i_): float(c_ / sel.sum()) for i_, c_ in zip(ids, cnt) if int(i_) != 0}
            j = int(np.argmax(cnt))
            if int(ids[j]) != 0 and cnt[j] / sel.sum() >= RES_MASK_SHARE:
                owner = own_ids.get(f, {}).get(int(ids[j]))
                if owner is None:
                    mask_frames[f] = int(ids[j])
                else:
                    under[owner] = under.get(owner, 0) + 1
        if len(frames) < RES_MIN_FRAMES:
            continue
        allp = np.concatenate(pts)
        fb = fit_box(allp, None, q=0.01)
        row = {"id": f"residual{ci:03d}", "frames": sorted(frames), "points_per_frame": frames, "voxels": len(comp),
               "mask_ids": {str(k): v for k, v in sorted(mask_frames.items())}, "proposed_box": {"center": fb["center"], "size": fb["size"], "yaw_deg": fb["yaw_deg"]},
               "under_object_masks": under}
        cb = {"center": fb["center"], "size": fb["size"], "yaw_deg": fb["yaw_deg"]}
        cc, cR, ch = np.asarray(cb["center"], float), _R(cb["yaw_deg"]), np.asarray(cb["size"], float) / 2
        through = [f for f, cl in ctx["clouds"].items() if f not in frames
                   and rays_through(cc, np.maximum(ch - 0.02, 0.01), cR, cl["C"], cl["X"]) >= OVS_MIN_RAYS]
        row["seen_through_frames"] = through[:20]
        same = {}
        for f, mid in mask_frames.items():                         # does the cluster's mask also cover an existing object's box?
            lab = _label(mask_dir / f"{f}.png")
            cam = ctx["cams"][f]
            for o2, b2 in boxes.items():
                if np.linalg.norm(np.asarray(b2["center"], float)[:2] - cc[:2]) > RES_NEAR_M + (np.linalg.norm(b2["size"][:2]) + np.linalg.norm(cb["size"][:2])) / 2:
                    continue
                poly = _box_share_under(cam, b2, lab == mid)
                if poly is not None and poly >= RES_SAME_MASK:
                    same[o2] = same.get(o2, 0) + 1
        second = {}
        for f in frames:
            for mid, sh_ in (row_ids.get(f) or {}).items():
                if mid != mask_frames.get(f) and sh_ >= RES_SECOND_SHARE:
                    second.setdefault(mid if mid not in own_ids.get(f, {}) else "object:" + own_ids[f][mid], []).append(f)
        two = {str(k): v for k, v in second.items() if len(v) >= RES_MIN_FRAMES}
        row.update(residual_verdict(len(frames), len(mask_frames), len(through), under, same, fb["size"], two))
        rows.append(row)
    for k, row in enumerate(surface_items(band, fz, wall_named)):
        rows.append(dict(row, id=f"surface{k:03d}", mask_ids={str(f_): "unlinked" for f_ in row["frames"]}, voxels=row["cells"],
                         under_object_masks={}, seen_through_frames=[]))
    return {"schema": EVIDENCE_SCHEMA, "producer": SKILL, "inputs": {"pack_sha256": pack["sha256"]}, "clusters": rows,
            "add_proposals": [{"op": "add", "status": "proposed", "cluster": r["id"], "frames": r["frames"], "proposed_box": r["proposed_box"],
                               "mask_ids": r["mask_ids"], "split_proposal": r.get("split_proposal"),
                               **{k_: r[k_] for k_ in ("on_surface", "see_through", "part_hint") if r.get(k_)}} for r in rows if r["add_proposal"]],
            "remeasure_requests": [{"op": "recheck_measure", "object": r.get("same_mask_as") or r.get("in_mask_of"), "cluster": r["id"],
                                    "frames": r["frames"], "why": r["why"]} for r in rows if r.get("same_mask_as") or r.get("in_mask_of")],
            "readers": "planner (one decisions.jsonl op = add per proposal, back to P1), S12 (checklist of the frames)",
            "params_arbitrary": {"RES_STRIDE": RES_STRIDE, "RES_VOX_M": RES_VOX_M, "RES_BOX_MARGIN_M": RES_BOX_MARGIN_M, "RES_SHELL_M": RES_SHELL_M,
                                 "RES_MIN_VOX": RES_MIN_VOX, "RES_MIN_FRAMES": RES_MIN_FRAMES, "RES_MASK_SHARE": RES_MASK_SHARE}}


def interaction_ranks(pack_doc, measured, state) -> dict:
    """objects[].interaction_rank for every measured object (harness/kinds/candidates.rank):
    class column + the object's relation rows + its bottom above the stage-1 floor vs the reach band; objects of open
    user-defect rows = high."""
    _base.setup()
    from harness.kinds import candidates as K
    labels = {oid: str(e["label"] or "") for oid, e in measured["objects"].items()}
    rels = list(measured["relations"]["relations"]) + [r for r in state.get("relations", []) if r["type"] == "attached_to"]
    flagged = {oid for d in state.get("user_defects", []) if d.get("end_state") not in ("ok", "fixed", "absent_by_rule")
               for oid in d.get("object_ids", [])}
    fz = pack_doc.get("floor_z_stage1")
    out = {}
    for oid, e in measured["objects"].items():
        bottom = None if fz is None else float(e["box"]["center"][2] - e["box"]["size"][2] / 2 - fz)
        out[oid] = K.rank(labels[oid], [r for r in rels if r["item"] == oid], labels, bottom, oid in flagged)
    return out


def measure_room(pack, cams_by_frame=None) -> dict:
    """Whole room: {"objects": {id: evidence doc}, "relations": relation_candidates(), "counts": {label: n},
    "residual": residual_check() or None}. With cameras: the box_oversize trial and the residual check run (they need
    camera rays); without: tops and links only."""
    doc = pack["doc"]
    ctx = None
    if cams_by_frame:
        cams = {int(k): v for k, v in cams_by_frame.items()}
        ctx = {"cams": cams, "clouds": frame_clouds(cams), "no_shrink": {}, "contains": {}}
        for r in relation_candidates(doc)["relations"]:
            if r["type"] == "contains":
                ctx["contains"].setdefault(r["host"], []).append(doc["objects"][r["item"]]["box"])
                ctx["no_shrink"][r["host"]] = "it contains " + r["item"] + ": a host is not shrunk by code"
        for u in doc.get("wall_units") or []:                    # the unit itself (host); an appliance standing in it is not the unit
            if u.get("host") in doc["objects"]:
                ctx["no_shrink"].setdefault(u["host"], "built-in wall unit (stage-1 wall_units host)")
    objs = {oid: object_measure(pack, oid, ctx) for oid in doc["order"]}
    counts = {}
    for e in objs.values():
        counts[str(e["label"])] = counts.get(str(e["label"]), 0) + 1
    return {"objects": objs, "relations": relation_candidates(doc), "counts": dict(sorted(counts.items())),
            "residual": residual_check(pack, ctx) if ctx is not None else None}


def p1_patch(measured, state) -> list:
    """The P1 patch for store.apply_patch(room, "measure", ...): pose / size / count_group / frames per object (field
    writes on rows P0 made, whole rows otherwise) and the relation rows. A relation S3 already tested is never reset."""
    have = {o["id"] for o in state.get("objects", [])}
    patch = []
    for oid in sorted(measured["objects"]):
        e = measured["objects"][oid]
        row = {"id": oid, "label": str(e["label"] or ""), "count_group": str(e["label"] or ""), "pose": e["pose"],
               "size": e["size"], "frames": [str(f) for f in e["frames"]["all"]]}
        if oid in have:
            patch += [{"path": ["objects", oid, k], "value": row[k]} for k in ("label", "count_group", "pose", "size", "frames")]
        else:
            patch.append({"path": ["objects", oid], "value": row})
    for oid, ir in sorted((measured.get("ranks") or {}).items()):
        cur = next((o.get("interaction_rank") for o in state.get("objects", []) if o["id"] == oid), None)
        if cur and cur.get("provenance") == "planner_raised":
            continue                                              # the planner's raise is never lowered by code
        if oid in have:
            patch.append({"path": ["objects", oid, "interaction_rank"], "value": ir})
        else:
            next(op for op in patch if op["path"] == ["objects", oid])["value"]["interaction_rank"] = ir
    old = {r["id"]: r for r in state.get("relations", [])}
    for r in measured["relations"]["relations"]:
        cur = old.get(r["id"])
        if cur is not None and cur["status"] != "candidate":
            continue
        patch.append({"path": ["relations", r["id"]], "value": r})
    for e in measured["relations"]["log"]:                        # the pair became a contains candidate
        rid = f"supports:{e['other']}>{e['item']}"
        if e.get("replaced_by") == "contains" and rid in old and old[rid]["status"] == "candidate":
            patch.append({"path": ["relations", rid], "delete": True})
    return patch


def _write_once(path, doc):
    """evidence is append-only: an existing name gets a .rN suffix (a re-measure never overwrites)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p, n = path, 1
    while p.exists():
        n += 1
        p = path.with_name(f"{path.stem}.r{n}{path.suffix}")
    data = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    with open(p, "x", encoding="utf-8") as f:
        f.write(data)
    return p, hashlib.md5(data.encode()).hexdigest()


def run(room_dir, pack_dir, expect_sha256=None, cameras_json=None) -> dict:
    """P1 on a room: read the pack, write <room>/evidence/measure/<id>.json + relations.json + INDEX.json (md5 of each
    item), apply the patch through the single writer (role measure). The state must exist (harness start-up + P0)."""
    _base.setup()
    from harness.state import store
    pack = load_pack(pack_dir, expect_sha256)
    cams = None
    where = Path(pack_dir) / "WHERE.json"
    if cameras_json is None and where.is_file():
        cameras_json = json.loads(where.read_text()).get("cameras_json")
    if cameras_json and Path(cameras_json).is_file():
        cams = {int(c["frame"]): c for c in json.loads(Path(cameras_json).read_text())["cameras"]}
    m = measure_room(pack, cams)
    m["ranks"] = interaction_ranks(pack["doc"], m, store.load(room_dir))
    ev = Path(room_dir) / "evidence" / "measure"
    index = {}
    if m["residual"] is not None:
        p, md5 = _write_once(ev / "residual.json", m["residual"])
        index[p.name] = md5
    for oid, e in m["objects"].items():
        p, md5 = _write_once(ev / f"{oid}.json", e)
        index[p.name] = md5
    rel = dict(m["relations"], schema=EVIDENCE_SCHEMA, producer=SKILL, inputs={"pack_sha256": pack["sha256"]})
    p, md5 = _write_once(ev / "relations.json", rel)
    index[p.name] = md5
    _write_once(ev / "INDEX.json", {"producer": SKILL, "pack_sha256": pack["sha256"], "md5": index, "counts": m["counts"]})
    res = store.apply_patch(room_dir, "measure", p1_patch(m, store.load(room_dir)))
    est = sorted(oid for oid, e in m["objects"].items() if e["estimated"])
    return {"objects": len(m["objects"]), "estimated": est, "relations": len(m["relations"]["relations"]),
            "relation_types": {t: sum(1 for r in m["relations"]["relations"] if r["type"] == t)
                               for t in ("supports", "contains", "attached_to")},
            "unmapped_edges": sum(1 for e in m["relations"]["log"] if e["type"] is None),
            "counts": m["counts"], "state": res, "cameras": bool(cams),
            "box_oversize": {oid: e["box_oversize"] for oid, e in m["objects"].items() if e["box_oversize"].get("flags")},
            "residual": None if m["residual"] is None else {"clusters": len(m["residual"]["clusters"]),
                                                            "add_proposals": len(m["residual"]["add_proposals"])},
            "ranks": {k: sum(1 for r in m["ranks"].values() if r["v"] == k) for k in ("high", "mid", "low")}}
