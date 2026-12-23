"""seed_edit correction ops ($LR_SEED_CORRECT, default off; widened $LR_SEED_SWAP_ASK=all). No model call here.

Why: a RoomPlan-free front end can over-split objects or give them a wrong size / direction, and seed_edit had no op that lowers
or changes values (tables only, count only up). Correcting means changing the wrong box, not adding another one.
T3 (names, keys "t3") = the seed box as the RGB-D stage 1 wrote it. This module only MEASURES; every decision stays with the
existing owners in run.py:
  1 count  the existing split question (one count decider) asked on a GROUP of pieces, so the count can go down or up
           ($LR_MERGE_KEEP_CONTAINED reused: a group whose one piece holds the others is not formed, keep_contained):
           groups = merge_boxes.auto_groups (union-find candidate generator, wall gate, vertical gate DEFAULT_VGAP, height
           band STORAGE_HEIGHT_OVERLAP) without its kitchen-name filter, one category per group (GROUP_CATS), and its footprint
           test replaced by `touch` (layout frame; merge_boxes._footprint_overlap rotates with the mirrored yaw sense).
           The group's shape = union_box (layout frame, as merge_owner.footprint_excess), never
           merge_boxes._union_obb. Re-cut into k by the existing depth cut (cells.cells_from_lifts + fit_cells); k = 1 -> the
           union box; k = number of pieces -> no edit (count unchanged). No second decider, no merge review after it.
  2 size   non-Table boxes: the box measured by the photo-mask instances it holds (InstanceExtents); code decides (below). Table
           stays with the depth chain.
  3 yaw    $LR_SEED_SWAP_ASK=all: width / depth swap of non-Table, non-Chair boxes no edit owns, decided by code (below).
           Not tried when the turned box equals the box within 2 x surfaces.STRIP_ROW_M (the swap test's own minimum,
           surfaces.tabletop_extent `abs(W - D) > 2 * STRIP_ROW_M`).
  4 name   split / group units: the split prompt says a unit outside the listed names gets its own common name (FREE_NAME);
           run.child_prefix already writes such a name as its own category.
Measurement source for 2 / 3 (vision first, depth as support): the G-SAM MaskClustering instances of $LR_AUDIT_E (the
photo masks of every frame merged across views; parts/rule.GsamMasks) whose points lie more than half inside the box
(GsamMasks.assign = the build_inputs.py ownership rule). Their points are the depth pixels INSIDE those masks, so a person or another
object in the box range (a separate instance) never enters the extent (no point-range extent). Not the visual hull
(audit/vision.hulls): it came out oversized on development-room boxes
(e.g. a 2 m sofa measured 3.3 m). Bottom face = the seed box's (floor / support, depth); x, y and
top from the instance points. A face change below one E atom voxel (audit/candidates.GRID_M = surfaces.CLUSTER_VOXEL_M) is below
the evidence resolution and is not asked.
Taking x / y / top straight from the visible instance points collapses unseen backs / sides (a fridge depth 0.73 -> 0.08) and
lifts points through occlusion. So each face moves only where the
evidence sees that face (seen_faces), the LR_SEED_SEEN_SPAN rule "unseen is not evidence" (surfaces.py) carried from table
tops to every face of a 3D box, with its own samples and numbers, no new switch / constant:
  shrink  only when the strip between the proposed face and the T3 face, over the instance's observed interval of the other two
          axes (seen span, surfaces._span_cols), is observed (mean seen >= SEEN_KEEP, the keep rule) AND free in every row
          (surfaces._strip_labels rows, query() free / occupied / unknown); a row hidden behind the object is unknown -> kept.
  grow    only to the instance points beyond the T3 face that are seen in >= surfaces.CLUSTER_MIN_FRAMES views (in the instance's
          mask there, depth within FREE_TOL_M: parts/rule.frame_obs + _mask_hit).
  else    the T3 face stays. A T3 side length can therefore only drop where free space was seen past the new face, so no side goes
          below the category's smallest T3 side without that support.
Chair facing is not here (realpose_hook owner).
Code decides, not the VLM: on byte-equal inputs, size / swap / count questions and photo-coordinate cuts flipped between runs. Mechanism
MECHANISM = "observed-free-space carving + multi-view silhouette agreement": space a depth ray saw through is empty (carving), and a
point counts for the object only when its pixel lies in the object's mask in >= surfaces.CLUSTER_MIN_FRAMES views (silhouettes).
  2 size  decided by code (seen_faces above, no question): grow only to points seen in >= CLUSTER_MIN_FRAMES views AND only up to
          the first strip row past the T3 face that is observed (seen >= SEEN_KEEP) and free (carving bound on grow; shrink is
          bounded the same way). A face change below resolution_m() or no instance -> no edit, reason recorded.
  3 swap  decided by code (swap_decision): evidence = the instances of the box turned 90 deg in place (the window an instance
          lying across the box falls into), applied to the CURRENT box's faces by seen_faces; the swap is taken only when both
          long-axis faces shrink (the removed strips are observed free) AND both short-axis faces grow (seen points past them);
          anything less is weak evidence -> no edit, per-face reasons recorded.
  1 count split_candidates: code builds every feasible division (unit counts + cut positions) from mask gaps (G-SAM instance
          extents in the box, cells.cuts_from_extents' parameter-free separation) and, for Table parents, depth seams
          (cells.seam_cuts); the VLM only picks one of them (run._split_choice); an answer that is not a candidate keeps the
          current boxes. Cut positions never come from photo coordinates. A Table candidate whose cut separates abutting
          same-height units (joined_desks; touching desks stay merged) is not offered, recorded in "refused".
Every number of these rules is an existing constant (params(): name, value, source); no new margin, view count or threshold.
Side-face shrink (x / y): one majority vote per strip row over every height of the face lets the observed-free space between a desk
and the shelves above it outvote the shelf heights that were observed occupied (a shelf end was cut that way). The strip row of the
top-face test is ONE height (surfaces.tabletop_extent / _top_grid pass `[zt]` to _strip_labels); height_rows applies that
row at every height of the side face, and a side shrink needs every row free at every observed height. Grow (carving stop)
and the top face (its rows are already one height each) use the plain rows.
Group cuts: cutting a group's mask-gap levels inside the UNION box can skip a clean pair (two washers apart in depth) by the
neighbour rule (cells.cuts_from_extents) and put the cut at the midpoint of a mask that bled into its neighbour, while the member
boxes match the masks. One bounds path per group, chosen by a
threshold-free precondition (member_units): every unit centre lies in exactly one member box AND every member holds >= 1 unit ->
each member's units are cut inside that member (cells.cells_from_lifts `bounds`), level d = every member cut
to depth d (level 0 = the current pieces); else the union path. The two geometries are never both offered (the VLM would
pick a cut position). The cells carry "bounds_local" (the member box they were cut from) so cells.fit_cells measures a member's
own faces as inherited faces and keeps only real cut faces.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

ENV = "LR_SEED_CORRECT"
# Count groups: run.SPLIT_CATS (the count question's own scope) minus "table": touching desks stay as they are
# (merge_owner.py) and Table is the depth chain's.
GROUP_CATS = ("storage", "washerdryer")
# Size op skips Table (legacy depth chain). Swap op also skips Chair (facing = realpose_hook owner, see module doc).
RESIZE_SKIP = ("table",)
SWAP_SKIP = ("table", "chair")
SEEN_KEEP = 0.5   # copied from surfaces.tabletop_extent (DF legacy cut strip: `if seen[k] >= 0.5`): a cut strip counts as observed
FACES = (("-x", 0, -1), ("+x", 0, 1), ("-y", 1, -1), ("+y", 1, 1), ("top", 2, 1))   # bottom = the box's own (support), never moved
FREE_NAME = (" If none of these names fits a unit, give that unit's own common name instead (any object); do not pick the "
             "nearest listed name.")
MECHANISM = "observed-free-space carving + multi-view silhouette agreement"   # (module doc)


def on() -> bool:
    v = os.environ.get(ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${ENV}={v!r} not in ('0', '1')")
    return v == "1"


def category(name: str) -> str:
    from litereality_agent.pipeline.scene_init.layout.adapter import _category
    return _category(str(name))


def _yaw_diff(a: float, b: float) -> float:   # = run._yaw_diff (mod 180)
    d = abs((float(a) - float(b)) % 180.0)
    return min(d, 180.0 - d)


# ---- 1 count: candidate groups + union shape ----
def touch(a: dict, b: dict) -> bool:
    """objects.pkl entries -> True when, in the layout frame (adapter.object_from_entry = SHELL / merge_owner frame), the two
    boxes share a yaw (mod 180, within merge_boxes.YAW_TOLERANCE_DEG) and their footprints are no more than
    merge_boxes.DEFAULT_VGAP apart (each grown by half of it: run.touching). The vertical gate stays merge_boxes' own."""
    from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
    from litereality_agent.pipeline.scene_init.layout.adapter import object_from_entry

    from . import run as R
    za, zb = object_from_entry(a), object_from_entry(b)
    if _yaw_diff(za["yaw"], zb["yaw"]) > MB.YAW_TOLERANCE_DEG:
        return False
    return R.touching(za, zb, tol=MB.DEFAULT_VGAP / 2)


def groups(entries: list[dict], walls: list, cats=GROUP_CATS) -> list[list[str]]:
    """Candidate groups (>= 2 pieces each, sorted names) of objects.pkl entries in `cats`, LR-A merge units excluded."""
    from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
    objs = [e for e in entries if e.get("object_type") and category(e["object_type"]) in cats
            and not (e.get("merged_from") or e.get("merged_members"))]
    return MB.auto_groups(objs, vgap=MB.DEFAULT_VGAP, walls=walls, prefixes=None, family=category, touch=touch,
                          levels_every=True)


def keep_contained(entries: list[dict], groups_: list[list[str]]) -> tuple[list[list[str]], list[dict]]:
    """$LR_MERGE_KEEP_CONTAINED (merge_owner.contained): with that switch on, a candidate group
    in which one piece's footprint holds every other piece's (SUPPORT_TOL, layout frame) is not formed (its pieces keep their own
    questions), recorded; switch off -> groups unchanged, no record."""
    from . import merge_owner as MO
    if not MO.keep_contained_on():
        return groups_, []
    kept, recs = [], []
    for g in groups_:
        kc = MO.contained(entries, g)
        if kc["fired"]:
            recs.append({"group": g, "keep_contained": kc})
        else:
            kept.append(g)
    return kept, recs


def group_key(members: list[str]) -> str:
    return "+".join(members)


def union_box(boxes: dict, members: list[str]) -> dict:
    """Layout-frame union of same-yaw seed boxes: the largest-footprint member's yaw; every member footprint corner rotated into
    it (min / max), z = lowest bottom .. highest top. -> {category, center, size, yaw}."""
    from . import ask
    base = max(members, key=lambda m: (float(boxes[m]["size"][0]) * float(boxes[m]["size"][1]), m))
    yaw = float(boxes[base]["yaw"])
    a = math.radians(yaw)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    C = np.vstack([ask.corners(boxes[m])[:4, :2] for m in members])
    lu, lv = C @ u, C @ v
    z0 = min(float(boxes[m]["center"][2]) - float(boxes[m]["size"][2]) / 2 for m in members)
    z1 = max(float(boxes[m]["center"][2]) + float(boxes[m]["size"][2]) / 2 for m in members)
    cu, cv = (lu.min() + lu.max()) / 2, (lv.min() + lv.max()) / 2
    xy = cu * u + cv * v
    return {"category": boxes[base]["category"],
            "center": [round(float(xy[0]), 4), round(float(xy[1]), 4), round((z0 + z1) / 2, 4)],
            "size": [round(float(lu.max() - lu.min()), 4), round(float(lv.max() - lv.min()), 4), round(z1 - z0, 4)], "yaw": yaw}


# ---- 2 / 3 size and yaw: mask-instance measurement ----
class InstanceExtents:
    """parts/rule.GsamMasks over $LR_AUDIT_E for the run's frame ids (raises when the export does not match them)."""

    def __init__(self, audit_e, ids: list[int]):
        if not audit_e:
            raise ValueError(f"${ENV}=1 / LR_SEED_SWAP_ASK=all need the G-SAM evidence dir LR_AUDIT_E (mask instances); unset")
        from .parts.rule import GsamMasks
        self.g = GsamMasks(audit_e, ids)
        self.source = self.g.source

    def measure(self, box: dict) -> dict | None:
        """Instances with > 1/2 of their points in the box, points above its top inside its footprint not counted (
        GsamMasks.assign up=True; the top is a measured face, the bottom is kept) -> {"instances", "n_points", "lo", "hi"
        (box-local min / max), "pts"}; None when no instance qualifies."""
        from .evidence import _local
        a = self.g.assign(box, up=True)
        if not a:
            return None
        pts = np.vstack([self.g.pts[self.g.inst[x["id"]]["point_ids"]] for x in a])
        L = _local(pts, box)
        return {"instances": a, "n_points": int(len(pts)), "lo": [round(float(t), 4) for t in L.min(0)],
                "hi": [round(float(t), 4) for t in L.max(0)], "pts": pts}

    def instance_points(self, box: dict) -> list[tuple[int, np.ndarray]]:
        """split units: (instance id, all its points) of every instance with > 1/2 of its points in the box, by id."""
        return [(x["id"], self.g.pts[self.g.inst[x["id"]]["point_ids"]]) for x in sorted(self.g.assign(box), key=lambda t: t["id"])]

    def seen_views(self, pts: np.ndarray, inst_ids: list[int], frames: dict) -> np.ndarray:
        """per point, the number of views (frames = surfaces.fuse's, in the run's frame-id order = GsamMasks positions) where
        it is observed (depth within FREE_TOL_M: parts/rule.frame_obs "occ") AND its pixel lies in one of the instances' masks
        (parts/rule._mask_hit; the knee_space mask + depth form)."""
        from .parts.rule import _mask_hit, frame_obs
        if len(frames["K"]) != len(self.g.idx_of_pos):
            raise ValueError(f"frames {len(frames['K'])} != mask frame ids {len(self.g.idx_of_pos)}")
        cnt = np.zeros(len(pts), int)
        for pos in range(len(frames["K"])):
            mask = self.g.object_mask(pos, inst_ids)
            if not isinstance(mask, np.ndarray):
                continue
            o = frame_obs(pts, frames["K"][pos], frames["E"][pos], frames["depth"][pos])
            cnt += o["occ"] & _mask_hit(o, mask)
        return cnt


def proposal(box: dict, m: dict) -> dict | None:
    """Box with x / y / top from the instance points (box-local min / max), bottom = the box's own (support), same yaw.
    None when the instance top is not above the box bottom."""
    H = float(box["size"][2])
    top = float(m["hi"][2])
    if top <= -H / 2:
        return None
    lo, hi = m["lo"], m["hi"]
    a = math.radians(float(box["yaw"]))
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    xy = np.asarray(box["center"][:2], float) + (lo[0] + hi[0]) / 2 * u + (lo[1] + hi[1]) / 2 * v
    z0 = float(box["center"][2]) - H / 2
    h = top + H / 2
    return {"center": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(z0 + h / 2, 4)],
            "size": [round(hi[0] - lo[0], 4), round(hi[1] - lo[1], 4), round(h, 4)], "yaw": float(box["yaw"])}


def face_moves(box: dict, prop: dict) -> dict:
    """Largest face move (m) of prop vs box in the box frame: x-, x+, y-, y+, top (bottom is kept by construction)."""
    from .evidence import _local
    c = _local(np.asarray([prop["center"]], float), box)[0]
    s = [float(t) for t in prop["size"]]
    S0 = [float(t) for t in box["size"]]
    return {"-x": round(abs((c[0] - s[0] / 2) + S0[0] / 2), 4), "+x": round(abs((c[0] + s[0] / 2) - S0[0] / 2), 4),
            "-y": round(abs((c[1] - s[1] / 2) + S0[1] / 2), 4), "+y": round(abs((c[1] + s[1] / 2) - S0[1] / 2), 4),
            "top": round(abs((c[2] + s[2] / 2) - S0[2] / 2), 4)}


def resolution_m() -> float:
    from .audit.candidates import GRID_M
    return float(GRID_M)


def swap_differs(box: dict) -> bool:
    """the box turned 90 deg in place differs from it by more than the legacy swap test's own minimum
    (surfaces.tabletop_extent: `abs(W - D) > 2 * STRIP_ROW_M`); else the swap question would compare two equal boxes."""
    from . import surfaces as S
    return abs(float(box["size"][0]) - float(box["size"][1])) > 2 * S.STRIP_ROW_M


def _seen_span(m: dict, box: dict) -> list:
    """Observed interval of the instance per box-local axis, clipped to the box (the seen span of LR_SEED_SEEN_SPAN)."""
    half = [float(t) / 2 for t in box["size"]]
    return [[max(float(m["lo"][a]), -half[a]), min(float(m["hi"][a]), half[a])] for a in range(3)]


def strip_rows(box: dict, ax: int, lo: float, hi: float, span: list, frames: dict) -> list:
    """Rows of the strip [lo, hi] (box-local, along axis ax) between a proposed face and the T3 face, over the seen span of the
    other two axes. ax 0 / 1: surfaces._strip_labels itself (its LR_SEED_SEEN_SPAN form: across = observed span),
    heights = STRIP_COL_M columns over the observed z span. ax 2 (top): the same rows for the vertical axis
    # copied from surfaces._strip_labels: rows STRIP_ROW_M, columns STRIP_COL_M, query() labels, per-row seen / free."""
    from . import surfaces as S
    W, D, H = (float(t) for t in box["size"])
    zc = float(box["center"][2])
    if ax < 2:
        zl = S._span_cols(np.arange(-H / 2 + S.STRIP_COL_M / 2, H / 2, S.STRIP_COL_M), span[2])
        return S._strip_labels(box, ax, lo, hi, list(zc + zl), frames, span=span[1 - ax])
    xs = S._span_cols(np.arange(-W / 2 + S.STRIP_COL_M / 2, W / 2, S.STRIP_COL_M), span[0])
    ys = S._span_cols(np.arange(-D / 2 + S.STRIP_COL_M / 2, D / 2, S.STRIP_COL_M), span[1])
    X, Y = (g.ravel() for g in np.meshgrid(xs, ys, indexing="ij"))
    rows = np.arange(lo + S.STRIP_ROW_M / 2, hi, S.STRIP_ROW_M) if hi - lo >= S.STRIP_ROW_M else np.array([(lo + hi) / 2])
    q = S.query(np.vstack([S._world(box, X, Y, np.full(len(X), zc + r)) for r in rows]), frames)
    rid = np.repeat(np.arange(len(rows)), len(X))
    out = []
    for k, r in enumerate(rows):
        m = rid == k; seen = q["n_seen"][m] > 0; lab = q["label"][m]
        out.append({"at": round(float(r), 4), "seen": round(float(seen.mean()), 3), "n": int(m.sum()),
                    "free": bool((lab == "free").sum() > (lab == "occupied").sum()),
                    "n_occupied": int((lab == "occupied").sum())})   # read only by request_check (_empty_rows)
    return out


def height_rows(box: dict, ax: int, lo: float, hi: float, span: list, frames: dict) -> list:
    """the side-face strip rows of strip_rows (ax 0 / 1, same rows, columns and heights) labelled at EACH height,
    by surfaces._strip_labels called with one height, the unit of its legacy callers (surfaces.tabletop_extent `[zt]`).
    -> per row {"at", "free": True iff the row has an observed height and every observed height is free (legacy majority
    free > occupied over the across columns), "not_free_z": world heights observed and not free}."""
    from . import surfaces as S
    H = float(box["size"][2])
    zc = float(box["center"][2])
    zl = S._span_cols(np.arange(-H / 2 + S.STRIP_COL_M / 2, H / 2, S.STRIP_COL_M), span[2])   # = strip_rows' heights
    per = [(zc + float(z), S._strip_labels(box, ax, lo, hi, [zc + float(z)], frames, span=span[1 - ax])) for z in zl]
    out = []
    for k, r in enumerate(per[0][1]):
        obs = [(z, rows[k]) for z, rows in per if rows[k]["seen"] > 0]
        bad = [round(z, 3) for z, x in obs if not x["free"]]
        out.append({"at": r["at"], "free": bool(obs) and not bad, "not_free_z": bad})
    return out


def seen_faces(box: dict, m: dict, ix, frames: dict) -> dict:
    """Face rule (module doc): m (InstanceExtents.measure of `box`) -> a copy whose lo / hi hold, per face in FACES, the
    instance face where the evidence sees it, else the T3 face; "faces" = per-face record (raw, t3, new, rule, numbers).
    lo[2] (bottom) is left as measured: proposal() keeps the box bottom."""
    from . import surfaces as S
    from .evidence import _local
    half = [float(t) / 2 for t in box["size"]]
    span = _seen_span(m, box)
    L = _local(np.asarray(m["pts"], float), box)
    lo, hi = list(m["lo"]), list(m["hi"])
    inst_ids = [x["id"] for x in m["instances"]]
    out = [((L[:, a] - half[a] * sd) * sd > 0) for _f, a, sd in FACES]
    grow_any = np.logical_or.reduce(out) if len(L) else np.zeros(0, bool)
    cnt = np.zeros(len(L), int)
    if grow_any.any():
        cnt[grow_any] = ix.seen_views(np.asarray(m["pts"], float)[grow_any], inst_ids, frames)
    rec = {}
    for (f, a, sd), beyond in zip(FACES, out):
        t3 = half[a] * sd
        raw = float(m["hi"][a] if sd > 0 else m["lo"][a])
        d = (raw - t3) * sd
        r = {"raw": round(raw, 4), "t3": round(t3, 4)}
        if d > 0:   # grow: instance points past the T3 face seen in >= CLUSTER_MIN_FRAMES views (silhouette agreement)
            ok = beyond & (cnt >= S.CLUSTER_MIN_FRAMES)
            new = float((L[ok, a].max() if sd > 0 else L[ok, a].min())) if ok.any() else t3
            r.update(rule="grow: points past the T3 face seen in >= %d views" % S.CLUSTER_MIN_FRAMES if ok.any()
                     else "kept: no point past the T3 face seen in >= %d views" % S.CLUSTER_MIN_FRAMES,
                     n_past=int(beyond.sum()), n_past_seen=int(ok.sum()))
            if ok.any():   # carving: never grow into space observed free (the first observed + free row past the T3 face)
                rows = strip_rows(box, a, *sorted((t3, new)), span, frames)
                stop = next((x for x in (rows if sd > 0 else rows[::-1]) if x["seen"] >= SEEN_KEEP and x["free"]), None)
                r.update(grow_rows=len(rows), first_free_row=None if stop is None else stop["at"])
                if stop is not None:
                    edge = float(stop["at"]) - sd * S.STRIP_ROW_M / 2   # the free row's inner edge
                    new = edge if (new - edge) * sd > 0 else new
                    if (new - t3) * sd <= 0:
                        new = t3
                        r["rule"] = "kept: observed free space right past the T3 face (carving)"
                    else:
                        r["rule"] = ("grow (carved): points past the T3 face seen in >= %d views, up to the first observed "
                                     "free row" % S.CLUSTER_MIN_FRAMES)
        elif d < 0:   # shrink: the strip between the proposed and the T3 face observed and free in every row
            rows = strip_rows(box, a, *sorted((raw, t3)), span, frames)
            seen = float(np.mean([x["seen"] for x in rows]))
            n_free = sum(bool(x["free"]) for x in rows)
            okk = seen >= SEEN_KEEP and n_free == len(rows)
            hgt = {}
            if okk and a < 2:   # a side strip is free only where every observed height is free (legacy one-height rows)
                hr = height_rows(box, a, *sorted((raw, t3)), span, frames)
                n_h = sum(bool(x["free"]) for x in hr)
                hgt = {"strip_free_rows_every_height": n_h,
                       "strip_not_free_z": sorted({z for x in hr for z in x["not_free_z"]})}
                okk = n_h == len(hr)
            new = raw if okk else t3
            r.update(rule="shrink: free space seen past the new face" if okk else
                     ("kept: strip not observed (mean seen < %.1f)" % SEEN_KEEP if seen < SEEN_KEEP else
                      "kept: strip not free in every row (something observed there)" if n_free < len(rows) else
                      "kept: strip not free at every observed height (something observed there)"),
                     strip_seen=round(seen, 3), strip_rows=len(rows), strip_free_rows=n_free, **hgt)
        else:
            new = t3
            r["rule"] = "kept: instance face on the T3 face"
        r["new"] = round(new, 4)
        rec[f] = r
        if sd > 0:
            hi[a] = round(new, 4)
        else:
            lo[a] = round(new, 4)
    return {**m, "lo": lo, "hi": hi, "faces": rec, "raw_lo": list(m["lo"]), "raw_hi": list(m["hi"])}


# ---- code decides size and w/d swap; split candidates from depth / mask gaps (module doc) ----
def params() -> dict:
    """Every number these rules use: {name: [value, source]}. No new constant; recorded in measurements.json."""
    from . import cells as C, surfaces as S
    return {"views_silhouette_agreement": [S.CLUSTER_MIN_FRAMES, "existing: surfaces.CLUSTER_MIN_FRAMES (legacy SJ:102)"],
            "strip_observed_seen": [SEEN_KEEP, "existing: legacy DF cut strip keep rule (surfaces.tabletop_extent)"],
            "strip_row_m": [S.STRIP_ROW_M, "existing: surfaces.STRIP_ROW_M (legacy DF:187)"],
            "strip_col_m": [S.STRIP_COL_M, "existing: surfaces.STRIP_COL_M (legacy DF:188)"],
            "strip_row_height": ["one height per row (side-face shrink, height_rows)",
                                 "existing: legacy strip row = one height (surfaces.tabletop_extent passes [zt] to _strip_labels)"],
            "free_tol_m": [S.FREE_TOL_M, "existing: surfaces.FREE_TOL_M (legacy DF:62), query() free / occupied"],
            "resolution_m": [resolution_m(), "existing: audit/candidates.GRID_M = surfaces.CLUSTER_VOXEL_M (legacy SJ:101)"],
            "instance_in_box_share": [0.5, "existing: parts/rule.GsamMasks.assign (> 1/2 of the points, build_inputs P5 rule); "
                                           "b16b-v2: points above the top inside the footprint not counted (up=True)"],
            "swap_minimum_m": [2 * S.STRIP_ROW_M, "existing: legacy swap test abs(W - D) > 2 x STRIP_ROW_M"],
            "unit_min_points": [C.MIN_LIFT_PTS, "existing: cells.MIN_LIFT_PTS = surfaces.TT_MIN_PTS (legacy DF:186)"],
            "unit_grow_m": [C.LIFT_GROW_M, "existing: cells.LIFT_GROW_M = surfaces.FREE_TOL_M (legacy DF:62)"],
            "unit_noise_size_m": [S.CLUSTER_MIN_EXTENT_M, "existing: surfaces.CLUSTER_MIN_EXTENT_M (legacy SJ:103 noise size)"],
            "grow_stop_row": ["seen >= strip_observed_seen and free", "b5 choice: the legacy strip rule applied per row"],
            "margins": [None, "none added"]}


def keep_out(box: dict, g: dict, others: dict) -> dict:
    """One owner per volume (seen: with a group kept, one washer grew 0.65 -> 1.27 m
    wide into the other, a mask instance spanning both machines): a face that seen_faces grows keeps its T3 face when the box
    with only that face moved newly overlaps another seed box (run.overlap_vol grows by more than run.EPS_M3, the numeric
    "newly overlaps" of run._box_plan); that volume is explained by another object. -> g with lo / hi / faces updated."""
    from . import run as R
    lo, hi, faces = list(g["lo"]), list(g["hi"]), dict(g["faces"])
    half = [float(t) / 2 for t in box["size"]]
    for f, a, sd in FACES:
        r = faces.get(f)
        if r is None or not r["rule"].startswith("grow"):
            continue
        tlo, thi = [-h for h in half], list(half)
        (thi if sd > 0 else tlo)[a] = float(r["new"])
        test = proposal(box, {"lo": tlo, "hi": thi})
        hits = sorted(n for n, b in others.items() if test is not None and R.overlap_vol(test, b) > R.overlap_vol(box, b) + R.EPS_M3)
        if hits:
            faces[f] = {**r, "new": r["t3"], "grow_was": r["new"], "rule": f"kept: growth enters the box of {hits} (one owner per volume)"}
            (hi if sd > 0 else lo)[a] = r["t3"]
    return {**g, "lo": lo, "hi": hi, "faces": faces}


def swap_decision(box: dict, ix, frames: dict, others: dict | None = None) -> dict:
    """w/d swap by code (replaces vote.swap_vote). The box turned 90 deg in place is only the measurement window
    (InstanceExtents.measure: an instance lying across the box has > 1/2 of its points in it); its instances then move the CURRENT
    box's faces by seen_faces (local frames are equal: same centre and yaw). Taken iff both faces of the long axis shrink (the strips
    the swap removes are observed free) and both faces of the short axis grow (points past them seen in >= CLUSTER_MIN_FRAMES
    views, not into observed free space, not into another seed box: keep_out). Else no edit.
    -> {"adopt", "why", "proposal", "faces", "instances"}."""
    W, D = float(box["size"][0]), float(box["size"][1])
    turned = {**box, "size": [D, W, float(box["size"][2])]}
    m2 = ix.measure(turned)
    if m2 is None:
        return {"adopt": False, "why": "weak evidence: no photo-mask instance with > 1/2 of its points in the turned box"}
    g = keep_out(box, seen_faces(box, m2, ix, frames), others or {})
    la = 0 if W > D else 1
    need = {f: ("shrink" if a == la else "grow") for f, a, _sd in FACES if a < 2}
    miss = {f: g["faces"][f]["rule"] for f, want in need.items() if not g["faces"][f]["rule"].startswith(want)}
    prop = proposal(box, g) if not miss else None
    rec = {"instances": m2["instances"], "faces": g["faces"], "need": need}
    if prop is None:
        why = ("weak evidence: " + "; ".join(f"{f} needs {need[f]}, got '{r}'" for f, r in sorted(miss.items())) if miss
               else "weak evidence: turned-window instance top not above the box bottom")
        return {"adopt": False, "why": why, **rec}
    return {"adopt": True, "why": f"{MECHANISM}: long-axis faces shrink into observed free space, short-axis faces grow to "
                                  f"points seen in >= views", "proposal": prop, **rec}


# ---- a later stage's box request, re-checked by this module's own evidence (the owner recomputes) ----
# A later stage may find a seed box wrong, so a forced one-way order is not enough. The
# acceptance ownership guard (realism_authoring/acceptance.py) turns an author / repair change of a seed box into a request; the
# seed owner (harness_entry.decide_box_requests) asks request_check what the scan says about it. No model call, no new number.
# A face goes back to the seed value ONLY where the owner's data contradicts the request
# (the scan saw free space where the request adds volume, or saw something where it removes volume); where the owner has no
# observation the requested value stays, recorded as unverified (reverting those undid changes that were right in the photos).
REQUEST_FACES = FACES + (("bottom", 2, -1),)   # a request may move the bottom (e.g. a cabinet down to the floor); FACES never does


def local_box(box: dict, lo, hi) -> dict:
    """The box of `box`'s yaw with box-local faces lo / hi on every axis (proposal() keeps the bottom; this does not)."""
    a = math.radians(float(box["yaw"]))
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = [(float(lo[k]) + float(hi[k])) / 2 for k in range(3)]
    xy = np.asarray(box["center"][:2], float) + c[0] * u + c[1] * v
    return {**{k: v_ for k, v_ in box.items() if k not in ("center", "size", "yaw")},
            "center": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(box["center"][2]) + c[2], 4)],
            "size": [round(float(hi[k]) - float(lo[k]), 4) for k in range(3)], "yaw": float(box["yaw"])}


def _empty_rows(box: dict, a: int, lo: float, hi: float, span: list, frames: dict) -> list:
    """Rows of the strip [lo, hi] along axis a that the scan saw EMPTY: top / bottom = strip_rows rows observed
    (seen >= SEEN_KEEP) with no occupied column ("n_occupied"); sides = height_rows rows observed and free at every observed
    height (the one-height legacy row). A row with any occupied cell, or not observed, is not empty."""
    if a == 2:
        return [x for x in strip_rows(box, 2, lo, hi, span, frames) if x["seen"] >= SEEN_KEEP and x["n_occupied"] == 0]
    return [x for x in height_rows(box, a, lo, hi, span, frames) if x["free"]]


SUPPORT_KEPT = "thin support below grid"
SUPPORT_HELD = "unverified bottom leaves its support"  # rule label of hold_support (the reverse case of keep_support)


def support_levels(box: dict, lo, hi, others: dict, floor_z: float) -> list[float]:
    """World z of what can hold the box (box-local faces lo / hi) from below: the floor and the top of every other seed box
    whose footprint overlaps it."""
    from . import run as R
    test = local_box(box, lo, hi)
    tall = lambda b: {**b, "center": [b["center"][0], b["center"][1], 0.0], "size": [b["size"][0], b["size"][1], 1e3]}
    return [float(floor_z)] + sorted(float(b["center"][2]) + float(b["size"][2]) / 2 for b in others.values()
                                     if R.overlap_vol(tall(test), tall(b)) > R.EPS_M3)


def keep_support(box: dict, out: dict, req: dict, others: dict, floor_z: float, tol: float, frames: dict) -> None:
    """A decision never leaves the box without contact below when the request had it. A bottom
    stopped at a row the scan saw empty (or reverted) while the requested bottom rests on the floor / another seed box's top is
    not a contradiction: what holds the object there is thinner than the grid (seen: easel legs not in the
    cloud, bottom lifted 0.36 m, no floor contact). The requested bottom is kept (keep_unverified, rule SUPPORT_KEPT ->
    the guard's ledger row owner box); a vertical move (both z faces, move_axis 2) keeps its top with it. In place on out."""
    fb = out["faces"]["bottom"]
    zc = float(box["center"][2])
    req_lo = [-float(t) / 2 for t in box["size"]]
    req_hi = [float(t) / 2 for t in box["size"]]
    for f, a, sd in REQUEST_FACES:
        (req_hi if sd > 0 else req_lo)[a] = req[f]
    levels = support_levels(box, req_lo, req_hi, others, floor_z)
    rests = lambda z: any(abs(z - L) <= tol for L in levels)
    if not rests(zc + req["bottom"]) or rests(zc + fb["new"]):
        return
    span = [[-float(t) / 2, float(t) / 2] for t in box["size"]]   # = request_check's slice (the whole face of the seed box)
    below = [x for x in strip_rows(box, 2, *sorted((req["bottom"], fb["new"])), span, frames)
             if x["n_occupied"] > 0] if fb["new"] > req["bottom"] else []
    fb["support_kept"] = {"decided_bottom_z": round(zc + fb["new"], 4), "kept_bottom_z": round(zc + req["bottom"], 4),
                          "support_levels_z": [round(L, 4) for L in levels], "occupied_rows_below_world_z": [round(zc + x["at"], 4) for x in below]}
    fb["rule"] += (f"; {SUPPORT_KEPT}: the decided bottom {zc + fb['new']:.3f} leaves no contact below (floor / support "
                   f"{', '.join(f'{L:.3f}' for L in levels)}), the requested bottom {zc + req['bottom']:.3f} is kept "
                   f"({len(below)} occupied row(s) below the decided bottom)")
    fb.update(new=round(req["bottom"], 4), verdict="keep_unverified")
    top = out["faces"].get("top")
    if top is not None and fb.get("move_axis") == 2 and abs(top["new"] - top["req"]) > 1e-9:
        top.update(new=top["req"], verdict="keep_unverified", rule=top["rule"] + f"; kept with its bottom ({SUPPORT_KEPT})")


def hold_support(box: dict, out: dict, others: dict, floor_z: float, tol: float) -> None:
    """POST-HOC (one development room: a sink cabinet lifted 0.31 m off the floor): the reverse
    case of keep_support. The seed bottom rests on the floor / another seed box's top (support_levels, within the evidence
    resolution) and the requested bottom leaves that contact while the scan neither supports nor contradicts it (verdict
    keep_unverified: the removed strip not observed / no own point past the face). The contact of the seed box with what
    holds it is the measured state, the request has no scan evidence -> the seed bottom is kept (verdict revert, rule
    SUPPORT_HELD; face_certainty: CLOSED, contradicting), and a vertical move (both z faces, move_axis 2) keeps its top with
    it. A bottom with scan evidence (adopt) is not touched. In place on out."""
    fb = out["faces"]["bottom"]
    if fb.get("verdict") != "keep_unverified" or fb.get("support_kept"):
        return
    zc = float(box["center"][2])
    half = [float(t) / 2 for t in box["size"]]
    levels = support_levels(box, [-h for h in half], list(half), others, floor_z)
    rests = lambda z: any(abs(z - L) <= tol for L in levels)
    if not rests(zc + fb["t3"]) or rests(zc + fb["new"]):
        return
    fb["support_held"] = {"seed_bottom_z": round(zc + fb["t3"], 4), "requested_bottom_z": round(zc + fb["new"], 4),
                          "support_levels_z": [round(L, 4) for L in levels]}
    fb["rule"] += (f"; {SUPPORT_HELD}: the seed bottom {zc + fb['t3']:.3f} rests on floor / support "
                   f"{', '.join(f'{L:.3f}' for L in levels)}, the unverified requested bottom {zc + fb['new']:.3f} leaves "
                   "it -> the seed bottom is kept")
    fb.update(new=fb["t3"], verdict="revert")
    top = out["faces"].get("top")
    if top is not None and fb.get("move_axis") == 2 and top["verdict"] != "revert":
        top.update(new=top["t3"], verdict="revert", rule=top["rule"] + f"; kept with its bottom ({SUPPORT_HELD})")


def request_check(box: dict, req_lo, req_hi, ix, frames: dict, others: dict, floor_z: float | None = None) -> dict:
    """A later stage asks to move faces of the seed box `box` to req_lo / req_hi (box-local, same yaw). Rows span the
    whole face of the seed box. Per face of REQUEST_FACES (asked = moved by more than resolution_m(), the seed op's own 'below the evidence resolution' rule):
      grow    the strip between the seed face and the requested face, outward: the first row the scan saw EMPTY
              (_empty_rows) stops the face at that row's inner edge; no empty row -> the requested face. Stopped within
              resolution_m() of the seed face -> revert. Growth into another seed box is recorded ("enters_seed_boxes"),
              not reverted: it is not scan evidence.
      shrink  the removed strip (strip_rows; sides also height_rows): observed (mean seen >= SEEN_KEEP) and free in every row
              (sides: at every observed height) -> adopt; observed with something in it -> revert; not observed -> keep.
      label   adopt = the object's own photo-mask points (InstanceExtents.measure of seed box U request) seen in >=
              surfaces.CLUSTER_MIN_FRAMES views reach past the seed face (grow) / the strip was seen free (shrink);
              keep_unverified = the requested value stays with no own observation either way; revert = contradicted.
      move    both faces of one axis asked in the same direction = a move, decided together: if either is reverted or
              stopped short, both go back (a half-taken move would resize the box).
    A face moved by <= resolution_m() is below what the scan can tell: it keeps the requested value (below_resolution_m).
      support (floor_z given): a bottom decision that loses the contact below the request had is not a
              contradiction -> keep_support (requested bottom kept, rule SUPPORT_KEPT). floor_z None = rule off.
              the reverse case - a seed bottom on its support and an unverified request that leaves it ->
              hold_support (seed bottom kept, rule SUPPORT_HELD).
    -> {"asked", "faces" {f: {t3, req, new, verdict, rule, ...}}, "lo", "hi", "box" (local_box), "verdicts", "why"}"""
    from . import run as R
    from . import surfaces as S
    from .evidence import _local
    res = resolution_m()
    half = [float(t) / 2 for t in box["size"]]
    req = {f: float((req_hi if sd > 0 else req_lo)[a]) for f, a, sd in REQUEST_FACES}
    asked = [f for f, a, sd in REQUEST_FACES if abs(req[f] - half[a] * sd) > res]
    lo, hi = [float(t) for t in req_lo], [float(t) for t in req_hi]   # faces not asked keep the requested value
    out = {"asked": asked, "faces": {}, "resolution_m": res, "mechanism": MECHANISM,
           "below_resolution_m": {f: round(req[f] - half[a] * sd, 4) for f, a, sd in REQUEST_FACES
                                  if f not in asked and abs(req[f] - half[a] * sd) > 0}}
    if not asked:
        return {**out, "lo": lo, "hi": hi, "box": local_box(box, lo, hi), "verdicts": {},
                "why": f"unverified: every face moved by <= the evidence resolution ({res} m); the scan can neither support "
                       "nor contradict it -> requested value kept"}
    wlo = [min(-half[k], float(req_lo[k])) for k in range(3)]
    whi = [max(half[k], float(req_hi[k])) for k in range(3)]
    m = ix.measure(local_box(box, wlo, whi))
    if m is not None:
        L = _local(np.asarray(m["pts"], float), box)
        grow_faces = [(f, a, sd) for f, a, sd in REQUEST_FACES if f in asked and (req[f] - half[a] * sd) * sd > 0]
        past = np.logical_or.reduce([(L[:, a] - half[a] * sd) * sd > 0 for _f, a, sd in grow_faces]) if grow_faces \
            else np.zeros(len(L), bool)
        cnt = np.zeros(len(L), int)
        if past.any():
            cnt[past] = ix.seen_views(np.asarray(m["pts"], float)[past], [x["id"] for x in m["instances"]], frames)
        out.update(instances=m["instances"], n_points=m["n_points"])
    else:
        L, cnt = np.zeros((0, 3)), np.zeros(0, int)
        out["instances"] = []
    # the slice the request adds or removes = the whole face of the seed box (not the instance's seen span: an easel's legs
    # lie outside its panel's mask instance, e.g. a TV on an easel); the instance only labels own support
    span = [[-h, h] for h in half]
    for f, a, sd in REQUEST_FACES:
        if f not in asked:
            continue
        t3, q = half[a] * sd, req[f]
        r = {"t3": round(t3, 4), "req": round(q, 4)}
        if (q - t3) * sd > 0:   # grow
            own = (L[:, a] - t3) * sd > 0
            own_seen = own & (cnt >= S.CLUSTER_MIN_FRAMES)
            empty = sorted(_empty_rows(box, a, *sorted((t3, q)), span, frames), key=lambda x: x["at"] * sd)
            stop = empty[0] if empty else None
            new = q if stop is None else float(stop["at"]) - sd * S.STRIP_ROW_M / 2
            r.update(n_own_past=int(own.sum()), n_own_past_seen=int(own_seen.sum()),
                     first_empty_row=None if stop is None else stop["at"])
            if (new - t3) * sd <= res:
                new, verdict = t3, "revert"
                r["rule"] = "contradicted: the scan saw this strip empty right past the seed face"
            else:
                tlo, thi = [-h for h in half], list(half)
                (thi if sd > 0 else tlo)[a] = new
                test = local_box(box, tlo, thi)
                hits = sorted(n for n, b in others.items() if R.overlap_vol(test, b) > R.overlap_vol(box, b) + R.EPS_M3)
                verdict = "adopt" if own_seen.any() else "keep_unverified"
                r["rule"] = (("own points past the seed face seen in >= %d views" % S.CLUSTER_MIN_FRAMES) if own_seen.any()
                             else "no own point past the seed face: unverified, requested value kept") + (
                    f"; stopped at the first row the scan saw empty ({stop['at']})" if stop else "; no empty row up to the request")
                if hits:   # not scan data: recorded for the box owner, not a revert
                    r["enters_seed_boxes"] = hits
                    r["rule"] += f"; enters the seed box of {hits} (one-owner-per-volume conflict recorded, not reverted)"
        else:   # shrink
            rows = strip_rows(box, a, *sorted((q, t3)), span, frames)
            seen = float(np.mean([x["seen"] for x in rows])) if rows else 0.0
            r.update(strip_seen=round(seen, 3), strip_rows=len(rows))
            if seen < SEEN_KEEP:
                new, verdict, r["rule"] = q, "keep_unverified", ("removed strip not observed (mean seen < %.1f): unverified, "
                                                                 "requested value kept" % SEEN_KEEP)
            else:   # contradicted = an observed row not free, or (sides) an observed height not free
                hit = [x["at"] for x in rows if x["seen"] >= SEEN_KEEP and not x["free"]]
                hz = sorted({z for x in (height_rows(box, a, *sorted((q, t3)), span, frames) if a < 2 else [])
                             for z in x["not_free_z"]})
                r.update(occupied_rows=hit, not_free_z=hz)
                if hit or hz:
                    new, verdict, r["rule"] = t3, "revert", "contradicted: something observed in the removed strip"
                else:
                    new, verdict, r["rule"] = q, "adopt", "removed strip observed and free"
        r.update(new=round(new, 4), verdict=verdict)
        out["faces"][f] = r
    for a in range(3):   # a move: both faces of the axis asked in the same direction -> decided together
        fl, fh = [f for f, a_, sd in REQUEST_FACES if a_ == a and sd < 0][0], [f for f, a_, sd in REQUEST_FACES if a_ == a and sd > 0][0]
        if fl in out["faces"] and fh in out["faces"] and (req[fl] + half[a]) * (req[fh] - half[a]) > 0:
            pair = (out["faces"][fl], out["faces"][fh])
            if any(p["verdict"] == "revert" or abs(p["new"] - p["req"]) > 1e-9 for p in pair):
                for p in pair:
                    if p["verdict"] != "revert":
                        p.update(new=p["t3"], verdict="revert", rule=p["rule"] + "; the move of this axis is reverted with "
                                 "its other face (a half-taken move would resize the box)")
            for p in pair:
                p["move_axis"] = a
    if floor_z is not None and "bottom" in out["faces"]:
        keep_support(box, out, req, others, float(floor_z), res, frames)
        hold_support(box, out, others, float(floor_z), res)
    for f, a, sd in REQUEST_FACES:
        if f in out["faces"]:
            (hi if sd > 0 else lo)[a] = out["faces"][f]["new"]
    verdicts = {f: r["verdict"] for f, r in out["faces"].items()}
    out.update(lo=lo, hi=hi, box=local_box(box, lo, hi), verdicts=verdicts,
               why="; ".join(f"{f} {r['verdict']}: {r['rule']}" for f, r in out["faces"].items()))
    return out


# ── stage-4 QC size / position verdicts -> this owner ────────────────────────────────────
# The agent is needed to judge "too big / too small" from the photos (a measured box can be wrong), but not to give numbers.
# The QC judge gives a closed DIRECTION word per frame (prompt.QC_SIZE_CHANGE / QC_SIZE_END /
# QC_SHIFT), never metres; this owner maps it to box faces through the frame's camera (code), moves those faces only as far as
# the scan allows (request_check: grow stops at the first row seen empty, shrink stops at the first observed occupied row) and
# reports per face whether the scan CLOSED it (measured final) or left it OPEN (the agreed agent direction decides, estimated).
QC_GROW_CAP_FRAC = 0.5    # (arbitrary, first choice, not tuned) a grow asks for at most +50 % of that axis; request_check stops earlier
QC_SHRINK_CAP_FRAC = 0.3  # (arbitrary, first choice, not tuned) a shrink asks for at most -30 % of that axis
# closed words of prompt.QC_SIZE_CHANGE -> (image axis, sign): "h" = left-right of the picture, "v" = up-down (world z),
# "d" = toward / away from the camera, "all" = every face but the bottom (the bottom is the support: FACES never moves it)
QC_SIZE_AXES = {"wider": ("h", 1), "narrower": ("h", -1), "taller": ("v", 1), "shorter": ("v", -1), "deeper": ("d", 1),
                "shallower": ("d", -1), "larger": ("all", 1), "smaller": ("all", -1)}
QC_END_DEFAULT = {"h": "both", "v": "top", "d": "both"}   # end word missing: both side faces; height from the top (support kept)
# closed words of prompt.QC_SHIFT -> image direction the object must move to match the photo
QC_SHIFT_DIRS = {"left": ("h", -1), "right": ("h", 1), "nearer": ("d", -1), "further": ("d", 1), "up": ("v", 1),
                 "down": ("v", -1)}


def image_axes(E, roll: int = 0) -> dict:
    """World unit vectors of the UPRIGHT pair half (review.qc_upright: the half is rotated `roll` deg counter-clockwise):
    right, down, forward. E = world -> camera 4 x 4 (review.qc_box_rect convention: P = X_h @ E.T, z forward)."""
    R = np.asarray(E, float)[:3, :3]
    cx, cy, fw = R[0], R[1], R[2]   # camera +x (image right), +y (image down), +z (forward) in world
    r = int(roll) % 360
    right, down = {0: (cx, cy), 90: (cy, -cx), 180: (-cx, -cy), 270: (-cy, cx)}.get(r, (cx, cy))
    return {"right": right, "down": down, "forward": fw}


def _side_face(box: dict, d) -> str:
    """The side face (-x / +x / -y / +y, box-local) whose outward normal is closest to the horizontal world direction d."""
    a = math.radians(float(box["yaw"]))
    lx, ly = float(d[0]) * math.cos(a) + float(d[1]) * math.sin(a), -float(d[0]) * math.sin(a) + float(d[1]) * math.cos(a)
    return ("+x" if lx > 0 else "-x") if abs(lx) >= abs(ly) else ("+y" if ly > 0 else "-y")


OPPOSITE = {"-x": "+x", "+x": "-x", "-y": "+y", "+y": "-y", "top": "bottom", "bottom": "top"}


def qc_faces(box: dict, change: str, end: str | None, E, roll: int = 0) -> dict:
    """One frame's closed size answer -> {face: +1 grow / -1 shrink} (REQUEST_FACES names). {} for a word outside
    QC_SIZE_AXES. Code geometry only: the camera of that frame says which box face is 'left' / 'near' in the picture."""
    if change not in QC_SIZE_AXES:
        return {}
    ax, sign = QC_SIZE_AXES[change]
    if ax == "all":
        return {f: sign for f, _a, _s in FACES}
    end = end if end not in (None, "", "cannot_tell") else QC_END_DEFAULT[ax]
    if ax == "v":
        return {"top": sign, "bottom": sign} if end == "both" else ({"bottom": sign} if end == "bottom" else {"top": sign})
    v = image_axes(E, roll)
    pos = _side_face(box, v["right"] if ax == "h" else v["forward"])   # the face toward image-right / away from the camera
    want = {"h": {"right": pos, "left": OPPOSITE[pos]}, "d": {"far": pos, "near": OPPOSITE[pos]}}[ax]
    if end in want:
        return {want[end]: sign}
    return {pos: sign, OPPOSITE[pos]: sign}


def qc_shift(box: dict, word: str, E, roll: int = 0) -> dict:
    """One frame's closed shift answer -> {face: +1, opposite face: -1} (a move of one axis = both faces the same way)."""
    if word not in QC_SHIFT_DIRS:
        return {}
    ax, sign = QC_SHIFT_DIRS[word]
    if ax == "v":
        return {"top": sign, "bottom": -sign}
    v = image_axes(E, roll)
    pos = _side_face(box, v["right"] if ax == "h" else v["forward"])
    f = pos if sign > 0 else OPPOSITE[pos]
    return {f: 1, OPPOSITE[f]: -1}


REJECTED_BY_EVIDENCE = "rejected by evidence"  # rule label of qc_grow_evidence (read: route.size_decision record)


def _bury_share(test: dict, b: dict) -> float:
    """Overlap volume of two boxes / the smaller box volume (= layout/repair.held_estimated's share)."""
    from . import run as R
    v = min(float(np.prod(test["size"])), float(np.prod(b["size"])))
    return R.overlap_vol(test, b) / v if v > 0 else 0.0


def qc_grow_evidence(box: dict, chk: dict, ix, frames: dict, others: dict) -> None:
    """POST-HOC (one development room: a sink cabinet's size answer "larger" from one photo doubled width and depth
    into its neighbours). The model never sets a size: the agent's
    size word is a DIRECTION (qc_face_request asks the QC_GROW_CAP_FRAC cap); the scan gives the magnitude. request_check
    measures the instances of the window seed box U request, so at a +50 % request the masks of the neighbours inside the
    window count as "own points past the face" and every face goes to the cap.
    For each GROW face of a size request (not a move; bottom support rules untouched):
      own     own points = instances of the SEED box (InstanceExtents.measure(box): > 1/2 of their points in it, the
              existing instance_in_box_share rule) seen in >= surfaces.CLUSTER_MIN_FRAMES views past the face -> the face
              adopts up to their extent (min with the request; seen_faces' grow rule). None past it -> a former adopt
              becomes keep_unverified (no own observation; the request stays as the agent's estimate).
      bury    the box with that face moved newly puts a kept neighbour box inside it by > layout/repair.HELD_OVERLAP of the
              smaller volume (the existing held-box overlap rule) -> revert (old face kept, verdict revert = CLOSED
              contradiction, rule REJECTED_BY_EVIDENCE, "rejected_by_evidence" record). Then the same test on the box with
              every remaining grow face moved: faces that enter the buried box are reverted.
    In place on chk (faces, lo, hi, box, verdicts, why)."""
    from . import surfaces as S
    from .evidence import _local
    from litereality_agent.pipeline.scene_init.layout.repair import HELD_OVERLAP
    half = [float(t) / 2 for t in box["size"]]
    grow = [(f, a, sd) for f, a, sd in REQUEST_FACES if f in chk["faces"]
            and (chk["faces"][f]["req"] - chk["faces"][f]["t3"]) * sd > 0 and chk["faces"][f]["verdict"] != "revert"
            and not chk["faces"][f].get("support_kept") and not chk["faces"][f].get("support_held")]
    if not grow:
        return
    m = ix.measure(box) if ix is not None else None
    if m is not None:
        P = np.asarray(m["pts"], float)
        L = _local(P, box)
        cnt = ix.seen_views(P, [x["id"] for x in m["instances"]], frames)   # = request_check's own count
    else:
        L, cnt = np.zeros((0, 3)), np.zeros(0, int)
    for f, a, sd in grow:
        r = chk["faces"][f]
        t3 = r["t3"]
        ok = ((L[:, a] - t3) * sd > 0) & (np.asarray(cnt) >= S.CLUSTER_MIN_FRAMES) if len(L) else np.zeros(0, bool)
        r["own_seed_instances"] = {"ids": [x["id"] for x in (m or {}).get("instances", [])], "n_past_seen": int(ok.sum())}
        if ok.any():
            ext = float(L[ok, a].max() if sd > 0 else L[ok, a].min())
            if (r["new"] - ext) * sd > 0:
                r["own_extent"] = round(ext, 4)
                r["rule"] += f"; stopped at the extent of the seed box's own points ({ext:.3f})"
                r["new"] = round(ext, 4)
        elif r["verdict"] == "adopt":
            r.update(verdict="keep_unverified", rule=r["rule"] + "; no point of the seed box's own instances past the "
                     "face (the points past it are other instances of the request window): unverified, requested value kept")
    def moved(fs):
        lo_, hi_ = [-h for h in half], list(half)
        for f, a, sd in fs:
            (hi_ if sd > 0 else lo_)[a] = chk["faces"][f]["new"]
        return local_box(box, lo_, hi_)
    def buried(test):
        out = []
        for n, b in others.items():
            now, was = _bury_share(test, b), _bury_share(box, b)
            if now > HELD_OVERLAP and now > was + 1e-6:
                out.append([n, round(now, 3), round(was, 3)])
        return sorted(out)
    def reject(f, hits):
        r = chk["faces"][f]
        r["rejected_by_evidence"] = {"buries": hits, "held_overlap": HELD_OVERLAP, "new_was": r["new"]}
        r.update(new=r["t3"], verdict="revert",
                 rule=r["rule"] + f"; {REJECTED_BY_EVIDENCE}: the grown box puts kept box(es) "
                      f"{[h[0] for h in hits]} inside it beyond {HELD_OVERLAP} of the smaller volume -> old face kept")
    for f, a, sd in grow:
        if abs(chk["faces"][f]["new"] - chk["faces"][f]["t3"]) > 1e-9:
            hits = buried(moved([(f, a, sd)]))
            if hits:
                reject(f, hits)
    live = [g for g in grow if chk["faces"][g[0]]["verdict"] != "revert"]
    hits = buried(moved(live)) if live else []
    if hits:   # combined: faces that enter a buried box go back
        names = {h[0] for h in hits}
        enter = [g for g in live if any(_bury_share(moved([g]), others[n]) > _bury_share(box, others[n]) + 1e-6
                                        for n in names)]
        for f, a, sd in (enter or live):   # no single face enters it alone (a corner): every grown face goes back
            reject(f, hits)
    lo, hi = list(chk["lo"]), list(chk["hi"])
    for f, a, sd in REQUEST_FACES:
        if f in chk["faces"]:
            (hi if sd > 0 else lo)[a] = chk["faces"][f]["new"]
    chk.update(lo=lo, hi=hi, box=local_box(box, lo, hi), verdicts={f: r["verdict"] for f, r in chk["faces"].items()},
               why="; ".join(f"{f} {r['verdict']}: {r['rule']}" for f, r in chk["faces"].items()))


def qc_face_request(box: dict, faces: dict, ix, frames: dict, others: dict, floor_z: float | None = None,
                    move: bool = False) -> dict:
    """The requested box of a QC direction: per face in `faces` (+1 grow / -1 shrink) the face moves outward by at most
    QC_GROW_CAP_FRAC of its axis or inward by at most QC_SHRINK_CAP_FRAC; a shrink stops at the first observed occupied row
    from the face inward (the first free space ends where the scan sees something). move = a shift: both faces of an axis
    by the same amount (the smaller of the two caps). Then request_check decides every face with the scan rows.
    -> request_check's result + "requested" {lo, hi} + "certainty" (face_certainty)."""
    half = [float(t) / 2 for t in box["size"]]
    lo, hi = [-h for h in half], list(half)
    span = [[-h, h] for h in half]
    stopped = {}
    for f, a, sd in REQUEST_FACES:
        if f not in faces:
            continue
        g = int(faces[f])
        t3 = half[a] * sd
        cap = (QC_SHRINK_CAP_FRAC if (g < 0 or move) else QC_GROW_CAP_FRAC) * 2 * half[a]
        if g > 0:
            q = t3 + sd * cap
        else:
            q = t3 - sd * cap
            rows = strip_rows(box, a, *sorted((q, t3)), span, frames) if (frames and not move) else []
            hit = sorted((x["at"] for x in rows if x["seen"] >= SEEN_KEEP and not x["free"]), key=lambda z: -z * sd)
            if hit:   # the first occupied observed row from the face inward: the face stops at its outer edge
                from . import surfaces as S
                q = float(hit[0]) + sd * S.STRIP_ROW_M / 2
                stopped[f] = {"t3": round(t3, 4), "req": round(q, 4), "first_occupied_row": hit[0]}
        (hi if sd > 0 else lo)[a] = q
    chk = request_check(box, lo, hi, ix, frames, others, floor_z=floor_z)
    if not move:  # a size answer gives a direction only; the scan (own points, kept neighbours) gives the magnitude
        qc_grow_evidence(box, chk, ix, frames, others)
    for f, st in stopped.items():   # the scan saw the object's own material right at the face: the measured face holds
        if f not in chk["faces"]:
            chk["faces"][f] = {**st, "new": st["t3"], "verdict": "revert",
                               "rule": "contradicted: an observed occupied row lies within the evidence resolution inside "
                                       "the face (nothing to remove)"}
            chk["verdicts"][f] = "revert"
    return {**chk, "requested": {"lo": [round(x, 4) for x in lo], "hi": [round(x, 4) for x in hi]},
            "certainty": face_certainty(chk)}


def face_certainty(chk: dict) -> dict:
    """request_check per-face verdicts -> the code side of a decision record (ledger CODE_CERTAINTY): adopt = CLOSED and
    supporting (own points past the face seen in >= CLUSTER_MIN_FRAMES views / the removed strip seen free); revert = CLOSED
    and contradicting (strip seen empty right past the face / something observed in the removed strip); keep_unverified =
    OPEN (not observed). A face below the evidence resolution = OPEN."""
    out = {}
    for f, r in (chk.get("faces") or {}).items():
        v = r.get("verdict")
        out[f] = {"certainty": "closed" if v in ("adopt", "revert") else "open",
                  "agrees": True if v == "adopt" else (False if v == "revert" else None), "verdict": v,
                  "rule": r.get("rule", "")}
    for f in chk.get("below_resolution_m") or {}:
        out.setdefault(f, {"certainty": "open", "agrees": None, "verdict": "below_resolution", "rule": "below resolution"})
    return out


def own_points_frames(box: dict, ix, frames: dict) -> dict:
    """A14 (design): the object's own photo-mask points inside its box and how many of them are seen in >=
    surfaces.CLUSTER_MIN_FRAMES views -> {"n_points", "n_seen", "instances", "certainty"} (closed = own points seen in >= 2
    views: the object exists in the scan; absent = no instance qualifies)."""
    from . import surfaces as S
    m = ix.measure(box) if ix is not None else None
    if m is None:
        return {"n_points": 0, "n_seen": 0, "instances": [], "certainty": "absent"}
    cnt = ix.seen_views(np.asarray(m["pts"], float), [x["id"] for x in m["instances"]], frames) if frames else \
        np.zeros(m["n_points"], int)
    n = int((np.asarray(cnt) >= S.CLUSTER_MIN_FRAMES).sum())
    return {"n_points": int(m["n_points"]), "n_seen": n, "instances": [x["id"] for x in m["instances"]],
            "certainty": "closed" if n > 0 else "open"}


def separated(A: dict, B: dict) -> bool:
    """Two lifted units are apart on some axis: each centre outside the other's [p05, p95] (= cells.cuts_from_extents' test)."""
    for ax in range(3):
        for X, Y in ((A, B), (B, A)):
            ca, cb = X["centre_local"][ax], Y["centre_local"][ax]
            if ca < cb and cb > X["p95_local"][ax] and ca < Y["p05_local"][ax]:
                return True
    return False


def _lift_points(pts: np.ndarray, o: dict) -> dict:
    """cells.lift_mark's lift of a point set (median centre, p05 / p95 extent, parent-local)."""
    from . import cells as C
    L = C.local(pts, o)
    return {"n_points": int(len(pts)), "centre_local": [round(float(v), 4) for v in np.median(L, 0)],
            "p05_local": [round(float(v), 4) for v in np.percentile(L, 5, 0)],
            "p95_local": [round(float(v), 4) for v in np.percentile(L, 95, 0)]}


def unit_lifts(o: dict, ix) -> tuple[list[dict], dict]:
    """Mask units of a split box o: GsamMasks.assign instances (> 1/2 of their points in o), each lifted from its points inside o
    grown by cells.LIFT_GROW_M (cells.lift_mark's lift), kept with >= cells.MIN_LIFT_PTS points and a largest p05-p95 extent
    >= surfaces.CLUSTER_MIN_EXTENT_M (legacy noise size); units depth does not separate (separated) are merged (point union,
    lifted again), first non-separated pair in instance-id order, until every pair is apart. -> (lifts + "instances", record)."""
    from . import cells as C, surfaces as S
    from .surfaces import in_obb
    U, dropped = [], []
    for k, p in ix.instance_points(o):
        p = p[in_obb(p, o, C.LIFT_GROW_M)]
        lf = _lift_points(p, o) if len(p) >= C.MIN_LIFT_PTS else None
        if lf is None or max(lf["p95_local"][a] - lf["p05_local"][a] for a in range(3)) < S.CLUSTER_MIN_EXTENT_M:
            dropped.append({"id": k, "n_points": int(len(p)), "why": "< MIN_LIFT_PTS points" if lf is None else "noise size"})
            continue
        U.append(([k], p, lf))
    merged = []
    while True:
        pair = next(((i, j) for i in range(len(U)) for j in range(i + 1, len(U)) if not separated(U[i][2], U[j][2])), None)
        if pair is None:
            break
        i, j = pair
        p = np.vstack([U[i][1], U[j][1]])
        merged.append([list(U[i][0]), list(U[j][0])])
        U[i] = (U[i][0] + U[j][0], p, _lift_points(p, o))
        del U[j]
    return [{**lf, "instances": ids_, "_pts": p} for ids_, p, lf in U], {"dropped": dropped, "merged": merged}


def member_bounds(o: dict, boxes: dict, m: str) -> list[list[float]]:
    """member m's box in the group box o's local frame (cells.local: along o's yaw, across, up from o's bottom) = union_box's own
    rule for one member: footprint corners rotated into o's yaw (min / max), z = bottom .. top. -> [lo, hi] (cells_from_lifts bounds)."""
    from . import ask
    from . import cells as C
    L = C.local(ask.corners(boxes[m]), o)
    lo, hi = L.min(0), L.max(0)
    return [[round(float(t), 4) for t in lo], [round(float(t), 4) for t in hi]]


def member_units(o: dict, members: list[str], boxes: dict, units: list[dict]) -> dict:
    """precondition of the member path (module doc; no number): every unit centre (centre_local) lies in exactly one member's
    bounds (member_bounds, faces inclusive) AND every member holds >= 1 unit. -> {"ok", "bounds" {m: [lo, hi]}, "units" {m: [unit index]},
    "why"}; ok False -> the union path (unchanged)."""
    bnd = {m: member_bounds(o, boxes, m) for m in members}
    own = {m: [] for m in members}
    for i, u in enumerate(units):
        c = np.asarray(u["centre_local"], float)
        hit = [m for m in members if np.all(c >= np.asarray(bnd[m][0])) and np.all(c <= np.asarray(bnd[m][1]))]
        if len(hit) != 1:
            return {"ok": False, "bounds": bnd, "units": own,
                    "why": f"unit {i} {u.get('instances')} centre in {len(hit)} member boxes {hit}"}
        own[hit[0]].append(i)
    empty = [m for m in members if not own[m]]
    if empty:
        return {"ok": False, "bounds": bnd, "units": own, "why": f"member(s) {empty} hold no unit"}
    return {"ok": True, "bounds": bnd, "units": own, "why": "every unit centre in exactly one member box, every member >= 1 unit"}


def _member_level(o: dict, members: list[str], mu: dict, units: list[dict], d: int, whole: list | None = None,
                  kept_whole: list | None = None) -> tuple[list, list, list]:
    """level d of the member path: each member's units cut by cells.cells_from_lifts inside its own bounds, truncated at depth d
    (units still sharing a slot share its cell, as the union path). -> (kids, lifts, cuts) in member order; kids carry "bounds_local"
    (= the member box, read by cells.fit_cells) and "cell" = [["member", m], *path]; cuts carry "member". Raises as cells_from_lifts."""
    from . import cells as C
    kids, lifts, cuts = [], [], []
    for m in members:
        idx = mu["units"][m]
        lo, hi = mu["bounds"][m]
        cells, mc = C.cells_from_lifts(o, [units[i] for i in idx], bounds=(np.asarray(lo, float), np.asarray(hi, float)),
                                       max_depth=d, whole=whole, kept_whole=kept_whole)   # whole / kept_whole (cells doc)
        slot = {}
        for j, c in enumerate(cells):
            slot.setdefault(json.dumps(c["cell"]), []).append(j)
        for g in sorted(slot.values(), key=lambda g: g[0]):
            kids.append({**cells[g[0]], "cell": [["member", m]] + cells[g[0]]["cell"], "bounds_local": [lo, hi]})
            us = [units[idx[j]] for j in g]
            lifts.append({k: v for k, v in us[0].items() if k != "_pts"} if len(us) == 1 else
                         {**_lift_points(np.vstack([u["_pts"] for u in us]), o),
                          "instances": [k for u in us for k in u["instances"]]})
        cuts.extend({**c, "member": m} for c in mc)
    return kids, lifts, cuts


def _same(a: list, b: list) -> bool:
    return len(a) == len(b) and all(np.allclose(x["center"], y["center"], atol=1e-4) and np.allclose(x["size"], y["size"], atol=1e-4)
                                    for x, y in zip(a, b))


def joined_desks(seam: dict) -> list[dict]:
    """Touching desks stay merged (abutting same-height desks are one unit): the neighbour pairs of a Table candidate's
    cells.seam_cuts log that its cuts separate
    although the two units abut (no observed-free "gap" seam between them) and have the same top (both measured, |difference| <=
    surfaces.VOXEL_M, the TSDF voxel = the top measurement's resolution). -> one record per such pair; [] = the candidate is offered.
    A "height step" seam needs >= TT_SLAB_M (> VOXEL_M) so it never matches. Unmeasured tops (None) are not the same height -> not
    matched. No new number."""
    from . import surfaces as S
    out = []
    for p in (seam or {}).get("pairs") or []:
        t = p.get("tops_local") or [None, None]
        if p.get("seam") == "gap" or t[0] is None or t[1] is None:
            continue
        if round(abs(float(t[0]) - float(t[1])), 4) <= S.VOXEL_M:   # tops are 1 cm bin centres rounded to 4 places (seam_cuts)
            out.append({"units": p.get("units"), "tops_local": t, "seam": p.get("seam"),
                        "empty_runs_checked": p.get("empty_runs_checked")})
    return out


def split_candidates(o: dict, members: list[str], boxes: dict, ix, P, N, floor_z: float, frames: dict, table: bool,
                     fit: bool = False) -> dict:
    """Count candidates of a split unit (module doc op 1). Order (1-based ids = photo numbers of the choice question):
      current  no edit: one box -> the box itself (count 1); a group -> its pieces (count = pieces)
      union    a group only: count 1 = union_box (the caller's o)
      levels   mask units (unit_lifts) cut by cells.cells_from_lifts truncated at depth d = 1, 2, ... (each level adds the next cut
               of the parameter-free mask-gap hierarchy); Table parents: the level's units cut by cells.seam_cuts (depth seams:
               height step / observed-free gap, else the units' extents). A level that raises (depth does not separate) or
               repeats an earlier candidate is recorded, not offered.
    fit (run._split_choice passes True exactly when run.py would fit the chosen cells: no resize edit owns the parent, own_bound
      off): each level's cells are fitted to their own depth points by the existing unit measurement cells.fit_cells (measured top,
      then the two-sided x / y extent at it), so the photo shows the boxes that get
      written (unfitted, a washer cell ran the full tower height into the cabinet above it and the VLM answered 0) and the
      record carries the fit ("fit"). False = cells as cut.
    Non-Table parents fit with cells.fit_cells(shared_top=True): a level with no z cut keeps the parent's (member's) top for
      every cell and its x / y faces, not re-measured (own points past a kept face recorded only). Tables: desk tops per unit.
      Count gaps: a level applies every depth cut of its axis at once (cells_from_lifts: one axis per level), so the offered
      counts can skip values (e.g. 1 / 2 / 5 / 7 / 8, no 4).
    Non-Table parents pass cells.resting_on_top(o) to cells_from_lifts, so no
      cut is made under an object box resting on the box's top (a sink over the double-door seam); recorded in
      unit_record (resting_on_top, cuts_not_made per level).
    -> {"candidates": [{"id", "count", "kids", "lifts", "cuts", "source", "current", "seam"[, "fit"]}], "units", "unit_record", "refused"}."""
    from . import cells as C
    cands, refused = [], []
    name = group_key(members) if len(members) > 1 else members[0]   # run.py split unit name (fit_cells' own-box key)
    vb = boxes if len(members) == 1 else {**{m: b for m, b in boxes.items() if m not in members}, name: o}   # = run.py vb

    def add(c):
        if any(_same(c["kids"], d["kids"]) for d in cands):
            refused.append({"source": c["source"], "count": c["count"], "why": "same boxes as an earlier candidate"})
            return
        cands.append({**c, "id": len(cands) + 1})

    box_of = lambda b: {k: b[k] for k in ("center", "size", "yaw")}   # noqa: E731
    if len(members) > 1:
        add({"count": len(members), "kids": [box_of(boxes[m]) for m in members], "lifts": [], "cuts": [], "current": True,
             "source": "current pieces (no edit)", "seam": None})
        W_, D_, H_ = (float(v) for v in o["size"])
        add({"count": 1, "kids": [{**box_of(o), "cell": [], "cell_local": [[-W_ / 2, -D_ / 2, 0.0], [W_ / 2, D_ / 2, H_]]}],
             "lifts": [], "cuts": [], "current": False, "source": "group union box (correct.union_box)", "seam": None})
    else:
        add({"count": 1, "kids": [box_of(o)], "lifts": [], "cuts": [], "current": True, "source": "current box (no edit)",
             "seam": None})
    units, urec = unit_lifts(o, ix) if ix is not None else ([], {"dropped": [], "merged": [], "note": "no mask evidence"})
    # no cut under an object box resting on the box's top; non-Table parents only (Table = depth
    # seams, legacy desk chain). Recorded: the resting boxes and, per level, the cuts not made.
    whole = [] if table else C.resting_on_top(o, members, boxes)
    # The wall host of a member (input folder wall_niches.json row host -> member, rgbd_scene.niches()) holds the member; it is
    # neither on nor set in it. resting_on_top reads graph.expected_pair order-free, so a (washerdryer, storage) pair would make
    # the host cabinet "set in" the washer group and drop its washer | dryer cut. Recorded, not used as a resting box.
    from . import rgbd_scene as RS
    hosted = RS.niches() if RS.enabled() else {}
    holders = {h for h, rs in hosted.items() if any(r.get("inset") in members for r in rs)}
    if any(w["name"] in holders for w in whole):
        urec = {**urec, "held_by_wall_host": [w["name"] for w in whole if w["name"] in holders]}
        whole = [w for w in whole if w["name"] not in holders]
    if whole:
        urec = {**urec, "resting_on_top": whole, "cuts_not_made": {}}
    # a group whose units each lie in exactly one member (every member >= 1 unit) is cut inside its members;
    # otherwise the union path below, unchanged. Never both (one geometry per count). Table parents never form groups (GROUP_CATS).
    mu = member_units(o, members, boxes, units) if len(members) > 1 and not table else None
    if mu is not None:
        urec = {**urec, "bounds_path": {"path": "member" if mu["ok"] else "union", "why": mu["why"],
                                        "member_bounds_local": mu["bounds"], "member_units": mu["units"]}}
    if mu is not None and mu["ok"]:
        prev = len(members)   # level 0 = the current pieces (offered above)
        for d in range(1, max(len(v) for v in mu["units"].values())):
            try:
                kw = []
                kids, lifts, cuts = _member_level(o, members, mu, units, d, whole, kw)
                if kw:
                    urec["cuts_not_made"][f"member level {d}"] = kw
            except ValueError as exc:
                refused.append({"source": f"member mask-gap level {d}", "why": str(exc)})
                break
            if len(kids) <= prev:
                break
            prev = len(kids)
            src = (f"member mask-gap cuts level {d} (cells_from_lifts inside each of the {len(members)} member boxes, "
                   f"{len(units)} mask units)")
            if fit:   # fit, as below; the cells' bounds_local = their member box (cells.fit_cells)
                kids, fit_log = C.fit_cells(P, N, o, name, [dict(k) for k in kids], lifts, vb, floor_z, frames, shared_top=not table)
                add({"count": len(kids), "kids": kids, "lifts": lifts, "cuts": cuts, "current": False, "source": src, "seam": None,
                     "fit": fit_log})
                continue
            add({"count": len(kids), "kids": kids, "lifts": lifts, "cuts": cuts, "current": False, "source": src, "seam": None})
        return {"candidates": cands, "units": [{k: u[k] for k in ("instances", "n_points", "centre_local", "p05_local", "p95_local")}
                                               for u in units], "unit_record": urec, "refused": refused}
    prev = 1
    for d in range(1, len(units)):
        try:
            kw = []
            cells, cuts = C.cells_from_lifts(o, units, max_depth=d, whole=whole, kept_whole=kw)
            if kw:
                urec["cuts_not_made"][f"level {d}"] = kw
        except ValueError as exc:
            refused.append({"source": f"mask-gap level {d}", "why": str(exc)})
            break
        slot = {}
        for i, c in enumerate(cells):
            slot.setdefault(json.dumps(c["cell"]), []).append(i)
        groups_ = sorted(slot.values(), key=lambda g: g[0])
        if len(groups_) <= prev:
            break
        prev = len(groups_)
        lifts = [{k: v for k, v in units[g[0]].items() if k != "_pts"} if len(g) == 1 else
                 {**_lift_points(np.vstack([units[i]["_pts"] for i in g]), o), "instances": [k for i in g for k in units[i]["instances"]]}
                 for g in groups_]
        kids, seam = [cells[g[0]] for g in groups_], None
        src = f"mask-gap cuts level {d} (cells_from_lifts on {len(units)} mask units)"
        if table:
            try:
                kids, cuts, seam = C.seam_cuts(P, N, o, lifts, floor_z, frames)
                src = f"depth seams level {d} (seam_cuts on the level's mask units)"
            except ValueError as exc:
                refused.append({"source": f"depth seams level {d}", "count": len(lifts), "why": str(exc)})
                continue
            jd = joined_desks(seam)
            if jd:  # touching desks stay merged -> not offered, recorded
                refused.append({"source": src, "count": len(kids), "joined_desks": jd,
                                "box_bottom_z": round(float(o["center"][2]) - float(o["size"][2]) / 2, 4),
                                "why": "a cut separates abutting same-height desk units ("
                                       "abutting same-height desks stay merged)"})
                continue
        if fit:  # the chosen cells' own measurement, before the question (run.py uses this fit, does not fit again)
            kids, fit_log = C.fit_cells(P, N, o, name, [dict(k) for k in kids], lifts, vb, floor_z, frames, shared_top=not table)
            add({"count": len(kids), "kids": kids, "lifts": lifts, "cuts": cuts, "current": False, "source": src, "seam": seam,
                 "fit": fit_log})
            continue
        add({"count": len(kids), "kids": kids, "lifts": lifts, "cuts": cuts, "current": False, "source": src, "seam": seam})
    return {"candidates": cands, "units": [{k: u[k] for k in ("instances", "n_points", "centre_local", "p05_local", "p95_local")}
                                           for u in units], "unit_record": urec, "refused": refused}


def choice(parsed: dict, cands: list[dict]) -> tuple[dict | None, str]:
    """The VLM's answer to the candidate question -> (candidate or None, reason). Only a photo number of a candidate counts;
    0 / missing / not a whole number / out of range -> None (the caller keeps the current boxes)."""
    v = (parsed or {}).get("photo")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None, f"answer photo {v!r} is not a number"
    if f != int(f) or not 1 <= int(f) <= len(cands):
        return None, f"answer photo {v!r} is not one of the {len(cands)} candidates"
    return cands[int(f) - 1], f"photo {int(f)}"
