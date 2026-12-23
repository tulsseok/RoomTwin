"""seed_edit split cells: VLM count + per-unit photo marks -> depth-lifted unit centres -> cut planes.

Why not a category size-prior grid: cells must be measured, and side-by-side appliances can share one front plane with no
seam visible in depth, so the front alone gives no cut.
No detector run, no category prior: the 2D unit marks come from the same single VLM call that gives the count;
each mark is lifted with the frame's depth
(median of the back-projected depth pixels inside the parent box, plus their 5-95 % extent). Cut planes =
where depth separates the units: per box axis, between two units whose centres each lie outside the other's lifted
extent, at the facing extent ends (cuts_from_extents; no "longest axis" rule, no constant, no prior). Cells = the cut grid's
cells that hold a unit centre; two centres in one cell -> not separable -> no split (logged).
No full grid: one axis per cut level (cells_from_lifts / _one_axis), children keep the cut box's full
extent on the other axes.
Then each child is fitted to its own depth points (fit_cells): the faces it inherited from the parent box are
measured the desk way (surfaces: modal top height, two-sided top extent); cut faces stay (they are
the depth boundary between siblings). Without this fit a printer beside a desk kept the desk's top height and a stacked
unit kept the full parent height.
"""
from __future__ import annotations

import math

import numpy as np

MIN_LIFT_PTS = 30   # = surfaces.TT_MIN_PTS: a mark with fewer depth points inside the parent is not lifted
LIFT_GROW_M = 0.10  # = surfaces.FREE_TOL_M: depth points within 10 cm of the parent box count (front face)


def local(P: np.ndarray, o: dict) -> np.ndarray:
    """World Z-up -> parent-local (along yaw, across, up from the box bottom)."""
    y = math.radians(float(o["yaw"])); c, s = math.cos(y), math.sin(y)
    d = np.asarray(P, float)[:, :2] - np.asarray(o["center"][:2], float)
    z0 = float(o["center"][2]) - float(o["size"][2]) / 2
    return np.c_[d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c, np.asarray(P, float)[:, 2] - z0]


def lift_mark(mark_px, f_index: int, frames: dict, rgb_wh, parent: dict) -> dict:
    """mark_px = [x0, y0, x1, y1] in jpg pixels of frame f. Depth pixels inside the mark (depth resolution
    half-pixel scaling), back-projected, kept if inside the parent box grown by LIFT_GROW_M -> median local centre."""
    from .surfaces import in_obb
    K, E, D = frames["K"][f_index], frames["E"][f_index], frames["depth"][f_index]
    h, w = D.shape
    sx, sy = w / rgb_wh[0], h / rgb_wh[1]
    x0, y0, x1, y1 = mark_px
    u0, u1 = sorted(((x0 + 0.5) * sx - 0.5, (x1 + 0.5) * sx - 0.5))
    v0, v1 = sorted(((y0 + 0.5) * sy - 0.5, (y1 + 0.5) * sy - 0.5))
    uu, vv = np.meshgrid(np.arange(max(0, math.ceil(u0)), min(w - 1, math.floor(u1)) + 1),
                         np.arange(max(0, math.ceil(v0)), min(h - 1, math.floor(v1)) + 1))
    uu, vv = uu.ravel(), vv.ravel()
    d = D[vv, uu] / 1000.0
    ok = d > 0
    uu, vv, d = uu[ok], vv[ok], d[ok]
    if len(d) == 0:
        return {"n_points": 0}
    Xc = np.c_[(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d, np.ones(len(d))]
    Xw = (Xc @ np.linalg.inv(E).T)[:, :3]
    Xw = Xw[in_obb(Xw, parent, LIFT_GROW_M)]
    if len(Xw) < MIN_LIFT_PTS:
        return {"n_points": int(len(Xw))}
    L = local(Xw, parent)
    return {"n_points": int(len(Xw)), "centre_local": [round(float(v), 4) for v in np.median(L, 0)],
            "p05_local": [round(float(v), 4) for v in np.percentile(L, 5, 0)],
            "p95_local": [round(float(v), 4) for v in np.percentile(L, 95, 0)]}


def cuts_from_extents(lifts: list[dict], lo: np.ndarray, hi: np.ndarray) -> list[list[float]]:
    """Per axis (local x, y, z): two units are separated along the axis when each one's centre lies outside the other's
    lifted [p05, p95] extent; their boundary is the interval between the facing extent ends (abutting units overlap by
    depth noise, so it may be inverted). Overlapping boundary intervals of different pairs are one cut, placed at the
    mean of their midpoints. Parameter-free.
    Only NEIGHBOURING units on the axis give a boundary (no third unit's centre strictly between theirs): a non-neighbour
    pair's interval spans the units between them and would merge their cuts into one cut through
    the middle unit (3 units in a row -> cut at the middle unit's centre)."""
    out = []
    for ax in range(3):
        iv = []
        cs = [L_["centre_local"][ax] for L_ in lifts]
        for A in lifts:
            for B in lifts:
                ca, cb = A["centre_local"][ax], B["centre_local"][ax]
                if any(ca < c < cb for c in cs):   # not neighbours on this axis
                    continue
                if ca < cb and cb > A["p95_local"][ax] and ca < B["p05_local"][ax]:
                    e, s_ = A["p95_local"][ax], B["p05_local"][ax]
                    iv.append((min(e, s_), max(e, s_)))
        cuts, grp = [], []
        for a, b in sorted(iv):
            if grp and a > max(x[1] for x in grp):
                cuts.append(float(np.mean([(x[0] + x[1]) / 2 for x in grp]))); grp = []
            grp.append((a, b))
        if grp:
            cuts.append(float(np.mean([(x[0] + x[1]) / 2 for x in grp])))
        out.append([round(c, 4) for c in cuts if lo[ax] < c < hi[ax]])
    return out


def resting_on_top(parent: dict, members: list[str], boxes: dict) -> list[dict]:
    """The other object boxes resting on the split box's top, by the layout's
    own relations (layout/graph.py, imported, values unchanged): footprint overlap >= SUPPORT_OVERLAP of the smaller footprint
    (graph.footprint_overlap) and either (a) "on": its bottom within SUPPORT_TOL of the box top (graph.py support tree rule 2)
    or (b) "set in": an EXPECTED_CONTAINMENT pair (graph.expected_pair: sink / stove / oven / dishwasher / television in
    storage / cabinet) whose box reaches the top face (bottom < top <= its top + SUPPORT_TOL; e.g. a sink: bowl bottom 0.14 m
    under the counter, rim at it). -> [{"name", "relation", "lo", "hi"}] (parent-local AABB of its corners, cells.local frame).
    No new number."""
    from litereality_agent.pipeline.scene_init.layout import graph as G
    from . import ask
    top = float(parent["center"][2]) + float(parent["size"][2]) / 2
    out = []
    for n, b in sorted(boxes.items()):
        if n in members:
            continue
        if G.footprint_overlap(b, parent) < G.SUPPORT_OVERLAP:
            continue
        bb, bt = float(b["center"][2]) - float(b["size"][2]) / 2, float(b["center"][2]) + float(b["size"][2]) / 2
        rel = ("on" if abs(bb - top) <= G.SUPPORT_TOL else
               "set in" if (G.expected_pair(str(b.get("category", "")), str(parent.get("category", "")))
                            and bb < top <= bt + G.SUPPORT_TOL) else None)
        if rel is None:
            continue
        L = local(ask.corners(b), parent)
        out.append({"name": n, "relation": rel, "lo": [round(float(t), 4) for t in L.min(0)], "hi": [round(float(t), 4) for t in L.max(0)]})
    return out


def _under(c: float, ax: int, lo, hi, whole) -> str | None:
    """the resting box (resting_on_top) whose footprint the cut at `c` on axis `ax` of the cell [lo, hi] passes under, else None.
    x / y cut: c strictly inside the box's footprint on that axis and the box overlapping the cell across. z cut: the box footprint
    overlapping the cell on both horizontal axes (the plane runs under it). Geometry only."""
    for w in whole or ():
        wl, wh = w["lo"], w["hi"]
        across = [max(float(lo[k]), wl[k]) < min(float(hi[k]), wh[k]) for k in (0, 1)]
        if ax < 2 and wl[ax] < c < wh[ax] and across[1 - ax]:
            return w["name"]
        if ax == 2 and all(across):
            return w["name"]
    return None


def _one_axis(idx: list[int], lifts: list[dict], lo: np.ndarray, hi: np.ndarray, whole=None):
    """The ONE axis to cut the units `idx` inside the local box [lo, hi]: among the axes whose depth cuts
    (cuts_from_extents) put the unit centres into >= 2 slots, the one whose neighbouring slots' centres are furthest apart
    as a fraction of the box extent on that axis (argmax; no constant). -> (axis, edges, slot per unit) | None.
    `whole` (resting_on_top) given: a cut that passes under a resting box (_under) is not made; the dropped cuts of the
    chosen axis come back as a 4th element [(at, box name)]. None = no such test (3-tuple)."""
    best = None
    for ax in range(3):
        cuts = cuts_from_extents([lifts[i] for i in idx], lo, hi)[ax]
        drop = [(c, _under(c, ax, lo, hi, whole)) for c in cuts] if whole else []
        drop = [(c, w) for c, w in drop if w is not None]
        cuts = [c for c in cuts if c not in {d for d, _ in drop}]
        if not cuts:
            continue
        edges = np.array([lo[ax], *cuts, hi[ax]])
        slot = {i: int(min(len(edges) - 2, max(0, np.searchsorted(edges, np.clip(lifts[i]["centre_local"][ax], lo[ax], hi[ax]),
                                                                   side="right") - 1))) for i in idx}
        occ = sorted(set(slot.values()))
        if len(occ) < 2:
            continue
        cs = [[lifts[i]["centre_local"][ax] for i in idx if slot[i] == k] for k in occ]
        sep = min(min(cs[j + 1]) - max(cs[j]) for j in range(len(cs) - 1)) / float(hi[ax] - lo[ax])
        if best is None or sep > best[0]:
            best = (sep, ax, edges, slot, drop)
    if best is None:
        return None
    return best[1:] if whole is not None else best[1:4]


def cells_from_lifts(parent: dict, lifts: list[dict], bounds=None, max_depth: int | None = None, whole: list | None = None,
                     kept_whole: list | None = None) -> tuple[list[dict], list]:
    """Lifted units (lift_mark) -> Z-up child boxes (same yaw, in `lifts` order) + the cuts. Cutting on two axes at once and
    applying both to every unit gives slivers (a 0.06 m deep, a 0.07 m tall child), so: cut along ONE axis — the one along which
    depth separates the units (_one_axis: side by side -> horizontal, stacked -> vertical); each child keeps the full
    extent of the box it is cut from on the other two axes. Units still sharing a slot are cut again inside that slot
    the same way (one axis per level; a 1 + stacked-2 layout = one horizontal then one vertical cut). Raises when depth
    does not separate the units (no axis). `bounds` = parent-local (lo, hi) to cut inside instead of the whole
    box (seam_cuts: a seamless stretch between two depth seams); cells and cuts stay parent-local.
    max_depth (correct.split_candidates, $LR_SEED_CORRECT) = stop after that many cut levels; units still sharing a
    slot there share its cell (same dict values, one cell per slot). None = every level.
    `whole` (resting_on_top; correct.split_candidates passes it for non-Table parents): a cut
    that passes under an object box resting on this box's top (resting_on_top, _under) is not made — the object spans the units
    below it, so they are one unit (a sink over the double-door seam of its base is one unit, not two).
    Units that only such cuts would separate share their cell (as a truncated level, not an error). Dropped cuts
    are appended to `kept_whole` (record). whole None / [] = no such test. No new number, no switch."""
    W, Dp, H = (float(v) for v in parent["size"])
    lo0, hi0 = np.array([-W / 2, -Dp / 2, 0.0]), np.array([W / 2, Dp / 2, H])
    if bounds is not None:
        lo0, hi0 = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    cell = [None] * len(lifts)
    cuts_out = []

    def cut(idx, lo, hi, path):
        if len(idx) == 1:
            cell[idx[0]] = (lo, hi, path)
            return
        if max_depth is not None and len(path) >= max_depth:   # truncated level, the slot's units share one cell
            for i in idx:
                cell[i] = (lo, hi, path)
            return
        res = _one_axis(idx, lifts, lo, hi, whole) if whole else _one_axis(idx, lifts, lo, hi)
        if res is None and whole:   # separable only by cuts under a resting box -> one unit (the slot's units share the cell)
            raw = _one_axis(idx, lifts, lo, hi)
            if raw is not None:
                if kept_whole is not None:   # once per cut (the parent level may have recorded it already)
                    seen = {(r["axis"], r["at_local"]) for r in kept_whole}
                    kept_whole.extend({"axis": "xyz"[raw[0]], "at_local": round(float(c), 4), "within": [list(p) for p in path],
                                       "under": _under(float(c), raw[0], lo, hi, whole)} for c in raw[1][1:-1]
                                      if ("xyz"[raw[0]], round(float(c), 4)) not in seen)
                for i in idx:
                    cell[i] = (lo, hi, path)
                return
        if res is None:
            raise ValueError(f"unit centres share a depth cell (units {idx} in {[[round(float(t), 4) for t in lo], [round(float(t), 4) for t in hi]]}, "
                             f"cuts {cuts_from_extents([lifts[i] for i in idx], lo, hi)}) — depth does not separate them")
        ax, edges, slot = res[:3]
        if whole and kept_whole is not None:   # record: cuts of the chosen axis not made (under a resting box)
            kept_whole.extend({"axis": "xyz"[ax], "at_local": round(float(c), 4), "within": [list(p) for p in path], "under": w}
                              for c, w in res[3])
        cuts_out.extend({"axis": "xyz"[ax], "at_local": round(float(c), 4), "within": [list(p) for p in path]}
                        for c in edges[1:-1])
        for k in sorted(set(slot.values())):
            a, b = lo.copy(), hi.copy()
            a[ax], b[ax] = edges[k], edges[k + 1]
            cut([i for i in idx if slot[i] == k], a, b, path + [("xyz"[ax], k)])

    cut(list(range(len(lifts))), lo0, hi0, [])
    y = math.radians(float(parent["yaw"]))
    u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
    z0 = float(parent["center"][2]) - H / 2
    out = []
    for a, b, path in cell:
        m = (a + b) / 2
        xy = np.asarray(parent["center"][:2], float) + m[0] * u + m[1] * v
        out.append({"center": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(z0 + float(m[2]), 4)],
                    "size": [round(float(b[0] - a[0]), 4), round(float(b[1] - a[1]), 4), round(float(b[2] - a[2]), 4)],
                    "yaw": float(parent["yaw"]), "cell": [list(p) for p in path],
                    "cell_local": [[round(float(t), 4) for t in a], [round(float(t), 4) for t in b]]})
    return out, cuts_out


def _box(parent: dict, a, b) -> dict:
    """Parent-local [a, b] (as cells_from_lifts) -> Z-up world box, parent yaw."""
    y = math.radians(float(parent["yaw"]))
    u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
    z0 = float(parent["center"][2]) - float(parent["size"][2]) / 2
    m = (np.asarray(a, float) + np.asarray(b, float)) / 2
    xy = np.asarray(parent["center"][:2], float) + m[0] * u + m[1] * v
    return {"center": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(z0 + float(m[2]), 4)],
            "size": [round(float(b[k] - a[k]), 4) for k in range(3)], "yaw": float(parent["yaw"])}


def _inner_faces(bl, others: list) -> list[tuple[int, int]]:
    """The x / y faces of member box `bl` (parent-local [lo, hi], correct.member_bounds) that border another member box in
    `others` (bounds_local of the other kids; same member = equal bounds, skipped; None skipped): the other box's centre lies past
    that face on its axis and the two boxes overlap across (the other horizontal axis) and in z. -> [(axis, side)], side 0 = -, 1 = +.
    Geometry only, no number (members may abut, leave a gap or overlap slightly)."""
    lo, hi = np.asarray(bl[0], float), np.asarray(bl[1], float)
    out = set()
    for ob in others:
        if ob is None:
            continue
        olo, ohi = np.asarray(ob[0], float), np.asarray(ob[1], float)
        if np.allclose(olo, lo) and np.allclose(ohi, hi):
            continue
        oc = (olo + ohi) / 2
        for ax in (0, 1):
            ot = 1 - ax
            if not (max(lo[ot], olo[ot]) < min(hi[ot], ohi[ot]) and max(lo[2], olo[2]) < min(hi[2], ohi[2])):
                continue
            if oc[ax] > hi[ax]:
                out.add((ax, 1))
            elif oc[ax] < lo[ax]:
                out.add((ax, 0))
    return sorted(out)


def fit_cells(P, N, parent: dict, parent_name: str, kids: list[dict], lifts: list[dict], boxes: dict, floor_z: float,
              frames: dict, own: bool | None = None, shared_top: bool = False) -> tuple[list[dict], list[dict]]:
    """Fit each split child (cells_from_lifts, `lifts` order) to its own depth points; -> (kids with fitted
    center/size, one log record per child: before / after / per-face decision). Only the faces a child inherited from the
    parent box move; cut faces stay (the depth boundary between siblings), the bottom stays (it is not measured).
      top   free (no sibling stacked on it): the desk-height measurement (surfaces.tabletop_extent): modal
            1 cm bin of the |nz| > TT_UP_NZ fused points in the child's footprint, window up to the cell top +
            TT_SEARCH_M (may grow past the parent only as far as the points go); window bottom = the highest of
            floor + TT_Z_MIN_ABOVE_FLOOR_M, the child's bottom and its lifted unit centre (lift_mark median: a
            unit's top lies above the centre of its own face; otherwise the modal plane over the
            whole column can lie below that centre and give a far too low unit). < TT_MIN_PTS points -> kept.
            Measured top (whole modal bin) < the unit's own lift p95 z (lift_mark) -> kept too ("measurement
            contradicts own points"; the log carries top_measured_local / own_p95_z_local).
            top = a cut (a sibling stacked on it): not observable -> top and footprint kept.
      x / y free faces, after a measured top: the two-sided desk extent (surfaces.tabletop_two_sided) at that
            top on the cell with every free face pushed out by TT_SEARCH_M (the search ring): a face goes to the
            owned top-slab edge only where that end's decision is "cut" (edge seen, space past it observed free, slab not
            continuing into another box), so it shrinks or grows only as far as the points go; any
            other decision / abstain keeps the cell face. Boxes the slab may fuse with = _other_tops + the
            siblings beside it (z ranges overlap). No new constant.
    $LR_SEED_OWN_BOUND=1 (own_bound.py, default off): a measured top / cut x-y face never cuts inside the unit's own
            lift [p05, p95].
    A kid with "bounds_local" (correct._member_level: cut inside one group member) takes its inherited faces from that
            member box instead of the parent (see the loop); every other caller passes none.
    A member's x / y face that borders a sibling member (_inner_faces: the other member box lies across it) is the
            boundary between siblings, so it is handled like a cut face: not pushed out by TT_SEARCH_M in the search window and
            not moved. The member's outer faces are measured as usual. No new number.
    `shared_top` (correct.split_candidates passes True for non-Table parents; default False):
            when no kid's cell path holds a z cut (the split cuts only side by side / front-back), every free-top cell keeps the
            parent's (member's) top face ("shared top kept": one counter surface, not re-measured per cell — in a kitchen run the
            per-cell modal bin under the bowl / hob / left-end items was 2.4-4.6 cm under the counter). Its inherited
            x / y faces are kept too (the footprint is measured at the top slab, and that slab is the shared one).
            Own points vs the kept face (own lift p05 below a "-" face / p95 above a "+" face) are RECORDED only
            ("own_passes"), not acted on: the
            lift takes points up to LIFT_GROW_M outside the parent box, so they pass a parent face by mask bleed, and measuring
            such a face at the shared top grew a cabinet front by 0.25 m in a control test.
            A split with any z cut (stacked units) is measured per cell. No new number.
    Shared-top refusal (POST-HOC: rule chosen after seeing one development room, a washer + washer-dryer tower merged
            into one box and split back -> both pieces kept the tower's 2.10 m top): a free-top side-by-side cell whose OWN lifted
            points end more than TT_SEARCH_M below the shared top (own lift p95 z < shared top - TT_SEARCH_M) is not under that
            surface -> it is measured per cell (the existing top path below, with its own-points guard, then its x / y faces).
            TT_SEARCH_M = the top-search reach above a cell, reused: a counter cell's own points (doors, items) end
            a few cm under the counter and stay shared. Recorded as "shared_top_refused". No new number."""
    from . import surfaces as S
    from . import own_bound as OB
    own_on = OB.on() if own is None else own   # $LR_SEED_OWN_BOUND (default off); run.py
    # passes own=False / True to get the current and the proposed boxes, own_bound.route_split decides (Table only applied)
    W, Dp, H = (float(v) for v in parent["size"])
    plo, phi = np.array([-W / 2, -Dp / 2, 0.0]), np.array([W / 2, Dp / 2, H])
    z0 = float(parent["center"][2]) - H / 2
    P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3)
    L = local(P, parent)
    up = np.abs(N[:, 2]) > S.TT_UP_NZ
    cells = [(np.array(k["cell_local"][0], float), np.array(k["cell_local"][1], float)) for k in kids]
    # shared top (doc above): side by side = no kid's cell path holds a z step (cells_from_lifts path entries ("x"|"y"|"z", slot);
    # member path entries ("member", m) are not cuts). Decided once per split: one stacked slot -> the whole split per cell.
    side = bool(shared_top) and not any(st and st[0] == "z" for k in kids for st in (k.get("cell") or []))
    out, logs = [], []
    for i, (a, b) in enumerate(cells):
        # correct.split_candidates member path: a cell cut inside a group MEMBER carries "bounds_local" = that member's
        # box (parent-local). Its inherited faces are the member's faces (an input box face, not a depth boundary): measured as
        # the parent's faces are; only the cuts inside the member stay. Without the key = the parent box.
        bl = kids[i].get("bounds_local")
        blo, bhi = (plo, phi) if bl is None else (np.asarray(bl[0], float), np.asarray(bl[1], float))
        free = [[bool(abs(a[ax] - blo[ax]) <= S.FS_TOL_M), bool(abs(b[ax] - bhi[ax]) <= S.FS_TOL_M)] for ax in range(3)]
        # A member's inner face (toward a sibling member) is the boundary between two siblings, as a cut face is: not grown, not
        # moved. Growing every x / y face by TT_SEARCH_M there made a near-square search box, on which surfaces' x/y swap test
        # abstained and the front stayed unmeasured. Without bounds_local nothing changes.
        inner = _inner_faces(bl, [k.get("bounds_local") for j, k in enumerate(kids) if j != i]) if bl is not None else []
        for ax, s in inner:
            free[ax][s] = False
        lo, hi = a.copy(), b.copy()
        rec = {"child": i, "cell": kids[i].get("cell"), "before": {k: kids[i][k] for k in ("center", "size")},
               "free_faces": [f"{'-+'[s]}{'xyz'[ax]}" for ax in range(3) for s in (0, 1) if free[ax][s] and (ax, s) != (2, 0)],
               "faces": {}}
        if inner:   # record: the member faces kept as the sibling boundary
            rec["inner_faces"] = [f"{'-+'[s]}{'xy'[ax]}" for ax, s in inner]
            for ax, s in inner:
                rec["faces"][f"{'-+'[s]}{'xy'[ax]}"] = "kept: member face bordering a sibling member (boundary between siblings, as a cut)"
        zt = None
        # shared-top refusal (doc above): own points ending more than TT_SEARCH_M under the shared top -> this cell is measured per cell
        own_top = (lifts[i].get("p95_local") or [None, None, None])[2]
        side_i = side
        if side and free[2][1] and own_top is not None and float(own_top) < float(b[2]) - S.TT_SEARCH_M:
            side_i = False
            rec["shared_top_refused"] = {"shared_top_local": round(float(b[2]), 4), "own_p95_z_local": round(float(own_top), 4),
                                         "rule": "own lift p95 z < shared top - TT_SEARCH_M -> measured per cell"}
        if not free[2][1]:
            rec["faces"]["+z"] = "kept: cut plane (a sibling is stacked on this unit) — its top is not observable, footprint kept"
        elif side_i:  # (doc above): side-by-side cells share the parent's top face and keep its x / y faces; not re-measured
            rec["shared_top_local"] = round(float(b[2]), 4)
            rec["faces"]["+z"] = (f"kept: shared top kept {round(float(b[2]), 4)} (side-by-side cells, no z cut: the parent's top face "
                                  f"is one surface, not re-measured per cell)")
            p05, p95 = lifts[i].get("p05_local"), lifts[i].get("p95_local")
            rec["own_passes"] = []   # record only (doc above): own lift percentile past the kept face
            for ax in (0, 1):
                for s in (0, 1):
                    if not free[ax][s]:
                        continue
                    f, k = float((a if s == 0 else b)[ax]), f"{'-+'[s]}{'xy'[ax]}"
                    rec["faces"][k] = f"kept: shared top, parent face {round(f, 4)} kept (side-by-side cell, not re-measured)"
                    if p05 is not None and p95 is not None:
                        own_ = float((p05 if s == 0 else p95)[ax])
                        if (own_ < f) if s == 0 else (own_ > f):
                            rec["own_passes"].append({"face": k, "face_local": round(f, 4),
                                                      f"own_{'p05' if s == 0 else 'p95'}_local": round(own_, 4)})
        else:
            zlo = max(floor_z + S.TT_Z_MIN_ABOVE_FLOOR_M - z0, float(a[2]), float(lifts[i]["centre_local"][2]))
            zhi = float(b[2]) + S.TT_SEARCH_M
            foot = (L[:, 0] >= a[0]) & (L[:, 0] <= b[0]) & (L[:, 1] >= a[1]) & (L[:, 1] <= b[1])
            zs = L[foot & up & (L[:, 2] > zlo) & (L[:, 2] < zhi), 2]
            rec["top_window_local"] = [round(zlo, 4), round(zhi, 4)]
            rec["n_top_pts"] = int(len(zs))
            # The measured modal top is compared with the unit's own
            # lifted points' p95 z (= lift_mark p95_local, the value own_bound.split_top uses). Below it, the plane
            # found is not this unit's top (seen on a washer tower: the dryer top sits in a niche under a cabinet and a lower
            # plane won): the measurement
            # contradicts the unit's own points -> KEPT, the same branch as too few points (inherited parent face, footprint
            # kept). No new number, no switch, no category condition; every free-top cell. "Below" = the whole measured
            # 1 cm modal bin lies under p95 (its upper edge e[k+1] < p95): the top is only known to the bin, a plane AT the
            # own p95 is not a contradiction.
            # ($LR_SEED_OWN_BOUND=1: split_top below only raises a top inside that last bin; split_face unchanged.)
            own_p95 = (lifts[i].get("p95_local") or [None, None, None])[2]
            if len(zs) < S.TT_MIN_PTS:
                rec["faces"]["+z"] = f"kept: {len(zs)} horizontal points in the window (< TT_MIN_PTS {S.TT_MIN_PTS})"
            else:
                h, e = np.histogram(zs, bins=np.arange(zlo, zhi + 0.01, 0.01))
                k_ = int(h.argmax())
                zm = float(e[k_] + 0.005)
                rec["top_measured_local"] = round(zm, 4)
                rec["own_p95_z_local"] = None if own_p95 is None else round(float(own_p95), 4)
                if own_p95 is not None and float(e[k_ + 1]) < float(own_p95):
                    rec["faces"]["+z"] = (f"kept: measurement contradicts own points -> kept (measured top {round(zm, 4)}, bin "
                                          f"top {round(float(e[k_ + 1]), 4)} < own lift p95 z {round(float(own_p95), 4)}; "
                                          f"inherited face {round(float(b[2]), 4)})")
                else:
                    zt = zm
                    rec["faces"]["+z"] = f"measured top {round(float(b[2]), 4)} -> {round(zt, 4)}"
                    if own_on:  # $LR_SEED_OWN_BOUND=1 (own_bound.py): the top never cuts inside the unit's own lift
                        zt, note = OB.split_top(zt, lifts[i])
                        if note:
                            rec["faces"]["+z"] += f"; {note}"
                    hi[2] = zt
        if zt is not None and any(free[0] + free[1]):
            g = S.TT_SEARCH_M
            ga = [a[0] - g * free[0][0], a[1] - g * free[1][0], a[2]]
            gb = [b[0] + g * free[0][1], b[1] + g * free[1][1], zt]
            gbox = _box(parent, ga, gb)
            zt_w = z0 + zt
            oth = dict(S._other_tops(parent_name, {"objects": boxes}, zt_w))
            oth.update({f"<sibling {j}>": _box(parent, *cells[j]) for j in range(len(cells))
                        if j != i and cells[j][0][2] < b[2] and a[2] < cells[j][1][2]})
            te = S.tabletop_two_sided(P, N, "<child>", {"objects": {"<child>": gbox}}, floor_z, frames, zt=zt_w, others=oth)
            rec["xy_fit"] = {k: te.get(k) for k in ("abstain", "kept_local", "coverage_seen", "n_components", "n_owned_inbox_pts")}
            rec["xy_fit"]["others"] = sorted(oth)
            gc = [(ga[0] + gb[0]) / 2, (ga[1] + gb[1]) / 2]
            for ax in (0, 1):
                for s in (0, 1):
                    if not free[ax][s]:
                        continue
                    k = f"{'-+'[s]}{'xy'[ax]}"
                    e = (te.get("ends") or {}).get(k) or {}
                    if te.get("abstain") or not te.get("kept_local") or e.get("decision") != "cut":
                        rec["faces"][k] = f"kept: {te.get('abstain') or e.get('decision')}"
                        continue
                    new = gc[ax] + float(te["kept_local"][ax][s])
                    rec["faces"][k] = f"edge {round(float((a if s == 0 else b)[ax]), 4)} -> {round(new, 4)} (seen {e.get('seen')}, " \
                                      f"free past {e.get('free_beyond_tol')})"
                    if own_on:  # $LR_SEED_OWN_BOUND=1 (own_bound.py): a cut face never cuts inside the own lift
                        new, note = OB.split_face(new, lifts[i], ax, s)
                        if note:
                            rec["faces"][k] += f"; {note}"
                    (lo if s == 0 else hi)[ax] = new
        elif zt is None and any(free[0] + free[1]) and not (side_i and free[2][1]):   # side cell faces recorded above
            rec["faces"]["xy"] = "kept: no measured top (the footprint is measured at the top slab)"
        box = _box(parent, lo, hi)
        rec["after"] = {k: box[k] for k in ("center", "size")}
        rec["fit_local"] = [[round(float(t), 4) for t in lo], [round(float(t), 4) for t in hi]]
        out.append({**kids[i], "center": box["center"], "size": box["size"], "fit_local": rec["fit_local"]})
        logs.append(rec)
    return out, logs


def seam_cuts(P, N, parent: dict, lifts: list[dict], floor_z: float, frames: dict) -> tuple[list[dict], list[dict], dict]:
    """Table parents: cut a desk box along ONE horizontal axis at the depth seams between
    neighbouring units; where depth shows no seam, cells_from_lifts. -> (kids in `lifts` order, cuts, log). Cut positions
    do not come from the VLM's photo marks (only the axis and the unit order do); no new constant.
      axis  local x or y on which the lifted unit centres lie furthest apart as a fraction of the box extent (as
            _one_axis); centres not apart -> the longer horizontal side. Units ordered by centre on that axis.
      top   per unit: modal 1 cm bin of the up-facing points (|nz| > TT_UP_NZ) over its lifted [p05, p95] on the axis,
            full width across, window floor + TT_Z_MIN_ABOVE_FLOOR_M .. box top + TT_SEARCH_M;
            < TT_MIN_PTS points -> unknown.
      step  two neighbours' tops >= TT_SLAB_M apart (= outside each other's slab): cut at the bin edge
            (STRIP_ROW_M) between their centres that best separates the two slabs' points (argmax of A-slab points
            before + B-slab points after; middle of a tied run).
      gap   else: slab points (|z - top| < TT_SLAB_M) binned at STRIP_ROW_M along the axis; a bin is empty below
            TT_EDGE_FRAC x the median filled bin (as surfaces _edges); an empty run between the two centres is a gap when its
            strip is seen (mean seen >= 0.5) and observed free (free rows > 0.5 of the seen rows) at the top height
            (the tabletop_two_sided cut test, _strip_labels) -> cut at the middle of the longest such run.
      none  the units between two seams (or box ends) are
            cut inside that stretch by cells_from_lifts (the non-desk path: depth-separated unit extents, one axis per
            level, so stacked units get a vertical cut); no seam at all = cells_from_lifts on the whole box, logged
            "seam: none, depth cuts (cells_from_lifts)". Raises ValueError when depth does not separate them there
            (the caller records the split undecided).
    Children keep the extent of the box they are cut from on the uncut axes, so the pieces tile the parent box exactly."""
    from . import surfaces as S
    W, Dp, H = (float(v) for v in parent["size"])
    plo, phi = np.array([-W / 2, -Dp / 2, 0.0]), np.array([W / 2, Dp / 2, H])
    z0 = float(parent["center"][2]) - H / 2
    n = len(lifts)
    C = np.array([[float(L_["centre_local"][k]) for k in range(3)] for L_ in lifts])
    spread = [float(C[:, ax].max() - C[:, ax].min()) / float(phi[ax] - plo[ax]) for ax in (0, 1)]
    ax = int(np.argmax(spread)) if max(spread) > 0 else (0 if W >= Dp else 1)
    ot = 1 - ax
    lo, hi = float(plo[ax]), float(phi[ax])
    cen = np.clip(C[:, ax], lo, hi)
    order = sorted(range(n), key=lambda i: (cen[i], i))
    P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3)
    Lp = local(P, parent)
    up = (np.abs(N[:, 2]) > S.TT_UP_NZ) & (np.abs(Lp[:, ot]) <= phi[ot]) & (Lp[:, ax] >= lo) & (Lp[:, ax] <= hi)
    zlo, zhi = floor_z + S.TT_Z_MIN_ABOVE_FLOOR_M - z0, H + S.TT_SEARCH_M
    win = up & (Lp[:, 2] > zlo) & (Lp[:, 2] < zhi)
    tops = []
    for i in range(n):
        a = min(float(lifts[i]["p05_local"][ax]), cen[i]); b = max(float(lifts[i]["p95_local"][ax]), cen[i])
        zs = Lp[win & (Lp[:, ax] >= a) & (Lp[:, ax] <= b), 2]
        if len(zs) < S.TT_MIN_PTS:
            tops.append(None)
            continue
        h, e = np.histogram(zs, bins=np.arange(zlo, zhi + 0.01, 0.01))
        tops.append(round(float(e[h.argmax()] + 0.005), 4))
    known = [t for t in tops if t is not None]
    slab_z = sorted(set(known)) or [H]
    slab = up & np.any([np.abs(Lp[:, 2] - t) < S.TT_SLAB_M for t in slab_z], axis=0)
    edges_b = np.arange(lo, hi + S.STRIP_ROW_M, S.STRIP_ROW_M)
    hist = np.histogram(Lp[slab, ax], bins=edges_b)[0]
    med = float(np.median(hist[hist > 0])) if (hist > 0).any() else 0.0
    empty = hist < S.TT_EDGE_FRAC * med if med > 0 else np.zeros(len(hist), bool)
    pairs, pos = [], []
    for k in range(n - 1):
        i, j = order[k], order[k + 1]
        ca, cb = float(cen[i]), float(cen[j])
        rec = {"units": [i, j], "centres_local": [round(ca, 4), round(cb, 4)], "tops_local": [tops[i], tops[j]]}
        at = None
        if cb > ca and tops[i] is not None and tops[j] is not None and abs(tops[i] - tops[j]) >= S.TT_SLAB_M:
            m = (Lp[:, ax] >= ca) & (Lp[:, ax] <= cb) & up
            xa = Lp[m & (np.abs(Lp[:, 2] - tops[i]) < S.TT_SLAB_M), ax]
            xb = Lp[m & (np.abs(Lp[:, 2] - tops[j]) < S.TT_SLAB_M), ax]
            cand = edges_b[(edges_b >= ca) & (edges_b <= cb)]
            if len(xa) and len(xb) and len(cand):
                sc = np.array([(xa < c).sum() + (xb > c).sum() for c in cand])
                best = cand[sc == sc.max()]
                at = float((best.min() + best.max()) / 2)
                rec.update(seam="height step", step_m=round(abs(tops[i] - tops[j]), 4),
                           slab_points=[int(len(xa)), int(len(xb))])
            else:
                rec["step_unlocated"] = f"slab points between the centres: {len(xa)} / {len(xb)}"
        if at is None and cb > ca and med > 0:
            runs, s0 = [], None
            for b_ in range(len(hist) + 1):
                inside = b_ < len(hist) and empty[b_] and edges_b[b_] >= ca and edges_b[b_ + 1] <= cb
                if inside and s0 is None:
                    s0 = b_
                elif not inside and s0 is not None:
                    runs.append((float(edges_b[s0]), float(edges_b[b_]))); s0 = None
            checked = []
            for a, b in sorted(runs, key=lambda r: -(r[1] - r[0])):
                rows = S._strip_labels(parent, ax, a, b, [z0 + t for t in slab_z], frames) if frames else []
                seen = float(np.mean([r["seen"] for r in rows])) if rows else 0.0
                sr = [r for r in rows if r["seen"] > 0]
                free = float(np.mean([r["free"] for r in sr])) if sr else 0.0
                checked.append({"run_local": [round(a, 4), round(b, 4)], "seen": round(seen, 3), "free": round(free, 3)})
                if seen >= 0.5 and free > 0.5:
                    at = (a + b) / 2
                    rec.update(seam="gap", gap_local=[round(a, 4), round(b, 4)], seen=round(seen, 3), free=round(free, 3))
                    break
            rec["empty_runs_checked"] = checked
        if at is None:
            rec["seam"] = "none"
        rec["at_local"] = None if at is None else round(at, 4)
        pairs.append(rec)
        pos.append(at)
    edges = [lo] + pos + [hi]
    none_all = all(p_["seam"] == "none" for p_ in pairs)
    note = "seam: none, depth cuts (cells_from_lifts)" if none_all else "; ".join(
        f"{p_['units']}: {p_['seam']} at {p_['at_local']}" if p_["at_local"] is not None else f"{p_['units']}: none -> cells_from_lifts"
        for p_ in pairs)
    # no equal pieces. A seamless stretch (units order[k..j], no seam between them; bounded by
    # seams or the box ends) is cut by cells_from_lifts inside it; its ValueError (depth does not separate the units)
    # goes to the caller, which records the split undecided (run.py).
    kids, cuts, stretches = [None] * n, [], []
    k = 0
    while k < n:
        j = k
        while j < n - 1 and pos[j] is None:
            j += 1
        a, b = plo.copy(), phi.copy()
        a[ax], b[ax] = edges[k], edges[j + 1]
        idx = order[k:j + 1]
        pre = [] if (k == 0 and j == n - 1) else [["xyz"[ax], k]]
        if j == k:
            kids[idx[0]] = {**_box(parent, a, b), "cell": pre or [["xyz"[ax], k]],
                            "cell_local": [[round(float(t), 4) for t in a], [round(float(t), 4) for t in b]]}
        else:
            try:
                sub, sub_cuts = cells_from_lifts(parent, [lifts[i] for i in idx], bounds=(a, b))
            except ValueError as exc:
                raise ValueError(f"no depth seam between units {idx} on {'xyz'[ax]} and cells_from_lifts in "
                                 f"[{round(float(a[ax]), 4)}, {round(float(b[ax]), 4)}] failed: {exc} (seams: {note})") from exc
            for i, c in zip(idx, sub):
                kids[i] = {**c, "cell": pre + c["cell"]}
            sc = [{**c, "within": pre + c["within"], "seam": "none", "by": "cells_from_lifts"} for c in sub_cuts]
            cuts.extend(sc)
            stretches.append({"units": idx, "bounds_local": [round(float(a[ax]), 4), round(float(b[ax]), 4)], "cuts": sc})
            for t in range(k, j):
                pairs[t]["placed"] = "cells_from_lifts in the seamless stretch"
        if j < n - 1:
            cuts.append({"axis": "xyz"[ax], "at_local": pairs[j]["at_local"], "within": [], "seam": pairs[j]["seam"]})
        k = j + 1
    log = {"axis": "xyz"[ax], "axis_from": "unit centres" if max(spread) > 0 else "longer horizontal side (centres not apart)",
           "centre_spread": [round(s, 4) for s in spread], "tops_local": tops, "slab_z_local": slab_z,
           "pairs": pairs, "stretches": stretches, "note": note}
    return kids, cuts, log
