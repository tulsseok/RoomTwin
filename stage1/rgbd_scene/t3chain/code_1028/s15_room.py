"""Room structure (floor, ceiling, walls, doors/windows) from RGB-D only. RoomPlan is NOT an
input: its walls.pkl / wall_holes.pkl / floor.pkl are read only for the comparison at the end. 0 model calls, CPU,
no LR-A import, nothing downloaded. Principle re-designed from the plane-extraction / wall-graph layout line
(RANSAC planes -> top-view lines -> Manhattan snap -> cell labelling of the line arrangement, cf. Gao et al. 2301.13865,
CAGE 2509.15459); no code taken from any of them.

Steps (values: one default + two sensitivity values for the two result-deciding knobs; all other values fixed below,
arbitrary unless noted, fixed before any result; no tuning):
 1 floor / ceiling / depth walls = s6_filter.structure_planes (imported as is; fused depth cloud of all frames conf>=1,
   5 cm voxel): floor = 1 cm z-histogram peak of horizontal-normal points; ceiling = median of the 10 cm ceiling cells
   (horizontal-normal points >= floor + h); depth walls = RANSAC vertical planes of vertical-normal points >= floor + h,
   split into patches. KNOB h (clutter-free band, furniture rarely reaches it): default 2.0 m (= s6 value),
   sensitivity 1.6 / 2.3.
 2 glass walls = the photo-mask walls (s13 'glass partition'/'glass door' masks lifted with depth, RANSAC; file
   <glass_dir>/mask_walls_default.json), kept when the patch reaches the band (top >= floor+h).
 3 top-view lines: each wall patch -> 2D segment; direction snapped to the room's Manhattan axes (room yaw of the s2
   cloud report) when within 10 deg, else kept (slanted walls); collinear segments (same direction, offset gap
   <= 0.15 m) merged into one line (offset = point-weighted median), evidence = union of their extents.
 4 closed polygon (wall graph by cell labelling): every line with >= 0.5 m evidence is extended across the scene ->
   arrangement faces (2 cm raster). Reachable space = cells seen by the depth cloud (any height, 0.30 m closing) that are
   connected to a camera position without crossing wall evidence (evidence extended 0.30 m at both ends). Face = room
   when >= 50 % of it is reachable. Room polygon(s) = outline of the room faces (approxPolyDP 4 cm, edges < 0.20 m
   collapsed). A polygon edge is a 'supported' wall when >= 50 % of it lies within 0.15 m of parallel evidence, else
   'closing' (inferred, no wall seen). Evidence >= 1.0 m lying >= 0.30 m inside the polygon = interior wall candidate.
   Wall height = ceiling - floor (one value per room).
 5 openings: for every wall, all depth pixels (conf>=1, stride 2, all frames) cast as rays from the camera: a ray whose
   depth point lies > 0.10 m beyond the wall plane passes through it ('pass'), a point within 0.10 m of it is a 'hit'.
   10 cm (along, height) cells with >= 5 rays and pass share >= p are open. KNOB p: default 0.5, sensitivity 0.3 / 0.7.
   Open components >= 0.4 x 0.4 m -> opening. Pixels of frame set A carry their GSAM phrase: pass rays mostly
   (>= 50 %) inside 'partition' masks -> 'glass wall' (not an opening); mostly 'door' -> Door; else Door when bottom
   <= floor + 0.2 m and height >= 1.5 m, otherwise Window. An open component covering >= 90 % of a closing edge = 'open
   side' (no wall there), not an opening.
Outputs (out_dir): params.json, code_md5.txt, structure_<variant>.json (z-up, scan frame), eval_<variant>.json,
results.json (all variants), lra_format/{walls,wall_holes,floor}.pkl for the default variant in the same structure as
LR-A (LiteReality-Agent) extract_scene.py:291-331 (ARKit y-up; written only, never placed into LR-A).
usage: OMP_NUM_THREADS=1 <py> -I s15_room.py <scene> <in_root with cloud/> <glass_dir (s13 output)> <roomplan scene_data dir>
       <out_dir>"""
import hashlib
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C1027 = HERE.parent / "code_1027"
sys.path.insert(0, str(C1027))
import s6_filter as F6  # noqa: E402
import s13_glass as G13  # noqa: E402
import s12_scene as SC  # noqa: E402
import t3common as T  # noqa: E402

KNOBS = {"h_band_m": {"default": 2.0, "sens": [1.6, 2.3]}, "pass_share": {"default": 0.5, "sens": [0.3, 0.7]}}
FIX = {"snap_deg": 10.0, "angle_group_deg": 2.0, "merge_off_m": 0.15, "line_min_m": 0.5, "grid_m": 0.02,
       "obs_close_m": 0.30, "gap_close_m": 0.30, "face_room_share": 0.5, "poly_eps_m": 0.04, "min_edge_m": 0.20,
       "support_tol_m": 0.15, "support_share": 0.5, "interior_min_m": 1.0, "interior_margin_m": 0.30,
       "min_room_m2": 1.0, "open_cell_m": 0.10, "open_tol_m": 0.10, "open_min_rays": 5, "open_min_size_m": 0.4,
       "door_bottom_m": 0.2, "door_min_h_m": 1.5, "label_share": 0.5, "open_side_share": 0.9, "depth_stride": 2,
       "conf_min": 1, "eval_step_m": 0.05, "match_open_m": 0.3, "disagree_m": 0.30}
C_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # X_zup = C @ X_arkit (t3common.C4)


# ---------------------------------------------------------------- 1-3 evidence and lines
def evidence(S, mask_walls, h):
    fz = S["floor_z"]
    segs = []
    for src, W in (("depth", S["walls"]), ("mask", mask_walls)):
        for i, w in enumerate(W):
            if src == "mask" and w["z_seen"][1] < fz + h:
                continue
            a, b = np.array(w["seg_xy"][0]), np.array(w["seg_xy"][1])
            segs.append({"src": src, "i": i, "a": a, "b": b, "n_pts": w["n_pts"], "z_seen": w["z_seen"]})
    return segs


def lines_from(segs, yaw_deg):
    out = []
    for s in segs:
        d = s["b"] - s["a"]
        L = float(np.linalg.norm(d))
        th = math.degrees(math.atan2(d[1], d[0])) % 180.0
        dl = ((th - yaw_deg + 45.0) % 90.0) - 45.0
        snapped = abs(dl) <= FIX["snap_deg"]
        s.update(L=L, th=(th - dl) % 180.0 if snapped else th, snapped=snapped, mid=(s["a"] + s["b"]) / 2)
    segs = sorted(segs, key=lambda s: s["th"])
    groups, cur = [], []
    for s in segs:   # angle groups (snapped ones are identical); 0/180 wrap handled by a final merge
        if cur and s["th"] - cur[-1]["th"] > FIX["angle_group_deg"]:
            groups.append(cur)
            cur = []
        cur.append(s)
    if cur:
        groups.append(cur)
    if len(groups) > 1 and groups[0][0]["th"] + 180.0 - groups[-1][-1]["th"] <= FIX["angle_group_deg"]:
        for s in groups[-1]:
            s["th"] -= 180.0
        groups[0] = groups.pop() + groups[0]
    for g in groups:
        th = float(np.average([s["th"] for s in g], weights=[s["L"] for s in g]))
        u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        n = np.array([-u[1], u[0]])
        g = sorted(g, key=lambda s: float(n @ s["mid"]))
        cl, cc = [], [g[0]]
        for s in g[1:]:
            if float(n @ s["mid"]) - float(n @ cc[-1]["mid"]) > FIX["merge_off_m"]:
                cl.append(cc)
                cc = []
            cc.append(s)
        cl.append(cc)
        for c in cl:
            offs = np.array([float(n @ s["mid"]) for s in c])
            wts = np.array([s["n_pts"] for s in c], float)
            k = np.argsort(offs)
            cw = np.cumsum(wts[k])
            o = float(offs[k][np.searchsorted(cw, cw[-1] / 2.0)])
            iv = sorted([float(u @ s["mid"]) - s["L"] / 2, float(u @ s["mid"]) + s["L"] / 2] for s in c)
            merged = [iv[0]]
            for x in iv[1:]:
                if x[0] <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], x[1])
                else:
                    merged.append(x)
            out.append({"th": th % 180.0, "u": u.tolist(), "n": n.tolist(), "o": o, "iv": merged,
                        "ev_len": float(sum(b - a for a, b in merged)), "snapped": bool(c[0]["snapped"]),
                        "srcs": sorted({s["src"] for s in c}), "members": [[s["src"], s["i"]] for s in c]})
    return out


def line_pt(L, t):
    return np.array(L["n"]) * L["o"] + np.array(L["u"]) * t


def drop_glazing(lines, cams_xy):
    """A glass-mask line (step 2, srcs == ['mask'] only) that lies BEHIND a parallel
    depth wall line (on the side away from the cameras) with all of its evidence inside that depth line's wall extent = the
    glazing of an opening seen through that wall (glass door / window set back in the wall), not a wall of the room ->
    removed from the lines, so the polygon (step 4) closes on the depth wall; its rays still pass the wall plane, so step 5
    (and s17) see the opening there. Values = existing ones only: parallel = FIX angle_group_deg (step 3 grouping), wall
    extent = evidence +- FIX gap_close_m (= the step-4 barrier), depth line used by step 4 = ev_len >= FIX line_min_m;
    camera side = majority sign over all camera positions. Glass on the camera side of a depth wall (an interior glass
    partition in front of it) is kept. Reason: with a predicted depth map (no confidence map) the glass behind a wall can
    reach the band and the polygon then closes on it, outside the real wall.

    POST-HOC (written after one development room): the same holds
    for a depth-only line (srcs == ['depth']; lines with a glass-mask member stay, as above) that lies behind a nearly
    complete depth wall line D by at most one wall thickness plus
    the gap tolerance (FIX merge_off_m + gap_close_m) and whose evidence outside D's extent +- gap_close_m is shorter than
    FIX line_min_m (a remainder step 4 would not use as a line by itself): a depth sheet behind the wall (predicted depth can put
    one 0.3-0.4 m behind a wall; true depth has none), not a room boundary. Such an inner line D is extended
    to a corner: per outer end, the nearest crossing step-4 line (angle > FIX snap_deg) whose intersection lies beyond the
    end by at most gap_close_m and inside that line's evidence +- gap_close_m. Reason: the real wall line can end
    0.5-0.7 m short of a corner in some RANSAC seeds, the flood passes
    the short end and the polygon closes on the sheet; the real line becomes an extra interior wall."""
    depth = [D for D in lines if "depth" in D["srcs"] and D["ev_len"] >= FIX["line_min_m"]]
    ext = FIX["gap_close_m"]
    keep, inner = [], []
    for M in lines:
        hit = None
        for D in depth:
            if D is M or abs(((M["th"] - D["th"] + 90.0) % 180.0) - 90.0) > FIX["angle_group_deg"]:
                continue
            n, u = np.array(D["n"]), np.array(D["u"])
            room = np.sign(np.median(cams_xy @ n - D["o"]))
            ends = [(line_pt(M, a), line_pt(M, b)) for a, b in M["iv"]]
            side = np.sign(float(n @ ((ends[0][0] + ends[0][1]) / 2.0)) - D["o"])
            if room == 0 or side != -room:
                continue
            if M["srcs"] == ["mask"]:
                if all(any(lo - ext <= min(u @ p, u @ q) and max(u @ p, u @ q) <= hi + ext for lo, hi in D["iv"])
                       for p, q in ends):
                    hit = D
                    break
                continue
            if M["srcs"] != ["depth"]:
                continue
            behind = max(abs(float(n @ p) - D["o"]) for pq in ends for p in pq)
            if behind > FIX["merge_off_m"] + ext:
                continue
            rest = 0.0   # length of M's evidence outside D's extent +- ext
            for p, q in ends:
                a, b = sorted((float(u @ p), float(u @ q)))
                cov = sum(max(0.0, min(b, hi + ext) - max(a, lo - ext)) for lo, hi in D["iv"])
                rest += (b - a) - cov
            if rest < FIX["line_min_m"]:
                hit = D
                inner.append(D)
                break
        if hit is None:
            keep.append(M)
        else:
            print(f"{'glazing' if M['srcs'] == ['mask'] else 'behind-wall'} line o {M['o']:.3f} th {M['th']:.1f} "
                  f"iv {np.round(M['iv'], 2).tolist()} behind depth line o {hit['o']:.3f} -> not a wall line", flush=True)
    use = [C for C in keep if C["ev_len"] >= FIX["line_min_m"]]
    for D in {id(D): D for D in inner}.values():
        if not any(D is K for K in keep):
            continue
        nD, uD = np.array(D["n"]), np.array(D["u"])
        lo, hi = D["iv"][0][0], D["iv"][-1][1]
        best = {0: None, 1: None}
        for C in use:
            if abs(((C["th"] - D["th"] + 90.0) % 180.0) - 90.0) <= FIX["snap_deg"]:
                continue
            nC, uC = np.array(C["n"]), np.array(C["u"])
            t = (C["o"] - D["o"] * float(nC @ nD)) / float(nC @ uD)
            tc = float(uC @ line_pt(D, t))
            if not any(a - ext <= tc <= b + ext for a, b in C["iv"]):
                continue
            for k, gap in ((0, lo - t), (1, t - hi)):
                if 0.0 < gap <= ext and (best[k] is None or gap < best[k][0]):
                    best[k] = (gap, t, C["o"])
        for k, v in best.items():
            if v is not None:
                if k == 0:
                    D["iv"][0][0] = v[1]
                else:
                    D["iv"][-1][1] = v[1]
                print(f"inner line o {D['o']:.3f} end {'lo' if k == 0 else 'hi'} extended {v[0]:.3f} m to the corner with "
                      f"line o {v[2]:.3f}", flush=True)
        D["ev_len"] = float(sum(b - a for a, b in D["iv"]))
    return keep


# ---------------------------------------------------------------- 4 polygon by face labelling
class Grid:
    def __init__(self, xy_min, xy_max, g):
        self.g = g
        self.x0, self.y0 = xy_min
        self.W = int(math.ceil((xy_max[0] - xy_min[0]) / g)) + 1
        self.H = int(math.ceil((xy_max[1] - xy_min[1]) / g)) + 1

    def cell(self, P):
        P = np.atleast_2d(P)
        return (np.floor((P[:, 0] - self.x0) / self.g).astype(int), np.floor((P[:, 1] - self.y0) / self.g).astype(int))

    def px(self, p):
        c, r = self.cell(p)
        return int(c[0]), int(r[0])

    def world(self, cr):
        cr = np.asarray(cr, float)
        return np.c_[self.x0 + (cr[:, 0] + 0.5) * self.g, self.y0 + (cr[:, 1] + 0.5) * self.g]


def polygon_rooms(lines, cloud_xy, cams_xy, fz, cz):
    import cv2
    g = FIX["grid_m"]
    lo = np.minimum(cloud_xy.min(0), cams_xy.min(0)) - 0.5
    hi = np.maximum(cloud_xy.max(0), cams_xy.max(0)) + 0.5
    G = Grid(lo, hi, g)
    obs = np.zeros((G.H, G.W), np.uint8)
    c, r = G.cell(cloud_xy)
    obs[r, c] = 1
    k = 2 * int(round(FIX["obs_close_m"] / g)) + 1
    obs = cv2.morphologyEx(obs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    use = [L for L in lines if L["ev_len"] >= FIX["line_min_m"]]
    bar = np.zeros_like(obs)
    allines = np.zeros_like(obs)
    big = 2.0 * (G.W + G.H) * g
    for L in use:
        for a, b in L["iv"]:
            cv2.line(bar, G.px(line_pt(L, a - FIX["gap_close_m"])), G.px(line_pt(L, b + FIX["gap_close_m"])), 1, 1,
                     cv2.LINE_8)
        ok, p1, p2 = cv2.clipLine((0, 0, G.W, G.H), G.px(line_pt(L, -big)), G.px(line_pt(L, big)))
        if ok:
            cv2.line(allines, p1, p2, 1, 1, cv2.LINE_8)
    free = ((obs == 1) & (bar == 0)).astype(np.uint8)
    nl, lab = cv2.connectedComponents(free, connectivity=4)
    cc, cr_ = G.cell(cams_xy)
    seeds = set(int(x) for x in lab[cr_, cc] if x > 0)
    reach = np.isin(lab, list(seeds)) if seeds else np.zeros_like(free, bool)
    nf, faces = cv2.connectedComponents((allines == 0).astype(np.uint8), connectivity=4)
    area = np.bincount(faces.ravel(), minlength=nf)
    inr = np.bincount(faces.ravel(), weights=reach.ravel().astype(float), minlength=nf)
    room_face = (inr / np.maximum(area, 1)) >= FIX["face_room_share"]
    room_face[0] = False                                  # label 0 = the line pixels themselves
    room = room_face[faces].astype(np.uint8)
    room = cv2.morphologyEx(room, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    room = ((cv2.dilate(room, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) == 1) &
            ((room == 1) | (allines == 1))).astype(np.uint8)   # boundary onto the wall line pixels
    ncomp, comp, stats, _ = cv2.connectedComponentsWithStats(room, connectivity=8)
    min_cells = FIX["min_room_m2"] / (g * g)
    keep = np.zeros_like(room)
    dropped = []
    for i in range(1, ncomp):
        if stats[i, cv2.CC_STAT_AREA] >= min_cells:
            keep[comp == i] = 1
        else:
            dropped.append(round(float(stats[i, cv2.CC_STAT_AREA] * g * g), 3))
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for ct in cnts:
        ap = cv2.approxPolyDP(ct, FIX["poly_eps_m"] / g, True)[:, 0, :]
        P = G.world(ap)
        P = clean_poly(P)
        if len(P) >= 3 and abs(poly_area(P)) >= FIX["min_room_m2"]:
            if poly_area(P) < 0:
                P = P[::-1]
            polys.append(P)
    info = {"grid": [G.W, G.H], "n_lines_used": len(use), "n_faces": int(nf - 1), "n_room_faces": int(room_face.sum()),
            "cams_total": int(len(cams_xy)), "cams_seeding": int(sum(1 for x in lab[cr_, cc] if x > 0)),
            "reach_m2": round(float(reach.sum() * g * g), 2), "dropped_small_rooms_m2": dropped}
    return polys, keep.astype(bool), G, info, {"obs": obs, "bar": bar, "reach": reach}


def cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clean_poly(P):
    P = [np.asarray(p, float) for p in P]
    changed = True
    while changed and len(P) > 3:
        changed = False
        n = len(P)
        for i in range(n):   # drop near-collinear vertex
            a, b, c = P[i - 1], P[i], P[(i + 1) % n]
            d1, d2 = b - a, c - b
            if np.linalg.norm(d1) < 1e-9 or np.linalg.norm(d2) < 1e-9:
                P.pop(i)
                changed = True
                break
            ang = math.degrees(math.acos(np.clip(d1 @ d2 / np.linalg.norm(d1) / np.linalg.norm(d2), -1, 1)))
            if ang < FIX["snap_deg"]:
                P.pop(i)
                changed = True
                break
        if changed:
            continue
        el = [np.linalg.norm(P[(i + 1) % len(P)] - P[i]) for i in range(len(P))]
        i = int(np.argmin(el))
        if el[i] < FIX["min_edge_m"]:   # collapse the shortest edge to its midpoint
            j = (i + 1) % len(P)
            m = (P[i] + P[j]) / 2
            P[i] = m
            P.pop(j)
            changed = True
    return np.array(P)


def seg_dist(Q, A, B):
    """distance of points Q (N,2) to segments A->B (M,2) -> (N,M)."""
    d = B - A
    l2 = np.maximum((d * d).sum(1), 1e-12)
    t = np.clip(((Q[:, None, :] - A[None]) * d[None]).sum(2) / l2[None], 0, 1)
    P = A[None] + t[..., None] * d[None]
    return np.linalg.norm(Q[:, None, :] - P, axis=2)


def samples(a, b, step):
    L = float(np.linalg.norm(b - a))
    n = max(int(math.ceil(L / step)), 1)
    t = (np.arange(n) + 0.5) / n
    return a[None] + t[:, None] * (b - a)[None]


def walls_from(polys, lines, room, G):
    import cv2
    ev = []   # evidence segments with direction
    for L in lines:
        for a, b in L["iv"]:
            ev.append((line_pt(L, a), line_pt(L, b), L["th"]))
    EA = np.array([e[0] for e in ev]) if ev else np.zeros((0, 2))
    EB = np.array([e[1] for e in ev]) if ev else np.zeros((0, 2))
    ETH = np.array([e[2] for e in ev]) if ev else np.zeros(0)
    walls = []
    for pi, P in enumerate(polys):
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            th = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
            Q = samples(a, b, FIX["eval_step_m"])
            sup = 0.0
            if len(EA):
                dth = np.abs(((ETH - th) + 90.0) % 180.0 - 90.0)
                par = dth <= FIX["snap_deg"]
                if par.any():
                    sup = float((seg_dist(Q, EA[par], EB[par]).min(1) <= FIX["support_tol_m"]).mean())
            walls.append({"poly": pi, "a": a.tolist(), "b": b.tolist(), "len": float(np.linalg.norm(b - a)),
                          "support": round(sup, 3), "kind": "supported" if sup >= FIX["support_share"] else "closing"})
    dist = cv2.distanceTransform(room.astype(np.uint8), cv2.DIST_L2, 5) * G.g
    interior = []
    for L in lines:
        for a, b in L["iv"]:
            if b - a < FIX["interior_min_m"]:
                continue
            A, B = line_pt(L, a), line_pt(L, b)
            Q = samples(A, B, FIX["eval_step_m"])
            c, r = G.cell(Q)
            ok = (c >= 0) & (c < G.W) & (r >= 0) & (r < G.H)
            dd = np.zeros(len(Q))
            dd[ok] = dist[r[ok], c[ok]]
            if (dd >= FIX["interior_margin_m"]).mean() >= 0.8:
                interior.append({"a": A.tolist(), "b": B.tolist(), "len": float(b - a), "srcs": L["srcs"]})
    return walls, interior


# ---------------------------------------------------------------- 5 openings by ray pass-through
def set_a_labels(scene):
    """frame -> (mask id image, label per id: 0 none, 1 'partition', 2 'door', 3 other glass). Mask/phrase pairing
    as s13_glass.lift_mask_points."""
    from PIL import Image
    Gd = G13.GSAM_ROOT / scene
    meta = json.loads((Gd / "scannet" / "mc_adapter_meta.json").read_text())
    n2s = meta["new_to_src"]
    dets = json.loads((Gd / "gsam" / "reconcile" / "detections_full.json").read_text())
    byf = defaultdict(list)
    for x in dets:
        if x["mask_px"] >= 400:
            byf[x["frame"]].append(x)
    out = {}
    for new, src in enumerate(n2s):
        phr = ["-"] + [x["phrase"] for x in sorted(byf[src], key=lambda x: x["conf"])]
        lab = np.zeros(len(phr), np.int8)
        for k in range(1, len(phr)):
            p = phr[k]
            if set(p.split()) & G13.FURN_TOKENS:
                continue
            lab[k] = 1 if "partition" in p else 2 if "door" in p else 3 if "glass" in p.split() else 0
        out[src] = (Gd / "scannet" / "output" / "mask_gsam" / f"{new}.png", lab)
    return out


def ray_grids(walls, fz, cz, labels):
    from PIL import Image
    cm = FIX["open_cell_m"]
    nzc = int(math.ceil((cz - fz) / cm))
    W = []
    for w in walls:
        a, b = np.array(w["a"]), np.array(w["b"])
        u = (b - a) / w["len"]
        n = np.array([-u[1], u[0]])
        nu = int(math.ceil(w["len"] / cm))
        W.append({"a": a, "u": u, "n": n, "o": float(n @ a), "L": w["len"], "nu": nu,
                  "pass": np.zeros((nu, nzc)), "hit": np.zeros((nu, nzc)), "passA": np.zeros((nu, nzc)),
                  "lab": np.zeros((4, nu, nzc))})
    for fid in range(T.N_FRAMES):
        X, uv = T.unproject(fid, conf_min=FIX["conf_min"], stride=FIX["depth_stride"])
        O = (T.C4 @ T.c2w_arkit(T.frame_json(fid)))[:3, 3]
        lab = None
        if fid in labels:
            pth, lt = labels[fid]
            Pm = np.array(Image.open(pth))
            ui = np.clip(np.round(uv[:, 0]).astype(int), 0, T.PHOTO_WH[0] - 1)   # scan photo size
            vi = np.clip(np.round(uv[:, 1]).astype(int), 0, T.PHOTO_WH[1] - 1)
            lab = lt[Pm[vi, ui]]
        D = X - O
        R = np.linalg.norm(D, axis=1)
        for w in W:
            den = D[:, :2] @ w["n"]
            ok = np.abs(den) > 1e-6
            s = np.full(len(X), -1.0)            # -1 = ray parallel to the wall (never counted)
            s[ok] = (w["o"] - O[:2] @ w["n"]) / den[ok]
            beyond = (1.0 - s) * R
            Q = O[None] + s[:, None] * D
            uq = (Q[:, :2] - w["a"]) @ w["u"]
            zq = Q[:, 2]
            inr = ok & (s > 0) & (uq >= 0) & (uq < w["L"]) & (zq > fz) & (zq < cz)
            ps = inr & (beyond > FIX["open_tol_m"])
            ht = inr & (np.abs(beyond) <= FIX["open_tol_m"])
            for m, key in ((ps, "pass"), (ht, "hit")):
                if m.any():
                    iu = np.minimum((uq[m] / cm).astype(int), w["nu"] - 1)
                    iz = np.minimum(((zq[m] - fz) / cm).astype(int), nzc - 1)
                    np.add.at(w[key], (iu, iz), 1)
                    if key == "pass" and lab is not None:
                        np.add.at(w["passA"], (iu, iz), 1)
                        np.add.at(w["lab"], (lab[m], iu, iz), 1)
    return W


def openings(walls, W, fz, p):
    import cv2
    cm = FIX["open_cell_m"]
    res, glass, open_sides = [], [], []
    for wi, (w, g) in enumerate(zip(walls, W)):
        tot = g["pass"] + g["hit"]
        op = ((tot >= FIX["open_min_rays"]) & (g["pass"] >= p * np.maximum(tot, 1))).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
        for k in range(1, n):
            # grid rows = along-wall cells (u), columns = height cells (z); cv2 stats: x/width = columns, y/height = rows
            iu0, iun = int(st[k, cv2.CC_STAT_TOP]), int(st[k, cv2.CC_STAT_HEIGHT])
            iz0, izn = int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_WIDTH])
            wid, hei = iun * cm, izn * cm
            if wid < FIX["open_min_size_m"] or hei < FIX["open_min_size_m"]:
                continue
            m = lab == k
            pa = float(g["passA"][m].sum())
            sh = (g["lab"][:, m].sum(1) / pa) if pa > 0 else np.zeros(4)
            bottom, top = iz0 * cm, (iz0 + izn) * cm
            rec = {"wall": wi, "u": [iu0 * cm, (iu0 + iun) * cm], "z": [fz + bottom, fz + top], "width": wid,
                   "height": hei, "cells": int(m.sum()), "pass_rays": int(g["pass"][m].sum()),
                   "pass_rays_setA": int(pa), "share_partition": round(float(sh[1]), 3),
                   "share_door_mask": round(float(sh[2]), 3), "share_other_glass": round(float(sh[3]), 3)}
            a, u = np.array(w["a"]), np.array(w["b"]) - np.array(w["a"])
            u = u / np.linalg.norm(u)
            rec["center_xy"] = (a + u * (rec["u"][0] + rec["u"][1]) / 2).tolist()
            rec["seg_xy"] = [(a + u * rec["u"][0]).tolist(), (a + u * rec["u"][1]).tolist()]
            if w["kind"] == "closing" and wid >= FIX["open_side_share"] * w["len"]:
                rec["type"] = "open_side"
                open_sides.append(rec)
            elif sh[1] >= FIX["label_share"]:
                rec["type"] = "glass_wall"
                glass.append(rec)
            else:
                if sh[2] >= FIX["label_share"]:
                    rec["type"], rec["why"] = "Door", "door mask"
                elif bottom <= FIX["door_bottom_m"] and hei >= FIX["door_min_h_m"]:
                    rec["type"], rec["why"] = "Door", "reaches floor"
                else:
                    rec["type"], rec["why"] = "Window", "geometry"
                res.append(rec)
    return res, glass, open_sides


# ---------------------------------------------------------------- RoomPlan (comparison only)
def roomplan(sd: Path):
    Wp = pickle.load(open(sd / "walls.pkl", "rb"))
    Hp = pickle.load(open(sd / "wall_holes.pkl", "rb"))
    Fp = pickle.load(open(sd / "floor.pkl", "rb"))
    walls, rp_open = [], []
    for w in Wp:
        p = w["pose"]
        Tm, L = np.asarray(p["transform"], float), float(p["bbox"][0])
        a = C_ZUP @ (np.array([-L / 2, 0, 0, 1.0]) @ Tm)[:3]
        b = C_ZUP @ (np.array([L / 2, 0, 0, 1.0]) @ Tm)[:3]
        stem = Path(w["file"]).stem
        rec = {"name": stem, "a": a[:2].tolist(), "b": b[:2].tolist(), "len": L, "height": float(p["bbox"][1]),
               "zc": float(a[2])}
        if stem.startswith("Opening"):
            rp_open.append({"name": stem, "type": "Opening", "center_xy": ((a[:2] + b[:2]) / 2).tolist(),
                            "seg_xy": [a[:2].tolist(), b[:2].tolist()],
                            "width": L, "z": [float(a[2] - p["bbox"][1] / 2), float(a[2] + p["bbox"][1] / 2)]})
        else:
            walls.append(rec)
    seen = set()
    for k, v in Hp.items():
        if not v:
            continue
        for nm, ty, bp in zip(v["name"], v["type"], v["bbox_points"]):
            X = np.asarray(bp, float) @ C_ZUP.T
            key = tuple(np.round(X, 3).ravel())
            if key in seen:      # one opening listed twice
                continue
            seen.add(key)
            dxy = np.linalg.norm(X[:, None, :2] - X[None, :, :2], axis=2)
            i0, i1 = np.unravel_index(int(np.argmax(dxy)), dxy.shape)
            rp_open.append({"name": nm, "type": ty, "center_xy": X[:, :2].mean(0).tolist(),
                            "seg_xy": [X[i0, :2].tolist(), X[i1, :2].tolist()],
                            "z": [float(X[:, 2].min()), float(X[:, 2].max())],
                            "width": float(np.ptp(X[:, :2], axis=0).max())})
    # floor polygon = boundary of the floor mesh (degenerate / duplicate triangles removed)
    pts = (np.c_[np.asarray(Fp["points"], float), np.ones(len(Fp["points"]))] @ np.asarray(Fp["transform"]))[:, :3]
    pts = pts @ C_ZUP.T
    key = {}
    vid = []
    for q in np.round(pts[:, :2], 4):
        vid.append(key.setdefault(tuple(q), len(key)))
    V = np.array(list(key.keys()))
    tris = set()
    for t in np.asarray(Fp["faces"], int).reshape(-1, 3):
        a, b, c = (vid[i] for i in t)
        if len({a, b, c}) < 3:
            continue
        ar = abs(cross2(V[b] - V[a], V[c] - V[a]))
        if ar > 1e-6:
            tris.add(tuple(sorted((a, b, c))))
    ecount = defaultdict(int)
    for a, b, c in tris:
        for e in ((a, b), (b, c), (a, c)):
            ecount[tuple(sorted(e))] += 1
    bnd = [e for e, n in ecount.items() if n == 1]
    adj = defaultdict(list)
    for a, b in bnd:
        adj[a].append(b)
        adj[b].append(a)
    if not bnd or any(len(v) != 2 for v in adj.values()):
        raise ValueError(f"RoomPlan floor boundary not a simple loop ({len(bnd)} edges)")
    loop = [bnd[0][0]]
    prev = None
    while True:
        nx = [x for x in adj[loop[-1]] if x != prev]
        prev = loop[-1]
        if nx[0] == loop[0]:
            break
        loop.append(nx[0])
    P = V[loop]
    if poly_area(P) < 0:
        P = P[::-1]
    return {"walls": walls, "openings": rp_open, "floor_poly": P, "floor_z": float(pts[:, 2].mean()),
            "wall_height": float(np.median([w["height"] for w in walls]))}


def perimeter(P):
    return float(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).sum())


def raster_poly(P, G):
    import cv2
    m = np.zeros((G.H, G.W), np.uint8)
    c, r = G.cell(P)
    cv2.fillPoly(m, [np.c_[c, r].astype(np.int32)], 1)
    return m.astype(bool)


def evaluate(st, rp, G):
    our = [(np.array(w["a"]), np.array(w["b"])) for w in st["walls"]] + \
          [(np.array(w["a"]), np.array(w["b"])) for w in st["interior"]]
    OA = np.array([a for a, _ in our])
    OB = np.array([b for _, b in our])
    RA = np.array([w["a"] for w in rp["walls"]])
    RB = np.array([w["b"] for w in rp["walls"]])
    step = FIX["eval_step_m"]
    per_rp, all_rp = [], []
    for w in rp["walls"]:
        Q = samples(np.array(w["a"]), np.array(w["b"]), step)
        d = seg_dist(Q, OA, OB).min(1)
        all_rp.append(d)
        far = d > FIX["disagree_m"]
        per_rp.append({"name": w["name"], "len": round(w["len"], 2), "median_cm": round(float(np.median(d)) * 100, 1),
                       "far_len_m": round(float(far.sum() * step * w["len"] / max(len(Q) * step, 1e-9)), 2),
                       "far_mid_xy": Q[far][len(Q[far]) // 2].tolist() if far.any() else None})
    per_our, all_our = [], []
    for i, w in enumerate(st["walls"]):
        Q = samples(np.array(w["a"]), np.array(w["b"]), step)
        d = seg_dist(Q, RA, RB).min(1)
        all_our.append(d)
        far = d > FIX["disagree_m"]
        per_our.append({"i": i, "kind": w["kind"], "len": round(w["len"], 2),
                        "median_cm": round(float(np.median(d)) * 100, 1),
                        "far_len_m": round(float(far.sum() / len(Q) * w["len"]), 2),
                        "far_mid_xy": Q[far][len(Q[far]) // 2].tolist() if far.any() else None})
    d_rp = np.concatenate(all_rp)
    d_our = np.concatenate(all_our) if all_our else np.zeros(0)
    a_our = float(sum(poly_area(np.array(P)) for P in st["polys"]))
    p_our = float(sum(perimeter(np.array(P)) for P in st["polys"]))
    a_rp, p_rp = poly_area(rp["floor_poly"]), perimeter(rp["floor_poly"])
    m_rp = raster_poly(rp["floor_poly"], G)
    m_our = np.zeros_like(m_rp)
    for P in st["polys"]:
        m_our |= raster_poly(np.array(P), G)
    iou = float((m_rp & m_our).sum() / max((m_rp | m_our).sum(), 1))
    # openings (top view): an RoomPlan opening is 'found' when >= 50 % of its width lies within match_open_m of one of
    # our opening / glass-wall spans with overlapping height; ours is 'also in RoomPlan' the same way the other direction.
    # Glass spans included because RoomPlan labels glass partitions 'Window'. Types reported, not required to agree.
    ours = [o for o in st["openings"]] + [o for o in st["glass"]]

    def cover(A, B):
        """share of A's width near any B span (z overlap required) + the B types touched."""
        Q = samples(np.array(A["seg_xy"][0]), np.array(A["seg_xy"][1]), FIX["eval_step_m"])
        Bz = [b for b in B if min(A["z"][1], b["z"][1]) > max(A["z"][0], b["z"][0])]
        if not Bz:
            return 0.0, []
        d = seg_dist(Q, np.array([b["seg_xy"][0] for b in Bz]), np.array([b["seg_xy"][1] for b in Bz]))
        near = d <= FIX["match_open_m"]
        return float(near.any(1).mean()), sorted({Bz[j]["type"] for j in np.where(near.any(0))[0]})
    pairs = []
    for r in rp["openings"]:
        c, ty = cover(r, ours)
        pairs.append({"rp": r["name"], "type_rp": r["type"], "width_m": round(r["width"], 2), "covered": round(c, 2),
                      "found": c >= 0.5, "types_ours": ty})
    our_in_rp = [cover(o, rp["openings"])[0] >= 0.5 for o in ours]

    def cnt(L, t):
        return sum(1 for o in L if o["type"] == t)
    return {"rp_n_walls": len(rp["walls"]), "our_n_walls": len(st["walls"]),
            "our_n_supported": sum(1 for w in st["walls"] if w["kind"] == "supported"),
            "our_n_closing": sum(1 for w in st["walls"] if w["kind"] == "closing"),
            "our_n_interior": len(st["interior"]), "our_n_rooms": len(st["polys"]),
            "rp_to_our_median_cm": round(float(np.median(d_rp)) * 100, 1),
            "rp_to_our_p90_cm": round(float(np.percentile(d_rp, 90)) * 100, 1),
            "our_to_rp_median_cm": round(float(np.median(d_our)) * 100, 1) if len(d_our) else None,
            "our_to_rp_p90_cm": round(float(np.percentile(d_our, 90)) * 100, 1) if len(d_our) else None,
            "area_rp_m2": round(a_rp, 2), "area_our_m2": round(a_our, 2),
            "area_err_pct": round(100 * (a_our - a_rp) / a_rp, 1),
            "perim_rp_m": round(p_rp, 2), "perim_our_m": round(p_our, 2),
            "perim_err_pct": round(100 * (p_our - p_rp) / p_rp, 1), "footprint_iou": round(iou, 3),
            "floor_z_diff_cm": round(100 * (st["floor_z"] - rp["floor_z"]), 1),
            "height_rp_m": round(rp["wall_height"], 2), "height_our_m": round(st["ceiling_z"] - st["floor_z"], 2),
            "rp_open": {t: cnt(rp["openings"], t) for t in ("Door", "Window", "Opening")},
            "our_open": {"Door": cnt(ours, "Door"), "Window": cnt(ours, "Window"), "glass_wall": cnt(ours, "glass_wall"),
                         "open_side": len(st["open_sides"])},
            "rp_open_found": sum(p["found"] for p in pairs),
            "our_open_not_in_rp": {t: sum(1 for o, k in zip(ours, our_in_rp) if o["type"] == t and not k)
                                   for t in ("Door", "Window", "glass_wall")},
            "open_pairs": pairs, "per_rp_wall": per_rp, "per_our_wall": per_our}


# ---------------------------------------------------------------- LR-A format (written only)
def to_ark(p_zup):
    p = np.asarray(p_zup, float)
    return np.array([p[0], p[2], -p[1]])


def ear_clip(P):
    idx = list(range(len(P)))
    tris = []

    def inside(p, a, b, c):
        d1 = cross2(b - a, p - a)
        d2 = cross2(c - b, p - b)
        d3 = cross2(a - c, p - c)
        return d1 >= 0 and d2 >= 0 and d3 >= 0
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = P[i0], P[i1], P[i2]
            if cross2(b - a, c - b) <= 0:
                continue
            if any(inside(P[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append([i0, i1, i2])
            idx.pop(k)
            break
        else:
            raise ValueError("ear clipping failed (polygon not simple)")
    tris.append(idx)
    return tris


def lra_format(st, scene, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fz, cz = st["floor_z"], st["ceiling_z"]
    H = cz - fz
    walls_pkl, holes_pkl = [], {}
    for i, w in enumerate(st["walls"]):
        a, b = np.array(w["a"]), np.array(w["b"])
        L = float(np.linalg.norm(b - a))
        A, B = to_ark([*a, fz]), to_ark([*b, fz])
        ex = (B - A) / L
        ey = np.array([0.0, 1.0, 0.0])
        ez = np.cross(ex, ey)
        pos = (A + B) / 2 + ey * H / 2
        Tm = np.eye(4)
        Tm[0, :3], Tm[1, :3], Tm[2, :3], Tm[3, :3] = ex, ey, ez, pos
        hx, hy, hz = L / 2, H / 2, 5e-5
        pts = np.array([[sx * hx, sy * hy, sz * hz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
        f = f"./.processed_usdz/{scene}/assets/Parametric/Walls/Wall{i}/Wall{i}.usda"   # key only, no file behind it
        walls_pkl.append({"file": f, "pose": {"position": pos, "rotation": np.array(
            [0.0, math.degrees(math.atan2(-ex[2], ex[0])), 0.0]), "bbox": np.array([L, H, 1e-4]), "transform": Tm,
            "points": pts, "faces": [], "normals": np.zeros((8, 3))}})
        recs = [o for o in st["openings"] if o["wall"] == i]
        if recs:
            names, types, dims, bps = [], [], [], []
            for k, o in enumerate(recs):
                x0, x1 = o["u"][0] - L / 2, o["u"][1] - L / 2
                y0, y1 = o["z"][0] - (fz + H / 2), o["z"][1] - (fz + H / 2)
                loc = [[x, y, z] for z in (-0.05, 0.05) for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                world = (np.c_[np.array(loc), np.ones(8)] @ Tm)[:, :3]   # row-vector convention (extract_scene.py:276)
                names.append(f"Wall{i}_{o['type']}_{k}")
                types.append(o["type"])
                dims.append([[float(x0), float(y0)], [float(x1), float(y1)]])
                bps.append(world.tolist())
            holes_pkl[f] = {"name": names, "type": types, "dimension": dims, "bbox_points": bps}
        else:
            holes_pkl[f] = []
    P = np.array(st["polys"][int(np.argmax([abs(poly_area(np.array(p))) for p in st["polys"]]))])
    Pa = np.array([to_ark([*p, fz]) for p in P])
    pos = Pa.mean(0)
    Tm = np.eye(4)
    Tm[3, :3] = pos
    tris = ear_clip(P)
    floor = {"position": pos, "rotation": np.zeros(3), "bbox": np.array([np.ptp(Pa[:, 0]), np.ptp(Pa[:, 2]), 0.0]),
             "transform": Tm, "points": Pa - pos, "faces": [int(x) for t in tris for x in t],
             "normals": np.tile([0.0, 1.0, 0.0], (len(Pa), 1)),
             "_note": "largest room polygon only; top face, fan of ear-clipped triangles"}
    pickle.dump(walls_pkl, open(out / "walls.pkl", "wb"))
    pickle.dump(holes_pkl, open(out / "wall_holes.pkl", "wb"))
    pickle.dump(floor, open(out / "floor.pkl", "wb"))
    # round trip: same wall end points back (z-up) and floor polygon area unchanged
    back = []
    for w in pickle.load(open(out / "walls.pkl", "rb")):
        p = w["pose"]
        L = float(p["bbox"][0])
        a = C_ZUP @ (np.array([-L / 2, 0, 0, 1.0]) @ p["transform"])[:3]
        back.append(a[:2])
    err = max(float(np.linalg.norm(b - np.array(w["a"]))) for b, w in zip(back, st["walls"]))
    tri_area = sum(abs(cross2(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])) / 2 for t in tris)
    return {"roundtrip_wall_start_err_m": err, "floor_tri_area_m2": round(float(tri_area), 3),
            "floor_poly_area_m2": round(abs(poly_area(P)), 3), "n_walls": len(walls_pkl),
            "n_holes": sum(len(v["type"]) for v in holes_pkl.values() if v)}


# ---------------------------------------------------------------- main
def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main():
    import open3d as o3d
    scene, in_root, glass_dir, rp_dir, out = (sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
                                              Path(sys.argv[5]))
    if out.exists() and any(out.iterdir()) and not ((out / "params.json").exists() and not (out / "results.json").exists()):
        raise SystemExit(f"refusing non-empty {out}")   # an unfinished earlier try of this step is overwritten
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("run with OMP_NUM_THREADS=1 (open3d RANSAC is not reproducible multi-threaded)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = SC.setup(scene, in_root)
    files = [HERE / "s15_room.py"] + [C1027 / n for n in ("s6_filter.py", "s13_glass.py", "s12_scene.py", "t3common.py")]
    (out / "code_md5.txt").write_text("".join(f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p}\n" for p in files))
    mw_path = glass_dir / "mask_walls_default.json"
    yaw = json.loads((in_root / "cloud" / "cloud_report.json").read_text())["room_yaw_deg"]
    fx0 = dict(F6.P["F1_structure"]["fixed"])
    (out / "params.json").write_text(json.dumps(
        {"scene": scene, "knobs": KNOBS, "fixed": FIX, "s6_fixed": fx0, "room_yaw_deg": yaw,
         "mask_walls": str(mw_path), "mask_walls_sha256": hashlib.sha256(mw_path.read_bytes()).hexdigest(),
         "roomplan_dir": str(rp_dir), "n_frames": cfg["n_frames"], "argv": sys.argv}, indent=1))
    MW = json.loads(mw_path.read_text())["walls"]
    rp = roomplan(rp_dir)
    pc = o3d.io.read_point_cloud(str(in_root / "cloud" / "cloud_zup.ply")).voxel_down_sample(fx0["voxel_m"])
    Xc = np.asarray(pc.points)
    cams = np.array([(T.C4 @ T.c2w_arkit(T.frame_json(f)))[:3, 3] for f in range(T.N_FRAMES)])
    labels = set_a_labels(scene)
    print(scene, "frames", T.N_FRAMES, "setA", len(labels), "cloud", len(Xc), f"{time.time() - t0:.0f}s", flush=True)
    results = {"scene": scene, "variants": {}, "roomplan": jsonable({k: rp[k] for k in ("walls", "openings")}),
               "roomplan_floor_poly": rp["floor_poly"].tolist()}
    reg_ref = glass_dir / "structure_planes_depth.json"
    for hv in [KNOBS["h_band_m"]["default"]] + KNOBS["h_band_m"]["sens"]:
        fx = dict(fx0, struct_height_m=hv)
        S = F6.structure_planes(fx)
        if hv == 2.0:
            # s6 RANSAC (open3d segment_plane) is not reproducible with several OpenMP threads;
            # this script runs single-threaded and checks a second call gives the same planes.
            # Equality with the multi-threaded glass run (s13) is recorded, not required.
            again = F6.structure_planes(fx)
            if json.loads(json.dumps(S)) != json.loads(json.dumps(again)):
                raise SystemExit("structure_planes not reproducible within one process")
            results["depth_walls_reproducible_2_calls"] = True
            results["depth_walls_equal_s13_multithread_run"] = json.loads(json.dumps(S)) == json.loads(reg_ref.read_text())
        fz = S["floor_z"]
        cz = float(np.median(S["ceiling_z"])) if S["ceiling_z"] else float("nan")
        if not math.isfinite(cz):
            raise SystemExit(f"{scene} h={hv}: no ceiling points")
        segs = evidence(S, MW, hv)
        lines = drop_glazing(lines_from(segs, yaw), cams[:, :2])
        sel = (Xc[:, 2] >= fz - 0.1) & (Xc[:, 2] <= cz + 0.1)
        polys, room, G, pinfo, rasters = polygon_rooms(lines, Xc[sel, :2], cams[:, :2], fz, cz)
        if hv == KNOBS["h_band_m"]["default"] and not len(polys):
            raise SystemExit(f"{scene}: the walls found in the scan do not close into a room outline ({len(lines)} wall lines), so no "
                             "room can be built. Film the whole room: every wall up to the ceiling, with the corners in view.")
        walls, interior = walls_from(polys, lines, room, G)
        Wg = ray_grids(walls + [dict(w, kind="interior") for w in interior], fz, cz, labels)
        print(f"h={hv}: segs {len(segs)} lines {len(lines)} rooms {len(polys)} walls {len(walls)} interior "
              f"{len(interior)} {time.time() - t0:.0f}s", flush=True)
        pvals = [KNOBS["pass_share"]["default"]] + (KNOBS["pass_share"]["sens"] if hv == 2.0 else [])
        for pv in pvals:
            ops, glass, sides = openings(walls + [dict(w, kind="interior") for w in interior], Wg, fz, pv)
            vname = f"h{hv}_p{pv}"
            st = {"floor_z": fz, "ceiling_z": cz, "ceiling_cells_n": len(S["ceiling_z"]), "room_yaw_deg": yaw,
                  "n_depth_patches": len(S["walls"]), "n_mask_patches_used": sum(1 for s in segs if s["src"] == "mask"),
                  "segments": [{"src": s["src"], "i": s["i"], "a": s["a"], "b": s["b"], "snapped": s["snapped"]}
                               for s in segs],
                  "lines": lines, "polys": [P.tolist() for P in polys], "walls": walls, "interior": interior,
                  "openings": ops, "glass": glass, "open_sides": sides, "poly_info": pinfo,
                  "grid": {"x0": G.x0, "y0": G.y0, "g": G.g, "W": G.W, "H": G.H}}
            ev = evaluate(st, rp, G)
            (out / f"structure_{vname}.json").write_text(json.dumps(jsonable(st)))
            (out / f"eval_{vname}.json").write_text(json.dumps(jsonable(ev), indent=1))
            results["variants"][vname] = {k: v for k, v in ev.items() if k not in ("per_rp_wall", "per_our_wall",
                                                                                  "open_pairs")}
            if hv == 2.0 and pv == 0.5:
                np.savez_compressed(out / "rasters_default.npz", room=room, obs=rasters["obs"], bar=rasters["bar"],
                                    reach=rasters["reach"])
                results["lra_format"] = lra_format(st, scene, out / "lra_format")
    results["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(jsonable(results), indent=1))
    print(json.dumps(results["variants"], indent=0), flush=True)


if __name__ == "__main__":
    main()
