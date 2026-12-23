"""twin/measure/room_frame.py - the room frame (floor, room yaw, walls, ceiling, room box).

OWNER RULE: the room frame has one owner, stage 1 (RoomPlan-style walls / floor of the stage-1 folder, read by
pipeline/scene_init/layout/adapter.shell_from_scene_data). write_room_frame() READS that frame (stage1_room_frame); it does
not re-fit it. The plane fit below is kept only as a DIAGNOSTIC (status "diagnostic, not used"): its floor / ceiling / yaw
and their difference to stage 1 are written, nothing reads them. Its post-hoc wall rule (step 5, FULL_HEIGHT_TOL) is not
used for the room frame: it failed on a second development room. When cameras are given, the walls / openings / ceiling are
then checked and fitted against the scan's observation rays (wall_rays.apply_fit_to_room_frame).

--- plane fit (diagnostic) ---

Input = cameras.json rows (cameras.py) + their depth maps; no stage-1 box, no scene constant. Deterministic: histograms and
least squares only (no random sampling), so the same scan gives the same numbers.

Method (every threshold below is a choice, marked [arbitrary]):
1. fuse: every frame's depth (every STRIDE-th pixel) -> world points; a normal per point from the depth grid neighbours
   (cross product), turned towards its camera; pixels on a depth jump are left out.
2. floor / ceiling: points with a near-vertical normal (|n_z| >= cos HORIZ_DEG); histogram of z; peaks >= PEAK_SHARE of the
   highest bin; floor = lowest peak whose normals point up, ceiling = highest peak whose normals point down; each refined by
   least squares z = a x + b y + c on the points within REFINE_M of the peak (twice) -> height = median inlier z, tilt.
3. yaw: points with a horizontal normal (|n_z| <= sin VERT_DEG); histogram of the normal's angle modulo 90 deg; peak,
   then the circular mean (on 4 * angle) of the points within YAW_REFINE_DEG of it -> yaw in [-45, 45). Room axes = the
   world x / y axes turned by yaw (room -> world: Rz(yaw)).
4. walls: in room axes, vertical points whose normal lies within WALL_AXIS_DEG of a room axis; histogram of the
   coordinate along that axis; every peak with >= WALL_MIN_SHARE of that axis' points is a wall plane (offset = median of
   the points within REFINE_M, facing = sign of their mean normal, extent = quantiles of the other two coordinates).
   bounds = the outermost wall facing inward on each side.
5. (POST-HOC: added after seeing the empty-room render of one development room: furniture fronts - counters, a
   2.4 m cabinet - also form vertical peaks, and one of them became a room bound) a wall is "full_height" when its points
   reach within FULL_HEIGHT_TOL of the ceiling; bounds use full-height walls only; a side with no full-height inward wall is
   "open" and its bound = the POINT_EXTENT_Q quantile of the vertical points on that side (glass fronts, doorways).
   room_box = the bounds + floor .. ceiling. Floor, ceiling and yaw (steps 2-3) are unchanged by this step.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .pixels import depth_points, load_conf, load_depth

ROOM_FRAME_SCHEMA = "twin.measure.room_frame/3"   # /2: frame read from stage 1; /3: wall side from the scan
STRIDE = 2               # [arbitrary] every 2nd depth pixel in u and v
JUMP_REL = 0.05          # [arbitrary] a neighbour whose depth differs by more than 5 % is a depth jump (no normal)
HORIZ_DEG = 10.0         # [arbitrary] floor / ceiling normals within 10 deg of vertical
VERT_DEG = 10.0          # [arbitrary] wall normals within 10 deg of horizontal
Z_BIN = 0.01             # [arbitrary] 1 cm height bins
PEAK_SHARE = 0.10        # [arbitrary] a height peak needs 10 % of the highest bin
REFINE_M = 0.03          # [arbitrary] inlier band around a peak for the least-squares refit
YAW_BIN_DEG = 0.25       # [arbitrary]
YAW_REFINE_DEG = 3.0     # [arbitrary]
WALL_AXIS_DEG = 15.0     # [arbitrary]
WALL_BIN = 0.02          # [arbitrary] 2 cm bins along a room axis
WALL_MIN_SHARE = 0.02    # [arbitrary] a wall plane needs 2 % of that axis' vertical points
WALL_SEP = 0.10          # [arbitrary] two wall peaks closer than 10 cm are one plane (the larger kept)
FULL_HEIGHT_TOL = 0.25   # [arbitrary, post-hoc] a full-height wall's points reach within 25 cm of the ceiling
POINT_EXTENT_Q = 0.005   # [arbitrary, post-hoc] open side bound = 0.5 % / 99.5 % quantile of the vertical points
PARAMS = {k: v for k, v in dict(STRIDE=STRIDE, JUMP_REL=JUMP_REL, HORIZ_DEG=HORIZ_DEG, VERT_DEG=VERT_DEG, Z_BIN=Z_BIN,
                                PEAK_SHARE=PEAK_SHARE, REFINE_M=REFINE_M, YAW_BIN_DEG=YAW_BIN_DEG, YAW_REFINE_DEG=YAW_REFINE_DEG,
                                WALL_AXIS_DEG=WALL_AXIS_DEG, WALL_BIN=WALL_BIN, WALL_MIN_SHARE=WALL_MIN_SHARE,
                                WALL_SEP=WALL_SEP, FULL_HEIGHT_TOL=FULL_HEIGHT_TOL,
                                POINT_EXTENT_Q=POINT_EXTENT_Q).items()}


def frame_points_normals(cam, stride: int = STRIDE):
    """One frame -> (world points (N,3), unit normals (N,3) facing the camera) on the stride grid; jump pixels left out."""
    d = load_depth(cam)
    c = load_conf(cam)
    X, rc, _ = depth_points(cam, depth=d, conf=c, stride=1)
    h, w = d.shape
    grid = np.full((h, w, 3), np.nan)
    grid[rc[:, 0], rc[:, 1]] = X
    vv, uu = np.mgrid[stride:h - stride:stride, stride:w - stride:stride]
    vv, uu = vv.ravel(), uu.ravel()
    p, dx, dy = grid[vv, uu], grid[vv, uu + 1] - grid[vv, uu - 1], grid[vv + 1, uu] - grid[vv - 1, uu]
    z0 = d[vv, uu]
    zn = np.stack([d[vv, uu + 1], d[vv, uu - 1], d[vv + 1, uu], d[vv - 1, uu]], 1)
    ok = np.isfinite(p).all(1) & np.isfinite(dx).all(1) & np.isfinite(dy).all(1) & (z0 > 0)
    ok &= (np.abs(zn - z0[:, None]) <= JUMP_REL * z0[:, None]).all(1)
    n = np.cross(dx[ok], dy[ok])
    ln = np.linalg.norm(n, axis=1)
    good = ln > 1e-12
    p, n = p[ok][good], n[good] / ln[good][:, None]
    cpos = np.asarray(cam["c2w_cv"], dtype=np.float64)[:3, 3]
    flip = np.einsum("ij,ij->i", n, cpos - p) < 0
    n[flip] *= -1
    return p, n


def fuse(cams: list, stride: int = STRIDE):
    P, N, F = [], [], []
    for c in cams:
        if not c.get("depth"):
            continue
        p, n = frame_points_normals(c, stride)
        P.append(p)
        N.append(n)
        F.append(np.full(len(p), int(c["frame"]), dtype=np.int32))
    return np.concatenate(P), np.concatenate(N), np.concatenate(F)


def _peaks(hist: np.ndarray, share: float) -> list[int]:
    sm = np.convolve(hist, np.ones(3) / 3.0, mode="same")
    top = sm.max() if len(sm) else 0
    return [i for i in range(len(sm)) if sm[i] >= share * top and sm[i] > 0
            and sm[i] >= (sm[i - 1] if i > 0 else -1) and sm[i] > (sm[i + 1] if i + 1 < len(sm) else -1)]


def _refine_plane(P: np.ndarray, z0: float) -> dict:
    """least squares z = a x + b y + c on the points within REFINE_M of z0, twice (band re-centred on the fitted plane)."""
    sel = np.abs(P[:, 2] - z0) < REFINE_M
    coef = np.array([0.0, 0.0, z0])
    for _ in range(2):
        A = np.c_[P[sel, 0], P[sel, 1], np.ones(sel.sum())]
        coef, *_ = np.linalg.lstsq(A, P[sel, 2], rcond=None)
        res = P[:, 2] - (P[:, :2] @ coef[:2] + coef[2])
        sel = np.abs(res) < REFINE_M
    q = P[sel]
    res = q[:, 2] - (q[:, :2] @ coef[:2] + coef[2])
    nrm = np.array([-coef[0], -coef[1], 1.0])
    nrm /= np.linalg.norm(nrm)
    cxy = np.median(q[:, :2], axis=0)
    return {"z": float(np.median(q[:, 2])), "z_at_centre": float(cxy @ coef[:2] + coef[2]), "centre_xy": cxy.tolist(),
            "normal": nrm.tolist(), "tilt_deg": float(np.degrees(np.arccos(abs(nrm[2])))), "coef_abc": coef.tolist(),
            "inliers": int(sel.sum()), "rms_m": float(np.sqrt(np.mean(res ** 2))) if len(res) else None,
            "xy_q02_q98": np.quantile(q[:, :2], [0.02, 0.98], axis=0).tolist() if len(q) else None}


def fit_floor_ceiling(P: np.ndarray, N: np.ndarray) -> dict:
    horiz = np.abs(N[:, 2]) >= np.cos(np.radians(HORIZ_DEG))
    out = {"n_horizontal": int(horiz.sum())}
    for name, sign in (("floor", 1), ("ceiling", -1)):
        sel = horiz & (np.sign(N[:, 2]) == sign)
        z = P[sel, 2]
        lo, hi = np.floor(z.min() / Z_BIN) * Z_BIN, np.ceil(z.max() / Z_BIN) * Z_BIN
        edges = np.arange(lo, hi + Z_BIN, Z_BIN)
        hist, _ = np.histogram(z, edges)
        pk = _peaks(hist, PEAK_SHARE)
        if not pk:
            out[name] = None
            continue
        i = min(pk) if sign > 0 else max(pk)
        z0 = float((edges[i] + edges[i + 1]) / 2)
        out[name] = dict(_refine_plane(P[sel], z0), peak_z=z0, peaks_z=[float((edges[j] + edges[j + 1]) / 2) for j in pk])
    return out


def fit_yaw(N: np.ndarray) -> dict:
    vert = np.abs(N[:, 2]) <= np.sin(np.radians(VERT_DEG))
    ang = np.degrees(np.arctan2(N[vert, 1], N[vert, 0])) % 90.0
    edges = np.arange(0.0, 90.0 + YAW_BIN_DEG, YAW_BIN_DEG)
    hist, _ = np.histogram(ang, edges)
    k = 5
    sm = np.convolve(np.r_[hist[-k:], hist, hist[:k]], np.ones(2 * k + 1), mode="same")[k:-k]   # circular smoothing
    i = int(np.argmax(sm))
    pk = float((edges[i] + edges[i + 1]) / 2)
    dd = (ang - pk + 45.0) % 90.0 - 45.0
    near = np.abs(dd) <= YAW_REFINE_DEG
    th = np.radians(ang[near] * 4.0)
    mean = np.degrees(np.arctan2(np.sin(th).mean(), np.cos(th).mean())) / 4.0
    yaw = (mean + 45.0) % 90.0 - 45.0
    return {"yaw_deg": float(yaw), "peak_deg": pk, "n_vertical": int(vert.sum()), "n_used": int(near.sum()),
            "share_used": float(near.mean()) if len(near) else 0.0}


def rz(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def world_to_room(X, yaw_deg: float, floor_z: float = 0.0) -> np.ndarray:
    """world -> room axes (x, y along the walls; z above the floor)."""
    q = np.atleast_2d(np.asarray(X, dtype=np.float64)) @ rz(yaw_deg)   # = Rz(-yaw) X
    q[:, 2] -= floor_z
    return q


def room_to_world(Q, yaw_deg: float, floor_z: float = 0.0) -> np.ndarray:
    q = np.atleast_2d(np.asarray(Q, dtype=np.float64)).copy()
    q[:, 2] += floor_z
    return q @ rz(yaw_deg).T


def fit_walls(P: np.ndarray, N: np.ndarray, yaw_deg: float, floor_z: float, ceiling_h: float | None = None) -> dict:
    vert = np.abs(N[:, 2]) <= np.sin(np.radians(VERT_DEG))
    Q, M = world_to_room(P[vert], yaw_deg, floor_z), N[vert] @ rz(yaw_deg)
    walls = []
    for ax, other in ((0, 1), (1, 0)):
        sel = np.abs(M[:, ax]) >= np.cos(np.radians(WALL_AXIS_DEG))
        c = Q[sel, ax]
        if not len(c):
            continue
        edges = np.arange(np.floor(c.min() / WALL_BIN) * WALL_BIN, c.max() + 2 * WALL_BIN, WALL_BIN)
        for facing in (1, -1):
            fs = np.sign(M[sel, ax]) == facing
            hist, _ = np.histogram(c[fs], edges)
            cand = []
            for i in _peaks(hist, 0.0):
                o0 = float((edges[i] + edges[i + 1]) / 2)
                band = fs & (np.abs(c - o0) < REFINE_M)
                if band.sum() >= WALL_MIN_SHARE * len(c):
                    cand.append((int(band.sum()), float(np.median(c[band])), band))
            kept = []
            for n_, off, band in sorted(cand, key=lambda t: -t[0]):
                if all(abs(off - k[1]) >= WALL_SEP for k in kept):
                    kept.append((n_, off, band))
            for n_, off, band in kept:
                q = Q[sel][band]
                walls.append({"axis": "xy"[ax], "offset_m": off, "facing": facing, "support": n_,
                              "share": float(n_ / len(c)),
                              "along_q02_q98": np.quantile(q[:, other], [0.02, 0.98]).tolist(),
                              "height_q02_q98": np.quantile(q[:, 2], [0.02, 0.98]).tolist()})
    walls.sort(key=lambda w: (w["axis"], w["offset_m"]))
    for w in walls:
        w["full_height"] = bool(ceiling_h is None or w["height_q02_q98"][1] >= ceiling_h - FULL_HEIGHT_TOL)
    bounds, open_sides = {}, []
    for ax in "xy":
        i = "xy".index(ax)
        lo = [w for w in walls if w["axis"] == ax and w["facing"] == 1 and w["full_height"]]
        hi = [w for w in walls if w["axis"] == ax and w["facing"] == -1 and w["full_height"]]
        q = np.quantile(Q[:, i], [POINT_EXTENT_Q, 1 - POINT_EXTENT_Q]) if len(Q) else [None, None]
        bounds[ax] = [min(w["offset_m"] for w in lo) if lo else float(q[0]), max(w["offset_m"] for w in hi) if hi else float(q[1])]
        open_sides += ([f"{ax}_low"] if not lo else []) + ([f"{ax}_high"] if not hi else [])
    for k, w in enumerate(walls):
        w["id"] = f"W{k}"
        e = np.array([1.0, 0.0, 0.0]) if w["axis"] == "x" else np.array([0.0, 1.0, 0.0])
        n_room = e * w["facing"]
        n_world = rz(yaw_deg) @ n_room
        p_room = e * w["offset_m"]
        p_world = room_to_world(p_room, yaw_deg, floor_z)[0]
        w["normal_world"] = n_world.tolist()                 # points into the room (towards the cameras that saw it)
        w["plane_d_world"] = float(n_world @ p_world)        # plane: normal_world . X = plane_d_world
        a0, a1 = w["along_q02_q98"]
        ends = [p_room + (np.array([0.0, a, 0.0]) if w["axis"] == "x" else np.array([a, 0.0, 0.0])) for a in (a0, a1)]
        w["ends_world"] = room_to_world(np.array(ends), yaw_deg, floor_z)[:, :2].tolist()
        w["bound"] = bool(w["full_height"] and bounds[w["axis"]][0 if w["facing"] == 1 else 1] == w["offset_m"])
    return {"walls": walls, "bounds_room": bounds, "open_sides": open_sides, "n_vertical": int(vert.sum()),
            "room_box": {"x": bounds["x"], "y": bounds["y"], "z": [0.0, ceiling_h]}}


def fit_room_frame(cams: list, stride: int = STRIDE) -> dict:
    """cameras.json rows -> the room frame document (no time stamps)."""
    P, N, F = fuse(cams, stride)
    fc = fit_floor_ceiling(P, N)
    if fc.get("floor") is None:
        raise ValueError("no floor peak in the fused depth")
    yaw = fit_yaw(N)
    fz = fc["floor"]["z"]
    walls = fit_walls(P, N, yaw["yaw_deg"], fz, (fc["ceiling"]["z"] - fz) if fc.get("ceiling") else None)
    return {"schema": ROOM_FRAME_SCHEMA, "params_arbitrary": PARAMS, "n_frames": len({int(c["frame"]) for c in cams}),
            "n_points": int(len(P)), "floor": fc["floor"], "ceiling": fc.get("ceiling"), "n_horizontal": fc["n_horizontal"],
            "yaw": yaw, "yaw_deg": yaw["yaw_deg"], "floor_z": fz,
            "ceiling_height_m": (fc["ceiling"]["z"] - fz) if fc.get("ceiling") else None,
            "room_to_world": "X_world = Rz(yaw_deg) @ (x, y, z + floor_z); Rz = counter-clockwise about +Z", **walls}


SIDE_STRIDE = 4          # [arbitrary] depth stride for the wall-side and visible-face evidence
SIDE_BAND_M = 0.10       # [arbitrary] points within 10 cm of the wall line count as the wall's own surface
SIDE_COS = 0.8           # [arbitrary] |normal . wall normal| > 0.8 = a point facing one side
TWO_SIDED_SHARE = 0.2    # [arbitrary, POST-HOC: set after seeing the side counts of one development wall] smaller side share
TWO_SIDED_MIN = 100      # [arbitrary, POST-HOC, same] smaller side point count
FACE_CELL_M = 0.5        # [arbitrary] visible-face offset cells along the wall
FACE_RANGE_M = (-0.6, 0.3)   # [arbitrary] signed distance window (- = behind the line) searched for the wall's visible face
FACE_PEAK_SHARE = 0.10   # [arbitrary] backmost 1 cm bin holding >= 10 % of the cell's largest bin = the visible face
FACE_MIN_PTS = 50        # [arbitrary] cells with fewer facing points get no offset
SIDE_END_M = 0.05        # [arbitrary] wall-side evidence ignores the first / last 5 cm of a wall's span (corners)
FACE_Z_MARGIN_M = 0.05   # [arbitrary] visible-face points must be > 5 cm above the floor and > 5 cm below the ceiling


def wall_side_evidence(w: dict, P: np.ndarray, N: np.ndarray, cam_xy: np.ndarray) -> dict:
    """Scan evidence for which side of a stage-1 wall line the room is on: depth points within SIDE_BAND_M of the line along
    its span whose normal faces +n / -n (n = the line's left normal), and cameras on each side within the span."""
    s0, u = np.asarray(w["start"], float), np.asarray(w["dir_world"], float)[:2]
    n = np.array([-u[1], u[0]])
    t = (P[:, :2] - s0) @ u
    s = (P[:, :2] - s0) @ n
    c = N[:, :2] @ n
    m = (t > SIDE_END_M) & (t < w["length_m"] - SIDE_END_M) & (np.abs(s) < SIDE_BAND_M)
    plus, minus = int((m & (c > SIDE_COS)).sum()), int((m & (c < -SIDE_COS)).sum())
    tc = (cam_xy - s0) @ u
    sc = (cam_xy - s0) @ n
    inspan = (tc > 0) & (tc < w["length_m"])
    return {"n_left": n, "points_plus": plus, "points_minus": minus, "cams_plus": int((inspan & (sc > 0)).sum()),
            "cams_minus": int((inspan & (sc < 0)).sum())}


def visible_face(w: dict, P: np.ndarray, N: np.ndarray, normal: np.ndarray, floor_z: float, H: float | None) -> list:
    """Per FACE_CELL_M cell along the wall: signed distance (m, + = in front of the line towards the room on this side,
    - = behind it) of the backmost dense depth surface facing this side. Numbers only (used for placement against a wall)."""
    s0, u = np.asarray(w["start"], float), np.asarray(w["dir_world"], float)[:2]
    t = (P[:, :2] - s0) @ u
    s = (P[:, :2] - s0) @ normal
    z = P[:, 2] - floor_z
    sel = ((N[:, :2] @ normal) > SIDE_COS) & (s > FACE_RANGE_M[0]) & (s < FACE_RANGE_M[1]) & (z > FACE_Z_MARGIN_M)
    if H is not None:
        sel &= z < H - FACE_Z_MARGIN_M
    out = []
    edges = np.arange(FACE_RANGE_M[0], FACE_RANGE_M[1] + 0.005, 0.01)
    for t0 in np.arange(0.0, w["length_m"], FACE_CELL_M):
        t1 = min(t0 + FACE_CELL_M, w["length_m"])
        m = sel & (t >= t0) & (t < t1)
        row = {"t": [round(float(t0), 3), round(float(t1), 3)], "n": int(m.sum()), "offset_m": None}
        if m.sum() >= FACE_MIN_PTS:
            h, _ = np.histogram(s[m], edges)
            k = int(np.nonzero(h >= FACE_PEAK_SHARE * h.max())[0][0])
            row["offset_m"] = round(float((edges[k] + edges[k + 1]) / 2), 3)
        out.append(row)
    return out


def stage1_room_frame(scene_data_dir, cams: list | None = None, fused=None) -> dict:
    """The stage-1 room frame (owner: layout/adapter.shell_from_scene_data on the stage-1 / scene_data folder) in twin form.
    floor_z, ceiling = the shell's; walls = the shell's wall segments (start / end in world XY, thickness, height); yaw = the
    wall-length-weighted circular mean of the wall angles modulo 90 deg (room axes = world axes turned by yaw); room_box = the
    wall end points in room axes. Wall SIDE (the old midpoint-mean side flipped interior walls) from the
    scan (cams given): wall_side_evidence -> normal_world = the side the depth surface faces (more points), two_sided when the
    other side also holds TWO_SIDED_SHARE / TWO_SIDED_MIN of them; no points -> the side with the cameras; no scan / neither ->
    the side of the mean of the wall midpoints ("side_source" says which). visible_face per side = numbers only.
    Needs the pipeline python (layout/ imports pydantic)."""
    from litereality_agent.pipeline.scene_init.layout import adapter
    sh = adapter.shell_from_scene_data(scene_data_dir)
    ws = sh.get("walls") or {}
    if not ws:
        raise ValueError(f"{scene_data_dir}: no walls in the stage-1 shell")
    ang, lens = [], []
    for w in ws.values():
        d = np.subtract(w["end"], w["start"])
        ang.append(float(np.degrees(np.arctan2(d[1], d[0]))))
        lens.append(float(np.hypot(*d)))
    th = np.radians(np.asarray(ang) * 4.0)
    L = np.asarray(lens)
    yaw = float(np.degrees(np.arctan2((L * np.sin(th)).sum(), (L * np.cos(th)).sum())) / 4.0)
    yaw = (yaw + 45.0) % 90.0 - 45.0
    fz = float(sh["floor_z"])
    H = float(sh["ceiling_z"] - fz) if sh.get("ceiling_z") is not None else None
    mids = np.array([(np.asarray(w["start"], float) + np.asarray(w["end"], float)) / 2 for w in ws.values()])
    centre = mids.mean(axis=0)
    P = N = None
    cam_xy = np.zeros((0, 2))
    if cams:
        P, N, _ = fused if fused is not None else fuse(cams, SIDE_STRIDE)
        cam_xy = np.array([np.asarray(c["c2w_cv"], float)[:2, 3] for c in cams])
    walls, ends = [], []
    for (k, w), a, ln in zip(ws.items(), ang, lens):
        s0, s1 = np.asarray(w["start"], float), np.asarray(w["end"], float)
        u = (s1 - s0) / max(ln, 1e-9)
        rec = {"id": k, "start": s0.tolist(), "end": s1.tolist(), "length_m": ln,
               "thickness_m": float(w.get("thickness", 0.0)), "height_m": float(w.get("height", 0.0)),
               "dir_world": [float(u[0]), float(u[1]), 0.0], "angle_off_room_axes_deg": float(((a - yaw) + 45.0) % 90.0 - 45.0)}
        left = np.array([-u[1], u[0]])
        two = False
        if P is not None:
            ev = wall_side_evidence(rec, P, N, cam_xy)
            pp, pm = ev["points_plus"], ev["points_minus"]
            if pp + pm > 0:
                n, src = (left, "scan_points") if pp >= pm else (-left, "scan_points")
                two = min(pp, pm) >= TWO_SIDED_MIN and min(pp, pm) >= TWO_SIDED_SHARE * max(pp, pm)
            elif ev["cams_plus"] + ev["cams_minus"] > 0:
                n, src = (left, "cameras") if ev["cams_plus"] >= ev["cams_minus"] else (-left, "cameras")
            else:
                n, src = None, None
            rec["side_evidence"] = {k2: v for k2, v in ev.items() if k2 != "n_left"}
        else:
            n, src = None, None
        if n is None:
            n = left if left @ (centre - (s0 + s1) / 2) >= 0 else -left
            src = "midpoint_mean (no scan evidence)"
        rec.update(normal_world=[float(n[0]), float(n[1]), 0.0], plane_d_world=float(n @ s0), side_source=src,
                   two_sided=bool(two))
        if P is not None:
            rec["visible_face"] = {"front": visible_face(rec, P, N, n, fz, H)}
            if two:
                rec["visible_face"]["back"] = visible_face(rec, P, N, -n, fz, H)
            rec["visible_face_note"] = ("signed distance of the backmost dense depth surface facing that side, per cell along "
                                        "the wall (+ = in front of the line on that side, - = behind it); numbers only")
        walls.append(rec)
        ends += [s0, s1]
    q = world_to_room(np.c_[np.asarray(ends), np.full(len(ends), fz)], yaw, fz)
    return {"floor_z": fz, "ceiling_z": sh.get("ceiling_z"), "ceiling_height_m": H, "yaw_deg": yaw, "walls": walls,
            "room_box": {"x": [float(q[:, 0].min()), float(q[:, 0].max())], "y": [float(q[:, 1].min()), float(q[:, 1].max())],
                         "z": [0.0, H]},
            "openings": sorted((sh.get("openings") or {}).keys())}


def write_room_frame(stage1_dir, out_path, cams: list | None = None, stride: int = STRIDE) -> dict:
    """room_frame.json = the stage-1 room frame (stage1_room_frame, wall sides from the scan when cams are given) + the
    plane-fit diagnostic (cams given). No absolute path inside (the stage-1 folder is named by its file hashes elsewhere)."""
    fused_side = fuse(cams, SIDE_STRIDE) if cams else None
    doc = {"schema": ROOM_FRAME_SCHEMA, "source": {"reader": "pipeline/scene_init/layout/adapter.shell_from_scene_data",
                                                  "stage1_dir_name": Path(stage1_dir).name},
           "room_to_world": "X_world = Rz(yaw_deg) @ (x, y, z + floor_z); Rz = counter-clockwise about +Z",
           "params_arbitrary": {k: v for k, v in dict(SIDE_STRIDE=SIDE_STRIDE, SIDE_BAND_M=SIDE_BAND_M, SIDE_COS=SIDE_COS,
                                                      TWO_SIDED_SHARE=TWO_SIDED_SHARE, TWO_SIDED_MIN=TWO_SIDED_MIN,
                                                      FACE_CELL_M=FACE_CELL_M, FACE_RANGE_M=list(FACE_RANGE_M),
                                                      FACE_PEAK_SHARE=FACE_PEAK_SHARE, FACE_MIN_PTS=FACE_MIN_PTS,
                                                      SIDE_END_M=SIDE_END_M, FACE_Z_MARGIN_M=FACE_Z_MARGIN_M).items()},
           **stage1_room_frame(stage1_dir, cams, fused_side)}
    if cams:   # walls fitted from where the scan's rays END (stage-1 walls = cross-check / interior fallback),
        # openings from rays + stage-1 holes kept by rays, ceiling = dominant down-facing level (wall_rays.apply_fit_to_room_frame)
        from . import wall_rays
        Pf, Nf, Ff = fused_side
        wall_rays.apply_fit_to_room_frame(doc, cams, stage1_dir, Pf, Nf, fit_yaw(Nf)["yaw_deg"], visible_face, pts_frame=Ff)
    if cams:
        P, N, F = fuse(cams, stride)
        fc = fit_floor_ceiling(P, N)
        yw = fit_yaw(N)
        fl, ce = fc.get("floor") or {}, fc.get("ceiling") or {}
        doc["diagnostic_plane_fit"] = {
            "status": "diagnostic, not used", "params_arbitrary": PARAMS, "n_points": int(len(P)),
            "floor_z": fl.get("z"), "floor_tilt_deg": fl.get("tilt_deg"), "ceiling_z": ce.get("z"), "yaw_deg": yw["yaw_deg"],
            "floor_minus_stage1_m": (fl["z"] - doc["floor_z"]) if fl else None,
            "yaw_minus_stage1_deg": (yw["yaw_deg"] - doc["yaw_deg"] + 45.0) % 90.0 - 45.0,
            "ceiling_minus_stage1_m": (ce["z"] - doc["ceiling_z"]) if ce and doc.get("ceiling_z") is not None else None}
    data = json.dumps(doc, indent=1, sort_keys=True).encode()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(data)
    return {"path": str(out_path), "sha256": hashlib.sha256(data).hexdigest(), "floor_z": doc["floor_z"],
            "yaw_deg": doc["yaw_deg"], "walls": len(doc["walls"]),
            "sides": {w["id"]: (w["side_source"], w["two_sided"]) for w in doc["walls"]},
            "diagnostic": {k: v for k, v in (doc.get("diagnostic_plane_fit") or {}).items() if k.endswith(("_m", "_deg"))}}
