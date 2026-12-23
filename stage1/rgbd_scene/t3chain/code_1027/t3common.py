"""Shared helpers of the RGB-D chain: scan inputs, box conventions, RoomPlan boxes, matching.
0 model calls. Imports nothing from the pipeline package.

World frame used everywhere here = Z-up "Blender" frame:
  X_zup = C @ X_arkit, C = Rx(+90 deg) = [[1,0,0],[0,0,-1],[0,1,0]]
  i.e. (x, y, z)_zup = (x_ark, -z_ark, y_ark). Scan coordinates, not shifted.
Scan conventions: RGB jpg, depth
uint16 mm, conf {0,1,2}, cameraPoseARFrame row-major 4x4 camera->world (ARKit/GL camera: +x right, +y up,
-z forward), per-frame K at RGB resolution; depth K = half-pixel-centre scaling (as seed_edit/surfaces.py).
Box dict: {"name", "c": [x,y,z] centre, "size": [l, w, h] full lengths, "yaw": deg of the l axis in the
x-y plane, "src": method tag, optional "label"}. Gravity-aligned boxes only (yaw-only).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# set by s12_scene.setup for the scene of the run
SCAN: Path | None = None        # scan folder (frame_*.jpg / .json, depth_*.png, conf_*.png)
RP_JSON: Path | None = None     # RoomPlan boxes json, when the scene has one
OUT: Path | None = None         # input root of the chain (cloud/, cutr/, s0/)
N_FRAMES = 0                    # number of frames of the scan
PHOTO_WH = (1920, 1440)         # photo size of the scan

C4 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
C3 = C4[:3, :3]

# Reference objects that are room structure or flat wall/ceiling features, not furniture/props (arbitrary list,
# declared in the md): walls, floor, ceiling, lights, openings, glass walls, outlets, posters, illuminated niches.
STRUCT_PREFIX = ("Wall", "Floor0", "Ceiling", "Downlight", "LuminousCeiling", "Opening", "GlassWall",
                 "BedroomGlassDivider", "Outlet", "ResearchPoster", "IlluminatedNiche")
LARGE_M = 0.5   # "large" object = largest side >= 0.5 m (arbitrary)


# ---------------------------------------------------------------- scan
def frame_json(fid: int) -> dict:
    return json.loads((SCAN / f"frame_{fid:05d}.json").read_text())


def c2w_arkit(fj: dict) -> np.ndarray:
    return np.asarray(fj["cameraPoseARFrame"], dtype=np.float64).reshape(4, 4)


def K_full(fj: dict) -> np.ndarray:
    return np.asarray(fj["intrinsics"], dtype=np.float64).reshape(3, 3)


def K_depth(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    # copied from seed_edit/surfaces.py:97-99 (half-pixel-centre scaling)
    return np.array([[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5],
                     [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]], float)


def load_depth_m(fid: int) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(SCAN / f"depth_{fid:05d}.png")).astype(np.float32) / 1000.0


def load_conf(fid: int) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(SCAN / f"conf_{fid:05d}.png"))


def unproject(fid: int, conf_min: int = 1, stride: int = 1):
    """Depth pixels -> Z-up world points (N,3) and their pixel coords in the 1920x1440 RGB image (N,2)."""
    fj = frame_json(fid)
    K = K_full(fj)
    D = load_depth_m(fid)
    cf = load_conf(fid)
    h, w = D.shape
    Kd = K_depth(K, w / float(PHOTO_WH[0]), h / float(PHOTO_WH[1]))
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = D[v, u]
    ok = (d > 0) & (cf[v, u] >= conf_min)
    u, v, d = u[ok].astype(np.float64), v[ok].astype(np.float64), d[ok].astype(np.float64)
    x = (u - Kd[0, 2]) / Kd[0, 0] * d
    y = (v - Kd[1, 2]) / Kd[1, 1] * d
    Pc = np.stack([x, -y, -d], axis=1)              # OpenCV pixel ray -> ARKit/GL camera (+y up, -z forward)
    T = C4 @ c2w_arkit(fj)
    Pw = Pc @ T[:3, :3].T + T[:3, 3]
    # matching RGB pixel (continuous, half-pixel rule inverted)
    uu = (u + 0.5) * (float(PHOTO_WH[0]) / w) - 0.5
    vv = (v + 0.5) * (float(PHOTO_WH[1]) / h) - 0.5
    return Pw, np.stack([uu, vv], axis=1)


# ---------------------------------------------------------------- boxes
def box(name, c, size, yaw, src, **kw) -> dict:
    return {"name": name, "c": [float(x) for x in c], "size": [float(x) for x in size], "yaw": float(yaw), "src": src, **kw}


def footprint(b: dict) -> np.ndarray:
    t = math.radians(b["yaw"])
    a1 = np.array([math.cos(t), math.sin(t)])
    a2 = np.array([-math.sin(t), math.cos(t)])
    l, w = b["size"][0] / 2, b["size"][1] / 2
    c = np.asarray(b["c"][:2], float)
    return np.array([c + a1 * l + a2 * w, c - a1 * l + a2 * w, c - a1 * l - a2 * w, c + a1 * l - a2 * w])


def corners(b: dict) -> np.ndarray:
    f = footprint(b)
    z0, z1 = b["c"][2] - b["size"][2] / 2, b["c"][2] + b["size"][2] / 2
    return np.vstack([np.c_[f, np.full(4, z0)], np.c_[f, np.full(4, z1)]])


def poly_area(P: np.ndarray) -> float:
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ccw(P):
    x, y = P[:, 0], P[:, 1]
    return P if (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0 else P[::-1]


def poly_clip(P: np.ndarray, Cl: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: P clipped by convex Cl (both ccw)."""
    out = [tuple(p) for p in _ccw(P)]
    Cl = _ccw(Cl)
    for i in range(len(Cl)):
        a, b = Cl[i], Cl[(i + 1) % len(Cl)]
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

        def inter(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-15:
                return q
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(inter(s, e))
                out.append(e)
            elif inside(s):
                out.append(inter(s, e))
            s = e
    return np.asarray(out, float) if out else np.zeros((0, 2))


def iou3d(a: dict, b: dict) -> float:
    fa, fb = footprint(a), footprint(b)
    a0, a1 = a["c"][2] - a["size"][2] / 2, a["c"][2] + a["size"][2] / 2
    b0, b1 = b["c"][2] - b["size"][2] / 2, b["c"][2] + b["size"][2] / 2
    hov = max(0.0, min(a1, b1) - max(a0, b0))
    if hov <= 0:
        return 0.0
    inter = poly_area(poly_clip(fa, fb)) * hov
    va = a["size"][0] * a["size"][1] * a["size"][2]
    vb = b["size"][0] * b["size"][1] * b["size"][2]
    u = va + vb - inter
    return inter / u if u > 0 else 0.0


def arkit_axes_box(name, center, axes_rows, half, src, up_index=None, **kw) -> dict:
    """ARKit box with local axes (3 world vectors) and half sizes -> Z-up yaw box. up_index = local axis that is
    vertical (found from |dot with ARKit +Y| if None)."""
    A = np.asarray(axes_rows, float)
    hh = np.asarray(half, float)
    if up_index is None:
        up_index = int(np.argmax(np.abs(A[:, 1])))
    hz = [i for i in range(3) if i != up_index]
    v = C3 @ A[hz[0]]
    yaw = math.degrees(math.atan2(v[1], v[0]))
    c = C3 @ np.asarray(center, float)
    return box(name, c, [2 * hh[hz[0]], 2 * hh[hz[1]], 2 * hh[up_index]], yaw, src, **kw)


def yaw_err_and_size(a: dict, b: dict):
    """Yaw difference modulo 90 deg (box symmetry, axes may swap) and per-axis size errors after aligning the axes
    nearest to each other: (yaw_err_deg, [d_long, d_short, d_height] = pred - ref, aligned). a = pred, b = ref."""
    d = (a["yaw"] - b["yaw"] + 180.0) % 360.0 - 180.0
    k = int(np.round(d / 90.0))
    yerr = abs(d - 90.0 * k)
    sa = list(a["size"][:2]) if k % 2 == 0 else [a["size"][1], a["size"][0]]
    return yerr, [sa[0] - b["size"][0], sa[1] - b["size"][1], a["size"][2] - b["size"][2]]


# ---------------------------------------------------------------- RoomPlan
def is_struct(name: str) -> bool:
    return name.startswith(STRUCT_PREFIX)


def roomplan_boxes() -> list[dict]:
    d = json.loads(RP_JSON.read_text())
    return [arkit_axes_box(b["name"], b["center"], b["axes"], b["half"], "roomplan", label=b["name"]) for b in d["boxes"]]


# ---------------------------------------------------------------- matching
MATCH = {"iou_min": 0.10, "dist_max_m": 0.50,
         "rule": "pair allowed if 3D IoU >= 0.10 OR footprint-centre distance <= 0.50 m with vertical overlap > 0; "
                 "one-to-one by Hungarian on cost = (1 - IoU) + dist/dist_max; both numbers arbitrary"}


def bev_dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a["c"][:2]) - np.asarray(b["c"][:2])))


def zoverlap(a, b) -> float:
    a0, a1 = a["c"][2] - a["size"][2] / 2, a["c"][2] + a["size"][2] / 2
    b0, b1 = b["c"][2] - b["size"][2] / 2, b["c"][2] + b["size"][2] / 2
    return min(a1, b1) - max(a0, b0)


def match(pred: list[dict], ref: list[dict]):
    """-> list of (i_pred, j_ref, iou, dist) pairs, unmatched pred idx, unmatched ref idx."""
    from scipy.optimize import linear_sum_assignment
    n, m = len(pred), len(ref)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    BIG = 1e6
    cost = np.full((n, m), BIG)
    IoU = np.zeros((n, m))
    Dst = np.zeros((n, m))
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            dd = bev_dist(p, r)
            if dd > 4.0:
                Dst[i, j] = dd
                continue
            iou = iou3d(p, r)
            IoU[i, j], Dst[i, j] = iou, dd
            if iou >= MATCH["iou_min"] or (dd <= MATCH["dist_max_m"] and zoverlap(p, r) > 0):
                cost[i, j] = (1 - iou) + dd / MATCH["dist_max_m"]
    ri, ci = linear_sum_assignment(cost)
    pairs = [(int(i), int(j), float(IoU[i, j]), float(Dst[i, j])) for i, j in zip(ri, ci) if cost[i, j] < BIG]
    up = sorted(set(range(n)) - {p[0] for p in pairs})
    ur = sorted(set(range(m)) - {p[1] for p in pairs})
    return pairs, up, ur


def summarize(pred: list[dict], ref: list[dict], large_only: bool = True) -> dict:
    """Counts + errors; with large_only the reference and the predictions are both limited to largest side >= LARGE_M
    (a large prediction may still pair with... no: both sides filtered, so pairs are large-large)."""
    R = [r for r in ref if (max(r["size"]) >= LARGE_M or not large_only)]
    P = [p for p in pred if (max(p["size"]) >= LARGE_M or not large_only)]
    pairs, up, ur = match(P, R)
    rows = []
    for i, j, iou, dd in pairs:
        ye, ds = yaw_err_and_size(P[i], R[j])
        rows.append({"ref": R[j]["name"], "pred": P[i].get("label", P[i]["name"]), "iou": round(iou, 3),
                     "dist_m": round(dd, 3), "yaw_err_deg": round(ye, 1),
                     "d_long_m": round(ds[0], 3), "d_short_m": round(ds[1], 3), "d_h_m": round(ds[2], 3),
                     "ref_size": [round(x, 3) for x in R[j]["size"]], "pred_size": [round(x, 3) for x in P[i]["size"]]})
    med = (lambda xs: round(float(np.median(xs)), 3) if xs else None)
    return {"n_ref": len(R), "n_pred": len(P), "n_pairs": len(pairs), "n_pairs_iou25": sum(r["iou"] >= 0.25 for r in rows),
            "n_missing": len(ur), "n_extra": len(up), "missing": [R[j]["name"] for j in ur],
            "extra": [P[i].get("label", P[i]["name"]) for i in up],
            "median_iou": med([r["iou"] for r in rows]), "median_dist_m": med([r["dist_m"] for r in rows]),
            "median_abs_yaw_err_deg": med([r["yaw_err_deg"] for r in rows]),
            "median_abs_d_long_m": med([abs(r["d_long_m"]) for r in rows]),
            "median_abs_d_short_m": med([abs(r["d_short_m"]) for r in rows]),
            "median_abs_d_h_m": med([abs(r["d_h_m"]) for r in rows]),
            "median_rel_size_err": med([float(np.mean([abs(r["d_long_m"]) / max(r["ref_size"][0], 1e-3),
                                                         abs(r["d_short_m"]) / max(r["ref_size"][1], 1e-3),
                                                         abs(r["d_h_m"]) / max(r["ref_size"][2], 1e-3)])) for r in rows]),
            "pairs": rows}
