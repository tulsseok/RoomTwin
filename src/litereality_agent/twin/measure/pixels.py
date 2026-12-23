"""twin/measure/pixels.py - pixel -> metres through the scan depth, and two-view corners.

A model's judgement is a reference, not an absolute position or size -> the agent picks a point or a region in a photo;
THIS code turns it into metres, on our cameras.json convention (cameras.py docstring). No scene constants.

Numbers that are choices, not measurements, are marked [arbitrary].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .cameras import K_of, ray

DEPTH_WIN = 3          # [arbitrary] depth pixels per side of the median window around a picked pixel
MIN_CONF = 1           # [arbitrary] lowest ARKit confidence used (0..2); Depth Pro 2 scans store 2 everywhere


def load_depth(cam) -> np.ndarray:
    """depth (h, w) float32 metres, 0 = invalid."""
    from PIL import Image
    if not cam.get("depth"):
        raise FileNotFoundError(f"frame {cam['frame']}: no depth file")
    with Image.open(cam["depth"]) as im:
        a = np.asarray(im)
    if a.dtype != np.uint16:
        raise ValueError(f"{cam['depth']}: dtype {a.dtype}, uint16 millimetres expected")
    return a.astype(np.float32) / 1000.0


def load_conf(cam) -> np.ndarray | None:
    from PIL import Image
    if not cam.get("conf"):
        return None
    with Image.open(cam["conf"]) as im:
        return np.asarray(im)


def depth_scale(cam) -> float:
    """s = depth_w / jpg_w (= depth_h / jpg_h, checked when cameras.json is written)."""
    return float(cam["depth_wh"][0]) / float(cam["width"])


def depth_points(cam, depth=None, conf=None, stride: int = 1, min_conf: int = MIN_CONF):
    """Every valid depth pixel (every stride-th) -> (world points (N,3), depth pixel rows/cols (N,2) int, jpg uv (N,2)).
    The depth pixel centre (ud + 0.5, vd + 0.5) is unprojected with K scaled by s."""
    d = load_depth(cam) if depth is None else depth
    c = load_conf(cam) if conf is None else conf
    h, w = d.shape
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    ok = d[vv, uu] > 0
    if c is not None:
        ok &= c[vv, uu] >= min_conf
    vv, uu = vv[ok], uu[ok]
    s = depth_scale(cam)
    uv = np.c_[(uu + 0.5) / s, (vv + 0.5) / s]
    o, dirs = ray(cam, uv)
    X = o + dirs * d[vv, uu][:, None]
    return X, np.c_[vv, uu], uv


def pixel_to_world(cam, uv, depth=None, conf=None, win: int = DEPTH_WIN, min_conf: int = MIN_CONF) -> dict:
    """One picked jpg pixel -> world point by the median depth of the win x win depth pixels around it.
    Returns {"point", "depth_m", "n_valid", "spread_m" (max - min of the valid window depths), "depth_px"} or point None."""
    d = load_depth(cam) if depth is None else depth
    c = load_conf(cam) if conf is None else conf
    s = depth_scale(cam)
    u, v = float(uv[0]), float(uv[1])
    if not (0 <= u < cam["width"] and 0 <= v < cam["height"]):
        raise ValueError(f"uv {uv} outside the {cam['width']}x{cam['height']} jpg")
    ud, vd = int(np.floor(u * s)), int(np.floor(v * s))
    r = win // 2
    ys, xs = slice(max(0, vd - r), min(d.shape[0], vd + r + 1)), slice(max(0, ud - r), min(d.shape[1], ud + r + 1))
    vals = d[ys, xs]
    ok = vals > 0
    if c is not None:
        ok &= c[ys, xs] >= min_conf
    if not ok.any():
        return {"point": None, "depth_m": None, "n_valid": 0, "spread_m": None, "depth_px": [ud, vd]}
    z = float(np.median(vals[ok]))
    o, dirs = ray(cam, [[u, v]])
    return {"point": (o + dirs[0] * z).tolist(), "depth_m": z, "n_valid": int(ok.sum()),
            "spread_m": float(vals[ok].max() - vals[ok].min()), "depth_px": [ud, vd]}


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def two_view_corner(cam_a, uv_a, cam_b, uv_b, depth_a=None, depth_b=None) -> dict:
    """The same corner picked in two photos -> its world point by triangulation (midpoint of the closest points of the two
    rays) + checks: gap between the rays (m), angle between them (deg; small = weak geometry), each view's depth point and
    its distance to the triangulated point. Depth is optional context, the triangulation does not use it."""
    oa, da = ray(cam_a, [uv_a])
    ob, db = ray(cam_b, [uv_b])
    da, db = da[0] / np.linalg.norm(da[0]), db[0] / np.linalg.norm(db[0])
    w0 = oa - ob
    a, b, c, d, e = da @ da, da @ db, db @ db, da @ w0, db @ w0
    den = a * c - b * b
    if den < 1e-12:
        return {"point": None, "reason": "parallel rays"}
    sa, sb = (b * e - c * d) / den, (a * e - b * d) / den
    pa, pb = oa + sa * da, ob + sb * db
    out = {"point": ((pa + pb) / 2).tolist(), "gap_m": float(np.linalg.norm(pa - pb)),
           "angle_deg": float(np.degrees(np.arccos(np.clip(abs(b), -1, 1)))), "range_a_m": float(sa), "range_b_m": float(sb),
           "in_front": bool(sa > 0 and sb > 0)}
    for tag, cam, uv, dep in (("a", cam_a, uv_a, depth_a), ("b", cam_b, uv_b, depth_b)):
        try:
            p = pixel_to_world(cam, uv, depth=dep)
        except (FileNotFoundError, ValueError):
            p = {"point": None}
        out[f"depth_point_{tag}"] = p["point"]
        out[f"depth_vs_tri_{tag}_m"] = distance(p["point"], out["point"]) if p["point"] is not None else None
    return out


def mask_depth_points(cam, mask: np.ndarray, depth=None, conf=None, exclude=None, min_conf: int = MIN_CONF):
    """World points of the depth pixels whose centre falls inside a jpg-sized boolean mask (and not in `exclude`, e.g. the
    person mask). -> (points (N,3), jpg uv (N,2))."""
    X, _, uv = depth_points(cam, depth=depth, conf=conf, stride=1, min_conf=min_conf)
    ui = np.clip(np.floor(uv[:, 0]).astype(int), 0, cam["width"] - 1)
    vi = np.clip(np.floor(uv[:, 1]).astype(int), 0, cam["height"] - 1)
    if mask.shape != (cam["height"], cam["width"]):
        raise ValueError(f"mask {mask.shape} != jpg {(cam['height'], cam['width'])} (capture orientation expected)")
    keep = mask[vi, ui]
    if exclude is not None:
        keep &= ~exclude[vi, ui]
    return X[keep], uv[keep]


def load_bool_png(path, values=None) -> np.ndarray:
    """A mask png -> boolean array; values = the label ids that count (None = nonzero)."""
    from PIL import Image
    with Image.open(Path(path)) as im:
        a = np.asarray(im)
    if values is None:
        return a.astype(bool)
    return np.isin(a, np.asarray(list(values)))


__all__ = ["load_depth", "load_conf", "depth_scale", "depth_points", "pixel_to_world", "distance", "two_view_corner",
           "mask_depth_points", "load_bool_png", "K_of"]
