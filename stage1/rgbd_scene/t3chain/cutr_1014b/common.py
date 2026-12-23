"""CuTR step (Cubify Anything, github.com/apple/ml-cubifyanything): shared conventions, geometry and frame inputs.
Small parts (_ORIENT_UP / orientation, cutr_corners, the image-size and rotation rules) are copied or adapted from ml-cubifyanything,
Copyright (C) 2025 Apple Inc. All Rights Reserved.; see the LICENSE file of that repository ($CUBIFY_ROOT/LICENSE).

Standalone: imports nothing from the pipeline package. numpy / PIL only (torch lives in model.py).

Frames and conventions (one world for all numbers = ARKit world, +Y up, metres):
  pose     cameraPoseARFrame reshaped ROW-MAJOR is camera-to-world (the
           translation sits in entries 3/7/11 of the json list).
  camera   ARKit camera (+x right, +y up, -z forward) -> OpenCV camera (+x right, +y down, +z forward) by
           diag(1,-1,-1) on the camera axes: c2w_cv = c2w @ diag(1,-1,-1).
  upright  phone frames are often held sideways ("left": world up points to image -x); CuTR wants upright
           images, so image, depth, K and pose are turned clockwise in 90 deg steps (rot_cw).
  gravity  T_gravity = rotation gravity frame -> (upright) OpenCV camera, pitch/roll only, gravity frame y = down;
           derived for world down = (0,-1,0).
  K        RGB: scaled 1024/1920 on both axes (direct scaling); depth (256x192): half-pixel-centre rule
           (as seed_edit/surfaces.py).
  boxes    CuTR GeneralInstance3DBoxes: tensor = [x,y,z (centre), l,h,w], local x = l, local y = h (height),
           local z = w, R = local -> camera (boxes.py, cubify_transformer.py).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np


CU_REPO = os.environ.get("CUBIFY_ROOT", "")          # ml-cubifyanything clone
WEIGHTS = {"rgbd": os.environ.get("CUTR_CKPT", "")}  # cutr_rgbd.pth

# scene -> {"a": scan folder}; filled by s12_scene.setup
SCENES: dict = {}

# Every number that changes the CuTR step. value / source / arbitrary.
PARAMS = {
    "score_thresh": {"value": 0.25, "source": "CuTR demo default, tools/demo.py", "arbitrary": False},
    "variant": {"value": "rgbd", "source": "choice (scans have depth)", "arbitrary": True},
    "rgb_size": {"value": [1024, 768], "source": "CuTR input 4 x depth size (capture_stream.py)", "arbitrary": False},
    "rgb_resample": {"value": "PIL default of Image.resize (bicubic)", "source": "capture_stream.py (no resample arg)",
                     "arbitrary": False},
    "depth_input": {"value": "raw uint16 mm / 1000, no confidence mask", "source": "CuTR dataset.py (raw ARKit depth)",
                    "arbitrary": True},
    "point_tol_m": {"value": 0.10, "source": "seed_edit/surfaces.py FREE_TOL_M", "arbitrary": False},
    "in_view_box": {"value": "box centre inside the depth image, z > 0, sensor depth at its pixel > 0 and >= centre z - "
                    "max half-size - 0.10 m (no surface clearly in front of the whole box)",
                    "source": "chosen", "arbitrary": True},
    "depth_far_m": {"value": 5.0, "source": "CuTR tools/demo.py note (trained up to 5 m)", "arbitrary": False},
}

F_CV = np.diag([1.0, -1.0, -1.0])   # copied from seed_edit/surfaces.py:32 (camera axes ARKit/GL -> OpenCV)
UP = np.array([0.0, 1.0, 0.0])      # ARKit world up
ORIENTS = ("upright", "left", "upside_down", "right")
# up vector in the OpenCV camera for each orientation (copied from CuTR orientation.py get_orientation, same order)
_ORIENT_UP = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
CW_STEPS = {"upright": 0, "left": 1, "upside_down": 2, "right": 3}   # clockwise quarter turns to upright (ROT_K)
M_CW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # cam coords after one clockwise image turn


def require(*keys: str) -> None:
    """Stop with the name of the config key when a path of the CuTR step is not set or does not exist."""
    for k in keys:
        if not os.environ.get(k) or not os.path.exists(os.environ[k]):
            raise SystemExit(f"{k}={os.environ.get(k) or '<unset>'} does not exist: set it in config.env (CuTR step)")


def guard_no_lra() -> None:
    """The CuTR step stays standalone: fail loudly if litereality_agent got imported."""
    bad = [m for m in sys.modules if m.split(".")[0] == "litereality_agent"]
    if bad:
        raise RuntimeError(f"the CuTR step imported litereality_agent modules: {bad[:3]}")


def md5_file(p) -> str | None:
    if p is None or not os.path.isfile(p):
        return None
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- scan inputs
def frame_json(scene: str, fid: int) -> dict:
    return json.loads((SCENES[scene]["a"] / f"frame_{fid:05d}.json").read_text())


def c2w_arkit(fj: dict) -> np.ndarray:
    return np.asarray(fj["cameraPoseARFrame"], dtype=np.float64).reshape(4, 4)   # row-major = c2w


def to_cv(c2w: np.ndarray) -> np.ndarray:
    T = np.array(c2w, dtype=np.float64, copy=True)
    T[:3, :3] = T[:3, :3] @ F_CV
    return T


def K_full(fj: dict) -> np.ndarray:
    return np.asarray(fj["intrinsics"], dtype=np.float64).reshape(3, 3)


def K_direct(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K = np.array(K, dtype=np.float64, copy=True)
    K[0, :] *= sx
    K[1, :] *= sy
    K[2, :] = [0.0, 0.0, 1.0]
    return K


def K_half_pixel(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    # copied from seed_edit/surfaces.py:97-99 (half-pixel-centre scaling)
    return np.array([[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5],
                     [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]], float)


def orientation(c2w_cv: np.ndarray) -> str:
    """Logic of CuTR orientation.py get_orientation with world up = ARKit +Y: up vector in camera, best of 4."""
    up_cam = c2w_cv[:3, :3].T @ UP
    return ORIENTS[int(np.argmax(_ORIENT_UP @ up_cam))]


def rot_cw(img: np.ndarray | None, K: np.ndarray, c2w_cv: np.ndarray, H: int, index_convention: bool):
    """One clockwise quarter turn of an image of height H (np.rot90 k=-1, = CuTR ROT_K[(LEFT, UPRIGHT)]).
    New pixel (u', v') = (H - v, u) in continuous coords, (H - 1 - v, u) in pixel-index coords. Camera coords
    p' = M_CW p, so c2w' = c2w @ M_CW^T (= CuTR rotate_pose with ROT_Z[(LEFT, UPRIGHT)]). Exact K (CuTR rotate_K has a
    TODO and keeps cx' = cy)."""
    off = H - 1.0 if index_convention else float(H)
    K2 = np.array([[K[1, 1], 0.0, off - K[1, 2]], [0.0, K[0, 0], K[0, 2]], [0.0, 0.0, 1.0]])
    T = np.array(c2w_cv, dtype=np.float64, copy=True)
    T[:3, :3] = T[:3, :3] @ M_CW.T
    out = None if img is None else np.ascontiguousarray(np.rot90(img, k=-1))
    return out, K2, T


def t_gravity(c2w_cv: np.ndarray) -> np.ndarray | None:
    """Rotation gravity frame -> camera (OpenCV), pitch/roll only, gravity frame y = world down.
    World down = (0,-1,0) (ARKit +Y up). None if the camera looks straight up/down (undefined forward)."""
    ey = c2w_cv[:3, :3].T @ (-UP)
    ey = ey / np.linalg.norm(ey)
    ez = np.array([0.0, 0.0, 1.0]) - ey * ey[2]
    n = np.linalg.norm(ez)
    if n < 1e-6:
        return None
    ez = ez / n
    ex = np.cross(ey, ez)
    return np.stack([ex, ey, ez], axis=1)


def load_depth_m(scene: str, fid: int) -> np.ndarray:
    from PIL import Image
    d = np.array(Image.open(SCENES[scene]["a"] / f"depth_{fid:05d}.png")).astype(np.float32) / 1000.0
    return d


def load_conf(scene: str, fid: int) -> np.ndarray | None:
    from PIL import Image
    p = SCENES[scene]["a"] / f"conf_{fid:05d}.png"
    return np.array(Image.open(p)) if p.is_file() else None


def prepare_frame(scene: str, fid: int, with_images: bool = True) -> dict:
    """Upright CuTR inputs for one frame: rgb (H,W,3) uint8 768x1024 after turning, depth (m), K_rgb, K_d,
    T_gravity, c2w (OpenCV, turned). Also the unturned depth-frame camera (K_d0, c2w0) for in-view tests."""
    from PIL import Image
    fj = frame_json(scene, fid)
    a = SCENES[scene]["a"]
    c2w0 = to_cv(c2w_arkit(fj))
    K0 = K_full(fj)
    # photo size
    # and depth size are read from the frame files, the intrinsics scaled from them. CuTR's depth input = rgb_size / 4
    # (PARAMS rgb_size source '4 x depth size'): a depth map of another size is resized (nearest: no new depth value) to that size
    # for the model (K_d for that size); K_d0 stays the camera of the depth file as read (b2b_fuse.support pairs it with
    # load_depth_m). Phone scans 1920x1440 / 256x192: every step a no-op.
    rgb = depth = None
    w, h = PARAMS["rgb_size"]["value"]
    with Image.open(a / f"frame_{fid:05d}.jpg") as im0:
        W0, H0 = im0.size
    with Image.open(a / f"depth_{fid:05d}.png") as dm0:
        dw0, dh0 = dm0.size
    dw, dh = w // 4, h // 4
    if with_images:
        im = Image.open(a / f"frame_{fid:05d}.jpg").convert("RGB")
        rgb = np.asarray(im.resize(tuple(PARAMS["rgb_size"]["value"])))
        depth = load_depth_m(scene, fid)
        if depth.shape != (dh, dw):
            depth = np.asarray(Image.fromarray(depth, mode="F").resize((dw, dh), Image.NEAREST))
    K_rgb = K_direct(K0, w / W0, h / H0)
    K_d = K_half_pixel(K0, dw / W0, dh / H0)
    orient = orientation(c2w0)
    c2w_rgb, c2w_d = c2w0, c2w0
    Hr, Hd = h, dh
    for _ in range(CW_STEPS[orient]):
        rgb, K_rgb, c2w_rgb = rot_cw(rgb, K_rgb, c2w_rgb, Hr, index_convention=False)
        depth, K_d, c2w_d = rot_cw(depth, K_d, c2w_d, Hd, index_convention=True)
        Hr, Hd = (w if Hr == h else h), (dw if Hd == dh else dh)
    if not np.allclose(c2w_rgb, c2w_d):
        raise AssertionError("rgb / depth camera poses diverged")
    return {"scene": scene, "frame": fid, "orientation": orient, "cw_steps": CW_STEPS[orient],
            "rgb": rgb, "depth": depth, "K_rgb": K_rgb, "K_d": K_d, "c2w": c2w_rgb, "T_gravity": t_gravity(c2w_rgb),
            "orientation_after": orientation(c2w_rgb), "K_d0": K_half_pixel(K0, dw0 / W0, dh0 / H0), "c2w0": c2w0,
            "K_full": K0}


# ---------------------------------------------------------------- boxes
def cutr_corners(center, lhw, R) -> np.ndarray:
    """8 corners of a CuTR box (copied from CuTR boxes.py: x +-l/2, y +-h/2, z +-w/2, then R, then centre)."""
    l, h, w = (float(x) for x in lhw)
    x = np.array([-l, l, l, -l, -l, l, l, -l]) / 2
    y = np.array([-h, -h, h, h, -h, -h, h, h]) / 2
    z = np.array([-w, -w, -w, -w, w, w, w, w]) / 2
    return (np.asarray(R, float) @ np.stack([x, y, z])).T + np.asarray(center, float)


def cam_box_to_world(center, R, c2w):
    c2w = np.asarray(c2w, float)
    return c2w[:3, :3] @ np.asarray(center, float) + c2w[:3, 3], c2w[:3, :3] @ np.asarray(R, float)


def make_box(center, R, half) -> dict:
    return {"center": np.asarray(center, float), "R": np.asarray(R, float), "half": np.asarray(half, float)}


def box_from_cutr_world(det: dict) -> dict:
    return make_box(det["center_w"], det["R_w"], np.asarray(det["lhw"], float) / 2)


def box_corners(b: dict) -> np.ndarray:
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return (s * b["half"]) @ b["R"].T + b["center"]


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull, counter-clockwise (monotone chain)."""
    P = sorted(map(tuple, np.round(np.asarray(pts, float), 9)))
    if len(P) <= 2:
        return np.array(P)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def footprint(b: dict) -> np.ndarray:
    """Top-view polygon (ARKit x, z) of the box, CCW."""
    return _hull(box_corners(b)[:, [0, 2]])


def poly_area(P: np.ndarray) -> float:
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def poly_clip(P: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: P clipped by convex CCW polygon C."""
    out = [tuple(p) for p in P]
    for i in range(len(C)):
        a, b = C[i], C[(i + 1) % len(C)]
        inside = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12
        def inter(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        src, out = out, []
        if not src:
            break
        s = src[-1]
        for e in src:
            if inside(e):
                if not inside(s):
                    out.append(inter(s, e))
                out.append(e)
            elif inside(s):
                out.append(inter(s, e))
            s = e
    return np.array(out) if out else np.zeros((0, 2))


def y_range(b: dict) -> tuple[float, float]:
    y = box_corners(b)[:, 1]
    return float(y.min()), float(y.max())


def iou3d(a: dict, b: dict) -> float:
    """3D IoU of two gravity-aligned boxes (vertical local axis): footprint intersection x height overlap."""
    fa, fb = footprint(a), footprint(b)
    (alo, ahi), (blo, bhi) = y_range(a), y_range(b)
    hov = max(0.0, min(ahi, bhi) - max(alo, blo))
    inter = poly_area(poly_clip(fa, fb)) * hov
    va, vb = poly_area(fa) * (ahi - alo), poly_area(fb) * (bhi - blo)
    u = va + vb - inter
    return inter / u if u > 0 else 0.0


def vertical_axis(b: dict) -> int:
    return int(np.argmax(np.abs(b["R"][1, :])))   # local axis most aligned with world Y


def yaw_deg(b: dict) -> float:
    """Yaw of the first horizontal local axis in the ARKit x-z plane."""
    v = vertical_axis(b)
    h = [i for i in range(3) if i != v][0]
    ax = b["R"][:, h]
    return math.degrees(math.atan2(ax[2], ax[0]))


def sizes_hv(b: dict) -> tuple[float, float, float]:
    """(height, long horizontal, short horizontal) full sizes."""
    v = vertical_axis(b)
    hz = sorted((2 * b["half"][i] for i in range(3) if i != v), reverse=True)
    return float(2 * b["half"][v]), float(hz[0]), float(hz[1])


# ---------------------------------------------------------------- projection / in view
def project(K: np.ndarray, c2w: np.ndarray, X: np.ndarray):
    """World points (N,3) -> pixel (N,2) and camera z (N,)."""
    w2c = np.linalg.inv(c2w)
    Xc = (np.asarray(X, float) @ w2c[:3, :3].T) + w2c[:3, 3]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (Xc @ K.T)[:, :2] / z[:, None]
    return uv, z


def depth_at(depth: np.ndarray, uv) -> float:
    h, w = depth.shape
    u, v = int(math.floor(uv[0])), int(math.floor(uv[1]))   # pixel index containing the continuous point
    if not (0 <= u < w and 0 <= v < h):
        return float("nan")
    return float(depth[v, u])


def box_in_view(b: dict, K_d0, c2w0, depth0) -> bool:
    (uv,), (z,) = project(K_d0, c2w0, b["center"][None])
    if not z > 0:
        return False
    d = depth_at(depth0, uv + 0.5)
    return bool(d > 0 and d >= z - float(b["half"].max()) - PARAMS["point_tol_m"]["value"])


