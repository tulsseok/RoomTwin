"""twin/measure/cameras.py - the scan cameras, one convention, written once as cameras.json.

cameras.json (frame id, image path, intrinsics, pose with its convention stated, width / height) is a DATA file; readers =
parts/ MJCF writer (<camera>), look/, agent sheets. No other twin folder is imported here.

Conventions (taken from the existing readers, not re-decided: evidence_kit/read_scan.py,
pipeline/scene_init/layout/adapter.py):
  scan frame json  "cameraPoseARFrame" = ROW-MAJOR 4x4 camera->world, ARKit world (Y up); the camera looks down its local -Z
                   with +Y up (OpenGL / MuJoCo camera axes). "intrinsics" = ROW-MAJOR 3x3 K for the stored jpg.
  jpg              stored in the SENSOR (landscape) orientation, e.g. 1920 x 1440; the phone may have been held upright, so
                   the upright (display) picture = the jpg rotated clockwise by display_rot (0/90/180/270), chosen from gravity.
  depth            depth_NNNNN.png uint16 millimetres, e.g. 256 x 192, same field of view as the jpg (scale read from the two
                   sizes, never assumed); value = distance along the optical axis (z), 0 = no depth.
  world (ours)     Z up, metres: (x, y, z)_world = (x, -z, y)_ARKit (A2Z below) = the shell / Blender frame of the old pipeline
                   (adapter.py ARKIT_TO_Z_UP).
  c2w_cv           4x4 camera->world, camera axes x right, y DOWN, z FORWARD (OpenCV); projection uv = K (R^T (X - t)).
  c2w_gl           4x4 camera->world, camera axes x right, y UP, looking down -z (ARKit / MuJoCo camera); = c2w_cv @ diag(1,-1,-1).
  uv               continuous jpg pixel coordinates, pixel (i, j) covers [i, i+1) x [j, j+1); pixel index = floor(uv).
  MuJoCo camera    pos = t, xyaxes = first two columns of c2w_gl's rotation; exact pinhole through resolution + sensorsize
                   (= resolution, so lengths are pixels) + focalpixel (fx, fy) + principalpixel (W/2 - cx, H/2 - cy). The
                   sign of principalpixel was MEASURED in MuJoCo 4.0.1 (a sphere at a known point lands at K-projection
                   within 0.5 px).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

A2Z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # ARKit (Y up) -> world (Z up)
GL_FROM_CV = np.diag([1.0, -1.0, -1.0])                                  # camera axes OpenCV <-> OpenGL / MuJoCo
CAMERAS_SCHEMA = "twin.measure.cameras/2"   # /2: + pose / intrinsics / image_rotate_ccw for twin/look
CONVENTION = {
    "world": "Z up, metres; (x, y, z)_world = (x, -z, y)_ARKit (ARKit world of cameraPoseARFrame)",
    "c2w_cv": "4x4 camera->world, camera x right, y down, z forward (OpenCV); uv = K @ (R^T (X - t)) / z",
    "c2w_gl": "4x4 camera->world, camera x right, y up, looks down -z (ARKit / MuJoCo); = c2w_cv @ diag(1,-1,-1,1)",
    "K": "3x3 for the stored jpg (sensor / landscape orientation), continuous pixel coordinates, index = floor(uv)",
    "jpg": "stored in sensor orientation; upright picture = jpg rotated clockwise by display_rot degrees",
    "depth": "uint16 millimetres, optical-axis z, 0 = invalid; depth pixel (ud, vd) covers jpg [ud/s, (ud+1)/s), s = depth_w / width",
    "pose": "camera row 'pose' = {'c2w': c2w_gl, 'convention': 'opengl'} and 'intrinsics' = {fx, fy, cx, cy} (pixels of "
            "width x height) = the reader format of twin/look/cameras.py (P5); c2w_cv / c2w_gl / K carry the same numbers",
    "frame_of_positions": "world (above), NOT room axes: room_frame.json gives floor_z, yaw_deg (room -> world = Rz(yaw) "
                          "after adding floor_z); the scene world of scene.xml is the MJCF writer's choice (P1)",
    "mujoco": "pos = t; xyaxes = c2w_gl[:3,0], c2w_gl[:3,1]; resolution = sensorsize = (W, H) * scale; focalpixel = (fx, fy) * scale; "
              "principalpixel = (W/2 - cx, H/2 - cy) * scale (sign measured in MuJoCo 4.0.1)",
}


def scan_frame_ids(scan_dir) -> list[int]:
    """Every frame index with a frame_NNNNN.json in the scan folder, sorted."""
    return sorted(int(m.group(1)) for f in os.listdir(scan_dir) if (m := re.match(r"frame_(\d+)\.json$", f)))


def _png_size(path) -> tuple[int, int] | None:
    from PIL import Image
    if not Path(path).is_file():
        return None
    with Image.open(path) as im:
        return int(im.size[0]), int(im.size[1])


def camera(scan_dir, i: int) -> dict:
    """One scan camera as a plain dict (the cameras.json row)."""
    scan_dir = Path(scan_dir)
    fj = json.loads((scan_dir / f"frame_{i:05d}.json").read_text())
    pose = np.asarray(fj["cameraPoseARFrame"], dtype=np.float64).reshape(4, 4)
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError(f"frame {i}: cameraPoseARFrame last row {pose[3]} is not [0 0 0 1] (row-major camera->world expected)")
    K = np.asarray(fj["intrinsics"], dtype=np.float64).reshape(3, 3)
    if abs(K[0, 1]) > 1e-9 or abs(K[1, 0]) > 1e-9 or abs(K[2, 2] - 1) > 1e-9 or K[0, 2] < 1 or K[1, 2] < 1:
        raise ValueError(f"frame {i}: intrinsics {K.tolist()} not row-major [[fx,0,cx],[0,fy,cy],[0,0,1]]")
    image = scan_dir / f"frame_{i:05d}.jpg"
    wh = _png_size(image)
    if wh is None:
        raise FileNotFoundError(image)
    depth = scan_dir / f"depth_{i:05d}.png"
    dwh = _png_size(depth)
    conf = scan_dir / f"conf_{i:05d}.png"
    person = scan_dir / "person_mask" / f"frame_{i:05d}.png"
    R_gl = A2Z @ pose[:3, :3]
    t = A2Z @ pose[:3, 3]
    c2w_gl = np.eye(4)
    c2w_gl[:3, :3], c2w_gl[:3, 3] = R_gl, t
    c2w_cv = c2w_gl.copy()
    c2w_cv[:3, :3] = R_gl @ GL_FROM_CV
    return {"frame": int(i), "image": str(image), "width": wh[0], "height": wh[1], "K": K.tolist(),
            # Reader fields of twin/look/cameras.py (see its docstring): pose + intrinsics in pixels of width / height; the
            # jpg file already has width x height, so image_rotate_ccw = 0 (upright display = display_rot, a figure matter)
            "pose": {"c2w": c2w_gl.tolist(), "convention": "opengl"},
            "intrinsics": {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])},
            "image_rotate_ccw": 0,
            "depth": str(depth) if dwh else None, "depth_wh": list(dwh) if dwh else None,
            "conf": str(conf) if conf.is_file() else None, "person_mask": str(person) if person.is_file() else None,
            "c2w_cv": c2w_cv.tolist(), "c2w_gl": c2w_gl.tolist(), "pose_arkit_rowmajor": pose.tolist()}


def up_side(cam) -> int:
    """display rotation (clockwise degrees) that puts world +Z up for this one camera: world up
    in the camera's GL axes -> its in-image component (x = image right, y = image up) -> side: +y 0, -x 90, -y 180, +x 270."""
    R = np.asarray(cam["c2w_gl"], dtype=np.float64)[:3, :3]
    up = R.T @ np.array([0.0, 0.0, 1.0])
    x, y = float(up[0]), float(up[1])
    if abs(y) >= abs(x):
        return 0 if y > 0 else 180
    return 90 if x < 0 else 270


def display_rotation(cams: list) -> dict:
    """The scan's display rotation = the majority of up_side over all cameras (+ votes and the frames that disagree)."""
    votes: dict[int, list] = {}
    for c in cams:
        votes.setdefault(up_side(c), []).append(int(c["frame"]))
    rot = max(votes, key=lambda r: (len(votes[r]), -r))
    return {"rot": rot, "votes": {str(r): len(f) for r, f in sorted(votes.items())},
            "disagree": sorted(f for r, fs in votes.items() if r != rot for f in fs)}


def K_of(cam, scale: float = 1.0) -> np.ndarray:
    K = np.asarray(cam["K"], dtype=np.float64).copy()
    K[:2] *= scale
    return K


def project(cam, X) -> tuple[np.ndarray, np.ndarray]:
    """world points (N,3) -> (jpg uv (N,2), optical-axis depth z (N,))."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    M = np.asarray(cam["c2w_cv"], dtype=np.float64)
    pc = (X - M[:3, 3]) @ M[:3, :3]
    z = pc[:, 2]
    uvw = pc @ K_of(cam).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / z[:, None]
    return uv, z


def ray(cam, uv) -> tuple[np.ndarray, np.ndarray]:
    """jpg uv (N,2) -> (camera centre (3,), world directions (N,3) scaled so that X = centre + d * z, z = optical-axis depth)."""
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    M = np.asarray(cam["c2w_cv"], dtype=np.float64)
    d_cam = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K_of(cam)).T
    return M[:3, 3].copy(), d_cam @ M[:3, :3].T


def to_display(cam, uv, rot: int) -> np.ndarray:
    """jpg uv -> upright (display) uv for a clockwise rotation rot (continuous coordinates; = cv2.rotate on pixels)."""
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    W, H = float(cam["width"]), float(cam["height"])
    u, v = uv[:, 0], uv[:, 1]
    out = {0: (u, v), 90: (H - v, u), 180: (W - u, H - v), 270: (v, W - u)}[int(rot) % 360]
    return np.c_[out[0], out[1]]


def from_display(cam, uv_disp, rot: int) -> np.ndarray:
    """upright (display) uv -> jpg uv (inverse of to_display)."""
    uv = np.atleast_2d(np.asarray(uv_disp, dtype=np.float64))
    W, H = float(cam["width"]), float(cam["height"])
    a, b = uv[:, 0], uv[:, 1]
    out = {0: (a, b), 90: (b, H - a), 180: (W - a, H - b), 270: (W - b, a)}[int(rot) % 360]
    return np.c_[out[0], out[1]]


def rotate_image(arr: np.ndarray, rot: int) -> np.ndarray:
    """jpg-oriented image array -> upright array (clockwise rot)."""
    k = {0: 0, 90: 3, 180: 2, 270: 1}[int(rot) % 360]   # np.rot90 turns counter-clockwise
    return np.ascontiguousarray(np.rot90(arr, k))


def mj_camera(cam, scale: float = 1.0, name: str | None = None) -> dict:
    """MuJoCo <camera> attributes (strings) reproducing this scan camera exactly at resolution (W, H) * scale."""
    K = K_of(cam, scale)
    W, H = int(round(cam["width"] * scale)), int(round(cam["height"] * scale))
    G = np.asarray(cam["c2w_gl"], dtype=np.float64)
    f = lambda v: " ".join(f"{float(x):.9g}" for x in v)   # noqa: E731
    return {"name": name or f"scan_{int(cam['frame']):05d}", "pos": f(G[:3, 3]), "xyaxes": f(np.r_[G[:3, 0], G[:3, 1]]),
            "resolution": f"{W} {H}", "sensorsize": f"{W} {H}", "focalpixel": f((K[0, 0], K[1, 1])),
            "principalpixel": f((W / 2.0 - K[0, 2], H / 2.0 - K[1, 2]))}


def cameras_doc(scan_dir, frames=None) -> dict:
    """The cameras.json document (no time stamps, so the same scan gives the same bytes)."""
    ids = scan_frame_ids(scan_dir) if frames is None else [int(f) for f in frames]
    cams = [camera(scan_dir, i) for i in ids]
    sizes = {(c["width"], c["height"], tuple(c["depth_wh"] or ())) for c in cams}
    for c in cams:
        if c["depth_wh"]:
            sx, sy = c["depth_wh"][0] / c["width"], c["depth_wh"][1] / c["height"]
            if abs(sx - sy) > 1e-6:
                raise ValueError(f"frame {c['frame']}: depth / jpg scale differs in x and y ({sx} vs {sy}): a crop, not a resize")
    disp = display_rotation(cams)
    return {"schema": CAMERAS_SCHEMA, "scan": str(Path(scan_dir).resolve()), "convention": CONVENTION,
            "display_rot": disp["rot"], "display_votes": disp["votes"], "display_disagree": disp["disagree"],
            "sizes": sorted([list(s[:2]) + [list(s[2])] for s in sizes]), "cameras": cams}


def write_cameras(scan_dir, out_path, frames=None) -> dict:
    """Write cameras.json (+ its sha256 in the returned dict)."""
    doc = cameras_doc(scan_dir, frames)
    data = json.dumps(doc, indent=1, sort_keys=True).encode()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(data)
    return {"path": str(out_path), "sha256": hashlib.sha256(data).hexdigest(), "n": len(doc["cameras"]),
            "display_rot": doc["display_rot"]}


def load_cameras(path) -> dict:
    """cameras.json -> {"doc": the document, "by_frame": {frame: camera}}."""
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != CAMERAS_SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r} != {CAMERAS_SCHEMA}")
    return {"doc": doc, "by_frame": {int(c["frame"]): c for c in doc["cameras"]}}
