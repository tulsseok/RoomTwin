"""Scan cameras read from the cameras.json DATA file (owner of the file = twin/measure; this module never imports measure).

cameras.json = {"cameras": [camera, ...]} or a bare list. One camera:
  frame        int or str          scan frame id
  image        str                 photo path (absolute, or relative to the cameras.json folder)
  width/height int                 render size in pixels, in the camera's own orientation
  pose         one of
               {"pos": [x,y,z], "quat": [w,x,y,z], "convention": "mujoco"}   (MuJoCo camera: x right, y up, looks -z)
               {"c2w": 4x4, "convention": "opengl"|"arkit"|"mujoco"|"opencv"} (opencv: x right, y down, looks +z)
  intrinsics   {"fx","fy","cx","cy"} in pixels of width/height  OR  "fovy" (degrees, centred principal point)
  image_rotate_ccw  int, optional  degrees (multiple of 90) to rotate the photo FILE so it matches width/height
                                   (photo pixels are only rotated / resampled for the numeric fit; figures use the file as is)
Positions: world z-up (cameras.json schema /2); room axes via room_frame.json. A camera without "fovy" and without full
intrinsics is an error (no default field of view)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ScanCamera:
    frame: str
    image: str
    width: int
    height: int
    pos: np.ndarray
    quat: np.ndarray                  # MuJoCo convention, w x y z
    fovy: float | None = None
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    image_rotate_ccw: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"look_{self.frame}"


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q / np.linalg.norm(q)


def _pose(p: dict) -> tuple[np.ndarray, np.ndarray]:
    conv = str(p.get("convention", "mujoco")).lower()
    if "c2w" in p:
        T = np.asarray(p["c2w"], float).reshape(4, 4)
        R = T[:3, :3].copy()
        if conv == "opencv":                       # y down, +z forward -> MuJoCo y up, -z forward
            R = R @ np.diag([1.0, -1.0, -1.0])
        elif conv not in ("opengl", "arkit", "mujoco"):
            raise ValueError(f"unknown camera convention {conv!r}")
        return T[:3, 3].copy(), _mat_to_quat(R)
    if conv != "mujoco":
        raise ValueError("pos/quat pose must use convention 'mujoco'")
    q = np.asarray(p["quat"], float)
    return np.asarray(p["pos"], float), q / np.linalg.norm(q)


def load_cameras(path: str | Path) -> list[ScanCamera]:
    path = Path(path)
    raw = json.loads(path.read_text())
    rows = raw["cameras"] if isinstance(raw, dict) else raw
    out = []
    for r in rows:
        pos, quat = _pose(r["pose"])
        img = Path(r["image"])
        if not img.is_absolute():
            img = (path.parent / img).resolve()
        k = r.get("intrinsics") or {}
        if r.get("fovy") is None and not all(k.get(x) is not None for x in ("fx", "fy", "cx", "cy")):
            raise ValueError(f"camera {r.get('frame')!r} in {path}: neither 'fovy' nor intrinsics fx/fy/cx/cy given")
        out.append(ScanCamera(frame=str(r["frame"]), image=str(img), width=int(r["width"]), height=int(r["height"]),
                              pos=pos, quat=quat, fovy=r.get("fovy"), fx=k.get("fx"), fy=k.get("fy"), cx=k.get("cx"),
                              cy=k.get("cy"), image_rotate_ccw=int(r.get("image_rotate_ccw", 0)),
                              extra={kk: v for kk, v in r.items() if kk not in
                                     ("frame", "image", "width", "height", "pose", "intrinsics", "fovy",
                                      "image_rotate_ccw")}))
    return out


def add_to_spec(spec, cams: list[ScanCamera]) -> list[str]:
    """Add each scan camera to a MjSpec worldbody (name look_<frame>). Pixel intrinsics -> MuJoCo sensor model
    (resolution + sensor size + focal / principal in pixels); else fovy."""
    names = []
    for c in cams:
        cam = spec.worldbody.add_camera(name=c.name, pos=list(map(float, c.pos)), quat=list(map(float, c.quat)))
        if c.fx is not None:
            cam.resolution = [c.width, c.height]
            cam.sensor_size = [c.width * 1e-5, c.height * 1e-5]     # any size works; focal/principal given in pixels
            cam.focal_pixel = [float(c.fx), float(c.fy)]
            # MuJoCo 4.0.1 principal offset = centre minus the pinhole cx / cy (measured, tests/twin/look/test_look_units.py U3)
            cam.principal_pixel = [c.width / 2.0 - float(c.cx), c.height / 2.0 - float(c.cy)]
        else:
            if c.fovy is None:
                raise ValueError(f"camera {c.frame!r}: neither fovy nor pixel intrinsics (no silent default)")
            cam.fovy = float(c.fovy)
        names.append(c.name)
    return names


def load_photo(c: ScanCamera, width: int | None = None, height: int | None = None) -> np.ndarray:
    """Photo as uint8 RGB in the camera's orientation, resampled (Lanczos) to the render size for the numeric fit only."""
    from PIL import Image
    im = Image.open(c.image).convert("RGB")
    if c.image_rotate_ccw % 360:
        im = im.rotate(c.image_rotate_ccw, expand=True)
    W, H = width or c.width, height or c.height
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    return np.asarray(im)
