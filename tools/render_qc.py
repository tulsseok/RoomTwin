"""Which way is up in a scan photo: the one source of the rotation used by reconcile_detect.py and visual_judge.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def upright_rot(scan: Path, idx: int) -> int:
    """rot (0/90/180/270) that turns the photo upright with `img.rotate(-rot, expand=True)`: direction of world up
    (ARKit +Y) in the ARKit camera frame (x = image right, y = image up)."""
    J = json.loads((scan / f"frame_{idx:05d}.json").read_text())
    T = np.array(J["cameraPoseARFrame"], float).reshape(4, 4)
    up = T[:3, :3].T @ np.array([0.0, 1.0, 0.0])
    ang = np.degrees(np.arctan2(up[0], up[1]))  # 0: up = image up, +90: up = image right
    return int(-round(ang / 90) * 90) % 360
