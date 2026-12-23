"""Drawing helpers of the evidence images: 3D box wireframes on a scan photo (draw_boxes, cam_pts), upright turns (upright_k),
fonts (Noto Sans CJK, package fonts-noto-cjk)."""
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3common as T  # noqa: E402

FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


F_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def cam_pts(fid, X):
    fj = T.frame_json(fid)
    Tm = T.C4 @ T.c2w_arkit(fj)
    w2c = np.linalg.inv(Tm)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    return np.stack([Xc[:, 0], -Xc[:, 1], -Xc[:, 2]], axis=1), T.K_full(fj)   # OpenCV camera


def upright_k(fid):
    """CCW quarter turns putting world up at the image top (logic of verify_figs.upright_k, Z-up world here)."""
    fj = T.frame_json(fid)
    Tm = T.C4 @ T.c2w_arkit(fj)
    up = np.diag([1.0, -1.0, -1.0]) @ Tm[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    return int(np.argmax([-up[1], up[0], up[1], -up[0]]))


def draw_boxes(img, fid, boxes, colors, widths, scale):
    dr = ImageDraw.Draw(img)
    for b, c, wd in zip(boxes, colors, widths):
        Xc, K = cam_pts(fid, T.corners(b))
        for i, j in F_EDGES:
            a, bb = Xc[i].copy(), Xc[j].copy()
            if a[2] < 0.1 and bb[2] < 0.1:
                continue
            if a[2] < 0.1:
                a = a + (0.1 - a[2]) / (bb[2] - a[2]) * (bb - a)
            elif bb[2] < 0.1:
                bb = bb + (0.1 - bb[2]) / (a[2] - bb[2]) * (a - bb)
            pa = (K[0, 0] * a[0] / a[2] + K[0, 2], K[1, 1] * a[1] / a[2] + K[1, 2])
            pb = (K[0, 0] * bb[0] / bb[2] + K[0, 2], K[1, 1] * bb[1] / bb[2] + K[1, 2])
            if max(abs(pa[0]), abs(pa[1]), abs(pb[0]), abs(pb[1])) > 2e4:
                continue
            dr.line([(pa[0] * scale, pa[1] * scale), (pb[0] * scale, pb[1] * scale)], fill=c, width=wd)
