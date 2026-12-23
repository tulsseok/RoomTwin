"""Crop and layout helpers of the VLM evidence images (pad, union, compose) and their values P.
0 model calls, CPU. Every value [arbitrary], fixed before any VLM answer:
  view 1 = frame with the largest visible area of box A; crop = union of both rectangles, padded 12 % of its size per side.
  view 2 = the best other frame whose camera looks >= 20 deg away from view 1 or stands >= 0.5 m away (else view 1
    again); crop = rectangle of A padded by max(0.6 x its size, 160 px) per side (= closer look at box A with B's edges).
  every crop grown to >= 480 px per side of the photo and shifted inside it (a smaller crop is upscaled into blur).
  outlines: wireframe of the 3D box (s5_figs.draw_boxes), black 11 px under colour 5 px; RED = A (smaller, candidate),
    CYAN = B (larger, container). Crops turned upright (s5_figs.upright_k), longer side 600 px, JPEG q 92."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s9_proj as J  # noqa: E402
import s5_figs as V  # noqa: E402  (FONT_B)

T = J.T
P = {"view2_min_angle_deg": 20.0, "view2_min_cam_dist_m": 0.5, "pad_union": 0.12, "pad_zoom": 0.6,
     "pad_zoom_min_px": 160, "crop_min_px": 480, "occl_tol_m": 0.05, "crop_long_px": 600, "jpeg_q": 92, "n_batches": 4,
     "colors": {"A_smaller_candidate": "red (255,40,40)", "B_larger_container": "cyan (0,215,255)"},
     "arbitrary": True, "source": "fixed before any VLM answer; frame rule = s10_figs.best_frame v3"}


def pad(r, fx, fmin=0):
    """pad, then grow to >= P['crop_min_px'] per side and shift inside the image (v2: v1 upscaled tiny crops ~4x)."""
    w, h = r[2] - r[0], r[3] - r[1]
    px, py = max(fx * w, fmin), max(fx * h, fmin)
    out = []
    for lo, hi, p_, n in ((r[0], r[2], px, J.W), (r[1], r[3], py, J.H)):
        a, b = lo - p_, hi + p_
        if b - a < P["crop_min_px"]:
            m = 0.5 * (a + b)
            a, b = m - P["crop_min_px"] / 2, m + P["crop_min_px"] / 2
        a, b = (a - min(a, 0), b - min(a, 0)) if a < 0 else (a, b)
        a, b = (a - (b - n), n) if b > n else (a, b)
        out.append((max(0, int(a)), min(n, int(b))))
    return (out[0][0], out[1][0], out[0][1], out[1][1])


def union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def compose(pid, crops, labels):
    fb = ImageFont.truetype(V.FONT_B, 26)
    fs = ImageFont.truetype(V.FONT_B, 20)
    gap, top, sub = 12, 44, 28
    head = f"{pid}   box A = RED (smaller)   box B = CYAN (larger)"
    cw = [max(c.size[0], int(fs.getlength(lab)) + 4) for c, lab in zip(crops, labels)]   # v2: labels never overlap
    W = max(sum(cw) + gap * (len(crops) + 1), int(fb.getlength(head)) + 2 * gap)          # v2: header never cut
    H = top + sub + max(c.size[1] for c in crops) + gap
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((gap, 8), head, fill=(0, 0, 0), font=fb)
    x = gap
    for c, lab, w in zip(crops, labels, cw):
        d.text((x, top), lab, fill=(60, 60, 60), font=fs)
        out.paste(c, (x, top + sub))
        x += w + gap
    return out
