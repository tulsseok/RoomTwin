"""Overlap volume of two Z-up yaw boxes (footprint polygon clip x vertical overlap)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3common as T  # noqa: E402



def inter_vol(a, b):
    hov = T.zoverlap(a, b)
    if hov <= 0:
        return 0.0
    return T.poly_area(T.poly_clip(T.footprint(a), T.footprint(b))) * hov
