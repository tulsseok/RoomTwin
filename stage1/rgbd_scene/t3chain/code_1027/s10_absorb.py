"""Absorption candidates: a CuTR box that lies mostly inside a bigger box (containment), on the
fusion -> F1 structure -> F2 support set. 0 model calls, CPU only.
Why: CuTR often detects a part and the whole object in the SAME frame, so no association rule can merge them; a
containment test after fusion can.

Rule (every value arbitrary, fixed before any absorbed result, no tuning):
  containment(s, L) = inter_vol(s, L) / vol(s), s = the smaller box by volume (size product; ties by name), inter_vol =
    s7_filter_figs.inter_vol (footprint polygon clip x vertical overlap).
  a box s is a candidate when some LARGER box L of the same input set has containment(s, L) >= c. Tested against
    the input set, not iteratively (order-free; a box inside a box that is itself absorbed is still a candidate). The bigger
    box is left unchanged. All sizes are tested.
  c default 0.5, sensitivity 0.3 / 0.75.
Library of s12_eval.py / s14_evidence.py (containment, absorb, P)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s9_proj as J  # noqa: E402
import s7_filter_figs as F7  # noqa: E402  (inter_vol)

T = J.T
P = {"absorb_c": {"default": 0.5, "sens": [0.3, 0.75], "param": "c (overlap volume / smaller box volume)",
                  "source": "default 0.5, sensitivity 0.3 / 0.75, fixed before results, not tuned",
                  "arbitrary": True},
     "fixed": {"input": "orig -> F1 t 0.15 -> F2 r 0.30, all sizes", "smaller": "volume (size product), ties by name",
               "test": "against every larger box of the input set (not iterative, order-free)",
               "inter_vol": "s7_filter_figs.inter_vol"},
     "filters": {"F1_structure_t": 0.15, "F2_support_r": 0.30}}


# ---------------------------------------------------------------- containment absorption
def containment(boxes):
    """-> {(s, L): inter/vol(s)} for every ordered pair with L larger than s and a positive overlap."""
    vol = {b["name"]: float(np.prod(b["size"])) for b in boxes}
    key = {b["name"]: (vol[b["name"]], b["name"]) for b in boxes}
    rad = {b["name"]: 0.5 * float(np.hypot(b["size"][0], b["size"][1])) for b in boxes}
    out = {}
    for s in boxes:
        if vol[s["name"]] <= 0:
            continue
        for L in boxes:
            if key[L["name"]] <= key[s["name"]] or T.bev_dist(s, L) > rad[s["name"]] + rad[L["name"]]:
                continue
            v = F7.inter_vol(s, L)
            if v > 0:
                out[(s["name"], L["name"])] = v / vol[s["name"]]
    return out


def absorb(boxes, CM, c):
    """-> kept boxes, {deleted name: {container, ratio, containers}} (container = max ratio, then larger volume)."""
    vol = {b["name"]: float(np.prod(b["size"])) for b in boxes}
    rem = {}
    for (s, L), r in CM.items():
        if r >= c:
            rem.setdefault(s, []).append((round(r, 4), L))
    info = {}
    for s, lst in rem.items():
        lst.sort(key=lambda x: (-x[0], -vol[x[1]], x[1]))
        info[s] = {"container": lst[0][1], "ratio": lst[0][0], "containers": [[L, r] for r, L in lst]}
    return [b for b in boxes if b["name"] not in info], info


# ---------------------------------------------------------------- weighted-mean line
