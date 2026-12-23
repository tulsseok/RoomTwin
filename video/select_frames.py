"""Video step 2: sharp, non-duplicate frame selection from a decoded video (0 model calls).
usage: select_frames.py <frames_dir> <out_json> [--blur-rel 0.5] [--win 15] [--dup-px 2.0] [--keyframes N [--gap-share 0.25]]
- sharpness = variance of the Laplacian of the grey frame downscaled to 960 px wide (standard blur measure).
- clearly blurred: sharpness < BLUR_REL * median sharpness of the +-WIN frame window (relative, so texture-poor views are not all dropped).
- near-duplicate: median Lucas-Kanade flow (960 px wide) vs the last KEPT frame < DUP_PX (camera nearly still).
No frame-count limit on "kept" (all of them go to the SfM poses). All values printed / stored with the result.
- --keyframes N (default 500, a practical upper limit for the later steps; 0 = off): a subset "keyframes" of the kept frames for
  the depth / stage-1 / evidence / photo steps: the camera motion along the video (cumulative median LK flow between consecutive kept
  frames, 960 px wide) is cut into N equal windows and the SHARPEST kept frame of each non-empty window is taken (evenly spread over the
  trajectory, not over time); coverage gaps: while two consecutive keyframes share too little view (LK tracking of < 20 points, or median
  flow > GAP_SHARE x frame width), the sharpest kept frame in the middle third of the motion between them is added (count reported).
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--blur-rel", type=float, default=0.5)
ap.add_argument("--win", type=int, default=15)
ap.add_argument("--dup-px", type=float, default=2.0)
ap.add_argument("--keyframes", type=int, default=500)
ap.add_argument("--gap-share", type=float, default=0.25)
a = ap.parse_args()
files = sorted(Path(a.frames).glob("f_*.jpg"))
grey, sharp = [], []
for f in files:
    im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    s = 960.0 / im.shape[1]
    g = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    grey.append(g)
    sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
sharp = np.array(sharp)
n = len(files)
loc = np.array([np.median(sharp[max(0, i - a.win): i + a.win + 1]) for i in range(n)])
blurred = sharp < a.blur_rel * loc
kept, flows, last = [], {}, None
for i in range(n):
    if blurred[i]:
        continue
    if last is None:
        kept.append(i); last = i; continue
    p0 = cv2.goodFeaturesToTrack(grey[last], 400, 0.01, 8)
    if p0 is None:
        kept.append(i); last = i; continue
    p1, st, _ = cv2.calcOpticalFlowPyrLK(grey[last], grey[i], p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    d = float(np.median(np.linalg.norm((p1 - p0).reshape(-1, 2)[ok], axis=1))) if ok.sum() > 20 else 1e9
    flows[i] = d
    if d >= a.dup_px:
        kept.append(i); last = i


def flow(i, j):
    p0 = cv2.goodFeaturesToTrack(grey[i], 400, 0.01, 8)
    if p0 is None:
        return 1e9
    p1, st, _ = cv2.calcOpticalFlowPyrLK(grey[i], grey[j], p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    return float(np.median(np.linalg.norm((p1 - p0).reshape(-1, 2)[ok], axis=1))) if ok.sum() >= 20 else 1e9


keys, n_gap = [], 0
if a.keyframes > 0:
    step = [0.0] + [min(flow(kept[k - 1], kept[k]), 960.0) for k in range(1, len(kept))]
    cum = np.cumsum(step)
    bins = np.minimum((cum / max(cum[-1], 1e-9) * a.keyframes).astype(int), a.keyframes - 1)
    for b in range(a.keyframes):
        ks = [k for k in range(len(kept)) if bins[k] == b]
        if ks:
            keys.append(max(ks, key=lambda k: sharp[kept[k]]))
    gap = a.gap_share * 960.0
    k = 0
    while k + 1 < len(keys):
        i, j = keys[k], keys[k + 1]
        if j - i > 1 and flow(kept[i], kept[j]) > gap:
            lo, hi = cum[i] + (cum[j] - cum[i]) / 3, cum[i] + 2 * (cum[j] - cum[i]) / 3
            mid = [m for m in range(i + 1, j) if lo <= cum[m] <= hi] or list(range(i + 1, j))
            keys.insert(k + 1, max(mid, key=lambda m: sharp[kept[m]])); n_gap += 1
            continue
        k += 1
    keys = [kept[k] for k in keys]
res = {"n_frames": n, "params": {"blur_rel": a.blur_rel, "win": a.win, "dup_px": a.dup_px, "measure": "var(Laplacian) grey 960w",
       "dup": "median LK flow vs last kept, 960w"},
       "n_blurred": int(blurred.sum()), "n_duplicate": int(n - blurred.sum() - len(kept)), "n_kept": len(kept),
       "kept": kept, "keyframes": keys, "n_keyframes": len(keys), "n_gap_added": n_gap,
       "keyframe_params": {"N": a.keyframes, "gap_share": a.gap_share, "rule": "N equal windows of cumulative LK motion, sharpest per window + gap fill"},
       "sharpness": [round(float(v), 1) for v in sharp], "local_median": [round(float(v), 1) for v in loc],
       "sharp_p10_p50_p90": [round(float(np.percentile(sharp, q)), 1) for q in (10, 50, 90)]}
json.dump(res, open(a.out, "w"))
print(json.dumps({k: v for k, v in res.items() if k not in ("kept", "keyframes", "sharpness", "local_median")}))
