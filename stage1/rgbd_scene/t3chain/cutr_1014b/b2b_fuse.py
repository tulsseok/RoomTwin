"""Cross-frame fusion of the per-frame CuTR world boxes -> one box per physical object. CPU, 0 model calls.
A simple rule; every parameter is
in FUSE (all arbitrary, written to config.json):
  1 boxes: score >= 0.25 (PARAMS score_thresh), ARKit world, +Y up; CuTR world boxes are gravity-aligned
    (local axis 1 = world vertical), so common.iou3d (footprint x height) is exact for them.
  2 association: detections in descending score; each joins the cluster whose CURRENT fused box has the largest 3D IoU
    with it if that IoU >= assoc_iou, else it starts a new cluster.
  3 fused box of a cluster: median centre; yaw = yaw of the highest-score member + median of the member yaw offsets
    taken modulo 90 deg (a 90 deg step swaps the two horizontal sizes); sizes = median of the aligned sizes.
  4 cluster merge until stable: the pair of clusters with the largest fused-box IoU >= assoc_iou becomes one
    (removes the order effect of the greedy pass).
  5 support = frames seen (distinct frames with a member) / frames in view (FUSE in_view rule applied to the
    fused box). kept = frames seen >= min_frames. Dropped clusters stay in the record with kept: false.
Library of s1_cutr.py (cluster, support, record).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import common as C  # noqa: E402

FUSE = {
    "score_thresh": {"value": C.PARAMS["score_thresh"]["value"], "source": "PARAMS score_thresh",
                     "arbitrary": False},
    "assoc_iou": {"value": 0.25, "source": "new evaluation rule; value = the usual 3D-detection matching IoU (AP@0.25), "
                  "chosen before any fused result, not tuned on these scans", "arbitrary": True},
    "assoc_order": {"value": "descending score, ties by frame id then detection index", "source": "new rule",
                    "arbitrary": True},
    "fused_box": {"value": "median centre; yaw = highest-score member yaw + median offset modulo 90 deg; sizes = median "
                  "after the 90 deg alignment", "source": "new rule", "arbitrary": True},
    "cluster_merge": {"value": "merge the cluster pair with the largest fused-box IoU >= assoc_iou, repeat until none",
                      "source": "new rule (removes greedy order effects)", "arbitrary": True},
    "min_frames": {"value": 3, "source": "kept = seen in >= 3 distinct frames of frame set A; chosen before any fused "
                   "result, not tuned", "arbitrary": True},
    "in_view": {"value": "PARAMS in_view_box on the fused box, and the box centre no farther from the "
                "camera than PARAMS depth_far_m (the detector's trained range)", "source": "chosen + CuTR tools/demo.py note",
                "arbitrary": True},
}
# POST-HOC (the range part of in_view was added after one development room lost a wall cabinet on predicted depth). support = frames
# seen / frames in view; a frame in which the box lies beyond the detector's trained range (CuTR "trained up to 5 m",
# PARAMS depth_far_m, existing value, not tuned here) cannot show a detection, so it is not counted in view. With
# LiDAR depth those far frames are hidden by invalid / near depth; a dense predicted depth map reads the far
# wall, so they would enter the denominator and F2 (support >= 0.30) would drop boxes the detector saw in every near frame.
# frames_seen and kept (>= 3 frames) do not depend on it.
UP = np.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------- fused box geometry
def box_from_yaw(center, yaw_deg: float, sizes) -> dict:
    """Gravity-aligned box: local axes [h1, up, h2], h1 at yaw_deg in the ARKit x-z plane (common.yaw_deg convention),
    sizes = (along h1, vertical, along h2) full lengths. det(R) = +1."""
    t = math.radians(yaw_deg)
    h1 = np.array([math.cos(t), 0.0, math.sin(t)])
    R = np.stack([h1, UP, np.cross(h1, UP)], axis=1)
    return C.make_box(center, R, np.asarray(sizes, float) / 2)


def yaw_aligned(b: dict, yaw0: float):
    """Yaw offset of box b from yaw0 reduced to [-45, 45] deg, and its sizes (h1, vertical, h2) re-ordered so h1 is the
    axis nearest yaw0 (a 90 deg step swaps the horizontal sizes; 180 deg changes nothing for a box)."""
    v = C.vertical_axis(b)
    h1, h2 = [i for i in range(3) if i != v]
    d = (C.yaw_deg(b) - yaw0 + 180.0) % 360.0 - 180.0
    k = int(np.round(d / 90.0))
    s = 2 * b["half"]
    s1, s2 = (s[h1], s[h2]) if k % 2 == 0 else (s[h2], s[h1])
    return d - 90.0 * k, np.array([s1, s[v], s2])


def fuse_boxes(boxes: list[dict]) -> dict:
    """boxes[0] = highest-score member (yaw anchor)."""
    yaw0 = C.yaw_deg(boxes[0])
    al = [yaw_aligned(b, yaw0) for b in boxes]
    yaw = yaw0 + float(np.median([a[0] for a in al]))
    size = np.median(np.stack([a[1] for a in al]), axis=0)
    centre = np.median(np.stack([b["center"] for b in boxes]), axis=0)
    return box_from_yaw(centre, yaw, size)


# ---------------------------------------------------------------- association
def cluster(dets: list[dict], thr: float | None = None) -> list[dict]:
    """dets: [{box, frame, k (detection index in the frame record), score}]. Returns clusters
    [{members: [det indices, highest score first], box: fused box}] (rule in the module docstring, steps 2-4)."""
    thr = FUSE["assoc_iou"]["value"] if thr is None else thr
    order = sorted(range(len(dets)), key=lambda i: (-dets[i]["score"], dets[i]["frame"], dets[i]["k"]))
    rank = {i: r for r, i in enumerate(order)}
    cl: list[dict] = []
    cen, rad = np.zeros((0, 3)), np.zeros(0)
    for i in order:
        b = dets[i]["box"]
        bi, best = -1, -1.0
        if cl:
            near = np.nonzero(np.linalg.norm(cen - b["center"], axis=1) <= rad + np.linalg.norm(b["half"]) + 1e-9)[0]
            for j in near:
                s = C.iou3d(b, cl[j]["box"])
                if s >= thr and s > best:
                    bi, best = int(j), s
        if bi < 0:
            cl.append({"members": [i], "box": fuse_boxes([b])})
            cen = np.vstack([cen, b["center"]])
            rad = np.append(rad, np.linalg.norm(b["half"]))
        else:
            cl[bi]["members"].append(i)
            cl[bi]["box"] = fuse_boxes([dets[m]["box"] for m in cl[bi]["members"]])
            cen[bi], rad[bi] = cl[bi]["box"]["center"], np.linalg.norm(cl[bi]["box"]["half"])
    # step 4: merge clusters until no pair reaches thr (IoU cache keyed by cluster uid; a merged cluster gets a new uid)
    for u, c in enumerate(cl):
        c["uid"] = u
    nxt, cache = len(cl), {}
    while True:
        best = None
        cen = np.stack([c["box"]["center"] for c in cl]) if cl else np.zeros((0, 3))
        rad = np.array([np.linalg.norm(c["box"]["half"]) for c in cl])
        for a in range(len(cl)):
            near = np.nonzero(np.linalg.norm(cen[a + 1:] - cen[a], axis=1) <= rad[a + 1:] + rad[a] + 1e-9)[0] + a + 1
            for b in near:
                key = (cl[a]["uid"], cl[b]["uid"])
                if key not in cache:
                    cache[key] = C.iou3d(cl[a]["box"], cl[b]["box"])
                s = cache[key]
                if s >= thr and (best is None or s > best[0]):
                    best = (s, a, int(b))
        if best is None:
            break
        _, a, b = best
        mem = sorted(cl[a]["members"] + cl[b]["members"], key=rank.get)
        cl[a] = {"members": mem, "box": fuse_boxes([dets[m]["box"] for m in mem]), "uid": nxt}
        nxt += 1
        del cl[b]
    for c in cl:
        c.pop("uid", None)
    # deterministic output order: highest-score member first
    return sorted(cl, key=lambda c: rank[c["members"][0]])


def support(clusters: list[dict], dets: list[dict], views: list[tuple], min_frames: int | None = None) -> None:
    """views: [(frame id, K_d0, c2w0, depth0)] over frame set A. Adds frames_seen / frames_in_view / kept in place."""
    mf = FUSE["min_frames"]["value"] if min_frames is None else min_frames
    far = float(C.PARAMS["depth_far_m"]["value"])   # the detector's range (FUSE in_view)
    iv = [set() for _ in clusters]
    for fid, K0, c2w0, dep in views:
        for j, c in enumerate(clusters):
            if C.box_in_view(c["box"], K0, c2w0, dep) and C.project(K0, c2w0, c["box"]["center"][None])[1][0] <= far:
                iv[j].add(fid)
    for j, c in enumerate(clusters):
        seen = sorted({dets[m]["frame"] for m in c["members"]})
        c.update(frames_seen=seen, frames_in_view=sorted(iv[j]), kept=len(seen) >= mf)


def _r(x, n=5):
    return np.round(np.asarray(x, float), n).tolist()


def record(j: int, c: dict, dets: list[dict]) -> dict:
    b = c["box"]
    sc = [dets[m]["score"] for m in c["members"]]
    n_seen, n_iv = len(c["frames_seen"]), len(c["frames_in_view"])
    h, lo, sh = C.sizes_hv(b)
    return {"id": f"F{j:03d}", "kept": c["kept"], "center": _r(b["center"]), "R": _r(b["R"], 7), "half": _r(b["half"]),
            "yaw_deg": round(C.yaw_deg(b), 3), "size_h_long_short_m": _r([h, lo, sh], 4),
            "corners_w": _r(C.box_corners(b)), "n_members": len(c["members"]), "n_frames_seen": n_seen,
            "n_frames_in_view": n_iv, "n_seen_and_in_view": len(set(c["frames_seen"]) & set(c["frames_in_view"])),
            "support_seen_over_in_view": round(n_seen / n_iv, 4) if n_iv else None,
            "score_max": round(max(sc), 5), "score_median": round(float(np.median(sc)), 5),
            "frames_seen": c["frames_seen"], "frames_in_view": c["frames_in_view"],
            "members": [[dets[m]["frame"], dets[m]["k"], round(dets[m]["score"], 5)] for m in c["members"]]}
