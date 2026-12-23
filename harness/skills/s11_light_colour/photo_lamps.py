"""harness/skills/s11_light_colour/photo_lamps.py - fixture GEOMETRY only (where a lamp is attached; two attempts to
fit its real strength from the photos failed, so no strength is given).
Lamps from the photos, 0 model calls: near-saturated blobs in every scan frame -> 3D (depth; ray to the ceiling plane when the
depth is invalid) -> clusters across frames -> downlights (at the ceiling, small) / strips (elongated, horizontal, >= STRIP_N_MIN
frames) / other (windows, white walls, reflections: not used). No scene names or coordinates; parameters [arbitrary]."""

import sys, json, time
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

SAT = 0.97
MIN_PX = 30
R_CL = 0.25
N_MIN = 3
Z_BAND = 0.35
STRIP_N_MIN = 5        # [arbitrary, POST-HOC: set after seeing the result on one development room] frames for a strip
UPPER_BAND = 0.6       # [arbitrary, POST-HOC: set after a strip was found at floor height in one development room] a fixture lies on the
                       # ceiling or the upper wall band: z >= floor + UPPER_BAND x (ceiling - floor), measured from the room shell
STEP_PX = 4            # blob pixels back-projected every STEP_PX-th
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def upper_band(z, floor, ceil):
    if floor is None or ceil is None:
        return True
    return z >= floor + UPPER_BAND * (ceil - floor)


def shell_heights(m):
    floor, ceil = None, None
    d = mj.MjData(m); mj.mj_forward(m, d)
    for g in range(m.ngeom):
        if int(m.body_rootid[m.geom_bodyid[g]]) != 0:
            continue
        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ""
        if int(m.geom_type[g]) == mj.mjtGeom.mjGEOM_PLANE:
            floor = float(d.geom_xpos[g][2])
        elif "eiling" in nm and int(m.geom_type[g]) == mj.mjtGeom.mjGEOM_BOX:   # the slab, not a visual mesh of it
            ceil = float(d.geom_xpos[g][2] - m.geom_size[g][2])
    return floor, ceil


def main(scene, cams_json, out):
    m = mj.MjModel.from_xml_path(scene)
    floor, ceil = shell_heights(m)
    return find_lamps(cams_json, floor, ceil, out)


def find_lamps(cams_json, floor, ceil, out):
    """lamps from the photos at known floor / ceiling heights. Reader: run.write_shell (source/fixtures.json)."""
    cams = json.loads(Path(cams_json).read_text())["cameras"]
    pts, fr, blobs = [], [], []
    for c in cams:
        im = np.asarray(Image.open(c["image"]).convert("RGB")).astype(np.float32) / 255
        lum = im @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        lab, n = ndimage.label(lum >= SAT)
        if n == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lum), lab, np.arange(1, n + 1))
        dep = np.asarray(Image.open(c["depth"])).astype(np.float32) / 1000
        conf = np.asarray(Image.open(c["conf"]))
        T = np.asarray(c["c2w_cv"], float); R, t = T[:3, :3], T[:3, 3]
        K = np.asarray(c["K"], float)
        s = dep.shape[1] / im.shape[1]
        for b in np.where(sizes >= MIN_PX)[0]:
            ys, xs = np.where(lab == b + 1)
            ys, xs = ys[::STEP_PX], xs[::STEP_PX]
            ray = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(xs))], 1)
            dz = dep[np.clip((ys * s).astype(int), 0, dep.shape[0] - 1), np.clip((xs * s).astype(int), 0, dep.shape[1] - 1)]
            cf = conf[np.clip((ys * s).astype(int), 0, dep.shape[0] - 1), np.clip((xs * s).astype(int), 0, dep.shape[1] - 1)]
            rw = ray @ R.T
            P = t + rw * dz[:, None]
            bad = (dz <= 0) | (cf < 1)
            if bad.any() and ceil is not None:
                up = rw[:, 2] > 1e-3
                lam = (ceil - t[2]) / np.where(up, rw[:, 2], 1)
                P[bad & up] = t + rw[bad & up] * lam[bad & up, None]
                bad &= ~up
            P = P[~bad]
            if len(P) == 0:
                continue
            pts.append(P); fr.append(np.full(len(P), int(c["frame"])))
            blobs.append({"frame": int(c["frame"]), "px": int(sizes[b]), "uv": [float(np.median(xs)), float(np.median(ys))],
                          "p": np.median(P, 0).tolist()})
    P = np.concatenate(pts); F = np.concatenate(fr)
    log("blob points", len(P), "blobs", len(blobs))
    # cluster the blob medians (one point per blob per frame), then gather all points of those blobs
    B = np.array([b["p"] for b in blobs])
    pairs = cKDTree(B).query_pairs(R_CL, output_type="ndarray")
    from scipy.sparse import coo_matrix
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(B), len(B)))
    _, lab = connected_components(A, directed=False)
    lamps = []
    for l in np.unique(lab):
        mem = np.where(lab == l)[0]
        frames = sorted({blobs[i]["frame"] for i in mem})
        if len(frames) < N_MIN:
            continue
        Q = B[mem]
        cen = np.median(Q, 0)
        ev, evec = np.linalg.eigh(np.cov(Q.T) + 1e-9 * np.eye(3)) if len(Q) > 2 else (np.zeros(3), np.eye(3))
        ext = 2 * np.sqrt(np.maximum(ev, 0)) * 2          # ~ +-2 sigma
        major = evec[:, -1]
        if ceil is not None and cen[2] >= ceil - Z_BAND and ext[-1] < 0.6:
            kind = "downlight"
        elif ext[-1] >= 0.4 and ext[1] < 0.15 and abs(major[2]) < 0.3 and upper_band(cen[2], floor, ceil):
            kind = "strip"
        else:
            kind = "other"
        lamps.append({"kind": kind, "centre": cen.round(4).tolist(), "frames": len(frames), "frame_list": frames,
                      "extent_sigma2": ext.round(3).tolist(), "major_axis": major.round(3).tolist(), "blobs": len(mem),
                      "blob_ids": mem.tolist()})
    lamps.sort(key=lambda x: -x["frames"])
    for x in lamps:                                     # a strip needs more evidence than a downlight
        if x["kind"] == "strip" and x["frames"] < STRIP_N_MIN:
            x["kind"] = "other"
    rec = {"params": {"SAT": SAT, "MIN_PX": MIN_PX, "R_CL": R_CL, "N_MIN": N_MIN, "Z_BAND": Z_BAND}, "floor_z": floor, "ceiling_z": ceil,
           "lamps": lamps, "blobs": blobs}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1))
    return rec
    for L in lamps:
        log(L["kind"], L["centre"], "frames", L["frames"], "ext", L["extent_sigma2"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
