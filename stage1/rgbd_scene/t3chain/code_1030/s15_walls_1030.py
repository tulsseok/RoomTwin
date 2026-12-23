"""Step c6: run s15_room.py (code_1028) with
ONE rule changed in its step-1 depth walls (s6_filter.structure_planes, code_1027; replaced in memory here).
0 model calls, CPU.

Reason: s6 runs open3d
segment_plane (3-point RANSAC, ANY orientation) on the vertical-normal points of the band >= floor + 2.0 m and removes each
plane's inliers BEFORE its verticality test. Thin horizontal slices of the wall strips at one height (e.g. the strip right under
the ceiling on all walls) are 'planes' within 3 cm, so most planes can be horizontal, their points are thrown away and
the loop stops (< 200 inliers) before the real walls are found (e.g. the wall above kitchen upper cabinets); the room polygon
then closes on the cabinet fronts or on a glass patch.

Rule change (rule 'vertical'; rule 'orig' = s6 as is):
  R1 the RANSAC model is a VERTICAL plane (a line in top view through 2 sampled points), the only kind s6 keeps anyway;
     same values: inlier distance 0.03 m, 1000 iterations, >= 200 inliers, <= 60 planes, numpy RNG seed 0 (deterministic).
  R2 a depth wall patch must reach the ceiling: top of its points >= ceiling - 0.15 m. s6's band assumes "furniture rarely
     reaches floor + h"; kitchen upper cabinets / tall shelves do reach 2.0 m but stop below the ceiling, a wall does not.
     0.15 m = s6 normal_radius_m (F1_structure fixed): normals within one radius of the wall-ceiling corner mix both
     surfaces, so a wall's vertical-normal points end about one radius below the ceiling. Ceiling = median of s6's ceiling
     cells (as s15). Glass-mask walls (s13) are NOT filtered (their masks stop at frames/blinds below the ceiling).
Everything else = s15 / s6 values.
usage: OMP_NUM_THREADS=1 <py> -I s15_walls_1030.py <orig|vertical> <scene> <in_root> <glass_dir> <rp_dir> <out_dir>"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

C1027 = Path(__file__).resolve().parent.parent / "code_1027"
C1028 = Path(__file__).resolve().parent.parent / "code_1028"
sys.path.insert(0, str(C1028))
sys.path.insert(0, str(C1027))
import s6_filter as F6  # noqa: E402
import s13_glass as G13  # noqa: E402
import s12_scene as SC  # noqa: E402
import s15_room as S15  # noqa: E402

RULE2_TOL_M = F6.P["F1_structure"]["fixed"]["normal_radius_m"]   # 0.15 m (see R2)
ORIG = F6.structure_planes


def vertical_ransac(XY, dist, iters, rng):
    """best vertical plane = top-view line through 2 sampled points; -> (unit normal nh, inlier index)."""
    M = len(XY)
    best_n, best_idx = None, np.zeros(0, int)
    for _ in range(iters):
        i, j = rng.choice(M, 2, replace=False)
        d = XY[j] - XY[i]
        L = float(np.hypot(d[0], d[1]))
        if L < 1e-3:
            continue
        nh = np.array([-d[1], d[0]]) / L
        idx = np.flatnonzero(np.abs((XY - XY[i]) @ nh) <= dist)
        if len(idx) > len(best_idx):
            best_n, best_idx = nh, idx
    return best_n, best_idx


def structure_planes_vertical(fx):
    """s6_filter.structure_planes with two changes = R1 (vertical RANSAC model) and R2 (ceiling
    contact of each patch); floor, ceiling, band, normals, patch split: unchanged."""
    import open3d as o3d
    from scipy import ndimage
    T = F6.T
    o3d.utility.random.seed(0)
    pc = o3d.io.read_point_cloud(str(T.OUT / "cloud" / "cloud_zup.ply"))
    pc = pc.voxel_down_sample(fx["voxel_m"])
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=fx["normal_radius_m"], max_nn=30))
    X = np.asarray(pc.points)
    nz = np.abs(np.asarray(pc.normals)[:, 2])
    H = X[nz >= fx["horiz_nz_min"]]
    z1 = np.percentile(H[:, 2], 1)
    hz = H[(H[:, 2] >= z1) & (H[:, 2] <= z1 + 0.5), 2]
    cnt, edges = np.histogram(hz, bins=np.arange(z1, z1 + 0.5 + 0.01, 0.01))
    fz = float(0.5 * (edges[cnt.argmax()] + edges[cnt.argmax() + 1]))
    g = fx["grid_m"]
    Cpts = H[H[:, 2] >= fz + fx["struct_height_m"]]
    ck = np.floor(Cpts[:, :2] / g).astype(int)
    cells, inv = np.unique(ck, axis=0, return_inverse=True)
    inv = inv.ravel()
    cz = np.array([np.median(Cpts[inv == i, 2]) for i in range(len(cells))]) if len(cells) else np.zeros(0)
    ceil = float(np.median(cz)) if len(cz) else float("inf")
    Vm = (nz <= fx["vert_nz_max"]) & (X[:, 2] >= fz + fx["struct_height_m"])
    rest = X[Vm]
    rng = np.random.default_rng(0)
    walls, tried, dropped_r2 = [], 0, []
    while tried < fx["max_planes"] and len(rest) >= fx["min_plane_pts"]:
        tried += 1
        nh, idx = vertical_ransac(rest[:, :2], fx["ransac_dist_m"], fx["ransac_iter"], rng)   # R1
        if nh is None or len(idx) < fx["min_plane_pts"]:
            break
        Y0 = rest[idx]
        rest = np.delete(rest, idx, axis=0)
        n = np.array([nh[0], nh[1], 0.0])
        off_h = float(np.median(Y0[:, :2] @ nh))
        u = np.array([-nh[1], nh[0]])
        U = np.c_[Y0[:, :2] @ u, Y0[:, 2]]
        gg = np.floor((U - U.min(0)) / g).astype(int)
        occ = np.zeros(gg.max(0) + 1, bool)
        occ[gg[:, 0], gg[:, 1]] = True
        lab, nl = ndimage.label(occ, structure=np.ones((3, 3), int))
        pl = lab[gg[:, 0], gg[:, 1]]
        for j in range(1, nl + 1):
            ncell = int((lab == j).sum())
            if ncell < fx["min_patch_cells"]:
                continue
            Y = Y0[pl == j]
            uu = Y[:, :2] @ u
            rec = {"plane": tried - 1, "n": n.tolist(), "nh": nh.tolist(), "off_h": off_h, "u_axis": u.tolist(),
                   "u": [float(uu.min()), float(uu.max())], "z_seen": [float(Y[:, 2].min()), float(Y[:, 2].max())],
                   "n_pts": int(len(Y)), "area_m2": round(ncell * g * g, 2),
                   "seg_xy": [(nh * off_h + u * uu.min()).tolist(), (nh * off_h + u * uu.max()).tolist()]}
            if rec["z_seen"][1] < ceil - RULE2_TOL_M:   # R2
                dropped_r2.append({k: rec[k] for k in ("plane", "off_h", "u", "z_seen", "n_pts", "seg_xy")})
                continue
            walls.append(rec)
    return {"floor_z": fz, "n_horizontal_pts": int(len(H)), "ceiling_cells": cells.tolist(),
            "ceiling_z": [round(float(z), 4) for z in cz], "walls": walls, "wall_planes_tried": tried,
            "rule_1030": {"R1": "vertical RANSAC model", "R2_ceiling_tol_m": RULE2_TOL_M, "ceiling_median": ceil,
                          "dropped_by_R2": dropped_r2}}


def main():
    rule = sys.argv.pop(1)
    if rule not in ("orig", "vertical"):
        raise SystemExit(__doc__)
    G13.GSAM_ROOT = SC.gsam_root(G13.GSAM_ROOT)   # $T3_GSAM
    if SC.no_input(sys.argv[4]):   # <rp_dir> empty / none = no RoomPlan (absent stand-ins, s12_scene)
        sys.argv[4] = "none"
        SC.patch_no_roomplan(S15)
    if rule == "vertical":
        F6.structure_planes = structure_planes_vertical
    out = Path(sys.argv[5])
    S15.main()
    here = Path(__file__).resolve()
    with open(out / "code_md5.txt", "a") as fh:
        fh.write(f"{hashlib.md5(here.read_bytes()).hexdigest()}  {here}  (wrapper, rule={rule})\n")
    if rule == "vertical":   # record what R2 left out (default h only)
        fx = dict(F6.P["F1_structure"]["fixed"])
        S = structure_planes_vertical(fx)
        (out / "rule_1030.json").write_text(json.dumps({"rule": rule, **S["rule_1030"],
                                                        "kept_patches": len(S["walls"])}, indent=1))


if __name__ == "__main__":
    main()
