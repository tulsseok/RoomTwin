"""Filters that cut the extra fused CuTR boxes. 0 model calls, CPU only.
(every number arbitrary, one default + two sensitivity values, fixed before any filtered result; no value picking):
 F1 structure: floor / ceiling / walls from the fused depth cloud only (5 cm voxel, normals; see structure_planes:
    floor = z peak of horizontal-normal points, ceiling = horizontal-normal points >= 2.0 m above the floor as a 10 cm
    height map, walls = RANSAC planes of vertical-normal points >= 2.0 m above the floor, furniture rarely reaches 2 m).
    A box is removed when it is thin (extent along the structure normal <= t) and lies within d of the floor / the local
    ceiling / a wall plane inside the wall's extent. Default t = 0.15 m, d = 0.10 m; sensitivity t = 0.08 / 0.30.
 F2 multi-view support: support = frames where the box was detected AND in view / frames in view (in-view =
    computed by b2b_fuse.support: box centre inside the depth image, not hidden behind a nearer surface).
    Removed when support < r. Default r = 0.30; sensitivity 0.15 / 0.50. No in-view frame -> kept (no evidence).
 Sensitivity values are listed [loose, strict] = [removes fewer, removes more].
Library of s12_eval / s13_glass / s15_room (structure_planes, box_struct_hit, box_local_test, f_struct, f_support, P)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3common as T  # noqa: E402

P = {
    "F1_structure": {"default": 0.15, "sens": [0.08, 0.30], "param": "t (max thickness along the plane normal, m)",
                     "fixed": {"d_gap_m": 0.10, "voxel_m": 0.05, "normal_radius_m": 0.15, "ransac_dist_m": 0.03,
                               "ransac_iter": 1000, "max_planes": 60, "min_plane_pts": 200, "grid_m": 0.10,
                               "min_patch_cells": 50, "horiz_nz_min": 0.95, "vert_nz_max": 0.10,
                               "struct_height_m": 2.0, "floor_window_m": 0.5, "lateral_margin_m": 0.20}},
    "F2_support": {"default": 0.30, "sens": [0.15, 0.50], "param": "r (seen-and-in-view / in-view frames)"},
}


# ---------------------------------------------------------------- F1 structure planes
def structure_planes(fx):
    """v2 (v1 = free RANSAC on the whole cloud gave slanted 'horizontal' planes cutting through furniture and only 3
    walls in 60 planes; kept in out_1027_filter_bug_slanted_planes). Normals first, then orientation-split:
      floor   = 1 cm z-histogram peak of horizontal-normal points within 0.5 m above their 1st percentile;
      ceiling = horizontal-normal points >= floor + struct_height, as a 10 cm height map (cell median z);
      walls   = iterative RANSAC on vertical-normal points >= floor + struct_height (furniture rarely reaches there),
                planes kept only if |n_z| <= vert_nz_max, split into connected patches on a 10 cm (u, z) grid;
                a wall is assumed to run from floor to ceiling inside its u extent (low parts are hidden by furniture)."""
    import open3d as o3d
    from scipy import ndimage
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
    Vm = (nz <= fx["vert_nz_max"]) & (X[:, 2] >= fz + fx["struct_height_m"])
    rest = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X[Vm]))
    walls, tried = [], 0
    while tried < fx["max_planes"] and len(rest.points) >= fx["min_plane_pts"]:
        tried += 1
        (a, b, c, d), idx = rest.segment_plane(fx["ransac_dist_m"], 3, fx["ransac_iter"])
        if len(idx) < fx["min_plane_pts"]:
            break
        Y0 = np.asarray(rest.points)[idx]
        rest = rest.select_by_index(idx, invert=True)
        n = np.array([a, b, c]) / np.linalg.norm([a, b, c])
        if abs(n[2]) > fx["vert_nz_max"]:
            continue
        nh = n[:2] / np.linalg.norm(n[:2])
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
            walls.append({"plane": tried - 1, "n": n.tolist(), "nh": nh.tolist(), "off_h": off_h, "u_axis": u.tolist(),
                          "u": [float(uu.min()), float(uu.max())], "z_seen": [float(Y[:, 2].min()), float(Y[:, 2].max())],
                          "n_pts": int(len(Y)), "area_m2": round(ncell * g * g, 2),
                          "seg_xy": [(nh * off_h + u * uu.min()).tolist(), (nh * off_h + u * uu.max()).tolist()]})
    return {"floor_z": fz, "n_horizontal_pts": int(len(H)), "ceiling_cells": cells.tolist(),
            "ceiling_z": [round(float(z), 4) for z in cz], "walls": walls, "wall_planes_tried": tried,
            "n_vertical_high_pts": int(Vm.sum())}


def box_struct_hit(b, S, t, fx):
    """-> (role, index, thickness, gap) of the first structure the box is thinly attached to, else None."""
    d = fx["d_gap_m"]
    C = T.corners(b)
    z0, z1 = b["c"][2] - b["size"][2] / 2, b["c"][2] + b["size"][2] / 2
    h = z1 - z0
    if h <= t and abs(z0 - S["floor_z"]) <= d:
        return ("floor", -1, h, abs(z0 - S["floor_z"]))
    if h <= t and len(S["ceiling_z"]):
        g = fx["grid_m"]
        cells, cz = np.asarray(S["ceiling_cells"]), np.asarray(S["ceiling_z"])
        mn, mx = C[:, :2].min(0) - d, C[:, :2].max(0) + d
        ok = ((cells[:, 0] + 1) * g >= mn[0]) & (cells[:, 0] * g <= mx[0]) & \
             ((cells[:, 1] + 1) * g >= mn[1]) & (cells[:, 1] * g <= mx[1])
        if ok.any():
            zc = float(np.median(cz[ok]))
            if z1 >= zc - d:
                return ("ceiling", -1, h, max(0.0, zc - z1))
    for i, p in enumerate(S["walls"]):
        nh = np.asarray(p["nh"])
        s = C[:, :2] @ nh - p["off_h"]
        thick = float(s.max() - s.min())
        gap = 0.0 if s.min() <= 0 <= s.max() else float(min(abs(s.min()), abs(s.max())))
        if thick > t or gap > d:
            continue
        uc = float(np.asarray(b["c"][:2]) @ np.asarray(p["u_axis"]))
        if p["u"][0] - fx["lateral_margin_m"] <= uc <= p["u"][1] + fx["lateral_margin_m"]:
            return ("wall", i, thick, gap)
    return None


# ---------------------------------------------------------------- points in a box
def box_local_test(b, X, m):
    c = np.asarray(b["c"])
    t = math.radians(b["yaw"])
    a1 = np.array([math.cos(t), math.sin(t)])
    a2 = np.array([-math.sin(t), math.cos(t)])
    D = X - c
    return (np.abs(D[:, :2] @ a1) <= b["size"][0] / 2 + m) & (np.abs(D[:, :2] @ a2) <= b["size"][1] / 2 + m) & \
           (np.abs(D[:, 2]) <= b["size"][2] / 2 + m)


# ---------------------------------------------------------------- filters on precomputed evidence
def f_struct(boxes, E, t):
    return [b for b in boxes if E[b["name"]]["struct"][str(t)] is None]


def f_support(boxes, E, r):
    return [b for b in boxes if E[b["name"]]["support"] is None or E[b["name"]]["support"] >= r]
