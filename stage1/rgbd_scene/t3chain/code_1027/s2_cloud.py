"""RGB-D only point cloud (no RoomPlan, no pointcloud.pcd). 0 model calls, CPU. Run by s12_cloud.py.
Data processing (declared; values arbitrary unless noted):
  1 every depth pixel of all frames with confidence >= 1 (arbitrary),
    no depth range cut, no hole filling, no smoothing. Pose/K conventions = t3common (row-major c2w, half-pixel K).
  2 colour = RGB pixel nearest to the depth pixel centre.
  3 voxel average at 0.01 m (open3d voxel_down_sample).
  4 an axis-aligned copy of the cloud. Room yaw from the cloud itself: normals (open3d,
    radius 0.05 m, max 30 nn), near-horizontal normals |n_z| < 0.1, angle modulo 90 deg histogram (0.5 deg bins,
    circular 3-bin smoothing), peak = room yaw. Cloud rotated by -yaw about +z (origin); outputs are rotated back.
usage: <py> -I s2_cloud.py <out_dir>"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3common as T  # noqa: E402

PARAMS = {"conf_min": 1, "voxel_m": 0.01, "normal_radius_m": 0.05, "normal_max_nn": 30, "horiz_nz_max": 0.1,
          "yaw_bin_deg": 0.5}


def main():
    import open3d as o3d
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    pts, cols = [], []
    for f in range(T.N_FRAMES):
        P, uv = T.unproject(f, conf_min=PARAMS["conf_min"])
        img = np.asarray(Image.open(T.SCAN / f"frame_{f:05d}.jpg").convert("RGB"))
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, T.PHOTO_WH[0] - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, T.PHOTO_WH[1] - 1)
        pts.append(P.astype(np.float32))
        cols.append(img[vi, ui].astype(np.float32) / 255.0)
    P = np.concatenate(pts)
    Cc = np.concatenate(cols)
    n_raw = len(P)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
    pc.colors = o3d.utility.Vector3dVector(Cc.astype(np.float64))
    del P, Cc, pts, cols
    pc = pc.voxel_down_sample(PARAMS["voxel_m"])
    o3d.io.write_point_cloud(str(out / "cloud_zup.ply"), pc)
    # room yaw from horizontal normals
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=PARAMS["normal_radius_m"], max_nn=PARAMS["normal_max_nn"]))
    N = np.asarray(pc.normals)
    h = N[np.abs(N[:, 2]) < PARAMS["horiz_nz_max"]]
    ang = np.degrees(np.arctan2(h[:, 1], h[:, 0])) % 90.0
    nb = int(round(90 / PARAMS["yaw_bin_deg"]))
    hist = np.bincount(np.minimum((ang / PARAMS["yaw_bin_deg"]).astype(int), nb - 1), minlength=nb).astype(float)
    sm = hist + np.roll(hist, 1) + np.roll(hist, -1)
    k = int(np.argmax(sm))
    yaw = (k + 0.5) * PARAMS["yaw_bin_deg"]
    yaw = yaw - 90.0 if yaw > 45.0 else yaw
    t = math.radians(-yaw)
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
    pa = o3d.geometry.PointCloud(pc)
    pa.rotate(Rz, center=(0.0, 0.0, 0.0))
    pa.normals = o3d.utility.Vector3dVector(np.zeros((0, 3)))
    o3d.io.write_point_cloud(str(out / "cloud_zup_aligned.ply"), pa)
    pp = np.asarray(pc.points)
    rep = {"params": PARAMS, "n_points_raw": int(n_raw), "n_points_voxel": int(len(pp)),
           "room_yaw_deg": round(yaw, 2), "rot_applied_deg": round(-yaw, 2), "hist_peak_share": round(float(sm[k] / sm.sum()), 4),
           "bounds_min": pp.min(0).round(3).tolist(), "bounds_max": pp.max(0).round(3).tolist(),
           "z_p01": round(float(np.percentile(pp[:, 2], 1)), 3), "z_p99": round(float(np.percentile(pp[:, 2], 99)), 3)}
    (out / "cloud_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
