"""Video step 7: COLMAP model(s) + Depth Pro 2 inverse depth -> scan folder in the LiteReality-Scanner format that the stage-1 chain
reads (stage1/rgbd_scene/t3chain/code_1027/t3common.py), + fused point cloud + report. 0 model calls.

usage: build_scan.py <frames_dir> <pro2_raw_dir> <out_scan_dir> <out_report_dir> <select.json> <list name> <model_txt_dir> [<model_txt_dir> ...]
  model_txt_dir : COLMAP text model (cameras/images/points3D.txt), SIMPLE_RADIAL, distorted pixels (colmap model_converter --output_type TXT)
                  of the ORIGINAL frames; the first model (largest, coverage.json order) is the reference and never moves.
  pro2_raw_dir  : inv_NNNNN.npy (Depth Pro 2 focal-normalised inverse depth on the ORIGINAL frame grid) + meta.json
  select.json + list name: the scan holds the registered frames of that list (e.g. "keyframes"), video order, renumbered 0..N-1.
Output scan: frame_NNNNN.jpg undistorted (cv2, same K, sensor-landscape as stored by the phone); frame_NNNNN.json {cameraPoseARFrame:
  row-major 4x4 camera->world, ARKit/GL camera (+x right, +y up, -z forward), world +Y up (gravity), metres; intrinsics: row-major 3x3;
  frame_index; time; source}; depth_NNNNN.png uint16 mm on the (W/7.5, H/7.5) grid; conf_NNNNN.png (2 where depth > 0) (no pointcloud.pcd: stage1/run/pro2_cloud.py makes the G-SAM cloud);
  video_frames.json; metadata.json.
Scale (ESTIMATED, mono metric depth): per frame r_i = median(z_pro2 / z_sfm) over the SfM track points of that frame; per model
  s_m = median_i r_i (SfM units -> metres); each frame's depth is multiplied by s_m / r_i so every depth map agrees with its model geometry.
Join (when the COLMAP map step leaves several sub-models, e.g. a fast pan with no feature track): bridge_models.join_models places every
  further sub-model that has a time-adjacent registered frame pair with an already placed model (largest first, model 0 never moves) by
  the local flow + Depth Pro 2 depth PnP bridge across the break; the result is a similarity A_m in COLMAP units of model 0.
  A joined model's frames use model 0's scale: C = s_0 * A_m(C_m), depth = z_pro2 * s_0 * sigma_m / r_i (r_i in its own units) = what
  build_scan gives on the pre-aligned model. Frames of a sub-model that cannot be joined and keyframes registered in no model
  stay out of the scan and are listed in the report (dropped_unjoined_model_frames, not_registered_in_any_model; video seconds in/out:
  coverage.py --scan-report).
Gravity: up = normal of the lowest large horizontal plane (RANSAC, within UP_CONE of the mean camera image-left / image-up axis);
  origin = first frame's camera (as ARKit). All thresholds in PARAMS, all in the report.
Pose check (bridge_models.flag_pose_unreliable), run AFTER the gravity frame, DETECT + FLAG only (no pose, up or yaw changes):
  free-space consistency of every frame's Depth Pro 2 points vs the depth seen by the passing frames; a run of >= run_min_frames
  consecutive failing frames = pose_unreliable (frame json source.pose text; scan_report.json pose_unreliable + count, free_space).
  The scan <scene>__ALL keeps every frame. Beside it the stage-1 frame-set copy <scene>__A (symlinks of the usable frames only) +
  <scene>__frames/frames_A.json (b_segments_frame_ids = the pose_unreliable runs; read by seed_edit.surfaces.frames_a) = the frames
  that stage 1 (cloud, G-SAM, object references) and the judge-frame choice use (run_video.py). Isolated failing frames stay usable, listed.
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

PARAMS = {"grid_div": 7.5, "ransac_iters": 2000, "ransac_tol_m": 0.03, "up_cone_deg": 25.0, "cloud_stride": 2, "cloud_voxel_m": 0.02,
          "min_track_pts": 30, "depth_max_m": 20.0}


def read_txt(d):
    d = Path(d)
    cams = {}
    for l in open(d / "cameras.txt"):
        if l.startswith("#") or not l.strip():
            continue
        t = l.split(); cams[int(t[0])] = (t[1], int(t[2]), int(t[3]), np.array(list(map(float, t[4:]))))
    imgs = []
    L = [l for l in open(d / "images.txt") if not l.startswith("#")]
    for a, b in zip(L[0::2], L[1::2]):
        t = a.split()
        xy = np.array(b.split(), dtype=float).reshape(-1, 3) if b.strip() else np.zeros((0, 3))
        imgs.append(dict(q=np.array(list(map(float, t[1:5]))), t=np.array(list(map(float, t[5:8]))), cam=int(t[8]), name=t[9],
                         vid=int(Path(t[9]).stem.split("_")[1]), xy=xy[:, :2], pid=xy[:, 2].astype(np.int64)))
    pts = {}
    for l in open(d / "points3D.txt"):
        if l.startswith("#") or not l.strip():
            continue
        t = l.split(); pts[int(t[0])] = np.array(list(map(float, t[1:4])))
    return cams, imgs, pts


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def bilinear(a, u, v):
    h, w = a.shape
    u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001)
    u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int); du = u - u0; dv = v - v0
    return (a[v0, u0] * (1 - du) * (1 - dv) + a[v0, u0 + 1] * du * (1 - dv) + a[v0 + 1, u0] * (1 - du) * dv + a[v0 + 1, u0 + 1] * du * dv)


def main():
    fdir, rdir, out, rep = map(Path, sys.argv[1:5])
    mdirs = [a for a in sys.argv[7:] if not a.startswith("--")]
    want = set(json.load(open(sys.argv[5]))[sys.argv[6]])
    out.mkdir(parents=True, exist_ok=False)
    rep.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(rdir / "meta.json")); GWd, GHd, Wd, Hd, Wup = meta["GW"], meta["GH"], meta["W"], meta["H"], meta["W_upright"]
    GW, GH = int(round(Wd / PARAMS["grid_div"])), int(round(Hd / PARAMS["grid_div"]))
    gu = (np.arange(GW) + 0.5) * Wd / GW; gv = (np.arange(GH) + 0.5) * Hd / GH
    UU, VV = np.meshgrid(gu, gv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bridge_models import join_models, flag_pose_unreliable
    A_of, join_rep = join_models(fdir, rdir, mdirs) if len(mdirs) > 1 else ([np.eye(4)], {"joins": [], "not_joined": []})
    frames, models_rep, dropped = [], [], []          # frame: dict(vid, model, R (w2c), C (metric centre in its model), z (depth grid), k, f, cx, cy)
    used = set()
    for mi, md in enumerate(mdirs):
        cams, imgs, pts = read_txt(md)
        assert len(cams) == 1
        (mod, Wc, Hc, prm), = cams.values()
        assert mod == "SIMPLE_RADIAL" and (Wc, Hc) == (Wd, Hd), (mod, Wc, Hc)
        f, cx, cy, k = prm
        xn = (UU - cx) / f; yn = (VV - cy) / f; r2 = xn * xn + yn * yn
        gx = (f * xn * (1 + k * r2) + cx) * GWd / Wd - 0.5; gy = (f * yn * (1 + k * r2) + cy) * GHd / Hd - 0.5
        sel = sorted([r for r in imgs if r["vid"] in want and r["vid"] not in used], key=lambda r: r["vid"])
        ratios = []
        for r in sel:
            ok = r["pid"] >= 0
            R = qvec2rot(r["q"])
            if ok.sum() < PARAMS["min_track_pts"]:
                ratios.append(np.nan); continue
            X = np.stack([pts[p] for p in r["pid"][ok]]); xy = r["xy"][ok]
            zs = (X @ R.T + r["t"])[:, 2]
            inv = np.load(rdir / f"inv_{r['vid']:05d}.npy")
            iv = bilinear(inv, xy[:, 0] * GWd / Wd - 0.5, xy[:, 1] * GHd / Hd - 0.5)   # 2D points are in distorted pixels = the inv grid
            zp = f / (Wup * np.maximum(iv, 1e-6))
            g = (zs > 0) & (zp > 0) & (zp < PARAMS["depth_max_m"])
            ratios.append(float(np.median(zp[g] / zs[g])) if g.sum() >= PARAMS["min_track_pts"] else np.nan)
        ratios = np.array(ratios); s = float(np.nanmedian(ratios)); rel = ratios / s
        A = A_of[mi]
        if mi == 0:
            s0 = s
        if A is None:                                   # not joined: frames stay out, listed
            dropped += [r["vid"] for r in sel]
        else:
            sig = float(np.cbrt(np.linalg.det(A[:3, :3]))); Rn = A[:3, :3] / sig
            s_use = s if mi == 0 else s0                # joined model: model-0 scale on its A-moved coordinates
            for r, ri in zip(sel, ratios):
                R = qvec2rot(r["q"]); inv = np.load(rdir / f"inv_{r['vid']:05d}.npy")
                z = f / (Wup * np.maximum(bilinear(inv, gx, gy), 1e-6)) * ((s_use * sig / ri) if np.isfinite(ri) else 1.0)
                z[(z <= 0) | (z > PARAMS["depth_max_m"]) | ~np.isfinite(z)] = 0
                Cm = A[:3, :3] @ (-R.T @ r["t"]) + A[:3, 3]
                frames.append(dict(vid=r["vid"], model=mi, R=R @ Rn.T, C=Cm * s_use, z=z.astype(np.float32), f=f, cx=cx, cy=cy, k=k, xn=xn, yn=yn))
                used.add(r["vid"])
        models_rep.append({"dir": md, "camera_f_cx_cy_k": [f, cx, cy, k], "frames_in_list": len(sel), "scale_s": s, "joined": A is not None,
                           "ratio_rel_p10_p50_p90": [float(np.nanpercentile(rel, q)) for q in (10, 50, 90)] if len(sel) else None,
                           "ratio_nan": int(np.isnan(ratios).sum()), "video_range": [sel[0]["vid"], sel[-1]["vid"]] if sel else None})

    def cloud(fr_list, stride, with_col=False):
        P, Cc = [], []
        for fr in fr_list:
            st = stride; z = fr["z"][::st, ::st]; m = z > 0
            Pc = np.stack([fr["xn"][::st, ::st][m] * z[m], fr["yn"][::st, ::st][m] * z[m], z[m]], 1)
            P.append(Pc @ fr["R"] + fr["C"])            # cam -> model world: X = R^T Pc + C
            if with_col:
                im = np.asarray(Image.open(out / f"_und_{fr['vid']:05d}.jpg").convert("RGB").resize((GW, GH), Image.BILINEAR))
                Cc.append(im[::st, ::st][m])
        return np.concatenate(P), (np.concatenate(Cc) if with_col else None)

    import open3d as o3d
    frames = sorted(frames, key=lambda fr: fr["vid"])
    # undistorted photos (same K, k -> 0)
    for fr in frames:
        im = cv2.imread(str(fdir / f"f_{fr['vid']:05d}.jpg"))
        K = np.array([[fr["f"], 0, fr["cx"]], [0, fr["f"], fr["cy"]], [0, 0, 1]])
        cv2.imwrite(str(out / f"_und_{fr['vid']:05d}.jpg"), cv2.undistort(im, K, np.array([fr["k"], 0, 0, 0])), [cv2.IMWRITE_JPEG_QUALITY, 95])
    P, Cc = cloud(frames, PARAMS["cloud_stride"], with_col=True)
    vox = np.floor(P / PARAMS["cloud_voxel_m"]).astype(np.int64)
    _, keep = np.unique(vox, axis=0, return_index=True)
    P, Cc = P[keep], Cc[keep]
    # gravity
    axes = np.stack([np.stack([fr["R"][0], fr["R"][1]]) for fr in frames])    # cv x (right), y (down) of each camera, in world
    mx, my = axes[:, 0].mean(0), axes[:, 1].mean(0)
    up0 = -mx if np.linalg.norm(mx) >= np.linalg.norm(my) else -my
    up0 /= np.linalg.norm(up0)
    rng = np.random.default_rng(0); sub = P[rng.choice(len(P), min(len(P), 400000), replace=False)]
    cone = np.cos(np.radians(PARAMS["up_cone_deg"])); best = []
    for _ in range(PARAMS["ransac_iters"]):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n @ up0 < 0:
            n = -n
        if n @ up0 < cone:
            continue
        inl = np.abs(sub @ n - a @ n) < PARAMS["ransac_tol_m"]
        best.append((int(inl.sum()), float(a @ n), n))
    best.sort(key=lambda x: -x[0])
    big = [b for b in best[:200] if b[0] >= 0.05 * len(sub)]
    floor = min(big, key=lambda b: b[1]) if big else best[0]
    inl = np.abs(sub @ floor[2] - floor[1]) < PARAMS["ransac_tol_m"]
    Q = sub[inl] - sub[inl].mean(0); up = np.linalg.svd(Q, full_matrices=False)[2][-1]; up = up if up @ up0 > 0 else -up
    floor_off = float(np.median(sub[inl] @ up))
    x0 = axes[0, 0] - (axes[0, 0] @ up) * up; x0 /= np.linalg.norm(x0); z0 = np.cross(x0, up)
    Rw = np.stack([x0, up, z0]); C0 = frames[0]["C"]
    # pose check AFTER the gravity frame: detect + flag only, frames are read, never changed
    fs_rep = flag_pose_unreliable(frames, (GW / Wd, GH / Hd), [out / f"_und_{fr['vid']:05d}.jpg" for fr in frames])   # grow runs over unsupported neighbours
    unrel = set(fs_rep["pose_unreliable"])
    POSE_TXT = "COLMAP SfM (Depth Pro 2 scale, sub-models joined by bridge_models, gravity-aligned)"
    Pn = (P - C0) @ Rw.T
    np.save(rep / "cloud_xyz.npy", Pn.astype(np.float32)); np.save(rep / "cloud_rgb.npy", Cc.astype(np.uint8))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pn.astype(np.float64))); pc.colors = o3d.utility.Vector3dVector(Cc.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(rep / "cloud.ply"), pc)   # no pointcloud.pcd in the scan: a Depth-Pro-2 scan copy has none on purpose (stage1/run/pro2_cloud.py)
    flip = np.diag([1.0, -1.0, -1.0]); vmap = []
    for k, fr in enumerate(frames):
        c2w = np.eye(4); c2w[:3, :3] = Rw @ fr["R"].T @ flip; c2w[:3, 3] = Rw @ (fr["C"] - C0)
        json.dump({"cameraPoseARFrame": c2w.reshape(-1).tolist(), "intrinsics": [fr["f"], 0, fr["cx"], 0, fr["f"], fr["cy"], 0, 0, 1],
                   "frame_index": k, "time": fr["vid"] / 30.0,
                   "source": {"video_frame": fr["vid"], "sfm_model": fr["model"],
                              "pose": POSE_TXT if k not in unrel else "pose_unreliable: " + POSE_TXT + "; fails the free-space check in a run of >= "
                              f"{fs_rep['params']['run_min_frames']} frames or lies in the unsupported segment grown around such a run (scan_report.json free_space); left out of the stage-1 frame set __A and the judge frames",
                              "depth": "Depth Pro 2 (per-frame aligned to SfM)"}}, open(out / f"frame_{k:05d}.json", "w"), indent=1)
        (out / f"_und_{fr['vid']:05d}.jpg").rename(out / f"frame_{k:05d}.jpg")
        # >= after rounding to mm: MaskClustering drops depth == the limit but Open3D keeps it, and the two must hold the same pixels
        mm = np.round(fr["z"] * 1000.0); mm[(mm <= 0) | (mm >= PARAMS["depth_max_m"] * 1000.0)] = 0; mm = mm.astype(np.uint16)
        Image.fromarray(mm).save(out / f"depth_{k:05d}.png")
        Image.fromarray(((mm > 0) * 2).astype(np.uint8)).save(out / f"conf_{k:05d}.png")
        vmap.append(fr["vid"])
    json.dump({"scan_frame_to_video_frame": vmap}, open(out / "video_frames.json", "w"))
    json.dump({"coordinateSystem": "gravity-aligned world (+Y up), metres, origin = first scan frame camera; poses COLMAP SfM, scale Depth Pro 2 (ESTIMATED)",
               "note": "video ingest; no LiDAR, no ARKit, no RoomPlan", "unit": "meters"}, open(out / "metadata.json", "w"), indent=1)
    # frame-set manifest read by seed_edit.surfaces.frames_a (step g): <parent>/<scan>__frames/frames_<SET>.json beside a copy <scan>__<SET>
    base, _, fset = out.name.rpartition("__")
    if base and fset:
        man = out.parent / f"{base}__frames"; man.mkdir(exist_ok=True)
        json.dump({"scan": base, "source": str(out.resolve()), "set": fset, "frames": list(range(len(vmap))), "n_total": len(vmap),
                   "b_segments_frame_ids": [], "buffer_frames": [], "params": {"pcd_mode": None},
                   "why": "video ingest: every kept keyframe, no held-out segment", "made_by": "video/build_scan.py"},
                  open(man / f"frames_{fset}.json", "w"), indent=1)
        # stage-1 frame set A = the frames with a usable pose (frame_split.py schema: the pose_unreliable runs are the B segments, no buffer)
        use = [k for k in range(len(vmap)) if k not in unrel]
        cp = out.parent / f"{base}__A"; cp.mkdir()
        for k in use:
            for nm in (f"frame_{k:05d}.jpg", f"frame_{k:05d}.json", f"depth_{k:05d}.png", f"conf_{k:05d}.png"):
                (cp / nm).symlink_to((out / nm).resolve())
        for nm in ("metadata.json", "video_frames.json"):
            (cp / nm).write_bytes((out / nm).read_bytes())
        json.dump({"scan": base, "source": str(out.resolve()), "set": "A", "frames": use, "n_total": len(vmap),
                   "b_segments_frame_ids": fs_rep["pose_unreliable_runs_scan"], "buffer_frames": [], "params": {"pcd_mode": None, **fs_rep["params"]},
                   "scan_copy": str(cp.resolve()),
                   "why": "video ingest: frames with a usable pose; B segments = runs of frames that fail the free-space check (pose_unreliable, "
                          "bridge_models.flag_pose_unreliable), left out of stage-1 evidence; the full scan keeps them", "made_by": "video/build_scan.py"},
                  open(man / "frames_A.json", "w"), indent=1)
    camh = np.array([Rw @ (fr["C"] - C0) for fr in frames])
    fy = floor_off - C0 @ up
    report = {"params": PARAMS, "pose_unreliable": fs_rep["pose_unreliable"], "n_pose_unreliable": fs_rep["n_pose_unreliable"],
              "pose_unreliable_runs_scan": fs_rep["pose_unreliable_runs_scan"], "fail_isolated_usable": fs_rep["fail_isolated"],
              "free_space": fs_rep, "list": sys.argv[6], "list_size": len(want), "n_scan_frames": len(frames), "dropped_unjoined_model_frames": sorted(dropped),
              "not_registered_in_any_model": sorted(want - used), "models": models_rep, "join": join_rep, "depth_grid": [GW, GH],
              "up_camera_vs_plane_deg": float(np.degrees(np.arccos(np.clip(up @ up0, -1, 1)))), "floor_inlier_share": float(inl.mean()),
              "floor_y_m": float(fy), "camera_height_above_floor_m_p50": float(np.median(camh[:, 1] - fy)),
              "cloud_points": int(len(Pn)), "cloud_bounds_min": Pn.min(0).tolist(), "cloud_bounds_max": Pn.max(0).tolist(),
              "path_length_m": float(np.linalg.norm(np.diff(camh, axis=0), axis=1).sum())}
    json.dump(report, open(rep / "scan_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("not_registered_in_any_model", "dropped_unjoined_model_frames", "join", "free_space", "pose_unreliable", "fail_isolated_usable")}, indent=1))
    print("not registered:", len(report["not_registered_in_any_model"]), "dropped:", len(dropped))
    print("pose check: pose_unreliable", fs_rep["n_pose_unreliable"], "runs (scan)", fs_rep["pose_unreliable_runs_scan"], "| isolated failing (usable)",
          fs_rep["fail_isolated"], "| untested", fs_rep["n_untested"], "| usable frames", len(frames) - fs_rep["n_pose_unreliable"])


if __name__ == "__main__":
    main()
