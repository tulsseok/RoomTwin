"""mc_adapter: frame-A copy -> the ScanNet layout read by MaskClustering eb2d41c ScanNetDataset
(MaskClustering dataset/scannet.py). CPU, 0 model calls, no src import.
Conventions = conv_check.py: cameraPoseARFrame row-major c2w, ARKit cam -> OpenCV diag(1,-1,-1),
depth uint16 mm (conf==0 -> invalid), K (jpg 1920x1440) scaled to the depth size with half-pixel centres.

<out>/ is the seq root (scannet.py:11-19); <i> = 0..N-1 contiguous because get_frame_list enumerates arange(0, max_id+1, stride) (scannet.py:25-31).
  color/<i>.jpg                 source frame_XXXXX.jpg bytes (1920x1440), cv2.imread (scannet.py:57-63)
  depth/<i>.png                 uint16 mm 256x192, conf==0 -> 0; loader divides by 1000 (scannet.py:21, 49-54)
  pose/<i>.txt                  4x4 c2w (OpenCV cam -> ARKit world) = cameraPoseARFrame @ diag(1,-1,-1,1); np.loadtxt (scannet.py:43-46),
                                used as pcld.transform(extrinsics) (utils/mask_backprojection.py:15-22)
  intrinsic/intrinsic_depth.txt 4x4, per-component median of the frame Ks, depth-res + half-pixel (scannet.py:34-40 reads [0,0],[1,1],[0,2],[1,2])
  intrinsic/intrinsic_color.txt 4x4, median source K (1920x1440); not read by the loader
  intrinsic/per_frame/<i>.txt   4x4 per-frame depth-res K (extra, not read by the loader: ARKit K varies per frame, spread in the meta)
  <seq>_vh_clean_2.ply          the copy's pointcloud.pcd, ARKit world (Y up) unchanged (scannet.py:16, 87-90; no up-axis use in graph/ utils/)
  mc_adapter_meta.json          new id -> source frame id, source paths, K spread, pcd header
Loader mismatch NOT fixed here (MaskClustering is used as cloned): image_size = (640, 480) (scannet.py:22) -> get_segmentation(align_with_depth=True) resizes masks
to 640x480 (scannet.py:72) but depth is 256x192, so segmentation[depth_mask] (utils/mask_backprojection.py:73) breaks: run_masks.py sets image_size=(256,192).
usage:
  python mc_adapter.py convert <A_copy> <out_dir> [--seq NAME] [--frames_json F] [--frames id,id]
  python mc_adapter.py e0 <out_dir> <A_copy> <conv.json> <scene> [--k median|per_frame]   -> <out_dir>/../e0_repro_<k>.json
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import open3d as o3d

F_CV4 = np.diag([1.0, -1.0, -1.0, 1.0])


def src_ids(A):
    """frame ids with jpg + json + depth in the copy (conv_check.py:93 used jpg + depth)."""
    return sorted(int(p.stem.split("_")[1]) for p in A.glob("depth_*.png")
                  if (A / f"frame_{int(p.stem.split('_')[1]):05d}.jpg").is_file() and (A / f"frame_{int(p.stem.split('_')[1]):05d}.json").is_file())


def k_depth(K, W, H, w, h):
    """source K (W x H) -> depth-res K with half-pixel centres (conv_check.py:58)."""
    sx, sy = w / W, h / H
    return np.array([[K[0, 0] * sx, 0, (K[0, 2] + .5) * sx - .5], [0, K[1, 1] * sy, (K[1, 2] + .5) * sy - .5], [0, 0, 1.0]])


def mat4(K):
    M = np.eye(4); M[:3, :3] = K; return M


def convert(A, out, seq=None, frames_json=None, frames=None):
    A, out = Path(A), Path(out); seq = seq or A.name.split("__")[0]
    have = src_ids(A); ids = have
    fj = None
    if frames_json:
        fj = json.load(open(frames_json)); ids = sorted(int(f) for f in fj["frames"])
        miss = sorted(set(ids) - set(have))
        assert not miss, f"frames_json ids missing in {A}: {miss[:10]}"
    if frames:
        ids = sorted(frames); assert set(ids) <= set(have), f"--frames not in {A}"
    assert not (out.exists() and any(out.iterdir())), f"{out} exists and is not empty (never overwritten)"
    for d in ("color", "depth", "pose", "intrinsic/per_frame"):
        (out / d).mkdir(parents=True, exist_ok=True)
    Ks, sizes, stats = [], set(), dict(conf0_px=0, depth_px=0, no_conf=[])
    for i, f in enumerate(ids):
        j = json.load(open(A / f"frame_{f:05d}.json"))
        T = np.array(j["cameraPoseARFrame"], float).reshape(4, 4); K = np.array(j["intrinsics"], float).reshape(3, 3)
        assert np.isfinite(T).all() and abs(np.linalg.det(T[:3, :3]) - 1) < 1e-3, f"bad pose frame {f}"
        W, H = Image.open(A / f"frame_{f:05d}.jpg").size
        d = np.array(Image.open(A / f"depth_{f:05d}.png")); assert d.dtype == np.uint16, f"depth dtype {d.dtype} frame {f}"
        cp = A / f"conf_{f:05d}.png"
        if cp.is_file():
            conf = np.array(Image.open(cp)); assert conf.shape == d.shape
            stats["conf0_px"] += int(((conf == 0) & (d > 0)).sum()); d = np.where(conf == 0, 0, d).astype(np.uint16)
        else:
            stats["no_conf"].append(f)
        stats["depth_px"] += d.size; h, w = d.shape; sizes.add((W, H, w, h))
        shutil.copyfile(A / f"frame_{f:05d}.jpg", out / "color" / f"{i}.jpg")
        assert cv2.imwrite(str(out / "depth" / f"{i}.png"), d)
        np.savetxt(out / "pose" / f"{i}.txt", T @ F_CV4, fmt="%.10f")
        np.savetxt(out / "intrinsic" / "per_frame" / f"{i}.txt", mat4(k_depth(K, W, H, w, h)), fmt="%.10f")
        Ks.append(K)
    assert len(sizes) == 1, f"mixed jpg/depth sizes {sizes}"
    W, H, w, h = sizes.pop(); Ks = np.array(Ks)
    Km = np.eye(3); Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2] = (np.median(Ks[:, a, b]) for a, b in ((0, 0), (1, 1), (0, 2), (1, 2)))
    np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", mat4(k_depth(Km, W, H, w, h)), fmt="%.10f")
    np.savetxt(out / "intrinsic" / "intrinsic_color.txt", mat4(Km), fmt="%.10f")
    pcd = o3d.io.read_point_cloud(str(A / "pointcloud.pcd"))
    assert o3d.io.write_point_cloud(str(out / f"{seq}_vh_clean_2.ply"), pcd)
    s = w / W; dev = np.abs(Ks - Km)[:, [0, 0, 1], [0, 2, 2]] * s          # fx, cx, cy deviation in depth px
    meta = dict(seq=seq, source=str(A.resolve()), frames_json=str(frames_json) if frames_json else None,
                frames_json_set=fj.get("set") if fj else None, n_frames=len(ids), new_to_src=ids,
                n_copy_frames_unused=len(set(have) - set(ids)), jpg_wh=[W, H], depth_wh=[w, h],
                K_src_median=Km.tolist(), K_depth_median=k_depth(Km, W, H, w, h).tolist(),
                K_spread_depth_px=dict(fx_max=float(dev[:, 0].max()), cx_max=float(dev[:, 1].max()), cy_max=float(dev[:, 2].max()),
                                       n_fx_over_0p5=int((dev[:, 0] > .5).sum()),
                                       edge_shift_max_px=float((np.abs(Ks[:, 0, 0] - Km[0, 0]) / Km[0, 0]).max() * w / 2)),
                depth_conf0_zeroed_frac=stats["conf0_px"] / max(stats["depth_px"], 1), frames_without_conf=stats["no_conf"],
                n_points=len(pcd.points), pcd_header=open(A / "pointcloud.pcd", "rb").readline().decode(errors="replace").strip(),
                pose="cameraPoseARFrame(row-major c2w) @ diag(1,-1,-1,1)", depth="uint16 mm, conf==0 -> 0")
    json.dump(meta, open(out / "mc_adapter_meta.json", "w"), indent=1)
    return meta


# ---- E0 reproduction from the adapter output (ScanNet convention: w2c = inv(pose), no flip, K already depth-res) ----

def load_out(out, i, k="median"):
    out = Path(out)
    P = np.loadtxt(out / "pose" / f"{i}.txt")
    K = np.loadtxt(out / "intrinsic" / ("intrinsic_depth.txt" if k == "median" else f"per_frame/{i}.txt"))
    d = cv2.imread(str(out / "depth" / f"{i}.png"), -1)
    return P, K, d


def project_out(X, P, K):
    w2c = np.linalg.inv(P); Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]; zz = np.where(np.abs(z) > 1e-6, z, 1e-6)
    return K[0, 0] * Xc[:, 0] / zz + K[0, 2], K[1, 1] * Xc[:, 1] / zz + K[1, 2], z


def residuals_out(X, P, K, d, zbuf=False):
    """same measurement as conv_check.residuals (conv_check.py:63-76), from the adapter files."""
    h, w = d.shape; u, v, z = project_out(X, P, K)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (z > 0.1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h); idx = np.where(ok)[0]
    if zbuf and len(idx):
        o = np.lexsort((z[idx], vi[idx] * w + ui[idx])); idx = idx[o]
        key = vi[idx] * w + ui[idx]; idx = idx[np.r_[True, key[1:] != key[:-1]]]
    dv = d.astype(float)[vi[idx], ui[idx]] / 1000.0; val = dv > 0
    return dv[val] - z[idx][val], int(val.sum())


def e0_repro(out, A, conv_json, scene, k="median"):
    out = Path(out); meta = json.load(open(out / "mc_adapter_meta.json")); N = meta["n_frames"]
    sel = [int(i) for i in np.linspace(0, N - 1, 7)[1:-1]]                       # conv_check.py:94 on the same id order
    e0 = next(r for r in json.load(open(conv_json)) if r["scene"] == scene)
    src = [meta["new_to_src"][i] for i in sel]
    assert src == e0["frames"], f"frame selection differs: {src} vs E0 {e0['frames']}"
    pts = np.asarray(o3d.io.read_point_cloud(str(out / f"{meta['seq']}_vh_clean_2.ply")).points)
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from conv_check import usd_boxes   # sibling tool (box parsing only)
    boxes = sorted(usd_boxes(Path(A) / "roomplan" / "room.usdz"), key=lambda b: -np.prod(b["size"]))
    c20 = np.concatenate([b["corners"] for b in boxes])[np.linspace(0, 8 * len(boxes) - 1, 20).astype(int)]
    rp, rc, nv = [], [], 0
    for i in sel:
        P, K, d = load_out(out, i, k)
        r, n = residuals_out(pts, P, K, d, zbuf=True); rp.append(r); nv += n
        rc.append(residuals_out(c20, P, K, d)[0])
    rp, rc = np.concatenate(rp), np.concatenate(rc)
    v = e0["variants"]["ok"]
    res = dict(scene=scene, k=k, frames_new=sel, frames_src=src,
               pcd_med=[float(np.median(rp)), float(np.median(np.abs(rp)))], pcd_valid=nv,
               corner_med=[float(np.median(rc)), float(np.median(np.abs(rc)))],
               e0_pcd_med=v["pcd_med"], e0_pcd_valid=v["pcd_valid"], e0_corner_med=v["corner_med"])
    res["max_abs_diff_cm"] = 100 * max(abs(a - b) for a, b in zip(res["pcd_med"] + res["corner_med"], v["pcd_med"] + v["corner_med"]))
    res["pass_0p5cm"] = bool(res["max_abs_diff_cm"] <= 0.5)
    rp_path = out.parent / f"e0_repro_{k}.json"; assert not rp_path.exists(), f"{rp_path} exists (never overwritten)"
    json.dump(res, open(rp_path, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("convert"); c.add_argument("A"); c.add_argument("out"); c.add_argument("--seq")
    c.add_argument("--frames_json"); c.add_argument("--frames")
    e = sp.add_parser("e0"); e.add_argument("out"); e.add_argument("A"); e.add_argument("conv_json"); e.add_argument("scene")
    e.add_argument("--k", default="median", choices=("median", "per_frame"))
    a = ap.parse_args()
    if a.cmd == "convert":
        m = convert(a.A, a.out, a.seq, a.frames_json, [int(x) for x in a.frames.split(",")] if a.frames else None)
        print(json.dumps({k: m[k] for k in ("seq", "n_frames", "depth_wh", "K_spread_depth_px", "depth_conf0_zeroed_frac", "n_points")}))
    else:
        r = e0_repro(a.out, a.A, a.conv_json, a.scene, a.k)
        print(f"{r['scene']} k={r['k']} pcd {100*r['pcd_med'][0]:.2f}/{100*r['pcd_med'][1]:.2f} (E0 {100*r['e0_pcd_med'][0]:.2f}/{100*r['e0_pcd_med'][1]:.2f}) "
              f"valid {r['pcd_valid']} (E0 {r['e0_pcd_valid']}) corners {100*r['corner_med'][0]:.2f}/{100*r['corner_med'][1]:.2f} "
              f"(E0 {100*r['e0_corner_med'][0]:.2f}/{100*r['e0_corner_med'][1]:.2f}) maxdiff {r['max_abs_diff_cm']:.3f} cm pass {r['pass_0p5cm']}")


if __name__ == "__main__":
    main()
