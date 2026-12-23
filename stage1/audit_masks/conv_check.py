"""conv_check: convention check, measurement only, CPU, 0 model calls, no src import.
Reprojects 20 RoomPlan object-box corners (roomplan/room.usdz, ARKit Y-up world) and the fused cloud (pointcloud.pcd) into 5 frame-A
frames per scene and compares z_cam with the depth PNG (uint16 mm, conf==0 -> invalid).
Convention under test: frame_*.json cameraPoseARFrame = row-major 4x4 c2w, ARKit cam (x right, y up, z back) -> OpenCV diag(1,-1,-1),
K (jpg, 1920x1440) scaled to the depth size with half-pixel centres. Wrong variants are run for contrast.
usage: python conv_check.py <out_dir> <scene>=<A_copy> [<scene>=<A_copy> ...]   -> <out_dir>/conv.md, <out_dir>/<scene>_overlay.png (no text)
"""
import json, re, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import open3d as o3d

F_CV = np.diag([1.0, -1.0, -1.0])
OBJ_RE = re.compile(r"assets/Parametric/(Chair|Storage|Table|Washerdryer|Sofa|Bed|Television|Refrigerator|Stove|Sink|Toilet|Bathtub|Oven|Dishwasher|Fireplace|Stairs)\w*/")


def usd_boxes(usdz):
    """object Cubes of room.usdz: corners (8,3) in the usdz world, from xformOp:transform (row-vector, translation = last row) and scale."""
    z = zipfile.ZipFile(usdz); out = []
    for n in sorted(z.namelist()):
        if not n.endswith(".usda") or not n.startswith("assets/Parametric/") or any(w in n for w in ("/Walls/", "/Floors/")):
            continue
        t = z.read(n).decode()
        for m in re.finditer(r'def Cube "(\w+)".*?xformOp:scale = \(([^)]*)\).*?xformOp:transform = \(\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(([^)]*)\)\s*\)', t, re.S):
            s = np.array([float(v) for v in m.group(2).split(",")])
            M = np.array([[float(v) for v in m.group(i).split(",")] for i in (3, 4, 5, 6)])
            loc = np.array([[sx, sy, sz, 1.0] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)]); loc[:, :3] *= s
            out.append(dict(name=n.split("/")[-1][:-5], size=s, corners=(loc @ M)[:, :3]))
    return out


def load_frame(A, f):
    j = json.load(open(A / f"frame_{f:05d}.json"))
    T = np.array(j["cameraPoseARFrame"], float).reshape(4, 4); K = np.array(j["intrinsics"], float).reshape(3, 3)
    d = np.array(Image.open(A / f"depth_{f:05d}.png"))
    cp = A / f"conf_{f:05d}.png"; conf = np.array(Image.open(cp)) if cp.is_file() else None
    return T, K, d, conf, Image.open(A / f"frame_{f:05d}.jpg")


def project(P, T, K, W, H, h, w, variant="ok"):
    """-> u, v (depth px), z_cam (m). variants: ok | w2c | noflip | colmajor | k_noscale | k_nohalf"""
    T = T.T if variant == "colmajor" else T
    R, C = T[:3, :3], T[:3, 3]
    if variant == "w2c":
        X = P @ R.T + C                      # pose read as world->cam
    else:
        X = (P - C) @ R                      # R^T (p - C)
    if variant != "noflip":
        X = X @ F_CV.T
    sx, sy = w / W, h / H
    if variant == "k_noscale":
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    elif variant == "k_nohalf":
        fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
    else:
        fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, (K[0, 2] + .5) * sx - .5, (K[1, 2] + .5) * sy - .5
    z = X[:, 2]; zz = np.where(np.abs(z) > 1e-6, z, 1e-6)
    return fx * X[:, 0] / zz + cx, fy * X[:, 1] / zz + cy, z


def residuals(P, T, K, d, conf, W, H, variant="ok", zbuf=False):
    h, w = d.shape
    u, v, z = project(P, T, K, W, H, h, w, variant)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (z > 0.1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    idx = np.where(ok)[0]; dm = d.astype(float) / 1000.0
    if conf is not None:
        dm = np.where(conf == 0, 0.0, dm)
    if zbuf and len(idx):   # keep the nearest point per depth pixel (visible surface)
        o = np.lexsort((z[idx], vi[idx] * w + ui[idx])); idx = idx[o]
        key = (vi[idx] * w + ui[idx]); first = np.r_[True, key[1:] != key[:-1]]; idx = idx[first]
    dv = dm[vi[idx], ui[idx]]
    val = dv > 0
    return dv[val] - z[idx][val], dict(n_in=int(len(idx)), n_valid=int(val.sum()))


def floor_y(pts):
    lo = np.percentile(pts[:, 1], 1); m = pts[:, 1] < lo + 0.6
    hist, e = np.histogram(pts[m, 1], bins=np.arange(lo, lo + 0.6, 0.01))
    k = int(np.argmax(hist)); return float((e[k] + e[k + 1]) / 2)


def med(r):
    return (float(np.median(r)), float(np.median(np.abs(r)))) if len(r) else (float("nan"), float("nan"))


def scene(name, A, out):
    A = Path(A)
    pts = np.asarray(o3d.io.read_point_cloud(str(A / "pointcloud.pcd")).points)
    boxes = usd_boxes(A / "roomplan" / "room.usdz")
    ids = sorted(int(p.stem.split("_")[1]) for p in A.glob("depth_*.png") if (A / f"frame_{int(p.stem.split('_')[1]):05d}.jpg").is_file())
    sel = [ids[int(i)] for i in np.linspace(0, len(ids) - 1, 7)[1:-1]]
    allc = np.concatenate([b["corners"] for b in boxes]) if boxes else np.zeros((0, 3))
    big = sorted(boxes, key=lambda b: -np.prod(b["size"]))
    c20 = np.concatenate([b["corners"] for b in big])[np.linspace(0, 8 * len(big) - 1, 20).astype(int)] if boxes else np.zeros((0, 3))
    fy = floor_y(pts)
    res = dict(scene=name, A=str(A), n_depth_frames=len(ids), frames=sel, n_boxes=len(boxes), n_pts=len(pts), floor_y=fy)
    # box bottom vs floor (Y up): per object box, bottom = min corner y
    res["box_bottom_minus_floor_cm"] = [round(100 * (float(b["corners"][:, 1].min()) - fy), 1) for b in boxes]
    var = {}
    for vname in ("ok", "w2c", "noflip", "colmajor", "k_noscale", "k_nohalf"):
        rp, rc, nin, nv, nz, ratio = [], [], 0, 0, [], []
        for f in sel:
            T, K, d, conf, im = load_frame(A, f); W, H = im.size
            r, st = residuals(pts, T, K, d, conf, W, H, vname, zbuf=True); rp.append(r); nin += st["n_in"]; nv += st["n_valid"]
            r2, _ = residuals(c20, T, K, d, conf, W, H, vname); rc.append(r2)
        rp, rc = np.concatenate(rp), np.concatenate(rc)
        var[vname] = dict(pcd_med=med(rp), pcd_in=nin, pcd_valid=nv, pcd_within10cm=float((np.abs(rp) < .1).mean()) if len(rp) else 0.0,
                          corner_med=med(rc), corner_n=int(len(rc)), corner_within10cm=float((np.abs(rc) < .1).mean()) if len(rc) else 0.0)
    res["variants"] = var
    res["pcd_header"] = open(A / "pointcloud.pcd", "rb").readline().decode(errors="replace").strip()
    # floor from depth (pcd-independent): back-project depth px of the 5 frames to the ARKit world, floor = mode of world y in the lowest 0.6 m band
    ys = []
    for f in sel:
        T, K, d, conf, im = load_frame(A, f); W, H = im.size; h, w = d.shape
        dm = d.astype(float) / 1000.0
        if conf is not None: dm = np.where(conf == 0, 0.0, dm)
        vv, uu = np.nonzero(dm > 0); z = dm[vv, uu]
        sx, sy = w / W, h / H
        x = (uu - ((K[0, 2] + .5) * sx - .5)) / (K[0, 0] * sx) * z; y = (vv - ((K[1, 2] + .5) * sy - .5)) / (K[1, 1] * sy) * z
        Xc = np.c_[x, y, z] @ F_CV.T                     # OpenCV -> ARKit cam
        ys.append((Xc @ T[:3, :3].T + T[:3, 3])[:, 1])
    ys = np.concatenate(ys); res["floor_y_depth"] = floor_y(np.c_[ys, ys, ys]) if len(ys) else float("nan")
    res["box_bottom_minus_depthfloor_cm"] = [round(100 * (float(b["corners"][:, 1].min()) - res["floor_y_depth"]), 1) for b in boxes]
    # depth scale / invalid
    inv = []; mx = 0; rat = []
    for f in sel:
        T, K, d, conf, im = load_frame(A, f); W, H = im.size
        inv.append(dict(f=f, hw=d.shape, dtype=str(d.dtype), zero=float((d == 0).mean()), conf0=float((conf == 0).mean()) if conf is not None else None,
                        dmax=int(d.max()), jpg=(W, H), cx_over_W=round(K[0, 2] / W, 3), cy_over_H=round(K[1, 2] / H, 3)))
        h, w = d.shape; u, v, z = project(pts, T, K, W, H, h, w); ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (z > .1) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & (d[np.clip(vi, 0, h - 1), np.clip(ui, 0, w - 1)] > 0)
        rat.append(np.median(d[vi[ok], ui[ok]].astype(float) / z[ok]))
    res["frame_info"] = inv; res["depth_over_zcam_median"] = float(np.median(rat))
    # overlay: 5 tiles, pcd points (coloured by z_cam) + box edges, no text
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    tiles = []
    for f in sel[:5]:
        T, K, d, conf, im = load_frame(A, f); W, H = im.size
        img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR); S = 640 / W
        img = cv2.resize(img, (640, int(H * S)))
        # project at 1920 res via the same code path using h,w = H,W (K scaling = identity)
        u, v, z = project(pts, T, K, W, H, H, W); ok = (z > .1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        zi = np.clip((z[ok] - 0.5) / 4.0, 0, 1); col = cv2.applyColorMap((zi * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
        for (x, y), c in zip(np.c_[u[ok], v[ok]][::3] * S, col[::3]):
            cv2.circle(img, (int(x), int(y)), 1, tuple(int(q) for q in c), -1)
        for b in boxes:
            u, v, z = project(b["corners"], T, K, W, H, H, W)
            for a, c in edges:
                if z[a] > .1 and z[c] > .1:
                    cv2.line(img, (int(u[a] * S), int(v[a] * S)), (int(u[c] * S), int(v[c] * S)), (255, 255, 255), 2)
        tiles.append(img)
    cv2.imwrite(str(Path(out) / f"{name}_overlay.png"), np.hstack(tiles))
    return res


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    R = [scene(s.split("=")[0], s.split("=")[1], out) for s in sys.argv[2:]]
    json.dump(R, open(out / "conv.json", "w"), indent=1, default=str)
    L = ["# E0 conv_check (measurement only; CPU, 0 model calls)", "",
         "Residual = depth PNG (mm/1000, conf==0 dropped) at the projected pixel minus z_cam, m. pcd: nearest point per depth pixel. 5 frames/scene (evenly spaced A ids). corners: 20 of the object-box corners (evenly spaced over all object boxes by volume).", "",
         "| scene | frames | boxes | pcd med res cm (signed / abs) | pcd valid | within 10cm | corners med res cm (signed / abs) | corners within 10cm | depth/z_cam | box bottom - pcd floor cm (median) | box bottom - depth floor cm (median) | pcd header |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R:
        v = r["variants"]["ok"]; bb = r["box_bottom_minus_floor_cm"]
        L.append(f"| {r['scene']} | {r['frames']} | {r['n_boxes']} | {100*v['pcd_med'][0]:.1f} / {100*v['pcd_med'][1]:.1f} | {v['pcd_valid']}/{v['pcd_in']} | {v['pcd_within10cm']:.2f} | {100*v['corner_med'][0]:.1f} / {100*v['corner_med'][1]:.1f} | {v['corner_within10cm']:.2f} | {r['depth_over_zcam_median']:.3f} | {np.median(bb) if bb else float('nan'):.1f} | {np.median(r['box_bottom_minus_depthfloor_cm']) if bb else float('nan'):.1f} | {r['pcd_header'][:60]} |")
    L += ["", "## Variants (wrong conventions, contrast): pcd median |res| cm / valid / within10cm", "", "| scene | " + " | ".join(R[0]["variants"]) + " |", "|---|" + "---|" * len(R[0]["variants"])]
    for r in R:
        L.append(f"| {r['scene']} | " + " | ".join(f"{100*x['pcd_med'][1]:.1f} / {x['pcd_valid']} / {x['pcd_within10cm']:.2f}" for x in r["variants"].values()) + " |")
    L += ["", "## Per-frame depth / intrinsics", ""]
    for r in R:
        L.append(f"- {r['scene']} ({r['A']}): floor_y(pcd)={r['floor_y']:.3f} m; box bottoms-floor cm={r['box_bottom_minus_floor_cm']}")
        for i in r["frame_info"]:
            L.append(f"  - f{i['f']}: depth {i['hw']} {i['dtype']} max {i['dmax']} zero {i['zero']:.3f} conf0 {i['conf0']} jpg {i['jpg']} cx/W {i['cx_over_W']} cy/H {i['cy_over_H']}")
    (out / "conv.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
