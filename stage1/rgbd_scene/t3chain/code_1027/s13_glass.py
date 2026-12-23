"""Glass-aware structure filter "1'" = filter 1 with extra wall planes from photo masks.
Why: filter 1 (s6.structure_planes) finds walls only from vertical-normal DEPTH points >= floor + 2.0 m; glass walls give
few such points, so thin boxes on glass walls stay.
1' = (a) the depth walls of filter 1, unchanged  +  (b) "mask walls": depth pixels (conf >= 1, = s2 cloud)
lying inside a STRUCTURAL GroundingDINO+SAM mask of frame set A ($T3_GSAM/<scene>/gsam, fixed 22-prompt
vocab 'full', reused; no new masks, 0 model calls, CPU), lifted to 3D, then the same vertical-plane RANSAC + patch split as
the depth walls (as s6_filter.structure_planes) but with NO height cut (the photo mask says "structure").
The box test (s6.box_struct_hit, t 0.15, d 0.10) and filter 2 (r 0.30) are unchanged; only the wall list grows.

Structural mask = the painted GSAM pixel's GroundingDINO phrase (paint rule of gsam_masks.py):
  excluded if any token of the phrase is a token of a furniture prompt of the vocab (chair table desk sofa bed storage
  cabinet television washing machine clothes dryer air conditioner sink refrigerator shelf lamp whiteboard picture frame
  floor; 'wall' left out because it is also structural); otherwise level 0 if it contains 'partition', level 1 if it
  contains 'door' or the token 'glass', level 2 if it contains 'divide' or 'curtain'.
  The vocab has no 'window' / 'door' / 'wall' prompt: windows and solid doors / wall panels are NOT covered (stated).
The one free choice = which structural classes [arbitrary, fixed before any 1' result, no tuning]:
  default   = levels <= 1  (glass partition + glass door)
  narrow    = level 0      (glass partition only)
  broad     = levels <= 2  (+ room divider + curtain)
Every other number is a fixed filter-1 value (voxel 0.05, normal radius 0.15, |n_z| <= 0.10, RANSAC 0.03 m / 1000 it /
<= 60 planes / >= 200 inliers, patch >= 50 cells of 10 cm).
Regression: the 1->2 row, the depth walls and the removed sets must equal the s12 outputs of the same run.
usage: <py> -I s13_glass.py <scene> <in_root> <old_eval_dir> <out_dir>   (refuses a non-empty out_dir)"""
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s12_eval as E12  # noqa: E402  (imports s10/s6/s7/s12_scene; evidence/row reused unchanged)
import s6_filter as F6  # noqa: E402
import s12_scene as SC  # noqa: E402

T = SC.T
GSAM_ROOT = SC.gsam_root(Path("T3_GSAM_not_set"))   # $T3_GSAM
FURN_TOKENS = {"chair", "table", "desk", "sofa", "bed", "storage", "cabinet", "television", "washing", "machine",
               "clothes", "dryer", "air", "conditioner", "sink", "refrigerator", "shelf", "lamp", "whiteboard",
               "picture", "frame", "floor"}
VARIANTS = {"default": 1, "narrow": 0, "broad": 2}    # max level included [arbitrary, fixed before results]


def phrase_level(p: str):
    toks = set(p.split())
    if toks & FURN_TOKENS:
        return None
    if "partition" in p:
        return 0
    if "door" in p or "glass" in toks:
        return 1
    if "divide" in p or "curtain" in p:
        return 2
    return None


def lift_mask_points(scene: str):
    """-> X (N,3) z-up points, lv (N,) level, fr (N,) source frame, stats."""
    from PIL import Image
    G = GSAM_ROOT / scene
    meta = json.loads((G / "scannet" / "mc_adapter_meta.json").read_text())
    if list(meta["jpg_wh"]) != list(T.PHOTO_WH):   # the scan's photo size
        raise SystemExit(f"{scene}: jpg_wh {meta['jpg_wh']} != scan photo size {T.PHOTO_WH}")
    n2s = meta["new_to_src"]
    dets = json.loads((G / "gsam" / "reconcile" / "detections_full.json").read_text())
    byf = defaultdict(list)
    for x in dets:
        if x["mask_px"] >= 400:     # config_masks.json overlap_rule min_mask_px
            byf[x["frame"]].append(x)
    if not set(byf) <= set(n2s):
        raise SystemExit(f"{scene}: detection frames outside new_to_src")
    Xs, Ls, Fs = [], [], []
    st = {"frames_A": len(n2s), "frames_with_struct_px": Counter(), "struct_px": Counter(), "phrases": Counter()}
    for new, src in enumerate(n2s):
        Pm = np.array(Image.open(G / "scannet" / "output" / "mask_gsam" / f"{new}.png"))
        phr = ["-"] + [x["phrase"] for x in sorted(byf[src], key=lambda x: x["conf"])]
        if Pm.max() >= len(phr):
            raise SystemExit(f"mask id/phrase mismatch frame {src}")
        lv_of = np.full(len(phr), 9, np.int8)
        for k in range(1, len(phr)):
            lv = phrase_level(phr[k])
            if lv is not None:
                lv_of[k] = lv
                st["phrases"][phr[k]] += 1
        if (lv_of == 9).all():
            continue
        X, uv = T.unproject(src, conf_min=1)
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, T.PHOTO_WH[0] - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, T.PHOTO_WH[1] - 1)
        lv = lv_of[Pm[vi, ui]]
        keep = lv <= 2
        if not keep.any():
            continue
        Xs.append(X[keep])
        Ls.append(lv[keep])
        Fs.append(np.full(int(keep.sum()), src, np.int32))
        for v in range(3):
            n = int((lv[keep] <= v).sum())
            if n:
                st["frames_with_struct_px"][v] += 1
                st["struct_px"][v] += n
    X = np.concatenate(Xs) if Xs else np.zeros((0, 3))
    L = np.concatenate(Ls) if Ls else np.zeros(0, np.int8)
    Fr = np.concatenate(Fs) if Fs else np.zeros(0, np.int32)
    st = {"frames_A": st["frames_A"], "frames_with_struct_px_by_maxlevel": dict(st["frames_with_struct_px"]),
          "struct_depth_px_by_maxlevel": dict(st["struct_px"]),
          "structural_phrase_frame_counts": dict(st["phrases"].most_common())}
    return X, L, Fr, st


def mask_walls(Xm: np.ndarray, fx: dict) -> dict:
    """Vertical planes of the lifted mask points. Copied from s6_filter.py:63-70,81-112 (wall part of structure_planes),
    changed: input = mask points, NO 'z >= floor + struct_height' cut; walls tagged src='mask'."""
    import open3d as o3d
    from scipy import ndimage
    o3d.utility.random.seed(0)
    if len(Xm) == 0:
        return {"walls": [], "n_vertical_pts": 0, "n_voxels": 0, "wall_planes_tried": 0}
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Xm))
    pc = pc.voxel_down_sample(fx["voxel_m"])
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=fx["normal_radius_m"], max_nn=30))
    X = np.asarray(pc.points)
    nz = np.abs(np.asarray(pc.normals)[:, 2])
    g = fx["grid_m"]
    Vm = nz <= fx["vert_nz_max"]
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
            walls.append({"src": "mask", "plane": tried - 1, "n": n.tolist(), "nh": nh.tolist(), "off_h": off_h,
                          "u_axis": u.tolist(), "u": [float(uu.min()), float(uu.max())],
                          "z_seen": [float(Y[:, 2].min()), float(Y[:, 2].max())],
                          "n_pts": int(len(Y)), "area_m2": round(ncell * g * g, 2),
                          "seg_xy": [(nh * off_h + u * uu.min()).tolist(), (nh * off_h + u * uu.max()).tolist()]})
    return {"walls": walls, "n_vertical_pts": int(Vm.sum()), "n_voxels": int(len(X)), "wall_planes_tried": tried}


def load_tally(scene: str) -> dict:
    """Visual / category label of each 1->2 extra box from an earlier labelling (analysis only)."""
    # settings key T3_TALLY (json {"extras_F1F2": {kind: [box names]}}); none -> {}
    # (every box then 'unlabeled', and results.json records the absence)
    import os
    src = os.environ.get("T3_TALLY", "")
    if not src:
        return {}
    d = json.loads(Path(src).read_text())
    out = {}
    for kind, names in d["extras_F1F2"].items():
        for n in names:
            out[n] = kind
    return out


def main():
    scene, in_root, old_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = SC.setup(scene, in_root)
    (out / "code_md5.txt").write_text("".join(
        f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p}\n" for p in
        [HERE / n for n in ("s13_glass.py", "s12_eval.py", "s12_scene.py", "s10_absorb.py", "s6_filter.py",
                            "s7_filter_figs.py", "t3common.py")]))
    fx = F6.P["F1_structure"]["fixed"]
    (out / "params.json").write_text(json.dumps(
        {"scene": scene, "in_root": str(in_root), "old_eval": str(old_dir), "F1_t": E12.T_F1, "F1_fixed": fx,
         "F2_r": E12.R_F2, "variants_max_level": VARIANTS, "furniture_tokens": sorted(FURN_TOKENS),
         "levels": {"0": "'partition'", "1": "'door' or token 'glass'", "2": "'divide' or 'curtain'"},
         "mask_conf_min": 1, "gsam": str(GSAM_ROOT / scene), "match": T.MATCH, "large_m": T.LARGE_M,
         "argv": sys.argv}, indent=1))
    doc = json.loads((in_root / "cutr" / "cutr_fused_zup.json").read_text())
    orig = [b for b in doc["boxes"] if b["kept"]]
    recs = {r["id"]: r for r in json.loads((in_root / "cutr" / "cutr_fused_arkit_records.json").read_text())}
    ref = SC.s0_boxes(in_root, "reference_boxes.json")   # None = no reference (recorded below)
    ref = ref if ref is not None else []
    S = F6.structure_planes(fx)
    old = json.loads((old_dir / "results.json").read_text())
    S_old = json.loads((old_dir / "structure_planes.json").read_text())
    E0 = E12.evidence(orig, recs, S)
    f1 = F6.f_struct(orig, E0, E12.T_F1)
    base = F6.f_support(f1, E0, E12.R_F2)
    r_base = E12.row("cutr_F1F2", f"1 (depth walls) t={E12.T_F1} -> 2 r={E12.R_F2}", base, ref)
    r_orig = E12.row("cutr_orig", "CuTR fusion", orig, ref)
    oldrows = {r["tag"]: r for r in old["rows"]}
    key = ("n_boxes_large", "pairs", "strict", "missing", "extra")
    reg = {"structure_planes_equal": S_old == json.loads(json.dumps(S)),
           "row_F1F2_equal": all(r_base[k] == oldrows["cutr_F1F2"][k] for k in key),
           "row_orig_equal": all(r_orig[k] == oldrows["cutr_orig"][k] for k in key),
           "removed_equal": sorted({b["name"] for b in orig} - {b["name"] for b in f1}) == old["removed"]["F1"] and
           sorted({b["name"] for b in f1} - {b["name"] for b in base}) == old["removed"]["F2"]}
    print("REGRESSION", json.dumps(reg), flush=True)
    if not all(reg.values()):
        raise SystemExit(f"regression failed {reg}")
    print("depth walls", len(S["walls"]), f"{time.time() - t0:.0f}s", flush=True)

    Xm, Lm, Fm, st = lift_mask_points(scene)
    print("mask points", len(Xm), json.dumps(st["struct_depth_px_by_maxlevel"]), f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "mask_points.npz", X=Xm.astype(np.float32), level=Lm, frame=Fm)
    tally = load_tally(scene)
    pair_old = {p["pred"]: p for p in r_base["pairs_detail"]}
    res = {"scene": scene, "n_frames": cfg["n_frames"], "mask_lift": st, "regression": reg,
           "n_depth_walls": len(S["walls"]), "rows": [r_orig, r_base], "variants": {}}
    absent = SC.absent_inputs(cfg) + ([] if tally else ["old visual tally (T3_TALLY empty)"])
    if absent:
        res["absent_inputs"] = absent
    base_names = {b["name"] for b in base}
    for vname, vmax in VARIANTS.items():
        MW = mask_walls(Xm[Lm <= vmax], fx)
        (out / f"mask_walls_{vname}.json").write_text(json.dumps(MW))
        S2 = dict(S, walls=S["walls"] + MW["walls"])
        Ev = E12.evidence(orig, recs, S2)
        f1v = F6.f_struct(orig, Ev, E12.T_F1)
        bv = F6.f_support(f1v, Ev, E12.R_F2)
        rv = E12.row(f"cutr_F1g_{vname}_F2", f"1' ({vname}: depth walls + mask walls) -> 2", bv, ref)
        res["rows"].append(rv)
        bvn = {b["name"] for b in bv}
        if not bvn <= base_names:
            raise SystemExit("1' kept a box that 1 removed (wall list only grows) -> bug")
        newly = sorted(base_names - bvn)
        nd = len(S["walls"])
        removed = []
        for b in base:
            if b["name"] not in newly:
                continue
            hit = Ev[b["name"]]["struct"][str(E12.T_F1)]
            wi = hit[1] if hit and hit[0] == "wall" else None
            p = pair_old.get(b["name"])
            removed.append({"name": b["name"], "large": max(b["size"]) >= T.LARGE_M, "size": b["size"], "c": b["c"],
                            "yaw": b["yaw"], "hit": hit, "mask_wall": None if wi is None or wi < nd else wi - nd,
                            "was_pair_with": p["ref"] if p else None, "pair_iou": p["iou"] if p else None,
                            "old_label": tally.get(b["name"], "small box (not tallied)" if max(b["size"]) < T.LARGE_M
                                                   else "unlabeled")})
        lost_pairs = sorted(set(pair_old) - {p["pred"] for p in rv["pairs_detail"]})
        new_ex = rv["extra_names"]
        res["variants"][vname] = {
            "max_level": vmax, "n_mask_walls": len(MW["walls"]), "mask_wall_planes_tried": MW["wall_planes_tried"],
            "n_mask_vertical_voxels": MW["n_vertical_pts"], "n_mask_voxels": MW["n_voxels"],
            "newly_removed": removed, "n_newly_removed": len(removed),
            "n_newly_removed_large": sum(r["large"] for r in removed),
            "lost_pairs_vs_1_2": lost_pairs, "missing_names": rv["missing_names"],
            "remaining_extras": {n: tally.get(n, "unlabeled") for n in new_ex},
            "remaining_extra_kinds": dict(Counter(tally.get(n, "unlabeled") for n in new_ex)),
            "removed_extra_kinds": dict(Counter(r["old_label"] for r in removed if r["large"] and not r["was_pair_with"]))}
        (out / f"boxes_F1g_{vname}_F2.json").write_text(json.dumps(bv, indent=0))
        print(f"{vname:8s} mask walls {len(MW['walls']):3d} | newly removed {len(removed)} (large "
              f"{res['variants'][vname]['n_newly_removed_large']}) | lost pairs {lost_pairs} | "
              f"{time.time() - t0:.0f}s", flush=True)
    old_ex = r_base["extra_names"]
    res["old_extras"] = {n: tally.get(n, "unlabeled") for n in old_ex}
    res["old_extra_kinds"] = dict(Counter(tally.get(n, "unlabeled") for n in old_ex))
    (out / "structure_planes_depth.json").write_text(json.dumps(S))
    (out / "boxes_orig.json").write_text(json.dumps(orig, indent=0))
    (out / "boxes_F1F2.json").write_text(json.dumps(base, indent=0))
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "desc", "boxes_large", "pairs", "strict_iou25", "missing", "extra", "all_boxes", "all_pairs",
                    "all_missing", "all_extra", "missing_names"])
        for r in res["rows"]:
            a = r["all_sizes"]
            w.writerow([r["tag"], r["desc"], r["n_boxes_large"], r["pairs"], r["strict"], r["missing"], r["extra"],
                        a["boxes"], a["pairs"], a["missing"], a["extra"], ";".join(r["missing_names"])])
    for r in res["rows"]:
        print(f"{r['tag']:24s} large {r['n_boxes_large']:3d} pair {r['pairs']:2d} strict {r['strict']:2d} "
              f"miss {r['missing']:2d} extra {r['extra']:3d} | miss {r['missing_names']}")
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
