"""Step c0 (read-only on the scan): scan integrity over all frames + reference / RoomPlan boxes (when the scene has them) +
coordinate checks. 0 model calls, CPU.
  integrity = pose rigid, K finite, RGB size, depth uint16 of one size, conf {0,1,2}.
  reference = LR-A (LiteReality-Agent) final Room.py SHELL objects (s12_scene.lra_shell_boxes); RoomPlan = raw room.usdz boxes.
  checks    = SHELL vs RoomPlan same name (IoU, centre distance, yaw difference mod 90), depth floor vs SHELL floor_z.
usage: <py> -I s12_inputs.py <scene> <out_root>   (writes <out_root>/s0, refuses a non-empty s0)"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s12_scene as SC  # noqa: E402

T = SC.T


def integrity() -> dict:
    rep = {"frames": T.N_FRAMES, "bad": []}
    # photo / depth size = the scan's own (frame 0 depth; T.PHOTO_WH from s12_scene.setup)
    with Image.open(T.SCAN / "depth_00000.png") as im0:
        dwh = im0.size
    zero_frac, conf_hist, dmax, kfx = [], np.zeros(3, int), [], []
    for f in range(T.N_FRAMES):
        fj = T.frame_json(f)
        M = T.c2w_arkit(fj)
        K = T.K_full(fj)
        R = M[:3, :3]
        if not (np.isfinite(M).all() and np.isfinite(K).all()):
            rep["bad"].append([f, "non-finite pose/K"])
        if abs(np.linalg.det(R) - 1) > 1e-3 or np.abs(R.T @ R - np.eye(3)).max() > 1e-3 or np.abs(M[3] - [0, 0, 0, 1]).max() > 1e-6:
            rep["bad"].append([f, "pose not rigid / bottom row"])
        with Image.open(T.SCAN / f"frame_{f:05d}.jpg") as im:
            if im.size != tuple(T.PHOTO_WH) or im.mode != "RGB":
                rep["bad"].append([f, f"rgb {im.size} {im.mode}"])
        D = np.array(Image.open(T.SCAN / f"depth_{f:05d}.png"))
        cf = T.load_conf(f)
        if D.shape != (dwh[1], dwh[0]) or D.dtype != np.uint16 or cf.shape != (dwh[1], dwh[0]):
            rep["bad"].append([f, f"depth {D.shape} {D.dtype} conf {cf.shape}"])
        u = np.unique(cf)
        if not set(u.tolist()) <= {0, 1, 2}:
            rep["bad"].append([f, f"conf values {u}"])
        conf_hist += np.bincount(cf.ravel(), minlength=3)[:3]
        zero_frac.append(float((D == 0).mean()))
        dmax.append(float(D.max()) / 1000)
        kfx.append(K[0, 0])
    rep.update(depth_zero_frac_median=float(np.median(zero_frac)), depth_zero_frac_max=float(np.max(zero_frac)),
               depth_max_m_median=float(np.median(dmax)), depth_max_m_max=float(np.max(dmax)),
               conf_share={k: round(float(v / conf_hist.sum()), 4) for k, v in zip((0, 1, 2), conf_hist)},
               fx_min=float(min(kfx)), fx_max=float(max(kfx)))
    return rep


def main():
    scene, root = sys.argv[1], Path(sys.argv[2])
    out = root / "s0"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = SC.setup(scene, root)
    rep = {"scene": scene, "cfg": {k: str(v) for k, v in cfg.items()}}
    rep["integrity"] = integrity()
    # reference kind 'none' / no RoomPlan -> those files are NOT written (absent recorded below)
    ref = shell_meta = outside = miss = None
    if cfg["ref"] == "lra_shell":
        ref, shell_meta = SC.lra_shell_boxes(cfg)
        outside = SC.lra_outside_shell(cfg, {r["name"] for r in ref})
        miss = SC.answer_missing(cfg)
    elif cfg["ref"] != "none":
        raise SystemExit(f"s12_inputs: reference kind {cfg['ref']} is not known")
    rp = T.roomplan_boxes() if cfg.get("roomplan") else None
    for name, obj in (("reference_boxes.json", ref), ("roomplan_boxes.json", rp), ("lra_outside_shell.json", outside),
                      ("answer_missing.json", miss), ("shell_meta.json", shell_meta)):
        if obj is not None:
            (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    rn = {r["name"]: r for r in ref or []}
    chk = []
    for b in rp or []:
        if b["name"] in rn:
            r = rn[b["name"]]
            dy = (b["yaw"] - r["yaw"]) % 90.0
            chk.append({"name": b["name"], "bev_dist_m": round(T.bev_dist(b, r), 3), "dz_m": round(b["c"][2] - r["c"][2], 3),
                        "iou": round(T.iou3d(b, r), 3), "yaw_diff_mod90": round(min(dy, 90 - dy), 2),
                        "size_rp": [round(x, 3) for x in b["size"]], "size_ref": [round(x, 3) for x in r["size"]]})
    rep["shell_vs_roomplan_same_name"] = chk
    P, _ = T.unproject(T.N_FRAMES // 2, conf_min=2, stride=2)
    rep["mid_frame_points_z_p01"] = round(float(np.percentile(P[:, 2], 1)), 3)
    rep["shell_floor_z"] = shell_meta["floor_z"] if shell_meta else None
    rep["n_ref"] = len(ref) if ref is not None else None
    rep["n_ref_large"] = sum(max(r["size"]) >= T.LARGE_M for r in ref) if ref is not None else None
    rep["n_roomplan"] = len(rp) if rp is not None else None
    rep["n_outside_shell"] = len(outside) if outside is not None else None
    rep["n_answer_missing"] = len(miss) if miss is not None else None
    if SC.absent_inputs(cfg):
        rep["absent"] = SC.absent_inputs(cfg)
    (out / "s0_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("shell_vs_roomplan_same_name", "cfg")}, indent=0))
    for c in chk:
        print(c)


if __name__ == "__main__":
    main()
