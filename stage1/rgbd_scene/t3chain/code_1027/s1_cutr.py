"""Cubify Anything CuTR (rgbd weights, local) on all frames of the scan, then cross-frame fusion.
0 LLM calls; GPU. cutr_1014b: common.py conventions, model.py load/forward, b2b_fuse.py cluster/support rule.
Every fusion parameter is b2b_fuse.FUSE (score >= 0.25, assoc IoU 0.25, kept = seen in >= 3 frames; arbitrary there).
Output boxes -> Z-up yaw boxes (t3common). Refuses a non-empty out dir. Run by s12_cutr.py (needs CUBIFY_ROOT, CUTR_CKPT)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CUTR = Path(__import__("os").environ.get("T3_CUTR_DIR") or Path(__file__).resolve().parent.parent / "cutr_1014b")   # optional override of the CuTR helper folder
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(CUTR))
import t3common as T  # noqa: E402
import common as C  # noqa: E402
import b2b_fuse as F  # noqa: E402

SCENE = ""   # set by s12_cutr.py


def main():
    C.require("CUBIFY_ROOT", "CUTR_CKPT")
    out = Path(sys.argv[1])
    maxf = int(sys.argv[sys.argv.index("--max-frames") + 1]) if "--max-frames" in sys.argv else None
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    fids = list(range(T.N_FRAMES))[:maxf] if maxf else list(range(T.N_FRAMES))
    cfg = {"argv": sys.argv, "cutr_code": str(CUTR), "weights": str(C.WEIGHTS["rgbd"]),
           "weights_md5": C.md5_file(C.WEIGHTS["rgbd"]), "params": C.PARAMS, "fuse": F.FUSE, "frames": fids,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    import model as M
    import torch
    mdl, is_depth, info = M.load_model(C.WEIGHTS["rgbd"], "cuda")
    print("loaded", info, flush=True)
    t0 = time.time()
    for k, f in enumerate(fids):
        rec = M.run_frame(mdl, is_depth, C.prepare_frame(SCENE, f))
        (out / "frames" / f"frame_{f:05d}.json").write_text(json.dumps(rec))
        if k % 20 == 0:
            print(f"frame {f}: n_det {rec.get('n_det')} {time.time() - t0:.0f}s", flush=True)
    timing = {"n_frames": len(fids), "seconds": round(time.time() - t0, 1), "load": info,
              "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    del mdl
    # fusion (b2b_fuse rule; loader rewritten for all frames)
    dets, views = [], []
    thr = F.FUSE["score_thresh"]["value"]
    for f in fids:
        d = json.loads((out / "frames" / f"frame_{f:05d}.json").read_text())
        for k, x in enumerate(d["detections"]):
            if x["score"] >= thr:
                dets.append({"box": C.box_from_cutr_world(x), "frame": f, "k": k, "score": float(x["score"])})
        prep = C.prepare_frame(SCENE, f, with_images=False)
        views.append((f, prep["K_d0"], prep["c2w0"], C.load_depth_m(SCENE, f)))
    cl = F.cluster(dets)
    F.support(cl, dets, views)
    recs = [F.record(j, c, dets) for j, c in enumerate(cl)]
    boxes = []
    for r in recs:
        Rw = np.asarray(r["R"], float)
        b = T.arkit_axes_box(r["id"], r["center"], Rw.T, r["half"], "cutr", label=r["id"], kept=r["kept"],
                             n_frames_seen=r["n_frames_seen"], score_max=r["score_max"])
        boxes.append(b)
    doc = {"n_frames": len(fids), "n_detections_025": len(dets), "n_clusters": len(recs),
           "n_kept": sum(r["kept"] for r in recs), "timing": timing, "boxes": boxes}
    (out / "cutr_fused_zup.json").write_text(json.dumps(doc, indent=1))
    (out / "cutr_fused_arkit_records.json").write_text(json.dumps(recs))
    C.guard_no_lra()
    print(json.dumps({k: v for k, v in doc.items() if k != "boxes"}), flush=True)


if __name__ == "__main__":
    main()
