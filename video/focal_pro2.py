"""Video step 3: one focal length for the COLMAP camera from the Depth Pro 2 FOV head (0 model calls; local GPU).
Why: a forward-walking phone video does not constrain the focal in SfM (two keyframe sub-models of the same phone self-calibrated to
f = 1024 and 1655 px in one test), and the 35 mm-equivalent tag of the MOV refers to the 4:3 still, not to the 16:9 video. An independent
estimate from the Depth Pro 2 FOV head keeps one camera for the whole video.
How: N frames evenly spread over the select.json list (default the keyframes), each turned upright (rotate 90 deg clockwise, as
infer_pro2_video.py) and given ALONE to the network's FOV head (net.fov, depth_pro_2/network/fov.py); per-frame focal in pixels from the
shorter side (the network's own median_focal_length_px on one frame); f = median over the N frames. Focal in pixels does not change with
the 90 deg turn (square pixels), so f applies to the stored sensor-landscape jpg. cx, cy = image centre, k = 0 (COLMAP refines k).
Parameter: N = 8 [arbitrary; two frames of one video gave 1441 / 1470 px].
usage: TORCH_HOME=<depthpro2 torch_home> focal_pro2.py <frames_dir> <select.json> <out focal.json> [--n 8] [--list keyframes|kept]
   -> focal.json {f_px, per_frame, fix_f "f,cx,cy,0", W, H, n, list, rule}
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from depth_pro_2.model import create_model_and_transforms
from depth_pro_2.network.fov import median_focal_length_px

ap = argparse.ArgumentParser()
ap.add_argument("frames"); ap.add_argument("select"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=8); ap.add_argument("--list", default="keyframes")
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    raise SystemExit(f"{out} exists (never overwritten)")
sel = json.load(open(a.select))
ids = sel[a.list] or sel["kept"]
pick = [ids[int(round(i))] for i in np.linspace(0, len(ids) - 1, min(a.n, len(ids)))]
W, H = Image.open(Path(a.frames) / f"f_{pick[0]:05d}.jpg").size
hub = Path(torch.hub.get_dir()) / "checkpoints"   # unset TORCH_HOME -> the library silently downloads ~2 GB from the web
if not list(hub.glob("depthpro2-h-*.pt")) or not list(hub.glob("depthpro2-fov-*.pt")):
    raise SystemExit(f"Depth Pro 2 weights not in {hub}: set ROOMTWIN_DEPTH_TORCH_HOME in config.env (its hub/checkpoints folder holds the .pt files)")
dev = torch.device("cuda")
t0 = time.time()
net, transform = create_model_and_transforms("depthpro2-h", dev, None)
if net.fov is None:
    raise SystemExit("Depth Pro 2 model has no FOV head")
per = {}
with torch.no_grad():
    for i in pick:
        im = np.asarray(Image.open(Path(a.frames) / f"f_{i:05d}.jpg").convert("RGB"))
        assert im.shape == (H, W, 3), im.shape
        x = transform(np.ascontiguousarray(np.rot90(im, k=-1)))[None].to(dev)
        fov = net.fov(x)
        per[i] = float(median_focal_length_px(fov, *x.shape[-2:]))
        print(f"frame {i} focal {per[i]:.1f} px", flush=True)
f = float(np.median(list(per.values())))
res = {"f_px": round(f, 1), "fix_f": f"{f:.1f},{W / 2:.1f},{H / 2:.1f},0", "W": W, "H": H, "n": len(per), "list": a.list,
       "per_frame": {str(k): round(v, 1) for k, v in per.items()}, "spread_px": [round(min(per.values()), 1), round(max(per.values()), 1)],
       "seconds": round(time.time() - t0, 1),
       "rule": "median over N evenly spread frames of the Depth Pro 2 FOV head focal (each frame alone, upright); cx, cy = centre; k 0"}
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}))
