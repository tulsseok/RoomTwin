"""Video step 6: Depth Pro 2 on the selected frames of a portrait phone video (0 model calls; local GPU).
Input = frame list (select.json) of sensor-landscape jpgs of any size;
output = the network's focal-normalised inverse depth sampled at the depth-pixel centres of a (H/7.5, W/7.5) grid (1440x1920 -> 192x256),
saved raw (inv_NNNNN.npy float32). Metric depth needs fx of the jpg: depth = fx / (W_upright * inv) (W_upright = jpg height), done later with
the SfM fx (build_scan.py). Orientation rule: rotate 90 deg clockwise to upright before inference, turn the prediction back.
usage: TORCH_HOME=<depthpro2 torch_home> infer_pro2_video.py <frames_dir> <select.json> <raw_dir> [window overlap] [--list kept|keyframes] [--skip-existing]
  --list keyframes: only the select.json "keyframes" (select_frames.py --keyframes N); default "kept".
  --skip-existing: frames whose inv_NNNNN.npy exists are kept and not recomputed; the others go through the network as ONE video stream
  in index order (the window context then spans only those frames; recorded in meta.json "resumed").
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from depth_pro_2.model import create_model_and_transforms

flags = [x for x in sys.argv[1:] if x.startswith("--")]
pos = [x for i, x in enumerate(sys.argv[1:]) if not x.startswith("--") and not (i > 0 and sys.argv[i] == "--list")]
lst = sys.argv[sys.argv.index("--list") + 1] if "--list" in sys.argv else "kept"
skip = "--skip-existing" in flags
frames_dir, sel, raw = Path(pos[0]), json.load(open(pos[1])), Path(pos[2])
window = int(pos[3]) if len(pos) > 3 else 32
overlap = int(pos[4]) if len(pos) > 4 else 8
raw.mkdir(parents=True, exist_ok=True)
all_ids = sel[lst]
ids = all_ids
im0 = Image.open(frames_dir / f"f_{ids[0]:05d}.jpg")
W, H = im0.size                     # sensor landscape, e.g. 1920 x 1080
GW, GH = int(round(W / 7.5)), int(round(H / 7.5))
done = {int(p.stem.split("_")[1]) for p in raw.glob("inv_*.npy")}
if skip:
    ids = [i for i in all_ids if i not in done]
    print(f"skip-existing: {len(all_ids) - len(ids)} of {len(all_ids)} {lst} frames already computed; {len(ids)} to run", flush=True)
elif done:
    print(f"note: {len(done)} raw files exist; the run restarts from the first frame and overwrites (video mode needs the window context)", flush=True)
hub = Path(torch.hub.get_dir()) / "checkpoints"   # unset TORCH_HOME -> the library silently downloads ~2 GB from the web
if not list(hub.glob("depthpro2-h-*.pt")):
    raise SystemExit(f"Depth Pro 2 weights not in {hub}: set ROOMTWIN_DEPTH_TORCH_HOME in config.env (its hub/checkpoints folder holds the .pt files)")
dev = torch.device("cuda")
net, transform = create_model_and_transforms("depthpro2-h", dev, None)
print(f"model depthpro2-h precision {net.precision} window {window} overlap {overlap} frames {len(ids)} jpg {W}x{H} grid {GW}x{GH}", flush=True)


def frames():
    for i in ids:
        im = np.asarray(Image.open(frames_dir / f"f_{i:05d}.jpg").convert("RGB"))
        assert im.shape == (H, W, 3), im.shape
        yield transform(np.ascontiguousarray(np.rot90(im, k=-1)))


rows = np.minimum(np.floor((np.arange(GH) + 0.5) * H / GH).astype(int), H - 1)
cols = np.minimum(np.floor((np.arange(GW) + 0.5) * W / GW).astype(int), W - 1)
t0 = time.time(); k = 0
for pred in net.infer_video(frames(), window, overlap, f_px=None, mode="buffered"):
    i = ids[k]
    inv = pred["inverse_depth"].float().cpu().numpy()
    assert inv.shape == (W, H), inv.shape
    inv = np.rot90(inv, k=1)
    np.save(raw / f"inv_{i:05d}.npy", inv[rows][:, cols].astype(np.float32))
    if k == 0 and "focallength_px" in pred:
        print("network focal (upright) px", float(pred["focallength_px"]), flush=True)
    k += 1
    if k % 64 == 0 or k == len(ids):
        print(f"{k}/{len(ids)} frames {time.time() - t0:.0f}s peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
assert k == len(ids), (k, len(ids))
json.dump({"W": W, "H": H, "GW": GW, "GH": GH, "W_upright": H, "window": window, "overlap": overlap, "n": k, "list": lst,
           "n_list": len(all_ids), "resumed": {"kept_existing": len(all_ids) - len(ids), "computed_now": len(ids)} if skip else None,
           "rule": "depth_m = fx_jpg / (W_upright * inv)"}, open(raw / "meta.json", "w"))
print(f"done {k} frames {time.time() - t0:.0f}s", flush=True)
