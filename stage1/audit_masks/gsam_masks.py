"""gsam_masks (2D mask source of MaskClustering): GroundingDINO + SAM vit_h -> MaskClustering per-frame id pngs.
One GPU (CUDA_VISIBLE_DEVICES, else $ROOMTWIN_GPU, else 0), Grounded-SAM env, 0 text-model calls (GroundingDINO / SAM are local
vision nets), no src import.

Detector = tools/reconcile_detect.py, IMPORTED and run through its own main() (model loading and
prediction are inline in main), not copied; its sha256 and render_qc.py's are recorded.
Flags: --stride 1 (every frame of the frame-A copy = the adapter's frames), --vocab full --no-props (fixed vocabulary;
never the scene's RoomPlan categories), default thresholds box 0.32 / text 0.25.
reconcile_detect detects on the upright image and returns masks in the ORIGINAL orientation (unrotate_mask) at the
jpg size, saved as 1-bit PNGs = the adapter's color/ frame and K. MaskClustering resizes them to the depth grid (nearest).
Conversion here: labels dropped (class-agnostic); one id png per adapter frame (frames without detections -> all-zero png);
overlapping masks resolved by OVERLAP_RULE (the rule MaskClustering applies to CropFormer, mask_predict.py:104-113), fixed in
<work>/config_masks.json BEFORE the detector runs.
usage: <grounded-sam python> gsam_masks.py <A_copy> <scannet_dir> <work_dir>
           [--mask_out DIR] [--frames src_id,src_id]   (dry run: those frames only; masks then go to <work_dir>/mask_dry, not the scannet dir)
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

LEGACY_TOOLS = Path(os.environ.get("GSAM_LEGACY_TOOLS") or Path(__file__).resolve().parents[2] / "tools")   # folder of reconcile_detect.py
OVERLAP_RULE = dict(
    name="mc_mask_predict_paint_by_score",
    source="maskclustering_eb2d41c/mask_predict.py:104-113 (MaskClustering's own CropFormer overlap rule), applied to GroundingDINO scores",
    min_mask_px=400,                 # mask_predict.py:109 (full-res pixels, before painting)
    order="ascending detection score (reconcile_detect rec['conf'] = GroundingDINO logit), stable; later painted wins each pixel",
    ids="1..n in painting order, uint8 (assert n <= 255), 0 = no mask",
    arbitrary=True,
    note="GroundingDINO conf is a box-text score, not CropFormer's mask score; near-duplicate masks of one object leave slivers of the "
         "lower-scored mask (no new suppression threshold added)")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def paint(masks, scores, shape):
    """OVERLAP_RULE. masks: list of bool (H, W); returns uint8 id image and the per-mask id (0 = dropped)."""
    img = np.zeros(shape, np.uint8); ids = [0] * len(masks); mid = 1
    for k in np.argsort(np.asarray(scores, float), kind="stable"):
        if masks[k].sum() < OVERLAP_RULE["min_mask_px"]:
            continue
        assert mid <= 255, "more than 255 masks in one frame"
        img[masks[k]] = mid; ids[k] = mid; mid += 1
    return img, ids


def dry_scan(A, frames, work):
    """a scan dir with only the dry-run frames (symlinks); everything else linked as is."""
    d = work / "dry_scan"; d.mkdir()
    for e in A.iterdir():
        stem = e.name.split(".")[0]
        if e.name.startswith(("frame_", "depth_", "conf_")) and int(stem.split("_")[1]) not in frames:
            continue
        (d / e.name).symlink_to(e.resolve())
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("A"); ap.add_argument("scannet"); ap.add_argument("work"); ap.add_argument("--frames")
    ap.add_argument("--mask_out", help="id-png dir (default <scannet>/output/mask_gsam; e.g. mask_gsam_run2 for a determinism rerun)")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("ROOMTWIN_GPU") or "0")   # one GPU; before torch is imported
    A, sd, work = Path(a.A).resolve(), Path(a.scannet).resolve(), Path(a.work).resolve()
    meta = json.load(open(sd / "mc_adapter_meta.json")); new_of = {s: i for i, s in enumerate(meta["new_to_src"])}
    assert Path(meta["source"]) == A, f"adapter output is from {meta['source']}, not {A}"
    frames = [int(x) for x in a.frames.split(",")] if a.frames else None
    out_masks = work / "mask_dry" if frames else (Path(a.mask_out).resolve() if a.mask_out else sd / "output" / "mask_gsam")
    assert not out_masks.exists() and not (work / "config_masks.json").exists(), "previous output present (never overwritten)"
    work.mkdir(parents=True, exist_ok=True)
    det_out = work / "reconcile"
    argv = ["reconcile_detect.py", "--scan", None, "--out", str(det_out), "--stride", "1", "--vocab", "full", "--no-props", "--device", "cuda"]
    cfg = dict(tool="gsam_masks.py", detector=str(LEGACY_TOOLS / "reconcile_detect.py"), detector_sha256=sha256(LEGACY_TOOLS / "reconcile_detect.py"),
               render_qc_sha256=sha256(LEGACY_TOOLS / "render_qc.py"), detector_argv=argv[3:], vocab="full (fixed), props off",
               class_agnostic=True, overlap_rule=OVERLAP_RULE, A_copy=str(A), scannet_dir=str(sd), out_masks=str(out_masks),
               adapter_meta_sha256=sha256(sd / "mc_adapter_meta.json"), dry_run_frames=frames, python=sys.executable,
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    json.dump(cfg, open(work / "config_masks.json", "w"), indent=1)            # fixed before the detector runs
    scan = dry_scan(A, set(frames), work) if frames else A
    argv[2] = str(scan)
    sys.path.insert(0, str(LEGACY_TOOLS)); import reconcile_detect as RD     # imported, not copied or edited
    sys.argv = argv; rc = RD.main(); assert rc in (0, None), f"reconcile_detect rc {rc}"
    recs = json.load(open(det_out / "detections_full.json"))
    W, H = meta["jpg_wh"]; out_masks.mkdir(parents=True)
    todo = sorted(frames) if frames else meta["new_to_src"]
    stats = []
    for f in todo:
        rs = [r for r in recs if r["frame"] == f]
        ms = [np.array(Image.open(det_out / r["mask"])) > 0 for r in rs]
        assert all(m.shape == (H, W) for m in ms), f"mask shape != jpg {(H, W)} in frame {f}"
        img, ids = paint(ms, [r["conf"] for r in rs], (H, W))
        name = f"{new_of[f]}.png"
        Image.fromarray(img).save(out_masks / name)
        stats.append(dict(src=f, new=new_of[f], n_det=len(rs), n_kept=int(sum(i > 0 for i in ids)),
                          n_visible_ids=int(len(np.unique(img)) - 1), covered_frac=round(float((img > 0).mean()), 4)))
    json.dump(stats, open(work / ("mask_stats_dry.json" if frames else "mask_stats.json"), "w"), indent=1)
    print(json.dumps(dict(frames=len(stats), n_det=sum(s["n_det"] for s in stats), n_kept=sum(s["n_kept"] for s in stats),
                          n_visible_ids=sum(s["n_visible_ids"] for s in stats), out=str(out_masks))))


if __name__ == "__main__":
    main()
