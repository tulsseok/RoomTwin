"""Detect objects in the scan photos (GroundingDINO + SAM), independent of RoomPlan, and lift them to 3D with the depth.

The scene is not changed: only detections (json) and masks (png) are written.

  <grounded-sam python> tools/reconcile_detect.py --scan <scan> --out <dir> --stride 4
Needs GROUNDED_SAM_ROOT (Grounded-Segment-Anything clone), GROUNDED_SAM_CKPT (SAM ViT-H .pth), GROUNDING_DINO_CKPT (Swin-T .pth).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

for _k in ("GROUNDED_SAM_ROOT", "GROUNDED_SAM_CKPT", "GROUNDING_DINO_CKPT"):
    if not os.environ.get(_k) or not Path(os.environ[_k]).exists():
        raise SystemExit(f"{_k}={os.environ.get(_k) or '<unset>'} does not exist: set it in config.env")
GSAM = Path(os.environ["GROUNDED_SAM_ROOT"])
SAM_CKPT, DINO_CKPT = os.environ["GROUNDED_SAM_CKPT"], os.environ["GROUNDING_DINO_CKPT"]
sys.path.insert(0, str(GSAM))
sys.path.insert(0, str(GSAM / "GroundingDINO"))
sys.path.insert(0, str(GSAM / "segment_anything"))

import groundingdino.datasets.transforms as GDT  # noqa: E402
from groundingdino.util.inference import load_model, predict  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402

# Phone frames are often stored lying on their side (rot 90); GroundingDINO gives useless boxes on such images, so detection
# runs on the upright image. render_qc.upright_rot is the one source of the rotation.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_qc import upright_rot  # noqa: E402

# "complement" holds only what RoomPlan cannot capture by design (thin things on walls, transparent building parts): asking again
# for floor-standing furniture only adds duplicates and false detections. "full" = a general indoor list.
VOCABS = {
    "complement": [
        "wall-mounted television", "flat screen on wall",
        "glass partition wall", "room divider",
        "floor lamp", "standing lamp",   # fan phrases: tools/vocab_props_indoor.json (--props)
        "desk lamp", "small appliance",   # monitor phrases: tools/vocab_props_indoor.json
    ],
    "full": [
        "chair", "table", "desk", "sofa", "bed", "storage cabinet", "wall cabinet",
        "television", "washing machine", "clothes dryer", "air conditioner",
        "sink", "refrigerator", "shelf", "lamp", "curtain",
        "glass partition", "glass door", "room divider", "whiteboard", "picture frame",
        "floor lamp",   # fans, monitors: props file
    ],
}


# --- upright rotation ---------------------------------------------------------
# Convention: upright = PIL `img.rotate(-rot, expand=True)` (as render_qc). The functions below only do the inverse of that
# rotation. rot is 0/90/180/270 and can differ per frame.

_GD_TRANSFORM = GDT.Compose([GDT.RandomResize([800], max_size=1333), GDT.ToTensor(),
                             GDT.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_frame_upright(path: Path, rot: int):
    """-> original array, upright array, DINO input tensor of the upright image
    (same pre-processing as groundingdino.util.inference.load_image, on the rotated PIL image instead of a path)."""
    pil = Image.open(path).convert("RGB")
    up = pil.rotate(-rot, expand=True) if rot else pil
    return np.asarray(pil), np.asarray(up), _GD_TRANSFORM(up, None)[0]


def unrotate_xyxy(xyxy: np.ndarray, rot: int, W: int, H: int) -> np.ndarray:
    """Box in upright image coordinates -> original frame coordinates. W, H = ORIGINAL width / height.
    Inverse for the upright point (xu, yu): 90 -> (yu, H-xu), 180 -> (W-xu, H-yu), 270 -> (W-yu, xu)."""
    if rot % 360 == 0:
        return xyxy.copy()
    x0, y0, x1, y1 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    if rot % 360 == 90:
        pts = np.stack([y0, H - x0, y1, H - x1], 1)
    elif rot % 360 == 180:
        pts = np.stack([W - x0, H - y0, W - x1, H - y1], 1)
    elif rot % 360 == 270:
        pts = np.stack([W - y0, x0, W - y1, x1], 1)
    else:
        raise ValueError(f"rot must be a multiple of 90, got {rot}")
    return np.stack([np.minimum(pts[:, 0], pts[:, 2]), np.minimum(pts[:, 1], pts[:, 3]),
                     np.maximum(pts[:, 0], pts[:, 2]), np.maximum(pts[:, 1], pts[:, 3])], 1)


def unrotate_mask(m: np.ndarray, rot: int) -> np.ndarray:
    """Mask in upright image coordinates -> original frame coordinates (multiples of 90 deg: lossless)."""
    k = (rot % 360) // 90
    return m if k == 0 else np.rot90(m, k=k)


def rotate_xyxy(xyxy: np.ndarray, rot: int, W: int, H: int) -> np.ndarray:
    """Box in original frame coordinates -> upright image coordinates (inverse of unrotate_xyxy). W, H = ORIGINAL width / height.
    90 -> (H-y, x), 180 -> (W-x, H-y), 270 -> (y, W-x)."""
    if rot % 360 == 0:
        return xyxy.copy()
    x0, y0, x1, y1 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
    if rot % 360 == 90:
        pts = np.stack([H - y0, x0, H - y1, x1], 1)
    elif rot % 360 == 180:
        pts = np.stack([W - x0, H - y0, W - x1, H - y1], 1)
    elif rot % 360 == 270:
        pts = np.stack([y0, W - x0, y1, W - x1], 1)
    else:
        raise ValueError(f"rot must be a multiple of 90, got {rot}")
    return np.stack([np.minimum(pts[:, 0], pts[:, 2]), np.minimum(pts[:, 1], pts[:, 3]),
                     np.maximum(pts[:, 0], pts[:, 2]), np.maximum(pts[:, 1], pts[:, 3])], 1)


def mask_rel(vocab: str, frame: int, k: int) -> str:
    """Path of a SAM mask, relative to the folder of the detection json. k = index of the detection inside its frame (= order of the
    records of that frame in the json). One folder per vocab, so that full and complement do not overwrite each other."""
    return f"masks/{vocab}/{int(frame):05d}_{int(k):02d}.png"


def save_mask(path: Path, m: np.ndarray) -> None:
    """1-bit PNG in the original frame orientation and resolution (mode '1', lossless)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(m, dtype=bool)).save(path, optimize=True)


def masks_only(a, predictor) -> int:
    """Recompute only the SAM masks of the given (frame, k) detections of an existing detection json without masks -> masks/.
    No new detection: bbox_px of the json (original coordinates) is turned upright, so SAM sees the same orientation as in main()."""
    det_json = Path(a.det_json)
    vocab = det_json.stem.split("detections_", 1)[-1]
    recs = json.loads(det_json.read_text())
    by_frame: dict[int, list] = {}
    for r in recs:
        by_frame.setdefault(int(r["frame"]), []).append(r)
    want: dict[int, list[int]] = {}
    for s in a.masks_for:
        f, k = (int(x) for x in s.split(":"))
        want.setdefault(f, []).append(k)
    n = 0
    for f, ks in sorted(want.items()):
        rs = by_frame.get(f, [])
        bad = [k for k in ks if not 0 <= k < len(rs)]
        if bad:
            print(f"ERROR: frame {f} has {len(rs)} detections in {det_json.name}; no index {bad}", file=sys.stderr)
            return 2
        rot = upright_rot(a.scan, f)
        src, src_up, _ = load_frame_upright(a.scan / f"frame_{f:05d}.jpg", rot)
        H, W = src.shape[:2]
        xyxy_up = rotate_xyxy(np.array([rs[k]["bbox_px"] for k in ks], dtype=np.float64), rot, W, H)
        predictor.set_image(src_up)
        tb = predictor.transform.apply_boxes_torch(torch.as_tensor(xyxy_up, dtype=torch.float32),
                                                   src_up.shape[:2]).to(a.device)
        masks, _, _ = predictor.predict_torch(point_coords=None, point_labels=None, boxes=tb, multimask_output=False)
        masks = masks[:, 0].cpu().numpy()
        for k, m in zip(ks, masks):
            save_mask(det_json.parent / mask_rel(vocab, f, k), unrotate_mask(m, rot) if rot % 360 else m)
            n += 1
    print(f"masks-only: {n} mask(s) -> {det_json.parent / 'masks' / vocab}")
    return 0


def load_frame_meta(scan: Path, idx: int):
    J = json.loads((scan / f"frame_{idx:05d}.json").read_text())
    T = np.array(J["cameraPoseARFrame"], dtype=np.float64).reshape(4, 4)
    K = np.array(J["intrinsics"], dtype=np.float64).reshape(3, 3)
    return T, K


def frame_resolution(scan: Path, fallback=(1920, 1440)):
    """RGB frame size (W, H) of the scan, read once from the first JPEG header (do not call in a hot loop). The frame json has no
    size field and the principal point is up to 10 px off the image centre, so 2*cx / 2*cy cannot be used."""
    ps = sorted(scan.glob("frame_*.jpg"))
    if ps:
        try:
            with Image.open(ps[0]) as im:
                return im.size
        except Exception as e:
            print(f"WARNING: cannot read the size of {ps[0]} ({type(e).__name__}: {e})")
    print(f"WARNING: no frame size found in {scan}: using {fallback[0]}x{fallback[1]}")
    return fallback


def unproject(depth: np.ndarray, conf: np.ndarray, T: np.ndarray, K: np.ndarray, res=(1920, 1440)):
    """depth (HxW, m) -> point map in the room frame + valid mask.  room = ARKit (x, -z, y).
    res = RGB size (W, H) the intrinsics refer to (frame_resolution(), read once by the caller)."""
    h, w = depth.shape
    rw, rh = res
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    U = (u + 0.5) * float(rw) / w
    V = (v + 0.5) * float(rh) / h
    d = np.stack([(U - K[0, 2]) / K[0, 0], -(V - K[1, 2]) / K[1, 1], -np.ones_like(U)], -1)
    Pw = (d * depth[..., None]) @ T[:3, :3].T + T[:3, 3]
    room = np.stack([Pw[..., 0], -Pw[..., 2], Pw[..., 1]], -1)
    return room, (depth > 0.3) & (depth < 6.0) & (conf >= 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--box-threshold", type=float, default=0.32)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crops", action="store_true", help="save a thumbnail per detection")
    ap.add_argument("--vocab", choices=sorted(VOCABS), default="complement",
                    help="complement = only what RoomPlan cannot capture (default) / full = general indoor list")
    # the full vocab also asks for indoor small props (data file); --no-props = furniture and structure only
    ap.add_argument("--props", action=argparse.BooleanOptionalAction, default=True,
                    help="add the small-prop phrases of tools/vocab_props_indoor.json to full (default on)")
    ap.add_argument("--masks-for", nargs="+", metavar="FRAME:K",
                    help="masks only: recompute the SAM masks of these detections of --det-json (frame, index k in the frame) -> <json folder>/masks/<vocab>/")
    ap.add_argument("--det-json", type=Path, help="detection json of --masks-for")
    ap.add_argument("--extra-phrases", type=Path, help="phrases added to the vocab (JSON list / {phrases|labels|objects} / one per line), "
                    "e.g. the scene's stage-1 or planner label set; none = the fixed prompt")
    a = ap.parse_args()
    if a.masks_for:
        if not a.det_json or not a.det_json.is_file():
            print(f"ERROR: --masks-for needs an existing --det-json (got {a.det_json})", file=sys.stderr)
            return 2
        sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(a.device)
        return masks_only(a, SamPredictor(sam))
    a.out.mkdir(parents=True, exist_ok=True)
    res = frame_resolution(a.scan)   # read once, for unproject
    crop_dir = a.out / "crops"
    if a.crops:
        crop_dir.mkdir(exist_ok=True)

    props = list(json.loads((Path(__file__).with_name("vocab_props_indoor.json")).read_text())["phrases"]) \
        if (a.vocab == "full" and a.props) else []
    import gsam_phrases  # noqa: E402  (tools/ is sys.path[0]; stdlib only)
    phrases = gsam_phrases.build(VOCABS[a.vocab], props, gsam_phrases.read_extra(a.extra_phrases) if a.extra_phrases else None)
    # GroundingDINO truncates captions at 256 tokens: more than ~40 phrases must be split into several predict() calls per frame
    # (N chunks x one DINO forward; SAM still once). Fixed 35-phrase chunks; lower PROMPT_CHUNK if the phrases get longer.
    PROMPT_CHUNK = 35
    prompts = [" . ".join(phrases[i:i + PROMPT_CHUNK]) for i in range(0, len(phrases), PROMPT_CHUNK)]
    print(f"vocab[{a.vocab}] {len(phrases)} phrases in {len(prompts)} prompt chunk(s): {' | '.join(prompts)}")
    frames = sorted(int(p.stem.split("_")[1]) for p in a.scan.glob("frame_*.jpg"))[:: a.stride]
    if not frames:
        # no frames (wrong scan path, empty folder): stop with rc 2 before loading models, no json is written (an empty json would
        # read as "0 detections")
        print(f"ERROR: no frame_*.jpg under {a.scan} (stride {a.stride}) — nothing to detect", file=sys.stderr)
        return 2
    dino = load_model(str(GSAM / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"),
                      DINO_CKPT, device=a.device)
    sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(a.device)
    predictor = SamPredictor(sam)

    records = []
    for n, i in enumerate(frames):
        # DINO and SAM both see only the UPRIGHT image (their coordinates must agree). Boxes and masks are turned back to the
        # original orientation at the end (multiples of 90 deg: lossless); depth / conf, intrinsics and pose stay in the original one.
        rot = upright_rot(a.scan, i)   # per frame
        src, src_up, img = load_frame_upright(a.scan / f"frame_{i:05d}.jpg", rot)
        outs = [predict(model=dino, image=img, caption=pr, box_threshold=a.box_threshold,
                        text_threshold=a.text_threshold, device=a.device) for pr in prompts]   # one call per chunk
        boxes = torch.cat([o[0] for o in outs]); logits = torch.cat([o[1] for o in outs]); det_phrases = [p for o in outs for p in o[2]]
        if len(boxes) == 0:
            continue
        H, W = src.shape[:2]            # original (depth, intrinsics, pose)
        Hu, Wu = src_up.shape[:2]       # upright (the models)
        cxcywh = boxes.numpy() * np.array([Wu, Hu, Wu, Hu])
        xyxy_up = np.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                            cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], 1)
        predictor.set_image(src_up)
        tb = predictor.transform.apply_boxes_torch(torch.as_tensor(xyxy_up, dtype=torch.float32),
                                                   src_up.shape[:2]).to(a.device)
        masks, _, _ = predictor.predict_torch(point_coords=None, point_labels=None,
                                              boxes=tb, multimask_output=False)
        masks = masks[:, 0].cpu().numpy()
        xyxy = unrotate_xyxy(xyxy_up, rot, W, H)
        masks_up = masks   # upright, for the crops
        masks = np.stack([unrotate_mask(m, rot) for m in masks]) if rot % 360 else masks

        depth = np.array(Image.open(a.scan / f"depth_{i:05d}.png")).astype(np.float32) / 1000.0
        conf = np.array(Image.open(a.scan / f"conf_{i:05d}.png"))
        T, K = load_frame_meta(a.scan, i)
        room, valid = unproject(depth, conf, T, K, res)
        dh, dw = depth.shape

        for k, (m, ph, lg, bb) in enumerate(zip(masks, det_phrases, logits.numpy(), xyxy)):
            small = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((dw, dh), Image.NEAREST)) > 127
            sel = small & valid
            pts = room[sel]
            rec = dict(frame=int(i), phrase=ph, conf=float(lg), bbox_px=bb.tolist(),
                       mask_px=int(m.sum()), depth_px=int(sel.sum()))
            # keep the SAM mask: 1-bit PNG, original orientation, full resolution (key = frame, k)
            save_mask(a.out / mask_rel(a.vocab, i, k), m)
            rec["mask"] = mask_rel(a.vocab, i, k)

            # Signal for transparent things: when the depth inside the mask and in the ring just outside is practically the same, the
            # sensor did not see that surface (glass) and the depth belongs to the background behind it.
            from scipy.ndimage import binary_dilation
            ring = binary_dilation(small, iterations=3) & ~binary_dilation(small, iterations=1)
            din, dout = depth[small & valid], depth[ring & valid]
            if din.size >= 20 and dout.size >= 20:
                rec["depth_in"] = float(np.median(din))
                rec["depth_ring"] = float(np.median(dout))
                rec["depth_step"] = float(np.median(dout) - np.median(din))

            if a.crops:
                # saved crops are upright; bbox_px / centroid / aabb_* in the json stay in the original orientation (as depth,
                # intrinsics and pose)
                x0, y0, x1, y1 = [int(v) for v in xyxy_up[k]]
                pad = 12
                crop = Image.fromarray(src_up[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad])
                crop.thumbnail((320, 320))
                name = f"{i:05d}_{k:02d}.jpg"
                crop.save(crop_dir / name, quality=82)
                rec["crop"] = f"crops/{name}"
                # SAM mask cutout (black background), upright mask masks_up[k]
                cutout = np.array(src_up)
                cutout[~masks_up[k]] = 0
                cutout_img = Image.fromarray(cutout[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad])
                cutout_img.thumbnail((512, 512))
                mask_name = f"{i:05d}_{k:02d}_cutout.png"
                cutout_img.save(crop_dir / mask_name)
                rec["cutout"] = f"crops/{mask_name}"
            if len(pts) >= 30:
                # the mask can also hold background behind glass: keep only points near the median distance
                dd = np.linalg.norm(pts - np.array([T[0, 3], -T[2, 3], T[1, 3]]), axis=1)
                keep = np.abs(dd - np.median(dd)) < 0.6
                p = pts[keep]
                if len(p) >= 25:
                    rec["centroid"] = p.mean(0).round(4).tolist()
                    rec["aabb_min"] = np.percentile(p, 2, axis=0).round(4).tolist()
                    rec["aabb_max"] = np.percentile(p, 98, axis=0).round(4).tolist()
                    rec["n_pts"] = int(len(p))
            records.append(rec)
        if n % 10 == 0:
            print(f"  [{n+1}/{len(frames)}] frame {i}: {len(masks)} det", flush=True)

    (a.out / f"detections_{a.vocab}.json").write_text(json.dumps(records, indent=1))
    lifted = sum(1 for r in records if "centroid" in r)
    print(f"frames {len(frames)}  detections {len(records)}  lifted-to-3D {lifted}")
    print("->", a.out / f"detections_{a.vocab}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
