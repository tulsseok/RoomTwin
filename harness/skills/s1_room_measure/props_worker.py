"""Props from the stored stage-1 per-frame lists -> GroundingDINO + SAM masks -> depth points -> instances
(>= 2 frames) -> oriented 3D box -> best masked crop for TRELLIS. 0 model calls (local models only). General: no scene
names or coordinates; every number marked [arbitrary] is chosen by hand.
usage: python props_worker.py <pack.json> <cameras.json> <state.json> <out_dir>
env: HARNESS_PROPS_PY (torch, transformers, cv2); PYTHONPATH = HARNESS_SAM_SRC (segment_anything); HARNESS_SAM_CKPT."""
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from props import NOT_PROP, box_holding, is_attach, not_prop  # noqa: E402,F401  (one owner, numpy + stdlib only)

PACK, CAMS, STATE, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "crops").mkdir(exist_ok=True)
(OUT / "masks").mkdir(exist_ok=True)
import os  # noqa: E402
SAM_CKPT = os.environ.get("HARNESS_SAM_CKPT") or os.environ.get("GROUNDED_SAM_CKPT", "")   # settings file; the official segment_anything source on PYTHONPATH (HARNESS_SAM_SRC)
DINO_ID = "IDEA-Research/grounding-dino-tiny"
BOX_T, TEXT_T = 0.30, 0.25        # [arbitrary] DINO box / text thresholds
DEPTH_BAND = 0.12                 # [arbitrary] m, points kept around the mask's median depth
SAME_M = 0.25                     # [arbitrary] m, detections of one kind closer than this = one instance
MIN_FRAMES = 2                    # an item only when localised by mask + depth in >= 2 frames
MAX_FRAMES = 10                   # [arbitrary] frames per instance after the projection pass
OCC_TOL = 0.10                    # [arbitrary] m, occlusion tolerance of the projection pass
MAX_SIDE = 0.40                   # [arbitrary] m: a prop = graspable by one hand (largest side <= 40 cm)
MAX_SIDE_ATTACH = 0.30            # [arbitrary] m, largest side of a wall / face attachment (switch, outlet plate)
MERGE_ANY_M = 0.12                # [arbitrary] m, instances of different kind words closer than this = one item (two names for one thing)
CEIL_GAP = 0.25                   # [arbitrary] m, an item whose top is this close to the ceiling is a ceiling fixture, not a prop
BUILT_PAD = 0.03                  # [arbitrary] m, an instance whose centre lies in a built object's box (+pad) is already built
CROP_PX, CROP_MARGIN = 1024, 0.10  # TRELLIS input: square, object on black
# Large lane: detections LARGER than a prop (largest side > MAX_SIDE) are not dropped but grouped into
# "large" rows written to <out>/large.json BEFORE the projection pass (P1 joins this file before the planner call;
# loop.AgentRun.large_join). The prop rows are unchanged: large-only candidates and picture-sized boxes never enter them.
LARGE_ON = os.environ.get("HARNESS_LARGE_DETECTOR", "off") == "on"   # settings key (props.start passes it); off = the prop lane only
LARGE_ONLY_CLASSES = ["furniture-like stand"]   # NOT_PROP classes that are detected for the large lane only (frames,
                                                # stands, racks, tripods are objects of the room, not props)
LARGE_MIN_FRAMES = 2              # same line as MIN_FRAMES / api.RES_MIN_FRAMES (an add needs mask + depth in >= 2 frames)
LARGE_MIN_PTS = 50                # [arbitrary] depth points of one frame's mask for that frame to count as support
LARGE_JOIN_PAD = 0.10             # [arbitrary] m, a detection whose centre lies in a large instance's box (+pad) joins it
LARGE_MAX_SIDE = float(os.environ.get("HARNESS_RES_MAX_SIDE_M", "3.0"))  # = api.RES_MAX_SIDE_M (settings key, default 3.0; props.start passes it)
LARGE_CEIL_BAND = 1.0             # [arbitrary] m, a large row whose BOTTOM is within this of the ceiling hangs from it (fixture)
# NOT_PROP / ATTACH / not_prop / is_attach live in props.py (one owner);
# a kind outside NOT_PROP is a prop candidate and the geometric checks below (>= MIN_FRAMES, MAX_SIDE, CEIL_GAP, built box) decide.
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


pack = json.loads(PACK.read_text())
cd = json.loads(CAMS.read_text())
cams = {int(c["frame"]): c for c in cd["cameras"]}
ROT = int(cd.get("display_rot", 0))
state = json.loads(STATE.read_text())

# ---- 1. candidates from the stored per-frame lists
cands, refused = [], {}
for f, fr in pack["frames"].items():
    for t in fr["things"]:
        if t.get("ids"):
            continue
        if t.get("build_tag") != "object":                      # a furniture-category thing the list names with no box
            if not LARGE_ON:
                continue
            cands.append({"frame": int(f), "kind": t["kind"].lower(), "name": t["name"], "attach": False, "large_only": True})
            continue                                            # -> large lane only (the prop lane never took these)
        why = not_prop(t.get("kind", ""), t.get("name", ""))
        if why and (why not in LARGE_ONLY_CLASSES or not LARGE_ON):
            refused.setdefault(why, []).append(f"{f}:{t.get('name')}")
            continue
        cands.append({"frame": int(f), "kind": t["kind"].lower(), "name": t["name"], "attach": is_attach(t.get("kind", ""), t.get("name", "")),
                      "large_only": bool(why)})
        if why:                                                 # same record as before for the prop lane (refused there)
            refused.setdefault(why, []).append(f"{f}:{t.get('name')}")
no_pose = sorted({c["frame"] for c in cands if c["frame"] not in cams})   # frames left out of cameras.json (scan flag pose_unreliable) have no pose to lift a box into the room
if no_pose:
    refused["frame without a usable camera pose"] = [f"{c['frame']}:{c['name']}" for c in cands if c["frame"] not in cams]
    cands = [c for c in cands if c["frame"] in cams]
log("candidates", len(cands), "refused", {k: len(v) for k, v in refused.items()}, "frames without pose", len(no_pose))

# ---- models
dev = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: E402
proc = AutoProcessor.from_pretrained(DINO_ID, local_files_only=True)
dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID, local_files_only=True).to(dev).eval()
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402
sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(dev).eval()
pred = SamPredictor(sam)
log("models loaded on", dev)


def upright(im):
    return im.rotate(-ROT, expand=True) if ROT else im          # PIL rotate(-90) = clockwise


def box_up_to_stored(b, W, H):
    """upright (rotated clockwise by ROT) box -> stored-jpg box. Only 0 / 90 handled (others raise)."""
    if ROT == 0:
        return b
    if ROT != 90:
        raise ValueError(f"display_rot {ROT} not handled")
    u0, v0, u1, v1 = b                                          # upright u = H-1-y, v = x
    return [v0, H - 1 - u1, v1, H - 1 - u0]


def dino_boxes(img_up, phrase):
    text = phrase.lower().strip().rstrip(".") + "."
    inp = proc(images=img_up, text=text, return_tensors="pt").to(dev)
    with torch.no_grad():
        o = dino(**inp)
    r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=BOX_T, text_threshold=TEXT_T,
                                                    target_sizes=[img_up.size[::-1]])[0]
    return [(b.tolist(), float(s)) for b, s in zip(r["boxes"], r["scores"])]


_img_cache = {}


def load_frame(f):
    if f not in _img_cache:
        c = cams[f]
        im = Image.open(c["image"]).convert("RGB")
        dep = np.asarray(Image.open(c["depth"])).astype(np.float32) / 1000.0
        pm = Path(c.get("person_mask") or "")
        person = (np.asarray(Image.open(pm)) > 0) if pm.is_file() else None
        _img_cache.clear()
        _img_cache[f] = (im, dep, person)
    return _img_cache[f]


def sam_mask(im_np, box):
    pred.set_image(im_np)
    m, s, _ = pred.predict(box=np.asarray(box, float), multimask_output=True)
    k = int(np.argmax(s))
    return m[k], float(s[k])


def points_of(f, mask, dep, person):
    c = cams[f]
    W, H = c["width"], c["height"]
    dh, dw = dep.shape
    mk = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if person is not None and person.shape == mask.shape:
        mk &= ~person
    small = cv2.resize(mk.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
    vd, ud = np.nonzero(small & (dep > 0))
    if len(ud) < 4:
        return None
    z = dep[vd, ud]
    med = np.median(z)
    keep = np.abs(z - med) <= DEPTH_BAND
    ud, vd, z = ud[keep], vd[keep], z[keep]
    u = (ud + 0.5) * W / dw
    v = (vd + 0.5) * H / dh
    K = np.asarray(c["K"], float)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    P = np.c_[x, y, z, np.ones_like(z)] @ np.asarray(c["c2w_cv"], float).T
    return P[:, :3], float(med)


def detect(f, phrase, near_uv=None, allow_big=False):
    """-> list of detections (stored-jpg box, mask, score, points, median depth) for one frame and phrase.
    allow_big (large lane): boxes over a quarter of the picture are kept, tagged big=True (never prop rows)."""
    im, dep, person = load_frame(f)
    up = upright(im)
    W, H = im.size
    boxes = dino_boxes(up, phrase)
    out = []
    for b, s in boxes:
        bs = box_up_to_stored(b, W, H)
        if near_uv is not None:
            u, v = near_uv
            pad = 0.25 * max(bs[2] - bs[0], bs[3] - bs[1])
            if not (bs[0] - pad <= u <= bs[2] + pad and bs[1] - pad <= v <= bs[3] + pad):
                continue
        out.append((bs, s))
    if near_uv is not None and out:
        out = [min(out, key=lambda r: (((r[0][0] + r[0][2]) / 2 - near_uv[0]) ** 2 + ((r[0][1] + r[0][3]) / 2 - near_uv[1]) ** 2))]
    dets = []
    im_np = np.asarray(im)
    for bs, s in out:
        area = (bs[2] - bs[0]) * (bs[3] - bs[1])
        big = area > 0.25 * W * H                                 # [arbitrary] a box over a quarter of the picture is not a small item
        if big and not allow_big:
            continue
        mask, ms = sam_mask(im_np, bs)
        pr = points_of(f, mask, dep, person)
        if pr is None or len(pr[0]) < 4:
            continue
        dets.append({"frame": f, "box": [float(x) for x in bs], "dino": s, "sam": ms, "points": pr[0], "depth_m": pr[1],
                     "mask": mask, "mask_area": int(mask.sum()),
                     "touches_border": bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()), "big": big})
    return dets


# ---- 2. detections in the listed frames (all_dets = large lane input; dets = the prop lane input)
all_dets = []
for c in cands:
    got = detect(c["frame"], c["name"], allow_big=LARGE_ON)
    if not [d for d in got if not d["big"]]:                    # the prop lane fell back to the kind word when the name found nothing small
        got = got + detect(c["frame"], c["kind"], allow_big=LARGE_ON)
    for d in got:
        d.update(kind=c["kind"], name=c["name"], attach=c["attach"], large_only=c["large_only"])
        all_dets.append(d)
dets = [d for d in all_dets if not d["big"] and not d["large_only"]]
log("listed-frame detections", len(dets), "(prop lane);", len(all_dets), "(large lane)")


def large_lane(all_dets, ceil):
    """-> (rows, dropped). Detections of any phrase are grouped by place (centre inside an instance's 5-95 % box
    + LARGE_JOIN_PAD, largest point sets first); an instance is a row when its own masks give >= LARGE_MIN_PTS depth
    points in >= LARGE_MIN_FRAMES frames and its largest side exceeds the prop line MAX_SIDE. The phrases are hints only
    (the planner names the kind from the photos). Built-box test = props.unclaimed_large at P1 (measured state)."""
    L = []
    for d in sorted(all_dets, key=lambda d: -len(d["points"])):
        cen = np.median(d["points"], 0)
        for I in L:
            lo, hi = I["lo"] - LARGE_JOIN_PAD, I["hi"] + LARGE_JOIN_PAD
            if np.all((cen >= lo) & (cen <= hi)):
                I["dets"].append(d)
                break
        else:
            L.append({"dets": [d], "lo": np.percentile(d["points"], 5, 0), "hi": np.percentile(d["points"], 95, 0)})
    rows, dropped = [], []
    for I in L:
        sup = {}
        for d in I["dets"]:
            sup[d["frame"]] = max(sup.get(d["frame"], 0), len(d["points"]))
        frames = sorted(f for f, n in sup.items() if n >= LARGE_MIN_PTS)
        names = {}
        for d in I["dets"]:
            names[d["name"]] = names.get(d["name"], 0) + 1
        hint = max(names, key=names.get)
        rec = {"detector_hint": hint, "phrases": sorted(names), "frames": frames}
        if len(frames) < LARGE_MIN_FRAMES:
            if any(len(d["points"]) >= LARGE_MIN_PTS and d["big"] or d["large_only"] for d in I["dets"]):
                dropped.append(dict(rec, why=f"depth support in {len(frames)} frame (< {LARGE_MIN_FRAMES})"))
            continue
        P = np.concatenate([d["points"] for d in I["dets"] if d["frame"] in frames])
        lo, hi = np.percentile(P, 5, 0), np.percentile(P, 95, 0)
        core = P[np.all((P >= lo) & (P <= hi), 1)]
        (cx, cy), (w, d_), ang = cv2.minAreaRect(core[:, :2].astype(np.float32))
        z0, z1 = np.percentile(P[:, 2], 3), np.percentile(P[:, 2], 97)
        size = [float(w), float(d_), float(z1 - z0)]
        if max(size) <= MAX_SIDE:
            continue                                            # prop-sized: the prop lane's matter
        if max(size[:2]) > LARGE_MAX_SIDE:
            dropped.append(dict(rec, why=f"wider than {LARGE_MAX_SIDE} m: chained points, not one object", size=np.round(size, 2).tolist()))
            continue
        if ceil is not None and z0 > float(ceil) - LARGE_CEIL_BAND:
            dropped.append(dict(rec, why=f"bottom {z0:.2f} within {LARGE_CEIL_BAND} m of the ceiling: ceiling fixture", size=np.round(size, 2).tolist()))
            continue
        best = max(I["dets"], key=lambda d: d["mask_area"] * d["sam"])
        rows.append(dict(rec, id=f"large{len(rows):03d}", box_centre=np.round([cx, cy, (z0 + z1) / 2], 4).tolist(),
                         box_size_wdh=np.round(size, 4).tolist(), yaw_deg=float(ang), n_points=int(len(P)),
                         points_per_frame={str(f): int(sup[f]) for f in frames}, best_frame=best["frame"], best_box=best["box"]))
    return rows, dropped


_lr, _ld = large_lane(all_dets, pack.get("ceiling_z_stage1")) if LARGE_ON else ([], [])
(OUT / "large.json.tmp").write_text(json.dumps({
    "rule": {"MAX_SIDE (prop line)": MAX_SIDE, "LARGE_MIN_FRAMES": LARGE_MIN_FRAMES, "LARGE_MIN_PTS": LARGE_MIN_PTS,
             "LARGE_JOIN_PAD": LARGE_JOIN_PAD, "LARGE_MAX_SIDE": LARGE_MAX_SIDE, "LARGE_CEIL_BAND": LARGE_CEIL_BAND,
             "LARGE_ONLY_CLASSES": LARGE_ONLY_CLASSES, "params_arbitrary": True,
             "note": "detector phrases are hints only; built-box test and planner hand-off = props.unclaimed_large at P1"},
    "rows": _lr, "dropped": _ld}, indent=1, default=float) + "\n")
os.replace(OUT / "large.json.tmp", OUT / "large.json")      # whole file or none (P1 polls for it)
log("large lane: rows", len(_lr), "dropped", len(_ld), "-> large.json")
del all_dets                                                    # the big / large-only masks are not kept for the prop lane
                                                                # (replay with them kept: OOM at 12G in the projection pass)

# ---- 3. instances: same kind, 3D centroid within SAME_M
inst = []
for d in sorted(dets, key=lambda d: -d["dino"]):
    cen = np.median(d["points"], 0)
    for I in inst:
        if I["kind"] == d["kind"] and np.linalg.norm(I["centre"] - cen) < SAME_M:
            if all(x["frame"] != d["frame"] for x in I["dets"]):
                I["dets"].append(d)
                I["centre"] = np.median(np.concatenate([x["points"] for x in I["dets"]]), 0)
            break
    else:
        inst.append({"kind": d["kind"], "name": d["name"], "dets": [d], "centre": cen, "attach": d["attach"]})
log("instances", len(inst), "with >= 2 listed frames", sum(len(I["dets"]) >= 2 for I in inst))


def project(c, X):
    T = np.asarray(c["c2w_cv"], float)
    p = T[:3, :3].T @ (X - T[:3, 3])
    if p[2] <= 0.1:
        return None
    K = np.asarray(c["K"], float)
    u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
    return (u, v, float(p[2])) if 0 <= u < c["width"] and 0 <= v < c["height"] else None


# ---- projection pass: more frames for every instance (nearest first), then the >= 2 frames rule
for I in inst:
    have = {d["frame"] for d in I["dets"]}
    seen = []
    for f, c in cams.items():
        if f in have:
            continue
        pr = project(c, I["centre"])
        if pr is None:
            continue
        dep = np.asarray(Image.open(c["depth"])).astype(np.float32) / 1000.0
        dh, dw = dep.shape
        z = dep[min(dh - 1, int(pr[1] * dh / c["height"])), min(dw - 1, int(pr[0] * dw / c["width"]))]
        if z > 0 and z < pr[2] - OCC_TOL:
            continue                                            # something in front
        seen.append((pr[2], f, pr))
    for _, f, pr in sorted(seen)[: max(0, MAX_FRAMES - len(I["dets"]))]:
        for d in detect(f, I["kind"], near_uv=pr[:2]):
            cen = np.median(d["points"], 0)
            if np.linalg.norm(cen - I["centre"]) < SAME_M:
                d.update(kind=I["kind"], name=I["name"], from_projection=True)
                I["dets"].append(d)
    I["centre"] = np.median(np.concatenate([x["points"] for x in I["dets"]]), 0)
    log(I["kind"], I["name"], "frames", len(I["dets"]))


def built_box_hit(X):
    """host_box record only (the already-built decision is props.already_built on the measured state at P2); rows not yet
    measured when the worker started (stage-1 list rows: id + label, no pose) hold nothing."""
    return box_holding(X, state["objects"], BUILT_PAD)


N_MEASURED = sum(1 for o in state["objects"] if o.get("pose") is not None and o.get("size") is not None)
log("state rows with a measured box at worker start", N_MEASURED, "of", len(state["objects"]))


# ---- merge instances of different kind words that are one thing (centres within MERGE_ANY_M), larger frame count first
inst.sort(key=lambda I: -len(I["dets"]))
merged = []
for I in inst:
    for J in merged:
        if np.linalg.norm(I["centre"] - J["centre"]) < MERGE_ANY_M and I["attach"] == J["attach"]:
            have = {d["frame"] for d in J["dets"]}
            J["dets"] += [d for d in I["dets"] if d["frame"] not in have]
            J.setdefault("also_named", []).append(I["name"])
            break
    else:
        merged.append(I)
log("instances after cross-kind merge", len(merged), "of", len(inst))
inst = merged

# ---- 4. boxes, 5. crops
rows, dropped = [], []
n_by_kind = {}
for I in inst:
    frames = sorted({d["frame"] for d in I["dets"]})
    if len(frames) < MIN_FRAMES:
        dropped.append({"kind": I["kind"], "name": I["name"], "why": f"localised in {len(frames)} frame (< {MIN_FRAMES})", "frames": frames})
        continue
    P = np.concatenate([d["points"] for d in I["dets"]])
    lo, hi = np.percentile(P, 5, 0), np.percentile(P, 95, 0)
    core = P[np.all((P >= lo) & (P <= hi), 1)]
    (cx, cy), (w, d_), ang = cv2.minAreaRect(core[:, :2].astype(np.float32))
    z0, z1 = np.percentile(P[:, 2], 3), np.percentile(P[:, 2], 97)
    size = [float(w), float(d_), float(z1 - z0)]
    centre = np.array([cx, cy, (z0 + z1) / 2])
    hit = built_box_hit(centre)
    ceil = pack.get("ceiling_z_stage1")
    if ceil is not None and z1 > float(ceil) - CEIL_GAP and not I["attach"]:
        dropped.append({"kind": I["kind"], "name": I["name"], "why": f"top {z1:.2f} within {CEIL_GAP} m of the ceiling: ceiling fixture", "frames": frames})
        continue
    if max(size) > (MAX_SIDE_ATTACH if I["attach"] else MAX_SIDE):
        dropped.append({"kind": I["kind"], "name": I["name"], "why": f"box {np.round(size, 2).tolist()} m > {MAX_SIDE} m: not a prop", "frames": frames})
        continue
    k = n_by_kind.get(I["kind"], 0)
    n_by_kind[I["kind"]] = k + 1
    pid = ("Attach" if I["attach"] else "Prop") + "".join(w_.capitalize() for w_ in re.findall(r"[a-z]+", I["kind"])) + str(k)
    good = [d for d in I["dets"] if not d["touches_border"]] or I["dets"]
    best = max(good, key=lambda d: d["mask_area"] * d["sam"])
    im, _, _ = load_frame(best["frame"])
    a = np.asarray(im).copy()
    m = best["mask"]
    a[~m] = 0
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * CROP_MARGIN)) + 2
    cxp, cyp = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = np.zeros((side, side, 3), np.uint8)
    sx0, sy0 = cxp - side // 2, cyp - side // 2
    xa, ya = max(0, sx0), max(0, sy0)
    xb, yb = min(a.shape[1], sx0 + side), min(a.shape[0], sy0 + side)
    canvas[ya - sy0:yb - sy0, xa - sx0:xb - sx0] = a[ya:yb, xa:xb]
    crop = Image.fromarray(canvas)
    if ROT:
        crop = crop.rotate(-ROT, expand=True)                    # upright for TRELLIS
    crop = crop.resize((CROP_PX, CROP_PX), Image.LANCZOS)
    cp = OUT / "crops" / f"{pid}.png"
    crop.save(cp)
    # the photo crop (with background) for the figure
    pad = int(0.6 * max(x1 - x0, y1 - y0)) + 20
    ph = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)))
    (upright(ph)).save(OUT / "crops" / f"{pid}_photo_f{best['frame']:05d}.jpg", quality=92)
    Image.fromarray((m * 255).astype(np.uint8)).save(OUT / "masks" / f"{pid}_f{best['frame']:05d}.png")
    rows.append({"id": pid, "attach": I["attach"], "host_box": hit, "kind": I["kind"], "name": I["name"], "frames": frames, "also_named": I.get("also_named", []),
                 "frames_listed": sorted({d["frame"] for d in I["dets"] if not d.get("from_projection")}),
                 "n_points": int(len(P)), "box_centre": centre.round(4).tolist(), "box_size_wdh": np.round(size, 4).tolist(),
                 "yaw_deg": float(ang), "crop": str(cp), "crop_frame": best["frame"], "crop_box": best["box"],
                 "crop_touches_border": best["touches_border"], "dino_best": round(max(d["dino"] for d in I["dets"]), 3)})
    log("PROP", pid, I["name"], "frames", frames, "size", np.round(size, 3).tolist())

doc = {"rule": {"BOX_T": BOX_T, "TEXT_T": TEXT_T, "DEPTH_BAND": DEPTH_BAND, "SAME_M": SAME_M, "MIN_FRAMES": MIN_FRAMES, "MAX_FRAMES": MAX_FRAMES,
                "OCC_TOL": OCC_TOL, "MAX_SIDE": MAX_SIDE, "BUILT_PAD": BUILT_PAD, "state_rows_measured_at_start": [N_MEASURED, len(state["objects"])], "params_arbitrary": True,
                "models": {"detector": DINO_ID + " (HF cache, local)", "mask": "SAM ViT-H " + SAM_CKPT}},
       "candidates": len(cands), "refused_by_class": refused, "props": rows, "dropped": dropped}
(OUT / "instances.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
log("done: props", len(rows), "dropped", len(dropped))
