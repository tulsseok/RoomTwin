"""S12 photo comparison - the CODE layer.

What this version is: per object x frame NUMBERS from the photo, the render at the same camera and the object's
photo mask region, turned into flags by fixed rules (agent = closed judgements, code = numbers).
What this version is NOT: the vision checker. A vision agent in its own session that
judges photo / render pairs is NOT built here (SKILL.md "Not built"; tools/visual_judge.py does it after a run). Factors this layer can see: missing, extra, count,
place, material (and shape only as 'the region changed but the object is still there'); it cannot judge parts,
doors or texture detail, and it needs objects whose colour separates them from what is behind them.
S12 only flags: no pose, yaw or size value is ever returned (a check reports; the cause stage corrects).
numpy + PIL only; 0 model calls. Every threshold below is [arbitrary], fixed before the first test run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SKILL = "s12_photo_compare"
FACTORS = ("missing", "extra", "count", "shape", "size", "place", "material")
MIN_MASK_PX = 80          # an object region smaller than this in a frame is not judged in that frame
DIFF_T = 0.10             # per-pixel photo-vs-render distance (RGB 0..1, max channel) above which a pixel changed
SAME_OK = 0.80            # share of unchanged region pixels at or above which the object is unchanged in that frame
GONE_T = 0.35             # share of unchanged region pixels below which the region no longer shows the object
COL_T = 0.12              # chromaticity distance under which a pixel has 'the object's colour'
NEW_BLOB_MIN = 0.30       # new same-colour area outside the region, as a share of the region, that counts as the object elsewhere
RECOLOUR_FILL = 0.60      # share of the region one new colour must fill for a material flag
FRAME_SHARE = 0.5         # a flag needs this share of the object's judged frames ...
FRAME_MIN = 2             # ... and at least this many frames (1 when the object is judged in one frame only)


def _img(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _mask(path, shape):
    from PIL import Image
    m = Image.open(path)
    if m.size != (shape[1], shape[0]):
        m = m.resize((shape[1], shape[0]), Image.NEAREST)
    a = np.asarray(m)
    return (a[..., 0] if a.ndim == 3 else a) > 0


def _chroma(x):
    """Brightness-free colour: rgb / (r + g + b) with a small floor (shading changes brightness, not this)."""
    return x / (x.sum(axis=-1, keepdims=True) + 0.05)


def _erode(m, k=2):
    out = m.copy()
    for _ in range(k):
        o = out.copy()
        o[1:, :] &= out[:-1, :]; o[:-1, :] &= out[1:, :]; o[:, 1:] &= out[:, :-1]; o[:, :-1] &= out[:, 1:]
        out = o
    return out


def frame_numbers(photo, render, mask, other_masks) -> dict | None:
    """Numbers of one object in one frame. photo / render float RGB, mask = its region in the photo."""
    core = _erode(mask)
    n = int(core.sum())
    if n < MIN_MASK_PX:
        return None
    diff = np.abs(photo - render).max(axis=-1)
    same = float((diff[core] < DIFF_T).mean())
    cp = np.median(_chroma(photo[core]), axis=0)                      # the object's colour in the photo
    obj_p = np.linalg.norm(_chroma(photo) - cp, axis=-1) < COL_T
    obj_r = np.linalg.norm(_chroma(render) - cp, axis=-1) < COL_T
    still = float(obj_r[core].mean())                                 # region pixels that still have the object's colour
    new = obj_r & ~obj_p & (diff >= DIFF_T) & ~mask                   # the object's colour where the photo did not have it
    for om in other_masks:                                            # ... but not inside another object's own region:
        new &= ~om                                                    # a change there belongs to THAT object's verdict
    new_share = float(new.sum()) / float(mask.sum())
    cr = np.median(_chroma(render[core]), axis=0)
    fill = float((np.linalg.norm(_chroma(render[core]) - cr, axis=-1) < COL_T).mean())   # one colour fills the region?
    ring = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = max(ys.min() - 12, 0), ys.max() + 13, max(xs.min() - 12, 0), xs.max() + 13
    ring[y0:y1, x0:x1] = True
    ring &= ~mask
    for om in other_masks:
        ring &= ~om
    bg = float((np.linalg.norm(_chroma(photo[ring]) - cr, axis=-1) < COL_T).mean()) if ring.sum() >= 20 else 0.0
    return {"px": n, "same": round(same, 4), "still_colour": round(still, 4), "new_share": round(new_share, 4),
            "render_fill": round(fill, 4), "render_like_surround": round(bg, 4),
            "colour_shift": round(float(np.linalg.norm(cr - cp)), 4)}


def frame_verdict(x: dict) -> str | None:
    """One frame's closed verdict from its numbers: None (unchanged) | count | place | material | missing | shape."""
    if x["same"] >= SAME_OK:
        return "count" if x["new_share"] >= NEW_BLOB_MIN else None
    if x["new_share"] >= NEW_BLOB_MIN:
        return "place"                                                # the object's colour shows up beside its region
    if x["same"] < GONE_T and x["still_colour"] < GONE_T:
        if x["render_fill"] >= RECOLOUR_FILL and x["render_like_surround"] < 0.5 and x["colour_shift"] >= COL_T:
            return "material"                                         # same region, one other colour, not the surround
        return "missing"
    return "shape" if x["still_colour"] >= 0.5 else "place"           # partly changed, object still there / partly gone


def compare(objects: list, frames: list, factors=FACTORS) -> dict:
    """objects [{"id", "label"}], frames [{"frame", "photo", "render", "masks": {id: png}}] -> {"flags": [{"object",
    "factor"}], "rows": per object x frame numbers + verdict, "not_checked": objects with no judged frame}.
    A factor is flagged for an object when FRAME_SHARE of its judged frames (>= FRAME_MIN) give that verdict;
    'missing' needs every changed frame to say missing (an object seen elsewhere in any frame was moved, not removed)."""
    bad = [f for f in factors if f not in FACTORS]
    if bad:
        raise ValueError(f"factors outside the closed list: {bad}")
    rows = {o["id"]: [] for o in objects}
    for fr in frames:
        photo, render = _img(fr["photo"]), _img(fr["render"])
        if render.shape != photo.shape:
            raise ValueError(f"frame {fr['frame']}: render {render.shape} != photo {photo.shape}")
        masks = {k: _mask(v, photo.shape) for k, v in (fr.get("masks") or {}).items()}
        for oid, m in masks.items():
            if oid not in rows:
                continue
            x = frame_numbers(photo, render, m, [om for k, om in masks.items() if k != oid])
            if x is not None:
                rows[oid].append(dict(x, frame=fr["frame"], verdict=frame_verdict(x)))
    flags, not_checked = [], []
    for o in objects:
        rs = rows[o["id"]]
        if not rs:
            not_checked.append(o["id"])
            continue
        need = max(1 if len(rs) == 1 else FRAME_MIN, int(np.ceil(FRAME_SHARE * len(rs))))
        votes = {}
        for r in rs:
            if r["verdict"]:
                votes[r["verdict"]] = votes.get(r["verdict"], 0) + 1
        changed = sum(votes.values())
        if changed < need:
            continue
        if votes.get("place", 0) >= 1 and votes.get("place", 0) + votes.get("missing", 0) + votes.get("shape", 0) >= need and "count" not in votes:
            pick = "place"
        else:
            pick = max(votes, key=lambda k: (votes[k], -FACTORS.index(k)))
        if pick in factors:
            flags.append({"object": o["id"], "factor": pick})
    return {"flags": flags, "rows": rows, "not_checked": not_checked, "mode": "code_layer_only",
            "params_arbitrary": {"DIFF_T": DIFF_T, "SAME_OK": SAME_OK, "GONE_T": GONE_T, "COL_T": COL_T, "NEW_BLOB_MIN": NEW_BLOB_MIN,
                                 "RECOLOUR_FILL": RECOLOUR_FILL, "FRAME_SHARE": FRAME_SHARE, "FRAME_MIN": FRAME_MIN}}


def write_evidence(room_dir, result: dict, version: int) -> list:
    """<room>/evidence/photo/<frame>/<object>.v<version>.json, one per judged object x frame (append-only)."""
    out = []
    flagged = {}
    for f in result["flags"]:
        flagged.setdefault(f["object"], []).append(f["factor"])
    for oid, rs in result["rows"].items():
        for r in rs:
            p = Path(room_dir) / "evidence" / "photo" / str(r["frame"]) / f"{oid}.v{version}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            n = 1
            while p.exists():
                n += 1
                p = p.with_name(f"{oid}.v{version}.r{n}.json")
            doc = {"producer": SKILL, "mode": result["mode"], "object": oid, "frame": r["frame"], "on_version": version,
                   "numbers": r, "object_flags": flagged.get(oid, [])}
            data = json.dumps(doc, indent=1, sort_keys=True) + "\n"
            with open(p, "x", encoding="utf-8") as fh:
                fh.write(data)
            out.append({"id": p.relative_to(Path(room_dir) / "evidence").as_posix(), "md5": hashlib.md5(data.encode()).hexdigest()})
    return out


def checker_patch(result: dict, objects: list) -> list:
    """Patch for store.apply_patch(room, "checker", ...): end_state per object from the CODE layer alone -
    still_wrong (a flag), not_checked (no judged frame). An unflagged object is NOT set to ok here: ok needs the
    vision checker and the whole-room physics pass."""
    flagged = {f["object"] for f in result["flags"]}
    patch = []
    for o in objects:
        if o["id"] in flagged:
            patch.append({"path": ["objects", o["id"], "end_state"], "value": "still_wrong"})
        elif o["id"] in result["not_checked"]:
            patch.append({"path": ["objects", o["id"], "end_state"], "value": "not_checked"})
    return patch
