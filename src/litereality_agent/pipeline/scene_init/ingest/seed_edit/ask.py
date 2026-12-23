"""seed_edit VLM check: frame-A photos with boxes drawn -> ONE tool-free model call per item group.

Rule: measurements are candidate sources only; existence and count are decided here by the VLM, every decision is
logged. Geometry (boxes, cut positions) never comes from this module's answer except
the split call's unit marks, which cells.py lifts with depth.

Call: `claude -p` with NO tools (--tools ""), no MCP (--strict-mcp-config), no user/plugin settings
(--setting-sources project, cwd = the call dir), images as base64 content blocks over stream-json stdin.
NOT the agent/tools/_vlm.py helper (providers/claude.py runs bypassPermissions). Subscription only:
ANTHROPIC_API_KEY is removed from the child env (no metered API). Model $HARNESS_MODEL (default claude-opus-5-5), effort
$LR_CLAUDE_EFFORT (COST-RELEVANT).
$LR_SEED_ASK_PROVIDER / $LR_AGENT_PROVIDER = codex -> codex_vision (seed_edit/codex_call.py,
Codex $LR_CODEX_MODEL / $LR_CODEX_EFFORT); unset = Claude as above.
Per call dir: prompt.txt, view_<k>.jpg, cmd.json, stdout.jsonl, stderr.txt, reply.txt, parsed.json (Codex: codex_* files).
mock: a dict {item_id: answer} answers instead of the CLI (tests; nothing is executed).
Frame: layout SHELL Z-up world (= surfaces.py / evidence.py); photos: frame-A copy only.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np

# COST-RELEVANT (subscription).
MODEL = os.environ.get("HARNESS_MODEL") or "claude-opus-5-5"
GROUP_K = 8  # items per call (cap per round)
N_VIEWS = 3  # 2-3 frame-A photos per call
VIS_FRAC = 1 / 3  # (arbitrary, routing only) a box "is in" a view if >= 1/3 of its 27 samples are visible
VIS_TOL_M = 0.10               # = surfaces.FREE_TOL_M occlusion tolerance
MAX_SIDE_PX = 1024             # legacy split crop thumbnail (1024, 1024)
# Existing boxes are drawn white on a black halo, under the marked boxes: thin grey lines were nearly invisible on photos and
# the VLM re-accepted one desk several times.
COLORS = {"seed": (255, 255, 255), "seed_halo": (0, 0, 0), "add": (255, 127, 14), "resize": (31, 119, 180), "split": (44, 160, 44)}
SYSTEM = ("You inspect photos of a scanned room for a 3D reconstruction pipeline. Coloured outlines are drawn on "
          "the photos. Answer only with the requested JSON object, no other text.")


# ---- boxes / cameras ----
def corners(box: dict) -> np.ndarray:
    """8 corners of a Z-up box {center, size [along yaw, across, height], yaw deg}."""
    c, s = np.asarray(box["center"], float), np.asarray(box["size"], float)
    y = math.radians(float(box["yaw"]))
    u, v, w = np.array([math.cos(y), math.sin(y), 0]), np.array([-math.sin(y), math.cos(y), 0]), np.array([0, 0, 1.0])
    return np.array([c + a * s[0] / 2 * u + b * s[1] / 2 * v + d * s[2] / 2 * w
                     for d in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def samples(box: dict) -> np.ndarray:
    """27 points on a 3x3x3 grid inside the box (0.8 of each side)."""
    c, s = np.asarray(box["center"], float), np.asarray(box["size"], float)
    y = math.radians(float(box["yaw"]))
    u, v = np.array([math.cos(y), math.sin(y), 0]), np.array([-math.sin(y), math.cos(y), 0])
    g = (-0.4, 0.0, 0.4)
    return np.array([c + a * s[0] * u + b * s[1] * v + np.array([0, 0, d * s[2]]) for a in g for b in g for d in g])


def rgb_cam(scan, f: int):
    """(K, R_cv, C) at jpg resolution: world -> OpenCV camera (surfaces.load_cam + F_CV)."""
    from . import surfaces as S
    K, R, C = S.load_cam(scan, f)
    return K, S.F_CV @ R.T, C


def project(cam, X: np.ndarray):
    K, Rcv, C = cam
    pc = (np.asarray(X, float) - C) @ Rcv.T
    z = pc[:, 2]
    zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return np.c_[K[0, 0] * pc[:, 0] / zz + K[0, 2], K[1, 1] * pc[:, 1] / zz + K[1, 2]], z


def visible(points: np.ndarray, K, E, D, tol: float = VIS_TOL_M, z_near: float | None = None) -> np.ndarray:
    """Per point, ONE frame: projects into the depth map with valid depth and is not occluded (body).
    z_near (camera depth of the box's nearest corner): occluded only by a surface nearer than the box itself, so a
    sample inside an opaque box is not hidden by that box's own front face."""
    P = np.c_[points, np.ones(len(points))] @ E.T
    zc = P[:, 2]
    h, w = D.shape
    ok = zc > 1e-3
    u = np.full(len(points), -1); v = np.full(len(points), -1)
    u[ok] = np.round(K[0, 0] * P[ok, 0] / zc[ok] + K[0, 2]).astype(int)
    v[ok] = np.round(K[1, 1] * P[ok, 1] / zc[ok] + K[1, 2]).astype(int)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    m = np.zeros(len(points)); m[ok] = D[v[ok], u[ok]] / 1000.0
    ref = zc if z_near is None else np.minimum(zc, z_near)
    return ok & (m > 0) & (m - ref > -tol)


def view_scores(box: dict, ids: list[int], frames: dict, floor: float = VIS_FRAC) -> dict[int, float]:
    """frame id -> visible fraction of the box's 27 samples (only frames >= floor and > 0; default floor VIS_FRAC = unchanged).
    floor 0 (vote.tie_views, $LR_TIE_MULTIVIEW): every frame where some of the box projects inside the image with depth support."""
    X, C8 = samples(box), np.c_[corners(box), np.ones(8)]
    out = {}
    for k, f in enumerate(ids):
        zn = float((C8 @ frames["E"][k].T)[:, 2].min())
        if zn <= 0.05:   # the camera is inside / behind the box
            continue
        fr = float(visible(X, frames["K"][k], frames["E"][k], frames["depth"][k], z_near=zn).mean())
        if fr >= floor and fr > 0:
            out[f] = round(fr, 3)
    return out


def plan_groups(items: list[dict], scores: dict[str, dict], k: int = GROUP_K, n_views: int = N_VIEWS) -> tuple[list, list]:
    """Items in rank order -> calls of <= k items and <= n_views photos. Per round, over the next k items: greedy
    photos, each adding the most not-yet-shown items (ties: more items seen twice, then visible fraction, then frame
    id); the first photo must show the head item. Members = the round's items shown in >= 1 photo; the rest wait.
    Items seen in no frame -> `unobserved` (logged by the caller, never dropped silently)."""
    unobserved = [it["id"] for it in items if not scores.get(it["id"])]
    rest = [it["id"] for it in items if scores.get(it["id"])]
    groups = []
    while rest:
        head = rest[:k]
        views: list[int] = []
        while len(views) < n_views:
            shown = {i: sum(f in scores[i] for f in views) for i in head}
            pool = set(scores[head[0]]) if not views else {f for i in head for f in scores[i]} - set(views)
            if not pool:
                break
            best = min(pool, key=lambda f: (-sum(1 for i in head if f in scores[i] and shown[i] == 0),
                                            -sum(1 for i in head if f in scores[i] and shown[i] == 1),
                                            -sum(scores[i].get(f, 0) for i in head), f))
            if views and not any(best in scores[i] for i in head):
                break
            views.append(best)
        members = [i for i in head if any(f in scores[i] for f in views)]
        groups.append({"items": members, "views": views})
        rest = [i for i in rest if i not in members]
    return groups, unobserved


# ---- per-object close-ups for the audit's name question ----
# With whole frames only, the VLM answered "Not visible in these views" for a thin object and still guessed a name. Each
# committed add therefore also gets close-ups from the frames where ITS OWN scan points
# (the audit atoms) are visible, ranked by the pipeline's own crop ranking; no number of ours.
CROP_TOP_K = 4            # = the pipeline's crops per object: scene_preprocessing.py crop_and_save_new(..., top_k=4)
CROP_OCC_TOL_M = 0.1      # = compute_mapping occlusion test |est_depth - depth| <= 0.1 (object_image_extraction.py)
NOT_VISIBLE = "not visible"   # name answer = unresolved: not written, recorded with the reason (never a guessed name)


def atom_views(points: np.ndarray, ids: list[int], frames: dict, top_k: int = CROP_TOP_K) -> list[dict]:
    """Frame-A frames for one object, ranked by the pipeline's crop ranking on the object's own scan points.
    # copied from object_image_extraction.py compute_mapping (visibility: in front, 0 < u < w-1, 0 < v < h-1, depth
    # != 0, |z - depth| <= 0.1 m; bbox = visible pixels, int-truncated as mapping's int array) and :470-499 crop_and_save_new
    # (bbox must have x1 > x0 and y1 > y0; score = object_view_quality, imported; stable sort by score; top_k).
    Frames = our fused frames (surfaces.fuse: depth-resolution K, world -> OpenCV E, conf-masked depth), frame-A only.
    -> [{"frame", "num_vis", "bbox", "score"}] best first; [] when no frame sees any point."""
    from litereality_agent.pipeline.scene_init.ingest.preprocessing.vendor.litereality.object_image_extraction import (
        object_view_quality)
    X = np.asarray(points, float).reshape(-1, 3)
    if not len(X):
        return []
    Xh = np.c_[X, np.ones(len(X))]
    info = []
    for k, f in enumerate(ids):
        K, E, D = frames["K"][k], frames["E"][k], frames["depth"][k]
        h, w = D.shape
        P = Xh @ np.asarray(E, float).T
        z = P[:, 2]
        front = np.isfinite(z) & (z > 1e-6)
        u = np.full(len(X), np.nan)
        v = np.full(len(X), np.nan)
        u[front] = K[0, 0] * P[front, 0] / z[front] + K[0, 2]
        v[front] = K[1, 1] * P[front, 1] / z[front] + K[1, 2]
        with np.errstate(invalid="ignore"):
            m = front & (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
        ui = np.round(np.where(np.isfinite(u), u, 0.0)).astype(int)
        vi = np.round(np.where(np.isfinite(v), v, 0.0)).astype(int)
        d = np.zeros(len(X))
        d[m] = D[vi[m], ui[m]]
        m &= d != 0
        m[m] = np.abs(z[m] - d[m] / 1000.0) <= CROP_OCC_TOL_M
        n = int(m.sum())
        if not n:
            continue
        tu, tv = u[m].astype(int), v[m].astype(int)
        bbox = [int(tu.min()), int(tv.min()), int(tu.max()), int(tv.max())]
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            info.append({"frame": int(f), "num_vis": n, "bbox": bbox, "wh": (w, h)})
    if not info:
        return []
    max_vis = max(r["num_vis"] for r in info) or 1
    for r in info:
        w, h = r.pop("wh")
        r["score"] = round(float(object_view_quality(r["bbox"], r["num_vis"], max_vis, w, h)), 6)
    return sorted(info, key=lambda r: r["score"], reverse=True)[:top_k]


# ---- rendering (upright, optional crop, scaled) ----
def upright_k(cam) -> int:
    """Number of 90-degree CCW turns that put world +z at the image top."""
    up = cam[1] @ np.array([0.0, 0.0, 1.0])
    dx, dy = float(up[0]), float(up[1])
    return int(np.argmax([-dy, dx, dy, -dx]))


def _rot_pt(x, y, k, W, H):
    for _ in range(k):   # one CCW turn of a W x H image: (x, y) -> (y, W - x), size H x W
        x, y, W, H = y, W - x, H, W
    return x, y


def to_original(pt, m: dict):
    """Displayed-image point -> original jpg pixel (inverse of render's rotate / crop / scale)."""
    x, y = pt[0] / m["scale"] + m["crop"][0], pt[1] / m["scale"] + m["crop"][1]
    W, H = m["orig_wh"]
    Wr, Hr = (W, H) if m["k"] % 2 == 0 else (H, W)
    for _ in range(m["k"]):   # inverse of one CCW turn: (x', y') in Wr x Hr -> (Hr - y', x')
        x, y, Wr, Hr = Hr - y, x, Hr, Wr
    return x, y


def to_display(pt, m: dict):
    W, H = m["orig_wh"]
    x, y = _rot_pt(pt[0], pt[1], m["k"], W, H)
    return (x - m["crop"][0]) * m["scale"], (y - m["crop"][1]) * m["scale"]


def render(scan, f: int, seed: dict, marked: list[tuple[str, dict, str]], crop_box: dict | list | None = None,
           seed_edges=None):
    """Photo f with every seed box (white on a black halo) and the marked boxes [(label, box, kind)] (kind colour, label at the
    top centre). crop_box: crop to its projection (+25 % margin). -> (PIL image, mapping).
    Defaults keep every plain call as it is:
    kind may be an RGB tuple instead of a COLORS key; crop_box may be a list of boxes (crop = the union of their projections);
    seed_edges = corner-index pairs drawn for the seed boxes (None = the 12 box edges)."""
    from PIL import Image, ImageDraw, ImageFont
    cam = rgb_cam(scan, f)
    img = Image.open(scan.rgb_path(f)).convert("RGB")
    W, H = img.size
    dr = ImageDraw.Draw(img)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

    def draw_box(box, col, width):
        uv, z = project(cam, corners(box))
        for a, b in edges:
            if z[a] > 0.05 and z[b] > 0.05:
                dr.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=width)
    def draw_seed(box, col, width):   # seed_edges (None = the 12 edges, unchanged)
        if seed_edges is None:
            return draw_box(box, col, width)
        uv, z = project(cam, corners(box))
        for a, b in seed_edges:
            if z[a] > 0.05 and z[b] > 0.05:
                dr.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=width)
    for b in seed.values():
        draw_seed(b, COLORS["seed_halo"], 9)
    for b in seed.values():
        draw_seed(b, COLORS["seed"], 4)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    labels = []
    for lab, b, kind in marked:
        col = tuple(kind) if isinstance(kind, (tuple, list)) else COLORS[kind]   # RGB tuple allowed
        draw_box(b, col, 7)
        top = np.asarray(b["center"], float) + np.array([0, 0, float(b["size"][2]) / 2])
        uv, z = project(cam, top[None])
        if lab and z[0] > 0.05:
            labels.append((lab, uv[0], col))
    k = upright_k(cam)
    m = {"frame": f, "k": k, "orig_wh": [W, H], "crop": [0.0, 0.0], "scale": 1.0}
    out = img.rotate(90 * k, expand=True) if k else img
    if crop_box is not None:
        # a list of boxes -> the union of their projections (same z cut, margin and clipping as one box)
        cc = np.vstack([corners(b) for b in crop_box]) if isinstance(crop_box, (list, tuple)) else corners(crop_box)
        uv, z = project(cam, cc)
        uv = np.array([_rot_pt(x, y, k, W, H) for x, y in uv[z > 0.05]]) if (z > 0.05).any() else None
        if uv is not None:
            lo, hi = uv.min(0), uv.max(0)
            pad = 0.25 * (hi - lo)
            x0, y0 = max(0, lo[0] - pad[0]), max(0, lo[1] - pad[1])
            x1, y1 = min(out.size[0], hi[0] + pad[0]), min(out.size[1], hi[1] + pad[1])
            if x1 - x0 > 8 and y1 - y0 > 8:
                out = out.crop((int(x0), int(y0), int(x1), int(y1)))
                m["crop"] = [float(int(x0)), float(int(y0))]
    m["scale"] = min(1.0, MAX_SIDE_PX / max(out.size))
    if m["scale"] < 1.0:
        out = out.resize((round(out.size[0] * m["scale"]), round(out.size[1] * m["scale"])), Image.BILINEAR)
    d2 = ImageDraw.Draw(out)
    for lab, uv, col in labels:   # numbers drawn after rotation so they read upright
        x, y = to_display(uv, m)
        if 0 <= x < out.size[0] and 0 <= y < out.size[1]:
            d2.rectangle([x - 18, y - 26, x + 18 + 14 * (len(lab) - 1), y + 26], fill=(255, 255, 255))
            d2.text((x - 12, y - 24), lab, fill=col, font=font)
    m["size"] = list(out.size)
    return out, m


# ---- prompts ----
def group_prompt(items: list[dict], n_images: int) -> str:
    lines = [f"{n_images} photos of the same room from different viewpoints. White outlines (black-edged) = furniture "
             "boxes the pipeline already has. Numbered coloured outlines = items to check:"]
    for it in items:
        if it["kind"] == "add":
            lines.append(f"#{it['label']} (orange): the depth scan found a flat horizontal surface at desk height here "
                         "that no white box covers. Is there a real table or desk top at this place (it may be partly "
                         "hidden)? Answer no for a chair seat, shelf, windowsill, cabinet or appliance top, or things "
                         "lying on another desk.")
        else:
            lines.append(f"#{it['label']} (blue): proposed new outline, measured from where the scanned top ends, for "
                         "the desk in the white box under it. Does the blue outline match that real desk top better "
                         "than its white box?")
    lines.append('Reply JSON: {"items": {"<number>": {"answer": "yes" | "no" | "unsure", "why": "<short reason>"}}} '
                 "with one entry per number.")
    return "\n".join(lines)


SPLIT_PROMPT = ("{n} photos of the same piece of furniture; it is inside the orange outline. "
                "How many SEPARATE appliance/machine units are inside the orange outline? (stacked tower = 2). "
                "In photo 1, give one box per unit as [x0, y0, x1, y1] in fractions (0..1) of photo 1's width and "
                'height. Reply JSON: {{"count": N, "units": [[x0, y0, x1, y1], ...], "why": "<short reason>"}}')
# split asked for every write.SPLIT_PREFIXES category; only the unit noun is generalised (washerdryer keeps the
# text byte for byte). The second sentence keeps a chair pushed under a desk / an item on top from being a unit.
SPLIT_UNITS = {"washerdryer": "appliance/machine units"}
SPLIT_UNITS_OTHER = ("pieces of furniture or appliances (units) — a chair pushed under a table or a small item standing "
                     "on top is not a unit —")
# "The same piece of furniture" presupposes one unit; every category outside SPLIT_UNITS (Table, Storage) gets a neutral
# lead instead. Washerdryer keeps SPLIT_PROMPT.
SPLIT_LEAD = "{n} photos of the same piece of furniture; it is inside the orange outline. "
SPLIT_LEAD_OTHER = "These {n} photos show one region, marked by the orange outline as a single box. "
# Unit definition for every category outside SPLIT_UNITS (Table, Storage); washerdryer keeps its own.
SPLIT_UNIT_DEF = ("A unit is a separately movable piece of furniture. Parts of one piece (top, legs, pedestal, drawers, "
                  "doors, upper and lower sections built as one) are not separate units. ")


def split_prompt(n_images: int, parent_cat: str, names, free_name: str = "") -> str:
    """SPLIT_PROMPT + one category per unit (names are the VLM's). Reply adds "categories" (same order
    as "units"); a unit keeps the scanner's name only if the VLM gives the scanner's category for it.
    ($LR_SEED_CORRECT, correct.FREE_NAME): free_name is appended (a unit outside the listed names gets its own common
    name; run.child_prefix writes it); "" = the plain prompt."""
    cat = str(parent_cat).lower()
    base = SPLIT_PROMPT if cat in SPLIT_UNITS else SPLIT_PROMPT.replace(SPLIT_LEAD, SPLIT_LEAD_OTHER)
    base = base.replace("appliance/machine units", SPLIT_UNITS.get(cat, SPLIT_UNITS_OTHER))
    if cat not in SPLIT_UNITS:   # unit definition after the count question
        base = base.replace("(stacked tower = 2). ", "(stacked tower = 2). " + SPLIT_UNIT_DEF)
    return (base.format(n=n_images)[:-1] + ', "categories": ["<category of unit 1>", ...]}' +
            f' The scanner labelled the whole outline "{parent_cat}". For each unit, in the same order as "units", give '
            f'its category: "{parent_cat}" if the unit is one, otherwise the object\'s common name, using one of '
            f'{", ".join(names)} when one fits.' + free_name)


# $LR_SEED_CORRECT, run._split_choice: the count question offers only code candidates (correct.split_candidates: unit
# counts + cut positions from mask gaps / depth seams); the VLM answers a photo number, never photo coordinates. split_prompt
# above is the $LR_SEED_CORRECT-off path.
SPLIT_CHOICE_PROMPT = ("These {n} photos show the same view of one region of a scanned room. Each photo is one candidate way to "
                       "divide the region into separate units: green outlines numbered 1, 2, ... in that photo, one outline per "
                       "proposed unit. ")
SPLIT_CHOICE_ASK = ("Which photo's green outlines show exactly one outline per separate unit, each outline around one whole "
                    "unit? If no photo does, answer 0. Reply JSON: {{\"photo\": <photo number or 0>, \"categories\": "
                    "[\"<category of green outline 1 in that photo>\", ...], \"why\": \"<short reason>\"}}")


def split_choice_prompt(n_images: int, parent_cat: str, names, free_name: str = "") -> str:
    """candidate question (one call per split unit with an alternative candidate). Unit wording as split_prompt (washerdryer:
    machine units, a stacked tower = 2; else SPLIT_UNIT_DEF); one category per green outline of the chosen photo, in number order."""
    cat = str(parent_cat).lower()
    unit = ("A unit is one appliance/machine; a stacked washer and dryer tower is 2 units. " if cat in SPLIT_UNITS
            else SPLIT_UNIT_DEF + "A chair pushed under a table or a small item standing on top is not a unit. ")
    return (SPLIT_CHOICE_PROMPT.format(n=n_images) + unit + SPLIT_CHOICE_ASK.format() +
            f' The scanner labelled the whole region "{parent_cat}". For each green outline of the photo you choose, in number '
            f'order, give its category: "{parent_cat}" if the unit is one, otherwise the object\'s common name, using one of '
            f'{", ".join(names)} when one fits.' + free_name)


# audit_hook.py, LR_AUDIT=1 only: one name per box the scan-evidence audit committed as an add. Existence is decided by the
# evidence (Pi >= tau); the name by the VLM. Closed-list names first (write.CANONICAL_PREFIXES), else the
# common name (not written by write.py; recorded).
def name_prompt(items: list[dict], n_images: int, names=None, crops: dict | None = None, n_views: int | None = None) -> str:
    """crops None = the question on whole views only. crops {label: [1-based photo numbers of its close-ups]} after
    n_views whole views -> the close-up text + the explicit "not visible" answer (NOT_VISIBLE; audit_hook records it unresolved)."""
    from .write import CANONICAL_PREFIXES
    names = tuple(names or CANONICAL_PREFIXES)
    if crops is not None:
        return _name_prompt_crops(items, n_images, names, crops, n_views)
    lines = [f"{n_images} photos of the same room from different viewpoints. White outlines (black-edged) = furniture "
             "boxes the pipeline already has. Numbered orange outlines = objects the depth scan and photo masks found that "
             "no white box covers. For each number, name the object inside the orange outline: one of "
             f"{', '.join(names)} when one fits, otherwise its common name."]
    lines.append('Reply JSON: {"items": {"<number>": {"name": "<name>", "why": "<short reason>"}}} with one entry per number '
                 f"({', '.join('#' + it['label'] for it in items)}).")
    return "\n".join(lines)


def _photos(nums: list[int]) -> str:
    return ("photo " if len(nums) == 1 else "photos ") + ", ".join(str(n) for n in nums)


def _name_prompt_crops(items: list[dict], n_images: int, names: tuple, crops: dict, n_views: int | None) -> str:
    """The name question + per-object close-ups (atom_views frames, render crop) + the "not visible" answer."""
    nv = int(n_views if n_views is not None else n_images - sum(len(v) for v in crops.values()))
    lines = [f"{n_images} photos of the same room. {_photos(list(range(1, nv + 1))).capitalize()}: whole views from different "
             "viewpoints. White outlines (black-edged) = furniture boxes the pipeline already has. Numbered orange outlines = "
             "objects the depth scan and photo masks found that no white box covers. The remaining photos are close-ups, each "
             "cropped around ONE numbered orange outline, taken from the photos where the depth scan saw that object's own points:"]
    for it in items:
        c = crops.get(it["label"]) or []
        lines.append(f"#{it['label']}: " + (f"close-ups = {_photos(c)}" if c else "no close-up (no photo saw its points)"))
    lines.append("For each number, name the object inside the orange outline: one of "
                 f"{', '.join(names)} when one fits, otherwise its common name. If no photo lets you see the object inside "
                 f'that orange outline, answer "{NOT_VISIBLE}" instead of a name; do not guess.')
    lines.append(f'Reply JSON: {{"items": {{"<number>": {{"name": "<name>" | "{NOT_VISIBLE}", "why": "<short reason>"}}}}}} '
                 f"with one entry per number ({', '.join('#' + it['label'] for it in items)}).")
    return "\n".join(lines)


# ---- the box-less proposal question (run.boxless_entry) ----
# Box-less objects: the model decides existence / kind, code measures. The model may PROPOSE where the thing is (a rectangle
# per photo) but never its size; code lifts the rectangle with depth
# (surfaces.boxless_box) and checks it; with no depth evidence the box is used and marked estimated. Same rule as the split
# call's unit marks above: the answer's geometry is a pixel mark, never a size or a coordinate.
BOXLESS_RESTS = ("floor", "wall", "ceiling", "on_furniture")
BOXLESS_PRESENT = ("yes", "no", "unsure")
BOXLESS_PART_OF = ("wall", "floor", "ceiling", "another_object")


def boxless_prompt(name: str, defect: str, n_images: int, where: list[str], sim_roles) -> str:
    """The one proposal question of a box-less add: the thing a check said is missing (its kind word + the check's phrase),
    shown in n_images photos with the boxes the pipeline already has (white). where[k] = the 3 x 3 cell the check saw it in
    photo k+1 ("" = not known). Closed answers except the name; every rectangle is relative to its own photo."""
    hint = "; ".join(f"photo {k + 1}: around the {w.replace('-', ' ')} part" for k, w in enumerate(where) if w)
    lines = [f"{n_images} photo(s) of the same scanned room. White (black-edged) outlines = the objects the pipeline already has.",
             f"A check of the photos against the model of this room said this is missing from the model: \"{name}\"."]
    if defect:
        lines.append(f"The check's words: {defect[:500]}")
    if hint:
        lines.append(f"Where the check saw it: {hint}.")
    lines += [
        "Look at the photos and answer about that thing:",
        "- present: \"yes\" if you can see it in at least one photo, \"no\" if it is not there, \"unsure\" if you cannot tell.",
        "- separate_object: true if it is a thing of its own that could be built as one object (furniture, appliance, fixture, "
        "item); false if it is only part of a wall, the floor, the ceiling (paint, moulding, a recess, a pattern) or part of "
        "another object (then part_of: \"wall\" | \"floor\" | \"ceiling\" | \"another_object\").",
        "- name: its common name (a short noun phrase).",
        f"- sim_role: one of {list(sim_roles)}.",
        f"- rests: what holds it: one of {list(BOXLESS_RESTS)}.",
        "- boxes: for every photo number, the rectangle around the WHOLE thing in that photo as [x0, y0, x1, y1] in fractions "
        "(0..1) of that photo's width and height, or null when the thing is not visible in that photo. Do not outline a white "
        "box's object.",
        "- If the photos show SEVERAL separate things that fit the check's words (two fans, a cabinet and a cupboard, monitors "
        "and a robot), outline each one: give each thing a letter and use the SAME letter for the same physical thing in every "
        "photo, e.g. \"1\": {\"A\": [x0, y0, x1, y1], \"B\": [x0, y0, x1, y1]}. One thing: a plain rectangle as above.",
        "- With several letters, also give each letter its own name, sim_role and rests: \"things\": {\"A\": {\"name\": ..., "
        "\"sim_role\": ..., \"rests\": ...}, \"B\": {...}} (the top-level name / sim_role / rests = letter A's).",
        'Reply JSON: {"present": ..., "separate_object": true | false, "part_of": null | ..., "name": "...", '
        '"sim_role": "...", "rests": "...", "boxes": {"1": [x0, y0, x1, y1] | {"A": [...], "B": [...]} | null, ...}, '
        '"why": "<short reason>"}']
    return "\n".join(lines)


def boxless_check(parsed, n_images: int, sim_roles) -> dict:
    """Closed-answer check of a proposal answer -> {"ok": bool, "bad": [..], "answer": cleaned}. A rectangle outside 0..1,
    inverted or under 1 % of a side is dropped for that photo (listed in bad)."""
    bad, a = [], {}
    if not isinstance(parsed, dict):
        return {"ok": False, "bad": ["not a JSON object"], "answer": {}}
    pr = str(parsed.get("present", "")).strip().lower()
    a["present"] = pr if pr in BOXLESS_PRESENT else None
    if a["present"] is None:
        bad.append(f"present {parsed.get('present')!r}")
    so = parsed.get("separate_object")
    a["separate_object"] = so if isinstance(so, bool) else None
    if a["present"] == "yes" and a["separate_object"] is None:
        bad.append(f"separate_object {so!r}")
    po = parsed.get("part_of")
    a["part_of"] = po if po in BOXLESS_PART_OF else None
    a["name"] = str(parsed.get("name") or "").strip()[:80]
    sr = parsed.get("sim_role")
    a["sim_role"] = sr if sr in tuple(sim_roles) else None
    rs = parsed.get("rests")
    a["rests"] = rs if rs in BOXLESS_RESTS else None
    if a["present"] == "yes" and a["separate_object"]:
        for k, v in (("name", a["name"]), ("sim_role", a["sim_role"]), ("rests", a["rests"])):
            if not v:
                bad.append(f"{k} {parsed.get(k)!r}")
    # a photo's value is one rectangle (one thing, label "A") or {label: rectangle} (several things, the
    # same label = the same thing in every photo). a["boxes"] = the label seen in most photos (then the first label);
    # a["instances"] {label: {photo: rect}} only when there are several labels.
    inst: dict = {}
    raw = parsed.get("boxes") if isinstance(parsed.get("boxes"), dict) else {}
    for k in range(1, n_images + 1):
        v = raw.get(str(k), raw.get(k))
        if v is None:
            continue
        for lab, vv in (v.items() if isinstance(v, dict) else (("A", v),)):
            lab = str(lab).strip()[:8] or "A"
            if vv is None:
                continue
            try:
                x0, y0, x1, y1 = (float(t) for t in vv)
            except (TypeError, ValueError):
                bad.append(f"boxes[{k}]" + (f"[{lab}]" if isinstance(v, dict) else "") + f" {vv!r}")
                continue
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0) or x1 - x0 < 0.01 or y1 - y0 < 0.01:
                bad.append(f"boxes[{k}]" + (f"[{lab}]" if isinstance(v, dict) else "") + f" {vv!r} outside 0..1 / inverted / < 1 %")
                continue
            inst.setdefault(lab, {})[k] = [x0, y0, x1, y1]
    order = sorted(inst, key=lambda l_: (-len(inst[l_]), l_))
    boxes = inst[order[0]] if order else {}
    a["boxes"] = boxes
    if len(order) > 1:
        a["instances"] = {l_: inst[l_] for l_ in order}
        # per-letter name / sim_role / rests (the role rule runs per letter in run.boxless_entry)
        th = parsed.get("things") if isinstance(parsed.get("things"), dict) else {}
        li = {}
        for l_ in order:
            t_ = th.get(l_) if isinstance(th.get(l_), dict) else {}
            e_ = {"name": str(t_.get("name") or "").strip()[:80] or None,
                  "sim_role": t_.get("sim_role") if t_.get("sim_role") in tuple(sim_roles) else None,
                  "rests": t_.get("rests") if t_.get("rests") in BOXLESS_RESTS else None}
            for k_ in ("sim_role", "rests"):
                if t_.get(k_) is not None and e_[k_] is None:
                    bad.append(f"things[{l_}].{k_} {t_.get(k_)!r}")
            if any(e_.values()):
                li[l_] = e_
        if li:
            a["label_info"] = li
    if a["present"] == "yes" and a["separate_object"] and not boxes:
        bad.append("no rectangle in any photo")
    a["why"] = str(parsed.get("why") or "")[:300]
    return {"ok": not bad, "bad": bad, "answer": a}


def boxless_stub(request: dict, maps: list[dict], noisy: bool = False) -> dict:
    """0-call stand-in of the proposal answer (tests and the 0-call proof ONLY; its geometry is not evidence): "ok" = present,
    a separate object named by the request, rectangle = the request's cell in every shown photo ("" -> the centre cell), rests
    from the request's surface word (wall / ceiling / floor, else on_furniture). noisy = a deterministic mix by the request id
    digits: 0 -> present no, 1 -> part of the wall, 2 -> sim_role clutter, 3 -> one malformed answer first (re-ask), else ok."""
    def cell_rect(c):
        hs, vs = ("left", "centre", "right"), ("top", "middle", "bottom")
        h, v = (c or "centre-middle").split("-")
        i, j = hs.index(h), vs.index(v)
        return [i / 3 + 0.02, j / 3 + 0.02, (i + 1) / 3 - 0.02, (j + 1) / 3 - 0.02]
    wh = request.get("where_by_frame") or {}
    surf = str(request.get("surface_word") or "")
    rests = "wall" if surf.startswith("Wall") else "ceiling" if surf.startswith("Ceiling") else \
        "floor" if surf.startswith("Floor") else "on_furniture"
    ok = {"present": "yes", "separate_object": True, "part_of": None, "name": request["name"], "sim_role": "furniture",
          "rests": rests, "boxes": {str(k + 1): cell_rect(wh.get(str(m["frame"])) or wh.get(m["frame"]))
                                    for k, m in enumerate(maps)}, "why": "stub"}
    if not noisy:
        return ok
    d = sum(int(c) for c in re.findall(r"\d", str(request.get("id", "")))) % 6
    if d == 0:
        return {**ok, "present": "no", "boxes": {}, "why": "stub noisy: not there"}
    if d == 1:
        return {**ok, "separate_object": False, "part_of": "wall", "boxes": {}, "why": "stub noisy: part of the wall"}
    if d == 2:
        return {**ok, "sim_role": "clutter", "why": "stub noisy: clutter"}
    if d == 3 and not request.get("_reask"):
        return {"present": "yes", "separate_object": "maybe", "boxes": {"1": [0.9, 0.9, 0.1, 0.1]}}
    return ok


# ---- calls ----
def extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"no JSON object in reply: {str(text)[:160]!r}")
    return json.loads(m.group(0))


def claude_cmd(model: str = MODEL, effort: str | None = None) -> list[str]:
    # effort (room_board only): None = no flag for every other ask
    return ["claude", "-p", "--model", model] + (["--effort", effort] if effort else []) + ["--tools", "", "--strict-mcp-config", "--setting-sources", "project",
            "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json",
            "--verbose", "--system-prompt", SYSTEM]


def claude_vision(image_paths: list[Path], prompt: str, call_dir: Path, model: str = MODEL, timeout: int = 900,
                  effort: str | None = None) -> dict:
    """One tool-free call. Raises on CLI failure / no result (reported as-is by the caller, never retried here)."""
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(Path(p).read_bytes()).decode()}}
               for p in image_paths] + [{"type": "text", "text": prompt}]
    msg = {"type": "user", "message": {"role": "user", "content": content}}
    cmd = claude_cmd(model, effort)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}   # subscription only
    (call_dir / "cmd.json").write_text(json.dumps({"cmd": cmd, "cwd": str(call_dir), "dropped_env": ["ANTHROPIC_API_KEY"]}))
    p = subprocess.run(cmd, input=json.dumps(msg) + "\n", capture_output=True, text=True, timeout=timeout,
                       cwd=str(call_dir), env=env)
    (call_dir / "stdout.jsonl").write_text(p.stdout)
    (call_dir / "stderr.txt").write_text(p.stderr)
    result = None
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            result = ev
    if p.returncode != 0 or result is None or result.get("is_error"):
        raise RuntimeError(f"claude call failed (rc {p.returncode}) in {call_dir}: "
                           f"{(result or {}).get('result') or p.stderr[-300:]}")
    text = result.get("result") or ""
    (call_dir / "reply.txt").write_text(text)
    return {"text": text, "usage": result.get("usage"), "total_cost_usd": result.get("total_cost_usd"),
            "model": model, "duration_ms": result.get("duration_ms")}


def provider() -> str:
    """$LR_SEED_ASK_PROVIDER > $LR_AGENT_PROVIDER > claude (seed_edit/codex_call.provider). Unset = Claude."""
    from . import codex_call
    return codex_call.provider("seed_ask")


def backend(codex_group: str = "default") -> dict:
    """The backend ask() would use now, no call: {"provider", "model", "effort"}. Same resolution as
    ask() (provider() -> codex_call.model_effort(codex_group) | MODEL + $LR_CLAUDE_EFFORT). Recorded by the realpose agent step
    (agent_answers.json "backend") and read by the launch preflight (abort on Claude)."""
    from . import codex_call
    if provider() == "codex":
        m, e = codex_call.model_effort(codex_group)
        return {"provider": "codex", "model": m or "(codex default)", "effort": e}
    return {"provider": "claude", "model": MODEL, "effort": os.environ.get("LR_CLAUDE_EFFORT") or None}


def codex_vision(image_paths: list[Path], prompt: str, call_dir: Path, role: str = "seed_ask", group: str = "default") -> dict:
    """Codex twin of claude_vision: same system text + prompt, the same images attached (`codex exec -i`), record
    files codex_* in call_dir, reply.txt as claude_vision. Model / effort = codex_call group `group` (default: LR_CODEX_MODEL /
    LR_CODEX_EFFORT; "layout": LR_CODEX_LAYOUT_*, merge_owner) (COST-RELEVANT);
    the Claude model / effort arguments of ask() do not apply. Raises as claude_vision (never retried here)."""
    from . import codex_call
    rec = codex_call.run(prompt, image_paths, role=role, group=group, cwd=call_dir, record_dir=call_dir, system=SYSTEM)
    (call_dir / "reply.txt").write_text(rec["text"])
    return rec


# agree2: some stage-1 decisions hang on single answers that flip between runs on the same or nearly the same inputs. The same
# question is therefore asked twice independently (same prompt, same photos, two separate sessions):
# a closed per-item value is used only when both answers give it; otherwise the item's value is "unknown", which is
# every caller's own existing fallback (box / opening / host kept as it came in). Opt-in per call (agree=<key>); every other
# caller of ask() gets one answer.
AGREE_DIR = "second"   # the second answer's record = <call_dir>/second (same files as any call dir)
AGREE_FILE = "agreement.json"
AGREE_RULE = ("agree2: the same closed question asked twice independently (same prompt + photos, two sessions); per "
              "item the decision value is kept only when both answers give the same value, else 'unknown' (the caller's "
              "existing fallback: the input box / previous state is kept); a finished first answer is the stored one")


def agree_items(p1, p2, key: str) -> tuple:
    """Two parsed answers {"items": {label: {key: value, ...}}} -> (merged parsed, per-item record). The merged answer IS the
    first one (same object) when every item agrees; an item whose `key` differs keeps the first answer's other fields with
    key = "unknown". Items only the second answer has are ignored (the first has no answer for them = unknown already)."""
    it1 = p1.get("items") if isinstance(p1, dict) else None
    if not isinstance(it1, dict):
        return p1, {"items": {}, "disagree": [], "note": "first answer has no items dict (every item unknown, as with one answer)"}
    it2 = p2.get("items") if isinstance(p2, dict) else None
    it2 = it2 if isinstance(it2, dict) else {}
    rows, dis, out = {}, [], {}
    for lab, a in it1.items():
        b = it2.get(lab)
        v1 = a.get(key) if isinstance(a, dict) else None
        v2 = b.get(key) if isinstance(b, dict) else None
        rows[str(lab)] = {"first": v1, "second": v2, "agreed": v1 == v2}
        if v1 == v2 or not isinstance(a, dict):
            out[lab] = a
        else:
            out[lab] = {**a, key: "unknown"}
            dis.append(str(lab))
    return (p1 if not dis else {**p1, "items": out}), {"items": rows, "disagree": dis}


def ask(call_dir: Path, images: list, prompt: str, mock=None, mock_answer=None, model: str = MODEL,
        effort: str | None = None, codex_group: str = "default", role: str = "seed_ask", agree: str | None = None) -> dict:
    """Save the images + prompt, then either call Claude or (mock) take `mock_answer(maps)` -> parsed dict.
    codex_group: the codex_call model group of a Codex answer ("layout" = merge_owner's merge review); unused on Claude / mock.
    role: the codex_call role LABEL of a Codex answer (usage row, error text; realpose agent = "realpose_ask").
    The provider is still provider() ($LR_SEED_ASK_PROVIDER > $LR_AGENT_PROVIDER) for every caller.
    agree (None = one answer): the decision key of a closed per-item answer; the same question is asked a
    second time into <call_dir>/second (both at once when neither is finished), agree_items merges them, <call_dir>/agreement.json
    records both values per item. meta["agreement"] = {"key", "disagree": [labels], "second": the second answer's meta}."""
    if agree is None:
        return _ask_one(call_dir, images, prompt, mock, mock_answer, model, effort, codex_group, role)
    call_dir = Path(call_dir)
    second = call_dir / AGREE_DIR
    args = (images, prompt, mock, mock_answer, model, effort, codex_group, role)
    if not (call_dir / "parsed.json").is_file():   # both new: the guard of _ask_one (an unfinished record stops) for both dirs,
        call_dir.mkdir(parents=True, exist_ok=False)   # then the two independent answers at the same time
        second.mkdir(parents=False, exist_ok=False)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(_ask_one, call_dir, *args, made=True)
            f2 = ex.submit(_ask_one, second, *args, made=True)
            r1, r2 = f1.result(), f2.result()
    else:
        r1 = _ask_one(call_dir, *args)
        if (second / "parsed.json").is_file() and (second / "prompt.txt").read_text() != prompt:
            raise SystemExit(f"{second}: second answer was made for another prompt; never reused for different items")
        r2 = _ask_one(second, *args)
    parsed, rec = agree_items(r1["parsed"], r2["parsed"], agree)
    rec = {"rule": AGREE_RULE, "key": agree, "first": str(call_dir / "parsed.json"), "second": str(second / "parsed.json"), **rec}
    f = call_dir / AGREE_FILE
    if f.is_file() and json.loads(f.read_text()) != rec:
        raise SystemExit(f"{f}: stored agreement record differs from the two stored answers (move it aside, never overwritten)")
    if not f.is_file():
        f.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str))
    m2 = r2.get("meta") or {}
    meta = {**(r1.get("meta") or {}), "agreement": {"key": agree, "disagree": rec["disagree"],
                                                    "second": {k: m2.get(k) for k in ("model", "effort", "backend", "reused", "mock")}}}
    return {"parsed": parsed, "meta": meta, "dir": str(call_dir)}


def _ask_one(call_dir: Path, images: list, prompt: str, mock=None, mock_answer=None, model: str = MODEL,
             effort: str | None = None, codex_group: str = "default", role: str = "seed_ask", made: bool = False) -> dict:
    """ONE answer. made = the caller already created call_dir under the same unfinished-record guard."""
    call_dir = Path(call_dir)
    effort = effort or os.environ.get("LR_CLAUDE_EFFORT") or None  # an explicit effort (room_board) wins
    done = call_dir / "parsed.json"
    if done.is_file():   # resume: a finished call is never asked again (its record is reused as-is)
        rec = json.loads(done.read_text())
        return {"parsed": rec["parsed"], "meta": {**rec["meta"], "reused": True}, "dir": str(call_dir)}
    if not made:
        call_dir.mkdir(parents=True, exist_ok=False)   # an unfinished record (no parsed.json) stops here: report, never overwrite
    paths = []
    for k, (im, m) in enumerate(images):
        p = call_dir / f"view_{k + 1}_frame{m['frame']}.jpg"
        im.save(p, quality=90)
        paths.append(p)
    (call_dir / "prompt.txt").write_text(prompt)
    (call_dir / "maps.json").write_text(json.dumps([m for _, m in images]))
    if mock is not None:
        parsed = mock_answer([m for _, m in images])
        meta = {"mock": True}
        (call_dir / "reply.txt").write_text(json.dumps(parsed))
    elif provider() == "codex":  # Codex (seed_edit/codex_call.py)
        meta = codex_vision(paths, prompt, call_dir, role=role, group=codex_group)
        parsed = extract_json(meta["text"])
    else:
        meta = claude_vision(paths, prompt, call_dir, model=model, effort=effort)
        parsed = extract_json(meta["text"])
    (call_dir / "parsed.json").write_text(json.dumps({"parsed": parsed, "meta": meta}, indent=1, default=str))
    return {"parsed": parsed, "meta": meta, "dir": str(call_dir)}
