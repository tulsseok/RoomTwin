"""RGB-D scene input prep: ONE scene-general driver  v1 RGB-D input folder -> judged $LR_RGBD_SCENE input folder.
No scene name, object name or per-scene
value in this file: every path comes from the v1 folder's manifest.json 'sources', every number below is stated with its origin.
LR-A = LiteReality-Agent. "legacy" = an earlier depth-only rule set, now in seed_edit/surfaces.py.
Steps (each VLM step = closed answers; boxes / heights / ends = depth; nothing is dropped silently):
  1 names     (VLM, sol)   every v1 box -> one of LR-A's 14 object prefixes | other | no_object | unknown (+ location, recorded).
                           Prefix -> SHELL object <Prefix><n> (n per prefix, v1 order = RoomPlan naming); anything else ->
                           unprocessed.json (never dropped).
  2 openings  (VLM, sol)   every opening row of the v1 openings results (union.ours) -> real | false | unknown; only 'false' is
                           left out.
                           glass_wall rows -> Window holes (LR-A has only Door / Window holes).
  3 pairs     (VLM, terra) same-category pairs whose boxes overlap in 3D (footprint area > 0 and height overlap > 0, no other
                           threshold) -> same_object | separate_object | unknown.
  4 count     (VLM, terra) every group of same_object pairs: the union box -> 'how many separate objects of that category are
                           inside': one | several | unknown; merged ONLY if 'one' (the pairs answer alone can merge two chairs).
  5 floor     (VLM, terra) boxes LR-A's own layout checker flags floating / sunk (not table: the depth chain decides table
                           height) with a local depth floor -> reaches_floor | not_on_floor | unknown; reaches_floor -> bottom :=
                           local depth floor, top kept.
  6 desks     (depth + VLM, terra) Table boxes: long-axis ends moved out to the end of the depth top slab
                           (surfaces tools); same-row Tables whose gap after the move is <=
                           surfaces.STRIP_ROW_M (the top grid cell = the depth resolution of the end)
                           are one strip (merged); a larger gap between row neighbours ->
                           one_continuous_top | separate | unknown, merged only if one_continuous_top.
                           Bed / sofa / storage boxes get the same end move with a surface-following height band
                           (end_move band=, LONG_BODY_CATS), stops = every other box.
  7 judge     (VLM, sol)   stage1/rgbd_scene/judge.py ask (wall_attached / fixed_glazing).
  8 build     (0 calls)    stage1/rgbd_scene/build_inputs.py judged (the only emitter of the final folder).
Backend: seed_edit/ask.ask -> seed_edit/codex_call (Codex login, $LR_CODEX_HOME); provider must be codex and the groups
must resolve to the models of GROUP below (default / layout).
Every call = <work>/calls/<step>_<k>/ (prompt.txt, view_*.jpg = the attached images in order, maps.json, reply.txt,
parsed.json, codex_* records) + one ledger line in <work>/calls.jsonl; a finished call made for the same prompt + photo frames
is reused, never re-asked; one made for other items / photos (and judge answers of another pre-judge input) is moved to
<work>/_aside_auto_<HHMM>/ and asked again (Prep.aside; never reused, never deleted); an unreadable record or an
unfinished call dir stops the driver (report, never overwrite). Hard cap --cap calls per scene (judge calls included).
agree2 (AGREE_KEY, seed_edit/ask.py AGREE_RULE): every closed decision call (names, openings, pairs, count, floor, desks,
judge, host member) is asked twice independently (<call>/second); an item's value is used only when both agree, else "unknown"
(the step's existing fallback; names: the box stays in the room, NAMES_DISAGREE_RULE); <work>/agreement.json lists every
disagreement for the stage-4/5 photo check. Calls per scene = 2x; the cap counts both.
usage (code tree's own src on sys.path; scan_a = the frame-A capture copy the run uses):
  <py> prep_inputs.py run  <v1_dir> <scan_a> <work_dir> <out_dir> [--cap 20] [--workers 3] [--mock answers.json]
  <py> prep_inputs.py fig  <v1_dir> <judged_dir> <png> [--ref <dir>] [--ref-label <text>]
--mock (tests, 0 calls): {"names": {v1: cat}, "openings": {"O<i>": a}, "pairs": {"A|B": a}, "count": {"A|B|..": a},
  "floor": {name: a}, "desks": {"A|B": a}, "judge": {"objects": {..}, "openings": {..}}}; missing -> "unknown"; the mock
  build calls build_inputs._judged directly (build_inputs.judged refuses a non-ask judge by design).
Rules marked POST-HOC were written, and their thresholds chosen, after looking at one development room.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pickle
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))   # this code tree's own src


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"t3_{name}", HERE.parent / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BI = _mod("build_inputs")
JU = _mod("judge")

CATS = tuple(BI.LRA_PREFIXES) + ("other", "no_object", "unknown")
LOCS = ("in_room", "outside_room", "unsure")
ANS = {"openings": ("real", "false", "unknown"), "pairs": ("same_object", "separate_object", "unknown"),
       "count": ("one", "several", "unknown"), "floor": ("reaches_floor", "not_on_floor", "unknown"),
       "desks": ("one_continuous_top", "separate", "unknown")}
# codex_call model group per step: merge / layout-like decisions = "layout" (gpt-6.1-terra high; = merge_owner / review_merge /
# layout agent); everything else "default" (gpt-6.1-sol high).
GROUP = {"names": "default", "names_recheck": "default", "names_reask": "default", "openings": "default", "pairs": "layout", "count": "layout", "floor": "layout", "desks": "layout"}
# the per-frame list question + its second look use the name step's model. Kept apart from GROUP because GROUP
# is written into the pre-judge manifest (params.groups): with the list option off that file must stay byte-equal.
STEP_GROUP = {**GROUP, "list": "default", "look": "default", "crosscheck": "default"}   # crosscheck = the look's model
# the models the pipeline was developed with (another one = a note, not an error)
WANT = {"default": ("gpt-6.1-sol", "high"), "layout": ("gpt-6.1-terra", "high")}
# agree2 (seed_edit/ask.py AGREE_RULE): the decision key of each closed step question; every call of these steps is asked
# twice independently and an item's value is used only when both answers agree, else "unknown" = the step's existing fallback
# (names: NAMES_DISAGREE_RULE below; openings: kept; pairs / count / desks: not merged; floor: bottom kept). The judge
# and host-member questions pass agree="answer" in judge.py. The open list / look questions (--inventory-list) have no closed key:
# one answer, unchanged. Kept apart from GROUP (written into the pre-judge manifest).
AGREE_KEY = {"names": "category", "names_recheck": "category", "names_reask": "category", "openings": "answer", "pairs": "answer",
             "count": "answer", "floor": "answer", "desks": "answer",
             # the second look's closed outcome and the crosscheck pick
             "look": "outcome", "crosscheck": "pick"}
# agree2 names: a names disagreement keeps the box (input state, kind = the agreed part or
# 'unknown') inside the room and lists it for the stage-4/5 photo check; it never goes to unprocessed.json. Input state = the v1
# box with v1's
# own prefix BI.UNMAPPED ("Object", build_room.category_of -> "object"); run() reads it, agreement.json carries kind + name.
NAMES_DISAGREE_RULE = ("agree2 names: the two category answers differ -> the box stays in objects.pkl as the v1 input box "
                       "(geometry unchanged) named with v1's unmapped prefix 'Object'; kind = the part both answers agree on "
                       "('object' = both name a real physical object: an LR-A category or 'other'; else 'unknown'); listed in "
                       "agreement.json for the stage-4/5 photo check; never unprocessed.json")


def names_agreed_kind(c1, c2) -> str:
    """Two different names-step categories -> the part both agree on: 'object' when both name a real physical object (an LR-A
    category or 'other'), else 'unknown' (one says no_object / unknown / nothing)."""
    real = set(BI.LRA_PREFIXES) | {"other"}
    return "object" if c1 in real and c2 in real else "unknown"
# Closed name set = every RoomPlan / LR-A object category; Television excludes desk monitors as
# LR-A's RoomPlan input does (a display on a floor stand is a Television, desk monitors are not).
# --names-recheck re-asks ONLY the boxes whose earlier answer this name set can alter: 'other' (a category was added) and the
# narrowed category; every other earlier answer is kept (recorded as such).
NAME_CHANGE_1030 = {"added": ["Washerdryer", "Dishwasher"], "narrowed": ["Television"]}
NAME_RECHECK_FROM = ("other",) + tuple(NAME_CHANGE_1030["narrowed"])
# Person rule (a chair with a person sitting on it can be answered 'seated person'): the
# name question says a person is never the object. --names-recheck-rule person_1102 re-asks only the boxes whose earlier ANSWER
# ("what") names a person; the regex only selects what to ask again, the category stays the VLM's.
# the escaped characters are the Korean word for "person": a model may answer in Korean
PERSON_WHAT = re.compile(r"\b(person|persons|people|human|humans|man|woman|men|women|child)\b|\uc0ac\ub78c", re.I)
RECHECK_RULES = {"name_set_1030": lambda r: r["vlm"].get("category") in NAME_RECHECK_FROM,
                 "person_1102": lambda r: bool(PERSON_WHAT.search(r["vlm"].get("what") or ""))}
# --names-reask: the same name question; its photos darken every pixel whose depth point lies outside the box (the plain crop
# can frame a larger thing standing BEHIND the box), and this one sentence says so.
INBOX_ANCHOR = "detected boxes are approximate and can be offset, too large or too small by tens of cm)."
INBOX_NOTE = (" In these photos every pixel whose depth lies OUTSIDE the box is darkened, so the bright part inside the red"
              " outline is what physically stands inside the box; darkened things behind or in front of it are not in the box.")
BATCH = 15          # items per call; one image per item
# evidence views / crops, same values as t3chain/code_1027/s11_evidence.py P and s14_evidence.py P (fixed
# before any answer): view 2 = best other frame >= 20 deg or >= 0.5 m from view 1; single crop pad 25 %, pair crop pad 12 %,
# every crop grown to >= 480 px per side (of the 1920 px frame), long side 600 px, JPEG 92.
EV = {"view2_min_angle_deg": 20.0, "view2_min_cam_dist_m": 0.5, "pad_single": 0.25, "pad_union": 0.12, "crop_min_px": 480,
      "crop_long_px": 600, "jpeg_q": 92}
# local depth floor: horizontal |n_z| >= 0.95 (= s6_filter.py);
# ring 0.05..0.40 m around the footprint, z band fz +- 0.25 m, 1 cm bins: [arbitrary], fixed before any VLM answer.
# FLOOR_RULE_R1: a floor-standing box that LR-A flags and whose base the VLM cannot see (e.g. a bed 0.16 m above the floor) would
# enter stage 2 floating; LR-A ground() drops it but converge's 0.08 m vertical limit refuses that move -> LayoutValidationError.
# Always on here (no flag).
FLOOR_RULE_R1 = ("R1: a box LR-A flags floating / sunk whose floor answer is a real VLM 'unknown' (call "
                 "answered, value in the closed set; a failed call is not a verdict) gets LR-A's own default for its floor-standing "
                 "category = layout/adjust.ground(): bottom := the floor contact (contact(), as for 'reaches_floor'), top kept, only "
                 "when |gap to floor_z| <= 2 x adjust.MAX_NUDGE (ground()'s own limit; beyond = 'missing support', kept). Marked "
                 "estimated: the photos did not show the base.")
FLOOR_P = {"horiz_nz_min": 0.95, "ring_in_m": 0.05, "ring_out_m": 0.40, "band_m": 0.25, "bin_m": 0.01,
           "arbitrary": ["ring_in_m", "ring_out_m", "band_m"]}
RED, CYAN, ORANGE = (230, 25, 25), (0, 220, 255), (255, 127, 14)


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jd(o):
    return o.tolist() if hasattr(o, "tolist") else (o.item() if hasattr(o, "item") else str(o))


def prefix(name: str) -> str:
    return name.rstrip("0123456789")


def lra_cat(name: str) -> str:
    from litereality_agent.pipeline.scene_init.layout.adapter import _category
    return _category(name)


# ---- geometry (Z-up boxes {"c", "size" = [along yaw, across, height], "yaw" deg}) ----
def seed(b: dict) -> dict:
    return {"center": [float(x) for x in b["c"]], "size": [float(x) for x in b["size"]], "yaw": float(b["yaw"]),
            "category": b.get("cat")}


def footprint(b: dict) -> np.ndarray:   # copied from t3chain/code_1027/t3common.py
    t = math.radians(b["yaw"])
    a1, a2 = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    l, w = b["size"][0] / 2, b["size"][1] / 2
    c = np.asarray(b["c"][:2], float)
    return np.array([c + a1 * l + a2 * w, c - a1 * l + a2 * w, c - a1 * l - a2 * w, c + a1 * l - a2 * w])


def poly_area(P: np.ndarray) -> float:   # copied from t3common.py:147-151
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ccw(P):   # copied from t3common.py:154-156
    x, y = P[:, 0], P[:, 1]
    return P if (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0 else P[::-1]


def poly_clip(P: np.ndarray, Cl: np.ndarray) -> np.ndarray:   # copied from t3common.py:159-189 (Sutherland-Hodgman)
    out = [tuple(p) for p in _ccw(P)]
    Cl = _ccw(Cl)
    for i in range(len(Cl)):
        a, b = Cl[i], Cl[(i + 1) % len(Cl)]
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

        def inter(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-15:
                return q
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(inter(s, e))
                out.append(e)
            elif inside(s):
                out.append(inter(s, e))
            s = e
    return np.asarray(out, float) if out else np.zeros((0, 2))


def bottom(b):
    return b["c"][2] - b["size"][2] / 2


def top(b):
    return b["c"][2] + b["size"][2] / 2


def overlap3d(a, b):
    P = poly_clip(footprint(a), footprint(b))
    return (poly_area(P) if len(P) >= 3 else 0.0), float(min(top(a), top(b)) - max(bottom(a), bottom(b)))


def union_box(members, name, cat):   # (corners of all members in the largest member's frame)
    base = max(members, key=lambda m: m["size"][0] * m["size"][1])
    t = math.radians(base["yaw"])
    ex, ey = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    F = np.vstack([footprint(m) for m in members])
    u, v = F @ ex, F @ ey
    z0, z1 = min(bottom(m) for m in members), max(top(m) for m in members)
    cxy = (u.min() + u.max()) / 2 * ex + (v.min() + v.max()) / 2 * ey
    return {"name": name, "c": [float(cxy[0]), float(cxy[1]), float((z0 + z1) / 2)],
            "size": [float(u.max() - u.min()), float(v.max() - v.min()), float(z1 - z0)], "yaw": float(base["yaw"]),
            "cat": cat, "frame_of": base["name"]}


# SEP_CUT: boxes answered separate_object at the pairs step can still interpenetrate (0.2 - 0.3 m seen); the stage-2
# LR-A repair then needs moves over its scan limits, converge reverts them, LayoutValidationError.
# Two boxes the photos call separate objects cannot share space: the overlap is split at its middle on the box axis where it
# is smallest (u = size[0], v = size[1] in the common yaw frame, or z), each box loses half of it on its facing side, outer
# faces kept. Not cut (recorded): yaws differing by > SEP_YAW_TOL_DEG mod 90 (axes not shared), or a cut taking more than
# SEP_MAX_SHARE of a box's extent on that axis (one box mostly inside the other: not a boundary error). Both numbers chosen,
# not fitted (arbitrary): 1 deg = the CuTR / judge yaw rounding scale, 1/2 = "the box keeps most of itself".
SEP_YAW_TOL_DEG = 1.0
SEP_MAX_SHARE = 0.5


def separate_cuts(boxes: dict, cand: list, pa: dict) -> list:
    """Pairs answered separate_object (prep pairs step) whose boxes overlap on all three axes -> cut at the overlap middle
    (in place in `boxes`); one record row per such pair (cut or why not)."""
    rows = []
    for c in cand:
        a, b = c["A"], c["B"]
        if pa.get(c["id"], {}).get("answer") != "separate_object" or a not in boxes or b not in boxes:
            continue
        A, B = boxes[a], boxes[b]
        dy = (float(A["yaw"]) - float(B["yaw"])) % 90.0
        row = {"pair": [a, b], "answer": "separate_object"}
        if min(dy, 90.0 - dy) > SEP_YAW_TOL_DEG:
            rows.append(dict(row, cut=False, why=f"yaws differ by {min(dy, 90.0 - dy):.1f} deg mod 90 (> {SEP_YAW_TOL_DEG})"))
            continue
        t = math.radians(float(A["yaw"]))
        ex, ey = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        # B's half extents on A's axes (B turned by a multiple of 90 deg: swap its u / v when it is turned 90 / 270)
        k = int(round((float(B["yaw"]) - float(A["yaw"])) / 90.0)) % 2
        hb = [B["size"][1] / 2, B["size"][0] / 2] if k else [B["size"][0] / 2, B["size"][1] / 2]
        ha = [A["size"][0] / 2, A["size"][1] / 2]
        d = np.asarray(B["c"][:2], float) - np.asarray(A["c"][:2], float)
        du, dv, dz = float(d @ ex), float(d @ ey), float(B["c"][2]) - float(A["c"][2])
        ov = {"u": ha[0] + hb[0] - abs(du), "v": ha[1] + hb[1] - abs(dv),
              "z": A["size"][2] / 2 + B["size"][2] / 2 - abs(dz)}
        if min(ov.values()) <= 0:
            rows.append(dict(row, cut=False, why="no overlap on all three axes"))
            continue
        ax = min(ov, key=ov.get)
        o = ov[ax]
        sa = {"u": A["size"][0], "v": A["size"][1], "z": A["size"][2]}[ax]
        sb = {"u": hb[0] * 2, "v": hb[1] * 2, "z": B["size"][2]}[ax]
        if o / 2 > SEP_MAX_SHARE * min(sa, sb):
            rows.append(dict(row, cut=False, axis=ax, overlap_m=round(o, 4),
                             why=f"half the overlap {o / 2:.3f} m > {SEP_MAX_SHARE} x the smaller extent {min(sa, sb):.3f} m"))
            continue
        sign = {"u": math.copysign(1.0, du), "v": math.copysign(1.0, dv), "z": math.copysign(1.0, dz)}[ax]
        before = {n: {"c": list(boxes[n]["c"]), "size": list(boxes[n]["size"])} for n in (a, b)}
        for n, s_, sgn in ((a, None, -sign), (b, k, sign)):   # A's centre moves away from B, B's away from A
            x = boxes[n]
            size, cen = list(x["size"]), list(x["c"])
            if ax == "z":
                size[2] -= o / 2
                cen[2] += sgn * o / 4
            else:
                i = (0 if ax == "u" else 1) if (n == a or not k) else (1 if ax == "u" else 0)
                size[i] -= o / 2
                step = (ex if ax == "u" else ey) * (sgn * o / 4)
                cen[0], cen[1] = cen[0] + float(step[0]), cen[1] + float(step[1])
            boxes[n] = dict(x, size=[float(v) for v in size], c=[float(v) for v in cen])
        rows.append(dict(row, cut=True, axis=ax, overlap_m=round(o, 4), each_face_m=round(o / 2, 4), before=before,
                         after={n: {"c": boxes[n]["c"], "size": boxes[n]["size"]} for n in (a, b)}))
    return rows


def inside_poly(poly, p):   # even-odd
    x, y, c = p[0], p[1], False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            c = not c
    return c


def entry(scene: str, b: dict) -> dict:
    """Z-up box -> LR-A objects.pkl entry (build_inputs.object_entry)."""
    e = BI.object_entry(scene, b["name"], b["c"], b["size"], b["yaw"])
    e["file"] = f"./.processed_usdz/{scene}/assets/Parametric/{prefix(b['name'])}/{b['name']}.usda"
    return e


def lra_errors(entries, base: Path, holes, info_kinds: tuple = ()) -> tuple[dict, list]:
    """LR-A layout checker offline: walls / floor of `base` + holes + these objects ->
    adapter.shell_from_scene_data -> adjust.check, severity 'error' (= run_layout 'before'); info_kinds: 'info' findings
    of these kinds are returned too (default none = unchanged; only reader: floor(), FLOOR_HUNG_KINDS)."""
    from litereality_agent.pipeline.scene_init.layout import adapter
    from litereality_agent.pipeline.scene_init.layout.adjust import check
    old = os.environ.get("LR_RGBD_SCENE")
    os.environ["LR_RGBD_SCENE"] = str(base)   # the run reads this input with LR_RGBD_SCENE on (rgbd_scene.layout_category)
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for n in ("walls", "floor"):
                shutil.copy2(base / f"{n}.pkl", td / f"{n}.pkl")
            pickle.dump(holes, open(td / "wall_holes.pkl", "wb"))
            pickle.dump(entries, open(td / "objects.pkl", "wb"))
            sh = adapter.shell_from_scene_data(td)
    finally:
        if old is None:
            os.environ.pop("LR_RGBD_SCENE", None)
        else:
            os.environ["LR_RGBD_SCENE"] = old
    return sh, [v for v in check(sh) if v.severity == "error" or v.kind in info_kinds]


def local_floor(P, N, b, fz, ring_out=None) -> dict:
    """1 cm z-histogram peak of horizontal-normal fused points in the ring around b's footprint, z in fz +- band
    (points = seed_edit surfaces.fuse of the frame-A copy)."""
    H = P[np.abs(N[:, 2]) >= FLOOR_P["horiz_nz_min"]]
    ro = FLOOR_P["ring_out_m"] if ring_out is None else ring_out
    ri = FLOOR_P["ring_in_m"]
    t = math.radians(b["yaw"])
    d = H[:, :2] - np.asarray(b["c"][:2])
    lu, lv = d @ np.array([math.cos(t), math.sin(t)]), d @ np.array([-math.sin(t), math.cos(t)])
    hl, hw = b["size"][0] / 2, b["size"][1] / 2
    ring = (np.abs(lu) <= hl + ro) & (np.abs(lv) <= hw + ro) & ~((np.abs(lu) <= hl + ri) & (np.abs(lv) <= hw + ri))
    z = H[ring & (np.abs(H[:, 2] - fz) <= FLOOR_P["band_m"]), 2]
    if len(z) == 0:
        return {"z": None, "n_band": 0, "n_peak_bin": 0}
    edges = np.arange(fz - FLOOR_P["band_m"], fz + FLOOR_P["band_m"] + FLOOR_P["bin_m"] / 2, FLOOR_P["bin_m"])
    cnt, edges = np.histogram(z, bins=edges)
    k = int(cnt.argmax())
    return {"z": float(0.5 * (edges[k] + edges[k + 1])), "n_band": int(len(z)), "n_peak_bin": int(cnt[k])}


# ---- desks (Z-up boxes; S = seed_edit surfaces, read-only) ----
def oframe(b):
    return {"center": [float(v) for v in b["c"]], "size": [float(v) for v in b["size"]], "yaw": float(b["yaw"]),
            "category": b.get("cat")}


def axes(b):
    la = 0 if b["size"][0] >= b["size"][1] else 1
    t = math.radians(b["yaw"])
    e0, e1 = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    return (la, e0, e1) if la == 0 else (la, e1, -e0)


def end_move(S, P, N, b, zt, others, band=None):
    """one Table box: long-axis ends moved OUT to the end of the depth top slab it sits on.
    LONG_BODY_END_RULE: band=(z_lo, z_hi) replaces the flat slab |z - zt| < TT_SLAB_M by every horizontal point of
    that height range (a surface-following band: pillows, arms, a raised end are read at their own height); the rest (stops,
    2 cm 8-connected own components, _edges end = TT_EDGE_FRAC density, TT_MIN_PTS, never shrink) is the same code."""
    from scipy import ndimage
    la, u, v = axes(b)
    Lh, Wh = b["size"][la] / 2, b["size"][1 - la] / 2
    c = np.asarray(b["c"][:2], float)
    d = P[:, :2] - c
    lu, lv = d @ u, d @ v
    stop, stops = [-math.inf, math.inf], {"-": None, "+": None}
    for n2, b2 in others.items():
        F = footprint(b2) - c
        fu, fv = F @ u, F @ v
        if fv.max() < -Wh or fv.min() > Wh:
            continue
        cu = float((np.asarray(b2["c"][:2]) - c) @ u)
        if cu >= 0 and max(fu.min(), Lh) < stop[1]:
            stop[1], stops["+"] = float(max(fu.min(), Lh)), n2
        if cu < 0 and min(fu.max(), -Lh) > stop[0]:
            stop[0], stops["-"] = float(min(fu.max(), -Lh)), n2
    if band is None:
        rec = {"z_top": round(zt, 4), "len_before": round(2 * Lh, 4), "stopped_by": stops}
        inz = np.abs(P[:, 2] - zt) < S.TT_SLAB_M
    else:
        rec = {"z_band": [round(band[0], 4), round(band[1], 4)], "len_before": round(2 * Lh, 4), "stopped_by": stops}
        inz = (P[:, 2] >= band[0]) & (P[:, 2] <= band[1])
    sl = (np.abs(N[:, 2]) > S.TT_UP_NZ) & inz & (np.abs(lv) <= Wh) & (lu >= stop[0]) & (lu <= stop[1])
    U, V = lu[sl], lv[sl]
    if len(U) < S.TT_MIN_PTS:
        return b, {**rec, "moved": False, "why": f"{len(U)} top points in the band (< TT_MIN_PTS)"}
    g = S.STRIP_ROW_M
    iu = np.floor((U - U.min()) / g).astype(int)
    iv = np.clip(np.floor((V + Wh) / g).astype(int), 0, int(math.ceil(2 * Wh / g)))
    occ = np.zeros((iu.max() + 1, iv.max() + 1), bool)
    occ[iu, iv] = True
    lab, _ = ndimage.label(occ, structure=np.ones((3, 3), bool))
    pl = lab[iu, iv]
    own = np.unique(pl[np.abs(U) <= Lh])
    K = np.isin(pl, own[own > 0])
    if K.sum() < S.TT_MIN_PTS:
        return b, {**rec, "moved": False, "why": f"{int(K.sum())} points in the box's own top components (< TT_MIN_PTS)"}
    e = S._edges(U[K])
    lo, hi, ends = -Lh, Lh, {}
    for side, new, sel in (("-", max(stop[0], min(-Lh, e[0])), lambda x: (x < -Lh)),
                           ("+", min(stop[1], max(Lh, e[1])), lambda x: (x > Lh))):
        span = (U >= new) & (U <= -Lh) if side == "-" else (U >= Lh) & (U <= new)
        n_ev = int((K & span & sel(U)).sum())
        mv = abs(new - (-Lh if side == "-" else Lh))
        ok = mv > 0 and n_ev >= S.TT_MIN_PTS
        ends[side] = {"move_m": round(mv if ok else 0.0, 4), "measured_m": round(mv, 4), "n_top_pts_moved_over": n_ev}
        if ok:
            lo, hi = (new, hi) if side == "-" else (lo, new)
    rec["ends"] = ends
    if lo == -Lh and hi == Lh:
        return b, {**rec, "moved": False, "why": "no end moved"}
    cn = c + u * (lo + hi) / 2
    size = [float(x) for x in b["size"]]
    size[la] = float(hi - lo)
    return dict(b, c=[float(cn[0]), float(cn[1]), float(b["c"][2])], size=size), {**rec, "moved": True, "len_after": round(hi - lo, 4)}


def same_row(S, a, b):   # row test (surfaces.row_members) both ways
    def inrow(x, y):
        ox, oy = oframe(x), oframe(y)
        vv = S._perp(S._long_axis(ox))
        v0 = ox["center"][0] * vv[0] + ox["center"][1] * vv[1]
        lo, hi = S._proj_interval(oy, vv)
        return lo <= v0 <= hi
    return inrow(a, b) and inrow(b, a)


def row_gap(S, a, b):
    ua = S._long_axis(oframe(a))
    (al, ah), (bl, bh) = S._proj_interval(oframe(a), ua), S._proj_interval(oframe(b), ua)
    return float(max(bl - ah, al - bh))


def between(S, a, b, c) -> bool:
    """c's long-axis interval (on a's long axis) lies in the gap between a and b (then a and b are not row neighbours)."""
    ua = S._long_axis(oframe(a))
    (al, ah), (bl, bh), (cl, ch) = (S._proj_interval(oframe(x), ua) for x in (a, b, c))
    g0, g1 = (ah, bl) if bl >= ah else (bh, al)
    return cl < g1 and ch > g0


# LONG_BODY_END_RULE: LR-A categories whose fused box is short like the tables' (median of partial per-frame boxes, b2b_fuse.py)
# and that have no flat top slab.
LONG_BODY_CATS = ("bed", "sofa", "storage")


# ---- evidence images (seed_edit/ask projection helpers; frame-A frames only) ----
class Views:
    def __init__(self, scan, ids, frames):
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A
        self.A, self.scan, self.ids, self.frames = A, scan, ids, frames
        E = np.asarray(frames["E"], float)
        self.C = np.array([-e[:3, :3].T @ e[:3, 3] for e in E])          # camera centres (world)
        self.fwd = np.array([e[2, :3] for e in E])                        # optical axis (world), OpenCV z row
        self.k = {f: i for i, f in enumerate(ids)}

    def area(self, box, f) -> float:
        """projected box rectangle area / image area (depth-resolution camera, clipped)."""
        i = self.k[f]
        K, E, D = self.frames["K"][i], self.frames["E"][i], self.frames["depth"][i]
        P = np.c_[self.A.corners(box), np.ones(8)] @ np.asarray(E).T
        z = P[:, 2]
        if (z <= 0.05).all():
            return 0.0
        P = P[z > 0.05]
        u, v = K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]
        h, w = D.shape
        x0, x1, y0, y1 = max(0, u.min()), min(w, u.max()), max(0, v.min()), min(h, v.max())
        return float(max(0, x1 - x0) * max(0, y1 - y0) / (w * h))

    def pick(self, boxes: list, exclude=()) -> tuple:
        """view 1 = the frame where all boxes are seen (ask.view_scores, depth-supported) with the largest visible area of
        boxes[0]; view 2 = best other frame >= 20 deg or >= 0.5 m away (EV), else None. No frame -> (None, None, 'none').
        exclude (second look): frames that may not be picked (the views the box was already asked on)."""
        how = "view_scores"
        sc = [self.A.view_scores(b, self.ids, self.frames) for b in boxes]
        common = (set.intersection(*[set(s) for s in sc]) if all(sc) else set()) - set(exclude)
        if not common:   # floor 0 = any depth-supported sample in view (vote.tie_views rule)
            how = "view_scores floor 0"
            sc = [self.A.view_scores(b, self.ids, self.frames, floor=0) for b in boxes]
            common = (set.intersection(*[set(s) for s in sc]) if all(sc) else set()) - set(exclude)
        if not common:
            return None, None, "none"
        score = {f: min(s[f] for s in sc) * self.area(boxes[0], f) for f in common}
        order = sorted(common, key=lambda f: (-score[f], f))
        v1 = order[0]
        i1 = self.k[v1]

        def far(f):
            i = self.k[f]
            ang = math.degrees(math.acos(float(np.clip(self.fwd[i] @ self.fwd[i1], -1, 1))))
            return ang >= EV["view2_min_angle_deg"] or float(np.linalg.norm(self.C[i] - self.C[i1])) >= EV["view2_min_cam_dist_m"]
        v2 = next((f for f in order[1:] if far(f)), None)
        return v1, v2, how

    def inbox_mask(self, f, box, margin=0.05):
        """depth pixels of frame f whose 3D point lies inside `box` (+ margin; margin = surfaces.VOXEL_M-scale tolerance
        of the fused depth, 0.05 m = the s6 voxel) -> bool mask at depth resolution (frame-A depth, conf-masked)."""
        i = self.k[f]
        K, E, D = np.asarray(self.frames["K"][i], float), np.asarray(self.frames["E"][i], float), self.frames["depth"][i]
        h, w = D.shape
        v, u = np.mgrid[0:h, 0:w]
        z = D.astype(float) / 1000.0
        Xc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)], -1).reshape(-1, 4)
        Xw = (Xc @ np.linalg.inv(E).T)[:, :3]
        c, sz, t = np.asarray(box["center"], float), np.asarray(box["size"], float), math.radians(float(box["yaw"]))
        d = Xw - c
        lu, lv = d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t), -d[:, 0] * math.sin(t) + d[:, 1] * math.cos(t)
        m = (np.abs(lu) <= sz[0] / 2 + margin) & (np.abs(lv) <= sz[1] / 2 + margin) & (np.abs(d[:, 2]) <= sz[2] / 2 + margin)
        return (m & (z.reshape(-1) > 0)).reshape(h, w)

    def crop(self, f, marks, focus, pad, inbox=None):
        """photo f upright, marks [(box, rgb, width)] drawn (black halo), cropped to the union projection of `focus` boxes
        padded by `pad`, grown to >= crop_min_px per side, long side crop_long_px.
        inbox (every names photo): darken every pixel whose depth point is not inside that box (depth as support)."""
        from PIL import Image, ImageDraw
        A = self.A
        cam = A.rgb_cam(self.scan, f)
        img = Image.open(self.scan.rgb_path(f)).convert("RGB")
        W, H = img.size
        if inbox is not None:
            m = Image.fromarray((self.inbox_mask(f, inbox) * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)
            dark = Image.eval(img, lambda x: int(x * 0.3))
            img = Image.composite(img, dark, m)
        dr = ImageDraw.Draw(img)
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for halo in (True, False):
            for box, col, wd in marks:
                uv, z = A.project(cam, A.corners(box))
                for a, b in edges:
                    if z[a] > 0.05 and z[b] > 0.05:
                        dr.line([tuple(uv[a]), tuple(uv[b])], fill=(0, 0, 0) if halo else col, width=wd + 6 if halo else wd)
        k = A.upright_k(cam)
        out = img.rotate(90 * k, expand=True) if k else img
        Wr, Hr = out.size
        pts = []
        for b in focus:
            uv, z = A.project(cam, A.corners(b))
            pts += [A._rot_pt(x, y, k, W, H) for (x, y), zz in zip(uv, z) if zz > 0.05]
        if pts:
            p = np.clip(np.array(pts, float), [0, 0], [Wr, Hr])
            lo, hi = p.min(0), p.max(0)
            ext = hi - lo
            lo, hi = lo - pad * ext, hi + pad * ext
            for ax, lim in ((0, Wr), (1, Hr)):
                need = min(EV["crop_min_px"], lim) - (hi[ax] - lo[ax])
                if need > 0:
                    lo[ax], hi[ax] = lo[ax] - need / 2, hi[ax] + need / 2
                if lo[ax] < 0:
                    hi[ax], lo[ax] = hi[ax] - lo[ax], 0
                if hi[ax] > lim:
                    lo[ax], hi[ax] = max(0, lo[ax] - (hi[ax] - lim)), lim
            out = out.crop((int(lo[0]), int(lo[1]), int(math.ceil(hi[0])), int(math.ceil(hi[1]))))
        s = EV["crop_long_px"] / max(out.size)
        return out.resize((max(1, round(out.size[0] * s)), max(1, round(out.size[1] * s))), Image.LANCZOS)

    def sheet(self, head, crops, labels):
        """one image per item: header + crops side by side."""
        from PIL import Image, ImageDraw, ImageFont
        try:
            fb, fs = ImageFont.truetype("DejaVuSans-Bold.ttf", 26), ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        except OSError:
            fb = fs = ImageFont.load_default()
        gap, topm, sub = 12, 44, 28
        cw = [max(c.size[0], int(fs.getlength(t)) + 4) for c, t in zip(crops, labels)]
        W = max(sum(cw) + gap * (len(crops) + 1), int(fb.getlength(head)) + 2 * gap)
        H = topm + sub + max(c.size[1] for c in crops) + gap
        out = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(out)
        d.text((gap, 8), head, fill=(0, 0, 0), font=fb)
        x = gap
        for c, t, w in zip(crops, labels, cw):
            d.text((x, topm), t, fill=(60, 60, 60), font=fs)
            out.paste(c, (x, topm + sub))
            x += w + gap
        return out

    def item_image(self, head, v1, v2, marks, focus1, focus2, pad1, pad2, context=False, inbox=None):
        """context=True (openings): a first panel = the whole view-1 photo, so the wall around the outline is seen."""
        crops = [self.crop(v1, marks, [], 0.0)] if context else []
        labels = [f"whole photo {v1}"] if context else []
        crops.append(self.crop(v1, marks, focus1, pad1, inbox=inbox))
        labels.append(f"view 1 (photo {v1})")
        if v2 is not None:
            crops.append(self.crop(v2, marks, focus2, pad2, inbox=inbox))
            labels.append(f"view 2 (photo {v2}, other viewpoint)")
        return self.sheet(head, crops, labels), {"frame": int(v1), "frames": [int(v1)] + ([int(v2)] if v2 is not None else [])}


# ---- item-level answer pool (--answer-pool): an earlier work dir's answers, keyed by what the item IS (v1 boxes, geometry),
# so a re-batched step re-asks only items that are new or changed ----
def v1t(names) -> tuple:
    return tuple(sorted(names, key=lambda n: int(n[len("Object"):])))


def opening_key(o: dict, fz: float) -> tuple:
    return (o["wall"], tuple(round(x, 3) for x in o["u"]), tuple(round(z - fz, 3) for z in o["z"]), o["type"],
            round(float(o["width"]), 3), round(float(o["height"]), 3))


def box_key(b: dict) -> tuple:
    return tuple(round(float(x), 4) for x in list(b["center"]) + list(b["size"])) + (round(float(b["yaw"]), 2),)


def load_pool(d: Path) -> dict:
    """earlier work dir -> {(step, item key): answer row}. Only answers given to an item of identical content are reusable."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    cm = json.loads((d / "prejudge" / "category_map.json").read_text())
    pi, prov = cm["prep_inputs"], cm["provenance_v1"]
    man = json.loads((d / "prejudge" / "manifest.json").read_text())
    fz = float(man["fz"])
    name2v1 = {r["name"]: v1t([r["v1_name"]]) for r in cm["rows"] if r["in_shell"]}
    out = {}
    for r in pi["openings"]:
        if r.get("vlm") is None:
            continue
        o = {"wall": r["wall"], "u": r["u"], "z": [z + fz for z in r["z_above_floor"]], "type": r["src_type"],
             "width": r["width"], "height": r["height"]}
        k = (r["wall"], tuple(round(x, 3) for x in r["u"]), tuple(round(z, 3) for z in r["z_above_floor"]), r["src_type"],
             round(float(r["width"]), 3), round(float(r["height"]), 3))
        out[("openings", k)] = {"answer": r["vlm"], "what": r.get("what"), "reason": r.get("reason"), "call": r.get("call"),
                                "observed": r.get("observed")}
    for q in pi["pairs"]:
        if q.get("answer") is not None:
            out[("pairs", tuple(sorted([name2v1[q["A"]], name2v1[q["B"]]])))] = {k: q.get(k) for k in ("answer", "reason", "call",
                                                                                                        "observed")}
    post = dict(name2v1)
    for g in pi["same_object_groups"]:
        out[("count", tuple(sorted(name2v1[m] for m in g["members"])))] = {"answer": g.get("count"), "reason": g.get("reason"),
                                                                            "call": g.get("call"), "observed": g.get("observed")}
        if g.get("merged"):
            post[g["members"][0]] = v1t([x for m in g["members"] for x in name2v1[m]])
    for r in pi["floor"]:
        out[("floor", (post[r["name"]], round(float(r["bottom_before"]), 4), round(float(r["local_floor"]["z"]), 4)))] = {
            "answer": r.get("vlm"), "reason": r.get("reason"), "call": r.get("call"), "observed": True}
    for r in pi["desks"].get("pairs", []):
        if r.get("by") == "VLM":
            out[("desks", (tuple(sorted([post[r["pair"][0]], post[r["pair"][1]]])), round(float(r["gap_m"]), 4)))] = {
                "answer": r.get("vlm"), "reason": r.get("reason"), "call": r.get("call"), "observed": r.get("observed")}
    jf = d / "judge" / "answers.json"
    if jf.is_file():
        J = json.loads(jf.read_text())
        boxes = seed_boxes(pickle.load(open(d / "prejudge" / "objects.pkl", "rb")))
        for n, row in J["objects"].items():
            out[("judge_object", (v1t(prov[n]), box_key(boxes[n])))] = row
        holes = pickle.load(open(d / "prejudge" / "wall_holes.pkl", "rb"))
        pts = {nm: tuple(round(float(x), 4) for p3 in bp for x in p3) for rec in holes.values() if rec
               for nm, bp in zip(rec["name"], rec["bbox_points"])}
        for hn, row in J["openings"].items():
            out[("judge_opening", pts[hn])] = row
    return out


# ---- the driver ----
class Prep:
    def __init__(self, v1: Path, scan_a: Path, work: Path, cap: int, workers: int, mock: dict | None, seed: Path | None = None,
                 names_recheck: Path | None = None, pools: list | None = None, names_reask: list | None = None,
                 recheck_rule: str = "name_set_1030", inventory_list: bool = False, replay: Path | None = None):
        from litereality_agent.evidence_kit.read_scan import Scan
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S
        self.S, self.v1, self.scan_a, self.work, self.cap, self.workers, self.mock = S, v1, scan_a, work, cap, workers, mock
        self.seed = seed   # an earlier work dir whose finished calls are copied when prompt + photos are identical
        self.names_recheck = names_recheck   # earlier work dir whose name answers are kept unless affected
        self.names_reask = list(names_reask or [])   # v1 boxes whose name is asked again (requires --names-recheck)
        self.recheck_rule = recheck_rule             # which earlier answers --names-recheck asks again
        self.inventory_list = bool(inventory_list)   # names from the per-frame list question (default off)
        self.replay = replay                         # stored list answers; a missing one stops the run
        self.pool, self.pool_src = {}, {}
        for d in pools or ():   # first given = preferred (keeps the earliest answer of an unchanged item)
            for k, v in load_pool(d).items():
                if k not in self.pool:
                    self.pool[k], self.pool_src[k] = v, str(d)
        self.lock = threading.Lock()
        self.man1 = json.loads((v1 / "manifest.json").read_text())
        self.cm1 = json.loads((v1 / "category_map.json").read_text())
        self.scene = self.man1["scene"]
        for n in ("walls", "wall_holes", "floor", "objects"):
            if BI.md5(v1 / f"{n}.pkl") != self.man1["out_md5"][f"{n}.pkl"]:
                raise SystemExit(f"v1 {n}.pkl changed since its manifest")
        self.op_res = Path(self.man1["sources"]["openings"])
        self.op_dir = self.op_res.parent
        R = json.loads(self.op_res.read_text())
        # LR-A walls = the polygon walls (build_inputs.lra_walls); rows on interior wall candidates are recorded, not cut
        self.fz, self.cz, self.walls, self.union = float(R["fz"]), float(R["cz"]), BI.lra_walls(R), R["rows"]["union"]["ours"]
        if abs(self.fz - float(self.man1["fz"])) > 1e-9:
            raise SystemExit("openings fz != v1 manifest fz")
        ents = pickle.load(open(v1 / "objects.pkl", "rb"))
        self.v1_order = [e["object_type"] for e in ents]
        cb = self.cm1["boxes"]
        self.b1 = {}
        for e in ents:   # v1 regression: the category_map Z-up box rebuilds the v1 entry
            n = e["object_type"]
            chk = BI.object_entry(self.scene, n, cb[n]["c"], cb[n]["size"], cb[n]["yaw"])
            if not BI.same({k: chk[k] for k in ("bbox", "rotation", "position", "top_down_rect")},
                           {k: e[k] for k in ("bbox", "rotation", "position", "top_down_rect")}):
                raise SystemExit(f"regression: {n} category_map box != v1 objects.pkl entry")
            self.b1[n] = {"name": n, "c": [float(x) for x in cb[n]["c"]], "size": [float(x) for x in cb[n]["size"]],
                          "yaw": float(cb[n]["yaw"]), "cat": None, "v1": [n]}
        v1ops = [o for o in self.union if o["type"] in ("Door", "Window") and o["wall"] < len(self.walls)]
        if not BI.same(BI.holes_pkl(self.scene, self.walls, v1ops, self.fz, self.cz, False),
                       pickle.load(open(v1 / "wall_holes.pkl", "rb"))):
            raise SystemExit("regression: v1 openings through holes_pkl != v1 wall_holes.pkl")
        self.scan = Scan(str(scan_a))
        self.ids = S.frames_a(scan_a)
        t0 = time.time()
        self.P, self.N, self.frames = S.fuse(self.scan, self.ids, log=lambda *a: None)
        self.fuse_rec = {"frames_a": len(self.ids), "points": int(len(self.P)), "seconds": round(time.time() - t0, 1),
                         "rule": "seed_edit/surfaces.fuse (legacy DF:130-151)"}
        self.V = Views(self.scan, self.ids, self.frames)
        self.ledger = work / "calls.jsonl"
        self.agree, self.agree_steps = [], {}   # agree2 (agree_note / write_agreement)

    # -- calls --
    def used(self) -> int:
        if not self.ledger.is_file():
            return 0
        return sum(1 for ln in self.ledger.read_text().splitlines() if ln.strip() and json.loads(ln)["event"] == "start")

    def log(self, **kw):
        with self.lock:
            with open(self.ledger, "a") as fh:
                fh.write(json.dumps({"t": time.strftime("%F %T"), **kw}, ensure_ascii=False) + "\n")

    def agree_note(self, step: str, cdir: Path, labels: list):
        """agree2: one decision call's agreement record (seed_edit ask AGREE_FILE) -> self.agree rows with the item ids
        (labels = [(call-local label, item id)]). Reader: run() -> <work>/agreement.json (write_agreement)."""
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A
        f = Path(cdir) / A.AGREE_FILE
        if not f.is_file():
            return
        rec = json.loads(f.read_text())
        st = self.agree_steps.setdefault(step, {"calls": 0, "items": 0, "agreed": 0, "disagree": 0})
        st["calls"] += 1
        for lab, i in labels:
            row = rec["items"].get(str(lab))
            if row is None:
                continue
            st["items"] += 1
            st["agreed" if row["agreed"] else "disagree"] += 1
            if not row["agreed"]:
                self.agree.append({"step": step, "id": i, "call": str(cdir), "label": str(lab), "key": rec["key"],
                                   "first": row["first"], "second": row["second"], "used": "unknown",
                                   "state": "disagree", "qc": "stage 4/5: check this item against the photos"})

    def write_agreement(self):
        """agree2: <work>/agreement.json = every decision call's two-answer agreement (per step counts + the disagree list,
        each with the item id, both values and the value used). Rebuilt from the stored call records on every run (as prejudge).
        Readers: run()'s END line (count + items) and, via build_inputs.judged(agreement=) -> <out>/agreement.json (only when
        the disagree list is not empty), the stage-4/5 photo check (supervise/review.py objqc). -> the record."""
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A
        rec = {"scene": self.scene, "rule": A.AGREE_RULE, "names_rule": NAMES_DISAGREE_RULE, "steps": self.agree_steps,
               "disagree": self.agree}
        (self.work / "agreement.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        return rec

    def reuse_seed(self, cdir: Path, prompt: str, frames: list, key: str, judge: bool = False) -> bool:
        """copy the finished call of the same name from the seed work dir when its prompt.txt and the photo frames of
        its images equal the new ones (content check, never by name alone). -> True when copied (0 calls)."""
        if self.seed is None:
            return False
        rel = cdir.relative_to(self.work)
        old = self.seed / rel
        if not (old / "parsed.json").is_file():
            return False
        old_frames = [m.get(key) for m in json.loads((old / "maps.json").read_text())]
        if (old / "prompt.txt").read_text() != prompt or old_frames != frames:
            return False
        cdir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(old, cdir)
        self.log(event="reused", step=str(rel.parts[-1]), dir=str(cdir), source=str(old))
        return True

    def seed_ledger(self):
        """the seed work dir's spent calls count against this work dir's cap (same scene, one budget)."""
        if self.seed is None or self.ledger.is_file():
            return
        lines = (self.seed / "calls.jsonl").read_text().splitlines() if (self.seed / "calls.jsonl").is_file() else []
        self.ledger.write_text("".join(ln + "\n" for ln in lines if ln.strip()))
        self.log(event="seeded_from", dir=str(self.seed), spent=sum(1 for ln in lines if ln.strip() and json.loads(ln)["event"] == "start"))

    def judge_known(self, pre: Path) -> dict:
        """judge items identical to an item an earlier judge answered (same v1 boxes, same box to 0.1 mm, same hole)."""
        if not self.pool:
            return {}
        from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
        prov = json.loads((pre / "category_map.json").read_text())["provenance_v1"]
        boxes = seed_boxes(pickle.load(open(pre / "objects.pkl", "rb")))
        known = {"object": {}, "opening": {}}
        for n, b in boxes.items():
            k = ("judge_object", (v1t(prov[n]), box_key(b)))
            if k in self.pool:
                known["object"][n] = {**self.pool[k], "reused_from": self.pool_src[k]}
        for rec in pickle.load(open(pre / "wall_holes.pkl", "rb")).values():
            for hn, bp in (zip(rec["name"], rec["bbox_points"]) if rec else []):
                k = ("judge_opening", tuple(round(float(x), 4) for p3 in bp for x in p3))
                if k in self.pool:
                    known["opening"][hn] = {**self.pool[k], "reused_from": self.pool_src[k]}
        return known

    def record_matches(self, cdir: Path, prompt: str, frames: list, key: str) -> bool:
        """a finished call record (<cdir>/parsed.json) vs the call about to be made (its prompt + the photo
        frames of its images, maps.json key `key`). True = same prompt and frames (reused, 0 calls). False = proven made for
        other items / photos. SystemExit = cannot be proven either way (prompt.txt / maps.json missing or unreadable): refused
        as before (inspect by hand). Readers: ask_all, ask_cached, run() steps 7 / 7b (judge call dirs)."""
        try:
            old_prompt = (cdir / "prompt.txt").read_text()
            old_frames = [m.get(key) for m in json.loads((cdir / "maps.json").read_text())]
        except (OSError, ValueError, AttributeError, TypeError) as e:
            raise SystemExit(f"{cdir}: finished call record unreadable ({type(e).__name__}: {e}); cannot tell whether it was "
                             "made for these items / photos: inspect it, move it aside and rerun (never reused)")
        return old_prompt == prompt and old_frames == frames

    def aside(self, path: Path, why: str) -> Path:
        """a record
        PROVEN made for other input (record_matches False, or judge answers whose input_md5 differ) is moved to
        <work>/_aside_auto_<HHMM>/<its path under work> (one root per process; never deleted, never overwritten, never reused)
        so a redo on new code proceeds; one ledger line (event aside_stale, read by the operator / used() ignores it) + one
        stderr line per moved path. -> its new place."""
        path = Path(path)
        with self.lock:
            if getattr(self, "_aside_root", None) is None:
                hm = time.strftime("%H%M")
                root, k = self.work / f"_aside_auto_{hm}", 2
                while root.exists():   # another process of the same minute: its own root
                    root, k = self.work / f"_aside_auto_{hm}_{k}", k + 1
                self._aside_root = root
            dst = base = self._aside_root / path.relative_to(self.work)
            k = 2
            while dst.exists():
                dst, k = base.with_name(f"{base.name}.{k}"), k + 1
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dst))
        self.log(event="aside_stale", dir=str(path), to=str(dst), why=why)
        print(f"prep_inputs: moved aside (stale: {why}): {path} -> {dst}", file=sys.stderr, flush=True)
        return dst

    def stale_aside(self, cdir: Path, prompt: str, frames: list, key: str, what: str = "call") -> bool:
        """a finished record at cdir that is proven made for other items / photos -> aside(); True when moved.
        No finished record or a matching one -> False (nothing moved). Unreadable -> SystemExit (record_matches)."""
        if (cdir / "parsed.json").is_file() and not self.record_matches(cdir, prompt, frames, key):
            self.aside(cdir, f"finished {what} record was made for other items / photos (input changed)")
            return True
        return False

    def judge_planned(self, calls: list, dry: Path, jdir: Path, what: str) -> list:
        """steps 7 / 7b: the dry plan's call dirs mapped into jdir; a stored record made for other items / photos is moved
        aside, a missing one is copied from the seed work dir when equal (reuse_seed). -> planned dirs."""
        planned = [c["dir"].replace(str(dry), str(jdir)) for c in calls]
        for c, p in zip(calls, planned):
            prompt = (Path(c["dir"]) / "prompt.txt").read_text()
            self.stale_aside(Path(p), prompt, list(c["views"]), "frame", what)
            if not (Path(p) / "parsed.json").is_file():
                self.reuse_seed(Path(p), prompt, list(c["views"]), "frame", judge=True)
        return planned

    def judge_stale(self, jdir: Path, pre: Path) -> list:
        """step 7 before reuse: stored answers.json / host_members.json whose input_md5 (objects.pkl,
        wall_holes.pkl) differ from this pre-judge input are moved aside (rebuilt below from the call records that still match,
        0 calls for those); host_members.json is built from answers.json, so it follows a stale answers.json. Unreadable or
        no input_md5 = not provable -> SystemExit (refused as before). -> the moved paths' new places."""
        cur = {f: BI.md5(pre / f) for f in ("objects.pkl", "wall_holes.pkl")}
        moved, stale_answers = [], False
        for fn in ("answers.json", JU.MEMBERS_FILE):
            fp = jdir / fn
            if not fp.is_file():
                continue
            try:
                old = json.loads(fp.read_text())["input_md5"]
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"{fp}: unreadable or no input_md5 ({type(e).__name__}: {e}); cannot tell whether it was made "
                                 "for this pre-judge input: inspect it, move it aside and rerun (never reused)")
            if old != cur:
                moved.append(self.aside(fp, "made for another pre-judge input (objects.pkl / wall_holes.pkl md5 differ)"))
                stale_answers = stale_answers or fn == "answers.json"
            elif fn == JU.MEMBERS_FILE and stale_answers:
                moved.append(self.aside(fp, "built from a stale answers.json"))
        return moved

    def ask_all(self, step: str, jobs: list) -> list:
        """jobs [(call_dir, images, prompt, mock_fn)] -> parsed answers (same order). Budget checked for every new call
        BEFORE any is started; finished calls are reused (not counted again)."""
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A
        agree = AGREE_KEY.get(step)
        new = []
        for cdir, images, prompt, _ in jobs:
            frames = [m.get("frames") for _, m in images]
            self.stale_aside(cdir, prompt, frames, "frames")   # proven stale -> moved, asked again below
            if (cdir / "parsed.json").is_file():   # reuse only a record made for exactly these items and photos
                pass
            elif cdir.exists():   # kept refusal: a failed call is not proven stale (it may hold a spent call to inspect)
                raise SystemExit(f"{cdir}: unfinished call record (no parsed.json) = a failed call; inspect it, move it aside "
                                 "and rerun (never overwritten)")
            elif not self.reuse_seed(cdir, prompt, frames, "frames"):
                new.append(cdir)
            if agree is not None and not (cdir / A.AGREE_DIR / "parsed.json").is_file():   # agree2: the second answer
                new.append(cdir / A.AGREE_DIR)
        if self.mock is None and self.used() + len(new) > self.cap:
            raise SystemExit(f"call cap: {self.used()} used + {len(new)} planned for '{step}' > cap {self.cap}; stopped "
                             "before calling (nothing skipped silently)")

        def one(job):
            cdir, images, prompt, mfn = job
            pending = [d for d in [cdir] + ([cdir / A.AGREE_DIR] if agree is not None else []) if not (d / "parsed.json").is_file()]
            if self.mock is None:
                for d in pending:
                    self.log(event="start", step=step, dir=str(d), group=STEP_GROUP[step], images=len(images))
            t0 = time.time()
            try:
                r = A.ask(cdir, images, prompt, mock=self.mock, mock_answer=mfn, codex_group=STEP_GROUP[step],
                          role=f"t3_inputprep_{step}", agree=agree)
            except Exception as e:   # reported as-is; the driver stops after the batch
                if self.mock is None:
                    for d in pending:
                        self.log(event="error", step=step, dir=str(d), error=f"{type(e).__name__}: {e}"[:2000])
                raise
            if self.mock is None:
                m = r.get("meta") or {}
                for d in pending:
                    md = m if d == cdir else (m.get("agreement") or {}).get("second") or {}
                    self.log(event="done", step=step, dir=str(d), seconds=round(time.time() - t0, 1), model=md.get("model"),
                             effort=md.get("effort"), backend=md.get("backend"), parsed=r.get("parsed") is not None)
            return r
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as ex:
            return list(ex.map(one, jobs))

    def run_step(self, step: str, items: list, make_image, prompt_fn, keys: tuple, allowed: dict) -> dict:
        """items [{"id", ...}] -> {id: answer row}. One image per item, <= BATCH items per call, in item order."""
        out, jobs, batches = {}, [], []
        obs = []
        for it in items:
            img = make_image(it)
            if img is None:
                out[it["id"]] = {**{k: "unknown" for k in keys}, "observed": False,
                                 "why": "no frame-A photo shows it (seed_edit ask.view_scores, depth-supported)"}
            else:
                obs.append((it, img))
        for b0 in range(0, len(obs), BATCH):
            grp = obs[b0:b0 + BATCH]
            cdir = self.work / "calls" / f"{step}_{b0 // BATCH:02d}"
            members = [dict(it, label=str(k + 1)) for k, (it, _) in enumerate(grp)]
            mfn = None
            if self.mock is not None:
                table = self.mock.get(step, {})
                mfn = (lambda maps, ms=members, t=table: {"items": {m["label"]: {**{k: "unknown" for k in keys},
                                                                                 keys[0]: t.get(m["mock_key"], "unknown")}
                                                                    for m in ms}})
            jobs.append((cdir, [im for _, im in grp], prompt_fn(members), mfn))
            batches.append((cdir, members))
        res = self.ask_all(step, jobs)
        for (cdir, members), r in zip(batches, res):
            self.agree_note(step, cdir, [(m["label"], m["id"]) for m in members])
            got = ((r.get("parsed") or {}).get("items") or {}) if isinstance(r.get("parsed"), dict) else {}
            for m in members:
                a = got.get(m["label"]) if isinstance(got, dict) else None
                a = a if isinstance(a, dict) else {}
                row = {"observed": True, "call": str(cdir), "label": m["label"], "views": m.get("views")}
                for k in keys:
                    v = a.get(k)
                    if k in allowed:   # an answer outside the closed set -> the set's "unknown" ("unsure" for location)
                        row[k] = v if v in allowed[k] else ("unknown" if "unknown" in allowed[k] else allowed[k][-1])
                        if v not in allowed[k]:
                            row[f"raw_{k}"] = v
                    else:
                        row[k] = v if isinstance(v, str) else ""
                out[m["id"]] = row
        return out

    # -- step 1: names --
    def names(self) -> dict:
        items = []
        for n in self.v1_order:
            b = self.b1[n]
            items.append({"id": n, "mock_key": n, "box": b, "size": b["size"], "bottom": bottom(b) - self.fz})
        img_dir = self.work / "evidence" / "names"

        # every box's photos carry the in-box depth mask of the names re-ask (pixels whose depth point lies
        # outside the box darkened) + its prompt sentence. Reason: the plain crop shows what stands BEHIND a box as bright as what is
        # in it, so the model can name the thing behind.
        def make(it):
            sb = seed(it["box"])
            v1, v2, how = self.V.pick([sb])
            it["views"] = [v1, v2, how]
            if v1 is None:
                return None
            return self.V.item_image("", v1, v2, [(sb, RED, 5)], [sb], [sb], EV["pad_single"], EV["pad_single"], inbox=sb)

        def prompt(ms):
            lines = "\n".join("#%s: box %.2f x %.2f x %.2f m, bottom %.2f m above the floor" % (m["label"], *m["size"], m["bottom"])
                              for m in ms)
            return NAME_PROMPT.format(n=len(ms), items=lines).replace(INBOX_ANCHOR, INBOX_ANCHOR + INBOX_NOTE)
        keys, allowed = ("category", "what", "location", "reason"), {"category": CATS, "location": LOCS}
        if self.names_recheck is None:
            out = self._step_numbered("names", items, make, prompt, keys, allowed, img_dir)
            return self._names_reask(items, out, prompt, keys, allowed) if self.names_reask else out
        # recheck: earlier answers from the recheck source's pre-judge category_map rows; re-ask only NAME_RECHECK_FROM
        rows = {r["v1_name"]: r for r in json.loads((self.names_recheck / "prejudge" / "category_map.json").read_text())["rows"]}
        if sorted(rows) != sorted(self.v1_order):
            raise SystemExit(f"--names-recheck {self.names_recheck}: its rows are not this v1's boxes")
        out, ask_items = {}, []
        for it in items:
            r = rows[it["id"]]
            first = {**{k: r["vlm"].get(k) for k in keys}, "observed": r.get("observed"), "call": r.get("call"), "views": r.get("views")}
            if RECHECK_RULES[self.recheck_rule](r) and r.get("observed"):
                ask_items.append(it)
                out[it["id"]] = {"first": first}
            else:
                out[it["id"]] = {**first, "source": f"earlier answer kept (not affected by {self.recheck_rule})",
                                 **({"why": r.get("why")} if not r.get("observed") else {})}
        new = self._step_numbered("names_recheck", ask_items, make, prompt, keys, allowed, img_dir) if ask_items else {}
        for it in ask_items:
            out[it["id"]] = {**new[it["id"]], "first": out[it["id"]]["first"], "source": f"re-asked ({self.recheck_rule})"}
        return self._names_reask(items, out, prompt, keys, allowed) if self.names_reask else out

    def _names_reask(self, items, out, prompt, keys, allowed):
        """listed boxes asked again (same closed question, photos with the in-box depth mask), after the names step
        (fresh) or after the recheck."""
        if True:
            rq = [dict(it) for it in items if it["id"] in self.names_reask]
            if sorted(it["id"] for it in rq) != sorted(self.names_reask):
                raise SystemExit(f"--names-reask {sorted(self.names_reask)}: not all are v1 boxes")

            def make_in(it):
                sb = seed(it["box"])
                v1, v2, how = self.V.pick([sb])
                it["views"] = [v1, v2, how]
                if v1 is None:
                    return None
                return self.V.item_image("", v1, v2, [(sb, RED, 5)], [sb], [sb], EV["pad_single"], EV["pad_single"], inbox=sb)

            def prompt_in(ms):   # names() prompts already carry INBOX_NOTE; never inserted twice
                p = prompt(ms)
                return p if INBOX_NOTE in p else p.replace(INBOX_ANCHOR, INBOX_ANCHOR + INBOX_NOTE)
            got = self._step_numbered("names_reask", rq, make_in, prompt_in, keys, allowed, self.work / "evidence" / "names_reask")
            for it in rq:
                prev = {k: v for k, v in out[it["id"]].items() if k not in ("first", "source")}
                out[it["id"]] = {**got[it["id"]], "first": prev, "source": "re-asked on request (box suspected misnamed), photos "
                                 "with pixels outside the box darkened (depth)"}
        return out

    def _step_numbered(self, step, items, make, prompt, keys, allowed, img_dir):
        """run_step with each item image headed by its call-local number '#k' (the number the prompt uses).
        An item whose content key ("v1key") has an answer in the answer pool is not asked again (row reused + recorded)."""
        pooled = {}
        for it in items:
            k = (step, it.get("v1key"))
            if it.get("v1key") is not None and k in self.pool:
                pooled[it["id"]] = {**self.pool[k], "reused_item_from": self.pool_src[k]}
        items = [it for it in items if it["id"] not in pooled]
        if not items:
            return pooled
        imgs = {}
        for it in items:
            r = make(it)
            imgs[it["id"]] = r
        obs = [it for it in items if imgs[it["id"]] is not None]
        lab = {it["id"]: str(k % BATCH + 1) for k, it in enumerate(obs)}
        img_dir.mkdir(parents=True, exist_ok=True)

        def make_final(it):
            r = imgs[it["id"]]
            if r is None:
                return None
            im, m = r
            from PIL import ImageDraw, ImageFont
            try:
                fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
            except OSError:
                fb = ImageFont.load_default()
            ImageDraw.Draw(im).text((12, 8), f"#{lab[it['id']]}", fill=(0, 0, 0), font=fb)
            im.save(img_dir / f"{it['id'].replace('|', '+')}.jpg", quality=EV["jpeg_q"])
            return im, m
        res = self.run_step(step, items, make_final, prompt, keys, allowed)
        res.update(pooled)
        return res

    # -- the inventory list (per-frame list question -> union -> one second look -> closed drop rules).
    # Principle borrowed (Group3D arXiv 2603.21944): a per-view MLLM proposes what is present, the union over views is the
    # scene vocabulary, before any merging. Ours: the boxes stay the detector clusters; the list only says what exists and
    # what kind it is, every size / position / distance below is measured by code. --
    def ask_cached(self, step: str, jobs: list) -> list:
        """ask_all; in replay mode (--replay <dir>) the stored answer of the same call name = <frame or batch>_<prompt hash>.
        A stored answer that is missing stops the run before anything is asked (no silent call)."""
        if self.replay is None:
            return self.ask_all(step, jobs)
        miss = []
        for cdir, _images, prompt, _ in jobs:
            src = self.replay / "calls" / cdir.name
            # an existing record is kept only when made for these items / photos
            if (cdir / "parsed.json").is_file() and not self.stale_aside(cdir, prompt, [m.get("frames") for _, m in _images],
                                                                         "frames"):
                continue
            if not (src / "parsed.json").is_file() or (src / "prompt.txt").read_text() != prompt:
                miss.append(cdir.name)
                continue
            cdir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, cdir)
            self.log(event="replayed", step=step, dir=str(cdir), source=str(src))
        if miss:
            raise SystemExit(f"replay: no stored answer for {len(miss)} '{step}' question(s) (call name = <frame or batch>_"
                             f"<prompt hash>): {', '.join(miss)} under {self.replay / 'calls'}; nothing was asked")
        return [{**json.loads((cdir / "parsed.json").read_text()), "dir": str(cdir)} for cdir, *_ in jobs]

    def list_frames(self) -> tuple[dict, dict]:
        """The QC frame set at stage entry: supervise/review.qc_frame_set as it is, on the detector boxes + the shell
        surfaces of the v1 folder. -> (frame set, {v1 box: {frame: visible share}})."""
        from litereality_agent.pipeline.scene_init.layout import adapter
        from litereality_agent.pipeline.supervise import review as RV
        shell = adapter.shell_from_scene_data(self.v1)
        ids = [int(i) for i in self.ids]
        cells, bg = RV.qc_depth_pass(shell, "Floor0", "Ceiling0", ids, self.frames)
        vis = RV.visibility({n: seed(self.b1[n]) for n in self.v1_order}, ids, self.frames)
        box_vis = {n: dict(vis[n]) for n in self.v1_order}
        for f, row in bg.items():
            for i, r in row.items():
                vis.setdefault(i, {})[f] = r["frac"]
        for i in ["Floor0", "Ceiling0", *shell["walls"]]:
            vis.setdefault(i, {})
        return RV.qc_frame_set(vis, ids, cells, RV.qc_look(self.frames, ids), len(self.v1_order)), box_vis

    def list_image(self, f: int, shown: dict) -> list:
        """Frame f upright, twice: the plain photo and the photo with the numbered outlines of `shown` {number: v1 box}."""
        from PIL import Image, ImageDraw, ImageFont
        A = self.V.A
        cam = A.rgb_cam(self.scan, f)
        img = Image.open(self.scan.rgb_path(f)).convert("RGB")
        W, H = img.size
        k = A.upright_k(cam)
        plain = img.rotate(90 * k, expand=True) if k else img.copy()
        dr = ImageDraw.Draw(img)
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        proj = {num: A.project(cam, A.corners(seed(self.b1[n]))) for num, n in shown.items()}
        for halo in (True, False):
            for j, num in enumerate(shown):
                uv, z = proj[num]
                for a, b in edges:
                    if z[a] > 0.05 and z[b] > 0.05:
                        dr.line([tuple(uv[a]), tuple(uv[b])], fill=(0, 0, 0) if halo else LIST_COLORS[j % len(LIST_COLORS)],
                                width=9 if halo else 4)
        marked = img.rotate(90 * k, expand=True) if k else img
        Wr, Hr = marked.size
        d2 = ImageDraw.Draw(marked)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 34)
        except OSError:
            font = ImageFont.load_default()
        placed = []
        for j, num in enumerate(shown):   # number tag at the top-left of the outline's projection, moved down off earlier tags
            uv, z = proj[num]
            pts = [A._rot_pt(x, y, k, W, H) for (x, y), zz in zip(uv, z) if zz > 0.05]
            if not pts:
                continue
            p = np.clip(np.array(pts, float), [0, 0], [Wr - 1, Hr - 1])
            tw, th = int(d2.textlength(str(num), font=font)) + 10, 40
            x0, y0 = int(min(p[:, 0].min(), Wr - tw)), int(min(p[:, 1].min(), Hr - th))
            while any(abs(x0 - a) < tw and abs(y0 - b) < th for a, b in placed) and y0 + 2 * th < Hr:
                y0 += th
            placed.append((x0, y0))
            d2.rectangle([x0, y0, x0 + tw, y0 + th], fill=LIST_COLORS[j % len(LIST_COLORS)], outline=(0, 0, 0), width=2)
            d2.text((x0 + 5, y0 + 1), str(num), fill=(0, 0, 0), font=font)
        s = LIST_LONG_PX / max(Wr, Hr)
        size = (max(1, round(Wr * s)), max(1, round(Hr * s)))
        m = {"frame": int(f), "frames": [int(f)]}
        return [(plain.resize(size, Image.LANCZOS), dict(m)), (marked.resize(size, Image.LANCZOS), dict(m))]

    def list_measure(self, n: str, rec: dict) -> dict:
        """What code measures for the closed rules of one box: best_px = short side (px, native photo) of the box's
        projection in its best view; outside_m = distance of the footprint from the floor polygon (0 when they overlap);
        own_mask = G-SAM instances with > 1/2 of their points in the box whose phrase names the box's build tag
        (build_inputs.person_rule's measurement; None = not measurable: no person frame, no evidence dir, no vocabulary);
        scan_frames = number of capture frames that see the box (the view_scores below = the box_vis of list_frames, over
        ALL frames, depth-supported), read by seed_edit/write.keep_rule for the frame test of a detector box."""
        from PIL import Image
        A, b, sb = self.V.A, self.b1[n], seed(self.b1[n])
        sc = A.view_scores(sb, self.ids, self.frames)
        best_px = None
        if sc:
            f = max(sc, key=lambda g: (sc[g] * self.V.area(sb, g), -g))
            uv, z = A.project(A.rgb_cam(self.scan, f), A.corners(sb))
            with Image.open(self.scan.rgb_path(f)) as im:
                W, H = im.size
            p = np.asarray(uv, float)[np.asarray(z) > 0.05]
            if len(p):
                best_px = int(max(0.0, min(min(W, p[:, 0].max()) - max(0, p[:, 0].min()),
                                           min(H, p[:, 1].max()) - max(0, p[:, 1].min()))))
        poly = np.array([w["a"] for w in self.walls], float)
        fp = footprint(b)
        outside = 0.0 if poly_area(poly_clip(poly, fp)) > 0 or inside_poly([tuple(x) for x in poly], b["c"][:2]) \
            else round(min(seg_dist(q, poly[i], poly[(i + 1) % len(poly)]) for q in list(fp) + [np.asarray(b["c"][:2], float)]
                           for i in range(len(poly))), 4)
        own, e_dir = None, os.environ.get(BI.PERSON_ENV, "").strip()
        tag = rec.get("build_tag")
        pix = self.person_pix(sb) if str(tag or "").lower() in BI._P5_PREFIX_WORDS else None   # (reader: write.keep_rule)
        trig = rec.get("person_frames") or (pix and pix["share"] > W_KEEP_PIX())
        if trig and e_dir and Path(e_dir).is_dir() and str(tag or "").lower() in BI._P5_PREFIX_WORDS:
            if getattr(self, "_gsam", None) is None:
                g = BI._p5_load(e_dir, self.S.frames_a(self.scan_a))
                self._gsam = (g, BI._p5_instance_phrases(g, e_dir))
            g, phr = self._gsam
            hit = [c for c in g.assign(dict(sb, category=str(tag).lower()))
                   if BI._p5_compatible(tag, BI._top_phrase(phr[c["id"]]["phrases"]) or "")]
            own = {"instances": len(hit), "share": max((float(c["share_in_box"]) for c in hit), default=0.0)}
        out = {"best_px": best_px, "outside_m": outside, "own_mask": own, "scan_frames": len(sc)}
        if pix is not None:
            out["person_pix"] = pix
        of = self.own_frames(sb)   # FAKE_RULE (reader: seed_edit/write.keep_rule _fake)
        if of is not None:
            out.update(own_frames=of[0], own_points=of[1])
        return out

    def own_frames(self, sb: dict):
        """FAKE_RULE measurement: the box's own depth points = in-box points (person_pix's pooled capture points) not
        under the person mask and not in the shell band (within layout/graph.AGAINST_TOL of a wall line or of the ceiling).
        -> (frames with >= surfaces.TT_MIN_PTS own points, own points) | None without a person mask dir (not measured)."""
        if self.person_pix(sb) is None:
            return None
        cnt = self.own_counts(sb)
        return int((cnt >= self.S.TT_MIN_PTS).sum()), int(cnt.sum())

    def shell_band(self) -> np.ndarray:
        """Pooled points within layout/graph.AGAINST_TOL of a wall line or of the ceiling (own_frames' shell band; cached)."""
        from litereality_agent.pipeline.scene_init.layout import graph as G
        if getattr(self, "_shell", None) is None:
            P = self.points_pool()[0]
            poly = np.array([w["a"] for w in self.walls], float)
            near = P[:, 2] > self.cz - G.AGAINST_TOL
            for i in range(len(poly)):
                a, b = poly[i], poly[(i + 1) % len(poly)]
                d = b - a
                t = np.clip(((P[:, :2] - a) @ d) / max(float(d @ d), 1e-12), 0.0, 1.0)
                near |= np.linalg.norm(P[:, :2] - (a + t[:, None] * d), axis=1) < G.AGAINST_TOL
            self._shell = near
        return self._shell

    def own_counts(self, sb: dict) -> np.ndarray:
        """Own depth points of box sb per capture frame (index = position in self.ids): in-box pooled points, not under the
        person mask of their frame, not in the shell band (own_frames' measurement, kept per frame)."""
        P, isp, fi = self.points_pool()
        k = self.S.in_obb(P, sb) & ~isp & ~self.shell_band()
        return np.bincount(fi[k], minlength=len(self.ids))

    def frame_refs(self, names=None) -> dict:
        """FRAME_REFS_RULE: per detector box and capture frame, the box's own depth points and its own photo
        mask (G-SAM instances assigned to the box, GsamMasks.assign = the own_mask measurement; their mask ids in that frame's
        mask png, pixel count, bounding rectangle normalised to the photo in capture orientation). Written into
        inventory_list.json "frame_refs" (make_list; `prep_inputs.py frame_refs` on a stored list). No model call."""
        from PIL import Image
        S = self.S
        e_dir = os.environ.get(BI.PERSON_ENV, "").strip()
        g, phr = None, {}
        if e_dir and Path(e_dir).is_dir():
            if getattr(self, "_gsam", None) is None:
                g0 = BI._p5_load(e_dir, S.frames_a(self.scan_a))
                self._gsam = (g0, BI._p5_instance_phrases(g0, e_dir))
            g, phr = self._gsam
        q_of = {int(f): int(g.idx_of_pos[j]) for j, f in enumerate(self.ids)} if g is not None else {}
        boxes, need = {}, {}
        todo = list(names or self.v1_order)
        top: dict[int, tuple] = {}   # instance -> (largest share in one of the boxes, that box): the "most" assignment
        if g is not None:
            from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import in_box
            for k, v in g.inst.items():
                p = g.pts[v["point_ids"]]
                if len(p):
                    for n in todo:
                        sh = float(in_box(p, seed(self.b1[n])).mean())
                        if sh > top.get(k, (0.0, None))[0]:
                            top[k] = (sh, n)
        for n in todo:
            sb = seed(self.b1[n])
            cnt = self.own_counts(sb)
            inst = []
            if g is not None:
                got = {int(c["id"]): dict(c, by="half") for c in g.assign(sb)}
                for k, (sh, bn) in top.items():
                    if bn == n and sh >= FRAME_REFS_MOST_SHARE and k not in got:
                        got[k] = {"id": k, "n_points": int(len(g.inst[k]["point_ids"])), "share_in_box": round(sh, 4),
                                  "by": "most"}
                for c in sorted(got.values(), key=lambda c: c["id"]):
                    ph = BI._top_phrase(phr.get(c["id"], {}).get("phrases") or {}) or ""
                    inst.append({"id": int(c["id"]), "phrase": ph, "share_in_box": c["share_in_box"], "n_points": c["n_points"],
                                 "by": c["by"]})
            mids: dict[int, set] = {}
            iq: dict[int, set] = {}   # mask frame -> the box's instances with a mask there
            for c in inst:
                for q, ms in g.inst[c["id"]]["masks"].items():
                    mids.setdefault(int(q), set()).update(int(m) for m in ms)
                    iq.setdefault(int(q), set()).add(int(c["id"]))
            for q, ms in mids.items():
                need.setdefault(q, set()).update(ms)
            boxes[n] = {"cnt": cnt, "inst": inst, "mids": mids, "iq": iq}
        stats: dict = {}   # (q, mask id) -> (pixels, [u0, v0, u1, v1] normalised)
        wh = None
        for q in sorted(need):
            a = np.array(Image.open(g.mask_dir / f"{q}.png"))
            h, w = a.shape[:2]
            wh = [int(w), int(h)]
            for m in sorted(need[q]):
                v, u = np.nonzero(a == m)
                if len(u):
                    stats[(q, m)] = (int(len(u)), [round(float(u.min()) / w, 4), round(float(v.min()) / h, 4),
                                                   round(float(u.max() + 1) / w, 4), round(float(v.max() + 1) / h, 4)])
        out = {}

        def whole(bb):   # the mask lies wholly inside the picture (not cut by the frame border)
            return bool(bb) and bb[0] > FRAME_REFS_EDGE and bb[1] > FRAME_REFS_EDGE and bb[2] < 1 - FRAME_REFS_EDGE \
                and bb[3] < 1 - FRAME_REFS_EDGE
        for n, r in boxes.items():
            fr = {}
            for j, f in enumerate(self.ids):
                f = int(f)
                pts = int(r["cnt"][j])
                q = q_of.get(f)
                ms = sorted(m for m in r["mids"].get(q, ()) if (q, m) in stats) if q is not None else []
                if pts < S.TT_MIN_PTS and not ms:
                    continue
                e = {"pts": pts}
                if ms:
                    bb = [stats[(q, m)][1] for m in ms]
                    e.update(mask_ids=ms, inst_ids=sorted(r["iq"].get(q, ())), mask_px=sum(stats[(q, m)][0] for m in ms),
                             bbox=[min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)])
                fr[str(f)] = e
            best = sorted(fr, key=lambda f: (-int("mask_px" in fr[f]), -int(whole(fr[f].get("bbox"))), -fr[f].get("mask_px", 0),
                                             -fr[f]["pts"], int(f)))
            out[n] = {"instances": r["inst"], "frames": fr, "best": [int(f) for f in best[:FRAME_REFS_BEST]]}
        return {"rule": FRAME_REFS_RULE, "min_pts": S.TT_MIN_PTS, "best_n": FRAME_REFS_BEST, "edge": FRAME_REFS_EDGE,
                "mask_dir": str(g.mask_dir) if g is not None else None, "mask_wh": wh,
                "mask_file": {str(f): f"{q}.png" for f, q in sorted(q_of.items())},
                "mask_source": g.source if g is not None else None, "boxes": out}

    def boxless_existing(self, boxless: list, recs: dict, per: dict) -> None:
        """A listed thing without an outline whose kind word is
        the kind (or names the LR-A category, write.open_category) of a KEPT detector box shown in one of the frames that list it -> ask "is it this outlined object?" BEFORE a
        box-less add (crosscheck, agree2; candidates = up to 2 such boxes, by id). Writes boxless[i]["existing"] = decision
        record (final value = the box id when agreed, else None = the add goes on, listed). Reader:
        seed_edit/run.py:boxless_list_requests closes a row whose existing.final.value is a box id."""
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
        items, cand = [], {}
        for k, g in enumerate(boxless):
            shown = {n for f in g["frames"] for n in ((per.get(f) or {}).get("shown") or {}).values()}
            oc = W.open_category(g["kind"] or "", nearest=True)   # the kind word's LR-A category (None = an open name)
            tag = oc[0] if oc and oc[0] in BI.LRA_PREFIXES else None
            c = sorted(n for n in shown if recs[n]["keep"]["state"] == "kept"
                       and (recs[n].get("kind") == g["kind"] or (tag is not None and recs[n].get("build_tag") == tag)))[:2]
            if not c:
                continue
            cand[k] = c
            items.append({"id": f"boxless:{k}", "boxes": [seed(self.b1[n]) for n in c], "choices": [str(i + 1) for i in range(len(c))] + ["none"],
                          "text": f"the photos list '{'; '.join(g['names'])[:120]}' without an outline: is it the RED (1)"
                                  + (" or the CYAN (2)" if len(c) > 1 else "") + " outlined object, or none of them?"})
        ans = self.crosscheck(items, "boxless") if items else {}
        for k, c in cand.items():
            a = ans.get(f"boxless:{k}") or {}
            pick = a.get("pick") if a.get("agreed") else None
            hit = c[int(pick) - 1] if pick not in (None, "none") else None
            boxless[k]["existing"] = W.decision(
                "boxless_add", f"L-{k:03d}", "", "A6",
                {"value": pick, "answers": list(a.get("answers") or []), "agreed": a.get("agreed"), "frames": list(a.get("views") or []),
                 "source": "ask.agree2 crosscheck"},
                {"value": {"candidates": c}, "certainty": "open", "signal": {"frames": g_frames(boxless[k]), "rule":
                 "kept box of the same kind word shown in a frame that lists the thing"}},
                {"value": hit, "by": "crosscheck" if pick is not None else "prior",
                 "rule": "crosscheck_pick" if pick is not None else "crosscheck_owed", "estimated": pick is None},
                {"flag": True, "candidates": c, "why": "a box-less listed thing of the same kind as a kept box in its photo"},
                "seed_edit/run:boxless_list_requests")

    def inside_share(self, a: str, b: str):
        """Exit check of the duplicate crosscheck: share of box a's own depth points (person_pix's pooled points, person mask left out) that
        lie inside box b. None without the pooled points (no person mask dir)."""
        sa, sb_ = seed(self.b1[a]), seed(self.b1[b])
        if self.person_pix(sa) is None:
            return None
        P, isp = self._pix[0], self._pix[1]
        k = self.S.in_obb(P, sa) & ~isp
        return round(float((k & self.S.in_obb(P, sb_)).sum()) / max(int(k.sum()), 1), 4)

    def person_pix(self, sb: dict) -> dict | None:
        """share of the box's in-box depth points, pooled over every capture frame, that lie under the person mask of
        their frame (<scan_a>/PERSON_MASK_DIR/frame_NNNNN.png = supervise/review.QC_PERSON_DIR, person masks at
        photo resolution; mapped to the depth grid with NEAREST as reconcile_detect.py
        person_check). Depth / cameras = surfaces.masked_depth / cam_depth, 0 < d <= DEPTH_MAX_M; inside = surfaces.in_obb.
        None = no person mask dir for this capture (rule cannot fire). Reader: seed_edit/write.keep_rule (person drop)."""
        if not (Path(self.scan_a) / PERSON_MASK_DIR).is_dir():
            return None
        P, isp = self.points_pool()[0], self.points_pool()[1]
        k = self.S.in_obb(P, sb)
        a = int(k.sum())
        return {"in_box_points": a, "person_points": int((k & isp).sum()),
                "share": round(float((k & isp).sum()) / a, 4) if a else 0.0}

    def points_pool(self) -> tuple:
        """(points, under-person flag, frame index) pooled over every capture frame (person_pix's measurement; built once).
        Built also without a person mask dir (flag all False) so that frame_refs can count own points;
        person_pix and own_frames still return None without the dir (their rules cannot fire)."""
        from PIL import Image
        pm = Path(self.scan_a) / PERSON_MASK_DIR
        if getattr(self, "_pix", None) is None:
            S, Ps, Fs, Fi = self.S, [], [], []
            for j, f in enumerate(self.ids):
                d = S.masked_depth(self.scan, f).astype(np.float64) / 1000.0
                h, w = d.shape
                Kd, E = S.cam_depth(self.scan, f, h, w)
                v, u = np.nonzero((d > 0) & (d <= S.DEPTH_MAX_M))
                z = d[v, u]
                pc = np.c_[(u - Kd[0, 2]) / Kd[0, 0] * z, (v - Kd[1, 2]) / Kd[1, 1] * z, z, np.ones(len(z))]
                Ps.append(((pc @ np.linalg.inv(E).T)[:, :3]).astype(np.float32))
                mp = pm / f"frame_{f:05d}.png"
                Fs.append((np.array(Image.open(mp).convert("L").resize((w, h), Image.NEAREST)) > 0)[v, u] if mp.is_file()
                          else np.zeros(len(z), bool))
                Fi.append(np.full(len(z), j, np.int32))   # frame index per point (own_frames)
            self._pix = (np.concatenate(Ps).astype(np.float64), np.concatenate(Fs), np.concatenate(Fi))
        return self._pix

    def second_look(self, need: list, asked: dict) -> dict:
        """ONE more question for the boxes the per-frame lists left undecided: per box a crop pair from views it was not
        asked on (Views.pick exclude=), pixels outside the box darkened (depth). -> {v1: look_check answer + views}."""
        out, obs = {}, []
        for n in need:
            sb = seed(self.b1[n])
            v1, v2, _how = self.V.pick([sb], exclude=asked.get(n, ()))
            if v1 is None:
                out[n] = {"outcome": "cannot_tell", "views": [], "why": "no other frame shows the box (depth-supported)"}
                continue
            views = [int(v1)] + ([int(v2)] if v2 is not None else [])
            im = None
            if self.replay is None:
                im, _m = self.V.item_image("", v1, v2, [(sb, RED, 5)], [sb], [sb], EV["pad_single"], EV["pad_single"], inbox=sb)
            obs.append((n, im, {"frame": views[0], "frames": views}))
        jobs, batches = [], []
        for b0 in range(0, len(obs), BATCH):
            grp = obs[b0:b0 + BATCH]
            labels = {str(k + 1): n for k, (n, _, _) in enumerate(grp)}
            prompt = look_prompt([{"label": k, "size": self.b1[n]["size"], "bottom": bottom(self.b1[n]) - self.fz}
                                  for k, n in labels.items()])
            images = []
            for k, (n, im, m) in enumerate(grp):
                if im is not None:
                    from PIL import ImageDraw, ImageFont
                    try:
                        fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
                    except OSError:
                        fb = ImageFont.load_default()
                    ImageDraw.Draw(im).text((12, 8), f"#{k + 1}", fill=(0, 0, 0), font=fb)
                    images.append((im, m))
            mfn = None
            if self.mock is not None:
                mfn = (lambda maps, t=self.mock.get("look") or {}, lb=labels:
                       {"items": {k: t.get(n, {"outcome": "cannot_tell"}) for k, n in lb.items()}})
            cdir = self.work / "calls" / f"look_{b0 // BATCH:02d}_{sha_text(prompt)}"
            jobs.append((cdir, images, prompt, mfn))
            batches.append((cdir, labels, grp))
        for (cdir, labels, grp), r in zip(batches, self.ask_cached("look", jobs) if jobs else []):
            got = (r.get("parsed") or {}).get("items") if isinstance(r.get("parsed"), dict) else None
            ag = json.loads((cdir / "agreement.json").read_text()).get("items", {}) if (cdir / "agreement.json").is_file() else {}
            for (k, n), (_, _, m) in zip(labels.items(), grp):
                out[n] = {**look_check((got or {}).get(k) if isinstance(got, dict) else None), "views": m["frames"], "call": str(cdir)}
                if k in ag:   # agree2 look (read by list_record's identity decision record)
                    out[n].update(agreed=bool(ag[k]["agreed"]), answers=[ag[k]["first"], ag[k]["second"]])
        return out

    # -- the crosscheck question (code candidates shown, the agent picks, agree2) --
    def crosscheck(self, items: list, tag: str) -> dict:
        """items [{"id", "kind": "box" | "pair" | "boxless", "boxes": [seed boxes, first = RED, second = CYAN],
        "text": the item line, "choices": closed picks, "exclude": frames already asked}] -> {id: {"pick", "agreed",
        "answers", "views", "call"}}. One image per item (up to 2 views, pixels outside the boxes darkened for a single box),
        <= BATCH items per call, agree2 (AGREE_KEY "crosscheck"). No item without a view is asked (pick None, why)."""
        out, obs = {}, []
        for it in items:
            bx = it["boxes"]
            v1, v2, _how = self.V.pick(bx, exclude=it.get("exclude", ()))
            if v1 is None:
                out[it["id"]] = {"pick": None, "agreed": None, "answers": [], "views": [], "why": "no frame shows it"}
                continue
            views = [int(v1)] + ([int(v2)] if v2 is not None else [])
            marks = [(b, c, 5) for b, c in zip(bx, (RED, CYAN, ORANGE))]
            im, _m = self.V.item_image("", v1, v2, marks, bx, bx, EV["pad_union"], EV["pad_union"],
                                       inbox=bx[0] if len(bx) == 1 else None)
            obs.append((it, im, {"frame": views[0], "frames": views}))
        jobs, batches = [], []
        for b0 in range(0, len(obs), BATCH):
            grp = obs[b0:b0 + BATCH]
            labels = {str(k + 1): it["id"] for k, (it, _, _) in enumerate(grp)}
            prompt = CROSSCHECK_PROMPT.format(n=len(grp), items="\n".join(
                f"#{k + 1}: {it['text']} Choices: {', '.join(it['choices'] + ['cannot_tell'])}." for k, (it, _, _) in enumerate(grp)))
            images = []
            for k, (it, im, m) in enumerate(grp):
                from PIL import ImageDraw, ImageFont
                try:
                    fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
                except OSError:
                    fb = ImageFont.load_default()
                ImageDraw.Draw(im).text((12, 8), f"#{k + 1}", fill=(0, 0, 0), font=fb)
                images.append((im, m))
            mfn = None
            if self.mock is not None:
                mfn = (lambda maps, t=self.mock.get("crosscheck") or {}, lb=labels:
                       {"items": {k: {"pick": t.get(n, "cannot_tell")} for k, n in lb.items()}})
            cdir = self.work / "calls" / f"crosscheck_{tag}_{b0 // BATCH:02d}_{sha_text(prompt)}"
            jobs.append((cdir, images, prompt, mfn))
            batches.append((cdir, labels, grp))
        for (cdir, labels, grp), r in zip(batches, self.ask_cached("crosscheck", jobs) if jobs else []):
            got = (r.get("parsed") or {}).get("items") if isinstance(r.get("parsed"), dict) else None
            ag = json.loads((cdir / "agreement.json").read_text()).get("items", {}) if (cdir / "agreement.json").is_file() else {}
            for (k, n), (it, _, m) in zip(labels.items(), grp):
                a = (got or {}).get(k) if isinstance(got, dict) else None
                pk = _words((a or {}).get("pick")).replace(" ", "_") if isinstance(a, dict) else ""
                pk = pk if pk in it["choices"] else None
                row = ag.get(k) or {}
                out[n] = {"pick": pk, "agreed": bool(row.get("agreed")) and pk is not None,
                          "answers": [row.get("first"), row.get("second")], "views": m["frames"], "call": str(cdir)}
        return out

    def make_list(self, params: dict | None = None) -> dict:
        """The stage-1 list file (inventory_list.json): per QC frame what the model listed, per detector box its record +
        `keep` by seed_edit/write.keep_rule, and the listed things without a box (entered in build step 3b)."""
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
        from litereality_agent.pipeline.supervise import ledger as LG
        fs, box_vis = self.list_frames()
        F = [int(f) for f in fs["F"]]
        jobs, meta = [], []
        for f in F:
            shown = {str(k + 1): n for k, n in enumerate([n for n in self.v1_order if f in box_vis[n]])}
            prompt = list_prompt([{"label": k, "size": self.b1[n]["size"], "bottom": bottom(self.b1[n]) - self.fz}
                                  for k, n in shown.items()])
            mfn = None
            if self.mock is not None:
                mfn = (lambda maps, m=self.mock, fr=f, sh=shown: list_mock(m, fr, sh))
            cdir = self.work / "calls" / f"list_f{f:05d}_{sha_text(prompt)}"
            jobs.append((cdir, self.list_image(f, shown) if self.replay is None else [], prompt, mfn))
            meta.append((f, shown, cdir))
        per = {}
        for (f, shown, cdir), r in zip(meta, self.ask_cached("list", jobs)):
            per[f] = {**list_check(r.get("parsed"), shown), "call": str(cdir), "shown": shown}
        union = list_union(per, box_vis)
        recs = list_decide(self.v1_order, union, self.list_measure, self.second_look,
                           lambda a, b: LG.box_iou3d(seed(self.b1[a]), seed(self.b1[b])),
                           {n: seed(self.b1[n]) for n in self.v1_order}, params, crosscheck=self.crosscheck,
                           inside=self.inside_share)   # no user-defect ledger input (see write.py)
        self.boxless_existing(union["boxless"], recs, per)   # boxless rows vs kept boxes
        return {"schema": LIST_SCHEMA, "scene": self.scene, "qc_frames": F,
                "frames": {str(f): {"call": per[f]["call"], "shown": per[f]["shown"], "things": per[f]["things"]} for f in F},
                "boxes": recs, "boxless": union["boxless"], "params": {**W.KEEP_PARAMS, **(params or {})},
                "frame_refs": self.frame_refs()}   # FRAME_REFS_RULE (readers: layout/stage1_list.stage1_evidence, agent_loop.best_frames)

    def list_only(self) -> Path:
        """`prep_inputs.py list`: the list question alone (the paid test of build step 3a) -> <work>/inventory_list.json."""
        self.seed_ledger()
        doc = self.make_list()
        p = self.work / "inventory_list.json"
        p.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=jd))
        print(json.dumps({"out": str(p), **list_summary(doc), "calls_used": self.used()}, ensure_ascii=False))
        return p

    # -- step 2: openings --
    def openings(self) -> dict:
        items = []
        for i, o in enumerate(self.union):
            if o["type"] not in ("Door", "Window", "glass_wall"):
                raise SystemExit(f"opening row {i}: unknown type {o['type']}")
            if o["wall"] >= len(self.walls):   # interior wall candidate: no LR-A wall, not asked (recorded in run())
                continue
            L, H, Tm = BI.wall_frame(self.walls[o["wall"]], self.fz, self.cz)
            pts = BI.hole(dict(o, type=o["type"]), o["wall"], 0, L, H, self.fz, Tm)[3]
            ob = JU.opening_box(pts)
            items.append({"id": f"O{i}", "mock_key": f"O{i}", "row": i, "box": ob, "type": o["type"], "v1key": opening_key(o, self.fz),
                          "w": float(o["width"]), "h": float(o["height"]), "sill": float(o["z"][0] - self.fz)})

        def make(it):
            v1, v2, how = self.V.pick([it["box"]])
            it["views"] = [v1, v2, how]
            if v1 is None:
                return None
            return self.V.item_image("", v1, v2, [(it["box"], ORANGE, 5)], [it["box"]], [it["box"]], EV["pad_single"],
                                     EV["pad_single"], context=True)
        kind = {"Door": "a door", "Window": "a window", "glass_wall": "a glass wall section"}

        def prompt(ms):
            lines = "\n".join("#%s: detected as %s, %.2f m wide x %.2f m high, bottom %.2f m above the floor"
                              % (m["label"], kind[m["type"]], m["w"], m["h"], m["sill"]) for m in ms)
            return OPEN_PROMPT.format(n=len(ms), items=lines)
        return self._step_numbered("openings", items, make, prompt, ("answer", "what", "reason"), {"answer": ANS["openings"]},
                                   self.work / "evidence" / "openings")

    # -- step 3: pairs --
    def pairs(self, boxes: dict) -> tuple[list, dict]:
        names = list(boxes)
        cand = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if boxes[a]["cat"] != boxes[b]["cat"]:
                    continue
                area, vov = overlap3d(boxes[a], boxes[b])
                if area > 0 and vov > 0:
                    A_, B_ = (a, b) if boxes[a]["size"][0] * boxes[a]["size"][1] <= boxes[b]["size"][0] * boxes[b]["size"][1] else (b, a)
                    sm = min(boxes[x]["size"][0] * boxes[x]["size"][1] for x in (a, b))
                    cand.append({"id": f"{A_}|{B_}", "mock_key": "|".join(sorted([a, b], key=self._key)), "A": A_, "B": B_,
                                 "v1key": tuple(sorted([v1t(boxes[A_]["v1"]), v1t(boxes[B_]["v1"])])),
                                 "share_of_smaller": round(area / sm, 3), "vertical_overlap_m": round(vov, 3)})

        def make(it):
            sa, sb_ = seed(boxes[it["A"]]), seed(boxes[it["B"]])
            v1, v2, how = self.V.pick([sa, sb_])
            it["views"] = [v1, v2, how]
            if v1 is None:
                return None
            return self.V.item_image("", v1, v2, [(sb_, CYAN, 5), (sa, RED, 5)], [sa, sb_], [sa], EV["pad_union"], EV["pad_single"])

        def prompt(ms):
            lines = "\n".join("#%s: box A (RED) %.2f x %.2f x %.2f m, box B (CYAN) %.2f x %.2f x %.2f m; %.0f %% of the smaller "
                              "footprint is covered by the other box; height ranges overlap by %.2f m"
                              % (m["label"], *boxes[m["A"]]["size"], *boxes[m["B"]]["size"], 100 * m["share_of_smaller"],
                                 m["vertical_overlap_m"]) for m in ms)
            return PAIR_PROMPT.format(n=len(ms), items=lines)
        ans = self._step_numbered("pairs", cand, make, prompt, ("answer", "reason"), {"answer": ANS["pairs"]},
                                  self.work / "evidence" / "pairs") if cand else {}
        return cand, ans

    def _key(self, n):
        return (prefix(n), int(n[len(prefix(n)):]))

    # -- step 4: count --
    def count(self, boxes: dict, groups: list) -> dict:
        items = []
        for g in groups:
            ub = union_box([boxes[m] for m in g], g[0], boxes[g[0]]["cat"])
            items.append({"id": "|".join(g), "mock_key": "|".join(g), "members": g, "box": ub, "cat": boxes[g[0]]["cat"],
                          "v1key": tuple(sorted(v1t(boxes[m]["v1"]) for m in g))})

        def make(it):
            su = seed(it["box"])
            v1, v2, how = self.V.pick([su])
            it["views"] = [v1, v2, how]
            if v1 is None:
                return None
            return self.V.item_image("", v1, v2, [(su, ORANGE, 5)], [su], [su], EV["pad_single"], EV["pad_single"])

        def prompt(ms):
            lines = "\n".join("#%s: outline %.2f x %.2f x %.2f m; the object kind is '%s'"
                              % (m["label"], *m["box"]["size"], m["cat"]) for m in ms)
            return COUNT_PROMPT.format(n=len(ms), items=lines)
        return self._step_numbered("count", items, make, prompt, ("answer", "reason"), {"answer": ANS["count"]},
                                   self.work / "evidence" / "count") if items else {}

    # -- step 5: floor --
    def floor(self, boxes: dict, holes) -> tuple[list, list, dict]:
        ents = [entry(self.scene, b) for b in boxes.values()]
        sh, errs = lra_errors(ents, self.v1, holes, info_kinds=FLOOR_HUNG_KINDS)
        self.lra_floor_z = float(sh["floor_z"])
        self.floor_tables = []   # Table boxes LR-A flags floating / sunk -> depth chain (no VLM), applied in run()
        cands, skipped = [], []
        for v in errs:
            if v.kind not in ("floating", "sunk") + FLOOR_HUNG_KINDS:   # wall_hung asked too (FLOOR_HUNG_KINDS)
                continue
            b = boxes[v.object]
            lf = local_floor(self.P, self.N, b, self.fz)
            if b["cat"] == "table":   # Table = the depth chain, never the VLM; with seed_edit off nothing
                # else grounded tables (a table 0.13 m up is beyond LR-A's 0.08 m layout fidelity -> 'floating' left in the run)
                if lf["z"] is None:
                    skipped.append({"name": v.object, "why": "table: no local depth floor points (kept)", "lra": [v.kind, v.detail]})
                else:
                    self.floor_tables.append({"name": v.object, "lra": [v.kind, v.detail], "local_floor": lf})
                continue
            if lf["z"] is None:
                skipped.append({"name": v.object, "why": "no local depth floor points (kept)", "lra": [v.kind, v.detail]})
                continue
            cands.append({"id": v.object, "mock_key": v.object, "lra": [v.kind, v.detail], "local_floor": lf,
                          "v1key": (v1t(b["v1"]), round(bottom(b), 4), round(float(lf["z"]), 4)),
                          "bottom_above": bottom(b) - lf["z"], "size": b["size"]})

        def make(it):
            b = boxes[it["id"]]
            zf = it["local_floor"]["z"]
            sb_ = seed(b)
            fl = seed(dict(b, c=[b["c"][0], b["c"][1], zf + 0.005], size=[b["size"][0], b["size"][1], 0.01]))
            v1, v2, how = self.V.pick([sb_, fl])
            it["views"] = [v1, v2, how]
            if v1 is None:
                return None
            return self.V.item_image("", v1, v2, [(fl, CYAN, 4), (sb_, RED, 5)], [sb_, fl], [sb_, fl], EV["pad_single"],
                                     EV["pad_single"])

        def prompt(ms):
            lines = "\n".join("#%s: box %.2f x %.2f x %.2f m, bottom %.2f m above the floor right under it"
                              % (m["label"], *m["size"], m["bottom_above"]) for m in ms)
            return FLOOR_PROMPT.format(n=len(ms), items=lines)
        ans = self._step_numbered("floor", cands, make, prompt, ("answer", "reason"), {"answer": ANS["floor"]},
                                  self.work / "evidence" / "floor") if cands else {}
        return cands, skipped, ans

    # -- step 6: desks --
    def desks(self, boxes: dict, holes, separate: set | None = None) -> tuple[dict, dict]:
        """separate = {frozenset({A, B})} the pairs step answered separate_object (never merged here)."""
        S = self.S
        separate = separate or set()
        tables = [n for n, b in boxes.items() if b["cat"] == "table"]
        rec = {"tables": tables, "end_moves": {}, "pairs": [], "merges": [], "rule": "gap <= surfaces.STRIP_ROW_M "
               f"({S.STRIP_ROW_M} m, the legacy top grid cell) -> one strip; larger gap between row neighbours -> VLM; "
               "a pair the pairs step answered separate_object is never merged"}
        if not tables and not any(b["cat"] in LONG_BODY_CATS for b in boxes.values()):   # bodies move without tables too
            return boxes, rec
        ents = [entry(self.scene, b) for b in boxes.values()]
        sh, _ = lra_errors(ents, self.v1, holes)
        fz = float(sh["floor_z"])
        rec["floor_z"] = fz
        cur = {n: dict(boxes[n]) for n in tables}
        for n in tables:   # 1. end move, sequential in object order (s22 order)
            te = S.tabletop_extent(self.P, self.N, seed(boxes[n]), fz, self.frames)
            if te.get("error") or te.get("z_top") is None:
                rec["end_moves"][n] = {"moved": False, "why": f"tabletop_extent: {te.get('error')}"}
                continue
            nb, r = end_move(S, self.P, self.N, cur[n], float(te["z_top"]), {k: v for k, v in cur.items() if k != n})
            r["z_top_rel_floor"] = round(float(te["z_top"]) - fz, 4)
            rec["end_moves"][n] = r
            cur[n] = nb
        par = {n: n for n in tables}

        def root(x):
            while par[x] != x:
                x = par[x]
            return x
        ask, xc = [], []
        for i, a in enumerate(tables):
            for b in tables[i + 1:]:
                if not same_row(S, cur[a], cur[b]):
                    continue
                gp = row_gap(S, cur[a], cur[b])
                nb_ = not any(between(S, cur[a], cur[b], cur[c]) for c in tables if c not in (a, b) and same_row(S, cur[a], cur[c]))
                row = {"pair": [a, b], "gap_m": round(gp, 4), "neighbours": nb_}
                # POST-HOC (written after a long desk and a small desk of one development room
                # were merged by the gap rule below although the pairs
                # step had answered separate_object): the pairs answer
                # about these two boxes stands (as in separate_cuts, step 4b); the gap rule only joins boxes not answered apart.
                if frozenset((a, b)) in separate:
                    row["merge"], row["by"] = False, "pairs step answered separate_object"
                    if gp <= S.STRIP_ROW_M:   # the gap says one strip, the pairs answer says two -> crosscheck
                        xc.append((a, b, gp, row))
                elif gp <= S.STRIP_ROW_M:
                    row["merge"], row["by"] = True, "depth: gap within one legacy top cell"
                    par[root(b)] = root(a)
                elif nb_:
                    row["merge"], row["by"] = None, "VLM"
                    ask.append({"id": f"{a}|{b}", "mock_key": f"{a}|{b}", "A": a, "B": b, "gap": gp, "row": row,
                                "v1key": (tuple(sorted([v1t(cur[a]["v1"]), v1t(cur[b]["v1"])])), round(gp, 4))})
                else:
                    row["merge"], row["by"] = False, "not row neighbours"
                rec["pairs"].append(row)

        def make(it):
            sa, sb_ = seed(cur[it["A"]]), seed(cur[it["B"]])
            v1, v2, how = self.V.pick([sa, sb_])
            it["views"] = [v1, v2, how]
            if v1 is None:
                return None
            return self.V.item_image("", v1, v2, [(sb_, CYAN, 5), (sa, RED, 5)], [sa, sb_], [sa, sb_], EV["pad_union"],
                                     EV["pad_union"])

        def prompt(ms):
            lines = "\n".join("#%s: RED box %.2f m long, CYAN box %.2f m long, measured gap between their ends %.2f m"
                              % (m["label"], max(cur[m["A"]]["size"][:2]), max(cur[m["B"]]["size"][:2]), m["gap"]) for m in ms)
            return DESK_PROMPT.format(n=len(ms), items=lines)
        ans = self._step_numbered("desks", ask, make, prompt, ("answer", "reason"), {"answer": ANS["desks"]},
                                  self.work / "evidence" / "desks") if ask else {}
        for it in ask:
            a = ans[it["id"]]
            it["row"].update(vlm=a.get("answer"), reason=a.get("reason"), call=a.get("call"), observed=a.get("observed"))
            if a.get("answer") == "one_continuous_top":
                it["row"]["merge"] = True
                par[root(it["B"])] = root(it["A"])
            else:
                it["row"]["merge"] = False
        # desk pairs (the pairs answer is not overruled by the gap, nor auto-final):
        # the pair is shown as RED + CYAN, agree2 pick one / two; an agreed "one" merges (the gap already joins them: exit
        # check = the gap rule itself); no agreed pick = not merged, listed.
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
        xa = self.crosscheck([{"id": f"desk:{a}|{b}", "boxes": [seed(cur[a]), seed(cur[b])], "choices": ["one", "two"],
                               "text": f"RED ({max(cur[a]['size'][:2]):.2f} m) and CYAN ({max(cur[b]['size'][:2]):.2f} m) table / "
                                       f"desk boxes, measured gap {gp:.2f} m: one continuous table top or two separate tables?"}
                              for a, b, gp, _ in xc], "desks") if xc else {}
        for a, b, gp, row in xc:
            r = xa.get(f"desk:{a}|{b}") or {}
            pick = r.get("pick") if r.get("agreed") else None
            if pick == "one":
                row["merge"], row["by"] = True, "crosscheck: agreed one (pairs answer separate_object, gap within one top cell)"
                par[root(b)] = root(a)
            row["decision"] = W.decision(
                "desk_pair", a, b, "A1", {"value": pick, "answers": list(r.get("answers") or []), "agreed": r.get("agreed"),
                                          "frames": list(r.get("views") or []), "source": "pairs separate_object + ask.agree2 crosscheck"},
                {"value": {"gap_m": round(gp, 4)}, "certainty": "open", "signal": {"rule": f"gap <= STRIP_ROW_M {S.STRIP_ROW_M} m (vote)"}},
                {"value": "merged" if pick == "one" else "separate", "by": "crosscheck" if pick else "agent",
                 "rule": "crosscheck_pick" if pick else "crosscheck_owed", "estimated": pick is None},
                {"flag": True, "candidates": ["two", "one"], "why": "pairs answer separate_object vs gap within one top cell"},
                "stage1/rgbd_scene/prep_inputs:Prep.desks")
        groups = {}
        for n in tables:
            groups.setdefault(root(n), []).append(n)
        out = dict(boxes)
        for n in tables:
            out[n] = dict(cur[n], v1=boxes[n]["v1"])
        for mem in groups.values():
            if len(mem) < 2:
                continue
            base = max(mem, key=lambda m: cur[m]["size"][0] * cur[m]["size"][1])   # s22: largest footprint, its name kept
            ub = union_box([dict(cur[m], name=m) for m in mem], base, "table")
            ub["v1"] = sorted({x for m in mem for x in boxes[m]["v1"]}, key=self._key_v1)
            for m in mem:
                out.pop(m)
            out[base] = ub
            rec["merges"].append({"members": mem, "kept_name": base})
        # LONG_BODY_END_RULE: bed / sofa / storage ends moved out along the long axis to where the object's own
        # horizontal points end, read in a surface-following band (the object's own height range, not one slab); stops = every
        # other box (any category) crossing the width band; sequential in object order. Thresholds = existing surfaces constants:
        # TT_EDGE_FRAC density at an end, 2 cm gap, TT_MIN_PTS, floor + TT_Z_MIN_ABOVE_FLOOR_M,
        # box top + TT_SLAB_M (not + TT_SEARCH_M: tall storage tops lie within 0.30 m of the ceiling).
        rec["long_body_end_moves"] = {}
        for n in [k for k in out if out[k]["cat"] in LONG_BODY_CATS]:
            b = out[n]
            zb = (max(bottom(b), fz + S.TT_Z_MIN_ABOVE_FLOOR_M), top(b) + S.TT_SLAB_M)
            if zb[1] <= zb[0]:
                rec["long_body_end_moves"][n] = {"moved": False, "why": "box top below floor + TT_Z_MIN_ABOVE_FLOOR_M"}
                continue
            nb, r = end_move(S, self.P, self.N, b, None, {k: v for k, v in out.items() if k != n}, band=zb)
            r["cat"] = b["cat"]
            rec["long_body_end_moves"][n] = r
            out[n] = nb
        order = [n for n in boxes if n in out]
        return {n: out[n] for n in order}, rec

    def support_added(self, items: list, boxes: dict) -> list:
        """Each added item's box is extended down to its measured support, as is
        already done for the LR-A category boxes: step 5's own grounding, extended to the boxes that do not enter objects.pkl
        (the added items: unprocessed.json rows with an open name, or the list's kept records). Their detector box often stops
        short of what holds it (occluded bottom). Per item, measured:
          box top  the highest top of an objects.pkl box or of another added item in its final box (after step 6; a seat
                   only for a soft thing, graph.soft_pair: a pillow
                   on the sofa, never a monitor on a chair - surfaces.SEAT_CATEGORIES rule) under its FOOTPRINT (graph.footprint_overlap
                   >= graph.SUPPORT_OVERLAP of the smaller one), not above its bottom + graph.SUPPORT_TOL;
          floor    else, when its bottom is within 2 x adjust.MAX_NUDGE of LR-A's floor_z (ground()'s own limit, as FLOOR_RULE_R1):
                   the floor it stands on = self.contact(local_floor(...)) (step 5's measure), LR-A floor_z without local floor;
          none     else: unchanged and recorded (never put on the floor).
        Applied as step 5 applies it to Table boxes: bottom := the support, top kept (box_zup / list box rewritten in place).
        -> rows (support, level, bottom before / after)."""
        from litereality_agent.pipeline.scene_init.layout import graph as G
        from litereality_agent.pipeline.scene_init.layout.adjust import MAX_NUDGE
        seats = ("chair", "sofa", "stool", "bench")
        rows = {}

        def zbox(it):
            b = it["box_zup"] if "box_zup" in it else it["box"]
            return {"center": [float(v) for v in (b.get("c") or b.get("center"))], "size": [float(v) for v in b["size"]],
                    "yaw": float(b["yaw"])}

        def iid(k, it):
            return str(it.get("v1_name") or it.get("id") or f"item{k}")
        # POST-HOC (written after a piece of a lift in one development room, measured resting on a
        # base slab, was stretched down to the floor THROUGH that slab -> nested
        # boxes, a layout clash no agent move fixed): the other added items are supports too, as every object of the room
        # is for the stage-2 reader of the same rule (supervise/observe.py added_support). Items go lowest bottom first, so a
        # support item is in its final box before anything rests on it; the rows keep the items' order.
        done = {}   # item id -> its final box (Z-up, "c")
        for k in sorted(range(len(items)), key=lambda k: (zbox(items[k])["center"][2] - zbox(items[k])["size"][2] / 2, k)):
            it = items[k]
            b, key = (it["box_zup"], "box_zup") if "box_zup" in it else (it["box"], "box")
            zb = zbox(it)
            bot, tp = zb["center"][2] - zb["size"][2] / 2, zb["center"][2] + zb["size"][2] / 2
            tops = []
            word = "_".join(str((it.get("vlm") or {}).get("what") or it.get("name") or "").lower().split())
            for n, o in list(boxes.items()) + [(i_, {"c": d_["center"], "size": d_["size"], "yaw": d_["yaw"], "cat": None})
                                               for i_, d_ in done.items()]:
                soft = G.soft_pair(word, n)
                if o.get("cat") in seats and not soft:   # a seat holds only a soft thing (graph.soft_pair)
                    continue
                ob = {"center": [float(v) for v in o["c"]], "size": [float(v) for v in o["size"]], "yaw": float(o["yaw"])}
                ot = ob["center"][2] + ob["size"][2] / 2
                if G.footprint_overlap(zb, ob) < G.SUPPORT_OVERLAP:
                    continue
                if ot <= bot + G.SUPPORT_TOL:
                    tops.append((ot, n))
                elif soft and ob["center"][2] - ob["size"][2] / 2 < bot:   # graph rule 0 soft child: on the seat, inside its band
                    tops.append((bot, n))
            row = {"id": it.get("v1_name") or it.get("id"), "bottom_before": round(bot, 4)}
            done[iid(k, it)] = zb   # its box as it stands unless extended below (then replaced)
            if tops:
                level, on = max(tops)
                how = f"top of {on} under its footprint"
            elif bot - self.lra_floor_z <= 2 * MAX_NUDGE:
                lf = local_floor(self.P, self.N, {"c": zb["center"], "size": zb["size"], "yaw": zb["yaw"]}, self.fz)
                level, how = self.contact(lf["z"]) if lf["z"] is not None else (self.lra_floor_z, "LR-A floor_z (no local depth floor)")
                on = "Floor0"
            else:
                rows[k] = {**row, "support": None, "why": f"no box top under its footprint and {bot - self.lra_floor_z:.3f} m "
                           f"above floor_z (> 2 x adjust.MAX_NUDGE = {2 * MAX_NUDGE:.2f}): not grounded"}
                continue
            row.update(support=on, level=round(float(level), 4), how=how)
            if bot - level > G.SUPPORT_TOL:   # stops short of its support: bottom := support, top kept (step 5's rule)
                cz, hz = (tp + level) / 2, tp - level
                newb = dict(b)
                if "c" in b:
                    newb["c"] = [b["c"][0], b["c"][1], round(float(cz), 4)]
                else:
                    newb["center"] = [b["center"][0], b["center"][1], round(float(cz), 4)]
                newb["size"] = [b["size"][0], b["size"][1], round(float(hz), 4)]
                it[key] = newb
                done[iid(k, it)] = {**zb, "center": [zb["center"][0], zb["center"][1], float(cz)],
                                    "size": [zb["size"][0], zb["size"][1], float(hz)]}
                row.update(extended=True, bottom_after=round(float(level), 4), height_after=round(float(hz), 4))
            else:
                row["extended"] = False
            rows[k] = row
        return [rows[k] for k in range(len(items))]

    def contact(self, lf: float) -> tuple[float, str]:
        """the floor height a box that reaches the floor stands on. The local depth floor (ring) unless LR-A's own checker
        would still call the box floating / sunk on it (|local - floor_z| beyond adjust.FLOAT_TOL / SUNK_TOL: ring peaks can lie up
        to 0.12 m above floor.pkl and LR-A's layout may move z by only 0.08 m) - then LR-A's floor_z (floor.pkl), the one floor plane
        the run's room has. No new number."""
        from litereality_agent.pipeline.scene_init.layout.adjust import FLOAT_TOL, SUNK_TOL
        fz = self.lra_floor_z
        if lf - fz > FLOAT_TOL or fz - lf > SUNK_TOL:
            return fz, f"LR-A floor_z (local depth floor {lf - fz:+.3f} m from it, beyond FLOAT_TOL/SUNK_TOL)"
        return lf, "local depth floor"

    def _key_v1(self, n):
        return self.v1_order.index(n)

    # -- all --
    def run(self, out: Path):
        t0 = time.time()
        self.seed_ledger()
        A = {}
        # 1 names (--inventory-list: from the per-frame list; a box enters objects.pkl when the list keeps it
        # AND its build tag is an LR-A category; every other box stays in inventory_list.json as a kept item or a closed-rule drop)
        lst = self.make_list() if self.inventory_list else None
        nm = list_names(lst) if lst is not None else self.names()
        count, boxes, unprocessed, rows = {}, {}, [], []
        # agree2: the agreement row of the call that gave each box its final name answer (a later re-ask
        # replaces an earlier step's row; matched by the call dir, so a re-ask that agreed clears an earlier disagreement)
        name_dis = {d["id"]: d for d in self.agree if d["step"] in ("names", "names_recheck", "names_reask")}
        for n in self.v1_order:
            a = nm[n]
            b = self.b1[n]
            d = name_dis.get(n)
            if d is not None and (d["call"] != a.get("call") or a.get("category") != "unknown"):
                d = None
            row = {"v1_name": n, "cutr": self.cm1["boxes"][n].get("cutr"), "vlm": {k: a.get(k) for k in
                   ("category", "what", "location", "reason")}, "observed": a.get("observed"), "call": a.get("call"),
                   "views": a.get("views"), "size_m": [round(x, 3) for x in b["size"]],
                   **({"vlm_first": a["first"]} if "first" in a else {}), **({"names_source": a["source"]} if "source" in a else {}),
                   "center_xy": [round(b["c"][0], 3), round(b["c"][1], 3)],
                   "outside_floor_polygon": not inside_poly([tuple(w["a"]) for w in self.walls], b["c"][:2])}
            if d is not None:   # names disagreement: the v1 input box stays in the room, never unprocessed.json (NAMES_DISAGREE_RULE)
                kind = names_agreed_kind(d["first"], d["second"])
                k = count.get(BI.UNMAPPED, 0)
                count[BI.UNMAPPED] = k + 1
                name = f"{BI.UNMAPPED}{k}"
                boxes[name] = dict(b, name=name, cat=lra_cat(name))
                d.update(used=kind, kept={"in_shell": True, "name": name, "box": "v1 input box (unchanged)",
                                          "rule": NAMES_DISAGREE_RULE})
                rows.append({**row, "name": name, "in_shell": True,
                             "agree": {"state": "disagree", "first": d["first"], "second": d["second"], "kind": kind,
                                       "call": d["call"], "qc": d["qc"]}})
            elif a["category"] in BI.LRA_PREFIXES and a.get("keep", "kept") == "kept":
                k = count.get(a["category"], 0)
                count[a["category"]] = k + 1
                name = f"{a['category']}{k}"
                boxes[name] = dict(b, name=name, cat=lra_cat(name))
                rows.append({**row, "name": name, "in_shell": True})
            else:   # both name paths record the box in unprocessed.json (readers: build_inputs P5, write.props_edits)
                rows.append({**row, "name": None, "in_shell": False})
                e1 = entry(self.scene, dict(b, name=n))
                why = (f"list record: build tag '{a['category']}', keep '{a.get('keep')}' (its rule in inventory_list.json)"
                       if lst is not None else f"VLM category '{a['category']}' is not an LR-A object prefix (kept here, "
                       "not dropped)" if a.get("observed") else a.get("why"))
                unprocessed.append({**row, "why": why,
                                    "box_zup": {"c": b["c"], "size": b["size"], "yaw": b["yaw"]},
                                    "objects_pkl_entry_v1": {k: jd(v) if hasattr(v, "tolist") or hasattr(v, "item") else v
                                                             for k, v in e1.items()}})
        A["names"] = {"counts": dict(sorted(count.items())), "unprocessed": len(unprocessed)}
        # 2 openings
        oa = self.openings()
        ops, op_rows = [], []
        for i, o in enumerate(self.union):
            if o["wall"] >= len(self.walls):
                op_rows.append({"id": f"O{i}", "wall": o["wall"], "src_type": o["type"], "src": o["src"], "u": o["u"],
                                "width": o["width"], "height": o["height"], "used": False,
                                "why": "on an interior wall candidate (s15 step 4): no LR-A wall to cut it into"})
                continue
            a = oa[f"O{i}"]
            row = {"id": f"O{i}", "wall": o["wall"], "src_type": o["type"], "src": o["src"], "u": o["u"],
                   "z_above_floor": [round(z - self.fz, 3) for z in o["z"]], "width": o["width"], "height": o["height"],
                   "vlm": a.get("answer"), "what": a.get("what"), "reason": a.get("reason"), "call": a.get("call"),
                   "observed": a.get("observed")}
            if a.get("answer") == "false":
                op_rows.append({**row, "used": False, "why": "VLM: not an opening of the detected kind"})
                continue
            typ = "Window" if o["type"] == "glass_wall" else o["type"]   # LR-A holes are Door / Window only (s18 GLASS_TO)
            ops.append(dict(o, type=typ))
            op_rows.append({**row, "used": True, "as": typ})
        holes = BI.holes_pkl(self.scene, self.walls, ops, self.fz, self.cz, False)
        hn = [n for r in holes.values() if r for n in r["name"]]
        used = sorted([r for r in op_rows if r["used"]], key=lambda r: (r["wall"], int(r["id"][1:])))
        if len(used) != len(hn):
            raise SystemExit("hole count mismatch")
        for r, n in zip(used, hn):
            r["hole_name"] = n
        # 3 pairs + 4 count
        cand, pa = self.pairs(boxes)
        par = {n: n for n in boxes}

        def root(x):
            while par[x] != x:
                x = par[x]
            return x
        # merge / split: agent vote = the pairs answer (agree2); code vote =
        # share_of_smaller >= DUP_MIN_FP_SHARE (post-hoc 0.5, a vote only). separate_object vs a code "one" -> crosscheck pick
        # (RED + CYAN, agree2); agreed "one" joins the pair (then the count question as for any group); else kept apart.
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
        # POST-HOC (written after two base cabinets of one development room
        # got "same_object" then "separate_object" from the two pairs answers -> "unknown" -> neither
        # merged nor cut, so a 0.41 m overlap went to LR-A). A pair whose two
        # answers disagree between same_object and separate_object is the same ambiguity: it gets the crosscheck pick too
        # (agreed "one" joins, agreed "two" = separate_object for separate_cuts and desks; no agreed pick = previous state).
        split = {r["id"] for r in self.agree if r.get("step") == "pairs"
                 and {r.get("first"), r.get("second")} == {"same_object", "separate_object"}}
        pxc = [c for c in cand if (pa[c["id"]].get("answer") == "separate_object" and c["share_of_smaller"] >= DUP_MIN_FP_SHARE)
               or c["id"] in split]
        pxa = self.crosscheck([{"id": f"pair:{c['id']}", "boxes": [seed(boxes[c["A"]]), seed(boxes[c["B"]])], "choices": ["one", "two"],
                                "text": f"RED and CYAN boxes ({100 * c['share_of_smaller']:.0f} % of the smaller footprint "
                                        "covered by the other): one physical object or two separate objects?"} for c in pxc],
                              "pairs") if pxc else {}
        for c in cand:
            if pa[c["id"]].get("answer") == "same_object":
                par[root(c["B"])] = root(c["A"])
        pa_eff = dict(pa)   # pa + the split pairs the crosscheck settled as two (read by separate_cuts and desks)
        vote_one = []   # AGENT_SPLIT_RULE pairs the code vote joined (a count that does not merge them -> two, below)
        for c in pxc:
            r = pxa.get(f"pair:{c['id']}") or {}
            pick = r.get("pick") if r.get("agreed") else None
            # AGENT_SPLIT_RULE (POST-HOC, written after one development room: two cabinets with pairs answers
            # "separate" / "same" and crosscheck answers "one" / "two" stayed untouched with a 0.41 m overlap): both questions without an
            # agreed answer -> the code's own footprint vote decides (doing nothing is not an outcome): share_of_smaller >=
            # DUP_MIN_FP_SHARE (existing 0.5, arbitrary) = one object (joined; the count question as for any group), else two
            # objects (separate_object -> separate_cuts trims the overlap so the boxes only touch). Estimated (agent split).
            vote = None
            if c["id"] in split and pick is None:
                vote = "one" if c["share_of_smaller"] >= DUP_MIN_FP_SHARE else "two"
            if pick == "one" or vote == "one":
                par[root(c["B"])] = root(c["A"])
                if vote == "one":
                    vote_one.append(c)
            fin = ({"value": "joined" if vote == "one" else "separate", "by": "code", "rule": "code_only", "estimated": True}
                   if vote else
                   {"value": "joined" if pick == "one" else "separate", "by": "crosscheck" if pick else "agent",
                    "rule": "crosscheck_pick" if pick else "crosscheck_owed", "estimated": pick is None})
            c["decision"] = W.decision(
                "merge_split", c["A"], c["B"], "A1", {"value": pick, "answers": list(r.get("answers") or []), "agreed": r.get("agreed"),
                                                      "frames": list(r.get("views") or []), "source": "pairs separate_object + ask.agree2 crosscheck"},
                {"value": {"share_of_smaller": c["share_of_smaller"], **({"vote": vote} if vote else {})}, "certainty": "open",
                 "signal": {"rule": f"{AGENT_SPLIT_RULE}: estimated (agent split)" if vote else "DUP_MIN_FP_SHARE vote"}},
                fin,
                {"flag": True, "candidates": ["two", "one"], "why": "the two pairs answers disagree (same_object / separate_object)"
                 + ("; the crosscheck answers disagree too -> code footprint vote" if vote else "")
                 if c["id"] in split else "pairs answer separate_object vs footprint share >= vote"},
                "stage1/rgbd_scene/prep_inputs:Prep.run step 3")
            if c["id"] in split and (pick == "two" or vote == "two"):   # the agreed pick settles the split pairs answer
                pa_eff[c["id"]] = {**pa[c["id"]], "answer": "separate_object",
                                   "by": "crosscheck pick two (pairs answers disagreed)" if pick == "two" else
                                   f"{AGENT_SPLIT_RULE} footprint vote two (estimated, agent split)"}
        grp = {}
        for n in boxes:
            grp.setdefault(root(n), []).append(n)
        groups = [sorted(g, key=self._key) for g in grp.values() if len(g) > 1]
        ca = self.count(boxes, groups)
        merges = []
        for g in groups:
            a = ca["|".join(g)]
            m = {"members": g, "count": a.get("answer"), "reason": a.get("reason"), "call": a.get("call"),
                 "observed": a.get("observed")}
            if a.get("answer") == "one":
                ub = union_box([boxes[x] for x in g], g[0], boxes[g[0]]["cat"])
                ub["v1"] = sorted({x for y in g for x in boxes[y]["v1"]}, key=self._key_v1)
                ub["before"] = {x: {k: boxes[x][k] for k in ("c", "size", "yaw")} for x in g}
                for x in g[1:]:
                    boxes.pop(x)
                boxes[g[0]] = ub
                # MERGED_NICHE_RULE: the merged-away members' own input boxes (Z-up seed form; reader: build_inputs
                # merged_niches -> a member recessed behind the merged box's front keeps a niche row of the merged host)
                m.update(merged=True, kept=g[0], dropped=g[1:],
                         member_boxes={x: {k: v for k, v in seed(ub["before"][x]).items() if k != "category"} for x in g[1:]})
            else:
                m.update(merged=False, why="the union outline is not counted as ONE object (count question)")
            merges.append(m)
        for c in vote_one:   # AGENT_SPLIT_RULE: joined by the code vote but not merged by the count question -> two objects
            if c["A"] in boxes and c["B"] in boxes:
                pa_eff[c["id"]] = {**pa[c["id"]], "answer": "separate_object",
                                   "by": f"{AGENT_SPLIT_RULE} footprint vote one, count not one -> two (estimated, agent split)"}
        # 4b separate objects do not share space: a pair answered separate_object whose boxes interpenetrate is cut
        seps = separate_cuts(boxes, cand, pa_eff)
        # 5 floor
        fc, fskip, fa = self.floor(boxes, holes)
        floor_rows = []
        for c in fc:
            a = fa[c["id"]]
            b = boxes[c["id"]]
            row = {"name": c["id"], "lra": c["lra"], "local_floor": c["local_floor"], "vlm": a.get("answer"),
                   "reason": a.get("reason"), "call": a.get("call"), "bottom_before": round(bottom(b), 4)}
            from litereality_agent.pipeline.scene_init.layout.adjust import MAX_NUDGE   # R1: ground()'s own limit
            r1 = (a.get("answer") == "unknown" and a.get("observed") and "raw_answer" not in a
                  and str(a.get("reason") or "").strip() != "" and abs(bottom(b) - self.lra_floor_z) <= 2 * MAX_NUDGE)
            if a.get("answer") == "reaches_floor" or r1:
                t, (lf, how) = top(b), self.contact(c["local_floor"]["z"])
                boxes[c["id"]] = dict(b, size=[b["size"][0], b["size"][1], t - lf], c=[b["c"][0], b["c"][1], (t + lf) / 2])
                row.update(applied=True, height_after=round(t - lf, 4), bottom_to=how)
                if r1:
                    row.update(decided_by="LR-A ground() default for a floor-standing category (VLM answered unknown)",
                               rule=FLOOR_RULE_R1, estimated=True)
            else:
                row.update(applied=False)
            floor_rows.append(row)
        for c in self.floor_tables:   # depth chain for Table (no VLM): bottom := floor contact, top kept
            b = boxes[c["name"]]
            t, (lf, how) = top(b), self.contact(c["local_floor"]["z"])
            boxes[c["name"]] = dict(b, size=[b["size"][0], b["size"][1], t - lf], c=[b["c"][0], b["c"][1], (t + lf) / 2])
            floor_rows.append({"name": c["name"], "lra": c["lra"], "local_floor": c["local_floor"], "vlm": None,
                               "decided_by": "legacy_depth (Table category)", "bottom_before": round(bottom(b), 4),
                               "applied": True, "height_after": round(t - lf, 4), "bottom_to": how})
        # 6 desks (the pairs step's separate_object answers are passed; desks never merges such a pair)
        boxes, drec = self.desks(boxes, holes, {frozenset((c["A"], c["B"])) for c in cand
                                                if pa_eff.get(c["id"], {}).get("answer") == "separate_object"})
        # 6b the added items' boxes down to their measured support (support_added; step 5's rule)
        # (list path: the list's kept prop records; their unprocessed.json rows take the same box when written)
        added = ([u for u in unprocessed if (u.get("vlm") or {}).get("category") != "no_object" and not u.get("p5")] if lst is None
                 else [r for r in (lst.get("boxes") or {}).values() if (r.get("keep") or {}).get("state") == "kept"
                       and r.get("build_tag") == "object" and r.get("box")])
        added_rows = self.support_added(added, boxes)
        # pre-judge folder (the in_dir of build_inputs.judged)
        pre = self.work / "prejudge"
        if pre.exists():
            shutil.rmtree(pre)   # deterministic rebuild from the recorded answers (work dir only, never an output folder)
        pre.mkdir(parents=True)
        for f in ("walls.pkl", "floor.pkl"):
            shutil.copy2(self.v1 / f, pre / f)
        pickle.dump(holes, open(pre / "wall_holes.pkl", "wb"))
        pickle.dump([entry(self.scene, b) for b in boxes.values()], open(pre / "objects.pkl", "wb"))
        what = ("boxes not in objects.pkl because the VLM category is not an LR-A object prefix (not dropped; for the author / "
                "a later decision)")
        if lst is not None:   # the stage-1 list (reader: supervise/observe.py inventory_from_run -> stages/inventory.json)
            (pre / "inventory_list.json").write_text(json.dumps(lst, indent=1, ensure_ascii=False, default=jd))
            # the list is extra, unprocessed.json is written on both paths (write.props_edits reads both files and
            # checks the two boxes agree; build_inputs appends P5 persons to it). One box per item: the list record's (6b grounds
            # it in place) is the row's box_zup.
            for u in unprocessed:
                r = lst["boxes"][u["v1_name"]]["box"]
                u["box_zup"] = {"c": r["center"], "size": r["size"], "yaw": r["yaw"]}
            what = ("boxes not in objects.pkl: their list record is not a kept LR-A category (keep / build tag / rule in "
                    "inventory_list.json; not dropped here; for the props route and a later decision)")
        (pre / "unprocessed.json").write_text(json.dumps({"scene": self.scene, "what": what, "items": unprocessed}, indent=1,
                                                         ensure_ascii=False, default=jd))
        outside = [{k: r[k] for k in ("v1_name", "name", "in_shell", "cutr", "center_xy", "vlm")} for r in rows
                   if r["outside_floor_polygon"] or r["vlm"]["location"] != "in_room"]
        (pre / "out_of_room.json").write_text(json.dumps(
            {"scene": self.scene, "rule": "recorded only: centre outside the floor polygon or VLM location != in_room; nothing "
             "removed for this reason", "items": outside}, indent=1, ensure_ascii=False))
        prov = {n: b["v1"] for n, b in boxes.items()}
        cmap = {"scene": self.scene, "lra_prefixes": list(BI.LRA_PREFIXES),
                "lra_prefix_source": self.cm1.get("lra_prefix_source"),
                "names_decided_by": "VLM (Codex, model in LR_CODEX_MODEL, via seed_edit codex_call; prep_inputs.py step 1; calls in "
                                    f"{self.work / 'calls'})",
                "counts": {p: sum(1 for n in boxes if prefix(n) == p) for p in sorted({prefix(n) for n in boxes})},
                "unprocessed": len(unprocessed), "rows": rows, "provenance_v1": prov,
                "prep_inputs": {"openings": op_rows, "pairs": [dict(c, **{k: pa[c["id"]].get(k) for k in ("answer", "reason", "call",
                                                                                                            "observed", "views")})
                                                               for c in cand],
                                "same_object_groups": merges, "separate_cuts": seps, "floor": floor_rows, "floor_skipped": fskip, "desks": drec,
                                "added_support": added_rows}}
        if lst is not None:
            cmap.pop("unprocessed")
            cmap["names_decided_by"] = ("VLM per-frame list (Codex, model in LR_CODEX_MODEL, via seed_edit codex_call; prep_inputs.py "
                                        f"make_list; calls in {self.work / 'calls'}) + seed_edit/write.keep_rule")
            cmap["inventory_list"] = list_summary(lst)
        (pre / "category_map.json").write_text(json.dumps(cmap, indent=1, ensure_ascii=False, default=jd))
        man = {"scene": self.scene, "built": f"{HERE} (prep_inputs.py run)", "code_sha256": {str(p): sha256(p) for p in
               (HERE, HERE.parent / "build_inputs.py", HERE.parent / "judge.py")}, "v1": str(self.v1),
               "v1_manifest_sha256": sha256(self.v1 / "manifest.json"), "scan_a": str(self.scan_a),
               "openings_results": str(self.op_res), "openings_results_sha256": sha256(self.op_res), "fz": self.fz, "cz": self.cz,
               "fusion": self.fuse_rec, "params": {"batch": BATCH, "evidence": EV, "floor": FLOOR_P, "groups": GROUP,
                                                   "desk_touch_m": self.S.STRIP_ROW_M},
               "objects": {"v1": len(self.v1_order), "in_shell": len(boxes), "unprocessed": len(unprocessed)},
               "openings": {"Door": sum(o["type"] == "Door" for o in ops), "Window": sum(o["type"] == "Window" for o in ops),
                            "removed": [r["id"] for r in op_rows if not r["used"]]},
               "checks": {"v1_object_entries_reproduced": True, "v1_openings_reproduced": True}}
        if lst is not None:
            man["objects"] = {"v1": len(self.v1_order), "in_shell": len(boxes), "inventory_list": list_summary(lst)}
        est = [{"name": r["name"], "bottom_before": r["bottom_before"], "gap_to_floor_z": round(r["bottom_before"] - self.lra_floor_z, 4),
                "bottom_to": r.get("bottom_to"), "vlm_reason": r.get("reason")} for r in floor_rows if r.get("rule") == FLOOR_RULE_R1]
        if est:   # each R1 snap marked (estimated: base not seen); key absent when none
            man["floor_estimated"] = {"rule": FLOOR_RULE_R1, "rows": est}
        (pre / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, default=jd))
        files = sorted(p.name for p in pre.iterdir() if p.is_file())
        (pre / "SHA256SUMS.txt").write_text("".join(f"{sha256(pre / f)}  {f}\n" for f in files))
        # 7 judge (judge.py unchanged)
        jdir = self.work / "judge"
        self.judge_stale(jdir, pre)   # answers made for another pre-judge input -> moved aside, rebuilt below
        if not (jdir / "answers.json").is_file():
            dry = self.work / "judge_dry"
            if dry.exists():
                shutil.rmtree(dry)
            known = self.judge_known(pre)
            jdry = JU.run("dry", pre, self.scan_a, dry, known=known)
            # stale call records aside + same prompt + same photo frames in the seed work dir -> copied
            planned = self.judge_planned(jdry["calls"], dry, jdir, "judge call")
            new = [p for p in planned if not (Path(p) / "parsed.json").is_file()]
            new += [str(Path(p) / "second") for p in planned if not (Path(p) / "second" / "parsed.json").is_file()]   # agree2
            if self.mock is None and self.used() + len(new) > self.cap:
                raise SystemExit(f"call cap: {self.used()} used + {len(new)} judge calls > cap {self.cap}; stopped before calling")
            if self.mock is None:
                for p in new:
                    self.log(event="start", step="judge", dir=p, group="default")
                J = JU.run("ask", pre, self.scan_a, jdir, known=known)
                for c in J["calls"]:
                    for d in (c["dir"], str(Path(c["dir"]) / "second")):
                        if d in new:
                            m = json.loads((Path(d) / "parsed.json").read_text())["meta"]
                            self.log(event="done", step="judge", dir=d, model=m.get("model"), effort=m.get("effort"),
                                     backend=m.get("backend"), reused=c.get("reused") if d == c["dir"] else False)
            else:
                mf = self.work / "judge_mock.json"
                mf.write_text(json.dumps(self.mock.get("judge", {"objects": {}, "openings": {}})))
                JU.run("mock", pre, self.scan_a, jdir, mf, known=known)
        J = json.loads((jdir / "answers.json").read_text())
        if J["input_md5"] != {f: BI.md5(pre / f) for f in ("objects.pkl", "wall_holes.pkl")}:
            raise SystemExit(f"{jdir}/answers.json was made for another pre-judge input (answers changed?): move it aside")
        # 7b host members (build_inputs.HOST_MEMBER_RULE): ONE closed question per container the mount question
        # answered free_standing and that touches a built-in host run (judge.host_members; candidates by the build's own
        # geometry). Same cap, ledger rows and stored-call reuse as step 7. No candidate -> no file, no call, the build below
        # is the one without this step.
        if not (jdir / JU.MEMBERS_FILE).is_file():
            view = (self.scan, self.ids, self.frames)
            if self.mock is None:
                mdry = self.work / "judge_members_dry"
                if mdry.exists():
                    shutil.rmtree(mdry)
                plan = JU.host_members("dry", pre, self.scan_a, mdry, self.op_dir, J=J, view=view)
                planned = self.judge_planned(plan["calls"], mdry, jdir, "host-member call")   # as step 7
                new = [p for p in planned if not (Path(p) / "parsed.json").is_file()]
                new += [str(Path(p) / "second") for p in planned if not (Path(p) / "second" / "parsed.json").is_file()]   # agree2
                if self.used() + len(new) > self.cap:
                    raise SystemExit(f"call cap: {self.used()} used + {len(new)} host-member calls > cap {self.cap}; "
                                     "stopped before calling")
                for p in new:
                    self.log(event="start", step="judge_host_member", dir=p, group="default")
                M = JU.host_members("ask", pre, self.scan_a, jdir, self.op_dir, J=J, cands=plan["candidates"], view=view)
                for c in M["calls"]:
                    for d in (c["dir"], str(Path(c["dir"]) / "second")):
                        if d in new:
                            m = json.loads((Path(d) / "parsed.json").read_text())["meta"]
                            self.log(event="done", step="judge_host_member", dir=d, model=m.get("model"),
                                     effort=m.get("effort"), backend=m.get("backend"),
                                     reused=c.get("reused") if d == c["dir"] else False)
            else:
                JU.host_members("mock", pre, self.scan_a, jdir, self.op_dir, J=J, view=view,
                                mock=(self.mock.get("judge") or {}).get("host_members") or {})
        # agree2: the judge / host-member calls' agreement records (label k+1 = the call's k-th item) -> <work>/agreement.json
        for c in J["calls"]:
            self.agree_note("judge", Path(c["dir"]), [(str(k + 1), i) for k, i in enumerate(c["items"])])
        mf_ = jdir / JU.MEMBERS_FILE
        for c in (json.loads(mf_.read_text())["calls"] if mf_.is_file() else []):
            self.agree_note("judge_host_member", Path(c["dir"]), [(str(k + 1), i) for k, i in enumerate(c["items"])])
        agreement = self.write_agreement()
        # 8 build (build_inputs.judged unchanged; the only emitter of the final folder)
        if self.mock is None:
            BI.judged(pre, jdir, self.scan_a, self.op_dir, out, agreement=agreement)
        else:   # tests only: build_inputs.judged refuses a mock judge by design
            import copy
            import re
            from litereality_agent.evidence_kit.read_scan import Scan
            from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S
            from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
            from litereality_agent.room_ops.compile.pack_assets import opening_target
            BI._judged(pre, J, jdir, self.scan_a, self.op_dir, out, Scan, S, seed_boxes, opening_target, copy, re, tempfile,
                       agreement=agreement)
        for p in out.iterdir():
            if p.is_file():
                p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print(json.dumps({"out": str(out), "objects": cmap["counts"],
                          **({"unprocessed": len(unprocessed)} if lst is None else {"inventory_list": list_summary(lst)}),
                          "openings_removed": man["openings"]["removed"], "merges": [m["members"] for m in merges if m["merged"]],
                          "not_merged": [m["members"] for m in merges if not m["merged"]],
                          "floor_applied": [r["name"] for r in floor_rows if r["applied"]], "desk_merges": drec["merges"],
                          "calls_used": self.used(), "agreement": {"disagree": [f"{d['step']}:{d['id']}" for d in self.agree],
                                                                   "file": str(self.work / "agreement.json")},
                          "seconds": round(time.time() - t0)}, ensure_ascii=False))


# ---- prompts (no scene words; images attached in item order) ----
NAME_PROMPT = """You name 3D boxes found by an automatic object detector in a scan of a real indoor room.
Each box will become one object of a room model, and the category you give decides how that object is rebuilt.
{n} images are attached, one per box, in the order of the list below: the image headed #k shows box #k. Each image has
up to 2 real photo crops from the scan, from two viewpoints when two exist; the box is drawn as a RED outline (a projection
of the detected 3D box; detected boxes are approximate and can be offset, too large or too small by tens of cm). Each line
below gives the box size (W x D x H in metres, H vertical) and the height of the box bottom above the floor.
Judge the physical object that fills most of the box (if the box spans several objects, the one that fills most of it).
A person is never the object: when a person sits on, stands at or blocks the object in the box, name the furniture under or
behind the person (for example the chair the person sits on), never the person.
"category": exactly one of
- "Table": a table or desk (any raised flat top on legs or a base used as a work, meeting, dining or side surface)
- "Chair": a chair, office chair or stool
- "Storage": a cabinet, drawer unit, shelf, bookcase, locker, wardrobe or other storage furniture
- "Sofa": a sofa or couch
- "Bed": a bed
- "Television": a TV or a large display screen that hangs on a wall or stands on its own stand or TV furniture; a
  computer monitor standing on a desk is NOT a Television (answer "other")
- "Refrigerator": a refrigerator
- "Oven": an oven or microwave
- "Stove": a cooktop or range
- "Sink": a sink
- "Toilet": a toilet
- "Bathtub": a bathtub
- "Stairs": stairs
- "Fireplace": a fireplace
- "Washerdryer": a washing machine, a clothes dryer, or a stacked washer and dryer
- "Dishwasher": a dishwasher
- "other": a real physical object that is not part of the building but fits none of the categories above
  (for example a whiteboard, plant, lamp, computer, computer monitor on a desk, printer, robot, box, bin)
- "no_object": the box shows only parts of the building (wall, wall panel, column, beam, window, glass wall or
  partition, door, blind or curtain, floor, ceiling) or empty space
- "unknown": the photos do not let you decide (the box region is hidden, blurred, out of view or too small to see)
Do not guess when the photos are unclear: answer "unknown".
"what": a short plain noun phrase for that object or building part as seen (for example "office desk", "mobile
whiteboard", "glass door"); "" for "unknown".
"location": "in_room" if that object stands inside this room, "outside_room" if it is seen through a glass wall, window
or doorway and stands outside this room, "unsure" if the photos do not tell.
"reason": one line saying what the box outlines in the photo.

Boxes:
{items}

Reply JSON: {{"items": {{"<number>": {{"category": "...", "what": "...", "location": "...", "reason": "..."}}}}}} with one
entry per box number above."""

OPEN_PROMPT = """You check openings that an automatic detector found in the walls of a scan of a real indoor room. Each
opening will be cut into the wall of a room model as a door or window hole.
{n} images are attached, one per opening, in the order of the list below: the image headed #k shows opening #k. Each image
has up to 2 real photo crops from the scan, from two viewpoints when two exist; the opening is drawn as an ORANGE outline
(a projection of the detected opening rectangle on the wall; approximate, it can be off by tens of cm); the first panel is
the whole photo, for the wall around it. Each line below
says what the detector took it for, its width and height and the height of its bottom above the floor.
"answer": exactly one of
- "real": a real opening of the detected kind is there, roughly at the outline (for 'a door': a door or doorway; for 'a
  window': a window; for 'a glass wall section': a glass wall or glass partition panel you can see through)
- "false": the outline marks something else, so no hole should be cut there (for example a TV or screen, a picture or
  board, a wall panel, an opaque or frosted part of a partition that is not that kind of opening, furniture, plain wall)
- "unknown": the photos do not let you decide
Do not guess when the photos are unclear: answer "unknown".
"what": a short plain noun phrase for what the outline marks; "reason": one line.

Openings:
{items}

Reply JSON: {{"items": {{"<number>": {{"answer": "...", "what": "...", "reason": "..."}}}}}} with one entry per opening number."""

PAIR_PROMPT = """You check pairs of 3D boxes found by an automatic object detector in a scan of a real indoor room. In every
pair the two boxes overlap in 3D. Box A (RED outline) is the box with the smaller footprint, box B (CYAN outline) the
larger. If the two boxes outline one and the same physical object, the two will be merged into one box; if they outline
two different objects, both stay. Decide from the photos.
{n} images are attached, one per pair, in the order of the list below: the image headed #k shows pair #k. View 1 shows
both boxes, view 2 is a closer look at box A from another viewpoint (when one exists). The outlines are projections of the
detected 3D boxes; detected boxes are approximate and can be offset, too large or too small by tens of cm. Each line gives
the box sizes (W x D x H in metres, H vertical), the share of the smaller footprint covered by the other box and how much
their height ranges overlap.
"answer": exactly one of
- "same_object": box A and box B outline the same single physical object - the same object detected twice, or box A
  outlines a part of the very object box B outlines (for example its side or end panel, base, top, frame, screen or a
  section of it). Keeping both would make one real object appear twice.
- "separate_object": box A and box B mainly outline two different physical objects (for example two chairs next to
  each other, a cabinet and a different cabinet beside it, a screen and a different screen), even if the boxes overlap.
- "unknown": the photos do not let you decide (the region is hidden, blurred, out of view or too small to see).
Judge only from the photos and the sizes. Do not guess when the photos are unclear: answer "unknown".
"reason": one line saying what box A and box B outline in the photo.

Pairs:
{items}

Reply JSON: {{"items": {{"<number>": {{"answer": "...", "reason": "..."}}}}}} with one entry per pair number."""

COUNT_PROMPT = """You check merged 3D boxes from a scan of a real indoor room. Each ORANGE outline is the union of two or
more detector boxes that were judged to show the same object; it will become ONE object of the room model only if it
really holds one object.
{n} images are attached, one per outline, in the order of the list below: the image headed #k shows outline #k, with up
to 2 real photo crops from two viewpoints. Outlines are approximate (they can be off by tens of cm).
For each outline, count the separate physical objects of the stated kind inside it. Parts of one object (legs, top,
doors, drawers, side panels, a screen and its frame, the sections of one fitted unit) count as one object; two pieces
of furniture standing next to each other (for example two chairs, two separate cabinets) count as two.
"answer": exactly one of
- "one": the outline holds exactly one object of that kind
- "several": the outline holds two or more separate objects of that kind
- "unknown": the photos do not let you count them
Do not guess when the photos are unclear: answer "unknown". "reason": one line saying what you count.

Outlines:
{items}

Reply JSON: {{"items": {{"<number>": {{"answer": "...", "reason": "..."}}}}}} with one entry per outline number."""

# LR-A's checker reports a WALL_HUNG_CAPABLE floor-standing box >= graph.WALL_HUNG_MIN_Z off the floor
# with a wall within reach as 'wall_hung' (severity info, adjust.py check), not floating / sunk, so without this list the floor
# question would never be asked for it and a tall cabinet with a hidden base stays floating. Same question, same prompt (its
# "not_on_floor" line
# already covers "mounted on or hangs from a wall"), same application (reaches_floor -> bottom := contact(local depth floor)).
# The model decides; no new number. Reader of FLOOR_HUNG_KINDS: floor() (candidate kinds) via lra_errors(info_kinds).
FLOOR_HUNG_KINDS = ("wall_hung",)

FLOOR_PROMPT = """You check 3D boxes of objects found by an automatic detector in a scan of a real indoor room. Each box
should enclose its whole object. For the boxes below, the box bottom does not sit on the floor. Decide from the photos
whether the object itself reaches down to the floor, so that the box must be extended down to the floor.
{n} images are attached, one per box, in the order of the list below: the image headed #k shows box #k, with up to 2 real
photo crops from two viewpoints. RED outline = the object box (a projection of the detected 3D box; approximate, it can be
offset, too large or too small by tens of cm). CYAN outline = the same footprint drawn flat on the floor right under the
box. Each line gives the box size (W x D x H in metres, H vertical) and the height of the box bottom above that floor.
"answer": exactly one of
- "reaches_floor": the object that fills the red box stands on the floor - its legs, casters, wheels, base, plinth or
  lowest panel touch the floor inside or right at the cyan footprint, so the object continues below the red box bottom
  down to the floor.
- "not_on_floor": the object does not reach the floor - it is mounted on or hangs from a wall, rests on top of another
  object (a table, cabinet, shelf), or its lowest part ends clearly above the floor.
- "unknown": the photos do not let you decide (the lower part is hidden, blurred, out of view or too small to see).
Judge only from the photos and the sizes. Do not guess when the photos are unclear: answer "unknown".
"reason": one line saying what is at the bottom of the red box and between it and the floor in the photo.

Boxes:
{items}

Reply JSON: {{"items": {{"<number>": {{"answer": "...", "reason": "..."}}}}}} with one entry per box number."""

DESK_PROMPT = """You check pairs of table / desk boxes from a scan of a real indoor room. In every pair the two boxes lie in
one row, end to end, with a measured gap between their ends (the depth scan found no table top in that gap, which can be a
real gap or missing depth). If both belong to one continuous desk row whose tops meet, they become ONE desk strip in the
room model; otherwise both stay separate.
{n} images are attached, one per pair, in the order of the list below: the image headed #k shows pair #k (RED box and
CYAN box), with up to 2 real photo crops from two viewpoints. Outlines are approximate (they can be off by tens of cm).
"answer": exactly one of
- "one_continuous_top": the two boxes are desks or table sections standing end to end whose tops touch or continue
  across the gap (no floor or other object visible between the two tops)
- "separate": there is a real gap between the two tops (floor, a chair, a cabinet or empty space between them)
- "unknown": the photos do not let you decide
Do not guess when the photos are unclear: answer "unknown". "reason": one line saying what is between the two tops.

Pairs:
{items}

Reply JSON: {{"items": {{"<number>": {{"answer": "...", "reason": "..."}}}}}} with one entry per pair number."""


# ---- the inventory list question, its second look, and the pure functions between answer and record ----
LIST_SCHEMA = "inventory-list/1"
# FRAME_REFS_RULE: the list file also carries, per detector box and capture frame, the
# box's own depth points and its own photo mask, so that later stages read the frame <-> object <-> depth <-> mask link of
# stage 1 instead of rebuilding it from boxes.
FRAME_REFS_BEST = 2     # (arbitrary) frames per box in "best" (the physics judge's frames)
FRAME_REFS_EDGE = 0.01        # [arbitrary] a mask whose rectangle comes nearer than this share to the picture border is cut
#                                by the frame (the most-pixel frames of an appliance can be close-ups
#                                that show a part of it); best prefers frames whose mask is whole
FRAME_REFS_MOST_SHARE = 0.25   # [arbitrary] an instance also belongs to the ONE box holding its largest point share when that
#                                share is >= this (in one development room a washer stack had its two
#                                instances at 0.477 / 0.282 and a glass partition 0.467: none
#                                passes the > 1/2 rule alone)
FRAME_REFS_RULE = ("per detector box and capture frame: pts = own depth points (in-box pooled capture points, "
                   "not under the person mask, not in the shell band = own_frames' measurement per frame); mask = the G-SAM "
                   "instances with > 1/2 of their points in the box (GsamMasks.assign, the own_mask measurement, any phrase; by "
                   "'half') plus each instance whose largest point share over all boxes lies in this box and is >= "
                   "FRAME_REFS_MOST_SHARE (by 'most'); `instances` gives each one's most frequent phrase) -> their mask ids in that frame's mask png (mask_dir + "
                   "mask_file[frame], capture orientation), the instances with a mask there (inst_ids), pixels and bounding rectangle [u0, v0, u1, v1] normalised to the "
                   "picture. A frame is listed when pts >= min_pts or a mask exists. best = up to best_n frames, frames with a "
                   "mask first, then masks wholly inside the picture (FRAME_REFS_EDGE), then more mask pixels, then more pts, then lower frame id. Readers: layout/stage1_list."
                   "stage1_evidence (read by supervise/review: stage 4 / 5 frames, masks, lists, count rows), layout/agent_loop."
                   "best_frames (physics judge frames).")
LIST_LONG_PX = 1600     # long side of the two frame images (native photos 1920 px; the numbered outlines must stay readable)
LIST_COLORS = ((230, 25, 25), (0, 220, 255), (255, 127, 14), (60, 220, 60), (255, 0, 255), (255, 235, 0), (120, 120, 255),
               (255, 255, 255))
NOT_A_NAME = ("other", "unknown", "object", "thing", "item", "none", "something", "unidentified", "unclear")   # words that name nothing
# the 16 build categories with their definitions = the lines of NAME_PROMPT, used here ONLY as a build tag
TAG_LINES = NAME_PROMPT[NAME_PROMPT.index('- "Table":'):NAME_PROMPT.index("- \"other\":")].rstrip() \
    .replace(' (answer "other")', ' (its build_tag is "object")')
LIST_FIELDS = """- "name": a short plain noun phrase for it as seen (for example "black office chair", "pedestal fan", "wall socket").
- "kind": the bare kind noun, 1-3 words (for example "office chair", "fan", "socket").
- "build_tag": exactly one of the categories below when the thing is that furniture or appliance, else "object":
{tags}
- "sim_role": what it is for a robot simulation, exactly one of "furniture"; "appliance" (a machine that stands on the
  floor, is built in or hangs on a wall: TV, fridge, washer, fan, air conditioner, PC tower); "interactable_fixture" (wall
  switch, socket, tap); "manipuland" (a thing a hand picks up from a table, counter, desk or shelf); "desk_electronics"
  (monitor, keyboard, mouse, laptop and similar on a desk); "soft_item" (loose pillow, cushion, blanket); "surface_item"
  (flat on or in a surface: poster, rug, vent, grille, light panel, downlight); "structure" (door, window, glass
  partition, column, beam); "agent" (a person, a robot, and the lift or stand that carries a robot); "clutter" (cables,
  bags, loose paper, packaging, rubbish).
- "location": "in_room" if it stands inside this room, "outside_room" if it is seen through a window, glass wall or
  doorway and stands outside this room, "unsure" if the photo does not tell."""
LIST_PROMPT = """You list what is in one photo of a scan of a real indoor room. The list becomes the inventory of a room model for
robot simulation: a thing you do not list will be missing from the model.
2 images are attached: image 1 = the photo; image 2 = the same photo with {n} numbered outlines. Each outline is the
projection of a 3D box found by an automatic detector (boxes are approximate: offset, too large or too small by tens of cm;
several can cover one thing; some cover nothing).
A. "things": every distinct physical thing you can see in the photo, with or without an outline: furniture, appliances,
fixtures on walls, ceiling and counters, things standing or lying on furniture and on the floor, people, robots, and
separate building elements (door, window, glass partition, column, beam); not the plain walls, floor and ceiling
themselves. One entry per thing; several things of one kind = several entries. Parts of one thing (legs, doors, drawers,
handles, seat and back cushions fixed to a sofa or chair, a mattress) are not entries; a loose pillow, throw cushion or
folded blanket is. For each thing:
{fields}
- "boxes": the numbers of the outlines drawn around THIS thing ([] when no outline is around it). An outline belongs to the
  thing that fills most of it. When a person sits on or stands in front of furniture, the outline belongs to the furniture;
  list the person as its own thing.
B. "no_object": the numbers of the outlines that enclose only plain wall, floor, ceiling or empty space.
C. "cannot_tell": the numbers of the outlines whose content you cannot make out in this photo (hidden, cut off, too small,
blurred). Do not guess: such an outline is looked at again from other viewpoints.
Every outline number appears exactly once: in the "boxes" of one thing, in "no_object" or in "cannot_tell".

Outlines in image 2 (number: box size W x D x H in metres, height of the box bottom above the floor):
{items}

Reply JSON: {{"things": [{{"name": "...", "kind": "...", "build_tag": "...", "sim_role": "...", "location": "...", "boxes": [1]}}],
"no_object": [2], "cannot_tell": [3]}}"""
LOOK_PROMPT = """You look again at 3D boxes of an automatic object detector in a scan of a real indoor room; whole-room photos
did not show what they hold. {n} images are attached, one per box, in the order of the list below: the image headed #k shows
box #k from up to 2 other viewpoints. The box is the RED outline (approximate: offset, too large or too small by tens of
cm); every pixel whose depth lies OUTSIDE the box is darkened, so the bright part is what physically stands inside the box.
For each box give "outcome": "thing" (a physical thing fills the box), "no_object" (only plain wall, floor, ceiling or
empty space) or "cannot_tell" (still hidden, cut off, too small or blurred in these views; do not guess).
For a "thing" also give (a person is never the thing: name the furniture under or behind the person):
{fields}

Boxes:
{items}

Reply JSON: {{"items": {{"<number>": {{"outcome": "...", "name": "...", "kind": "...", "build_tag": "...", "sim_role": "...",
"location": "..."}}}}}} with one entry per box number above."""


# crosscheck question (code shows its candidates, the agent gives a CLOSED pick; no metre, no count
# beyond the listed choices). Asked twice (agree2); only an agreed pick is used, else the previous state stays.
CROSSCHECK_PROMPT = """You check 3D boxes of an automatic object detector in a scan of a real indoor room. {n} images are attached,
one per item, in the order of the list below: the image headed #k belongs to item #k and shows the outlined box(es) from up to 2
viewpoints. Outlines are approximate (offset, too large or too small by tens of cm). With ONE outline, every pixel whose depth
lies outside the box is darkened. Answer each item with exactly one of ITS choices; "cannot_tell" when the photos do not show it
(do not guess). Choice words: thing = one physical object fills the RED outline (furniture under or behind a person counts);
no_object = only plain wall, floor, ceiling or empty space; person = only a person (no furniture of that size); part_of = only a
piece of a larger object or of the wall / ceiling; one = the RED and CYAN outlines are ONE physical object; two = they are two
separate objects; none = the listed thing is not any of the outlines; a number = that outline.

Items:
{items}

Reply JSON: {{"items": {{"<number>": {{"pick": "...", "why": "<one short sentence>"}}}}}} with one entry per item number above."""


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _box_lines(ms: list) -> str:
    return "\n".join("#%s: %.2f x %.2f x %.2f m, bottom %.2f m above the floor" % (m["label"], *m["size"], m["bottom"]) for m in ms)


def list_prompt(ms: list) -> str:
    return LIST_PROMPT.format(n=len(ms), fields=LIST_FIELDS.format(tags=TAG_LINES), items=_box_lines(ms) or "(no outline in this photo)")


def look_prompt(ms: list) -> str:
    return LOOK_PROMPT.format(n=len(ms), fields=LIST_FIELDS.format(tags=TAG_LINES), items=_box_lines(ms))


def seg_dist(q, a, b) -> float:
    """distance of point q from the segment a-b (2D)."""
    q, a, b = np.asarray(q, float), np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = 0.0 if not d.any() else float(np.clip((q - a) @ d / (d @ d), 0.0, 1.0))
    return float(np.linalg.norm(q - (a + t * d)))


def _words(x) -> str:
    return " ".join(re.findall(r"[a-z]+", str(x).lower())) if isinstance(x, str) else ""


def _thing(t) -> dict | None:
    """One answered thing -> its checked fields, None when it carries no usable name (NOT_A_NAME). A closed answer outside its
    set: build_tag "object", sim_role None, location "unsure" (the raw word is kept)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
    if not isinstance(t, dict) or not [w for w in _words(t.get("name")).split() if w not in NOT_A_NAME]:
        return None   # no word, or only words that name nothing
    tags = {p.lower(): p for p in BI.LRA_PREFIXES}
    role = _words(t.get("sim_role")).replace(" ", "_")
    out = {"name": t["name"].strip()[:80], "kind": _words(t.get("kind")) or _words(t["name"]),
           "build_tag": tags.get(str(t.get("build_tag") or "").strip().lower(), "object"),
           "sim_role": role if role in W.SIM_ROLES else None,
           "location": t.get("location") if t.get("location") in LOCS else "unsure"}
    if out["sim_role"] is None and t.get("sim_role"):
        out["raw_sim_role"] = str(t.get("sim_role"))[:40]
    return out


def list_check(ans, shown: dict) -> dict:
    """One frame's raw answer -> {"things": [checked thing + "boxes": [v1 names]], "boxes": {v1: {"as": "thing" |
    "no_object" | "cannot_tell", "thing": index}}}. Every shown outline gets exactly one outcome: a number the answer leaves
    out or uses more than once, or one tied to a thing without a usable name, is not made out in this frame."""
    ans = ans if isinstance(ans, dict) else {}
    things, uses = [], {}

    def nums(v):
        return [x for x in dict.fromkeys(str(y).strip().lstrip("#") for y in (v if isinstance(v, list) else [])) if x in shown]
    for t in ans.get("things") if isinstance(ans.get("things"), list) else []:
        c = _thing(t)
        for x in nums(t.get("boxes") if isinstance(t, dict) else None):
            uses.setdefault(x, []).append(("thing", len(things)) if c else ("cannot_tell", None))
        if c:
            things.append(c)
    for key in ("no_object", "cannot_tell"):
        for x in nums(ans.get(key)):
            uses.setdefault(x, []).append((key, None))
    boxes = {}
    for x, n in shown.items():
        u = uses.get(x) or []
        boxes[n] = {"as": u[0][0], **({"thing": u[0][1]} if u[0][0] == "thing" else {})} if len(u) == 1 \
            else {"as": "cannot_tell", "why": "answered more than once" if u else "not answered"}
    for k, c in enumerate(things):
        c["boxes"] = [n for n, b in boxes.items() if b.get("thing") == k]
    return {"things": things, "boxes": boxes}


def look_check(a) -> dict:
    """One second-look answer -> {"outcome": "thing" + checked fields | "no_object" | "cannot_tell"}."""
    a = a if isinstance(a, dict) else {}
    oc = _words(a.get("outcome")).replace(" ", "_")
    if oc == "thing":
        c = _thing(a)
        return {"outcome": "thing", **c} if c else {"outcome": "cannot_tell", "why": "outcome thing without a usable name"}
    return {"outcome": oc if oc in ("no_object", "cannot_tell") else "cannot_tell"}


def list_mock(mock: dict, frame: int, shown: dict) -> dict:
    """--mock answer of one frame (tests, 0 calls). mock["list"][<frame>] = {"things": [.. "boxes": [v1 names]], "no_object":
    [v1 names], "cannot_tell": [v1 names]} (v1 names -> this frame's numbers); without mock["list"] the name table
    mock["names"] {v1: category} answers: an LR-A category = a furniture thing of that tag, "no_object" as it is, anything
    else not made out."""
    num = {n: k for k, n in shown.items()}
    if "list" in mock:
        a = mock["list"].get(str(frame)) or {}
        return {"things": [dict(t, boxes=[int(num[n]) for n in t.get("boxes") or [] if n in num]) for t in a.get("things") or []],
                "no_object": [int(num[n]) for n in a.get("no_object") or [] if n in num],
                "cannot_tell": [int(num[n]) for n in a.get("cannot_tell") or [] if n in num]}
    table, out = mock.get("names") or {}, {"things": [], "no_object": [], "cannot_tell": []}
    for n, k in num.items():
        cat = table.get(n)
        if cat in BI.LRA_PREFIXES:
            out["things"].append({"name": cat.lower(), "kind": cat.lower(), "build_tag": cat, "sim_role": "furniture",
                                  "location": "in_room", "boxes": [int(k)]})
        else:
            out["no_object" if cat == "no_object" else "cannot_tell"].append(int(k))
    return out


def _most(values: list, first):
    """most frequent value; a tie goes to `first` when it is among the tied, else to the smallest."""
    if not values:
        return first
    c = {v: values.count(v) for v in values}
    top = [v for v in c if c[v] == max(c.values())]
    return first if first in top else sorted(top, key=str)[0]


def list_union(per: dict, vis: dict | None = None) -> dict:
    """Per-frame checked answers -> the union over frames: {"boxes": {v1: {"things": [thing + frame + score], "no_object":
    [frames], "cannot_tell": [frames]}}, "pairs": {(v1, v1): [frames where ONE thing was tied to both outlines]}, "boxless":
    [{"kind", "names", "sim_role", "frames", "mentions"}] = the listed things no outline is around, grouped by kind word
    (the scene vocabulary; they get a box in build step 3b, none is made here)}."""
    boxes, pairs, loose = {}, {}, {}
    for f in sorted(per):
        r = per[f]
        for n, b in r["boxes"].items():
            v = boxes.setdefault(n, {"things": [], "no_object": [], "cannot_tell": []})
            if b["as"] == "thing":
                t = r["things"][b["thing"]]
                v["things"].append({**{k: t[k] for k in ("name", "kind", "build_tag", "sim_role", "location")}, "frame": int(f),
                                    "score": float(((vis or {}).get(n) or {}).get(f, 0.0)),
                                    "outlines": len(t.get("boxes") or []) or 1})   # reader list_record (group vote)
            else:
                v[b["as"]].append(int(f))
        for t in r["things"]:
            for i, a in enumerate(t["boxes"]):
                for b2 in t["boxes"][i + 1:]:
                    pairs.setdefault(tuple(sorted((a, b2))), []).append(int(f))
            if not t["boxes"]:
                g = loose.setdefault(t["kind"], {"names": [], "roles": [], "frames": []})
                g["names"].append(t["name"])
                g["roles"].append(t["sim_role"])
                g["frames"].append(int(f))
    boxless = [{"kind": k, "names": sorted(set(g["names"])), "sim_role": _most([x for x in g["roles"] if x], None),
                "frames": sorted(set(g["frames"])), "mentions": len(g["frames"])} for k, g in sorted(loose.items())]
    return {"boxes": boxes, "pairs": pairs, "boxless": boxless}


def list_record(votes: dict, look: dict | None = None) -> dict:
    """One box's votes (+ its second-look answer) -> its list record. Identity = the kind named in the most frames (tie: the
    frame that shows the box best); name from that kind's best frame, build_tag / sim_role = its most frequent answers.
    A person tied to the outline in some frames while others name furniture = person_frames, the furniture stays the
    identity. undecided = neither identified (thing frames >= 1 and >= no_object frames) nor ruled out (no_object in >=
    NO_OBJECT_MIN_VIEWS frames and more than thing frames): such a box gets the one second look."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
    things, no_obj = list(votes.get("things") or []), list(votes.get("no_object") or [])
    things0 = list(things)   # the per-frame votes before the second look
    asked = sorted({t["frame"] for t in things} | set(no_obj) | set(votes.get("cannot_tell") or []))
    if look is not None:
        if look.get("outcome") == "thing":
            things += [{**{k: look.get(k) for k in ("name", "kind", "build_tag", "sim_role", "location")}, "frame": int(f),
                        "score": 0.0} for f in look.get("views") or []]
        elif look.get("outcome") == "no_object":
            no_obj += [int(f) for f in look.get("views") or []]
    person = [t for t in things if t["sim_role"] == "agent" and PERSON_WHAT.search(f"{t['name']} {t['kind']}")]
    rest = [t for t in things if t not in person]
    pool = rest or things
    # The VLM proposes, code checks. POST-HOC (written after one development room; rule, no number): the CuTR boxes carry no class
    # (v1 category_map.json "cutr_labels":
    # class-agnostic), so a box's category is only the list's answers, and a name the model gave to ONE thing tied to several
    # outlines (a group answer) would be counted as each outline's own identity: a tall laundry cabinet answered "cabinet" on its own
    # becomes a "stacked washer and dryer" from frames where one washer
    # was tied to both outlines. Code check = the answer is checked against the box it lands on: when the box has an answer
    # about it ALONE (one outline) with an LR-A category whose build tag differs from the tag all answers give it, the frames
    # disagree about what THIS box is -> the box gets the existing second look (one question about this box alone, its size
    # and height shown; see the tie test below) and the model decides with that answer (its views join the answers). Code
    # only routes the box to the question; no answer is overruled. Fallback when the look gives no thing (cannot_tell): the
    # answers decide (an own-answer fallback can turn a floor slab into a Chair).
    pool0 = [t for t in (rest or things) if any(t is t0 for t0 in things0)]   # the trigger reads the votes alone
    own_tags0 = {t["build_tag"] for t in pool0 if t.get("outlines", 1) == 1 and t["build_tag"] != "object"}
    conflict0 = False
    if pool0 and own_tags0:
        lead0 = max(_kind_groups(pool0).values(), key=lambda g: (len({t["frame"] for t in g}), max(t["score"] for t in g),
                                                                 g[0]["kind"]))
        conflict0 = _most([t["build_tag"] for t in lead0], lead0[0]["build_tag"]) not in own_tags0
    own = [t for t in pool if t.get("outlines", 1) == 1]
    own_tags = {t["build_tag"] for t in own if t["build_tag"] != "object"}
    conflict = False
    if pool and own_tags:
        lead = max(_kind_groups(pool).values(), key=lambda g: (len({t["frame"] for t in g}), max(t["score"] for t in g),
                                                               g[0]["kind"]))
        conflict = _most([t["build_tag"] for t in lead], lead[0]["build_tag"]) not in own_tags
    rec = {"name": None, "kind": None, "build_tag": "object", "sim_role": None,
           "evidence": {"frames": sorted({t["frame"] for t in pool})}, "no_object_frames": sorted(set(no_obj)),
           "person_frames": sorted({t["frame"] for t in person}) if rest else [],
           "location": {k: sum(t["location"] == k for t in pool) for k in ("in_room", "outside_room")},
           "asked": asked, "second_look": None if look is None else {k: look[k] for k in ("outcome", "views", "call", "why") if k in look}}
    if pool:
        kinds = {}
        for t in pool:
            kinds.setdefault(t["kind"], []).append(t)
        grp = max(kinds.values(), key=lambda g: (len({t["frame"] for t in g}), max(t["score"] for t in g), g[0]["kind"]))
        best = max(grp, key=lambda t: (t["score"], -t["frame"]))
        rec.update(name=best["name"], kind=best["kind"], build_tag=_most([t["build_tag"] for t in grp], best["build_tag"]),
                   sim_role=_most([t["sim_role"] for t in grp if t["sim_role"]], best["sim_role"]))
    # frames per closed sim_role answer over ALL answers about the box (any kind; person answers excluded as in
    # pool) - the name-independent role signal of write.keep_rule (AGENT_VOTE_RULE) and agent_parts
    rv = {}
    for t in pool:
        if t.get("sim_role"):
            rv.setdefault(t["sim_role"], set()).add(int(t["frame"]))
    rec["role_votes"] = {k: len(v) for k, v in sorted(rv.items())}
    n_t, n_n = len(rec["evidence"]["frames"]), len(rec["no_object_frames"])
    rec["undecided"] = not ((n_t >= 1 and n_t >= n_n) or (n_n >= W.KEEP_PARAMS["NO_OBJECT_MIN_VIEWS"] and n_n > n_t))
    # POST-HOC (written after a layout failure of one development room): an identity TIE =
    # the kinds named in the most frames are two or more AND their build tags differ ("medical chair" / Chair in
    # one frame, "floor apparatus" / object in the next; a score tie-break made a 4.8 cm floor slab a Chair). The frames do not
    # decide what the box is, so it gets the same one second look as an undecided box (transient key, popped by list_decide).
    rec["_identity_tie"] = False
    if pool and not rec["undecided"]:   # the tie test reads ALL answers, + the own-answer conflict (above)
        rec["_identity_tie"] = bool(_tie_groups(_kind_groups(pool))) or conflict
    # identity (name / kind / build tag), ONE rule; trigger = the per-frame votes tie OR an own answer differs from the group
    # tag, read on the votes alone. The trigger -> ONE second look (agree2, AGREE_KEY "look"). After the look:
    #  - an agreed "thing" whose build tag = the votes' tag: agreement, the votes' record stands (unchanged bytes);
    #  - an agreed "thing" with another LR-A tag: the look decides (its name / kind / tag), final_by crosscheck;
    #  - an agreed "thing" with tag "object", or "no_object": open-name prop (never a drop here);
    #  - "cannot_tell" / the two answers disagree: open-name prop ("object", named by the tied non-furniture kind, else the
    #    chosen kind), estimated.
    rec["decisions"] = []
    tied0 = _tie_groups(_kind_groups(pool0)) if pool0 else []
    if look is not None and pool and (tied0 or conflict0):
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W2
        oc, ltag = look.get("outcome"), look.get("build_tag")
        votes_tag = rec["build_tag"]
        agent = {"value": ltag if oc == "thing" else oc, "answers": list(look.get("answers") or [oc]),
                 "agreed": look.get("agreed"), "frames": [int(f) for f in look.get("views") or []], "source": "ask.agree2 look"}
        code = {"value": {"votes_tag": votes_tag, "frames": rec["evidence"]["frames"]}, "certainty": "absent",
                "signal": {"frames": rec["evidence"]["frames"], "rule": "per-frame votes tie / own answer differs (trigger)"}}
        if (oc == "thing" and ltag == votes_tag) or (votes_tag == "object" and not (oc == "thing" and ltag not in (None, "object"))):
            ok2 = bool(look.get("agreed"))   # one look answer (agree2 not reached / disagreed) stays estimated
            fin = {"value": votes_tag, "by": "agent", "rule": "agreed_agent_over_open" if ok2 else "single_agent_no_change",
                   "estimated": not ok2}
        elif (votes_tag in W2.APPLIANCE_TAGS and not look.get("agreed")
              and any(t.get("outlines", 1) == 1 and t["build_tag"] == votes_tag for t in pool0)):
            # an appliance identity (votes' tag = an LR-A appliance category that an answer about this box ALONE
            # gave; a group answer tied to several outlines does not count: such a box stays an open-name prop) is
            # never renamed away by a look the two answers do not agree on (agree2): the votes' record stands, estimated
            fin = {"value": votes_tag, "by": "agent", "rule": "single_agent_no_change", "estimated": True}
        elif oc == "thing" and ltag not in (None, "object"):
            rec.update(name=look.get("name") or rec["name"], kind=look.get("kind") or rec["kind"], build_tag=ltag,
                       sim_role=look.get("sim_role") or rec["sim_role"])
            fin = {"value": ltag, "by": "crosscheck", "rule": "crosscheck_pick", "estimated": not bool(look.get("agreed"))}
            rec["second_look"]["applied"] = f"A2: identity trigger, look names {ltag} -> the look decides"
        else:
            if oc == "thing":   # a non-furniture thing: the look names it
                rec.update(name=look.get("name") or rec["name"], kind=look.get("kind") or rec["kind"], build_tag="object",
                           sim_role=look.get("sim_role") or rec["sim_role"])
            else:   # no_object / cannot_tell / disagreement: the tied kind that is not furniture names it (else the chosen kind)
                groups = tied0 or list(_kind_groups(pool0 or pool).values())
                obj = [g for g in groups if _most([t["build_tag"] for t in g], g[0]["build_tag"]) == "object"]
                g = max(obj or groups, key=lambda g: (max(t["score"] for t in g), g[0]["kind"]))   # the look's choice
                best = max(g, key=lambda t: (t["score"], -t["frame"]))
                rec.update(name=best["name"], kind=best["kind"], build_tag="object",
                           sim_role=_most([t["sim_role"] for t in g if t["sim_role"]], best["sim_role"]))
            sure = oc in ("thing", "no_object")
            fin = {"value": "object", "by": "crosscheck" if sure else "prior",
                   "rule": "crosscheck_pick" if sure else "agent_disagree_previous", "estimated": not sure}
            rec["second_look"]["applied"] = (f"m20: identity tie, look {oc} -> furniture tag removed (open-name prop)"   # same text for every tie
                                             if tied0 and sure else f"A2: identity trigger, look {oc} -> furniture tag removed (open-name prop)")
        rec["decisions"].append(W2.decision("identity", "", "", "A2", agent, code, fin,
                                            {"flag": True, "candidates": [votes_tag, "object"],
                                             "why": "identity tie" if tied0 else "own answer differs from the group tag"},
                                            "stage1/rgbd_scene/prep_inputs:list_record"))
    return rec


def _kind_groups(things: list) -> dict:
    out = {}
    for t in things:
        out.setdefault(t["kind"], []).append(t)
    return out


def _tie_groups(kinds: dict) -> list:
    """the kind groups named in the most frames when they are two or more AND their build tags differ, else []."""
    if not kinds:
        return []
    nf = {k: len({t["frame"] for t in g}) for k, g in kinds.items()}
    top = [k for k in kinds if nf[k] == max(nf.values())]
    tags = {_most([t["build_tag"] for t in kinds[k]], kinds[k][0]["build_tag"]) for k in top}
    return [kinds[k] for k in top] if len(top) >= 2 and len(tags) >= 2 else []


PERSON_MASK_DIR = "person_mask"   # = supervise/review.QC_PERSON_DIR (one convention for stage 1 and the QC)


def W_KEEP_PIX() -> float:
    """write.KEEP_PARAMS PERSON_PIX_MIN_SHARE (the own-mask test is measured only for boxes above it)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
    return float(W.KEEP_PARAMS["PERSON_PIX_MIN_SHARE"])


AGENT_SPLIT_RULE = ("agent split (POST-HOC): pairs answers and crosscheck answers both disagree -> code footprint vote, "
                    "share_of_smaller >= DUP_MIN_FP_SHARE = one (joined), else two (separate_cuts: boxes only touch); estimated")
DUP_MIN_FP_SHARE = 0.5   # shared footprint / smaller box footprint for "one thing tied to both outlines" (list_decide)


def list_decide(order: list, union: dict, measure, second_look, iou, boxes: dict, params: dict | None = None,
                crosscheck=None, inside=None) -> dict:
    """Every detector box -> its list record with `keep` (kept item, or a drop by one closed rule with its measured value;
    no third outcome). order = all detector box ids; measure(id, record) -> measured values; second_look(ids, {id: frames
    asked}) -> {id: look_check answer + "views"} is called ONCE, for the undecided boxes and the identity ties only; iou(a, b) = 3D IoU; boxes
    {id: {"center", "size", "yaw"}} = the detector boxes (written into the record unchanged). The decider is seed_edit/write.keep_rule (+ relevance_order for the props budget)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
    recs = {n: list_record(union["boxes"].get(n) or {}) for n in order}
    # duplicates first (they read no second look), so a box that is another box's duplicate costs no look for its identity
    # tie (list_record "_identity_tie"); the undecided boxes are looked at in any case (duplicate or not).
    # POST-HOC (written after one development room): ONE thing tied to both outlines in >= 2
    # frames is one thing when the two boxes share volume (3D IoU > 0) OR share footprint (top-down overlap > 0): the
    # detector can cut one object into z-slices that do not overlap in 3D (a low base slab and the pieces resting on it). Separate
    # things side by side share no footprint and stay two. The smaller one is the duplicate.
    vol = {n: float(np.prod([float(x) for x in boxes[n]["size"]])) for n in order}

    def fp_shared(a, b) -> float:
        fa, fb = (footprint({"c": boxes[n]["center"], "size": boxes[n]["size"], "yaw": boxes[n]["yaw"]}) for n in (a, b))
        return poly_area(poly_clip(fa, fb))
    # POST-HOC (threshold below chosen after seeing one development room): with "any shared volume = duplicate" a
    # sink base cabinet was dropped as a duplicate of its neighbour at 3D IoU
    # 0.156: one name for the whole counter run tied both outlines. Two boxes are one thing only when the shared footprint
    # covers at least DUP_MIN_FP_SHARE of the SMALLER box's footprint. In that room (8 duplicate pairs) two cabinets side by side
    # had 0.318 and the true duplicates 0.613 - 1.0. 0.5 = "more than half of the smaller one lies over the other"; it sits in
    # that gap.
    def fp_share(a, b) -> float:
        fa, fb = (footprint({"c": boxes[n]["center"], "size": boxes[n]["size"], "yaw": boxes[n]["yaw"]}) for n in (a, b))
        return poly_area(poly_clip(fa, fb)) / max(min(poly_area(fa), poly_area(fb)), 1e-9)
    pend_dup = []
    for (a, b), fr in sorted(union["pairs"].items()):
        two = len(set(fr)) >= 2 and a in recs and b in recs
        v = iou(a, b) if two else 0.0
        fo = fp_shared(a, b) if two and v <= 0 else 0.0
        share = fp_share(a, b) if two and (v > 0 or fo > 0) else 0.0
        one = (v > 0 or fo > 0) and round(share, 6) >= DUP_MIN_FP_SHARE   # round: float area of an exact half
        # duplicate: agent vote = one thing tied to both outlines in >= 2 frames (a group
        # answer, not an agreed identity); code vote = shared footprint share >= DUP_MIN_FP_SHARE (post-hoc 0.5, a vote only).
        # Both say one -> duplicate. Shared space but share below -> they disagree -> crosscheck pick (pass below);
        # no agreed pick -> two boxes (previous state).
        if two and (v > 0 or fo > 0) and not one:
            sm_, bg_ = sorted((a, b), key=lambda n: (vol[n], n))
            pend_dup.append({"small": sm_, "big": bg_, "iou": round(float(v), 4), "share": round(float(share), 4),
                             "frames": sorted(set(fr)), "fo": round(float(fo), 4)})
        small, big = sorted((a, b), key=lambda n: (vol[n], n)) if one else (None, None)
        if one and not recs[small].get("duplicate_of") and not recs[big].get("duplicate_of"):
            recs[small]["duplicate_of"] = {"id": big, "iou": round(float(v), 4), "frames": sorted(set(fr)),
                                           **({"footprint_shared_m2": round(float(fo), 4)} if v <= 0 else {})}
            recs[small]["decisions"].append(W.decision(
                "duplicate", small, big, "A1", {"value": "one", "answers": ["one"] * len(set(fr)), "agreed": True,
                                                "frames": sorted(set(fr)), "source": "list_union pairs"},
                {"value": {"footprint_share": round(float(share), 4), "iou": round(float(v), 4)}, "certainty": "open",
                 "signal": {"frames": sorted(set(fr)), "rule": "DUP_MIN_FP_SHARE vote"}},
                {"value": f"duplicate_of:{big}", "by": "agent", "rule": "agreed_agent_over_open", "estimated": False},
                {"flag": False, "candidates": ["two", "one"], "why": "both votes say one"}, "seed_edit/write:keep_rule"))
    need = [n for n in order if recs[n]["undecided"] or (recs[n]["_identity_tie"] and not recs[n].get("duplicate_of"))]
    looks = second_look(need, {n: recs[n]["asked"] for n in need}) if need else {}
    for n in need:
        dup, dd = recs[n].get("duplicate_of"), [d for d in recs[n]["decisions"] if d["kind"] == "duplicate"]
        recs[n] = list_record(union["boxes"].get(n) or {}, looks.get(n) or {"outcome": "cannot_tell", "views": []})
        if dup:
            recs[n]["duplicate_of"] = dup
        recs[n]["decisions"] = dd + recs[n]["decisions"]
    for n in order:
        recs[n].pop("undecided")
        recs[n].pop("_identity_tie")
        recs[n]["box"] = {"center": [float(x) for x in boxes[n]["center"]], "size": [float(x) for x in boxes[n]["size"]],
                          "yaw": float(boxes[n]["yaw"]), "size_source": ["measured"] * 3}   # a detector cluster = scan evidence
        recs[n]["measured"] = measure(n, recs[n])
    for n in order:
        recs[n]["keep"] = W.keep_rule(recs[n], params)
        # a furniture fragment names the other LR-A-category box it overlaps most (3D IoU > 0), recorded in its drop value
        if recs[n]["keep"]["rule"] == "below_min_size":
            best = max(((iou(n, o), o) for o in order if o != n and recs[o]["build_tag"] not in (None, "object")), default=(0.0, None))
            recs[n]["keep"]["value"]["fragment_of"] = {"id": best[1], "iou": round(float(best[0]), 4)} if best[0] > 0 else None
    # the props budget runs along the relevance order over the rows every other rule keeps (a dropped row uses no budget)
    for n, b in W.relevance_order({n: r for n, r in recs.items() if r["keep"]["state"] == "kept"}, params,
                                  ties=union.get("pairs")).items():   # photo-evidence order (ties = list_union pairs)
        recs[n]["budget"] = b
        recs[n]["keep"] = W.keep_rule(recs[n], params)
    # the ambiguous cases (duplicate votes disagree; keep / person / fragment / FAKE_RULE one side) -> ONE
    # crosscheck round (agree2), then the same rules again on the answers. Without a crosscheck callable (tests)
    # the questions stay owed (crosscheck_owed, kept, estimated).
    def owed(n):
        return any(d["final"]["rule"] == "crosscheck_owed" for d in (recs[n]["keep"].get("decisions") or []))
    dup_items = [d for d in pend_dup if not recs[d["small"]].get("duplicate_of") and not recs[d["big"]].get("duplicate_of")]
    ask_ids = [n for n in order if owed(n)]
    if crosscheck is not None and (ask_ids or dup_items):
        items = [{"id": f"dup:{d['small']}|{d['big']}", "boxes": [boxes[d["small"]], boxes[d["big"]]], "choices": ["one", "two"],
                  "text": "RED and CYAN outlines: one physical object (one is a piece / slice of the other) or two separate objects?"}
                 for d in dup_items]
        items += [{"id": f"box:{n}", "boxes": [boxes[n]], "choices": list(W.XC_PICKS), "exclude": recs[n]["asked"],
                   "text": f"what fills the RED outline (it was named '{recs[n]['name'] or 'nothing'}' in other photos; "
                           f"{boxes[n]['size'][0]:.2f} x {boxes[n]['size'][1]:.2f} x {boxes[n]['size'][2]:.2f} m)?"}
                  for n in ask_ids]
        ans = crosscheck(items, "list")
        for n in ask_ids:
            recs[n]["crosscheck"] = ans.get(f"box:{n}") or {"pick": None, "agreed": None, "answers": [], "views": []}
        for d in dup_items:
            a = ans.get(f"dup:{d['small']}|{d['big']}") or {}
            pick = a.get("pick") if a.get("agreed") else None
            ins = inside(d["small"], d["big"]) if inside is not None and pick == "one" else None
            ok = pick == "one" and ins is not None and ins >= DUP_EXIT_INSIDE
            d.update(crosscheck=a, inside_share=ins, applied=ok)
    for d in pend_dup:   # one decision record per disagreeing pair (asked or owed)
        a = d.get("crosscheck") or {}
        pick = a.get("pick") if a.get("agreed") else None
        if d.get("applied"):
            recs[d["small"]]["duplicate_of"] = {"id": d["big"], "iou": d["iou"], "frames": d["frames"], "crosscheck": "one"}
        fin = ({"value": f"duplicate_of:{d['big']}", "by": "crosscheck", "rule": "crosscheck_pick", "estimated": False}
               if d.get("applied") else
               {"value": "two boxes", "by": "crosscheck", "rule": "crosscheck_pick", "estimated": False} if pick == "two" else
               {"value": "two boxes", "by": "code", "rule": "measured_closed", "estimated": False} if pick == "one" else
               {"value": "two boxes", "by": "prior", "rule": "crosscheck_owed", "estimated": True})   # "one" + exit check failed = code
        recs[d["small"]]["decisions"].append(W.decision(
            "duplicate", d["small"], d["big"], "A1",
            {"value": pick, "answers": list(a.get("answers") or []), "agreed": a.get("agreed"), "frames": list(a.get("views") or []),
             "source": "list_union pairs (one thing tied to both in >= 2 frames) + ask.agree2 crosscheck"},
            {"value": {"footprint_share": d["share"], "iou": d["iou"], "inside_share": d.get("inside_share")}, "certainty": "open",
             "signal": {"frames": d["frames"], "rule": "DUP_MIN_FP_SHARE vote (post-hoc 0.5); exit check inside >= DUP_EXIT_INSIDE"}},
            fin, {"flag": True, "candidates": ["two", "one"], "why": "the list ties one thing to both; shared footprint below the vote"},
            "seed_edit/write:keep_rule"))
    if crosscheck is not None and (ask_ids or any(d.get("applied") for d in pend_dup)):
        for n in order:
            recs[n].pop("budget", None)
            recs[n]["keep"] = W.keep_rule(recs[n], params)
            if recs[n]["keep"]["rule"] == "below_min_size":
                best = max(((iou(n, o), o) for o in order if o != n and recs[o]["build_tag"] not in (None, "object")), default=(0.0, None))
                recs[n]["keep"]["value"]["fragment_of"] = {"id": best[1], "iou": round(float(best[0]), 4)} if best[0] > 0 else None
        for n, b in W.relevance_order({n: r for n, r in recs.items() if r["keep"]["state"] == "kept"}, params,
                                      ties=union.get("pairs")).items():
            recs[n]["budget"] = b
            recs[n]["keep"] = W.keep_rule(recs[n], params)
    agent_parts(recs, pend_dup, params, ties=union.get("pairs"))
    for n in order:   # the decision records of the keep rule join the record's own (object id filled here)
        for d in recs[n]["keep"].pop("decisions", None) or []:
            recs[n]["decisions"].append(d)
        for d in recs[n]["decisions"]:
            d["object_id"] = n
            d["decision_id"] = f"{d['kind']}:{n}:{d['decision_id'].split(':', 2)[2]}"
    return recs


def agent_parts(recs: dict, pairs: list, params=None, ties: dict | None = None) -> list:
    """a kept box that the duplicate crosscheck (agreed "one": one physical object, one a piece of the other) ties to a box
    dropped as role_agent, where the merge itself was refused by the geometry exit check, is part of that agent: it gets
    "part_of_agent" (reader: seed_edit/write.keep_rule -> role_agent drop) and its keep is recomputed. Returns the changed ids.
    POST-HOC (written after a piece of a lift in one development room was kept
    as an appliance after the lift itself became an agent device): ties = list_union pairs ({(a, b): frames in which ONE answered
    thing was tied to both outlines}); a kept build-tag "object" box tied in >= NO_OBJECT_MIN_VIEWS frames to a box dropped as
    role_agent, whose own closed role answers say agent in >= 1 frame, is part of that agent too - unless the crosscheck agreed
    "two" (two separate objects) about that pair. Rule, no number (existing NO_OBJECT_MIN_VIEWS)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
    out = []
    for d in pairs:
        a = d.get("crosscheck") or {}
        if d.get("applied") or not (a.get("agreed") and a.get("pick") == "one"):
            continue
        for x, y in ((d["small"], d["big"]), (d["big"], d["small"])):
            ky, kx = recs[y]["keep"], recs[x]["keep"]
            if ky["state"] == "dropped" and ky["rule"] == "role_agent" and kx["state"] == "kept" and not recs[x].get("part_of_agent"):
                recs[x]["part_of_agent"] = {"id": y, "answers": list(a.get("answers") or []), "frames": list(a.get("views") or [])}
                dec = kx.get("decisions")
                recs[x]["keep"] = W.keep_rule(recs[x], params)
                if dec:
                    recs[x]["keep"]["decisions"] = dec
                out.append(x)
    p = {**W.KEEP_PARAMS, **(params or {})}
    two = {frozenset((d["small"], d["big"])) for d in pairs
           if (d.get("crosscheck") or {}).get("agreed") and (d.get("crosscheck") or {}).get("pick") == "two"}
    for (a0, b0), fr in sorted((ties or {}).items()):
        if len(set(fr)) < p["NO_OBJECT_MIN_VIEWS"] or frozenset((a0, b0)) in two or a0 not in recs or b0 not in recs:
            continue
        for x, y in ((a0, b0), (b0, a0)):
            ky, kx = recs[y]["keep"], recs[x]["keep"]
            if (ky["state"] == "dropped" and ky["rule"] == "role_agent" and kx["state"] == "kept" and not recs[x].get("part_of_agent")
                    and recs[x].get("build_tag") in (None, "object") and (recs[x].get("role_votes") or {}).get("agent", 0) >= 1):
                recs[x]["part_of_agent"] = {"id": y, "answers": [], "frames": sorted({int(f) for f in fr}), "rule": AGENT_TIE_RULE}
                dec = kx.get("decisions")
                recs[x]["keep"] = W.keep_rule(recs[x], params)
                if dec:
                    recs[x]["keep"]["decisions"] = dec
                out.append(x)
    # AGENT_BASE_RULE (POST-HOC, written after one development room: when the body of a patient lift was dropped as
    # role_agent, its wheeled base / mast pieces - answered "machine with broad base", appliance,
    # never agent - stayed props). Signal = where the pieces are, checked on the boxes, not their names: the dropped body's box
    # floats (no other kept box touches its bottom from below) and a kept build-tag "object" box stands UNDER it (more than half
    # of its footprint inside the body's footprint, its top not above the body's bottom + the touching gap, its bottom below the
    # body's bottom) and is named in >= NO_OBJECT_MIN_VIEWS of the body's own frames -> part of that agent. The pieces the list
    # tied to such a piece (one answered thing, >= NO_OBJECT_MIN_VIEWS frames, no agreed "two") follow it only when their own
    # footprint overlaps a role_agent body. A body standing on a table / counter / the floor has an own support (or nothing can
    # be under it) -> nothing changes. Constants reused: DUP_MIN_FP_SHARE (more than half), merge_boxes.DEFAULT_VGAP (touching
    # gap), NO_OBJECT_MIN_VIEWS; no new number. A shared-volume test alone would take unrelated neighbours (a storage box
    # beside a mirror); here a neighbour needs the under-the-floating-body test or a 2-frame list tie AND an
    # overlap with an agent body's footprint.
    out += agent_bases(recs, params, ties, two)
    return out


AGENT_TIE_RULE = ("a kept build-tag 'object' box tied by one answered thing in >= NO_OBJECT_MIN_VIEWS frames to a role_agent "
                  "box, with an agent role answer of its own, is part of that agent (no agreed 'two' crosscheck about the pair)")
AGENT_BASE_RULE = ("a kept build-tag 'object' box UNDER a floating role_agent body (no other kept box touches the body's "
                   "bottom; > DUP_MIN_FP_SHARE of the box's footprint inside the body's; box top <= body bottom + DEFAULT_VGAP; named "
                   "in >= NO_OBJECT_MIN_VIEWS of the body's frames) is part of that agent; a box the list tied to such a piece in "
                   ">= NO_OBJECT_MIN_VIEWS frames (no agreed 'two') whose footprint overlaps a role_agent body follows it")


def agent_bases(recs: dict, params=None, ties: dict | None = None, two: set | None = None) -> list:
    """AGENT_BASE_RULE (see agent_parts). Sets "part_of_agent" (reader: seed_edit/write.keep_rule -> role_agent drop, its value
    carries the rule, the frames and the measured geometry) and recomputes the keep. Returns the changed ids."""
    from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
    p = {**W.KEEP_PARAMS, **(params or {})}
    g, two, ties = float(MB.DEFAULT_VGAP), two or set(), ties or {}

    def fp(n):
        b = recs[n]["box"]
        return footprint({"c": b["center"], "size": b["size"], "yaw": b["yaw"]})

    def zr(n):
        b = recs[n]["box"]
        return float(b["center"][2]) - float(b["size"][2]) / 2, float(b["center"][2]) + float(b["size"][2]) / 2

    def frames(n):
        return {int(f) for f in (recs[n].get("evidence") or {}).get("frames") or []}

    def piece(n):   # a kept prop row not yet tied to an agent
        return (recs[n]["keep"]["state"] == "kept" and not recs[n].get("part_of_agent")
                and recs[n].get("build_tag") in (None, "object"))

    def mark(x, y, part):
        dec = recs[x]["keep"].get("decisions")
        recs[x]["part_of_agent"] = {"id": y, "answers": [], "rule": AGENT_BASE_RULE, **part}
        recs[x]["keep"] = W.keep_rule(recs[x], params)
        if dec:
            recs[x]["keep"]["decisions"] = dec
    boxed = [n for n in sorted(recs) if all(k in (recs[n].get("box") or {}) for k in ("center", "size", "yaw"))]   # placed boxes
    agents = [n for n in boxed if recs[n]["keep"]["state"] == "dropped" and recs[n]["keep"]["rule"] == "role_agent"]
    F = {n: fp(n) for n in boxed}
    out = []
    for y in agents:
        y0 = zr(y)[0]
        under, held = [], []
        for x in boxed:
            if x == y or recs[x]["keep"]["state"] != "kept":
                continue
            inter = poly_area(poly_clip(F[x], F[y]))
            if inter <= 0:
                continue
            x0, x1 = zr(x)
            share = inter / max(poly_area(F[x]), 1e-9)
            shared = sorted(frames(x) & frames(y))
            if (piece(x) and x1 <= y0 + g and x0 < y0 and round(share, 6) >= DUP_MIN_FP_SHARE
                    and len(shared) >= p["NO_OBJECT_MIN_VIEWS"] and frozenset((x, y)) not in two):
                under.append((x, {"frames": shared, "geometry": {"footprint_share_in_body": round(share, 4),
                                                                 "top_below_body_bottom_m": round(y0 - x1, 4)}}))
            elif abs(x1 - y0) <= g:   # another kept box touches the body's bottom: the body has its own support
                held.append(x)
        if not under or held:
            continue
        frontier = []
        for x, part in under:
            mark(x, y, part)
            out.append(x)
            frontier.append(x)
        while frontier:   # the list ties of a piece (one answered thing named both) -> the same agent
            a = frontier.pop(0)
            for (a0, b0), fr in sorted(ties.items()):
                if a not in (a0, b0):
                    continue
                z = b0 if a == a0 else a0
                if (z not in F or not piece(z) or len(set(fr)) < p["NO_OBJECT_MIN_VIEWS"]
                        or frozenset((a, z)) in two):
                    continue
                over = [q for q in agents if poly_area(poly_clip(F[z], F[q])) > 0]
                if not over:
                    continue
                mark(z, y, {"frames": sorted({int(f) for f in fr}), "via": a, "geometry": {"overlaps_agent_bodies": over}})
                out.append(z)
                frontier.append(z)
    return out


DUP_EXIT_INSIDE = 0.9   # exit check: >= 0.9 of the smaller box's own depth points inside the kept box (stage-1 exit)


def g_frames(g: dict) -> list:
    return [int(f) for f in g.get("frames") or []]


def list_names(doc: dict) -> dict:
    """The list file -> the name-step rows run() reads ({v1: {"category", "what", "location", "reason", "observed", "views",
    "keep"}}): category = the build tag; a box enters objects.pkl only when it is kept AND its tag is an LR-A category."""
    out = {}
    for n, r in doc["boxes"].items():
        loc = r["location"]
        out[n] = {"category": r["build_tag"], "what": r["name"] or "", "reason": "",
                  "location": "outside_room" if loc["outside_room"] > loc["in_room"] else ("in_room" if loc["in_room"] else "unsure"),
                  "observed": bool(r["asked"] or r["second_look"]), "call": None, "views": r["evidence"]["frames"],
                  "keep": r["keep"]["state"], "sim_role": r["sim_role"]}
    return out


def list_summary(doc: dict) -> dict:
    """Counts of one list file: kept / dropped, the drop-rule histogram, second looks, listed things without a box."""
    hist, kept, looks = {}, 0, 0
    for r in doc["boxes"].values():
        looks += r["second_look"] is not None
        if r["keep"]["state"] == "kept":
            kept += 1
        else:
            hist[r["keep"]["rule"]] = hist.get(r["keep"]["rule"], 0) + 1
    return {"qc_frames": len(doc["qc_frames"]), "boxes": len(doc["boxes"]), "kept": kept, "dropped": len(doc["boxes"]) - kept,
            "rule_histogram": dict(sorted(hist.items())), "second_looks": looks, "boxless_kinds": len(doc["boxless"])}


# ---- figure: top view v1 boxes vs judged boxes (labelled) ----
def fig(v1: Path, judged: Path, png: Path, ref: Path | None = None, ref_label: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    man1 = json.loads((v1 / "manifest.json").read_text())
    R = json.loads(Path(man1["sources"]["openings"]).read_text())
    walls = R["walls"]
    cb = json.loads((v1 / "category_map.json").read_text())["boxes"]
    v1b = {n: {"c": b["c"], "size": b["size"], "yaw": b["yaw"]} for n, b in cb.items()}

    def boxes_of(d):
        return {n: {"c": b["center"], "size": b["size"], "yaw": b["yaw"]} for n, b in
                seed_boxes(pickle.load(open(d / "objects.pkl", "rb"))).items()}
    panels = [("v1: %d detector boxes (Object<k>, no names)" % len(v1b), v1b, True, v1)]
    if ref is not None:
        rb = boxes_of(ref)
        panels.append((f"{ref_label or ref.name}: {len(rb)} objects", rb, False, ref))
    jb = boxes_of(judged)
    panels.append((f"this driver ({judged.name}): {len(jb)} objects", jb, False, judged))
    cols = {"Table": "tab:orange", "Chair": "tab:blue", "Storage": "tab:green", "Television": "tab:red", "Sofa": "tab:purple",
            "Bed": "tab:brown", "Refrigerator": "tab:cyan", "Sink": "tab:olive", "Oven": "tab:pink", "Stove": "tab:pink",
            "Toilet": "tab:gray", "Bathtub": "tab:gray"}
    xy = np.array([w["a"] for w in walls] + [w["b"] for w in walls])
    pad = 0.4
    W = (xy[:, 0].max() - xy[:, 0].min() + 2 * pad)
    H = (xy[:, 1].max() - xy[:, 1].min() + 2 * pad)
    s = 9.0 / max(W, H)
    fig_, axs = plt.subplots(1, len(panels), figsize=(len(panels) * W * s + 1, H * s + 1.2))
    axs = np.atleast_1d(axs)
    from litereality_agent.room_ops.compile.pack_assets import opening_target
    for ax, (title, bx, grey, d) in zip(axs, panels):
        for w in walls:
            ax.plot([w["a"][0], w["b"][0]], [w["a"][1], w["b"][1]], "k-", lw=2.5)
        for rec in pickle.load(open(d / "wall_holes.pkl", "rb")).values():   # openings: Door blue, Window cyan (LR-A names)
            for hn, typ, pts in (zip(rec["name"], rec["type"], rec["bbox_points"]) if rec else []):
                ob = JU.opening_box(pts)
                t = math.radians(ob["yaw"])
                e = np.array([math.cos(t), math.sin(t)]) * ob["size"][0] / 2
                c = np.asarray(ob["center"][:2])
                col = "tab:blue" if typ == "Door" else "c"
                ax.plot([c[0] - e[0], c[0] + e[0]], [c[1] - e[1], c[1] + e[1]], "-", color=col, lw=6, alpha=0.7)
                ax.text(c[0], c[1], opening_target(hn), fontsize=6, color=col, ha="center", va="bottom")
        for n, b in sorted(bx.items(), key=lambda kv: -kv[1]["size"][0] * kv[1]["size"][1]):
            F = footprint(b)
            col = "0.45" if grey else cols.get(prefix(n), "k")
            ax.add_patch(patches.Polygon(F, closed=True, fill=True, fc=col, alpha=0.18, ec=col, lw=1.4))
            ax.text(b["c"][0], b["c"][1], n.replace("Object", "O") if grey else n, fontsize=6 if grey else 7.5, ha="center",
                    va="center", color="k" if grey else col, weight="bold")
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
        ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
        ax.set_xlabel("x (m)")
    fig_.suptitle(f"{man1['scene']} top view: RGB-D v1 boxes -> input prep (names, openings, dedup, floor, desks, judge); "
                  "colour = LR-A category", fontsize=11)
    fig_.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig_.savefig(png, dpi=130)
    print(png)


def check_backend():
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import codex_call as CC
    if A.provider() != "codex":
        raise SystemExit(f"provider {A.provider()!r}: this driver runs on Codex only; set "
                         "LR_SEED_ASK_PROVIDER=codex")
    for g, want in WANT.items():
        if CC.model_effort(g) != want:
            print(f"note: codex group {g} runs on {CC.model_effort(g)}; the pipeline was developed with {want}", flush=True)
    CC.codex_env()   # raises without a valid pipeline Codex home ($LR_CODEX_HOME)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("v1", type=Path)
    r.add_argument("scan_a", type=Path)
    r.add_argument("work", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--cap", type=int, default=20)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--mock", type=Path)
    r.add_argument("--names-recheck", type=Path, help="earlier work dir (same v1 boxes): keep its name answers, re-ask only "
                   "those NAME_RECHECK_FROM")
    r.add_argument("--names-recheck-rule", choices=sorted(RECHECK_RULES), default="name_set_1030",
                   help="which earlier answers --names-recheck asks again (default: name_set_1030)")
    r.add_argument("--names-reask", help="comma-separated v1 box names asked the name question again")
    r.add_argument("--answer-pool", type=Path, action="append", help="earlier work dir(s), preferred first: an item whose content "
                   "(v1 boxes, geometry) equals an item answered there is not asked again")
    r.add_argument("--seed-calls", type=Path, help="earlier work dir of the same scene: finished calls with identical prompt + "
                   "photo frames are copied (0 calls); its spent calls count against --cap")
    r.add_argument("--inventory-list", action="store_true", help="names from the per-frame list question "
                   "(open names, sim_role, closed drop rules; writes inventory_list.json). Default off = the closed-list "
                   "name question")
    r.add_argument("--replay", type=Path, help="work dir with stored list answers: a (frame, prompt hash) not found there "
                   "stops the run, nothing is asked for the list")
    li = sub.add_parser("list", help="the list question alone -> <work>/inventory_list.json")
    li.add_argument("v1", type=Path)
    li.add_argument("scan_a", type=Path)
    li.add_argument("work", type=Path)
    li.add_argument("--cap", type=int, default=20)
    li.add_argument("--workers", type=int, default=3)
    li.add_argument("--mock", type=Path)
    li.add_argument("--replay", type=Path)
    fr = sub.add_parser("frame_refs", help="add frame_refs to a STORED inventory_list.json (0 calls) -> out")
    fr.add_argument("v1", type=Path)
    fr.add_argument("scan_a", type=Path)
    fr.add_argument("list_json", type=Path)
    fr.add_argument("out", type=Path)
    f = sub.add_parser("fig")
    f.add_argument("v1", type=Path)
    f.add_argument("judged", type=Path)
    f.add_argument("png", type=Path)
    f.add_argument("--ref", type=Path)
    f.add_argument("--ref-label")
    a = ap.parse_args(argv)
    if a.cmd == "fig":
        fig(a.v1, a.judged, a.png, a.ref, a.ref_label)
        return 0
    if a.cmd == "frame_refs":   # the stored list + frame_refs, written to a NEW file (0 calls)
        if a.out.exists():
            raise SystemExit(f"exists, not overwriting: {a.out}")
        doc = json.loads(a.list_json.read_text())
        a.out.parent.mkdir(parents=True, exist_ok=True)
        pr = Prep(a.v1.resolve(), a.scan_a.resolve(), a.out.parent.resolve(), 0, 1, None)
        doc["frame_refs"] = pr.frame_refs([n for n in pr.v1_order if n in (doc.get("boxes") or {})] or None)
        a.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=jd))
        print(json.dumps({"out": str(a.out), "boxes": len(doc["frame_refs"]["boxes"]),
                          "masked_boxes": sum(1 for b in doc["frame_refs"]["boxes"].values() if b["instances"])}))
        return 0
    mock =json.loads(a.mock.read_text()) if a.mock else None
    replay = a.replay.resolve() if a.replay else None
    if a.cmd == "list":
        if (a.work / "inventory_list.json").exists():
            raise SystemExit(f"exists, not overwriting: {a.work / 'inventory_list.json'}")
        if mock is None and replay is None:   # replay = stored answers only: nothing is asked
            check_backend()
        a.work.mkdir(parents=True, exist_ok=True)
        Prep(a.v1.resolve(), a.scan_a.resolve(), a.work.resolve(), a.cap, a.workers, mock, inventory_list=True,
             replay=replay).list_only()
        return 0
    if a.out.exists():
        raise SystemExit(f"exists, not overwriting: {a.out}")
    if mock is None:
        check_backend()
    a.work.mkdir(parents=True, exist_ok=True)
    Prep(a.v1.resolve(), a.scan_a.resolve(), a.work.resolve(), a.cap, a.workers, mock,
         a.seed_calls.resolve() if a.seed_calls else None,
         a.names_recheck.resolve() if a.names_recheck else None,
         [x.resolve() for x in a.answer_pool or []], a.names_reask.split(",") if a.names_reask else None,
         a.names_recheck_rule, inventory_list=a.inventory_list, replay=replay).run(a.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
