"""seed_edit run_all: ONE entry, scene_data + frame-A scan copy -> seed_edits.json (a JSON list of edits that
write.apply_seed_edits / write.run_for_scan(edits_path=...) consume).

Hook (the LR_SEED_EDIT block of scene_init/flow.py -> flow_hook below):
    seed_write.run_for_scan(scan, raw, edits_path=run_all(config.scene_data_dir(scan), raw)["edits_path"])
    + stage1/stage_snapshots.py of the run tree (seed stage; that tool is not part of this release) into <scene_data>/seed_edit/.

What is measured (depth, frame-A copy only, no model) and who decides (the depth desk chain "legacy_depth" — desk extent fit,
empty-desk-top desk add, desk height; category Table — decides by itself;
weak leftover candidates, names and split counts are the VLM's):
  resize  seed tables: surfaces.extent_fit (legacy two-sided tabletop extent) + legacy height = measured top above
          the floor. A quantity. decision_source "legacy_depth" (default) applies every box;
          "vlm" routes a fit that newly overlaps another seed box or a table in a touching desk group (L-shaped or
          straight) to the VLM (blue outline). See DECISION_SOURCES.
  add     surfaces.add_candidates (legacy empty-desk-top regions + legacy table-add box chain), ALL survivors of the
          legacy noise rule, in rank order. "legacy_depth" (default): a candidate whose chain runs to its end
          (surfaces.chain_incomplete is None: donor, row gap closed at both ends, measured height) is a Table add with
          the legacy desk box, and is inserted before the next candidate's chain is re-run (legacy order, RA plan_reuse);
          every other candidate (weak leftover) -> grouped VLM check (<= ask.GROUP_K per call, 2-3 photos), category
          Table; its box = the legacy desk box when the chain gives one, else the region box (both recorded).
          a negative legacy outcome (surfaces.legacy_drop: re-detection / no free row slot / held) is a
          completed legacy decision (no_edit, legacy_depth), never a leftover; VLM yeses are reconciled in rank order
          (chain re-run against every add accepted before, legacy_drop -> no_edit), so one desk is added once.
          A yes whose region continues a face of a table as written (surfaces.extend_of: within
          merge_boxes.DEFAULT_VGAP, inside the face span) extends that table instead (decision "extend", no new Table).
          "vlm": every candidate goes to the VLM check (the reconcile drops only
          outcomes against an add accepted in the same run).
  split   seed boxes of a split category (SPLIT_CATS) without merge keys: one VLM call
          gives the count + one photo mark + one category per unit; cells.py lifts the marks with depth and cuts
          between them, one axis at a time; a child keeps the parent's name only if the VLM gives its category.
          Table, Storage, Washerdryer (SPLIT_CATS); Table parents are cut at depth seams (cells.seam_cuts: gap /
          height step; seamless units by cells_from_lifts, else undecided); a resized box is split as its resize box and the split
          replaces the resize edit (size legacy_depth + count vlm both recorded).
  wall attachments (legacy whiteboard add): observed-only row; owned by the author stage and not in
          write.py's closed category list.
Every candidate gets a row in decisions.jsonl (rule / VLM / mock / unobserved / removed by the legacy noise rule).
Outputs in out_dir (default <scene_data>/seed_edit/; never overwritten — an existing seed_edits.json is reused):
measurements.json, decisions.jsonl, seed_edits.json, vlm/call_NN_*/ (prompt, photos, raw reply).
"""
from __future__ import annotations

import json
import math
import pickle
import re
import time
from pathlib import Path

import numpy as np

from . import ask
from . import correct as CO
from . import support as SP
from . import surfaces as S
from . import write as W

SPLIT_NAMES = tuple(p.lower() for p in W.SPLIT_PREFIXES)  # names offered to the VLM for split units (closed list)
# Split candidates = the categories whose boxes are merged by mistake most often; Chair out (chair clustering, no merge errors).
# Same path for all: VLM counts, depth cuts; no new threshold. COST-RELEVANT: one split
# VLM call per observed non-merge seed box.
SPLIT_CATS = ("table", "storage", "washerdryer")
EPS_M3 = 1e-6                   # numeric: "newly overlaps" = overlap volume grows by more than this
# Who decides, per edit kind; recorded as `decision_source` on every edit and pkl seed_edit tag.
#   resize (desk extent + height, category Table) "legacy_depth" = apply every measured box (all
#          measured tops; a quantity), routing reasons recorded only; "vlm" = boxes with a new overlap / touching desk
#          group go to the grouped VLM check.
#   split: "vlm" only (the count stays with the VLM; depth gives the cut positions, cells.py).
#   add: "legacy_depth" (default) = a completed legacy desk chain
#          adds the Table, no VLM; leftovers (chain incomplete) go to the VLM. "vlm" = all to the VLM.
DECISION_SOURCES = {"resize": ("legacy_depth", "vlm"), "add": ("legacy_depth", "vlm"), "split": ("vlm",)}
DEFAULT_DECISION = {"resize": "legacy_depth", "add": "legacy_depth", "split": "vlm"}
MOCK_ENV = "LR_SEED_EDIT_MOCK"   # tests only: JSON mock answers for flow_hook (no Claude process); recorded as mock
# "1" = the add chain reads the seed
# boxes WITH this run's resize edits (see run_all "# add"); "0" / unset = legacy order (adds before sizes).
ADD_AFTER_RESIZE_ENV = "LR_SEED_ADD_AFTER_RESIZE"


def add_after_resize_on() -> bool:
    import os
    v = os.environ.get(ADD_AFTER_RESIZE_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${ADD_AFTER_RESIZE_ENV}={v!r} not in ('0', '1')")
    return v == "1"


# "1" = the legacy size step (3) is ported (surfaces.s3_neighbour_copy):
# a top whose own measurement abstains copies depth + height from a touching measured same-category top — seed tables in the
# resize pass, desk adds in desk_chain. "0" / unset = not ported. Decision owner unchanged (legacy_depth).
S3_NEIGHBOUR_ENV = "LR_SEED_S3_NEIGHBOUR"


def s3_neighbour_on() -> bool:
    import os
    v = os.environ.get(S3_NEIGHBOUR_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${S3_NEIGHBOUR_ENV}={v!r} not in ('0', '1')")
    return v == "1"


# ---- footprint geometry (routing only) ----
def _poly(box: dict, grow: float = 0.0) -> np.ndarray:
    b = {**box, "size": [box["size"][0] + 2 * grow, box["size"][1] + 2 * grow, box["size"][2]]}
    return ask.corners(b)[:4, :2]


def _clip(subj: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman, both convex; orientation-independent."""
    def side(a, b, p, sgn):
        return sgn * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= 0
    sgn = 1.0 if _signed_area(clip) >= 0 else -1.0
    out = list(subj)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if side(a, b, q, sgn):
                if not side(a, b, p, sgn):
                    out.append(_inter(p, q, a, b))
                out.append(q)
            elif side(a, b, p, sgn):
                out.append(_inter(p, q, a, b))
        if not out:
            return np.zeros((0, 2))
    return np.array(out)


def _inter(p, q, a, b):
    d1, d2 = np.subtract(q, p), np.subtract(b, a)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den if abs(den) > 1e-12 else 0.0
    return np.asarray(p) + t * d1


def _signed_area(P) -> float:
    P = np.asarray(P)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])) if len(P) >= 3 else 0.0


def overlap_vol(a: dict, b: dict) -> float:
    zo = min(a["center"][2] + a["size"][2] / 2, b["center"][2] + b["size"][2] / 2) - \
        max(a["center"][2] - a["size"][2] / 2, b["center"][2] - b["size"][2] / 2)
    if zo <= 0:
        return 0.0
    return abs(_signed_area(_clip(_poly(a), _poly(b)))) * zo


def touching(a: dict, b: dict, tol: float = S.STRIP_ROW_M) -> bool:
    return abs(_signed_area(_clip(_poly(a, tol), _poly(b, tol)))) > 0


def _yaw_diff(a: float, b: float) -> float:
    d = abs((float(a) - float(b)) % 180.0)
    return min(d, 180.0 - d)


def resize_plan(name: str, fit: dict, boxes: dict, floor_z: float) -> dict | None:
    """Legacy S3 box for one seed table: xy = extent proposal (or kept), height = measured top above the floor.
    -> {box, before, route: None | reasons}. None when nothing is measured or nothing changes."""
    o = boxes[name]
    h = fit.get("z_top_rel_floor")
    if fit.get("abstain") or h is None:
        return None
    xy = fit["proposal"]["box"] if fit.get("proposal") else {"center": list(o["center"]), "size": list(o["size"]), "yaw": o["yaw"]}
    box = {"center": [float(xy["center"][0]), float(xy["center"][1]), round(floor_z + float(h) / 2, 4)],
           "size": [float(xy["size"][0]), float(xy["size"][1]), round(float(h), 4)], "yaw": float(xy["yaw"])}
    return _box_plan(name, box, boxes, "tabletop2 extent" if fit.get("proposal") else "kept", float(h))


def _box_plan(name: str, box: dict, boxes: dict, xy_source: str, h: float) -> dict | None:
    """resize_plan's tail (shared with the S3 neighbour copy): None when the box equals the
    seed box; else {box, before, route, xy_source, height_rel_floor, crossings, group}."""
    o = boxes[name]
    before = {"center": [float(v) for v in o["center"]], "size": [float(v) for v in o["size"]], "yaw": float(o["yaw"])}
    if max(abs(a - b) for a, b in zip(box["center"] + box["size"], before["center"] + before["size"])) <= S.FS_TOL_M:
        return None
    cross = [m for m, b in boxes.items() if m != name and overlap_vol(box, b) > overlap_vol(before, b) + EPS_M3]
    group = [m for m, b in boxes.items() if m != name and S.is_top_surface(b) and touching(before, b)]
    route = []
    if cross:
        route.append(f"fitted box newly overlaps {cross}")
    if group:
        shape = "L-shaped" if any(_yaw_diff(o["yaw"], boxes[m]["yaw"]) > 45 for m in group) else "straight"
        route.append(f"in a touching desk group with {group} ({shape})")
    return {"box": box, "before": before, "route": route or None,
            "xy_source": xy_source, "height_rel_floor": h,
            "crossings": cross, "group": group}


def child_prefix(cat, parent_name: str, parent_cat: str) -> str | None:
    """A split child's name prefix from the VLM's category for its unit: the parent's prefix when the VLM gives the
    parent's category, the closed-list prefix (write.SPLIT_PREFIXES) when it gives one of those, else the VLM's name as
    CamelCase letters (readers derive the category from the name as for any RoomPlan name: adapter._category = lower
    case; build_room / pack_assets 'object' when no prefix matches, as for Washerdryer). None when it has no letters."""
    words = re.findall(r"[a-z]+", str(cat or "").lower())
    w = "".join(words)
    if not w:
        return None
    if w == re.sub(r"[^a-z]", "", str(parent_cat).lower()):
        return W._prefix(parent_name)
    return {p.lower(): p for p in W.SPLIT_PREFIXES}.get(w) or "".join(t.capitalize() for t in words)


# ---- mock answers (tests) ----
def _mock_group(mock: dict, items: list[dict]):
    def answer(_maps):
        return {"items": {it["label"]: {"answer": (mock.get("items") or {}).get(it["id"], "unsure"), "why": "mock"}
                          for it in items}}
    return answer


def _mock_split(mock: dict, name: str, parent: dict, scan, frame: int, pieces: int = 1):
    # pieces = the unit's own pieces (1 = one box; a $LR_SEED_CORRECT group = its members). No recorded
    # answer -> count = pieces = no edit.
    if pieces > 1 and name not in (mock.get("split") or {}):
        cats0 = [parent.get("category", "")] * pieces
        return lambda maps: {"count": pieces, "units": [], "categories": cats0, "why": "mock default (no recorded answer): pieces kept"}
    if pieces > 1 and _group_count(((mock.get("split") or {}).get(name) or {}).get("count")) < 2:   # recorded "unsure" / 0 / 1
        sp = mock["split"][name]
        return lambda maps: {"count": sp.get("count"), "units": sp.get("units", []), "categories": sp.get("categories") or [],
                             "why": "mock (recorded answer replayed)"}
    spec = (mock.get("split") or {}).get(name) or {"count": 1, "units_local": []}
    # "categories" (one per unit; default = the parent's category for every unit); "units" = photo-1 fractions
    # given directly (replay of a recorded reply) instead of units_local.
    cats = spec.get("categories") or [parent.get("category", "")] * int(spec["count"])

    def answer(maps):
        if int(spec["count"]) < 2 and not spec.get("units_local"):   # default "one unit" needs no camera
            return {"count": spec["count"], "units": spec.get("units", []), "categories": cats, "why": "mock (one unit)"}
        if "units" in spec:
            return {"count": spec["count"], "units": spec["units"], "categories": cats, "why": "mock (recorded units replayed)"}
        m = maps[0]
        cam = ask.rgb_cam(scan, frame)
        y = math.radians(float(parent["yaw"])); u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
        z0 = float(parent["center"][2]) - float(parent["size"][2]) / 2
        units = []
        for lx, ly, lz, w, h in spec.get("units_local", []):   # the unit's front rectangle (plane ly), projected
            pts = []
            for dx, dz in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
                xy = np.asarray(parent["center"][:2], float) + (lx + dx) * u + ly * v
                pts.append([xy[0], xy[1], z0 + lz + dz])
            uv, _ = ask.project(cam, np.array(pts))
            d = np.array([ask.to_display(p_, m) for p_ in uv]) / np.array(m["size"])
            units.append([float(d[:, 0].min()), float(d[:, 1].min()), float(d[:, 0].max()), float(d[:, 1].max())])
        return {"count": spec["count"], "units": units, "categories": cats, "why": "mock (units_local front rectangles projected)"}
    return answer


def _group_count(v) -> int:
    """A group's count answer -> int; missing / "unsure" / not a whole number -> 0 (= no edit, pieces kept)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0
    return int(f) if f == int(f) and f >= 0 else 0


def _check_reuse(out: Path, sd: Path, objects_pkl=None) -> None:
    """An existing seed_edits.json is reused only when it was made from the same pre-seed objects:
    measurements.json sources.objects_sha256 (the objects run_all read) == sha256 of the current pre-seed objects = objects_pkl
    if given, else objects.pkl while it carries no seed edit, else objects.pre_seed.pkl (write.run_for_scan's pre_sha rule).
    No record or another sha -> ValueError (never edits of other objects applied silently)."""
    from .evidence import sha256_file
    mp = out / "measurements.json"
    if not mp.is_file():
        raise ValueError(f"{out / 'seed_edits.json'} exists without {mp.name}: cannot check which objects it was made from")
    want = (json.loads(mp.read_text()).get("sources") or {}).get("objects_sha256")
    if objects_pkl:
        cur = Path(objects_pkl)
    else:
        cur = sd / "objects.pkl"
        if any("provenance" in e for e in pickle.load(open(cur, "rb"))):
            cur = sd / "objects.pre_seed.pkl"
    got = sha256_file(cur)
    if want != got:
        raise ValueError(f"{out / 'seed_edits.json'} was made from objects sha256 {str(want)[:12]}, the current pre-seed objects "
                         f"{cur.name} are {got[:12]}: not reused (remove {out} to decide again)")


# ---- main entry ----
def run_all(scene_data_dir, scan_a_dir, out_dir=None, *, mock: dict | None = None, objects_pkl=None,
            decision_source: dict | None = None, log=print, audit: str = "0", audit_e=None) -> dict:
    """scene_data_dir = LR-A scene_data/<scan> (objects.pkl post-merge pre-layout, walls/floor pkls); scan_a_dir = the
    frame-A copy (surfaces.frames_a checks it). mock = {"items": {item_id: yes|no|unsure}, "split": {name: {count,
    units_local}}} answers instead of Claude (no process is started).
    audit / audit_e (settings LR_AUDIT / LR_AUDIT_E, flow_hook passes them): "0" = not called;
    "shadow" / "1" = audit_hook.py after the legacy Table chain (see there; mock may add {"names": ..., "names_default": ...})."""
    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.scene_init.layout.adapter import shell_from_scene_data

    from .cells import cells_from_lifts, fit_cells, lift_mark, seam_cuts
    from .evidence import seed_boxes, sha256_file

    ds = {**DEFAULT_DECISION, **(decision_source or {})}
    for kind, src in ds.items():
        if src not in DECISION_SOURCES.get(kind, ()):
            raise ValueError(f"decision_source {kind}={src!r} not available (allowed {DECISION_SOURCES.get(kind)})")
    sd = Path(scene_data_dir)
    out = Path(out_dir) if out_dir else sd / "seed_edit"
    ep = out / "seed_edits.json"
    if ep.is_file():   # resume by artifact presence: never recompute / re-ask
        _check_reuse(out, sd, objects_pkl)  # only edits made from these same pre-seed objects
        log(f"  [seed-edit] reusing {ep}")
        return {"edits_path": ep, "edits": json.loads(ep.read_text()), "reused": True}
    out.mkdir(parents=True, exist_ok=True)
    pkl = Path(objects_pkl) if objects_pkl else (sd / "objects.pre_seed.pkl" if (sd / "objects.pre_seed.pkl").is_file()
                                                  else sd / "objects.pkl")
    entries = pickle.load(open(pkl, "rb"))
    if any("provenance" in e for e in entries):
        raise ValueError(f"{pkl} already carries seed edits; run_all needs the pre-seed objects")
    by_name = {e.get("object_type"): e for e in entries}
    ids = S.frames_a(scan_a_dir)
    scan = Scan(str(scan_a_dir))
    shell = shell_from_scene_data(sd)
    fz = float(shell["floor_z"])
    boxes = seed_boxes(entries)
    t0 = time.time()
    P, N, frames = S.fuse(scan, ids, log=log)
    rows, edits, items = [], [], []

    # resize
    fits = {n: S.extent_fit(P, N, n, boxes, fz, frames) for n, o in boxes.items() if S.is_top_surface(o)}
    plans = {}
    # ($LR_SEED_S3_NEIGHBOUR=1, default off): legacy S3 order — measured tops planned first, then each
    # unmeasured top copies from a touching measured one on the seed (pre-S3) boxes. s3 = the same inputs for
    # the desk chain (accepted desks join `measured` / `plan` when their own height was measured, see rerun).
    s3, nb_plans = None, {}
    if s3_neighbour_on():
        ok = S.s3_measured(fits)
        s3 = {"measured": ok, "plan": {m: (resize_plan(m, fits[m], boxes, fz) or {}).get("box") or boxes[m] for m in ok}}
        for n in sorted(fits):
            c = None if n in ok else S.s3_neighbour_copy(n, boxes[n], boxes, ok, s3["plan"], fz)
            pl = _box_plan(n, c["box"], boxes, f"neighbour {c['src']}", c["height_rel_floor"]) if c else None
            if pl:
                nb_plans[n] = {**pl, "s3_neighbour": {k: c[k] for k in ("src", "candidates")}}
    for n, f in sorted(fits.items()):
        pl = resize_plan(n, f, boxes, fz) or nb_plans.get(n)
        if pl is None:
            rows.append({"item": f"resize:{n}", "kind": "resize", "decision": "no_edit", "by": "rule",
                         "why": f.get("abstain") or f.get("error") or "measured box equals the seed box (xy and height)"})
            continue
        plans[n] = pl
        if pl["route"] and ds["resize"] == "vlm":
            items.append({"id": f"resize:{n}", "kind": "resize", "box": pl["box"], "name": n})
        else:
            why = ("legacy: every measured top is applied (MSt s3_sizes)" + (f"; vlm mode would route: {pl['route']}" if pl["route"] else "")
                   if ds["resize"] == "legacy_depth" else "rule: quantity (no new overlap, no touching desk group)")
            if pl.get("s3_neighbour"):  # only with $LR_SEED_S3_NEIGHBOUR=1
                why = (f"legacy: unmeasured top ({f.get('abstain') or f.get('error')}), S3 neighbour copy: depth + height from "
                       f"touching measured {pl['s3_neighbour']['src']} (MSt s3_sizes:144-154)"
                       + (f"; vlm mode would route: {pl['route']}" if pl["route"] and ds["resize"] == "legacy_depth" else ""))
            edits.append(_resize_edit(n, pl, f, why, None, ds["resize"]))
            rows.append({"item": f"resize:{n}", "kind": "resize", "decision": "edit", "by": ds["resize"], "why": why})

    # add
    # ($LR_SEED_ADD_AFTER_RESIZE=1, default off): the desk chain (row donor width / height / row line, row gap,
    # extent_fit, legacy_drop) reads the seed boxes with the resize edits above applied; the region split keeps the seed boxes
    # (candidate set and ADD names unchanged). The legacy order runs the adds before the
    # sizes, so reuse_box copies the donor's PRE-resize depth / height / row line; the size step then re-measures
    # the add, and when that abstains its neighbour copy needs touching boxes, which a row-filled add never is
    # (PUSH_EPS inset -> -0.0005). No new constant, no name.
    add_boxes = dict(boxes)
    if add_after_resize_on():
        for e in edits:
            if e["op"] == "seed_resize":
                add_boxes[e["target"]] = {**boxes[e["target"]], **{k: e["box"][k] for k in ("center", "size", "yaw")}}
    band = S.desk_band(fits, fz)
    adds, info = ([], {"abstain": "no seed table top measured"})
    if band:
        adds, info, _ = S.add_candidates(P, N, boxes, fz, band, frames, chain_boxes=add_boxes,
                                         **({"s3": s3} if s3 is not None else {}),
                                         **({"tops": S.desk_band_tops(fits, fz)} if S.desk_tops_on() else {}))
    for rec in info.get("candidates_08") or []:
        if rec.get("removed_by"):
            rows.append({"item": f"add08:{rec['name08']}", "kind": "add", "decision": "removed_by_rule",
                         "by": "legacy noise rule (keep rule)", "why": rec["removed_by"],
                         "evidence": {k: rec.get(k) for k in ("center_xy", "footprint_m", "n_voxels", "max_nf")}})
    for rec in info.get("desk_patch_removed") or []:  # $LR_SEED_DESK_PATCH, surfaces.desk_patch_check: recorded, not silent
        rows.append({"item": f"add:{rec['name']}", "kind": "add", "decision": "removed_by_rule",
                     "by": f"desk patch rule ({S.DESK_PATCH_ENV}, {rec['desk_patch']['rule']})", "why": rec["desk_patch"]["why"],
                     "evidence": rec})
    add_box = {}
    chain_boxes = dict(add_boxes)  # legacy order — each accepted desk is in the box list before the next chain runs
    accepted, legacy_acc = [], []  # accepted = every add accepted so far (legacy_depth first, then VLM, rank order)
    ran_with = {}  # candidate -> the accepted list its chain last ran against (none = seed boxes only)
    acc_h = {}  # $LR_SEED_S3_NEIGHBOUR: accepted desk -> its own measured top height
    order_note = {"chain_order": "add after resize (LR_SEED_ADD_AFTER_RESIZE=1)"} if add_after_resize_on() else {}

    def s3_kw():  # S3 inputs for the chain = measured seed tops + accepted desks measured by their own extent_fit
        if s3 is None:
            return {}
        return {"s3": {"measured": {**s3["measured"], **acc_h}, "plan": {**s3["plan"], **{n: chain_boxes[n] for n in acc_h}}}}

    def measured_desk(ca, src):  # record an accepted desk whose height its own extent_fit measured
        if s3 is not None and src == "legacy desk box" and ca.get("desk_height_from") == S.HEIGHT_MEASURED:
            acc_h[ca["name"]] = float(ca["extent_fit"]["z_top_rel_floor"])

    def rerun(a):   # the chain against seed boxes + desks accepted so far (add_candidates ran it against seed boxes)
        if ran_with.get(a["name"], []) == accepted:
            return
        a.setdefault("chain_seed_only", {k: a[k] for k in ("desk_box", "desk_height_from", "legacy_add", "extent_fit")})
        a.pop("s3_neighbour", None)  # only the latest chain's copy (key present only with $LR_SEED_S3_NEIGHBOUR=1)
        a.update(S.desk_chain(P, N, chain_boxes, fz, frames, a["name"], a["region"]["aabb_centre"],
                              a["region"]["aabb_size"], **s3_kw()), chain_rerun_after=list(accepted))
        ran_with[a["name"]] = list(accepted)

    for a in adds:   # rank order (support_x_area)
        if ds["add"] == "legacy_depth":
            rerun(a)
            # a negative legacy outcome (re-detection / no free slot / held) is a completed legacy decision, not a
            # leftover: recorded as no_edit by legacy_depth (sent to the VLM as "incomplete", the same L desk was added 4 times).
            drop = S.legacy_drop(a, chain_boxes, shell)
            a["legacy_drop"] = drop
            if drop:  # drop["by"] = layout_check for surfaces.legacy_drop's layout_clash rule (not a legacy outcome)
                rows.append({"item": f"add:{a['name']}", "kind": "add", "decision": "no_edit", "by": drop.get("by", "legacy_depth"),
                             "why": drop["why"], "legacy_drop": drop})
                continue
            why_not = S.chain_incomplete(a)
            a["chain_incomplete"] = why_not
            if why_not is None:
                gap = a["legacy_add"]["row"]["gap_interval"]
                why = (f"legacy depth desk chain complete: row gap {gap['start_from']}..{gap['end_from']} "
                       f"({gap['length']} m), donor {a['legacy_add'].get('size_from')}, height {a['desk_height_from']}")
                box = {k: a["desk_box"][k] for k in ("center", "size", "yaw")}
                edits.append({"op": "seed_add", "candidate_id": f"add:{a['name']}", "category": "Table", "provenance": "seed_add",
                              "box": box, "decided_by": "legacy_depth", "decision_source": "legacy_depth",
                              "evidence": {**_add_evidence(a, "legacy desk box"),
                                           **({"chain_order": "legacy_depth, " + order_note["chain_order"]} if order_note else {})}})
                rows.append({"item": f"add:{a['name']}", "kind": "add", "decision": "edit", "by": "legacy_depth", "why": why})
                chain_boxes[a["name"]] = {**box, "category": "table"}
                measured_desk(a, "legacy desk box")
                accepted.append(a["name"]); legacy_acc.append(a["name"])
                continue
        box = a.get("desk_box") or a["region_box"]
        add_box[a["name"]] = (box, "legacy desk box" if a.get("desk_box") else "region box")
        items.append({"id": f"add:{a['name']}", "kind": "add", "box": {k: box[k] for k in ("center", "size", "yaw")}, "name": a["name"],
                      **({"leftover_why": a["chain_incomplete"]} if ds["add"] == "legacy_depth" else {})})

    # LR_AUDIT (audit_hook.py): the scan-evidence audit on the post-merge prior + the legacy Table chain's edits so far
    # (L boxes pinned: the legacy chain keeps deciding desks). "0" = not called.
    aud = None
    if audit != "0":
        from . import audit_hook as AH
        aud = AH.run(scan_a_dir, sd, entries, [e for e in edits if e.get("decision_source") == "legacy_depth"], out / "audit",
                     audit, audit_e, pkl, log=log)

    # grouped VLM check (weak leftover adds + routed resizes). Grey outlines = the list after the legacy_depth decisions
    # (resized tables, accepted desks), so the VLM judges a leftover against what the pipeline already has.
    shown = dict(boxes)
    for e in edits:
        if e["decision_source"] == "legacy_depth":
            nm = e["target"] if e["op"] == "seed_resize" else e["candidate_id"]
            shown[nm] = {**e["box"], "category": "table"}
    scores = {it["id"]: ask.view_scores(it["box"], ids, frames) for it in items}
    groups, unobserved = ask.plan_groups(items, scores)
    from . import evp as EV
    from . import vote as VO
    evp_on = EV.on()  # $LR_EVP=1 (evp.py): evidence -> vote -> tie-agent; implies the per-view vote below
    if evp_on and aud is None:
        raise ValueError(f"${EV.ENV}=1 needs the audit (LR_AUDIT=1 or shadow): E is the audit's halves")
    vote_on = VO.on() or evp_on  # $LR_SEED_VOTE=1 (vote.py): per-item fixed views + per-view vote replace the shared rounds below
    if vote_on and CO.on():  # never mixed silently (a majority vote is no owner of code-decided values)
        raise ValueError(f"${CO.ENV}=1 decides split counts by one candidate question (run._split_choice); "
                         f"${VO.ENV} / ${EV.ENV} per-view votes are not combined with it: unset them")
    if vote_on:
        groups, unobserved = [], []
    by_id = {it["id"]: it for it in items}
    for iid in unobserved:
        rows.append({"item": iid, "kind": by_id[iid]["kind"], "decision": "undecided", "by": "unobserved",
                     "why": f"no frame-A view sees >= {ask.VIS_FRAC:.2f} of the box"})
    n_calls = 0
    vlm_yes = {}  # VLM-accepted adds, reconciled below (one group call asks per candidate, ask.group_prompt)
    for g in groups:
        n_calls += 1
        its = [dict(by_id[i], label=str(k + 1)) for k, i in enumerate(g["items"])]
        imgs = [ask.render(scan, f, shown, [(it["label"], it["box"], it["kind"]) for it in its]) for f in g["views"]]
        cdir = out / "vlm" / f"call_{n_calls:02d}_group"
        r = ask.ask(cdir, imgs, ask.group_prompt(its, len(imgs)), mock=mock,
                    mock_answer=_mock_group(mock, its) if mock is not None else None)
        ans = (r["parsed"].get("items") or {})
        for it in its:
            a = ans.get(it["label"]) or {}
            yes = str(a.get("answer", "")).lower()
            vlm = {"call": r["dir"], "label": it["label"], "answer": yes or "missing", "why": a.get("why"),
                   "views": g["views"], "mock": mock is not None}
            dec = "edit" if yes == "yes" else ("no_edit" if yes == "no" else "undecided")
            row = {"item": it["id"], "kind": it["kind"], "decision": dec, "by": "mock" if mock is not None else "vlm",
                   "why": a.get("why"), "vlm": vlm}
            if dec == "edit" and it["kind"] == "add":
                vlm_yes[it["name"]] = (it, vlm, row)
                continue
            rows.append(row)
            if dec != "edit":
                continue
            edits.append(_resize_edit(it["name"], plans[it["name"]], fits[it["name"]],
                                      "mock" if mock is not None else "vlm", vlm, "vlm"))
    if vote_on:  # $LR_SEED_VOTE=1: same per-item handling as the grouped loop above, verdict = vote.add_votes
        region = {f"add:{a['name']}": a["region_box"] for a in adds}   # the candidate's own depth region (never the chain's desk box)
        # Evidence decides NO add. Every leftover
        # desk-chain candidate (an unfinished chain) goes to the per-view vote -> tie-agent (weak leftovers are the VLM's;
        # legacy_depth owns only finished chains).
        e_dec = {}
        vres, n_calls = VO.add_votes([it for it in items if it["id"] not in e_dec],
                                     {it["id"]: region.get(it["id"], it["box"]) for it in items}, scan, ids, frames, shown, out,
                                     n_calls, mock, _mock_group)
        vby = {it["id"]: (it, yes, vlm, why) for it, yes, vlm, why in vres}
        res = [((it, e_dec[it["id"]][0], e_dec[it["id"]][1],
                 f"evidence: Pi(add) {e_dec[it['id']][1]['pi_add']} over {e_dec[it['id']][1]['n_halves']} halves -> {e_dec[it['id']][0]} "
                 f"(tau {e_dec[it['id']][1]['tau']})") if it["id"] in e_dec else vby[it["id"]]) for it in items]
        for it, yes, vlm, why in res:
            dec = "edit" if yes == "yes" else ("no_edit" if yes == "no" else "undecided")
            row = {"item": it["id"], "kind": it["kind"], "decision": dec,
                   "by": "evidence" if vlm.get("decided_by") == "evidence" else ("mock" if mock is not None else "vlm"),
                   "why": why, "vlm": vlm}
            if dec == "edit" and it["kind"] == "add":
                vlm_yes[it["name"]] = (it, vlm, row)
                continue
            rows.append(row)
            if dec != "edit":
                continue
            edits.append(_resize_edit(it["name"], plans[it["name"]], fits[it["name"]],
                                      "mock" if mock is not None else "vlm", vlm, "vlm"))
    # reconcile (legacy order, as the legacy_depth pass above): VLM-accepted adds in rank order; each one's chain is
    # re-run against the seed boxes + every add accepted before it, so a second yes on the same physical desk becomes that
    # desk's re-detection (legacy_drop) instead of a second Table. legacy_depth mode: any legacy negative outcome (all
    # others were already applied before the question); "vlm" mode: only an outcome against an add accepted in this run.
    extended = {}   # confirmed add -> the table it extends (no new object, not in `accepted`)
    for ca in adds:
        if ca["name"] not in vlm_yes:
            continue
        it, vlm, row = vlm_yes[ca["name"]]
        rerun(ca)
        drop = S.legacy_drop(ca, chain_boxes, shell)
        # outside_room (surfaces.legacy_drop) holds in both modes: the layout validator refuses that box in either
        if drop and (ds["add"] == "legacy_depth" or set(drop["against"]) & set(accepted) or drop["rule"] == "outside_room"):
            ca["legacy_drop"] = drop
            rows.append({**row, "decision": "no_edit", "by": drop.get("by", "legacy_depth"),  # layout_check rule
                         "why": f"VLM yes ({row['why']}); after the adds accepted before it {accepted}: {drop['why']}",
                         "legacy_drop": drop})
            continue
        # A confirmed leftover whose region continues a face of a table as it will be written (surfaces.extend_of)
        # corrects that table — the face moves out to the region, no new Table ("add -> extend <table>"). One edit per box
        # (write._resolve): folded into the table's resize edit / the accepted add's seed_add edit, else a new resize edit.
        tedit = {e_["target"] if e_["op"] == "seed_resize" else e_["candidate_id"].split(":", 1)[1]: e_
                 for e_ in edits if e_["op"] in ("seed_resize", "seed_add")}
        written = {n: {**b, **({k: tedit[n]["box"][k] for k in ("center", "size", "yaw")} if n in tedit else {})}
                   for n, b in chain_boxes.items() if S._canon_of(str(b.get("category") or "")) == S.TOP_SURFACE_CANON}
        ext = S.extend_of(ca, written)
        if ext is not None:
            t, te, ent = ext["target"], tedit.get(ext["target"]), by_name.get(ext["target"]) or {}
            if te is None and (ent.get("merged_from") or ent.get("merged_members")):
                ext = {**ext, "not_written": f"{t} is an LR-A merge unit (write._resolve resizes no merge unit): added as before"}
                row = {**row, "extend_not_written": ext["not_written"]}
            else:
                rec = {"candidate_id": it["id"], "decided_by": "mock" if mock is not None else "vlm", "vlm": vlm,
                       **{k: ext[k] for k in ("axis", "side", "gap_m", "reach_m", "box_before", "rule")}}
                if te is None:
                    edits.append({"op": "seed_resize", "candidate_id": it["id"], "target": t, "provenance": "seed_resize",
                                  "box": ext["box"], "decided_by": rec["decided_by"], "decision_source": "vlm", "vlm": vlm,
                                  "evidence": {"before": ext["box_before"], "extended_by": [rec]}})
                else:
                    te["box"] = ext["box"]
                    te.setdefault("evidence", {}).setdefault("extended_by", []).append(rec)
                    if te["op"] == "seed_add":   # chain_boxes holds an accepted add as written
                        chain_boxes[t] = {**ext["box"], "category": "table"}
                ca["extend"] = ext
                extended[ca["name"]] = t
                rows.append({**row, "decision": "extend",
                             "why": f"add -> extend {t}: VLM yes ({row['why']}); {ext['rule']} (gap {ext['gap_m']} m, face moved out "
                                    f"{ext['reach_m']} m)", "extend": ext})
                continue
        ca["extend"] = ext
        box, src = (ca["desk_box"], "legacy desk box") if ca.get("desk_box") else (ca["region_box"], "region box")
        box = {k: box[k] for k in ("center", "size", "yaw")}
        rows.append(row)
        edits.append({"op": "seed_add", "candidate_id": it["id"], "category": "Table", "provenance": "seed_add",
                      "box": box, "decided_by": "mock" if mock is not None else "vlm", "vlm": vlm,
                      "decision_source": "vlm", "evidence": {**_add_evidence(ca, src), "asked_box": it["box"],
                                                             **({"chain_order": "vlm, " + order_note["chain_order"]}
                                                                if order_note and src == "legacy desk box" else {})}})
        chain_boxes[ca["name"]] = {**box, "category": "table"}
        measured_desk(ca, src)
        accepted.append(ca["name"])

    # split
    split_rec = {}
    # ($LR_SEED_CORRECT, correct.py): the same count question on a GROUP of touching same-category pieces (correct.groups,
    # shape correct.union_box), one count decider, so the count may also go down; a group replaces its pieces' own questions.
    # Off: one unit per box (n, o, [n]). ix = the mask-instance measurement of ops 2 / 3.
    ix = CO.InstanceExtents(audit_e, ids) if (CO.on() or VO.swap_ask_all()) else None
    free = CO.FREE_NAME if CO.on() else ""
    from . import rgbd_scene as RS
    wall_hosts = RS.niches() if RS.enabled() else {}  # {host: [row]} of the input folder ({} on RoomPlan)
    split_units = [(n, o, [n]) for n, o in sorted(boxes.items())]
    cgroups = []
    if CO.on():
        from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
        cgroups, kc_recs = CO.keep_contained(entries, CO.groups(entries, MB.wall_segments(sd)))
        for kr in kc_recs:   # $LR_MERGE_KEEP_CONTAINED on only: recorded, the pieces keep their own questions
            rows.append({"item": f"group:{CO.group_key(kr['group'])}", "kind": "split", "decision": "no_edit", "by": "measurement",
                         "why": f"group not formed: footprint(s) inside {kr['keep_contained']['holder']} (merge_owner.contained)",
                         "keep_contained": kr["keep_contained"]})
        inside = {m for g in cgroups for m in g}
        split_units = sorted([(CO.group_key(g), CO.union_box(boxes, g), g) for g in cgroups]
                             + [u for u in split_units if u[0] not in inside], key=lambda u: u[2][0])
        log(f"  [seed-edit] count groups ({CO.ENV}=1): {[CO.group_key(g) for g in cgroups]}")
    for n, o, members in split_units:
        grp_on = len(members) > 1  # group unit (always False with $LR_SEED_CORRECT off)
        vb = boxes if not grp_on else {**{m: b for m, b in boxes.items() if m not in members}, n: o}
        if o.get("category") not in SPLIT_CATS:
            continue
        # one owner per box: a box a resize edit already rewrote (Table: legacy depth desk
        # extent + height) is asked and cut AS that fitted box; a split then REPLACES the
        # resize edit (write._resolve allows one edit per roomplan box). Count 1 / undecided -> the resize edit stays.
        rz = next((e_ for e_ in edits if e_["op"] == "seed_resize" and e_["target"] == n), None)
        if rz is not None:
            o = {**o, **{k: rz["box"][k] for k in ("center", "size", "yaw")}}
        e = by_name.get(n) or {}
        if e.get("merged_from") or e.get("merged_members"):
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "no_edit", "by": "rule",
                         "why": "merge unit (never split here)"})
            continue
        # A wall host = a box the input folder's wall_niches.json names as host (rgbd_scene.niches(), the
        # record build_inputs.py writes; box names as before the seed edits) is not cut: its contents are its own boxes (the
        # rows); its mask units are the hosted machines, so a cut would put copies on top of them.
        # One box only: a count group with a host member is still asked (it joins / re-cuts touching same-category pieces);
        # the rows follow the union (rgbd_scene SPLIT_RULE).
        if not grp_on and n in wall_hosts:
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "no_edit", "by": "rule",
                         "why": f"wall host ({RS.NICHE_FILE}): its contents are its own boxes, not units of a split",
                         "hosted": [r.get("inset") for r in wall_hosts[n]]})
            continue
        choice = None   # the code candidate the VLM picked (cut positions from depth / mask gaps)
        if CO.on():
            from . import own_bound as OB
            res_, n_calls = _split_choice(n, o, members, boxes, ix, P, N, fz, frames, scan, ids, out, n_calls, mock, free,
                                          S.is_top_surface(o), log, fit=rz is None and not OB.on())   # = the fit branch below
            if res_.get("row") is not None:
                rows.append(res_["row"])
                if res_.get("vlm") is not None:
                    split_rec[n] = {"vlm": res_["vlm"], "parent_from": rz["candidate_id"] if rz is not None else "roomplan box"}
                continue
            choice, ans, views, vlm = res_["choice"], res_["ans"], res_["views"], res_["vlm"]
        elif vote_on:  # $LR_SEED_VOTE=1: per-view count vote on the box's fixed views (vote.split_votes)
            forced = None
            if evp_on and EV.split_count_on() and not grp_on:  # evidence commits the count; default 0 = VLM decides (no group key)
                r_, erec = EV.split_route(aud, n, EV.tau_of(aud))
                if r_ == "keep":
                    rows.append({"item": f"split:{n}", "kind": "split", "decision": "no_edit", "by": "evidence",
                                 "why": f"evidence: box kept (Pi_keep {erec['pi_keep']} >= tau)", "evidence": erec})
                    continue
                forced = int(r_.split(":")[1]) if r_ else None
            msplit = _mock_split if not grp_on else (lambda m_, n_, o_, s_, f_: _mock_split(m_, n_, o_, s_, f_, pieces=len(members)))
            ans, imgs, views, n_calls, vrec = VO.split_votes(n, o, scan, ids, frames, vb, out, n_calls, mock, msplit,
                                                             lambda k: ask.split_prompt(k, o["category"], SPLIT_NAMES, free),
                                                             forced=forced)
            if forced is not None and int(ans.get("count") or 0) != forced:
                rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "evidence",
                             "why": f"evidence count {forced} but no unit marks with that count from the views", "vote": vrec})
                continue
            if not views:
                rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "unobserved",
                             "why": "no frame-A view sees the box"})
                continue
            vlm = {"call": (vrec.get("tiebreak") or {}).get("call"), "count": ans.get("count"), "units": ans.get("units"),
                   "categories": ans.get("categories"), "why": ans.get("why"), "views": views, "mock": mock is not None,
                   "vote": vrec}
        else:
            sc = ask.view_scores(o, ids, frames)
            views = sorted(sc, key=lambda f: (-sc[f], f))[:ask.N_VIEWS]
            if not views:
                rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "unobserved",
                             "why": "no frame-A view sees the box"})
                continue
            n_calls += 1
            imgs = [ask.render(scan, f, {m: b for m, b in boxes.items() if m not in members}, [("", o, "add")], crop_box=o)
                    for f in views]
            cdir = out / "vlm" / f"call_{n_calls:02d}_split_{n}"
            r = ask.ask(cdir, imgs, ask.split_prompt(len(imgs), o["category"], SPLIT_NAMES, free), mock=mock,
                        mock_answer=_mock_split(mock, n, o, scan, views[0], pieces=len(members)) if mock is not None else None)
            ans = r["parsed"]
            vlm = {"call": r["dir"], "count": ans.get("count"), "units": ans.get("units"), "categories": ans.get("categories"),
                   "why": ans.get("why"), "views": views, "mock": mock is not None}
        rec = {"vlm": vlm, "parent_from": rz["candidate_id"] if rz is not None else "roomplan box"}
        split_rec[n] = rec
        cnt = int(ans.get("count") or 0) if not grp_on else _group_count(ans.get("count"))  # group no answer -> 0 -> no edit
        units = ans.get("units") or []
        cats = ans.get("categories")
        gtag = {"group": members} if grp_on else {}  # group rows name their pieces
        if grp_on and choice is None and cnt == len(members):  # the group's count equals its pieces -> pieces kept
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "no_edit", "by": "vlm" if mock is None else "mock",
                         "why": f"group count {cnt} = its {len(members)} pieces", "vlm": vlm, **gtag})
            continue
        if cnt < (1 if grp_on else 2):   # group: no answer / unsure / not a number -> 0 -> pieces kept (no edit), recorded
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided" if grp_on else "no_edit",
                         "by": "vlm" if mock is None else "mock", "why": f"count {cnt}" + (f" (answer {ans.get('count')!r}): "
                         f"its {len(members)} pieces kept" if grp_on else ""), "vlm": vlm, **gtag})
            continue
        if choice is None and cnt >= 2 and len(units) != cnt:
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "vlm" if mock is None else "mock",
                         "why": f"count {cnt} but {len(units)} unit marks", "vlm": vlm})
            continue
        # each unit's category is the VLM's; the parent's name only when the VLM
        # gives the parent's category for that unit.
        prefixes = [child_prefix(c, members[0], o["category"]) for c in cats] if isinstance(cats, list) and len(cats) == cnt else None
        if prefixes is None or None in prefixes:
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "vlm" if mock is None else "mock",
                         "why": f"count {cnt} but unit categories {cats!r} (one name per unit needed)", "vlm": vlm})
            continue
        seam = None
        if choice is not None and choice["count"] > 1:   # the chosen code candidate's cells (no photo coordinate lifted)
            kids, cuts, lifts, seam = [dict(c) for c in choice["kids"]], choice["cuts"], choice["lifts"], choice["seam"]
            rec["lifts"] = lifts
            if seam:
                log(f"  [seed-edit] split {n} along {seam['axis']}: {seam['note']}")
            if choice.get("fit") is not None:   # fitted by cells.fit_cells before the question (_split_choice fit=True)
                fit_log = choice["fit"]
            elif rz is not None:   # the parent IS the measured box; its faces are not re-fitted (pieces tile it exactly)
                fit_log = [{"child": i, "cell": c.get("cell"), "before": {k: c[k] for k in ("center", "size")},
                            "after": {k: c[k] for k in ("center", "size")},
                            "faces": {"all": f"kept: parent = {rz['candidate_id']} box ({rz['decision_source']} extent + height)"}}
                           for i, c in enumerate(kids)]
            else:   # each child fitted to its own depth points (inherited faces only; cells.fit_cells)
                from . import own_bound as OB
                if OB.on():   # as the old path: current vs proposed fit, own_bound.route_split (no question)
                    kc, lc = fit_cells(P, N, o, n, kids, lifts, vb, fz, frames, own=False)
                    kp, lp = fit_cells(P, N, o, n, kids, lifts, vb, fz, frames, own=True)
                    kids, fit_log, n_calls = OB.route_split(n, o, kc, lc, kp, lp, scan, ids, frames, vb, out, n_calls, mock)
                else:
                    kids, fit_log = fit_cells(P, N, o, n, kids, lifts, vb, fz, frames)
        elif grp_on and cnt == 1:  # the group is ONE unit -> its union box (correct.union_box); no mark lifted, no re-fit
            W_, D_, H_ = (float(v) for v in o["size"])
            kids = [{**{k: o[k] for k in ("center", "size", "yaw")}, "cell": [], "cell_local": [[-W_ / 2, -D_ / 2, 0.0], [W_ / 2, D_ / 2, H_]]}]
            cuts, lifts = [], []
            rec["lifts"] = lifts
            fit_log = [{"child": 0, "cell": [], "before": {k: o[k] for k in ("center", "size")}, "after": {k: o[k] for k in ("center", "size")},
                        "faces": {"all": "kept: group union box (correct.union_box, layout frame)"}}]
        else:
            m0 = imgs[0][1]
            fi = ids.index(views[0])
            lifts = []
            for x0, y0, x1, y1 in units:
                a_ = ask.to_original((x0 * m0["size"][0], y0 * m0["size"][1]), m0)
                b_ = ask.to_original((x1 * m0["size"][0], y1 * m0["size"][1]), m0)
                lifts.append(lift_mark([min(a_[0], b_[0]), min(a_[1], b_[1]), max(a_[0], b_[0]), max(a_[1], b_[1])],
                                       fi, frames, m0["orig_wh"], o))
            rec["lifts"] = lifts
            if any("centre_local" not in L for L in lifts):
                rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "depth",
                             "why": f"unit mark(s) without >= 30 depth points inside the box: {[L['n_points'] for L in lifts]}",
                             "vlm": vlm})
                continue
            seam = None
            try:   # no equal pieces — when depth does not separate the units (ValueError), the split is undecided
                if S.is_top_surface(o):   # desks — cut at depth seams (gap / height step), seamless units by cells_from_lifts
                    kids, cuts, seam = seam_cuts(P, N, o, lifts, fz, frames)
                    log(f"  [seed-edit] split {n} along {seam['axis']}: {seam['note']}")
                else:
                    kids, cuts = cells_from_lifts(o, lifts)
            except ValueError as exc:
                log(f"  [seed-edit] split {n} undecided (depth): {exc}")
                rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "depth", "why": str(exc), "vlm": vlm})
                continue
            if rz is not None:   # the parent IS the measured box; its faces are not re-fitted (pieces tile it exactly)
                fit_log = [{"child": i, "cell": c.get("cell"), "before": {k: c[k] for k in ("center", "size")},
                            "after": {k: c[k] for k in ("center", "size")},
                            "faces": {"all": f"kept: parent = {rz['candidate_id']} box ({rz['decision_source']} extent + height)"}}
                           for i, c in enumerate(kids)]
            else:
                # each child fitted to its own depth points (inherited faces only; cells.fit_cells), before/after logged
                from . import own_bound as OB
                if OB.on():  # current vs proposed; non-Table proposals go to the routed resize question
                    kc, lc = fit_cells(P, N, o, n, kids, lifts, vb, fz, frames, own=False)
                    kp, lp = fit_cells(P, N, o, n, kids, lifts, vb, fz, frames, own=True)
                    kids, fit_log, n_calls = OB.route_split(n, o, kc, lc, kp, lp, scan, ids, frames, vb, out, n_calls, mock)
                else:
                    kids, fit_log = fit_cells(P, N, o, n, kids, lifts, vb, fz, frames)
        for c, f in zip(kids, fit_log):
            log(f"  [seed-edit] split {n} child {f['child']} {c['cell']}: size {f['before']['size']} -> {f['after']['size']} "
                f"({'; '.join(f'{k} {v}' for k, v in f['faces'].items())})")
        rec.update(cells=kids, cuts=cuts, fit=fit_log, **({"seam": seam} if seam else {}))
        # every child must pass the layout support rule
        # (support.py, copied from layout/adjust.py + layout/graph.py). A child that fails -> the split is undecided,
        # the parent box stays (a resize edit on it is kept), the reason is recorded. The count stays the VLM's; this refuses
        # only pieces the layout cannot hold (e.g. a 9.5 cm "table" slab 0.67 m up would abort layout validation).
        rec["support"] = SP.unsupported_children(shell, o, kids, prefixes)
        if rec["support"]["children"]:
            why = (f"split piece(s) the LR-A layout cannot support: {'; '.join(rec['support']['children'])}"
                   + (f" (parent box: {rec['support']['parent']})" if rec["support"]["parent"] else ""))
            log(f"  [seed-edit] split {n} undecided (layout support rule): {why}")
            rows.append({"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "layout support rule",
                         "why": why, "vlm": vlm})
            continue
        rows.append({"item": f"split:{n}", "kind": "split", "decision": "edit",
                     "by": "vlm choice among code candidates" if choice is not None else "vlm count + depth cuts", "why": vlm["why"],
                     "vlm": vlm, **({"seam": seam["note"]} if seam else {}),
                     **({"replaces": rz["candidate_id"]} if rz is not None else {}), **gtag})
        how = ("seam cuts (gap / height step; seamless units by depth cuts)" if seam else "depth cuts") + \
              (" in the resize box" if rz is not None else " + per-child depth fit")
        if grp_on and cnt == 1:
            how = "group union box (correct.union_box)"
        if choice is not None and choice["count"] > 1:
            how = "code candidate: " + choice["source"] + (" in the resize box" if rz is not None else " + per-child depth fit")
        edits.append({"op": "seed_split", "candidate_id": f"split:{n}", "parent": members[0], "provenance": "seed_split",
                      **({"parents": list(members)} if grp_on else {}),  # group: write.py replaces every piece
                      "children": [{**{k: c[k] for k in ("center", "size", "yaw")}, "category": str(cat), "name_prefix": px}
                                   for c, cat, px in zip(kids, cats, prefixes)], "count": cnt,
                      "decided_by": ("mock" if mock is not None else "vlm") + " count + " + how, "vlm": vlm,
                      "decision_source": "vlm",
                      **({"size_source": rz["decision_source"],
                          "replaces": {k: rz.get(k) for k in ("op", "candidate_id", "target", "box", "decision_source", "decided_by")}}
                         if rz is not None else {}),
                      "evidence": {"cuts": cuts, "lifts": lifts, "cells": [c["cell"] for c in kids],
                                   "cells_local": [c["cell_local"] for c in kids], "fit": fit_log, "frame": views[0],
                                   **({"candidate": {k: choice[k] for k in ("id", "count", "source")},
                                       "candidates": vlm.get("candidates")} if choice is not None else {}),
                                   "parent_box": {k: o[k] for k in ("center", "size", "yaw")},
                                   **({"group": {"members": list(members), "union": "correct.union_box (layout frame)",
                                                 "member_boxes": {m: {k: boxes[m][k] for k in ("center", "size", "yaw")}
                                                                  for m in members}}} if grp_on else {}),
                                   **({"seam": seam} if seam else {}),
                                   **({"replaced_resize": rz.get("evidence")} if rz is not None else {})}})
        if rz is not None:   # one edit per box — the split carries the resize box as its parent shape
            edits.remove(rz)
            for r_ in rows:
                if r_["item"] == f"resize:{n}" and r_["decision"] == "edit":
                    r_.update(decision="replaced_by_split", replaced_by=f"split:{n}")

    if aud is not None:   # A7: after every existing question (call numbers unchanged); shadow = rows only, "1" = named seed_adds
        a_edits, a_rows, n_calls = AH.apply(aud, scan, ids, frames, shown, out, n_calls, mock, log=log)
        edits += a_edits
        rows += a_rows

    swap_asked = set()  # boxes the swap decision edited (a box the swap kept still gets the size decision)
    if VO.swap_ask_on():  # $LR_SEED_SWAP_ASK, default off: after every question above; decided by code, no call
        s_edits, s_rows = _swap_questions(P, N, fits, boxes, fz, frames, edits, log,
                                          inst=ix if VO.swap_ask_all() else None)  # "all": + non-Table boxes
        edits += s_edits
        rows += s_rows
        swap_asked = {r_["item"].split(":", 1)[1] for r_ in s_rows if r_.get("decision") == "edit"}   # was every asked box

    if CO.on():  # $LR_SEED_CORRECT: non-Table sizes from the mask instances; decided by code, no call
        r_edits, r_rows = _mask_resizes(ix, boxes, fz, edits, frames, log, asked=swap_asked)
        edits += r_edits
        rows += r_rows

    und = ["%s by %s" % (r_["item"], r_["by"]) for r_ in rows if r_.get("kind") == "split" and r_["decision"] == "undecided"]
    log(f"  [seed-edit] split: {len(und)} undecided" + (f" ({'; '.join(und)})" if und else ""))   # count + reason source
    rows.append({"item": "wall_attachments", "kind": "add", "decision": "observed_only", "by": "ownership",
                 "why": "wall attachments (legacy whiteboard add) are LR-A author's and not "
                        "in write.py's closed category list; not measured here"})
    # write.props_edits: stage 1's list (<input folder>/inventory_list.json; absent = nothing) -> seed_add
    # edits of the props that build, appended AFTER every edit above (no question above sees them; names are open names, so no
    # closed-category index moves); every unprocessed.json row's end state -> measurements.json "props".
    p_edits, p_rec = W.props_edits(RS.folder()) if RS.enabled() else ([], None)
    # a soft list prop (sim_role soft_item) straddling a bed / sofa top goes on that host top,
    # height in its class range (surfaces.soft_on_host; the list box of the pillow ran from the floor to the bed top)
    _seed_sh = {n: {k: o[k] for k in ("center", "size", "yaw")} for n, o in (shell.get("objects") or {}).items()}
    for _e in p_edits:
        _ev = _e.get("evidence") or {}
        if _ev.get("sim_role") == "soft_item" and _e.get("box"):
            _nb, _src, _rec = S.soft_on_host(_e["box"], ["measured"] * 3, _ev.get("list_name") or _e.get("category"),
                                             None, _seed_sh)
            _e["soft_host"] = _rec
            if _rec.get("applied"):
                _e["box"] = {k: _nb[k] for k in ("center", "size", "yaw")}
                log(f"  [seed-edit] soft prop {_e['candidate_id']} on {_rec['host']}: size {_rec['before']['size']} -> "
                    f"{[round(x, 3) for x in _nb['size']]} (estimated axes {_src})")
    edits += p_edits
    if p_rec is not None:
        log(f"  [seed-edit] props list: {p_rec['counts']} ({len(p_edits)} seed_add, {p_rec['file']})")
    # stage 1's list rows WITHOUT a detector box (inventory_list.json "boxless") and
    # the existence requests carried in for owner seed ($LR_SCENE ledger, boxless_requests) -> boxless_entry: one proposal
    # call per asked row, code measures; its seed_add edits are appended AFTER every edit above, checked together with them
    # (prior_edits) so the names the check allocates are the names run_for_scan writes. Neither present (no list, no carried
    # seed row: RoomPlan path) -> nothing is read, asked or written.
    import os as _os
    b_asks, b_closed = boxless_list_requests(RS.folder()) if RS.enabled() else ([], [])
    b_root = _os.environ.get("LR_SCENE", "").strip()
    if b_root and (Path(b_root) / "supervise" / "carried_requests.jsonl").is_file():
        b_asks += boxless_requests(b_root)
    b_rec = None
    if b_asks or b_closed:
        # the objects this writer already adds above (list props, desk adds) are
        # objects the room already holds, not seed boxes of `shell` - they go in as boxless_entry's held objects, read by its
        # duplicate test covered_by_built (as the fix round's built room). Asks are unchanged (POST-HOC, one development room:
        # a PC tower without a drawn detector box was added 0.19 m from the list prop of that same tower -> layout clash).
        held = {e["candidate_id"]: {**{k: e["box"][k] for k in ("center", "size", "yaw")}, "category": e["category"]}
                for e in edits if e.get("op") == "seed_add"}
        bres = boxless_entry(b_asks, shell=shell, capture=scan_a_dir, objects_pkl=pkl, out=out / "boxless",
                             mock=(mock or {}).get("boxless", {}) if mock is not None else None,
                             ledger_root=b_root or None, session="3b:stage1", prior_edits=list(edits),
                             manifest_path=W.find_manifest(scan_a_dir), log=log, held_objects=held or None)
        edits += bres["edits"]
        b_rec = {"counts": bres["counts"], "closed_without_call": b_closed, "record": str(out / "boxless" / "boxless_record.json")}
    meas = {"frame": "layout SHELL Z-up world; size = [along yaw, across, height]; yaw deg",
            "sources": {"scan_a": str(Path(scan_a_dir).resolve()), "frame_ids": ids, "objects_pkl": str(pkl),
                        "objects_sha256": sha256_file(pkl), "scene_data": str(sd)},
            "decision_source": ds, "params": {"GROUP_K": ask.GROUP_K, "N_VIEWS": ask.N_VIEWS, "VIS_FRAC": ask.VIS_FRAC, "MODEL": ask.MODEL,
                       "SPLIT_CATS": SPLIT_CATS, "surfaces": {**S.TT_PARAMS, "VOXEL_M": S.VOXEL_M}},
            "floor_z": fz, "desk_band_z": band, "extent_fits": fits, "resize_plans": plans,
            "add_candidates": adds, "legacy_depth_adds": legacy_acc, "accepted_adds": accepted, "extended_adds": extended,
            "split_region_info": info, "split": split_rec, "view_scores": scores,
            "groups": groups, "n_vlm_calls": n_calls, "mock": mock is not None, "seconds": round(time.time() - t0, 1),
            **({"audit": AH.summary(aud)} if aud is not None else {}),   # A7: key only with LR_AUDIT on
            **({"correct": {"flag": f"{CO.ENV}={int(CO.on())}, {VO.SWAP_ENV}={'all' if VO.swap_ask_all() else 'other'}",
                            "groups": [CO.group_key(g) for g in cgroups], "mask_source": ix.source,
                            "resolution_m": CO.resolution_m(),
                            **({"b5": {"mechanism": CO.MECHANISM, "params": CO.params(),
                                       "decided_by_code": ["resize (_mask_resizes)", "swap (_swap_questions)",
                                                           "split cut positions (correct.split_candidates)"],
                                       "vlm_asks_left": ["add (table ask)", "split / group count: pick among code candidates"]}}
                               if CO.on() else {})}} if ix is not None else {}),  # key only with the flags
            **({"props": p_rec} if p_rec is not None else {}),  # key only with a props list
            **({"boxless": b_rec} if b_rec is not None else {}),  # key only with box-less rows
            **({"add_chain_boxes": "seed boxes + resize edits (LR_SEED_ADD_AFTER_RESIZE=1)"} if add_boxes != boxes else {}),
            **({"s3_neighbour": {"flag": "LR_SEED_S3_NEIGHBOUR=1", "seed_copies": sorted(nb_plans),
                                 "measured_desks": sorted(acc_h)}} if s3 is not None else {})}
    (out / "measurements.json").write_text(json.dumps(meas, indent=1, default=S._js))
    with open(out / "decisions.jsonl", "w", encoding="utf-8") as fh:
        for r_ in rows:
            fh.write(json.dumps(r_, default=S._js) + "\n")
    ep.write_text(json.dumps(edits, indent=1, default=S._js))
    log(f"  [seed-edit] run_all: {len(edits)} edit(s) ({', '.join(e['candidate_id'] for e in edits)}), {n_calls} VLM call(s)"
        f"{' (mock)' if mock is not None else ''}, {len(rows)} decision rows -> {ep}")
    return {"edits_path": ep, "edits": edits, "n_vlm_calls": n_calls, "reused": False}


def flow_hook(scan: str, raw, log=print) -> dict:
    """scene_init/flow.py LR_SEED_EDIT=1 block: run_all on scene_data/<scan> with the capture `raw` (must be the
    frame-A copy — surfaces.frames_a raises otherwise), write.run_for_scan with its seed_edits.json, then the seed-stage
    stage snapshot of the run tree. A re-run reuses seed_edit/seed_edits.json (no new VLM call). -> run_for_scan's result."""
    import os

    from litereality_agent.pipeline.scene_init import paths as config

    from . import write
    sd = config.scene_data_dir(scan)
    if os.environ.get(write.EDITS_ENV, "").strip():
        raise ValueError(f"${write.EDITS_ENV} (interim edits file) is not read by the hook, which decides with "
                         "run_all; unset it (or apply a file with seed_edit.write.run_for_scan directly)")
    mp = os.environ.get(MOCK_ENV, "").strip()
    mock = json.loads(Path(mp).read_text()) if mp else None
    if mock is not None:
        log(f"  [seed-edit] MOCK answers from ${MOCK_ENV}={mp}: no model call, decisions recorded as mock")
    from litereality_agent.settings import load_settings
    st = load_settings()  # LR_AUDIT / LR_AUDIT_E (settings.py, default "0" / none)
    res = run_all(sd, raw, mock=mock, log=log, audit=st.audit, audit_e=st.audit_e)
    wres = write.run_for_scan(scan, raw, edits_path=res["edits_path"])
    snap = stage_snapshot(sd, scan, Path(res["edits_path"]).parent)
    log(f"  [seed-edit] stage snapshot -> {snap}")
    return wres


def stage_snapshot(sd: Path, scan: str, out_dir: Path) -> Path:
    """stage1/stage_snapshots.py (read-only, same code tree) on the run tree that holds `sd`, at the seed stage.
    Raises when the tool is missing, the tree layout differs or the tool fails (never skipped silently)."""
    import subprocess
    import sys
    sd = Path(sd)
    root = sd.parents[6]   # <root>/<scan>/scene_init/obj_stage/object_init/input/scene_data/<scan>
    if root / scan / "scene_init" / "obj_stage" / "object_init" / "input" / "scene_data" / scan != sd:
        raise ValueError(f"stage snapshot: {sd} is not <root>/{scan}/scene_init/obj_stage/object_init/input/scene_data/{scan}")
    tool = Path(__file__).resolve().parents[6] / "stage1" / "stage_snapshots.py"
    if not tool.is_file():
        raise FileNotFoundError(f"stage snapshot tool missing: {tool}")
    stem = out_dir / f"stage_snapshots_seed_{time.strftime('%Y%m%d_%H%M%S')}"
    p = subprocess.run([sys.executable, str(tool), str(root), "--scan", scan, "--boxes", "--json", f"{stem}.json",
                        "--objects-label", "post-seed pkl (hook, pre-layout)"], capture_output=True, text=True)
    Path(f"{stem}.md").write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f"stage snapshot failed (rc {p.returncode}): {p.stderr[-300:]}")
    return Path(f"{stem}.json")


def _add_evidence(ca: dict, src: str) -> dict:
    return {"box_from": src, "region_box": ca["region_box"], "desk_box": ca.get("desk_box"),
            "desk_height_from": ca.get("desk_height_from"), "rank": ca["rank"],
            "n_views": ca["n_views"], "area_m2": ca["area_m2"], "n_points": ca["n_points"],
            "legacy_chain": {k: v for k, v in (ca.get("legacy_add") or {}).items() if k != "box"},
            **{k: ca[k] for k in ("chain_incomplete", "chain_rerun_after", "legacy_drop", "s3_neighbour") if k in ca}}


def _mock_choice(mock: dict, name: str, cands: list[dict], parent_cat: str):
    """mock answer of the candidate question: recorded {"photo": i} or {"count": k} (the first candidate with that count; a
    group's own piece count = its current pieces) replayed; no record -> the current candidate (no edit), as the old defaults
    (one box kept / group pieces kept)."""
    spec = (mock.get("split") or {}).get(name)
    cur = next(c for c in cands if c["current"])
    if spec is None:
        pick, why = cur, "mock default (no recorded answer): current boxes kept"
    elif "photo" in spec:
        return lambda maps: {"photo": spec["photo"], "categories": spec.get("categories"), "why": "mock (recorded photo)"}
    else:
        k = _group_count(spec.get("count"))
        pick = cur if k == cur["count"] else next((c for c in cands if c["count"] == k), None)
        why = "mock (recorded count replayed)"
        if pick is None:
            return lambda maps: {"photo": 0, "categories": [], "why": f"mock: recorded count {spec.get('count')!r} is no candidate"}
    cats = (spec or {}).get("categories") or [parent_cat] * pick["count"]
    return lambda maps: {"photo": pick["id"], "categories": cats, "why": why}


def _split_choice(n: str, o: dict, members: list[str], boxes: dict, ix, P, N, fz: float, frames: dict, scan, ids, out, n_calls: int,
                  mock, free: str, table: bool, log=print, fit: bool = False) -> tuple[dict, int]:
    """$LR_SEED_CORRECT=1 split count: code builds the feasible divisions (correct.split_candidates: unit counts + cut
    positions from mask gaps / depth seams); ONE question shows each candidate's cells (green, numbered) on the box's best view
    and the VLM picks a photo number + one category per cell (names are the VLM's). No alternative candidate
    -> not asked. Not a candidate / unparseable -> current boxes kept (undecided, recorded); the current candidate -> no edit.
    fit = the caller fits the chosen cells (no resize edit on the parent, own_bound off) -> the candidates are fitted by
    correct.split_candidates(fit=True) before the photos (shown = written); the photos draw only the candidate's numbered green
    cells, no other seed box (the prompt names green outlines only).
    -> ({"row"} to record and stop, or {"choice", "ans", "views", "vlm"}), n_calls."""
    grp = len(members) > 1
    sc = ask.view_scores(o, ids, frames)
    views = sorted(sc, key=lambda f: (-sc[f], f))[:ask.N_VIEWS]
    gtag = {"group": members} if grp else {}
    if not views:
        return {"row": {"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": "unobserved",
                        "why": "no frame-A view sees the box", **gtag}}, n_calls
    cs = CO.split_candidates(o, members, boxes, ix, P, N, fz, frames, table, fit=fit)
    cands = cs["candidates"]
    summ = [{"id": c["id"], "count": c["count"], "source": c["source"], "current": c["current"],
             "cuts": [{k: x.get(k) for k in ("axis", "at_local", "seam") if k in x} for x in c["cuts"]],
             "shown": [{k: kid[k] for k in ("center", "size")} for kid in c["kids"]], "fitted": "fit" in c,   # record
             # every candidate's per-cell fit log is kept (chosen or not): measured window, point count, decision per face
             **({"fit_log": [{k: f.get(k) for k in ("child", "top_window_local", "n_top_pts", "top_measured_local",
                                                     "own_p95_z_local", "faces")} for f in c["fit"]]} if "fit" in c else {}),
             # record only: a Table candidate's seam pairs (units, measured tops box-local, seam) = what correct.joined_desks read
             **({"seam_pairs": [{k: p.get(k) for k in ("units", "tops_local", "seam")} for p in c["seam"]["pairs"]],
                 "box_bottom_z": round(float(o["center"][2]) - float(o["size"][2]) / 2, 4)} if c.get("seam") else {})}
            for c in cands]
    meas = {"units": cs["units"], "unit_record": cs["unit_record"], "refused": cs["refused"], "candidates": summ}
    if len(cands) < 2:
        return {"row": {"item": f"split:{n}", "kind": "split", "decision": "no_edit", "by": "measurement",
                        "why": "no feasible split candidate from depth / mask gaps besides the current boxes (not asked)",
                        "measurement": meas, **gtag}}, n_calls
    n_calls += 1
    imgs = [ask.render(scan, views[0], {}, [(str(k + 1), kid, "split") for k, kid in enumerate(c["kids"])], crop_box=o)
            for c in cands]   # no white seed outlines (was: every other seed box), only the candidate's green cells
    r = ask.ask(out / "vlm" / f"call_{n_calls:02d}_split_{n}", imgs, ask.split_choice_prompt(len(imgs), o["category"], SPLIT_NAMES, free),
                mock=mock, mock_answer=_mock_choice(mock, n, cands, o.get("category", "")) if mock is not None else None)
    a = r["parsed"] or {}
    ch, how = CO.choice(a, cands)
    vlm = {"call": r["dir"], "photo": a.get("photo"), "count": ch["count"] if ch else None, "categories": a.get("categories"),
           "why": a.get("why"), "views": views[:1], "mock": mock is not None, "candidates": summ, "measurement": meas}
    by = "vlm" if mock is None else "mock"
    if ch is None:
        return {"row": {"item": f"split:{n}", "kind": "split", "decision": "undecided", "by": by,
                        "why": f"{how}: current boxes kept", "vlm": vlm, **gtag}, "vlm": vlm}, n_calls
    if ch["current"]:
        return {"row": {"item": f"split:{n}", "kind": "split", "decision": "no_edit", "by": by,
                        "why": f"{how} = the current boxes ({ch['source']})", "vlm": vlm, **gtag}, "vlm": vlm}, n_calls
    log(f"  [seed-edit] split {n}: candidate {ch['id']} of {len(cands)} ({ch['source']}, count {ch['count']})")
    return {"choice": ch, "ans": {"count": ch["count"], "units": [], "categories": a.get("categories"), "why": a.get("why")},
            "views": views, "vlm": vlm}, n_calls


def _swap_questions(P, N, fits: dict, boxes: dict, fz: float, frames: dict, edits: list, log=print, inst=None) -> tuple[list, list]:
    """x/y swap, decided by code. No model call. -> (edits, rows).
    Every top whose two-sided fit gave up with surfaces.SWAPPED_ABSTAIN (and that no edit already owns): the legacy
    depth measurement of the turned box (surfaces.swapped_fit = extent_fit on it)
    is applied when that fit measured it (a proposal box) and its height is measured; else weak evidence -> no edit, recorded.
    inst (correct.InstanceExtents, $LR_SEED_SWAP_ASK=all; None = Tables only): also every non-Table, non-Chair box no edit
    owns whose turned box differs from it (correct.swap_differs): correct.swap_decision (observed-free-space carving +
    multi-view silhouette agreement; taken only when every horizontal face of the swap is supported), else no edit, recorded."""
    owned = {e.get("target") or e.get("parent") for e in edits} | {p for e in edits for p in (e.get("parents") or [])}  # groups
    s_edits, s_rows = [], []
    for n, f in sorted(fits.items()):
        if f.get("abstain") != S.SWAPPED_ABSTAIN:
            continue
        if n in owned:
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "no_edit", "by": "rule",
                           "why": "x/y swap give-up, but another edit already owns the box"})
            continue
        sw = S.swapped_fit(P, N, n, boxes, fz, frames)
        h = sw["height_rel_floor"] if sw["height_rel_floor"] is not None else f.get("z_top_rel_floor")
        b = sw["box"]
        meas = {"swapped_fit": {k: sw[k] for k in ("source", "height_rel_floor")}}
        measured = (sw.get("fit") or {}).get("proposal") is not None and h is not None
        prop = {"center": [float(b["center"][0]), float(b["center"][1]), round(fz + float(h) / 2, 4)],
                "size": [float(b["size"][0]), float(b["size"][1]), round(float(h), 4)], "yaw": float(b["yaw"])} if measured else None
        pl = _box_plan(n, prop, boxes, sw["source"], float(h)) if prop is not None else None
        if pl is not None:
            why = f"x/y swap give-up -> the turned box's own legacy two-sided fit measured it ({sw['source']})"
            s_edits.append(_resize_edit(n, pl, sw["fit"], why, None, "rule"))
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "edit", "by": "rule", "why": why, "measurement": meas})
        else:
            why = ("weak evidence: x/y swap give-up and " + ("the turned box's fit gave no measured box" if not measured
                                                              else "the turned box equals the seed box")
                   + f" ({sw['source']})")
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "no_edit", "by": "rule", "why": why,
                           "measurement": meas})
        log(f"  [seed-edit] swap {n}: {s_rows[-1]['decision']} ({why})")
    for n, o in sorted(boxes.items()) if inst is not None else ():  # $LR_SEED_SWAP_ASK=all, see docstring
        if o.get("category") in CO.SWAP_SKIP:
            continue
        if not CO.swap_differs(o):   # the box alone; a turned box equal to it is no question
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "no_edit", "by": "rule",
                           "why": "turned box equals the box (|W - D| <= 2 x surfaces.STRIP_ROW_M, the legacy swap test's minimum)"})
            continue
        if n in owned:
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "no_edit", "by": "rule",
                           "why": "swap (box alone), but another edit already owns the box"})
            continue
        sd_ = CO.swap_decision(o, inst, frames, {k: b for k, b in boxes.items() if k != n})
        meas = {"rule": f"box alone (LR_SEED_SWAP_ASK=all), {CO.MECHANISM} (correct.swap_decision)",
                **{k: sd_[k] for k in ("instances", "faces", "need") if k in sd_}}
        pl = None
        if sd_["adopt"]:
            prop = sd_["proposal"]
            top = float(prop["center"][2]) + float(prop["size"][2]) / 2 - fz
            pl = _box_plan(n, prop, boxes, "x/y swap, faces from the turned window's mask instances (correct.swap_decision)",
                           round(top, 4))
        if pl is not None:
            s_edits.append(_resize_edit(n, pl, {"proposal": {"label": "x/y swap (correct.swap_decision)"}}, sd_["why"], None, "rule"))
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "edit", "by": "rule", "why": sd_["why"],
                           "measurement": meas})
            owned.add(n)
        else:
            why = sd_["why"] if not sd_["adopt"] else "weak evidence: swap proposal equals the seed box"
            s_rows.append({"item": f"swap:{n}", "kind": "resize", "decision": "no_edit", "by": "rule", "why": why,
                           "measurement": meas})
        log(f"  [seed-edit] swap {n}: {s_rows[-1]['decision']} ({s_rows[-1]['why']})")
    return s_edits, s_rows


def _mask_resizes(ix, boxes: dict, fz: float, edits: list, frames: dict, log=print, asked=()) -> tuple[list, list]:
    """$LR_SEED_CORRECT (correct.py op 2), decided by code. Every non-Table
    box no edit owns, measured by the photo-mask instances it holds (correct.InstanceExtents / proposal), each face moved only
    where the evidence sees it (correct.seen_faces: observed-free-space carving + multi-view silhouette agreement; bottom kept;
    never into another seed box, correct.keep_out).
    A box whose every face moves less than one E atom voxel, or that holds no instance, keeps its box (weak evidence); else the
    measured box is the edit (decision rule). Every box gets a recorded row. -> (edits, rows).
    asked = boxes the swap decision already edited (they are owned anyway)."""
    owned = {e.get("target") or e.get("parent") for e in edits} | {p for e in edits for p in (e.get("parents") or [])}
    res = CO.resolution_m()
    r_edits, r_rows = [], []
    for n, o in sorted(boxes.items()):
        if o.get("category") in CO.RESIZE_SKIP:
            continue
        item = f"resize:{n}"
        if n in owned or n in asked:
            r_rows.append({"item": item, "kind": "resize", "decision": "no_edit", "by": "rule",
                           "why": "another edit owns the box" if n in owned else "the swap decision already edited this box"})
            continue
        m = ix.measure(o)
        mg = CO.seen_faces(o, m, ix, frames) if m is not None else None  # unseen faces keep the input value
        if mg is not None:   # a face never grows into another seed box (correct.keep_out)
            mg = CO.keep_out(o, mg, {k: b for k, b in boxes.items() if k != n})
        prop = CO.proposal(o, mg) if mg is not None else None
        if prop is None:
            r_rows.append({"item": item, "kind": "resize", "decision": "no_edit", "by": "measurement",
                           "why": "weak evidence: " + ("no photo-mask instance with > 1/2 of its points in the box" if m is None
                                                       else "mask instance top not above the box bottom")})
            continue
        mv = CO.face_moves(o, prop)
        meas = {"source": "correct.InstanceExtents (G-SAM MaskClustering instances, GsamMasks.assign)", "instances": m["instances"],
                "n_points": m["n_points"], "local_lo": m["lo"], "local_hi": m["hi"], "faces": mg["faces"],
                "face_moves_m": mv, "resolution_m": res, "mechanism": CO.MECHANISM}
        if max(mv.values()) < res:
            r_rows.append({"item": item, "kind": "resize", "decision": "no_edit", "by": "measurement",
                           "why": f"weak evidence: every face within one E atom voxel ({res} m) of the box after the seen-face "
                                  f"rule (correct.seen_faces)", "measurement": meas})
            continue
        top = float(prop["center"][2]) + float(prop["size"][2]) / 2 - fz
        pl = _box_plan(n, prop, boxes, "mask-instance extent, seen faces (correct.seen_faces)", round(top, 4))
        if pl is not None:
            why = f"{CO.MECHANISM}: " + "; ".join(f"{f} {r['rule']}" for f, r in mg["faces"].items()
                                                   if not r["rule"].startswith("kept"))
            r_edits.append(_resize_edit(n, pl, {"proposal": {"label": "mask-instance extent, seen faces"}}, why, None, "rule"))
            r_rows.append({"item": item, "kind": "resize", "decision": "edit", "by": "rule", "why": why, "measurement": meas})
        else:
            r_rows.append({"item": item, "kind": "resize", "decision": "no_edit", "by": "measurement",
                           "why": "weak evidence: measured box equals the seed box", "measurement": meas})
        log(f"  [seed-edit] resize {n} (mask): {r_rows[-1]['decision']} ({r_rows[-1]['why']})")
    return r_edits, r_rows


def _resize_edit(n: str, pl: dict, fit: dict, by: str, vlm, source: str) -> dict:
    return {"op": "seed_resize", "candidate_id": f"resize:{n}", "target": n, "provenance": "seed_resize", "box": pl["box"],
            "decided_by": by, "decision_source": source, **({"vlm": vlm} if vlm else {}),
            "evidence": {"before": pl["before"], "xy_source": pl["xy_source"], "height_rel_floor": pl["height_rel_floor"],
                         "proposal_label": (fit.get("proposal") or {}).get("label"), "ends": fit.get("ends"),
                         "self_score": fit.get("self_score"), "current_top_evidence": fit.get("current_top_evidence"),
                         "route": pl["route"], "crossings": pl["crossings"], "group": pl["group"],
                         **({"s3_neighbour": pl["s3_neighbour"]} if pl.get("s3_neighbour") else {})}}  # flag only


# ══ the box-less add (stage-1 add path) ══════════════════════════════════
# Box-less objects: the model decides existence / kind, code measures. One entry for both callers:
#   - the return path: a stage-5 "missing" finding with no id at its place, or a wall / ceiling structure major
#     (supervise/route.py existence_requests -> ledger.append_request owner seed -> boxless_requests -> boxless_entry);
#   - stage 1: a stage-1 list row with no detector box (inventory_list.json "boxless", stage1/rgbd_scene/prep_inputs.py
#     list path) -> boxless_list_requests -> boxless_entry from run_all.
# Per request: ONE proposal call (ask.boxless_prompt: present / separate object / name / sim_role / rests / a rectangle per
# photo) -> write.keep_rule (the stage-1 drop rules) -> surfaces.boxless_box (code: measure.region_box / thin_wall_box, else estimated)
# -> checks (majority inside a kept box of the same kind = duplicate_of; centre off the floor plate = outside_room) -> a
# seed_add edit (write.BOXLESS_RULE) -> write.apply_seed_edits on a copy of objects.pkl -> op line add_object + the
# request's status. Every request ends in exactly one BOXLESS_END_STATES value with its reason.
BOXLESS_END_STATES = ("added", "added_estimated", "not_present", "not_an_object", "absent_by_rule", "duplicate_of_kept",
                      "inside_kept_object",  # refused, mostly inside a kept / built object (no support)
                      "outside_room", "no_place", "refused_by_write", "no_answer",
                      "split_requested")  # count evidence -> split of the kept box
BOXLESS_ADDED = ("added", "added_estimated")
_REST_RELATION = {"floor": "on", "on_furniture": "on", "wall": "attached", "ceiling": "attached"}


def boxless_requests(scene_dir) -> list[dict]:
    """The seed owner's reader (supervise/ledger.py OWNER_READERS["seed"]): every existence request still waiting for owner
    seed (ledger.pending_requests(scene, "seed") = this run's rows + the rows carried in from the previous run) -> 3b requests
    {id, name, seen [{frame, where}], frames, defect, source}. A seed row without the existence payload is not a box-less add
    and is left to its status."""
    from litereality_agent.pipeline.supervise import ledger as L
    out = []
    for r in L.pending_requests(scene_dir, "seed"):
        ex = r.get("existence")
        if not ex or r.get("op") not in (None, "add_object"):   # back-route rows are
            continue                                           # backroute_requests' (they carry no existence payload)
        out.append({"id": r["id"], "name": ex["name"], "seen": [dict(x) for x in ex["seen"]],
                    "frames": list(r.get("frames") or []), "defect": r.get("defect", ""), "source": r.get("source", "")})
    return out


def boxless_list_requests(folder) -> tuple[list[dict], list[dict]]:
    """Stage 1: the list rows without a detector box (<input folder>/inventory_list.json "boxless") -> (requests to ask, rows
    closed without a call). Closed without a call: write.keep_rule drops (role_agent / role_clutter / below_min_frames on the
    list's own frames) and the not-stage-2 roles (surface_item / structure, as write.props_edits). No list -> ([], [])."""
    from . import write as W
    p = Path(folder) / W.PROPS_LIST_FILE if folder else None
    if p is None or not p.is_file():
        return [], []
    asks, closed = [], []
    for k, b in enumerate(json.loads(p.read_text()).get("boxless") or []):
        frames = sorted({int(x) for x in b.get("frames") or []})
        rid = f"L-{k:03d}"
        keep = W.keep_rule({"sim_role": b.get("sim_role"), "evidence": {"frames": frames}})
        head = {"id": rid, "name": (b.get("names") or [b.get("kind") or ""])[0] or b.get("kind", ""), "kind": b.get("kind"),
                "sim_role": b.get("sim_role"), "frames": frames}
        if keep["state"] == "dropped":
            closed.append({**head, "end_state": "absent_by_rule", "why": keep})
        elif b.get("sim_role") in W.NOT_OBJECT_ROLES:
            closed.append({**head, "end_state": "absent_by_rule", "why": {"rule": "not_stage2", "sim_role": b.get("sim_role")}})
        else:
            asks.append({**head, "seen": [{"frame": f, "where": ""} for f in frames],
                         "defect": "listed by the stage-1 list without a box: " + "; ".join(b.get("names") or [])[:300],
                         "source": f"stage1_list:{p}"})
    return asks, closed


def _spread(frames: list[int], n: int) -> list[int]:
    """At most n of the frames, spread over the list (first, ..., last); the order of the list is kept."""
    if len(frames) <= n:
        return list(frames)
    return [frames[round(i * (len(frames) - 1) / (n - 1))] for i in range(n)] if n > 1 else frames[:1]


def _rect_px(frac: list[float], m: dict) -> list[float]:
    """A rectangle in fractions of the shown photo -> the jpg-pixel rectangle (capture orientation) through ask.to_original."""
    W_, H_ = m["size"]
    pts = [ask.to_original((x * W_, y * H_), m) for x in (frac[0], frac[2]) for y in (frac[1], frac[3])]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _kind(name: str) -> str | None:
    """The LR-A category a kind word names (write.open_category nearest form, ALIASES), lower case; None = an open name."""
    from . import write as W
    oc = W.open_category(name or "", nearest=True)
    return oc[0].lower() if oc and oc[0] in W.CANONICAL_PREFIXES else None




# When the fix round runs on a room that was
# built after the seed (built_objects = built_room_objects: its room_layout.json objects; the author stage may already have built
# props the seed room does not hold), a box-less add whose box an
# object of the built room already covers is not added: each centre inside the other's box grown by BUILT_GROW_M (POST-HOC:
# the first form, the new centre inside the built box only, let wall-long decoration props such as panel joints "cover"
# a grill, a hoist and a keyboard), or 3D IoU >= BUILT_IOU. Position only (the author's names differ from the QC words). [arbitrary] values.
BUILT_GROW_M = 0.10   # [arbitrary]
BUILT_IOU = 0.25      # [arbitrary]


def _built_obbs(glb) -> dict:
    """(A rotated thin panel's axis-aligned box is far larger than the panel and lets duplicates
    through.) {object id: oriented box} from the built room's own GLB =
    every mesh under the node named by the id (glTF Y-up -> Z-up), evidence.yaw_obb (min-area footprint rectangle, z range).
    No GLB / trimesh -> {} (AABB fallback)."""
    import numpy as np
    try:
        import trimesh
    except ImportError:
        return {}
    from .evidence import yaw_obb
    glb = Path(glb)
    if not glb.is_file():
        return {}
    sc = trimesh.load(str(glb), force="scene")
    ch = sc.graph.transforms.children
    out = {}
    for n0 in sc.graph.nodes:
        if n0 not in ch:   # only group / object nodes with children
            continue
        V, st = [], [n0]
        while st:
            x = st.pop()
            st += list(ch.get(x, []))
            M, g = sc.graph.get(x)
            if g is not None and g in sc.geometry and hasattr(sc.geometry[g], "vertices"):
                v = np.asarray(sc.geometry[g].vertices)
                V.append(trimesh.transform_points(v[:: max(1, len(v) // 400)], M))
        if V:
            P = np.concatenate(V)
            o = yaw_obb(np.c_[P[:, 0], -P[:, 2], P[:, 1]])
            out[str(n0)] = {"center": [float(x) for x in o["center"]], "size": [float(x) for x in o["size"]], "yaw": float(o["yaw"]),
                            "parts": [_part_obb(Pi) for Pi in V if len(Pi) >= 4]}  # what the prop really fills
    return out


def _part_obb(Pg) -> dict:
    """One mesh part (glTF coordinates) -> its oriented box in the room frame (evidence.yaw_obb)."""
    import numpy as np

    from .evidence import yaw_obb
    o = yaw_obb(np.c_[Pg[:, 0], -Pg[:, 2], Pg[:, 1]])
    return {"center": [float(x) for x in o["center"]], "size": [max(float(x), 0.005) for x in o["size"]], "yaw": float(o["yaw"])}


def share_inside(box: dict, other: dict, grow: float = 0.0) -> float:
    """Share of `box`'s 27-point grid (centre, face centres, edges, corners at half size) inside `other` (oriented) grown."""
    import math as _m

    import numpy as np

    from . import surfaces as S
    c = np.asarray(box["center"], float)
    y = _m.radians(float(box["yaw"]))
    ax, ay = np.array([_m.cos(y), _m.sin(y), 0.0]), np.array([-_m.sin(y), _m.cos(y), 0.0])
    sz = [float(x) for x in box["size"]]
    P = np.array([c + a * sz[0] / 2 * ax + b * sz[1] / 2 * ay + np.array([0, 0, d * sz[2] / 2])
                  for a in (-1, 0, 1) for b in (-1, 0, 1) for d in (-1, 0, 1)])
    return float(S.in_obb(P, other, grow=grow).mean())


# A new box whose centre is inside a kept seed box or a built
# object, or more than half of it inside one, is refused whatever the kind, unless the thing rests ON that object (rests
# on_furniture and the support code chose that box, or its bottom is at / above that object's top - SUPPORT_TOL_M).
def inside_kept(box: dict, kept: dict, support_box: str | None, rests: str | None) -> dict | None:
    import numpy as np

    from . import surfaces as S
    c = np.asarray(box["center"], float)[None]
    bottom = float(box["center"][2]) - float(box["size"][2]) / 2
    for n_, b in sorted(kept.items()):
        parts = b.get("parts") or [b]   # a built prop fills only its parts (a monitor on a stand is not
        share = max(share_inside(box, q) for q in parts)   # the empty space beside the stand)
        cin = any(bool(S.in_obb(c, q)[0]) for q in parts)
        if not (cin or share > 0.5):
            continue
        top = float(b["center"][2]) + float(b["size"][2]) / 2
        if (rests == "on_furniture" and support_box == n_) or bottom >= top - S.SUPPORT_TOL_M:
            continue   # rests on it (support relation)
        return {"id": n_, "share_inside": round(share, 3), "centre_inside": cin, "by_parts": "parts" in b}
    return None


def built_room_objects(room_dir) -> dict:
    """The objects of a BUILT room (authored room dir): <room_dir>/../room_preview/room_layout.json "objects" (the author's
    props live there; Room.py SHELL holds only the seed boxes) -> {id: AABB box {center, size, yaw 0}}; shell / openings
    (category wall / floor / ceiling / door / window / opening) left out. Missing file -> {}."""
    p = Path(room_dir).parent / "room_preview" / "room_layout.json"
    if not p.is_file():
        return {}
    obb = _built_obbs(Path(room_dir).parent / "room_preview" / "Room.glb")  # oriented, from the GLB
    out = {}
    for o in json.loads(p.read_text()).get("objects") or []:
        if str(o.get("category") or "").lower() in ("wall", "floor", "ceiling", "door", "window", "opening"):
            continue
        lo, hi = o.get("bbox_min"), o.get("bbox_max")
        if str(o["id"]) in obb:
            out[str(o["id"])] = {**obb[str(o["id"])], "category": str(o.get("category") or "")}
        elif lo and hi:
            out[str(o["id"])] = {"center": [(float(a) + float(b)) / 2 for a, b in zip(lo, hi)],
                                 "size": [max(float(b) - float(a), 0.01) for a, b in zip(lo, hi)], "yaw": 0.0}
    return out


def _same_thing(box: dict, b: dict) -> bool:
    """(POST-HOC: a "most of the new box inside the prop's grown box" test matched a cup to a
    monitor and a mat to a robot, and still missed a rotated partition.) The new box
    and the built object are one thing when their longest horizontal sides and their heights are within a factor 2 AND the new
    centre lies inside the object's oriented box grown by half the new box's thinner horizontal side + BUILT_GROW_M."""
    import numpy as np

    from . import surfaces as S
    lb, lp = max(float(x) for x in box["size"][:2]), max(float(x) for x in b["size"][:2])
    hb, hp = float(box["size"][2]), float(b["size"][2])
    if not (0.5 <= lb / max(lp, 1e-6) <= 2.0 and 0.5 <= hb / max(hp, 1e-6) <= 2.0):
        return False
    g = min(float(x) for x in box["size"][:2]) / 2 + BUILT_GROW_M
    return bool(S.in_obb(np.asarray(box["center"], float)[None], b, grow=g)[0])


SMALL_M = 0.5  # [arbitrary] longest horizontal side under which two things are "small"


def _small_other_word(box: dict, b: dict, name: str | None, oid: str | None = None) -> bool:
    """(A smoke detector was 'covered' by a downlight.) When both the new box and the
    built object are small (longest horizontal side < SMALL_M) the guard needs the same word (stage-5 word: review.sc_word of the
    answer's name vs the object's category, the place-match vocabulary); a small thing of another word is another thing."""
    from litereality_agent.pipeline.supervise import review as RV
    if not name or not (b.get("category") or oid):
        return False
    if max(float(x) for x in box["size"][:2]) >= SMALL_M or max(float(x) for x in b["size"][:2]) >= SMALL_M:
        return False
    import re as _re
    w1 = RV.sc_word("other", name)
    # the object's words = its category AND its id split at CamelCase / digits ("CuttingBoard" -> cutting board)
    ws = {RV.sc_word("other", str(b.get("category") or "").replace("_", " "))}
    if oid:
        ws.add(RV.sc_word("other", " ".join(_re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", _re.sub(r"\d+", " ", str(oid)))).lower()))
    ws.discard("")
    return not any(w1 == w2 or set(w1.split()) & set(w2.split()) for w2 in ws)


THIN_M = 0.05  # a built object thinner than this on one side is widened for the guard


def _widen_thin(b: dict, box: dict) -> dict:
    """A copy of built object `b` whose sides under THIN_M take the new box's thinnest side (the author's CuttingBoard is 0.01 m
    thin, so no overlap test could see the cutting-board box laid on it)."""
    t = min(float(x) for x in box["size"])
    if min(float(x) for x in b["size"]) >= THIN_M:
        return b
    return {**b, "size": [max(float(x), t) if float(x) < THIN_M else float(x) for x in b["size"]]}


def covered_by_built(box: dict, built: dict, seed_names: set, name: str | None = None) -> dict | None:
    """{"id", "how"} of the built-room object (not a seed box: those are the majority check's) that covers `box`, else None."""
    import numpy as np

    from litereality_agent.pipeline.supervise import ledger as L
    from . import surfaces as S
    c = np.asarray(box["center"], float)[None]
    best = None
    for n_, b in sorted(built.items()):
        if n_ in seed_names or _small_other_word(box, b, name, n_):  # small things of different words
            continue                                                  # never cover each other (all three tests below)
        b = _widen_thin(b, box)  # a 1 cm cutting board must still be able to cover a box laid on it
        if bool(S.in_obb(c, b, grow=BUILT_GROW_M)[0]) and bool(S.in_obb(np.asarray(b["center"], float)[None], box,
                                                                         grow=BUILT_GROW_M)[0]):
            return {"id": n_, "how": f"each centre inside the other's box grown {BUILT_GROW_M} m"}
        iou = float(L.box_iou3d(box, b))
        if iou >= BUILT_IOU and (best is None or iou > best[1]):
            best = (n_, iou)
        if _same_thing(box, b) and (best is None or best[1] < BUILT_IOU):  # rotated thin panel etc.
            best = (n_, 0.0, "same")
    if best and len(best) == 3:
        return {"id": best[0], "how": "a thing of the same size class (longest side and height within x2) whose oriented box, grown "
                                      f"by half the new box's thinner side + {BUILT_GROW_M} m, holds the new centre"}
    return {"id": best[0], "how": f"3D IoU {best[1]:.2f}"} if best else None


def same_kind_seed(box: dict, kind: str | None, majority: dict | None, seed: dict, cats: dict) -> dict | None:
    """boxless_entry's duplicate test against the seed boxes: {"id", "why"} of the seed box of the SAME kind (run._kind of the
    answer name == the box's category) that already models this box-less row, else None. (a) the majority of the row's measured
    points lies inside it (share_inside), or (b) (POST-HOC, one development room: a second view of a bed, points split over
    two boxes so no majority, became a second bed) the row's box lies with >= SUPPORT_OVERLAP of the
    smaller footprint on that box (layout/graph.footprint_overlap; 0.25 = the layout's own support fraction, no new number).
    Two things of one kind do not share a quarter of their footprint, so it is the same object; the
    largest share wins. Rows of another or no kind (blanket on a bed, mouse on a table) are never matched."""
    from litereality_agent.pipeline.scene_init.layout.graph import SUPPORT_OVERLAP, footprint_overlap
    if not kind:
        return None
    if majority and kind == cats.get(majority["id"]):
        return {"id": majority["id"], "why": {"share_inside": majority["share"]}}
    best = None
    for n_, b in seed.items():
        if cats.get(n_) != kind:
            continue
        share = float(footprint_overlap(box, b))
        if share >= SUPPORT_OVERLAP and (best is None or share > best[1]):
            best = (n_, share)
    if best is None:
        return None
    return {"id": best[0], "why": {"rule": "same_kind_footprint", "footprint_share": round(best[1], 3),
                                   "threshold": SUPPORT_OVERLAP}}


BOXLESS_WORKERS = 5  # box-less questions at once (Codex sessions); 5 = the width seen with 0 limit errors
#   (> 5 not measured); arbitrary within that evidence


def boxless_entry(requests: list[dict], *, shell: dict, capture, objects_pkl, out, mock=None, ledger_root=None,
                  session: str = "3b", prior_edits: list | None = None, manifest_path=None, log=print,
                  built_objects: dict | None = None, held_objects: dict | None = None, count_rows=None) -> dict:
    """The box-less add (section comment above). shell = Z-up {walls, floor, floor_z, ceiling_z, objects} of the room the requests
    are about (its SHELL boxes = the boxes the pipeline already has); capture = the frame copy (frame_*.jpg / json, depth,
    conf); objects_pkl = the PRE-seed objects.pkl (no provenance: write.apply_seed_edits only verifies on a pkl that already
    went through seed_edit) the edits are checked against (copied, never written); mock = callable(request,
    maps) -> answer (0-call stub) or {request id: answer}; ledger_root = the scene whose requests / op log this call owns
    (None: no status / op lines, e.g. a stage-1 call outside a run); prior_edits = the edits the same writer applies BEFORE
    these (run_all: every edit above it; the fix round: the run's seed_edits.json edits_input), checked with them so the
    allocated names are the names finally written; manifest_path = the injection manifest run_for_scan used. Writes only
    under `out`. held_objects = {id: box + category} of the objects the same writer adds before these (run_all: its
    seed_add edits) - read ONLY by the duplicate test (covered_by_built): the same thing twice is not added; a thing inside or on
    such an object (a cucumber on a cutting board) is not refused by them. count_rows
    (supervise/review.py count rows, route.COUNT_ROW_KEYS) = the photos show more things of a kind than are built: an add on a
    kept box of the SAME kind is then not a duplicate but the sign that the box holds two (end state split_requested -> the
    fix round's back-route split of that box); an add inside a kept box of ANOTHER kind is not refused (a second washer in a
    built-in's niche); without count evidence both stay refused. An add that ENCLOSES kept boxes (enclosed_by: a
    built-in / shell around machines) is never refused by inside_kept (recorded "encloses").
    -> {"rows", "edits", "write_check", "counts", "calls"}."""
    import pickle
    import shutil

    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.supervise import ledger as L

    from . import write as W
    out = Path(out)
    (out / "vlm").mkdir(parents=True, exist_ok=True)
    scan = Scan(str(capture))
    have = set(int(i) for i in scan.indices())
    seed = {n: {k: o[k] for k in ("center", "size", "yaw")} for n, o in (shell.get("objects") or {}).items()}
    cats = {n: str(o.get("category") or re.sub(r"\d+$", "", n)).lower() for n, o in (shell.get("objects") or {}).items()}
    rows, edits, calls = [], [], 0

    def answer_of(q, maps):
        if callable(mock):
            return mock(q, maps)
        return (mock or {}).get(q["id"], {"present": "unsure", "why": "mock: no answer for this request"})

    def counted(res) -> int:
        return 0 if (res["meta"].get("mock") or res["meta"].get("reused")) else 1

    def ask_one(q) -> dict:
        """The question part of one request (render + ask + one re-ask of a malformed answer); no shared state is
        written here (own call dir per request id), so up to BOXLESS_WORKERS run at once."""
        wh: dict = {}
        for x in q.get("seen") or []:
            wh.setdefault(int(x["frame"]), x.get("where") or "")
        shown = _spread([f for f in wh if f in have], ask.N_VIEWS)
        if not shown:
            return {"shown": shown}
        images = [ask.render(scan, f, seed, []) for f in shown]
        prompt = ask.boxless_prompt(q["name"], q.get("defect", ""), len(shown), [wh[f] for f in shown], W.SIM_ROLES)
        stub_q = {**q, "where_by_frame": {str(f): wh[f] for f in shown}}
        cd = out / "vlm" / ("call_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", q["id"]))
        res = ask.ask(cd, images, prompt, mock=True if mock is not None else None,
                      mock_answer=(lambda maps, qq=stub_q: answer_of(qq, maps)), role="seed_boxless")
        n = counted(res)
        chk = ask.boxless_check(res["parsed"], len(shown), W.SIM_ROLES)
        got = {"shown": shown, "images": images, "asked": 1}
        if not chk["ok"]:   # one re-ask of a malformed answer (the review.sceneqc / qc_check pattern)
            text = (prompt + "\nYour previous answer did not follow the format: " + "; ".join(chk["bad"][:12])
                    + ". Answer again for the same photos, every key.")
            res2 = ask.ask(cd.with_name(cd.name + "_reask"), images, text, mock=True if mock is not None else None,
                           mock_answer=(lambda maps, qq={**stub_q, "_reask": True}: answer_of(qq, maps)), role="seed_boxless")
            n += counted(res2)
            chk2 = ask.boxless_check(res2["parsed"], len(shown), W.SIM_ROLES)
            got.update(asked=2, first_bad=chk["bad"])
            chk = chk2 if (chk2["ok"] or len(chk2["bad"]) < len(chk["bad"])) else chk
        return {**got, "chk": chk, "calls": n}

    # The questions go out BOXLESS_WORKERS at
    # once; the answers are applied below one by one in the
    # order of `requests` (Executor.map keeps it), never in finish order, so rows / edits / names equal the one-by-one code.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(BOXLESS_WORKERS, len(requests)))) as _ex:
        answered = list(_ex.map(ask_one, requests))
    for q, got in zip(requests, answered):
        r = {"id": q["id"], "name": q["name"], "source": q.get("source", ""), "frames_requested": list(q.get("frames") or [])}
        rows.append(r)
        shown = got["shown"]
        r["frames_shown"] = shown
        if not shown:
            r.update(end_state="no_answer", why={"frames": "none of the request's frames is in the capture copy"})
            continue
        images, chk = got["images"], got["chk"]
        calls += got["calls"]
        r["asked"] = got["asked"]
        if "first_bad" in got:
            r["first_bad"] = got["first_bad"]
        a = chk["answer"]
        r["answer"], r["bad"] = a, chk["bad"]
        if a.get("present") != "yes":
            r.update(end_state="not_present" if a.get("present") in ("no", "unsure") else "no_answer",
                     why={"present": a.get("present"), "model_why": a.get("why"), "bad": chk["bad"]})
            continue
        if a.get("separate_object") is not True:
            r.update(end_state="not_an_object", why={"part_of": a.get("part_of"), "model_why": a.get("why"),
                                                     "next_owner": "shell / stage-3 surface item" if a.get("part_of") in
                                                     ("wall", "floor", "ceiling") else "the object it belongs to (parts)"})
            continue
        marked = [shown[k - 1] for k in sorted({k for bx in (a.get("instances") or {"A": a["boxes"]}).values() for k in bx})]
        # The role rule runs per label (one answer may label a hoist and a robot), with that label's own name / sim_role / rests
        # when the answer gives them (ask.boxless_check "label_info"), else the answer's.
        inst = a.get("instances") or {"A": a["boxes"]}
        info = a.get("label_info") or {}
        lab_a = {lab: {"name": (info.get(lab) or {}).get("name") or a["name"],
                       "sim_role": (info.get(lab) or {}).get("sim_role") or a["sim_role"],
                       "rests": (info.get(lab) or {}).get("rests") or a["rests"]} for lab in inst}
        lab_keep = {lab: W.keep_rule({"sim_role": lab_a[lab]["sim_role"], "evidence": {"frames": [shown[k - 1] for k in sorted(bx)]}})
                    for lab, bx in inst.items()} if info else {}
        keep = W.keep_rule({"sim_role": a["sim_role"], "evidence": {"frames": marked}})
        if (keep["state"] == "dropped" and not info) or (info and all(k_["state"] == "dropped" for k_ in lab_keep.values())):
            r.update(end_state="absent_by_rule", why=keep)
            continue
        if not marked:
            r.update(end_state="no_place", why={"boxes": "no rectangle in any photo", "bad": chk["bad"]})
            continue
        # one answer may label several separate things (ask.boxless_check "instances", one rectangle per
        # thing per photo); each label is measured on its own and every agreeing photo group of every label is a thing of its
        # own (rows <request>.<k>). An answer with one thing = label "A".
        many = len(inst) > 1
        things = []
        for lab, bx in inst.items():
            if lab_keep.get(lab, {}).get("state") == "dropped":
                things.append({"label": lab, "dropped": lab_keep[lab]})
                continue
            sights = [{"frame": shown[k - 1], "rect_px": _rect_px(bx[k], images[k - 1][1])} for k in sorted(bx)]
            try:
                mb = S.boxless_box(sights, capture, shell, seed, lab_a[lab]["rests"])
            except S.NoPlace as e:
                things.append({"label": lab, "noplace": e})
                continue
            extra = mb.pop("others", None) or []
            things += [{"label": lab, "mb": m_} for m_ in [mb] + extra]
        for k_, th in enumerate(things):
            if k_ == 0:
                rk = r
            else:
                rk = {"id": f"{q['id']}.{k_ + 1}", "name": q["name"], "source": q.get("source", ""),
                      "frames_requested": list(q.get("frames") or []), "frames_shown": shown, "asked": 0, "answer": a,
                      "bad": chk["bad"], "split_of": q["id"]}
                rows.append(rk)
            if many:
                rk["instance_label"] = th["label"]
            la = lab_a[th["label"]]   # this label's name / sim_role / rests (= the answer's unless label_info)
            if "dropped" in th:
                rk.update(end_state="absent_by_rule", why=th["dropped"])
                continue
            if "noplace" in th:
                e = th["noplace"]
                rk.update(end_state="no_place", why={"measure": str(e)})
                if getattr(e, "record", None) is not None:  # the per-frame record is kept on this path too
                    rk["measure_record"] = e.record
                continue
            mb_k = th["mb"]
            if la["sim_role"] == "soft_item":   # relation first (on its bed / sofa host), class range, then the checks below
                _nb, _src, _rec = S.soft_on_host(mb_k["box"], mb_k["size_source"], la["name"], la["rests"], seed)
                mb_k["record"]["soft_host"] = _rec
                if _rec.get("applied"):
                    mb_k = {**mb_k, "box": _nb, "size_source": _src}
            rk["measure"] = {k: mb_k[k] for k in ("box", "size_source", "method", "majority")}
            rk["measure_record"] = mb_k["record"]
            maj = mb_k["majority"]
            same = same_kind_seed(mb_k["box"], _kind(la["name"]), maj, seed, cats)  # + footprint on a same-kind box
            cev = count_evidence(count_rows, _kind(la["name"]), marked)   # back-route
            if same and cev:
                rk.update(end_state="split_requested", why={"rule": "count_evidence_over_duplicate", "kept": same["id"],
                                                           **same["why"], **cev, "category": _kind(la["name"]),
                                                           "next_owner": "seed back-route: split of the kept box"})
                continue
            if same:
                iou = L.box_iou3d(mb_k["box"], seed[same["id"]])
                keep = W.keep_rule({"sim_role": la["sim_role"], "evidence": {"frames": marked},
                                    "duplicate_of": {"id": same["id"], "iou": round(float(iou), 3)}})
                rk.update(end_state="duplicate_of_kept", why={**keep, **same["why"],
                                                             "next_owner": "stage 2 (the kept object's asset / placement)"})
                continue
            cov = covered_by_built(mb_k["box"], {**(built_objects or {}), **(held_objects or {})}, set(seed),
                                   la["name"])  # + held_objects
            if cov:
                rk.update(end_state="duplicate_of_kept", why={"rule": "covered_by_built_room", **cov,
                                                             "next_owner": "none: the built room already holds it"})
                continue
            kept_all = {**seed, **{k: v for k, v in (built_objects or {}).items() if k not in seed}}
            enc = enclosed_by(mb_k["box"], kept_all)   # back-route: a host around kept boxes is no thing inside them
            if enc:
                rk["encloses"] = enc
            ins = inside_kept(mb_k["box"], {k: v for k, v in kept_all.items() if k not in enc},
                              (mb_k["record"].get("support") or {}).get("box"), la["rests"])
            if ins and cev and cats.get(ins["id"]) != _kind(la["name"]):   # back-route: another kind's box holds it
                rk["inside_kept_with_count_evidence"] = {**ins, **cev}
                ins = None
            if ins:
                rk.update(end_state="inside_kept_object", why={"rule": "inside_kept_object", **ins,
                                                              "next_owner": "none: a kept / built object already fills that place"})
                continue
            inr_ = mb_k["record"].get("in_room") or {}  # a wall item is checked against the wall line
            if inr_.get("value") is False:
                rk.update(end_state="outside_room", why={"rule": "outside_room", "value": {"centre": mb_k["box"]["center"],
                                                        "check": "failed: " + str(inr_.get("check"))}})
                continue
            role = la["sim_role"]
            # the name = the name owner write.open_category in its box-less mode;
            # on_wall = CODE-measured (boxless_box record "on_wall"), the model's rests only the proposal (both recorded). nearest
            # (LR-A alias / head noun) only for furniture / appliance: a prop is never written under a furniture category by an
            # alias (write.props_edits rule); an exact closed-list name is taken for every role. POST-HOC.
            on_wall = bool((mb_k["record"].get("on_wall") or {}).get("value"))
            oc = W.open_category(la["name"] or q["name"] or "", nearest=role in ("furniture", "appliance"), on_wall=on_wall)
            if oc is None:
                rk.update(end_state="absent_by_rule", why={"rule": "no_usable_name", "value": {
                    "name": la["name"], "rests": la["rests"], "on_wall": mb_k["record"].get("on_wall"),
                    "why": "no alphabetic word, or a wall-mounted name whose box code measured on a wall (LR-A author's / "
                           "$LR_AUDIT_WALL_NAMES)"}})
                continue
            cat, nrule = oc if oc[1] == W.OPEN_NEAREST_RULE else (oc[0], W.BOXLESS_RULE)
            ed = {"op": "seed_add", "candidate_id": f"boxless:{rk['id']}", "category": cat, "name_rule": nrule,
                  "provenance": "seed_add", "box": mb_k["box"],
                  "decided_by": "seed_edit/run.py boxless_entry (box-less add)", "decision_source": "boxless_3b",
                  "evidence": {"request": q["id"], "source": q.get("source", ""), "name": la["name"], "sim_role": role,
                               "rests": la["rests"], "frames": marked, "size_source": mb_k["size_source"], "method": mb_k["method"]}}
            rk["edit"] = ed
            edits.append(ed)
    # write check: write.py's own checks on a COPY of the seed objects.pkl 
    wc = out / "write_check"
    wc.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(objects_pkl, wc / "objects.pkl")
    ext = Path(objects_pkl).with_name("objects.extracted.pkl")
    if ext.is_file():   # names are allocated after the original scan's names (write._index_start)
        shutil.copyfile(ext, wc / "objects.extracted.pkl")
    pre = pickle.load(open(wc / "objects.pkl", "rb"))
    if any("provenance" in o for o in pre):
        raise ValueError(f"{objects_pkl} already went through seed_edit: the write check needs the pre-seed objects.pkl "
                         "(+ prior_edits); write.apply_seed_edits would only verify")
    before = {o.get("object_type") for o in pre}
    prior = list(prior_edits or [])
    wres = W.apply_seed_edits(wc / "objects.pkl", prior + edits, wc / "objects.seed.pkl", manifest_path=manifest_path,
                              source="seed_edit/run.py boxless_entry (write check)") if edits else \
        {"summary": {"edits": 0}, "resolved": [], "added": []}
    by_edit = {ed["candidate_id"]: res_ for ed, res_ in zip(edits, wres["resolved"][len(prior):])}
    accepted, inv_items = [], []
    for r in rows:
        ed = r.get("edit")
        if not ed:
            continue
        res_ = by_edit[ed["candidate_id"]]
        if res_["decision"] != "applied":
            r.update(end_state="refused_by_write", why={"write": res_["decision"], "reason": res_.get("reason")})
            continue
        new = res_["names"][0]
        est = any(x != "measured" for x in ed["evidence"]["size_source"])
        r.update(end_state="added_estimated" if est else "added", new_id=new, new_id_was_present=new in before)
        rests = ed["evidence"]["rests"]
        parent = "Floor0" if rests == "floor" else None
        f1 = (r.get("measure_record") or {}).get("F1") or {}
        if rests == "wall" and isinstance(f1.get("wall_index"), int):   # thin_wall_box indexes the wall list: back to the SHELL name
            wl = list(shell.get("walls") or {})
            parent = wl[f1["wall_index"]] if f1["wall_index"] < len(wl) else None
        item = {"id": new, "name": ed["evidence"]["name"],
                "build_tag": ed["category"] if ed["category"] in W.CANONICAL_PREFIXES else W.PROPS_TAG,
                "sim_role": ed["evidence"]["sim_role"], "keep": {"state": "kept", "rule": None, "value": None},
                "box": {**ed["box"], "size_source": list(ed["evidence"]["size_source"])},
                "relation": {"kind": _REST_RELATION.get(rests), "parent_id": parent, "source": "mllm"},
                "evidence": {"source_boxes": [], "frames": list(ed["evidence"]["frames"])}, "op_ids": []}
        if ledger_root is not None:
            op = L.append_op(ledger_root, {"stage": "seed", "session": session, "op": "add_object", "object_id": new,
                                           "issue_id": str(r.get("split_of") or r["id"]), "before": None,
                                           "after": {"box": ed["box"], "size_source": ed["evidence"]["size_source"],
                                                     "category": ed["category"], "method": ed["evidence"]["method"]}})
            r["op_id"] = op["id"]
            item["op_ids"] = [op["id"]]
        r["inventory_item"] = item
        r["inventory_errors"] = L.validate_stage_file("inventory", {"version": 1, "items": [item]})
        inv_items.append(item)
        accepted.append(ed)
    added_ids = {str(r.get("split_of") or r["id"]) for r in rows if r.get("end_state") in BOXLESS_ADDED}
    for r in rows:
        if ledger_root is not None and not r.get("split_of") and str(r["id"]).startswith(("R-", L.CARRIED_PREFIX)):
            st = "acted" if str(r["id"]) in added_ids else "refused"
            L.mark(ledger_root, r["id"], st, f"3b boxless_entry: {r.get('end_state')} "
                   + json.dumps(r.get("why") or {"new_id": r.get("new_id")}, ensure_ascii=False, default=str)[:300], by="seed")
    counts = {s_: sum(1 for r in rows if r.get("end_state") == s_) for s_ in BOXLESS_END_STATES}
    counts.update(requests=sum(1 for r in rows if not r.get("split_of")),
                  split_rows=sum(1 for r in rows if r.get("split_of")), without_end_state=[r["id"] for r in rows if r.get("end_state") not in BOXLESS_END_STATES],
                  reasked=sum(1 for r in rows if r.get("asked") == 2), calls=calls)
    rec = {"session": session, "params": {"N_VIEWS": ask.N_VIEWS, "FREE_TOL_M": S.FREE_TOL_M,
                                          "estimate_rule": S.BOXLESS_SIZE_RULE, "keep_params": W.KEEP_PARAMS},
           "counts": counts, "rows": rows, "write_check": {"dir": str(wc), "summary": wres["summary"], "prior_edits": len(prior),
                                                           "prior_names_added": [n for n in wres.get("added") or []
                                                                                 if n not in {r_.get("new_id") for r_ in rows}]},
           "inventory_items": inv_items}
    (out / "boxless_record.json").write_text(json.dumps(rec, indent=1, default=S._js, ensure_ascii=False))
    (out / "boxless_edits.json").write_text(json.dumps(accepted, indent=1, default=S._js))
    log(f"  [seed-edit] 3b box-less: {len(rows)} request(s) -> " + ", ".join(f"{k} {v}" for k, v in counts.items()
                                                                            if isinstance(v, int) and v))
    return {"rows": rows, "edits": accepted, "write_check": rec["write_check"], "counts": counts, "calls": calls}


# ══ the per-object back-route to the stage-1 owner (route.QC_OPS split / rebox / reask_identity /
# remove_object) ════════════════════════════════════════════════════════════════════════════════════════════════════════
# Example: one box drawn around two washers made them one object; that must be corrected too. A later stage (stage-4 / 5 QC,
# count rows, the physics judge) that finds a STAGE-1 cause of one object sends that object back here; this owner answers
# with its OWN stage-1 operations on that one object (no new mechanism): the split count question among code candidates
# (_split_choice -> correct.split_candidates), the size step on one box (_mask_resizes), the box-less question for its kind
# (boxless_entry), the scan check of a removal (correct.own_points_frames). The edits go through write.apply_seed_edits on a
# copy of the pre-seed objects.pkl after the run's own seed edits (the names written are the names the seed stage would
# write); the build of only the changed ids is orchestrate.SeedOwner.build. Questions of one pass run BACKROUTE_WORKERS at
# once; answers are applied in request order (deterministic).
BACKROUTE_END_STATES = ("split", "split_no_candidate", "split_undecided", "reboxed", "rebox_no_edit", "removed",
                        "remove_refused_own_points", "identity_confirmed", "identity_replaced", "identity_absent",
                        "identity_unclear", "refused_by_write", "no_box", "no_evidence")
BACKROUTE_WORKERS = BOXLESS_WORKERS  # the same width as the box-less questions (no new number)


def backroute_requests(scene_dir) -> list[dict]:
    """The seed owner's reader of back-route rows (route.BACKROUTE_OPS; ledger.pending_requests(scene, "seed")): -> [{id,
    object_id, op, frames, defect, source, category, need}] in route order (BACKROUTE_OPS, then object id). The row's
    "backroute" payload (ledger SCHEMAS requests.backroute) gives "category" (the count rows' kind) and "need" (photo minus
    built, closed numbers) of a split; rows without it get None / 1."""
    from litereality_agent.pipeline.supervise import ledger as L
    from litereality_agent.pipeline.supervise import route as RT
    out = []
    for r in L.pending_requests(scene_dir, "seed"):
        if r.get("op") not in RT.BACKROUTE_OPS or not r.get("object_ids"):
            continue
        pay = r.get("backroute") or {}
        out.append({"id": r["id"], "object_id": r["object_ids"][0], "op": r["op"], "frames": list(r.get("frames") or []),
                    "defect": r.get("defect", ""), "source": r.get("source", ""), "category": pay.get("category"),
                    "need": int(pay.get("need") or 1)})
    return sorted(out, key=lambda q: (RT.BACKROUTE_OPS.index(q["op"]), q["object_id"], q["id"]))


def count_evidence(count_rows, kind: str | None, frames) -> dict | None:
    """The count rows say the photos show MORE things of `kind` than are built
    (route.count_deficits: >= ledger.AGREE_MIN frames) and the new thing is marked in >= 1 of those frames -> {"frames",
    "need"}; else None. kind = run._kind of a name (closed LR-A category); count row categories are read the same way."""
    if not kind or not count_rows:
        return None
    from litereality_agent.pipeline.supervise import route as RT
    rows = []
    for r in count_rows:
        k = _kind(str(r.get("category") or "")) or str(r.get("category") or "").strip().lower()
        rows.append({**r, "category": k})
    d = RT.count_deficits(rows).get(kind)
    if not d or not set(d["frames"]) & {int(f) for f in frames or []}:
        return None
    return {"count_frames": d["frames"], "need": d["need"]}


def enclosed_by(box: dict, kept: dict) -> list[str]:
    """The kept boxes that `box` ENCLOSES (more
    than half of the kept box inside the new one AND the new one larger) - a host / built-in around them, not a thing inside
    them. Same 27-point share as inside_kept (share_inside); no new number."""
    import numpy as np
    vb = float(np.prod([float(x) for x in box["size"]]))
    return sorted(n_ for n_, b in kept.items()
                  if share_inside(b, box) > 0.5 and vb > float(np.prod([float(x) for x in b["size"]])))


def _own_check(box: dict, ev: dict) -> dict:
    """Removal scan check: the object's own photo-mask points seen in >= 2 views (correct.own_points_frames, A14)."""
    if ev.get("ix") is None:
        return {"certainty": "absent", "n_points": 0, "n_seen": 0, "instances": [], "why": "no mask evidence loaded"}
    return CO.own_points_frames(box, ev["ix"], ev["frames"])


def backroute_entry(requests: list[dict], *, shell: dict, capture, objects_pkl, out, evidence: dict, mock=None,
                    ledger_root=None, session: str = "backroute", prior_edits: list | None = None, manifest_path=None,
                    scan_a=None, log=print, count_rows=None) -> dict:
    """One back-route pass (section comment above). requests = backroute_requests rows; shell = Z-up shell of the judged room
    (its SHELL boxes are the objects as built); evidence = {"P", "N", "frames", "ix", "ids"} of the scan (the box owner's
    load, orchestrate.BoxOwner._evidence; one load per round); scan_a = the frame-A scan dir (photos of the questions);
    objects_pkl = the PRE-seed objects.pkl (copied, never written); prior_edits = the run's own seed edits (a prior resize /
    split of the same box is REPLACED by this one: write allows one edit per box); mock = {"split": {id: recorded answer},
    "reask": callable(request, maps) | {request id: answer}} (0 calls) or None. Writes only under `out`.
    -> {"rows" (one per request, end state in BACKROUTE_END_STATES), "edits", "removed", "born" {new id: parent},
    "write_check", "calls"}."""
    import pickle
    import shutil

    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.supervise import ledger as L

    from . import write as W
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    objs = shell.get("objects") or {}
    boxes = {n: {**{k: o[k] for k in ("center", "size", "yaw")}, "category": str(o.get("category") or "")}
             for n, o in objs.items() if "center" in o and "size" in o}
    fz = float(shell.get("floor_z") or 0.0)
    P, N, frames, ix, ids = (evidence.get(k) for k in ("P", "N", "frames", "ix", "ids"))
    scan = Scan(str(scan_a)) if scan_a else None
    mock = mock if mock is None else dict(mock)
    rows, edits, removed, calls = [], [], [], 0
    prior = list(prior_edits or [])
    n_calls = 0

    def ask_split(q):
        """the question part of a split (one candidate question, own call dir per request)"""
        o = boxes[q["object_id"]]
        if ix is None or P is None:
            return {"row": {"decision": "no_evidence", "why": "no scan / mask evidence loaded"}}
        res, n = _split_choice(q["object_id"], o, [q["object_id"]], boxes, ix, P, N, fz, frames, scan, ids,
                               out / ("call_" + q["id"]), 0, (mock or {}) if mock is not None else None,
                               CO.FREE_NAME, S.is_top_surface(o), log, fit=True)
        return {**res, "calls": n if mock is None else 0}

    from concurrent.futures import ThreadPoolExecutor
    splits = [q for q in requests if q["op"] == "split" and q["object_id"] in boxes]
    with ThreadPoolExecutor(max_workers=max(1, min(BACKROUTE_WORKERS, len(splits) or 1))) as _ex:
        split_ans = dict(zip([q["id"] for q in splits], _ex.map(ask_split, splits)))
    for q in requests:   # applied one by one in request order (deterministic; the questions above ran at once)
        oid = q["object_id"]
        r = {"id": q["id"], "object_id": oid, "op": q["op"], "frames": list(q.get("frames") or []), "source": q.get("source")}
        rows.append(r)
        o = boxes.get(oid)
        if o is None:
            r.update(end_state="no_box", why="no SHELL box of this id in the judged room")
            continue
        if q["op"] == "remove_object":
            own = _own_check(o, evidence)
            r["own_points"] = {k: own.get(k) for k in ("certainty", "n_points", "n_seen", "instances")}
            if own["certainty"] == "closed":
                r.update(end_state="remove_refused_own_points", why="the scan holds this object's own photo-mask points in "
                                                                    ">= 2 views: not removed (asset / identity owner)")
            else:
                r.update(end_state="removed", why=f"own points {own['certainty']}: removal checked by the scan")
                removed.append(oid)
            continue
        if q["op"] == "split":
            a = split_ans.get(q["id"]) or {}
            calls += int(a.get("calls") or 0)
            if a.get("row") is not None:
                row = a["row"]
                st = {"no_evidence": "no_evidence", "no_edit": "split_no_candidate"}.get(row.get("decision"), "split_undecided")
                r.update(end_state=st, why=row.get("why"), record=row)
                continue
            ch, ans, vlm = a["choice"], a["ans"], a["vlm"]
            cats = ans.get("categories") if isinstance(ans.get("categories"), list) else None
            px = [child_prefix(c, oid, o["category"]) for c in cats] if cats and len(cats) == ch["count"] else None
            if px is None or None in px:
                r.update(end_state="split_undecided", why=f"count {ch['count']} but unit categories {cats!r}", vlm=vlm)
                continue
            kids = [dict(c) for c in ch["kids"]]
            sup = SP.unsupported_children(shell, o, kids, px)
            if sup["children"]:
                r.update(end_state="split_undecided", why="split piece(s) the LR-A layout cannot support: "
                         + "; ".join(sup["children"]), vlm=vlm)
                continue
            drop = [e for e in prior if oid in ({e.get("target"), e.get("parent")} | set(e.get("parents") or []))]
            prior = [e for e in prior if e not in drop]
            ed = {"op": "seed_split", "candidate_id": f"backroute:{q['id']}", "parent": oid, "provenance": "seed_split",
                  "children": [{**{k: c[k] for k in ("center", "size", "yaw")}, "category": str(cat), "name_prefix": p_}
                               for c, cat, p_ in zip(kids, cats, px)], "count": ch["count"],
                  "decided_by": ("mock" if mock is not None else "vlm") + " pick among code candidates: " + ch["source"],
                  "decision_source": "vlm", "vlm": vlm,
                  **({"replaces": [{k: e.get(k) for k in ("op", "candidate_id", "target", "parent")} for e in drop]}
                     if drop else {}),
                  "evidence": {"candidate": {k: ch[k] for k in ("id", "count", "source")}, "fit": ch.get("fit"),
                               "parent_box": {k: o[k] for k in ("center", "size", "yaw")}, "request": q["id"],
                               "need": q.get("need"), "category": q.get("category")}}
            r.update(edit=ed, vlm={k: vlm.get(k) for k in ("photo", "count", "categories", "why", "call")})
            edits.append(ed)
            continue
        if q["op"] == "rebox":
            if ix is None:
                r.update(end_state="no_evidence", why="no mask evidence loaded")
                continue
            r_ed, r_rows = _mask_resizes(ix, boxes, fz, [], frames, log=log, asked=set(boxes) - {oid})
            mine = [x for x in r_rows if x.get("item") == f"resize:{oid}"]
            r["record"] = mine[0] if mine else {"why": f"category {o['category']} is not re-sized by the size step "
                                                       f"(correct.RESIZE_SKIP)"}
            if not r_ed:
                r.update(end_state="rebox_no_edit", why=r["record"].get("why"))
                continue
            drop = [e for e in prior if e.get("target") == oid]
            prior = [e for e in prior if e not in drop]
            ed = {**r_ed[0], "candidate_id": f"backroute:{q['id']}",
                  **({"replaces": [{k: e.get(k) for k in ("op", "candidate_id", "target", "parent")} for e in drop]}
                     if drop else {})}
            r["edit"] = ed
            edits.append(ed)
            continue
        if q["op"] == "reask_identity":
            name = re.sub(r"_?\d+$", "", oid).replace("_", " ").strip() or o["category"]
            fr_ = sorted({int(f) for f in q.get("frames") or []})
            rq = {"id": q["id"], "name": name, "seen": [{"frame": f, "where": ""} for f in fr_], "frames": fr_,
                  "defect": "back-route identity question: is this thing here, and what is it?", "source": q.get("source", "")}
            sub = {**shell, "objects": {k: v for k, v in objs.items() if k != oid}}   # its own box left out of the checks
            res = boxless_entry([rq], shell=sub, capture=capture, objects_pkl=objects_pkl, out=out / f"reask_{q['id']}",
                                mock=(mock or {}).get("reask") if mock is not None else None, ledger_root=None,
                                session=f"{session}:reask", prior_edits=prior, manifest_path=manifest_path, log=log)
            calls += int(res.get("calls") or 0)
            br = res["rows"][0] if res["rows"] else {}
            r["boxless"] = {k: br.get(k) for k in ("end_state", "why", "answer", "measure")}
            st = br.get("end_state")
            if st in ("not_present", "not_an_object"):
                own = _own_check(o, evidence)
                r["own_points"] = {k: own.get(k) for k in ("certainty", "n_points", "n_seen")}
                if own["certainty"] == "closed":
                    r.update(end_state="identity_unclear", why="the answer says it is not here, the scan holds its own points")
                else:
                    r.update(end_state="identity_absent", why=f"answer {st}; own points {own['certainty']}: removed")
                    removed.append(oid)
            elif st in BOXLESS_ADDED:
                ans_kind = _kind((br.get("answer") or {}).get("name") or "")
                same = ans_kind is not None and ans_kind == o["category"].lower()
                ed = br.get("edit") or next((e for e in res["edits"] if e["candidate_id"].endswith(q["id"])), None)
                if same or ed is None:
                    r.update(end_state="identity_confirmed", why=f"answer kind {ans_kind!r} = {o['category']!r}")
                else:   # another kind at this place: the old id goes, the measured thing comes under the answer's name
                    r.update(end_state="identity_replaced", why=f"answer kind {ans_kind!r} != {o['category']!r}", edit=ed)
                    edits.append(ed)
                    removed.append(oid)
            else:
                r.update(end_state="identity_unclear", why={"boxless_end_state": st})
            continue
        r.update(end_state="no_box", why=f"op {q['op']} has no step here")
    # write check: the run's own seed edits (minus the replaced ones) + these, on a COPY of the pre-seed objects.pkl
    wc = out / "write_check"
    wc.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(objects_pkl, wc / "objects.pkl")
    ext = Path(objects_pkl).with_name("objects.extracted.pkl")
    if ext.is_file():
        shutil.copyfile(ext, wc / "objects.extracted.pkl")
    pre = pickle.load(open(wc / "objects.pkl", "rb"))
    if any("provenance" in e for e in pre):
        raise ValueError(f"{objects_pkl} already went through seed_edit: the back-route write check needs the pre-seed pkl")
    wres = W.apply_seed_edits(wc / "objects.pkl", prior + edits, wc / "objects.seed.pkl", manifest_path=manifest_path,
                              source="seed_edit/run.py backroute_entry (write check)") if edits else \
        {"summary": {"edits": 0}, "resolved": [], "added": []}
    by_edit = {ed["candidate_id"]: res_ for ed, res_ in zip(edits, wres["resolved"][len(prior):])}
    born = {}
    for r in rows:
        ed = r.get("edit")
        if not ed:
            continue
        res_ = by_edit[ed["candidate_id"]]
        if res_["decision"] != "applied":
            r.update(end_state="refused_by_write", why={"write": res_["decision"], "reason": res_.get("reason")})
            if r["object_id"] in removed and r["op"] == "reask_identity":
                removed.remove(r["object_id"])
            continue
        r["new_ids"] = list(res_["names"])
        if r["op"] == "split":
            r.update(end_state="split", why=f"{len(r['new_ids'])} pieces: {r['new_ids']}")
        elif r["op"] == "rebox":
            r.update(end_state="reboxed", why=ed.get("decided_by"))
        for n_ in r["new_ids"]:
            if n_ != r["object_id"]:
                born[n_] = r["object_id"]
        if ledger_root is not None:
            op = {"split": "split", "rebox": "set_box", "reask_identity": "add_object"}[r["op"]]
            r["op_id"] = L.append_op(ledger_root, {"stage": "seed", "session": session, "op": op, "object_id": r["object_id"],
                                                   "issue_id": r["id"], "before": boxes[r["object_id"]],
                                                   "after": {"names": r["new_ids"], "boxes": res_.get("children_zup")}})["id"]
    for r in rows:
        if ledger_root is not None and r.get("end_state") in ("removed", "identity_absent", "identity_replaced"):
            r["remove_op_id"] = L.append_op(ledger_root, {"stage": "seed", "session": session, "op": "remove_object",
                                                          "object_id": r["object_id"], "issue_id": r["id"],
                                                          "before": boxes[r["object_id"]], "after": None,
                                                          "decision": None})["id"]
    for r in rows:
        if ledger_root is not None and str(r["id"]).startswith(("R-", L.CARRIED_PREFIX)):
            ok = r.get("end_state") in ("split", "reboxed", "removed", "identity_absent", "identity_replaced",
                                        "identity_confirmed")
            L.mark(ledger_root, r["id"], "acted" if ok else "refused", f"back-route: {r.get('end_state')} "
                   + json.dumps(r.get("why"), ensure_ascii=False, default=str)[:300], by="seed")
    counts = {s_: sum(1 for r in rows if r.get("end_state") == s_) for s_ in BACKROUTE_END_STATES}
    counts.update(requests=len(rows), calls=calls, without_end_state=[r["id"] for r in rows
                                                                    if r.get("end_state") not in BACKROUTE_END_STATES])
    rec = {"session": session, "rows": rows, "removed": sorted(set(removed)), "born": born, "counts": counts,
           "write_check": {"dir": str(wc), "summary": wres["summary"], "prior_edits": len(prior)}}
    (out / "backroute_record.json").write_text(json.dumps(rec, indent=1, default=S._js, ensure_ascii=False))
    log(f"  [seed-edit] back-route: {len(rows)} request(s) -> " + ", ".join(f"{k} {v}" for k, v in counts.items()
                                                                          if isinstance(v, int) and v))
    return {"rows": rows, "edits": edits, "removed": sorted(set(removed)), "born": born, "write_check": rec["write_check"],
            "counts": counts, "calls": calls}


def main(argv=None) -> int:
    import argparse
    import os
    import resource
    os.environ["CUDA_VISIBLE_DEVICES"] = ""            # open3d CPU only
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))   # 8 GB rule (set here, never on import)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scene_data", type=Path); ap.add_argument("scan_a", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mock", type=Path, default=None, help="JSON mock answers (no Claude call)")
    ap.add_argument("--resize-source", choices=DECISION_SOURCES["resize"], default=DEFAULT_DECISION["resize"])
    ap.add_argument("--add-source", choices=DECISION_SOURCES["add"], default=DEFAULT_DECISION["add"])
    ap.add_argument("--audit", choices=("0", "shadow", "1"), default="0")  # as LR_AUDIT
    ap.add_argument("--audit-e", type=Path, default=None)                   # as LR_AUDIT_E
    a = ap.parse_args(argv)
    res = run_all(a.scene_data, a.scan_a, a.out, mock=json.loads(a.mock.read_text()) if a.mock else None,
                  decision_source={"resize": a.resize_source, "add": a.add_source}, audit=a.audit, audit_e=a.audit_e)
    print(json.dumps({"edits_path": str(res["edits_path"]), "n_edits": len(res["edits"]), "n_vlm_calls": res.get("n_vlm_calls")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
