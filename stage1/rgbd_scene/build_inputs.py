"""RGB-D geometry outputs -> the $LR_RGBD_SCENE input folder (walls.pkl, wall_holes.pkl, floor.pkl, objects.pkl) for one scene.
0 model calls, CPU, numpy only (run with -I). LR-A below = LiteReality-Agent, the pipeline that reads this folder.

  walls.pkl, floor.pkl : <room>/lra_format/ as written by s15_room.py (default variant h2.0 p0.5), byte copies
  wall_holes.pkl       : openings_v2/results.json rows.union.ours (s17: ray + mask openings), Door / Window only (glass_wall
                         left solid, as s15 lra_format), the s15_room.py lra_format formula;
                         opening index k counted per TYPE over the scene (not per wall as s15) because LR-A maps
                         Wall<i>_<Type>_<k> -> <Type><k> (pack_assets.opening_target) and needs it unique.
                         Check: the same formula on rows.s15.ours with per-wall k reproduces lra_format/wall_holes.pkl.
  objects.pkl          : boxes_F1F2.json (CuTR 1->2) minus the VLM (a) 'structure' and (c) 'same object' deletions
                         (eval/results.json a_deleted, c_deleted); RoomPlan get_objects fields (roomplan.py).
  category_map.json    : CuTR label -> LR-A category_of prefix (build_room.py). CuTR is class-agnostic (no
                         class field in cutr_fused_arkit_records.json / boxes_F1F2.json), so every box -> 'Object<k>' =
                         category 'object' (category_of fallback).
usage: python -I build_inputs.py <scene> <out_dir>   (out_dir must not exist)

judged:
  <py> build_inputs.py judged <in_dir> <judge_dir> <scan_a> <openings_dir> <out_dir>
  in_dir = an existing input folder; judge_dir = stage1/rgbd_scene/judge.py output (the ONE VLM
  judge; its answers.json must name in_dir's objects.pkl / wall_holes.pkl md5); scan_a = the frame-A capture copy of the run;
  openings_dir = the s17 openings_v2 dir of the scene (results.json walls, wall_grids.npz glass-partition cells, params.json values).
  This file stays the only emitter of the input folder. Everything not listed below is in_dir's, unchanged.
  F1 wall_attached object -> a thin box flush against the measured wall plane, category / name / file kept (LR-A sees an object of
     the same category, no new partition): wall = the wall segment nearest the box centre; room side = the side of the frame-A
     camera centres (median); along-wall extent and bottom / top = the input box's own (its footprint projected on the wall);
     depth = MEDIAN distance from the wall plane of the fused depth points (seed_edit surfaces.fuse, the chain's own fusion) that lie
     inside that extent, in front of the plane and not past the box's own far face, and whose normal points into the room (largest
     wall-frame component = the wall normal, positive) - a measurement, not a cut-off. Back face = the wall plane.
  F1b two wall_attached objects on one wall whose wall rectangles overlap (a TV inside a built-in unit's box) ->
     the smaller is mounted IN the larger (wall_insets): the host's depth median leaves out the inset's rectangle (those points are
     the inset's surface), and wall_niches.json records the inset rectangle in the host box's normalized frame; at export
     seed_edit/rgbd_scene.cut_niches removes that rectangle from the host's asset through its whole depth (a niche the inset fills,
     both fronts = their own depth medians, no overlap). Both stay objects of their own category (no split, no new name).
     LR_T3_EMBED_KEEP_DEPTH=1 (default off): an inset deeper across the wall than tall (lies in the host's top: sink, cooktop)
     keeps its input box's own depth range and the niche is cut over that range only (EMBED_RULE).
     WALL_HOST_RULE (always on, no switch): a touching run on one wall of wall_attached containers and never-judged
     appliances (washer, dishwasher; the fridge pairs are not in layout/graph.EXPECTED_CONTAINMENT) -> ONE host = the run's largest container, extended over the run; other containers
     folded into it (recorded); appliances = niche rows (manifest wall_hosts). niche_row's band refusal = recorded skip (NotANiche).
     HOST_MEMBER_RULE (always on, no switch): a container the mount judge answered free_standing that touches such a run is
     asked ONE closed question (judge.py host_members: part_of_run / separate / unknown); only part_of_run is folded into the host
     (the host box then covers the whole built-in run); folded boxes = wall_niches.json "members" (the host's brief).
  F1_FRONT_RULE (default ON, $LR_T3_F1_LEGACY_YAW=1 = the old yaw for reproducing earlier inputs): the
     F1 / F1b / EMBED box frame is set so its local -Y (the generator's front, articulated-glb SKILL.md; build_room box_frame
     ddir = up x wdir) is the room normal; niche rows (x_norm / y_norm) are written in that same frame.
  CHAIR_FRONT_RULE (same owner and switch pattern as F1_FRONT_RULE, default ON,
     $LR_T3_CHAIR_LEGACY_YAW=1 = the CuTR yaw for reproducing earlier inputs): a Chair box next to a Table box gets the 90 deg step
     whose front (local -Y) points at that table; unpaired chairs keep the CuTR yaw (recorded "chair_front": "unpaired").
  Same owner and switch: a free-standing Television box
     faces the nearest Sofa / Bed box by the chair pairing rule (unpaired: CuTR yaw, recorded "tv_front": "unresolved"); a Sofa /
     Bed box gets its front sign from its own fused depth points (FRONT_SIGN_RULE: backrest / headboard = the high side; sofa
     front among the long sides, bed head among the short sides; wall distance = check only; disagreement or no measured
     difference -> unchanged, recorded under manifest "front_sign"). FRONT_AXIS_RULE: on the two height abstains (tie, wall
     disagreement) the label still takes the declared FRONT_SIGN_AXIS; sign = the single wall end as back only on a tie
     ("wall (weak)"), else the smallest declared-axis step; square / no-seen-point boxes stay unchanged.
     FRONT_POINTS_RULE: the height
     evidence reads the box's OWN G-SAM instance points (own_instance_points, as CHAIR_BACK_RULE), not every fused point in the
     box; no G-SAM evidence / no own instance -> unchanged, recorded (never the all-points path).
     FRONT_ABSTAIN_RULE: those evidence abstains (and a side without seen own points) also take the declared axis; square
     footprint only stays unchanged. PERSON_TOP_RULE (P5 owner): a box P5 kept loses the top above its own
     instance points' p95.
  CHAIR_BACK_RULE (same owner and switch; "beside a desk = faces the desk" alone turns pulled-out chairs
     wrong): a chair's front comes first from its OWN geometry (FRONT_SIGN_RULE's backrest = high side,
     over all 4 sides, on the chair's own G-SAM instance points = person_rule's assignment, $LR_T3_PERSON_MASK); the desk pairing
     decides only on a tie / weak evidence; manifest "chair_front" records "decided_by" per chair.
  FRONT_FOUR_RULE (same owner): every other
     free-standing box with a front (storage, refrigerator, stove, sink, washerdryer, oven, dishwasher, toilet, fireplace, table;
     chairs / TVs the partner rules left unpaired / unresolved: views only) gets its front from its own seen side: the
     candidate side (4 sides; table / TV: the long sides) whose own G-SAM points are seen as surface from cameras standing in
     front of that side, by more than FOUR_VIEW_RATIO times the next side; else the single candidate side at a wall is the back
     (FRONT_SIGN_RULE's wall check); else the yaw is kept, recorded under manifest "front_sign" (rule FRONT_FOUR_RULE).
  F2 fixed_glazing Window hole -> extent = union of the hole and the glass-partition cells of its wall (s17 grid, label 4 =
     'partition', cell = >= open_min_rays rays and partition share >= label_share, 8-connected, the components that share a cell with
     the hole; s15 / s17 values read from openings_dir/params.json); another hole of that wall whose span overlaps the result by >=
     merge_share of the shorter span with heights overlapping is the same opening (s17 step 5 rule) and is merged into it (name of
     the judged hole kept). openings_static.json lists the fixed openings (LR-A names): seed_edit/rgbd_scene.static_block makes their
     parts frame structure (no leaf, no swing) and stands them on their sill (build_room door rule) in the exported Room.py.
  No answer -> nothing changes for that item (recorded). No new thresholds; no object / scene names.
Rules marked POST-HOC were written after looking at one development room.
"""
import hashlib
import json
import math
import os
import re   # P5 PERSON_WHAT
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

SRC = ("lra_format", "openings", "boxes", "vlm")   # inputs of one scene, each named by $LR_T3_SRC_<KEY> (main)
# LR-A semantic prefixes (build_room.py:109-130 _CATEGORY_PREFIXES, structure rows dropped)
LRA_PREFIXES = ["Table", "Chair", "Storage", "Sofa", "Bed", "Television", "Refrigerator", "Oven", "Stove", "Sink",
                "Toilet", "Bathtub", "Stairs", "Fireplace",
                # The last two are RoomPlan object categories LR-A's RoomPlan path also carries as SHELL objects but build_room's list
                # lacks (RoomPlan's 16 object categories = the 14 above + washerDryer + dishwasher): Washerdryer = the folder name
                # LR-A's RoomPlan inputs use, category_specs.py ALIASES washerdryer -> washer, graph.FURNITURE / FLOOR_STANDING 'washer';
                # Dishwasher = same capitalisation rule for RoomPlan 'dishwasher' (graph.FURNITURE 'dishwasher')
                "Washerdryer", "Dishwasher"]
CUTR_TO_LRA: dict = {}          # CuTR has no class labels -> nothing to map
UNMAPPED = "Object"             # build_room.category_of(name) -> "object"


def lra_walls(R: dict) -> list:
    """The openings results list the s15 polygon walls FIRST, then its interior wall candidates
    (s17_mask_openings.py, kind 'interior'); only the polygon walls are LR-A walls (s15 lra_format writes walls.pkl from
    them alone). Openings on an interior candidate have no LR-A wall to be cut into (recorded by the callers, never cut).
    A scene without interior candidates -> R["walls"] unchanged."""
    walls = [w for w in R["walls"] if w.get("kind") != "interior"]
    if any(w.get("kind") == "interior" for w in R["walls"][:len(walls)]):
        raise SystemExit("openings results: an interior wall candidate precedes a polygon wall")
    return walls


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def to_ark(p_zup):              # copied from t3chain/code_1028/s15_room.py
    p = np.asarray(p_zup, float)
    return np.array([p[0], p[2], -p[1]])


def wall_frame(w, fz, cz):      # copied from s15_room.py (lra_format), returns L, H, Tm
    H = cz - fz
    a, b = np.array(w["a"]), np.array(w["b"])
    L = float(np.linalg.norm(b - a))
    A, B = to_ark([*a, fz]), to_ark([*b, fz])
    ex = (B - A) / L
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.cross(ex, ey)
    pos = (A + B) / 2 + ey * H / 2
    Tm = np.eye(4)
    Tm[0, :3], Tm[1, :3], Tm[2, :3], Tm[3, :3] = ex, ey, ez, pos
    return L, H, Tm


def hole(o, i, k, L, H, fz, Tm):   # copied from s15_room.py
    x0, x1 = o["u"][0] - L / 2, o["u"][1] - L / 2
    y0, y1 = o["z"][0] - (fz + H / 2), o["z"][1] - (fz + H / 2)
    loc = [[x, y, z] for z in (-0.05, 0.05) for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    world = (np.c_[np.array(loc), np.ones(8)] @ Tm)[:, :3]   # row-vector convention (extract_scene.py:276)
    return f"Wall{i}_{o['type']}_{k}", o["type"], [[float(x0), float(y0)], [float(x1), float(y1)]], world.tolist()


def holes_pkl(scene, walls, ops, fz, cz, per_wall_k):
    out, count = {}, {"Door": 0, "Window": 0}
    for i, w in enumerate(walls):
        f = f"./.processed_usdz/{scene}/assets/Parametric/Walls/Wall{i}/Wall{i}.usda"   # as s15_room.py
        L, H, Tm = wall_frame(w, fz, cz)
        recs = [o for o in ops if o["wall"] == i]
        if not recs:
            out[f] = []
            continue
        rows = []
        for kw, o in enumerate(recs):
            k = kw if per_wall_k else count[o["type"]]
            count[o["type"]] += 1
            rows.append(hole(o, i, k, L, H, fz, Tm))
        out[f] = {"name": [r[0] for r in rows], "type": [r[1] for r in rows], "dimension": [r[2] for r in rows],
                  "bbox_points": [r[3] for r in rows]}
    return out


def same(a, b, tol=1e-9) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and not (a and isinstance(a[0], (int, float))):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)


def object_entry(scene, name, c, size, yaw):
    """Z-up box (c, size = [along yaw, across, height], yaw deg) -> RoomPlan objects.pkl entry (roomplan.py:282-326).
    ARKit = inverse of shell.ARKIT_TO_Z_UP; local X = along yaw, local Y = up, local Z = across; rotation = yaw (scalar,
    as get_object_yaw returns: adapter._world_matrix turns it back into Ry(yaw) -> Z-up yaw = rotation)."""
    position = to_ark(c)
    bbox = np.array([size[0], size[2], size[1]], float)
    rotation = float(yaw)
    room_plan_rotation = -rotation          # roomplan.py:301-303, pose rotation [0, yaw, 0]
    rad = room_plan_rotation * np.pi / 180  # roomplan.py:293-311 (copied)
    rect = [(bbox[0] / 2, bbox[2] / 2), (bbox[0] / 2, -bbox[2] / 2), (-bbox[0] / 2, -bbox[2] / 2),
            (-bbox[0] / 2, bbox[2] / 2)]
    rect = [(p[0] * np.cos(rad) - p[1] * np.sin(rad), p[0] * np.sin(rad) + p[1] * np.cos(rad)) for p in rect]
    rect = [(p[0] + position[0], p[1] + position[2]) for p in rect]
    return {"object_type": name, "bbox": bbox, "rotation": np.float64(rotation), "top_down_rect": rect,
            "position": position, "file": f"./.processed_usdz/{scene}/assets/Parametric/{UNMAPPED}/{name}.usda",
            "mesh_id": name, "room_plan_rotation": np.float64(room_plan_rotation)}


def main():
    scene, out = sys.argv[1], Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"exists, not overwriting: {out}")
    # LR_T3_SRC_<KEY> (e.g. LR_T3_SRC_LRA_FORMAT, LR_T3_SRC_OPENINGS) names the source file or folder of one input
    missing = [f"LR_T3_SRC_{k.upper()}" for k in SRC if not os.environ.get(f"LR_T3_SRC_{k.upper()}")]
    if missing:
        raise SystemExit(f"not set: {', '.join(missing)}")
    src = {k: Path(os.environ[f"LR_T3_SRC_{k.upper()}"]) for k in SRC}
    lf = src["lra_format"]
    R = json.loads(src["openings"].read_text())
    fz, cz, walls = R["fz"], R["cz"], lra_walls(R)
    # 1. the openings file's walls are the lra_format walls (same a, b, fz, cz)
    wp = pickle.load(open(lf / "walls.pkl", "rb"))
    if len(wp) != len(walls):
        raise SystemExit(f"wall count {len(walls)} != lra_format {len(wp)}")
    for i, w in enumerate(walls):
        L, H, Tm = wall_frame(w, fz, cz)
        if not (np.allclose(Tm, wp[i]["pose"]["transform"], atol=1e-9) and np.allclose(wp[i]["pose"]["bbox"], [L, H, 1e-4])):
            raise SystemExit(f"wall {i}: openings_v2 wall != lra_format wall")
    # 2. formula check: s15 rows with per-wall k == lra_format/wall_holes.pkl
    s15 = [o for o in R["rows"]["s15"]["ours"] if o["type"] in ("Door", "Window")]
    if not same(holes_pkl(scene, walls, s15, fz, cz, True), pickle.load(open(lf / "wall_holes.pkl", "rb"))):
        raise SystemExit("formula check failed: s15 rows do not reproduce lra_format/wall_holes.pkl")
    # 3. union openings (06 v2), Door / Window only
    union = R["rows"]["union"]["ours"]
    interior_rows = [i for i, o in enumerate(union) if o["wall"] >= len(walls)]   # no LR-A wall (lra_walls)
    ops = [o for o in union if o["type"] in ("Door", "Window") and o["wall"] < len(walls)]
    skipped = sorted({o["type"] for o in union} - {"Door", "Window"})
    holes = holes_pkl(scene, walls, ops, fz, cz, False)
    # 4. objects = 1->2 boxes minus VLM (a) structure and (c) same object
    base = json.loads(src["boxes"].read_text())
    V = json.loads(src["vlm"].read_text())["scenes"][scene]
    drop = set(V["a_deleted"]) | set(V["c_deleted"])
    if not drop <= {b["name"] for b in base}:
        raise SystemExit(f"deleted names not in boxes_F1F2: {sorted(drop - {b['name'] for b in base})}")
    kept = [b for b in base if b["name"] not in drop]
    labels = sorted({k for b in base for k in b} & {"class", "category", "cls", "semantic", "label_name"})
    if labels:
        raise SystemExit(f"boxes carry class fields {labels}: the CuTR map must be filled, not defaulted")
    objects, per_box = [], {}
    for k, b in enumerate(kept):
        name = f"{UNMAPPED}{k}"
        objects.append(object_entry(scene, name, b["c"], b["size"], b["yaw"]))
        per_box[name] = {"cutr": b["name"], "c": b["c"], "size": b["size"], "yaw": b["yaw"],
                         "largest_m": round(max(b["size"]), 4), "n_frames_seen": b.get("n_frames_seen"),
                         "score_max": b.get("score_max")}
    out.mkdir(parents=True)
    shutil.copy2(lf / "walls.pkl", out / "walls.pkl")
    shutil.copy2(lf / "floor.pkl", out / "floor.pkl")
    pickle.dump(holes, open(out / "wall_holes.pkl", "wb"))
    pickle.dump(objects, open(out / "objects.pkl", "wb"))
    cmap = {
        "scene": scene,
        "cutr_labels": "none: CuTR (cutr_rgbd.pth) boxes are class-agnostic; boxes_F1F2.json and "
                       "cutr_fused_arkit_records.json carry no class field",
        "lra_prefixes": LRA_PREFIXES, "lra_prefix_source": "room_ops/compile/build_room.py:109-130 _CATEGORY_PREFIXES",
        "map": CUTR_TO_LRA, "unmapped_prefix": UNMAPPED,
        "unmapped_category": "object (build_room.category_of fallback, build_room.py:133-139)",
        "counts": {"Object": len(objects)},
        "names_decided_by": "nobody yet: category names are VLM decisions; no naming step run",
        "boxes": per_box,
    }
    (out / "category_map.json").write_text(json.dumps(cmap, indent=1, ensure_ascii=False))
    manifest = {
        "scene": scene, "built": "stage1/rgbd_scene/build_inputs.py", "code_md5": md5(Path(__file__)),
        "sources": {k: str(v) for k, v in src.items()},
        "source_md5": {"walls.pkl": md5(lf / "walls.pkl"), "floor.pkl": md5(lf / "floor.pkl"),
                       "lra_format/wall_holes.pkl": md5(lf / "wall_holes.pkl"), "openings": md5(src["openings"]),
                       "boxes": md5(src["boxes"]), "vlm": md5(src["vlm"])},
        "out_md5": {f"{n}.pkl": md5(out / f"{n}.pkl") for n in ("walls", "wall_holes", "floor", "objects")},
        "fz": fz, "cz": cz, "n_walls": len(walls),
        "openings": {"Door": sum(o["type"] == "Door" for o in ops), "Window": sum(o["type"] == "Window" for o in ops),
                     "skipped_types": skipped, "skipped_n": len(union) - len(ops),
                     **({"on_interior_wall_candidates": interior_rows} if interior_rows else {})},
        "objects": {"boxes_F1F2": len(base), "a_deleted": len(V["a_deleted"]), "c_deleted": len(V["c_deleted"]),
                    "kept": len(kept), "largest_ge_0.5m": sum(max(b["size"]) >= 0.5 for b in kept)},
        "checks": {"walls_equal_openings_walls": True, "s15_formula_reproduces_lra_format_wall_holes": True},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: manifest[k] for k in ("scene", "n_walls", "openings", "objects")}, ensure_ascii=False))


# ---------------------------------------------------------------- judged (F1 / F2; see the module docstring)
LAB_PARTITION = 4   # copied from t3chain/code_1028/s17_mask_openings.py (LAB {..., 4: "partition"})
STATIC_FILE = "openings_static.json"   # = seed_edit/rgbd_scene.py STATIC_FILE (read there, written only here)
NICHE_FILE = "wall_niches.json"        # = seed_edit/rgbd_scene.py NICHE_FILE (read there, written only here)
# prep_inputs' <work>/agreement.json handed into the folder ONLY when it lists a disagreement (as STATIC_FILE /
# NICHE_FILE: no file = nothing to check); reader = the stage-4/5 photo check (supervise/review.py objqc)
AGREE_FILE = "agreement.json"
NICHE_RULE = ("wall_attached objects on one wall whose wall rectangles overlap: the smaller is mounted IN the larger "
              "(build_inputs.wall_insets); the host's front = depth median of its own surface (inset rectangles left out); "
              "at export the host asset loses every triangle whose box-normalized extent overlaps the inset rectangle "
              "(x_norm, z_norm), through its whole depth (seed_edit/rgbd_scene.cut_glb)")
KEYS_ENTRY = ("object_type", "bbox", "rotation", "top_down_rect", "position", "file", "mesh_id", "room_plan_rotation")
# LR_T3_EMBED_KEEP_DEPTH (default off = F1 boxes / rows): an F1b inset that LIES in its
# host (input box deeper across the wall than tall: a sink / cooktop set into a counter top) has no room-facing front face of its own;
# the room-facing depth points in its wall rectangle are the bowl's back / the backsplash, so the F1 median makes a 0.51 m deep sink
# 0.175 m deep and the through-niche leaves the counter open behind it. Such an inset keeps its input box's own extent across the wall
# and its host is cut only over that depth range. Standing insets (taller than deep: a TV in a unit) keep F1.
EMBED_ENV = "LR_T3_EMBED_KEEP_DEPTH"
EMBED_RULE = ("LR_T3_EMBED_KEEP_DEPTH: an F1b inset whose input box is deeper across the wall (far face - max(near face, wall "
              "plane)) than tall lies in its host's top (no front face of its own): it keeps the F1 frame (wall-direction yaw, "
              "along-wall extent, bottom / top) but its depth = the input box's own near / far face from the wall plane (back face "
              "clipped at the plane), not the depth median; its host's niche is cut only over that depth range (wall_niches.json "
              "y_norm, seed_edit/rgbd_scene.cut_glb). No new number.")
# LR_T3_INTERIOR_WALLS (default off = walls.pkl a byte copy of the input's): s15 can find a partition wall inside the room
# (interior candidate, openings results kind 'interior') but its lra_format writes the polygon walls only. Free-standing
# candidates (a standing TV screen, a hoist frame) are rejected: only candidates attached to the outline are walls.
INTERIOR_ENV = "LR_T3_INTERIOR_WALLS"
INTERIOR_RULE = ("LR_T3_INTERIOR_WALLS: an s15 interior wall candidate (wall-plane evidence reaching the 2.0 m band, >= "
                 "interior_min_m long, >= interior_margin_m inside the room polygon) is a wall iff its segment, extended by s15 "
                 "gap_close_m at an end, crosses an outline wall (the same end extension s15 gives wall evidence when it closes the "
                 "room polygon, s15_room.py:176); that end is moved onto the outline wall (attached). A candidate attached at neither "
                 "end is free-standing (a tall object, not a wall) and rejected (recorded). LR-A wall format as the outline walls (s15 "
                 "lra_format: floor to ceiling, the walls.pkl depth), appended after them (Wall<i> indices of the outline walls, "
                 "holes and niches unchanged), no hole cut. these walls are built before F1 / F1b / FRONT_SIGN_RULE and "
                 "appended to their wall list (same Wall<i> order), so F1 / F1b may attach a box to an interior wall and "
                 "the front-sign wall check sees it (was: F1 / F1b hosts stay the outline walls). No new number.")


def interior_on() -> bool:
    return os.environ.get(INTERIOR_ENV, "0") == "1"


def _cross2(u, v) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def interior_walls(R: dict, wl: list, P15: dict) -> tuple[list, dict]:
    """LR_T3_INTERIOR_WALLS (INTERIOR_RULE): the openings results' interior candidates -> (new walls.pkl entries, record).
    wl = the input walls.pkl (= lra_walls(R), checked by walls_zup); entries built as s15_room.py:647-662 (lra_format)."""
    import re
    fz, cz = float(R["fz"]), float(R["cz"])
    outline = lra_walls(R)
    cands = R["walls"][len(outline):]
    gap = float(P15["gap_close_m"])
    depth = sorted({round(float(w["pose"]["bbox"][2]), 6) for w in wl})
    if len(depth) != 1:   # rgbd_scene.layout_thickness takes one wall depth
        raise SystemExit(f"{INTERIOR_ENV}: input walls.pkl depths differ {depth}")
    m = re.match(r"(.*/Walls/)Wall\d+/Wall\d+\.usda$", wl[0]["file"])
    if not m:
        raise SystemExit(f"{INTERIOR_ENV}: unexpected wall key {wl[0]['file']!r}")
    rows = (R.get("rows") or {}).get("union", {}).get("ours", [])
    entries, rec = [], {"rule": INTERIOR_RULE, "values_read": {"gap_close_m": gap}, "kept": [], "rejected": []}
    for k, c in enumerate(cands):
        a, b = np.array(c["a"], float), np.array(c["b"], float)
        L = float(np.linalg.norm(b - a))
        d = (b - a) / L
        ends = {}
        for wi, w in enumerate(outline):
            wa, wb = np.array(w["a"], float), np.array(w["b"], float)
            e = wb - wa
            den = _cross2(d, e)
            if abs(den) < 1e-12:   # parallel: never crosses
                continue
            t = _cross2(wa - a, e) / den           # along the candidate, a = 0, b = L
            s = _cross2(wa - a, d) / den           # along the outline wall, inside it = 0..1
            if not 0.0 <= s <= 1.0:
                continue
            for end, t0 in (("a", 0.0), ("b", L)):
                if abs(t - t0) <= gap and (end not in ends or abs(t - t0) < abs(ends[end][1] - t0)):
                    ends[end] = (wi, t)
        row = {"candidate": k, "openings_index": len(outline) + k, "a": [round(float(x), 4) for x in a],
               "b": [round(float(x), 4) for x in b], "len_m": round(L, 4), "srcs": c.get("srcs"),
               "end_gap_m": {e: round(abs(t - (0.0 if e == "a" else L)), 4) for e, (_, t) in ends.items()}}
        if not ends:
            rec["rejected"].append({**row, "why": f"free-standing: no outline wall within gap_close_m {gap} m of either end"})
            continue
        A = a + d * ends["a"][1] if "a" in ends else a
        B = a + d * ends["b"][1] if "b" in ends else b
        i = len(wl) + len(entries)
        Lw, H, Tm = wall_frame({"a": A, "b": B}, fz, cz)
        hx, hy, hz = Lw / 2, H / 2, depth[0] / 2   # copied from s15_room.py:658-662 (depth = the input walls' own)
        pts = np.array([[sx * hx, sy * hy, sz * hz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
        ex = Tm[0, :3]
        entries.append({"file": f"{m.group(1)}Wall{i}/Wall{i}.usda", "pose": {
            "position": Tm[3, :3].copy(), "rotation": np.array([0.0, math.degrees(math.atan2(-ex[2], ex[0])), 0.0]),
            "bbox": np.array([Lw, H, depth[0]]), "transform": Tm, "points": pts, "faces": [], "normals": np.zeros((8, 3))}})
        rec["kept"].append({**row, "wall": f"Wall{i}", "attached": {e: f"Wall{wi}" for e, (wi, _) in ends.items()},
                            "a_new": [round(float(x), 4) for x in A], "b_new": [round(float(x), 4) for x in B],
                            "len_new_m": round(Lw, 4),
                            "openings_rows_not_cut": [[o["type"], o.get("u"), o.get("z")] for o in rows
                                                      if o.get("wall") == len(outline) + k]})
    return entries, rec


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def walls_zup(R: dict, lf_walls: list) -> list:
    """openings results walls (a, b Z-up) checked against the input walls.pkl (main() step 1 test) -> [(a, b)]."""
    fz, cz, walls = R["fz"], R["cz"], lra_walls(R)
    if len(walls) != len(lf_walls):
        raise SystemExit(f"wall count {len(walls)} != walls.pkl {len(lf_walls)}")
    for i, w in enumerate(walls):
        L, H, Tm = wall_frame(w, fz, cz)
        if not (np.allclose(Tm, lf_walls[i]["pose"]["transform"], atol=1e-9) and np.allclose(lf_walls[i]["pose"]["bbox"], [L, H, 1e-4])):
            raise SystemExit(f"wall {i}: openings walls != input walls.pkl")
    return [(np.array(w["a"], float), np.array(w["b"], float)) for w in walls]


def interior_ab(entries: list, fz: float, cz: float) -> list:
    """interior_walls() entries -> [(a, b)] Z-up segments for the F1 / F1b / FRONT_SIGN_RULE wall list, the inverse of
    wall_frame (to_ark: ark = (x, z, -y)), checked as walls_zup checks the outline walls (wall_frame of (a, b) == the entry)."""
    out, ey, H = [], np.array([0.0, 1.0, 0.0]), cz - fz
    for e in entries:
        Tm, L = np.asarray(e["pose"]["transform"], float), float(e["pose"]["bbox"][0])
        base = Tm[3, :3] - ey * H / 2
        A, B = base - Tm[0, :3] * L / 2, base + Tm[0, :3] * L / 2
        a, b = np.array([A[0], -A[2]]), np.array([B[0], -B[2]])
        L2, H2, T2 = wall_frame({"a": a, "b": b}, fz, cz)
        if not (np.allclose(T2, Tm, atol=1e-9) and np.allclose([L2, H2], e["pose"]["bbox"][:2], atol=1e-9)):
            raise SystemExit(f"{e['file']}: interior wall segment does not rebuild its walls.pkl entry")
        out.append((a, b))
    return out


def f1_walls(R: dict, wl: list, P15: dict) -> tuple[list, list, dict | None]:
    """Wall list of F1 / F1b / FRONT_SIGN_RULE = walls_zup (outline walls) + the LR_T3_INTERIOR_WALLS walls
    (interior_ab, Wall<i> order of walls.pkl), with those walls.pkl entries and their record.
    Flag off -> (walls_zup(R, wl), [], None)."""
    walls_ab = walls_zup(R, wl)
    iw_entries, iw_rec = interior_walls(R, wl, P15) if interior_on() else ([], None)
    return walls_ab + interior_ab(iw_entries, float(R["fz"]), float(R["cz"])), iw_entries, iw_rec


def seg_dist(p, a, b) -> float:
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def box_corners_xy(box) -> np.ndarray:
    c, s, y = np.asarray(box["center"], float), np.asarray(box["size"], float), math.radians(float(box["yaw"]))
    u, v = np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])
    return np.array([c[:2] + a * s[0] / 2 * u + b * s[1] / 2 * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def wall_rect(box: dict, walls_ab: list, cams_xy: np.ndarray) -> dict:
    """F1 geometry of one input box, no depth: nearest wall segment, room-side normal (camera side), the box footprint
    projected on the wall (u along a->b, z) and its far / near face distance from the wall plane."""
    c = np.asarray(box["center"], float)
    wi = int(np.argmin([seg_dist(c[:2], a, b) for a, b in walls_ab]))
    a, b = walls_ab[wi]
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([-t[1], t[0]])
    side = float(np.median((cams_xy - a) @ n))
    if side == 0.0:
        raise SystemExit(f"wall {wi}: camera centres on the wall line")
    n = n * np.sign(side)
    cxy = box_corners_xy(box)
    u = (cxy - a) @ t
    d = (cxy - a) @ n
    return {"wi": wi, "a": a, "t": t, "n": n, "u0": float(u.min()), "u1": float(u.max()), "d_far": float(d.max()),
            "d_near": float(d.min()), "z0": float(c[2] - box["size"][2] / 2), "z1": float(c[2] + box["size"][2] / 2)}


# With the yaw atan2(wall a->b), box +y = rot90(a->b); when the room is on the left of a->b, +y = the room normal and the
# generator front (-Y) faces the wall. So: box +x = rot90(n), +y = rot90(+x) = -n, and -Y = n whatever the wall winding.
F1_LEGACY_ENV = "LR_T3_F1_LEGACY_YAW"
F1_FRONT_RULE = ("F1 / F1b / EMBED boxes: local +x = rot90(room normal n), +y = -n, so the generator front (asset -Y, "
                 "articulated-glb SKILL.md:69, build_room box_frame ddir = up x wdir) faces the room; wall_niches.json x_norm / y_norm "
                 "in that frame. $LR_T3_F1_LEGACY_YAW=1 = the old frame (+x = wall a->b; front faced the wall when the room is left of a->b).")


def f1_axes(t: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F1 box frame (+x, +y) in xy from the wall direction t and the room normal n (F1_FRONT_RULE); legacy = (t, rot90(t))."""
    x = np.asarray(t, float) if os.environ.get(F1_LEGACY_ENV, "0") == "1" else np.array([-n[1], n[0]], float)
    return x, np.array([-x[1], x[0]])


def f1_yaw(t: np.ndarray, n: np.ndarray) -> float:
    x, _ = f1_axes(t, n)
    return math.degrees(math.atan2(x[1], x[0]))


# Chair front: a chair yaw from CuTR is a box axis only, without a front sign (b2b_fuse.py), so most
# chairs would come out 90 / 180 deg off.
# Same owner as F1_FRONT_RULE (the box front of this builder), extended to chairs; front = yaw - 90 = box local -Y (LR-A
# layout/shell.py facing_yaw; build_room box_frame). Pairing = the nearest top surface, adjacent = footprint gap smaller
# than the chair's own smallest footprint side (object-derived, no distance constant); direction = the local axis pointing
# most toward the desk. Decided per chair box, not by a scene-level majority vote (which would choose one asset axis for all
# chairs).
CHAIR_LEGACY_ENV = "LR_T3_CHAIR_LEGACY_YAW"
CHAIR_FRONT_RULE = ("a Chair box (not judged wall_attached) whose footprint gap to the nearest Table box (seed_edit/surfaces."
                    "is_top_surface; gap = -surfaces.obb_penetration) is smaller than its own smallest footprint side (legacy "
                    "chair_desk_pairs, propose_poses.py:112-123) is turned by the 90 deg step (0 / 90 / 180 / 270) whose front (local -Y "
                    "= yaw - 90, layout/shell.py facing_yaw) points most toward the nearest point of that table (legacy _desk_dir / "
                    "_best_axis, propose_poses.py:77-93, 129-134); x / y sizes swap on a 90 / 270 step (same footprint). Unpaired "
                    "chairs keep the CuTR yaw (an axis without a front sign). $LR_T3_CHAIR_LEGACY_YAW=1 = the CuTR yaw for every chair.")
# Free-standing TVs use the same pairing and step with the Sofa / Bed boxes as targets; wall_attached TVs keep the F1 front.
# $LR_T3_CHAIR_LEGACY_YAW=1 also gives TVs, sofas and beds their CuTR yaw.
TV_TARGETS = ("sofa", "bed")
TV_FRONT_RULE = ("11-06b: a Television box (not judged wall_attached) is paired with the nearest Sofa / Bed box by the chair rule "
                 "(footprint gap < its own smallest footprint side) and turned by the CHAIR_FRONT_RULE step toward the nearest point "
                 "of that box (x / y sizes swap on 90 / 270); unpaired -> CuTR yaw, recorded \"tv_front\": \"unresolved\". "
                 "11-06c: the front is a long side only (screen normal = the short horizontal axis; FRONT_SIGN_AXIS sofa "
                 "constraint): the steps are those that keep a long side in front; box sides within one fuse voxel -> the long "
                 "side from the TV's own seen fused points (tv_long_steps); no long side -> unresolved.")
# A TV / display front may only be one of its long sides (else it can be set along the screen width), the sofa's
# FRONT_SIGN_AXIS "short" constraint.
TV_FRONT_AXIS = "short"   # = FRONT_SIGN_AXIS["sofa"]: front normal along the short horizontal axis (a long side faces forward)


def long_side_steps(o: dict) -> tuple[int, ...] | None:
    """11-06c: the 90 deg steps after which a long side is the front (local -Y face spans the longer footprint side): x longer ->
    (0, 2), y longer -> (1, 3); a square footprint -> None (no long side, as front_evidence's 'square footprint')."""
    sx, sy = float(o["size"][0]), float(o["size"][1])
    if sx == sy:
        return None
    return (0, 2) if sx > sy else (1, 3)


def tv_long_steps(o: dict, fused, S) -> tuple[tuple[int, ...] | None, dict]:
    """TV long sides. The box's sides when they differ by more than one fuse voxel (surfaces.VOXEL_M, FRONT_SIGN_RULE's tie =
    the resolution of these points); else (a near-square CuTR box, whose 'long side' by a few mm can be the
    screen NORMAL) the screen is read from the TV's own fused depth points inside the box seen in >=
    surfaces.CLUSTER_MIN_FRAMES views (front_evidence's filter): the local axis with the larger p05-p95 spread (cells.lift_mark's
    extent) is the screen; spreads within one voxel / no seen point / no fusion -> None (unresolved). -> (steps, record)."""
    sx, sy = float(o["size"][0]), float(o["size"][1])
    if abs(sx - sy) > S.VOXEL_M:
        return long_side_steps(o), {"long_side_from": "box sides"}
    r = {"long_side_from": "own seen points (box sides within one fuse voxel)", "box_sides_m": [round(sx, 4), round(sy, 4)]}
    if fused is None:
        return None, {**r, "why": "box sides within one fuse voxel, no fused points"}
    P, frames = fused()
    q = P[S.in_obb(P, o)]
    if len(q):
        q = q[S.query(q, frames)["n_occ"] >= S.CLUSTER_MIN_FRAMES]
    if not len(q):
        return None, {**r, "why": "box sides within one fuse voxel, no seen point in the box"}
    t = math.radians(float(o["yaw"]))
    d = q[:, :2] - np.asarray(o["center"][:2], float)
    L = np.c_[d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t), -d[:, 0] * math.sin(t) + d[:, 1] * math.cos(t)]
    ext = [float(np.percentile(L[:, a], 95) - np.percentile(L[:, a], 5)) for a in (0, 1)]
    r.update(seen_points=int(len(q)), spread_p05_p95_m=[round(v, 4) for v in ext])
    if abs(ext[0] - ext[1]) <= S.VOXEL_M:
        return None, {**r, "why": "seen-point spreads within one fuse voxel"}
    return ((0, 2) if ext[0] > ext[1] else (1, 3)), r


def _desk_dir(ch: dict, d: dict) -> tuple[float, float]:
    """Unit vector from the chair centre toward the nearest point of the desk footprint (inside -> toward the nearest edge's inside)."""
    r = math.radians(float(d.get("yaw") or 0.0))
    ex, ey = (math.cos(r), math.sin(r)), (-math.sin(r), math.cos(r))
    dx, dy = ch["center"][0] - d["center"][0], ch["center"][1] - d["center"][1]
    lx, ly = dx * ex[0] + dy * ex[1], dx * ey[0] + dy * ey[1]
    hx, hy = d["size"][0] / 2, d["size"][1] / 2
    if abs(lx) <= hx and abs(ly) <= hy:   # centre under the desk: nearest edge, pointing inward
        if hx - abs(lx) < hy - abs(ly):
            return -math.copysign(1, lx) * ex[0], -math.copysign(1, lx) * ex[1]
        return -math.copysign(1, ly) * ey[0], -math.copysign(1, ly) * ey[1]
    px, py = max(-hx, min(hx, lx)), max(-hy, min(hy, ly))
    wx = d["center"][0] + px * ex[0] + py * ey[0] - ch["center"][0]
    wy = d["center"][1] + px * ex[1] + py * ey[1] - ch["center"][1]
    n = math.hypot(wx, wy) or 1.0
    return wx / n, wy / n


def table_edge(ch: dict, d: dict) -> str:
    """RECORD ONLY: which desk
    edge the chair is at, 'long+' / 'long-' (beside a long side) or 'end+' / 'end-'. It decides nothing here (a chair paired to the
    END of a table may face the room)."""
    r = math.radians(float(d.get("yaw") or 0.0))
    ex, ey = (math.cos(r), math.sin(r)), (-math.sin(r), math.cos(r))
    e, nn, hw = (ex, ey, d["size"][0] / 2) if d["size"][0] >= d["size"][1] else (ey, ex, d["size"][1] / 2)
    dx, dy = ch["center"][0] - d["center"][0], ch["center"][1] - d["center"][1]
    le, ln = dx * e[0] + dy * e[1], dx * nn[0] + dy * nn[1]
    if abs(le) <= hw:
        return "long" + ("+" if ln >= 0 else "-")
    return "end" + ("+" if le >= 0 else "-")


def chair_step(o: dict, v, steps=(0, 1, 2, 3)) -> int:
    """The 90 deg step k in `steps` (default all four) whose front (yaw + 90 k - 90: (sin, -cos)) points most along v; ties -> the
    smallest k. 11-06c: TVs pass long_side_steps(o)."""
    def dot(k):
        y = math.radians(float(o["yaw"]) + 90.0 * k)
        return math.sin(y) * v[0] - math.cos(y) * v[1]
    return max(steps, key=lambda k: (round(dot(k), 9), -k))


def _turned(e: dict, n: str, o: dict, k: int) -> tuple[dict, float]:
    """Entry e (box o) turned by the 90 deg step k: x / y sizes swap on 90 / 270 (same footprint); k = 0 -> e itself."""
    y = (float(o["yaw"]) + 90.0 * k + 180.0) % 360.0 - 180.0
    if k == 0:
        return e, y
    if set(e) != set(KEYS_ENTRY):
        raise SystemExit(f"{n}: entry keys {sorted(e)} != {sorted(KEYS_ENTRY)}")
    size = [float(o["size"][1]), float(o["size"][0]), float(o["size"][2])] if k % 2 else [float(v) for v in o["size"]]
    ne = object_entry("x", n, o["center"], size, y)
    ne["file"] = e["file"]
    return ne, y


def _nearest(o: dict, targets: dict, S) -> tuple[float, str, float]:
    """(footprint gap, name, own smallest footprint side) of the nearest target box (chair_desk_pairs; paired iff gap < own)."""
    g, d = min((-S.obb_penetration(o, targets[m]), m) for m in targets)
    return g, d, min(float(o["size"][0]), float(o["size"][1]))


def chair_front(ents: list, boxes: dict, skip, S, fused=None, own_points=None) -> tuple[list, dict]:
    """CHAIR_FRONT_RULE (+ 11-06b TV_FRONT_RULE) on objects.pkl entries (boxes = seed_boxes(ents)); -> (entries, record).
    An unchanged chair / TV keeps its entry. 11-06d: own_points(box) -> (the chair's own G-SAM instance points, instance records)
    (own_instance_points; None = no G-SAM evidence): CHAIR_BACK_RULE decides a chair's front first, the desk pairing only on a tie /
    weak evidence; every chair record says "decided_by"."""
    legacy = os.environ.get(CHAIR_LEGACY_ENV, "0") == "1"
    rec = {"rule": CHAIR_FRONT_RULE, "legacy_env": legacy, "chairs": {}, "tv_rule": TV_FRONT_RULE, "tvs": {},
           "back_rule": CHAIR_BACK_RULE}
    if legacy:
        return ents, rec
    desks = {n: b for n, b in boxes.items() if S.is_top_surface(b)}
    seats = {n: b for n, b in boxes.items() if b.get("category") in TV_TARGETS}   # 11-06b TV targets
    out = []

    def four(n, o, e, r):   # FRONT_FOUR_RULE on an unpaired chair / unresolved TV: its own seen side (views only, no walls)
        if own_points is None or fused is None:
            return e
        fr = four_front(o, own_points, fused()[1], [], S)
        r["four"] = fr
        if fr["decision"] != "front":
            return e
        k = chair_step(o, fr.pop("front_dir"))
        ne, y = _turned(e, n, o, k)
        r.update(decided_by="views (FRONT_FOUR_RULE)", step_deg=90 * k, yaw_before=round(float(o["yaw"]), 4), yaw_after=round(y, 4))
        return ne if k else e
    for e in ents:
        n = e["object_type"]
        o = boxes.get(n)
        cat = o.get("category") if o is not None else None
        if cat not in ("chair", "television") or n in skip:
            out.append(e)
            continue
        tv = cat == "television"
        targets, key, tag, unp = (seats, "tvs", "tv_front", "unresolved") if tv else (desks, "chairs", "chair_front", "unpaired")
        fb = {}
        if not tv:   # 11-06d CHAIR_BACK_RULE first: the chair's own backrest; the desk pairing below only on a tie / weak evidence
            bk = chair_back(o, own_points, fused, S)
            if bk["decision"] == "front":
                k = chair_step(o, bk.pop("front_dir"))
                ne, y = _turned(e, n, o, k)
                r = {tag: "backrest", "decided_by": "backrest", "step_deg": 90 * k, "yaw_before": round(float(o["yaw"]), 4),
                     "yaw_after": round(y, 4), "backrest": bk}
                if targets:   # record only: what the desk pairing would have done
                    g, d, own = _nearest(o, targets, S)
                    kp = chair_step(o, _desk_dir(o, targets[d])) if g < own else None
                    r["desk_pairing"] = {"table": d, "gap_m": round(g, 4), "own_min_side_m": round(own, 4), "paired": g < own,
                                         "step_deg": None if kp is None else 90 * kp, "agrees": None if kp is None else kp == k}
                rec[key][n] = r
                out.append(ne)
                continue
            fb = {"backrest": bk}
        if not targets:
            rec[key][n] = {tag: unp, "why": "no Sofa / Bed box in the input" if tv else "no Table box in the input",
                           **({"decided_by": "none: CuTR yaw (backrest " + bk["why"] + "; no Table box)", **fb} if fb else {})}
            out.append(four(n, o, e, rec[key][n]))   # FRONT_FOUR_RULE
            continue
        g, d, own = _nearest(o, targets, S)
        if not g < own:
            rec[key][n] = {tag: unp, ("nearest_target" if tv else "nearest_table"): d, "gap_m": round(g, 4),
                           "own_min_side_m": round(own, 4),
                           **({"decided_by": "none: CuTR yaw (backrest " + bk["why"] + "; unpaired)", **fb} if fb else {})}
            out.append(four(n, o, e, rec[key][n]))   # FRONT_FOUR_RULE
            continue
        if fb:
            fb = {"decided_by": "desk pairing (backrest " + bk["why"] + ")", **fb}
        steps, lrec = tv_long_steps(o, fused, S) if tv else ((0, 1, 2, 3), {})   # 11-06c: a TV front is a long side only
        if steps is None:
            rec[key][n] = {tag: unp, "target": d, "gap_m": round(g, 4), **lrec,
                           "why": "no long side for the screen: " + lrec.get("why", "")}
            out.append(four(n, o, e, rec[key][n]))   # FRONT_FOUR_RULE
            continue
        k = chair_step(o, _desk_dir(o, targets[d]), steps)
        ne, y = _turned(e, n, o, k)
        rec[key][n] = {tag: "paired", ("target" if tv else "table"): d, "gap_m": round(g, 4), "own_min_side_m": round(own, 4),
                       "step_deg": 90 * k, "yaw_before": round(float(o["yaw"]), 4), "yaw_after": round(y, 4),
                       **({"steps_allowed": [90 * t for t in steps], **lrec} if tv else {"table_edge": table_edge(o, targets[d])}),
                       **fb}
        out.append(ne)
    return out, rec


# Chair backrest: "beside a desk = faces the desk" (CHAIR_FRONT_RULE) never reads the
# chair, so a chair pulled out and turned away from its table gets a wrong front.
# FRONT_SIGN_RULE (sofa backrest = high side) extended to chairs: a chair has no known front
# axis, so all 4 sides are candidates. Points = the chair's OWN G-SAM instance points (person_rule's assignment: GsamMasks.assign
# > 1/2 of the instance's points in the box, most frequent phrase naming the category) so a seated person or a desk sharing the box
# is not read; seen filter / tie = FRONT_SIGN_RULE's (surfaces.CLUSTER_MIN_FRAMES, surfaces.VOXEL_M). No new number, no switch:
# same owner and $LR_T3_CHAIR_LEGACY_YAW as CHAIR_FRONT_RULE, G-SAM dir = $LR_T3_PERSON_MASK (unset -> desk pairing, recorded).
CHAIR_BACK_RULE = ("11-06d: a Chair box (not judged wall_attached): its own G-SAM instance points (instances with > 1/2 of their "
                   "points in the box whose most frequent phrase names the category, as person_rule; a seated person is another "
                   "instance) inside the box and seen as surface in >= surfaces.CLUSTER_MIN_FRAMES views (surfaces.query) are split "
                   "by each of the 4 sides (the half on that side of the box centre line, local +x / -x / +y / -y); per axis the "
                   "difference of the two sides' tops (max z); the backrest is the high side of the axis with the larger difference "
                   "when that difference is > one fuse voxel (surfaces.VOXEL_M) and exceeds the other axis' by > one voxel; front "
                   "(local -Y = yaw - 90) = the opposite side, CHAIR_FRONT_RULE 90 deg step (x / y sizes swap on 90 / 270). A side "
                   "without seen points, a tie, no own instance or no G-SAM evidence -> the desk pairing (CHAIR_FRONT_RULE) decides; "
                   "recorded \"decided_by\".")


def chair_back_evidence(o: dict, Q: np.ndarray, frames: dict, S) -> dict:
    """CHAIR_BACK_RULE evidence of one Chair box from its own instance points Q -> record; 'front_dir' (unit xy) only when decided
    (decision 'front'), else decision 'weak' / 'tie' with 'why'."""
    q = Q[S.in_obb(Q, o)] if len(Q) else np.zeros((0, 3))
    n_box = int(len(q))
    if len(q):
        q = q[S.query(q, frames)["n_occ"] >= S.CLUSTER_MIN_FRAMES]
    r = {"own_points_in_box": n_box, "seen_points": int(len(q))}
    if not len(q):
        return {**r, "decision": "weak", "why": "no seen own-instance point in the box"}
    t = math.radians(float(o["yaw"]))
    E = {"x": np.array([math.cos(t), math.sin(t)]), "y": np.array([-math.sin(t), math.cos(t)])}
    d = q[:, :2] - np.asarray(o["center"][:2], float)
    top, npt = {}, {}
    for a, e in E.items():
        u = d @ e
        for s, sg in ((1, "+"), (-1, "-")):
            z = q[np.sign(u) == s, 2]
            npt[sg + a], top[sg + a] = int(len(z)), (float(z.max()) if len(z) else None)
    r.update(side_points=npt, side_top_z={k: (round(v, 4) if v is not None else None) for k, v in top.items()})
    if any(v is None for v in top.values()):
        return {**r, "decision": "weak", "why": "a side without seen points"}
    dz = {a: top["+" + a] - top["-" + a] for a in E}
    r["top_diff_m"] = {a: round(v, 4) for a, v in dz.items()}
    a = max(E, key=lambda k: (abs(dz[k]), k))
    b = "y" if a == "x" else "x"
    if abs(dz[a]) <= S.VOXEL_M:
        return {**r, "decision": "tie", "why": "side tops differ by <= one fuse voxel"}
    if abs(dz[a]) - abs(dz[b]) <= S.VOXEL_M:
        return {**r, "decision": "tie", "why": "both axes' top differences within one fuse voxel (no single backrest side)"}
    high = 1 if dz[a] > 0 else -1
    r["back_side"] = ("+" if high > 0 else "-") + a
    return {**r, "decision": "front", "front_dir": [float(v) for v in -high * E[a]]}


def chair_back(o: dict, own_points, fused, S) -> dict:
    """CHAIR_BACK_RULE record of one Chair box (own_points / fused as chair_front's)."""
    if own_points is None:
        return {"decision": "weak", "why": f"no G-SAM evidence (${PERSON_ENV} unset)"}
    Q, inst = own_points(o)
    r = {"instances": inst}
    if not len(Q):
        return {**r, "decision": "weak", "why": "no own G-SAM instance (none naming the category with > 1/2 of its points in the box)"}
    if fused is None:
        return {**r, "decision": "weak", "why": "no fused frames for the seen filter"}
    _, frames = fused()
    return {**r, **chair_back_evidence(o, np.asarray(Q, float), frames, S)}


def _top_phrase(ph: dict):
    """Most frequent phrase of one instance (ties -> the larger string), None without phrases (person_rule's choice)."""
    return max(ph, key=lambda k: (ph[k], k)) if ph else None


def own_instance_points(e_dir, scan_a: Path, S):
    """-> own(box) for chair_front (CHAIR_BACK_RULE) and for every category at the two shrink sites (OWN_LOWER_RULE: F1
    thin_wall_box, DEPTH_CLASH_RULE _trim): (points (n, 3) of the box's own G-SAM instances, instance records). Own instance =
    person_rule's assignment (GsamMasks.assign: > 1/2 of its points in the box) whose most frequent phrase names the box category
    (_p5_compatible; a category without vocabulary has none). GsamMasks / phrases loaded once, on the first box."""
    if not Path(e_dir).is_dir():
        raise SystemExit(f"${PERSON_ENV}={e_dir!r}: not a G-SAM evidence dir")
    cache = {}

    def own(o: dict):
        if not cache:
            g = _p5_load(e_dir, S.frames_a(scan_a))
            cache.update(g=g, phr=_p5_instance_phrases(g, e_dir))
        g, phr = cache["g"], cache["phr"]
        ids, recs = [], []
        for c in g.assign(o):
            top = _top_phrase(phr[c["id"]]["phrases"])
            ok = bool(top) and bool(_p5_compatible(o.get("category"), top))
            recs.append({"instance": c["id"], "share_in_box": c["share_in_box"], "top_phrase": top, "own": ok})
            if ok:
                ids.append(c["id"])
        Q = np.concatenate([g.pts[g.inst[k]["point_ids"]] for k in ids]) if ids else np.zeros((0, 3))
        return Q, recs
    return own


# Sofa / bed front sign (same owner and switch as
# CHAIR_FRONT_RULE). A Sofa / Bed CuTR yaw is an axis without a front sign, as for chairs; there is no partner object to face, so the
# sign comes from the object's own fused depth points (vision for existence / extent stays with the earlier stages; this only reads
# which end of an already-placed box is high). Seen-point filter = surfaces.query + CLUSTER_MIN_FRAMES (a surface
# seen in >= 2 frames); tie = one fuse voxel (surfaces.VOXEL_M, the resolution of these points); wall adjacency =
# the chair pairing bound (own smallest footprint side). Existing values only, no new number.
FRONT_SIGN_AXIS = {"sofa": "short", "bed": "long"}   # sofa front = a long side (normal along the short axis); bed head = a short side
FRONT_SIGN_RULE = ("11-06b: a Sofa / Bed box (not judged wall_attached): its fused depth points (seed_edit/surfaces.fuse) inside the "
                   "box and seen as surface in >= surfaces.CLUSTER_MIN_FRAMES views (surfaces.query) are split by the side of the "
                   "candidate axis (sofa: normal of the long sides; bed: normal of the short sides); the side with the higher top "
                   "(max z) is the backrest / headboard, the front (local -Y = yaw - 90) is the opposite side (bed front = foot). "
                   "Unchanged and recorded when a side has no seen point, the tops differ by <= one fuse voxel (surfaces.VOXEL_M), "
                   "or the wall check disagrees: a candidate side is at a wall when its midpoint is closer to an LR-A wall segment "
                   "than the box's smallest footprint side (chair pairing bound); exactly one side at a wall names the back, and it "
                   "must be the high side (wall distance = check only). Else the CHAIR_FRONT_RULE 90 deg step to that front, x / y "
                   "sizes swap on 90 / 270 (same footprint).")
# FRONT_AXIS_RULE (an abstain that keeps the CuTR label can have long side = local X, so LR-A puts the headboard
# on a long side). Axis and sign are two decisions. AXIS: on the two height abstains below (tops within one voxel; height and
# wall check disagree) the label still takes the declared FRONT_SIGN_AXIS (single source of the convention, no per-category
# constant added); the long axis is the rule's own (sx != sy); a square footprint and "a candidate side without seen points" stay
# unchanged (no turn). SIGN: only when the height evidence itself abstains (tops within one voxel) and exactly one end has a wall
# (the wall check above, unchanged), that end = back, recorded sign_source "wall (weak)". DETERMINISTIC CHOICE when no sign is
# taken (wall none / both on a tie; height and wall disagree): the SMALLEST 90 deg step whose front lies on the declared axis
# (chair_step's own tie rule "ties -> the smallest k"): a box whose axis already holds keeps its entry (k = 0 = its current
# sign); a box whose axis turns gets k = 1 (step 90), a sign that is not evidence (recorded sign_source "none: ..."). Existing
# values only, no new number, no switch (same $LR_T3_CHAIR_LEGACY_YAW as FRONT_SIGN_RULE).
FRONT_AXIS_RULE = ("FRONT_SIGN_RULE amendment for a non-square Sofa / Bed box whose height evidence abstained (side tops "
                   "within one fuse voxel, or the high side and the single wall side disagree): the label still takes the "
                   "declared axis (FRONT_SIGN_AXIS: sofa front normal along the short axis, bed head / foot along the long axis). "
                   "Sign: only when the tops are within one voxel and exactly one candidate end is at a wall (FRONT_SIGN_RULE's "
                   "wall check), that end is the back (sign_source 'wall (weak)'); otherwise (no single wall, or the "
                   "disagreement) the smallest 90 deg step with the front on the declared axis (0 = entry kept when the axis "
                   "already holds, else 90), sign_source 'none: ...'. A side without seen points or a square footprint: unchanged.")
# FRONT_POINTS_RULE: reading every fused point inside the box lets another
# object's points (a TV standing in the box corner) name a false high side. The height evidence reads the box's own G-SAM
# instance points (own_instance_points = the one source of "own points" of this file, CHAIR_BACK_RULE / OWN_LOWER_RULE; the
# instance is picked by
# GsamMasks.assign > 1/2 of its points in the box, then its most frequent phrase must name the category: a name filter among
# geometric candidates, never a position or size). Seen filter and tie (surfaces.VOXEL_M) unchanged; the fused frames stay the
# seen filter's views. No G-SAM evidence or no own instance -> unchanged + recorded; a side without seen own points -> the
# existing "without seen points" abstain. Never a fallback to the fused points (no second path). This text is recorded inside
# each Sofa / Bed record ("points_rule"). No new number, no switch.
FRONT_POINTS_RULE = ("11-16b: FRONT_SIGN_RULE amendment: the points split by side are the box's own G-SAM instance points "
                     "(own_instance_points: instances with > 1/2 of their points in the box whose most frequent phrase names the "
                     "category, as CHAIR_BACK_RULE), not every fused point in the box; same box clip, seen filter "
                     "(surfaces.query, >= surfaces.CLUSTER_MIN_FRAMES views of the fusion) and tie (surfaces.VOXEL_M). No G-SAM "
                     "evidence ($LR_T3_PERSON_MASK unset) or no own instance -> unchanged, recorded; never the fused points.")
# FRONT_ABSTAIN_RULE: FRONT_AXIS_RULE gives the declared
# axis on the two HEIGHT abstains only; with the three EVIDENCE abstains (no G-SAM evidence, no own instance, a candidate end
# without seen own points) a bed / sofa whose own points are missing or one-sided would keep the CuTR label, i.e. "long side = width"
# whatever the convention says. So every abstain of a non-square box takes the declared FRONT_SIGN_AXIS (= the measured long side
# is the bed's length / the sofa's width; the single source of the convention, no constant added): applying a declared value does
# not depend on the sample size. The sign is the existing
# FRONT_AXIS_RULE path unchanged: the single wall end (FRONT_SIGN_RULE's wall check) = back, sign_source "wall (weak)", else the
# smallest declared-axis step, sign_source "none: ..." = abstain recorded. Square footprint: unchanged (no long side). Fused points
# are still never read. No new number, no switch (same $LR_T3_CHAIR_LEGACY_YAW as FRONT_SIGN_RULE).
FRONT_ABSTAIN_RULE = ("FRONT_AXIS_RULE amendment: a non-square Sofa / Bed box whose height evidence abstained for lack of "
                      "evidence (no G-SAM evidence, no own instance, or a candidate end without seen own points) also takes the "
                      "declared axis (FRONT_SIGN_AXIS); sign = the single wall end (wall (weak)) else the smallest declared-axis "
                      "step with sign_source 'none: ...' (abstain recorded). Square footprint: unchanged.")


def _abstain_axis(o: dict, r: dict, walls_ab: list) -> dict:
    """FRONT_ABSTAIN_RULE: an 'unchanged' record r of a non-square box (evidence abstain) -> FRONT_AXIS_RULE record
    (decision 'axis'; 'front_dir' on a single wall end, else 'axis_dir'); a square footprint r is returned as it is."""
    sx, sy = float(o["size"][0]), float(o["size"][1])
    if sx == sy:
        return r
    ax, e, gap, wall_back, at = _declared_axis(o, walls_ab)
    sg = {-1: "-", 1: "+"}
    out = {**r, "local_axis": "xy"[ax], "wall_gap_m": {sg[s]: round(gap[s], 4) for s in sg}, "own_min_side_m": round(min(sx, sy), 4),
           "wall_back": sg.get(wall_back, "none" if not at else "both"), "abstain_rule": FRONT_ABSTAIN_RULE}
    return _axis_only(out, e, wall_back)


def _axis_only(r: dict, e: np.ndarray, back) -> dict:
    """FRONT_AXIS_RULE record of an abstained height (r = front_evidence's record so far): 'front_dir' when the single wall
    end names the back (tie only), else 'axis_dir' (unit xy of the declared axis; front_sign takes the smallest step on it)."""
    out = {**r, "decision": "axis", "axis_rule": FRONT_AXIS_RULE}
    if back is not None:
        return {**out, "sign_source": "wall (weak)", "front_dir": [float(v) for v in -back * e]}
    why = "height profile and wall check disagree" if "high_side" in r else "no single wall end (wall_back " + r["wall_back"] + ")"
    return {**out, "sign_source": "none: " + why + "; smallest declared-axis step", "axis_dir": [float(v) for v in e]}


def _front_deg(yaw: float) -> float:   # layout/shell.py facing_yaw
    return round((float(yaw) - 90.0 + 180.0) % 360.0 - 180.0, 2)


def _declared_axis(o: dict, walls_ab: list) -> tuple[int, np.ndarray, dict, int | None, list]:
    """FRONT_SIGN_RULE geometry of one non-square Sofa / Bed box, no points: (local axis index of the declared FRONT_SIGN_AXIS,
    its unit xy e, wall gap of each candidate end {-1, +1}, the single wall end or None, the ends at a wall). Shared by
    front_evidence and front_sign's abstain path (FRONT_ABSTAIN_RULE)."""
    sx, sy = float(o["size"][0]), float(o["size"][1])
    long_ax = 0 if sx > sy else 1
    ax = long_ax if FRONT_SIGN_AXIS[o["category"]] == "long" else 1 - long_ax
    t = math.radians(float(o["yaw"]))
    e = np.array([math.cos(t), math.sin(t)]) if ax == 0 else np.array([-math.sin(t), math.cos(t)])
    c = np.asarray(o["center"], float)
    own = min(sx, sy)
    gap = {s: min(seg_dist(c[:2] + s * float(o["size"][ax]) / 2 * e, a, b) for a, b in walls_ab) for s in (-1, 1)} if walls_ab \
        else {-1: math.inf, 1: math.inf}
    at = [s for s in (-1, 1) if gap[s] < own]
    return ax, e, gap, (at[0] if len(at) == 1 else None), at


def front_evidence(o: dict, P: np.ndarray, frames: dict, walls_ab: list, S) -> dict:
    """FRONT_SIGN_RULE evidence of one Sofa / Bed box -> record; 'front_dir' (unit xy) only when decided (or,
    FRONT_AXIS_RULE, decision 'axis' with the single wall end as back on a tie); 'axis_dir' on decision 'axis' without a sign.
    FRONT_POINTS_RULE: P = the box's own G-SAM instance points (front_sign passes own_points(o)), frames = the fusion's."""
    sx, sy = float(o["size"][0]), float(o["size"][1])
    r = {"axis": FRONT_SIGN_AXIS[o["category"]]}
    if sx == sy:
        return {**r, "decision": "unchanged", "why": "square footprint: no long / short side"}
    ax, e, gap, wall_back, at = _declared_axis(o, walls_ab)
    c = np.asarray(o["center"], float)
    q = P[S.in_obb(P, o)]
    if len(q):
        q = q[S.query(q, frames)["n_occ"] >= S.CLUSTER_MIN_FRAMES]
    u = (q[:, :2] - c[:2]) @ e
    top, npt = {}, {}
    for s in (-1, 1):
        z = q[np.sign(u) == s, 2]
        npt[s], top[s] = int(len(z)), (float(z.max()) if len(z) else None)
    own = min(sx, sy)
    sg = {-1: "-", 1: "+"}
    r.update(local_axis="xy"[ax], seen_points={sg[s]: npt[s] for s in sg}, top_z={sg[s]: (round(top[s], 4) if top[s] is not None
             else None) for s in sg}, wall_gap_m={sg[s]: round(gap[s], 4) for s in sg}, own_min_side_m=round(own, 4),
             wall_back=sg.get(wall_back, "none" if not at else "both"))
    if top[-1] is None or top[1] is None:
        return {**r, "decision": "unchanged", "why": "a candidate side without seen points (weak)"}
    dz = top[1] - top[-1]
    r["top_diff_m"] = round(dz, 4)
    if abs(dz) <= S.VOXEL_M:   # FRONT_AXIS_RULE: height abstains -> declared axis; sign = the single wall end (weak)
        return _axis_only({**r, "why": "side tops differ by <= one fuse voxel (weak)"}, e, wall_back)
    high = 1 if dz > 0 else -1
    r["high_side"] = sg[high]
    if wall_back is not None and wall_back != high:   # FRONT_AXIS_RULE: declared axis, no sign (deterministic step)
        return _axis_only({**r, "why": "height profile and wall check disagree"}, e, None)
    return {**r, "decision": "front", "front_dir": [float(v) for v in -high * e]}


def _own_front_evidence(o: dict, own_points, frames, walls_ab: list, S) -> dict:
    """11-16b FRONT_POINTS_RULE: front_evidence on the box's own G-SAM instance points (own_points as chair_back's); no G-SAM
    evidence / no own instance -> 'unchanged' + why (chair_back's texts), never the fused points."""
    r = {"axis": FRONT_SIGN_AXIS[o["category"]], "points_rule": FRONT_POINTS_RULE}
    if own_points is None:
        return {**r, "decision": "unchanged", "why": f"no G-SAM evidence (${PERSON_ENV} unset)"}
    Q, inst = own_points(o)
    r["instances"] = inst
    if not len(Q):
        return {**r, "decision": "unchanged", "why": "no own G-SAM instance (none naming the category with > 1/2 of its points in "
                                                    "the box)"}
    return {**r, **front_evidence(o, np.asarray(Q, float), frames, walls_ab, S)}


# FRONT_FOUR_RULE: a box outside the sofa / bed / chair / TV rules would keep the CuTR yaw, an axis without a front sign (a stove
# can come out 90 deg off). Same owner (front_sign), same switch ($LR_T3_CHAIR_LEGACY_YAW), same evidence as the rules
# above: the box's own G-SAM instance points (own_instance_points), the fusion's frames (seen filter, surfaces.query tolerance), the
# LR-A wall segments (FRONT_SIGN_RULE's wall check). The front of a used object is the side people stand in front of, so the scan
# cameras look at that side; the back stands against a wall or another object and is not seen. Candidate sides = 4 (table: its long
# sides, the generator's "a desk / table presents its main usable long side toward -Y"; TV: its long sides, TV_FRONT_AXIS); per side
# the own points of that half (CHAIR_BACK_RULE's centre-line split) seen as surface (|depth - z| < surfaces.FREE_TOL_M) in frames
# whose camera stands beyond that face, summed over frames. FOUR_VIEW_RATIO (chosen, not fitted: "clearly more than the next side")
# and >= surfaces.CLUSTER_MIN_FRAMES frames on the best side; a single candidate side at a wall that is the views' front = contradiction
# -> yaw kept. Views abstain -> a box resting on a wall-attached box (layout/graph SUPPORT_TOL / SUPPORT_OVERLAP: a hob or sink on
# a counter) takes that host's measured F1 front (POST-HOC: added after one development room had a stove without an own G-SAM
# instance and with two walls);
# else the single candidate side at a wall is the back ("wall (weak)"; a wall counts for a face only when it runs along that face,
# within 45 deg). Neither -> yaw kept, recorded.
# Chairs / TVs that the partner rules leave unpaired / unresolved: the same views in chair_front (its call has no walls). Sofa /
# bed rules unchanged. No scene word, no per-scene value.
FRONT_FOUR_CATS = ("storage", "refrigerator", "stove", "sink", "washerdryer", "oven", "dishwasher", "toilet", "fireplace", "table")
FRONT_FOUR_AXIS = {"table": "short", "television": TV_FRONT_AXIS}   # front normal along the short axis (a long side); others: 4
FOUR_VIEW_RATIO = 2.0
FRONT_FOUR_RULE = ("a free-standing box of FRONT_FOUR_CATS (and a chair / TV the partner rules left unresolved): candidate "
                   "sides = 4 (table / TV: the long sides); per side, the box's own G-SAM points of that half (centre-line split) "
                   "seen as surface (|depth - z| < surfaces.FREE_TOL_M) in fusion frames whose camera stands beyond that face, "
                   "summed; the front = the side with > FOUR_VIEW_RATIO x the next side and >= surfaces.CLUSTER_MIN_FRAMES frames, "
                   "unless the single candidate side at a wall (FRONT_SIGN_RULE wall check) is that side (contradiction -> kept); "
                   "views abstain -> a box resting on a wall-attached box (layout/graph support test) takes that host's F1 "
                   "front; else the single candidate side at a wall is the back (wall (weak)); else the yaw is kept. A chair "
                   "/ TV that CHAIR_FRONT_RULE / TV_FRONT_RULE leave unpaired / unresolved: the views only (chair_front has no walls).")


def _four_sides(o: dict) -> list:
    """FRONT_FOUR_RULE candidate sides of one box: [(name '+x' ..., sign, unit outward xy normal, half extent)]."""
    t = math.radians(float(o["yaw"]))
    E = {"x": np.array([math.cos(t), math.sin(t)]), "y": np.array([-math.sin(t), math.cos(t)])}
    half = {"x": float(o["size"][0]) / 2, "y": float(o["size"][1]) / 2}
    axes = ("x", "y")
    ax = FRONT_FOUR_AXIS.get(o.get("category"))
    if ax is not None and half["x"] != half["y"]:
        long_ax = "x" if half["x"] > half["y"] else "y"
        axes = (long_ax,) if ax == "long" else ("y" if long_ax == "x" else "x",)
    return [(("+" if s > 0 else "-") + a, s, s * E[a], half[a]) for a in axes for s in (1, -1)]


def side_views(o: dict, Q: np.ndarray, frames: dict, sides: list, S) -> dict:
    """FRONT_FOUR_RULE photo evidence: per candidate side, own seen points of that half observed as surface by frames whose camera
    stands beyond that face -> {"obs": {side: point observations}, "frames": {side: frames}, "seen_points": n}."""
    q = Q[S.in_obb(Q, o)] if len(Q) else np.zeros((0, 3))
    if len(q):
        q = q[S.query(q, frames)["n_occ"] >= S.CLUSTER_MIN_FRAMES]
    obs = {s[0]: 0 for s in sides}
    nfr = {s[0]: 0 for s in sides}
    if not len(q) or any(k not in frames for k in ("K", "E", "depth")):   # no seen point / no camera frames = no view evidence
        return {"obs": obs, "frames": nfr, "seen_points": int(len(q))}
    c = np.asarray(o["center"], float)
    d = q[:, :2] - c[:2]
    P = np.c_[q, np.ones(len(q))]
    h, w = np.asarray(frames["depth"]).shape[1:]
    for K, E, D in zip(frames["K"], frames["E"], frames["depth"]):
        E = np.asarray(E, float)
        C = -E[:3, :3].T @ E[:3, 3]
        pc = P @ E.T
        zc = pc[:, 2]
        ok = zc > 1e-3
        u = np.full(len(q), -1)
        v = np.full(len(q), -1)
        u[ok] = np.round(K[0, 0] * pc[ok, 0] / zc[ok] + K[0, 2]).astype(int)
        v[ok] = np.round(K[1, 1] * pc[ok, 1] / zc[ok] + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        m = np.zeros(len(q))
        m[ok] = D[v[ok], u[ok]] / 1000.0
        occ = ok & (m > 0) & (np.abs(m - zc) < S.FREE_TOL_M)
        for name, _s, nrm, hx in sides:
            if float((C[:2] - c[:2]) @ nrm) <= hx:   # camera not in front of this face
                continue
            k = int((occ & (d @ nrm > 0)).sum())
            if k:
                obs[name] += k
                nfr[name] += 1
    return {"obs": obs, "frames": nfr, "seen_points": int(len(q))}


def _views_front(vw: dict, sides: list, S):
    """FRONT_FOUR_RULE decision on side_views' record: the best side or None."""
    if len(sides) < 2:
        return None
    b0, b1 = sorted(sides, key=lambda s: (vw["obs"][s[0]], s[0]), reverse=True)[:2]
    if vw["frames"][b0[0]] >= S.CLUSTER_MIN_FRAMES and vw["obs"][b0[0]] > FOUR_VIEW_RATIO * vw["obs"][b1[0]]:
        return b0
    return None


def _face_wall_gap(mid, nrm, walls_ab: list, room_xy=None) -> float:
    """FRONT_SIGN_RULE wall check for one of 4 faces: distance of the face midpoint to the nearest LR-A wall segment that runs
    along that face (within 45 deg, pair_front's 'parallel to the wall'); a wall across the face is not its back. 
    The face must look OUT of the room across that wall (its outward normal points away from the room side of the wall line;
    room side = where most of room_xy stand: the scan cameras, else the box centre). A face that looks into the room is never
    a back, however near a wall line it is (a niche recessed into the wall: its open face lies on the wall line)."""
    g = math.inf
    R = None if room_xy is None else np.asarray(room_xy, float).reshape(-1, 2)
    for a, b in walls_ab:
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = b - a
        L = float(np.linalg.norm(t))
        if not (L > 0 and abs(float(t @ nrm)) / L < math.cos(math.radians(45.0))):
            continue
        if R is not None and len(R):
            nw = np.array([-t[1], t[0]]) / L
            side = np.sign((R - a) @ nw)
            n_in = nw if side.sum() >= 0 else -nw   # toward the room
            if float(np.asarray(nrm, float) @ n_in) > 0:   # this face looks into the room: not its back
                continue
        g = min(g, seg_dist(mid, a, b))
    return g


def _host_front(o: dict, hosts: dict):
    """FRONT_FOUR_RULE host sign: the wall-attached box (F1 frame: local -Y = room normal) this box rests on, by layout/graph's
    support test (bottom within SUPPORT_TOL of the host top, >= SUPPORT_OVERLAP of the smaller footprint) -> (name, front xy) / None.
    Several hosts -> the one with the largest footprint overlap (ties: name)."""
    from litereality_agent.pipeline.scene_init.layout import graph as G
    bot = float(o["center"][2]) - float(o["size"][2]) / 2
    best = None
    for hn, h in sorted(hosts.items()):
        top = float(h["center"][2]) + float(h["size"][2]) / 2
        if abs(bot - top) > G.SUPPORT_TOL:
            continue
        ov = G.footprint_overlap(o, h)
        if ov >= G.SUPPORT_OVERLAP and (best is None or ov > best[0]):
            t = math.radians(float(h["yaw"]))
            best = (ov, hn, [math.sin(t), -math.cos(t)])
    return None if best is None else (best[1], best[2])


def four_front(o: dict, own_points, frames, walls_ab: list, S, hosts: dict | None = None) -> dict:
    """FRONT_FOUR_RULE record of one box; 'front_dir' (unit xy) when decided (decision 'front'), else decision 'unchanged'.
    hosts = the wall-attached boxes (front_sign's skip set) for the host sign."""
    sides = _four_sides(o)
    own = min(float(o["size"][0]), float(o["size"][1]))
    c = np.asarray(o["center"], float)
    room_xy = (np.array([-np.asarray(E)[:3, :3].T @ np.asarray(E)[:3, 3] for E in frames["E"]])[:, :2]
               if isinstance(frames, dict) and len(frames.get("E", [])) else c[None, :2])   # the room side
    gap = {s[0]: _face_wall_gap(c[:2] + s[3] * s[2], s[2], walls_ab, room_xy) for s in sides}
    at = [s for s in sides if gap[s[0]] < own]
    wall_back = at[0] if len(at) == 1 else None
    r = {"rule": FRONT_FOUR_RULE, "candidates": [s[0] for s in sides], "wall_gap_m": {k: round(v, 4) for k, v in gap.items()},
         "own_min_side_m": round(own, 4), "wall_back": wall_back[0] if wall_back else ("none" if not at else "both")}
    vw = None
    if own_points is None:
        r["views"] = f"no G-SAM evidence (${PERSON_ENV} unset)"
    else:
        Q, inst = own_points(o)
        r["instances"] = inst
        if not len(Q):
            r["views"] = "no own G-SAM instance (none naming the category with > 1/2 of its points in the box)"
        else:
            vw = side_views(o, np.asarray(Q, float), frames, sides, S)
            r["views"] = vw
    if vw is not None:
        b0 = _views_front(vw, sides, S)
        if b0 is not None:
            if wall_back is not None and wall_back[0] == b0[0]:
                return {**r, "decision": "unchanged", "why": "seen side is the single side at a wall (contradiction): yaw kept"}
            return {**r, "decision": "front", "sign_source": "views", "front_side": b0[0], "front_dir": [float(v) for v in b0[2]]}
        r["views_why"] = "no side seen > FOUR_VIEW_RATIO x the next side with >= CLUSTER_MIN_FRAMES frames"
    hf = _host_front(o, hosts) if hosts else None
    if hf is not None:   # resting on wall-attached casework (a hob / sink on a counter): the host's measured front
        return {**r, "decision": "front", "sign_source": "host " + hf[0] + " (F1 front)", "front_dir": [float(v) for v in hf[1]]}
    if wall_back is not None:
        return {**r, "decision": "front", "sign_source": "wall (weak)", "front_side": "opposite " + wall_back[0],
                "front_dir": [float(v) for v in -wall_back[2]]}
    return {**r, "decision": "unchanged", "why": "no seen side and no single wall side: yaw kept"}


def front_sign(ents: list, boxes: dict, skip, S, walls_ab: list, fused, own_points=None) -> tuple[list, dict]:
    """FRONT_SIGN_RULE on objects.pkl entries (boxes = seed_boxes(ents)); fused() -> (P, frames), called only when a Sofa / Bed
    box is present (its frames = the seen filter's views; its points are not read). own_points = own_instance_points
    (None = $LR_T3_PERSON_MASK unset -> no height evidence, recorded; FRONT_ABSTAIN_RULE: the declared axis is still
    applied). -> (entries, record). An unchanged box (square footprint) or a step-0 box keeps its entry.
    FRONT_FOUR_RULE: also every free-standing FRONT_FOUR_CATS box (chairs / TVs: chair_front calls four_front itself)."""
    legacy = os.environ.get(CHAIR_LEGACY_ENV, "0") == "1"
    rec = {"rule": FRONT_SIGN_RULE, "legacy_env": legacy, "objects": {}}
    todo = {e["object_type"] for e in ents if (boxes.get(e["object_type"]) or {}).get("category") in FRONT_SIGN_AXIS
            and e["object_type"] not in skip}
    four = {e["object_type"] for e in ents if e["object_type"] not in skip
            and (boxes.get(e["object_type"]) or {}).get("category") in FRONT_FOUR_CATS}
    if legacy or not (todo or four):
        return ents, rec
    if four:
        rec["four_rule"] = FRONT_FOUR_RULE
    _, frames = fused()
    out = []
    for e in ents:
        n = e["object_type"]
        if n in four:   # FRONT_FOUR_RULE
            o = boxes[n]
            r = four_front(o, own_points, frames, walls_ab, S, hosts={h: boxes[h] for h in skip if h in boxes})
            r.update(category=o["category"], yaw_before=round(float(o["yaw"]), 4), front_before_deg=_front_deg(o["yaw"]))
            if r["decision"] != "front":
                rec["objects"][n] = r
                out.append(e)
                continue
            k = chair_step(o, r.pop("front_dir"))
            ne, y = _turned(e, n, o, k)
            r.update(step_deg=90 * k, yaw_after=round(y, 4), front_after_deg=_front_deg(y), sizes_swapped=bool(k % 2))
            rec["objects"][n] = r
            out.append(ne if k else e)
            continue
        if n not in todo:
            out.append(e)
            continue
        o = boxes[n]
        r = _own_front_evidence(o, own_points, frames, walls_ab, S)   # 11-16b FRONT_POINTS_RULE
        if r["decision"] == "unchanged":   # FRONT_ABSTAIN_RULE: evidence abstain -> declared axis (square: unchanged)
            r = _abstain_axis(o, r, walls_ab)
        r.update(category=o["category"], yaw_before=round(float(o["yaw"]), 4), front_before_deg=_front_deg(o["yaw"]))
        if r["decision"] not in ("front", "axis"):
            rec["objects"][n] = r
            out.append(e)
            continue
        fd, ad = r.pop("front_dir", None), r.pop("axis_dir", None)
        if fd is not None:
            k = chair_step(o, fd)
        else:   # FRONT_AXIS_RULE deterministic choice: the smaller of the two steps with the front on the declared axis
            ks = sorted({chair_step(o, ad), chair_step(o, [-v for v in ad])})
            k = ks[0]
            r["axis_steps_deg"] = [90 * s for s in ks]
        ne, y = _turned(e, n, o, k)
        r.update(step_deg=90 * k, yaw_after=round(y, 4), front_after_deg=_front_deg(y), sizes_swapped=bool(k % 2))
        rec["objects"][n] = r
        out.append(ne)
    return out, rec


# P5 ($LR_T3_PERSON_MASK=<frame-A G-SAM evidence dir>, default unset = unchanged): a box whose FIRST
# names answer is a person (prep_inputs PERSON_WHAT) is not furniture. The re-ask ("name the furniture under or behind
# the person") can turn such a box into a Chair (a PC tower + a seated person). Such a box keeps the re-asked category
# only when that object's own photo mask exists: a G-SAM instance with more than half of its points in the box (GsamMasks.assign,
# parts/rule.py) whose most frequent phrase names the category (_p5_compatible below) and that has a mask in one of the
# re-ask's own views; otherwise the box leaves objects.pkl for unprocessed.json (recorded, never silently). Applied here, at the
# only emitter of the folder, because the names answers are reused (0 calls). No new number.
PERSON_ENV = "LR_T3_PERSON_MASK"
# the escaped characters are the Korean word for "person": a model may answer in Korean
PERSON_WHAT = re.compile(r"\b(person|persons|people|human|humans|man|woman|men|women|child)\b|\uc0ac\ub78c", re.I)   # copied from prep_inputs.py:94
PERSON_RULE = ("P5 LR_T3_PERSON_MASK: a box whose first names answer is a person keeps its re-asked furniture category only when "
               "a G-SAM instance with > 1/2 of its points in the box has a most frequent phrase naming that category and a mask in a "
               "re-ask view; else it goes to unprocessed.json (recorded).")
# The current names question (prep_inputs.py NAME_PROMPT "A person is never the object: ... name the
# furniture under or behind the person") never answers "person", so the first-answer trigger above never fires on a fresh names
# step. The person is then stated only in the answer's own words, its "reason" ("the chair beneath the person wearing black",
# "overlaps a person standing at the white work table"). Same owner, same judge, trigger only: such a box goes through the
# same own-mask test with that answer's views (kept -> PERSON_TOP_RULE lowers its top; no own mask -> unprocessed.json as a
# person). Only a reason that puts the person IN the box: the prompt's own two relations are "name the furniture under ... the
# person" (sits on / stands at: the person is in the box) and "behind the person" (blocks: the person stands in front, outside the
# box), so the reason must say the object is under / beneath the person or the box overlaps the person (PERSON_IN). A person named
# only as behind / beside / obscuring ("cupboard doors behind the person", "beside the seated people") is not read:
# PERSON_TOP_RULE would lower the top of a cabinet that only stands behind someone.
# The inventory-list path writes reason "" (prep_inputs list_names) and drops its person_frames boxes itself (seed_edit/write.py),
# so it is not read here. No new number, no switch, no scene word; PERSON_WHAT = the existing word list.
PERSON_IN = re.compile(r"\b(under|underneath|beneath|overlap|overlaps|overlapping)\b", re.I)
PERSON_SAID_RULE = ("a box whose current names answer puts a person in the box (its reason names a person (PERSON_WHAT) "
                    "with the object under / beneath it or the box overlapping it (PERSON_IN)) goes through PERSON_RULE's own-mask "
                    "test with that answer's views: kept with its furniture category only when a G-SAM instance with > 1/2 of its "
                    "points in the box has a most frequent phrase naming the category and a mask in one of those views (then "
                    "PERSON_TOP_RULE); else it goes to unprocessed.json as a person (recorded). A person only behind / beside the "
                    "object is not read.")


def _p5_trigger(r: dict) -> str | None:
    """Which statement of a category_map row puts a person in the box: 'first_answer' (P5, the re-ask path), 'reason'
    (the current names answer's own words: PERSON_WHAT and PERSON_IN in its reason), None."""
    if PERSON_WHAT.search(str((r.get("vlm_first") or {}).get("what") or "")):
        return "first_answer"
    why = str((r.get("vlm") or {}).get("reason") or "")
    if PERSON_WHAT.search(why) and PERSON_IN.search(why):
        return "reason"
    return None


# The three helpers P5 reads (load of the detections, compatible, instance_phrases). GsamMasks = seed_edit/parts/rule.py.
def _p5_load(e_dir, ids: list[int]):
    """GsamMasks (seed_edit/parts/rule.py: sha256-checked mc_state + object_dict; frames must equal the run's frame-A ids)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.parts.rule import GsamMasks
    return GsamMasks(e_dir, ids)


_P5_PREFIX_WORDS = {"chair": ("chair",), "table": ("table", "desk"), "storage": ("cabinet", "shelf", "storage"), "sofa": ("sofa",),
                    "bed": ("bed",), "television": ("television",), "refrigerator": ("refrigerator",), "sink": ("sink",),
                    "washerdryer": ("washing machine", "clothes dryer", "dryer")}
_P5_MIN_MASK_PX = 400   # = stage1/audit_masks/gsam_masks.py OVERLAP_RULE min_mask_px (the painting rule that made the masks)


def _p5_compatible(category, phrase: str) -> bool | None:
    """Box category (LR-A prefix, any case) vs one G-SAM phrase: True / False; None = no vocabulary word for that prefix."""
    words = _P5_PREFIX_WORDS.get(str(category or "").lower())
    if not words:
        return None
    return any(w in str(phrase).lower() for w in words)


def _p5_instance_phrases(gsam, e_dir) -> dict[int, dict]:
    """{instance: {"phrases": {phrase: number of its masks}, "frames": scan frame ids with a mask}} from
    <e_dir>/reconcile/detections_full.json (mask id -> detection by the painting rule of stage1/audit_masks/gsam_masks.py:
    ascending conf, stable, masks under MIN_MASK_PX skipped, ids 1..n; png q = frames_src[q], gsam_masks.py)."""
    recs = json.loads((Path(e_dir) / "reconcile" / "detections_full.json").read_text())
    st = np.load(Path(e_dir) / "mc_state.npz", allow_pickle=False)
    src = [int(x) for x in st["frames_src"]]
    by_f: dict[int, list] = {}
    for r in recs:
        by_f.setdefault(int(r["frame"]), []).append(r)
    id_phrase: dict[tuple[int, int], str] = {}
    for q, f in enumerate(src):
        rs = by_f.get(f, [])
        kept = [k for k in np.argsort([float(r["conf"]) for r in rs], kind="stable") if rs[k]["mask_px"] >= _P5_MIN_MASK_PX]
        for i, k in enumerate(kept):
            id_phrase[(q, i + 1)] = rs[k]["phrase"]
    out = {}
    for k, v in gsam.inst.items():
        c: dict[str, int] = {}
        for q, mids in v["masks"].items():
            for mid in mids:
                ph = id_phrase.get((int(q), int(mid)))
                if ph is not None:
                    c[ph] = c.get(ph, 0) + 1
        out[k] = {"phrases": c, "frames": {src[int(q)] for q in v["masks"]}}
    return out


def person_rule(in_dir: Path, ents: list, scan_a: Path, S, seed_boxes) -> tuple[list, list, list]:
    """P5 -> (kept entries, decision records, unprocessed items to append)."""
    e_dir = os.environ.get(PERSON_ENV, "").strip()
    if not Path(e_dir).is_dir():
        raise SystemExit(f"${PERSON_ENV}={e_dir!r}: not a G-SAM evidence dir")
    cmap = json.loads((in_dir / "category_map.json").read_text())
    rows = {r.get("name"): r for r in cmap.get("rows", []) if r.get("name") and _p5_trigger(r)}   # + the answer's reason
    present = {e["object_type"] for e in ents}
    todo = sorted(n for n in rows if n in present)
    if not todo:
        return ents, [], []
    g = _p5_load(e_dir, S.frames_a(scan_a))
    phr = _p5_instance_phrases(g, e_dir)
    boxes = seed_boxes(ents)
    recs, drop, items = [], set(), []
    for n in todo:
        r, cat = rows[n], boxes[n].get("category")
        views = {int(v) for v in (r.get("views") or []) if isinstance(v, int)}
        seen = []
        for c in g.assign(boxes[n]):
            ph = phr[c["id"]]["phrases"]
            top = _top_phrase(ph)
            seen.append({"instance": c["id"], "share_in_box": c["share_in_box"], "top_phrase": top,
                         "compatible": _p5_compatible(cat, top) if top else None,
                         "in_reask_views": sorted(phr[c["id"]]["frames"] & views)})
        ok = [x for x in seen if x["compatible"] and x["in_reask_views"]]
        said = _p5_trigger(r) == "reason"   # the first-answer records stay as they were
        rec = {"object": n, "category": cat, "first_answer": (r.get("vlm_first") or {}).get("what"),
               "reask": (r.get("vlm") or {}).get("what"), "reask_views": sorted(views), "instances": seen, "kept": bool(ok),
               "rule": PERSON_SAID_RULE if said else PERSON_RULE,
               **({"trigger": "reason", "reason": (r.get("vlm") or {}).get("reason")} if said else {})}
        recs.append(rec)
        if not ok:
            drop.add(n)
            items.append({**r, "name": None, "dropped_from_objects": n, "why": "P5: the names answer's reason states a person; no own "
                          "photo mask of the named category in the answer's views -> person" if said else "P5: first answer a person; "
                          "no own photo mask of the re-asked category in the re-ask views", "p5": rec})
    return [e for e in ents if e["object_type"] not in drop], recs, items


# PERSON_TOP_RULE: height without the person's points. The person reaches the box through the CuTR box itself (the prep step only
# extends its bottom to the floor), and the G-SAM evidence ($LR_T3_PERSON_MASK) usually has no person phrase, so no
# person point can be removed; what the evidence does hold
# is the chair's OWN instance (person_rule's kept instance), whose seen points end at the chair's own top.
# Same owner (P5): a box P5 kept (first answer a person, own instance of the re-asked
# category in the re-ask views) holds the furniture AND the person the first answer named; its top face is moved down to the
# OWN_LOWER_RULE bound (own_seen: own instance points in the box seen in >= surfaces.CLUSTER_MIN_FRAMES views; percentile 95 =
# seed_edit/cells.lift_mark p95, the bound every inward face move of this file already stops at). Bottom (support) and footprint
# unchanged (the person's legs occlude the seat front, own points under-cover the footprint; no evidence that they are the
# person). Own p95 at / above the top, no seen own point or $LR_T3_PERSON_MASK unset -> unchanged, recorded. No new number, no
# switch; the VLM answer only selects the box (a hint), the height comes from the multi-view own points.
PERSON_TOP_RULE = ("a box PERSON_RULE kept (first names answer a person, re-asked furniture category with its own G-SAM "
                   "instance in a re-ask view) holds the furniture and the person: its top face moves down to its own instance "
                   "points' 95 % height (own_seen: in the box, seen in >= surfaces.CLUSTER_MIN_FRAMES views; OWN_LOWER_RULE's "
                   "bound) when that is below the top; bottom and footprint unchanged; otherwise unchanged, recorded.")


def person_top(ents: list, p5: list, own_points, frames, S, seed_boxes) -> list:
    """PERSON_TOP_RULE on the boxes P5 kept (p5 = person_rule's records, each gets 'top_bound'); -> entries."""
    kept = {r["object"]: r for r in p5 if r.get("kept")}
    if not kept:
        return ents
    boxes = seed_boxes(ents)
    out = []
    for e in ents:
        n = e["object_type"]
        if n not in kept:
            out.append(e)
            continue
        o = boxes[n]
        c, s = [float(x) for x in o["center"]], [float(x) for x in o["size"]]
        z0, z1 = c[2] - s[2] / 2, c[2] + s[2] / 2
        q, olb = own_seen(o, own_points, frames, S)
        tb = {"rule": PERSON_TOP_RULE, "own": olb, "box_z_m": [round(z0, 4), round(z1, 4)]}
        kept[n]["top_bound"] = tb
        if not len(q):
            tb.update(decision="unchanged", why=olb.get("why", "no seen own point"))
            out.append(e)
            continue
        zq = float(np.percentile(q[:, 2], 95))
        tb.update(own_z_p95_m=round(zq, 4), own_z_max_m=round(float(q[:, 2].max()), 4))
        if not z0 < zq < z1:
            tb.update(decision="unchanged", why="own p95 at / above the top (or at / below the bottom)")
            out.append(e)
            continue
        if set(e) != set(KEYS_ENTRY):
            raise SystemExit(f"{n}: entry keys {sorted(e)} != {sorted(KEYS_ENTRY)}")
        ne = object_entry("x", n, [c[0], c[1], (z0 + zq) / 2], [s[0], s[1], zq - z0], float(o["yaw"]))
        ne["file"] = e["file"]
        out.append(ne)
        tb.update(decision="top lowered", top_m=[round(z1, 4), round(zq, 4)], lowered_m=round(z1 - zq, 4))
    return out


# OWN_LOWER_RULE: without it the two shrink sites can cut a box through its own object (F1 depth = median of room-facing points
# = an open shelf's back panel; DEPTH_CLASH_RULE _trim: a box losing the density vote trimmed to a slab). Same rule as
# seed_edit/own_bound.py (not imported): "a measured
# face may not cut inside the object's own lifted points (split child: its lift_mark p05 / p95, the extent the
# cuts already use)". Here the own points are the box's own G-SAM instance points (own_instance_points, as CHAIR_BACK_RULE)
# seen in >= surfaces.CLUSTER_MIN_FRAMES views; percentiles = lift_mark's 5 / 95. The box still comes from CuTR; the own points
# only bound how far a face may move inward (not point-lifting as the basis). No new number, no switch: evidence dir =
# $LR_T3_PERSON_MASK (unset -> nothing changes, recorded).
OWN_LOWER_RULE = ("a face moved inward by F1 (thin_wall_box depth) or by DEPTH_CLASH_RULE (_trim) may not cut inside the "
                  "box's own G-SAM instance points (own_instance_points: instances with > 1/2 of their points in the box whose most "
                  "frequent phrase names the category) inside the box and seen as surface in >= surfaces.CLUSTER_MIN_FRAMES views "
                  "(surfaces.query): on the moved axis the face stays at or beyond their 5 / 95 % percentile (seed_edit/cells.lift_mark "
                  "p05 / p95; source own_bound.py rule (a)). F1: front from the wall >= own p95. _trim: the cut stops at own p05 / p95; "
                  "the overlap left stays in the input and is recorded 'left to LR-A' (DEPTH_CLASH_RULE's existing record path). No own "
                  "instance, no seen own point or $LR_T3_PERSON_MASK unset -> rule not applied, recorded.")


def own_seen(o: dict, own_points, frames, S) -> tuple[np.ndarray, dict]:
    """OWN_LOWER_RULE points of one box -> (own instance points inside it seen in >= CLUSTER_MIN_FRAMES views (n, 3), record).
    Same filter as chair_back_evidence (S.in_obb, S.query n_occ)."""
    if own_points is None:
        return np.zeros((0, 3)), {"applied": False, "why": f"rule not applied: no G-SAM evidence (${PERSON_ENV} unset)"}
    Q, inst = own_points(o)
    Q = np.asarray(Q, float)
    r = {"instances": inst}
    if not len(Q):
        return np.zeros((0, 3)), {**r, "applied": False, "why": "rule not applied: no own G-SAM instance (none naming the "
                                                                "category with > 1/2 of its points in the box)"}
    q = Q[S.in_obb(Q, o)]
    r["own_points_in_box"] = int(len(q))
    if len(q):
        q = q[S.query(q, frames)["n_occ"] >= S.CLUSTER_MIN_FRAMES]
    r["seen_points"] = int(len(q))
    if not len(q):
        return np.zeros((0, 3)), {**r, "applied": False, "why": "rule not applied: no seen own-instance point in the box"}
    return q, {**r, "applied": True}


def _f1_front(m: dict) -> float:
    """Front distance from the wall F1 used (record m of thin_wall_box): the OWN_LOWER_RULE bound when it raised the median."""
    return (m.get("own_lower_bound") or {}).get("front_from_wall_m", m["front_from_wall_median_m"])


# FLUSH_RULE: F1 measures a wall_attached box's depth as the median distance of its own
# room-facing depth points from the wall plane. When that front lies within one fuse voxel (surfaces.VOXEL_M, the resolution of
# these points; the tie every other rule of this file uses) of the wall plane, nothing of the object stands in the room: it IS
# the wall's surface (a flush wall panel with recessed lit niches). Written as a box a few mm thick it would become a generated
# cabinet that a wall TV mounted on it pierces. Such a box leaves
# objects.pkl; its measurement is written in manifest.json "flush" (never silent; not unprocessed.json, which the stage-1 list
# path never opens); the inventory drops it with the closed rule flat_thin and the measured thickness (supervise/observe.py
# inventory_from_run reads manifest "flush"); its insets keep their own boxes on the wall and it gets no niche rows. The shell
# wall carries its look (stage 3). No new number, no switch, no scene word.
FLUSH_RULE = ("a wall_attached box whose F1 front (own room-facing depth median, OWN_LOWER_RULE bound when raised) lies "
              "within one fuse voxel (surfaces.VOXEL_M) of the wall plane has no volume in the room: it is the wall's surface. It "
              "leaves objects.pkl, recorded in manifest.json 'flush' (inventory: dropped, rule flat_thin); its insets keep their "
              "own boxes; no niche row.")


class NotMeasured(Exception):
    """F1 depth measurement impossible for one item (no room-facing depth points in its slab)."""


def thin_wall_box(box: dict, walls_ab: list, cams_xy: np.ndarray, P: np.ndarray, N: np.ndarray,
                  exclude: tuple = (), own: np.ndarray | None = None) -> tuple[dict, dict]:
    """F1 rule (docstring). box = Z-up {center, size [along yaw, across, height], yaw}. -> (new Z-up box c/size/yaw, record).
    exclude = [(name, u0, u1, z0, z1)] wall rectangles (same wall frame) of objects mounted IN this one (F1b): the depth points
    there are their surface, not this object's, so they do not enter this object's median.
    own = OWN_LOWER_RULE points (own_seen; None / empty = rule not applied): the front never lies inside their p95 from
    the wall (the median is kept in the record)."""
    R = wall_rect(box, walls_ab, cams_xy)
    wi, a, t, n = R["wi"], R["a"], R["t"], R["n"]
    u0, u1, d_far, z0, z1 = R["u0"], R["u1"], R["d_far"], R["z0"], R["z1"]
    if d_far <= 0:   # input box kept, recorded by the
        # caller (main F1 loop: not_measured; WALL_HOST_RULE: host not measurable). Seen with predicted depth: one straight wall
        # line over a non-planar panel wall, the real surface 0.09 m behind the line at a wall-mounted TV whose box lies behind it
        raise NotMeasured(f"box entirely behind wall {wi} (far face {d_far:.3f} m): input box kept, not measured")
    U, D = (P[:, :2] - a) @ t, (P[:, :2] - a) @ n
    inside = (U >= u0) & (U <= u1) & (P[:, 2] >= z0) & (P[:, 2] <= z1) & (D > 0) & (D <= d_far)
    n_rect = int(inside.sum())
    for _, eu0, eu1, ez0, ez1 in exclude:
        inside &= ~((U >= eu0) & (U <= eu1) & (P[:, 2] >= ez0) & (P[:, 2] <= ez1))
    comp = np.c_[N[:, :2] @ t, N[:, :2] @ n, N[:, 2]]
    front = (np.argmax(np.abs(comp), axis=1) == 1) & (comp[:, 1] > 0)
    sel = inside & front
    if not sel.any():   # the item is left unchanged and recorded (module rule "No answer -> nothing
        # changes for that item (recorded)" applied to a missing measurement: a TV screen surface can lie behind
        # the wall line, with no room-facing point in front of it)
        raise NotMeasured(f"no room-facing depth points in front of wall {wi} inside the box extent: not measured")
    dep = float(np.median(D[sel]))
    q25, q75 = (float(x) for x in np.percentile(D[sel], [25, 75]))
    med, lb = dep, None
    if own is not None and len(own):   # OWN_LOWER_RULE: the front face (back face = wall plane) never inside own p95
        Dq = (np.asarray(own, float)[:, :2] - a) @ n
        o05, o95 = (float(x) for x in np.percentile(Dq, [5, 95]))
        lb = {"own_seen_points": int(len(own)), "own_from_wall_p05_p95_m": [round(o05, 4), round(o95, 4)], "rule": OWN_LOWER_RULE}
        if dep < o95:
            dep = o95
            lb.update(front_from_wall_m=round(dep, 4), raised_by_m=round(dep - med, 4))
        else:
            lb["kept"] = "median >= own p95"
    cxy_new = a + t * (u0 + u1) / 2 + n * dep / 2
    new = {"c": [float(cxy_new[0]), float(cxy_new[1]), (z0 + z1) / 2], "size": [u1 - u0, dep, z1 - z0],
           "yaw": f1_yaw(t, n)}   # F1_FRONT_RULE: generator front into the room
    rec = {"wall": f"Wall{wi}", "wall_index": wi, "room_normal_xy": n.round(6).tolist(), "u_m": [round(u0, 4), round(u1, 4)],
           "z_m": [round(z0, 4), round(z1, 4)], "input_far_face_from_wall_m": round(d_far, 4),
           "input_near_face_from_wall_m": round(R["d_near"], 4),
           "depth_points": int(sel.sum()), "depth_points_in_extent_any_normal": int(inside.sum()),
           "front_from_wall_median_m": round(med, 4), "front_from_wall_q25_q75_m": [round(q25, 4), round(q75, 4)],
           "new_box": {k: (np.round(v, 5).tolist() if isinstance(v, list) else round(v, 5)) for k, v in new.items()}}
    if exclude:   # F1b host: what was left out of its median (record only when it applies; other records unchanged)
        rec["excluded_inset_rects"] = {e[0]: {"u_m": [round(e[1], 4), round(e[2], 4)], "z_m": [round(e[3], 4), round(e[4], 4)]}
                                       for e in exclude}
        rec["depth_points_in_extent_before_exclusion"] = n_rect
    if lb:   # OWN_LOWER_RULE (record only when it was evaluated)
        rec["own_lower_bound"] = lb
    return new, rec


def wall_insets(rects: dict) -> dict:
    """F1b (docstring): rects = {name: wall_rect()} of the wall_attached objects. Two of them on the same wall whose wall
    rectangles (u x z) overlap (open intervals) cannot both fill that wall column: the smaller rectangle (area) is mounted IN the
    larger one (its box encloses it: a TV in a built-in unit). -> {host: [inset, ...]} (sorted). Equal areas: no rule -> raise."""
    out: dict = {}
    names = sorted(rects)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            A, B = rects[p], rects[q]
            if A["wi"] != B["wi"]:
                continue
            if not (A["u0"] < B["u1"] and B["u0"] < A["u1"] and A["z0"] < B["z1"] and B["z0"] < A["z1"]):
                continue
            area = {p: (A["u1"] - A["u0"]) * (A["z1"] - A["z0"]), q: (B["u1"] - B["u0"]) * (B["z1"] - B["z0"])}
            if area[p] == area[q]:
                raise SystemExit(f"{p} / {q}: overlapping wall rectangles of equal area, cannot tell which is mounted in which")
            host, inset = (p, q) if area[p] > area[q] else (q, p)
            out.setdefault(host, []).append(inset)
    return {h: sorted(v) for h, v in sorted(out.items())}


class NotANiche(Exception):
    """niche_row refusal (the inset's wall rectangle spans the host's whole
    width or height): the row is skipped and recorded (niches_skipped / wall_hosts)."""


def is_band(host_rect: dict, inset_rect: dict) -> bool:
    """niche_row's refusal test (unchanged): the inset's wall rectangle spans the host's whole width or whole height."""
    H = host_rect
    return ((inset_rect["u0"] <= H["u0"] and inset_rect["u1"] >= H["u1"])
            or (inset_rect["z0"] <= H["z0"] and inset_rect["z1"] >= H["z1"]))


def niche_row(host_rect: dict, inset: str, inset_rect: dict) -> dict:
    """F1b: the inset's wall rectangle clipped to the host's, in the host box's own normalized frame (x along the box's +x =
    the wall direction a->b, the yaw thin_wall_box gives; z = height; both in [-0.5, 0.5]); the cut runs through the host's whole
    depth (wall plane to front) because the inset's box also starts at the wall plane (F1 back face).
    x = along the host box's own +x (f1_axes); = a->b only under $LR_T3_F1_LEGACY_YAW, else mirrored when +x = -(a->b)."""
    H = host_rect
    if is_band(H, inset_rect):   # NotANiche: the caller records the skip
        raise NotANiche(f"{inset}: its wall rectangle spans the host's whole width or height - a band beside it, not a niche in it")
    return {"inset": inset, **_norm_rect(H, inset_rect), "depth": "through: wall plane to the host front"}


def _norm_rect(H: dict, rect: dict) -> dict:
    """niche_row's arithmetic: a wall rectangle clipped to the host's, in metres along the wall /
    in height and in the host box's own normalized frame."""
    W, Hh = H["u1"] - H["u0"], H["z1"] - H["z0"]
    uc, zc = (H["u0"] + H["u1"]) / 2, (H["z0"] + H["z1"]) / 2
    u = [max(H["u0"], rect["u0"]), min(H["u1"], rect["u1"])]
    z = [max(H["z0"], rect["z0"]), min(H["z1"], rect["z1"])]
    sx = float(np.sign(f1_axes(H["t"], H["n"])[0] @ H["t"])) if "t" in H else 1.0   # host +x vs a->b (+1 / -1)
    return {"u_m": [round(x, 4) for x in u], "z_m": [round(x, 4) for x in z],
            "x_norm": sorted(round(sx * (x - uc) / W, 6) for x in u), "z_norm": [round((x - zc) / Hh, 6) for x in z]}


def member_row(host_rect: dict, name: str, box: dict, rect: dict, source: str) -> dict:
    """HOST_MEMBER_RULE: a folded container of a run host as a row of wall_niches.json "members" (reader: seed_edit/rgbd_scene.
    members -> generate.py host brief). Same frame as niche_row; no band refusal (a folded column may span the host's whole
    height: it is a part of the host, not a cavity in it). "box" = the member's own input box (Z-up): it is no object any more,
    so the reader re-expresses the row on the CURRENT host box from this box."""
    return {"inset": name, "part": "casework", "category": str(box.get("category") or "").lower(), "source": source,
            "box": {"center": [round(float(v), 5) for v in box["center"]], "size": [round(float(v), 5) for v in box["size"]],
                    "yaw": round(float(box["yaw"]), 5)}, **_norm_rect(host_rect, rect)}


# Wall host. F1b (wall_insets) finds a host only when one CuTR box already ENCLOSES the other's wall
# rectangle (a counter over its sink and stove). A built-in whose appliances stand side by side with / under its
# cabinets (a laundry wall: washers beside and under a cupboard) gets no host there: the washers are never judged (judge.items_of
# category gate WALL_MOUNTED | WALL_HUNG_CAPABLE) and no rectangle overlaps another. Same owner extended: the run of touching boxes
# on one wall gives ONE host (the run's own largest container box, extended, name kept) and the appliances become F1b niche rows
# (cut_niches / generate.py F3 read them as before). No new box or name is made (a new enclosing box would clash with the
# objects inside it); layout/graph.EXPECTED_CONTAINMENT lists the (appliance, container)
# pairs, and a host that would cover any other box is not made.
WALL_HOST_RULE = (
    "a built-in run on one wall = wall_attached container boxes (judge; container = a WALL_HUNG_CAPABLE category that "
    "layout/graph.EXPECTED_CONTAINMENT names as a container) and never-judged appliance boxes (a category outside judge.py's "
    "WALL_MOUNTED | WALL_HUNG_CAPABLE gate that EXPECTED_CONTAINMENT puts inside a container) whose wall-frame extents (along "
    "the wall, height, depth from the wall plane) touch: gap <= merge_boxes.DEFAULT_VGAP on all three axes (overlap counts); "
    "boxes already in an F1b host / inset pair are not members. A run holding >= 1 appliance and >= 1 container -> ONE host = "
    "the container with the largest wall rectangle (name kept), its input box extended to the run's wall rectangle and the "
    "run's farthest face from the wall (then F1 as every wall_attached box, appliance rectangles left out of its median); the "
    "other containers of the run are folded into it (removed, recorded with their boxes); the appliances keep their own boxes "
    "and become through-depth niche rows. An appliance whose rectangle spans the run's whole width or height (niche_row band) "
    "leaves the run (recorded) and the rest is re-run. Skipped and recorded: the host would cover a box outside the run "
    "(open-interval overlap along the wall, in height and in depth); the pairs step answered separate_object for a container "
    "and another member; the extended box is nearest another wall; the host cannot be measured (F1). No new number.")


# HOST_MEMBER_RULE: WALL_HOST_RULE takes only wall_attached containers, so a host stops short of a narrow column beside the machines
# that the mount question answered free_standing. Same owner extended; the judge decides, code never overturns its answer. Kept
# apart from WALL_HOST_RULE's text so that a scene without a confirmed member writes the same bytes as before. A fridge wall is NOT
# hosted by this rule (its appliance pairs are not in layout/graph.EXPECTED_CONTAINMENT).
HOST_MEMBER_RULE = (
    "the host covers the whole built-in run on its wall. A container box (WALL_HOST_RULE's container categories) that "
    "the mount judge answered free_standing and that touches a WALL_HOST_RULE host run (same three-axis touch gap; through "
    "other such boxes too) is a member CANDIDATE; judge.py asks ONE closed question per candidate (part_of_run / separate / "
    "unknown; judge/host_members.json) and only part_of_run joins - code never overturns the answer. A confirmed member is "
    "folded into the host like the run's other containers (the host stays the largest wall_attached container, name kept; "
    "folded boxes are written to wall_niches.json 'members' for the host's brief). The member-extended run replaces the base "
    "run's host only when the box the host gets (F1-measured, the build's own F1 call) covers no box outside the run (open "
    "intervals along the wall, in height and in depth), is nearest the run's wall, is measurable, no pairs-step "
    "separate_object pair lies inside it and it meets no other extended host; otherwise the base host stays and the members "
    "are recorded as refused with the reason. Not 'covered': an outside box that already overlaps a run member's own input box "
    "and whose centre lies outside the host box - that pair clashes without the fold too and stays DEPTH_CLASH_RULE's to "
    "separate (the F1-measured host does not yield); it is recorded as a neighbour contact. No new number.")
# BUILTIN_RUN_RULE: a built-in is taken as one large object with its contents inside, not split into pieces; this outranks the
# pairs step's separate_object answers for built-ins. POST-HOC: written after a built-in of one development room
# stayed three boxes. Same owner extended. Kept apart
# from WALL_HOST_RULE's text: a scene where it does not fire writes the same bytes as before.
BUILTIN_RUN_RULE = (
    "a built-in is one host. (a) A touching run on one wall of >= 2 wall_attached container boxes and no appliance is a "
    "WALL_HOST_RULE run too (host = the largest wall rectangle, extended over the run; the others folded into it). (b) A pairs-step "
    "separate_object answer between two members of a run no longer skips the run (recorded as overruled); every other skip test "
    "of WALL_HOST_RULE is unchanged. No new number.")
# APPLIANCE_HOST_RULE / COVER_MEMBER_RULE: a washer or fridge standing in a built-in belongs to that built-in. POST-HOC: written
# after the laundry / fridge walls of one development room got no host. Same owner extended; kept apart
# from WALL_HOST_RULE's text. Every run writes one decision record (manifest wall_hosts "decisions").
# When an appliance built-in host would cover another box, that box is asked about too; the existing closed host-member question
# (judge.host_members, agree2, part_of_run / separate / unknown) is that
# question's one owner: part_of_run = "part of / inside the built-in").
COVER_MEMBER_RULE = (
    "an appliance run whose host would cover boxes outside it (no other skip reason, no passing sub-run) sends each "
    "covered box to the host-member question. All answered: part_of_run -> the box is a run member (folded into the host, "
    "counted); separate -> the run is cut back along the wall to stop at that box, on the side that keeps more appliances "
    "(members across the cut, appliances included, leave the run, recorded; none kept -> skipped); then every WALL_HOST_RULE "
    "test again. Any unknown / missing answer -> skipped as before, recorded. No new number.")
APPLIANCE_HOST_RULE = (
    "(a) a container box whose mount judge answer is 'unknown' (the two answers disagree = no agent answer) is a run "
    "member when it touches an appliance (directly or through such containers; same three-axis touch gap); it never forms a "
    "container-only run. (b) A run with an appliance whose host would cover boxes outside the run (and no other skip reason) is "
    "replaced by its sub-run grown from the appliances: a touching container joins (sorted by name, repeated) only when the "
    "host of the grown run passes every WALL_HOST_RULE test. No new number.")
MEMBERS_FILE = "host_members.json"     # = judge.MEMBERS_FILE (written only by judge.host_members; read only here)
MEMBER_YES = "part_of_run"             # = judge.MEMBER_ANSWERS[0]


def member_answers(judge_dir, want_md5: dict | None = None, real: bool = False) -> dict | None:
    """judge/host_members.json or None when the judge wrote none (no candidate). real = build_inputs.judged's checks (a real
    judge, made for this input), as for answers.json."""
    p = Path(judge_dir) / MEMBERS_FILE if judge_dir is not None else None
    if p is None or not p.is_file():
        return None
    M = json.loads(p.read_text())
    if real and M.get("mode") != "ask":
        raise SystemExit(f"{p} mode {M.get('mode')!r}: only a real judge (mode 'ask') builds an input")
    if want_md5 is not None and M.get("input_md5") != want_md5:
        raise SystemExit(f"host member answers are for another input: {M.get('input_md5')} != {want_md5}")
    return M


def wall_host_cats() -> tuple[set, set]:
    """WALL_HOST_RULE categories from LR-A's own tables (layout/graph.py, values unchanged): (containers, appliances)."""
    from litereality_agent.pipeline.scene_init.layout.graph import EXPECTED_CONTAINMENT, WALL_HUNG_CAPABLE, WALL_MOUNTED
    containers = {y for _, y in EXPECTED_CONTAINMENT} & WALL_HUNG_CAPABLE
    appliances = {x for x, y in EXPECTED_CONTAINMENT if y in containers} - (WALL_MOUNTED | WALL_HUNG_CAPABLE)
    return containers, appliances


def _gap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Distance between two closed intervals (0 when they touch or overlap)."""
    return max(b0 - a1, a0 - b1, 0.0)


def wall_extent(box: dict, R: dict) -> dict:
    """A box's extent in the wall frame of rect R (wall_rect: a, t, n): u along the wall, z, depth d from the wall plane (near face
    clipped at the plane, as EMBED_RULE's embedded_box)."""
    cxy = box_corners_xy(box)
    u, d = (cxy - R["a"]) @ R["t"], (cxy - R["a"]) @ R["n"]
    c, h = float(box["center"][2]), float(box["size"][2]) / 2
    return {"u0": float(u.min()), "u1": float(u.max()), "d0": max(float(d.min()), 0.0), "d1": float(d.max()), "z0": c - h, "z1": c + h}


def _touch3(A: dict, B: dict, g: float) -> bool:
    """WALL_HOST_RULE touching: same wall, gap <= g along the wall, in height and in depth (wall_rect dicts)."""
    return (A["wi"] == B["wi"] and _gap(A["u0"], A["u1"], B["u0"], B["u1"]) <= g and _gap(A["z0"], A["z1"], B["z0"], B["z1"]) <= g
            and _gap(max(A["d_near"], 0.0), A["d_far"], max(B["d_near"], 0.0), B["d_far"]) <= g)


def _components(names: list, R: dict, g: float) -> list[list[str]]:
    """Connected groups (sorted names, sorted by first name) of the touching graph."""
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            if _touch3(R[p], R[q], g):
                parent[root(q)] = root(p)
    out: dict = {}
    for n in names:
        out.setdefault(root(n), []).append(n)
    return sorted((sorted(v) for v in out.values()), key=lambda v: v[0])


def _run_rect(comp: list, R: dict) -> dict:
    """The run's wall rectangle (u, z union) on its wall, far face = the farthest member face; a, t, n of the wall."""
    r0 = R[comp[0]]
    return {"wi": r0["wi"], "a": r0["a"], "t": r0["t"], "n": r0["n"], "u0": min(R[m]["u0"] for m in comp),
            "u1": max(R[m]["u1"] for m in comp), "z0": min(R[m]["z0"] for m in comp), "z1": max(R[m]["z1"] for m in comp),
            "d_far": max(R[m]["d_far"] for m in comp), "d_near": 0.0}


def _box_of_rect(U: dict, like: dict) -> dict:
    """Z-up box whose wall rectangle on U's wall is exactly U (back face = wall plane, front = U's far face); F1 frame yaw."""
    cxy = U["a"] + U["t"] * (U["u0"] + U["u1"]) / 2 + U["n"] * U["d_far"] / 2
    return {**like, "center": [float(cxy[0]), float(cxy[1]), (U["z0"] + U["z1"]) / 2],
            "size": [U["u1"] - U["u0"], U["d_far"], U["z1"] - U["z0"]], "yaw": f1_yaw(U["t"], U["n"])}


def _r4(x):
    return [round(float(v), 4) for v in x] if isinstance(x, (list, tuple, np.ndarray)) else round(float(x), 4)


def wall_hosts(boxes: dict, rects: dict, attached: list, judge: dict, insets: dict, sep_pairs: set, walls_ab: list,
               cams_xy: np.ndarray, P: np.ndarray, N: np.ndarray, members: dict | None = None, f1=None) -> tuple[dict, dict | None]:
    """WALL_HOST_RULE. boxes = seed_boxes of the entries; rects = wall_rect of the wall_attached boxes; judge = {name: answer} of
    the judged objects; insets = F1b {host: [inset]} after the separate-pair filter. -> ({host: {"box", "rects", "apps",
    "folded", "members", "box_before"}}, record or None when the scene has no never-judged appliance box).
    HOST_MEMBER_RULE: members = {candidate: answer} of judge.host_members (None / no "part_of_run" = the result above,
    unchanged); f1 = the build's own F1 call (box, exclude) -> (new box, record) (None = thin_wall_box without own points)."""
    from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
    g = float(MB.DEFAULT_VGAP)
    containers, app_cats = wall_host_cats()
    cat = lambda n: str(boxes[n].get("category") or "").lower()
    existing = set(insets) | {i for v in insets.values() for i in v}
    apps = sorted(n for n in boxes if cat(n) in app_cats and n not in judge and n not in existing)
    cont = sorted(n for n in attached if cat(n) in containers and n not in existing)
    # APPLIANCE_HOST_RULE: containers whose mount judge answer is "unknown" (agree2 disagreement = no agent answer)
    # take part in appliance runs (one built-in host with what is inside)
    unk = sorted(n for n in boxes if cat(n) in containers and judge.get(n) == "unknown" and n not in existing and n not in cont)
    # BUILTIN_RUN_RULE (a): a run of >= 2 containers needs no appliance; no appliance and no such run = no hosts
    R0 = {n: rects[n] for n in cont}
    if not apps and not any(len(c) >= 2 for c in _components(cont, R0, g)):
        return {}, None
    R = {**{n: rects[n] for n in cont}, **{n: wall_rect(boxes[n], walls_ab, cams_xy) for n in apps}}
    if apps and unk:   # only an "unknown" container that touches an appliance (directly or through such containers) joins
        Ru = {n: wall_rect(boxes[n], walls_ab, cams_xy) for n in unk}
        reach, grew = set(), True
        while grew:
            grew = False
            for n in unk:
                if n not in reach and any(_touch3(Ru[n], (R.get(m) or Ru[m]), g) for m in list(apps) + sorted(reach)):
                    reach.add(n)
                    grew = True
        unk = sorted(reach)
        R.update({n: Ru[n] for n in unk})
    else:
        unk = []
    rec = {"rule": WALL_HOST_RULE, "touch_gap_m": g, "touch_gap_source": "merge_boxes.DEFAULT_VGAP",
           "container_categories": sorted(containers), "appliance_categories": sorted(app_cats),
           "appliances": {n: {"wall": f"Wall{R[n]['wi']}", "u_m": _r4([R[n]["u0"], R[n]["u1"]]), "z_m": _r4([R[n]["z0"], R[n]["z1"]]),
                              "depth_from_wall_m": _r4([max(R[n]["d_near"], 0.0), R[n]["d_far"]])} for n in apps},
           "containers": cont, "existing_f1b_members": sorted(existing), "hosts": {}, "skipped": []}
    pool = set(cont) | set(apps) | set(unk)
    rec["decisions"] = []
    if unk:
        rec["unknown_mount_containers"] = unk

    def _host_decision(h, comp, ca, skip):   # the containment as a decision record (one built-in or two objects)
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
        cnt = {}
        for m in comp:
            cnt[cat(m)] = cnt.get(cat(m), 0) + 1
        return W.decision("wall_host", h or comp[0], "", "A1",
                          {"value": {m: judge.get(m, (members or {}).get(m) or "never judged") for m in comp}, "answers": [judge.get(m, (members or {}).get(m)) for m in comp],
                           "agreed": None, "frames": [], "source": "judge mount answers (agree2)"},
                          {"value": {"run": comp, "rows": ca, "counts": dict(sorted(cnt.items()))}, "certainty": "closed",
                           "signal": {"rule": "WALL_HOST_RULE touch gap merge_boxes.DEFAULT_VGAP"}},
                          {"value": None if skip else {"host": h, "members": [m for m in comp if m != h], "rows": ca,
                                                       "counts": dict(sorted(cnt.items()))},
                           "by": "prior", "rule": "class_prior", "estimated": bool(skip) or bool(set(comp) & set(unk))},
                          {"flag": bool(skip) or bool(set(comp) & set(unk)), "candidates": comp,
                           "why": skip or ("mount answer unknown for " + str(sorted(set(comp) & set(unk))) if set(comp) & set(unk)
                                           else "rule: one built-in host")},
                          "stage1/rgbd_scene/build_inputs:wall_hosts")
    while True:   # band appliances leave their run; the rest is re-run (components recomputed)
        drop = []
        for comp in _components(sorted(pool), R, g):
            ca, cc = [x for x in comp if x in apps], [x for x in comp if x not in apps]
            if not ca or not cc:
                continue
            U = _run_rect(comp, R)
            for a in ca:
                if is_band(U, R[a]):
                    drop.append(a)
                    rec["skipped"].append({"appliance": a, "run": comp, "why": "its wall rectangle spans the run's whole width "
                                           "or height (niche_row band): not a niche row, left out of the run",
                                           "run_rect": {"u_m": _r4([U["u0"], U["u1"]]), "z_m": _r4([U["z0"], U["z1"]])}})
        if not drop:
            break
        pool -= set(drop)
    out, done = {}, []

    def _touching(comp, RR) -> dict:   # why a box touching the run is not a member (recorded, never silently left out)
        touching = {}
        for n in sorted(boxes):
            if n in comp:
                continue
            Rn = rects.get(n) or wall_rect(boxes[n], walls_ab, cams_xy)
            if any(_touch3(Rn, RR[m], g) for m in comp):
                touching[n] = ("already in an F1b host / inset pair" if n in existing else
                               f"judge answered {judge[n]} (category {cat(n)})" if n in judge else
                               f"left its run as a band" if n in apps else f"category {cat(n)}: not a container or appliance")
        return touching
    def _host_try(comp):   # the base rule's tests on one run -> (h, U, hb, ca, cc, why, contact, sep)
        ca, cc = [x for x in comp if x in apps], [x for x in comp if x not in apps]
        area = lambda m: (R[m]["u1"] - R[m]["u0"]) * (R[m]["z1"] - R[m]["z0"])   # noqa: E731
        h = max([m for m in cc if m in pool] or cc, key=lambda m: (area(m), m))   # largest wall rectangle (name breaks a tie,
        # as correct.union_box); a covered box that joined as a member is never the host
        U = _run_rect(comp, R)
        hb = _box_of_rect(U, boxes[h])
        why = []
        sep = sorted(sorted(p) for p in sep_pairs if len(p & set(cc)) and p <= set(comp))
        # BUILTIN_RUN_RULE (b): one host per built-in outranks these answers; recorded, not a skip
        cover, contact = [], []
        # HOST_MEMBER_RULE's neighbour-contact clause. POST-HOC: fitted after one development room; unverified elsewhere
        own = {m: wall_extent(boxes[m], U) for m in comp}
        for n in sorted(boxes):
            if n in comp:
                continue
            E = wall_extent(boxes[n], U)
            if E["u0"] < U["u1"] and U["u0"] < E["u1"] and E["z0"] < U["z1"] and U["z0"] < E["z1"] and E["d0"] < U["d_far"] and E["d1"] > 0:
                had = [m for m, O in own.items() if E["u0"] < O["u1"] and O["u0"] < E["u1"] and E["z0"] < O["z1"] and O["z0"] < E["z1"]
                       and E["d0"] < O["d1"] and O["d0"] < E["d1"]]
                cu, cd, cz = (E["u0"] + E["u1"]) / 2, (E["d0"] + E["d1"]) / 2, (E["z0"] + E["z1"]) / 2
                if had and not (U["u0"] < cu < U["u1"] and cd < U["d_far"] and U["z0"] < cz < U["z1"]):
                    contact.append({"box": n, "from_wall_m": _r4([E["d0"], E["d1"]]), "along_wall_m": _r4([E["u0"], E["u1"]]),
                                    "already_overlaps": had, "left_to": "DEPTH_CLASH_RULE"})
                    continue
                cover.append(n)
        if cover:
            why.append(f"the host would cover boxes outside the run: {cover}")
        for h2, U2 in done:   # another run's extended host on the same wall (its members are covered by the test above)
            if (U2["wi"] == U["wi"] and U2["u0"] < U["u1"] and U["u0"] < U2["u1"] and U2["z0"] < U["z1"] and U["z0"] < U2["z1"]
                    and min(U["d_far"], U2["d_far"]) > 0):
                why.append(f"the host would overlap the extended host {h2}")
        HR = wall_rect(hb, walls_ab, cams_xy)
        if HR["wi"] != U["wi"]:
            why.append(f"extended box nearest Wall{HR['wi']}, not the run's Wall{U['wi']}")
        excl = tuple((i, R[i]["u0"], R[i]["u1"], R[i]["z0"], R[i]["z1"]) for i in ca)
        if not why:
            try:
                thin_wall_box(hb, walls_ab, cams_xy, P, N, exclude=excl)
            except NotMeasured as x:
                why.append(f"host not measurable (F1): {x}")
        return h, U, hb, ca, cc, why, contact, sep, cover

    def _cover_answered(comp, U, ans_c):   # (new run, cut record) | (None, why)
        part = sorted(n for n, a in ans_c.items() if a == MEMBER_YES)
        sepb = sorted(n for n, a in ans_c.items() if a == "separate")
        for n in part:   # the member's extents in the run's own wall frame (its own nearest wall may differ)
            E = wall_extent(boxes[n], U)
            R[n] = {"wi": U["wi"], "a": U["a"], "t": U["t"], "n": U["n"], "u0": E["u0"], "u1": E["u1"], "z0": E["z0"],
                    "z1": E["z1"], "d_near": E["d0"], "d_far": E["d1"]}
        run = sorted(set(comp) | set(part))
        cut = {"part_of_run": part, "separate": sepb}
        if sepb:
            lo, hi = -np.inf, np.inf
            for n in sepb:   # the cut side that keeps more appliances (tie: the longer kept stretch, then the right side)
                E = wall_extent(boxes[n], U)
                ap = [x for x in run if x in apps and lo <= R[x]["u0"] and R[x]["u1"] <= hi]
                right = [x for x in ap if R[x]["u0"] >= E["u1"]]   # keep what lies beyond the box's far end
                left = [x for x in ap if R[x]["u1"] <= E["u0"]]
                kr = (len(right), (hi if hi < np.inf else max(R[x]["u1"] for x in run)) - E["u1"])
                kl = (len(left), E["u0"] - (lo if lo > -np.inf else min(R[x]["u0"] for x in run)))
                if not right and not left:
                    return None, f"separate box {n} spans every appliance along the wall: no cut keeps one"
                if kr >= kl:
                    lo = max(lo, E["u1"])
                else:
                    hi = min(hi, E["u0"])
            gone = [x for x in run if R[x]["u0"] < lo or R[x]["u1"] > hi]
            run = [x for x in run if x not in gone]
            cut.update(u_m=[None if lo == -np.inf else round(float(lo), 4), None if hi == np.inf else round(float(hi), 4)],
                       left_run=gone)
        if not any(x not in apps and x in pool for x in run):
            return None, f"no container left in the run after the answers ({cut})"
        return run, cut

    def _sub_run(comp):   # APPLIANCE_HOST_RULE: grow from the appliances, a container joins only when the host stays clear
        S_ = [x for x in comp if x in apps]
        grew = True
        while grew:
            grew = False
            for x in sorted(x for x in comp if x not in apps and x not in S_):
                if any(_touch3(R[x], R[m], g) for m in S_):
                    t = _host_try(sorted(S_ + [x]))
                    if not t[5]:
                        S_.append(x)
                        grew = True
                        break
        return sorted(S_) if any(x not in apps for x in S_) else None
    for comp in _components(sorted(pool), R, g):
        ca, cc = [x for x in comp if x in apps], [x for x in comp if x not in apps]
        if not ca and len(cc) < 2:   # BUILTIN_RUN_RULE (a): a container-only run of >= 2 boxes is a run
            continue
        if not ca:   # a container the mount judge answered "unknown" joins appliance runs only
            cc = [x for x in cc if x not in unk]
            comp = cc
            if len(cc) < 2:
                continue
        if not cc:
            rec["skipped"].append({"run": comp, "why": "no wall_attached container box in the run"})
            rec["decisions"].append(_host_decision(None, comp, [], "skipped: no container box in the run"))
            continue
        h, U, hb, ca, cc, why, contact, sep, cover = _host_try(comp)
        sub, comp0 = None, comp
        if why and cover and ca and why[0].startswith("the host would cover") and len(why) == 1:
            sub = _sub_run(comp)
            if sub is not None:   # the whole run would swallow other boxes: the appliances' own built-in part is the host
                rec["skipped"].append({"run": comp, "host": h, "why": "; ".join(why), "replaced_by_sub_run": sub})
                comp = sub
                h, U, hb, ca, cc, why, contact, sep, cover = _host_try(comp)
        if sub is None and why and cover and ca and why[0].startswith("the host would cover") and len(why) == 1:
            # COVER_MEMBER_RULE: each covered box is asked (judge.host_members, agree2) whether it belongs to the
            # built-in; part_of_run -> member (folded, counted); separate -> the run is cut back along the wall to stop before it
            rec.setdefault("cover_candidates", {}).update({n: {"hosts": [h], "run": comp, "run_box": hb, "wall": f"Wall{U['wi']}"}
                                                           for n in cover})
            ans_c = {n: (members or {}).get(n) for n in cover}
            if all(a in (MEMBER_YES, "separate") for a in ans_c.values()):
                comp1, cut = _cover_answered(comp, U, ans_c)
                if comp1 is not None:
                    t = _host_try(comp1)
                    if not t[5]:
                        rec["skipped"].append({"run": comp, "host": h, "why": "; ".join(why), "cover_answers": ans_c,
                                               "replaced_by": comp1, "cut": cut})
                        comp, sub = comp1, comp1
                        h, U, hb, ca, cc, why, contact, sep, cover = t
                    else:
                        why = why + [f"COVER_MEMBER_RULE: the answered run {comp1} still fails: {'; '.join(t[5])}"]
                else:
                    why = why + [f"COVER_MEMBER_RULE: {cut}"]
            else:
                why = why + [f"COVER_MEMBER_RULE: covered boxes asked, answers {ans_c}"]
        touching = _touching(comp, R)
        entry = {"run": comp, "wall": f"Wall{U['wi']}", "host": h, "folded": [m for m in cc if m != h], "rows": ca,
                 "run_rect": {"u_m": _r4([U["u0"], U["u1"]]), "z_m": _r4([U["z0"], U["z1"]]), "far_face_from_wall_m": _r4(U["d_far"])},
                 "touching_non_members": touching}
        if contact:
            entry["neighbour_contacts"] = contact
        if sep or not ca:
            entry["builtin_run_rule"] = {"rule": BUILTIN_RUN_RULE, "container_only": not ca, "separate_object_overruled": sep}
        if [m for m in comp if m in unk] or sub is not None:
            entry["appliance_host_rule"] = {"rule": APPLIANCE_HOST_RULE, "unknown_mount_containers": [m for m in comp if m in unk],
                                            "sub_run_of": comp0 if sub is not None else None}
        if why:
            rec["skipped"].append({**entry, "why": "; ".join(why)})
            rec["decisions"].append(_host_decision(h, comp, ca, "skipped: " + "; ".join(why)))
            continue
        rec["hosts"][h] = entry
        rec["decisions"].append(_host_decision(h, comp, ca, None))
        done.append((h, U))
        out[h] = {"box": hb, "rects": {a: R[a] for a in ca}, "apps": ca, "folded": [m for m in cc if m != h], "members": comp,
                  "box_before": {k: boxes[h][k] for k in ("center", "size", "yaw")}}
    # ---- HOST_MEMBER_RULE: free_standing containers touching a host run = candidates of judge.host_members; the ones the
    # judge answered part_of_run are folded into the host when the extended run passes the tests below (else the base host stays)
    cand_all = sorted(n for n in boxes if cat(n) in containers and judge.get(n) == "free_standing" and n not in existing)
    if not out or not cand_all:
        return out, rec
    R2 = {**R, **{n: wall_rect(boxes[n], walls_ab, cams_xy) for n in cand_all}}
    ans = dict(members or {})
    cands = {}
    for comp in _components(sorted(pool | set(cand_all)), R2, g):
        hs = [h for h in out if set(out[h]["members"]) <= set(comp)]
        for c in ([x for x in comp if x in cand_all] if hs else []):
            cands[c] = {"hosts": hs, "wall": f"Wall{R2[c]['wi']}", "answer": ans.get(c)}
    if not cands:
        return out, rec
    rec.update(member_rule=HOST_MEMBER_RULE, member_candidates=cands)
    yes = sorted(c for c in cands if ans.get(c) == MEMBER_YES)
    replaced = False
    if f1 is None:
        f1 = lambda box, excl: thin_wall_box(box, walls_ab, cams_xy, P, N, exclude=excl)   # noqa: E731
    for comp in _components(sorted(pool | set(yes)), R2, g):
        mem = [x for x in comp if x in yes]
        if not mem:
            continue
        hs = [h for h in out if set(out[h]["members"]) <= set(comp)]
        ca, cc = [x for x in comp if x in apps], [x for x in comp if x in cont]
        why = []
        if not hs:   # reached only through a candidate the judge did not confirm
            why.append("not connected to a host run through confirmed members")
        base_skip = [s["run"] for s in rec["skipped"] if "host" in s and set(s["run"]) <= set(comp)]
        if base_skip:
            why.append(f"the base rule skipped the run {base_skip}")
        if why:
            rec.setdefault("members_refused", []).append({"members": mem, "run": comp, "why": "; ".join(why)})
            continue
        area = lambda m: (R2[m]["u1"] - R2[m]["u0"]) * (R2[m]["z1"] - R2[m]["z0"])   # noqa: E731
        h = max(cc, key=lambda m: (area(m), m))   # the largest wall_attached container, as the base rule; a member is never the host
        U = _run_rect(comp, R2)
        hb = _box_of_rect(U, boxes[h])
        band = [a for a in ca if is_band(U, R2[a])]
        if band:
            why.append(f"appliance(s) {band} would span the extended run's whole width or height")
        sep = sorted(sorted(p) for p in sep_pairs if len(p & (set(cc) | set(mem))) and p <= set(comp))
        if sep:
            why.append(f"pairs step answered separate_object for {sep}")
        HR = wall_rect(hb, walls_ab, cams_xy)
        if HR["wi"] != U["wi"]:
            why.append(f"extended box nearest Wall{HR['wi']}, not the run's Wall{U['wi']}")
        for h2, U2 in done:
            if h2 not in hs and (U2["wi"] == U["wi"] and U2["u0"] < U["u1"] and U["u0"] < U2["u1"] and U2["z0"] < U["z1"]
                                 and U["z0"] < U2["z1"] and min(U["d_far"], U2["d_far"]) > 0):
                why.append(f"the host would overlap the extended host {h2}")
        front = None
        if not why:
            try:
                nb, _m = f1(hb, tuple((i, R2[i]["u0"], R2[i]["u1"], R2[i]["z0"], R2[i]["z1"]) for i in ca))
                front = float(nb["size"][1])   # the box the host gets: back face = wall plane, front = F1
            except NotMeasured as x:
                why.append(f"host not measurable (F1): {x}")
        contact = []
        if front is not None:
            cover = []
            own = {m: wall_extent(boxes[m], U) for m in comp}   # the run members' own input boxes, in the run's wall frame
            for n in sorted(boxes):
                if n in comp:
                    continue
                E = wall_extent(boxes[n], U)
                if not (E["u0"] < U["u1"] and U["u0"] < E["u1"] and E["z0"] < U["z1"] and U["z0"] < E["z1"] and E["d0"] < front
                        and E["d1"] > 0):
                    continue
                # an existing clash pair of a member (it overlaps that member's own box already) whose centre is outside the
                # host box is a neighbour in contact, not a box the host swallows: DEPTH_CLASH_RULE separates it, as before
                had = [m for m, O in own.items() if E["u0"] < O["u1"] and O["u0"] < E["u1"] and E["z0"] < O["z1"] and O["z0"] < E["z1"]
                       and E["d0"] < O["d1"] and O["d0"] < E["d1"]]
                cu, cd, cz = (E["u0"] + E["u1"]) / 2, (E["d0"] + E["d1"]) / 2, (E["z0"] + E["z1"]) / 2
                centre_in = U["u0"] < cu < U["u1"] and cd < front and U["z0"] < cz < U["z1"]
                row = {"box": n, "from_wall_m": _r4([E["d0"], E["d1"]]), "along_wall_m": _r4([E["u0"], E["u1"]])}
                if had and not centre_in:
                    contact.append({**row, "already_overlaps": had, "left_to": "DEPTH_CLASH_RULE"})
                else:
                    cover.append(row)
            if cover:
                why.append(f"the F1-measured host (front {front:.4f} m from the wall) would cover boxes outside the run: {cover}")
        if why:
            rec.setdefault("members_refused", []).append({
                "members": mem, "run": comp, "why": "; ".join(why), "kept": f"base host(s) {hs}",
                **({"f1_front_from_wall_m": _r4(front)} if front is not None else {})})
            continue
        replaced = True
        base = {x: rec["hosts"].pop(x) for x in hs}
        for x in hs:
            out.pop(x)
        done[:] = [(a, b) for a, b in done if a not in hs] + [(h, U)]
        folded = sorted([m for m in cc if m != h] + mem)
        rec["hosts"][h] = {"run": comp, "wall": f"Wall{U['wi']}", "host": h, "folded": folded, "rows": ca,
                           "run_rect": {"u_m": _r4([U["u0"], U["u1"]]), "z_m": _r4([U["z0"], U["z1"]]),
                                        "far_face_from_wall_m": _r4(U["d_far"])},
                           "touching_non_members": _touching(comp, R2), "members_by_question": mem,
                           "f1_front_from_wall_m": _r4(front), "base_runs": {x: v["run"] for x, v in base.items()},
                           **({"neighbour_contacts": contact} if contact else {})}
        out[h] = {"box": hb, "rects": {a: R2[a] for a in ca}, "apps": ca, "folded": folded, "members": comp,
                  "box_before": {k: boxes[h][k] for k in ("center", "size", "yaw")}, "by_question": mem}
    if replaced:
        rec["hosts"] = dict(sorted(rec["hosts"].items()))
        out = dict(sorted(out.items()))
    return out, rec


# PAIR_FRONT_RULE. Case: the larger of two same-kind boxes on one
# wall also holds a recessed open column (depth 0.3-0.5 m behind the units' front) and the box border crosses a unit; the split owner
# never sees it (seed_edit/run.py SPLIT_CATS is a category gate). Geometry trigger instead: the
# same-kind count proposes equal units, the depth front checks where they may stand (the prior proposes, code checks).
PAIR_FRONT_RULE = (
    "side-by-side boxes of one category that the mount judge never asks about (category outside judge.py's gate "
    "layout/graph WALL_MOUNTED | WALL_HUNG_CAPABLE, no judge answer; F1b pairs are judged boxes only), backs at the same wall plane, touching "
    "(WALL_HOST_RULE's three-axis gap merge_boxes.DEFAULT_VGAP; overlap along the wall <= that gap) = one group. Their front is "
    "measured on the build's fused depth (F1's room-facing points, in the group's wall rectangle, floor to the LOWEST member "
    "top): grid of s15 open_cell_m; a cell holding >= s15 open_min_rays points whose median lies more than s15 open_tol_m behind "
    "the frontmost member's median front is recessed (the s15 opening test on the object front); a column with a recessed cell "
    "is recessed; block = the longest run of non-recessed columns; a block end that borders a recessed column moves to "
    "the scan edge within one cell of it (points at the heights of that column's recessed cells, each point recessed by the same "
    "depth test; the split with the fewest points on the wrong side, ties nearest the grid end). Only when a recessed column exists and the block overlaps "
    "every member: template = the member with the largest share of its width on the block; the block is cut into as many equal widths as the group has boxes "
    "(same-kind prior), in wall order, each unit keeping its name and its extent across the wall, sides turned parallel to the wall (< 45 deg), its top = the template's top (no horizontal "
    "depth seam: marked estimated); a member's part beyond the block along the wall that is wider than one cell becomes ONE "
    "casework box (prefix Storage, next free index; kind estimated, no model call), floor to that member's top. Parts above the "
    "units inside the block and parts of one cell or less (grid resolution) = recorded remainder rectangles. Otherwise recorded, nothing changes. "
    "No new number.")


def _cat_lc(b: dict) -> str:
    return str(b.get("category") or "").lower()


def _recut(box: dict, R: dict, u0: float, u1: float, z0: float, z1: float) -> dict:
    """box (seed_boxes form) re-cut to [u0, u1] along the wall of R (wall_rect) and [z0, z1] in height, its sides turned parallel
    to the wall (yaw turned by the smallest angle, < 45 deg, that makes its local axis closest to the wall direction parallel to
    it, so the cut units tile the wall stretch exactly; which face is the front is unchanged); the extent across the wall = the
    input box's [near, far] from the wall plane (wall_rect d)."""
    y = math.radians(float(box["yaw"]))
    ax = [np.array([math.cos(y), math.sin(y)]), np.array([-math.sin(y), math.cos(y)])]
    k = int(np.argmax([abs(float(v @ R["t"])) for v in ax]))
    tk = R["t"] * (1.0 if float(ax[k] @ R["t"]) > 0 else -1.0)
    turn = math.atan2(ax[k][0] * tk[1] - ax[k][1] * tk[0], float(ax[k] @ tk))
    d0, d1 = max(R["d_near"], 0.0), R["d_far"]
    cxy = R["a"] + R["t"] * (u0 + u1) / 2 + R["n"] * (d0 + d1) / 2
    size = [float(s) for s in box["size"]]
    size[k], size[1 - k], size[2] = u1 - u0, d1 - d0, z1 - z0
    return {**box, "center": [float(cxy[0]), float(cxy[1]), (z0 + z1) / 2], "size": size,
            "yaw": float(box["yaw"]) + math.degrees(turn)}


def _recessed_columns(u, d, z, U0, U1, Z0, ZT, plane, cm, tol, rays) -> tuple[np.ndarray, list]:
    """PAIR_FRONT_RULE grid: -> (recessed flag per along-wall column, column edges)."""
    nc = max(1, int(math.ceil((U1 - U0) / cm - 1e-9)))
    nz = max(1, int(math.ceil((ZT - Z0) / cm - 1e-9)))
    ci = np.clip(((u - U0) / cm).astype(int), 0, nc - 1)
    zi = np.clip(((z - Z0) / cm).astype(int), 0, nz - 1)
    rcol = np.zeros(nc, bool)
    for c_ in range(nc):
        for z_ in range(nz):
            mm = (ci == c_) & (zi == z_)
            if mm.sum() >= rays and float(np.median(d[mm])) < plane - tol:
                rcol[c_] = True
                break
    return rcol, [U0 + c_ * cm for c_ in range(nc)] + [U1]


def _scan_edge(u, d, z, e, outer, Z0, ZT, plane, cm, tol, rays, outside_high) -> tuple[float, dict]:
    """PAIR_FRONT_RULE block end from the scan.
    Grid columns drop a whole cell when any part of it is recessed, so the block end sits up to one cell inside the units.
    The grid end e moves to the split of the points in [e - cm, e + cm], at the heights of the outer column's recessed cells
    (same cell test), with the fewest points on the wrong side (a point is recessed when its depth lies more than tol behind the
    plane = the cell test per point); candidates = e and midpoints between neighbouring points; ties -> nearest e (a grid end that
    already separates the points best stays). outer = (lo, hi) of the recessed column beyond e; outside_high = it lies at u > e."""
    nz = max(1, int(math.ceil((ZT - Z0) / cm - 1e-9)))
    zi = np.clip(((z - Z0) / cm).astype(int), 0, nz - 1)
    oc = (u >= outer[0]) & (u <= outer[1])
    cells = [z_ for z_ in range(nz) if (oc & (zi == z_)).sum() >= rays and float(np.median(d[oc & (zi == z_)])) < plane - tol]
    m = (u >= e - cm) & (u <= e + cm) & np.isin(zi, cells)
    o = np.argsort(u[m], kind="stable")
    us, rc = u[m][o], (d[m] < plane - tol)[o]
    cands = [e] + [float((us[i] + us[i + 1]) / 2) for i in range(len(us) - 1) if us[i + 1] > us[i]]

    def wrong(x):
        inside = (us < x) if outside_high else (us >= x)
        return int((rc & inside).sum() + (~rc & ~inside).sum())
    best = min(cands, key=lambda x: (wrong(x), abs(x - e)))
    return best, {"grid_end_u_m": round(e, 4), "end_u_m": round(best, 4), "points": int(m.sum()),
                  "recessed_cells_from_floor_m": [round(c_ * cm, 4) for c_ in cells],
                  "wrong_side_at_grid_end": wrong(e), "wrong_side_at_end": wrong(best)}


def _longest_run(flags: np.ndarray) -> tuple[int, int]:
    """[i, j) of the longest run of False (first one on ties)."""
    best, cur = (0, 0), None
    for c_ in range(len(flags) + 1):
        if c_ < len(flags) and not flags[c_]:
            cur = c_ if cur is None else cur
        elif cur is not None:
            if c_ - cur > best[1] - best[0]:
                best = (cur, c_)
            cur = None
    return best


def pair_front(ents: list, boxes: dict, judged: set, walls_ab: list, cams_xy: np.ndarray, P: np.ndarray,
               N: np.ndarray, P15: dict) -> tuple[list, dict | None]:
    """PAIR_FRONT_RULE. -> (entries, record; None = the scene has no candidate group: nothing changes, nothing recorded)."""
    from litereality_agent.pipeline.scene_init.ingest import merge_boxes as MB
    from litereality_agent.pipeline.scene_init.layout.graph import WALL_HUNG_CAPABLE, WALL_MOUNTED
    g = float(MB.DEFAULT_VGAP)
    cm, tol, rays = float(P15["open_cell_m"]), float(P15["open_tol_m"]), int(P15["open_min_rays"])
    gate = WALL_MOUNTED | WALL_HUNG_CAPABLE
    cand = sorted(n for n, b in boxes.items() if _cat_lc(b) not in gate and n not in judged)
    R = {n: wall_rect(boxes[n], walls_ab, cams_xy) for n in cand}
    cand = [n for n in cand if R[n]["d_near"] <= g]   # back at the wall plane

    def side(p, q):
        A, B = R[p], R[q]
        return (_cat_lc(boxes[p]) == _cat_lc(boxes[q]) and _touch3(A, B, g)
                and min(A["u1"], B["u1"]) - max(A["u0"], B["u0"]) <= g and min(A["z1"], B["z1"]) > max(A["z0"], B["z0"]))
    parent = {m: m for m in cand}

    def root(m):
        while parent[m] != m:
            m = parent[m]
        return m
    for i, p in enumerate(cand):
        for q in cand[i + 1:]:
            if side(p, q):
                parent[root(q)] = root(p)
    comps: dict = {}
    for m in cand:
        comps.setdefault(root(m), []).append(m)
    groups = sorted((sorted(G, key=lambda m: (R[m]["u0"], m)) for G in comps.values() if len(G) >= 2), key=lambda G: sorted(G)[0])
    if not groups:
        return ents, None
    rec = {"rule": PAIR_FRONT_RULE, "touch_gap_m": g, "cell_m": cm, "recess_tol_m": tol, "min_points": rays,
           "constants_source": "merge_boxes.DEFAULT_VGAP; opening params s15_fixed open_cell_m / open_tol_m / open_min_rays",
           "groups": []}
    taken = {str(e["object_type"]) for e in ents}
    new_boxes, remainders = {}, []
    for G in groups:
        r0 = R[G[0]]
        a, t, n = r0["a"], r0["t"], r0["n"]
        U0, U1 = min(R[m]["u0"] for m in G), max(R[m]["u1"] for m in G)
        Z0, ZT = min(R[m]["z0"] for m in G), min(R[m]["z1"] for m in G)
        DF = max(R[m]["d_far"] for m in G)
        U, D, Z = (P[:, :2] - a) @ t, (P[:, :2] - a) @ n, P[:, 2]
        cn = np.c_[N[:, :2] @ t, N[:, :2] @ n, N[:, 2]]
        front = (np.argmax(np.abs(cn), axis=1) == 1) & (cn[:, 1] > 0)   # F1's room-facing test (thin_wall_box)
        sel = front & (U >= U0) & (U <= U1) & (Z >= Z0) & (Z <= ZT) & (D > 0) & (D <= DF)
        u, d, z = U[sel], D[sel], Z[sel]
        meds = {}
        for m in G:
            mm = (u >= R[m]["u0"]) & (u <= R[m]["u1"])
            meds[m] = float(np.median(d[mm])) if mm.sum() else None
        gr = {"members": G, "category": _cat_lc(boxes[G[0]]), "wall": f"Wall{r0['wi']}", "u_m": _r4([U0, U1]),
              "band_z_m": _r4([Z0, ZT]), "front_points": int(sel.sum()),
              "member_front_median_m": {m: (None if v is None else round(v, 4)) for m, v in meds.items()}}
        rec["groups"].append(gr)
        if all(v is None for v in meds.values()):
            gr["skipped"] = "no room-facing depth points in the group's rectangle (not measured)"
            continue
        plane = max(v for v in meds.values() if v is not None)
        rcol, edges = _recessed_columns(u, d, z, U0, U1, Z0, ZT, plane, cm, tol, rays)
        i0, i1 = _longest_run(rcol)
        b0, b1 = edges[i0], edges[i1]
        gr.update(plane_front_m=round(plane, 4), block_u_m=_r4([b0, b1]),
                  recessed_columns_u_m=[_r4([edges[c_], edges[c_ + 1]]) for c_ in range(len(rcol)) if rcol[c_]])
        ref = {}   # block ends that border a recessed column = the scan edge, not the grid (PAIR_FRONT_RULE, _scan_edge)
        if i1 > i0 and i0 > 0:
            b0, ref["low"] = _scan_edge(u, d, z, b0, (edges[i0 - 1], edges[i0]), Z0, ZT, plane, cm, tol, rays, False)
        if i1 > i0 and i1 < len(rcol):
            b1, ref["high"] = _scan_edge(u, d, z, b1, (edges[i1], edges[i1 + 1]), Z0, ZT, plane, cm, tol, rays, True)
        if ref:
            gr.update(edge_refine=ref, block_u_m=_r4([b0, b1]))
        if not rcol.any():
            gr["skipped"] = "no recessed column: the members' front is one plane (nothing to cut)"
            continue
        if i1 <= i0 or not all(R[m]["u1"] > b0 and R[m]["u0"] < b1 for m in G):
            gr["skipped"] = "the flush block does not overlap every member"
            continue
        share = {m: (min(R[m]["u1"], b1) - max(R[m]["u0"], b0)) / (R[m]["u1"] - R[m]["u0"]) for m in G}
        tp = min(G, key=lambda m: (-share[m], R[m]["u1"] - R[m]["u0"], m))
        gr["share_on_block"] = {m: round(v, 4) for m, v in share.items()}
        top = R[tp]["z1"]
        w = (b1 - b0) / len(G)
        gr.update(template=tp, unit_width_m=round(w, 4), unit_top_m=round(top, 4),
                  unit_top_source=f"template {tp}'s input top (no horizontal depth seam is measured: estimated)",
                  units={}, remainder_boxes={}, remainder_rects=[])
        for k, m in enumerate(G):
            u0_, u1_ = b0 + k * w, b0 + (k + 1) * w
            new_boxes[m] = _recut(boxes[m], R[m], u0_, u1_, R[m]["z0"], top)
            gr["units"][m] = {"input_u_m": _r4([R[m]["u0"], R[m]["u1"]]), "input_z_m": _r4([R[m]["z0"], R[m]["z1"]]),
                              "u_m": _r4([u0_, u1_]), "z_m": _r4([R[m]["z0"], top]),
                              "input_box": {k_: boxes[m][k_] for k_ in ("center", "size", "yaw")}}
            if R[m]["z1"] > top + 1e-9:
                gr["remainder_rects"].append({"from": m, "u_m": _r4([max(R[m]["u0"], b0), min(R[m]["u1"], b1)]),
                                              "z_m": _r4([top, R[m]["z1"]]), "d_m": _r4([max(R[m]["d_near"], 0.0), R[m]["d_far"]]),
                                              "why": "above the units' top inside the block (no box)"})
            for lo, hi in ((R[m]["u0"], min(R[m]["u1"], b0)), (max(R[m]["u0"], b1), R[m]["u1"])):
                if hi - lo <= 1e-9:
                    continue
                if hi - lo <= cm + 1e-6:
                    gr["remainder_rects"].append({"from": m, "u_m": _r4([lo, hi]), "z_m": _r4([R[m]["z0"], R[m]["z1"]]),
                                                  "why": "part beyond the block of one cell or less (grid resolution; no box)"})
                    continue
                k_ = 0
                while f"Storage{k_}" in taken:
                    k_ += 1
                nm = f"Storage{k_}"
                taken.add(nm)
                remainders.append((m, nm, _recut(boxes[m], R[m], lo, hi, R[m]["z0"], R[m]["z1"])))
                gr["remainder_boxes"][nm] = {"from": m, "category": "storage", "kind": "estimated (part of a same-kind box beyond "
                                             "the flush block = casework; no model call)", "u_m": _r4([lo, hi]),
                                             "z_m": _r4([R[m]["z0"], R[m]["z1"]])}
    if not new_boxes:
        return ents, rec
    out = []
    for e in ents:
        nm = str(e["object_type"])
        if nm not in new_boxes:
            out.append(e)
            continue
        if set(e) != set(KEYS_ENTRY):
            raise SystemExit(f"{nm}: entry keys {sorted(e)} != {sorted(KEYS_ENTRY)}")
        b = new_boxes[nm]
        ne = object_entry("x", nm, b["center"], b["size"], b["yaw"])
        ne["file"] = e["file"]
        out.append(ne)
        for m, rn, rb in remainders:
            if m == nm:
                re_ = object_entry("x", rn, rb["center"], rb["size"], rb["yaw"])
                re_["file"] = str(e["file"]).replace(f"/{nm}.usda", f"/{rn}.usda")
                out.append(re_)
    return out, rec


def pf_from(pf: dict, nm: str) -> str:
    """PAIR_FRONT_RULE record: the member a remainder box was cut from."""
    return next(g_["remainder_boxes"][nm]["from"] for g_ in pf["groups"] if nm in (g_.get("remainder_boxes") or {}))


def embed_keep_depth() -> bool:
    return os.environ.get(EMBED_ENV, "0") == "1"


def lying_insets(rects: dict, insets: dict) -> set:
    """EMBED_RULE: the F1b insets whose input box is deeper across the wall than tall."""
    return {i for ins in insets.values() for i in ins
            if rects[i]["d_far"] - max(rects[i]["d_near"], 0.0) > rects[i]["z1"] - rects[i]["z0"]}


def embedded_box(R: dict) -> tuple[dict, list]:
    """EMBED_RULE: R = wall_rect() of the inset. F1 frame with the input box's own extent across the wall.
    -> (Z-up box c / size / yaw as thin_wall_box gives, [near, far] from the wall plane)."""
    d0, d1 = max(R["d_near"], 0.0), R["d_far"]
    cxy = R["a"] + R["t"] * (R["u0"] + R["u1"]) / 2 + R["n"] * (d0 + d1) / 2
    return ({"c": [float(cxy[0]), float(cxy[1]), (R["z0"] + R["z1"]) / 2], "size": [R["u1"] - R["u0"], d1 - d0, R["z1"] - R["z0"]],
             "yaw": f1_yaw(R["t"], R["n"])}, [d0, d1])   # F1_FRONT_RULE, as thin_wall_box


def niche_depth(host_rect: dict, host_dep: float, d: list) -> list:
    """EMBED_RULE: inset depth range d = [near, far] from the wall plane -> [y0, y1] in the host box's normalized frame along its
    local +y. The host box (thin_wall_box) spans [0, host_dep] along the room normal n; Room.py fits the asset along
    build_room.box_frame ddir = up x wdir = the box's +y (f1_axes: -n; rot90(t) under $LR_T3_F1_LEGACY_YAW), so
    y = s * (d / host_dep - 0.5) with s = (+y) . n. Clipped to the host; an inset entirely outside it raises."""
    t, n = host_rect["t"], host_rect["n"]
    s = float(np.sign(f1_axes(t, n)[1] @ n))
    d0, d1 = max(d[0], 0.0), min(d[1], host_dep)
    if d1 <= d0:
        raise SystemExit(f"inset depth range {d} outside its host's [0, {host_dep}]")
    return [round(v, 6) for v in sorted(s * (x / host_dep - 0.5) for x in (d0, d1))]


def partition_cells(grids, wi: int, P15: dict) -> np.ndarray:
    obs, lab = grids[f"w{wi}_obs"], grids[f"w{wi}_lab"]
    share = lab[LAB_PARTITION] / np.maximum(obs, 1)
    return (obs >= P15["open_min_rays"]) & (share >= P15["label_share"])


def glazing_extent(cells: np.ndarray, cm: float, u: list, z_rel: list) -> tuple[list, list, list]:
    """F2 rule: union of the hole rectangle (u along the wall, z_rel above the floor) and the 8-connected partition components
    sharing a cell with it. -> (u, z_rel, component records)."""
    from scipy import ndimage
    cc, n = ndimage.label(cells, structure=np.ones((3, 3), int))
    U0, U1, Z0, Z1 = u[0], u[1], z_rel[0], z_rel[1]
    comps = []
    for k in range(1, n + 1):
        ij = np.argwhere(cc == k)
        cu0, cu1 = ij[:, 0] * cm, (ij[:, 0] + 1) * cm
        cz0, cz1 = ij[:, 1] * cm, (ij[:, 1] + 1) * cm
        hit = (np.minimum(cu1, u[1]) - np.maximum(cu0, u[0]) > 1e-9) & (np.minimum(cz1, z_rel[1]) - np.maximum(cz0, z_rel[0]) > 1e-9)
        if hit.any():
            comps.append({"cells": int(len(ij)), "cells_in_hole": int(hit.sum()), "u": [round(float(cu0.min()), 4), round(float(cu1.max()), 4)],
                          "z_rel": [round(float(cz0.min()), 4), round(float(cz1.max()), 4)]})
            U0, U1 = min(U0, float(cu0.min())), max(U1, float(cu1.max()))
            Z0, Z1 = min(Z0, float(cz0.min())), max(Z1, float(cz1.max()))
    return [U0, U1], [Z0, Z1], comps


def same_opening(a_u, a_z, b_u, b_z, merge_share: float) -> bool:
    """s17_mask_openings.py step 5 rule (docstring :26-28): along-wall overlap >= merge_share x the shorter span, heights overlap."""
    ov = min(a_u[1], b_u[1]) - max(a_u[0], b_u[0])
    short = min(a_u[1] - a_u[0], b_u[1] - b_u[0])
    return ov > 0 and short > 0 and ov >= merge_share * short and min(a_z[1], b_z[1]) - max(a_z[0], b_z[0]) > 0


def judged(in_dir: Path, judge_dir: Path, scan_a: Path, op_dir: Path, out: Path, agreement: dict | None = None) -> dict:
    import copy
    import re
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # this code tree's own src (read-only use)
    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    from litereality_agent.room_ops.compile.pack_assets import opening_target
    if out.exists():
        raise SystemExit(f"exists, not overwriting: {out}")
    sums = in_dir / "SHA256SUMS.txt"
    if sums.is_file():
        bad = [f for h, f in (ln.split() for ln in sums.read_text().splitlines() if ln.strip()) if sha256(in_dir / f) != h]
        if bad:
            raise SystemExit(f"{in_dir}: SHA256SUMS mismatch {bad}")
    J = json.loads((judge_dir / "answers.json").read_text())
    if J.get("mode") != "ask":
        raise SystemExit(f"{judge_dir}/answers.json mode {J.get('mode')!r}: only a real judge (mode 'ask') builds an input")
    want = {f: md5(in_dir / f) for f in ("objects.pkl", "wall_holes.pkl")}
    if J["input_md5"] != want:
        raise SystemExit(f"judge answers are for another input: {J['input_md5']} != {want}")
    member_answers(judge_dir, want, real=True)   # HOST_MEMBER_RULE: same two checks for judge/host_members.json (if any)
    return _judged(in_dir, J, judge_dir, scan_a, op_dir, out, Scan, S, seed_boxes, opening_target, copy, re, tempfile,
                   agreement=agreement)


def host_member_candidates(in_dir: Path, J: dict, scan_a: Path, op_dir: Path) -> dict:
    """HOST_MEMBER_RULE, for judge.host_members (0 calls, nothing written): {candidate: {"hosts", "run", "run_box", "box",
    "category", "wall"}} = the free_standing containers touching a WALL_HOST_RULE host run, taken from _judged's own state at
    its wall_hosts call (same separations, person rule, fusion and rectangles as the build). {} without the fusion when the
    input has no never-judged appliance box or no free_standing container box (wall_hosts could not name a candidate)."""
    import copy
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # this code tree's own src (read-only use)
    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    from litereality_agent.room_ops.compile.pack_assets import opening_target
    containers, app_cats = wall_host_cats()
    boxes = seed_boxes(pickle.load(open(in_dir / "objects.pkl", "rb")))
    cat = lambda n: str(boxes[n].get("category") or "").lower()   # noqa: E731
    # COVER_MEMBER_RULE: a box an appliance host would cover is a candidate too, so any container (not only a
    # free_standing one) can lead to a candidate; a scene without a never-judged appliance box still returns {} here
    if not (any(cat(n) in app_cats and n not in J["objects"] for n in boxes) and any(cat(n) in containers for n in boxes)):
        return {}
    return _judged(in_dir, J, None, scan_a, op_dir, None, Scan, S, seed_boxes, opening_target, copy, re, tempfile,
                   candidates_only=True)


def _judged(in_dir, J, judge_dir, scan_a, op_dir, out, Scan, S, seed_boxes, opening_target, copy, re, tempfile,
            candidates_only: bool = False, agreement: dict | None = None) -> dict:
    """candidates_only (host_member_candidates): stop at the wall_hosts call and return its member candidates; nothing
    is written and judge_dir / out are not read. agreement (agree2): prep_inputs' agreement record -> <out>/AGREE_FILE
    when its disagree list is not empty."""
    R = json.loads((op_dir / "results.json").read_text())
    PJ = json.loads((op_dir / "params.json").read_text())
    P15, merge_share = PJ["s15_fixed"], float(PJ["fixed17"]["merge_share"])
    cm = float(P15["open_cell_m"])
    grids = np.load(op_dir / "wall_grids.npz")
    fz, cz = float(R["fz"]), float(R["cz"])
    wl = pickle.load(open(in_dir / "walls.pkl", "rb"))
    # LR_T3_INTERIOR_WALLS walls are built here and appended to the wall list of F1 / F1b / FRONT_SIGN_RULE (f1_walls), so these
    # rules see them; flag off -> walls_zup only
    walls_ab, iw_entries, iw_rec = f1_walls(R, wl, P15)
    ents = pickle.load(open(in_dir / "objects.pkl", "rb"))
    holes = pickle.load(open(in_dir / "wall_holes.pkl", "rb"))
    rec = {"objects": {}, "openings": {}, "merged_openings": {}, "niches": {}}
    # separation of separate_object pairs beyond the layout repair's reach (SEPARATE_RULE), BEFORE F1 / F1b so the thin wall
    # boxes and niche rectangles are measured on the separated boxes; pairs the judge calls wall_attached on both sides are F1b's
    ents, seps = separate_pairs(in_dir, ents, holes, rec, tempfile,
                                skip={n for n, r in J["objects"].items() if r["answer"] == "wall_attached"})
    if seps:
        rec["separations"] = seps
    p5_items = []
    if os.environ.get(PERSON_ENV, "").strip():   # P5 (default unset: nothing changes)
        ents, rec["person_rule"], p5_items = person_rule(in_dir, ents, scan_a, S, seed_boxes)
    boxes = seed_boxes(ents)
    # CHAIR_BACK_RULE / OWN_LOWER_RULE points = the boxes' own G-SAM instances ($LR_T3_PERSON_MASK, person_rule's
    # evidence dir; unset -> neither rule reads points, recorded); built here so F1 reads it too
    own = own_instance_points(os.environ[PERSON_ENV].strip(), scan_a, S) if os.environ.get(PERSON_ENV, "").strip() else None
    # ---- F1
    attached = sorted(n for n, r in J["objects"].items() if r["answer"] == "wall_attached" and n in boxes)   # P5: not dropped
    for n, r in sorted(J["objects"].items()):
        rec["objects"][n] = {"judge": r["answer"], "why": r.get("why"), "call": r.get("call"), "changed": False}
    fused = {}   # 11-06b: F1's fused points, reused by FRONT_SIGN_RULE (fused there once when F1 did not run)
    if attached:
        ids = S.frames_a(scan_a)
        P, N, frames = S.fuse(Scan(str(scan_a)), ids, log=lambda *a: None)
        fused.update(P=P, frames=frames)
        cams = np.array([-np.asarray(E)[:3, :3].T @ np.asarray(E)[:3, 3] for E in frames["E"]])
        rec["fusion"] = {"frames_a": len(ids), "points": int(len(P)), "rule": "seed_edit/surfaces.fuse (legacy DF:130-151)"}
        # PAIR_FRONT_RULE (before the wall rectangles, F1b and WALL_HOST_RULE, so they read the re-cut boxes): same-kind
        # never-judged boxes side by side on one wall whose depth front shows a recessed column -> equal units on the flush block
        ents, pf = pair_front(ents, boxes, set(J["objects"]), walls_ab, cams[:, :2], np.asarray(P, float), np.asarray(N, float), P15)
        if pf is not None:
            rec["pair_front"] = pf
            boxes = seed_boxes(ents)
            # a remainder box = a wall-backed casework part cut from a box the judge never asked about (back at the
            # wall plane by the rule's own candidate test); it joins the wall-attached list as what it was cut as, so F1 / F1b /
            # WALL_HOST_RULE treat it like every wall-attached container (reader of pair_front remainder_boxes)
            rem = sorted(nm for g_ in pf["groups"] for nm in (g_.get("remainder_boxes") or {}) if nm in boxes)
            for nm in rem:
                rec["objects"][nm] = {"judge": "wall_attached", "why": "by construction: PAIR_FRONT_RULE remainder (casework part of "
                                      f"{pf_from(pf, nm)}, back at the wall plane); not asked", "call": None, "changed": False}
            attached = sorted(set(attached) | set(rem))
        # F1b: wall rectangles first (geometry only), so a host's median leaves out the rectangles of what is mounted in it
        rects = {n: wall_rect(boxes[n], walls_ab, cams[:, :2]) for n in attached}
        insets = wall_insets(rects)
        # two boxes the pairs step called separate objects are side by side, never one mounted IN the other (two base cabinets still
        # touching after SEPARATE_RULE would become a niche); such pairs are not insets
        sep_pairs = _separate_final_pairs(in_dir)
        insets = {h: [i for i in ins if frozenset((h, i)) not in sep_pairs] for h, ins in insets.items()}
        insets = {h: ins for h, ins in insets.items() if ins}
        emb = lying_insets(rects, insets) if embed_keep_depth() else set()   # EMBED_RULE (flag off: empty)
        if embed_keep_depth():
            rec["embed_keep_depth"] = {"env": EMBED_ENV, "rule": EMBED_RULE, "insets": sorted(emb)}
        # WALL_HOST_RULE (after the overlap pairs and EMBED_RULE, so their hosts / insets / rows stay as they are): a touching
        # run of containers + never-judged appliances on one wall -> the run's largest container = host (extended input box), the
        # other containers folded into it, the appliances = niche rows of it
        def f1(box, excl):   # the ONE F1 call of a wall_attached box (also HOST_MEMBER_RULE's test = the box the host gets)
            q, olb = own_seen(box, own, frames, S)   # OWN_LOWER_RULE
            nb, m = thin_wall_box(box, walls_ab, cams[:, :2], np.asarray(P, float), np.asarray(N, float), exclude=excl,
                                  own=q if len(q) else None)
            m["own_lower_bound"] = {**olb, **m.get("own_lower_bound", {})}
            return nb, m
        HM = None if candidates_only else member_answers(judge_dir)   # judge/host_members.json (None = no candidate asked)
        wh, wh_rec = wall_hosts(boxes, rects, attached, {n: r["answer"] for n, r in J["objects"].items()}, insets, sep_pairs,
                                walls_ab, cams[:, :2], np.asarray(P, float), np.asarray(N, float),
                                members={n: r.get("answer") for n, r in (HM or {}).get("members", {}).items()}, f1=f1)
        if candidates_only:
            return {**{c: {"hosts": v["hosts"], "run": wh_rec["hosts"][v["hosts"][0]]["run"], "run_box": wh[v["hosts"][0]]["box"],
                           "box": boxes[c], "category": str(boxes[c].get("category") or "").lower(), "wall": v["wall"]}
                       for c, v in ((wh_rec or {}).get("member_candidates") or {}).items()},
                    **{c: {"hosts": v["hosts"], "run": v["run"], "run_box": v["run_box"], "box": boxes[c],
                           "category": str(boxes[c].get("category") or "").lower(), "wall": v["wall"]}
                       for c, v in ((wh_rec or {}).get("cover_candidates") or {}).items()
                       if c not in ((wh_rec or {}).get("member_candidates") or {})}}
        if HM is not None:   # the answers the build read (recorded with the candidates in manifest wall_hosts)
            rec["host_members"] = {"file": str(Path(judge_dir) / MEMBERS_FILE), "sha256": sha256(Path(judge_dir) / MEMBERS_FILE),
                                   "answers": {n: r.get("answer") for n, r in HM.get("members", {}).items()}}
        folded = {}
        if wh_rec is not None:
            rec["wall_hosts"] = wh_rec
        for h, w in wh.items():
            boxes[h] = w["box"]
            rects[h] = wall_rect(w["box"], walls_ab, cams[:, :2])
            rects.update(w["rects"])
            insets[h] = list(w["apps"])
            rec["objects"][h]["wall_host"] = {"rule": "WALL_HOST_RULE (manifest wall_hosts)", "box_before_extension": w["box_before"],
                                              "run": w["members"], "rows": w["apps"], "folded": w["folded"]}
            for f in w["folded"]:
                folded[f] = h
        if wh:
            insets = dict(sorted(insets.items()))
            attached = sorted((set(attached) | set(wh)) - set(folded))   # a host from an unknown-mount container gets the F1 box too
        new_ents, flush = [], {}   # FLUSH_RULE: name -> record (the box leaves objects.pkl)
        for e in ents:
            n = e["object_type"]
            if n in folded:   # WALL_HOST_RULE: part of its host's casework now (recorded with its input box, not silent)
                rec["objects"].setdefault(n, {}).update(changed=True, folded_into=folded[n], category=boxes[n].get("category"),   # a folded non-container has no row yet
                                         input_box={k: boxes[n][k] for k in ("center", "size", "yaw")})
                continue
            if n not in attached:
                new_ents.append(e)
                continue
            if set(e) != set(KEYS_ENTRY):
                raise SystemExit(f"{n}: entry keys {sorted(e)} != {sorted(KEYS_ENTRY)}")
            excl = tuple((i, rects[i]["u0"], rects[i]["u1"], rects[i]["z0"], rects[i]["z1"]) for i in insets.get(n, []))
            try:
                nb, m = f1(boxes[n], excl)
            except NotMeasured as x:   # input entry kept, recorded
                new_ents.append(e)
                rec["objects"][n].update(changed=False, not_measured=str(x), category=boxes[n].get("category"))
                continue
            if n in emb:   # EMBED_RULE: the input box's own depth instead of the F1 median (median kept in the record)
                nb, dd = embedded_box(rects[n])
                m = dict(m, f1_new_box=m["new_box"], new_box={k: (np.round(v, 5).tolist() if isinstance(v, list) else round(v, 5))
                                                              for k, v in nb.items()},
                         embedded={"rule": EMBED_RULE, "depth_from_wall_m": [round(x, 4) for x in dd]})
            if _f1_front(m) <= S.VOXEL_M and n not in wh and n not in emb:   # FLUSH_RULE (not a host run / EMBED inset)
                flush[n] = {"front_from_wall_m": _f1_front(m), "voxel_m": S.VOXEL_M, "wall": m["wall"],
                            "insets": list(insets.get(n, [])), "box_zup": m["new_box"]}
                rec["objects"][n].update(changed=True, category=boxes[n].get("category"), measure=m, flush=FLUSH_RULE,
                                         input_box={k: boxes[n][k] for k in ("center", "size", "yaw")})
                continue
            ne = object_entry("x", n, nb["c"], nb["size"], nb["yaw"])
            ne["file"] = e["file"]
            new_ents.append(ne)
            rec["objects"][n].update(changed=True, category=boxes[n].get("category"), measure=m,
                                     input_box={k: boxes[n][k] for k in ("center", "size", "yaw")})
        ents = new_ents
        if flush:   # FLUSH_RULE: manifest "flush" (reader: supervise/observe.py inventory_from_run), + its name-step row id
            rows_by_name = {r.get("name"): r for r in json.loads((in_dir / "category_map.json").read_text()).get("rows", [])
                            if r.get("name")} if (in_dir / "category_map.json").is_file() else {}
            rec["flush"] = {n: {"v1_name": rows_by_name.get(n, {}).get("v1_name"), **f} for n, f in flush.items()}
        for h, ins in insets.items():
            if h in flush:   # FLUSH_RULE: no host box, so no niche rows (the insets stay on the wall)
                rec.setdefault("niches_skipped", {})[h] = {"insets": list(ins), "why": "host is the wall's surface (FLUSH_RULE)"}
                continue
            # .get - a WALL_HOST_RULE appliance row was never judged (no rec["objects"] entry, no F1 measurement)
            if any("not_measured" in rec["objects"].get(x, {}) for x in [h] + list(ins)):   # no niche without both measurements
                rec.setdefault("niches_skipped", {})[h] = {"insets": list(ins), "why": "host or inset not measured"}
                continue
            rows = []
            for i in ins:
                try:
                    rows.append(niche_row(rects[h], i, rects[i]))
                except NotANiche as x:   # recorded skip
                    rec.setdefault("niche_rows_skipped", []).append({"host": h, "inset": i, "why": str(x)})
            for r in rows:
                mi = rec["objects"].get(r["inset"], {}).get("measure")   # None = a never-judged WALL_HOST_RULE appliance
                r.update(wall=f"Wall{rects[h]['wi']}",
                         host_front_from_wall_m=_f1_front(rec["objects"][h]["measure"]),   # the depth F1 used
                         inset_front_from_wall_m=_f1_front(mi) if mi else round(rects[r["inset"]]["d_far"], 4))
                if not mi:   # WALL_HOST_RULE row: the appliance keeps its own input box (no F1)
                    r.update(inset_front_source="the appliance's own input box far face (never judged, no F1)", rule="WALL_HOST_RULE")
                if r["inset"] in emb:   # EMBED_RULE: cut only over the inset's own depth range
                    dd = rec["objects"][r["inset"]]["measure"]["embedded"]["depth_from_wall_m"]
                    r.update(depth="inset's own depth range (EMBED_RULE)", inset_f1_median_from_wall_m=r["inset_front_from_wall_m"],
                             inset_front_from_wall_m=dd[1], inset_depth_from_wall_m=dd,
                             y_norm=niche_depth(rects[h], r["host_front_from_wall_m"], dd))
            if rows:   # every row skipped (NotANiche) -> no host entry
                rec["niches"][h] = rows
            if h in wh and wh[h]["folded"]:   # HOST_MEMBER_RULE: the folded containers = parts of the host (its brief)
                rec.setdefault("members", {})[h] = [
                    member_row(rects[h], f, boxes[f], wall_rect(boxes[f], walls_ab, cams[:, :2]),
                               "judge host_members: part_of_run" if f in wh[h].get("by_question", ()) else "judge: wall_attached")
                    for f in wh[h]["folded"]]
    if candidates_only:   # no wall_attached box: no host run, no candidate
        return {}

    def _fused():   # 11-06b FRONT_SIGN_RULE points: F1's fusion, else the same fusion once (recorded); 11-06c also TV long sides
        if not fused:
            ids = S.frames_a(scan_a)
            P, _, frames = S.fuse(Scan(str(scan_a)), ids, log=lambda *a: None)
            fused.update(P=P, frames=frames, own={"frames_a": len(ids), "points": int(len(P))})
        return np.asarray(fused["P"], float), fused["frames"]
    # ---- PERSON_TOP_RULE: the boxes P5 kept lose the person above their own instance points (seen filter = the fusion's
    # frames, F1's when F1 ran); before chair_front so the chair rules read the bounded box
    if any(r.get("kept") for r in rec.get("person_rule") or []):
        ents = person_top(ents, rec["person_rule"], own, _fused()[1], S, seed_boxes)
    # ---- chair front (CHAIR_FRONT_RULE, the F1 front owner extended to chairs; $LR_T3_CHAIR_LEGACY_YAW=1 = CuTR yaw)
    # CHAIR_BACK_RULE points = the chairs' own G-SAM instances ($LR_T3_PERSON_MASK, person_rule's evidence dir; unset -> desk pairing)
    ents, rec["chair_front"] = chair_front(ents, seed_boxes(ents), set(attached), S, fused=_fused, own_points=own)   # own: above F1
    if fused.get("own"):   # 11-06d: the seen filter may fuse here (no F1); same record as front_sign's below
        rec["chair_front"]["fusion"] = {**fused["own"], "rule": "seed_edit/surfaces.fuse (legacy DF:130-151)"}
    # ---- 11-06b sofa / bed front sign (FRONT_SIGN_RULE, same owner and switch as CHAIR_FRONT_RULE); 11-16b FRONT_POINTS_RULE:
    # height evidence = `own` (the boxes' own G-SAM instance points, as CHAIR_BACK_RULE); _fused gives only the seen-filter views
    ents, rec["front_sign"] = front_sign(ents, seed_boxes(ents), set(attached), S, walls_ab, _fused, own_points=own)   # 11-16b
    if fused.get("own"):
        rec["front_sign"]["fusion"] = {**fused["own"], "rule": "seed_edit/surfaces.fuse (legacy DF:130-151)"}
    # ---- F2
    by_wall = {Path(k).stem: k for k in holes}
    static = {}
    for hname, r in sorted(J["openings"].items()):
        rec["openings"][hname] = {"judge": r["answer"], "why": r.get("why"), "call": r.get("call"), "lra_name": r.get("lra_name"),
                                  "changed": False}
        if r["answer"] != "fixed_glazing":
            continue
        # an opening already merged INTO an
        # earlier fixed-glazing opening of its wall has no hole any more (its extent is in that union, recorded in merged_openings);
        # it is recorded as merged and not looked up again.
        if hname in rec["merged_openings"]:
            rec["openings"][hname]["merged_into"] = rec["merged_openings"][hname]["into"]
            continue
        mt = re.match(r"^Wall(\d+)_(Door|Window)_(\d+)$", hname)
        wi, typ, k = int(mt.group(1)), mt.group(2), int(mt.group(3))
        key = by_wall[f"Wall{wi}"]
        hr = holes[key]
        j = hr["name"].index(hname)
        L, H, Tm = wall_frame(R["walls"][wi], fz, cz)
        (x0, y0), (x1, y1) = hr["dimension"][j]
        u_old, z_old = [x0 + L / 2, x1 + L / 2], [y0 + H / 2, y1 + H / 2]    # inverse of hole(): z above the floor
        uu, zz, comps = glazing_extent(partition_cells(grids, wi, P15), cm, u_old, z_old)
        merged = []
        for jj, other in enumerate(hr["name"]):
            if other == hname:
                continue
            (ox0, oy0), (ox1, oy1) = hr["dimension"][jj]
            ou, oz = [ox0 + L / 2, ox1 + L / 2], [oy0 + H / 2, oy1 + H / 2]
            if same_opening(uu, zz, ou, oz, merge_share):
                merged.append({"name": other, "lra_name": opening_target(other), "u": ou, "z_rel": oz})
                uu, zz = [min(uu[0], ou[0]), max(uu[1], ou[1])], [min(zz[0], oz[0]), max(zz[1], oz[1])]
        nm, ty, dim, pts = hole({"u": uu, "z": [fz + zz[0], fz + zz[1]], "type": typ}, wi, k, L, H, fz, Tm)
        if nm != hname:
            raise SystemExit(f"re-emitted name {nm} != {hname}")
        hr = {kk: list(v) for kk, v in hr.items()}
        hr["dimension"][j], hr["bbox_points"][j] = dim, pts
        drop = {m["name"] for m in merged}
        keep = [q for q in range(len(hr["name"])) if hr["name"][q] not in drop]
        holes[key] = {kk: [hr[kk][q] for q in keep] for kk in hr}
        for m in merged:
            rec["merged_openings"][m["name"]] = {"into": hname, **m}
        lra = opening_target(hname)
        static[lra] = {"hole": hname, "judge": "fixed_glazing", "why": r.get("why"), "call": r.get("call"),
                       "u_m": [round(uu[0], 4), round(uu[1], 4)], "sill_m": round(zz[0], 4), "height_m": round(zz[1] - zz[0], 4)}
        rec["openings"][hname].update(changed=True, u_old=[round(x, 4) for x in u_old], z_rel_old=[round(x, 4) for x in z_old],
                                      u_new=[round(x, 4) for x in uu], z_rel_new=[round(x, 4) for x in zz],
                                      partition_components=comps, merged=[m["name"] for m in merged])
    # ---- depth attribution of the remaining box overlaps (DEPTH_CLASH_RULE), on the final geometry (after F1 / F1b / F2)
    ents, dcl = depth_clash(in_dir, ents, holes, rec, J, scan_a, S, Scan, tempfile, own_points=own)   # OWN_LOWER_RULE
    if dcl:
        rec["depth_clashes"] = dcl
    # ---- LR_T3_INTERIOR_WALLS (default off): attached interior candidates appended as walls (INTERIOR_RULE); hole-free
    # (iw_entries / iw_rec built at the top, before F1; only their empty hole rows are added here)
    for e in iw_entries:
        holes[e["file"]] = []   # s15 lra_format writes [] for a wall without openings
    # ---- write
    out.mkdir(parents=True)
    # a pre-judge folder made with the list question carries inventory_list.json and
    # unprocessed.json (as the closed path); both are handed on (readers: supervise/observe.py inventory_from_run, write.props_edits).
    for f in ("walls.pkl", "floor.pkl", "out_of_room.json", "unprocessed.json", "inventory_list.json"):
        if f == "walls.pkl" and iw_entries:   # written, not copied (copy2 would carry the input's read-only mode)
            pickle.dump(pickle.load(open(in_dir / f, "rb")) + iw_entries, open(out / f, "wb"))
        elif f == "unprocessed.json" and p5_items:   # P5: dropped person boxes appended (never silently)
            u = json.loads((in_dir / f).read_text())
            u["items"] = list(u.get("items", [])) + p5_items
            (out / f).write_text(json.dumps(u, indent=1, ensure_ascii=False))
        elif (in_dir / f).is_file():
            shutil.copy2(in_dir / f, out / f)
    pickle.dump(holes, open(out / "wall_holes.pkl", "wb"))
    pickle.dump(ents, open(out / "objects.pkl", "wb"))
    if static:
        (out / STATIC_FILE).write_text(json.dumps({"rule": "fixed glazing (judge.py): parts = frame structure (collision_mesh "
                                                   "_FRAME_MARK), stands on its sill (build_room door rule)", "openings": static},
                                                  indent=1, ensure_ascii=False))
    if rec["niches"]:   # F1b: read by seed_edit/rgbd_scene.cut_niches at export (one cut of the host's asset)
        (out / NICHE_FILE).write_text(json.dumps({"rule": NICHE_RULE, "niches": rec["niches"],
                                                  **({"rule_embedded": EMBED_RULE} if rec.get("embed_keep_depth") else {}),
                                                  **({"rule_wall_host": WALL_HOST_RULE}   # only when a run host was made
                                                     if (rec.get("wall_hosts") or {}).get("hosts") else {}),
                                                  # only when a host has folded containers (reader: rgbd_scene.members)
                                                  **({"members": rec["members"], "rule_members": HOST_MEMBER_RULE}
                                                     if rec.get("members") else {})},
                                                 indent=1, ensure_ascii=False))
    if agreement and agreement.get("disagree"):   # agree2 (AGREE_FILE): listed items for the stage-4/5 photo check
        (out / AGREE_FILE).write_text(json.dumps(agreement, indent=1, ensure_ascii=False))
    cmap = json.loads((in_dir / "category_map.json").read_text()) if (in_dir / "category_map.json").is_file() else {}
    cmap["judged"] = {"from": str(in_dir), "judge": str(judge_dir), "objects": rec["objects"], "openings": rec["openings"],
                      "merged_openings": rec["merged_openings"],
                      "note": "mount kind (free_standing / wall_attached) and opening kind (fixed_glazing / operable_window) = VLM "
                              "(judge.py, one place); geometry = depth / glass-mask measurement (build_inputs.py judged)"}
    (out / "category_map.json").write_text(json.dumps(cmap, indent=1, ensure_ascii=False))
    chk = lra_checks(in_dir, out, tempfile, copy)
    manifest = {"scene_input": str(out), "built": "stage1/rgbd_scene/build_inputs.py judged", "code_md5": md5(Path(__file__)),
                "from": str(in_dir), "judge_dir": str(judge_dir), "judge_answers_sha256": sha256(judge_dir / "answers.json"),
                "judge_calls": J.get("calls"), "scan_a": str(scan_a), "openings_dir": str(op_dir),
                "openings_dir_sha256": {f: sha256(op_dir / f) for f in ("results.json", "params.json", "wall_grids.npz")},
                "values_read": {"open_min_rays": P15["open_min_rays"], "label_share": P15["label_share"], "open_cell_m": cm,
                                "merge_share": merge_share, "new_thresholds": "none"},
                "fusion": rec.get("fusion"), "objects": rec["objects"], "openings": rec["openings"],
                "merged_openings": rec["merged_openings"], "static_openings": static, "niches": rec["niches"],
                **({"separations": rec["separations"]} if rec.get("separations") else {}),
                **({"depth_clashes": rec["depth_clashes"]} if rec.get("depth_clashes") else {}),
                **({"niches_skipped": rec["niches_skipped"]} if rec.get("niches_skipped") else {}),
                **({"niche_rows_skipped": rec["niche_rows_skipped"]} if rec.get("niche_rows_skipped") else {}),
                **({"flush": rec["flush"], "rule_flush": FLUSH_RULE} if rec.get("flush") else {}),   # FLUSH_RULE
                **({"pair_front": rec["pair_front"]} if rec.get("pair_front") is not None else {}),   # PAIR_FRONT_RULE
                **({"wall_hosts": rec["wall_hosts"]} if rec.get("wall_hosts") is not None else {}),   # WALL_HOST_RULE
                # HOST_MEMBER_RULE: which answers file the build read (as judge_answers_sha256 for answers.json)
                **({"host_members": rec["host_members"]} if rec.get("host_members") else {}),
                **({"embed_keep_depth": rec["embed_keep_depth"]} if rec.get("embed_keep_depth") else {}),
                **({"interior_walls": iw_rec} if iw_rec is not None else {}),
                **({"person_rule": rec["person_rule"]} if rec.get("person_rule") is not None else {}),
                **({"f1_front": {"rule": F1_FRONT_RULE, "legacy_env": os.environ.get(F1_LEGACY_ENV, "0") == "1"}} if attached else {}),
                "chair_front": rec["chair_front"],   # CHAIR_FRONT_RULE (unpaired chairs listed as "chair_front": "unpaired")
                "front_sign": rec["front_sign"],     # 11-06b FRONT_SIGN_RULE (every Sofa / Bed box, decided or unchanged + why)
                "lra_checks": chk}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str))
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files))
    print(json.dumps({"out": str(out), "objects_changed": [n for n, r in rec["objects"].items() if r["changed"]],
                      "openings_changed": [n for n, r in rec["openings"].items() if r["changed"]],
                      "merged_openings": sorted(rec["merged_openings"]), "static": sorted(static), "niches": rec["niches"],
                      **({"wall_hosts": {"hosts": {h: {k: v[k] for k in ("wall", "rows", "folded")} for h, v in
                                                   rec["wall_hosts"]["hosts"].items()},
                                         "skipped": [{k: s[k] for k in ("why",) + tuple(x for x in ("run", "appliance") if x in s)}
                                                     for s in rec["wall_hosts"]["skipped"]]}}
                         if rec.get("wall_hosts") is not None else {}),   # WALL_HOST_RULE
                      "layout_moves_of_changed": chk["moves_of_changed"]}, ensure_ascii=False))
    return manifest


SEPARATE_RULE = ("two boxes the pairs step answered separate_object (two different objects) whose LR-A object_clash depth "
                 "(layout/graph.obb_mtv) exceeds the layout repair's reach (adjust.MAX_NUDGE) are trimmed to just touch: each loses half "
                 "the clash depth on its face toward the other, along its own horizontal axis closest to the MTV axis; F1b niche pairs "
                 "(mounted in) are left alone. Runs before F1 / F1b (also when both are judged wall_attached). Clashes within the reach stay with LR-A's repair. "
                 "No new number.")


def _separate_final_pairs(in_dir: Path) -> set:
    """final-name pairs the pairs step (prep_inputs) answered separate_object; empty for inputs without that record."""
    cmp_ = in_dir / "category_map.json"
    cm = json.loads(cmp_.read_text()) if cmp_.is_file() else {}
    name2v1 = {r["name"]: r["v1_name"] for r in cm.get("rows", []) if r.get("in_shell")}
    v1_to_final = {tuple(v): n for n, v in (cm.get("provenance_v1") or {}).items()}
    out = set()
    for q in (cm.get("prep_inputs") or {}).get("pairs", []):
        if q.get("answer") == "separate_object":
            a, b = v1_to_final.get((name2v1.get(q["A"]),)), v1_to_final.get((name2v1.get(q["B"]),))
            if a and b:
                out.add(frozenset((a, b)))
    return out


def separate_pairs(in_dir: Path, ents: list, holes: dict, rec: dict, tempfile, skip: set = frozenset()) -> tuple[list, list]:
    """SEPARATE_RULE on the final entries. in_dir's category_map 'prep_inputs.pairs' (prep_inputs.py) names the separate pairs; an
    in_dir without it (older inputs) -> unchanged."""
    cmp_ = in_dir / "category_map.json"
    cm = json.loads(cmp_.read_text()) if cmp_.is_file() else {}
    pairs = [q for q in (cm.get("prep_inputs") or {}).get("pairs", []) if q.get("answer") == "separate_object"]
    if not pairs:
        return ents, []
    name2v1 = {r["name"]: r["v1_name"] for r in cm.get("rows", []) if r.get("in_shell")}
    v1_to_final = {tuple(v): n for n, v in (cm.get("provenance_v1") or {}).items()}
    sep = []
    for q in pairs:
        a, b = v1_to_final.get((name2v1.get(q["A"]),)), v1_to_final.get((name2v1.get(q["B"]),))
        if a and b:
            sep.append(tuple(sorted((a, b))))
    niche = {frozenset((h, r["inset"])) for h, rows in rec.get("niches", {}).items() for r in rows}
    # no wall_attached exemption here - two boxes the VLM called separate objects are not 'mounted in' each other, so F1b (which
    # runs after this rule, on the trimmed boxes) must not turn their detector overlap into a niche. `skip` kept for the call
    # signature (unused).
    from litereality_agent.pipeline.scene_init.layout import adapter
    from litereality_agent.pipeline.scene_init.layout.adjust import MAX_NUDGE, _obb
    from litereality_agent.pipeline.scene_init.layout.graph import CLASH_TOL, obb_mtv
    old = os.environ.get("LR_RGBD_SCENE")
    os.environ["LR_RGBD_SCENE"] = str(in_dir)   # the run reads the input with the T3 flag on (category aliases)
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for n in ("walls", "floor"):
                shutil.copy2(in_dir / f"{n}.pkl", td / f"{n}.pkl")
            pickle.dump(holes, open(td / "wall_holes.pkl", "wb"))
            pickle.dump(ents, open(td / "objects.pkl", "wb"))
            objs = adapter.shell_from_scene_data(td)["objects"]
    finally:
        if old is None:
            os.environ.pop("LR_RGBD_SCENE", None)
        else:
            os.environ["LR_RGBD_SCENE"] = old
    by = {e["object_type"]: i for i, e in enumerate(ents)}
    out = []
    for a, b in sorted(set(sep)):
        if frozenset((a, b)) in niche or a not in objs or b not in objs:
            continue
        mtv = obb_mtv(_obb(objs[a]), _obb(objs[b]))
        if not mtv or mtv[0] <= MAX_NUDGE:
            continue
        depth, axis = float(mtv[0]), np.asarray(mtv[1], float)[:2]     # axis oriented a -> b
        axis = axis / (np.linalg.norm(axis) or 1.0)
        new, row = {}, {"pair": [a, b], "clash_m": round(depth, 4), "mtv_axis_xy": axis.round(4).tolist(), "trims": {}}
        for nm, sgn in ((a, 1.0), (b, -1.0)):
            o = objs[nm]
            t = math.radians(float(o["yaw"]))
            e = [np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])]
            k = int(np.argmax([abs(float(ei @ axis)) for ei in e]))
            d = depth / 2.0 / max(abs(float(e[k] @ axis)), 1e-6)
            size = [float(x) for x in o["size"]]
            if size[k] - d <= 0:
                new = None
                row["skipped"] = f"{nm}: trim {d:.3f} m >= its size"
                break
            sdir = float(np.sign(float(e[k] @ axis))) * sgn               # from this box toward the other along e_k
            c = np.asarray(o["center"], float).copy()
            c[:2] -= e[k] * sdir * d / 2.0
            size[k] -= d
            new[nm] = {"center": c.tolist(), "size": size, "yaw": float(o["yaw"])}
            row["trims"][nm] = {"axis": "along" if k == 0 else "across", "trim_m": round(d, 4)}
        if new:
            after = obb_mtv(_obb(new[a]), _obb(new[b]))
            row["clash_after_m"] = round(float(after[0]), 4) if after else 0.0
            if after and after[0] > CLASH_TOL:
                row["skipped"] = "still clashing after the trim"
            else:
                for nm, bx in new.items():
                    e0 = ents[by[nm]]
                    ne = object_entry("x", nm, bx["center"], bx["size"], bx["yaw"])
                    ne["file"] = e0["file"]
                    ents[by[nm]] = ne
                row["rule"] = SEPARATE_RULE
        out.append(row)
    return ents, out


DEPTH_CLASH_RULE = ("every LR-A object_clash left in the final input (the run's own checker: LR_RGBD_SCENE on, measured wall "
                    "thickness) between two boxes that are not an F1b niche pair: the overlap volume belongs to the box whose OWN "
                    "(non-overlap) fused depth points are denser in the overlap's height band (5-95 % of the overlap points' heights); "
                    "the other box is trimmed out of it by the MTV depth (layout/graph.obb_mtv), along its own horizontal axis closest to "
                    "the MTV axis, on its side facing the owner. Too few overlap points (< surfaces.TT_MIN_PTS) -> both trimmed by half. A "
                    "wall_attached box (F1, depth-measured) never yields; the other one takes the whole trim. No new number.")


def _poly_area(P) -> float:   # copied from t3chain/code_1027/t3common.py
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _poly_clip(P, Cl):   # copied from t3chain/code_1027/t3common.py (Sutherland-Hodgman, convex)
    def ccw(Q):
        x, y = Q[:, 0], Q[:, 1]
        return Q if (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0 else Q[::-1]
    out = [tuple(p) for p in ccw(P)]
    Cl = ccw(Cl)
    for i in range(len(Cl)):
        a, b = Cl[i], Cl[(i + 1) % len(Cl)]
        inp, out = out, []
        if not inp:
            break
        ins = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

        def inter(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-15:
                return q
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        sp = inp[-1]
        for e in inp:
            if ins(e):
                if not ins(sp):
                    out.append(inter(sp, e))
                out.append(e)
            elif ins(sp):
                out.append(inter(sp, e))
            sp = e
    return np.asarray(out, float) if out else np.zeros((0, 2))


def _fp(o):
    t = math.radians(float(o["yaw"]))
    a1, a2 = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    l, w = o["size"][0] / 2, o["size"][1] / 2
    c = np.asarray(o["center"][:2], float)
    return np.array([c + a1 * l + a2 * w, c - a1 * l + a2 * w, c - a1 * l - a2 * w, c + a1 * l - a2 * w])


def _inside(o, X):
    t = math.radians(float(o["yaw"]))
    d = X[:, :2] - np.asarray(o["center"][:2], float)
    lu, lv = d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t), -d[:, 0] * math.sin(t) + d[:, 1] * math.cos(t)
    return (np.abs(lu) <= o["size"][0] / 2) & (np.abs(lv) <= o["size"][1] / 2) & (np.abs(X[:, 2] - o["center"][2]) <= o["size"][2] / 2)


# TRIM_FLOOR_RULE (POST-HOC: written after a depth clash trimmed a small table of one development room by its
# whole width and left a box of zero width): a trim never
# leaves a box below TRIM_KEEP_SHARE of its size on the trimmed axis (1/2 = "the box stays mostly itself"; no data fit). When the
# yielding box would fall below it, the OTHER box of the pair yields instead (when it is not wall_attached and stays above its own
# floor); else the clash is left to LR-A (the existing "left to LR-A" path, boxes unchanged).
TRIM_KEEP_SHARE = 0.5
TRIM_FLOOR_RULE = ("a depth-clash trim keeps >= TRIM_KEEP_SHARE (1/2) of the trimmed box's size on that axis; else the other "
                   "box of the pair yields; else the clash is left to LR-A (boxes unchanged)")
# POST-HOC (written after a thin floor fragment without own depth points, which could not be trimmed, made a real table with dense
# points yield while the clash stayed): the other box yields only when it has NO MORE own depth points (in the overlap band,
# outside the overlap = the points DEPTH_CLASH_RULE's owner test counts) than the box that refused; a box with more of its own
# points keeps its extent and the clash is left to LR-A (boxes unchanged). Rule, no number.
TRIM_OWN_RULE = ("the TRIM_FLOOR_RULE fallback (the other box yields) only when that box has no more own depth points in "
                 "the overlap band than the box that refused the trim; else left to LR-A (the box with more own points keeps its extent)")


def _trim(o, axis, d, toward_sign, own=None):
    """o trimmed by d (MTV units) on its face toward the other box along its own axis closest to `axis` -> (new box, record) | None.
    own = OWN_LOWER_RULE points (own_seen; None = rule not applied): the moved face stops at their p05 / p95 on that axis;
    the record then carries own_lower_bound {asked_m, trim_m, left_m}; no room left -> (None, record) = box unchanged."""
    t = math.radians(float(o["yaw"]))
    e = [np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])]
    k = int(np.argmax([abs(float(ei @ axis)) for ei in e]))
    dk = d / max(abs(float(e[k] @ axis)), 1e-6)
    size = [float(x) for x in o["size"]]
    sdir = float(np.sign(float(e[k] @ axis))) * toward_sign
    lb = None
    if own is not None and len(own):   # OWN_LOWER_RULE: the moved face (local sdir * size / 2) never inside own [p05, p95]
        L = (np.asarray(own, float)[:, :2] - np.asarray(o["center"][:2], float)) @ e[k]
        o05, o95 = (float(x) for x in np.percentile(L, [5, 95]))
        room = max(size[k] / 2.0 - o95 if sdir > 0 else o05 + size[k] / 2.0, 0.0)
        lb = {"own_seen_points": int(len(own)), "own_p05_p95_local_m": [round(o05, 4), round(o95, 4)], "rule": OWN_LOWER_RULE}
        if dk > room:
            lb.update(asked_m=round(dk, 4), trim_m=round(room, 4), left_m=round(dk - room, 4))
            dk = room
        else:
            lb["kept"] = "trim outside own p05 / p95"
    if size[k] - dk <= 0 or size[k] - dk < TRIM_KEEP_SHARE * size[k]:   # TRIM_FLOOR_RULE
        return None
    rec = {"axis": "along" if k == 0 else "across", "trim_m": round(dk, 4)}
    if lb:
        rec["own_lower_bound"] = lb
    if dk <= 0:
        return None, rec
    c = np.asarray(o["center"], float).copy()
    c[:2] -= e[k] * sdir * dk / 2.0
    size[k] -= dk
    return {"center": c.tolist(), "size": size, "yaw": float(o["yaw"])}, rec


def depth_clash(in_dir: Path, ents: list, holes: dict, rec: dict, J: dict, scan_a: Path, S, Scan, tempfile,
                own_points=None) -> tuple[list, list]:
    """DEPTH_CLASH_RULE; own_points = own_instance_points (None = $LR_T3_PERSON_MASK unset) for OWN_LOWER_RULE at _trim."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import rgbd_scene
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    from litereality_agent.pipeline.scene_init.layout import adapter
    from litereality_agent.pipeline.scene_init.layout.adjust import _obb, check
    from litereality_agent.pipeline.scene_init.layout.graph import CLASH_TOL, obb_mtv
    old = os.environ.get("LR_RGBD_SCENE")
    os.environ["LR_RGBD_SCENE"] = str(in_dir)
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for n in ("walls", "floor"):
                shutil.copy2(in_dir / f"{n}.pkl", td / f"{n}.pkl")
            pickle.dump(holes, open(td / "wall_holes.pkl", "wb"))
            pickle.dump(ents, open(td / "objects.pkl", "wb"))
            sh = adapter.shell_from_scene_data(td, thickness=rgbd_scene.layout_thickness(td))
            clashes = [(v.object, v.other) for v in check(sh) if v.kind == "object_clash" and v.severity == "error"]
    finally:
        if old is None:
            os.environ.pop("LR_RGBD_SCENE", None)
        else:
            os.environ["LR_RGBD_SCENE"] = old
    niche = {frozenset((h, r["inset"])) for h, rows in rec.get("niches", {}).items() for r in rows}
    attached = {n for n, r in J["objects"].items() if r["answer"] == "wall_attached"}
    todo = [(a, b) for a, b in clashes if frozenset((a, b)) not in niche]
    if not todo:
        return ents, []
    P, _, frames = S.fuse(Scan(str(scan_a)), S.frames_a(scan_a), log=lambda *a: None)   # frames for the own seen filter
    objs = dict(sh["objects"])
    cats = {n: b.get("category") for n, b in seed_boxes(ents).items()}   # G-SAM vocabulary category (shell: layout alias)
    by = {e["object_type"]: i for i, e in enumerate(ents)}
    out = []
    for a, b in todo:
        A, B = objs[a], objs[b]
        mtv = obb_mtv(_obb(A), _obb(B))
        if not mtv or mtv[0] <= CLASH_TOL:
            out.append({"pair": [a, b], "result": "cleared by an earlier trim"}); continue
        depth, axis = float(mtv[0]), np.asarray(mtv[1], float)[:2]
        axis = axis / (np.linalg.norm(axis) or 1.0)                     # oriented a -> b
        ia, ib = _inside(A, P), _inside(B, P)
        ov = ia & ib
        row = {"pair": [a, b], "clash_m": round(depth, 4), "overlap_points": int(ov.sum())}
        if ov.sum() >= S.TT_MIN_PTS:
            z0, z1 = (float(x) for x in np.percentile(P[ov, 2], [5, 95]))
            band = max(z1 - z0, 1e-3)
            oarea = _poly_area(_poly_clip(_fp(A), _fp(B)))
            dens, cnt = {}, {}
            for nm, o, own in ((a, A, ia & ~ib), (b, B, ib & ~ia)):
                ex_area = max(o["size"][0] * o["size"][1] - oarea, 1e-3)
                zb = (P[:, 2] >= z0) & (P[:, 2] <= z1)
                cnt[nm] = int((own & zb).sum())   # TRIM_OWN_RULE reads the count
                dens[nm] = float(cnt[nm]) / (ex_area * band)
            owner = a if dens[a] > dens[b] else b
            row.update(band_z=[round(z0, 3), round(z1, 3)], own_point_density=({k: round(v, 1) for k, v in dens.items()}),
                       owner=owner)
            shares = {owner: 0.0, (b if owner == a else a): 1.0}
        else:
            row["owner"] = None
            shares = {a: 0.5, b: 0.5}
            cnt = None
        # F1-measured (wall_attached) boxes never yield
        fixed = [n for n in (a, b) if n in attached]
        if len(fixed) == 2:
            row["result"] = "both wall_attached (F1-measured): left to LR-A"; out.append(row); continue
        if fixed:
            other = b if fixed[0] == a else a
            shares = {fixed[0]: 0.0, other: 1.0}
        for attempt in (0, 1):   # TRIM_FLOOR_RULE: attempt 1 = the other box of the pair yields
            new, trims, left, failed = {}, {}, {}, None
            for nm, sgn in ((a, 1.0), (b, -1.0)):
                if shares[nm] <= 0:
                    continue
                q, olb = own_seen(dict(objs[nm], category=cats.get(nm)), own_points, frames, S)   # OWN_LOWER_RULE
                r = _trim(objs[nm], axis, depth * shares[nm], sgn, own=q if len(q) else None)
                if r is None:
                    new, failed = None, nm
                    row["result"] = f"{nm}: trim would leave < {TRIM_KEEP_SHARE} of its size (TRIM_FLOOR_RULE), left to LR-A"
                    break
                bx, trims[nm] = r
                trims[nm]["own_lower_bound"] = {**olb, **trims[nm].get("own_lower_bound", {})}
                if bx is not None:
                    new[nm] = bx
                if trims[nm]["own_lower_bound"].get("left_m"):
                    left[nm] = trims[nm]["own_lower_bound"]["left_m"]
            other = (b if failed == a else a) if failed else None
            if new is not None or attempt or shares[failed] < 1.0 or other in fixed:
                break
            if cnt is not None and cnt[other] > cnt[failed]:   # TRIM_OWN_RULE: the box with more own points keeps its extent
                row["trim_floor"] = {"refused": failed, "now_yields": None, "kept_extent": other,
                                     "own_points": {failed: cnt[failed], other: cnt[other]}, "rule": TRIM_OWN_RULE}
                row["result"] += f"; {other} has more own points ({cnt[other]} vs {cnt[failed]}): keeps its extent (TRIM_OWN_RULE)"
                break
            row["trim_floor"] = {"refused": failed, "now_yields": other, "rule": TRIM_FLOOR_RULE}
            shares = {failed: 0.0, other: 1.0}
        if new is None:
            out.append(row); continue
        if left:   # OWN_LOWER_RULE: the overlap the own points hold stays in the input = DEPTH_CLASH_RULE's 'left to LR-A' path
            row["result"] = "; ".join(f"{nm}: trim stopped at its own points (OWN_LOWER_RULE), {v} m left to LR-A"
                                      for nm, v in left.items())
        objs.update(new)
        for nm, bx in new.items():
            e0 = ents[by[nm]]
            ne = object_entry("x", nm, bx["center"], bx["size"], bx["yaw"])
            ne["file"] = e0["file"]
            ents[by[nm]] = ne
        after = obb_mtv(_obb(objs[a]), _obb(objs[b]))
        row.update(trims=trims, clash_after_m=round(float(after[0]), 4) if after else 0.0, rule=DEPTH_CLASH_RULE)
        out.append(row)
    return ents, out


def lra_checks(in_dir: Path, out: Path, tempfile, copy) -> dict:
    """0 calls: LR-A's own readers on the new folder: rgbd_scene.build_shell (the SHELL export builds) + layout adjust.check and the
    deterministic repair (run_layout's rule pass) on in_dir and out; moves of the changed objects listed."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import rgbd_scene
    from litereality_agent.pipeline.scene_init.layout import adapter
    from litereality_agent.pipeline.scene_init.layout.adjust import check as lcheck
    from litereality_agent.pipeline.scene_init.layout.converge import fidelity_errors
    from litereality_agent.pipeline.scene_init.layout.repair import repair
    res = {}
    changed = set()
    for lab, base in (("input", in_dir), ("judged", out)):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for n in ("walls", "floor", "wall_holes", "objects"):
                shutil.copy2(base / f"{n}.pkl", td / f"{n}.pkl")
            shutil.copy2(base / "objects.pkl", td / "objects.extracted.pkl")
            shell = rgbd_scene.build_shell(td)
            # rgbd = the wall depth run_layout uses with $LR_RGBD_SCENE (layout/stage.py patch); upstream = the loader's 0.16 m
            shs = {"rgbd": adapter.shell_from_scene_data(td, thickness=rgbd_scene.layout_thickness(td)),
                   "upstream_0.16": adapter.shell_from_scene_data(td)}
        res[lab] = {"shell_openings": shell["openings"], "n_objects": len(shell["objects"])}
        for k, sh in shs.items():
            before = [v for v in lcheck(sh) if v.severity == "error"]
            cur, moves, _ = repair(copy.deepcopy(sh))
            res[lab][k] = {"errors": [[v.object, v.kind, v.detail, v.other] for v in before],
                           "errors_after_repair": [[v.object, v.kind, v.detail] for v in lcheck(cur) if v.severity == "error"],
                           "fidelity_errors": fidelity_errors(cur, sh),
                           "moves": [[m.object, round(m.distance, 3), m.reason] for m in moves]}
    a = {e["object_type"]: e for e in pickle.load(open(in_dir / "objects.pkl", "rb"))}
    for e in pickle.load(open(out / "objects.pkl", "rb")):
        # PAIR_FRONT_RULE remainder boxes are new names (not in the input): changed
        if e["object_type"] not in a or not same({k: e[k] for k in e}, {k: a[e["object_type"]][k] for k in e}):
            changed.add(e["object_type"])
    res["changed_objects"] = sorted(changed)
    res["moves_of_changed"] = {f"{lab}/{k}": [m for m in res[lab][k]["moves"] if m[0] in changed]
                               for lab in ("input", "judged") for k in ("rgbd", "upstream_0.16")}
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "judged":
        if len(sys.argv) != 7:
            raise SystemExit("usage: build_inputs.py judged <in_dir> <judge_dir> <scan_a> <openings_dir> <out_dir>")
        judged(*(Path(x) for x in sys.argv[2:7]))
    else:
        main()
