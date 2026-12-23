"""rgbd_scene (RGB-D front end):
$LR_RGBD_SCENE=<folder> replaces RoomPlan (room.usdz) as the source of walls / openings / floor / object boxes.

The folder holds walls.pkl, wall_holes.pkl, floor.pkl, objects.pkl in the scene_data format that extract writes
(built from the RGB-D stage-1 outputs by stage1/rgbd_scene/build_inputs.py). Unset / "" / "0" (default): every hook is a
no-op and this module is not imported. One reader per value:

  extract_scene.py copy_scan_files / extract  -> refuse a capture holding room.usdz, load_pkls(), write_marker()
  flow.py extract reuse                        -> check_reuse(): scene_data from the other source is never reused
  export_room.py export                        -> shell(): the SHELL from scene_data, no usdz, no Blender
                                                  static_block(): Room.py block for openings_static.json
                                                  cut_niches(): wall_niches.json -> host asset glb cut
  classify_complexity.py classify_for_scan     -> niche_host_route(): a wall_niches.json host keeps its route; rows on the
                                                  current boxes (niches(scene_data_dir))
  object_generation/generate.py build_prompt   -> opening_hint(): openings_static.json -> static openings brief
                                                  niches(scene_data_dir): host / housed cavity facts
  wall_refs.py, overlay.py, realism_authoring/author/evidence.py -> wall_planes()
  evidence_pack.py README, author.py brief     -> text(): "no room.usdz" instead of RoomPlan's file

With $LR_BOX_REPLACE on it raises: box_replace audits RoomPlan boxes, a run on this folder has none.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import struct
from pathlib import Path

import numpy as np

ENV = "LR_RGBD_SCENE"
PKLS = ("walls", "wall_holes", "floor", "objects")
MARKER = "rgbd_scene.json"
STATIC_FILE = "openings_static.json"  # fixed glazing list, written only by stage1/rgbd_scene/build_inputs.py judged
NICHE_FILE = "wall_niches.json"  # host <- inset rectangles, written only by stage1/rgbd_scene/build_inputs.py judged
_FILE_SCAN = re.compile(r"^\./\.processed_usdz/[^/]+/")          # scene_data file keys carry the scan name
_HOLE_NAME = re.compile(r"^(Wall\d+)_(Door|Window)_(\d+)$")      # pack_assets.opening_target maps it to <Type><k>
_OBJ_KEYS = ("object_type", "bbox", "rotation", "top_down_rect", "position", "file", "mesh_id",
             "room_plan_rotation")                                # roomplan.py get_objects fields


def enabled() -> bool:
    return os.environ.get(ENV, "").strip() not in ("", "0")


def layout_category(cat: str) -> str:
    """LR_RGBD_SCENE only (off = cat unchanged): a RoomPlan prefix category the layout graph does not know
    under its own word takes LR-A's own alias when that alias is a layout furniture category, so the layout's existing floor /
    wall rules apply to it. Only 'washerdryer' (RoomPlan Washerdryer; models/object_generation/category_specs.py ALIASES
    washerdryer -> washer; graph.FURNITURE / FLOOR_STANDING 'washer') is affected by the current name set. Used by
    layout/adapter.shell_from_scene_data only (merge members and seed_edit keep the raw category: SPLIT_CATS 'washerdryer')."""
    if not enabled():
        return cat
    from litereality_agent.pipeline.scene_init.layout.graph import FURNITURE
    if cat in FURNITURE:
        return cat
    from litereality_agent.models.object_generation.category_specs import ALIASES
    alias = ALIASES.get(cat)
    return alias if alias in FURNITURE else cat


def stacked_on_support(objects: dict, floor_z: float, float_tol: float, sunk_tol: float) -> dict:
    """LR_RGBD_SCENE only (off = {}): objects resting on another object instead of the floor -> {id: support id}.
    An object counts as resting on a support when its footprint centre lies inside the support's footprint and its bottom is
    within the layout's own floor tolerances of the support's top (top - SUNK_TOL .. top + FLOAT_TOL, adjust.py), and the
    support itself stands on the floor or on such a support (chain from the floor). Why: a stacked dryer on a washer (or a unit on
    its pedestal unit, seed_edit split children) is supported; with the 'washer' alias (layout_category) LR-A's floor rule would
    call it floating and ground() would drop it into the unit below. No new number."""
    if not enabled():
        return {}
    import math as _m

    def bot(o):
        return o["center"][2] - o["size"][2] / 2.0

    def top(o):
        return o["center"][2] + o["size"][2] / 2.0

    def over(o, s):
        t = _m.radians(float(s.get("yaw", 0.0)))
        dx, dy = o["center"][0] - s["center"][0], o["center"][1] - s["center"][1]
        lu, lv = dx * _m.cos(t) + dy * _m.sin(t), -dx * _m.sin(t) + dy * _m.cos(t)
        return abs(lu) <= s["size"][0] / 2.0 and abs(lv) <= s["size"][1] / 2.0

    grounded = {k for k, o in objects.items() if abs(bot(o) - floor_z) <= float_tol}
    on = {}
    changed = True
    while changed:
        changed = False
        for k, o in objects.items():
            if k in grounded or k in on:
                continue
            for sk in sorted(grounded | set(on)):
                s = objects[sk]
                if sk != k and top(s) - sunk_tol <= bot(o) <= top(s) + float_tol and over(o, s):
                    on[k] = sk
                    changed = True
                    break
    return on


def folder() -> Path:
    """The input folder; raises when the flag is off, a pkl is missing, or LR_BOX_REPLACE is on."""
    if not enabled():
        raise RuntimeError(f"{ENV} is not set")
    p = Path(os.environ[ENV].strip())
    missing = [f"{n}.pkl" for n in PKLS if not (p / f"{n}.pkl").is_file()]
    if missing:
        raise FileNotFoundError(f"{ENV}={p}: missing {missing}")
    from litereality_agent.settings import load_settings
    if load_settings().box_replace:
        raise RuntimeError(f"{ENV} and LR_BOX_REPLACE are exclusive: box_replace audits RoomPlan boxes "
                           "(flow.py 1b''), this run has no RoomPlan boxes")
    return p


def _md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def input_md5() -> dict:
    p = folder()
    out = {f"{n}.pkl": _md5(p / f"{n}.pkl") for n in PKLS}
    if (p / STATIC_FILE).is_file():  # only when present, so a folder without it keeps its marker
        out[STATIC_FILE] = _md5(p / STATIC_FILE)
    if (p / NICHE_FILE).is_file():  # same rule
        out[NICHE_FILE] = _md5(p / NICHE_FILE)
    return out


def refuse_roomplan(raw: Path) -> None:
    """A RoomPlan-free run must not carry RoomPlan: the author's evidence pack links the capture (evidence_pack.py)."""
    found = [str(q) for q in (Path(raw) / "room.usdz", Path(raw) / "roomplan") if q.exists()]
    if found:
        raise RuntimeError(f"{ENV} is set but the capture holds RoomPlan data {found}; give a capture copy without "
                           "room.usdz / roomplan/")


def _rescan(key: str, scan: str) -> str:
    if not _FILE_SCAN.match(key):
        raise ValueError(f"{ENV}: file key not in the scene_data form ./.processed_usdz/<scan>/...: {key!r}")
    return _FILE_SCAN.sub(f"./.processed_usdz/{scan}/", key)


def load_pkls(scan: str):
    """(walls, objects, wall_holes, floor) from the folder, file keys renamed to this scan; checked, never repaired."""
    p = folder()
    walls = pickle.load(open(p / "walls.pkl", "rb"))
    holes = pickle.load(open(p / "wall_holes.pkl", "rb"))
    floor = pickle.load(open(p / "floor.pkl", "rb"))
    objects = pickle.load(open(p / "objects.pkl", "rb"))
    errors = []
    for i, w in enumerate(walls):
        stem = Path(w["file"]).stem
        if stem != f"Wall{i}":   # adapter.shell_from_scene_data names walls by list index, openings by file stem
            errors.append(f"walls[{i}] file stem {stem!r} != 'Wall{i}'")
        w["file"] = _rescan(w["file"], scan)
    files = {Path(w["file"]).stem for w in walls}
    targets = []
    new_holes = {}
    for key, rec in holes.items():
        stem = Path(key).stem
        if stem not in files:
            errors.append(f"wall_holes key {key!r}: no such wall")
        if rec:
            n = len(rec["name"])
            if not all(len(rec[k]) == n for k in ("type", "dimension", "bbox_points")):
                errors.append(f"wall_holes {stem}: field lengths differ")
            for name, typ in zip(rec["name"], rec["type"]):
                m = _HOLE_NAME.match(name)
                if not m or m.group(1) != stem or m.group(2) != typ:
                    errors.append(f"opening name {name!r} (type {typ}) does not match wall {stem}")
                else:
                    targets.append(f"{m.group(2)}{m.group(3)}")
        new_holes[_rescan(key, scan)] = rec
    dup = sorted({t for t in targets if targets.count(t) > 1})
    if dup:
        errors.append(f"opening targets not unique (pack_assets.opening_target): {dup}")
    names = [o.get("object_type") for o in objects]
    if len(set(names)) != len(names):
        errors.append("objects: object_type not unique")
    for o in objects:
        miss = [k for k in _OBJ_KEYS if k not in o]
        if miss:
            errors.append(f"object {o.get('object_type')!r}: missing {miss}")
            continue
        o["file"] = _rescan(o["file"], scan)
    if errors:
        raise ValueError(f"{ENV}={p}: " + "; ".join(errors))
    return walls, objects, new_holes, floor


def write_marker(scene_data: Path, scan: str) -> None:
    rec = {"source": str(folder()), "input_md5": input_md5(), "scan": scan,
           "note": "scene_data built from LR_RGBD_SCENE (no room.usdz); file keys renamed to this scan"}
    (Path(scene_data) / MARKER).write_text(json.dumps(rec, indent=1), encoding="utf-8")


def check_reuse(scene_data: Path) -> None:
    """Called before flow.py reuses an existing scene_data: it must come from the same source as this run."""
    marker = Path(scene_data) / MARKER
    if enabled():
        if not marker.is_file():
            raise RuntimeError(f"{ENV} is set but {scene_data} was extracted from room.usdz; use a new output root "
                               "or --force-extract")
        rec = json.loads(marker.read_text())
        if rec.get("input_md5") != input_md5() or rec.get("source") != str(folder()):
            raise RuntimeError(f"{scene_data} was extracted from another {ENV} input ({rec.get('source')}); "
                               "use a new output root or --force-extract")
    elif marker.is_file():
        raise RuntimeError(f"{scene_data} was extracted from {ENV} input but {ENV} is not set")


# copied from extract_scene.py (_bbox_world_points; not imported: agent tools must not pull the vendor stack)
def _bbox_world_points(pose: dict) -> np.ndarray:
    half = np.asarray(pose["bbox"], dtype=float) / 2.0
    local = []
    for z in (-half[2], half[2]):
        local.extend([[-half[0], -half[1], z, 1.0], [half[0], -half[1], z, 1.0],
                      [half[0], half[1], z, 1.0], [-half[0], half[1], z, 1.0]])
    return (np.asarray(pose["transform"], dtype=float).T @ np.array(local, dtype=float).T)[:3, :].T


def wall_planes(SW) -> list:
    """stitch_wall.WallPlane per Wall* of the folder's walls.pkl, sorted by name as SW.load_wall_planes does (RoomPlan's
    walls.pkl gives the same planes as its usdz)."""
    walls = pickle.load(open(folder() / "walls.pkl", "rb"))
    planes = [SW._plane_from_corners(Path(w["file"]).stem, _bbox_world_points(w["pose"]))
              for w in walls if re.match(r"Wall\d+$", Path(w["file"]).stem)]
    planes.sort(key=lambda p: p.name)
    return planes


def shell(scene_data: Path) -> dict:
    """export_room.py hook: build_shell() of a scene_data extracted from the current folder (else raises)."""
    check_reuse(Path(scene_data))
    return build_shell(Path(scene_data))


def build_shell(scene_data: Path) -> dict:
    """The SHELL of room_ops/export/extract_shell.py (same keys) from a scene_data folder, without usdz / Blender.
    walls + floor: layout/adapter.shell_from_scene_data; objects: objects.extracted.pkl (the usdz path's SHELL holds
    the extracted boxes; merges / seed edits / layout are applied afterwards by export_room as for RoomPlan);
    openings: wall_holes.pkl, extract_shell.py semantics; root_matrix: shell.ARKIT_TO_Z_UP."""
    from litereality_agent.pipeline.scene_init.layout import adapter
    from litereality_agent.pipeline.scene_init.layout.shell import ARKIT_TO_Z_UP
    from litereality_agent.room_ops.compile.pack_assets import opening_target

    sd = Path(scene_data)
    base = adapter.shell_from_scene_data(sd)
    walls = {n: {k: w[k] for k in ("start", "end", "thickness")} for n, w in base["walls"].items()}
    # thickness = the wall box's own depth (extract_shell.py), not the loader's 0.16 m that adapter reports;
    # floor_z / ceiling_z as extract_shell.py (lowest wall bottom, highest wall top). adapter names walls.pkl[i] Wall<i>.
    zb, zt = [], []
    for i, w in enumerate(pickle.load(open(sd / "walls.pkl", "rb"))):
        P = _bbox_world_points(w["pose"])
        P = (ARKIT_TO_Z_UP @ np.c_[P, np.ones(len(P))].T).T[:, :3]
        sw = walls.get(f"Wall{i}")
        if sw is not None:   # box_frame: vertical axis = most +Y (ARKit), thickness = the shorter horizontal extent
            R = np.asarray(w["pose"]["transform"], dtype=float)[:3, :3]
            ext = np.asarray(w["pose"]["bbox"], dtype=float) * np.linalg.norm(R, axis=1)
            vert = int(np.argmax(np.abs(R[:, 1]) / np.linalg.norm(R, axis=1)))
            sw["thickness"] = round(float(min(ext[j] for j in range(3) if j != vert)), 4)
        if not re.match(r"Wall\d+$", Path(w["file"]).stem):   # extract_shell.py counts Wall<N> only
            continue
        zb.append(float(P[:, 2].min()))
        zt.append(float(P[:, 2].max()))
    floor_z, ceiling_z = min(zb), max(zt)
    openings = {}
    for key, rec in pickle.load(open(sd / "wall_holes.pkl", "rb")).items():
        if not rec:
            continue
        wall = Path(key).stem
        if wall not in walls:
            raise ValueError(f"opening wall {wall} not in the SHELL walls")
        ws = np.asarray(walls[wall]["start"], dtype=float)
        wd = np.asarray(walls[wall]["end"], dtype=float) - ws
        wd = wd / np.linalg.norm(wd)
        for name, typ, pts in zip(rec["name"], rec["type"], rec["bbox_points"]):
            P = (ARKIT_TO_Z_UP @ np.c_[np.asarray(pts, dtype=float), np.ones(len(pts))].T).T[:, :3]
            u = (P[:, :2] - ws) @ wd
            openings[opening_target(name)] = {
                "wall": wall,
                "type": typ.lower(),
                "offset": round(float(u.min() + u.max()) / 2.0, 4),
                "width": round(float(np.ptp(u)), 4),
                "height": round(float(np.ptp(P[:, 2])), 4),
                "sill": round(float(P[:, 2].min()) - floor_z, 4),
            }
    objects = {e["object_type"]: adapter.object_from_entry(e)
               for e in pickle.load(open(sd / "objects.extracted.pkl", "rb"))}
    return {
        "floor_z": round(floor_z, 4),
        "ceiling_z": round(ceiling_z, 4),
        "walls": walls,
        "openings": openings,
        "objects": objects,
        "floor": base["floor"],
        "root_matrix": [round(float(v), 6) for v in ARKIT_TO_Z_UP.reshape(-1)],
    }


# Brief / README sentences that name RoomPlan's room.usdz (rigid_text style: a sentence not found is reported).
TEXT_EDITS = {
    "evidence_pack": (
        ("  `pointcloud.pcd`, `room.usdz`.\n", "  `pointcloud.pcd`.\n"),
        ("`room.usdz` — RoomPlan's walls, openings and\n"
         "  one oriented box per detected furniture item (already turned into `SHELL` in `Room.py`).",
         "There is no `room.usdz` in this capture: the walls, openings,\n"
         "  floor and one oriented box per detected item were measured from the RGB-D frames and are `SHELL` in "
         "`Room.py`."),
    ),
    "author": (
        ("the point cloud, RoomPlan's room.usdz.",
         "the point cloud (no room.usdz: walls, openings and boxes come from the RGB-D frames, in SHELL)."),
    ),
}


# A fixed glazing has no leaf. The build reads "no leaf" only from part names (check_collisions/source/collision_mesh.py: a part
# named *frame* is fixed
# structure, every other part of a Door/Window is a moving leaf swept 0-90 deg), and build_room._place_in_box scales a window about its
# centre (OPENING_FILL), which sinks a floor-standing pane below the floor (its door rule does not apply to windows). This
# block is appended to the exported Room.py (before SHELL) only for the folder's openings_static.json: after RoomScene.build the
# listed opening handles get the door rule (bottom on the sill, the fill overlap to the header, no higher than SHELL ceiling_z = the
# wall top) and their parts the frame name. Build_room.py itself is unchanged (it is embedded
# in every Room.py). The block never contains the SHELL literal's assignment text (SHELL readers slice on it).
STATIC_BLOCK = '''

# ===========================================================================
# RGB-D front end ($LR_RGBD_SCENE, openings_static.json): openings judged FIXED GLAZING by the opening judge.
# A fixed pane has no leaf: its parts are frame structure (check_collisions collision_mesh _FRAME_MARK), and it
# stands on its sill like a door (the OPENING_FILL overlap goes to the header, _place_in_box door rule), never above the ceiling.
# ===========================================================================
RGBD_STATIC_OPENINGS = __STATIC__

_rgbd_build_upstream = RoomScene.build


def _rgbd_build_static(self):
    out = _rgbd_build_upstream(self)
    for name in sorted(RGBD_STATIC_OPENINGS):
        h = bpy.data.objects.get(name)
        op = (SHELL.get("openings") or {}).get(name)
        if h is None or op is None:
            print(f"  ! static opening {name}: no handle / no SHELL opening, left as built")
            continue
        # door rule (_place_in_box): bottom on the sill; one world-matrix product (a .location edit is not seen by matrix_world
        # until the next depsgraph update)
        M = Matrix.Translation((0.0, 0.0, op["height"] * (OPENING_FILL - 1.0) / 2.0))
        sill = SHELL["floor_z"] + op["sill"]
        top = sill + op["height"] * OPENING_FILL
        ceil = SHELL.get("ceiling_z")
        if ceil is not None and top > ceil:   # the fill overlap may not rise past the wall top: squeeze it about the sill
            f = (ceil - sill) / (top - sill)
            M = Matrix.Translation((0.0, 0.0, sill)) @ Matrix.Diagonal((1.0, 1.0, f, 1.0)) @ Matrix.Translation((0.0, 0.0, -sill)) @ M
        h.matrix_world = M @ h.matrix_world
        n = 0
        for o in h.children_recursive:
            if "frame" not in o.name.lower():
                o.name = f"{name}_frame_{o.name}"
                n += 1
        print(f"  static opening {name}: bottom on its sill, {n} part(s) named frame")
    return out


RoomScene.build = _rgbd_build_static
'''


# The layout reads walls through layout/scene_data.py, which gives EVERY wall the loader's 0.16 m, and adjust._in_wall then calls
# a box whose centre lies within 0.16/2 + WALL_SLAB_TOL of the wall line "buried" and pushes
# it out (seen: a flush wall TV, 0.197 m deep, moved 0.08 m). The
# RGB-D walls are measured planes (walls.pkl bbox depth 1e-4) and the exported SHELL already uses that depth (build_shell above),
# so run_layout and its validation take the walls' own depth on this path only.
def layout_thickness(scene_data_dir) -> float:
    """layout/stage.py + layout/validation.py hook: the one wall depth of scene_data's walls.pkl (raises when the walls differ)."""
    vals = sorted({round(float(w["pose"]["bbox"][2]), 6) for w in pickle.load(open(Path(scene_data_dir) / "walls.pkl", "rb"))})
    if len(vals) != 1:
        raise ValueError(f"{ENV}: walls.pkl wall depths differ {vals}; the layout loader takes one value")
    return vals[0]


def static_openings() -> dict:
    """{opening name: record} of the folder's openings_static.json; {} when absent."""
    p = folder() / STATIC_FILE
    return json.loads(p.read_text())["openings"] if p.is_file() else {}


def static_block() -> str:
    """export_room.py hook: the Room.py block for the fixed openings; "" when the folder lists none (Room.py unchanged)."""
    st = static_openings()
    if not st:
        return ""
    block = STATIC_BLOCK.replace("__STATIC__", json.dumps({k: {"hole": v.get("hole"), "judge": v.get("judge")}
                                                           for k, v in sorted(st.items())}))
    if "SHELL = " in block:
        raise AssertionError("static block must not contain the SHELL assignment text")
    return block


# A wall_attached object mounted IN another one (e.g. a TV inside a built-in unit's box) keeps its own box and asset. The host's
# reconstructed asset still fills that rectangle (TRELLIS was given a crop holding the inset), so every consumer - Room.py build
# (Objects/Static), realpose (_scene_assets), Room.glb collision - sees the two meshes interpenetrate and the host's front hides
# the inset. The cut is made ONCE on the packed asset (export_room right after pack_assets.pack, which re-copies every export) in
# the host box's own normalized frame - how build_room._place_in_box fits an asset (asset AABB of the REFERENCED vertices, the
# ones Blender's glTF importer keeps (io_scene_gltf2 imp/mesh.py np.unique(indices)) -> box; Blender X = glTF X = box width,
# Blender Z = glTF Y = height) - so it does not depend on the export's poses. Only triangle indices change (positions, UVs,
# normals, materials byte-identical). When the inset reaches the host's edge the cut can drop the vertex that set the AABB; the
# fit then uses the smaller AABB, so the cut is repeated in that frame until no kept triangle overlaps (recorded, no tolerance).
_GLB_COMP = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GLB_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def niches(scene_data_dir=None) -> dict:
    """{host: [row, ...]} of the folder's wall_niches.json; {} when absent.
    With the run's scene_data dir every folder row is rebuilt from the CURRENT boxes and follows its host through the seed edits
    (_current_rows, CURRENT_RULE / SPLIT_RULE); a row that no longer applies is left out here and recorded by cut_niches
    (_niches). Without it: the folder rows."""
    return _niches(scene_data_dir)[0]


# Row-following reader. Callers passing scene_data_dir: classify_complexity (niche_host_route), export_room (cut_niches),
# generate (_cavity_facts). Why: when the seed count question unites two hosts into a new object, the folder rows still name the
# old ones, and without following them no reader finds a host for the insets.
def _niches(scene_data_dir=None) -> tuple[dict, list]:
    """niches() + the folder rows the current boxes no longer place (CURRENT_RULE; [] without scene_data_dir)."""
    p = folder() / NICHE_FILE
    out = json.loads(p.read_text()).get("niches", {}) if p.is_file() else {}
    if scene_data_dir is None:
        return out, []
    return _current_rows(out, seed_hosts(scene_data_dir), scene_data_dir)


def members(scene_data_dir=None) -> dict:
    """{host: [row, ...]} of the folder's wall_niches.json "members" (build_inputs.HOST_MEMBER_RULE) = the container boxes folded into a built-in run host (parts
    of that host's casework, NOT cavities). Same reader as niches(): with the run's scene_data dir each row follows its host
    through the seed edits and its rectangle is rebuilt on the CURRENT host box (_current_rows); a folded member is no object
    any more, so the rectangle comes from the row's own "box" (its input box). {} when the folder has none. Reader:
    models/object_generation/generate.py _member_facts (the host's brief). cut_niches / niche_host_route / the cavity exit read
    niches() only: a member row is never cut and never a cavity."""
    p = folder() / NICHE_FILE
    out = json.loads(p.read_text()).get("members", {}) if p.is_file() else {}
    if scene_data_dir is None or not out:
        return out
    return _current_rows(out, seed_hosts(scene_data_dir), scene_data_dir)[0]


# One source of truth = the current host box and the current inset box at the reader's time. The folder row was measured on the
# INPUT boxes; the inset or its host can be resized later (seed edits, a reconstruct-time re-ask), so a stored rectangle would
# keep the pre-edit size.
# The folder row keeps naming the pair (and whether it is cut through the host's whole depth); its rectangle is recomputed with
# niche_row below. Same input boxes -> the folder's own rectangle.
CURRENT_RULE = ("folder row (host, inset) -> names through the seed edits (seed_edits.json resolved; a split -> ONE "
                "child, SPLIT_RULE) -> rectangle = box_decision.niche_row(current host box, current inset "
                "box) of <scene_data>/objects.pkl when read (post-seed at layout, post-layout at classify, + reconstruct re-asks at "
                "export); a row without y_norm stays through-depth; no overlap now -> no row (recorded)")
# Split hosts: giving the row to EVERY child whose box overlaps the inset makes a neighbour cabinet with a sliver of overlap get
# a slot cut into it ("extra basin"). So of a split host's children, only the one that holds the inset
# (its centre) gets the row. Height is left out of the centre test: a top-mounted inset (sink, cooktop) stands above its host's
# top, so its box centre can lie above the host. No threshold.
SPLIT_RULE = ("a folder row whose host the seed split (op seed_split, or more than one current box) goes to ONE child = the "
              "child whose current box holds the inset's box centre along the row's cut axes except height (x along the host; + y "
              "across for a depth row); two or more such children -> the largest containment (share of the inset's host-frame "
              "extent inside the child over the row's axes x, z (, y)); none -> no row (recorded); an overlapping child that does "
              "not hold the centre gets no row (no cut, no forced TRELLIS)")


def seed_hosts(sd) -> dict:
    """{input box name: {"op", "to": [[final name, post-seed Z-up box], ...]}} for every box a seed edit split, merged,
    renamed, resized / refit or dropped (seed_edits.json resolved rows: names + children_zup, same order; any seed edit or
    not). Read by rgbd_scene.niches to move the input folder's niche rows onto the box their host became."""
    # A seed_split row's old boxes = its "parents" when present (group split = the seed count question over a union), else
    # [parent] - the writer's own rule (write.py).
    se = Path(sd) / "seed_edits.json"
    rec = json.loads(se.read_text()) if se.is_file() else {}
    out: dict = {}
    for r in rec.get("resolved", []):
        if r.get("decision", "applied") not in ("applied", "already_applied"):
            continue
        op = r.get("op")
        olds = ((list(r.get("parents") or []) or [r.get("parent")]) if op == "seed_split"
                else [r.get("parent")] if op == "seed_rename" else list(r.get("parents") or []) if op == "seed_merge"
                else [r.get("target")] if op in ("seed_resize", "seed_refit", "seed_drop") else [])
        for o in olds:
            if o:
                out[o] = {"op": op, "to": [[n, b] for n, b in zip(r.get("names") or [], r.get("children_zup") or [])]}
    return out


def niche_row(host: dict, inset: dict, depth: bool = True) -> dict | None:
    """The inset box's extent in the host box's own normalized frame (x = along +yaw, y = across = build_room box_frame ddir,
    z = height; each clipped to [-0.5, 0.5]), the rgbd_scene.cut_glb row format with y_norm (build_inputs EMBED rows). None when
    the boxes do not overlap (nothing to cut). Z-up {center, size, yaw} boxes (write.zup_box = the layout adapter's frame).
    depth=False = a through-depth row (the input folder's rows without y_norm, cut through the host's whole depth): the
    across axis is neither tested nor returned (x_norm / z_norm only)."""
    import math
    t = math.radians(float(host["yaw"]))
    c, s = math.cos(t), math.sin(t)
    ti = math.radians(float(inset["yaw"]))
    ci, si = math.cos(ti), math.sin(ti)
    hx, hy = float(inset["size"][0]) / 2, float(inset["size"][1]) / 2
    us, vs = [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            dx = float(inset["center"][0]) + ci * sx * hx - si * sy * hy - float(host["center"][0])
            dy = float(inset["center"][1]) + si * sx * hx + ci * sy * hy - float(host["center"][1])
            us.append(c * dx + s * dy)
            vs.append(-s * dx + c * dy)
    zc, zh = float(inset["center"][2]) - float(host["center"][2]), float(inset["size"][2]) / 2
    rng = {}
    for ax, lo, hi in (("x_norm", min(us), max(us)), ("y_norm", min(vs), max(vs)), ("z_norm", zc - zh, zc + zh)):
        if ax == "y_norm" and not depth:  # through-depth row
            continue
        S_ = float(host["size"]["xyz".index(ax[0])])
        a, b = max(-0.5, lo / S_), min(0.5, hi / S_)
        if b <= a:
            return None
        rng[ax] = [round(a, 6), round(b, 6)]
    return {"x_norm": rng["x_norm"], "z_norm": rng["z_norm"], **({"y_norm": rng["y_norm"]} if depth else {})}


def _split_owner(cand: dict, inset: dict, through: bool) -> tuple:
    """SPLIT_RULE: cand = {child: (current child box, its niche_row with the inset)} for the children of one split host
    whose box overlaps the inset (insertion order = seed_edits names order). -> (owner name or None, {child: {"holds_centre",
    "containment"}}). Same frame as box_decision.niche_row (x = along +yaw, y = across, z = height; Z-up {center, size, yaw})."""
    import math
    rec = {}
    for hn, (hb, nr) in cand.items():
        t = math.radians(float(hb["yaw"]))
        dx = float(inset["center"][0]) - float(hb["center"][0])
        dy = float(inset["center"][1]) - float(hb["center"][1])
        u, v = math.cos(t) * dx + math.sin(t) * dy, -math.sin(t) * dx + math.cos(t) * dy
        holds = abs(u) <= float(hb["size"][0]) / 2 and (through or abs(v) <= float(hb["size"][1]) / 2)
        d = math.radians(float(hb["yaw"]) - float(inset["yaw"]))
        sx, sy, sz = (float(x) for x in inset["size"])
        full = {"x_norm": abs(math.cos(d)) * sx + abs(math.sin(d)) * sy, "y_norm": abs(math.sin(d)) * sx + abs(math.cos(d)) * sy,
                "z_norm": sz}   # the inset's host-frame extent per axis (= niche_row's corner min / max span, unclipped)
        f = 1.0
        for ax in ("x_norm", "z_norm") + (() if through else ("y_norm",)):
            f *= ((nr[ax][1] - nr[ax][0]) * float(hb["size"]["xyz".index(ax[0])]) / full[ax]) if full[ax] > 0 else 0.0
        rec[hn] = {"holds_centre": bool(holds), "containment": round(f, 6)}
    held = [h for h in cand if rec[h]["holds_centre"]]
    return (max(held, key=lambda h: rec[h]["containment"]) if held else None), rec


def _current_rows(N: dict, moved: dict, sd) -> tuple[dict, list]:
    """CURRENT_RULE: N = folder rows {host: [row]}; moved = box_decision.seed_hosts(sd). -> ({host now: [row]}, unplaced
    rows). A placed row = the folder row's keys with inset / x_norm / z_norm (/ y_norm) from the current boxes + "current_boxes"
    (input row, the boxes used, re-ask records); an unplaced one = the folder row + host + why."""
    if not N:
        return {}, []
    from . import write as W
    pkl = Path(sd) / "objects.pkl"
    if not pkl.is_file():
        raise FileNotFoundError(f"{ENV}: {pkl} missing; niche rows are computed from the current boxes")
    ents = pickle.load(open(pkl, "rb"))
    cur = {e.get("object_type"): W.zup_box(e) for e in ents}
    reask = {e.get("object_type"): e["seed_edit_reask"] for e in ents if e.get("seed_edit_reask")}

    def now(n: str, path: tuple = ()) -> list:
        """Current names of input name n: itself, or what the seed made of it (a resize / refit keeps the name)."""
        if n not in moved or n in path:
            return [n] if n in cur else []
        out = []
        for t, _ in moved[n]["to"]:
            for x in ([t] if t == n and t in cur else [] if t == n else now(t, path + (n,))):
                if x not in out:
                    out.append(x)
        return out
    out, unplaced = {}, []
    for h, rows in N.items():
        hs = now(h)
        split = len(hs) > 1 or (h in moved and moved[h]["op"] == "seed_split")  # SPLIT_RULE applies
        for r in rows:
            # members(): a folded member's own input box; build_inputs MERGED_NICHE_RULE: a merged-away member's
            # recess = the row's own box (the member is no object any more, so it has no current box)
            own = r.get("box") if r.get("part") in ("casework", "merged_niche") else None
            ins = [r["inset"]] if own else now(r["inset"])
            through = "y_norm" not in r
            src = {"host": h, **{k: r[k] for k in ("inset", "x_norm", "z_norm", "y_norm") if k in r}}
            placed, no_owner = [], []
            for i in ins:  # inset-major: each host's rows keep the folder's inset order
                cand = {}
                ib = own or cur[i]  # the inset's box (a member row: its own input box; every other row: the current box)
                for hn in hs:
                    nr = niche_row(cur[hn], ib, depth=not through) if i != hn else None
                    if nr is not None:
                        cand[hn] = nr
                so = None
                if split and cand:  # one child of a split host (SPLIT_RULE)
                    owner, kids = _split_owner({hn: (cur[hn], nr) for hn, nr in cand.items()}, ib, through)
                    so = {"rule": SPLIT_RULE, "split_host": h, "inset": i, "children": kids, "owner": owner}
                    if owner is None:
                        no_owner.append(so)
                    cand = {owner: cand[owner]} if owner is not None else {}
                for hn, nr in cand.items():
                    out.setdefault(hn, []).append({**r, "inset": i, **nr, "current_boxes": {
                        "rule": CURRENT_RULE, "input_row": src, "host": hn, "host_box": cur[hn], "inset_box": ib,
                        "objects_pkl": str(pkl), "reask": {k: reask[k] for k in (hn, i) if k in reask},
                        "seed_ops": {k: moved[k]["op"] for k in (h, r["inset"]) if k in moved},
                        **({"split_owner": so} if so is not None else {})}})
                    placed.append(hn)
            if not placed:
                why = (f"host {h} not in the current objects ({moved[h]['op'] if h in moved else 'no seed edit'})" if not hs else
                       f"inset {r['inset']} not in the current objects ({moved[r['inset']]['op'] if r['inset'] in moved else 'no seed edit'})"
                       if not ins else
                       f"split host {h}: no child of {hs} holds the centre of {[o['inset'] for o in no_owner]} (SPLIT_RULE); "
                       f"overlapping children {sorted({c for o in no_owner for c in o['children']})} get no row" if no_owner else
                       f"current boxes of {hs} and {ins} do not overlap" + ("" if through else " (depth included)"))
                unplaced.append({**r, "host": h, "why": why, "hosts_now": hs, "insets_now": ins, "rule": CURRENT_RULE,
                                 **({"split_owner": no_owner} if no_owner else {})})
    return out, unplaced


def _glb_read(path: Path) -> tuple[dict, bytearray]:
    b = Path(path).read_bytes()
    magic, ver, total = struct.unpack("<4sII", b[:12])
    jl, jt = struct.unpack("<I4s", b[12:20])
    if magic != b"glTF" or ver != 2 or total != len(b) or jt != b"JSON":
        raise ValueError(f"{path}: not a glTF 2 binary (magic {magic!r}, version {ver}, length {total} / {len(b)}, chunk {jt!r})")
    J = json.loads(b[20:20 + jl])
    off = 20 + jl
    bl, bt = struct.unpack("<I4s", b[off:off + 8])
    if bt != b"BIN\0" or len(J.get("buffers", [])) != 1 or "uri" in J["buffers"][0]:
        raise ValueError(f"{path}: needs exactly one embedded BIN buffer")
    return J, bytearray(b[off + 8:off + 8 + J["buffers"][0]["byteLength"]])


def _glb_acc(J: dict, BIN: bytearray, i: int) -> np.ndarray:
    a = J["accessors"][i]
    if "sparse" in a or a.get("bufferView") is None or a["componentType"] not in _GLB_COMP:
        raise ValueError(f"accessor {i}: sparse / no bufferView / component {a.get('componentType')} not supported")
    bv = J["bufferViews"][a["bufferView"]]
    dt, nc = np.dtype(_GLB_COMP[a["componentType"]]), _GLB_NCOMP[a["type"]]
    if bv.get("byteStride", dt.itemsize * nc) != dt.itemsize * nc:
        raise ValueError(f"accessor {i}: interleaved bufferView not supported")
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(bytes(BIN), dtype=dt, count=a["count"] * nc, offset=off).reshape(a["count"], nc)


def _glb_instances(J: dict) -> list:
    """[(mesh index, 4x4 world matrix)] of the default scene (glTF node TRS / matrix, parents first)."""
    def local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        x, y, z, w = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M = np.eye(4)
        M[:3, :3] = R * np.asarray(nd.get("scale", [1.0, 1.0, 1.0]), float)
        M[:3, 3] = nd.get("translation", [0.0, 0.0, 0.0])
        return M
    out = []
    def walk(i, M):
        nd = J["nodes"][i]
        if "skin" in nd:
            raise ValueError(f"node {i}: skinned mesh not supported")
        Wm = M @ local(nd)
        if "mesh" in nd:
            out.append((nd["mesh"], Wm))
        for c in nd.get("children", []):
            walk(c, Wm)
    for i in J["scenes"][J.get("scene", 0)]["nodes"]:
        walk(i, np.eye(4))
    return out


def _glb_triangles(J: dict, BIN: bytearray) -> list:
    """[(mesh, prim, indices (T,3), [world positions (V,3) per instance])] for every triangle primitive."""
    inst = _glb_instances(J)
    out = []
    for mi, m in enumerate(J["meshes"]):
        mats = [Mw for k, Mw in inst if k == mi]
        for pi, pr in enumerate(m["primitives"]):
            if pr.get("mode", 4) != 4 or "indices" not in pr or "targets" in pr:
                raise ValueError(f"mesh {mi} primitive {pi}: only indexed triangles without morph targets are supported")
            V = _glb_acc(J, BIN, pr["attributes"]["POSITION"]).astype(float)
            Vh = np.c_[V, np.ones(len(V))]
            out.append((mi, pi, _glb_acc(J, BIN, pr["indices"]).reshape(-1, 3), [(Vh @ Mw.T)[:, :3] for Mw in mats]))
    return out


def _glb_aabb(tris: list, referenced: bool) -> np.ndarray:
    pts = [Vw[np.unique(F)] if referenced else Vw for _, _, F, Ws in tris for Vw in Ws if len(F)]
    P = np.concatenate(pts)
    return np.array([P.min(0), P.max(0)])


def cut_glb(src: Path, dst: Path, rects: list) -> dict:
    """Remove every triangle whose extent in the asset's box-normalized frame overlaps one of rects = [(x_norm [a, b],
    z_norm [c, d])] (open intervals; x = glTF X = box width, z = glTF Y = height, through all depth). Writes dst (may be src).
    A rect with a third interval (g [e, f], glTF Z normalized = box depth; build_inputs EMBED_RULE rows) is cut only
    there instead of through all depth.
    The frame is the AABB of the kept triangles (what the box fit will use): repeated until no kept triangle overlaps.
    Raises when unreferenced vertices widen the AABB (fit ambiguous) or a primitive would be emptied."""
    J, BIN = _glb_read(src)
    tris = _glb_triangles(J, BIN)
    box0 = _glb_aabb(tris, referenced=False)
    if not np.array_equal(box0, _glb_aabb(tris, referenced=True)):
        raise ValueError(f"{src}: unreferenced vertices widen the AABB; the box fit is ambiguous")
    drops = [np.zeros(len(F), bool) for _, _, F, _ in tris]
    box, rounds = box0, 0
    while True:
        rounds += 1
        c, size = box.mean(0), np.maximum(box[1] - box[0], 1e-12)
        grew = False
        for k, (mi, pi, F, Ws) in enumerate(tris):
            for Vw in Ws:
                Xn, Zn = (Vw[:, 0] - c[0]) / size[0], (Vw[:, 1] - c[1]) / size[1]
                tx, tz = Xn[F], Zn[F]
                for r in rects:
                    (x0, x1), (z0, z1) = r[0], r[1]
                    hit = (tx.min(1) < x1) & (tx.max(1) > x0) & (tz.min(1) < z1) & (tz.max(1) > z0)
                    if len(r) > 2:  # depth-limited niche (EMBED_RULE)
                        tg = ((Vw[:, 2] - c[2]) / size[2])[F]
                        hit &= (tg.min(1) < r[2][1]) & (tg.max(1) > r[2][0])
                    grew |= bool((hit & ~drops[k]).any())
                    drops[k] |= hit
            if drops[k].all():
                raise ValueError(f"{src}: mesh {mi} primitive {pi} would lose every triangle (the rectangles cover the asset)")
        box = _glb_aabb([(mi, pi, F[~d], Ws) for (mi, pi, F, Ws), d in zip(tris, drops)], referenced=True)
        if not grew:
            break
    new = {(mi, pi): F[~d] for (mi, pi, F, _), d in zip(tris, drops) if d.any()}
    rec = {"triangles_before": int(sum(len(F) for _, _, F, _ in tris)), "triangles_removed": int(sum(d.sum() for d in drops)),
           "rounds": rounds, "aabb_before": box0.tolist(), "aabb_after": box.tolist(),
           "aabb_change_asset_units": (box - box0).tolist(), "rects": [list(map(list, r)) for r in rects]}
    for (mi, pi), F in sorted(new.items()):
        pr = J["meshes"][mi]["primitives"][pi]
        old = J["accessors"][pr["indices"]]
        data = F.astype(_GLB_COMP[old["componentType"]]).tobytes()
        BIN += b"\0" * (-len(BIN) % 4)
        J["bufferViews"].append({"buffer": 0, "byteOffset": len(BIN), "byteLength": len(data), "target": 34963})
        BIN += data
        J["accessors"].append({"bufferView": len(J["bufferViews"]) - 1, "componentType": old["componentType"], "count": int(F.size),
                               "type": "SCALAR", "min": [int(F.min())], "max": [int(F.max())]})
        pr["indices"] = len(J["accessors"]) - 1
    J["buffers"][0]["byteLength"] = len(BIN)
    js = json.dumps(J, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    BIN += b"\0" * (-len(BIN) % 4)
    blob = (struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(BIN)) + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(BIN), b"BIN\0") + bytes(BIN))
    md5_before = _md5(src)
    tmp = Path(dst).with_name(Path(dst).name + ".niche_tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, dst)
    J2, BIN2 = _glb_read(dst)
    if not np.array_equal(_glb_aabb(_glb_triangles(J2, BIN2), referenced=True), box):
        raise ValueError(f"{dst}: re-read AABB differs")
    rec.update(triangles_after=rec["triangles_before"] - rec["triangles_removed"], md5_before=md5_before, md5_after=_md5(dst))
    return rec


def cut_niches(assets_dir, scene_data_dir=None) -> dict:
    """export_room.py hook, right after pack_assets.pack: cut each host asset of the folder's wall_niches.json in the pack
    (assets_dir/glb, re-copied from reconstruct on every export) and write assets_dir/niche_cut.json. -> {host: cut glb path};
    {} without the file. A host with no packed single-object static glb is NOT cut: printed and recorded, never silent.
    scene_data_dir (export_room passes the scan's) -> rows on the current boxes, following the host through the seed edits
    (niches(scene_data_dir)); each row carries "current_boxes" (input row -> current host), unplaced rows are printed and recorded."""
    N, unplaced = _niches(scene_data_dir)
    for u in unplaced:  # never silent (CURRENT_RULE)
        print(f"  ! {ENV}: niche row {u['host']} <- {u['inset']} not cut: {u['why']}", flush=True)
    if not N and not unplaced:
        return {}
    assets_dir = Path(assets_dir)
    by_prim = {}
    for a in json.loads((assets_dir / "manifest.json").read_text())["assets"]:
        for t in (a.get("represents_prims") or [a.get("maps_to_prim")]):
            by_prim[t] = a
    out, rec = {}, {"rule": "seed_edit/rgbd_scene.cut_glb on the packed asset; rows = the input folder's " + NICHE_FILE,
                    "input": str(folder() / NICHE_FILE), "input_md5": _md5(folder() / NICHE_FILE), "hosts": {}}
    if scene_data_dir is not None:
        rec["current_boxes"] = {"rule": CURRENT_RULE, "scene_data": str(scene_data_dir), "unplaced": unplaced}
    for host, rows in sorted(N.items()):
        a = by_prim.get(host)
        # a procedural host is not cut: its openings are in its coder brief (generate.py _host_openings_brief); recorded
        why = ("no packed asset maps to it" if a is None else
               f"asset {a['object']} represents {a.get('represents_prims')}" if a.get("represents_prims") or a["object"] != host else
               "procedural asset (object.py is the source; its openings are in the coder brief, generate.py)"
               if a.get("source") == "procedural" else None)
        if why:
            print(f"  ! {ENV}: niche host {host} not cut: {why}; the inset(s) {[r['inset'] for r in rows]} overlap it", flush=True)
            rec["hosts"][host] = {"applied": False, "why": why, "rows": rows}
            continue
        p = assets_dir / a["glb"]
        # a row with y_norm (build_inputs EMBED_RULE; box local +y = build_room.box_frame ddir) is cut only over that depth:
        # Room.py maps asset Blender Y onto ddir and the glTF importer sets Blender Y = -glTF Z, so glTF Z range = -y_norm
        st = cut_glb(p, p, [(r["x_norm"], r["z_norm"]) if "y_norm" not in r else
                            (r["x_norm"], r["z_norm"], [-r["y_norm"][1], -r["y_norm"][0]]) for r in rows])
        print(f"  niche host {host}: {st['triangles_removed']}/{st['triangles_before']} triangles cut for "
              f"{[r['inset'] for r in rows]}", flush=True)
        rec["hosts"][host] = {"applied": True, "glb": str(p), **st, "rows": rows}
        out[host] = p
    (assets_dir / "niche_cut.json").write_text(json.dumps(rec, indent=1))
    return out


# Two routing-time readers keep the niche / static-opening decisions on every route:
#  - a wall_niches.json host keeps its own route. A procedural host gets its openings in the
#    coder brief (generate.py _host_openings_brief + the housed objects' brief / completeness-check context), so the coder builds
#    the cut-out and its own colliders around it (a triangle cut would not change the coder's <name>.physics.json convex colliders,
#    so the inset would stay filled in sim); a TRELLIS host keeps cut_niches (it cuts a packed single static glb only).
#  - an openings_static.json hole gets the judge's fixed-glazing answer in the openings coder brief: the static_block above names
#    its parts *frame* (collision) but a part carrying glTF articulation_type would still move in the sim export, and the image
#    model's reference of a glass partition can show a hinged panel with a handle.
# Routes are only procedural / trellis (classify_complexity ROUTE_SCHEMA), so no route is changed here.
def niche_host_route(name: str, decision: dict, scene_data_dir=None) -> dict:
    """classify_complexity.classify_for_scan hook: unchanged route; a procedural wall_niches.json host (rows on the current boxes
    with scene_data_dir, niches()) is recorded as carrying its openings in the coder brief."""
    if decision.get("route") != "procedural" or name not in niches(scene_data_dir):
        return decision
    return {**decision, "rgbd_niche_opening": f"{ENV} {NICHE_FILE} host on the procedural route: its openings are in the coder "
                                              "brief (generate.py), no triangle cut"}


def opening_hint(job_name: str) -> str:
    """generate.py build_prompt hook (door / window jobs, named like Wall2_Window_2): the judge's answer for a hole listed in
    openings_static.json; "" for every other opening."""
    for name, rec in sorted(static_openings().items()):
        if rec.get("hole") == job_name:
            return ("\n\nCAPTURE PHOTOS OVERRIDE (judged from the real capture frames, "
                    f"{rec.get('judge')}: {rec.get('why', '').strip()}): {name} does NOT open. Build EVERY part STATIC: "
                    "no joint and no articulation_type on any part, and no open-state pose. Where the reference image "
                    "shows a handle, hinge or a moving panel, keep it only as a static part.\n")
    return ""


def text(kind: str, body: str) -> str:
    for old, new in TEXT_EDITS[kind]:
        if old not in body:
            print(f"  ! {ENV}: {kind} text not found, left as is: {old[:70]!r}", flush=True)
        body = body.replace(old, new)
    return body
