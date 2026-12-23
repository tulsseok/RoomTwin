#!/usr/bin/env python3
# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""mujoco_scene.py — the authored room as an MJCF a physics engine can actually step.

    python -m litereality_agent.room_ops.export.mujoco_scene --room <room dir> [--out <dir>]

`Room.glb` is a picture of a room: one file, every object baked into it, no notion of what is
furniture and what is wall, no mass, no joints. MuJoCo needs the opposite — a scene of BODIES, each
with its own collision geometry, its own mass, and a joint (or deliberately none) saying how it may
move. This turns one into the other, and the information to do it already exists across three
files that nothing had yet read together:

    Room.py `SHELL`          walls, openings, floor/ceiling heights — exact metric structure
    room_layout.json         every object's pose, category, and `rests_on` / `attached_to`
    Room.glb                 the geometry, per named handle
    Object/<name>.glb        per-object `extras` — the articulation the room glb drops

Four kinds of body, decided from that data rather than by guessing at names:

``structure``   walls, floor and ceiling become static BOXES built from the SHELL numbers, not from
                the mesh. A box is exact here (a wall IS a box), collides perfectly, and costs one
                geom instead of a few thousand triangles. Openings are subtracted, so a wall with a
                door in it becomes jamb / jamb / lintel and the door has somewhere to swing.
``articulated`` a door or window: the frame is static, and each part carrying `articulation_type`
                in its glTF extras becomes its own body on a hinge or slide, with the axis and
                limits the object's build recipe recorded.
``free``        anything that `rests_on` something — furniture and every authored prop. A free
                joint, mesh geometry, and mass from its own volume. These are the things that can
                be pushed, knocked over, and picked up.
``attached``    anything `attached_to` a wall or ceiling — sockets, trunking, skirting, shelves,
                the radiator. Static geometry. A socket is not a rigid body that can fall off.

COLLISION IS NOT THE VISUAL MESH. MuJoCo collides a mesh as its CONVEX HULL, and the hull of a
table is a solid block — chairs tucked under it would be launched on the first step, and a shelf
would be a filled cupboard. So every concave body is decomposed into convex parts (CoACD) and the
parts are the colliders, while the original mesh is kept as a visual-only geom. Convex bodies skip
the decomposition and use the mesh directly.

The support relations the authoring pass recorded are what make the result start at REST rather
than settling: an object whose `rests_on` surface is already under it does not fall, and one that
was authored floating would. That is checked and reported rather than silently corrected — a scene
that needs 200 steps to stop twitching is telling you something true about the room.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from . import sim_assets

STRUCTURE = {"wall", "floor", "ceiling"}
# Things HUNG on a wall rather than built into it. A socket is part of the building; a picture is
# an object someone put there on a nail, and in a room that is being shaken hard enough to move the
# furniture, the pictures are among the first things to come down. Welding them permanently makes
# the room less true, not more.
# Only what hangs on a HOOK. A whiteboard, a pinboard and a sign are screwed through into the
# wall and a room shaking hard enough to drop them has bigger problems; a socket is part of the
# building's wiring. Those stay fixed. A picture, a mirror, a clock hangs on one nail.
HANGING = {"framed_photo", "picture", "painting", "artwork", "photo", "poster", "mirror",
           "clock", "certificate", "frame"}
# Newtons of pull a hanging survives before its fixing lets go. A picture hook is rated around
# 5 kg (~50 N) and the ones in a scanned room are rarely new, so this is deliberately modest.
HANGING_HOLD_N = 22.0

# Mounted on the CEILING. `is_wall_hung` asks about walls and nothing else, so in a room with no
# declarations at all every downlight and smoke detector became a free body and rained onto the
# floor — twelve of them in one kitchen, a 2.96 m drop each. A luminaire at ceiling height is
# fixed to the ceiling for the same reason a socket is fixed to its wall.
CEILING_MOUNTED = {"ceiling_light", "downlight", "spotlight", "light", "luminaire", "pendant",
                   "chandelier", "smoke_detector", "detector", "alarm", "sprinkler", "vent",
                   "extractor", "fan", "speaker", "projector", "ceiling_rose", "diffuser"}
CEILING_GAP = 0.30       # m below the ceiling and still counted as mounted on it

# BUILDING FABRIC. These are not objects in a room, they are part of its surfaces: a skirting board
# is nailed to the wall it runs along and a length of trunking is screwed to it. Left free, a 3 m
# skirting board slides across the floor like a plank.
FABRIC = {"skirting", "trunking", "conduit", "rail", "cornice", "coving", "dado", "architrave",
          "socket", "switch", "data_socket", "power_socket", "radiator", "pipe", "boxing",
          "shelf_standard", "curtain_rail", "picture_rail", "beam"}
# FURNITURE THAT STANDS ON THE FLOOR AND STAYS THERE. A room's tables, worktops, counters and
# cabinets are scenery: nobody pushes a desk across an office, and a simulator that lets them is
# not more realistic, it is less. Left free they are also the multiplier on every other error in
# the room — a cabinet ejected by a 5 mm authored overlap takes everything standing on it with it.
#
# The trigger is a real gap rather than a preference. `rests_on` is written by `group_fixture`, so
# only the fixtures and props the AUTHOR added ever carry it; the furniture that came from the scan
# is placed from the manifest and has neither `rests_on` nor `attached_to`. Office-Elliott's Table0
# is 27.8 kg on a free joint for exactly that reason, while Table1 — the same kind of desk — is
# static only by accident, because it happens to have a lift top and anything with a moving part
# was already being pinned.
#
# CHAIRS AND STOOLS ARE DELIBERATELY NOT HERE. A chair is the one piece of furniture a room really
# does move, it is what a robot has to get around, and freezing them would take the most useful
# obstacle in the scene out of the physics.
SCENERY = {"table", "desk", "worktop", "countertop", "counter", "bench", "storage", "cabinet",
           "cupboard", "wardrobe", "sideboard", "dresser", "shelving", "bookcase", "sink",
           "oven", "stove", "hob", "dishwasher", "refrigerator", "freezer", "washer", "dryer",
           "bed", "sofa", "settee", "couch", "piano", "reception_desk"}
# ...and only when it is actually standing on the floor. A "table" whose underside is a metre up is
# a wall-mounted shelf that happens to be named one, and that is a different thing.
SCENERY_FLOOR_GAP = 0.08

# TRIM IS PART OF THE BUILDING, NOT AN OBJECT IN IT. Skirting, trunking and coving are nailed to
# the fabric and run the length of a room, geometrically INSIDE the walls they trim. They can never
# be free bodies, and unlike SCENERY that is true at any height — trunking sits at 0.95 m.
#
# This is a set rather than an inference because the inference cannot reach them. `hung` is only
# consulted when an object has neither `attached_to` nor `rests_on`, so a single authored
# `rests_on: Floor0` is enough to make one free with no further test — and skirting genuinely does
# sit on the floor, so the claim is not even wrong. Office-Elliott authored under a short step
# budget produced exactly that: `Skirting0`, 86 kg of trim ringing the room, emitted as a free body
# 40 mm inside the door lining. MuJoCo read the overlap as stored energy and threw it 158 mm, and
# the scene failed the stability gate on that one body alone. The fully authored room escaped it
# only because the author got far enough to write `attached_to: Room_Shell` — which is to say the
# room was one interrupted session away from being unusable, with nothing to warn anyone.
TRIM = {"skirting", "baseboard", "trunking", "coving", "cornice", "architrave", "dado",
        "beading", "moulding", "molding", "threshold", "picture_rail", "chair_rail"}

# Materials whose NAME says they are see-through. glTF carries the pane as an ordinary opaque
# texture — Blender's transmission does not survive the export — so a window arrives as a solid
# painted panel and the room has no daylight in it. The name is the only surviving evidence that
# it was glass, and the authoring pass names its materials deliberately (`Glazing`, `Glass_Centre`).
# `pane` also matches `panel`, and a recessed LED ceiling PANEL is not glazing: keying glassiness
# on the node name turned all four of Elliott's luminaires 22% transparent and the ceiling started
# showing the void above it. The lookahead is the whole fix — every other token is unambiguous.
GLASSY_RE = re.compile(r"glaz|glass|pane(?!l)|window_gl|sash", re.I)
GLASS_ALPHA = 0.22
OPENING = {"door", "window", "opening"}

# kg per cubic metre of the object's BOUNDING BOX — not of its mesh. A real object is mostly air:
# a chair is four thin legs and a thin seat, so its mesh volume is a few litres and material
# density gave it 1.5 kg. Everything then behaved like cardboard, and the contact solver threw the
# lightest bodies across the room — Kitchen's chair reached 175 m. Occupancy density is what makes
# a chair weigh what a chair weighs, and mass is the single biggest lever on whether a scene is
# stable, because a heavy body absorbs the contact noise that launches a light one.
# Calibrated against what the things actually weigh: a stacking chair is ~5 kg in a 0.4 m^3 box,
# a meeting table ~50 kg in 2.7 m^3. The first pass used 45 and 70 and produced 23 kg chairs and
# 186 kg tables — furniture that a 2 m/s^2 shake cannot move, which is exactly what it looked like.
DENSITY = {
    "default": 45.0,
    "chair": 14.0, "stool": 14.0, "table": 20.0, "desk": 22.0,
    "storage": 55.0, "cabinet": 55.0, "wardrobe": 50.0, "shelf": 45.0,
    "bed": 35.0, "sofa": 30.0, "refrigerator": 110.0, "radiator": 160.0,
    "television": 90.0, "monitor": 110.0, "laptop": 300.0, "keyboard": 250.0,
    "mug": 250.0, "lidded_mug": 250.0, "travel_cup": 200.0, "vacuum_flask": 300.0,
    "glass_bottle": 450.0, "coffee_press": 300.0, "rug": 60.0,
    "papers": 400.0, "notebook": 400.0, "cardboard_box": 60.0, "storage_box": 60.0,
    "backpack": 90.0, "jacket": 40.0, "cable": 300.0, "keys": 800.0,
}
MIN_BODY_MASS = 0.15     # kg — below this MuJoCo throws anything it touches

# ── per-object PHYSICAL PROPERTIES judged by the VLM (RoomTwin change) ──
# The VLM already looks at every asset while it is made, so it also judges the object's physical identity; the
# values are written straight into the MJCF.
# Writer: the stage-2 classify call -> <scene>/scene_init/.../routing/<scan>/physical_props.json. Reader: THIS
# exporter (export -> _physical_props, _checked_props). "VLM proposes, code checks": every value is checked
# against a class range computed from the PLACED box; out of range -> clamped and marked "clamped, estimated"; a
# value with no answer -> the table value, marked "estimated (no answer)"; an in-range answer is used and marked
# "vlm" ("vlm, estimated" when the VLM said low confidence). No file -> nothing changes.
# Ranges are stated estimates:
#   rigid mass     = placed-box volume x [0.25, 4] x DENSITY[class] (the class = last word of the category that
#     is a DENSITY key; none -> [5, 1200] kg/m^3 = foam-like .. solid wood/plastic occupancy)
#   soft_volume    = volume x [3, 300] kg/m^3 (pillow 0.5-1 kg in ~0.04 m^3 = 12-25), Young 3e2-5e4 Pa
#   soft_cloth     = area of the two largest box sides x [0.08, 1.5] kg/m^2, Young 1e4-5e6 Pa, fabric thickness
#     0.3-10 mm
#   friction       = [0.1, 1.5]
# COLLISION THICKNESS IS NOT THE FABRIC THICKNESS: on a test bed the throw passed 0.23 m through the bed with
# its real 1.5 mm; radius 8 mm + margin 5 mm left 0 vertices under the bed. So every soft item collides with
# SOFT_RADIUS_M + SOFT_MARGIN_M whatever thickness the VLM gave; the VLM thickness only sets the cloth's bending
# stiffness.
FRICTION_RANGE = (0.1, 1.5)
RIGID_CLASS_FACTOR = (0.25, 4.0)
RIGID_DENSITY_RANGE = (5.0, 1200.0)
SOFT_VOLUME_DENSITY = (3.0, 300.0)
SOFT_CLOTH_AREAL = (0.08, 1.5)
SOFT_YOUNG = {"soft_volume": (3.0e2, 5.0e4), "soft_cloth": (1.0e4, 5.0e6)}
SOFT_YOUNG_DEFAULT = {"soft_volume": 2000.0, "soft_cloth": 1.0e5}   # values that settled stably on a test bed
CLOTH_THICKNESS = (3.0e-4, 1.0e-2)
SOFT_RADIUS_M = 0.008
SOFT_MARGIN_M = 0.005
SOFT_POISSON = 0.3
SOFT_DAMPING = {"soft_volume": 0.05, "soft_cloth": 0.01}             # values that settled stably on a test bed
SOFT_FACES = (1200, 1000, 1400, 2000, 800)   # decimation targets tried in order until the proxy stays closed
# The stiffness-proportional damping SOFT_DAMPING x the tet stiffness against a tiny mass per node (1.43 kg /
# 602 nodes = 2.4 g) makes MuJoCo's flex solve ill-conditioned ("Flex stiffness is too ill-conditioned ... M+K
# solve ran out of iterations", "Inertia matrix too close to singular"). Damping 0, mass x10 or a lower Young
# modulus removes the warnings; better tets do NOT help; fewer nodes (same mass, young, damping) do. So the
# item's material values stay; its proxy is coarsened until the flex alone is well-conditioned
# (_soft_conditioned), down to SOFT_FACES_COARSER[-1]; none -> rigid, reason in soft_fallback_rigid.
# SOFT_FACES_COARSER and SOFT_CHECK_STEPS are [arbitrary] values chosen after seeing one development room
# (POST-HOC).
SOFT_FACES_COARSER = (800, 600, 400, 300, 200)
SOFT_CHECK_STEPS = 300     # 0.6 s: a 2 cm drop onto a plane and its first deformation
LOADCHECK_STEPS = 25       # [arbitrary]: steps of the export load check when the room has soft items
TIMESTEP = 0.002           # the room's MuJoCo timestep (option element below; the soft check uses the same one)
PHYSICAL_PROPS = "physical_props.json"

# ── mass = code ──
# An agent is good at naming a material and bad at arithmetic, so agent = material identity, code = density x
# volume. The VLM answers CLOSED words only: phys_kind, phys_material_class (a MATERIALS key) and phys_build
# (BUILDS); code computes the mass from the object's OWN generated mesh as placed in the room (not the box):
#   solid               mass = mesh volume x density(material)
#   open_frame          mass = half the mesh area x wall thickness(material) x density   (a chair = its legs +
#     seat skin, not its box)
#   hollow_shell        mass = outer (convex-hull) skin area x wall thickness(material) x density   (cabinet,
#     wardrobe, box)
#   machine             mass = steel skin (hull area x STEEL t x 7850) + hull volume x MACHINE_FILL  (fridge,
#     washer, AC)
#   soft_volume         mass = mesh volume x density(material)       (pillow: foam_fill)
#   soft_cloth          mass = half the mesh surface area x CLOTH_AREAL (one side of the sheet)
# Mesh volume (mesh_volume): watertight -> exact; else voxel fill of the surface (pitch = largest extent /
# VOX_N, >= 5 mm); voxel failure / larger than the hull -> convex hull (an UPPER bound, marked). Friction from
# the material class.
# Densities = handbook values of the materials (wood 500-800, particle board 600-800, steel 7850, aluminium
# 2700, ABS 1050, glass 2500, stone / ceramic ~2400 kg/m^3); "electronics", "upholstered", MACHINE_FILL, the
# wall thicknesses and the friction values are STATED ESTIMATES (arbitrary). The box-based range check
# (_checked_props) stays as code's sanity bound (clamped -> marked). A stored answer without a class (free
# material words + a kg number) gets its class from the words (MATERIAL_WORDS, marked "class from words"); its
# kg is kept only as a comparison value (vlm_mass_kg), never as the mass.
MATERIALS = {   # class: (density kg/m^3, wall thickness m for hollow_shell, friction)
    "solid_wood": (650.0, 0.018, 0.5), "engineered_wood": (700.0, 0.018, 0.5), "steel": (7850.0, 0.0008, 0.4),
    "aluminium": (2700.0, 0.0015, 0.4), "plastic": (1050.0, 0.003, 0.5), "glass": (2500.0, 0.005, 0.3),
    "stone_ceramic": (2400.0, 0.02, 0.6), "electronics": (400.0, 0.003, 0.5), "upholstered": (60.0, 0.05, 0.8),
    "foam_fill": (25.0, 0.02, 0.8), "fabric": (300.0, 0.002, 0.7), "paper_cardboard": (700.0, 0.004, 0.5),
    "rubber": (1200.0, 0.005, 0.9),
}
BUILDS = ("solid", "hollow_shell", "open_frame", "machine")
MACHINE_FILL = 60.0      # kg/m^3 of hull volume: motor / compressor / drum / counterweight (stated estimate)
CLOTH_AREAL = 0.30       # kg/m^2 of one side of a cloth (a woven blanket 0.2-0.5; stated estimate)
VOX_N = 64
VOX_SAMPLES = 400000   # surface samples of the voxel fill (bounded memory)
VOX_CLOSE = 2          # [arbitrary] voxels of the hole-sealing closing
MATERIAL_WORDS = (       # first match wins (free-text answers only)
    ("upholstered", ("upholster", "foam padding", "foam cushion", "mattress")), ("foam_fill", ("fiber fill", "fibre fill",
    "polyester fill", "down", "filling")), ("fabric", ("fabric", "cotton", "woven", "cloth", "wool", "linen")),
    ("paper_cardboard", ("paper", "cardboard")), ("glass", ("glass",)), ("electronics", ("electronic", "screen", "display",
    "monitor", "chassis", "keycap")), ("engineered_wood", ("particle", "laminate", "engineered", "mdf", "composite", "board")),
    ("solid_wood", ("wood",)), ("aluminium", ("alumin",)), ("steel", ("steel", "metal", "iron", "brass")),
    ("plastic", ("plastic", "abs", "resin", "polymer")), ("stone_ceramic", ("stone", "ceramic", "marble", "granite")),
    ("rubber", ("rubber",)),
)


# code check of a soft answer (one owner of the check; layout/graph.py soft_kind / attach_phys_kinds import it)
CLOTH_MAX_MEAN_T_M = 0.06   # [arbitrary] a cloth's mesh mean thickness (2 x volume / area) above this is not a sheet
SOFT_VOLUME_MAX_SIDE_M = 1.2   # [arbitrary] a soft filled body (pillow, cushion, pouf) larger than this on its longest side
PHYS_KINDS = ("rigid", "soft_cloth", "soft_volume")


def soft_shape_check(kind: str, size, mesh_vol: dict | None = None) -> tuple[bool, str]:
    """Code check of a soft answer against shape. soft_cloth: the mesh is a sheet (mean thickness 2V/A <= CLOTH_MAX_MEAN_T_M;
    without a mesh: the box's smallest side <= 2 x that, a draped cloth's box also holds its fall). soft_volume: longest side
    <= SOFT_VOLUME_MAX_SIDE_M. -> (ok, why)."""
    sz = sorted(float(v) for v in list(size)[:3])
    if kind == "soft_cloth":
        if mesh_vol and mesh_vol.get("area_m2"):
            t = 2.0 * float(mesh_vol["volume_m3"]) / max(float(mesh_vol["area_m2"]), 1e-9)
            return (t <= CLOTH_MAX_MEAN_T_M, f"mesh mean thickness {t:.3f} m (cloth <= {CLOTH_MAX_MEAN_T_M} m)")
        return True, f"no mesh: not checked (box smallest side {sz[0]:.2f} m; a draped cloth's box also holds its fall)"
    if kind == "soft_volume":
        return (sz[2] <= SOFT_VOLUME_MAX_SIDE_M, f"longest side {sz[2]:.2f} m (soft body <= {SOFT_VOLUME_MAX_SIDE_M} m)")
    return True, "rigid"

def material_class(ans: dict) -> tuple[str | None, str]:
    """(MATERIALS key, source): the VLM's closed class when valid, else the first MATERIAL_WORDS match of its free words."""
    c = str(ans.get("material_class") or "").strip().lower()
    if c in MATERIALS:
        return c, "vlm class"
    words = str(ans.get("material") or "").lower()
    for key, keys in MATERIAL_WORDS:
        if any(k in words for k in keys):
            return key, "class from words (no closed class answered)"
    return None, "no class"


def mesh_volume(mesh) -> dict:
    """{"volume_m3", "method", "hull_volume_m3", "hull_area_m2", "area_m2"} of the placed generated mesh."""
    import trimesh  # noqa: PLC0415 — MuJoCo venv
    m = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=True)
    hull = m.convex_hull
    out = {"hull_volume_m3": float(hull.volume), "hull_area_m2": float(hull.area), "area_m2": float(m.area)}
    if m.is_watertight and float(m.volume) > 0:
        return {**out, "volume_m3": float(m.volume), "method": "watertight mesh"}
    try:
        # bounded memory (trimesh.voxelized subdivides a large mesh until its edges < pitch and can run
        # out of memory): surface samples -> occupancy grid (<= VOX_N per axis + pad) -> 1-voxel closing
        # -> hole fill
        from scipy import ndimage  # noqa: PLC0415
        pitch = max(float(np.max(m.extents)) / VOX_N, 0.005)
        n = int(min(VOX_SAMPLES, max(20000, 2.0 * float(m.area) / pitch ** 2)))
        pts = np.asarray(m.sample(n), float)
        lo = m.bounds[0] - pitch
        shape = tuple(int(x) for x in np.ceil((m.bounds[1] - lo) / pitch) + 2)
        occ = np.zeros(shape, bool)
        ix = np.clip(((pts - lo) / pitch).astype(int), 0, np.array(shape) - 1)
        occ[ix[:, 0], ix[:, 1], ix[:, 2]] = True
        # closing by VOX_CLOSE voxels seals mesh holes up to ~2 x VOX_CLOSE voxels so the inside can be
        # filled (a generated TRELLIS mesh is rarely closed: with 1 voxel some beds / sofas filled only
        # their skin); erosion by the same number gives the skin back its place (closing = dilate then
        # erode)
        occ = ndimage.binary_dilation(occ, iterations=VOX_CLOSE)
        occ = ndimage.binary_fill_holes(occ)
        occ = ndimage.binary_erosion(occ, iterations=VOX_CLOSE)
        v = float(occ.sum()) * pitch ** 3
        if 0 < v <= 1.05 * out["hull_volume_m3"]:
            return {**out, "volume_m3": v, "method": f"voxel fill of surface samples (not watertight, pitch {pitch:.3f} m)"}
    except Exception:                                   # noqa: BLE001 — falls back to the hull, said in the method
        pass
    return {**out, "volume_m3": out["hull_volume_m3"], "method": "convex hull (fallback, upper bound)"}


def mesh_mass(kind: str, cls: str | None, build: str | None, vol: dict) -> tuple[float | None, str]:
    """Code mass (kg) of one object from its material class, build answer and mesh_volume record; (None, why) = cannot."""
    if kind == "soft_cloth":
        return CLOTH_AREAL * vol["area_m2"] / 2.0, f"cloth: {CLOTH_AREAL} kg/m^2 x half the mesh area"
    if cls is None:
        return None, "no material class"
    rho, t, _mu = MATERIALS[cls]
    if build == "machine":
        st = MATERIALS["steel"]
        return (vol["hull_area_m2"] * st[1] * st[0] + vol["hull_volume_m3"] * MACHINE_FILL,
                f"machine: steel skin {st[1]} m x hull area + {MACHINE_FILL} kg/m^3 x hull volume")
    if build == "hollow_shell":
        return vol["hull_area_m2"] * t * rho, f"hollow shell: hull area x {t} m x {rho:g} kg/m^3 ({cls})"
    if build == "open_frame":
        # thin legs / tubes / a moulded seat = the material of its skin: half the mesh surface (one side) x wall t; a voxel
        # volume counts every thin part at least one voxel (1-3 cm) thick (a chair came out at 22 kg)
        return vol["area_m2"] / 2.0 * t * rho, f"open frame: half the mesh area x {t} m x {rho:g} kg/m^3 ({cls})"
    return vol["volume_m3"] * rho, f"{build or 'solid'}: mesh volume ({vol['method']}) x {rho:g} kg/m^3 ({cls})"


def _physical_props(room: Path, explicit: Path | None = None) -> tuple[dict, str | None]:
    """{object name: entry} from the stage-2 file of this room's scene (or `explicit`), and the path read; ({}, None) if none."""
    cands = [Path(explicit)] if explicit else []
    si = None
    for anc in list(Path(room).resolve().parents)[:5]:   # <scene>/<stage>/room or <scene>/scene_init/scene_stage/room_init/room
        if anc.name == "scene_init":
            si = anc
            break
        if (anc / "scene_init").is_dir():
            si = anc / "scene_init"
            break
    if not explicit and si is not None:
        cands = sorted(si.glob(f"*/*/routing/*/{PHYSICAL_PROPS}")) or sorted(si.rglob(PHYSICAL_PROPS))
    for c in cands:
        try:
            data = json.loads(Path(c).read_text(encoding="utf-8"))
            return dict(data.get("objects") or {}), str(c)
        except Exception:                                   # noqa: BLE001 — unreadable = absent, said in the report
            continue
    return {}, None


_PREPOSITIONS = {"with", "on", "of", "beside", "beneath", "under", "in", "behind", "next", "near", "and"}


def _class_density(category: str) -> tuple[str, float] | None:
    """(key, kg/m^3) of the category's HEAD NOUN when it is a DENSITY key, else None. The head noun = the last word before
    any prepositional tail ("black computer tower with illuminated fans" -> tower; "green bed blanket" -> blanket, not a
    key -> None, so "bed" never classes a blanket); a two-word key ("glass_bottle") is tried first."""
    words = re.findall(r"[a-z]+", (category or "").lower().replace("_", " "))
    for i, w in enumerate(words):
        if i and w in _PREPOSITIONS:
            words = words[:i]
            break
    if not words:
        return None
    for key in ("_".join(words[-2:]), words[-1]):
        if key in DENSITY and key != "default":
            return key, DENSITY[key]
    return None


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _checked_props(entry: dict | None, size, fallback_category: str = "", mesh=None) -> dict | None:
    """Code check of one VLM answer against the PLACED box `size` (m). Returns the values the MJCF uses + per-value flags.
    With the placed generated `mesh`, the mass is CODE's (mesh_mass: material class x mesh volume / shell), checked
    against the same box range; the VLM's own kg (older answers) is kept as vlm_mass_kg only. The soft kind (the
    VLM's answer, one owner) is checked against the mesh shape by layout/graph.soft_shape_check."""
    if not entry:
        return None
    ans = dict(entry.get("answer") or {})
    category = entry.get("category") or fallback_category
    box = np.maximum(np.asarray(size, dtype=float).reshape(-1)[:3], 1e-3)
    vol = float(np.prod(box))
    kind = str(ans.get("kind") or "rigid").strip().lower()
    if kind not in ("rigid", "soft_cloth", "soft_volume"):
        kind = "rigid"
    conf = str(ans.get("confidence") or "").strip().lower() or None
    flags: dict[str, str] = {}
    mv = None
    if mesh is not None:
        try:
            mv = mesh_volume(mesh)
        except Exception as exc:                        # noqa: BLE001 — no mesh volume = the box path below, said
            flags["mesh_volume"] = f"failed: {type(exc).__name__}: {exc}"[:200]
    if mv is not None and kind != "rigid":
        ok, why = soft_shape_check(kind, box, mv)
        if not ok:
            flags["kind"] = f"soft answer {kind!r} kept rigid, estimated: {why}"
            kind = "rigid"
    cls, cls_src = material_class(ans)
    build = str(ans.get("build") or "").strip().lower() or None
    build = build if build in BUILDS else None
    if mv is None:
        code_mass, mass_rule = None, "no mesh"
    elif kind == "rigid" and build is None:
        # an older answer (no closed build word): "solid" x a metal class would make a fridge 750 kg ->
        # the VLM kg checked against the box stays for such answers
        code_mass, mass_rule = None, "no closed build answer (older answer): box-checked VLM kg"
    else:
        code_mass, mass_rule = mesh_mass(kind, cls, build, mv)
    vlm_kg = _num(ans.get("mass_kg"))
    if code_mass is not None:
        ans["mass_kg"] = code_mass            # code's number is the one the range check sees (VLM kg = comparison only)
        if cls is not None and ans.get("friction") is None:
            ans["friction"] = MATERIALS[cls][2]

    def check(name, value, lo, hi, default):
        v = _num(value)
        if v is None:
            flags[name] = "estimated (no answer)"
            return default
        if v < lo or v > hi:
            flags[name] = f"clamped, estimated ({v:.4g} outside [{lo:.4g}, {hi:.4g}])"
            return min(max(v, lo), hi)
        flags[name] = ("code (mesh x material)" if name == "mass_kg" and code_mass is not None else
                       "vlm, estimated" if conf == "low" else "vlm")
        return v

    out = {"kind": kind, "material": ans.get("material"), "confidence": conf, "category": category,
           "placed_size_m": [round(float(v), 4) for v in box],
           "material_class": cls, "material_class_source": cls_src, "build": build, "mass_rule": mass_rule,
           "vlm_mass_kg": vlm_kg, "box_volume_m3": round(vol, 5),
           **({"mesh_volume_m3": round(mv["volume_m3"], 5), "mesh_volume_method": mv["method"],
               "hull_volume_m3": round(mv["hull_volume_m3"], 5)} if mv is not None else {})}
    if kind == "soft_cloth":
        area = float(np.prod(np.sort(box)[-2:]))
        lo, hi = SOFT_CLOTH_AREAL[0] * area, SOFT_CLOTH_AREAL[1] * area
        out["mass_kg"] = check("mass_kg", ans.get("mass_kg"), lo, hi, 0.39 * area)
        out["young_pa"] = check("stiffness_pa", ans.get("stiffness_pa"), *SOFT_YOUNG[kind], SOFT_YOUNG_DEFAULT[kind])
        out["thickness_m"] = check("thickness_m", ans.get("thickness_m"), *CLOTH_THICKNESS, 0.0015)
    elif kind == "soft_volume":
        lo, hi = SOFT_VOLUME_DENSITY[0] * vol, SOFT_VOLUME_DENSITY[1] * vol
        out["mass_kg"] = check("mass_kg", ans.get("mass_kg"), lo, hi, 20.0 * vol)
        out["young_pa"] = check("stiffness_pa", ans.get("stiffness_pa"), *SOFT_YOUNG[kind], SOFT_YOUNG_DEFAULT[kind])
        out["thickness_m"] = None
    else:
        cls = _class_density(category)
        if cls:
            lo, hi = (vol * cls[1] * RIGID_CLASS_FACTOR[0], vol * cls[1] * RIGID_CLASS_FACTOR[1])
            out["mass_class"] = cls[0]
        else:
            lo, hi = vol * RIGID_DENSITY_RANGE[0], vol * RIGID_DENSITY_RANGE[1]
            out["mass_class"] = None
        lo = max(lo, MIN_BODY_MASS)
        hi = max(hi, lo)
        out["mass_kg"] = check("mass_kg", ans.get("mass_kg"), lo, hi,
                               max(vol * (cls[1] if cls else DENSITY["default"]), MIN_BODY_MASS))
    out["mass_range_kg"] = [round(lo, 4), round(hi, 4)]
    out["friction"] = check("friction", ans.get("friction"), *FRICTION_RANGE, None)
    if out["friction"] is None:
        flags["friction"] = "estimated (no answer): exporter default"
    out["flags"] = flags
    out["status"] = ("clamped, estimated" if any(v.startswith("clamped") for v in flags.values()) else
                     "estimated" if any("estimated" in v for v in flags.values()) else "vlm")
    return out


def _soft_proxy(mesh, kind: str, faces=SOFT_FACES):
    """Closed simulation proxy of a soft item's OWN generated mesh (rest shape = that mesh):
    voxel fill -> marching cubes -> Taubin smooth ->
    decimate until closed -> rescale to the mesh's own bbox. soft_volume -> tetgen tets (dim 3); soft_cloth -> the closed
    surface triangles (dim 2). Returns (points, elements, info) or raises (the caller falls back to a rigid body)."""
    import fast_simplification  # noqa: PLC0415 — MuJoCo venv
    import trimesh  # noqa: PLC0415

    m = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=True)
    span = float(np.max(m.bounds[1] - m.bounds[0]))
    pitch = float(min(max(span / 40.0, 0.005), 0.03))
    vg = m.voxelized(pitch).fill()
    mc = vg.marching_cubes
    mc.apply_transform(vg.transform)
    trimesh.smoothing.filter_taubin(mc, iterations=10)
    surf = None
    for tf in faces:
        if len(mc.faces) <= tf:
            cand = trimesh.Trimesh(mc.vertices, mc.faces, process=True)
        else:
            v, f = fast_simplification.simplify(mc.vertices.astype(np.float32), mc.faces.astype(np.int32),
                                                target_count=tf, agg=3)
            for _pass in range(3):   # one pass can stop above the target
                if len(f) <= 1.1 * tf:
                    break
                v, f = fast_simplification.simplify(np.asarray(v, np.float32), np.asarray(f, np.int32),
                                                    target_count=tf, agg=3)
            cand = trimesh.Trimesh(v, f, process=True)
        if cand.is_watertight:
            surf = cand
            break
    if surf is None:
        raise RuntimeError("proxy not closed at any decimation")
    surf.fix_normals()
    c0, c1 = (surf.bounds[0] + surf.bounds[1]) / 2, (m.bounds[0] + m.bounds[1]) / 2
    surf.vertices = (surf.vertices - c0) * ((m.bounds[1] - m.bounds[0]) / np.maximum(surf.bounds[1] - surf.bounds[0], 1e-6)) + c1
    info = {"pitch_m": round(pitch, 4), "proxy_v": int(len(surf.vertices)), "proxy_f": int(len(surf.faces))}
    if kind == "soft_volume":
        import tetgen  # noqa: PLC0415

        nodes, elems = tetgen.TetGen(surf.vertices, surf.faces).tetrahedralize(order=1, quality=False)[:2]
        info.update(tets=int(len(elems)), nodes=int(len(nodes)))
        return np.asarray(nodes, float), np.asarray(elems, int), info
    return np.asarray(surf.vertices, float), np.asarray(surf.faces, int), info


def soft_rest(room: Path, source: str | None, placed_mesh):
    """The MuJoCo rest shape the physics pass found for this soft item (room_qc/physics.soft_writeback: inverse
    rest shape, written next to the settled mesh it wrote into the source GLB) -> (points, elements) placed at the
    current mesh, or None. Used only while the source GLB is the one it was made for (md5)."""
    if not source:
        return None
    name = Path(source).stem
    side = Path(room) / "soft_rest" / f"{name}.npz"
    glb = Path(room) / "Objects" / "Static" / name / f"{name}.glb"
    if not side.is_file() or not glb.is_file():
        return None
    import hashlib
    z = np.load(side, allow_pickle=False)
    if str(z["glb_md5"]) != hashlib.md5(glb.read_bytes()).hexdigest():
        return None
    b = np.asarray(placed_mesh.bounds, float)
    return np.asarray(z["rest_rel"], float) + (b[0] + b[1]) / 2.0, np.asarray(z["elements"], int)


def _soft_rgba(meshes) -> str:
    """A flex has
    no per-vertex texture here, so it takes its OWN material's colour = the mean texture colour at the mesh's vertex UVs
    (times baseColorFactor) or the factor alone; vertex-count weighted over the pieces. Fallback = the rigid default grey."""
    tot, n = np.zeros(3), 0
    for m in meshes:
        spec = _material_spec(m)
        k = max(len(getattr(m, "vertices", ())), 1)
        if spec[0] == "tex":
            try:
                im = np.asarray(spec[2].convert("RGB"), float) / 255.0
                if _LOOK_ON:   # texture -> linear (the factor below is linear); classic output unchanged
                    im = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
                uv = np.asarray(m.visual.uv, float) % 1.0
                h, w = im.shape[:2]
                c = im[((1.0 - uv[:, 1]) * (h - 1)).astype(int), (uv[:, 0] * (w - 1)).astype(int)].mean(0)
                f = getattr(m.visual.material, "baseColorFactor", None)
                if f is not None:
                    f = np.asarray(f, float).ravel()[:3]
                    c = c * (f / 255.0 if f.max() > 1.001 else f)
            except Exception:                           # noqa: BLE001 — unreadable texture: the factor / default
                c = np.array([0.7, 0.7, 0.7])
        else:
            c = np.array(spec[1:4], float)
        tot, n = tot + c * k, n + k
    c = tot / n if n else np.array([0.7, 0.7, 0.7])
    if _LOOK_ON:   # linear mean -> the value Filament 4.0.1 shows as linear (classic output unchanged)
        c = np.asarray(mj_rgb(c))
    return " ".join(f"{float(v):.4f}" for v in np.clip(c, 0.0, 1.0)) + " 1"


def _soft_conditioned(fc) -> tuple[bool | None, str]:
    """The flexcomp element `fc` alone on a plane 2 cm under its lowest point, stepped SOFT_CHECK_STEPS at the room's
    timestep under "discrete" (the integrator a room with soft items gets): (True, "") when MuJoCo reports no singular /
    under-converged inertia (mjWARN_INERTIA) and the state stays finite; (False, why) otherwise; (None, why) = not checked
    (no MuJoCo in this interpreter)."""
    try:
        import mujoco  # noqa: PLC0415 - MuJoCo venv
    except ImportError as exc:
        return None, f"unchecked: {exc}"
    pts = np.array(fc.get("point").split(), float).reshape(-1, 3)
    z0 = float(pts[:, 2].min()) - 0.02
    x = (f'<mujoco><option timestep="{TIMESTEP}" integrator="discrete"/><worldbody>'
         f'<geom type="plane" size="10 10 0.1" pos="0 0 {z0:.5f}"/>{ET.tostring(fc, encoding="unicode")}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(x)
    d = mujoco.MjData(m)
    w = int(mujoco.mjtWarning.mjWARN_INERTIA)
    for i in range(SOFT_CHECK_STEPS):
        mujoco.mj_step(m, d)
        if d.warning[w].number:
            return False, f"singular / under-converged M+K at step {i} (DOF {int(d.warning[w].lastinfo)})"
        if not np.isfinite(d.qpos).all():
            return False, f"non-finite state at step {i}"
    return True, ""


def _emit_soft(world, handle: str, placed_mesh, props: dict, stats: dict, rest=None, rgba: str | None = None) -> bool:
    """A soft item as a MuJoCo flexcomp (dim 3 tets for soft_volume, dim 2 shell for soft_cloth) from its own placed mesh,
    lifted by the collision band so it starts on, not in, its support. False (and the reason in the report) = keep rigid.
    `rest` = (points, elements) from soft_rest (the pass's inverse rest shape) replaces the proxy of the mesh.
    Each candidate (the rest shape, then the proxy at SOFT_FACES, then coarser proxies SOFT_FACES_COARSER) must pass
    _soft_conditioned; the first that does is emitted (tries in the report); none -> rigid with the reason."""
    kind = props["kind"]
    dim = 3 if kind == "soft_volume" else 2
    lift = SOFT_RADIUS_M + SOFT_MARGIN_M
    mass = max(float(props["mass_kg"]), MIN_BODY_MASS)
    fr = props.get("friction")

    def element(pts, elems):
        pts = pts + np.array([0.0, 0.0, lift])
        fc = ET.Element("flexcomp", {
            "name": handle, "type": "direct", "dim": str(dim), "radius": f"{SOFT_RADIUS_M:.4f}",
            "mass": f"{mass:.4f}", "rgba": rgba or "0.7 0.7 0.7 1",
            "point": " ".join(f"{v:.5f}" for v in pts.reshape(-1)),
            "element": " ".join(str(int(v)) for v in elems.reshape(-1))})
        el = {"young": f"{float(props['young_pa']):.6g}", "poisson": f"{SOFT_POISSON}",
              "damping": f"{SOFT_DAMPING[kind]}"}
        if dim == 2:
            el.update(thickness=f"{float(props['thickness_m']):.6g}", elastic2d="both")
        ET.SubElement(fc, "elasticity", el)
        ET.SubElement(fc, "contact", {"selfcollide": "none", "margin": f"{SOFT_MARGIN_M:.4f}",
                                      "friction": f"{(fr if fr is not None else 0.55):.4g} 0.005 0.0001"})
        return fc

    def candidates():
        if rest is not None:
            yield "soft_rest", rest[0], rest[1], {"rest_shape": "soft_rest sidecar (physics.soft_writeback)",
                                                  "nodes": int(len(rest[0]))}
        seen = set()
        for faces in (SOFT_FACES,) + tuple((f,) for f in SOFT_FACES_COARSER):
            try:
                pts, elems, info = _soft_proxy(placed_mesh, kind, faces)
            except Exception as exc:                        # noqa: BLE001 - this resolution has no closed proxy
                yield f"faces {faces[0] if len(faces) == 1 else list(faces)}", None, None, {"error": f"{type(exc).__name__}: {exc}"[:200]}
                continue
            if info["proxy_f"] in seen:                     # the surface was already coarser than this target
                continue
            seen.add(info["proxy_f"])
            yield f"proxy {info['proxy_f']} faces", pts, elems, info

    tries = []
    for label, pts, elems, info in candidates():
        if pts is None:
            tries.append(f"{label}: {info['error']}")
            continue
        fc = element(np.asarray(pts, float), np.asarray(elems, int))
        try:
            ok, why = _soft_conditioned(fc)
        except Exception as exc:                            # noqa: BLE001 - a candidate MuJoCo cannot load is not used
            ok, why = False, f"{type(exc).__name__}: {exc}"[:200]
        tries.append(f"{label}: {'ok' if ok else ('unchecked' if ok is None else why)}")
        if ok is False:
            continue
        world.append(fc)
        props["mass_emitted_kg"] = round(mass, 4)   # the MuJoCo floor, reported
        stats.setdefault("soft", []).append({"handle": handle, "kind": kind, "dim": dim, "lift_m": lift,
                                             "radius_m": SOFT_RADIUS_M, "margin_m": SOFT_MARGIN_M, **info,
                                             "conditioning": "checked" if ok else why, "tries": tries})
        return True
    stats.setdefault("soft_fallback_rigid", []).append(
        f"{handle}: no well-conditioned flex (tries: {'; '.join(tries)})"[:600])
    return False

# A hull this close to its own mesh is already convex enough to collide as itself.
CONVEX_TOL = 0.06        # 6% volume difference
DECOMP_MAX_PARTS = 24
DECOMP_TIMEOUT = 45.0    # seconds per body — see `_decompose`
# Below this bounding-box diagonal an object is collided as its convex hull, however concave it is.
# Decomposition exists so a chair can go UNDER a table and a shelf is not a solid cupboard — it is
# about the space an object encloses, and a trinket encloses nothing anyone will put anything in.
# Against that it costs stability: CoACD split a 52 g photo frame into 24 convex parts, several of
# them 4 mm slivers, and two dozen overlapping thin hulls on a near-weightless body give the solver
# a stack of simultaneous contacts to satisfy at once. That frame was the object launching itself
# across the room — and worse at LOW shake amplitudes than high ones, which is the signature of a
# numerical artefact rather than a push.
MIN_DECOMP_DIAGONAL = 0.30
# How many parts a body may be collided piece-by-piece before it goes back to one decomposition of
# the whole carcass. See the note where it is used.
MAX_PARTWISE_COLLIDERS = 16
# ...and a cap on how finely ANY body is cut. Twenty-four thin hulls on a 1.5 kg chair is a stack of
# simultaneous contacts for the solver to satisfy at once, and it resolves them by launching it:
# Kitchen's Chair0 travelled 175 m. Decomposition buys the ability to put a chair UNDER a table —
# a handful of parts delivers that; two dozen buys nothing and costs stability. The budget scales
# with mass, because a heavy body absorbs contact noise that throws a light one across the room.
def _part_budget(mesh, density: float) -> int:
    try:
        # OCCUPANCY VOLUME, NOT MESH VOLUME. `DENSITY` is kg per cubic metre of the BOUNDING BOX —
        # it says so at its definition — and multiplying it by the mesh volume instead makes every
        # hollow thing weightless. A 2.5 m shelving unit is a few thin boards, so it came out under
        # 3 kg and was given four convex hulls for the whole carcass; one of them spanned 2.4 m and
        # swallowed the shelves, and every prop standing on one started 200 mm inside it and was
        # ejected three metres on the first step.
        extents = np.asarray(mesh.extents, dtype=float)
        mass = max(float(np.prod(np.maximum(extents, 0.02))) * density, 0.05)
    except Exception:                                   # noqa: BLE001
        mass = 1.0
    if mass < 3.0:
        return 4
    if mass < 15.0:
        return 8
    return DECOMP_MAX_PARTS
# RoomPlan measures a wall as a surface, not a solid, and this capture records every one of them as
# 0.1 mm thick. That is a plane, and it fails twice over: from any raised angle the room renders as
# an open box with no walls at all, and a light object under a hard impulse can cross 0.1 mm in one
# 2 ms step and tunnel straight through it. Real partition walls are 75-100 mm, so a wall thinner
# than this is a measurement artefact rather than a thin wall, and it is given a believable body.
MIN_WALL_THICKNESS = 0.09


def _coacd_worker(vertices, faces, mode, queue, budget=DECOMP_MAX_PARTS):
    """Run CoACD in a throwaway process, so a hang can be killed rather than waited out."""
    try:
        import coacd

        parts = coacd.run_coacd(coacd.Mesh(vertices, faces),
                                max_convex_hull=budget, preprocess_mode=mode)
        queue.put([(np.asarray(v).tolist(), np.asarray(f).tolist()) for v, f in parts])
    except Exception:                                   # noqa: BLE001 — report nothing, not a crash
        queue.put([])


def _decompose(mesh, timeout: float = DECOMP_TIMEOUT, budget: int = DECOMP_MAX_PARTS):
    """Convex parts for one mesh, or []. Never hangs.

    CoACD does not merely fail on awkward input, it SPINS. `Pinboard0` — a watertight 60-face flat
    board — ran its search for two hours and twenty minutes with preprocessing off before anyone
    noticed the export had stopped moving. A near-planar mesh offers no good split and the tree
    search keeps hunting for one, so there is no exception to catch: only a clock helps. Each body
    therefore gets its own process and a deadline, and one that misses it falls back to voxelised
    decomposition and then to its own convex hull. A slightly coarse collider on one board is a
    fair price for an export that always finishes.
    """
    import multiprocessing as mp

    # RoomTwin change ($LR_COACD_MEMMAX, unset = upstream): the same CoACD worker RSS guard as
    # object_generation/sim/properties.py `_decompose`, reusing its helpers. A hard mesh can grow ~1.3 GB/s,
    # so the 45 s timeout alone would pass a memory cap. A worker over the limit is stopped like one past
    # the timeout (next mode, then the caller's hull).
    from litereality_agent.models.object_generation.sim.properties import _coacd_mem_limit, _rss_bytes
    mem_limit = _coacd_mem_limit()

    for mode in ("off", "auto"):
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        proc = ctx.Process(target=_coacd_worker,
                           args=(np.asarray(mesh.vertices), np.asarray(mesh.faces), mode,
                                 queue, budget))
        proc.start()
        if mem_limit is None:                           # upstream
            try:
                parts = queue.get(timeout=timeout)
            except Exception:                           # noqa: BLE001 — Empty means it hung
                parts = []
        else:                                           # memcap patch b: poll 0.1 s, same deadline
            import queue as queue_mod
            import sys
            import time

            parts, deadline = [], time.time() + timeout
            while time.time() < deadline:
                try:
                    parts = queue.get(timeout=0.1)
                    break
                except queue_mod.Empty:
                    rss = _rss_bytes(proc.pid)
                    if rss > mem_limit:
                        print(f"  coacd worker (preprocess_mode={mode}) RSS {rss / 2 ** 30:.2f} GB > LR_COACD_MEMMAX "
                              f"{mem_limit / 2 ** 30:.2f} GB: stopped, treated like a timeout", file=sys.stderr, flush=True)
                        break
                except Exception:                       # noqa: BLE001 — as upstream: anything else = no parts
                    parts = []
                    break
        proc.terminate()
        proc.join(5)
        if parts:
            return parts
    return []


def _kelvin_rgb(kelvin: float) -> tuple[float, float, float]:
    """Colour temperature -> a normalised RGB. 2700 K is orange, 6500 K is white.

    The authoring pass records the temperature it measured from the photographs, and throwing that
    away makes every room the same neutral white — which is exactly the thing that reads as CG.
    """
    t = max(1000.0, min(12000.0, float(kelvin))) / 100.0
    if t <= 66:
        r, g = 255.0, 99.4708025861 * math.log(t) - 161.1195681661
    else:
        r = 329.698727446 * (t - 60) ** -0.1332047592
        g = 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else
                               138.5177312231 * math.log(t - 10) - 305.0447927307)
    return tuple(max(0.0, min(1.0, v / 255.0)) for v in (r, g, b))


def _in_category(category: str, table) -> bool:
    """Does this category — a merged run's compound name included — belong to `table`?

    Deliberately a local copy of `scene_init.layout.graph.in_category` rather than an import.
    `room_ops` is the inner layer: the pipeline may call it, it may not call back, and the
    architecture test enforces that. Six lines of set membership is a smaller cost than a layer
    violation, and the two callers want the same thing for the same reason — a box merge names a
    fused unit after its members (`oven_storage_stove`), so exact-string category tests miss it.
    """
    table = set(table)
    return category in table or bool(
        {token for token in (category or "").split("_") if token} & table)


def _supported_from_below(rec: dict, records: dict, tol: float = 0.06) -> bool:
    """Is there something directly under this object that could be holding it up?

    Footprints must overlap and the supporter's top must meet this object's underside. Anything
    else — a shelf two metres away, a table beside it — is not support, and an object with no
    support and no floor under it is hanging from the structure whether or not anyone said so.
    """
    lo = np.asarray(rec["bbox_min"], dtype=float)
    hi = np.asarray(rec["bbox_max"], dtype=float)
    for other in records.values():
        if other is rec:
            continue
        # A ceiling is not underneath anything. Its slab's top surface sits a few centimetres above
        # a downlight's underside, which passed the height test and made the ceiling "support" every
        # light screwed into it — so the lights stayed free and fell 2.65 m. Walls likewise.
        if other.get("category") in {"wall", "ceiling"}:
            continue
        o_lo = np.asarray(other["bbox_min"], dtype=float)
        o_hi = np.asarray(other["bbox_max"], dtype=float)
        if o_hi[2] > float(rec["center"][2]):
            continue                                     # a supporter is below what it holds up
        if o_hi[2] < lo[2] - tol or o_hi[2] > lo[2] + tol:
            continue                                     # its top is not at our underside
        if o_hi[0] <= lo[0] or o_lo[0] >= hi[0] or o_hi[1] <= lo[1] or o_lo[1] >= hi[1]:
            continue                                     # footprints do not overlap
        return True
    return False


# look transfer: the MJCF carries what the stage-3 room has, materials and lights included, so that a robot
# simulator sees the same room. Materials: the glTF baseColorFactor (= the stage-3 colour gain Blender folds
# into the GLB) also on textured materials, roughness / metallic factors, metallicRoughness texture -> ORM layer
# (R = 1: no occlusion), normal texture -> normal layer (linear), emissive factor x
# KHR_materials_emissive_strength -> emission, KHR_materials_transmission -> glass alpha. Lights: the stage-3
# lights of <room>/appearance.json replace the synthesised ones (look_lights). MuJoCo cannot express
# transmission / IOR / clearcoat, area lights or bounce light; the look is delivered for the Filament renderer
# (classic: 8 lights max).
_PBR: dict = {}   # glTF material name -> trimesh PBRMaterial (filled by _material_spec)
_EXT: dict = {}   # glTF material name -> its glTF "extensions" (from the room GLB JSON chunk, _glb_extensions)


def _glb_extensions(glb: Path) -> dict:
    """{material name: extensions} from a GLB's JSON chunk; {} when unreadable."""
    import struct
    try:
        with open(glb, "rb") as f:
            f.read(12)
            n, _t = struct.unpack("<II", f.read(8))
            g = json.loads(f.read(n))
        return {m.get("name", ""): (m.get("extensions") or {}) for m in g.get("materials", [])}
    except Exception:   # noqa: BLE001 - no extensions = factors only
        return {}


def _material_spec(mesh) -> tuple:
    """A hashable description of one mesh's appearance: ('tex', name) or ('rgba', r, g, b, a).

    glTF's `baseColorFactor` arrives here on 0-255 while MuJoCo wants 0-1, and a factor is present
    even on meshes that also carry an image — the texture wins when there is one.
    """
    visual = getattr(mesh, "visual", None)
    material = getattr(visual, "material", None)
    if material is None:
        return ("rgba", 0.7, 0.7, 0.7, 1.0, "")
    if getattr(material, "name", None):
        _PBR.setdefault(material.name, material)   # look transfer
    image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    uv = getattr(visual, "uv", None)
    name = getattr(material, "name", None) or ""
    if image is not None and uv is not None and len(uv):
        return ("tex", name or f"tex{id(image):x}", image)
    factor = getattr(material, "baseColorFactor", None)
    if factor is None:
        return ("rgba", 0.7, 0.7, 0.7, 1.0, name)
    values = [float(v) for v in np.asarray(factor, dtype=float).ravel()[:4]]
    while len(values) < 4:
        values.append(255.0)
    scale = 255.0 if max(values) > 1.001 else 1.0
    return ("rgba", *[round(v / scale, 4) for v in values], name)


def _material_groups(meshes_in, prefix: str, out_dir: Path, reuse: bool):
    """Split a body's parts by appearance and write one OBJ per group.

    Returns [(mesh name, group, spec)]. Grouping by material rather than by source node keeps the
    geom count down: a chair with 40 parts in two materials becomes two visual geoms, not forty.
    """
    from collections import defaultdict

    import trimesh

    # Key on the WHOLE spec, not its first two fields. `spec[:2]` for a colour is ("rgba", red),
    # so a beige wall and a red book with the same red channel were being merged into one geom and
    # painted with whichever won — a quiet way for materials to come out wrong with nothing to see
    # in the logs.
    buckets: dict[tuple, list] = defaultdict(list)
    for mesh in meshes_in:
        spec = _material_spec(mesh)
        buckets[spec if spec[0] == "rgba" else spec[:2]].append((spec, mesh))

    out = []
    for index, (_key, items) in enumerate(sorted(buckets.items(), key=lambda kv: str(kv[0]))):
        spec = items[0][0]
        group = trimesh.util.concatenate([m for _s, m in items])
        name = f"{prefix}_v{index}"
        path = out_dir / f"{name}.obj"
        if not (reuse and path.is_file()):
            try:
                group.export(path, include_texture=(spec[0] == "tex"))
            except Exception:                           # noqa: BLE001 — UV export is best-effort
                group.export(path)
        out.append((name, group, spec))
    return out


def _fill_unobserved(image, threshold: int = 26):
    """Replace a stitched texture's unseen regions with the colour of the parts that WERE seen.

    A wall texture is a stitch of the capture, and a hand-held scan never sees the top of a wall:
    `tex_Wall0_Paint.png` is 96% near-black across its upper quarter. Blender hides that because
    the authored material only samples the observed part, but MuJoCo maps the image straight onto
    the box and the missing data renders as a black band across every wall — which looks exactly
    like the walls being cut off half way up, and was diagnosed twice as a lighting fault before
    anyone looked at the texture. Painting the void the median observed colour is what the room
    would have been had the scan reached it.
    """
    import numpy as np
    from PIL import Image

    rgb = image.convert("RGB")
    a = np.asarray(rgb).astype(np.int16)
    void = a.max(axis=2) < threshold
    if not void.any() or void.all():
        return rgb
    seen = a[~void]
    if not len(seen):
        return rgb
    a[void] = np.median(seen, axis=0).astype(np.int16)
    return Image.fromarray(a.astype("uint8"), "RGB")


LOOK_STATS: dict = {}
# One glTF material can become two MJCF materials (m_<name> and its _glass twin), and writing the maps for each
# gave "XML Error: repeated name": texture name -> the glTF material it was written for, per file. The same
# material reuses its texture; another material whose name truncates to the same safe name gets a suffix.
LOOK_TEX: dict = {}


def _look_png(img, path: Path, orm: bool) -> None:
    from PIL import Image
    if path.is_file():
        return
    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    a = np.asarray(im.convert("RGB")).copy()
    if orm:
        a[..., 0] = 255   # glTF metallicRoughness has no occlusion in R; ORM R = 1 = no occlusion
    Image.fromarray(a).save(path)


def _look_upgrade(asset, el, mname: str, out_dir: Path, textured: bool) -> None:
    """The glTF PBR values of material `mname` onto the MJCF material element `el` (once)."""
    mat = _PBR.get(mname)
    if el is None or mat is None or el.get("_look"):
        return
    el.set("_look", "1")
    LOOK_STATS["upgraded"] = LOOK_STATS.get("upgraded", 0) + 1
    safe = "".join(c if c.isalnum() else "_" for c in str(mname))[:40] or "m"
    rough, metal = getattr(mat, "roughnessFactor", None), getattr(mat, "metallicFactor", None)
    el.set("roughness", f"{1.0 if rough is None else float(rough):.3f}")
    el.set("metallic", f"{1.0 if metal is None else float(metal):.3f}")
    fac = getattr(mat, "baseColorFactor", None)
    if textured and fac is not None:   # the stage-3 colour gain (glTF factor) multiplies the texture
        f = np.asarray(fac, float).ravel()[:4]
        f = f / 255.0 if f.max() > 1.001 else f
        a = el.get("rgba", "1 1 1 1").split()[3]
        f = mj_rgb(f[:3])   # linear factor -> what Filament 4.0.1 shows as linear (LOOK_RGBA_ENCODE)
        el.set("rgba", f"{f[0]:.4f} {f[1]:.4f} {f[2]:.4f} {a}")
        LOOK_STATS["factor_on_tex"] = LOOK_STATS.get("factor_on_tex", 0) + 1
    layers = []
    if el.get("texture"):
        layers.append((el.attrib.pop("texture"), "rgb"))
    for attr, role, orm in (("metallicRoughnessTexture", "orm", True), ("normalTexture", "normal", False)):
        img = getattr(mat, attr, None)
        if img is None:
            continue
        tname, k = f"{role}_{safe}", 1
        while LOOK_TEX.get(tname, mname) != mname:      # the name is taken by ANOTHER material
            k += 1
            tname = f"{role}_{safe}_{k}"
        if tname in LOOK_TEX:                            # this material's map is already in the file: reuse it
            layers.append((tname, role))
            LOOK_STATS["texture_reused"] = LOOK_STATS.get("texture_reused", 0) + 1
            continue
        pth = Path(out_dir) / f"{tname}.png"
        try:
            _look_png(img, pth, orm)
        except Exception:   # noqa: BLE001 - an unreadable map is skipped
            continue
        ET.SubElement(asset, "texture", name=tname, type="2d", file=pth.name, colorspace="linear")
        LOOK_TEX[tname] = mname
        layers.append((tname, role))
        LOOK_STATS[role] = LOOK_STATS.get(role, 0) + 1
    ext = _EXT.get(mname, {})
    ef = getattr(mat, "emissiveFactor", None)
    if ef is not None and float(np.max(ef)) > 0:
        st = float((ext.get("KHR_materials_emissive_strength") or {}).get("emissiveStrength", 1.0))
        el.set("emission", f"{float(np.max(ef)) * st:.3f}")
        LOOK_STATS["emission"] = LOOK_STATS.get("emission", 0) + 1
    if "KHR_materials_transmission" in ext:
        r = el.get("rgba", "1 1 1 1").split()
        el.set("rgba", " ".join(r[:3] + [str(GLASS_ALPHA)]))
        el.set("roughness", "0.05")
        el.set("metallic", "0")
        LOOK_STATS["glass"] = LOOK_STATS.get("glass", 0) + 1
    for tx, role in layers:
        ET.SubElement(el, "layer", texture=tx, role=role)


_S3_DECIDED: set = set()   # item ids with a stage-3 row in <room>/appearance.json (filled per export)


def _glassy_material(name, s3_item: bool = False) -> bool:
    """A glass word in a material's OWN name. Stage 3's colour-gain copies are named '<material>__lr_<item id>'
    (realism_authoring/author/materials.apply_appearance): the item id after '__lr_' ('..._glass_partition_0') is not the
    material's name (a partition's black aluminium frame was exported as glass through that suffix).
    An item stage 3 decided (s3_item) is glass only on stage 3's own pane material LR_glass_pane__<id> (its frame /
    gasket materials - 'Black_Glazing_Rubber_Gasket' - stay solid; generated glazing on a not-glass item was made opaque
    by stage 3 too); KHR_materials_transmission of the GLB still reaches _look_upgrade."""
    base = str(name).split("__lr_")[0]
    if s3_item:
        return base.startswith("LR_glass_pane")
    return bool(GLASSY_RE.search(base))


def _material_name(asset, spec: tuple, fallback: str, out_dir: Path, reuse: bool,
                   structural: bool = False, node: str = "") -> str:
    """Declare (once) the MJCF material for a spec and return its name."""
    registry = _material_name.__dict__.setdefault("seen", {})
    # GLAZING IS NAMED BY THE PART, NOT ALWAYS BY THE MATERIAL. Deciding transparency from the
    # material name alone works only when the author named it: these rooms carry materials called
    # `Material_0_007` or `tex7f8677eaecb0`, and a window's opening leaves came through as flat
    # opaque grey panes because nothing in "tex7f8677eaecb0" says glass. The NODE knows —
    # `Window0_sash_right` is a glazed leaf whatever its material is called. The flag joins the
    # cache key so the same grey used elsewhere as a solid stays solid.
    # (A partition's BLACK FRAME was exported at alpha 0.22 because the node name says glass): an item that
    # stage 3 decided (its row in <room>/appearance.json; glass = name AND seen through; the pane polygons
    # carry LR_glass_pane__<id>) takes glass from its materials only.
    s3_item = any(node == i or node.startswith(i + "_") for i in _S3_DECIDED)
    glass_by_node = bool(GLASSY_RE.search(node)) and not s3_item
    key = (id(asset), spec if spec[0] == "rgba" else spec[:2], glass_by_node, s3_item)
    if key in registry:
        return registry[key]
    if spec[0] == "tex":
        image = spec[2]
        safe = "".join(c if c.isalnum() else "_" for c in str(spec[1]))[:40] or "tex"
        png = out_dir / f"tex_{safe}.png"
        # A STRUCTURAL texture is always rewritten. Its void-filling is a function of code that has
        # changed under it: the floors kept 41-61% black caches from before the fill existed, and
        # `--reuse-meshes` faithfully preserved them. Reuse is only safe for bytes that are a pure
        # function of the source asset, which a repaired texture is not.
        if not (reuse and png.is_file() and not structural):
            try:
                # Only for walls/floor/ceiling: on an OBJECT a black region is usually a black
                # object — a monitor screen, a television — and repainting it would be a lie.
                (_fill_unobserved(image) if structural else image.convert("RGB")).save(png)
            except Exception:                           # noqa: BLE001 — unreadable image
                registry[key] = fallback
                return fallback
        glassy = glass_by_node or _glassy_material(spec[1], s3_item)
        if glassy and glass_by_node:
            safe = f"{safe}_glass"[:46]
        if f"m_{safe}" in {m.get("name") for m in asset.findall("material")}:
            registry[key] = f"m_{safe}"
            return registry[key]
        ET.SubElement(asset, "texture", name=f"t_{safe}", type="2d", file=png.name)
        el = ET.SubElement(asset, "material", name=f"m_{safe}", texture=f"t_{safe}",
                           texuniform="false",
                           specular="0.6" if glassy else "0.2",
                           shininess="0.85" if glassy else "0.3",
                           reflectance="0.25" if glassy else "0",
                           rgba=f"1 1 1 {GLASS_ALPHA}" if glassy else "1 1 1 1")
        if _LOOK_ON:   # look transfer
            _look_upgrade(asset, el, str(spec[1]), out_dir, textured=True)
        registry[key] = f"m_{safe}"
        return registry[key]
    values = list(spec[1:5])
    if glass_by_node or _glassy_material(spec[5] if len(spec) > 5 else "", s3_item):
        values[3] = GLASS_ALPHA
    if _LOOK_ON:   # the linear glTF colour as Filament 4.0.1 must read it (LOOK_RGBA_ENCODE); alpha unchanged
        values = mj_rgb(values[:3]) + [values[3]]
    rgba = " ".join(f"{v:.4f}" for v in values)
    safe = "c" + "_".join(f"{int(round(v * 255))}" for v in values)
    if safe not in {m.get("name") for m in asset.findall("material")}:
        el = ET.SubElement(asset, "material", name=safe, rgba=rgba, specular="0.15", shininess="0.25")
        if _LOOK_ON and len(spec) > 5:   # look transfer (roughness / metallic / maps of the same glTF material)
            _look_upgrade(asset, el, str(spec[5]), out_dir, textured=False)
    registry[key] = safe
    return safe


# look transfer, lights. Units from the test's calibration scene (10 W Blender spot at 1 m over a 0.8 plane; Cycles gives
# albedo*P*cos/(4 pi^2 r^2)): Filament shades diffuse x intensity = LOOK_K_FIL per Blender W (check: 116 vs Blender 117 sRGB);
# the classic renderer ignores intensity, diffuse = LOOK_K_CLS per W. LOOK_GAIN = ONE global indirect term (MuJoCo has no
# bounce light; Cycles 4 bounces in a white room): a single scalar on the Filament light product, chosen renderer-to-renderer
# on frames NOT used for evaluation ($LR_MJ_LOOK_GAIN, default 1.0 = physical units only; the settings file states the value
# and its frames). Panels split on the stage-3 grid as Room.py apply_appearance does (panel_step, spot_deg).
LOOK_K_FIL = 2400.0
LOOK_K_CLS = 0.065
_LOOK_ON = True   # set per export (look=); False = plain materials / synthesised lights
# The MuJoCo 4 Filament renderer has no ambient and no bounce light, and with any photometric light the
# headlight is off ("no ambient illumination unless the model defines an image light", rendering.rst) -> the
# room was dark (-2.31 stops vs the photos). Default: a flat white image light + a colour-grading exposure.
# LOOK_IBL 5000 = the Filament fallback environment intensity (doc default, NOT fitted). Override: LR_MJ_IBL
# (cd, 0 = none), LR_MJ_EXPOSURE (stops, 0 = none).
LOOK_IBL = 5000.0
# LOOK_EXPOSURE = CALIBRATED for rooms WITHOUT stage-3 lamps: fitted on 6 photo frames of one development room
# (-0.19..+0.32 stops), held out on 4 other frames (median -0.09 stops, white dE 0.9-2.7). POST-HOC, one room.
LOOK_EXPOSURE = 1.47
# The exposure of a room WITH stage-3 lamps (stage3_luminaires / appearance lights written as spots), with
# $LR_MJ_LOOK_GAIN=1 (lamps in physical units = the stage-3 photo-luminance power x LOOK_K_FIL). Fitted on 6
# photo frames of one development room (-0.17..+0.43 stops), held out on others (median +0.15 stops, white dE
# 0.8-1.2). POST-HOC, one room.
LOOK_EXPOSURE_LAMPS = 1.08
# MEASURED (MuJoCo 4.0.1 Filament, image light, one texture per grey level as the reference): a material rgba is
# read through the sRGB decode TWICE relative to a texture - rgba 0.86 / 0.73 / 0.50 render like texture linear
# 0.47 / 0.21 / < 0.05 (exponent ~5 = 2.2 x 2.2). glTF baseColorFactor (the stage-3 colour gain on a texture,
# and the whole colour of an untextured material) is LINEAR, so every factor came out far too dark and too
# saturated: gain (0.80, 0.85, 1.0) = cream -> lavender, white walls with a slight warm tint -> olive.
# LOOK_RGBA_ENCODE = how many sRGB encodes the exporter applies to a linear factor so Filament shows it as
# linear. MuJoCo's changelog lists "material rgba read as linear" as UPCOMING (not in 4.0.1): a new MuJoCo
# version must re-run the measurement (the export report carries mujoco_version).
LOOK_RGBA_ENCODE = 2


def _srgb_encode(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def mj_rgb(lin) -> list:
    """A LINEAR colour (glTF factor) -> the rgb to write into an MJCF material for the Filament look."""
    v = np.clip(np.asarray(lin, float), 0.0, 1.0)
    for _ in range(LOOK_RGBA_ENCODE):
        v = _srgb_encode(v)
    return [float(x) for x in v]


def _env_float(name: str, default: float) -> float:
    try:
        v = os.environ.get(name, "")
        return float(v) if v.strip() else default
    except ValueError:
        return default


def look_environment(mujoco, asset, world, lamps: int = 0) -> dict:
    """The image light (flat white cube texture) + the Filament exposure flag of the look (LOOK_IBL / LOOK_EXPOSURE, or
    LOOK_EXPOSURE_LAMPS when `lamps` stage-3 spots were written; $LR_MJ_IBL / $LR_MJ_EXPOSURE override). -> what was written."""
    ibl = _env_float("LR_MJ_IBL", LOOK_IBL)
    exp_ = _env_float("LR_MJ_EXPOSURE", LOOK_EXPOSURE_LAMPS if lamps else LOOK_EXPOSURE)
    out = {"ibl_cd": ibl, "exposure_stops": exp_, "stage3_spots": int(lamps),
           "basis": "ibl = Filament default (not fitted); exposure " + (
               "fitted with stage-3 lamps on one development room" if lamps else
               "calibrated on one development room without stage-3 spots")}
    if ibl > 0:
        ET.SubElement(asset, "texture", name="lr_ibl_white", type="cube", builtin="flat", rgb1="1 1 1", rgb2="1 1 1",
                      width="64", height="64")
        world.insert(0, ET.Element("light", name="lr_ibl_env", type="image", texture="lr_ibl_white",
                                   intensity=f"{ibl:g}"))
    if exp_:
        cust = mujoco.find("custom")
        if cust is None:
            cust = ET.Element("custom")
            mujoco.insert(list(mujoco).index(asset), cust)
        ET.SubElement(cust, "numeric", name="filament.cg.exposure", data=f"{exp_:g}")
    return out


def look_gain() -> float:
    try:
        return float(os.environ.get("LR_MJ_LOOK_GAIN", "") or 1.0)
    except ValueError:
        return 1.0


def stage3_luminaires(room: Path, app: dict) -> tuple[list, dict, str]:
    """The lamps of the MuJoCo look = the Blender room's own lights (appearance.json "lights", kept by the
    stage-3 test or set by a light request) when there are any, else the measured luminaires stage 3 wrote beside Room.py
    (materials.S3_LUMINAIRES "stage3_luminaires.json": "lights" rows of the same form, "world" = the fitted ambient). The
    deliverable is the MJCF, so the measured lamps reach it whatever the Blender verdict.
    -> (light rows, world, source)."""
    if app.get("lights"):
        return list(app["lights"]), dict(app.get("world") or {}), "appearance.json lights"
    p = Path(room) / "stage3_luminaires.json"
    if p.is_file():
        lum = json.loads(p.read_text(encoding="utf-8"))
        if lum.get("lights"):
            return list(lum["lights"]), dict(lum.get("world") or {}), "stage3_luminaires.json (measured, Blender kept: %s)" % (
                lum.get("blender_kept"),)
    return [], dict(app.get("world") or {}), "none"


def look_lights(world, app: dict, gain: float = 1.0) -> int:
    """The stage-3 lights of appearance.json -> MJCF spot lights under `world`. -> count."""
    n = 0
    step = float(app.get("panel_step", 0.6))
    half = float(app.get("spot_deg", 120.0)) / 2.0
    for L in app.get("lights") or []:
        x, y, z = (float(v) for v in L["place"])
        sx, sy = (float(v) for v in (L.get("size") or [0.0, 0.0])[:2])
        yaw = math.radians(float(L.get("yaw", 0.0)))
        pts = [(0.0, 0.0)]
        if L.get("type") == "panel":
            nx, ny = max(1, int(round(sx / step))), max(1, int(round(sy / step)))
            pts = [((i + 0.5) / nx * sx - sx / 2, (j + 0.5) / ny * sy - sy / 2) for i in range(nx) for j in range(ny)]
        w = float(L["power"]) / len(pts)
        c = [float(v) for v in L["colour"]]
        for k, (a, b) in enumerate(pts):
            px, py = x + a * math.cos(yaw) - b * math.sin(yaw), y + a * math.sin(yaw) + b * math.cos(yaw)
            ET.SubElement(world, "light", name=f"{L['id']}_spot{k}", type="spot",
                          pos=f"{px:.4f} {py:.4f} {z - 0.02:.4f}", dir="0 0 -1", cutoff=f"{half:.1f}", exponent="0",
                          softness="0.6", intensity=f"{LOOK_K_FIL * gain / LOOK_K_CLS:.1f}", bulbradius="0.25",
                          diffuse=" ".join(f"{LOOK_K_CLS * w * v:.4f}" for v in c), specular="0.05 0.05 0.05",
                          attenuation="0 0 1", castshadow="true" if L.get("type") != "panel" else "false")
            n += 1
    return n


def _load_shell(room: Path) -> dict:
    src = (room / "Room.py").read_text(encoding="utf-8")
    i = src.rindex("SHELL = ") + len("SHELL = ")
    return json.JSONDecoder().raw_decode(src[i:])[0]


def _glb_to_shell(mesh):
    """glTF is Y-up, the SHELL and MuJoCo are Z-up: (x, y, z)_glb -> (x, -z, y)."""
    m = mesh.copy()
    t = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    m.apply_transform(t)
    return m


# glTF is Y-up, the SHELL and MuJoCo are Z-up. `A` maps a vector from one to the other and `A_INV`
# back again; both are needed because an articulation axis is recorded in the object's OWN frame.
_A = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_A_INV = _A.T
_A4 = np.eye(4)
_A4[:3, :3] = _A


def _axis_to_world(axis, transform) -> list[float]:
    """An articulation axis from the object's local frame into the world the scene is built in.

    The recipe records the axis where the object was MODELLED — a drawer slides along its own
    -Y, a door hinges about its own Z — and the room then places that object with a rotation.
    Using the recorded axis verbatim as a world axis is only correct for objects that happen to sit
    square to the world, which in a scanned room is almost none of them: every drawer in a unit
    against an angled wall slid sideways out of its own carcass, and doors swung about the wrong
    line. `room_layout.json` does not record yaw, so the object's true orientation has to come from
    the node's own transform in the room glb.

        world = A . R . A_inv . local        (A: glTF -> SHELL, R: the node's world rotation)
    """
    rotation = np.asarray(transform, dtype=float)[:3, :3]
    world = _A @ rotation @ _A_INV @ np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(world))
    if norm < 1e-9:
        return [0.0, 0.0, 1.0]
    return [round(float(v), 6) for v in world / norm]


def _bodies_from_glb(glb: Path, handles: set[str]) -> tuple[dict[str, Any], Any]:
    """Every named handle in the room glb -> its world mesh, in the SHELL frame.

    The loaded SCENE comes back too. It is what `sim_assets.placement_transform` needs to work out
    where the room put each object, and re-loading a 200 MB glb a second time to get it is minutes
    of the export spent reading a file that is already open.
    """
    from collections import defaultdict

    import networkx as nx
    import trimesh

    scene = trimesh.load(str(glb))
    graph = scene.graph.to_networkx()
    preds = nx.predecessor(graph, scene.graph.base_frame)

    def owner(node: str) -> str | None:
        cur, seen = node, 0
        while cur is not None and seen < 64:
            if cur in handles:
                return cur
            parent = preds.get(cur) or []
            cur = parent[0] if parent else None
            seen += 1
        return None

    parts: dict[str, list] = defaultdict(list)
    for node in scene.graph.nodes_geometry:
        h = owner(node)
        if h is None:
            continue
        transform, name = scene.graph[node]
        m = scene.geometry[name].copy()
        m.apply_transform(transform)
        # The world mesh is what gets exported; the TRANSFORM is what says which way the object is
        # actually facing, and an articulation axis is meaningless without it.
        parts[h].append((node, m, np.asarray(transform, dtype=float)))
    return parts, scene


def _articulation(object_glb: Path) -> dict[str, dict]:
    """part name -> {type, axis, limit_min, limit_max}, read from the object's glTF extras.

    The per-object exporter runs with `export_extras=True`, so the joint the build recipe declared
    survives in the file. The ROOM exporter does not, which is why this is read from the object's
    own glb rather than from `Room.glb` — the room keeps the node NAMES but drops what they mean.
    """
    import struct

    if not object_glb.is_file():
        return {}
    raw = object_glb.read_bytes()
    length, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20:20 + length].decode("utf-8"))
    out = {}
    for node in gltf.get("nodes", []):
        extras = node.get("extras") or {}
        if extras.get("articulation_type"):
            out[node.get("name", "")] = {
                "type": extras["articulation_type"],
                "axis": [float(v) for v in extras.get("articulation_axis", (0, 0, 1))],
                "min": float(extras.get("limit_min", 0.0)),
                "max": float(extras.get("limit_max", 0.0)),
            }
    return out


def contact_overlaps(mj, m, d, depth: float = 0.005) -> tuple[dict, set]:
    """The export load check's reading of the contacts at t = 0 (after mj_forward): ({"A <-> B": deepest dist} for every
    geom pair deeper than `depth`, {(part, part)} = the pairs of those whose two bodies are PARTS of the same asset (same root
    body under the world / the room, neither the root itself)). Flex contacts are skipped (the pass checks
    soft items)."""
    name = lambda b: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "?"   # noqa: E731
    rooms = {b for b in range(m.nbody) if name(b) == "room"}

    def root(b):
        while m.body_parentid[b] != 0 and m.body_parentid[b] not in rooms:
            b = int(m.body_parentid[b])
        return b
    ov, sib = {}, set()
    for i in range(d.ncon):
        con = d.contact[i]
        if con.geom1 < 0 or con.geom2 < 0:        # a flex contact (no geom); soft items are checked by the pass
            continue
        if con.dist < -depth:
            b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
            r = root(b1)
            if r == root(b2) and r not in (b1, b2) and r not in rooms:
                sib.add(tuple(sorted((name(b1), name(b2)))))
            pair = " <-> ".join(sorted((name(b1), name(b2))))
            ov[pair] = min(ov.get(pair, 0.0), float(con.dist))
    return ov, sib


def mujoco_root_contact(root):
    """The <contact> element of an MJCF tree (created when the tree has none)."""
    ct = root.find("contact")
    return ct if ct is not None else ET.SubElement(root, "contact")


def _physics_copy(root):
    """A copy of the MJCF tree without textures (materials keep their rgba) and without visual-only geoms
    (class "visual") and the mesh assets only they used. Same bodies, joints, inertials and colliders."""
    import copy as _copy
    r = _copy.deepcopy(root)
    for parent in r.iter():
        for ch in list(parent):
            if ch.tag == "texture" or (ch.tag == "geom" and ch.get("class") == "visual") or (
                    ch.tag == "light" and ch.get("type") == "image"):   # its texture is gone here
                parent.remove(ch)
    for mat in r.iter("material"):
        mat.attrib.pop("texture", None)
    # The room's four moving axes (room_x / y / z / yaw) and their position drives exist
    # for the shake test (room_ops/export/mujoco_shake.py reads drive_room_*; scene.xml keeps them). The physics pass
    # (room_qc/physics.simulate, the only reader of scene_physics.xml besides the load check) never drives them, and moving
    # axes keep every island awake: here the room is a FIXED body (-27 % time; sleeping stays off).
    room_names = {"room_x", "room_y", "room_z", "room_yaw"}
    for parent in r.iter():
        for ch in list(parent):
            if (ch.tag == "joint" and ch.get("name") in room_names) or (
                    ch.tag in ("position", "motor", "general") and ch.get("joint") in room_names):
                parent.remove(ch)
    used = {g.get("mesh") for g in r.iter("geom") if g.get("mesh")}
    for asset in r.iter("asset"):
        for ch in list(asset):
            if ch.tag == "mesh" and ch.get("name") not in used:
                asset.remove(ch)
    return r


def _solid_hull(mesh):
    """RoomTwin change: MuJoCo refuses a collider whose vertices are coplanar
    ("cannot compute convex hull"; e.g. a flat screen part) and the whole room does not load. A flat hull
    gets a 2 mm thickness along its thinnest axis; any other hull is returned unchanged (upstream: mesh.convex_hull)."""
    import trimesh
    h = mesh.convex_hull
    if h.volume > 1e-9:
        return h
    v = np.asarray(mesh.vertices, float)
    _w, U = np.linalg.eigh(np.cov((v - v.mean(0)).T))
    n = U[:, 0]
    return trimesh.Trimesh(np.vstack([v - n * 0.001, v + n * 0.001])).convex_hull


def _convex_parts(mesh, name: str, out_dir: Path, decompose: bool,
                  reuse: bool = False, density: float = 300.0) -> list[Path]:
    """Colliders for one body. A convex mesh is its own collider; a concave one is decomposed.

    This is the difference between a table you can put a chair under and a table that is a solid
    block of wood from floor to top — MuJoCo collides a mesh geom as its convex hull, always.
    """
    if reuse:
        have = sorted(out_dir.glob(f"{name}_col*.obj"))
        if have:
            return have
    written: list[Path] = []
    try:
        hull = mesh.convex_hull
        convex = hull.volume <= 0 or abs(hull.volume - mesh.volume) / max(hull.volume, 1e-9) < CONVEX_TOL
    except Exception:                                   # noqa: BLE001 — degenerate mesh
        convex = True
    try:
        diagonal = float(np.linalg.norm(mesh.extents))
    except Exception:                                   # noqa: BLE001
        diagonal = 1.0
    if convex or not decompose or diagonal < MIN_DECOMP_DIAGONAL:
        path = out_dir / f"{name}_col0.obj"
        _solid_hull(mesh).export(path)
        return [path]
    # `preprocess_mode="off"` is not an optimisation, it is the difference between a collider and
    # a slightly larger object. CoACD's default voxel preprocessing remeshes at resolution 50 and
    # inflates the result by ~32% in volume, lifting a table's top surface 7.4 mm above where the
    # mesh actually ends. Every object authored to sit EXACTLY on that surface then starts 7 mm
    # inside it, and MuJoCo resolves the penetration by ejecting it: measured, that threw a chair
    # 66 cm and knocked a photo frame off a shelf onto the floor. With preprocessing off the
    # inflation is 1.7% and the top surface is exact — and it runs 3.5x faster. Voxelising is only
    # needed for meshes CoACD cannot handle directly, so it stays as the fallback.
    parts = _decompose(mesh, budget=_part_budget(mesh, density))
    if not parts:
        path = out_dir / f"{name}_col0.obj"
        _solid_hull(mesh).export(path)
        return [path]
    import trimesh
    for i, (verts, faces) in enumerate(parts):
        piece = trimesh.Trimesh(np.asarray(verts), np.asarray(faces))
        if piece.volume <= 1e-9:
            continue
        path = out_dir / f"{name}_col{i}.obj"
        piece.export(path)
        written.append(path)
    if not written:
        # RoomTwin change: when every CoACD piece had volume <= 1e-9, upstream returned
        # `[<name>_col0.obj]`, a path it never wrote -> scene.xml referenced a missing file and the room
        # did not load. Write the mesh's own hull there, the fallback this function already uses when
        # CoACD returns nothing. Upstream: return written or [out_dir / f"{name}_col0.obj"]
        path = out_dir / f"{name}_col0.obj"
        _solid_hull(mesh).export(path)
        written.append(path)
    return written


def _object_physics(room: Path, rec: dict, room_scene, node_names, placed_mesh, yaw, report: dict):
    """The physics the OBJECT states about itself, placed where the room put it — or None.

    This is the difference between a room that is sim-ready and one that merely renders. Without
    it the exporter has to invent every physical number at the last moment from a category table
    and a bounding box: one friction for the whole building, a mass shared out by nothing, a
    hinge pivot guessed from the shape of the leaf. The generated object already knows all three,
    was gated by a solver before it was placed, and carries the answer in a sidecar beside it.

    Returns None — and says why in `report` — whenever the sidecar is missing, unreadable, or
    cannot be matched to the placed geometry. Each of those is a real condition and none of them
    should stop the export: the caller falls back to deriving physics from the placed mesh, which
    is what every room built before this existed already did.
    """
    import trimesh

    source = rec.get("source_glb")
    if not source:
        # Authored straight into `Room.py` — a mug, a cable, a length of trunking — so there is no
        # object package and never was one. That is expected, but it is NOT free: everything
        # physical about this body is about to be invented from a category table and a CoACD run.
        # It used to return here without recording anything, which made the difference invisible:
        # an authored room reported an empty `no_sidecar` while more than half its colliders had
        # been derived at export time, and the stage's warning is keyed on that list.
        report.setdefault("authored_no_package", []).append(rec.get("handle") or "?")
        return None
    name = Path(source).stem
    sim_dir = sim_assets.sidecar_dir(room, name)
    if sim_dir is None:
        report.setdefault("no_sidecar", []).append(name)
        return None
    try:
        model = sim_assets.load(sim_dir / f"{name}.physics.json")
    except Exception as exc:                            # noqa: BLE001 — a bad sidecar is not fatal
        report.setdefault("unreadable_sidecar", []).append(f"{name}: {exc}")
        return None

    object_glb = room.parent / "room_preview" / "Object" / f"{name}.glb"
    if not object_glb.is_file():
        report.setdefault("no_object_glb", []).append(name)
        return None
    try:
        transform = sim_assets.placement_transform(trimesh.load(str(object_glb)), room_scene,
                                                   node_names)
    except Exception as exc:                            # noqa: BLE001
        report.setdefault("unplaceable", []).append(f"{name}: {exc}")
        return None
    if transform is None:
        # NO NODE NAME SURVIVED. An object placed more than once — four chairs from one cluster —
        # has every node renamed for every instance after the first, and a cluster whose own parts
        # already repeat has nothing unique inside its own file either. The placement still has a
        # known shape, so it is recovered from the geometry and the SHELL's yaw instead. Rejecting
        # here would have left exactly the objects a room has several of collided by guesswork.
        transform = sim_assets.placement_from_bbox(model, placed_mesh, yaw)
        if transform is None:
            report.setdefault("unplaceable", []).append(f"{name}: no node matched the room glb")
            return None
        report.setdefault("placed_by_geometry", []).append(name)

    placed = sim_assets.place(model, transform)
    if not placed.links:
        report.setdefault("no_colliders", []).append(name)
        return None
    # PROVE THE PLACEMENT before trusting it. The transform is derived from ONE node (or from two
    # bounding boxes), so a room that had moved the object's parts relative to each other would be
    # silently mis-collided. The colliders are a decomposition of the same geometry the room is
    # holding, so their union has to land on THE PLACED MESH — not on `room_layout.json`'s bbox for
    # the handle, which covers everything grouped under it and is 20 cm larger on a table the
    # author hung nothing on. Comparing against the wrong box rejected a correct placement.
    world = trimesh.util.concatenate([piece for link in placed.links.values()
                                      for piece in link.colliders])
    reference = np.asarray(placed_mesh.bounds, dtype=float)
    span = float(np.max(reference[1] - reference[0])) or 1.0
    error = float(np.abs(np.asarray(world.bounds, dtype=float) - reference).max())
    if error > max(0.05, 0.08 * span):
        report.setdefault("placement_rejected", []).append(
            f"{name}: colliders land {error:.3f} m from the placed mesh")
        return None
    report.setdefault("from_sidecar", []).append(name)
    return placed


def _wall_segments(wall: dict, openings: list[dict], floor_z: float,
                   room_centre: np.ndarray | None = None,
                   room_height: float | None = None) -> list[tuple]:
    """One wall minus its openings -> the boxes that are left.

    A wall carrying a door is not a box: it is two jambs and a lintel. Emitting it whole gives the
    room a door-shaped hole in the render and a solid wall in the physics, so the door cannot open
    and nobody can walk through — the single most obvious way for a "simulation-ready" room to be
    nothing of the kind.
    """
    start = np.asarray(wall["start"], dtype=float)
    end = np.asarray(wall["end"], dtype=float)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 1e-6:
        return []
    along = delta / length
    yaw = math.atan2(along[1], along[0])
    measured = float(wall.get("thickness", 0.1))
    thickness = max(measured, MIN_WALL_THICKNESS)
    # Thicken AWAY from the room. Growing a 0.1 mm plane symmetrically pushes 4.5 cm of new wall
    # into the room, swallowing every skirting board, socket and shelf that was flush against it —
    # measured, that threw the settle drift from 0.9 mm to 2.9 m. The inner face is where the scan
    # put it and must not move; only the outside is invented.
    # 2 mm of setback, always. The authored room mounts its wall panels, dados and splashbacks
    # FLUSH against the wall plane, and a box whose face is exactly on that plane is coplanar with
    # them — two surfaces at the same depth, which the renderer resolves per-pixel and draws as a
    # dithered band across the wall. It reads as dirty plaster and survives any amount of shadow
    # map or anti-aliasing, because it is not a shadow or an edge. Retreating the wall by less than
    # its own render precision puts every panel unambiguously in front of it.
    setback = 0.002
    outward = np.zeros(2)
    if room_centre is not None:
        normal = np.array([along[1], -along[0]])
        mid_wall = (np.asarray(wall["start"], float) + np.asarray(wall["end"], float)) / 2.0
        sign = 1.0 if float(np.dot(normal, mid_wall - room_centre[:2])) > 0 else -1.0
        grow = (thickness - measured) / 2.0 if thickness > measured else 0.0
        outward = normal * sign * (grow + setback)
    # This capture records no wall height at all, and the old fallback of a flat 2.5 m left every
    # wall 20 cm short of a 2.707 m ceiling — a room with a gap running round the top of it, which
    # reads from above as a doll's house with low walls. The room's own floor-to-ceiling distance
    # is the right default: it is measured, and it is what a wall in that room actually is.
    height = float(wall.get("height") or 0.0) or float(room_height or 2.5)

    spans = []
    for o in openings:
        half = o["width"] / 2.0
        t0, t1 = o["offset"] - half, o["offset"] + half
        sill = float(o.get("sill", 0.0))
        spans.append((max(0.0, t0), min(length, t1), sill, sill + float(o["height"])))
    spans.sort()

    boxes = []

    def box(t0, t1, z0, z1):
        if t1 - t0 < 0.02 or z1 - z0 < 0.02:
            return
        mid = start + along * ((t0 + t1) / 2.0) + outward
        boxes.append(((float(mid[0]), float(mid[1]), floor_z + (z0 + z1) / 2.0),
                      ((t1 - t0) / 2.0, thickness / 2.0, (z1 - z0) / 2.0), yaw))

    cursor = 0.0
    for t0, t1, z0, z1 in spans:
        box(cursor, t0, 0.0, height)          # full-height pier before the opening
        box(t0, t1, 0.0, z0)                  # under the sill (a window's spandrel)
        box(t0, t1, z1, height)               # the lintel above it
        cursor = max(cursor, t1)
    box(cursor, length, 0.0, height)
    return boxes


def _quat_z(yaw: float) -> str:
    return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"


def export(room: Path, out: Path | None = None, *, decompose: bool = True,
           reuse_meshes: bool = False, unweld=None, physics_from: Path | None = None,
           physics_only: bool = False, physical_props: Path | None = None, soft_rigid: bool = False,
           look: bool = True) -> Path:
    """Write `<out>/scene.xml` + `meshes/` from an authored room. Returns the xml path.

    RoomTwin change (physics pass; the upstream path passes neither argument, output unchanged):
    `unweld` = "all" or a set of handles: floor-standing SCENERY without joints is exported FREE instead of pinned (the
    physics pass room_qc/physics.py probes it); `physics_from` = a room_qc physics_pass.json: its `unwelded` (scenery found
    at rest when free) are exported free, its `joint_limits` (joint -> free [lo, hi] around the closed pose, None = keep)
    replace the recipe range of a joint a neighbour blocks."""
    _pp: dict = {}
    if physics_from is not None and Path(physics_from).is_file():
        _pp = json.loads(Path(physics_from).read_text(encoding="utf-8"))
        if unweld is None:
            unweld = set(_pp.get("unwelded") or [])
    _joint_limits = {k: v for k, v in (_pp.get("joint_limits") or {}).items() if v}
    import trimesh

    room = Path(room).resolve()
    preview = room.parent / "room_preview"
    layout_path = preview / "room_layout.json"
    glb = preview / "Room.glb"
    for p in (room / "Room.py", layout_path, glb):
        if not p.is_file():
            raise SystemExit(f"missing {p} — build the room first (compile_room)")

    out = Path(out) if out else (room.parent / "mujoco")
    meshes = out / "meshes"
    # Decomposing 130 bodies costs ~25 minutes, and every XML-level fix would otherwise pay it
    # again. The meshes depend only on the room's geometry, so they are reusable across any number
    # of iterations on the scene structure.
    if out.exists() and not reuse_meshes:
        shutil.rmtree(out)
    meshes.mkdir(parents=True, exist_ok=True)

    _material_name.__dict__.pop("seen", None)   # a fresh registry per export
    global _LOOK_ON   # look transfer: fresh stash per export
    _LOOK_ON = bool(look) and not physics_only   # the physics copy drops textures: no look maps for the pass
    _PBR.clear()
    _EXT.clear()
    _S3_DECIDED.clear()
    try:   # the items stage 3 decided glass / not glass for (rows of <room>/appearance.json)
        _S3_DECIDED.update(str(it["id"]) for it in (json.loads((room / "appearance.json").read_text(encoding="utf-8"))
                                                    .get("items") or []) if it.get("kind") == "object" and it.get("id"))
    except (OSError, ValueError):
        pass
    LOOK_STATS.clear()
    LOOK_TEX.clear()
    if _LOOK_ON:
        _EXT.update(_glb_extensions(glb))
    shell = _load_shell(room)
    floor_z = float(shell.get("floor_z", 0.0))
    ceiling_z = float(shell.get("ceiling_z", floor_z + 2.5))
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    _bounds = layout.get("bounds") or {}
    lo = np.asarray(_bounds.get("min") or [-3, -3, floor_z], dtype=float)
    hi = np.asarray(_bounds.get("max") or [3, 3, ceiling_z], dtype=float)
    mid = (lo + hi) / 2.0
    records = {o["handle"]: o for o in layout["objects"]}
    parts, room_scene = _bodies_from_glb(glb, set(records))

    mujoco = ET.Element("mujoco", model=layout.get("scene", "room"))
    # `texturedir` as well as `meshdir`: MuJoCo resolves texture files against their OWN search
    # path, which defaults to the model's directory, so meshes and their textures living together
    # in one folder is not enough to make them both resolve.
    ET.SubElement(mujoco, "compiler", angle="radian", meshdir="meshes", texturedir="meshes",
                  autolimits="true")
    ET.SubElement(mujoco, "option", timestep=f"{TIMESTEP:g}", integrator="implicitfast")
    # One user slot per actuator, so an authored joint can carry the velocity limit its recipe
    # stated. MuJoCo rejects a `user` attribute outright unless the space for it is declared here.
    ET.SubElement(mujoco, "size", nuser_actuator="1")
    # MuJoCo's offscreen framebuffer defaults to 640x480, and a Renderer larger than it raises
    # rather than downscaling. A room is worth looking at at more than VGA.
    visual = ET.SubElement(mujoco, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    # MuJoCo has no bounced light, and a cutaway removes the walls that would have bounced it. The
    # authored lamps then light only what they point at and everything else is black. The headlight
    # is the stand-in for the light a real room gets from its own surfaces; it is deliberately
    # strong on ambient and weak on specular so it fills without flattening the authored lamps.
    # Dimmer than the first attempt: 0.45 ambient washed every authored colour towards white, so
    # the beige walls and the blue carpet both drifted grey. It is a fill for the light MuJoCo
    # cannot bounce, not a substitute for the lamps.
    # Lower than before so the lamps and daylight above actually shape the room. A high ambient
    # flattens everything to the same brightness, which is the other way a render says "synthetic".
    ET.SubElement(visual, "headlight", ambient="0.25 0.25 0.263", diffuse="0.18 0.18 0.18",
                  specular="0.03 0.03 0.03")
    ET.SubElement(visual, "map", shadowclip="6", shadowscale="0.6")
    # QUALITY. MuJoCo defaults to a 1024 px shadow map and 4x multisampling, and at 1024 the shadow
    # map cannot resolve a room: the depth comparison lands between texels and scatters dark
    # speckles over every wall — the "dirty" mottling on the plaster in every frame so far was
    # shadow acne, not a texture. 4096 gives roughly 4 cm of shadow resolution across a 5 m room,
    # and 8x samples clean up the geometry edges that make a render look like a render.
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="8",
                  numslices="28", numstacks="16")
    default = ET.SubElement(mujoco, "default")
    # `solref` time constant of 0.004 s is exactly 2x the 0.002 s timestep — the hard floor of what
    # MuJoCo can integrate, and at that stiffness contacts buzz. The buzz pumps energy in, and
    # furniture that should not move at all creeps: a chest of drawers slid 62 cm under a 3 m/s^2
    # shake when breaking its friction needs nearly 9. Five timesteps of compliance costs a
    # millimetre of penetration and stops the scene inventing motion that no force produced.
    # 0.9 is a rubber-on-concrete coefficient. Furniture on carpet or vinyl is nearer 0.5, and the
    # difference decides the whole character of a shake: at 0.9 a 5 kg chair needs 8.8 m/s^2 before
    # it will move at all, so any shake gentle enough to leave the room standing left every chair
    # welded to the floor. At 0.55 it starts to slide around 5.4 — a strong tremor, which is what a
    # shake that visibly moves furniture should be.
    ET.SubElement(default, "geom", condim="4", friction="0.55 0.03 0.005",
                  solref="0.01 1", solimp="0.9 0.95 0.001")
    ET.SubElement(ET.SubElement(default, "default", {"class": "visual"}),
                  "geom", group="2", contype="0", conaffinity="0", density="0")
    ET.SubElement(ET.SubElement(default, "default", {"class": "collision"}), "geom", group="3")

    asset = ET.SubElement(mujoco, "asset")
    world = ET.SubElement(mujoco, "worldbody")
    # THE ROOM ITSELF IS A BODY. Oscillating gravity shakes the contents while the walls stand
    # perfectly still, which is not an earthquake — it is a room where physics changed direction.
    # A mocap body is MuJoCo's kinematically-driven rigid body: infinitely heavy, contacts resolved
    # normally, position set from outside each step. Driving it moves the walls, the floor and
    # everything bolted to them together, and the free objects then slide because the FLOOR moved
    # under them — which is also what finally makes a hung door swing, since its frame is what is
    # being shaken.
    # NOT a mocap body. A mocap body is teleported each step, so its children are dragged along
    # kinematically and never feel the acceleration: the free objects still slide (the floor pushes
    # them through contact) but a hung door simply travels with its frame and never swings, because
    # no torque ever reaches the hinge. Three slide joints driven by stiff position servos put the
    # room's motion INSIDE the dynamics instead, so the frame really accelerates and the leaf
    # really swings. The mass is set far above the room's contents so nothing inside can shove it.
    # `gravcomp="1"`: the room is held by position servos, and a servo sags by mg/kp under load —
    # 50 t on kp=2e7 is 2.45 cm, and the whole room with everything in it sank by exactly that,
    # reporting a 2.3 cm "settle drift" for every object in the building. Compensating gravity on
    # the room alone leaves its contents falling normally.
    room_body = ET.SubElement(world, "body", name="room", pos="0 0 0", gravcomp="1")
    ET.SubElement(room_body, "inertial", pos="0 0 0", mass="50000", diaginertia="50000 50000 50000")
    for axis, name in (("1 0 0", "room_x"), ("0 1 0", "room_y"), ("0 0 1", "room_z")):
        ET.SubElement(room_body, "joint", name=name, type="slide", axis=axis,
                      limited="false", damping="200")
    # AND A TWIST. Three sliding axes move every object in the room by the same vector at the same
    # instant, so the whole contents translate together and only differences in friction separate
    # them. A real building also rotates about its vertical, and that is what makes the far corner
    # of a room move further than the middle — the motion objects actually feel is different
    # depending on where they stand.
    ET.SubElement(room_body, "joint", name="room_yaw", type="hinge", axis="0 0 1",
                  limited="false", damping="400")

    synthesised_lights = 0
    lights = layout.get("lights") or []
    if not lights:
        # NO AUTHORED LIGHTING. Only a room whose authoring pass was asked for it records its
        # luminaires; every earlier room has none, and a single fill lamp lights a patch of floor
        # and leaves the walls in hard-edged darkness — which reads as holes in the walls rather
        # than as an unlit room. A plain grid of neutral downlights is not the room's real lighting
        # and does not pretend to be; it is enough to SEE the room, which is the point of a viewer.
        span_x, span_y = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        for ix in (0.3, 0.7):
            for iy in (0.3, 0.7):
                lights.append({
                    "name": f"auto_{ix}_{iy}".replace(".", ""),
                    "position": [lo[0] + ix * span_x, lo[1] + iy * span_y, ceiling_z - 0.12],
                    "power_watts": 26.0, "color_temperature_kelvin": 4000})
        synthesised_lights = len(lights)

    for lamp in lights:
        pos = lamp.get("position") or [0, 0, 0]
        rgb = _kelvin_rgb(lamp.get("color_temperature_kelvin") or 4000)
        # MuJoCo has no photometry: watts only order the lamps by strength. 60 W is taken as full.
        gain = max(0.25, min(1.0, float(lamp.get("power_watts") or 30.0) / 60.0))
        # AIM THE CONE SO IT LANDS ON THE FLOOR AND NOT ON A WALL. MuJoCo fits ONE shadow map across
        # a spot's whole cone, and where that cone meets a surface at a shallow angle the map's depth
        # comparison starts failing against the very surface it measured — a dithered band up the
        # wall. It is not fixed by a bigger shadow map (4096, 8192 and 16384 measure identically),
        # nor by cleaner textures, nor by more anti-aliasing, because none of them touch the cause.
        # Widening the cone only feeds it: at the 160 degrees this once used, every light grazed
        # every wall in the room.
        #
        # A cone whose footprint stops short of the walls cannot graze one. Its floor radius is
        # h*tan(theta/2), so asking for a radius equal to the light's own distance from the nearest
        # wall gives theta = 2*atan(d/h) — which is self-tuning: a lamp in the middle of a small room
        # opens up, and one close to a wall in a big room closes down, both landing on the floor. The
        # clamp keeps it a plausible fitting either way, and what the narrower cone stops reaching is
        # picked up by the directional fills below, which write no shadow map and so cannot band.
        height = max(0.5, float(pos[2]) - floor_z)
        to_wall = min(abs(float(pos[0]) - lo[0]), abs(hi[0] - float(pos[0])),
                      abs(float(pos[1]) - lo[1]), abs(hi[1] - float(pos[1])))
        # 0.8, not 1.0: a footprint that reaches exactly to the wall still grazes its foot, which is
        # where the shadow map fails. Stopping the cone short of the skirting is what actually keeps
        # the wall out of it.
        cutoff_deg = max(45.0, min(75.0,
                                   2.0 * math.degrees(math.atan2(0.8 * max(to_wall, 0.2), height))))
        ET.SubElement(world, "light", name=lamp.get("name", "lamp").replace(" ", "_"),
                      pos=" ".join(f"{v:.4f}" for v in pos), dir="0 0 -1",
                      diffuse=" ".join(f"{c * gain:.3f}" for c in rgb),
                      specular="0.15 0.15 0.15", directional="false",
                      castshadow="true",
                      # A MuJoCo light is a SPOT with a 45 degree cone by default, so a ceiling
                      # panel aimed down lit the floor and left every wall black — the room read as
                      # furniture floating in a void. A real luminaire in a real room throws light
                      # at the walls too, and the walls are most of what you look at.
                      # exponent 0: `exponent=1` tapers towards the cone edge and drew a hard
                      # diagonal line across every wall. A room lamp does not have an edge, and
                      # quadratic falloff over 4 m of room only darkens the far wall.
                      cutoff=f"{cutoff_deg:.1f}", exponent="0", attenuation="1 0 0")
    # A dim fill INSIDE the room, not above its roof: the first export put a single lamp at z = 3
    # on a room whose ceiling is at z = 1.1, so the only thing lighting the interior was MuJoCo's
    # default headlight. It is a fill, not the lighting — the authored lamps above are that.
    # DIRECTIONAL fill, because a spot cannot light a wall. MuJoCo clamps a spotlight's cutoff to
    # 90 degrees, so a ceiling lamp aimed down covers a downward hemisphere and every wall top sits
    # exactly at the cone edge — which rendered as a hard black band across the upper half of every
    # wall and read as holes in the room. A directional light has no cone and no position: it lights
    # whatever faces it, walls included. Two of them, from opposite quarters, so no wall is missed.
    # FOUR fills, one per quarter of the compass. Two left the walls facing away from both in a
    # black band: a directional light illuminates only surfaces turned towards it, and a room has
    # walls pointing every way. Four at 90 degrees apart means every wall faces one of them, and
    # each can then be dim enough not to wash the room flat.
    for i in range(4):
        azimuth = math.radians(45 + 90 * i)
        ET.SubElement(world, "light", name=f"fill_{i}", directional="true",
                      dir=f"{math.cos(azimuth):.4f} {math.sin(azimuth):.4f} -0.55",
                      diffuse="0.40 0.40 0.412", specular="0.01 0.01 0.01", castshadow="false")
    # UPWARD fill. Every other light in the room points down, and a ceiling faces down — so nothing
    # lit it and it rendered black in every frame. In a real room the ceiling is lit almost entirely
    # by light bounced up off the floor, which MuJoCo cannot do, so it is supplied directly.
    ET.SubElement(world, "light", name="bounce", directional="true", dir="0.1 0.1 0.99",
                  diffuse="0.20 0.20 0.19", specular="0 0 0", castshadow="false")

    # DAYLIGHT, aimed the way the room's own windows face. In every scanned room the windows are
    # the dominant source and the reason one side of it is bright — a uniform interior fill makes
    # any room look like a showroom. The direction comes from the wall each window is cut into,
    # pointing INTO the room, so the light arrives through the glass rather than from nowhere.
    inward = np.zeros(2)
    for opening in (shell.get("openings") or {}).values():
        if opening.get("type") != "window":
            continue
        wall = (shell.get("walls") or {}).get(opening.get("wall") or "")
        if not wall:
            continue
        start = np.asarray(wall["start"], dtype=float)
        end = np.asarray(wall["end"], dtype=float)
        along = end - start
        norm = float(np.linalg.norm(along))
        if norm < 1e-6:
            continue
        along /= norm
        normal = np.array([along[1], -along[0]])
        centre_wall = (start + end) / 2.0
        if float(np.dot(normal, mid[:2] - centre_wall)) < 0:
            normal = -normal                    # always the side the room is on
        inward += normal
    if np.linalg.norm(inward) > 1e-6:
        inward /= np.linalg.norm(inward)
        ET.SubElement(world, "light", name="daylight", directional="true",
                      dir=f"{inward[0]:.4f} {inward[1]:.4f} -0.45",
                      diffuse=" ".join(f"{c:.3f}" for c in
                                       (v * 0.55 for v in _kelvin_rgb(6500))),
                      # NO SHADOW from this one. It is a directional light standing in for the sun,
                      # which means it arrives from outside and above — and the ceiling slab is in
                      # the way, so it cast a hard horizontal shadow across the top of every wall
                      # that looked exactly like the walls being cut off half way up. Real daylight
                      # comes through the window, under the ceiling; a shadowless fill from the
                      # window's direction is the honest approximation. The lamps below the ceiling
                      # still cast, so objects keep their shadows.
                      specular="0.06 0.06 0.06", castshadow="false")

    # Colour by KIND, not by appearance. The exported meshes carry no materials, so an untinted
    # scene renders as one grey mass in which nothing can be seen to move. Tinting the bodies that
    # can move against the structure that cannot turns the shake from a grey blur into a readable
    # result: if anything grey moves, the export is wrong.
    ET.SubElement(asset, "material", name="mat_free", rgba="0.85 0.55 0.25 1")
    ET.SubElement(asset, "material", name="mat_fixed", rgba="0.55 0.60 0.68 1")
    ET.SubElement(asset, "material", name="mat_moving", rgba="0.30 0.65 0.45 1")

    stats = {"structure": 0, "free": 0, "attached": 0, "articulated": 0, "colliders": 0,
             "skipped": [], "synthesised_lights": synthesised_lights}
    # the VLM's per-object physical properties (see _physical_props); {} = none, nothing below changes
    _props, stats["physical_props_file"] = _physical_props(room, physical_props)
    stats["physical_props"] = {}
    # A moving part overlaps the thing it moves within — that is what "fits" means, not a defect.
    excludes: list[tuple[str, str]] = []
    actuated: list[tuple[str, float, float]] = []      # (joint, effort, velocity) from a sidecar
    placed: list[tuple[str, "np.ndarray", "np.ndarray", bool]] = []
    hangings: list[tuple[str, float]] = []

    # ── structure: exact boxes from the SHELL, with the openings taken out ────
    by_wall: dict[str, list] = {}
    for oid, o in (shell.get("openings") or {}).items():
        by_wall.setdefault(o.get("wall", ""), []).append(o)
    def structural_material(handle: str, fallback: str) -> str:
        """The material the room was AUTHORED with, not one invented here.

        Walls and the floor are rebuilt as boxes from the SHELL, and the first version painted them
        a hardcoded grey and blue. They are the two largest surfaces in any frame, so that one
        shortcut threw away more of the room's appearance than every prop put together — including
        the floor's fetched 1024x1024 carpet PBR.
        """
        meshes_for = [m for _n, m, _t in (parts.get(handle) or [])]
        if not meshes_for:
            return fallback
        return _material_name(asset, _material_spec(meshes_for[0]), fallback, meshes,
                              reuse_meshes, structural=True)

    wall_points = [p for w in (shell.get("walls") or {}).values() for p in (w["start"], w["end"])]
    room_centre = (np.asarray(wall_points, dtype=float).mean(axis=0) if wall_points
                   else np.zeros(2))
    for wid, wall in (shell.get("walls") or {}).items():
        wall_mat = structural_material(wid, "mat_fixed")
        for i, (pos, size, yaw) in enumerate(_wall_segments(wall, by_wall.get(wid, []), floor_z,
                                                            room_centre,
                                                            ceiling_z - floor_z)):
            ET.SubElement(room_body, "geom", name=f"{wid}_{i}", type="box",
                          pos=" ".join(f"{v:.4f}" for v in pos),
                          size=" ".join(f"{v:.4f}" for v in size),
                          quat=_quat_z(yaw), material=wall_mat, group="1")
            stats["structure"] += 1

    verts = np.asarray((shell.get("floor") or {}).get("verts") or [], dtype=float)
    if len(verts):
        lo, hi = verts[:, :2].min(axis=0), verts[:, :2].max(axis=0)
        centre = (lo + hi) / 2.0
        half = np.maximum((hi - lo) / 2.0, 0.05)
        # The slab sits BELOW `floor_z`, not straddling it. Objects were authored with their
        # undersides exactly on that plane, so a slab centred on it puts every one of them 5 cm
        # inside the floor — and MuJoCo resolves that penetration by launching them. The first
        # export did exactly that: Bag0 travelled 2.09 m before the shake even started.
        for name, handle, z in (("floor", "Floor0", floor_z - 0.05),
                                ("ceiling", "Ceiling0", ceiling_z + 0.05)):
            # Walls in group 1 and the ceiling in group 0, so a renderer can drop either and look
            # into the room. They stay in the model and keep colliding — a cutaway is a VIEW, and a
            # room whose walls stop existing when you look at it is not the room being simulated.
            # NOT group 5: MuJoCo's default `geomgroup` is [1,1,1,1,1,0], so group 5 is invisible
            # unless a viewer turns it on. Every render came back with the walls missing and no
            # error to explain it — they were being hidden by a default, not by any flag.
            # COLLISION ONLY. The floor is a 54-vertex polygon and the room is rotated, so the
            # axis-aligned box that contains it spills well outside the walls — the carpet ran out
            # past the building. A box is still the right CONTACT surface (flat, exact, cheap), so
            # it stays as an invisible collider and the visible floor is the real polygon below.
            ET.SubElement(room_body, "geom", name=name, type="box",
                          pos=f"{centre[0]:.4f} {centre[1]:.4f} {z:.4f}",
                          size=f"{half[0]:.4f} {half[1]:.4f} 0.05",
                          group="3", rgba="0.5 0.5 0.5 0")
            # FACE THE ROOM. A ceiling slab exported from Blender keeps the normals it was built
            # with, which point up and out of the building; seen from inside, every face is a back
            # face and shades black no matter what light is in the room. The floor has the same
            # problem upside down. Flipping any surface whose average normal points away from the
            # room makes it a surface the room can see.
            surface = []
            for _n, mesh, _t in (parts.get(handle) or []):
                converted = _glb_to_shell(mesh)
                want_up = name == "floor"
                try:
                    mean_z = float(np.asarray(converted.face_normals)[:, 2].mean())
                    if (mean_z < 0) if want_up else (mean_z > 0):
                        converted.invert()
                except Exception:                       # noqa: BLE001 — no normals to judge by
                    pass
                surface.append(converted)
            for suffix, _grp, spec in _material_groups(
                    surface, f"{name}_surface", meshes, reuse_meshes):
                ET.SubElement(asset, "mesh", name=suffix, file=f"{suffix}.obj", inertia="shell")
                ET.SubElement(room_body, "geom", {
                    "class": "visual", "type": "mesh", "mesh": suffix,
                    # `structural=True`: the floor and ceiling SURFACES come through here, not
                    # through `structural_material` which the walls use, so they were the one part
                    # of the shell never getting their unobserved regions filled. A scan sees very
                    # little of a floor it is standing on — 41% of Airbnb's and 61% of fallside's
                    # carpet textures were empty — and that void renders as black flooring.
                    "material": _material_name(asset, spec, "mat_fixed", meshes, reuse_meshes,
                                               structural=True),
                    # Group 0, NOT 4. MuJoCo's default geomgroup is [1,1,1,0,0,0]: groups 3, 4 and
                    # 5 are all off unless a viewer turns them on. The walls were invisible in group
                    # 5 for the same reason and were moved to 1; the ceiling was left in 4 and went
                    # on rendering as a black void above the walls through three separate attempts
                    # to fix it as a lighting and then a normals problem. Only 0, 1 and 2 are drawn.
                    "group": "0" if name == "ceiling" else "2"})
            stats["structure"] += 1

    # ── objects ──────────────────────────────────────────────────────────────
    obj_dir = preview / "Object"
    # The yaw `build_room` fitted each asset with. `room_layout.json` records a pose but not this,
    # and without it an object whose node names did not survive the room build cannot be placed.
    shell_objects = shell.get("objects") or {}
    for handle, rec in sorted(records.items()):
        category = rec.get("category", "")
        if category in STRUCTURE:
            continue                                    # already emitted as exact boxes
        pieces = parts.get(handle) or []
        if not pieces:
            stats["skipped"].append(handle)
            continue

        source = rec.get("source_glb")
        placed_mesh = trimesh.util.concatenate([_glb_to_shell(m) for _n, m, _t in pieces])
        # the checked VLM properties of this object (keyed by its source glb stem = the stage-2 object name)
        checked = None
        if _props:
            _entry = _props.get(Path(source).stem) if source else None
            checked = _checked_props(_entry or _props.get(handle), rec["size"], category, mesh=placed_mesh)
            if checked is not None:
                stats["physical_props"][handle] = checked
        physics = _object_physics(room, rec, room_scene, [n for n, _m, _t in pieces], placed_mesh,
                                  math.radians(float(shell_objects.get(handle, {}).get("yaw", 0.0))),
                                  stats)
        joints = {}
        if physics is None and source:
            # No sidecar to read, so fall back to the raw articulation extras: the four numbers a
            # build recipe wrote onto the node. They say which parts move and about what axis, and
            # nothing about mass, friction or where the pivot is.
            joints = _articulation(obj_dir / Path(source).name)

        centre = np.asarray(rec["center"], dtype=float)
        # Match a node to its articulated part by PREFIX, not equality. The room builder appends a
        # hex suffix to any node name it has seen before — the door leaf arrives as
        # `door_leaf_20cf2a` and `door_leaf_f03ab9`, the window's sashes likewise. Only `Lift_Top`
        # happened to be unique, so exact matching articulated the desk and silently left the door
        # and both window sashes welded shut: the joints existed in the source and reached nothing.
        # One part can also own SEVERAL nodes, so they are grouped rather than overwriting.
        moving: dict[str, list] = {}
        fixed = []
        if physics is not None:
            by_node = {n: (m, t) for n, m, t in pieces}
            for link, owned in sim_assets.assign_nodes(list(by_node), physics.model).items():
                # A link the placement could not give colliders to is welded into the carcass
                # rather than emitted as a body that would fall through everything it touches.
                if link == physics.model.root or link not in physics.links:
                    fixed.extend((n, by_node[n][0]) for n in owned)
                else:
                    moving[link] = [by_node[n] for n in owned]
        else:
            for node_name, mesh, node_t in pieces:
                key = None
                for candidate in joints:
                    if node_name == candidate or node_name.startswith(candidate + "_"):
                        if key is None or len(candidate) > len(key):
                            key = candidate
                if key is not None:
                    moving.setdefault(key, []).append((mesh, node_t))
                else:
                    fixed.append((node_name, mesh))

        # INFER what the authoring pass did not declare. `attached_to` only exists in rooms
        # authored to declare it; a room that was not has none, and without it a
        # wall-mounted television is a free rigid body that falls off the wall on the first step —
        # measured, MIL-Meeting's `Television0` dropped 95 cm before the shake even started. The
        # test is the one `scene_init/layout` already uses for the same question: a category that
        # CAN hang, a bottom clearly off the floor, and a wall actually within reach. All three,
        # so a cabinet standing in the middle of a room is still a cabinet standing on the floor.
        hung = None
        if not rec.get("attached_to") and not rec.get("rests_on"):
            # NOTHING UNDER IT MEANS SOMETHING HOLDS IT. Enumerating mountable categories was a
            # losing game — after downlights came alarms, fire blankets and exit signs, and the
            # next room would bring something else. The general fact is simpler: an object whose
            # underside is well clear of the floor and has nothing beneath it is not standing, it
            # is FIXED, whatever it happens to be called. Anything with a surface under it is left
            # free to stand, fall or be knocked over as normal.
            bottom = float(rec["center"][2]) - float(rec["size"][2]) / 2.0
            if _in_category(category, FABRIC):
                hung = "fabric"                          # part of the building, not an object in it
            elif bottom - floor_z > 0.30 and not _supported_from_below(rec, records):
                top = float(rec["center"][2]) + float(rec["size"][2]) / 2.0
                hung = "ceiling" if ceiling_z - top < CEILING_GAP else "wall"
            if hung:
                stats.setdefault("inferred_attached", []).append(f"{handle}->{hung}")

        # A hanging is NOT static: it is a free body held by a weld that the shake can break.
        hanging = (category in HANGING and (rec.get("attached_to") or hung)
                   and not moving and category not in OPENING)
        # Scenery: floor-standing furniture, pinned because that is what it is, not because it
        # happened to be given a door. See `SCENERY`.
        scenery = (not hanging and _in_category(category, SCENERY)
                   and float(rec["center"][2]) - float(rec["size"][2]) / 2.0 - floor_z
                   < SCENERY_FLOOR_GAP)
        if scenery and not moving and unweld is not None and (unweld == "all" or handle in unweld):
            scenery = False                              # probed / found stable free (physics pass)
            stats.setdefault("unwelded", []).append(handle)
        if scenery:
            stats.setdefault("scenery", []).append(handle)
        # Trim is static whatever the layout says about it — including an authored `rests_on`,
        # which is the one claim that otherwise skips every other test above.
        trim = not hanging and _in_category(category, TRIM)
        if trim and not (rec.get("attached_to") or hung):
            stats.setdefault("trim_pinned", []).append(handle)
        static = (not hanging and (bool(rec.get("attached_to")) or bool(hung)
                                   or category in OPENING or bool(moving) or scenery or trim))
        # a soft item the VLM named (and code kept soft) that would be a FREE body becomes a flex instead; anything
        # held (attached / hung / scenery / articulated / opening) stays rigid whatever the answer said.
        if checked is not None and checked["kind"] != "rigid":
            if static or hanging:
                checked["flags"]["kind"] = "soft answer kept rigid: the object is held (attached / scenery / joints)"
            elif soft_rigid:   # agent-loop rounds use a rigid proxy (fast); flex in the gate check / final export
                checked["flags"]["kind"] = "soft item as a rigid proxy (--soft-rigid: placement-loop round)"
            elif _emit_soft(world, handle, placed_mesh, checked, stats,
                            rest=soft_rest(room, source, placed_mesh) if checked["kind"] == "soft_volume" else None,
                            rgba=_soft_rgba([m for _n, m, _t in pieces])):
                checked["emitted"] = "flexcomp"
                continue
            else:
                checked["flags"]["kind"] = "soft answer kept rigid: no closed, well-conditioned proxy (see soft_fallback_rigid)"
        if checked is not None:
            checked.setdefault("emitted", "rigid body")
            if physics is not None and not static:
                # the sidecar's own masses (occupancy-derived) are rescaled to the checked total; inertia scales with it
                _total = sum(float(l.mass) for l in physics.links.values()) or 1.0
                _f = float(checked["mass_kg"]) / _total
                for _l in physics.links.values():
                    _l.mass = float(_l.mass) * _f
                    _l.inertia = np.asarray(_l.inertia, dtype=float) * _f
                    if checked.get("friction") is not None:
                        _l.friction = float(checked["friction"])
                checked["sidecar_mass_scale"] = round(_f, 4)
        body_attrs = {"name": handle, "pos": " ".join(f"{v:.4f}" for v in centre)}
        # A free object hangs off the world; anything fixed to the structure hangs off the ROOM, so
        # it travels with the walls when they move instead of being left behind in mid-air.
        body = ET.SubElement(world if not static else room_body, "body", **body_attrs)
        if not static:
            ET.SubElement(body, "freejoint", name=f"{handle}_free")
            stats["free"] += 1
            placed.append((handle, np.asarray(rec["center"], float),
                           np.asarray(rec["size"], float), bool(hanging)))
            if hanging:
                # THE NAIL, not the whole back of the frame. The body origin is the object's own
                # centre, so its top edge is half its height above that; pulled 10 mm down so the
                # anchor sits in the frame rather than on its rim. `rec["size"]` is the object's
                # own extent — NOT the `lo`/`hi` in this scope, which are the room's 2D bounds.
                nail = np.array([0.0, 0.0, max(float(rec["size"][2]) / 2.0 - 0.01, 0.0)])
                hangings.append((handle, DENSITY.get(category, DENSITY["default"]), nail))
        else:
            placed.append((handle, np.asarray(rec["center"], float),
                           np.asarray(rec["size"], float), False))
            if rec.get("attached_to") or hung:
                stats["attached"] += 1

        tint = "mat_fixed" if static else "mat_free"

        def emit(target, meshes_in, name_prefix, density, material=None, link=None,
                 origin=None):
            origin = centre if origin is None else origin
            shifted = [_glb_to_shell(m) for m in meshes_in]
            for m in shifted:
                m.apply_translation(-origin)

            # VISUAL: one geom per MATERIAL, not one per body. MuJoCo binds a single material to a
            # geom, so merging a chair's fabric and its chrome legs into one mesh forces one colour
            # onto both — which is why the first export rendered the whole room in flat grey while
            # `Room.glb` carried a distinct material on all 1206 of its geometries. Splitting costs
            # extra visual geoms and nothing in physics: they are contype=0.
            for suffix, group, spec in _material_groups(shifted, name_prefix, meshes, reuse_meshes):
                mat_name = material or _material_name(asset, spec, tint, meshes, reuse_meshes, node=suffix)
                # `inertia="shell"` because a VISUAL mesh may legitimately be flat — a monitor's
                # screen, a poster, a sheet of paper. MuJoCo computes an inertia for every mesh at
                # compile time, even one that can never collide, and refuses a zero-volume solid.
                ET.SubElement(asset, "mesh", name=suffix, file=f"{suffix}.obj", inertia="shell")
                ET.SubElement(target, "geom", {"class": "visual", "type": "mesh",
                                               "mesh": suffix, "material": mat_name})

            # COLLISION. The object's OWN colliders when it has any: already convex, already
            # decomposed, already run past a solver on their own before this room existed, and
            # carrying the friction of the material the recipe chose rather than one number for the
            # whole building. Appearance splits the visual geoms above; physics does not follow it.
            if link is not None:
                for i, piece in enumerate(link.colliders):
                    body_local = piece.copy()
                    body_local.apply_translation(-origin)
                    path = meshes / f"{name_prefix}_c{i}.obj"
                    if not (reuse_meshes and path.is_file()):
                        body_local.export(path)
                    ET.SubElement(asset, "mesh", name=f"{name_prefix}_c{i}", file=path.name)
                    ET.SubElement(target, "geom", {
                        "class": "collision", "type": "mesh", "mesh": f"{name_prefix}_c{i}",
                        # No `density`: the mass is stated on the body from the sidecar, and a
                        # density here would have MuJoCo compute a second, different one.
                        "friction": f"{link.friction:.4g} 0.03 0.005"})
                    stats["colliders"] += 1
                stats["sidecar_colliders"] = stats.get("sidecar_colliders", 0) + len(link.colliders)
                return

            # COLLIDE THE PARTS, NOT THEIR UNION. An authored fixture is built out of the shapes it
            # is actually made of — a shelving unit is five boards, a desk is a top and four legs —
            # and each of those is already convex or nearly so. Concatenating them first throws that
            # away and hands CoACD a single carcass to guess at, which it fills: Office-Elliott's
            # Shelving1 came back as one hull 2.4 m tall with the shelves solid inside it. Colliding
            # each part on its own gives exact shelves for no decomposition at all.
            #
            # Only up to a point. A generated chair arrives as forty small parts, and forty geoms on
            # one body is a stack of simultaneous contacts for the solver rather than a better
            # shape, so a body with more parts than this keeps the single-carcass decomposition.
            pieces = shifted if len(shifted) <= MAX_PARTWISE_COLLIDERS else [
                trimesh.util.concatenate(shifted)]
            index = 0
            for part_no, piece in enumerate(pieces):
                stem = name_prefix if len(pieces) == 1 else f"{name_prefix}_p{part_no}"
                for col in _convex_parts(piece, stem, meshes, decompose, reuse_meshes, density):
                    ET.SubElement(asset, "mesh", name=f"{name_prefix}_c{index}", file=col.name)
                    _g = ET.SubElement(target, "geom", {"class": "collision", "type": "mesh",
                                                        "mesh": f"{name_prefix}_c{index}",
                                                        "density": f"{density:.1f}"})
                    if checked is not None and checked.get("friction") is not None:
                        _g.set("friction", f"{float(checked['friction']):.4g} 0.03 0.005")
                    index += 1
                    stats["colliders"] += 1

        # MASS STATED EXPLICITLY. The object's own figure when it has one — occupancy density over
        # its bounding box, or a mass the recipe read off a label, split across its links by volume
        # and re-scaled by however much the room stretched it into its RoomPlan box. Otherwise the
        # category table, which is what every room built before the sidecars existed still uses.
        # Leaving MuJoCo to integrate it from the mesh is what produced 1.5 kg chairs and 0.3 kg
        # signs, and a solver resolves a contact on a body that light by throwing it.
        root_link = physics.links.get(physics.model.root) if physics is not None else None
        # STATED WHETHER OR NOT THE BODY CAN MOVE. The mass used to be written only for free
        # bodies, because everything else got it from a `density` on its collision geoms — and the
        # sidecar path deliberately writes no density, since the mass is already known. Left
        # unstated, MuJoCo falls back to its own 1000 kg/m^3 default and a uPVC window frame
        # compiles at 305 kg. Nothing in the scene is dynamically wrong (a fixed body is welded to
        # a 50 t room) but every mass anyone reads out of the model is a fiction.
        if root_link is not None:
            ET.SubElement(body, "inertial",
                          pos=" ".join(f"{v:.6f}" for v in (root_link.com - centre)),
                          mass=f"{max(root_link.mass, MIN_BODY_MASS):.4f}",
                          fullinertia=" ".join(f"{v:.8g}" for v in root_link.inertia))
        elif not static:
            box = np.asarray(rec["size"], dtype=float)
            mass = max(float(np.prod(box)) * DENSITY.get(category, DENSITY["default"]),
                       MIN_BODY_MASS)
            if checked is not None:                      # the checked VLM mass replaces the category table
                mass = max(float(checked["mass_kg"]), MIN_BODY_MASS)
                checked["mass_emitted_kg"] = round(mass, 4)
            extents = np.maximum(box, 0.02)
            inertia = mass / 12.0 * np.array([extents[1] ** 2 + extents[2] ** 2,
                                              extents[0] ** 2 + extents[2] ** 2,
                                              extents[0] ** 2 + extents[1] ** 2])
            ET.SubElement(body, "inertial", pos="0 0 0", mass=f"{mass:.4f}",
                          diaginertia=" ".join(f"{v:.6f}" for v in inertia))

        density = DENSITY.get(category, DENSITY["default"])
        if fixed:
            emit(body, [m for _, m in fixed], handle, density, link=root_link)

        # each articulated part becomes its own body, hinged where it meets what holds it
        for part_name, part_meshes in moving.items():
            # Concatenating the part's textured meshes makes trimesh pack their materials into ONE
            # atlas with remapped UVs, and that atlas written as one texture renders doors and
            # drawer fronts green or as red noise in MuJoCo. The geometry (pivot, hinge) uses the
            # concatenated leaf; the visuals are split by material from the separate pieces.
            leaf_pieces = [_glb_to_shell(m) for m, _t in part_meshes]
            leaf = trimesh.util.concatenate(leaf_pieces)
            part_link = physics.links.get(part_name) if physics is not None else None
            joint = physics.joint_for(part_name) if physics is not None else None
            if joint is not None:
                # THE PIVOT IS AUTHORED. `object.py` placed this hinge and wrote down where it put
                # it; the alternative below has to infer it from the shape of the leaf, which is
                # right for a door with one obvious free edge and wrong for a sash, a lid, a
                # drawer, or any leaf whose hinged edge is not its nearest one. Reading it is the
                # single biggest reason to prefer the sidecar over the extras.
                pivot = physics.pivots[part_name]
                spec = {"axis": physics.axes[part_name], "type": joint.type,
                        "min": joint.limit_lower, "max": joint.limit_upper,
                        "damping": joint.damping, "friction": joint.friction,
                        "effort": joint.effort, "velocity": joint.velocity}
            else:
                raw = joints[part_name]
                local_axis = list(raw["axis"])
                spec = dict(raw, axis=_axis_to_world(local_axis, part_meshes[0][1]),
                            damping=0.05, friction=0.02)
                pivot = _hinge_point(leaf, [_glb_to_shell(m) for _, m in fixed], spec,
                                     local_axis, part_meshes[0][1])
            child = ET.SubElement(body, "body", name=f"{handle}_{part_name}",
                                  pos=" ".join(f"{v:.4f}" for v in (pivot - centre)))
            kind = "slide" if str(spec["type"]).startswith("pris") else "hinge"
            if f"{handle}_{part_name}" in _joint_limits:      # a neighbour blocks the rest of the swing
                lim = _joint_limits[f"{handle}_{part_name}"]
                # a free range of zero width ([q0, q0]: the part cannot open) was written "range 0 0" = an UNLIMITED
                # joint in MuJoCo (autolimits). It is held closed instead: [q0, q0 + 1e-4] (limited), listed joint_held_closed.
                lo_l, hi_l = float(lim[0]), float(lim[1])
                if hi_l - lo_l < 1e-4:
                    hi_l = lo_l + 1e-4
                    stats.setdefault("joint_held_closed", []).append(f"{handle}_{part_name}")
                spec = dict(spec, min=lo_l, max=hi_l)
                stats.setdefault("joint_limited", []).append(f"{handle}_{part_name}")
            ET.SubElement(child, "joint", name=f"{handle}_{part_name}", type=kind,
                          axis=" ".join(f"{v:.4f}" for v in spec["axis"]),
                          range=f"{spec['min']:.4f} {spec['max']:.4f}",
                          damping=f"{spec['damping']:.4g}",
                          frictionloss=f"{spec['friction']:.4g}", armature="0.002")
            # A JOINT NOTHING CAN DRIVE IS SCENERY. The sidecar states an effort limit — 45 N·m to
            # swing this door, 800 N to raise that desk — compiled from the part the recipe built.
            # It was read for nothing: the export emitted the joint and dropped the number, so the
            # only way to open a door was to push it with another body. An actuator per authored
            # joint is what makes the difference between a room you can look at and one a policy
            # can act in. Recorded only when the sidecar SAID the effort; a joint recovered from
            # the raw extras carries no such statement and inventing one would be a guess.
            if "effort" in spec:
                actuated.append((f"{handle}_{part_name}", float(spec["effort"]),
                                 float(spec.get("velocity") or 0.0)))
            if part_link is not None:
                ET.SubElement(child, "inertial",
                              pos=" ".join(f"{v:.6f}" for v in (part_link.com - pivot)),
                              mass=f"{max(part_link.mass, MIN_BODY_MASS):.4f}",
                              fullinertia=" ".join(f"{v:.8g}" for v in part_link.inertia))
            # The cached mesh was written relative to whatever pivot was computed AT THE TIME.
            # Change how the pivot is derived and `--reuse-meshes` keeps the old geometry while the
            # body origin moves to the new one — the two no longer cancel and the part is drawn
            # metres from where it belongs. Kitchen doors were 1.95 m out and it looked like a
            # physics fault. An articulated part's mesh is a function of its pivot, so it is never
            # reused: the cost is one small export, the alternative is silent misplacement.
            leaf.apply_translation(-pivot)
            for _pc in leaf_pieces:   # the visuals from the pieces (own materials / UVs), same translation
                _pc.apply_translation(-pivot)
            for suffix, _grp, vspec in _material_groups(leaf_pieces, f"{handle}_{part_name}",
                                                        meshes, reuse=False):
                ET.SubElement(asset, "mesh", name=suffix, file=f"{suffix}.obj",
                              inertia="shell")
                ET.SubElement(child, "geom", {
                    "class": "visual", "type": "mesh", "mesh": suffix,
                    "material": _material_name(asset, vspec, "mat_moving", meshes, reuse_meshes,
                                               node=suffix)})
            if part_link is not None:
                for i, piece in enumerate(part_link.colliders):
                    local = piece.copy()
                    local.apply_translation(-pivot)
                    local.export(meshes / f"{handle}_{part_name}_c{i}.obj")
                    ET.SubElement(asset, "mesh", name=f"{handle}_{part_name}_c{i}",
                                  file=f"{handle}_{part_name}_c{i}.obj")
                    ET.SubElement(child, "geom", {
                        "class": "collision", "type": "mesh",
                        "mesh": f"{handle}_{part_name}_c{i}",
                        "friction": f"{part_link.friction:.4g} 0.03 0.005"})
                    stats["colliders"] += 1
                stats["sidecar_colliders"] = (stats.get("sidecar_colliders", 0)
                                              + len(part_link.colliders))
            else:
                for i, col in enumerate(_convex_parts(leaf, f"{handle}_{part_name}", meshes,
                                                      decompose, False, density)):
                    ET.SubElement(asset, "mesh", name=f"{handle}_{part_name}_c{i}", file=col.name)
                    _g = ET.SubElement(child, "geom", {"class": "collision", "type": "mesh",
                                                       "mesh": f"{handle}_{part_name}_c{i}",
                                                       "density": f"{density:.1f}"})
                    if checked is not None and checked.get("friction") is not None:
                        _g.set("friction", f"{float(checked['friction']):.4g} 0.03 0.005")
                    stats["colliders"] += 1
            excludes.append((handle, f"{handle}_{part_name}"))
            stats["articulated"] += 1

    if hangings:
        equality = ET.SubElement(mujoco, "equality")
        for handle, _density, nail in hangings:
            # A NAIL IS A POINT, NOT A CLAMP. This was a `weld`, which fixes all six degrees of
            # freedom: the picture could not tilt, could not swing, and simply rode the wall as if
            # glued to it until the hold broke and it dropped. That is not how anything hangs. A
            # `connect` constrains POSITION at one point and leaves rotation free, which is exactly
            # a nail through the frame's top rail — the picture swings and tilts against the wall it
            # rests on, and the wall contact is what keeps it flat rather than the constraint.
            # `solimp`'s low upper bound keeps the hold soft, so it rattles on its nail before it
            # goes rather than being rigid right up to the instant it is not.
            ET.SubElement(equality, "connect", name=f"hang_{handle}", body1=handle, body2="room",
                          anchor=" ".join(f"{v:.4f}" for v in nail),
                          solref="0.02 1", solimp="0.85 0.92 0.001")
        stats["hangings"] = [h for h, _d, _n in hangings]

    actuator = ET.SubElement(mujoco, "actuator")
    # `room_yaw` is driven on the same terms as the three slides. It was emitted as a joint but
    # never given a servo, and `mujoco_shake` asks for `drive_room_yaw` by name — so the twist the
    # joint exists for silently never happened, and the room was additionally left free to rotate
    # about its vertical under whatever contact torque its contents applied. The gains carry over
    # unchanged because the room's `diaginertia` about z is 50000, numerically equal to its mass,
    # so kp=5e7 puts the rotational resonance at the same 5.0 Hz and kv damps it just as critically.
    for name in ("room_x", "room_y", "room_z", "room_yaw"):
        # CRITICALLY DAMPED, AND STIFF ENOUGH TO STAY OUT OF THE WAY. The room is a 50 t body on a
        # position servo, which is a mass-spring: kp=2e7 put its natural frequency at 3.18 Hz and
        # kv=2e5 left it at a damping ratio of 0.10. The vertical drive runs at 1.93x the base
        # frequency — 3.09 Hz — a ratio of 0.97 to that resonance, so the room bounced about five
        # times harder than commanded. Everything in it was repeatedly unweighted until friction
        # could not hold, then slammed down: chests slid 62 cm and chairs toppled under a shake far
        # too gentle to do either. kp=5e7 moves the resonance to 5.0 Hz — clear of the 3.09 Hz
        # drive without being so stiff that the integrator cannot follow it, which at 2e8 threw a
        # kitchen 172 m. kv = 2*sqrt(kp*m) damps it critically so it tracks without ringing.
        ET.SubElement(actuator, "position", name=f"drive_{name}", joint=name,
                      kp="5e7", kv="3.16e6")

    # ONE MOTOR PER AUTHORED JOINT, AT THE EFFORT THE ASSET STATED.
    #
    # A `motor` rather than a `position` servo, deliberately. A servo holds a setpoint, so emitting
    # one would clamp every door shut and every drawer closed at ctrl=0 — the scene would stop
    # behaving the way it does today and a door would no longer swing when the room is shaken. A
    # motor applies exactly `ctrl` and nothing at rest, so the passive dynamics are bit-for-bit
    # what they were before this existed, and the only change is that the joint can now be driven.
    #
    # `ctrlrange` is the effort the recipe compiled, symmetric because these joints open and close.
    # A door leaf that its own build says needs 45 N·m cannot be driven at 450 by a policy that
    # discovers doing so is cheaper than opening it properly.
    for joint_name, effort, velocity in actuated:
        motor = ET.SubElement(actuator, "motor", name=f"act_{joint_name}", joint=joint_name,
                              gear="1", ctrllimited="true",
                              ctrlrange=f"{-abs(effort):.4g} {abs(effort):.4g}")
        if velocity:
            # MuJoCo has no per-actuator velocity limit, so this cannot be enforced here. It is the
            # asset's own statement about how fast the part may move and the only lossless place to
            # keep it is on the element itself, where a controller can read it back.
            motor.set("user", f"{velocity:.6g}")
    stats["actuated_joints"] = [j for j, _e, _v in actuated]

    # A PICTURE DOES NOT FIGHT THE RAIL IT HANGS BESIDE. These frames are attached to WALLS, but
    # they are authored overlapping separate `PictureRail` fixtures at the same height — Picture1
    # starts 23.6 mm inside PictureRail4. The rail shoves it out, the nail holds it back, and the
    # hook carries 69x the frame's own weight before the room has moved at all, which tears it off a
    # wall that is standing still. The overlap cannot be simulated away, and nudging the frame clear
    # only violates the `connect` anchor — which is fixed at compile time — so MuJoCo drags it back.
    # The pair simply does not collide. Contact with the ROOM is deliberately kept: the wall is what
    # a picture rests flat against, and losing that would let it swing through the plaster.
    for _handle, _centre, _size, _is_hanging in placed:
        if not _is_hanging:
            continue
        lo_h, hi_h = _centre - _size / 2.0, _centre + _size / 2.0
        for _other, _c2, _s2, _other_hanging in placed:
            if _other == _handle or _other_hanging:
                continue
            lo_o, hi_o = _c2 - _s2 / 2.0, _c2 + _s2 / 2.0
            if bool(np.all(hi_h >= lo_o - 0.005)) and bool(np.all(hi_o >= lo_h - 0.005)):
                excludes.append((_handle, _other))

    if excludes:
        contact = ET.SubElement(mujoco, "contact")
        for a, b in excludes:
            ET.SubElement(contact, "exclude", body1=a, body2=b)

    # The capture cameras, as MuJoCo cameras. Rendering the simulation from the SAME viewpoint the
    # room was photographed from is what makes a physics result comparable to the scan rather than
    # merely pretty — and MuJoCo's default free camera, aimed at the origin of a room whose floor
    # sits at z = -1.6, renders black.
    # STRAIGHT DOWN, from just under the ceiling. Above the ceiling would be simpler and would
    # see nothing but the ceiling slab, which is solid geometry like any other. The vertical field
    # of view is computed from the room rather than guessed: at 2.7 m the default 45 degrees covers
    # 2.2 m of a 4.9 m room, so a fixed value either crops the room or is wrong for the next one.
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    height = max(float(ceiling_z - floor_z) - 0.15, 0.5)
    fovy = min(150.0, 2.0 * math.degrees(math.atan((span / 2.0) / height)) + 8.0)
    ET.SubElement(world, "camera", name="topdown",
                  pos=f"{mid[0]:.4f} {mid[1]:.4f} {ceiling_z - 0.15:.4f}",
                  xyaxes="1 0 0 0 1 0", fovy=f"{fovy:.1f}")

    # DOLLHOUSE: outside the room and well above it, looking down into it at roughly 50 degrees.
    # Useless on its own — it sees the backs of the walls — and the intended view once groups 4 and
    # 5 are hidden. Top-down gives the best coverage of the FLOOR; this gives the best coverage of
    # the room, because objects have height and a plan view foreshortens all of it away.
    diag = float(np.linalg.norm(hi[:2] - lo[:2]))
    eye = np.array([mid[0] + 0.55 * diag, mid[1] - 0.55 * diag, ceiling_z + 0.85 * diag])
    fwd = np.array([mid[0], mid[1], floor_z + 0.35 * (ceiling_z - floor_z)]) - eye
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= max(float(np.linalg.norm(right)), 1e-9)
    ET.SubElement(world, "camera", name="dollhouse",
                  pos=" ".join(f"{v:.4f}" for v in eye),
                  xyaxes=" ".join(f"{v:.4f}" for v in list(right) + list(np.cross(right, fwd))),
                  fovy=f"{min(120.0, 2.0 * math.degrees(math.atan((diag * 0.52) / float(np.linalg.norm(eye - mid)))) ):.1f}")

    # EYE LEVEL, standing in a corner. A room photographed from 1.6 m reads as a room: the walls
    # rise past the frame, the floor recedes, and nothing has to be hidden to see in. The raised
    # views above are for watching everything at once; this is for judging whether it looks right.
    # Placed from the FLOOR POLYGON, not the bounding box. A bbox corner is only inside the room
    # when the room is a rectangle; on MIL-Meeting's angled plan the corner of the box sits inside a
    # wall, and the camera rendered a solid grey slab. Standing back from the centroid towards the
    # most distant floor vertex keeps the viewpoint on the floor that actually exists.
    plate = np.asarray((shell.get("floor") or {}).get("verts") or [], dtype=float)
    if len(plate) >= 3:
        centroid = plate[:, :2].mean(axis=0)
        # AND STANDING SOMEWHERE EMPTY. Retreating to the furthest floor corner put the camera
        # 3.8 cm from the bed in Airbnb-Cam — effectively standing on it — and the view filled with
        # a duvet seen from within, which reads as a bed flying through the air. The simulation was
        # correct the whole time: nothing in that room ever rose more than 70 cm. So every candidate
        # is scored against the furniture it would be standing in, and the clearest wins.
        standing = [(np.asarray(o["bbox_min"], float)[:2], np.asarray(o["bbox_max"], float)[:2])
                    for o in records.values()
                    if o.get("category") not in STRUCTURE
                    and float(o["bbox_max"][2]) - floor_z > 0.35]
        segments = [(np.asarray(w["start"], float), np.asarray(w["end"], float))
                    for w in (shell.get("walls") or {}).values()]

        def _room_clearance(point):
            """Distance to the nearest thing the camera could be standing in — WALLS INCLUDED.

            Scoring against furniture alone put the camera 5 cm from a wall in the kitchen, with a
            cabinet slab filling the frame: it was 0.63 m from the nearest object and inside the
            wall behind it. A viewpoint has to be clear of the room as well as of its contents.
            """
            gaps = [float(np.linalg.norm(point - np.clip(point, f_lo, f_hi)))
                    for f_lo, f_hi in standing]
            for a, b in segments:
                span = b - a
                length2 = float(span @ span)
                t = 0.0 if length2 < 1e-9 else float(np.clip((point - a) @ span / length2, 0.0, 1.0))
                gaps.append(float(np.linalg.norm(point - (a + t * span))))
            return min(gaps) if gaps else 9.9

        def _view_depth(point):
            """How far the camera can SEE towards the middle before something blocks it.

            Clearance alone asks only how much room the camera has to stand in, and answers the
            wrong question: a spot with a metre of space in every direction still scores well with a
            2.5 m wall exactly a metre in front of it, and the render is then a grey slab with a
            room somewhere behind it. What matters is the distance along the direction the camera
            actually looks.
            """
            ray = centroid - point
            reach = float(np.linalg.norm(ray))
            if reach < 1e-6:
                return 0.0
            ray = ray / reach
            nearest = reach
            for f_lo, f_hi in standing:
                # slab test against the footprint, in the plane
                t0, t1 = 0.0, nearest
                for axis in (0, 1):
                    if abs(ray[axis]) < 1e-9:
                        if not (f_lo[axis] <= point[axis] <= f_hi[axis]):
                            t0 = nearest + 1.0
                        continue
                    ta = (f_lo[axis] - point[axis]) / ray[axis]
                    tb = (f_hi[axis] - point[axis]) / ray[axis]
                    t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
                if t0 <= t1 and t0 > 0.05:
                    nearest = min(nearest, t0)
            return nearest

        scored = []
        for vertex in plate[:, :2]:
            for pull in (0.30, 0.45, 0.60, 0.72, 0.84):
                candidate = centroid + pull * (vertex - centroid)
                gap = _room_clearance(candidate)
                # Prefer standing back towards the edge, but never at the cost of clearance: a
                # metre of space is worth more than another half metre of setback — and never at
                # the cost of being able to see, which the view depth below is what enforces.
                scored.append((min(gap, 1.2) + 0.15 * pull + 0.45 * min(_view_depth(candidate), 3.0),
                               candidate))
        scored.sort(key=lambda sc: -sc[0])
        eye_xy = scored[0][1] if scored else centroid
    else:
        centroid = mid[:2]
        eye_xy = np.array([lo[0] + 0.12 * (hi[0] - lo[0]), lo[1] + 0.12 * (hi[1] - lo[1])])
    stand = np.array([eye_xy[0], eye_xy[1], floor_z + 1.68])
    look = np.array([centroid[0], centroid[1], floor_z + 1.05])
    fwd = look - stand
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= max(float(np.linalg.norm(right)), 1e-9)
    ET.SubElement(world, "camera", name="eye",
                  pos=" ".join(f"{v:.4f}" for v in stand),
                  xyaxes=" ".join(f"{v:.4f}" for v in list(right) + list(np.cross(right, fwd))),
                  fovy="72")

    def _look_from(name, eye_pt, look_at, fovy):
        forward = look_at - eye_pt
        forward /= max(float(np.linalg.norm(forward)), 1e-9)
        side = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        side /= max(float(np.linalg.norm(side)), 1e-9)
        ET.SubElement(world, "camera", name=name,
                      pos=" ".join(f"{v:.4f}" for v in eye_pt),
                      xyaxes=" ".join(f"{v:.4f}" for v in list(side) + list(np.cross(side, forward))),
                      fovy=f"{fovy}")

    # A SECOND CORNER, FAR FROM THE FIRST. One viewpoint answers "does this look right"; it cannot
    # answer "is that chair inside the table", because whatever the first corner happens to hide
    # stays hidden however long the video runs. The next-best scoring candidate is usually a hand's
    # width from the best one and shows the same half of the room, so this takes the best candidate
    # that stands at least a third of the room's diagonal away — a different corner by construction,
    # still chosen for clearance rather than picked by hand.
    diag_xy = float(np.linalg.norm(hi[:2] - lo[:2]))
    alt_xy = None
    for _, candidate in (scored if len(plate) >= 3 else []):
        if float(np.linalg.norm(candidate - eye_xy)) >= 0.34 * diag_xy:
            alt_xy = candidate
            break
    if alt_xy is not None:
        alt_stand = np.array([alt_xy[0], alt_xy[1], floor_z + 1.68])
        _look_from("eye_alt", alt_stand, np.array([centroid[0], centroid[1], floor_z + 1.05]), 72)

    # OVERVIEW, from the same clearance-scored spot but just under the ceiling. It used to be placed
    # at a fraction of the BOUNDING BOX, which is only inside the room when the room is a rectangle:
    # on MIL-Meeting's angled plan that corner sits inside a wall and the camera rendered a flat grey
    # slab. The floor polygon is the only description of where the room actually is.
    high_xy = alt_xy if alt_xy is not None else eye_xy
    _look_from("overview", np.array([high_xy[0], high_xy[1], ceiling_z - 0.25]),
               np.array([centroid[0], centroid[1], floor_z + 0.7]), 75)

    for cam in (layout.get("cameras") or []):
        pos = cam.get("position") or [0, 0, 0]
        fwd = np.asarray(cam.get("forward") or [0, 1, 0], dtype=float)
        up = np.asarray(cam.get("up") or [0, 0, 1], dtype=float)
        # MuJoCo's xyaxes wants the camera's own +X (right) and +Y (up); it looks down -Z.
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-6:
            continue
        right /= np.linalg.norm(right)
        true_up = np.cross(right, fwd)
        ET.SubElement(world, "camera", name=cam.get("name", "cam"),
                      pos=" ".join(f"{v:.4f}" for v in pos),
                      xyaxes=" ".join(f"{v:.4f}" for v in list(right) + list(true_up)))

    if stats.get("soft"):
        # MuJoCo 4.0.1 refuses flex elasticity under implicit / implicitfast ("flex elasticity is no
        # longer integrated implicitly ... set integrator='discrete', or 'Euler' with a small
        # timestep"), so a room WITH soft items is integrated with "discrete" - the whole room, rigid
        # bodies included (reported).
        mujoco.find("option").set("integrator", "discrete")
        stats["integrator"] = "discrete (soft items present; MuJoCo 4 flex elasticity)"
    # look transfer: a stage-3 room (its appearance.json beside Room.py) -> its own lights replace the synthesised ones;
    # the world strength becomes the headlight ambient (classic renderer only; Filament has no ambient)
    app_p = room / "appearance.json"
    _n = 0
    if _LOOK_ON and app_p.is_file():
        try:
            _app = json.loads(app_p.read_text(encoding="utf-8"))
            _ls, _w, _src = stage3_luminaires(room, _app)   # measured lamps whatever the Blender verdict
            if _ls:
                _old = world.findall("light")
                for _l in _old:
                    world.remove(_l)
                _n = look_lights(world, {**_app, "lights": _ls}, look_gain())
                _amb = float(_w.get("strength", 0.0))
                visual.find("headlight").attrib.update(ambient=f"{_amb:.4f} {_amb:.4f} {_amb:.4f}", diffuse="0 0 0",
                                                       specular="0 0 0")
                stats["look_lights"] = {"removed": len(_old), "stage3_spots": _n, "gain": look_gain(), "source": _src,
                                        "lamps": len(_ls), "k_fil_per_W": LOOK_K_FIL, "k_cls_per_W": LOOK_K_CLS}
        except Exception as exc:   # noqa: BLE001 - synthesised lights kept, said in the report
            stats["look_lights"] = {"error": f"{type(exc).__name__}: {exc}"}
    if _LOOK_ON:   # image light + exposure (look_environment), with or without stage-3 lights
        stats["look_environment"] = look_environment(mujoco, asset, world, lamps=_n)
        try:   # LOOK_RGBA_ENCODE was measured on MuJoCo 4.0.1 (measure again on another version)
            import mujoco as _mjv
            stats["look_environment"]["mujoco_version"] = _mjv.__version__
        except Exception:   # noqa: BLE001 - exporter run without mujoco installed
            stats["look_environment"]["mujoco_version"] = None
        stats["look_environment"]["rgba_encode"] = LOOK_RGBA_ENCODE
    for _m in mujoco.iter("material"):
        _m.attrib.pop("_look", None)
    xml = out / "scene.xml"
    ET.indent(mujoco, space="  ")
    xml.write_text(ET.tostring(mujoco, encoding="unicode"), encoding="utf-8")
    if physics_only:
        # the physics pass needs contacts, masses and joints, not the look. scene.xml (full) is written
        # as always; the load check and the pass use scene_physics.xml = the same model without textures
        # and visual-only geoms (loading the full file of a large room can take > 8 GB).
        xml_phys = out / "scene_physics.xml"
        xml_phys.write_text(ET.tostring(_physics_copy(mujoco), encoding="unicode"), encoding="utf-8")
        stats["physics_xml"] = str(xml_phys)

    # WHAT FRACTION OF THIS SCENE'S PHYSICS THE ASSETS ACTUALLY STATED. Every other number in the
    # report counts what was emitted; this one is the only one that says how much of it was
    # invented here. It has to be computed rather than inferred by a reader subtracting two fields,
    # because the honest answer on an authored room is well under half and nothing else says so.
    # DOES THE SCENE WE JUST WROTE ACTUALLY LOAD CLEAN? Everything above reasons about the room
    # from the layout; this is the only step that asks MuJoCo. A body emitted free that starts
    # inside the structure is stored energy — the solver reads the overlap as a compressed spring
    # and ejects it — and until now the first thing to notice was the stability gate, long after
    # the export had reported success. Compiling the file here costs about a second and turns that
    # into a number in the report. Deliberately non-fatal and best-effort: a scene that cannot be
    # loaded here is still written out, because a file you can inspect beats no file at all.
    _tree = mujoco   # the MJCF root element (the import below rebinds the name to the MuJoCo module)
    try:
        import mujoco  # noqa: PLC0415  — optional, and only at load-check time

        def _load():
            m_ = mujoco.MjModel.from_xml_path(str(out / "scene_physics.xml" if physics_only else xml))
            d_ = mujoco.MjData(m_)
            mujoco.mj_forward(m_, d_)
            return (m_, d_) + contact_overlaps(mujoco, m_, d_)
        _m, _d, overlaps, _sib = _load()
        # two PARTS of the same asset that overlap > 5 mm at the closed pose do not collide with each
        # other (the asset's own overlap, e.g. a fan's blade in its head, not a placement defect; listed
        # in sibling_excludes). The file is rewritten once with those excludes and loaded again.
        if _sib:
            _ct = mujoco_root_contact(_tree)
            for a_, b_ in sorted(_sib):
                ET.SubElement(_ct, "exclude", body1=a_, body2=b_)
            stats["sibling_excludes"] = [f"{a_} | {b_}" for a_, b_ in sorted(_sib)]
            xml.write_text(ET.tostring(_tree, encoding="unicode"), encoding="utf-8")
            if physics_only:
                (out / "scene_physics.xml").write_text(ET.tostring(_physics_copy(_tree), encoding="unicode"), encoding="utf-8")
            del _m, _d
            _m, _d, overlaps, _sib2 = _load()
        # a room with soft items is also stepped LOADCHECK_STEPS; a singular / under-converged inertia
        # on a flex vertex (MuJoCo's mjWARN_INERTIA) = not clean, the flex named
        ill = {}
        if _m.nflex:
            _vb = {}
            for _f in range(_m.nflex):
                _fn = mujoco.mj_id2name(_m, mujoco.mjtObj.mjOBJ_FLEX, _f) or f"flex{_f}"
                for _b in _m.flex_vertbodyid[_m.flex_vertadr[_f]:_m.flex_vertadr[_f] + _m.flex_vertnum[_f]]:
                    for _k in range(int(_m.body_dofnum[_b])):
                        _vb[int(_m.body_dofadr[_b]) + _k] = _fn
            _w = int(mujoco.mjtWarning.mjWARN_INERTIA)
            for _i in range(LOADCHECK_STEPS + 1):
                _n0 = int(_d.warning[_w].number)
                if _i:
                    mujoco.mj_step(_m, _d)
                if int(_d.warning[_w].number) > _n0 or (_i == 0 and _n0):
                    _own = _vb.get(int(_d.warning[_w].lastinfo), "rigid body")
                    ill[_own] = ill.get(_own, 0) + 1
            stats["ill_conditioned"] = [{"owner": k, "steps": v} for k, v in sorted(ill.items())]
        stats["loads_clean"] = not overlaps and not [k for k in ill if k != "rigid body"]
        stats["initial_overlaps"] = [{"bodies": k, "mm": round(v * 1000, 1)}
                                     for k, v in sorted(overlaps.items(), key=lambda kv: kv[1])]
    except Exception as exc:                              # noqa: BLE001 — a check is not the export
        stats["loads_clean"] = None
        stats["load_check_error"] = f"{type(exc).__name__}: {exc}"

    derived = int(stats["colliders"]) - int(stats.get("sidecar_colliders", 0))
    stats["look"] = {"on": _LOOK_ON, "materials": dict(LOOK_STATS)}
    stats["derived_colliders"] = max(0, derived)
    stats["sidecar_coverage"] = (round(stats.get("sidecar_colliders", 0) / stats["colliders"], 3)
                                 if stats["colliders"] else None)

    (out / "export_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return xml


def _hinge_point(leaf, frame_meshes, spec, local_axis=None, transform=None) -> np.ndarray:
    """Where the joint sits. For a hinge, the leaf edge CLOSEST to what it hangs from.

    The extras record the axis and the limits but not the pivot, and the pivot is what decides
    whether a door swings on its hinges or pirouettes about its middle. Rather than trusting a
    naming convention ("hinges are on +X"), which holds for the door this was written against and
    for nothing else, it is measured: of the two candidate edges perpendicular to the axis, the
    hinge is the one nearer the frame the leaf is hung in.
    """
    if spec["type"].startswith("pris"):
        return (leaf.bounds[0] + leaf.bounds[1]) / 2.0

    # IN THE LEAF'S OWN FRAME. A world axis-aligned bounding box has its corners on the box, not on
    # the door: for a door in a wall running at 40 degrees, the AABB corner sits well off the leaf
    # and the hinge line with it, so the door swept through the wall instead of along it. The leaf
    # was modelled square, so its own frame is where its hinge edge actually is.
    if local_axis is not None and transform is not None:
        composite = _A4 @ np.asarray(transform, dtype=float)
        try:
            local = leaf.copy()
            inverse = np.linalg.inv(composite)
            local.apply_transform(inverse)
            # IN THE SAME FRAME AS THE BOUNDS. `local_axis` is written in the shell's Z-up
            # convention, but `local` above is the leaf in its own glTF Y-up frame, and comparing
            # one against the other silently mixes up which dimension is which. The axis then
            # matched the door's 39 mm THICKNESS instead of its height, `across` fell through to
            # the height, and the pivot landed halfway along the door's width — a cupboard door
            # that pirouettes about its own middle instead of swinging on a stile. It only showed
            # on doors TALLER than they are wide: a squat door's width still won the comparison, so
            # two units in the same kitchen were right and two were wrong. Rotating the world axis
            # back through the same inverse keeps axis and bounds in one frame.
            world_ref = np.asarray(spec["axis"], dtype=float)
            axis = inverse[:3, :3] @ world_ref
            if float(np.linalg.norm(axis)) < 1e-9:
                axis = np.asarray(local_axis, dtype=float)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
            lo, hi = local.bounds
            centre = (lo + hi) / 2.0
            extent = hi - lo
            across = int(np.argmax(np.where(np.abs(axis) > 0.5, -1.0, extent)))
            along = int(np.argmax(np.abs(axis)))
            picks = []
            for edge in (lo[across], hi[across]):
                point = centre.copy()
                point[across] = edge
                point[along] = lo[along]
                picks.append((composite @ np.append(point, 1.0))[:3])
            # A HORIZONTAL hinge axis means a drop-down door — a dishwasher, an oven, a washing
            # machine — and those are hinged along their BOTTOM edge. Choosing by proximity to the
            # frame picked the top edge for the dishwasher, so opening it swung the door up into
            # the worktop instead of down into the room. With a vertical axis both candidates are
            # at the same height and the frame test is still the right discriminator.
            world_axis = (composite[:3, :3] @ axis)
            if abs(world_axis[2]) < 0.5 and len(picks) == 2:
                return picks[int(np.argmin([p[2] for p in picks]))]
            if not frame_meshes:
                return picks[1]
            import trimesh as _tm
            frame = _tm.util.concatenate(frame_meshes)
            gaps = [float(np.min(np.linalg.norm(frame.vertices - p, axis=1))) for p in picks]
            return picks[int(np.argmin(gaps))]
        except Exception:                               # noqa: BLE001 — fall back to the AABB
            pass

    axis = np.asarray(spec["axis"], dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    lo, hi = leaf.bounds
    centre = (lo + hi) / 2.0

    # the in-plane direction of greatest extent is the leaf's width; its two ends are the candidates
    extent = hi - lo
    horizontal = np.argmax(np.where(np.abs(axis) > 0.5, -1.0, extent))
    candidates = []
    for edge in (lo[horizontal], hi[horizontal]):
        p = centre.copy()
        p[horizontal] = edge
        p[int(np.argmax(np.abs(axis)))] = lo[int(np.argmax(np.abs(axis)))]
        candidates.append(p)
    if not frame_meshes:
        return candidates[1]
    import trimesh
    frame = trimesh.util.concatenate(frame_meshes)
    dists = [float(np.min(np.linalg.norm(frame.vertices - c, axis=1))) for c in candidates]
    return candidates[int(np.argmin(dists))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--room", required=True, type=Path, help="room dir holding Room.py")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default: <room>/../mujoco)")
    ap.add_argument("--reuse-meshes", action="store_true",
                    help="keep the meshes already in <out>/meshes and only rebuild scene.xml")
    ap.add_argument("--no-decompose", action="store_true",
                    help="skip convex decomposition (faster, but concave bodies collide as hulls)")
    ap.add_argument("--unweld", default=None,
                    help="physics pass: 'all' = export joint-less floor scenery free (probe); else comma handles")
    ap.add_argument("--physics-only", action="store_true",
                    help="also write scene_physics.xml (no textures / visual geoms) and load-check that one")
    ap.add_argument("--physics-from", type=Path, default=None,
                    help="room_qc physics_pass.json (unwelded scenery + limited joint ranges)")
    ap.add_argument("--soft-rigid", action="store_true",
                    help="soft items as rigid proxies (placement-loop rounds); default = flex")
    ap.add_argument("--physical-props", type=Path, default=None,
                    help="physical_props.json (default: <scene>/scene_init/*/*/routing/*/physical_props.json)")
    a = ap.parse_args(argv)
    unweld = None if a.unweld is None else ("all" if a.unweld == "all" else {x for x in a.unweld.split(",") if x})
    # MuJoCo writes MUJOCO_LOG.TXT into the process cwd, which would be the code tree (pipeline/support._tee
    # runs children in the repo root). The export runs in its work folder = the parent of <out> (export()
    # deletes and rewrites <out> itself); every path argument is made absolute first, the previous cwd is
    # restored after.
    room = a.room.resolve()
    out = (a.out if a.out else room.parent / "mujoco").resolve()
    physics_from = a.physics_from.resolve() if a.physics_from else None
    physical_props = a.physical_props.resolve() if a.physical_props else None
    out.parent.mkdir(parents=True, exist_ok=True)
    cwd0 = os.getcwd()
    os.chdir(out.parent)
    try:
        xml = export(room, out, decompose=not a.no_decompose, reuse_meshes=a.reuse_meshes,
                     unweld=unweld, physics_from=physics_from, physics_only=a.physics_only,
                     physical_props=physical_props, soft_rigid=a.soft_rigid)
    finally:
        os.chdir(cwd0)
    print(f"MJCF -> {xml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
