# Contains code copied from LiteReality-Agent (Apache-2.0), changed for RoomTwin.
"""seed_edit split children vs the layout support rule. No model call.

Why: a split child the layout cannot support aborts the whole run at layout validation (e.g. a table split that leaves a
9.5 cm "table" slab 0.67 m above the floor -> layout "floating", which repair cannot fix -> LayoutValidationError in
scene_init/flow.py). The rule is LiteReality-Agent's own, COPIED (not imported) from the layout check the
validation applies (layout/adjust.py check(), "floating") with its category knowledge and wall-hung test from
layout/graph.py; no new threshold:
  floating  category in FLOOR_STANDING (graph.py) and bottom - floor_z > FLOAT_TOL (adjust.py) and not wall-hung
  wall-hung category in WALL_HUNG_CAPABLE (graph.py), bottom - floor_z >= WALL_HUNG_MIN_Z (graph.py) and a wall whose
            plane gap from the box's support (graph.py _support_along / wall_distance, shell.py wall_frame) is
            <= FIXTURE_PERP (graph.py) (graph.py is_wall_hung)
  category  the layout's reading of the child's name: adapter.py _category (RoomPlan "<Category><index>").
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# copied from layout/graph.py and layout/adjust.py (values unchanged)
FLOOR_STANDING = {"table", "chair", "sofa", "storage", "desk", "cabinet", "bed",
                  "refrigerator", "stove", "sink", "toilet", "bathtub", "washer", "dishwasher"}
WALL_HUNG_CAPABLE = {"storage", "cabinet", "shelf", "shelving", "bookcase", "sink", "stove", "oven",
                     "hob", "cooktop", "television", "microwave", "radiator", "heater", "mirror",
                     "whiteboard", "noticeboard", "board", "panel", "dispenser", "ac"}
WALL_HUNG_MIN_Z = 0.30
FIXTURE_PERP = 0.75
FLOAT_TOL = 0.08


def category_of(object_id: str) -> str:   # copied from layout/adapter.py _category
    return "".join(c for c in object_id if not c.isdigit()).strip("_").lower()


def wall_frame(wall: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:   # copied from layout/shell.py
    start = np.asarray(wall["start"], dtype=float)
    end = np.asarray(wall["end"], dtype=float)
    delta = end - start
    length = float(np.linalg.norm(delta))
    along = delta / length if length > 1e-9 else np.array([1.0, 0.0])
    normal = np.array([along[1], -along[0]])
    return start, along, normal, length


def _support_along(obj: dict[str, Any], direction: np.ndarray) -> float:   # copied from layout/graph.py
    hw, hd = obj["size"][0] / 2.0, obj["size"][1] / 2.0
    yaw = math.radians(obj.get("yaw", 0.0))
    c, s = math.cos(yaw), math.sin(yaw)
    return abs(hw * (c * direction[0] + s * direction[1])) + abs(hd * (-s * direction[0] + c * direction[1]))


def wall_distance(obj: dict[str, Any], wall: dict[str, Any]) -> tuple[float, float] | None:   # copied from layout/graph.py
    start, along, normal, length = wall_frame(wall)
    centre = np.asarray(obj["center"][:2], dtype=float)
    rel = centre - start
    t = float(np.dot(rel, along))
    if not (-0.25 <= t <= length + 0.25):
        return None
    perp = abs(float(np.dot(rel, normal)))
    return perp - _support_along(obj, normal) - wall.get("thickness", 0.0) / 2.0, t


def is_wall_hung(obj: dict[str, Any], walls: dict[str, Any], floor_z: float) -> str | None:   # copied from layout/graph.py
    if obj.get("category", "") not in WALL_HUNG_CAPABLE:
        return None
    if obj["center"][2] - obj["size"][2] / 2 - floor_z < WALL_HUNG_MIN_Z:
        return None
    best: tuple[float, str] | None = None
    for wall_id, wall in (walls or {}).items():
        measured = wall_distance(obj, wall)
        if measured is None:
            continue
        if measured[0] <= FIXTURE_PERP and (best is None or measured[0] < best[0]):
            best = (measured[0], wall_id)
    return best[1] if best else None


def floating(obj: dict[str, Any], shell: dict[str, Any]) -> str | None:
    """copied from layout/adjust.py (check(), the "floating" branch): -> "<gap> m above the floor" or None."""
    floor_z = float(shell.get("floor_z", 0.0))
    if obj.get("category", "") not in FLOOR_STANDING:
        return None
    gap = obj["center"][2] - obj["size"][2] / 2.0 - floor_z
    if gap > FLOAT_TOL and not is_wall_hung(obj, shell.get("walls") or {}, floor_z):
        return f"{gap:.2f} m above the floor"
    return None


def unsupported_children(shell: dict, parent: dict, kids: list[dict], prefixes: list[str]) -> dict:
    """Split children the layout check would call floating. Child category = the layout's reading of its name prefix
    (category_of). -> {"children": ["child <i> (<cat>) <detail>", ...], "parent": detail or None}."""
    geo = ("center", "size", "yaw")
    par = floating({**{k: parent[k] for k in geo}, "category": category_of(str(parent.get("category", "")))}, shell)
    out = []
    for i, (c, px) in enumerate(zip(kids, prefixes)):
        d = floating({**{k: c[k] for k in geo}, "category": category_of(px)}, shell)
        if d:
            out.append(f"child {i} ({category_of(px)}) {d}")
    return {"children": out, "parent": par}
