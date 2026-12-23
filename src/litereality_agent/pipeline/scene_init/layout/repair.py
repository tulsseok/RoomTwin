# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""repair.py — repair as a search over legal ACTIONS, where no action can make the room worse.

Every solver up to v10 computed a displacement field and hoped the result was better. That is why
the results were sometimes worse than the input: a push that separates one pair drives an object
into a third, and nothing in the loop is obliged to notice. Here the shape is inverted. Each
violation proposes a small number of concrete, human-recognisable actions; each action is applied
to a COPY and scored; and one is kept only if the score strictly improves. A move that creates a
new clash scores worse and is discarded, so a regression cannot be produced — not "is unlikely",
cannot.

The actions are ordered the way a person would try them, least invasive first:

0. ``drop``        OFF by default; ``$LR_LAYOUT_DROP=1`` arms it. Two boxes already sitting on top
                   of each other in the input are one object detected twice, and deleting the extra
                   was cheap and usually right — but "usually" is the problem. A deletion is the
                   one action here with no visible failure mode: a move that goes wrong is a box in
                   an odd place, while a wrong deletion is an oven that is simply not in the room,
                   and nothing downstream reports the absence. Kitchen lost a counter run assembled
                   from five detections that way. A duplicate left standing costs a redundant
                   generated asset, which is visible, cheap and reversible; a wrong deletion is
                   none of those. The trade is not close.
1. ``snap``        an installed unit reads as inside its wall because its depth was measured long.
                   Putting it flush against that wall is a restoration, not a correction.
2. ``dewrap``      two units on the SAME wall overlap along it. That is a one-dimensional problem
                   — slide them apart along the wall — and solving it in 2D is what walks a
                   dishwasher off its cabinet line.
3. ``slide``       an installed unit slides along its own wall. It never leaves it.
4. ``separate``    ordinary pair separation along the minimum translation vector, carrying the
                   object's group with it so a table takes its chairs.
5. ``shrink``      a merged box recorded deeper than the thing it bounds, trimmed and re-seated
                   against its wall. Bounded, and only when it beats every cheaper action.

Scoring is lexicographic: violations first, then wall anchors broken, then total displacement. So
an action that removes no violation but moves something is rejected outright, and between two that
both work, the one that disturbs the room less wins.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import adjust
from .adjust import (
    ANCHOR_TOL,
    FLOOR_OUT_TOL,
    SEPARATION,
    Move,
    _floor_triangles,
    _inside_floor,
    _obb,
    _support,
    check,
    ground,
    reseat_openings,
)
from .graph import build_graph, in_category, obb_mtv, wall_distance
from .shell import object_footprint, wall_frame

__all__ = ["duplicates", "score", "repair", "solve_v11"]

REVIEW_SHIFT = 0.22  # past this, a move is a claim about the room rather than a correction
DUP_SAME = 0.50      # overlap / smaller volume, for two boxes of the same category
DUP_CROSS = 0.75     # more is demanded across categories: a tucked chair reaches ~0.5 honestly
# Two detections of ONE object are about the same size. Past this ratio the big box is not a
# duplicate of the small one, it CONTAINS it — a cabinet standing inside a counter run, a basin
# undermounted in it. Kitchen's pair were 5.9x and 65x apart and both scored a perfect 1.00 on an
# overlap measure normalised by the smaller box, which is exactly what containment looks like.
DUP_VOLUME_RATIO = 3.0


def _dropping_armed() -> bool:
    """Deletion is opt-in. Read per call, so a test or a run can arm it without a reimport."""
    return os.environ.get("LR_LAYOUT_DROP", "0") not in ("0", "false", "no", "")


# ── $LR_LAYOUT_KEEP_OURS (RoomTwin change; internal_harness.layout_keep_on) ──
# Part 1 (scan -> boxes) is ours and its confirmed evidence outranks this rule repair. With the flag on, a box
# our evidence fixed (internal_harness.fixed_names, the SAME set room_qc/correct.py keeps) is never moved,
# resized, shrunk, grounded or deleted here:
#   - a violation between ONE fixed box and a free one: only the free box moves / shrinks (dewrap, joint_shrink,
#     separate);
#   - a violation between two fixed boxes, or one on a fixed box alone (wall clash, off the plate, floating
#     ...): no action is taken (skip-pair, as correct.py) and it is DEFERRED to ours (re-place by photo, never
#     push): logged, not counted as an error by the search, the converge loop and the acceptance gate
#     (validation.inspect_layout);
#   - every action the search generated and then refused is recorded (box, action, reason) as a "keep_ours_skip"
#     log entry.
# Flag off / unset: keep == frozenset() everywhere below and nothing is imported or read.
KEEP_REASON = ("evidence_fixed (our Part-1 evidence, $LR_LAYOUT_KEEP_OURS): the action would change this box; skipped, "
               "deferred to ours (re-place by photo, never push)")


def keep_flag_on() -> bool:
    if os.environ.get("LR_LAYOUT_KEEP_OURS", "").strip() in ("", "0"):   # flag off: nothing imported or read
        return False
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import internal_harness as _ih
    return _ih.layout_keep_on()      # raises on a value that is not 0 / 1 (same as $LR_CORRECT_KEEP_OURS)


def keep_ours_for(batch_dir) -> frozenset:
    """The evidence-fixed box names of the scene_data dir ``batch_dir`` when $LR_LAYOUT_KEEP_OURS=1, else frozenset();
    plus the boxes the layout pass held at their estimated pose (held_estimated, layout_shell.json) - always."""
    held = held_from_file(batch_dir)
    if not keep_flag_on():
        return held
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import internal_harness as _ih
    if not batch_dir:
        raise ValueError("$LR_LAYOUT_KEEP_OURS=1 needs the shell's meta.batch_dir (the scene_data dir holding the evidence file)")
    return frozenset(_ih.fixed_for_scene_data(batch_dir)) | held


def keep_ours(shell: dict[str, Any]) -> frozenset:
    held = frozenset(h["box"] for h in (shell.get("meta") or {}).get("held_estimated") or [])
    return keep_ours_for((shell.get("meta") or {}).get("batch_dir")) | held


# POST-HOC (one development room): the "return onto the floor plate" action slid a tall cabinet with 0 own depth
# points, estimated 0.48 m behind a wall, 0.52 m into the room, onto the sink cabinet (the clash check exempts
# such pairs as stacked, so the search never saw them; people stood there in the photos). A box whose return
# would put it into another box is NOT moved: it stays at its estimated pose and is held like an evidence-fixed
# box (keep set: no action may change it, its own outside_room / wall_clash rows are deferred, not layout
# errors), listed in layout_shell.json "held_estimated" (readers: keep_ours_for -> validation.inspect_layout and
# stage.run_layout) and printed. HELD_OVERLAP arbitrary.
HELD_OVERLAP = 0.10   # overlap / smaller box volume a return move may newly create with any box outside its own group


def held_from_file(batch_dir) -> frozenset:
    import json
    from pathlib import Path
    f = Path(batch_dir) / "layout_shell.json" if batch_dir else None
    if f is None or not f.is_file():
        return frozenset()
    return frozenset(h["box"] for h in (json.loads(f.read_text()).get("held_estimated") or []))


def held_estimated(shell: dict[str, Any]) -> list[dict]:
    """Boxes off the floor plate whose shortest way back (_floor_correction, the same move the "return" action makes, carrying
    its group) would put them into another box by more than HELD_OVERLAP: [{box, into, overlap, return_m}]."""
    objs = shell.get("objects") or {}
    triangles = _floor_triangles(shell)
    if not triangles:
        return []
    family = groups(shell)
    out = []
    for v in check(shell):
        if v.severity != "error" or v.kind != "outside_room" or v.object not in objs:
            continue
        obj = objs[v.object]
        back = _floor_correction(obj, triangles, tuple(obj["center"][:2]))
        if back is None:
            continue
        trial = copy.deepcopy(shell)
        _shift(trial, v.object, back, family)
        moved = {v.object, *family.get(v.object, ())}
        worst = None
        for k, b in objs.items():
            if k in moved:
                continue
            was, now = _overlap_fraction(obj, b), _overlap_fraction(trial["objects"][v.object], b)
            if now > HELD_OVERLAP and now > was + 1e-6 and (worst is None or now > worst[1]):
                worst = (k, now)
        if worst is not None:
            out.append({"box": v.object, "into": worst[0], "overlap": round(worst[1], 3),
                        "return_m": round(float(np.hypot(back[0], back[1])), 3), "off_plate_m": round(float(v.magnitude or 0), 3)})
    return out


# ── $LR_OVERLAP_OWNER=realpose (RoomTwin change) ──
# One owner for overlaps, no push anywhere: every object_clash and wall_clash, for EVERY box (fixed or not), is
# deferred to the realpose re-place step (seed stage, seed_edit/realpose_hook.py): not an error for the search,
# the converge loop or the gate, and no candidate (dewrap, snap, separate, joint_shrink) is generated for it.
# floating / sunk / outside_room stay with the upstream repair. Unset / "0" = upstream; any other value raises.
OWNER_ENV = "LR_OVERLAP_OWNER"
DEFER_KINDS = ("object_clash", "wall_clash")
OWNER_REASON = ("$LR_OVERLAP_OWNER=realpose: object / wall clashes belong to the realpose re-place step (photo evidence chooses the "
                "mover; never pushed by the LR-A rule repair)")


def overlap_owner_realpose() -> bool:
    v = os.environ.get(OWNER_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "realpose":
        return True
    raise ValueError(f"${OWNER_ENV}={v!r} not in ('', '0', 'realpose')")


def defer_report_on() -> bool:
    """layout_report / layout_validation carry deferred_to_ours when either deferral flag is on."""
    return overlap_owner_realpose() or keep_flag_on()


def is_deferred(v, keep, objects) -> bool:
    """A violation that involves only evidence-fixed boxes: a fixed pair, or a fixed box alone (its partner is a wall / opening).
    $LR_OVERLAP_OWNER=realpose: every DEFER_KINDS violation, fixed or not."""
    if v.kind in DEFER_KINDS and overlap_owner_realpose():
        return True
    return bool(keep) and v.object in keep and (v.other not in objects or v.other in keep)


def live_errors(shell: dict[str, Any], keep=frozenset()) -> list:
    """check() errors, minus the ones deferred to ours. keep empty and $LR_OVERLAP_OWNER unset -> exactly the upstream list."""
    errors = [v for v in check(shell) if v.severity == "error"]
    if not keep and not overlap_owner_realpose():
        return errors
    objects = shell.get("objects") or {}
    return [v for v in errors if not is_deferred(v, keep, objects)]


def deferred_errors(shell: dict[str, Any], keep) -> list:
    objects = shell.get("objects") or {}
    return [v for v in check(shell) if v.severity == "error" and is_deferred(v, keep, objects)]


def deferred_records(violations, keep, objects) -> list[dict]:
    """layout_report.json / layout_validation.json rows: the violations deferred to ours (unresolved overlaps for the realpose
    re-place step), one per violation."""
    out = []
    for v in violations:
        if v.severity != "error" or not is_deferred(v, keep, objects):
            continue
        pair = v.other in objects
        owner = v.kind in DEFER_KINDS and overlap_owner_realpose()
        out.append({"box": v.object, "other": v.other if pair else None, "kind": v.kind, "magnitude_m": round(float(v.magnitude or 0.0), 4),
                    "detail": v.detail, **({"owner": "realpose", "physics_ready": False} if owner else {}),
                    "reason": (OWNER_REASON if owner else
                               "both boxes evidence-fixed (skip-pair): unresolved overlap handed to the realpose re-place step; "
                               "re-place by photo, never push" if pair else
                               "box evidence-fixed: not moved by the LR-A rule repair; handed to ours (re-place by photo, never push)")})
    return out


def _changed_keep(before: dict, after: dict, keep) -> list[str]:
    """Evidence-fixed boxes whose centre / size / yaw differ between two shells (or that are gone). Exact compare: an untouched
    box is a deep copy, so no tolerance (no new threshold)."""
    out = []
    for oid in sorted(keep):
        a = (before.get("objects") or {}).get(oid)
        if a is None:
            continue
        b = (after.get("objects") or {}).get(oid)
        if b is None or any(a.get(k) != b.get(k) for k in ("center", "size", "yaw")):
            out.append(oid)
    return out


SHRINK_MAX = 0.35    # a box may not lose more than this fraction of a dimension
# Only these get trimmed. RoomPlan merges ADJACENT INSTALLED units — a counter with the wall behind
# it, an oven into its cabinet run — and records the result deeper than the thing it bounds. It
# does not do that to a standalone table, so trimming a table 30% to clear a wall is inventing a
# different table. Airbnb-Cam's Table0 lost a third of its width that way, which is why this list
# exists rather than a blanket permission.
SHRINKABLE = {"storage", "cabinet", "counter", "oven", "stove", "sink", "dishwasher",
              "washer", "refrigerator", "shelf", "bathtub"}
JOINT_SHRINK_MAX = 0.12   # a JOINT trim takes a little off each, never a lot off one
ROOM_BUFFER = 0.10   # the floor plate traces the inner wall face; a flush unit overhangs it


# ── the room, as facts ───────────────────────────────────────────────────────
def attachments(obj, walls, tol: float = ANCHOR_TOL) -> dict[str, float]:
    """Walls this object is installed against → {wall_id: signed gap}."""
    out = {}
    for wall_id, wall in (walls or {}).items():
        measured = wall_distance(obj, wall)
        if measured is None:
            continue
        gap, along_t = measured
        length = wall_frame(wall)[3]
        if abs(gap) <= tol and -0.10 <= along_t <= length + 0.10:
            out[wall_id] = gap
    return out


def _volume(obj) -> float:
    return max(1e-9, obj["size"][0] * obj["size"][1] * obj["size"][2])


def _overlap_fraction(a, b) -> float:
    """Intersection volume over the SMALLER box's volume.

    Min-normalised rather than IoU on purpose: a small duplicate annotation sitting entirely inside
    a larger one scores ~1.0 here, where IoU would stay low and miss it.
    """
    mtv = obb_mtv(_obb(a), _obb(b))
    if not mtv:
        return 0.0
    az0, az1 = a["center"][2] - a["size"][2] / 2, a["center"][2] + a["size"][2] / 2
    bz0, bz1 = b["center"][2] - b["size"][2] / 2, b["center"][2] + b["size"][2] / 2
    z = min(az1, bz1) - max(az0, bz0)
    if z <= 0:
        return 0.0
    # footprint intersection area, approximated from the separating-axis depth against the
    # shorter shared edge — enough to rank duplicates, and it never over-reports
    small = min(a["size"][0] * a["size"][1], b["size"][0] * b["size"][1])
    inter = min(mtv[0] * min(max(a["size"][0], a["size"][1]),
                             max(b["size"][0], b["size"][1])), small)
    return (inter * z) / min(_volume(a), _volume(b))


def duplicates(shell: dict[str, Any]) -> set[tuple[str, str]]:
    """Pairs that were already heavily overlapping in the INPUT — duplicate detections.

    Decided from the input alone, before any solver runs, so it cannot be gamed: a solver has no
    way to manufacture the initial overlap that would license a deletion.
    """
    objects = shell.get("objects") or {}
    ids = list(objects)
    found = set()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = objects[ids[i]], objects[ids[j]]
            big, small = max(_volume(a), _volume(b)), min(_volume(a), _volume(b))
            if big > DUP_VOLUME_RATIO * small:
                continue                    # containment, not duplication — see DUP_VOLUME_RATIO
            same = a.get("category") == b.get("category")
            if _overlap_fraction(a, b) >= (DUP_SAME if same else DUP_CROSS):
                found.add((ids[i], ids[j]))
    return found


def groups(shell: dict[str, Any]) -> dict[str, set[str]]:
    """parent -> the objects that move with it, so a table carries its chairs."""
    graph = build_graph(shell, name="repair")
    out: dict[str, set[str]] = {}
    for edge in graph.relation("belongs_to"):
        out.setdefault(edge.target, set()).add(edge.source)
    return out


# ── the score every action must beat ─────────────────────────────────────────
def score(shell, baseline, held, exempt: str | None = None, keep=frozenset()) -> tuple[int, int, float, float]:
    """(violations, anchors broken, total penetration, displacement). Lexicographic, lower better.

    Penetration sits third for a reason. Without it a repair that needs two steps can never take
    the first: trimming an over-deep counter clears the wall behind it and reveals a 7 cm clip on
    the wall beside it, so the violation COUNT is unchanged and a count-only gate discards the
    trim — the room is measurably closer to correct and the solver cannot tell. Ranking depth
    below violations and anchors keeps the guarantee (neither can rise) while letting genuine
    progress through, and since every accepted action strictly reduces a quantity bounded at zero,
    the loop still terminates.
    """
    errors = live_errors(shell, keep)   # keep empty (flag off) = every error, as upstream; else minus the ones deferred to ours
    now = {oid: set(attachments(o, shell.get("walls") or {}))
           for oid, o in (shell.get("objects") or {}).items()}
    # `exempt` is the object an action is resizing. A box that is legitimately smaller than it was
    # recorded cannot still reach both walls of the corner it was merged across, and counting that
    # as damage rejected the only correct repair for an over-deep counter run. Every OTHER object's
    # anchors stay protected — the thing that must never happen is one edit quietly displacing
    # something else.
    broken = sum(len(walls - now.get(oid, set()))
                 for oid, walls in held.items() if oid != exempt)
    moved = 0.0
    for oid, obj in (shell.get("objects") or {}).items():
        was = (baseline.get("objects") or {}).get(oid)
        if was:
            moved += math.dist(obj["center"][:2], was["center"][:2])
    # A furniture item that travelled half a metre from where it was scanned is a defect in its own
    # right, not a tiebreak. Counting it only as "displacement", ranked below penetration, let the
    # search buy one fewer overlap with a 54 cm slide across the room — legal, cheaper on paper,
    # and obviously wrong to anyone looking at the result. Wall-mounted things are exempt: sliding
    # a fixture along its own wall is how a fixture is repaired.
    implausible = 0
    for oid, obj in (shell.get("objects") or {}).items():
        was = (baseline.get("objects") or {}).get(oid)
        if not was or oid == exempt:
            continue
        if math.dist(obj["center"][:2], was["center"][:2]) > REVIEW_SHIFT and oid in held:
            implausible += 1
    penetration = sum(float(v.magnitude or 0.0) for v in errors)
    # A collision and a unit knocked off its wall are counted as the SAME kind of defect, in one
    # term. Ranking violations strictly above anchors let the search trade a dishwasher's wall for
    # one fewer clash, which is a worse room by eye and a better score on paper — Airbnb-Cam's
    # Table0 travelled 54 cm off its wall to remove a single overlap. Equal weight makes the trade
    # explicit instead of automatic, and penetration then breaks the tie.
    return (len(errors) + broken + implausible, round(penetration, 4), round(moved, 4))


# ── the actions ──────────────────────────────────────────────────────────────
def _shift(shell, object_id, delta, family):
    """Move an object and everything that belongs to it, so a group stays a group."""
    for oid in (object_id, *sorted(family.get(object_id, ()))):
        obj = (shell.get("objects") or {}).get(oid)
        if obj:
            obj["center"][0] = round(obj["center"][0] + float(delta[0]), 4)
            obj["center"][1] = round(obj["center"][1] + float(delta[1]), 4)


def _flush_to(obj, wall, inward) -> float:
    """The perpendicular offset an object installed against this wall should have: touching its
    inner face, with nothing of it inside the wall."""
    return _support(obj, inward) + wall.get("thickness", 0.0) / 2.0


def _snap_delta(obj, wall):
    """The move that puts this object's back face on its wall's line, on the side it is already on."""
    start, along, normal, length = wall_frame(wall)
    inward = normal
    centre = np.array(obj["center"][:2], float)
    perp = float(np.dot(centre - start, inward))
    # Far enough that the box is out of the wall AND that `check` agrees. For a 3 cm wardrobe
    # panel on a 0.1 mm wall those differ: its back face clears the wall 1.6 cm out while its
    # centre is still inside the tolerance band, so aiming at the geometry alone leaves the
    # violation exactly where it was.
    clear = max(_support(obj, inward) + wall.get("thickness", 0.0) / 2.0,
                adjust._wall_slab(wall) + SEPARATION)
    want = math.copysign(clear, perp if perp else 1.0)
    return inward * (want - perp)


def _dewrap_delta(a, b, wall):
    """Separate two units on the SAME wall by sliding ALONG it — a 1-D problem, solved in 1-D."""
    start, along, _normal, _length = wall_frame(wall)
    ta = float(np.dot(np.array(a["center"][:2], float) - start, along))
    tb = float(np.dot(np.array(b["center"][:2], float) - start, along))
    half_a, half_b = _support(a, along), _support(b, along)
    gap = abs(tb - ta) - (half_a + half_b)
    if gap >= 0:
        return None
    push = (-gap + SEPARATION) / 2.0
    direction = 1.0 if tb >= ta else -1.0
    return along * (-push * direction), along * (push * direction)


def _floor_correction(obj, triangles, position) -> np.ndarray | None:
    """Shortest vector that brings a footprint hanging off the plate back onto it.

    Each outside corner is pulled to its nearest point on the plate's boundary; the corner that is
    furthest out sets the move. Using the mesh rather than a bounding box matters here: an L-shaped
    or multi-room plate has interior boundary that an AABB cannot see, and pulling an object toward
    the middle of a bounding box can push it straight through the notch.
    """
    if not triangles:
        return None
    corners = object_footprint(obj) + (np.asarray(position, float)
                                       - np.asarray(obj["center"][:2], float))
    worst, best_vec = 0.0, None
    for corner in corners:
        if _inside_floor(corner, triangles):
            continue
        near, dist = None, float("inf")
        for a, b, c in triangles:
            for i, j in ((a, b), (b, c), (c, a)):
                edge = j - i
                length_sq = float(np.dot(edge, edge)) or 1e-12
                t = max(0.0, min(1.0, float(np.dot(corner - i, edge)) / length_sq))
                point = i + t * edge
                d = float(np.linalg.norm(corner - point))
                if d < dist:
                    near, dist = point, d
        if near is not None and dist > worst:
            worst, best_vec = dist, near - corner
    if best_vec is None or worst <= FLOOR_OUT_TOL:
        return None
    norm = float(np.linalg.norm(best_vec)) or 1.0
    return best_vec / norm * (worst + SEPARATION)


def _corner_fit(obj, wall_a, wall_b):
    """Trim just enough, and translate, so a unit touches BOTH walls of its corner.

    The case a human reads instantly and the generic solver cannot: a wardrobe stands in a corner,
    is recorded slightly too deep, and reads as inside one wall while sitting 11 cm off the other.
    Pushing it out of the first wall answers the violation and leaves it floating away from the
    second — which is worse, not better, and is exactly what the plain shrink did here. The unit
    belongs against both, so the repair is to make it fit the corner.
    """
    deltas, size = [], list(obj["size"])
    for wall in (wall_a, wall_b):
        start, along, normal, _length = wall_frame(wall)
        centre = np.array(obj["center"][:2], float)
        perp = float(np.dot(centre - start, normal))
        want = math.copysign(_support(obj, normal) + wall.get("thickness", 0.0) / 2.0,
                             perp if perp else 1.0)
        gap = abs(perp) - abs(want)          # + means it stands off the wall, - means it is in it
        deltas.append((normal, perp, want, gap))
    # trim the axis facing whichever wall it is INSIDE, by that much, then re-seat against both
    yaw = math.radians(obj.get("yaw", 0.0))
    axes = (np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)]))
    for normal, _perp, _want, gap in deltas:
        if gap >= -1e-4:
            continue
        which = 0 if abs(float(np.dot(axes[0], normal))) > abs(float(np.dot(axes[1], normal))) else 1
        trimmed = size[which] + gap - SEPARATION
        if trimmed < size[which] * (1.0 - SHRINK_MAX) or trimmed < 0.12:
            return None
        size[which] = round(trimmed, 4)
    return size


def _axis_facing(obj, direction) -> int:
    """Which of the box's own two horizontal axes points most along ``direction``."""
    yaw = math.radians(obj.get("yaw", 0.0))
    axis_x = np.array([math.cos(yaw), math.sin(yaw)])
    axis_y = np.array([-math.sin(yaw), math.cos(yaw)])
    return 0 if abs(float(np.dot(axis_x, direction))) > abs(float(np.dot(axis_y, direction))) else 1


def _joint_shrink(a, b, axis, depth, only=None):
    """Take HALF the overlap off each of two boxes, along the axis they overlap on.

    only=0 / 1 ($LR_LAYOUT_KEEP_OURS, the other box is evidence-fixed): the whole trim (the sum of both halves) comes off that
    one box, under the same JOINT_SHRINK_MAX cap, so "a little off" still holds; the returned size of the fixed box is unchanged.

    The case this exists for is a room that is simply over-full once everything is where it belongs.
    Both units are correctly against their walls, neither may move without leaving them, and the
    only remaining freedom is size — so the right answer is a few centimetres off each rather than
    a large trim on one or a large slide on either. Capped hard: a joint trim is a small correction
    to two slightly generous boxes, and if it needs to be more than that the problem is not size.
    """
    out = []
    for i, obj in enumerate((a, b)):
        if only is not None and i != only:
            out.append(list(obj["size"]))
            continue
        which = _axis_facing(obj, np.asarray(axis, float))
        size = list(obj["size"])
        take = depth / 2.0 + SEPARATION if only is None else depth + 2.0 * SEPARATION
        if take > size[which] * JOINT_SHRINK_MAX:
            return None                      # too much to call it a trim
        size[which] = round(size[which] - take, 4)
        if size[which] < 0.12:
            return None
        out.append(size)
    return out


def _shrink_to_clear(obj, wall, depth):
    """Trim the axis that faces this wall by what is buried, then re-seat against it."""
    start, along, normal, _length = wall_frame(wall)
    yaw = math.radians(obj.get("yaw", 0.0))
    axis_x = np.array([math.cos(yaw), math.sin(yaw)])
    axis_y = np.array([-math.sin(yaw), math.cos(yaw)])
    which = 0 if abs(float(np.dot(axis_x, normal))) > abs(float(np.dot(axis_y, normal))) else 1
    size = list(obj["size"])
    # Trim by what is buried, ONCE. Doubling it would be right for a shrink about the centre, but
    # the box is re-seated against the wall immediately afterwards, so the far face does not move.
    # With the doubling, every real case exceeded SHRINK_MAX and no shrink was ever offered.
    trimmed = size[which] - (depth + SEPARATION)
    if trimmed < size[which] * (1.0 - SHRINK_MAX) or trimmed < 0.12:
        return None
    size[which] = round(trimmed, 4)
    return size, which


# ── $LR_EVIDENCE_TRIM (RoomTwin change; default off) ──
# Size-only fixes of the clashes deferred under $LR_OVERLAP_OWNER=realpose (moves stay with realpose; no push
# anywhere). The upstream _joint_shrink takes a blind 50/50; here the face and the box to trim are chosen from
# evidence: own_bound.face_test (the two-sided end test on frame depth) on the face of each box that reaches
# into the other.
#   object clash: one face unmeasured -> the whole trim on that box (_joint_shrink only=; trim_unmeasured_face);
#     both unmeasured -> 50/50 (trim_neither_measured); both measured -> 50/50 (trim_both_measured), or only=
#     the non-fixed box when one is fixed (internal_harness.fixed_by: a fixed box is trimmed only on an
#     unmeasured face); deferred when both are fixed or the fixed set is unknown (no evidence file). Upstream
#     JOINT_SHRINK_MAX (12 %) cap.
#   wall clash: _shrink_to_clear (upstream SHRINK_MAX) on the face toward the wall only if that face is
#     unmeasured; else deferred.
#   Every trim is one-sided: the trimmed face moves in, the opposite face stays put (the centre moves by half
#     the trim, never more). Kept only if the clash is cleared (a trim inside the old footprint cannot create a
#     new one). Every trim / refusal goes to the repair log (layout_report.json decisions): box, face, before ->
#     after, the face tests. What is left stays deferred.
# Needs $LR_OVERLAP_OWNER=realpose (one owner: with the upstream repair owning clashes its own repair trims) and
# the frame depth of the seed_edit pass (own_bound.load_frames). Unset / "0" = nothing read or imported.
TRIM_ENV = "LR_EVIDENCE_TRIM"


def evidence_trim_on() -> bool:
    v = os.environ.get(TRIM_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v != "1":
        raise ValueError(f"${TRIM_ENV}={v!r} not in ('0', '1')")
    if not overlap_owner_realpose():
        raise ValueError(f"${TRIM_ENV}=1 needs ${OWNER_ENV}=realpose (otherwise LR-A's own repair owns the clashes)")
    return True


def _axis_vec(obj, which) -> np.ndarray:
    yaw = math.radians(obj.get("yaw", 0.0))
    return np.array([math.cos(yaw), math.sin(yaw)]) if which == 0 else np.array([-math.sin(yaw), math.cos(yaw)])


def _face_toward(obj, which, direction) -> str:
    return "+" if float(np.dot(_axis_vec(obj, which), np.asarray(direction, float))) > 0 else "-"


def _one_sided(obj, which, face, new_len) -> dict:
    """A copy of obj with axis `which` set to new_len by moving face `face` only (the opposite face stays put)."""
    out = copy.deepcopy(obj)
    d = float(obj["size"][which]) - float(new_len)
    shift = _axis_vec(obj, which) * (-d / 2.0 if face == "+" else d / 2.0)
    out["center"][0] = round(float(obj["center"][0]) + float(shift[0]), 4)
    out["center"][1] = round(float(obj["center"][1]) + float(shift[1]), 4)
    out["size"][which] = new_len
    return out


def _box_rec(o) -> dict:
    return {"center": [round(float(v), 4) for v in o["center"]], "size": [round(float(v), 4) for v in o["size"]],
            "yaw": o.get("yaw", 0.0)}


def _fixed_set(shell, keep) -> frozenset | None:
    """Fixed boxes = keep ($LR_LAYOUT_KEEP_OURS) | internal_harness.fixed_names of the run's evidence file (one definition,
    fixed_by); None = no evidence file (fixed status unknown)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import internal_harness as _ih
    sd = (shell.get("meta") or {}).get("batch_dir")
    ev = _ih.load_evidence(sd) if sd else None
    if ev is None:
        return frozenset(keep) if keep else None
    return frozenset(_ih.fixed_names(ev)) | frozenset(keep)


def _face(name, obj, which, face, frames, cache) -> dict:
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import own_bound as _ob
    k = (name, tuple(obj["center"]), tuple(obj["size"]), obj.get("yaw", 0.0), which, face)
    if k not in cache:
        cache[k] = _ob.face_test(obj, which, face, frames)
    return cache[k]


def _trim_pair(shell, a_id, b_id, frames, fixed, cache, site) -> dict:
    from .graph import CLASH_TOL
    objs = shell["objects"]
    a, b = objs[a_id], objs[b_id]
    rec = {"action": "evidence_trim", "site": site, "kind": "object_clash", "pair": [a_id, b_id]}
    mtv = obb_mtv(_obb(a), _obb(b))
    if not mtv or mtv[0] <= CLASH_TOL:
        return {**rec, "result": "cleared earlier", "detail": "no overlap left (an earlier trim in this pass cleared it)"}
    depth, axis = float(mtv[0]), np.asarray(mtv[1], float)        # axis oriented a -> b (graph.obb_mtv)
    wa, wb = _axis_facing(a, axis), _axis_facing(b, axis)
    fa, fb = _face_toward(a, wa, axis), _face_toward(b, wb, -axis)
    ta, tb = _face(a_id, a, wa, fa, frames, cache), _face(b_id, b, wb, fb, frames, cache)
    rec.update(depth_m=round(depth, 4), faces={a_id: {"axis": "xy"[wa], "face": fa, **ta}, b_id: {"axis": "xy"[wb], "face": fb, **tb}})
    ma, mb = ta["measured"], tb["measured"]
    if ma != mb:
        only, rule = (1 if ma else 0), "trim_unmeasured_face"
    elif not ma:
        only, rule = None, "trim_neither_measured"
    else:
        rule = "trim_both_measured"
        if fixed is None:
            return {**rec, "rule": rule, "result": "deferred", "detail": "both faces measured and the fixed set is unknown "
                    "(no internal_harness evidence file): left to realpose"}
        ka, kb = a_id in fixed, b_id in fixed
        if ka and kb:
            return {**rec, "rule": rule, "result": "deferred", "detail": "both faces measured, both boxes fixed: left to realpose"}
        only = (1 if ka else 0) if (ka or kb) else None
    rec["rule"] = rule
    sizes = _joint_shrink(a, b, axis, depth, only=only)
    if sizes is None:
        return {**rec, "result": "refused", "detail": f"over LR-A's JOINT_SHRINK_MAX {JOINT_SHRINK_MAX} of the trimmed side "
                "(or under 0.12 m): left to realpose"}
    new = {}
    for i, (oid, obj, w, f) in enumerate(((a_id, a, wa, fa), (b_id, b, wb, fb))):
        if only is None or i == only:
            new[oid] = (w, f, _one_sided(obj, w, f, sizes[i][w]))
    na, nb = (new[a_id][2] if a_id in new else a), (new[b_id][2] if b_id in new else b)
    left = obb_mtv(_obb(na), _obb(nb))
    if left and left[0] > CLASH_TOL:
        return {**rec, "result": "refused", "detail": f"the trim would leave {left[0]:.4f} m (box axes not aligned with the "
                "overlap): left to realpose"}
    rec["trims"] = []
    for oid, (w, f, o) in new.items():
        rec["trims"].append({"box": oid, "axis": "xy"[w], "face": f, "cm": round((objs[oid]["size"][w] - o["size"][w]) * 100, 2),
                             "before": _box_rec(objs[oid]), "after": _box_rec(o)})
        objs[oid] = o
    return {**rec, "result": "trimmed"}


def _trim_wall(shell, v, frames, cache, site) -> dict:
    objs, walls = shell["objects"], shell.get("walls") or {}
    obj, wall = objs[v.object], walls.get(v.other or "")
    rec = {"action": "evidence_trim", "site": site, "kind": "wall_clash", "box": v.object, "wall": v.other}
    if wall is None or not v.magnitude:
        return {**rec, "result": "deferred", "detail": "centre inside the wall (no crossing depth): a pose question, left to realpose"}
    depth = adjust._wall_crossing(obj, wall)
    if depth <= adjust.WALL_CROSS_TOL:
        return {**rec, "result": "cleared earlier", "detail": "no crossing left"}
    start, _along, normal, _length = wall_frame(wall)
    side = math.copysign(1.0, float(np.dot(np.asarray(obj["center"][:2], float) - start, normal)) or 1.0)
    w = _axis_facing(obj, normal)
    f = _face_toward(obj, w, -side * normal)                          # the face on the far side of the wall line
    t = _face(v.object, obj, w, f, frames, cache)
    rec.update(depth_m=round(depth, 4), face={"axis": "xy"[w], "face": f, **t})
    if t["measured"]:
        return {**rec, "rule": "wall_face_measured", "result": "deferred", "detail": "the face toward the wall is measured: a pose "
                "question, left to realpose"}
    rec["rule"] = "wall_trim_unmeasured_face"
    res = _shrink_to_clear(obj, wall, depth)
    if res is None:
        return {**rec, "result": "refused", "detail": f"over LR-A's SHRINK_MAX {SHRINK_MAX} (or under 0.12 m): left to realpose"}
    size, which = res
    o = _one_sided(obj, which, f, size[which])
    left = adjust._wall_crossing(o, wall)
    if left > adjust.WALL_CROSS_TOL:
        return {**rec, "result": "refused", "detail": f"the trim would leave {left:.4f} m in the wall: left to realpose"}
    rec["trims"] = [{"box": v.object, "axis": "xy"[which], "face": f, "cm": round((obj["size"][which] - size[which]) * 100, 2),
                     "before": _box_rec(obj), "after": _box_rec(o)}]
    objs[v.object] = o
    return {**rec, "result": "trimmed"}


def evidence_trim(shell: dict[str, Any], keep=frozenset(), *, site: str = "layout", pairs_with=None) -> list[dict]:
    """In place: the evidence trim of every deferred clash (object pairs first, then walls; sorted by name). pairs_with = only
    object clashes with a box in this set (post-merge site); None = every clash. -> log records (first = the source record)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import own_bound as _ob
    sd = (shell.get("meta") or {}).get("batch_dir")
    frames, src = _ob.load_frames(sd) if sd else (None, {"missing": "the shell has no meta.batch_dir (scene_data dir)"})
    head = {"action": "evidence_trim_source", "site": site, "rule": f"${TRIM_ENV}=1 (layout/repair.py evidence_trim)", **src}
    if frames is None:
        print(f"  [layout] evidence trim ({site}) not run: {src['missing']}; every clash stays deferred", flush=True)
        return [{**head, "result": "not run: every clash stays deferred to realpose"}]
    fixed = _fixed_set(shell, keep)
    head["fixed"] = sorted(fixed) if fixed is not None else None
    vs = sorted((v for v in check(shell) if v.severity == "error" and v.kind in DEFER_KINDS),
                key=lambda v: (v.kind, v.object, v.other or ""))
    if pairs_with is not None:
        vs = [v for v in vs if v.kind == "object_clash" and (v.object in pairs_with or v.other in pairs_with)]
    cache, out = {}, [head]
    for v in vs:
        r = (_trim_pair(shell, v.object, v.other, frames, fixed, cache, site) if v.kind == "object_clash"
             else _trim_wall(shell, v, frames, cache, site))
        out.append(r)
        what = "/".join(r["pair"]) if "pair" in r else f"{r['box']}/{r['wall']}"
        print(f"  [layout] evidence trim ({site}) {what}: {r['result']}"
              + "".join(f"; {t['box']} {t['axis']}{t['face']} -{t['cm']} cm" for t in r.get("trims", []))
              + (f" ({r['rule']})" if r.get("rule") else ""), flush=True)
    return out


def postmerge_trim(shell: dict[str, Any], merged, scene_data_dir) -> list[dict]:
    """export_room hook: after the SHELL merge (_apply_shell_merges) and the layout boxes, a merged unit takes
    the category of its largest member, so a pair the layout exempted (sink_storage x storage: expected_pair) or kept is an
    object clash in the final room. The same evidence trim, on the object clashes
    that involve a merged unit; record -> <scene_data>/layout_postmerge_trim.json (rewritten by each export, same inputs ->
    same content)."""
    import json as _json
    from pathlib import Path as _P
    names = sorted(n for n in merged if n in (shell.get("objects") or {}))
    view = {"objects": shell.get("objects") or {}, "walls": {}, "openings": {}, "floor_z": float(shell.get("floor_z", 0.0)),
            "meta": {"batch_dir": str(scene_data_dir)}}
    log = evidence_trim(view, site="post_merge", pairs_with=set(names)) if names else []
    _P(scene_data_dir, "layout_postmerge_trim.json").write_text(_json.dumps(
        {"merged": names, "records": log}, indent=1, default=str))
    return log


@dataclass
class Candidate:
    """One legal repair, ready to be tried and kept only if it earns its place."""

    kind: str
    detail: str
    apply: Callable[[dict], None]
    exempt: str | None = None        # an object whose own anchors this action may legitimately change


def _candidates(shell, violation, held, family, dups, keep=frozenset()) -> list[Candidate]:
    """Everything worth trying for one violation, cheapest and least invasive first."""
    objects = shell.get("objects") or {}
    walls = shell.get("walls") or {}
    obj = objects.get(violation.object)
    if obj is None:
        return []
    if violation.kind in DEFER_KINDS and overlap_owner_realpose():   # RoomTwin change: no push / snap / shrink for clashes
        return []
    out: list[Candidate] = []

    # 0. a duplicate detection is deleted, never rearranged — only when armed. See the module
    #    docstring: this is the one action whose failure is invisible downstream.
    for a_id, b_id in (dups if _dropping_armed() else ()):
        if violation.object not in (a_id, b_id):
            continue
        other = b_id if a_id == violation.object else a_id
        for victim in (violation.object, other):
            if victim in family:            # never delete something that hosts a group
                continue
            if victim in keep:              # $LR_LAYOUT_KEEP_OURS: never delete an evidence-fixed box
                continue
            if objects[victim].get("merged_from"):
                # The box merge fused this unit out of several detections one step earlier, on
                # evidence this pass does not have. Undoing that silently — and it is silent, the
                # object simply stops existing — costs the scan every member of the run: Kitchen's
                # Oven_Storage_Stove0 was five boxes, two ovens and two stoves among them.
                continue
            out.append(Candidate("drop", f"{victim} duplicates {a_id if victim == b_id else b_id}",
                                 (lambda v: lambda s: s["objects"].pop(v, None))(victim)))

    if violation.kind in ("wall_clash", "outside_room"):
        wall_id = violation.other if violation.other in walls else None
        # ONLY walls this object is genuinely installed against. The old 0.75 m sweep offered any
        # wall within three quarters of a metre as somewhere the object "belongs", and Airbnb-Cam's
        # Table0 was duly snapped onto a wall 50 cm away — abandoning the wall it was actually
        # touching. Half a metre from a wall is not against it.
        near = attachments(obj, walls, tol=ANCHOR_TOL)

        # 2a. the minimal repair: push straight out of the wall it is inside, by exactly the depth
        if wall_id:
            wall = walls[wall_id]
            depth = adjust._wall_crossing(obj, wall)
            if depth > 0:
                _start, _along, normal, _length = wall_frame(wall)
                centre = np.array(obj["center"][:2], float)
                side = math.copysign(1.0, float(np.dot(centre - _start, normal)) or 1.0)
                push = normal * side * (depth + SEPARATION)
                out.append(Candidate("push", f"{violation.object} out of {wall_id}",
                                     (lambda d, o: lambda s: _shift(s, o, d, family))(
                                         push, violation.object)))

        # 2b. keep the wall it IS against and slide ALONG it until clear of the one it crosses.
        # This is what a person does, and until now nothing in the action set could express it:
        # the only wall repair was "seat it against wall X", so clearing wall B meant adopting
        # some other wall as home.
        if wall_id:
            crossed = walls[wall_id]
            for home_id in sorted(near):
                if home_id == wall_id:
                    continue
                _s, along, _n, _l = wall_frame(walls[home_id])
                for direction in (1.0, -1.0):
                    probe = copy.deepcopy(obj)
                    step = 0.0
                    for _ in range(60):                 # 2 cm steps, up to 1.2 m
                        step += 0.02
                        probe["center"][0] = obj["center"][0] + along[0] * direction * step
                        probe["center"][1] = obj["center"][1] + along[1] * direction * step
                        if adjust._wall_crossing(probe, crossed) <= 0.0:
                            break
                    else:
                        continue
                    delta = along * direction * (step + SEPARATION)
                    out.append(Candidate(
                        "slide", f"{violation.object} along {home_id}, clear of {wall_id}",
                        (lambda d, o: lambda s: _shift(s, o, d, family))(delta, violation.object)))

        for candidate_wall in ([wall_id] if wall_id else []) + sorted(near):
            wall = walls.get(candidate_wall or "")
            if not wall:
                continue
            # 2. put it back flush against its wall
            delta = _snap_delta(obj, wall)
            if float(np.linalg.norm(delta)) > 1e-4:
                out.append(Candidate("snap", f"{violation.object} flush to {candidate_wall}",
                                     (lambda d, o: lambda s: _shift(s, o, d, family))(delta,
                                                                                      violation.object)))
            # 6. a box measured deeper than the thing it bounds, trimmed and re-seated
            depth = adjust._wall_crossing(obj, wall)
            may_shrink = in_category(obj.get("category", ""), SHRINKABLE) and bool(near)
            trimmed = _shrink_to_clear(obj, wall, depth) if (depth > 0 and may_shrink) else None
            if trimmed:
                size, _which = trimmed

                def _do(o=violation.object, sz=size, w=candidate_wall):
                    def run(s):
                        s["objects"][o]["size"] = sz
                        s["objects"][o]["center"][0] += float(_snap_delta(s["objects"][o],
                                                                         s["walls"][w])[0])
                        s["objects"][o]["center"][1] += float(_snap_delta(s["objects"][o],
                                                                          s["walls"][w])[1])
                    return run
                out.append(Candidate("shrink",
                                     f"{violation.object} trimmed to clear {candidate_wall}",
                                     _do(), exempt=violation.object))

    if violation.kind == "outside_room":
        # Bring it back onto the plate. Measured from the nearest point INSIDE the room, so an
        # object whose scan pose is outside can always be pulled back regardless of how far out it
        # started — without this there was no action at all for a box off the floor.
        triangles = _floor_triangles(shell)
        back = _floor_correction(obj, triangles, tuple(obj["center"][:2]))
        if back is not None:
            out.append(Candidate("return", f"{violation.object} back onto the floor plate",
                                 (lambda d, o: lambda s: _shift(s, o, d, family))(back,
                                                                                  violation.object)))

    if violation.kind in ("wall_clash", "outside_room") and in_category(obj.get("category", ""),
                                                                        SHRINKABLE):
        near2 = sorted(attachments(obj, walls, tol=0.45))
        for i in range(len(near2)):
            for j in range(i + 1, len(near2)):
                wall_a, wall_b = walls[near2[i]], walls[near2[j]]
                head_a = math.degrees(math.atan2(*wall_frame(wall_a)[1][::-1])) % 180
                head_b = math.degrees(math.atan2(*wall_frame(wall_b)[1][::-1])) % 180
                if min(abs(head_a - head_b), 180 - abs(head_a - head_b)) < 25.0:
                    continue                      # same direction: not a corner
                fitted = _corner_fit(obj, wall_a, wall_b)
                if not fitted:
                    continue

                def _fit(o=violation.object, sz=fitted, wa=near2[i], wb=near2[j]):
                    def run(s):
                        target = s["objects"][o]
                        target["size"] = sz
                        for wall_id in (wa, wb):
                            d = _snap_delta(target, s["walls"][wall_id])
                            target["center"][0] += float(d[0])
                            target["center"][1] += float(d[1])
                    return run
                out.append(Candidate("corner_fit",
                                     f"{violation.object} fitted into {near2[i]}/{near2[j]}",
                                     _fit(), exempt=violation.object))

    if violation.kind == "fixture_over_opening":
        opening = (shell.get("openings") or {}).get(violation.other or "")
        wall = walls.get((opening or {}).get("wall") or "") if opening else None
        if wall:
            slid = adjust._fixture_escape(obj, wall, opening, tuple(obj["center"][:2]))
            if slid is not None:
                delta = np.asarray(slid, float) - np.asarray(obj["center"][:2], float)
                out.append(Candidate("slide", f"{violation.object} clear of {violation.other}",
                                     (lambda d, o: lambda s: _shift(s, o, d, family))(
                                         delta, violation.object)))

    if violation.kind == "object_clash" and violation.other in objects:
        other = objects[violation.other]
        shared = set(attachments(obj, walls)) & set(attachments(other, walls))
        # $LR_LAYOUT_KEEP_OURS: exactly one of the pair is evidence-fixed -> only the other box moves / shrinks. (Both fixed: the
        # two-sided actions below are still generated; repair() refuses and records each one, nothing is applied.)
        fixed_a, fixed_b = violation.object in keep, violation.other in keep
        free_idx = (1 if fixed_a else 0) if fixed_a != fixed_b else None     # 0 = violation.object is the free box, 1 = .other
        free_id = None if free_idx is None else (violation.object, violation.other)[free_idx]
        # 3. two units on the same wall separate ALONG it
        for wall_id in sorted(shared):
            pair = _dewrap_delta(obj, other, walls[wall_id])
            if pair:
                da, db = pair
                if free_idx is not None:     # the free box alone takes the whole relative slide (equal and opposite halves summed)
                    out.append(Candidate("dewrap", f"{free_id} along {wall_id}, clear of {(violation.object, violation.other)[1 - free_idx]}",
                                         (lambda f, d: lambda s: _shift(s, f, d, family))(
                                             free_id, (da - db) if free_idx == 0 else (db - da))))
                    continue
                out.append(Candidate("dewrap", f"{violation.object}/{violation.other} along {wall_id}",
                                     (lambda a, b, x, y: lambda s: (_shift(s, a, x, family),
                                                                    _shift(s, b, y, family)))(
                                         violation.object, violation.other, da, db)))
        # 5b. both correctly placed and still overlapping: take a little off each
        mtv_joint = obb_mtv(_obb(obj), _obb(other))
        if mtv_joint:
            pair = _joint_shrink(obj, other, mtv_joint[1], mtv_joint[0], only=free_idx)
            if pair:
                def _joint(a_id=violation.object, b_id=violation.other, sizes=pair, only=free_idx):
                    def run(s):
                        for i, (oid, size) in enumerate(zip((a_id, b_id), sizes)):
                            if only is not None and i != only:
                                continue          # the evidence-fixed box is not touched
                            s["objects"][oid]["size"] = size
                            for wall_id in sorted(attachments(s["objects"][oid],
                                                              s.get("walls") or {})):
                                d = _snap_delta(s["objects"][oid], s["walls"][wall_id])
                                s["objects"][oid]["center"][0] += float(d[0])
                                s["objects"][oid]["center"][1] += float(d[1])
                    return run
                out.append(Candidate(
                    "joint_shrink",
                    (f"{violation.object}+{violation.other} each trimmed {mtv_joint[0] / 2 * 100:.0f}cm" if free_idx is None
                     else f"{free_id} trimmed {(mtv_joint[0] + 2 * SEPARATION) * 100:.0f}cm (its partner is evidence-fixed)"),
                    _joint(), exempt=violation.object if free_idx is None else free_id))

        # 4/5. otherwise separate along the MTV, moving whichever side is free
        mtv = obb_mtv(_obb(obj), _obb(other))
        if mtv:
            push = np.array(mtv[1], float) * (mtv[0] + SEPARATION)
            a_fixed = len(attachments(obj, walls)) > 1
            b_fixed = len(attachments(other, walls)) > 1
            options = []
            if not b_fixed:
                options.append((violation.other, push))
            if not a_fixed:
                options.append((violation.object, -push))
            if not options:
                options = [(violation.other, push * 0.5), (violation.object, -push * 0.5)]
            if free_idx is not None:          # $LR_LAYOUT_KEEP_OURS: the free box takes the whole separation
                options = [(violation.object, -push)] if free_idx == 0 else [(violation.other, push)]
            for who, delta in options:
                held_walls = attachments(objects[who], walls)
                if len(held_walls) == 1:      # installed: project the push onto its wall
                    wall = walls[next(iter(held_walls))]
                    along = wall_frame(wall)[1]
                    delta = along * float(np.dot(delta, along))
                if float(np.linalg.norm(delta)) < 1e-4:
                    continue
                out.append(Candidate("separate", f"{who} away from its neighbour",
                                     (lambda w, d: lambda s: _shift(s, w, d, family))(who, delta)))
    return out


def repair(shell: dict[str, Any], *, max_rounds: int = 14, beam: int = 3,
           on_stuck: Callable[[dict, list], dict] | None = None) -> tuple[dict, list[dict]]:
    """Search legal actions for the best room reachable, and return the best one SEEN.

    Strictly greedy was not enough, and Airbnb-Cam is the proof: from its best greedy state every
    single available action scores worse — 2 violations become 3, 4, or 5 — while the room is
    plainly not finished. Two objects need to move together and no single move can start the pair.

    So the search keeps a small beam and is allowed to step through a worse state to reach a better
    one. The guarantee is unchanged, because it is enforced at the END rather than at every step:
    the state returned is the best state ever visited, and the input is in that set. A room can
    therefore never come back worse than it went in — the search simply has room to manoeuvre on
    the way.
    """
    baseline = copy.deepcopy(shell)
    keep = keep_ours(shell)             # $LR_LAYOUT_KEEP_OURS: evidence-fixed boxes (empty = flag off, everything below as upstream)
    skipped: dict[tuple, dict] = {}     # (box, action, detail) -> keep_ours_skip log entry, first seen

    def _skip(box, action, detail, violation):
        skipped.setdefault((box, action, detail), {"action": "keep_ours_skip", "box": box, "skipped_action": action,
                                                   "detail": detail, "violation": violation, "reason": KEEP_REASON})

    work, moves = ground(copy.deepcopy(shell))
    for mv in [m for m in moves if m.object in keep]:   # vertical placement of an evidence-fixed box is not changed either
        work["objects"][mv.object]["center"] = list(baseline["objects"][mv.object]["center"])
        moves.remove(mv)
        _skip(mv.object, "ground", mv.reason, "vertical placement (floor / ceiling)")
    work, opening_moves = reseat_openings(work)
    trim_log = []
    if evidence_trim_on():   # RoomTwin change ($LR_EVIDENCE_TRIM): size-only evidence trims of the deferred
        trim_log = evidence_trim(work, keep)   # clashes, before the search (default off: not called, nothing read)
    held = {oid: set(attachments(o, work.get("walls") or {}))
            for oid, o in (work.get("objects") or {}).items()}
    held = {k: v for k, v in held.items() if v}
    dups = duplicates(baseline) if _dropping_armed() else set()
    family = groups(work)
    if keep:   # a fixed box is never carried along with its parent
        family = {parent: {m for m in members if m not in keep} for parent, members in family.items()}
    log: list[dict] = []
    ckw = {"keep": keep} if keep else {}     # (flag off: _candidates is called with its upstream arguments; scripts/capture/layout_batch.py wraps it)

    start_score = score(work, baseline, held, keep=keep)
    frontier = [(start_score, work, [])]
    best_score, best_state, best_log = start_score, work, []

    for _round in range(max_rounds):
        expanded = []
        for state_score, state, trail in frontier:
            errors = live_errors(state, keep)   # keep empty: every error (upstream); else minus the ones deferred to ours
            if not errors:
                continue
            for violation in errors:
                for candidate in _candidates(state, violation, held, family, dups, **ckw):
                    trial = copy.deepcopy(state)
                    try:
                        candidate.apply(trial)
                    except Exception:                   # noqa: BLE001 — a bad action is just skipped
                        continue
                    if keep:    # guard: no action may change an evidence-fixed box; record and refuse it
                        hit = _changed_keep(state, trial, keep)
                        if hit:
                            for box in hit:
                                _skip(box, candidate.kind, candidate.detail, f"{violation.kind} {violation.object}"
                                      + (f" / {violation.other}" if violation.other else ""))
                            continue
                    trial_score = score(trial, baseline, held, exempt=candidate.exempt, keep=keep)
                    step = trail + [{"action": candidate.kind, "detail": candidate.detail,
                                     "defects": trial_score[0]}]
                    expanded.append((trial_score, trial, step))
                    if trial_score < best_score:
                        best_score, best_state, best_log = trial_score, trial, step
        if not expanded or best_score[0] == 0:
            break
        expanded.sort(key=lambda item: item[0])
        frontier = expanded[:beam]

    work, log = best_state, best_log
    if trim_log:   # $LR_EVIDENCE_TRIM: the trim records lead the log (layout_report.json decisions)
        log = trim_log + list(log)
    current = best_score

    if keep:    # what the search WOULD have done to the violations deferred to ours, per fixed box (the per-action record)
        for violation in deferred_errors(work, keep):
            for candidate in _candidates(work, violation, held, family, dups, **ckw):
                trial = copy.deepcopy(work)
                try:
                    candidate.apply(trial)
                except Exception:                       # noqa: BLE001
                    continue
                for box in _changed_keep(work, trial, keep):
                    _skip(box, candidate.kind, candidate.detail, f"{violation.kind} {violation.object}"
                          + (f" / {violation.other}" if violation.other else ""))
        log = list(log) + list(skipped.values())

    if on_stuck is not None:
        errors = live_errors(work, keep)
        if errors:
            proposed = on_stuck(work, errors)
            if proposed is not None:
                trial_score = score(proposed, baseline, held, keep=keep)
                if trial_score < current:
                    work, current = proposed, trial_score
                    log.append({"action": "photo", "detail": "reference image consulted",
                        "defects": current[0]})

    for oid, obj in (work.get("objects") or {}).items():
        was = (baseline.get("objects") or {}).get(oid)
        if not was:
            continue
        travelled = math.dist(obj["center"][:2], was["center"][:2])
        resized = [round(v, 3) for v in obj["size"]] != [round(v, 3) for v in was["size"]]
        if travelled >= 1e-4 or resized:
            moves.append(Move(oid, [was["center"][0], was["center"][1]],
                              [obj["center"][0], obj["center"][1]], travelled,
                              "trimmed to its measured depth" if resized
                              else "repaired within the room's own structure"))
    return work, moves + opening_moves, log


def solve_v11(shell: dict[str, Any], *, detail: bool = False):
    """Action-based repair with a strict monotone gate. Cannot return a worse room than it got."""
    out, moves, log = repair(shell)
    return (out, moves, log) if detail else out


def solve_v12(shell: dict[str, Any], *, detail: bool = False):
    """v11, with the reference photograph as the last resort rather than the first.

    The action set is deliberately exhausted before any model is asked. By the time ``on_stuck``
    fires, every cheap, checkable, deterministic repair has already been tried and rejected, so the
    question put to the model is narrow and the evidence for it — the crop with the box drawn on
    the photo — is the only thing left that geometry does not have. Its answer goes through the
    same gate as everything else: applied to a copy, kept only if the room improves.
    """
    from pathlib import Path

    from .agent import apply_proposals, propose

    root = Path((shell.get("meta") or {}).get("batch_dir") or ".")

    def ask(state, errors):
        if not root.is_dir() or not (root / "references").is_dir():
            return None
        proposals = [p for v in errors if (p := propose(state, v, root))]
        if not proposals:
            return None
        fixed, _log = apply_proposals(state, proposals)
        return fixed

    out, moves, log = repair(shell, on_stuck=ask)
    return (out, moves, log) if detail else out


def solve_v13(shell: dict[str, Any], *, detail: bool = False):
    """Deterministic first; where its answer is legal but implausible, UNDO it and ask.

    v11 clears Airbnb-Cam — by sliding a table half a metre across the room. Nothing in the
    violation count objects, and to a person the result is obviously wrong: that table did not move
    50 cm, and the wardrobe beside it plainly belongs in its corner rather than 25 cm out from it.
    Scoring cannot see this, because the room is genuinely collision-free either way.

    So a move that is large enough to be a claim rather than a correction is treated as a question,
    not an answer. Those objects are put BACK where the scan measured them — the model is asked
    about the real measurement, not about a guess it would have to unpick — and it answers with
    "attach it to these walls", "it is this size", or "leave it". Whatever it says goes through the
    same gate, and if nothing it proposes beats the deterministic result, that result stands. The
    ceiling is never lower than v11's; only the reasoning is better.
    """
    from pathlib import Path

    from .agent import apply_proposals, propose

    baseline = copy.deepcopy(shell)
    solved, moves, log = repair(shell)
    root = Path((shell.get("meta") or {}).get("batch_dir") or ".")

    walls = solved.get("walls") or {}
    suspects: dict[str, str] = {}
    for oid, obj in (solved.get("objects") or {}).items():
        was = (baseline.get("objects") or {}).get(oid)
        if not was:
            continue
        travelled = math.dist(obj["center"][:2], was["center"][:2])
        if travelled > REVIEW_SHIFT:
            suspects[oid] = f"sliding it {travelled * 100:.0f} cm from where the scan put it"
    for violation in (v for v in check(solved) if v.severity == "error"):
        suspects.setdefault(violation.object, "failing to resolve it at all")

    if not suspects or not root.is_dir() or not (root / "references").is_dir():
        return (solved, moves, log) if detail else solved

    # put the suspects back where the scan measured them, and ask about THAT
    reverted = copy.deepcopy(solved)
    for oid, _why in suspects.items():
        was = (baseline.get("objects") or {}).get(oid)
        if was:
            reverted["objects"][oid]["center"] = list(was["center"])
            reverted["objects"][oid]["size"] = list(was["size"])

    held = {oid: set(attachments(o, walls)) for oid, o in (baseline.get("objects") or {}).items()}
    held = {k: v for k, v in held.items() if v}
    proposals = []
    for violation in check(reverted):
        if violation.severity != "error" or violation.object not in suspects:
            continue
        proposal = propose(reverted, violation, root, suspicion=suspects[violation.object])
        if proposal:
            proposals.append(proposal)
    if not proposals:
        return (solved, moves, log) if detail else solved

    asked, gate = apply_proposals(reverted, proposals)
    # let the deterministic actions clean up whatever the model's edit left behind
    finished, more_moves, more_log = repair(asked)

    if score(finished, baseline, held) < score(solved, baseline, held):
        log = log + [{"action": "rollback+ask", "detail": ", ".join(
            f"{g.get('object_id')}:{g.get('action')}:{'kept' if g.get('accepted') else 'dropped'}"
            for g in gate)}] + more_log
        return (finished, more_moves, log) if detail else finished
    return (solved, moves, log) if detail else solved
