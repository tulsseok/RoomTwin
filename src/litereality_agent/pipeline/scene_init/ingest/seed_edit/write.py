"""seed_edit write: write decided seed edits into objects.pkl.

RoomTwin addition. Runs only behind $LR_SEED_EDIT=1 (scene_init/flow.py hook, between
merge_for_scan and run_layout, so layout_baseline.json includes the new boxes).
Never touches objects.extracted.pkl (the baseline's source_key). No model calls.

Decisions come from outside: run.run_all's seed_edits.json (flow hook), or a JSON list in $LR_SEED_EDITS_FILE (direct use).
This module does not accept/reject candidates on evidence; it refuses only edits it cannot write
(unknown op or category, missing or merged parent, invalid box) and logs every refusal.

Edit schema (extra keys such as candidate_id / evidence / rank / vlm / reason go to the log verbatim):
  {"op": "seed_add", "category": "Table", "box": {"center": [x, y, z], "size": [along, across, height],
   "yaw": deg}}                        box in the layout SHELL Z-up world (= layout_shell.json, evidence.py)
  {"op": "seed_split", "parent": "Washerdryer0", "children": [box, ...]}           explicit pieces (a box
                                       may carry "name_prefix", e.g. "Refrigerator"; default the parent's), or
  {"op": "seed_split", "parent": "Washerdryer0", "count": 2, "axis": "longest"}    equal pieces (the
                                       fallback); axis = "longest" | "longest_horizontal" | 0 | 1 | 2 (bbox index)
  {"op": "seed_split", "parent": "Storage0", "parents": ["Storage0", "Storage5"], "children": [box, ...]}
                                       ($LR_SEED_CORRECT, run.py group count question): the count of a GROUP of
                                       touching pieces; every parent is replaced by the children (>= 1 child; the count
                                       may go down); explicit children only; "parent" = parents[0] (log readers)
  {"op": "seed_resize", "target": "Table0", "box": {...}}   new box of an existing roomplan entry
                                       (desk extent fit = a measured quantity); only its geometry keys change
  {"op": "seed_refit", "target": "Chair3", "box": {...}}    a RoomPlan Chair box
                                       moved to its own scan points (audit/chairs.py X family); handled exactly as
                                       seed_resize (geometry keys only, before/after recorded), Chair targets only

Entry written (ARKit Y-up, the schema of roomplan.get_objects, roomplan.py): object_type = mesh_id
= name, bbox [w, h, d], position, rotation (deg), top_down_rect, room_plan_rotation, plus provenance
("roomplan" | "seed_add" | "seed_split") on EVERY entry and seed_edit {id, op[, parent]} on new ones.
No `file` key: crop/parse read only mesh_id, top_down_rect, bbox[1], position[1]
(object_image_extraction.py); for objects `file` is read only by merge_boxes._union_obb
(merge_boxes.py), which runs before this stage.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np

# Closed category list = build_room _CATEGORY_PREFIXES (build_room.py) ∩ pack_assets _PREFIX_CAT
# (pack_assets.py) ∩ layout FURNITURE (layout/graph.py), structural prefixes excluded
# (Bathtub/Stairs/Fireplace are not in pack_assets). With these names every reader agrees on the
# category: adapter._category / extract_shell (exact, digits stripped) and build_room/pack_assets
# (startswith) all give the same lower-case word.
CANONICAL_PREFIXES = ("Table", "Chair", "Storage", "Sofa", "Bed", "Television", "Refrigerator",
                      "Oven", "Stove", "Sink", "Toilet")
# Split parents = the closed list + Washerdryer. Children take the parent's prefix (_prefix; unless the
# edit gives the child a name_prefix = the VLM's category for that unit, see _resolve), so every
# reader gives them the parent's category: build_room / pack_assets category_of("Washerdryer<n>") = "object"
# (no prefix match), adapter._category = "washerdryer" — exactly as for Washerdryer0.
SPLIT_PREFIXES = CANONICAL_PREFIXES + ("Washerdryer",)
PROVENANCES = ("roomplan", "seed_add", "seed_split", "seed_resize", "seed_refit")
GEOM_KEYS = ("bbox", "position", "rotation", "top_down_rect", "room_plan_rotation")   # what seed_resize rewrites
EDITS_ENV = "LR_SEED_EDITS_FILE"
WRITE_PARAMS = {"write_version": 1}
_ROUNDTRIP_TOL = 1e-3
# $LR_AUDIT_WALL_NAMES "1": an audit add (edit "name_rule": "wall_mounted") whose VLM name is in the layout's WALL_MOUNTED
# (layout/graph.py) passes this gate too, but only when the box's largest side is >= 0.5 m = the seed_edit furniture-size
# rule (smaller wall attachments stay the author stage's). Unset / "0" (default): off.
# Name = <Category>_<k> (e.g. Whiteboard_0), never <Category><k>: the author stage names its own fixtures Whiteboard0, Radiator0
# ... (agent/author.py), so both can exist and be counted by source. Every reader
# still gets the category: layout adapter._category (digits removed, "_" stripped) / object_references.category_from_name ->
# "whiteboard"; build_room / pack_assets category_of -> "object" (as for Whiteboard0); export_room SHELL category strips
# the "_" for these entries only (seed_edit tag name_rule). Provenance seed_add + tag name_rule "wall_mounted".
WALL_NAMES_ENV = "LR_AUDIT_WALL_NAMES"
WALL_MIN_SIDE_M = 0.5     # seed_edit furniture size (>= 0.5 m); not a new threshold
WALL_NAME_SEP = "_"
WALL_RULE = "wall_mounted"


def wall_names_on() -> bool:
    v = os.environ.get(WALL_NAMES_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${WALL_NAMES_ENV}={v!r} not in ('0', '1')")
    return v == "1"


def wall_category(name: str) -> str | None:
    """VLM name -> its WALL_MOUNTED category as a name prefix ("whiteboard" -> "Whiteboard", "access panel" -> "Access_panel"),
    None when not wall-mounted or already in the closed list (Television)."""
    from litereality_agent.pipeline.scene_init.layout.graph import WALL_MOUNTED
    key = re.sub(r"\s+", "_", str(name).strip().lower())
    if key not in WALL_MOUNTED or key in {p.lower() for p in CANONICAL_PREFIXES}:
        return None
    return key.capitalize()


# Open names (default off). Why the closed list exists (top of this
# file): every reader (layout adapter._category, object_references.category_from_name, build_room / pack_assets category_of,
# export_room SHELL) must give one box the same category. It is NOT needed for generation: category_specs.get_spec falls back
# to DEFAULT_SPEC and build_room / pack_assets read any other name as "object", as for Washerdryer0 and Whiteboard_0. The
# closed list alone loses real things (e.g. a PC tower).
# $LR_AUDIT_OPEN_NAMES "1": a committed audit add whose VLM name is outside the closed list is written under
#   (a) the nearest LR-A category, when the whole name or its head noun (last word) is a closed category or maps to one through
#       LR-A's own generation alias table (category_specs.ALIASES: "kitchen cabinet" -> Storage, "office chair" -> Chair); the
#       name is then an ordinary <Category><k> (edit name_rule "open_nearest", VLM name kept in the edit as vlm_name);
#   (b) else an open name <Words>_<k> (e.g. Desktop_computer_tower_0, edit name_rule "open"), the WALL_NAME_SEP convention:
#       readers give "desktop_computer_tower" (layout, SHELL) / "desktop computer tower" (references) / "object" (build, pack);
#       generation uses LR-A's DEFAULT_SPEC, or the spec its alias table gives (washing machine -> washer).
# Name safety (mechanical, not an acceptance rule): words = alphabetic runs of >= 2 letters; a name whose start would make the
# prefix readers (build_room / pack_assets startswith) read it as another category (Floor_lamp -> floor, Tablet -> table) is
# rotated to start at its first safe word (Lamp_floor); if none is safe it gets OPEN_SAFE_HEAD. Unset / "0": unchanged.
OPEN_NAMES_ENV = "LR_AUDIT_OPEN_NAMES"
OPEN_RULE = "open"
OPEN_NEAREST_RULE = "open_nearest"
OPEN_SAFE_HEAD = "Item"
OPEN_NO_NAME = ("missing", "not visible")   # = the callers' no-name tokens (audit_hook._mock_names / vlm "missing", ask.NOT_VISIBLE)
# copied from room_ops/compile/build_room.py _CATEGORY_PREFIXES ∪ pack_assets.py _PREFIX_CAT (prefixes only;
# test_open_names.py checks this tuple against both files)
READER_PREFIXES = ("Wall", "Floor", "Ceiling", "Door", "Window", "Opening", "Table", "ChairCluster", "Chair", "Storage", "Sofa",
                   "Bed", "Television", "Refrigerator", "Oven", "Stove", "Sink", "Toilet", "Bathtub", "Stairs", "Fireplace")


def open_names_on() -> bool:
    v = os.environ.get(OPEN_NAMES_ENV, "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${OPEN_NAMES_ENV}={v!r} not in ('0', '1')")
    return v == "1"


def _reader_safe(prefix: str) -> bool:
    return not any(prefix.startswith(p) for p in READER_PREFIXES)


def open_category(name: str, nearest: bool = True, on_wall: bool | None = None) -> tuple[str, str] | None:
    """VLM name outside the closed list -> (category, name_rule): (Canonical, OPEN_NEAREST_RULE) or (Open_words, OPEN_RULE);
    None when the name has no usable word (missing / "not visible" are handled by the callers before this) or is a
    WALL_MOUNTED category (layout/graph.py): those stay with the wall rule / the author stage.
    nearest=False (props list, props_edits): the open-words form only — a prop is never written under a furniture
    category (ALIASES "monitor" -> television would give it the television route: rigid-exempt -> procedural coder).
    on_wall (box-less add = seed_edit/run.py boxless_entry; the rule lives HERE, in the name owner):
      None = the rules above only (every other caller);
      True / False = CODE-measured "the box hangs on a wall" (surfaces.boxless_box record on_wall: measured, or the box
      footprint in the wall band with its bottom above the floor band; the model's `rests` word is only the proposal). Then
      (1) the closed list first for every role: the whole name exact (case-insensitive, as name_category does), then - only
      when `nearest` - its LR-A alias / head noun, BEFORE the wall-mounted exclusion (a television on a cabinet = Television);
      (2) a WALL_MOUNTED word whose box is NOT on a wall (a mirror on its own floor stand) gets the no-safe-word form
      OPEN_SAFE_HEAD_<words> (the name never starts with a WALL_MOUNTED word); on a wall it stays None (the author stage's /
      $LR_AUDIT_WALL_NAMES).
      POST-HOC: rules chosen after seeing one development room (mirror, television)."""
    from litereality_agent.models.object_generation.category_specs import ALIASES
    from litereality_agent.pipeline.scene_init.layout.graph import WALL_MOUNTED
    words = [w for w in re.findall(r"[a-z]+", str(name).lower()) if len(w) >= 2]
    canon = {p.lower(): p for p in CANONICAL_PREFIXES}
    if on_wall is not None and words and " ".join(words) not in OPEN_NO_NAME:
        hit = canon.get(" ".join(words))
        for key in ((" ".join(words), words[-1]) if nearest and hit is None else ()):
            hit = canon.get(ALIASES.get(key, key))
            if hit is not None:
                break
        if hit is not None:
            return hit, OPEN_NEAREST_RULE
        if "_".join(words) in WALL_MOUNTED:
            return None if on_wall else (f"{OPEN_SAFE_HEAD}_{'_'.join(words)}", OPEN_RULE)
    if not words or "_".join(words) in WALL_MOUNTED or " ".join(words) in OPEN_NO_NAME:
        return None
    for key in ((" ".join(words), words[-1]) if nearest else ()):     # the whole name, then its head noun
        hit = canon.get(ALIASES.get(key, key))
        if hit is not None:
            return hit, OPEN_NEAREST_RULE
    for i in range(len(words)):
        cand = "_".join(words[i:] + words[:i]).capitalize()
        if _reader_safe(cand):
            return cand, OPEN_RULE
    return f"{OPEN_SAFE_HEAD}_{'_'.join(words)}", OPEN_RULE


def name_category(name: str, box: dict, wall_on: bool) -> tuple[str | None, str | None, str | None]:
    """The name rule of a committed add (one owner): closed list (CANONICAL_PREFIXES, case-insensitive), else the WALL_MOUNTED
    rule ($LR_AUDIT_WALL_NAMES, `wall_on`; largest side >= WALL_MIN_SIDE_M), else the open-name rule ($LR_AUDIT_OPEN_NAMES).
    -> (category, name_rule, None) when written; (None, None, why) when not (callers prefix their own context to `why`)."""
    canon = {p.lower(): p for p in CANONICAL_PREFIXES}
    cat, rule = canon.get(name.lower()), None
    wc = wall_category(name) if (cat is None and wall_on) else None
    if wc is not None:  # flag only: WALL_MOUNTED name (graph.py) + furniture size
        big = max(float(s) for s in box["size"])
        if big < WALL_MIN_SIDE_M:
            return None, None, (f"wall-mounted name {name!r} (layout/graph.py:71) but largest side {big:.2f} m < "
                                f"{WALL_MIN_SIDE_M} m: LR-A author's")
        cat, rule = wc, WALL_RULE
    oc = open_category(name) if (cat is None and open_names_on()) else None  # open names, flag only
    if oc is not None:
        cat, rule = oc
    if cat is None:
        return None, None, (f"name {name or 'missing'!r} not in write.py closed list {CANONICAL_PREFIXES} (wall attachments "
                            f"are LR-A author's)")
    return cat, rule, None


# ── The ONE decider of an inventory item's fate. The name step
# (stage1/rgbd_scene/prep_inputs.py list_decide) hands every detector box's list record to keep_rule; nothing else drops
# a box. Model = existence / kind / sim_role; every value stored with a rule is measured by code.
SIM_ROLES = ("structure", "furniture", "appliance", "interactable_fixture", "manipuland", "desk_electronics", "soft_item",
             "surface_item", "agent", "clutter")  # closed answer of the list question
RELEVANCE = {"furniture": 0, "appliance": 0, "interactable_fixture": 1, "manipuland": 2, "desk_electronics": 3,
             "soft_item": 4, None: 4}  # 0 = always built ... 4 the rest (also: no role answer)
ROLE_DROP = {"agent": "role_agent", "clutter": "role_clutter"}
NOT_OBJECT_ROLES = ("surface_item", "structure")   # kept items that are a stage-3 surface item / a shell element, not props
SIZE_SOURCES = ("measured", "lower_bound", "proposed_checked", "estimated")   # items.box.size_source[3]
KEEP_RULES = ("duplicate_of", "no_object", "below_min_frames", "person", "role_agent", "role_clutter", "outside_room",
              "below_min_size", "below_min_px", "flat_thin", "deferred_budget")   # = supervise/ledger.DROP_RULES, in the order they are tried
# NO_OBJECT_MIN_VIEWS: "no_object in >= 2 different views". PROP_MIN_FRAMES: two views
# are needed to localise a thing. PROP_MIN_THICK_M / PROP_MIN_PX have no measured basis yet -> None = that rule cannot fire.
# PROP_BUDGET_S 900 = the props budget (15 min, chosen); PROP_ASSET_S 92 = measured TRELLIS time per asset (19.9 min / 13 assets).
# Two measured values, POST-HOC (thresholds chosen after seeing one development room, whose first pass kept people and fragments
# as furniture; 126 detector boxes):
# PERSON_PIX_MIN_SHARE = share of the box's in-box depth points (all capture frames) that lie under the person mask
# (<scan_a>/person_mask/, the pixels the QC greys out). Furniture boxes WITHOUT an
# own G-SAM furniture instance: 0.97 / 0.81 (persons), 0.60 slipper, 0.44 seated person + chair (0.91 m),
# 0.43 seat fragment | gap | 0.06 and below (real furniture, incl. a tall cabinet row). 0.25 = inside that gap. Real chairs
# with a seated person reach 0.71 / 0.76 but carry their own chair instance, so the own-instance test keeps them.
# FURNITURE_MIN_M = smallest measured size a box of that category can have (height for Chair / Table, largest side for
# Storage): real chairs / tables 0.43 m (round stool) .. ; fragments 0.22 m (seat slice), 0.09 m (slipper). 0.30 m =
# below any seat or table top (a seat is ~0.40-0.45 m), inside the gap 0.22 .. 0.43.
KEEP_PARAMS = {"NO_OBJECT_MIN_VIEWS": 2, "PROP_MIN_FRAMES": 2, "PROP_MIN_THICK_M": None, "PROP_MIN_PX": None,
               "PROP_BUDGET_S": 900, "PROP_ASSET_S": 92, "PERSON_PIX_MIN_SHARE": 0.25,
               "FURNITURE_MIN_M": {"Chair": ("height", 0.30), "Table": ("height", 0.30), "Storage": ("largest", 0.30)}}
# Agent <-> code split. The agent gives CLOSED answers only (crosscheck pick); code gives
# the measured values; final say = measured CLOSED > agreed agent answer > single agent answer > class prior. The numbers
# above (PERSON_PIX_MIN_SHARE 0.25, FURNITURE_MIN_M 0.30) and the tie test are POST-HOC: they only OPEN a decision (the box
# gets the crosscheck question, prep_inputs.Prep.crosscheck, asked twice) and are never its final say. Unresolved (no agreed pick)
# = the box is KEPT, marked estimated (keep as estimated rather than drop when unresolved).
# FAKE_RULE: a kept detector box is kept outright only when the model named it in >= NO_OBJECT_MIN_VIEWS
# frames AND own depth points (not under the person mask, not in the shell band = within graph.AGAINST_TOL of a wall line or
# the ceiling) lie in it in >= NO_OBJECT_MIN_VIEWS (= surfaces.CLUSTER_MIN_FRAMES, 2) frames with >= surfaces.TT_MIN_PTS points each (measured.own_frames,
# prep_inputs.list_measure); one side negative -> crosscheck; both negative -> dropped without a call. Existing numbers only.
XC_PICKS = ("thing", "no_object", "person", "part_of")   # the closed box answer of the crosscheck question (+ cannot_tell)
XC_DROP = {"no_object": "no_object", "part_of": "no_object", "person": "person"}   # agreed pick -> KEEP_RULES drop rule
# LR-A appliance categories (room_ops/compile/build_room.py _CATEGORY_PREFIXES) - never dropped without an agreed pick
APPLIANCE_TAGS = ("Refrigerator", "Oven", "Stove", "Washerdryer", "Dishwasher")
# POST-HOC (chosen after seeing one development room: a robot on its lift was called "humanoid robot" (agent) in three frames
# and "patient lift" (appliance) in two, and the name tie-break kept it as an appliance). The role of a box that is not
# an LR-A category (build tag "object") is read from the CLOSED sim_role answers of ALL frames that name a thing in it, not from
# the open name group: agent in more frames than any other role = an agent device (role_agent drop). Rule, no number.
AGENT_VOTE_RULE = ("a build-tag 'object' box whose closed sim_role answers say agent in more frames than any other role "
                   "is an agent device (robot / the lift or stand that carries it), whatever its open name")
# The user-defect ledger is never a stage-1 input: it is a grading answer. A thing seen in many frames must not fall to the props
# budget; the general budget order below (relevance_order: photo evidence) does that without any ledger, scene name or defect id.


def decision(kind: str, object_id: str, key: str = "", ambiguity: str | None = None, agent: dict | None = None,
             code: dict | None = None, final: dict | None = None, ambiguous: dict | None = None, reader: str = "") -> dict:
    """One decision record. Validated by supervise/ledger.check_decision when that validator is present."""
    rec = {"decision_id": f"{kind}:{object_id}:{key}", "kind": kind, "ambiguity": ambiguity, "object_id": str(object_id),
           "agent": {"value": None, "answers": [], "agreed": None, "frames": [], "source": "", **(agent or {})},
           "code": {"value": None, "certainty": "absent", **(code or {})},
           "final": {"value": None, "by": "prior", "rule": "class_prior", "estimated": True, **(final or {})},
           "ambiguous": {"flag": False, "candidates": [], "why": "", **(ambiguous or {})}, "reader": reader}
    rec["code"]["signal"] = {"ends_confirmed": [], "frames": [], "depth_points": 0, "rule": "", **(rec["code"].get("signal") or {})}
    from litereality_agent.pipeline.supervise import ledger as LG
    chk = getattr(LG, "check_decision", None)
    errs = chk(rec) if chk is not None else []
    if errs:
        raise ValueError(f"decision record {rec['decision_id']}: {errs}")
    return rec


def xc_agent(row: dict) -> dict:
    """The crosscheck answer of a list record (prep_inputs.Prep.crosscheck, agree2) as the record's agent part."""
    xc = row.get("crosscheck") or {}
    return {"value": xc.get("pick") if xc.get("agreed") else None, "answers": list(xc.get("answers") or []),
            "agreed": xc.get("agreed"), "frames": list(xc.get("views") or []), "source": "ask.agree2 crosscheck"}


def photo_evidence(i: str, rows: dict, ties: dict | None = None, params: dict | None = None) -> dict:
    """the photo evidence of one props row (reader: relevance_order; the numbers go into the row's budget record and a
    deferred_budget drop value, reader keep_rule). named_frames = QC photos in which the list answers name the thing
    (evidence.frames); tied_kept = other rows of `rows` (the rows every other keep rule kept, any role) that ONE answered
    thing covers together with this one in >= NO_OBJECT_MIN_VIEWS photos (list_union pairs: the thing is part of / stands
    with a kept object); own_points = the box's own depth points (measured.own_points: in-box capture points off the person
    mask and the shell band; None = not measured)."""
    p = {**KEEP_PARAMS, **(params or {})}
    r = rows[i]
    tied = set()
    for pair, fr in (ties or {}).items():
        if i in pair and len({int(f) for f in fr}) >= p["NO_OBJECT_MIN_VIEWS"]:
            tied |= {x for x in pair if x != i and x in rows}
    own = (r.get("measured") or {}).get("own_points")
    return {"named_frames": len((r.get("evidence") or {}).get("frames") or []), "tied_kept": sorted(tied),
            "own_points": None if own is None else int(own)}


def _evidence_key(e: dict) -> tuple:
    """Sort key of photo_evidence, more evidence first: named frames, then ties to kept rows, then own depth points
    (unmeasured after every measured value). Lexicographic = no weights between the three:
    frames that name the thing are the list's own answer; a tie and the points only break ties."""
    return (-e["named_frames"], -len(e["tied_kept"]), -(e["own_points"] if e["own_points"] is not None else -1))


def relevance_order(rows: dict, params: dict | None = None, ties: dict | None = None) -> dict:
    """Props budget along the relevance order (the budget cuts along this order, never by size).
    rows {id: list record}; -> {id: {"order", "seconds_left", "evidence"}} for the props-class rows (R1..R4): first the best
    row of each class present (R1 -> R4), then all other rows; seconds_left = the budget left BEFORE that row's asset. {}
    without a budget. ties = list_union pairs {(id, id): [photos where ONE answered thing covers both outlines]}.
    Each class's first row enters before any class's second row (with a strict class order every monitor was cut; POST-HOC,
    chosen after seeing one development room; a rule, no number).
    Inside a class (its first row) and for
    every row after the firsts, the order is the PHOTO EVIDENCE of the thing (photo_evidence / _evidence_key): photos that
    name it, then ties to a kept object, then its own depth points; then class, then id. General: no ledger, no scene name,
    no size."""
    p = {**KEEP_PARAMS, **(params or {})}
    if p["PROP_BUDGET_S"] is None or p["PROP_ASSET_S"] is None:
        return {}
    props = [i for i, r in rows.items() if r.get("sim_role") not in NOT_OBJECT_ROLES + tuple(ROLE_DROP)
             and RELEVANCE.get(r.get("sim_role"), 4) >= 1 and (r.get("evidence") or {}).get("frames")]
    ev = {i: photo_evidence(i, rows, ties, p) for i in props}
    props.sort(key=lambda i: (RELEVANCE.get(rows[i].get("sim_role"), 4), _evidence_key(ev[i]), i))
    firsts = {}
    for i in props:
        firsts.setdefault(RELEVANCE.get(rows[i].get("sim_role"), 4), i)
    rest = sorted((i for i in props if i not in set(firsts.values())),
                  key=lambda i: (_evidence_key(ev[i]), RELEVANCE.get(rows[i].get("sim_role"), 4), i))
    props = list(firsts.values()) + rest
    out, left = {}, float(p["PROP_BUDGET_S"])
    for k, i in enumerate(props):
        out[i] = {"order": k, "seconds_left": round(left, 1), "evidence": ev[i]}
        if left >= float(p["PROP_ASSET_S"]):
            left -= float(p["PROP_ASSET_S"])
    return out


def keep_rule(row: dict, params: dict | None = None) -> dict:
    """One detector box's list record -> its inventory `keep` = {"state": "kept" | "dropped", "rule", "value"}; a drop is one
    of KEEP_RULES with the measured value that triggered it, first match in that order. row (item-shaped where the inventory
    has the field): sim_role; evidence.frames = frames in which the model identified a thing in the box; no_object_frames;
    person_frames (frames where the model tied the outline to a person while other frames name furniture); duplicate_of
    {"id", "iou"} | None; location {"in_room", "outside_room"} votes; box {"size", "size_source"}; measured {"outside_m":
    distance of the footprint from the floor polygon (> 0 = no overlap), "own_mask": {"instances", "share"} | None,
    "best_px", "scan_frames": capture frames that see the detector box | absent for a row with no detector box}; budget
    {"order", "seconds_left"} from relevance_order. Furniture, appliances, structure and surface items are never dropped by
    a props rule (always built).
    The result carries "decisions" (decision records, write.decision) when an ambiguous case fired; row
    "crosscheck" = the agreed closed answer of prep_inputs.Prep.crosscheck about this box (read here, applied here)."""
    def _body(row: dict, p: dict, dec: list) -> dict:   # the rules (nested: readers check this source)
        role = row.get("sim_role")
        frames = sorted(set((row.get("evidence") or {}).get("frames") or []))
        no_obj = sorted(set(row.get("no_object_frames") or []))
        m = row.get("measured") or {}

        def drop(rule, value):
            return {"state": "dropped", "rule": rule, "value": value}
        dup = row.get("duplicate_of")
        if dup:
            return drop("duplicate_of", {"id": dup["id"], "iou": dup["iou"]})
        # POST-HOC (one development room: a piece of a robot lift stayed as an appliance while the robot it belongs to was dropped
        # as role_agent): the agreed closed answer of the duplicate
        # crosscheck says this box and a role_agent box are ONE physical object (prep_inputs.agent_parts sets "part_of_agent"; the
        # geometry exit check only refused merging the boxes). One object = one role: the piece is dropped with it.
        part = row.get("part_of_agent")
        if part:
            return drop("role_agent", {"sim_role": "agent", "frames": frames, "part_of": part["id"],
                                       "answers": list(part.get("answers") or []),
                                       **({"tie_frames": list(part.get("frames") or []), "rule": part["rule"]}
                                          if part.get("rule") else {})})   # the AGENT_TIE_RULE path names its tie
        if len(no_obj) >= p["NO_OBJECT_MIN_VIEWS"] and len(no_obj) > len(frames):
            return drop("no_object", {"views": no_obj})
        # POST-HOC (one development room): a TIE is not an identification. A box named in no more
        # frames than answered "no object" (>= 1) is not kept outright (a slipper 1 vs 1 named a Chair; a tall cabinet box around a
        # standing person 3 vs 3). Rule, no number. The tie only OPENS a decision.
        # A frame whose answer tied the
        # outline to a person (person_frames) does not name this furniture either, so it counts on the "no object" side of the
        # tie. Unresolved crosscheck (asked, no agreed pick) -> dropped.
        not_named = sorted(set(no_obj) | set(row.get("person_frames") or []))
        if frames and not_named and len(not_named) >= len(frames):  # named in no frame = below_min_frames below
            d = _xc_keep(row, "keep", {"value": {"named_frames": frames, "no_object_frames": no_obj,
                                                 "person_frames": sorted(set(row.get("person_frames") or []))}, "certainty": "absent",
                                       "signal": {"frames": frames, "rule": "tie: named frames <= no-object + person frames (trigger)"}},
                         "tie: named frames <= no-object + person frames", dec, drop, {"views": not_named, "named_frames": frames},
                         unresolved_drop=True)
            if d is not None:
                return d
        if not frames:   # identified in no frame, also after the one second look
            return drop("below_min_frames", {"frames": 0, "min": p["PROP_MIN_FRAMES"], "no_object_views": no_obj})
        own = m.get("own_mask")
        # Person drop: agent side = the model tied the outline to a person in >= 1 frame
        # (person_frames); code side = person pixels (measured.person_pix share > PERSON_PIX_MIN_SHARE, post-hoc trigger); both
        # need no own furniture instance of the tag. Both sides -> drop; one side only -> crosscheck.
        pp = m.get("person_pix")
        no_own = own is not None and not own.get("instances")
        ag_p = bool(row.get("person_frames")) and no_own
        cd_p = bool(pp and p["PERSON_PIX_MIN_SHARE"] is not None and pp.get("share", 0.0) > p["PERSON_PIX_MIN_SHARE"] and no_own)
        if ag_p and (cd_p or not pp):   # no pixel measurement (no person mask dir) = the agent side decides
            return drop("person", {"person_frames": sorted(set(row["person_frames"])), "own_mask_instances": 0,
                                   "own_mask_share": own.get("share", 0.0)})
        # Person pixels above the trigger with no own furniture instance = a measured closed value (final-say order: measured
        # CLOSED > agreed agent answer) -> dropped without a question (POST-HOC: asked, a seated person's box was kept as a
        # chair). Only the agent-only side (model names a person, pixels below) is asked.
        if cd_p:
            return drop("person", {"person_pix_share": pp["share"], "min": p["PERSON_PIX_MIN_SHARE"], "own_mask_instances": 0,
                                   "own_mask_share": own.get("share", 0.0), "trigger": "person pixels"})
        if ag_p:
            d = _xc_keep(row, "person", {"value": {"person_pix_share": (pp or {}).get("share"), "own_mask_instances": 0},
                                         "certainty": "open", "signal": {"depth_points": int((pp or {}).get("in_box_points") or 0),
                                                                         "rule": "person pixels (trigger)"}},
                         "person: " + ("model names a person, pixels below the trigger" if ag_p else
                                       "person pixels above the trigger, the model names furniture"), dec, drop,
                         {"person_pix_share": (pp or {}).get("share"), "person_frames": sorted(set(row.get("person_frames") or [])),
                          "own_mask_instances": 0, "own_mask_share": own.get("share", 0.0)}, unresolved_drop=True)
            if d is not None:
                return d
        rv = row.get("role_votes") or {}
        if (role not in ROLE_DROP and row.get("build_tag") in (None, "object")
                and rv.get("agent", 0) > max([v for k, v in rv.items() if k != "agent"], default=0)):   # AGENT_VOTE_RULE
            return drop("role_agent", {"sim_role": "agent", "frames": frames, "named_role": role, "role_votes": dict(rv),
                                       "rule": AGENT_VOTE_RULE})
        if role in ROLE_DROP:
            return drop(ROLE_DROP[role], {"sim_role": role, "frames": frames})
        loc = row.get("location") or {}
        if m.get("outside_m") is not None and m["outside_m"] > 0 and loc.get("outside_room", 0) > loc.get("in_room", 0):
            return drop("outside_room", {"distance_m": m["outside_m"], "outside_votes": loc.get("outside_room", 0),
                                         "in_room_votes": loc.get("in_room", 0)})
        # a furniture-category box below the smallest size its category can have = a fragment (or a small thing given a
        # furniture name), measured axes only; list_decide adds the furniture box it overlaps most to the value (fragment_of).
        box = row.get("box") or {}
        fm = (p.get("FURNITURE_MIN_M") or {}).get(row.get("build_tag"))
        if fm and box.get("size"):
            sz, src = [float(x) for x in box["size"]], box.get("size_source") or ["measured"] * 3
            k = 2 if fm[0] == "height" else max(range(3), key=lambda a: sz[a])
            if src[k] == "measured" and sz[k] < fm[1]:  # the size floor OPENS a decision
                v = {"category": row.get("build_tag"), fm[0] + "_m": round(sz[k], 4), "min_m": fm[1]}
                d = _xc_keep(row, "fragment", {"value": v, "certainty": "open", "signal": {"rule": "FURNITURE_MIN_M (trigger); "
                             "face closure not measured at stage 1"}}, "size below the category floor", dec, drop, v, "below_min_size",
                             unresolved_drop=True)  # unresolved -> dropped
                if d is not None:
                    return d
        if role in NOT_OBJECT_ROLES or RELEVANCE.get(role, 4) == 0:
            return _fake(row, p, m, frames, dec, drop) or {"state": "kept", "rule": None, "value": None}
        # The frame test of a DETECTOR BOX counts the capture frames that see the box (measured.scan_frames, written by the name
        # step from ask.view_scores over all frames), not the QC frames in which the model named the thing: the box is already
        # localised by its scan cluster, and a box outlined in one of the ~20 QC frames could never reach the minimum. A frame
        # in which the thing was named in the box sees it, so the count is never below the named frames.
        # A row without the measurement (a listed thing with no detector box) keeps the test on the frames in which it
        # was identified.
        scan = m.get("scan_frames")
        if scan is None:
            if len(frames) < p["PROP_MIN_FRAMES"]:
                return drop("below_min_frames", {"frames": len(frames), "min": p["PROP_MIN_FRAMES"]})
        elif max(int(scan), len(frames)) < p["PROP_MIN_FRAMES"]:
            return drop("below_min_frames", {"frames": len(frames), "scan_frames": int(scan), "min": p["PROP_MIN_FRAMES"]})
        if p["PROP_MIN_PX"] is not None and m.get("best_px") is not None and m["best_px"] < p["PROP_MIN_PX"]:
            return drop("below_min_px", {"best_crop_px": m["best_px"], "min": p["PROP_MIN_PX"]})
        box = row.get("box") or {}
        if p["PROP_MIN_THICK_M"] is not None and role != "interactable_fixture" and box.get("size"):
            k = min(range(3), key=lambda a: box["size"][a])
            # a thickness that is a lower bound or an estimate proves nothing about being thin: only a measured axis drops
            if (box.get("size_source") or ["measured"] * 3)[k] == "measured" and box["size"][k] < p["PROP_MIN_THICK_M"]:
                return drop("flat_thin", {"thickness_m": round(float(box["size"][k]), 4), "min": p["PROP_MIN_THICK_M"]})
        b = row.get("budget")
        if b and p["PROP_ASSET_S"] is not None and b["seconds_left"] < p["PROP_ASSET_S"]:
            return drop("deferred_budget", {"order": b["order"], "seconds_left": b["seconds_left"],
                                            **({"evidence": b["evidence"]} if b.get("evidence") else {})})  # budget order
        # FAKE_RULE on a props row only once the budget is known (a row the budget defers is not built: no question)
        if not b and p["PROP_BUDGET_S"] is not None and p["PROP_ASSET_S"] is not None:
            return {"state": "kept", "rule": None, "value": None}
        return _fake(row, p, m, frames, dec, drop) or {"state": "kept", "rule": None, "value": None}
    dec = []
    out = _body(row, {**KEEP_PARAMS, **(params or {})}, dec)
    return {**out, "decisions": dec} if dec else out


def _xc_keep(row: dict, kind: str, code: dict, why: str, dec: list, drop, drop_value: dict, drop_rule: str | None = None,
             unresolved_drop: bool = False):
    """One ambiguous keep case: an agreed crosscheck pick decides (no_object / part_of / person -> that drop; thing ->
    kept, estimated); no agreed pick -> kept, estimated, the question listed (crosscheck_owed). -> the drop dict or None.
    unresolved_drop (the triggers tie / person / size floor): ASKED and no agreed pick -> the drop
    (drop_rule, else no_object; person for kind person), final by code, estimated; not asked yet -> owed. Never for
    an appliance (sim_role appliance or an APPLIANCE_TAGS build tag): it is dropped only by an agreed crosscheck pick."""
    ag = xc_agent(row)
    pick = ag["value"]
    rid = row.get("id") or ""
    appliance = row.get("sim_role") == "appliance" or row.get("build_tag") in APPLIANCE_TAGS
    if unresolved_drop and pick not in XC_DROP and pick != "thing" and row.get("crosscheck") and not appliance:
        rule = drop_rule or ("person" if kind == "person" else "no_object")
        dec.append(decision(kind, rid, "", "A2", ag, code, {"value": "dropped:" + rule, "by": "code", "rule": "code_only",
                                                            "estimated": True},
                            {"flag": True, "candidates": list(XC_PICKS), "why": why + " ; crosscheck asked, no agreed pick -> dropped"},
                            "seed_edit/write:keep_rule"))
        return drop(rule, {**drop_value, "crosscheck": None})
    if pick in XC_DROP:
        rule = drop_rule if (drop_rule and pick != "person") else XC_DROP[pick]
        dec.append(decision(kind, rid, "", "A2", ag, code, {"value": "dropped:" + rule, "by": "crosscheck",
                                                            "rule": "crosscheck_pick", "estimated": False},
                            {"flag": True, "candidates": list(XC_PICKS), "why": why}, "seed_edit/write:keep_rule"))
        if rule == "no_object":   # the stage-1 exit reads views + named_frames (supervise/observe._no_object_tie)
            drop_value = {"views": sorted(set(row.get("no_object_frames") or []) | set(ag["frames"])),
                          "named_frames": sorted(set((row.get("evidence") or {}).get("frames") or [])), **drop_value}
        return drop(rule, {**drop_value, "crosscheck": pick})
    asked = bool(row.get("crosscheck"))
    dec.append(decision(kind, rid, "", "A2", ag, code,
                        {"value": "kept", "by": "crosscheck" if pick == "thing" else "agent",
                         "rule": "crosscheck_pick" if pick == "thing" else "crosscheck_owed", "estimated": True},
                        {"flag": True, "candidates": list(XC_PICKS), "why": why + ("" if pick == "thing" else
                         (" ; crosscheck asked, no agreed pick" if asked else " ; crosscheck not asked yet"))},
                        "seed_edit/write:keep_rule"))
    return None


def _fake(row: dict, p: dict, m: dict, frames: list, dec: list, drop):
    """FAKE_RULE (section header above). None = kept (or not measurable: measured.own_frames absent)."""
    own = m.get("own_frames")
    if own is None:
        return None
    named_ok, own_ok = len(frames) >= p["NO_OBJECT_MIN_VIEWS"], int(own) >= p["NO_OBJECT_MIN_VIEWS"]
    if named_ok and own_ok:
        return None
    code = {"value": {"own_point_frames": int(own), "named_frames": frames}, "certainty": "closed" if own_ok else "open",
            "signal": {"frames": [], "depth_points": int(m.get("own_points") or 0), "rule": "FAKE_RULE own points"}}
    if not named_ok and not own_ok:
        dec.append(decision("extra", row.get("id") or "", "fake", "A14", xc_agent(row), code,
                            {"value": "dropped:below_min_frames", "by": "code", "rule": "measured_closed", "estimated": False},
                            {"flag": False, "candidates": [], "why": "named in < 2 frames and own points in < 2 frames"},
                            "seed_edit/write:keep_rule"))
        return drop("below_min_frames", {"frames": len(frames), "own_point_frames": int(own), "min": p["NO_OBJECT_MIN_VIEWS"],
                                         "rule": "FAKE_RULE: both sides negative"})
    # POST-HOC (one development room: a box at a standing person's spot, plain wall behind it, no own points, was kept):
    # a box with own depth points in NO frame whose crosscheck was asked and found no agreed pick takes the unresolved drop
    # (no_object; appliances never, as for the tie / person / size-floor cases). 1 own-point frame stays owed.
    return _xc_keep(row, "extra", code, "FAKE_RULE: " + ("own points in < 2 frames" if named_ok else "named in < 2 frames"),
                    dec, drop, {"frames": len(frames), "own_point_frames": int(own)}, unresolved_drop=int(own) == 0)


# ── Props route: stage 1's own list -> stage-2 jobs of props. The closed-list name step
# (stage1/rgbd_scene/prep_inputs.py) writes only LR-A categories into objects.pkl; every other detector box goes to
# unprocessed.json. Stage 1's list path (prep_inputs.py list / list_decide:
# sim_role from the list question, duplicate_of, keep_rule, props budget along relevance_order with KEEP_PARAMS)
# writes inventory_list.json into the input folder ($LR_RGBD_SCENE); this reader decides NOTHING about relevance: per
# unprocessed.json row, the name step's own drop (no_object / person) stays; else the list record's keep stays; a kept record
# whose list build_tag is not "object" ends absent (TAG_RULE below); a surface / structure role is not a stage-2 job; every
# other kept record = "build" = a seed_add edit (open name, open-words form only), then crop -> reference -> route -> TRELLIS
# like every other box. No inventory_list.json -> nothing is read or written (RoomPlan path, inputs without a list).
PROPS_LIST_FILE = "inventory_list.json"   # written by stage1/rgbd_scene/prep_inputs.py (list path / list_only)
PROPS_RULE = "props_list"   # seed_add name_rule of a props add (accepted in _resolve without $LR_AUDIT_OPEN_NAMES)
PROPS_TAG = "object"  # the list's build_tag of a thing outside LR-A's categories = a prop
BOXLESS_RULE = "boxless"  # seed_add name_rule of a box-less add (run.boxless_entry);
# accepted in _resolve like PROPS_RULE (the open name is the proposal answer's, checked by open_category; no flag)
# TAG_RULE — POST-HOC (rule, no number; chosen after seeing one development room): a box the closed-list name step left out of
# objects.pkl but the list tags as an LR-A category is a
# disagreement of the two name answers on "is it LR-A furniture"; it is not built as a prop.
TAG_RULE = "build_tag_disagrees"
PROPS_SAME_BOX_M = 1e-4     # identity check of a list record's box against the input box (file rounding), not a decision value


def _md5_file(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _in_wall_hole(rgbd_dir, box_zup: dict) -> str | None:
    """Name of the wall opening (wall_holes.pkl, ARKit Y-up bbox_points) whose axis-aligned bounds contain the Z-up box
    centre, else None (no file / no hole). Change of basis = entry_from_zup (ARKit x = x, y = z, z = -y). No margin: an
    identity test of "this item IS that opening", not a nearness value."""
    p = Path(rgbd_dir) / "wall_holes.pkl"
    if not p.is_file():
        return None
    cx, cy, cz = (float(v) for v in box_zup["c"])
    q = np.array([cx, cz, -cy])
    for rec in pickle.load(open(p, "rb")).values():
        for name, pts in zip((rec or {}).get("name") or [], (rec or {}).get("bbox_points") or []):
            P = np.asarray(pts, dtype=float).reshape(-1, 3)
            if bool(np.all(q >= P.min(0)) and np.all(q <= P.max(0))):
                return str(name)
    return None


def props_edits(rgbd_dir) -> tuple[list[dict], dict | None]:
    """<rgbd_dir>/inventory_list.json + unprocessed.json -> (seed_add edits of the props that build, record) or ([], None)
    without the list. record = {"file", "md5", "params", "fates": {v1: {state, rule, value, ...}}, "counts"}; reader of the
    edits = run_for_scan / apply_seed_edits (objects.pkl); the record goes into seed_edit/measurements.json "props"."""
    import collections
    p = Path(rgbd_dir) / PROPS_LIST_FILE
    if not p.is_file():
        return [], None
    lst = json.loads(p.read_text())
    recs = lst.get("boxes") or {}
    un = json.loads((Path(rgbd_dir) / "unprocessed.json").read_text()).get("items") or []

    def frames(u):
        return sorted({int(x) for x in u.get("views") or [] if isinstance(x, int)})
    edits, fates = [], {}
    src = f"stage-1 list {p} (md5 {_md5_file(p)})"
    for u in un:
        v1, vlm = u["v1_name"], u.get("vlm") or {}
        r = recs.get(v1)
        head = {"what": vlm.get("what"), "category": vlm.get("category"), "frames": frames(u),
                **({"list_name": r.get("name"), "build_tag": r.get("build_tag"), "sim_role": r.get("sim_role")} if r else {})}

        def absent(rule, value):
            fates[v1] = {**head, "state": "absent", "rule": rule, "value": value}
        if u.get("p5") or vlm.get("category") == "no_object":   # the name step's own drop (= observe.py)
            absent("person" if u.get("p5") else "no_object", {"source": "name step", "views": frames(u)})
            continue
        if r is None or not u.get("box_zup"):
            raise ValueError(f"{p}: no list record / Z-up box for unprocessed row {v1} (list made for another input?)")
        off = max(abs(float(a) - float(b)) for a, b in zip(r["box"]["center"], u["box_zup"]["c"]))
        if off > PROPS_SAME_BOX_M:
            raise ValueError(f"{p}: list box {v1} centre differs from the input by {off:.5f} m (list made for another input?)")
        keep = r.get("keep") or {}
        if keep.get("state") != "kept":
            absent(keep.get("rule"), keep.get("value"))
            continue
        if r.get("build_tag") != PROPS_TAG:
            absent(TAG_RULE, {"name_step": {"category": vlm.get("category"), "what": vlm.get("what")},
                              "list": {"build_tag": r.get("build_tag"), "name": r.get("name"), "sim_role": r.get("sim_role")}})
            continue
        # Glass partitions, posters and windows have no later builder: a kept
        # surface / structure item is built here like every other kept item (seed_add with its stage-1 box, crop -> reference
        # -> route -> asset), outside the props budget (keep_rule never drops these roles by a props rule). Its name reaches
        # stage 3 through the inventory (materials.S3_GLASS_WORDS: a "glass" name -> transmission). Only an item whose box
        # centre lies inside an opening already cut into a wall (wall_holes.pkl, built by the opening owner) is not added.
        if r.get("sim_role") in NOT_OBJECT_ROLES:
            hole = _in_wall_hole(rgbd_dir, u["box_zup"])
            if hole is not None:
                absent("built_as_opening", {"sim_role": r.get("sim_role"), "hole": hole})
                continue
        oc = open_category(vlm.get("what") or "", nearest=False) or open_category(r.get("name") or "", nearest=False)
        if oc is None:
            absent("no_usable_name", {"what": vlm.get("what"), "list_name": r.get("name")})
            continue
        z = u["box_zup"]
        box = {"center": [float(x) for x in z["c"]], "size": [float(x) for x in z["size"]], "yaw": float(z["yaw"])}
        edits.append({"op": "seed_add", "candidate_id": f"props:{v1}", "category": oc[0], "name_rule": PROPS_RULE,
                      "provenance": "seed_add", "box": box, "decided_by": src, "decision_source": "stage1_list",
                      "evidence": {"v1": v1, "cutr": u.get("cutr"), "views": frames(u), "what": vlm.get("what"),
                                   "list_name": r.get("name"), "sim_role": r.get("sim_role"), "budget": r.get("budget"),
                                   "keep": keep, "list_frames": (r.get("evidence") or {}).get("frames")}})
        fates[v1] = {**head, "state": "build", "rule": None, "value": {"category": oc[0], "budget": r.get("budget")}}
    counts = collections.Counter(f["state"] if f["state"] == "build" else f["rule"] for f in fates.values())
    return edits, {"file": str(p), "md5": _md5_file(p), "params": lst.get("params"), "fates": fates,
                   "counts": dict(sorted(counts.items()))}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def source_key(objects_sha: str, edits_sha: str, params: dict) -> str:
    """Key of one decision set: pre-seed objects.pkl + the decided edits + write parameters."""
    return _sha(_canon({"objects": objects_sha, "edits": edits_sha, "params": params}))


def _top_down_rect(bbox, position, rp_deg: float) -> list[tuple]:
    """XZ footprint corners, exactly as roomplan.get_objects builds them (roomplan.py)."""
    w, d = float(bbox[0]), float(bbox[2])
    a = rp_deg * np.pi / 180
    rect = []
    for x, z in ((w / 2, d / 2), (w / 2, -d / 2), (-w / 2, -d / 2), (-w / 2, d / 2)):
        rect.append((np.float64(x * np.cos(a) - z * np.sin(a) + position[0]),
                     np.float64(x * np.sin(a) + z * np.cos(a) + position[2])))
    return rect


def _room_plan_rotation(rotation: float) -> float:
    # get_objects' room_plan_rotation == -rotation wrapped into [-90, 90): checked on 301 extracted entries, 0 mismatches.
    return ((-float(rotation) + 90.0) % 180.0) - 90.0


def _entry(name: str, bbox, position, rotation: float) -> dict:
    bbox = np.asarray(bbox, dtype=float)
    position = np.asarray(position, dtype=float)
    rp = _room_plan_rotation(rotation)
    return {"object_type": name, "bbox": bbox, "rotation": np.float64(rotation),
            "top_down_rect": _top_down_rect(bbox, position, rp), "position": position,
            "mesh_id": name, "room_plan_rotation": np.float64(rp)}


def entry_from_zup(name: str, box: dict) -> dict:
    """Z-up SHELL box -> objects.pkl entry: the inverse of layout.adapter's change of basis
    (adapter.py `_world_matrix`, and apply_to_objects' want_position / want_bbox)."""
    cx, cy, cz = (float(v) for v in box["center"])
    sx, sy, sz = (float(v) for v in box["size"])
    return _entry(name, [sx, sz, sy], [cx, cz, -cy], float(box["yaw"]))


def zup_box(entry: dict) -> dict:
    """objects.pkl entry -> Z-up {category, center, size, yaw} through the layout's own adapter path."""
    from litereality_agent.pipeline.scene_init.layout.adapter import object_from_entry
    return object_from_entry(entry)


def _check_roundtrip(entry: dict, box: dict) -> None:
    got = zup_box(entry)
    dyaw = (float(got["yaw"]) - float(box["yaw"]) + 180.0) % 360.0 - 180.0
    if (np.abs(np.subtract(got["center"], box["center"])).max() > _ROUNDTRIP_TOL
            or np.abs(np.subtract(got["size"], box["size"])).max() > _ROUNDTRIP_TOL
            or abs(dyaw) > 0.01):
        raise AssertionError(f"Z-up -> pkl -> Z-up round trip drifted for {entry['object_type']}: "
                             f"{box} -> {got}")


def equal_split(parent: dict, count: int, axis="longest") -> list[dict]:
    """Equal pieces of `parent` along one of its own axes (fallback: equal parts along a main axis); ARKit frame, no
    change of basis. Local axes = columns of adapter._world_matrix's Y rotation (adapter.py)."""
    bbox = np.asarray(parent["bbox"], dtype=float)
    if axis == "longest":
        k = int(np.argmax(bbox))
    elif axis == "longest_horizontal":
        k = 0 if bbox[0] >= bbox[2] else 2
    elif axis in (0, 1, 2):
        k = int(axis)
    else:
        raise ValueError(f"unknown split axis {axis!r}")
    t = math.radians(float(parent["rotation"]))
    direction = {0: (math.cos(t), 0.0, -math.sin(t)), 1: (0.0, 1.0, 0.0),
                 2: (math.sin(t), 0.0, math.cos(t))}[k]
    step = bbox[k] / count
    pieces = []
    for i in range(count):
        off = (i + 0.5) * step - bbox[k] / 2
        size = bbox.copy()
        size[k] = step
        pieces.append({"bbox": size, "rotation": float(parent["rotation"]),
                       "position": np.asarray(parent["position"], dtype=float) + off * np.asarray(direction)})
    return pieces


def _prefix(name: str) -> str:
    return re.sub(r"\d+$", "", name)


def _index_start(prefix: str, scene_dir: Path, entries: list[dict], manifest: dict | None) -> int:
    """First free index for `prefix`: the injection manifest's next_free_index if given, else the
    ORIGINAL scan's per-prefix max + 1 (objects.extracted.pkl), never below a name already present."""
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")

    def top(names):
        return max((int(m.group(1)) for n in names if n and (m := pat.match(n))), default=-1)

    start = None
    if manifest and prefix in (manifest.get("next_free_index") or {}):
        start = int(manifest["next_free_index"][prefix])
    if start is None:
        extracted = scene_dir / "objects.extracted.pkl"
        names = [o.get("object_type") for o in pickle.load(open(extracted, "rb"))] if extracted.is_file() else []
        start = top(names) + 1
    return max(start, top([o.get("object_type") for o in entries]) + 1)


def find_manifest(raw: str | Path | None) -> Path | None:
    """An injection test writes <out_root>/<new scan id>__inject/injection_manifest.json next to
    the scan copy. Looks beside the scan dir and beside its room.usdz's real dir."""
    if raw is None:
        return None
    raw = Path(raw)
    dirs = [raw]
    usdz = raw / "room.usdz"
    if usdz.exists():
        dirs.append(usdz.resolve().parent)
    for d in dirs:
        cand = d.parent / f"{d.name}__inject" / "injection_manifest.json"
        if cand.is_file():
            return cand
    return None


def _same(a: dict, b: dict) -> bool:
    strip = lambda e: {k: v for k, v in e.items() if k != "provenance"}  # noqa: E731
    return pickle.dumps(strip(a)) == pickle.dumps(strip(b))


def _resolve(edits: list[dict], entries: list[dict], scene_dir: Path, manifest: dict | None) -> list[dict]:
    """Validate each edit and allocate its names. Returns one resolution per edit (same order)."""
    by_name = {o.get("object_type"): o for o in entries}
    nxt: dict[str, int] = {}
    claimed: set[str] = set()   # a roomplan box is resized or split by at most one edit

    def alloc(prefix):
        if prefix not in nxt:
            nxt[prefix] = _index_start(prefix, scene_dir, entries, manifest)
        nxt[prefix] += 1
        return f"{prefix}{nxt[prefix] - 1}"

    out = []
    for i, ed in enumerate(edits):
        res = {"edit_id": str(ed.get("candidate_id", f"e{i}")), "op": ed.get("op"), "decision": "apply",
               "reason": "", "names": [], "parent": None, "target": None, "children_zup": []}
        try:
            op = ed.get("op")
            if op == "seed_add":
                cat = str(ed.get("category", ""))
                canon = {p.lower(): p for p in CANONICAL_PREFIXES}.get(cat.lower())
                prefix = canon
                if canon is None and ed.get("name_rule") == WALL_RULE and wall_names_on():   # flag only (see top)
                    wc = wall_category(cat)
                    if wc is not None and max(float(v) for v in ed["box"]["size"]) < WALL_MIN_SIDE_M:
                        raise ValueError(f"wall-mounted {cat!r}: largest side < {WALL_MIN_SIDE_M} m")
                    if wc is not None:
                        canon, prefix = wc, wc + WALL_NAME_SEP
                if canon is None and (ed.get("name_rule") in (PROPS_RULE, BOXLESS_RULE) or  # props list (props_edits),
                                      # box-less add (run.boxless_entry): the run's data
                                      (ed.get("name_rule") == OPEN_RULE and open_names_on())):   # open names, flag only (above)
                    if not (re.fullmatch(r"[A-Z][a-z]+(_[a-z]+)*", cat) and _reader_safe(cat)):
                        raise ValueError(f"open name {cat!r} is not a reader-safe open category (write.open_category)")
                    canon, prefix = cat, cat + WALL_NAME_SEP
                if canon is None:
                    raise ValueError(f"category {cat!r} not in closed list {CANONICAL_PREFIXES}")
                box = ed["box"]
                if not all(math.isfinite(float(v)) for v in [*box["center"], *box["size"], box["yaw"]]) \
                        or min(float(v) for v in box["size"]) <= 0:
                    raise ValueError(f"invalid box {box}")
                res["names"] = [alloc(prefix)]
                res["children_zup"] = [{"center": list(map(float, box["center"])),
                                        "size": list(map(float, box["size"])), "yaw": float(box["yaw"])}]
            elif op in ("seed_resize", "seed_refit"):  # seed_refit: same checks + Chair only
                target = ed.get("target")
                p = by_name.get(target)
                if p is None:
                    raise ValueError(f"target {target!r} not in objects.pkl")
                if op == "seed_refit" and _prefix(str(target)) != "Chair":
                    raise ValueError(f"seed_refit target {target} is not a Chair box")
                if p.get("merged_from") or p.get("merged_members") or "transform" in p:
                    raise ValueError(f"target {target} is an LR-A merge unit, not resized")
                if p.get("provenance", "roomplan") != "roomplan":
                    raise ValueError(f"target {target} is not a roomplan box")
                if target in claimed:
                    raise ValueError(f"target {target} already edited by an earlier edit")
                box = ed["box"]
                if not all(math.isfinite(float(v)) for v in [*box["center"], *box["size"], box["yaw"]]) \
                        or min(float(v) for v in box["size"]) <= 0:
                    raise ValueError(f"invalid box {box}")
                res["target"] = target
                res["names"] = [target]
                res["children_zup"] = [{"center": list(map(float, box["center"])),
                                        "size": list(map(float, box["size"])), "yaw": float(box["yaw"])}]
                claimed.add(target)
            elif op == "seed_split":
                parent = ed.get("parent")
                group = ed.get("parents")  # $LR_SEED_CORRECT: a group of pieces; None = one parent
                if group is not None and (len(group) < 2 or group[0] != parent or len(set(group)) != len(group)
                                          or not ed.get("children")):
                    raise ValueError(f"group split needs >= 2 distinct parents starting with parent and explicit children: "
                                     f"{parent!r} {group!r}")
                for par in (group or [parent]):
                    p = by_name.get(par)
                    if p is None:
                        raise ValueError(f"parent {par!r} not in objects.pkl")
                    if _prefix(str(par)) not in SPLIT_PREFIXES:   # closed list (category round trip)
                        raise ValueError(f"parent {par} category not in split list {SPLIT_PREFIXES}")
                    if par in claimed:
                        raise ValueError(f"parent {par} already edited by an earlier edit")
                    if p.get("merged_from") or p.get("merged_members"):
                        raise ValueError(f"parent {par} is an LR-A merge unit, not split")
                    if p.get("provenance", "roomplan") != "roomplan":
                        raise ValueError(f"parent {par} is not a roomplan box")
                p = by_name.get(parent)
                if ed.get("children"):
                    kids = [{"center": list(map(float, b["center"])), "size": list(map(float, b["size"])),
                             "yaw": float(b["yaw"])} for b in ed["children"]]
                else:
                    count = int(ed.get("count", 0))
                    if count < 2:
                        raise ValueError(f"split count {count} < 2")
                    pieces = equal_split(p, count, ed.get("axis", "longest"))
                    res["split_arkit"] = [{"bbox": k["bbox"].tolist(), "position": k["position"].tolist(),
                                           "rotation": k["rotation"]} for k in pieces]
                    kids = [zup_box(_entry("_", k["bbox"], k["position"], k["rotation"])) for k in pieces]
                    kids = [{key: k[key] for key in ("center", "size", "yaw")} for k in kids]
                if len(kids) < (1 if group else 2) or any(min(k["size"]) <= 0 for k in kids):  # a group may go to 1
                    raise ValueError(f"split needs >={1 if group else 2} non-empty pieces, got {kids}")
                # a child may carry its own name prefix (the VLM's category for that unit, run.child_prefix);
                # default = the parent's prefix. Letters only, so every reader parses <Prefix><index>.
                pxs = [str(b.get("name_prefix") or _prefix(parent)) for b in (ed.get("children") or [{}] * len(kids))]
                bad = [p for p in pxs if not re.fullmatch(r"[A-Z][A-Za-z]*", p)]
                if bad:
                    raise ValueError(f"child name prefix(es) {bad} not <Capital><letters>")
                res["parent"] = parent
                if group:
                    res["parents"] = list(group)
                res["names"] = [alloc(p) for p in pxs]
                res["children_zup"] = kids
                claimed.update(group or [parent])
            else:
                raise ValueError(f"unknown op {op!r}")
        except (KeyError, TypeError, ValueError) as exc:
            res.update(decision="rejected", reason=f"{type(exc).__name__}: {exc}", names=[], children_zup=[])
        out.append(res)
    return out


def apply_seed_edits(objects_pkl_in: str | Path, edits: list[dict], out: str | Path, *,
                     resolved: list[dict] | None = None, manifest_path: str | Path | None = None,
                     source: str = "", key: str | None = None) -> dict:
    """Write the edits into a copy of `objects_pkl_in` at `out` (may be the same path).

    `resolved` (from a previous seed_edits.json with the same source_key) pins names and pieces, so a
    re-run writes exactly what the layout baseline already holds. Idempotent: edits whose names are
    already present are `already_applied`. Raises when another entry changed (I2) or on a layout baseline that
    predates the edits. Log rows -> <out dir>/seed_edit_log.jsonl, record -> seed_edits.json.
    """
    pin, out = Path(objects_pkl_in), Path(out)
    scene_dir = out.parent
    raw_bytes = pin.read_bytes()
    before = pickle.loads(raw_bytes)
    entries = copy.deepcopy(before)
    fresh = not any("provenance" in e for e in entries)
    manifest = json.loads(Path(manifest_path).read_text()) if manifest_path else None
    reused = resolved is not None
    if resolved is None:
        resolved = _resolve(edits, entries, scene_dir, manifest)
    if len(resolved) != len(edits):
        raise ValueError(f"{len(resolved)} resolutions for {len(edits)} edits")

    for e in entries:                                   # I3: every box carries a provenance
        e.setdefault("provenance", "roomplan")
    present = {e.get("object_type") for e in entries}
    removed, added, resized = [], [], []
    for ed, res in zip(edits, resolved):
        if res["decision"] == "rejected":
            continue
        names = res["names"]
        if not fresh:   # this pkl already went through seed_edit (re-run): verify only, never write
            if res["op"] in ("seed_resize", "seed_refit"):   # the target is always present; check its tag
                ok = any(e.get("object_type") == names[0] and e.get("provenance") == res["op"] for e in entries)
            else:
                ok = all(n in present for n in names)
            res["decision"] = "already_applied" if ok else "missing_downstream"   # e.g. a layout drop
            continue
        prov = res["op"]
        tag = {"id": res["edit_id"], "op": prov, **({"parent": res["parent"]} if res["parent"] else {}),
               **({"parents": res["parents"]} if res.get("parents") else {}),  # group split
               **({"decision_source": ed["decision_source"]} if ed.get("decision_source") else {}),
               **({"size_source": ed["size_source"]} if ed.get("size_source") else {}),   # split of a resize box
               **({"name_rule": ed["name_rule"]} if ed.get("name_rule") else {})}  # flag-only wall add
        if prov in ("seed_resize", "seed_refit"):   # rewrite only GEOM_KEYS of the target entry (file, mesh_id, ... kept)
            k = next(j for j, e in enumerate(entries) if e.get("object_type") == res["target"])
            box = res["children_zup"][0]
            new_e = dict(entries[k])
            new_e.update({g: v for g, v in entry_from_zup(res["target"], box).items() if g in GEOM_KEYS})
            _check_roundtrip(new_e, box)
            new_e["provenance"] = prov
            new_e["seed_edit"] = {**tag, "target": res["target"],
                                  "before": {g: zup_box(entries[k])[g] for g in ("center", "size", "yaw")}}
            entries[k] = new_e
            resized.append(res["target"])
            res["decision"] = "applied"
            continue
        if any(n in present for n in names):
            raise ValueError(f"{res['edit_id']}: name(s) {names} already in a fresh objects.pkl")
        if prov == "seed_split" and res.get("split_arkit"):
            new = [_entry(n, k["bbox"], k["position"], k["rotation"]) for n, k in zip(names, res["split_arkit"])]
        else:
            new = [entry_from_zup(n, b) for n, b in zip(names, res["children_zup"])]
        for n_entry, box in zip(new, res["children_zup"]):
            _check_roundtrip(n_entry, box)
            n_entry["provenance"] = prov
            n_entry["seed_edit"] = dict(tag)
        if prov == "seed_split":
            gone = res.get("parents") or [res["parent"]]  # a group split removes every parent
            entries = [e for e in entries if e.get("object_type") not in gone]
            present.difference_update(gone)
            removed.extend(gone)
        entries.extend(new)
        present.update(names)
        added.extend(names)
        res["decision"] = "applied"

    # I2: roomplan entries other than split parents and seed_resize targets are untouched (all keys but
    # `provenance`); a seed_resize target changed only in GEOM_KEYS (+ provenance, seed_edit tag).
    after = {e.get("object_type"): e for e in entries}
    changed = [b.get("object_type") for b in before if b.get("object_type") not in removed
               and b.get("object_type") not in resized
               and b.get("provenance", "roomplan") == "roomplan"
               and not (b.get("object_type") in after and _same(b, after[b.get("object_type")]))]
    keep = lambda e: {k: v for k, v in e.items() if k not in GEOM_KEYS + ("provenance", "seed_edit")}  # noqa: E731
    changed += [t for t in resized if pickle.dumps(keep(next(b for b in before if b.get("object_type") == t)))
                != pickle.dumps(keep(after[t]))]
    if changed:
        raise AssertionError(f"I2 violated: roomplan entries changed by seed_edit: {changed}")
    if len(entries) != len(before) + len(added) - len(removed):
        raise AssertionError(f"box count: {len(before)} + {len(added)} - {len(removed)} != {len(entries)}")
    missing = [e.get("object_type") for e in entries if e.get("provenance") not in PROVENANCES]
    if missing:
        raise AssertionError(f"I3 violated: entries without a valid provenance: {missing}")

    if added or removed or resized:
        baseline = scene_dir / "layout_baseline.json"
        if baseline.is_file():
            held = (json.loads(baseline.read_text()).get("shell") or {}).get("objects") or {}
            stale = [t for t in resized if t in held and max(abs(float(a) - float(b)) for a, b in
                     zip(held[t]["size"], zup_box(after[t])["size"])) > _ROUNDTRIP_TOL]
            if not set(added) <= set(held) or set(removed) & set(held) or stale:
                raise ValueError("layout_baseline.json predates these seed edits (made without them); "
                                 "re-extract (--force-extract) so the layout baseline includes them")

    if added or removed or fresh:
        if fresh and pin == out:
            (scene_dir / "objects.pre_seed.pkl").write_bytes(raw_bytes)
        with open(out, "wb") as handle:
            pickle.dump(entries, handle)

    counts = {d: sum(r["decision"] == d for r in resolved)
              for d in ("applied", "already_applied", "missing_downstream", "rejected")}
    summary = {"edits": len(edits), **counts, "unprocessed": counts["rejected"], "added": len(added),
               "removed_parents": len(removed), "resized": len(resized), "boxes_before": len(before),
               "boxes_after": len(entries)}
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    passthrough = ("candidate_id", "category", "evidence", "rank", "vlm", "reason", "box", "children",
                   "count", "axis", "target", "provenance", "decided_by", "decision_source",
                   "size_source", "replaces", "name_rule", "parents")  # parents: group split (absent otherwise); name_rule: absent unless the flag wrote it
    with open(scene_dir / "seed_edit_log.jsonl", "a", encoding="utf-8") as fh:
        for ed, res in zip(edits, resolved):
            row = {"t": now, "edit_id": res["edit_id"], "op": res["op"], "decision": res["decision"],
                   "why": res["reason"], "names": res["names"], "parent": res["parent"], "target": res.get("target"),
                   "boxes_zup": res["children_zup"], "source_key": key, "decided_by": source,
                   "resolution_reused": reused,
                   "input": {k: ed[k] for k in passthrough if k in ed}}
            fh.write(json.dumps(row, default=str) + "\n")
    record = {"tool": "pipeline/scene_init/ingest/seed_edit/write.py", "source_key": key,
              "objects_pre_seed_sha256": _sha(raw_bytes) if fresh else None, "decided_by": source,
              "manifest": str(manifest_path) if manifest_path else None, "params": WRITE_PARAMS,
              "edits_input": edits, "resolved": resolved, "summary": summary,
              "I2_roomplan_changed": changed, "removed_parents": removed, "added": added, "resized": resized}
    rec_path = scene_dir / "seed_edits.json"
    if rec_path.is_file() and not fresh:
        prior = json.loads(rec_path.read_text())
        record["objects_pre_seed_sha256"] = prior.get("objects_pre_seed_sha256")
    rec_path.write_text(json.dumps(record, indent=1, default=str))
    return {"summary": summary, "resolved": resolved, "added": added, "removed": removed, "resized": resized}


def run_for_scan(scan: str, raw: str | Path | None = None, edits_path: str | Path | None = None) -> dict:
    """flow.py hook: apply $LR_SEED_EDITS_FILE (or reuse seed_edits.json) to scene_data/<scan>/objects.pkl.
    `edits_path` (e.g. seed_edit.run_all(...)["edits_path"]) takes the place of $LR_SEED_EDITS_FILE."""
    from litereality_agent.pipeline.scene_init import paths as config

    scene_dir = config.scene_data_dir(scan)
    pkl = scene_dir / "objects.pkl"
    entries = pickle.load(open(pkl, "rb"))
    applied_before = any("provenance" in e for e in entries)
    pre = scene_dir / "objects.pre_seed.pkl"
    if applied_before and not pre.is_file():
        raise FileNotFoundError(f"{pkl} carries provenance but {pre.name} is missing; re-extract")
    pre_sha = _sha(pre.read_bytes() if applied_before else pkl.read_bytes())
    rec_path = scene_dir / "seed_edits.json"
    prior = json.loads(rec_path.read_text()) if rec_path.is_file() else None

    path = str(edits_path) if edits_path else os.environ.get(EDITS_ENV, "").strip()
    if path:
        edits = json.loads(Path(path).read_text())
        if not isinstance(edits, list):
            raise ValueError(f"${EDITS_ENV} must hold a JSON list of edits: {path}")
        source = f"file:{Path(path).resolve()}"
    elif prior is not None:
        edits, source = prior["edits_input"], prior.get("decided_by", "seed_edits.json")
    else:
        raise RuntimeError(f"LR_SEED_EDIT=1 needs ${EDITS_ENV} (a JSON list of decided edits); the VLM "
                           f"decision step is not implemented yet")
    key = source_key(pre_sha, _sha(_canon(edits)), WRITE_PARAMS)
    resolved = None
    if prior is not None and prior.get("source_key") == key:
        resolved = copy.deepcopy(prior["resolved"])
        for r in resolved:                              # re-evaluate decisions against the current pkl
            if r["decision"] != "rejected":
                r["decision"] = "apply"
    elif applied_before:
        raise ValueError("objects.pkl already carries seed edits from another decision set "
                         f"(seed_edits.json source_key != {key[:12]}); re-extract (--force-extract)")
    manifest = find_manifest(raw)
    res = apply_seed_edits(pkl, edits, pkl, resolved=resolved, manifest_path=manifest, source=source, key=key)
    s = res["summary"]
    print(f"  [seed-edit] {s['applied']} applied, {s['already_applied']} already applied, "
          f"{s['missing_downstream']} missing downstream, {s['rejected']} rejected;+{s['added']} boxes, -{s['removed_parents']} split parents, {s['resized']} resized "
          f"({s['boxes_before']} -> {s['boxes_after']})" + (f"; manifest {manifest}" if manifest else ""),
          flush=True)
    for r in res["resolved"]:
        if r["decision"] == "rejected":
            print(f"  [seed-edit]   rejected {r['edit_id']}: {r['reason']}", flush=True)
    return res
