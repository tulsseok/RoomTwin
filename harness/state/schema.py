"""harness/state/schema.py - state.json schema v1 + the reader table.

One owner of "which fields a room state has and who reads each". Rule: a field without a reader is not added (records
that nobody reads are useless), checked when the state is written:
  - a schema field with no reader is refused (check_schema);
  - a state that carries a field the schema does not name is refused (check_state);
  - a reader that names code ("impl": module:function) must exist and its source must name the field's key; a reader
    whose code is built in a later step is listed as pending with that step (pending_readers()), never silently counted.
0 model calls; standard library only.
"""
from __future__ import annotations

import importlib
import inspect

SCHEMA_ID = "harness.state/1"

KINDS = ("fixed", "rigid", "hinged", "sprung", "cloth", "soft")   # no "liquid" (contents count as mass only, not physics) and no "cable": neither is simulated
KIND_STATUS = ("candidate", "chosen_by_test", "estimated")
PROVENANCE = ("measured", "rest_inverse", "test_fit", "prior_estimated")
END_STATES = ("open", "ok", "fixed", "still_wrong", "not_checked", "not_attempted_budget", "absent_by_rule", "estimated")
REL_TYPES = ("supports", "contains", "attached_to")
REL_SOURCES = ("stage1", "measure", "test")
REL_STATUS = ("candidate", "confirmed_by_test", "estimated", "rejected_by_test")
ON_OFF = ("on", "off")
RANKS = ("low", "mid", "high")
RANK_PROVENANCE = ("code", "user_defect", "planner_raised")


class SchemaError(ValueError):
    """The schema / reader table itself is wrong (a field nobody reads, a reader that does not exist)."""


class StateError(ValueError):
    """A state document breaks the schema (unknown field, wrong type, dangling id)."""


class L:
    """Leaf: type in str|int|num|bool|vec|mat|strs|any; enum = closed values; req = must be present."""

    def __init__(self, typ, enum=None, req=False):
        self.typ, self.enum, self.req = typ, enum, req


def _joint():
    return {"name": L("str", req=True), "type": L("str"), "axis": L("vec"), "range": L("vec"),
            "stiffness": L("num"), "damping": L("num"), "springref": L("num")}


SCHEMA = {
    "schema": L("str", (SCHEMA_ID,), req=True),
    "room": {
        "id": L("str", req=True), "frame": L("str", ("scan",), req=True), "room_axes_T": L("mat"),
        "units": L("str", ("m/kg/s/W",), req=True),
        "version": L("int", req=True), "parent_version": L("int"), "md5_source": L("str"),
        "mjcf_version": L("int"), "blend_version": L("int"),
        "air": {"wind": L("vec"), "density": L("num")},
        "switches": {"methods": {"M1": L("str", ON_OFF, req=True), "M2": L("str", ON_OFF, req=True),
                                 "M3": L("str", ON_OFF, req=True), "M4": L("str", ON_OFF, req=True)},
                     "skills": L("str", ON_OFF, req=True)},
        "limits_hit": L("strs"),
    },
    "relations": [{
        "id": L("str", req=True), "type": L("str", REL_TYPES, req=True), "host": L("str", req=True),
        "item": L("str", req=True), "source": L("str", REL_SOURCES, req=True),
        "status": L("str", REL_STATUS, req=True), "evidence_id": L("str"),
    }],
    "user_defects": [{
        "id": L("str", req=True), "words": L("str", req=True), "object_ids": L("strs"), "frames": L("strs"),
        "end_state": L("str", END_STATES + ("unmapped",), req=True),
    }],
    "objects": [{
        "id": L("str", req=True), "label": L("str"), "count_group": L("str"), "pose": L("mat"), "size": L("vec"),
        "source_mesh": L("str"), "parts": L("any"), "joints": [_joint()],
        "kind": L("str", KINDS), "kind_status": L("str", KIND_STATUS),
        # the structure hypotheses S3 ran in MuJoCo for this object (structure_verify): the kind the agent's
        # program builds, every kind consistent with the scan, the chosen support pose (None = as built), the evidence
        # file, the defect when no hypothesis was consistent (cause class -> its owner)
        # "proposals" = the agent's structure proposals for this object, one line per revision round
        # ("round N: <proposal json> -> <outcome>"; full record in evidence tests/_room/structure_revision.json);
        # reader: S3 structure_revise (earlier rounds handed back to the agent)
        "structure": {"built": L("str", KINDS), "consistent": L("strs"), "support": L("str"), "evidence_id": L("str"),
                      "defect": L("str"), "proposals": L("strs")},
        "physics": {"*": {"v": L("num", req=True), "provenance": L("str", PROVENANCE, req=True),
                          "evidence_id": L("str")}},
        "collider": {"set_ref": L("str"), "report_id": L("str")},
        "look": {"albedo": L("vec"), "roughness": L("num"), "transmission": L("num"),
                 "fitted_on_version": L("int"), "stale": L("bool")},
        "skill_used": [{"skill": L("str", req=True), "version_md5": L("str", req=True),
                        "admission_id": L("str", req=True)}],
        "frames": L("strs"), "end_state": L("str", END_STATES),
        # a budget rule (who gets parts / collider detail / kind variants first), written by S1 at P1 end
        "interaction_rank": {"v": L("str", RANKS, req=True),
                             "inputs": {"table": L("str"), "relations": L("str"), "reach": L("str")},
                             "provenance": L("str", RANK_PROVENANCE, req=True)},
    }],
    "lights": [{
        "type": L("str", req=True), "pose": L("mat"), "power_W": L("num"), "colour": L("vec"),
        "evidence_id": L("str"), "fitted_on_version": L("int"), "stale": L("bool"),
    }],
    "settled": {"mujoco_version": L("str"), "trajectory_ref": L("str"), "on_version": L("int")},
    "order": L("strs"),
}

# reader id -> {"impl": "module:function"} (exists now, checked) or {"step": "<build step>"} (pending)
READER_IDS = {
    "state_store": {"impl": "harness.state.store:apply_patch"},
    "state_check": {"impl": "harness.state.schema:check_state"},
    "delivery_check": {"impl": "harness.state.store:delivery_ready"},
    "look_start_check": {"impl": "harness.state.store:look_may_start"},
    "order_rule": {"impl": "harness.state.order:compute_order"},
    "admission_ref_check": {"impl": "harness.state.schema:check_refs"},
    "planner": {"step": "5a"}, "builder": {"step": "5a"}, "final_report": {"step": "5a"},
    "method_entry_check": {"step": "5a"},
    "build_mjcf": {"impl": "harness.skills.s2_part_mjcf.api:build_mjcf"},
    "build_mjcf_keyframe": {"impl": "harness.skills.s2_part_mjcf.api:_settled_keyframe"},   # called inside build_mjcf (recorded as build_mjcf)
    "S3": {"impl": "harness.skills.s3_mujoco_behaviour.api:whole_room"},
    "S3_revise": {"impl": "harness.skills.s3_mujoco_behaviour.api:structure_revise"},   # the agent's proposal history
    "caps_rule": {"impl": "harness.kinds.candidates:cap_order"},                   # candidate caps order
    "build_blend": {"step": "4b"}, "S4": {"step": "4b"},
    "S11": {"step": "4b"},      # skills/s11_light_colour (look / lights are Blender-side)
    "S12": {"step": "5b"},      # the vision wrap of supervise review / prompt (paid); the 4b code layer reads none of these
}

# field path prefix -> readers (longest prefix wins)
READERS = {
    "schema": ["state_check"],
    "room.id": ["build_mjcf", "build_blend", "final_report"],
    "room.frame": ["build_mjcf", "build_blend"], "room.room_axes_T": ["build_mjcf", "build_blend"],
    "room.units": ["build_mjcf", "build_blend"],
    "room.version": ["state_store", "delivery_check", "look_start_check", "build_blend"],
    "room.parent_version": ["state_store"],                                          # written by store.apply_patch (history); internal only
    "room.md5_source": ["builder", "delivery_check"],                                # cache key
    "room.mjcf_version": ["delivery_check"], "room.blend_version": ["delivery_check"],
    "room.air": ["build_mjcf", "S3"],
    "room.switches.methods": ["method_entry_check", "final_report"],
    "room.switches.skills": ["builder", "final_report"],
    "room.limits_hit": ["final_report"],
    "relations": ["builder", "build_mjcf", "S3", "S12"],
    "relations[].host": ["order_rule", "builder", "build_mjcf", "S3", "S12"],
    "relations[].item": ["order_rule", "builder", "build_mjcf", "S3", "S12"],
    "relations[].status": ["order_rule", "S3", "final_report"],
    "user_defects": ["planner", "S12", "final_report"],
    "objects[].id": ["order_rule", "builder", "build_mjcf", "build_blend", "S3", "S12"],
    "objects[].label": ["S3", "S12"],                                                # kind candidates table, count
    "objects[].pose": ["build_mjcf", "build_blend", "S3", "S12"],
    "objects[].size": ["build_mjcf", "build_blend", "S3", "S12"],
    "objects[].source_mesh": ["build_mjcf", "build_blend"],
    "objects[].joints": ["build_mjcf", "build_blend", "S3", "S12"],
    "objects[].structure": ["build_mjcf", "S3"],                                     # apply_structure (build_mjcf) / structure_verify (S3)
    "objects[].structure.proposals": ["S3_revise"],                                  # history handed back to the agent
    "objects[].kind": ["build_mjcf", "S3"], "objects[].kind_status": ["build_mjcf", "S3", "final_report"],
    "objects[].physics": ["build_mjcf", "S3"],
    "objects[].collider": ["build_mjcf", "S4"],
    "objects[].look": ["build_blend", "S11"],
    "objects[].look.fitted_on_version": ["build_blend", "delivery_check"],
    "objects[].look.stale": ["build_blend", "delivery_check"],
    "objects[].skill_used": ["final_report"],
    "objects[].skill_used[].admission_id": ["admission_ref_check", "final_report"],
    "objects[].frames": ["S12", "S3"],
    "objects[].interaction_rank": ["caps_rule", "planner", "S4", "build_mjcf", "final_report"],   # build_mjcf: soft-grid caps (candidates.detail_budget, read through cap_order)
    "objects[].end_state": ["planner", "final_report"],
    "lights[].stale": ["delivery_check"],                                            # store.delivery_ready
    "lights[].fitted_on_version": ["delivery_check"],
    "settled.mujoco_version": ["build_mjcf_keyframe"],                               # s2 api _settled_keyframe writes it into the MJCF custom text
    "settled.on_version": ["look_start_check", "delivery_check", "build_blend"],
    "order": ["planner", "builder"],
}


# Fields with NO consumer by design. Kept in the state as a record, listed here with the reason instead of a false reader
# claim; check_schema accepts them, checks.final lists them as unread_by_design.
NO_READER = {
    "objects[].count_group": "measure writes the count label; its reader S12 (5b vision count factor) is not built",
    "objects[].parts": "record of the chosen part; no build / sim reader (only the report code checks.final / figure.py, not tracked)",
    "lights": "record of the S11 light fit; the Blender build reads lamps from the compiled scene (build_blend.py sc['lights']), not from state.lights",
    "settled.trajectory_ref": "evidence pointer of the S3 settle (npz path); no reader",
}


def no_reader(path):
    """-> the NO_READER reason of a field path (longest prefix, same rule as readers_of) or None."""
    best = max((p for p in NO_READER if path == p or path.startswith(p + ".") or path.startswith(p + "[")), key=len, default=None)
    return NO_READER[best] if best else None


def leaf_paths(node=None, prefix=""):
    """Every leaf path of the schema: 'objects[].joints[].name', 'objects[].physics.*.v', ..."""
    node = SCHEMA if node is None else node
    if isinstance(node, L):
        return [prefix]
    if isinstance(node, list):
        return leaf_paths(node[0], prefix + "[]")
    out = []
    for k, v in node.items():
        out += leaf_paths(v, f"{prefix}.{k}" if prefix else k)
    return out


def readers_of(path, readers=None):
    readers = READERS if readers is None else readers
    best = ""
    for p in readers:
        if (path == p or path.startswith(p + ".") or path.startswith(p + "[")) and len(p) > len(best):
            best = p
    return list(readers.get(best, [])) if best else []


def _key_of(path):
    return path.replace("[]", "").split(".")[-1]


def check_schema(schema=None, readers=None, reader_ids=None):
    """Refuse a schema with a field nobody reads. Returns {"fields": n, "pending": {...}}; raises SchemaError."""
    schema = SCHEMA if schema is None else schema
    reader_ids = READER_IDS if reader_ids is None else reader_ids
    errs, pending, src_cache = [], {}, {}
    for path in leaf_paths(schema):
        rs = readers_of(path, readers)
        if not rs and no_reader(path):
            continue                                       # no consumer by design (NO_READER, with its reason)
        if not rs:
            errs.append(f"field '{path}' has no reader")
            continue
        for r in rs:
            spec = reader_ids.get(r)
            if spec is None:
                errs.append(f"field '{path}': reader '{r}' is not in READER_IDS")
            elif "impl" in spec:
                if r not in src_cache:
                    mod, fn = spec["impl"].split(":")
                    try:
                        src_cache[r] = inspect.getsource(getattr(importlib.import_module(mod), fn))
                    except (ImportError, AttributeError, OSError) as e:
                        src_cache[r] = None
                        errs.append(f"reader '{r}' = {spec['impl']} does not exist ({e.__class__.__name__})")
                key = _key_of(path)
                if key != "*" and src_cache[r] is not None and f'"{key}"' not in src_cache[r]:
                    errs.append(f"field '{path}': reader '{r}' ({spec['impl']}) never names \"{key}\"")
            else:
                pending.setdefault(r, {"step": spec["step"], "fields": []})["fields"].append(path)
    if errs:
        raise SchemaError("; ".join(errs))
    return {"fields": len(leaf_paths(schema)), "pending": pending}


def pending_readers():
    """Readers named for a later build step (not code yet): {reader: {"step", "fields"}}; printed by the scripted run."""
    return check_schema()["pending"]


def _typ_ok(v, typ):
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if typ == "any":
        return True
    if typ == "str":
        return isinstance(v, str)
    if typ == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if typ == "num":
        return num(v) and v == v and abs(v) != float("inf")
    if typ == "bool":
        return isinstance(v, bool)
    if typ == "vec":
        return isinstance(v, list) and all(_typ_ok(x, "num") for x in v)
    if typ == "mat":
        return isinstance(v, list) and all(_typ_ok(r, "vec") for r in v)
    if typ == "strs":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    raise SchemaError(f"unknown leaf type {typ}")


def _walk(doc, node, path, errs):
    if isinstance(node, L):
        if not _typ_ok(doc, node.typ):
            errs.append(f"{path}: not {node.typ}: {doc!r:.60}")
        elif node.enum and doc not in node.enum:
            errs.append(f"{path}: '{doc}' not in {list(node.enum)}")
        return
    if isinstance(node, list):
        if not isinstance(doc, list):
            errs.append(f"{path}: not a list")
            return
        for i, d in enumerate(doc):
            _walk(d, node[0], f"{path}[{d.get('id', i) if isinstance(d, dict) else i}]", errs)
        return
    if not isinstance(doc, dict):
        errs.append(f"{path}: not an object")
        return
    if "*" in node:
        for k, d in doc.items():
            _walk(d, node["*"], f"{path}.{k}", errs)
        return
    for k in doc:
        if k not in node:
            errs.append(f"{path}.{k}: field not in schema v1 (no reader) - refused")
    for k, sub in node.items():
        if k in doc:
            _walk(doc[k], sub, f"{path}.{k}" if path else k, errs)
        elif isinstance(sub, L) and sub.req:
            errs.append(f"{path}.{k}: required field missing")


def check_refs(state, room_dir=None):
    """Ids that point at something must point at it: relation host / item and user_defects object_ids -> objects;
    unique ids; order = a permutation of the object ids; skill_used "admission_id" -> an admission record file
    <room>/evidence/admissions/<skill>/<admission_id>.json with pass = true (only when room_dir is given)."""
    import json
    from pathlib import Path
    errs = []
    ids = [o["id"] for o in state.get("objects", [])]
    for name in ("objects", "relations", "user_defects"):
        seen = [r["id"] for r in state.get(name, [])]
        dup = sorted({i for i in seen if seen.count(i) > 1})
        if dup:
            errs.append(f"{name}: duplicate ids {dup}")
    for r in state.get("relations", []):
        for end in ("host", "item"):
            if r[end] not in ids:
                errs.append(f"relations[{r['id']}].{end}: '{r[end]}' is not an object id")
        if r["host"] == r["item"]:
            errs.append(f"relations[{r['id']}]: host == item")
    for d in state.get("user_defects", []):
        for oid in d.get("object_ids", []):
            if oid not in ids:
                errs.append(f"user_defects[{d['id']}].object_ids: '{oid}' is not an object id")
    if "order" in state and sorted(state["order"]) != sorted(ids):
        errs.append("order: not a permutation of the object ids (stale order; re-run the order rule)")
    for o in state.get("objects", []):
        for s in o.get("skill_used", []):
            if room_dir is None:
                continue
            f = Path(room_dir) / "evidence" / "admissions" / s["skill"] / f"{s['admission_id']}.json"
            if not f.is_file():
                errs.append(f"objects[{o['id']}].skill_used: no admission record {f.name} for skill {s['skill']}")
                continue
            rec = json.loads(f.read_text())
            if rec.get("pass") is not True or rec.get("version_md5") != s["version_md5"]:
                errs.append(f"objects[{o['id']}].skill_used: admission {s['admission_id']} is not a PASS of version "
                            f"{s['version_md5'][:8]}")
    return errs


def check_state(state, room_dir=None):
    """The write check: schema "schema" id, no unknown field, types, closed values, ids. Raises StateError."""
    check_schema()
    errs = []
    if not isinstance(state, dict) or state.get("schema") != SCHEMA_ID:
        raise StateError(f"state.schema is not {SCHEMA_ID}")
    _walk(state, SCHEMA, "", errs)
    for k in ("schema", "room"):
        if k not in state:
            errs.append(f"{k}: required")
    if not errs:
        errs += check_refs(state, room_dir)
    if errs:
        raise StateError("state refused: " + "; ".join(errs))
    return True
