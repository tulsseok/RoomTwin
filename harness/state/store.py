"""harness/state/store.py - the single writer of <room>/state.json.

Single writer = the harness, after a role's patch passes its check; version + parent_version are kept. A role never
writes state.json: it hands a patch (list of {"path": [...], "value": ...} or {"path": [...], "delete": true}) to
apply_patch, which checks (1) the role's write scope (ROLE table below), (2) the whole resulting state against the
schema + reader table (schema.check_state), then sets versions and stale flags by rule:
  - a change of a field that feeds the source program / MJCF (SOURCE below) -> room.version + 1, parent_version = old,
    the old state saved as state_history/v<old>.json (a saved version before every fix);
  - any such change of an object after its look was fitted -> that object's look.stale = true (a P3 write-back makes
    that object's look stale); large=True (the caller's code decides "large") -> every light stale;
  - a physics patch that carries "settled" -> settled.on_version = the version this patch ends on;
  - a look patch is refused before the physics of this version settled (look_may_start) and its fitted_on_version is
    set to the settled version, stale = false.
Paths: list elements of objects / relations / user_defects are addressed by id: ["objects", "Bed0", "pose"].
state.json is written with sorted keys (same content -> same bytes). 0 model calls; standard library only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from . import schema as S

ID_LISTS = ("objects", "relations", "user_defects")

# role -> schema path prefixes it may write. "harness" = start-up + builds.
WRITE_SCOPE = {
    "harness": ["schema", "room.id", "room.frame", "room.room_axes_T", "room.units", "room.switches", "room.limits_hit",
                "room.mjcf_version", "room.blend_version", "user_defects"],
    "p0": ["objects[].id", "objects[].label", "objects[].frames", "relations"],
    "order_rule": ["order"],
    "measure": ["objects[].id", "objects[].label", "objects[].count_group", "objects[].pose", "objects[].size",
                "objects[].interaction_rank",
                "objects[].frames", "relations"],
    "planner": ["user_defects[].object_ids", "objects[].interaction_rank"],     # the planner may RAISE a rank
    "builder": ["objects[].source_mesh", "objects[].parts", "objects[].joints", "objects[].collider",
                "objects[].skill_used", "room.md5_source"],
    "physics": ["objects[].kind", "objects[].kind_status", "objects[].structure", "objects[].physics", "objects[].joints", "relations[].status",
                "relations[].evidence_id", "relations[].source", "room.air", "settled.mujoco_version",
                "settled.trajectory_ref", "objects[].skill_used"],
    "look": ["objects[].look.albedo", "objects[].look.roughness", "objects[].look.transmission", "lights"],
    "checker": ["objects[].end_state", "user_defects[].end_state", "user_defects[].frames"],
}
# fields that feed the source program / scene.xml: a change makes a new room version
SOURCE = ["objects[].id", "objects[].label", "objects[].count_group", "objects[].pose", "objects[].size",
          "objects[].source_mesh", "objects[].parts", "objects[].joints", "objects[].kind", "objects[].structure", "objects[].physics",
          "objects[].collider", "relations", "room.air", "room.md5_source"]


class WriteRefused(ValueError):
    pass


def state_path(room_dir):
    return Path(room_dir) / "state.json"


def dumps(state):
    return json.dumps(state, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def new_state(room_id, switches=None):
    """Start-up state. switches = {"methods": {"M1".."M4": on|off}, "skills": on|off} read from the run's settings
    file (HARNESS_M1..M4, HARNESS_SKILLS); default = everything on."""
    sw = switches or {"methods": {m: "on" for m in ("M1", "M2", "M3", "M4")}, "skills": "on"}
    return {"schema": S.SCHEMA_ID,
            "room": {"id": room_id, "frame": "scan", "units": "m/kg/s/W", "version": 0, "switches": sw},
            "relations": [], "user_defects": [], "objects": [], "lights": []}


def switches_from_env(env):
    """Settings-file keys -> state.room.switches. A missing key = on; any value other than on|off is refused."""
    out = {"methods": {}, "skills": env.get("HARNESS_SKILLS", "on")}
    for m in ("M1", "M2", "M3", "M4"):
        out["methods"][m] = env.get(f"HARNESS_{m}", "on")
    for v in list(out["methods"].values()) + [out["skills"]]:
        if v not in S.ON_OFF:
            raise WriteRefused(f"switch value '{v}' is not on|off")
    return out


def load(room_dir):
    return json.loads(state_path(room_dir).read_text(encoding="utf-8"))


def _write(room_dir, state):
    p = state_path(room_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(dumps(state), encoding="utf-8")
    os.replace(tmp, p)
    return hashlib.md5(dumps(state).encode()).hexdigest()


def init(room_dir, state):
    """First write of a room (version 0). Refuses to overwrite."""
    if state_path(room_dir).exists():
        raise WriteRefused(f"{state_path(room_dir)} exists; a room state is never overwritten, only patched")
    S.check_state(state, room_dir)
    return _write(room_dir, state)


def _schema_path(path):
    """['objects','Bed0','physics','mass','v'] -> 'objects[].physics.mass.v' (id element dropped)."""
    if path and path[0] in ID_LISTS:
        return path[0] + ("[]" + "".join("." + str(k) for k in path[2:]) if len(path) > 1 else "")
    return ".".join(str(k) for k in path)


def _in(spath, prefixes):
    return any(spath == p or spath.startswith(p + ".") or spath.startswith(p + "[") for p in prefixes)


def _find(lst, ident):
    for r in lst:
        if r.get("id") == ident:
            return r
    return None


def _apply_one(state, op):
    path = op["path"]
    if path[0] in ID_LISTS:
        lst = state.setdefault(path[0], [])
        if len(path) == 1:
            state[path[0]] = copy.deepcopy(op["value"])
            return
        row = _find(lst, path[1])
        if op.get("delete") and len(path) == 2:
            if row is None:
                raise WriteRefused(f"delete of unknown {path[0]} id {path[1]}")
            lst.remove(row)
            return
        if len(path) == 2:
            val = copy.deepcopy(op["value"])
            if val.get("id") != path[1]:
                raise WriteRefused(f"{path}: value.id must equal the addressed id")
            if row is None:
                lst.append(val)
            else:
                lst[lst.index(row)] = val
            return
        if row is None:
            raise WriteRefused(f"{path[0]} id '{path[1]}' does not exist")
        node, keys = row, path[2:]
    else:
        node, keys = state, path
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    if op.get("delete"):
        node.pop(keys[-1], None)
    else:
        node[keys[-1]] = copy.deepcopy(op["value"])


def look_may_start(state):
    """P4 gate (the look starts only after P3 has settled this version): True only when
    settled "on_version" == room "version"."""
    st = state.get("settled") or {}
    return st.get("on_version") is not None and st["on_version"] == state["room"]["version"]


def source_md5(room_dir):
    """md5 over <room>/source (sorted relative paths + bytes); None when the folder does not exist."""
    src = Path(room_dir) / "source"
    if not src.is_dir():
        return None
    h = hashlib.md5()
    for f in sorted(p for p in src.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(f.relative_to(src).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def delivery_ready(state, room_dir=None):
    """Final comparison / delivery gate. Returns [] when ready, else reasons:
    "mjcf_version" == "blend_version" == settled "on_version" == room "version"; no object look and no light "stale";
    every fitted look / light has "fitted_on_version" == the settled version; with room_dir, the source folder's md5
    equals room "md5_source" (a source edited after the last state write is not what was tested)."""
    room, why = state["room"], []
    v = room["version"]
    st = state.get("settled") or {}
    for name, got in (("mjcf_version", room.get("mjcf_version")), ("blend_version", room.get("blend_version")),
                      ("settled.on_version", st.get("on_version"))):
        if got != v:
            why.append(f"{name} = {got} != room.version {v}")
    for o in state.get("objects", []):
        lk = o.get("look") or {}
        if lk.get("stale"):
            why.append(f"objects[{o['id']}].look is stale")
        elif lk and lk.get("fitted_on_version") != v:
            why.append(f"objects[{o['id']}].look fitted on v{lk.get('fitted_on_version')} != v{v}")
    for i, li in enumerate(state.get("lights", [])):
        if li.get("stale"):
            why.append(f"lights[{i}] is stale")
        elif li.get("fitted_on_version") != v:
            why.append(f"lights[{i}] fitted on v{li.get('fitted_on_version')} != v{v}")
    if room_dir is not None and room.get("md5_source") != source_md5(room_dir):
        why.append("room.md5_source != md5 of <room>/source")
    return why


def apply_patch(room_dir, role, patch, large=False):
    """Apply a role's patch. Returns {"version", "parent_version", "bumped", "stale_objects", "md5"}; raises
    WriteRefused (scope, look gate) or schema.StateError (the resulting state breaks the schema); nothing is written
    on a refusal. Sets room "version" / "parent_version" by the rule in the module docstring."""
    if role not in WRITE_SCOPE:
        raise WriteRefused(f"unknown role '{role}'")
    old = load(room_dir)
    new = copy.deepcopy(old)
    spaths = []
    for op in patch:
        path = op["path"]
        whole_row = path[0] in ID_LISTS and len(path) == 2
        if whole_row and not op.get("delete"):
            fields = [f"{path[0]}[].{k}" for k in op["value"]]      # a whole-row write is checked field by field
        elif whole_row:
            fields = [f"{path[0]}[].id"]
        else:
            fields = [_schema_path(path)]
        for f in fields:
            if not _in(f, WRITE_SCOPE[role]):
                raise WriteRefused(f"role '{role}' may not write '{f}'")
        spaths += fields
    if role == "look" and not look_may_start(old):
        raise WriteRefused("look write refused: physics has not settled this version "
                           f"(settled.on_version {(old.get('settled') or {}).get('on_version')} != room.version "
                           f"{old['room']['version']})")
    for op in patch:
        _apply_one(new, op)
    bumped = any(_in(sp, SOURCE) for sp in spaths)
    room = new["room"]
    if bumped:
        room["parent_version"] = old["room"]["version"]
        room["version"] = old["room"]["version"] + 1
    v = room["version"]
    stale = []
    if bumped:
        touched = {op["path"][1] for op in patch if op["path"][0] == "objects" and len(op["path"]) > 1
                   and (len(op["path"]) == 2 or _in(_schema_path(op["path"]), SOURCE))}
        for o in new.get("objects", []):
            lk = o.get("look")
            if o["id"] in touched and lk and lk.get("fitted_on_version") is not None and not lk.get("stale"):
                lk["stale"] = True
                stale.append(o["id"])
        if large:
            for li in new.get("lights", []):
                li["stale"] = True
    if role == "physics" and any(sp.startswith("settled") for sp in spaths):
        new["settled"]["on_version"] = v
    if role == "look":
        for op in patch:
            if op["path"][0] == "objects" and len(op["path"]) > 2:
                lk = _find(new["objects"], op["path"][1])["look"]
                lk["fitted_on_version"], lk["stale"] = v, False
        if any(sp == "lights" or sp.startswith("lights") for sp in spaths):
            for li in new["lights"]:
                li["fitted_on_version"], li["stale"] = v, False
    if "order" in new and role != "order_rule" and sorted(new["order"]) != sorted(o["id"] for o in new["objects"]):
        del new["order"]                      # the object set changed: the order rule must run again (its reader fails loudly)
    S.check_state(new, room_dir)
    if bumped:
        h = Path(room_dir) / "state_history"
        h.mkdir(exist_ok=True)
        (h / f"v{old['room']['version']}.json").write_text(dumps(old), encoding="utf-8")
    return {"version": v, "parent_version": room.get("parent_version"), "bumped": bumped, "stale_objects": stale,
            "md5": _write(room_dir, new)}


def load_version(room_dir, version):
    """Reader of state_history (the op 'revert' restores from it)."""
    return json.loads((Path(room_dir) / "state_history" / f"v{int(version)}.json").read_text(encoding="utf-8"))


def record_build(room_dir, which, version):
    """build_mjcf / build_blend report the source version their output came from (which = 'mjcf' | 'blend')."""
    if which not in ("mjcf", "blend"):
        raise WriteRefused(which)
    return apply_patch(room_dir, "harness", [{"path": ["room", f"{which}_version"], "value": int(version)}])
