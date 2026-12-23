"""harness/orchestrate/standin.py - scripted stand-ins for the agent roles (a 0-call run of the whole stage order).

A stand-in is NOT an agent: every choice it makes is read from the run's choices file (<run>/input/
standin_choices.json), which a person wrote after looking at the named photo frames. Each choice is logged in
decisions.jsonl with model = MODEL below and the reason text "stand-in choice, not the agent". What the stand-in does
exercise: the files, write scopes, gates and returns an agent would go through. What it cannot show: whether an
agent makes these choices from the photos (loop.AgentRun).
Readers implemented here (schema.READER_IDS planner / builder / method_entry_check, pending "5a"):
  planner_view(room)   user_defects (id, words, object_ids, end_state, frames), order, objects interaction_rank /
                       end_state -> which objects get effort, which defect rows they answer
  builder_view(room)   order, relations (id, type, host, item, status), objects id, room md5_source,
                       switches.skills -> build list in the code-fixed order, hosts before content
  method_entry(room)   switches.methods -> which method parts may run
0 model calls; standard library only.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import track

MODEL = "none (scripted stand-in, choices file)"
WHY = "stand-in choice, not the agent"


def load_choices(path):
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    if c.get("marker") != WHY:
        raise ValueError(f"choices file must carry marker = '{WHY}'")
    return c


def unit_objects(choices):
    out = []
    for ids in choices["units"].values():
        out += [i for i in ids if i not in out]
    return out


def planner_view(room_dir, choices):
    s = track.state_for(room_dir, "planner")
    order = list(s.get("order") or [])
    rows = [{"id": d["id"], "words": d["words"], "object_ids": list(d.get("object_ids") or []), "end_state": d["end_state"],
             "frames": list(d.get("frames") or [])} for d in s["user_defects"]]
    objs = {o["id"]: {"rank": (o.get("interaction_rank") or {}).get("v"), "end_state": o.get("end_state")} for o in s["objects"]}
    units = unit_objects(choices)
    flagged = {i for r in rows for i in r["object_ids"]}
    effort = [i for i in order if i in units]
    cut = [i for i in order if i not in units]
    return {"order": order, "defects": rows, "objects": objs, "effort": effort, "cut_by_dry_run_scope": cut,
            "flagged_cut": sorted(flagged & set(cut))}


def defect_patch(room_dir, choices):
    """Closed choice 'row -> object ids' from the object list (user_defects). Unknown ids are dropped and
    reported; a row the file does not map stays unmapped."""
    s = track.state_for(room_dir, "planner")
    ids = {o["id"] for o in s["objects"]}
    patch, log = [], []
    for d in s["user_defects"]:
        want = choices.get("defect_map", {}).get(d["id"])
        if not want:
            continue
        ok = [i for i in want["objects"] if i in ids]
        patch.append({"path": ["user_defects", d["id"], "object_ids"], "value": ok})
        log.append({"row": d["id"], "objects": ok, "dropped": [i for i in want["objects"] if i not in ids], "frames": want.get("frames", [])})
    return patch, log


def builder_view(room_dir, choices):
    s = track.state_for(room_dir, "builder")
    room = s["room"]
    order = list(s.get("order") or sorted(o["id"] for o in s["objects"]))
    rels = [{"id": r["id"], "type": r["type"], "host": r["host"], "item": r["item"], "status": r["status"]} for r in s["relations"]]
    ids = [o["id"] for o in s["objects"]]
    units = unit_objects(choices)
    build = [i for i in order if i in units and i in choices.get("parts", {})]
    no_part = [i for i in order if i in units and i not in choices.get("parts", {})]
    hosts = {r["item"]: r["host"] for r in rels if r["status"] != "rejected_by_test"}
    bad = [i for i in build if hosts.get(i) in build and build.index(hosts[i]) > build.index(i)]
    return {"skills": room["switches"]["skills"], "md5_source": room.get("md5_source"), "order": order, "ids": ids,
            "build": build, "no_part": no_part, "host_of": hosts, "order_violations": bad}


def method_entry(room_dir):
    s = track.state_for(room_dir, "method_entry_check")
    m = s["room"]["switches"]["methods"]
    return {k: m[k] for k in ("M1", "M2", "M3", "M4")}


def resolve(v, obj, ev):
    """Closed tokens of the choices file -> numbers by code: {"share_h": f} = f x the measured box height;
    {"ev": "<request id>:<key>"} = a number of that measure op's evidence; lists / dicts are walked."""
    if isinstance(v, dict):
        if set(v) == {"share_h"}:
            return round(float(v["share_h"]) * float(obj["size"][2]), 4)
        if set(v) == {"ev"}:
            rid, key = v["ev"].split(":")
            return round(float(ev[rid][key]), 4)
        return {k: resolve(x, obj, ev) for k, x in v.items()}
    if isinstance(v, list):
        return [resolve(x, obj, ev) for x in v]
    return v
