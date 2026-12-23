"""harness/orchestrate/loop.py - the stage runner with the REAL role agents.

Principle: draft the whole room first in one coordinate frame, look at it from above, walk through it at the scan's own
cameras, then fix what is wrong at the stage that caused it. The work is split into roles, and each role has a closed
task, its own skills and a code check.

AgentRun extends run.Run (the one stage runner; same P0-P5 stages, gates, state writer, memory, boundary check). What
changes: the choices the stand-in read from a person's file are made by the role agents (agents.py), and the fixed
"round 2" becomes a loop:
  draft   P0 -> P1 (S1 measure, order rule, planner: units / box requests) -> P2 (builder: a coding session per object
          writes the object's geometry program in its sandbox, code checks it and renders it next to the photos, the
          builder may revise HARNESS_BUILDER_REVIEWS times) -> P3 (S3 whole room) -> P4 (S11 look + renders)
  round r P5: walk sheets (photo | render at the 30 walk frames, walk.sheets, 0 calls) + top-down render + plan map;
          physics tester reads the S3 outcome; planner reviews the walk and files fix requests to the cause stage
          (P1 box op | P2 parts | P4 look), one per object; builder reworks only those objects; only they are
          re-authored; then P3 -> P4 -> P5 of round r + 1. A unit object that is not in the room at all (no part, no
          mesh, not built inside a host's part) gets its P2 request from code (unbuilt(); no review needed, outside the
          planner's cap); a mesh that was generated but not placed is placed again by code first (0 calls).
  No photo verdict inside the loop and no call of the judge tool. Agents see only frames that are NOT the judge's
  (views.loop_walk / build_frames); the open
  user-defect rows never reach an agent. The whole-room judge runs once after the run (launcher).
Stop (numbers from the settings file, each [arbitrary]): the review files nothing;
HARNESS_ROUNDS_MAX; wall target HARNESS_WALL_TARGET_S (no new round after it; default 2 h); hard cap
HARNESS_WALL_CAP_S (default 6 h); HARNESS_AGENT_CALLS_MAX; one retry per object (a third request for the same
object is not filed: it ends still_wrong).
Steps (resumable, <run>/logs/steps.json): p0 p1 p2 gate p3_r1 p4_r1 p5_r1 p3_r2 ... report. A finished agent call is never
asked again (agents.Agents.ask).
Usage: python -m harness.orchestrate.loop <run_dir> [--until <step>]    No scene name or coordinate in this file.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

from harness.runner import base
from harness.state import decisions, memory, store

from . import agents, track, views, walk
from . import measure_ops as mo
import math
from .run import P3OverBudget, Run, program_start, stage_program

RULES = {("split", "wall_cells"): ["object", "new_id", "new_label"],
         ("recheck_measure", "columns_in_host"): ["host", "objects"],
         ("split", "height"): ["object", "low_share", "new_id", "new_label"],
         ("add", "proposal"): ["cluster", "new_id", "new_label"],
         ("add", "on_top"): ["host", "new_id", "new_label", "size_m"]}
SAME_SHARE = 0.5     # [arbitrary, post-hoc] overlap volume / the smaller box's volume above which two boxes are asked "same thing?"
THIN_M = 0.08        # [arbitrary, post-hoc] absolute: a measured box thinner than this on its smallest side (depth noise ~ cm) is a leave-out candidate
HELD_SHARE = 0.8     # [arbitrary, post-hoc] share of a box inside another object's box above which it is a leave-out candidate


def _overlap(pa, sa, pb, sb):
    """max(share of a inside b, share of b inside a) = overlap / smaller volume (measure_ops.inside_share sampling);
    0 when the centres are farther apart than the two half diagonals (no overlap possible)."""
    ca, cb = [pa[i][3] for i in range(3)], [pb[i][3] for i in range(3)]
    if math.dist(ca, cb) > (math.hypot(*sa) + math.hypot(*sb)) / 2:
        return 0.0
    A, B = {"pose": pa, "size": list(sa)}, {"pose": pb, "size": list(sb)}
    return max(mo.inside_share(A, B, n=500), mo.inside_share(B, A, n=500))


def same_thing(pose, size, objects, skip=()):
    """Ids of measured objects whose box overlaps (pose, size) above SAME_SHARE (readers: proposals -> planner, check_add_answers)."""
    return [o["id"] for o in objects if o["id"] not in skip and o.get("pose") and o.get("size") and _overlap(pose, size, o["pose"], o["size"]) > SAME_SHARE]


def s1p_is_attach(kind, name):
    from harness.skills.s1_room_measure import props as s1p   # wall / furniture-face attachments (sockets) are flat by nature
    return s1p.is_attach(kind, name)


def leave_out_why(o, objects):
    """Why a measured object looks like a stage-1 mis-fit -> text for the planner (it decides; left_out), else None.
    Thin (smallest side < THIN_M), no frame sees it, or its box lies > HELD_SHARE inside another object's box."""
    if not (o.get("pose") and o.get("size")) or str(((o.get("physics") or {}).get("mass") or {}).get("evidence_id", "")).startswith("measure/props") \
            or s1p_is_attach(o.get("label", ""), o["id"]):
        return None                                             # a prop-lane row (props.mass_patch evidence) is the prop lane's matter (pens, keyboards are thin by nature)
    why = []
    if min(o["size"]) < THIN_M:
        why.append(f"box only {min(o['size']):.2f} m on its smallest side (< {THIN_M} m): a mis-fit unless the thing is flat")
    if not o.get("frames"):
        why.append("no frame supports it (0 frames)")
    me = {"pose": o["pose"], "size": list(o["size"])}
    for q in objects:
        if q["id"] == o["id"] or not (q.get("pose") and q.get("size")):
            continue
        if math.dist([o["pose"][i][3] for i in range(3)], [q["pose"][i][3] for i in range(3)]) > (math.hypot(*o["size"]) + math.hypot(*q["size"])) / 2:
            continue
        sh = mo.inside_share(me, {"pose": q["pose"], "size": list(q["size"])}, n=500)
        if sh > HELD_SHARE:
            why.append(f"{sh:.2f} of its box lies inside {q['id']}")
            break
    return "; ".join(why) or None


RULES_TEXT = """Measure rules (op / how -> fields). Code computes the numbers and checks them against the scan; a request the scan contradicts is refused.
- split / wall_cells: {"object": host box on a wall whose width holds a separate column beside its appliance cells, "new_id", "new_label"} -> the part before the cells becomes the new object.
- recheck_measure / columns_in_host: {"host": bay, "objects": [items standing side by side inside it]} -> the items become equal columns inside the host.
- split / height: {"object", "low_share": share of the height that stays the lower object (estimate from a side view), "new_id", "new_label"} -> the upper part becomes a new object resting on the lower one (bed frame / mattress).
- add / proposal: {"cluster": id of an add proposal, "new_id", "new_label", optional "size_axis": 0|1|2 + "size_m": one length, optional "grow_away_from": neighbour id (without it the box keeps the cluster's centre)} -> that cluster becomes an object.
- add / on_top: {"host", "new_id", "new_label", "size_m": [w, d, h] proposal, optional "offset_share": [x, y] in -1..1 of the host top, "may_touch": [ids]} -> an object lying / standing on the host (cloth, bedding, pillow, lamp, small appliance).
Labels: the lower-case common name of what the photos show, any kind (not a closed list), e.g. storage, table, desk, chair, sofa, bed, mattress, pillow, lamp, rack, stand, cart, case, board, screen, appliance.
Same thing / leave out (code proposes, you decide from the photos): an add proposal with "same_thing_as" overlaps those objects -> refuse it (the object is that thing) or add it AND put the old object in left_out (replace); an object row with "leave_out_candidate" (reason given) -> put it in left_out with what the photos show, or keep it in a unit."""
WHAT = ("missing", "extra", "wrong_parts", "wrong_size", "wrong_place", "overlap", "cloth_shape", "colour")
READINGS = {"box_wrong": "P1", "part_wrong": "P2", "soft_settling": "none", "acceptable": "none", "cannot_tell": "none"}


def _materials():
    from harness.skills.s2_part_mjcf import api as s2
    s2._parts()
    from litereality_agent.room_ops.export.mujoco_scene import MATERIALS
    return {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in MATERIALS.items()}


def _yaw(pose):
    import math
    return round(math.degrees(math.atan2(pose[1][0], pose[0][0])), 1)


class AgentRun(Run):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self.ag = agents.Agents(self.run, self.env, cost_row=self._agent_cost, log=self.log)
        self.model = self.ag.label if not self.ag.mock else "mock answers (0 calls)"
        self.why = agents.MARK
        self.box_asker = "planner"
        self._stage = "P0"
        agents.install_prompts(self.run, update=self.env.get("HARNESS_PROMPT_UPDATE", "off") == "on")
        self.cams, self.rot, self.scan = views.load_cameras(self.cameras_json)
        # the final judge's frames are never shown to an agent; the in-loop walk is a
        # second set of frames by rule (views.loop_walk), disjoint from them
        self.frames_from = Path(self.env["HARNESS_JUDGE_FRAMES_FROM"])
        self.judge_set, jfj = views.judge_frames(self.frames_from)
        lw = self.run / "logs" / "loop_walk.json"
        if not lw.exists():
            lw.parent.mkdir(parents=True, exist_ok=True)
            lw.write_text(json.dumps(dict(views.loop_walk(views.scan_frames(self.scan), jfj), scan=str(self.scan), judge_from=str(self.frames_from)), indent=1) + "\n")
        self.loop_walk = json.loads(lw.read_text())
        self.walk_frames = list(self.loop_walk["frames"])
        self.loop_file = self.run / "logs" / "loop.json"
        self.loop = json.loads(self.loop_file.read_text()) if self.loop_file.exists() else {"active_s": 0.0, "rounds": [], "stop": None, "asked": {}}
        self._t0 = time.time()
        self._agent_facts = {}
        self._refit_extra = list(self.loop.get("refit_extra") or [])    # objects of P4 fix requests, read by run.Run.p4
        self.parallel = int(self.env.get("HARNESS_AGENT_PARALLEL", "3"))

    # ------------------------------------------------------------------ hooks of run.Run
    def load_choices(self):
        self.choices_path = self.run / "input" / "agent_choices.json"
        if self.choices_path.exists():
            c = json.loads(self.choices_path.read_text())
            c.setdefault("meshes", {})
            return c
        return {"marker": agents.MARK, "units": {}, "left_out": {}, "defect_map": {}, "measure_requests": [], "parts": {}, "meshes": {}, "not_built": {}}

    def save_choices(self):
        self.choices_path.parent.mkdir(parents=True, exist_ok=True)
        self.choices_path.write_text(json.dumps(self.choices, indent=1, ensure_ascii=False, sort_keys=True) + "\n")

    def scope_limits(self, methods):
        return ["whole room, role agents: objects the planner left out of every unit and objects with no library part are not built (listed in the report)",
                "method parts M1-M4 are switched " + "/".join(methods.values()) + " but none has code yet (nothing ran)",
                "meshes (S14, HARNESS_MESH=" + self.env.get("HARNESS_MESH", "off") + ") are one rigid body each: S5 (mesh split) / S6 (sprung joints) are not called by this runner; S4 collider sets only for meshes"]

    def top_units(self):
        return {}                                           # one top-down render of the whole room per round

    def _agent_cost(self, role, step, wall_s, model, tin, tout, tcached):
        p = self.room / "evidence" / "cost.jsonl"
        row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": self._stage, "step": f"agent call {step}", "role": role, "model": model,
               "tokens_in": tin, "tokens_out": tout, "tokens_cached": tcached, "wall_s": round(wall_s, 2), "parallel_wall_s": round(wall_s, 2),
               "sim_s": 0.0, "cpu_s": round(time.process_time(), 2), "note": ""}
        with agents._LOCK, open(p, "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def active_s(self):
        return self.loop["active_s"] + (time.time() - self._t0)

    def save_loop(self):
        d = dict(self.loop, active_s=round(self.active_s(), 1))
        self.loop_file.parent.mkdir(parents=True, exist_ok=True)
        self.loop_file.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")

    def _mem_row(self, stage, role, ans):
        known = set(memory.fact_ids(self.room))
        got = ans.get("mem_used")
        ids = [i for i in got if i in known] if isinstance(got, list) else []
        self.dec(stage, role, "mem_read", fact_ids=ids or "none apply", reason="named by the role agent in its answer (ids not in memory.md dropped)")

    # ------------------------------------------------------------------ shared inputs
    def obj_rows(self, reader, ids=None):
        with track.reading(reader):
            s = self.state()
            rows = []
            for o in s["objects"]:
                if ids is not None and o["id"] not in ids:
                    continue
                pose, size = o.get("pose"), o.get("size")
                ir = o.get("interaction_rank")
                rows.append({"id": o["id"], "label": o["label"], "centre_m": [round(pose[i][3], 2) for i in range(3)] if pose else None,
                             "size_wdh_m": [round(v, 3) for v in size] if size else None, "yaw_deg": _yaw(pose) if pose else None,
                             "rank": ir["v"] if ir else None, "n_frames": len([f for f in o.get("frames") or [] if int(f) not in self.judge_set]), "end_state": o.get("end_state")})
                if reader == "planner":                         # code proposes a leave-out, the planner decides (left_out -> absent_by_rule)
                    why = leave_out_why(o, s["objects"])
                    if why:
                        rows[-1]["leave_out_candidate"] = why
            rels = [{"id": r["id"], "type": r["type"], "host": r["host"], "item": r["item"], "status": r["status"]} for r in s["relations"]]
            order = list(s.get("order") or [])
            skills = s["room"]["switches"]["skills"]
        # the open user-defect rows stay in the state for the judge-side report;
        # they never reach an agent prompt -> no defects in the role inputs
        return rows, rels, [], {"order": order, "skills": skills}

    def raw_objects(self):
        return [o for o in store.load(self.room)["objects"] if o.get("pose") and o.get("size")]

    def plan_map(self, tag, built=None):
        pack_doc = json.loads((self.pack / "pack.json").read_text())
        out = self.room / "evidence" / "views" / f"plan_{tag}.png"
        return views.plan_map(self.raw_objects(), pack_doc["walls"], self.cams, self.walk_frames, out,
                              title=f"plan (top-down) of room state v{store.load(self.room)['room']['version']} - scan frame, metres", built=built)

    def built_table(self):
        from harness.skills.s2_part_mjcf import api as s2
        s = store.load(self.room)
        cov = s2.covered(self.room)
        out = {}
        for o in s["objects"]:
            ch = self.choices["parts"].get(o["id"]) or self.choices["meshes"].get(o["id"])
            if o.get("parts") and ch:
                out[o["id"]] = {"built": ch["part"], "args": ch.get("args", {}), "turn_deg": ch.get("turn_deg", 0), **({"over": ch["over"]} if ch.get("over") else {})}
            elif o["id"] in cov:
                out[o["id"]] = {"built": f"inside the part of {cov[o['id']]}"}
            elif o["id"] in self.choices.get("not_built", {}):
                out[o["id"]] = {"built": None, "why": self.choices["not_built"][o["id"]]}
            elif o["id"] in self.choices.get("left_out", {}):
                out[o["id"]] = {"built": None, "why": "left out by the planner: " + self.choices["left_out"][o["id"]]}
            else:
                out[o["id"]] = {"built": None, "why": "in no unit"}
        return out

    def unit_of(self, oid):
        for u, ids in self.choices["units"].items():
            if oid in ids:
                return u
        return None

    # ------------------------------------------------------------------ P1: planner (mode plan)
    def check_request(self, q, known, new):
        why = []
        key = (q.get("op"), q.get("how"))
        if key not in RULES:
            return [f"measure request op/how {key} is not one of the rules"]
        for f in RULES[key]:
            if q.get(f) in (None, "", []):
                why.append(f"{key}: field '{f}' missing")
        for f in ("object", "host", "grow_away_from"):
            if q.get(f) and q[f] not in known | new:
                why.append(f"{key}: '{q[f]}' is not an object id")
        for i in q.get("objects") or []:
            if i not in known | new:
                why.append(f"{key}: '{i}' is not an object id")
        if q.get("new_id") and q["new_id"] in known:
            why.append(f"new_id '{q['new_id']}' already exists")
        if key == ("add", "on_top") and not (isinstance(q.get("size_m"), list) and len(q["size_m"]) == 3):
            why.append("add / on_top: size_m must be [w, d, h]")
        if key == ("split", "height") and not (isinstance(q.get("low_share"), (int, float)) and 0.1 <= q["low_share"] <= 0.9):
            why.append("split / height: low_share must be a share between 0.1 and 0.9")
        return why

    def proposals(self):
        """S1 add proposals for the planner: residual clusters (residual.json) + large-lane rows no measured box holds
        (unclaimed_large.json, written by large_join; "detector_hint" = the detector's phrase, a hint only)."""
        rows = []
        for name in ("residual.json", "unclaimed_large.json"):
            p = self.room / "evidence" / "measure" / name
            if p.exists():
                rows += json.loads(p.read_text()).get("add_proposals", [])
        objs = [o for o in self.state()["objects"] if o.get("pose") and o.get("size")]
        out = []
        for a in rows:
            if a.get("status") != "proposed":
                continue
            q = a["proposed_box"]
            same = same_thing(mo.pose_of(q["center"], math.radians(float(q.get("yaw_deg") or 0.0))), q["size"], objs)
            out.append({"cluster": a["cluster"], "centre_m": [round(v, 2) for v in q["center"]], "size_m": [round(v, 2) for v in q["size"]],
                        "frames": [f for f in a["frames"] if int(f) not in self.judge_set][:8],
                        **{k: a[k] for k in ("on_surface", "see_through", "part_hint", "detector_hint", "label_hint") if a.get(k)},
                        # reader = planner (same thing as <id>? -> add + left_out of <id> = replace, or refuse) + check_add_answers
                        **({"same_thing_as": same} if same else {})})
        return out

    def large_join(self):
        """Before the P1 planner
        call, large things no measured box holds become add proposals -> evidence/measure/unclaimed_large.json (readers:
        proposals() for the planner P1 / review, measure_ops add / proposal). Two sources, one file:
        (1) stage-1 named boxes not in objects.pkl (the stage-1 dir's unprocessed.json, path from the pack's WHERE.json;
            s1 props.stage1_named: fixture / support / built-box checks);
        (2) with the props lane on (HARNESS_PROPS=on) AND HARNESS_LARGE_DETECTOR=on (default off): the worker's large.json (open-vocabulary detections larger than a
            prop, written before its projection pass; wait cap HARNESS_LARGE_WAIT_S, default 1800 s; s1 props.unclaimed_large).
        A row of (2) whose centre lies in a box of (1) is dropped there (same thing)."""
        import hashlib
        import numpy as np
        from harness.skills.s1_room_measure import props as s1p
        dst = self.room / "evidence" / "measure" / s1p.LARGE_FILE
        if dst.is_file():
            return
        t0, doc = time.time(), {"readers": "planner (add_answers add / refuse per cluster), measure_ops add / proposal", "sources": {}}
        state = self.state()
        pack = json.loads((self.pack / "pack.json").read_text())
        where = self.pack / "WHERE.json"
        s1dir = Path(json.loads(where.read_text()).get("stage1_dir") or "") if where.is_file() else None
        un = s1dir / "unprocessed.json" if s1dir else None
        named = []
        if un is not None and un.is_file():
            cams = json.loads(Path(self.cameras_json).read_text())["cameras"]
            named, sk = s1p.stage1_named(json.loads(un.read_text()).get("items", []), state, cams, pack.get("ceiling_z_stage1"), pack.get("floor_z_stage1"), pack.get("walls"))
            doc["sources"]["stage1_named"] = {"file": str(un), "sha256": hashlib.sha256(un.read_bytes()).hexdigest(), "proposals": len(named), "skipped": sk}
        else:
            doc["sources"]["stage1_named"] = {"file": str(un), "why": "no unprocessed.json in the stage-1 dir of WHERE.json"}
        det = []
        if self.env.get("HARNESS_PROPS", "off") == "on" and self.env.get("HARNESS_LARGE_DETECTOR", "off") == "on":
            # default off (when tried on one room it found nothing that was missing, and P1 waits ~19 min for it)
            src = self.room / "evidence" / "measure" / "props" / "large.json"
            proc, t1 = getattr(self, "_props_proc", None), time.time()
            cap = float(self.env.get("HARNESS_LARGE_WAIT_S", "1800"))
            while not src.is_file() and proc is not None and proc.poll() is None and time.time() - t1 < cap:
                time.sleep(5)
            if src.is_file():
                det, sk = s1p.unclaimed_large(json.loads(src.read_text()), state)
                same = [p_ for p_ in det if any(s1p._box_pts_inside(np.asarray([p_["proposed_box"]["center"]]), q["proposed_box"]["center"], q["proposed_box"]["size"],
                                                                      q["proposed_box"]["yaw_deg"], s1p.BUILT_PAD)[0] for q in named)]
                for p_ in same:
                    sk[p_["cluster"]] = "centre inside a stage-1 named candidate box (same thing)"
                det = [p_ for p_ in det if p_ not in same]
                doc["sources"]["detector_large"] = {"file": str(src), "proposals": len(det), "skipped": sk, "wait_s": round(time.time() - t1, 1)}
            else:
                doc["sources"]["detector_large"] = {"why": f"no large.json after {round(time.time() - t1, 1)} s (worker {'not running' if proc is None else 'rc=' + str(proc.poll())})"}
        doc["add_proposals"] = named + det
        dst.write_text(json.dumps(doc, indent=1) + "\n")
        self.log(f"  large candidates to the planner: {len(named)} stage-1 named + {len(det)} detector ({time.time() - t0:.0f} s; evidence/measure/{s1p.LARGE_FILE})")

    @staticmethod
    def check_add_answers(a, props):
        """Every add proposal of S1 must be answered by the planner: "add" (then one add / proposal measure request
        names the cluster) or "refuse" with what the photos show instead (no proposal is dropped without
        a word). -> [problem text]; the agent call repeats until this is empty (agents.ask check)."""
        why = []
        ans = a.get("add_answers") if isinstance(a.get("add_answers"), dict) else {}
        asked = {q.get("cluster") for q in a.get("measure_requests") or [] if isinstance(q, dict) and q.get("how") == "proposal"}
        for p_ in props:
            c = p_["cluster"]
            r = ans.get(c)
            if not isinstance(r, dict) or r.get("answer") not in ("add", "refuse"):
                why.append(f"add proposal '{c}' has no answer: add_answers['{c}'] = {{\"answer\": \"add\" | \"refuse\", \"why\": ...}}")
            elif r["answer"] == "add" and c not in asked:
                why.append(f"add proposal '{c}' is answered 'add' but no add / proposal measure request names it")
            elif r["answer"] == "refuse" and len(str(r.get("why") or "").strip()) < 10:
                why.append(f"add proposal '{c}' is refused without a reason (what do the photos show at that place?)")
            elif r["answer"] == "refuse" and c in asked:
                why.append(f"add proposal '{c}' is refused AND named by a measure request")
            elif r["answer"] == "add" and p_.get("same_thing_as") and not set(p_["same_thing_as"]) & set(a.get("left_out") or {}):
                why.append(f"add proposal '{c}' overlaps {p_['same_thing_as']} (share > {SAME_SHARE} of the smaller box): the same thing? "
                           f"Either refuse it (the existing object is that thing) or add it AND put the old object in left_out (replace)")
        for c in sorted(set(ans) - {p_["cluster"] for p_ in props}):
            why.append(f"add_answers names '{c}', which is not an add proposal")
        return why

    def plan_choices(self):
        if self.choices.get("planned"):
            return
        self._stage = "P1"
        t0 = time.time()
        if self.arm() == "single":                              # one author for the whole room; no planner call
            ids = [o["id"] for o in self.raw_objects()]
            order = list(self.state().get("order") or ids)
            ids = sorted(ids, key=lambda x: order.index(x) if x in order else len(order))
            self.choices.update(units={"room": ids}, left_out={}, measure_requests=[], planned=True, defect_map={}, add_answers={})
            self.save_choices()
            self._agent_facts["P1"] = [{"text": f"arm single: no planner call; one unit 'room' = all {len(ids)} objects for the one author", "ids": [], "evidence_id": "input/agent_choices.json"}]
            self.log(f"  arm single: one unit 'room' of {len(ids)} objects, no planner call ({time.time() - t0:.0f} s)")
            return
        self.large_join()                                       # S1 large-lane candidates join the add proposals
        rows, rels, defects, _ = self.obj_rows("planner")
        known = {r["id"] for r in rows}
        props = self.proposals()
        vd = self.room / "evidence" / "views"
        imgs = [self.plan_map("p1")] + views.photo_sheets(self.scan, self.rot, self.walk_frames, vd, "walk_photos")
        body = json.dumps({"mode": "plan", "images": "IMAGE 1 = plan map; the others = walk photos, 10 per sheet",
                           "objects": rows, "relation_candidates": rels, "add_proposals": props},
                          ensure_ascii=False, indent=1) + "\n\n" + RULES_TEXT + "\n\n# SHARED MEMORY\n" + (memory.role_input(self.room) or "(empty)")

        def check(a):
            why = []
            if not isinstance(a.get("units"), dict) or not a["units"]:
                return ["units must be a non-empty object"]
            new = {q.get("new_id") for q in a.get("measure_requests") or [] if isinstance(q, dict) and q.get("new_id")}
            seen = set()
            for u, ids in a["units"].items():
                for i in ids:
                    if i not in known | new:
                        why.append(f"unit {u}: '{i}' is not an object id or a new_id of a measure request")
                    if i in seen:
                        why.append(f"'{i}' is in two units")
                    seen.add(i)
            for q in a.get("measure_requests") or []:
                why += self.check_request(q, known, new) if isinstance(q, dict) else ["measure request is not an object"]
                if isinstance(q, dict) and q.get("how") == "proposal" and q.get("cluster") not in {p["cluster"] for p in props}:
                    why.append(f"cluster '{q.get('cluster')}' is not an add proposal")
            miss = sorted(known - seen - set((a.get("left_out") or {})))
            if miss:
                why.append(f"objects in no unit and not in left_out: {miss}")
            why += self.check_add_answers(a, props)
            return why

        a = self.ag.ask("planner", "p1_plan", body, imgs, check)
        self._mem_row("P1", "planner", a)
        reqs = []
        for k, q in enumerate(a.get("measure_requests") or []):
            reqs.append(dict(q, request_id=f"M{k + 1:02d}"))
        units = {u: list(ids) for u, ids in a["units"].items()}
        # reader of add_answers: report() (LOOP_REPORT.md "add proposals") and the review input (refused ones are shown with the reason)
        self.choices["add_answers"] = {c: {"answer": r["answer"], "why": str(r.get("why") or "")[:300]} for c, r in (a.get("add_answers") or {}).items()}
        self.choices.update(units=units, left_out=dict(a.get("left_out") or {}), measure_requests=reqs, planned=True, defect_map={})
        self.save_choices()
        self._agent_facts["P1"] = [{"text": "planner: " + str(t), "ids": [], "evidence_id": "agent_calls/planner/p1_plan/answer.json"} for t in (a.get("memory") or [])[:3]]
        self.log(f"  planner plan: {len(units)} units, {len(reqs)} box requests, {len(self.choices['left_out'])} left out ({time.time() - t0:.0f} s)")

    def p1_facts(self):
        f = super().p1_facts()
        return f[:3] + self._agent_facts.get("P1", []) + f[3:]

    # ------------------------------------------------------------------ P2: builder = a coding agent per object
    # The builder WRITES each object's geometry program itself in
    # a per-object sandbox, looks at its own build next to the photos and may revise; the skills are a library it may
    # import (skills/s2_part_mjcf/program.py Kit), not a closed list. The S14 mesh path is one more answer the builder may give.
    def allowed_frames(self):
        """Frames the agents may see: every camera frame minus the final judge's frames."""
        return views.build_frames(self.cams, self.judge_set)

    def build_ctx(self, oid, turn=0):
        """The `obj` a program receives: the box in the part frame (origin = bottom centre of the box, front = -y after
        turn_deg), the floor height there, and the neighbours (objects of the same unit + objects whose box centre
        lies within one box diagonal of this box's footprint) in the same frame."""
        import math
        import numpy as np
        rows = {o["id"]: o for o in self.raw_objects()}
        o = rows[oid]
        P, size = np.array(o["pose"], float), [float(v) for v in o["size"]]
        yaw = math.atan2(P[1, 0], P[0, 0]) + math.radians(turn)
        org = P[:3, 3] - np.array([0, 0, size[2] / 2])
        c, s_ = math.cos(-yaw), math.sin(-yaw)
        to_local = lambda X: [round(c * (X[0] - org[0]) - s_ * (X[1] - org[1]), 4), round(s_ * (X[0] - org[0]) + c * (X[1] - org[1]), 4), round(X[2] - org[2], 4)]   # noqa: E731
        sz = [size[1], size[0], size[2]] if int(turn) in (90, 270) else list(size)
        shell = json.loads((self.room / "source" / "shell.json").read_text()) if (self.room / "source" / "shell.json").is_file() else {}
        floor = (shell.get("floor") or {}).get("z")
        unit = set(self.choices["units"].get(self.unit_of(oid) or "", []))
        diag = float(np.linalg.norm(size[:2]))
        nb = []
        for j, q in rows.items():
            if j == oid:
                continue
            Q = np.array(q["pose"], float)
            if j in unit or float(np.linalg.norm(Q[:2, 3] - P[:2, 3])) <= diag:
                qs = [float(v) for v in q["size"]]
                nb.append({"id": j, "label": q["label"], "center": to_local(Q[:3, 3]), "size": [round(v, 3) for v in qs],
                           "yaw_deg": round((math.degrees(math.atan2(Q[1, 0], Q[0, 0]) - math.degrees(yaw)) + 180) % 360 - 180, 1)})
        return {"id": oid, "label": o["label"], "size": [round(v, 4) for v in sz], "turn_deg": int(turn),
                "floor_z": round(float(floor) - float(org[2]), 4) if floor is not None else None, "neighbours": nb,
                "box_scan": {"pose": [[round(float(x), 5) for x in r] for r in o["pose"]], "size": [round(v, 4) for v in size]}}

    def sandbox(self, oid):
        """<run>/sandbox/<oid>/: the builder's working folder. program/ = the object's program (a rework starts from the
        one in the room's source); photos.png = crops of the allowed frames (the object and its neighbours outlined);
        try_build.sh = the same code check + review render the harness runs (views.selfcheck); KIT.md = the program
        contract and kit (program.py docstring)."""
        import os
        import shutil
        import sys
        from harness.skills.s2_part_mjcf import api as s2
        sb = self.run / "sandbox" / oid
        (sb / "program").mkdir(parents=True, exist_ok=True)
        cur = program_start(self.room, oid)
        if cur is not None and not (sb / "program" / "program.py").exists():
            shutil.copytree(cur, sb / "program", dirs_exist_ok=True)
        prog = s2._program()
        (sb / "KIT.md").write_text("# Program contract and kit (harness/skills/s2_part_mjcf/program.py)\n\n" + (prog.__doc__ or "")
                                   + "\n\nLibrary parts usable through kit.library(name, **args) (name -> arguments with defaults):\n"
                                   + json.dumps({p: s2.part_signature(p) for p in s2.part_names() if p != prog.PART_NAME}, default=str)
                                   + "\n\nphys classes (MATERIALS: density kg/m^3, ..., friction) usable as phys=...:\n" + json.dumps(_materials(), default=str) + "\n")
        objs = {o["id"]: o for o in self.raw_objects()}
        ctx = self.build_ctx(oid)
        show = [objs[oid]] + [objs[n["id"]] for n in ctx["neighbours"] if n["id"] in objs][:5]
        sh = views.unit_sheet(oid, show, self.cams, self.rot, self.scan, sb / "photos.png", among=self.allowed_frames())
        root = Path(__file__).resolve().parents[2]
        (sb / "try_build.sh").write_text("#!/bin/bash\n# code check + review render of program/ (the harness runs the same check on your answer)\n"
                                         f"cd {sb} && MUJOCO_GL=egl PYTHONPATH={root} PYTHONDONTWRITEBYTECODE=1 {sys.executable} -m harness.orchestrate.views selfcheck {sb / 'selfcheck_req.json'}\n")
        os.chmod(sb / "try_build.sh", 0o755)
        return sb, (sh["path"] if sh else None), (sh["frames"] if sh else [])

    def review_view(self, sb, oid):
        """What a check request inside the builder's sandbox may name =
        a sandbox-local scan view (views.scan_view: <sb>/scan_view/<oid>/) of the allowed frames the review sheet uses
        for this object (views.best_frames, k = views.REVIEW_PHOTOS), never the scan's cameras.json (scan folder path,
        every frame incl. the judge's) nor the full allowed list (its gaps are the judge's frames).
        -> {"cameras_json", "allowed"} for views.selfcheck."""
        o = {r["id"]: r for r in self.raw_objects()}[oid]
        frames = views.best_frames([o], self.cams, self.rot, k=views.REVIEW_PHOTOS, among=self.allowed_frames())
        cj = views.scan_view(self.cameras_json, frames, Path(sb) / "scan_view" / oid)
        return {"cameras_json": str(cj), "allowed": [int(f) for f in frames]}

    def selfcheck(self, oid, sb, turn, tag):
        """Run views.selfcheck on sandbox/program in a child process (own time limit). -> report dict."""
        import subprocess
        import sys
        objs = {o["id"]: o for o in self.raw_objects()}
        o = objs[oid]
        ctx = self.build_ctx(oid, turn)
        from harness.kinds import candidates as K
        row = K.detail_budget(self.state()).get(oid) or K.DETAIL["mid"]
        out = sb / "check" / tag
        req = {"obj": {"id": oid, "label": o["label"], "pose": o["pose"], "size": o["size"]}, "folder": str(sb / "program"), "turn_deg": int(turn),
               "out": str(out), "ctx": ctx, "budget": {k: row[k] for k in ("cloth_spacing_m", "volume_spacing_m", "flex_verts_max")},
               "room_dir": str(self.room), **self.review_view(sb, oid),
               "neighbours": [n["id"] for n in ctx["neighbours"]]}
        (sb / "selfcheck_req.json").write_text(json.dumps(dict(req, out=str(sb / "check" / "mine")), indent=1) + "\n")
        rq = out.with_suffix(".req.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        rq.write_text(json.dumps(req, indent=1) + "\n")
        root = Path(__file__).resolve().parents[2]
        import os
        env = dict(os.environ, MUJOCO_GL="egl", PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        try:
            with open(out.with_suffix(".log"), "w") as f:
                subprocess.run([sys.executable, "-m", "harness.orchestrate.views", "selfcheck", str(rq)], env=env, stdout=f, stderr=subprocess.STDOUT,
                               timeout=float(self.env.get("HARNESS_PROGRAM_TIMEOUT_S", "300")), cwd=str(sb))
        except subprocess.TimeoutExpired:
            return {"ok": False, "refused": f"the program's check ran longer than HARNESS_PROGRAM_TIMEOUT_S={self.env.get('HARNESS_PROGRAM_TIMEOUT_S', '300')} s"}
        f = out / "check.json"
        return json.loads(f.read_text()) if f.exists() else {"ok": False, "refused": f"no check report: see {out.with_suffix('.log')}"}

    def _write_inline(self, sb, a):
        """An answer may carry the program text inline ("program_source"; the mock answers do): written to program/program.py."""
        if isinstance(a.get("program_source"), str) and a["program_source"].strip():
            (sb / "program").mkdir(parents=True, exist_ok=True)
            (sb / "program" / "program.py").write_text(a["program_source"])

    def check_build(self, oid, a, sb, taken, store_to):
        why = []
        res = a.get("result")
        if res not in ("program", "mesh", "not_built"):
            return ["'result' must be program | mesh | not_built"]
        if res == "not_built":
            return [] if len(str(a.get("reason") or "").strip()) >= 10 else ["not_built needs a 'reason' (what stops you from writing its program)"]
        if res == "mesh":
            if self.env.get("HARNESS_MESH", "off") != "on":
                return ["mesh generation is off in this run: write a program"]
            fr = [f for f in (a.get("mesh_frames") or []) if isinstance(f, int) and f in set(self.allowed_frames())]
            return [] if 1 <= len(fr) <= 6 and len(fr) == len(a.get("mesh_frames") or []) else ["mesh_frames = 2-5 frame numbers of photos.png (allowed frames only)"]
        if int(a.get("turn_deg", 0)) not in (0, 90, 180, 270):
            why.append("turn_deg must be 0 | 90 | 180 | 270")
        unit = set(self.choices["units"].get(self.unit_of(oid) or "", []))
        for j in a.get("covers") or []:
            if j == oid or j not in unit:
                why.append(f"covers: '{j}' is not another object of this unit")
            elif j in taken:
                why.append(f"covers: '{j}' already has its own build ({taken[j]})")
        if not (sb / "program" / "program.py").is_file():
            return why + [f"no program: write {sb / 'program' / 'program.py'} (def build(kit, obj) -> kit.Part)"]
        if why:
            return why
        rep = self.selfcheck(oid, sb, int(a.get("turn_deg", 0)), f"{a.get('_tag', 'try')}")
        store_to["check"] = rep
        if not rep.get("ok"):
            return ["code check refused the program: " + str(rep.get("refused"))[:600] + ("\n" + rep["traceback"][-1200:] if rep.get("traceback") else "")]
        return []

    def builder_input(self, oid, mode, sb, frames, note=None):
        rows, rels, _, meta = self.obj_rows("builder")
        if meta["skills"] != "on":
            raise RuntimeError("HARNESS_SKILLS=off: the builder gets no skills")
        ctx = self.build_ctx(oid)
        ids = {oid} | {n["id"] for n in ctx["neighbours"]}
        doc = {"mode": mode, "object": next(r for r in rows if r["id"] == oid), "program_obj": ctx,
               "neighbours_now": {i: self.built_table().get(i) for i in sorted(ids - {oid})},
               "relations": [r for r in rels if r["host"] in ids or r["item"] in ids],
               "unit": self.unit_of(oid), "unit_objects": self.choices["units"].get(self.unit_of(oid) or "", []),
               "sandbox": str(sb), "photos": "photos.png = crops of frames " + str(frames) + " (coloured box = the MEASURED box; it can be loose)",
               "python": "run ./try_build.sh after writing program/program.py: it prints the code check and writes check/mine/review.png (your build next to the photos)"}
        if note:
            doc["fix_note"] = note
        return json.dumps(doc, ensure_ascii=False, indent=1) + "\n\n# SHARED MEMORY\n" + (memory.role_input(self.room) or "(empty)")

    def build_object(self, oid, mode, tag, taken, note=None, extra_images=()):
        """One object: the coding session (+ one repair when the code check refuses it), then up to
        HARNESS_BUILDER_REVIEWS looks at the build next to the photos (each may revise). -> answer row for choices."""
        import shutil
        sb, sheet, frames = self.sandbox(oid)
        imgs = [sheet] + list(extra_images)
        body = self.builder_input(oid, mode, sb, frames, note)
        box = {}

        def chk(a):
            a["_tag"] = tag
            return self.check_build(oid, a, sb, taken, box)
        tmo = float(self.env.get("HARNESS_BUILDER_TIMEOUT_S", self.env.get("HARNESS_AGENT_TIMEOUT_S", "900")))
        sbx = self.env.get("HARNESS_BUILDER_SANDBOX", "danger-full-access")
        try:
            a = self.ag.ask("builder", tag, body, imgs, chk, cwd=sb, sandbox=sbx, timeout=tmo, before_check=lambda x: self._write_inline(sb, x))
        except agents.AgentRefused as e:
            return {"result": "not_built", "reason": f"builder answer refused twice by the code check: {str(e)[:300]}"}
        self._mem_row("P2" if mode == "build" else "P5", "builder", a)
        if a["result"] != "program":
            return a
        rep = box.get("check") or self.selfcheck(oid, sb, int(a.get("turn_deg", 0)), "accepted")
        looks = int(self.env.get("HARNESS_BUILDER_REVIEWS", "1"))
        for k in range(looks):
            rv = (rep.get("review") or {}).get("path")
            if not rv:
                break
            keep = sb / f"accepted_{k}"
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(sb / "program", keep)
            lbody = (json.dumps({"mode": "look", "object": oid, "code_check": {x: rep.get(x) for x in ("size_vs_box", "joint_sweep", "summary", "notes")},
                                 "images": "IMAGE 1 = your build next to the photos (photo | render at the same camera; close-up, side, top-down); IMAGE 2 = photos.png"},
                                ensure_ascii=False, indent=1))
            box.clear()
            try:
                b = self.ag.ask("builder", f"{tag}_look{k + 1}", lbody, [rv, sheet], lambda x: ([] if x.get("verdict") == "keep" else
                                (["verdict must be keep | revised"] if x.get("verdict") != "revised" else chk(dict(x, result="program", turn_deg=x.get("turn_deg", a.get("turn_deg", 0)),
                                                                                                               covers=x.get("covers", a.get("covers"))))) ),
                                cwd=sb, sandbox=sbx, timeout=tmo, before_check=lambda x: self._write_inline(sb, x))
            except agents.AgentRefused as e:
                shutil.rmtree(sb / "program")
                shutil.copytree(keep, sb / "program")             # a revision the code refused twice: the accepted build stays
                a.setdefault("looks", []).append({"look": k + 1, "verdict": "revision refused, kept the accepted build", "why": str(e)[:300]})
                break
            a.setdefault("looks", []).append({"look": k + 1, "verdict": b.get("verdict"), "what_differs": str(b.get("what_differs", ""))[:400]})
            if b.get("verdict") == "keep":
                break
            a.update({x: b[x] for x in ("turn_deg", "covers", "why", "memory") if b.get(x) is not None})
            rep = box.get("check") or rep
        dst, md5 = stage_program(self.room, oid, sb / "program")        # the room's folder changes with its fragment (run.commit_program)
        from harness.skills.s2_part_mjcf import program as prog
        a["_row"] = {"part": prog.PART_NAME, "args": {"dir": dst, "md5": md5, "oid": oid, "obj": self.build_ctx(oid, int(a.get("turn_deg", 0)))},
                     "turn_deg": int(a.get("turn_deg", 0)), **({"covers": list(a["covers"])} if a.get("covers") else {}),
                     "frames": [f for f in (a.get("frames") or []) if isinstance(f, int)], "why": str(a.get("why", ""))[:600],
                     **({"memory": str(a["memory"])[:250]} if a.get("memory") else {}), "looks": a.get("looks", []),
                     "check": {x: rep.get(x) for x in ("size_vs_box", "joint_sweep")}}
        return a

    def take(self, oid, a):
        """An answer -> choices (parts | meshes | not_built); covered objects get 'built by <host>'."""
        for d in ("parts", "meshes", "not_built"):
            self.choices[d].pop(oid, None)
        if a["result"] == "program":
            self.choices["parts"][oid] = a["_row"]
            for j in a["_row"].get("covers", []):
                for d in ("parts", "meshes"):
                    self.choices[d].pop(j, None)
                self.choices["not_built"][j] = f"built by {oid} (its program draws it)"
        elif a["result"] == "mesh":
            self.choices["meshes"][oid] = {"part": "mesh", "args": {}, "turn_deg": int(a.get("turn_deg", 0)) if int(a.get("turn_deg", 0)) in (0, 180) else 0,
                                           "frames": list(a.get("mesh_frames") or []), "why": str(a.get("why", ""))}
        else:
            self.choices["not_built"][oid] = str(a.get("reason") or "not built")

    def unbuilt(self):
        """{object id: why} of the unit objects that are NOT in the room: no program / part, no mesh, not drawn by a
        host's program (s2.covered). Reader: p5_round (a P2 rework request is filed by code for each)."""
        from harness.skills.s2_part_mjcf import api as s2
        cov = s2.covered(self.room)
        out = {}
        for o in self.state()["objects"]:
            if o.get("parts") or o["id"] in cov or not self.unit_of(o["id"]):
                continue
            out[o["id"]] = str(self.choices.get("not_built", {}).get(o["id"], "no build"))
        return out

    def _run_units_perobject(self, todo, mode, tag_of, note_of=None, images_of=None):
        """todo = {unit: [ids in state order]} -> {id: answer}. Units in parallel (HARNESS_AGENT_PARALLEL), the
        objects of one unit one after the other (a host first: its program may draw a neighbour, 'covers')."""
        taken_all = {}

        def unit_job(item):
            u, ids = item
            got, taken = {}, {}
            for oid in ids:
                if oid in taken.get("_covered", set()):
                    continue
                a = self.build_object(oid, mode, tag_of(oid), {k: v for k, v in taken.items() if k != "_covered"},
                                      (note_of or (lambda _x: None))(oid), (images_of or (lambda _x: ()))(oid))
                got[oid] = a
                taken[oid] = a["result"]
                if a["result"] == "program":
                    taken.setdefault("_covered", set()).update(a["_row"].get("covers", []))
            return got
        with cf.ThreadPoolExecutor(max_workers=max(1, self.parallel)) as ex:
            for got in ex.map(unit_job, sorted(todo.items())):
                taken_all.update(got)
        return taken_all

    # ------------------------------------------------------------------ builder grain: HARNESS_ARM
    # The same harness (state, P1 measure, P3 physics,
    # P4 look, P5 walk rounds, judge after the run) with a different BUILDER grain. Readers: run_units (P2 build + P5 rework),
    # plan_choices / review (arm single only).
    #   perobject (default): one coding session per object.
    #   unit   : one coding session per planner unit writes ONE program for all objects of the unit (dispatch on obj["id"]),
    #          seeing the unit's photos and neighbours.
    #   single : one coding agent authors the whole room's program (one unit "room" = every object; planner role merged:
    #          no planner call at P1 / P5; every round the author gets the top-down render, the plan map, every in-loop walk pair
    #          sheet and the physics tester's readings and edits the room program).
    def arm(self):
        a = self.env.get("HARNESS_ARM", "perobject")
        if a not in ("perobject", "unit", "single"):
            raise RuntimeError(f"HARNESS_ARM={a}: not perobject | unit | single")
        return a

    def run_units(self, todo, mode, tag_of, note_of=None, images_of=None):
        """todo = {unit: [ids]} -> {id: answer}; the builder grain is HARNESS_ARM (perobject | unit | single)."""
        if self.arm() == "perobject":
            return self._run_units_perobject(todo, mode, tag_of, note_of, images_of)
        out = {}
        with cf.ThreadPoolExecutor(max_workers=max(1, self.parallel)) as ex:
            for got in ex.map(lambda it: self.build_group(it[0], it[1], mode, tag_of, note_of, images_of), sorted(todo.items())):
                out.update(got)
        return out

    def _kit_text(self):
        from harness.skills.s2_part_mjcf import api as s2
        prog = s2._program()
        return ("# Program contract and kit (harness/skills/s2_part_mjcf/program.py)\n\n" + (prog.__doc__ or "")
                + "\n\nLibrary parts usable through kit.library(name, **args) (name -> arguments with defaults):\n"
                + json.dumps({p: s2.part_signature(p) for p in s2.part_names() if p != prog.PART_NAME}, default=str)
                + "\n\nphys classes (MATERIALS: density kg/m^3, ..., friction) usable as phys=...:\n" + json.dumps(_materials(), default=str) + "\n")

    def _check_req(self, oid, folder, turn, out):
        from harness.kinds import candidates as K
        objs = {o["id"]: o for o in self.raw_objects()}
        o = objs[oid]
        ctx = self.build_ctx(oid, turn)
        row = K.detail_budget(self.state()).get(oid) or K.DETAIL["mid"]
        return {"obj": {"id": oid, "label": o["label"], "pose": o["pose"], "size": o["size"]}, "folder": str(folder), "turn_deg": int(turn),
                "out": str(out), "ctx": ctx, "budget": {k: row[k] for k in ("cloth_spacing_m", "volume_spacing_m", "flex_verts_max")},
                "room_dir": str(self.room), **self.review_view(Path(folder).parent, oid),
                "neighbours": [n["id"] for n in ctx["neighbours"]]}

    def _group_check(self, oid, sb, turn, tag):
        """views.selfcheck of object oid with the group's shared program folder (own child process, own time limit)."""
        import os
        import subprocess
        import sys
        out = sb / "check" / oid / tag
        out.parent.mkdir(parents=True, exist_ok=True)
        rq = out.with_suffix(".req.json")
        rq.write_text(json.dumps(self._check_req(oid, sb / "program", turn, out), indent=1) + "\n")
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, MUJOCO_GL="egl", PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        try:
            with open(out.with_suffix(".log"), "w") as f:
                subprocess.run([sys.executable, "-m", "harness.orchestrate.views", "selfcheck", str(rq)], env=env, stdout=f, stderr=subprocess.STDOUT,
                               timeout=float(self.env.get("HARNESS_PROGRAM_TIMEOUT_S", "300")), cwd=str(sb))
        except subprocess.TimeoutExpired:
            return {"ok": False, "refused": f"the program's check ran longer than HARNESS_PROGRAM_TIMEOUT_S={self.env.get('HARNESS_PROGRAM_TIMEOUT_S', '300')} s"}
        f = out / "check.json"
        return json.loads(f.read_text()) if f.exists() else {"ok": False, "refused": f"no check report: see {out.with_suffix('.log')}"}

    def group_sandbox(self, u, ids):
        """<run>/sandbox/_group_<u>/: program/ = ONE program for every object of the group (build(kit, obj) dispatches on
        obj["id"]); photos.png = overview crops of the group; photos/<id>.png = crops of each object and its neighbours;
        req/<id>_t<turn>.json + try_build.sh <id> [turn] = the harness's code check + review render of one object."""
        import os
        import re
        import shutil
        import sys
        sb = self.run / "sandbox" / ("_group_" + re.sub(r"[^A-Za-z0-9]+", "_", u).strip("_"))
        (sb / "program").mkdir(parents=True, exist_ok=True)
        if not (sb / "program" / "program.py").exists():
            for i in ids:
                cur = program_start(self.room, i)
                if cur is not None:
                    shutil.copytree(cur, sb / "program", dirs_exist_ok=True)
                    break
        (sb / "KIT.md").write_text(self._kit_text())
        objs = {o["id"]: o for o in self.raw_objects()}
        allowed = self.allowed_frames()
        (sb / "photos").mkdir(exist_ok=True)
        frames = {}
        for i in ids:
            if i not in objs:
                continue
            ctx = self.build_ctx(i)
            sh = views.unit_sheet(i, [objs[i]] + [objs[n["id"]] for n in ctx["neighbours"] if n["id"] in objs][:5], self.cams, self.rot, self.scan,
                                  sb / "photos" / f"{i}.png", among=allowed)
            frames[i] = sh["frames"] if sh else []
            (sb / "req").mkdir(exist_ok=True)
            for turn in (0, 90, 180, 270):
                (sb / "req" / f"{i}_t{turn}.json").write_text(json.dumps(self._check_req(i, sb / "program", turn, sb / "check" / i / "mine"), indent=1) + "\n")
        ov = views.unit_sheet(u, [objs[i] for i in ids if i in objs], self.cams, self.rot, self.scan, sb / "photos.png",
                              k=9 if len(ids) > 12 else 6, among=allowed)
        root = Path(__file__).resolve().parents[2]
        (sb / "try_build.sh").write_text("#!/bin/bash\n# code check + review render of ONE object of program/ (the harness runs the same check on your answer)\n"
                                         "# usage: ./try_build.sh <object id> [turn_deg 0|90|180|270]  -> check/<id>/mine/check.json + review.png\n"
                                         f"ID=${{1:?usage: ./try_build.sh <object id> [turn_deg]}}; T=${{2:-0}}\n"
                                         f"cd {sb} && MUJOCO_GL=egl PYTHONPATH={root} PYTHONDONTWRITEBYTECODE=1 {sys.executable} -m harness.orchestrate.views selfcheck {sb}/req/${{ID}}_t${{T}}.json\n")
        os.chmod(sb / "try_build.sh", 0o755)
        return sb, (ov["path"] if ov else None), frames

    def build_group(self, u, ids, mode, tag_of, note_of=None, images_of=None):
        """ONE coding session writes the shared program of the objects `ids` of group u (arm unit / single), code checks every
        object (+ one repair), up to HARNESS_BUILDER_REVIEWS looks at the review sheets; -> {id: answer row} like build_object."""
        import re
        import shutil
        gtag = tag_of(ids[0]).replace(ids[0], "group_" + re.sub(r"[^A-Za-z0-9]+", "_", u).strip("_"))
        sb, overview, frames = self.group_sandbox(u, ids)
        rows, rels, _, meta = self.obj_rows("builder")
        if meta["skills"] != "on":
            raise RuntimeError("HARNESS_SKILLS=off: the builder gets no skills")
        unit_all = [i for i in self.choices["units"].get(u, ids)]
        others = [i for i in unit_all if i not in ids]
        near = set()
        ctxs = {}
        for i in ids:
            ctxs[i] = self.build_ctx(i)
            near |= {n["id"] for n in ctxs[i]["neighbours"]}
        rowmap = {r["id"]: r for r in rows}
        (sb / "program_obj.json").write_text(json.dumps(ctxs, indent=1) + "\n")
        doc = {"mode": mode, "group": u, "arm": self.arm(), "objects_to_write": ids,
               "objects": [rowmap[i] for i in ids if i in rowmap],
               "program_obj (short; the full obj of each id incl. neighbour boxes in its frame = program_obj.json in your folder, and obj['neighbours'] at run time)":
                   {i: {"size": c["size"], "turn_deg": c["turn_deg"], "floor_z": c["floor_z"], "box_scan": c["box_scan"], "neighbours": [n["id"] for n in c["neighbours"]]} for i, c in ctxs.items()},
               "already_in_the_program (keep them working; not asked now)": others,
               "neighbours_now": {i: self.built_table().get(i) for i in sorted(near - set(ids))},
               "relations": [r for r in rels if r["host"] in set(ids) | near or r["item"] in set(ids) | near],
               "sandbox": str(sb), "photos": {"photos.png": "overview crops of the group (coloured box = the MEASURED box; it can be loose)",
                                              "photos/<id>.png": {i: frames.get(i) for i in ids}},
               "python": "run ./try_build.sh <id> [turn_deg] after writing program/program.py: it prints the code check of that object and writes check/<id>/mine/review.png (its build next to the photos)"}
        if note_of:
            notes = {i: note_of(i) for i in ids}
            notes = {i: n for i, n in notes.items() if n}
            if notes:                                           # fields equal for every object are written once (arm single: one whole-room note)
                vals = list(notes.values())
                same = {k: v for k, v in vals[0].items() if all(isinstance(n, dict) and n.get(k) == v for n in vals)} if len(vals) > 1 and isinstance(vals[0], dict) else {}
                if same:
                    doc["fix_note (the same for every object)"] = same
                    notes = {i: {k: v for k, v in n.items() if k not in same} for i, n in notes.items()}
                doc["fix_notes"] = notes
        if self.arm() == "single" and mode == "build":
            doc["add_proposals (clusters the scan saw that are no listed object; you may draw one inside the program of the object it stands on / beside)"] = self.proposals()
        body = json.dumps(doc, ensure_ascii=False, indent=1, default=str) + "\n\n# SHARED MEMORY\n" + (memory.role_input(self.room) or "(empty)")
        imgs = [overview] if overview else []
        if mode != "build" and self.arm() == "single" and getattr(self, "_room_look", None):
            imgs += list(self._room_look)
        elif images_of:
            for i in ids:
                imgs += [x for x in images_of(i) if x not in imgs]
        imgs = [x for x in imgs if x][:14]
        reps = {}
        nchk = int(self.env.get("HARNESS_GROUP_CHECK_PARALLEL", "2"))

        def chk(a, tag):
            ob = a.get("objects")
            if not isinstance(ob, dict):
                return ['"objects" must map each object id of objects_to_write to {"result": "program" | "not_built", ...}']
            why = [f"objects: no entry for '{i}'" for i in ids if i not in ob]
            covered = set()
            for i, x in ob.items():
                if i not in ids or not isinstance(x, dict):
                    why.append(f"objects: '{i}' is not an object of objects_to_write (or its entry is not an object)")
                    continue
                if x.get("result") not in ("program", "not_built", "covered"):
                    why.append(f"{i}: result must be program | not_built | covered")
                if x.get("result") == "not_built" and len(str(x.get("reason") or "").strip()) < 10:
                    why.append(f"{i}: not_built needs a 'reason'")
                if int(x.get("turn_deg", 0) or 0) not in (0, 90, 180, 270):
                    why.append(f"{i}: turn_deg must be 0 | 90 | 180 | 270")
                for j in x.get("covers") or []:
                    if j not in unit_all or j == i:
                        why.append(f"{i} covers '{j}': not another object of this group")
                    covered.add(j)
            for i, x in ob.items():
                if isinstance(x, dict) and x.get("result") == "covered" and i not in covered:
                    why.append(f"{i}: 'covered' but no program lists it in 'covers'")
            if not (sb / "program" / "program.py").is_file():
                return why + [f"no program: write {sb / 'program' / 'program.py'} (def build(kit, obj) -> kit.Part, dispatch on obj['id'])"]
            if why:
                return why
            todo = [i for i in ids if ob[i].get("result") == "program"]
            reps.clear()
            with cf.ThreadPoolExecutor(max_workers=max(1, nchk)) as ex:
                for i, rep in zip(todo, ex.map(lambda i: self._group_check(i, sb, int(ob[i].get("turn_deg", 0) or 0), tag), todo)):
                    reps[i] = rep
            return [f"code check refused the program for {i}: " + str(r.get("refused"))[:400] + ("\n" + r["traceback"][-800:] if r.get("traceback") else "")
                    for i, r in reps.items() if not r.get("ok")]
        tmo = float(self.env.get("HARNESS_GROUP_TIMEOUT_S", self.env.get("HARNESS_BUILDER_TIMEOUT_S", "1800")))
        sbx = self.env.get("HARNESS_BUILDER_SANDBOX", "danger-full-access")
        refused_note = None
        try:
            a = self.ag.ask("group_builder", gtag, body, imgs, lambda x: chk(x, "try"), cwd=sb, sandbox=sbx, timeout=tmo,
                            before_check=lambda x: self._write_inline(sb, x))
        except agents.AgentRefused as e:
            # the objects whose check passed in the last try stay built; the others are not built with the code's reason
            rf = self.room / "evidence" / "agent_calls" / "group_builder" / gtag / "refused.json"
            last = (json.loads(rf.read_text()).get("last_answer") if rf.exists() else None) or {}
            ob = last.get("objects") if isinstance(last.get("objects"), dict) else {}
            if not reps and ob and (sb / "program" / "program.py").is_file():
                chk(last, "after_refusal")
            a = dict(last, objects={i: (dict(ob.get(i) or {}, result="program") if reps.get(i, {}).get("ok") else
                                        {"result": "not_built", "reason": f"group answer refused twice; this object's check: {str(reps.get(i, {}).get('refused') or e)[:300]}"})
                                    for i in ids})
            refused_note = str(e)[:300]
        self._mem_row("P2" if mode == "build" else "P5", "builder", a)
        ob = a["objects"]
        looks_log = []
        looks = int(self.env.get("HARNESS_BUILDER_REVIEWS", "1"))
        for k in range(looks):
            rvs = [(reps.get(i) or {}).get("review", {}).get("path") for i in ids if ob.get(i, {}).get("result") == "program"]
            rvs = [x for x in rvs if x][:8]
            if not rvs:
                break
            keep = sb / f"accepted_{k}"
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(sb / "program", keep)
            kept_reps = dict(reps)
            lbody = json.dumps({"mode": "look", "group": u, "objects": [i for i in ids if ob.get(i, {}).get("result") == "program"],
                                "code_check": {i: {x: (reps.get(i) or {}).get(x) for x in ("size_vs_box", "joint_sweep", "notes")} for i in reps},
                                "images": "IMAGE 1 = photos.png (overview); the others = review sheets of the first 8 built objects (photo | render at the same camera; close-up, side, top-down); "
                                          "every object's sheet is check/<id>/<tag>/review.png in your folder"}, ensure_ascii=False, indent=1, default=str)
            try:
                b = self.ag.ask("group_builder", f"{gtag}_look{k + 1}", lbody, ([overview] if overview else []) + rvs,
                                lambda x: ([] if x.get("verdict") == "keep" else (["verdict must be keep | revised"] if x.get("verdict") != "revised" else
                                           chk(dict(x, objects={i: dict(ob.get(i) or {}, **((x.get("objects") or {}).get(i) or {})) for i in ids}), f"look{k + 1}"))),
                                cwd=sb, sandbox=sbx, timeout=tmo, before_check=lambda x: self._write_inline(sb, x))
            except agents.AgentRefused as e:
                shutil.rmtree(sb / "program")
                shutil.copytree(keep, sb / "program")
                reps.clear()
                reps.update(kept_reps)
                looks_log.append({"look": k + 1, "verdict": "revision refused, kept the accepted build", "why": str(e)[:300]})
                break
            looks_log.append({"look": k + 1, "verdict": b.get("verdict"), "what_differs": str(b.get("what_differs", ""))[:400]})
            if b.get("verdict") == "keep":
                break
            ob = {i: dict(ob.get(i) or {}, **((b.get("objects") or {}).get(i) or {})) for i in ids}
        from harness.skills.s2_part_mjcf import program as prog
        out = {}
        for i in ids:
            x = ob.get(i) or {}
            if x.get("result") == "covered":
                continue
            if x.get("result") != "program":
                out[i] = {"result": "not_built", "reason": str(x.get("reason") or refused_note or "not built")}
                continue
            dst, md5 = stage_program(self.room, i, sb / "program")      # the room's folder changes with its fragment (run.commit_program)
            turn = int(x.get("turn_deg", 0) or 0)
            rep = reps.get(i) or {}
            row = {"part": prog.PART_NAME, "args": {"dir": dst, "md5": md5, "oid": i, "obj": self.build_ctx(i, turn)},
                   "turn_deg": turn, **({"covers": list(x["covers"])} if x.get("covers") else {}),
                   "frames": [f for f in (x.get("frames") or a.get("frames") or []) if isinstance(f, int)], "why": str(x.get("why") or a.get("why") or "")[:600],
                   **({"memory": str(a["memory"])[:250]} if a.get("memory") else {}), "looks": looks_log, "group": u,
                   "check": {k2: rep.get(k2) for k2 in ("size_vs_box", "joint_sweep")}}
            out[i] = {"result": "program", "_row": row, "turn_deg": turn, "looks": looks_log, "group": u}
        return out

    def part_choices(self, round_no):
        if round_no != 1:
            return
        self._stage = "P2"
        t0 = time.time()
        ids_now = {o["id"] for o in store.load(self.room)["objects"]}
        for q in self.choices["measure_requests"]:              # a new object the planner forgot to put in a unit joins its host's unit
            n = q.get("new_id")
            if n and n in ids_now and not self.unit_of(n):
                u = self.unit_of(q.get("host") or q.get("object") or q.get("grow_away_from") or "")
                if u:
                    self.choices["units"][u].append(n)
        for u in self.choices["units"]:                         # ids a refused request never made are dropped from the unit
            self.choices["units"][u] = [i for i in self.choices["units"][u] if i in ids_now]
        order = list(self.state().get("order") or sorted(ids_now))
        todo = {}
        for u, ids in sorted(self.choices["units"].items()):
            want = [i for i in sorted(ids, key=lambda x: order.index(x) if x in order else len(order))
                    if i not in self.choices["parts"] and i not in self.choices["not_built"] and i not in self.choices["meshes"]]
            if want:
                todo[u] = want
        ans = self.run_units(todo, "build", lambda oid: f"p2_build_{oid}")
        for oid in sorted(ans):
            self.take(oid, ans[oid])
        self.save_choices()
        self.props_add()
        self.make_meshes(sorted(self.choices["meshes"]), 1, "P2")
        (self.room / "evidence" / "build").mkdir(parents=True, exist_ok=True)
        (self.room / "evidence" / "build" / "p2_builder_sessions.json").write_text(json.dumps(
            {oid: {"result": a["result"], "looks": a.get("looks", []), "check": (a.get("_row") or {}).get("check"), "reason": a.get("reason")} for oid, a in sorted(ans.items())},
            indent=1, default=str) + "\n")
        self.cost("P2", f"builder agent: {len(ans)} object sessions (units parallel {self.parallel}) + code checks + looks", "builder", time.time() - t0)
        self.log(f"  builder: {len(self.choices['parts'])} programs, {len(self.choices['meshes'])} meshes, {len(self.choices['not_built'])} not built ({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------ P2: generated meshes (S14) for objects with no fitting part
    def _worker(self, req_path, doc, scope=None, extra_env=None):
        """One S14 worker call (pipeline python, base src on PYTHONPATH). -> result dict."""
        import os
        import subprocess
        from harness.skills import s14_mesh_asset
        req_path.parent.mkdir(parents=True, exist_ok=True)
        req_path.write_text(json.dumps(doc, indent=1) + "\n")
        snap = base.base_src().parent
        trellis = base.setting(self.env, "TRELLIS_ROOT", default=str(snap / "TRELLIS.2"))
        env = dict(os.environ, PYTHONPATH=f"{snap / 'src'}:{trellis}", LITEREALITY_WEIGHTS=base.setting(self.env, "LITEREALITY_WEIGHTS", default=str(snap / "weights")), **(extra_env or {}))
        cmd = [base.setting(self.env, "HARNESS_MESH_PY", "ROOMTWIN_PY", need=True), str(Path(s14_mesh_asset.__file__).parent / "worker.py"), str(req_path)]
        if scope:
            cmd = base.scope_cmd(scope) + cmd
        with open(req_path.with_suffix(".log"), "w") as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        rp = req_path.with_suffix(".result.json")
        return json.loads(rp.read_text()) if rp.exists() else {"ok": False, "error": f"worker wrote no result: see {req_path.with_suffix('.log')}"}

    # ------------------------------------------------------------------ prop lane (HARNESS_PROPS=on): S1 props beside P1/P2
    prop_crops: dict = {}

    def props_start(self):
        """After P0: the S1 props worker runs in its own scope beside P1 / the builder (needs only the stage-1 pack and the
        cameras); joined in P2 before the one TRELLIS batch."""
        if self.env.get("HARNESS_PROPS", "off") != "on":
            return
        from harness.skills.s1_room_measure import props as s1p
        gs = base.setting(self.env, "GROUNDED_SAM_ROOT")
        self._props_proc = s1p.start(self.pack, self.cameras_json, store.state_path(self.room),
                                     self.room / "evidence" / "measure" / "props", base.setting(self.env, "HARNESS_PROPS_PY", "ROOMTWIN_GSAM_PY", need=True),
                                     scope=self.env.get("HARNESS_PROPS_MEM", "16G"), gpu=base.setting(self.env, "HARNESS_TRELLIS_GPU", "ROOMTWIN_GPU", default="0"),
                                     sam_ckpt=base.setting(self.env, "HARNESS_SAM_CKPT", "GROUNDED_SAM_CKPT"), sam_src=base.setting(self.env, "HARNESS_SAM_SRC", default=f"{gs}/segment_anything" if gs else None),
                                     large=self.env.get("HARNESS_LARGE_DETECTOR", "off"),
                                     res_max_side=self.env.get("HARNESS_RES_MAX_SIDE_M", "3.0"))
        self._props_t0 = time.time()

    def props_add(self):
        """P2: join the props worker; items not already built join the state (role measure) as mesh objects built by the
        normal S14 path (box crops -> image-model reference -> the one TRELLIS batch: a clean reference image is what keeps
        the meshes usable); attachments (sockets / switches) are not sent (not drawn by this runner); a refusal is written,
        never silent."""
        proc = getattr(self, "_props_proc", None)
        if proc is None:
            return
        from harness.skills.s1_room_measure import props as s1p
        from harness.state import order
        rc = proc.wait()
        out = self.room / "evidence" / "measure" / "props"
        ip = out / "instances.json"
        if rc != 0 or not ip.exists():
            self.log(f"  props worker FAILED rc={rc}: see {out / 'props_worker.log'}")
            return
        inst = json.loads(ip.read_text())
        patch, crops, frames, skipped = s1p.measure_patch(inst, store.load(self.room), int(self.env.get("HARNESS_PROPS_MAX", "60")))
        if patch:
            store.apply_patch(self.room, "measure", patch)
            order.write_order(self.room)
        crops = {k: v for k, v in crops.items() if not k.startswith("Attach")}
        if crops:                                               # mass by class (prior_estimated) -> S2 build_mjcf body masses
            store.apply_patch(self.room, "physics", s1p.mass_patch(inst, sorted(crops)))
        for oid in crops:
            self.choices["meshes"][oid] = {"part": "mesh", "args": {}, "turn_deg": 0, "frames": frames[oid][:6], "why": "S1 props (stored stage-1 list item, masked photo)"}
        self.prop_crops = dict(crops)
        self.save_choices()
        (out / "props_added.json").write_text(json.dumps({"added": sorted(crops), "skipped": skipped, "wall_s_from_start": round(time.time() - self._props_t0, 1)}, indent=1) + "\n")
        self.log(f"  props: {len(crops)} added, {len(skipped)} skipped")

    def props_place(self, final=True) -> bool:
        """P3 (box tops are not built tops, and a support top could lack a collider):
        the props of the S1 record get their pose from the room AS BUILT (s1 props.place_on_built: rays onto the built
        colliders / flexes, drop 1 cm, x / y / yaw of the detection). Called twice in round 1:
        final=False at P3 start (before the structure stage): heights; a prop that DUPLICATES a built object (its detected
        centre inside one, or its collider > OVERLAP_REFUSE_M in one at the placed pose: overlap_refuse) is removed now
        with its reason (a prop that is part of a built object would push it in the
        structure stage); other refused props keep their row until the final pass.
        final=True after the structure stage, before the settle: the hosts are made final first (S3 place_and_rebuild, the
        placement step whole_room runs, so its own call finds them placed), then every prop is placed again at its
        detection x / y / yaw on its host's final top; the S3 carry moves of the props are dropped (S3 drop_moves: they
        would undo the placement); a refused / overlapping prop is removed with the reason.
        Props are supports of props placed after them (lowest first), each prop starts on the stable face of its collider
        hull, and props that start inside each other are separated (s1 props.resolve_prop_overlaps: the smaller one moves to the
        nearest free spot on the same support, recorded in overlap_moves, or is removed).
        One scene built for the rays (record off). -> True when the state changed (the caller rebuilds)."""
        import mujoco as mj
        from harness.skills.s1_room_measure import props as s1p
        from harness.skills.s2_part_mjcf import api as s2
        from harness.skills.s3_mujoco_behaviour import api as s3
        from harness.state import order
        out = self.room / "evidence" / "measure" / "props"
        ip = out / "instances.json"
        st = store.load(self.room)
        rows = {o["id"]: o for o in st["objects"]}
        items = {it["id"]: it for it in (json.loads(ip.read_text())["props"] if ip.is_file() else []) if it["id"] in rows and not it.get("attach")}
        if not items:
            return False
        hosts = None
        if final:                                               # hosts final before the props are placed on them
            sc, pl = s3.place_and_rebuild(self.room, s2.build_mjcf(self.room)["scene"], st, lambda: s2.build_mjcf(self.room), log=self.log)
            hosts = {"moved": {k: [round(float(x), 4) for x in v] for k, v in (pl.get("moves") or {}).items()}, "scene": str(sc)}
            st = store.load(self.room)
            rows = {o["id"]: o for o in st["objects"]}
        b = s2.build_mjcf(self.room, out_dir=self.room / "build" / "_props_place" / "mjcf", record=False)
        m = mj.MjModel.from_xml_path(str(b["scene"]))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        skip = {int(m.body_rootid[k]) for k in range(1, m.nbody) if (m.body(k).name or "").split("/", 1)[0] in items}
        placed = s1p.place_on_built(m, d, items, rows, skip)
        placed = s1p.overlap_refuse(m, d, items, placed, skip)
        placed = s1p.resolve_prop_overlaps(m, d, items, placed, skip)      # props inside each other -> smaller one to a free spot
        dropped = s3.drop_moves(self.room, sorted(items), "props_place final: placed again at the detection pose on the final host top") if final else {}
        r = store.apply_patch(self.room, "measure", s1p.place_patch(st, placed, remove=True if final else "duplicate"))
        order.write_order(self.room)
        removed = {i: x["why"] for i, x in placed.items() if not x["ok"] and (final or x.get("duplicate"))}
        (out / ("place.json" if final else "place_first.json")).write_text(
            json.dumps({"placed": placed, "final": final, "removed": removed, "carry_moves_dropped": dropped, "hosts_placed_first": hosts,
                        "overlap_moves": {i: {k: x.get(k) for k in ("moved_from", "x", "y", "moved_m", "overlap_with", "overlap_m", "moved_with")}
                                          for i, x in placed.items() if x.get("ok") and x.get("moved_m")},
                        "on_props": {i: x["host"] for i, x in placed.items() if x.get("ok") and x.get("host") in items},
                        "version": r["version"], "scene": str(b["scene"])}, indent=1, default=str) + "\n")
        n_ok = sum(1 for x in placed.values() if x["ok"])
        self.log(f"  props placed on the built room ({'final' if final else 'first'} pass): {n_ok} placed, {len(placed) - n_ok} refused, "
                 f"{len(removed)} removed ({', '.join(sorted(removed))}) (evidence/measure/props/{'place' if final else 'place_first'}.json)")
        return True

    def make_meshes(self, ids, round_no, stage):
        """S14: reference image (image API) -> ONE TRELLIS batch (own memory scope, one model load) -> uniform-scale fit ->
        S4 collider set -> state. A mesh whose aspect disagrees with the box beyond the smear limit is NOT built: a
        box re-measure request goes to P1 (measure_ops recheck_measure / mesh_aspect). -> set of ids placed."""
        if not ids:
            return set()
        import shutil
        from harness.skills.s14_mesh_asset import api as s14
        t0 = time.time()
        if self.env.get("HARNESS_MESH", "off") != "on":
            raise RuntimeError("mesh choices exist but HARNESS_MESH is not on")
        made = self.loop.setdefault("mesh", {"references": 0, "usd": 0.0, "trellis_wall_s": 0.0, "batches": 0, "generated": {}})
        cap = int(self.env.get("HARNESS_MESH_MAX", "16"))
        mock = self.env.get("HARNESS_MESH_MOCK") or None
        root = self.room / "evidence" / "mesh"
        rows = {o["id"]: o for o in self.raw_objects()}
        fail, gen = {}, []
        for oid in ids:
            key = ",".join(str(int(f)) for f in sorted(self.choices["meshes"][oid]["frames"]))
            if made["generated"].get(oid) == key and (root / oid / f"{oid}.glb").exists():
                continue                                        # same frames: only placed again (flip / new box), nothing generated
            if oid not in self.prop_crops and oid not in made["generated"] and len([g for g in list(made["generated"]) + gen if g not in self.prop_crops]) >= cap:
                fail[oid] = f"mesh budget HARNESS_MESH_MAX={cap} reached"
                continue
            gen.append(oid)
        refs = {}

        def one_ref(oid):
            d = root / oid
            old = d / f"{oid}.glb"
            if old.exists():
                old.rename(d / f"{oid}.glb.replaced_r{round_no}")
            cr = s14.crops(rows[oid], self.cams, self.rot, self.scan, self.choices["meshes"][oid]["frames"], d / "crops")
            if not cr:
                return oid, None, "no frame of the builder's list shows the object's box inside the picture"
            if mock:
                return oid, "mock", None
            res = self._worker(d / f"reference_r{round_no}.json", {"op": "reference", "object": oid, "category": str(rows[oid].get("label", "object")).lower(),
                                                                   "crops": cr, "out_dir": str(d / f"reference_r{round_no}"), "model": self.env.get("HARNESS_IMAGE_MODEL")})
            if not res.get("ok"):
                return oid, None, "reference image failed: " + str(res.get("error"))[:300]
            return oid, res, None
        with cf.ThreadPoolExecutor(max_workers=max(1, self.parallel)) as ex:
            for oid, res, err in ex.map(one_ref, gen):
                if err:
                    fail[oid] = err
                elif res == "mock":
                    refs[oid] = None
                else:
                    refs[oid] = res["reference"]
                    made["references"] += 1
                    made["usd"] = round(made["usd"] + float((res.get("image_meta") or {}).get("cost_usd") or 0.0), 4)
        if refs and mock:
            for oid in refs:
                shutil.copyfile(mock, root / oid / f"{oid}.glb")
        elif refs:
            tt = time.time()
            out = root / f"_trellis_r{round_no}"
            res = self._worker(out / "request.json", {"op": "trellis", "items": refs, "out_dir": str(out / "glb")}, scope=self.env.get("HARNESS_TRELLIS_MEM", "36G"),
                               extra_env={"CUDA_VISIBLE_DEVICES": base.setting(self.env, "HARNESS_TRELLIS_GPU", "ROOMTWIN_GPU", default="0"),
                                          **({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"} if self.env.get("HARNESS_TRELLIS_OFFLINE", "0") == "1" else {})})
            made["trellis_wall_s"] = round(made["trellis_wall_s"] + time.time() - tt, 1)
            made["batches"] += 1
            for oid in refs:
                g = (res.get("glbs") or {}).get(oid)
                if g and Path(g).is_file():
                    shutil.copyfile(g, root / oid / f"{oid}.glb")
                else:
                    fail[oid] = "TRELLIS gave no GLB: " + str(res.get("error") or "see the worker log")[:200]
        for oid in refs:
            if oid not in fail:
                made["generated"][oid] = ",".join(str(int(f)) for f in sorted(self.choices["meshes"][oid]["frames"]))
        self.save_loop()
        built = set()
        for k, oid in enumerate(ids):
            ch = self.choices["meshes"][oid]
            glb = root / oid / f"{oid}.glb"
            if oid in fail or not glb.exists():
                fail.setdefault(oid, "no GLB")
                continue
            obj_file = self.room / "source" / "meshes" / f"{oid}.obj"
            info = None
            for attempt in (1, 2):
                row = next(o for o in store.load(self.room)["objects"] if o["id"] == oid)
                mp = self.room / "evidence" / "measure" / f"{oid}.json"
                ax, weak, note = s14.reliable_axis(json.loads(mp.read_text()) if mp.exists() else None, row["size"])
                info = s14.fit(glb, row["size"], ax, ch.get("turn_deg", 0), obj_file, oid)
                info.update(reliable_axis_note=note, weak_axes=["xyz"[i] for i in weak], attempt=attempt)
                if info["ok"] or attempt == 2:
                    break
                n_req = k + 1                                   # an id is used once (several mesh calls can fall into one round)
                while (self.room / "evidence" / "measure" / "ops" / f"R{round_no}A{n_req:02d}.json").exists():
                    n_req += 1
                rid = f"R{round_no}A{n_req:02d}"
                q = {"request_id": rid, "op": "recheck_measure", "how": "mesh_aspect", "object": oid, "mesh_size_m": info["mesh_scaled_wdh_m"],
                     "reliable_axis": ax, "frames": ch.get("frames", []), "why": info["why"]}
                evs = self.p1_return([q], stage, "builder")
                self.choices["measure_requests"].append(q)
                info["remeasure"] = {"request_id": rid, "result": evs[rid]["result"], "why": evs[rid].get("why")}
                sq = evs[rid].get("split_request")
                if evs[rid]["result"] != "applied" and sq:
                    # a group of items in one box (measure_ops mesh_aspect): the box is split by code, this object keeps the
                    # first piece and its mesh; the new pieces join its unit and are built by the next P2 pass (unbuilt())
                    known = {o["id"] for o in store.load(self.room)["objects"]}
                    stem = oid.rstrip("0123456789") or oid
                    new_ids, n_ = [], 0
                    while len(new_ids) < int(sq["count"]) - 1:
                        if f"{stem}{n_}" not in known:
                            new_ids.append(f"{stem}{n_}")
                        n_ += 1
                    sid = rid + "S"
                    q2 = dict(sq, request_id=sid, new_ids=new_ids, new_label=row.get("label"), frames=ch.get("frames", []))
                    ev2 = self.p1_return([q2], stage, "builder")
                    self.choices["measure_requests"].append(q2)
                    info["remeasure"]["split"] = {"request_id": sid, "result": ev2[sid]["result"], "new_ids": new_ids}
                    if ev2[sid]["result"] == "applied":
                        u = self.unit_of(oid)
                        if u:
                            self.choices["units"][u] += [i for i in new_ids if i not in self.choices["units"][u]]
                        self.save_choices()
                        continue                                # fit this object's mesh again in its own piece (attempt 2)
                if evs[rid]["result"] != "applied":
                    break
            (root / oid / "fit.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
            if not info["ok"]:
                obj_file.unlink(missing_ok=True)
                fail[oid] = info["why"] + (f" | box re-measure {info['remeasure']['request_id']} {info['remeasure']['result']}: {info['remeasure'].get('why') or ''}" if info.get("remeasure") else "")
                continue
            (self.room / "source" / "objects" / f"{oid}.json").unlink(missing_ok=True)   # an earlier code part of this object gives way to the mesh
            from harness.kinds import candidates as K
            # collider detail by interaction rank: pieces and hull vertices from the detail budget
            col_patch, col = s14.colliders(obj_file, self.room / "source" / "meshes" / f"{oid}_col", oid,
                                           budget=K.detail_budget(store.load(self.room)).get(oid))
            before = store.load(self.room)["room"]["version"]
            r = store.apply_patch(self.room, "builder", s14.builder_patch(oid, info, col_patch, f"meshes/{oid}.obj"))
            self.dec(stage, "builder", "set_param", object_id=oid, agent={"value": {"part": "mesh", "turn_deg": ch.get("turn_deg", 0)}, "agreed": None, "frames": ch.get("frames", [])},
                     code={"value": {"uniform_scale": round(info["uniform_scale"], 4), "reliable_axis": info["reliable_axis"], "fill_of_box": info["fill_of_box"],
                                     "quarter_turn": info["quarter_turn"], "colliders": col}, "certainty": "estimated (S14 not admitted)"},
                     final_by="agent", reason=f"{ch.get('why', '')} | {self.why} | mesh generated in this run" + (" (MOCK fixture GLB, rehearsal)" if mock else ""),
                     evidence_ids=[f"mesh/{oid}/fit.json"], before_version=before, after_version=r["version"])
            built.add(oid)
        for oid, why in fail.items():
            self.choices["not_built"][oid] = "mesh: " + why[:300]
            self.choices["meshes"].pop(oid, None) if not (root / oid / f"{oid}.glb").exists() else None
        for oid in built:
            self.choices["not_built"].pop(oid, None)
        self.save_choices()
        self.save_loop()
        self.cost(stage, f"S14 meshes round {round_no}: {len(gen)} generated ({'mock' if mock else 'gpt-image-2 + TRELLIS'}), {len(built)} placed, {len(fail)} failed", "builder", time.time() - t0)
        self.log(f"  meshes: generated {len(gen)}, placed {sorted(built)}, failed {fail}")
        return built

    # ------------------------------------------------------------------ P5: walk, physics reading, planner review, dispatch
    def physics_reading(self, r, imgs, cap):
        p = self.room / "evidence" / "tests" / "_room" / f"p3_round{r}.json"
        doc = json.loads(p.read_text())
        last = doc["passes"][-1]
        v = last["tested_version"]
        ov = {}
        for f in sorted((self.room / "evidence" / "tests").glob(f"*/start_overlap.v{v}.json")):
            ov[f.parent.name] = json.loads(f.read_text())
        art = doc.get("articulation") or {}
        drift = (doc.get("joint_drift") or {}).get("rows") or {}
        self._joint_drift = drift                               # review input too (the review names the right object)
        if last["at_rest"] and not last["start_overlaps"] and not last["issues"] and all(str(x).startswith("confirmed") for x in last["relations"].values()) \
                and not art.get("blocked_rows") and not drift:
            return []                                           # nothing abnormal: no call
        body = json.dumps({"cap_rows": cap, "tested_version": v, "at_rest": last["at_rest"], "max_speed_last_1s_mps": last["max_speed_last_1s_mps"],
                           "still_moving": last["moving"], "still_moving_why": last.get("moving_named"), "displaced_in_settle": last.get("displaced_named"), "start_overlap_pairs": last["start_overlaps"],
                           "deepest_start_overlaps": (last.get("start_overlap_pairs") or [])[:12], "start_overlap_detail": ov if len(json.dumps(ov, default=str)) < 6000 else {k: "see evidence/tests/<id>/start_overlap" for k in ov},
                           "issues": last["issues"][:30], "relations": last["relations"], "built": self.built_table(),
                           "jammed_joints": {j: {"object": r["object"], "stops_at_fraction_of_range": r["blocked_at"], "hits": r["pairs"][:2]}
                                             for j, r in sorted((art.get("blocked_rows") or {}).items())[:30]},
                           "joints_moved_in_settle": {j: r for j, r in sorted(drift.items())[:30]},
                           "images": "IMAGE 1 = top-down render; IMAGE 2 = plan map"}, ensure_ascii=False, indent=1, default=str) \
            + "\n\n# SHARED MEMORY\n" + (memory.role_input(self.room) or "(empty)")
        ids = {o["id"] for o in store.load(self.room)["objects"]}

        def check(a):
            why = []
            for x in a.get("readings") or []:
                if x.get("object") not in ids:
                    why.append(f"'{x.get('object')}' is not an object id")
                if x.get("reading") not in READINGS:
                    why.append(f"reading '{x.get('reading')}' is not in the closed list")
            return why
        a = self.ag.ask("physics_tester", f"p3_read_r{r}", body, imgs, check)
        self._mem_row("P5", "physics", a)
        out = []
        for x in (a.get("readings") or [])[:cap]:
            out.append({"object": x["object"], "other": x.get("other"), "reading": x["reading"], "cause_stage": READINGS[x["reading"]], "note": str(x.get("note", ""))})
        self._agent_facts["P5"] = [{"text": "physics tester: " + str(t), "ids": [], "evidence_id": f"agent_calls/physics_tester/p3_read_r{r}/answer.json"} for t in (a.get("memory") or [])[:2]]
        return out

    def behaviour_agent(self, round_no):
        """The physics tester revises the material numbers of the behaviour loop - ONE batched call per
        iteration with every flagged object (numbers, reference rows, strip images). The answer is checked by the code
        (probe.check_answer) after the call; here only its form. A mock run without a written mock answer uses the
        scripted midpoint stand-in (probe.midpoint_agent, recorded as such)."""
        from harness.skills.s3_mujoco_behaviour import probe

        def call(req, imgs):
            tag = f"p3_behaviour_r{round_no}_i{req['iteration']}"
            if getattr(self.ag, "mock", None) and not (Path(self.ag.mock) / f"physics_tester__{tag}.json").exists():
                a = probe.midpoint_agent(req, imgs)
                self.log(f"  P3 behaviour: mock run, no mock answer for {tag}: scripted midpoint stand-in (not the agent)")
                return a
            body = ("TASK: material behaviour revision (see the role file, section 'Material behaviour').\n"
                    + json.dumps(req, ensure_ascii=False, indent=1, default=str))
            return self.ag.ask("physics_tester", tag, body, imgs[:12],
                               lambda a: [] if isinstance(a.get("set"), dict) else ["answer needs a 'set' object"])
        return call

    def structure_agent(self, round_no):
        """The physics tester proposes structure hypotheses - ONE batched call per revision round with every
        object in S3 revision_scope (failed lines, contacts, history) + photo crops (frames the agents may see). The answer
        is checked by code (candidates.read_proposals) and by MuJoCo (structure_verify) after the call; here only its
        form. A mock run without a written mock answer proposes nothing (recorded; no scripted proposals in a run)."""
        def call(req):
            tag = f"p3_structure_r{round_no}_i{req['round']}"
            if getattr(self.ag, "mock", None) and not (Path(self.ag.mock) / f"physics_tester__{tag}.json").exists():
                self.log(f"  P3 structure: mock run, no mock answer for {tag}: no proposals")
                return {"proposals": {}}
            objs = {o["id"]: o for o in self.raw_objects()}
            d = self.room / "evidence" / "views" / f"structure_r{round_no}_i{req['round']}"
            imgs = []
            for oid in sorted(req["objects"])[:12]:
                if oid in objs:
                    sh = views.unit_sheet(oid, [objs[oid]], self.cams, self.rot, self.scan, d / f"{oid}.png", k=3, among=self.allowed_frames())
                    if sh:
                        imgs.append(sh["path"])
                        req["objects"][oid]["photo_frames"] = sh["frames"]
            body = ("TASK: structure hypotheses (see the role file, section 'Structure hypotheses').\n"
                    + json.dumps(req, ensure_ascii=False, indent=1, default=str))
            return self.ag.ask("physics_tester", tag, body, imgs,
                               lambda a: [] if isinstance(a.get("proposals"), dict) else ["answer needs a 'proposals' object {object id: proposal}"])
        return call

    REWORK_DEFAULT_OBJ_S = 900.0   # [arbitrary] builder wall per object when this run has no measured build yet

    def stage_walls(self):
        """This run's measured wall seconds (room/evidence/cost.jsonl): per object the builder sessions of its build
        (P2 / P5 agent calls, looks included), the last P3 round (from its "kinds from the code table" row), the last
        P4 round (from its "S11 fit round" row). -> {"per_object_s": {id: s}, "p3_s", "p4_s"}."""
        import re
        rows = []
        p = self.room / "evidence" / "cost.jsonl"
        if p.is_file():
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        per = {}
        for x in rows:
            mm = re.match(r"agent call (?:p2_build|p5_rework_r\d+)_(.+?)(?:_look\d+)? try \d+$", x.get("step", ""))
            if mm and x.get("role") == "builder":
                per[mm.group(1)] = per.get(mm.group(1), 0.0) + float(x.get("wall_s") or 0.0)

        def last_round(stage, start):
            idx = [i for i, x in enumerate(rows) if x.get("stage") == stage and str(x.get("step", "")).startswith(start)]
            if not idx:
                return None
            return round(sum(float(x.get("wall_s") or 0.0) for x in rows[idx[-1]:] if x.get("stage") == stage), 1)
        return {"per_object_s": per, "p3_s": last_round("P3", "kinds from the code table"), "p4_s": last_round("P4", "S11 fit round")}

    def fit_rework(self, todo, priority):
        """Before the P5 rework (a check only before a new
        round lets a long rework end the room far past the target): estimate rework + re-settle +
        look from THIS run's measured walls (stage_walls: median builder wall per object x the longest unit queue,
        units run HARNESS_AGENT_PARALLEL at once; + last P3 round + last P4 round). If it passes
        HARNESS_WALL_TARGET_S, objects are dropped from the END of the priority list (the review's fix order) until it
        fits; none fits -> no rework (the current version is delivered). -> (todo kept, record)."""
        import statistics
        target = float(self.env.get("HARNESS_WALL_TARGET_S", "7200"))
        wl = self.stage_walls()
        per = sorted(wl["per_object_s"].values())
        obj_s = statistics.median(per) if per else self.REWORK_DEFAULT_OBJ_S
        fixed = float(wl["p3_s"] or 0.0) + float(wl["p4_s"] or 0.0)
        par = max(1, int(self.env.get("HARNESS_AGENT_PARALLEL", "4")))

        def est(td):
            lens = [len(v) for v in td.values() if v]
            if not lens:
                return 0.0
            return obj_s * max(max(lens), -(-sum(lens) // par)) + fixed
        now = self.active_s()
        pri = [o for o in priority if any(o in v for v in todo.values())]
        pri += sorted(o for v in todo.values() for o in v if o not in pri)
        keep = list(pri)
        cut = lambda ks: {u: [o for o in v if o in ks] for u, v in todo.items() if any(o in ks for o in v)}   # noqa: E731
        while keep and now + est(cut(set(keep))) > target:
            keep.pop()
        kept = cut(set(keep))
        dropped = [o for o in pri if o not in keep]
        e = round(est(kept), 1) if kept else round(est(todo), 1)
        why = (f"rework of {len(pri)} object(s) est. {round(est(todo), 1)} s (median builder {obj_s:.0f} s/object, P3 {wl['p3_s']} s, P4 {wl['p4_s']} s) "
               f"at {now:.0f} s of {target:.0f} s: " + ("fits" if not dropped else (f"kept {len(keep)}, dropped {dropped}" if keep else "nothing fits - the current version is delivered")))
        return kept, {"estimate_s": e, "active_s": round(now, 1), "target_s": target, "per_object_s": round(obj_s, 1), "p3_s": wl["p3_s"],
                      "p4_s": wl["p4_s"], "kept": keep, "dropped": dropped, "why": why}

    def stop_before_review(self, r):
        if r >= int(self.env.get("HARNESS_ROUNDS_MAX", "4")):
            return f"round cap HARNESS_ROUNDS_MAX={self.env.get('HARNESS_ROUNDS_MAX', '4')} reached"
        if self.active_s() >= float(self.env.get("HARNESS_WALL_TARGET_S", "7200")):
            return f"wall target {self.env.get('HARNESS_WALL_TARGET_S', '7200')} s reached after {self.active_s():.0f} s: no new round"
        left = self.ag.max_calls - self.ag.counts()["total"]
        if left < 4 + int(self.env.get("HARNESS_FIX_MAX_PER_ROUND", "12")):
            return f"agent call cap: {left} calls left of {self.ag.max_calls}"
        return None

    def review(self, r, pairs, groups, top, pm, phys):
        cap = int(self.env.get("HARNESS_FIX_MAX_PER_ROUND", "12"))
        if self.arm() == "single":                              # single: no planner review; the author gets the whole look and edits the room
            self._room_look = [top, pm] + [pairs[g] for g in sorted(pairs)]
            ph = "; ".join(f"{x['object']} {x['reading']}: {x['note'][:160]}" for x in phys)[:3000]
            ids = [i for i in self.choices["units"].get("room", []) if i in {o["id"] for o in self.raw_objects()}]
            note = (f"round {r} whole-room look: IMAGE 1 = photos.png; then the top-down render, the plan map and every in-loop walk pair sheet "
                    f"(left photo, right render; frames {[g['frames'] for g in groups]}). Compare the whole room with the photos (missing / extra objects, "
                    f"shape and parts, size, place, turn, colour, overlaps) and edit the room program where it differs; keep what is right. "
                    f"Physics tester: {ph or 'nothing abnormal'}")
            return [{"object": i, "cause_stage": "P2", "what": "wrong_parts", "frames": [], "note": note} for i in ids], []
        rows, rels, defects, _ = self.obj_rows("planner")
        ids = {x["id"] for x in rows}
        props = self.proposals()
        built = self.built_table()
        gs = sorted(pairs)
        half = (len(gs) + 1) // 2
        fixes, good, mem = [], [], []
        for k, part in enumerate([gs[:half], gs[half:]]):
            if not part:
                continue
            body = json.dumps({"mode": "review", "round": r, "cap_fixes_this_call": max(1, cap // 2),
                               "images": "IMAGE 1 = top-down render; IMAGE 2 = plan map; the others = pair sheets (left photo, right render), frames "
                                         + str([g["frames"] for g in groups if g["g"] in part]),
                               "objects": rows, "built": built, "relations": rels, "add_proposals": props,
                               "physics_tester": phys,
                               "joints_moved_in_settle (P3 measured: object = the one whose door / drawer moved; closed_pose_pairs = what it stands in when closed)":
                                   {j: r for j, r in sorted((getattr(self, "_joint_drift", None) or {}).items())[:30]},
                               "already_requested_twice (do not list again)": sorted(o for o, n in self.loop["asked"].items() if n >= 2),
                               "not_built_refiled_by_code (do not list again)": sorted(self.unbuilt())},
                              ensure_ascii=False, indent=1) + "\n\n" + RULES_TEXT + "\n\n# SHARED MEMORY\n" + (memory.role_input(self.room) or "(empty)")

            def check(a):
                why = []
                for x in a.get("fixes") or []:
                    if x.get("cause_stage") not in ("P1", "P2", "P4"):
                        why.append(f"cause_stage '{x.get('cause_stage')}'")
                    if x.get("what") not in WHAT:
                        why.append(f"what '{x.get('what')}' is not in the closed list")
                    if x.get("cause_stage") == "P1":
                        q = x.get("measure_request")
                        if not isinstance(q, dict):
                            why.append(f"{x.get('object')}: a P1 fix needs measure_request")
                        else:
                            why += self.check_request(q, ids, {q.get("new_id")} - {None})
                            if q.get("how") == "proposal" and q.get("cluster") not in {p["cluster"] for p in props}:
                                why.append(f"cluster '{q.get('cluster')}' is not an add proposal")
                    elif x.get("object") not in ids:
                        why.append(f"'{x.get('object')}' is not an object id")
                return why
            a = self.ag.ask("planner", f"p5_review_r{r}_{k + 1}", body, [top, pm] + [pairs[g] for g in part], check)
            self._mem_row("P5", "planner", a)
            fixes += list(a.get("fixes") or [])
            good += list(a.get("good_enough") or [])
            mem += [str(t) for t in (a.get("memory") or [])[:2]]
        self._agent_facts.setdefault("P5", [])
        self._agent_facts["P5"] += [{"text": "planner review: " + t, "ids": [], "evidence_id": f"agent_calls/planner/p5_review_r{r}_1/answer.json"} for t in mem[:3]]
        return fixes[:cap], good

    def structure_part_requests(self) -> dict:
        """{object: note} of the structure test of the current version whose as-built hypothesis failed with the PART
        cause (S3 structure.json routes "part" + the object's state structure "defect"). Reader of structure.json for P2."""
        from harness.skills.s3_mujoco_behaviour import api as s3
        f = self.room / "evidence" / "tests" / "_room" / s3.STRUCTURE_FILE
        if not f.is_file():
            return {}
        doc = json.loads(f.read_text())
        st = {o["id"]: o for o in self.state()["objects"]}
        out = {}
        for oid in (doc.get("routes") or {}).get("part", []):
            d_ = ((st.get(oid) or {}).get("structure") or {}).get("defect")
            if d_:
                out[oid] = "structure test (MuJoCo, 0 calls): " + d_[:400]
        return out

    def p5_round(self, r):
        stage = self._stage = "P5"
        t0 = time.time()
        state = self.state()
        v = state["room"]["version"]
        ready = store.delivery_ready(state, self.room)
        built_ids = [o["id"] for o in state["objects"] if o.get("parts")]
        self.mem_start(stage, "checker", built_ids)
        pm = self.plan_map(f"p5_r{r}", built=set(built_ids))
        tops = sorted(self.room.glob(f"build/v*/blend/r{r}_top_room.png"), key=lambda p: p.stat().st_mtime)
        if not tops:
            raise RuntimeError(f"no top-down render of round {r} (P4 render missing)")
        top = tops[-1]
        w = walk.sheets(base.setting(self.env, "HARNESS_JUDGE_PY", "ROOMTWIN_PY", need=True), self.run, self.scan, self.loop_walk, self.room / "evidence" / "walk" / f"r{r}", f"walk_r{r}", self.judge_set)
        self.cost(stage, f"in-loop walk sheets round {r}: {len(self.walk_frames)} frames (none of the judge's) rendered next to the photos (0 calls)", "harness", w["wall_s"])
        self._agent_facts["P5"] = []
        stop = self.stop_before_review(r)
        phys, fixes, good = [], [], []
        if not stop:
            phys = self.physics_reading(r, [str(top), pm], int(self.env.get("HARNESS_FIX_MAX_PER_ROUND", "12")))
            fixes, good = self.review(r, w["pairs"], w["groups"], str(top), pm, phys)
        # one request per object; physics readings with a cause stage join the planner's fixes
        per = {}
        for x in fixes:
            key = x.get("object") if x["cause_stage"] != "P1" else (x["measure_request"].get("new_id") or x["measure_request"].get("object") or x["measure_request"].get("host"))
            per.setdefault(key, dict(x, object=key))
        for x in phys:
            if x["cause_stage"] == "P2" and x["object"] not in per:
                per[x["object"]] = {"object": x["object"], "cause_stage": "P2", "what": "overlap", "frames": [], "note": "physics tester: " + x["note"]}
        # the structure test's PART class (a door / drawer pushed open while the object held its pose; the
        # neighbour it stands in at the start named) is a builder rework request of that object, filed by code
        for oid, why in self.structure_part_requests().items():
            if oid not in per:
                per[oid] = {"object": oid, "cause_stage": "P2", "what": "wrong_parts", "frames": [], "filed_by": "code", "note": why}
        # an object that is not in the room at all needs no review to be found: code files its P2 request (not counted in the planner's cap)
        missing = self.unbuilt()
        for oid, why in missing.items():
            if oid not in per:
                per[oid] = {"object": oid, "cause_stage": "P2", "what": "missing", "frames": [], "filed_by": "code",
                            "note": "not built (code, no review needed): " + why[:300]}
        retried = sorted(o for o in per if self.loop["asked"].get(o, 0) >= 2)
        for o in retried:
            per.pop(o)
        if not stop and not per:
            stop = "the review filed no fix request"
        # end states (role checker): no photo verdict inside the run -> built objects are 'estimated'
        from harness.skills.s2_part_mjcf import api as s2
        cov = s2.covered(self.room)
        patch, n = [], {}
        cur = self.state()
        for o in cur["objects"]:
            if o["id"] in per or o["id"] in retried:
                es, why = "still_wrong", ("a third request is not filed (one retry used)" if o["id"] in retried else f"review round {r}: {per[o['id']].get('what')} - {str(per[o['id']].get('note', ''))[:200]}")
            elif o.get("parts") or o["id"] in cov:
                es, why = "estimated", ("built" if o.get("parts") else f"built inside the part of {cov[o['id']]}") + "; the in-run review filed nothing for it; photo verdict = the whole-room judge after the run"
            elif o["id"] in self.choices.get("not_built", {}):
                es, why = "still_wrong", "not built: " + self.choices["not_built"][o["id"]][:200]
            elif o["id"] in self.choices.get("left_out", {}):
                es, why = "absent_by_rule", "left out by the planner: " + self.choices["left_out"][o["id"]][:200]
            else:
                es, why = "not_attempted_budget", "in no unit"
            patch.append({"path": ["objects", o["id"], "end_state"], "value": es})
            n[es] = n.get(es, 0) + 1
            self.dec(stage, "checker", "end_state", object_id=o["id"], agent={"value": es, "agreed": None, "frames": per.get(o["id"], {}).get("frames", [])},
                     final_by="agent" if o["id"] in per else "code", reason=why, before_version=v, after_version=v)
        es_of = {p["path"][1]: p["value"] for p in patch}
        for d in cur["user_defects"]:
            objs = [i for i in (d.get("object_ids") or []) if i in es_of]
            if not objs:
                des = "not_checked"                           # rows are not given to agents; the judge after the run reads them
            elif any(es_of[i] in ("still_wrong", "not_attempted_budget") for i in objs):
                des = "still_wrong"
            else:
                des = "estimated"
            patch.append({"path": ["user_defects", d["id"], "end_state"], "value": des})
            self.dec(stage, "checker", "end_state", object_id=d["id"], agent={"value": des, "agreed": None, "frames": list(d.get("frames") or [])}, final_by="code",
                     reason="from the end states of the row's objects (" + (", ".join(f"{i} {es_of[i]}" for i in objs) or "no object mapped") + "); no photo verdict in-run",
                     before_version=v, after_version=v)
        store.apply_patch(self.room, "checker", patch)
        doc = {"round": r, "on_version": v, "delivery_ready_reasons": ready, "end_states": n, "stop": stop, "physics_readings": phys, "fixes": list(per.values()),
               "not_filed_one_retry_used": retried, "good_enough": good,
               "walk_dir": str(self.room / "evidence" / "walk" / f"r{r}"), "note": "no photo verdict inside the run; the whole-room judge runs after the run"}
        (self.room / "evidence" / "photo").mkdir(parents=True, exist_ok=True)
        (self.room / "evidence" / "photo" / f"p5_round{r}.json").write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        self.cost(stage, f"round {r} review: {len(per)} fix requests, {len(phys)} physics readings", "checker", time.time() - t0)
        ended, rebuilt = [], []
        if not stop:
            ended, rebuilt = self.dispatch(r, per)
        self.loop["rounds"].append({"round": r, "version": v, "fixes": len(per), "ended": ended, "rebuilt": rebuilt, "stop": stop, "active_s": round(self.active_s(), 1)})
        self.loop["stop"] = stop
        self.save_loop()
        facts = [{"text": f"round {r} on v{v}: end states " + ", ".join(f"{k} {x}" for k, x in sorted(n.items())) + "; no photo verdict in-run", "ids": [], "evidence_id": f"photo/p5_round{r}.json"},
                 {"text": "delivery check: " + ("ready" if not ready else f"{len(ready)} reasons, first: {ready[0]}"), "ids": [], "evidence_id": f"photo/p5_round{r}.json"}]
        if ended:
            facts.append({"text": f"round {r} fix requests: " + ", ".join(ended)[:230], "ids": [], "evidence_id": "decisions.jsonl"})
        if stop:
            facts.append({"text": "loop stopped: " + stop, "ids": [], "evidence_id": f"photo/p5_round{r}.json"})
        self.stage_end("P5", "checker", facts + self._agent_facts.get("P5", [])[:4])
        return stop

    def dispatch(self, r, per):
        """Fix requests -> their cause stage. Every request ends applied | refused before a stage may close."""
        stage = "P5"
        asked_ids = {x["request_id"] for x in decisions.read(self.room) if x["op"] == "fix_request"}
        ended, k = [], 0
        p1, p2, p4 = [], {}, []
        for oid, x in sorted(per.items()):
            k += 1
            x["request_id"] = f"F{r}{k:02d}"
            self.loop["asked"][oid] = self.loop["asked"].get(oid, 0) + 1
            if x["cause_stage"] == "P1":
                p1.append(dict(x["measure_request"], request_id=f"R{r}M{k:02d}", frames=x.get("frames", []), why=str(x.get("note", ""))))
            elif x["cause_stage"] == "P2":
                p2[oid] = x
            else:
                p4.append(x)
        # --- P1: box ops (p1_return files and ends the rows)
        before = {o["id"]: (o.get("pose"), o.get("size")) for o in store.load(self.room)["objects"]}
        todo1 = [q for q in p1 if q["request_id"] not in asked_ids]
        evs = self.p1_return(todo1, stage, "planner") if todo1 else {}
        evp = self.room / "evidence" / "measure" / "ops_index.json"
        idx = json.loads(evp.read_text()) if evp.exists() else {}
        idx.update({rid: {kk: vv for kk, vv in d.items() if isinstance(vv, (int, float))} for rid, d in evs.items()})
        evp.write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")
        self.choices["measure_requests"] += todo1
        after = {o["id"]: (o.get("pose"), o.get("size")) for o in store.load(self.room)["objects"]}
        changed = [i for i in after if i in before and after[i] != before[i]]
        new = [i for i in after if i not in before]
        for q in todo1:
            ended.append(f"{q['request_id']} {evs[q['request_id']]['result']}")
            n_id = q.get("new_id")
            if n_id in new:
                u = self.unit_of(q.get("host") or q.get("object") or q.get("grow_away_from") or "") or next(iter(self.choices["units"]))
                self.choices["units"][u].append(n_id)
                p2[n_id] = {"object": n_id, "cause_stage": "P2", "what": "missing", "frames": q.get("frames", []), "note": "new object from measure request " + q["request_id"] + ": " + q.get("why", ""), "request_id": None}
        # --- P4: look refit of the named objects in the next P4
        self._refit_extra = self.loop["refit_extra"] = sorted({x["object"] for x in p4})
        for x in p4:
            if x["request_id"] not in asked_ids:
                self.dec(stage, "planner", "fix_request", request_id=x["request_id"], object_id=x["object"], agent={"value": {"what": x["what"]}, "agreed": None, "frames": x.get("frames", [])},
                         reason=f"{x.get('note', '')} | to cause stage P4 | {self.why}")
                self.dec("P4", "look", "fix_request", request_id=x["request_id"], result="applied", evidence_ids=[f"photo/p5_round{r}.json"],
                         reason=f"queued: the object joins the S11 refit list of round {r + 1} (trial; S11 fits one mean albedo per object)")
            ended.append(f"{x['request_id']} applied (look refit queued)")
        # --- P2: builder rework: one coding session per object, starting from its present program
        st_before = store.load(self.room)                       # looks as fitted, before any builder write-back of this round
        wdir = self.room / "evidence" / "walk" / f"r{r}"
        groups = json.loads((wdir / "frames.json").read_text())["groups"]
        again = sorted(oid for oid in p2 if oid in self.choices["meshes"] and oid in self.choices["not_built"]
                       and (self.room / "evidence" / "mesh" / oid / f"{oid}.glb").exists())
        replaced = self.make_meshes(again, r + 1, "P5") if again else set()   # generated before, not placed: the box rules may place it now (0 calls)
        order = list(self.state().get("order") or [])
        todo, no_unit = {}, []
        for oid in sorted(p2, key=lambda x: order.index(x) if x in order else len(order)):
            if oid in replaced:
                continue
            u = self.unit_of(oid)
            if u:
                todo.setdefault(u, []).append(oid)
            else:
                no_unit.append(oid)
        pm = self.plan_map(f"p5_r{r}")

        def imgs(oid):
            fr = {int(f) for f in (p2[oid].get("frames") or [])}
            gsel = sorted(groups, key=lambda g: -len(fr & {int(f) for f in g["frames"]}))[:2] if fr else []
            return [str(wdir / "pairs" / f"pair_g{int(g['g']):02d}.png") for g in gsel if fr & {int(f) for f in g["frames"]}] + [pm]

        def note(oid):
            return {"what": p2[oid]["what"], "frames": p2[oid].get("frames", []), "note": p2[oid].get("note", ""),
                    "present_build": (self.choices["parts"].get(oid) or {}).get("part") or ("mesh" if oid in self.choices["meshes"] else self.choices["not_built"].get(oid, "new object")),
                    "images": "IMAGE 1 = photos.png; then in-loop walk pair sheets (left photo, right render) of the frames named in the note; last = plan map"}
        todo, fit_t = self.fit_rework(todo, [x for x in p2])     # the rework must end inside the wall target
        self.loop.setdefault("rework_time", []).append(dict(fit_t, round=r))
        self.log(f"  P5 rework time check round {r}: {fit_t['why']}")
        ans = self.run_units(todo, "rework", lambda oid: f"p5_rework_r{r}_{oid}", note, imgs) if todo else {}
        reauthor, refused, mesh_new = {}, {}, {}
        for oid, a in sorted(ans.items()):
            if a["result"] == "program":
                reauthor[oid] = a["_row"]
            elif a["result"] == "mesh":
                mesh_new[oid] = {"part": "mesh", "args": {}, "turn_deg": int(a.get("turn_deg", 0)) if int(a.get("turn_deg", 0)) in (0, 180) else 0,
                                 "frames": list(a.get("mesh_frames") or []), "why": str(a.get("why", ""))}
            else:
                refused[oid] = str(a.get("reason") or "not built")
        for oid in no_unit:
            refused[oid] = "the object is in no unit"
        for oid in fit_t["dropped"]:
            refused[oid] = f"not reworked: rework + re-settle + look (est. {fit_t['estimate_s']} s) would pass HARNESS_WALL_TARGET_S"
        # objects a re-written host program draws ("covers"): built, not refused
        in_host = {str(j): h for h, ch in reauthor.items() for j in ch.get("covers") or []}
        for oid in in_host:
            refused.pop(oid, None)
            self.choices["parts"].pop(oid, None)
            self.choices["not_built"][oid] = f"built by {in_host[oid]} (its program draws it)"
        if mesh_new:                                           # generated (or only flipped) before the rows end; a mesh that cannot be placed is refused
            self.choices["meshes"].update(mesh_new)
            for oid in mesh_new:
                self.choices["parts"].pop(oid, None)
                self.choices["not_built"].pop(oid, None)
            self.save_choices()
            ok = self.make_meshes(sorted(mesh_new), r + 1, "P5")
            for oid in mesh_new:
                if oid not in ok:
                    refused[oid] = self.choices["not_built"].get(oid, "the mesh could not be made or placed")
        ans_trials = {oid: a.get("looks", []) for oid, a in ans.items()}
        (self.room / "evidence" / "build").mkdir(parents=True, exist_ok=True)
        rw = f"build/rework_r{r}.json"
        (self.room / "evidence" / rw).write_text(json.dumps({"reauthor": sorted(reauthor), "built_inside_host": in_host, "mesh_placed_again": sorted(replaced), "refused": refused, "box_changed": changed, "new_objects": new,
                                                             "looks": ans_trials}, indent=1) + "\n")
        applied = []
        for oid, x in sorted(p2.items()):
            rid = x.get("request_id")
            if not rid:
                continue
            if rid not in asked_ids:
                self.dec(stage, "planner", "fix_request", request_id=rid, object_id=oid, agent={"value": {"what": x["what"]}, "agreed": None, "frames": x.get("frames", [])},
                         reason=f"{str(x.get('note', ''))[:400]} | to cause stage P2 | {self.why}")
            if oid in reauthor or oid in replaced or oid in in_host or (oid in mesh_new and oid not in refused):
                applied.append({"request_id": rid})
                ended.append(f"{rid} applied")
            else:
                self.dec("P2", "builder", "fix_request", request_id=rid, result="refused", evidence_ids=[rw], reason="builder: " + refused.get(oid, "")[:300] + " (the object keeps its present state)")
                ended.append(f"{rid} refused (builder: not built)")
        for oid in refused:
            if oid not in self.choices["parts"] and oid not in self.choices["meshes"]:
                self.choices["not_built"][oid] = refused[oid]
        for oid in changed:                                    # a box the measure stage changed is authored again with its present choice
            if oid not in reauthor and oid in self.choices["parts"]:
                ch = self.choices["parts"][oid]                 # same program, the new box (its obj is rebuilt for the program)
                reauthor[oid] = dict(ch, args=dict(ch["args"], obj=self.build_ctx(oid, int(ch.get("turn_deg", 0))))) if ch.get("part") == "program" else ch
            elif oid in self.choices["meshes"] and oid not in mesh_new:
                self.make_meshes([oid], r + 1, "P5")            # same mesh, placed again in the new box
        for oid, ch in reauthor.items():
            self.choices["parts"][oid] = ch
            self.choices["not_built"].pop(oid, None)
        self.save_choices()
        self.save_loop()
        self._stage = "P2"
        self._r2_reqs = applied
        st0 = store.load(self.room)
        self.p2(round_no=r + 1, reauthor=reauthor)
        self._stage = "P5"
        st1 = store.load(self.room)                            # the 5a check 'stale set by a write-back', on the newest round
        rewritten = set(reauthor) | set(replaced) | (set(mesh_new) - set(refused)) | {o for o in changed if o in self.choices["meshes"]}   # parts re-authored + meshes placed again
        stale = sorted(o["id"] for o in st1["objects"] if (o.get("look") or {}).get("stale"))
        bj = self.room / "build" / f"v{st1['room']['mjcf_version']}" / "mjcf" / "BUILD.json"
        chk = {"round": r, "requests": [q["request_id"] for q in applied], "version_before": st0["room"]["version"], "version_after": st1["room"]["version"],
               "rewritten_objects": sorted(rewritten), "look_stale_after_write_back": stale,
               "pass_stale_exactly_rewritten": stale == sorted(o for o in rewritten if any(x["id"] == o and x.get("look") for x in st_before["objects"])),
               "delivery_ready_reasons": store.delivery_ready(st1, self.room),
               "md5_source_changed": st0["room"].get("md5_source") != st1["room"].get("md5_source"),
               "build_md5_source_equals_state": json.loads(bj.read_text()).get("md5_source") == st1["room"].get("md5_source") if bj.exists() else None,
               "look_gate_open_after_write_back": store.look_may_start(st1)}
        (self.room / "evidence" / "checks").mkdir(parents=True, exist_ok=True)
        (self.room / "evidence" / "checks" / "stale_by_write_back.json").write_text(json.dumps(chk, indent=1, sort_keys=True) + "\n")
        return ended, sorted(set(reauthor) | set(replaced) | (set(mesh_new) - set(refused)))

    # ------------------------------------------------------------------ report
    def report(self):
        s = store.load(self.room)
        c = self.ag.counts()
        bt = self.built_table()
        L = [f"# {self.run.name} - loop report (harness with role agents {self.ag.label}; Codex subscription)", "",
             f"stop: {self.loop.get('stop')}", f"active wall: {self.active_s():.0f} s; room version v{s['room']['version']}; settled on v{(s.get('settled') or {}).get('on_version')}; MJCF v{s['room'].get('mjcf_version')} Blender v{s['room'].get('blend_version')}",
             f"agent calls: {c['total']} (by role {json.dumps(c['by_role'])}), mock answers {c['mock']}, tokens in {c['tokens_in']} out {c['tokens_out']}",
             "in-loop photo check: none (the judge tool and its prompt are not called inside the run); in-loop walk frames = " + str(self.walk_frames) + " (disjoint from the judge's)", "",
             f"generated meshes (S14): {json.dumps({k: v for k, v in (self.loop.get('mesh') or {}).items() if k != 'generated'})}; objects {sorted((self.loop.get('mesh') or {}).get('generated', {}))}", "",
             "role prompts replaced during the run (resume with a code fix): " + json.dumps((json.loads((self.run / "prompts" / "PROMPTS.md5.json").read_text()).get("replaced") or "none")), "",
             "No photo verdict was made inside the run. The whole-room judge on the 30 frames runs after this report (launcher).", "",
             "## rounds", "| round | version | fix requests | ended | rebuilt | stop |", "|---|---|---|---|---|---|"]
        for x in self.loop["rounds"]:
            L.append(f"| {x['round']} | v{x['version']} | {x['fixes']} | {'; '.join(x['ended'])} | {', '.join(x['rebuilt'])} | {x['stop'] or ''} |")
        L += ["", "## objects", "| object | built part | end state | why not built |", "|---|---|---|---|"]
        for o in s["objects"]:
            b = bt[o["id"]]
            L.append(f"| {o['id']} | {b['built'] or '-'} | {o.get('end_state')} | {b.get('why', '')[:160]} |")
        L += ["", "## add proposals (S1 clusters without a box; every one answered by the planner)", "| cluster | answer | why |", "|---|---|---|"]
        ans = self.choices.get("add_answers") or {}
        for p_ in self.proposals():
            r = ans.get(p_["cluster"]) or {"answer": "NOT ANSWERED", "why": ""}
            L.append(f"| {p_['cluster']} | {r['answer']} | {r['why'][:160]} |")
        L += ["", "## open user rows (judge-side only: never shown to an agent)", "| row | words | objects | end state |", "|---|---|---|---|"]
        for d in s["user_defects"]:
            L.append(f"| {d['id']} | {d['words']} | {', '.join(d.get('object_ids') or [])} | {d['end_state']} |")
        L += ["", "## limits", *[f"- {x}" for x in s["room"].get("limits_hit") or []]]
        (self.run / "LOOP_REPORT.md").write_text("\n".join(L) + "\n")
        try:
            from . import checks
            checks.final(self)
        except Exception as e:  # noqa: BLE001 - the 5a check list is a reader of this run too; its failure is reported, not hidden
            (self.run / "LOOP_REPORT.md").open("a").write(f"\nchecks.final (the 5a check list) raised: {e!r}\n")
            self.log("checks.final raised:", repr(e))

    # ------------------------------------------------------------------ driver
    def _mark(self, step):
        track.dump(self.room)
        self.done.append(step)
        self.steps_file.parent.mkdir(parents=True, exist_ok=True)
        self.steps_file.write_text(json.dumps(self.done) + "\n")
        self.save_loop()

    def go(self, until=None):
        cap = float(self.env.get("HARNESS_WALL_CAP_S", "21600"))
        plan = [("p0", self.p0), ("p1", self.p1), ("p2", self.p2), ("gate", self.gate)]   # gate = P4 must refuse before the settle (5a check, kept)
        for name, fn in plan:
            if name not in self.done:
                self.log(f"=== step {name}")
                self._stage = "P2" if name == "gate" else name.upper()
                fn()
                self._mark(name)
            if name == "p0" and "p2" not in self.done:
                self.props_start()                              # prop lane beside P1 / the builder
            if until == name:
                return True
        r = 1
        while True:
            for name, fn in ((f"p3_r{r}", lambda: self.p3(r)), (f"p4_r{r}", lambda: self.p4(r))):
                if name not in self.done:
                    if self.active_s() >= cap:
                        self.loop["stop"] = f"hard wall cap {cap:.0f} s reached before {name}: the last version is NOT settled / rendered"
                        self.log("STOP:", self.loop["stop"])
                        self.report()
                        self._mark("report")
                        return True
                    self.log(f"=== step {name}")
                    self._stage = name[:2].upper()
                    fn()
                    self._mark(name)
                if until == name:
                    return True
            name = f"p5_r{r}"
            if name not in self.done:
                self.log(f"=== step {name}")
                stop = self.p5_round(r)
                self._mark(name)
            else:
                stop = next((x["stop"] for x in self.loop["rounds"] if x["round"] == r), None)
            if until == name:
                return True
            if stop:
                self.log("loop stop:", stop)
                break
            r += 1
        if "report" not in self.done:
            self.log("=== step report")
            self.report()
            self._mark("report")
        return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness.orchestrate.loop")
    ap.add_argument("run_dir")
    ap.add_argument("--until")
    ns = ap.parse_args(argv)
    try:
        ok = AgentRun(ns.run_dir).go(ns.until)
    except agents.BudgetStop as e:
        print("STOP (budget):", e, flush=True)
        return 4
    except P3OverBudget as e:
        print("STOP (P3 FAIL, over its time budget; recorded in evidence/tests/_room/p3_round*.json):", e, flush=True)
        return 5
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
