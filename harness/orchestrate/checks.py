"""harness/orchestrate/checks.py - the checks of a finished run + the final
report reader + the time table per stage. 0 model calls; nothing here changes the state.

final(run) writes <run>/DRYRUN_CHECKS.json (one row per check: pass true / false + the evidence it read),
<run>/TIME_TABLE.md and <run>/REPORT.md. A FAIL is written as a FAIL; no check edits what it reads.
Reader id "final_report" (schema.READER_IDS) = report_view(): room id, switches, limits_hit, relations
status, user_defects (every row with its end_state), kind_status, skill_used + admission_id, interaction_rank,
end_state.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from harness.state import decisions, memory, schema, store

from . import track


def report_view(room_dir):
    s = track.state_for(room_dir, "final_report")
    room = s["room"]
    out = {"room": room["id"], "version": room["version"], "switches": {"methods": dict(room["switches"]["methods"].items()), "skills": room["switches"]["skills"]},
           "limits_hit": list(room.get("limits_hit") or []),
           "relations": [{"id": r["id"], "status": r["status"]} for r in s["relations"]],
           "user_defects": [{"id": d["id"], "words": d["words"], "object_ids": list(d.get("object_ids") or []), "frames": list(d.get("frames") or []), "end_state": d["end_state"]} for d in s["user_defects"]],
           "objects": []}
    for o in s["objects"]:
        ir = o.get("interaction_rank")
        out["objects"].append({"id": o["id"], "kind_status": o.get("kind_status"), "end_state": o.get("end_state"),
                               "rank": ir["v"] if ir else None, "rank_provenance": ir["provenance"] if ir else None,
                               "skills": [f"{x['skill']}:{x['admission_id']}" for x in (o.get("skill_used") or [])]})
    return out


def time_table(room_dir):
    rows = [json.loads(ln) for ln in (Path(room_dir) / "evidence" / "cost.jsonl").read_text().splitlines() if ln.strip()]
    per = {}
    for r in rows:
        d = per.setdefault(r["stage"], {"wall_s": 0.0, "sim_s": 0.0, "steps": 0, "tokens": 0})
        d["wall_s"] += r["wall_s"]; d["sim_s"] += r["sim_s"]; d["steps"] += 1; d["tokens"] += r["tokens_in"] + r["tokens_out"]
    return rows, per


def missing_add_route(rows):
    """(pass True | False | None, evidence) from decisions rows. A P5 'missing' verdict =
    a P5 fix_request whose value is an add (op "add") or names what "missing". Pass = every such request was sent to
    cause stage P1 (or P2 for a code-filed new object) and ended: a later fix_request row with a result, or a P1 "add" row
    for its new id. None = no such verdict in this run (not exercised). Pure."""
    def val(r):
        return ((r.get("agent") or {}).get("value") or {}) if isinstance((r.get("agent") or {}).get("value"), dict) else {}
    miss = [r for r in rows if r.get("op") == "fix_request" and r.get("stage") == "P5" and "result" not in r
            and (val(r).get("op") == "add" or val(r).get("what") == "missing")]
    if not miss:
        return None, {"why": "not exercised: no P5 'missing' verdict in this run", "cap_order": "not exercised"}
    ended_ids = {r.get("request_id") for r in rows if r.get("op") == "fix_request" and "result" in r}
    added = {r.get("object_id") for r in rows if r.get("op") in ("add", "split")}
    per = []
    for r in miss:
        v = val(r)
        to = re.search(r"to cause stage (P\d)", str(r.get("reason", "")))
        per.append({"request_id": r.get("request_id"), "new_id": v.get("new_id"), "to": to.group(1) if to else None,
                    "ended": r.get("request_id") in ended_ids or (v.get("new_id") in added if v.get("new_id") else False)})
    ok = all(p["to"] in ("P1", "P2") and p["ended"] for p in per)
    return ok, {"missing_verdicts": len(per), "not_ended_or_not_routed": [p for p in per if not (p["to"] in ("P1", "P2") and p["ended"])][:20],
                "cap_order": "not exercised (no candidate cap hit is recorded as a row)"}


def final(run):
    room = run.room
    state = store.load(room)
    rep = report_view(room)
    track.dump(room)
    checks = []

    def add(name, ok, **ev):
        # ok None = not exercised in this run (listed under not_exercised, not under failed)
        checks.append(dict(check=name, **{"pass": None if ok is None else bool(ok)}, **ev))

    # 1 state valid (current + every saved version)
    bad = []
    for f in [room / "state.json"] + sorted((room / "state_history").glob("v*.json")):
        try:
            schema.check_state(json.loads(f.read_text()), room if f.name == "state.json" else None)
        except Exception as e:  # noqa: BLE001
            bad.append({"file": f.name, "error": str(e)[:300]})
    add("state valid (current + every saved version)", not bad, versions=len(list((room / "state_history").glob("v*.json"))) + 1, errors=bad)
    # 2 every field read
    reads = json.loads((room / "evidence" / "checks" / "field_reads.json").read_text())
    present = sorted(track.leaves_of(state))
    internal = ("state_store", "state_check", "delivery_check", "look_start_check", "admission_ref_check")
    # a field with no consumer by design (schema.NO_READER, with its reason) or read only by the store /
    # schema / delivery walks (not recorded by track.py, see note) is listed, not counted as unread
    by_design = {p: schema.no_reader(p) for p in present if not reads.get(p) and not schema.readers_of(p) and schema.no_reader(p)}
    internal_only = [p for p in present if not reads.get(p) and schema.readers_of(p) and set(schema.readers_of(p)) <= set(internal)]
    unread = [p for p in present if not reads.get(p) and p not in by_design and p not in internal_only]
    listed_not_seen = {}
    for p in present:
        want = [r for r in schema.readers_of(p) if r not in internal]
        miss = [r for r in want if r not in reads.get(p, {})]
        if miss:
            listed_not_seen[p] = miss
    add("every field present in the state was read by at least one reader in this run", not unread, fields_present=len(present), unread=unread,
        note="recorded by track.py inside the real reader calls (S1, build_mjcf, S3, build_blend, order_rule, measure_ops, planner / builder / final_report / method_entry stand-ins); "
             "store / schema internal walks are not counted",
        readers_named_in_schema_that_did_not_read=listed_not_seen, unread_by_design=by_design, read_by_internal_walk_only=internal_only)
    # 3 memory read + written by every stage
    sec = memory.read(room)
    rows = decisions.read(room)
    mem = {}
    for st in decisions.STAGES:
        rr = [r for r in rows if r["op"] == "mem_read" and r["stage"] == st]
        mem[st] = {"section": st in sec, "facts": len(sec.get(st, [])), "mem_read_rows": len(rr),
                   "rows_naming_facts": sum(1 for r in rr if isinstance(r["fact_ids"], list)),
                   "role_input_files": len(list((room / "evidence" / "role_inputs").glob(f"{st}_*.md")))}
    add("memory read + written by every stage", all(v["section"] and v["mem_read_rows"] > 0 and v["role_input_files"] > 0 for v in mem.values()), per_stage=mem,
        note="the stand-in names facts by a fixed rule; whether an agent USES a fact is not shown by a script")
    # 4 P4 refuses before the settled version
    g = json.loads((room / "evidence" / "checks" / "p4_gate_before_settle.json").read_text())
    add("P4 refuses before the settled version (S11 gate, store look write, build_blend)", g["pass"], evidence="checks/p4_gate_before_settle.json",
        s11_gate=g["s11_gate"][:90], store=g["store_look_write"][:90], build_blend=g["build_blend"][:90])
    # 5 MJCF and Blender from one version
    v = state["room"]["version"]
    ready = store.delivery_ready(state, room)
    bj = json.loads((room / "build" / f"v{v}" / "mjcf" / "BUILD.json").read_text()) if (room / "build" / f"v{v}" / "mjcf" / "BUILD.json").exists() else {}
    bl = sorted((room / "build" / f"v{v}" / "blend").glob("BLEND_*.json")) if (room / "build" / f"v{v}" / "blend").exists() else []
    bld = json.loads(bl[-1].read_text()) if bl else {}
    # after P4 the MJCF takes the render's look (s2.apply_blend_look: look attributes only); the render read
    # the scene recorded as look_after_p4.scene_sha256_before
    same = bld.get("scene_sha256") in {bj.get("scene_sha256"), (bj.get("look_after_p4") or {}).get("scene_sha256_before")}
    add("MJCF and Blender from one version (delivery check)", not ready and bool(bld) and same,
        room_version=v, mjcf_version=state["room"].get("mjcf_version"), blend_version=state["room"].get("blend_version"),
        settled_on=(state.get("settled") or {}).get("on_version"), delivery_reasons=ready, same_scene_sha=same)
    # 6 stale set by a write-back
    sf = room / "evidence" / "checks" / "stale_by_write_back.json"
    if sf.exists():
        s = json.loads(sf.read_text())
        add("stale set by a write-back (a builder rewrite after the look fit marks exactly that object's look stale; cleared by the refit)",
            s["pass_stale_exactly_rewritten"] and bool(s["delivery_ready_reasons"]) and not any((o.get("look") or {}).get("stale") for o in state["objects"]),
            rewritten=s["rewritten_objects"], stale_after=s["look_stale_after_write_back"], delivery_blocked_then=len(s["delivery_ready_reasons"]),
            look_gate_closed_after_write_back=not s["look_gate_open_after_write_back"])
        add("stale-cache case: the rewritten source fragment is what the next build used (md5 of <room>/source changed and equals the build's)",
            s["md5_source_changed"] and s["build_md5_source_equals_state"], note="the runner keeps no GLB / texture cache; the only cache-like key is room.md5_source",
            named_fixture_stale_glb="NOT run (no GLB path in this runner)")
    else:
        add("stale set by a write-back", False, why="no round 2 ran: no write-back after a look fit happened")
    # 7 fix_request rows all ended
    fr = [r for r in rows if r["op"] == "fix_request"]
    asked = [r for r in fr if "result" not in r]
    ended = [r for r in fr if "result" in r]
    add("every fix_request ended (applied | refused with evidence)", not decisions.open_fix_requests(rows) and all(r.get("evidence_ids") for r in ended if r["result"] == "refused"),
        asked=len(asked), applied=sum(1 for r in ended if r["result"] == "applied"), refused=[{"id": r["request_id"], "evidence": r.get("evidence_ids"), "why": r.get("reason")} for r in ended if r["result"] == "refused"])
    # 8 decisions.jsonl complete
    by = {}
    for r in rows:
        by.setdefault(r["op"], set()).add(r.get("object_id"))
    built = [o["id"] for o in state["objects"] if o.get("parts")]
    miss = {"parts without a set_param row": [i for i in built if i not in by.get("set_param", set())],
            "kind without a set_kind row": [o["id"] for o in state["objects"] if o.get("kind") and o["id"] not in by.get("set_kind", set())],
            "look without a set_look row": [o["id"] for o in state["objects"] if o.get("look") and o["id"] not in by.get("set_look", set())],
            "end_state without an end_state row": [o["id"] for o in state["objects"] if o.get("end_state") and o["id"] not in by.get("end_state", set())],
            "objects with no end_state": [o["id"] for o in state["objects"] if not o.get("end_state")],
            "user rows without an end_state row": [d["id"] for d in state["user_defects"] if d["end_state"] not in ("unmapped", "not_attempted_budget", "not_checked") and d["id"] not in by.get("end_state", set())],
            "added objects without an add / split row": [o["id"] for o in state["objects"] if o["id"] not in {x["id"] for x in json.loads((room / "state_history" / "v1.json").read_text())["objects"]}
                                                         and o["id"] not in (by.get("add", set()) | by.get("split", set()))],
            "stages without a row": [st for st in decisions.STAGES if not any(r["stage"] == st for r in rows)]}
    add("decisions.jsonl complete (every part, kind, look, end state, added object and stage has its row)", not any(miss.values()), rows=len(rows), ops={k: len(v) for k, v in sorted(by.items())}, missing=miss)
    # 9 what a "missing" verdict led to, from the run's own decisions rows (missing_add_route); the cap-order half is not
    # exercised by any run and is said so.
    ok9, ev9 = missing_add_route(rows)
    add("P5 'missing' verdicts end as add proposals delivered to P1 and ended (cap order not checked here)", ok9, **ev9)
    trows, per = time_table(room)
    doc = {"run": str(run.run), "room_version": v, "model_calls": 0, "checks": checks, "passed": sum(1 for c in checks if c["pass"]),
           "failed": [c["check"] for c in checks if c["pass"] is False], "not_exercised": [c["check"] for c in checks if c["pass"] is None],
           "time_per_stage": per, "report_view": rep}
    (run.run / "DRYRUN_CHECKS.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    tt = ["# time per stage - scripted parts (0 model calls; tokens 0)", "", "| stage | wall s | simulated s | steps |", "|---|---|---|---|"]
    for st in decisions.STAGES:
        if st in per:
            tt.append(f"| {st} | {per[st]['wall_s']:.1f} | {per[st]['sim_s']:.1f} | {per[st]['steps']} |")
    tt += [f"| all | {sum(p['wall_s'] for p in per.values()):.1f} | {sum(p['sim_s'] for p in per.values()):.1f} | {len(trows)} |", "", "| stage | step | role | wall s | sim s |", "|---|---|---|---|---|"]
    tt += [f"| {r['stage']} | {r['step']} | {r['role']} | {r['wall_s']} | {r['sim_s']} |" for r in trows]
    (run.run / "TIME_TABLE.md").write_text("\n".join(tt) + "\n")
    na = json.loads((room / "evidence" / "not_admitted.json").read_text())
    md = [f"# stage runner report - {rep['room']} v{rep['version']} (scripted parts: 0 model calls)", "",
          "Skills used WITHOUT a PASS admission (everything they made is estimated): " + ", ".join(f"{k} ({v['record']})" for k, v in na.items()), "",
          "Switches: " + json.dumps(rep["switches"]), "", "Limits hit:"] + [f"- {x}" for x in rep["limits_hit"]] + ["", "## checks", "| check | result |", "|---|---|"]
    md += [f"| {c['check']} | {'NOT EXERCISED' if c['pass'] is None else ('PASS' if c['pass'] else 'FAIL')} |" for c in checks]
    md += ["", "## objects", "| object | end state | kind status | rank | admitted skills |", "|---|---|---|---|---|"]
    md += [f"| {o['id']} | {o['end_state']} | {o['kind_status']} | {o['rank']} | {', '.join(o['skills'])} |" for o in rep["objects"]]
    md += ["", "## relations", "| relation | status |", "|---|---|"] + [f"| {r['id']} | {r['status']} |" for r in rep["relations"]]
    md += ["", "## open user rows", "| row | words | objects | end state |", "|---|---|---|---|"]
    md += [f"| {d['id']} | {d['words'][:60]} | {', '.join(d['object_ids'])} | {d['end_state']} |" for d in rep["user_defects"]]
    (run.run / "REPORT.md").write_text("\n".join(md) + "\n")
    track.dump(room)
    run.log(f"checks: {doc['passed']} pass, {len(doc['failed'])} fail: {doc['failed']}")
    return doc
