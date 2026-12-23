"""harness/state/decisions.py - <room>/decisions.jsonl, append-only.

Row = {t, role, model, stage, object_id, op, agent {value, agreed, frames}, code {value, certainty}, final_by, reason,
evidence_ids[], before_version, after_version}; closed op and final_by lists. "stage" (P0..P5) is needed by two readers:
the boundary check (mem_read per stage) and the planner (cause-stage routing).
Two row kinds carry extra keys, each with its reader in boundary.stage_end:
  op mem_read    : "fact_ids" = list of memory fact ids used, or the string "none apply"
  op fix_request : "request_id"; the request row has no "result"; its end row repeats the request_id with
                   "result" in applied | refused, and "refused" is valid only with evidence_ids of the contradicting
                   test / re-measurement (a request an agent makes after watching the simulation is never ignored).
Readers of the file: planner, photo checker (ops only), final report, boundary.stage_end.
0 model calls; standard library only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

OPS = ("add", "split", "drop", "propose_kind", "set_kind", "set_relation", "set_param", "set_look", "fix_request",
       "recheck_measure", "mem_read", "revert", "end_state")
FINAL_BY = ("code", "agent", "crosscheck", "prior")
STAGES = ("P0", "P1", "P2", "P3", "P4", "P5")
KEYS = {"t", "role", "model", "stage", "object_id", "op", "agent", "code", "final_by", "reason", "evidence_ids",
        "before_version", "after_version", "fact_ids", "request_id", "result"}


class DecisionRefused(ValueError):
    pass


def path(room_dir):
    return Path(room_dir) / "decisions.jsonl"


def read(room_dir):
    p = path(room_dir)
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def append(room_dir, row, now=None):
    """Validate and append one row. The file is only ever appended to."""
    row = dict(row)
    bad = sorted(set(row) - KEYS)
    if bad:
        raise DecisionRefused(f"keys without a reader: {bad}")
    if row.get("op") not in OPS:
        raise DecisionRefused(f"op '{row.get('op')}' not in the closed list")
    if row.get("stage") not in STAGES or not row.get("role"):
        raise DecisionRefused("row needs role and stage P0..P5")
    if "final_by" in row and row["final_by"] not in FINAL_BY:
        raise DecisionRefused(f"final_by '{row['final_by']}'")
    if row["op"] == "mem_read":
        f = row.get("fact_ids")
        if not (f == "none apply" or (isinstance(f, list) and f and all(isinstance(x, str) for x in f))):
            raise DecisionRefused("mem_read needs fact_ids = [ids...] or 'none apply'")
    if row["op"] == "fix_request":
        if not row.get("request_id"):
            raise DecisionRefused("fix_request needs request_id")
        res = row.get("result")
        if res is not None:
            if res not in ("applied", "refused"):
                raise DecisionRefused("fix_request result must be applied | refused")
            if row["request_id"] not in {r["request_id"] for r in read(room_dir)
                                         if r["op"] == "fix_request" and "result" not in r}:
                raise DecisionRefused(f"end row for unknown request {row['request_id']}")
            if res == "refused" and not row.get("evidence_ids"):
                raise DecisionRefused("a fix_request is refused only with the evidence_id of the test or "
                                      "re-measurement that contradicts it")
    row.setdefault("t", time.strftime("%Y-%m-%dT%H:%M:%S") if now is None else now)
    p = path(room_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return row


def open_fix_requests(rows):
    """request ids that have a request row and no end row."""
    asked = [r["request_id"] for r in rows if r["op"] == "fix_request" and "result" not in r]
    ended = {r["request_id"] for r in rows if r["op"] == "fix_request" and "result" in r}
    return [i for i in asked if i not in ended]
