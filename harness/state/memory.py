"""harness/state/memory.py - <room>/memory.md, the shared scene memory.

Facts that later stages must not forget are passed on through this file, and every stage has to READ it, not only write
it: a note nobody reads is useless. Rule:
  - one section per stage P0-P5, at most MAX_FACTS one-line facts, each = id | text | ids | evidence id; an explicit
    "none" is allowed; WRITTEN by the role that ran the stage at stage end (write_section); a replaced fact goes to
    evidence/memory_log.jsonl;
  - READ: role_input() returns ALL sections and is what the harness puts into every role's input at stage start; the
    role answers with a decisions row op = mem_read naming the fact ids it used or "none apply";
  - boundary.stage_end refuses a stage whose section is missing / too long or that has no mem_read row.
Memory carries facts for agents only; no number in it is read by code. File format:
  ## P1
  - P1-01 | the fridge box is cut by the frame edge in every frame | ids: Refrigerator0 | ev: measure/Refrigerator0.json
  ## P2
  none
0 model calls; standard library only.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .decisions import STAGES

MAX_FACTS = 10          # at most 10 lines per stage: short enough that every role really reads it
MAX_CHARS = 300         # [arbitrary] one fact = one line; longer text belongs in evidence/
HEAD = "# room memory - at most 10 one-line facts per stage; written at stage end, read at every stage start\n"
FACT = re.compile(r"^- (P[0-5]-\d\d) \| (.+?) \| ids: (.*?) \| ev: (.*)$")


class MemoryRefused(ValueError):
    pass


def path(room_dir):
    return Path(room_dir) / "memory.md"


def parse(text):
    """-> {stage: [fact dicts]} for the sections present ("none" -> []). Raises on a line that is not a fact."""
    out, cur = {}, None
    for n, ln in enumerate(text.splitlines(), 1):
        if ln.startswith("## "):
            cur = ln[3:].strip()
            if cur not in STAGES or cur in out:
                raise MemoryRefused(f"memory.md:{n}: section '{cur}' unknown or repeated")
            out[cur] = []
        elif cur is None or not ln.strip() or ln.strip() == "none":
            continue
        else:
            m = FACT.match(ln)
            if not m:
                raise MemoryRefused(f"memory.md:{n}: not a fact line: {ln[:60]}")
            out[cur].append({"id": m.group(1), "text": m.group(2), "ids": [x for x in m.group(3).split(",") if x],
                             "evidence_id": m.group(4).strip()})
    return out


def read(room_dir):
    p = path(room_dir)
    return parse(p.read_text(encoding="utf-8")) if p.exists() else {}


def _render(sections):
    out = [HEAD]
    for st in STAGES:
        if st not in sections:
            continue
        out.append(f"## {st}")
        out += [f"- {f['id']} | {f['text']} | ids: {','.join(f['ids'])} | ev: {f['evidence_id']}"
                for f in sections[st]] or ["none"]
    return "\n".join(out) + "\n"


def check_section(stage, facts):
    errs = []
    if stage not in STAGES:
        errs.append(f"stage '{stage}'")
    if len(facts) > MAX_FACTS:
        errs.append(f"{stage}: {len(facts)} facts > {MAX_FACTS}")
    seen = set()
    for f in facts:
        if not re.fullmatch(rf"{stage}-\d\d", f.get("id", "")) or f["id"] in seen:
            errs.append(f"fact id '{f.get('id')}' must be {stage}-NN and unique")
        seen.add(f.get("id"))
        t = f.get("text", "")
        if not t.strip() or "\n" in t or "|" in t or len(t) > MAX_CHARS:
            errs.append(f"{f.get('id')}: text must be one line without '|', 1..{MAX_CHARS} chars")
        if any(("," in x or "|" in x or not x) for x in f.get("ids", [])):
            errs.append(f"{f.get('id')}: bad object / relation id")
    return errs


def write_section(room_dir, stage, facts, role, now=None):
    """Stage-end write of one section (facts = [] writes the explicit 'none'). Replaced or removed facts are appended
    to evidence/memory_log.jsonl (reader: final report / a later look-up; nothing is lost)."""
    facts = [{"id": f["id"], "text": f["text"].strip(), "ids": list(f.get("ids", [])),
              "evidence_id": f.get("evidence_id", "")} for f in facts]
    errs = check_section(stage, facts)
    if errs:
        raise MemoryRefused("; ".join(errs))
    sections = read(room_dir)
    new = {f["id"]: f for f in facts}
    gone = [f for f in sections.get(stage, []) if new.get(f["id"]) != f]
    if gone:
        log = Path(room_dir) / "evidence" / "memory_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            for f in gone:
                fh.write(json.dumps({"t": now or time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "role": role,
                                     "replaced": f}, sort_keys=True, ensure_ascii=False) + "\n")
    sections[stage] = facts
    path(room_dir).parent.mkdir(parents=True, exist_ok=True)
    path(room_dir).write_text(_render(sections), encoding="utf-8")
    return [f["id"] for f in facts]


def role_input(room_dir):
    """THE reader: the text of all sections, put into every role's input at stage start (forward stages read the
    earlier ones; a stage re-entered on a return reads the later ones too). '' when nothing is written yet."""
    sections = read(room_dir)
    return _render(sections) if sections else ""


def fact_ids(room_dir):
    return {f["id"] for fs in read(room_dir).values() for f in fs}
