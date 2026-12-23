"""harness/state/boundary.py - the stage-boundary check.

Inside a stage the roles work freely; at its end this check asks whether information was passed on AND used (a record
nobody reads later is what it prevents). stage_end refuses a stage end (raises StageRefused with every reason) when
  1 the stage's section of memory.md is missing (an explicit "none" is a section) or over the limit;
  2 no decisions row op = mem_read exists for this stage (the role did not say which facts it used), or the row names
    a fact id that memory.md does not hold (P0 on a fresh room has nothing to read: "none apply" is still required);
  3 a fix_request row has no end (applied | refused-with-evidence);
  4 the state on disk does not pass the write check.
It adds no row and changes no file: a refusal leaves the stage open. 0 model calls.
"""
from __future__ import annotations

from . import decisions, memory, schema, store


class StageRefused(RuntimeError):
    def __init__(self, stage, reasons):
        self.stage, self.reasons = stage, list(reasons)
        super().__init__(f"stage {stage} end refused: " + "; ".join(self.reasons))


def stage_end(room_dir, stage):
    if stage not in decisions.STAGES:
        raise ValueError(stage)
    why = []
    try:
        sections = memory.read(room_dir)
        if stage not in sections:
            why.append(f"memory.md has no section {stage} (write the facts or an explicit 'none')")
        else:
            why += memory.check_section(stage, sections[stage])
        known = {f["id"] for fs in sections.values() for f in fs}
    except memory.MemoryRefused as e:
        why.append(str(e))
        known = set()
    rows = decisions.read(room_dir)
    reads = [r for r in rows if r["op"] == "mem_read" and r["stage"] == stage]
    if not reads:
        why.append(f"no mem_read row for {stage}: the role did not name the memory facts it used")
    for r in reads:
        if isinstance(r["fact_ids"], list):
            unknown = sorted(set(r["fact_ids"]) - known)
            if unknown:
                why.append(f"mem_read names facts that memory.md does not hold: {unknown}")
    pending = decisions.open_fix_requests(rows)
    if pending:
        why.append(f"{len(pending)} fix_request row(s) without an end: {pending}")
    try:
        schema.check_state(store.load(room_dir), room_dir)
    except (schema.StateError, FileNotFoundError) as e:
        why.append(str(e))
    if why:
        raise StageRefused(stage, why)
    return {"stage": stage, "memory_facts": len(sections[stage]), "mem_read_rows": len(reads)}
