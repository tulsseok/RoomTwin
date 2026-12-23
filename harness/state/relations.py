"""harness/state/relations.py - P0 loader: stage-1 pack -> state.objects ids + state.relations[] candidates.

P0 input = the stage-1 list + boxes + masks + relation candidates (supports / contains / attached-to), frozen;
relations[] = one list, one owner (objects carry no second copy). Pack = twin/measure/stage1_pack.py
pack.json (schema twin.measure.stage1_pack/5): objects{id: {category, relations: [{relation, role, other}]}}.
Mapping stage-1 relation words -> relation types. Only the unambiguous one is mapped here:
  supported_by (role source = the item, other = the host, host is an object of the pack) -> supports
belongs_to (chair of a table setting), tucked_under (chair under table, sink in counter), against (wall) and clashes are
NOT mapped - which of them is a "contains" / "attached_to" candidate is not settled by the word alone; they are counted
in the returned "unmapped" so nothing is dropped silently.
Relation ids are content-made (type:host>item), so the same pack gives the same ids. 0 model calls.
"""
from __future__ import annotations

PACK_TO_TYPE = {"supported_by": "supports"}


def from_pack(pack_doc):
    """-> {"objects": [{"id","label"}], "relations": [...], "unmapped": {relation word: count}} (sorted, no time)."""
    objs = pack_doc["objects"]
    ids = sorted(objs)
    rels, unmapped = {}, {}
    for oid in ids:
        for r in objs[oid].get("relations", []):
            if r.get("role") != "source":
                continue                                   # each edge is stored on both ends; read it once
            typ = PACK_TO_TYPE.get(r["relation"])
            if typ is None or r["other"] not in objs:
                key = r["relation"] if typ is None else f"{r['relation']}:host_not_an_object"
                unmapped[key] = unmapped.get(key, 0) + 1
                continue
            rid = f"{typ}:{r['other']}>{oid}"
            rels[rid] = {"id": rid, "type": typ, "host": r["other"], "item": oid, "source": "stage1",
                         "status": "candidate"}
    return {"objects": [{"id": i, "label": str(objs[i].get("category", ""))} for i in ids],
            "relations": [rels[k] for k in sorted(rels)], "unmapped": dict(sorted(unmapped.items()))}


def p0_patch(pack_doc):
    """The P0 patch for store.apply_patch(room, "p0", ...)."""
    d = from_pack(pack_doc)
    return ([{"path": ["objects", o["id"]], "value": o} for o in d["objects"]]
            + [{"path": ["relations", r["id"]], "value": r} for r in d["relations"]]), d["unmapped"]
