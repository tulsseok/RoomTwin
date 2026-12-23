"""harness/state/order.py - the order rule (code, not an agent): object order from the relation tree.

Object order = topological order of state.relations (host before rider / content / attached item), ties by object id.
Deterministic: the same pack gives the same order on every run because the order depends only on the SET of object ids
and relation rows - not on list order, dict order, hash seed or time. A general rule: no per-scene list, no hash of the
scene. 0 model calls; standard library only.
"""
from __future__ import annotations

import heapq


class OrderError(ValueError):
    pass


def compute_order(state):
    """Kahn's algorithm with a min-heap on the object id. Edges: relation "host" -> "item" for every relation whose
    "status" is not rejected_by_test (a candidate still orders the build: its host must exist before it is tested).
    Reads objects[] "id" only. A cycle is an error naming its members (stage-1 relation data wrong -> cause owner)."""
    ids = sorted(o["id"] for o in state.get("objects", []))
    edges = sorted({(r["host"], r["item"]) for r in state.get("relations", [])
                    if r["status"] != "rejected_by_test"})
    indeg = {i: 0 for i in ids}
    out = {i: [] for i in ids}
    for h, it in edges:
        if h not in indeg or it not in indeg:
            raise OrderError(f"relation {h} -> {it} names an unknown object")
        out[h].append(it)
        indeg[it] += 1
    heap = [i for i in ids if indeg[i] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        i = heapq.heappop(heap)
        order.append(i)
        for j in out[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(heap, j)
    if len(order) != len(ids):
        raise OrderError(f"relation cycle among {sorted(set(ids) - set(order))}")
    return order


def write_order(room_dir):
    """Run the rule on <room>/state.json and store state.order through the single writer (role order_rule)."""
    from . import store
    order = compute_order(store.load(room_dir))
    store.apply_patch(room_dir, "order_rule", [{"path": ["order"], "value": order}])
    return order
