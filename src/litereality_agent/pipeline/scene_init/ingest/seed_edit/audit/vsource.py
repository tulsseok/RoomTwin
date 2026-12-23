"""seed_edit audit: candidate source V (VLM proposals are allowed as candidates, the scan evidence decides).
MEASUREMENT ONLY, no model call.

V = boxes proposed outside the audit (e.g. a relation graph from plain photos: ADD clusters and position corrections).
candidates.build(extra=...) enters each as an object candidate of the N type (parent none), so the energy,
selection and CPSS treat it exactly as a mask node (cpss: an add when it meets no prior support, a replace when it covers a prior
box's atoms). Support = the atoms inside the V box: atoms are cut at V box boundaries with the membership-class scheme of
node_candidates (candidates.py: points with the same membership in the kept boxes form one class). Default extra=None
leaves build() unchanged (a constant -1 region column does not change np.unique's inverse).
Ids must not contain ":" or "+" (cpss edit keys split on them).
"""
from __future__ import annotations

import numpy as np

from ..evidence import in_box


def box_labels(apts: np.ndarray, nodes: list[dict]) -> dict:
    """nodes: [{"id", "box": {center, size, yaw[, category]}}] -> {"label" [n points] (-1 = in no V box),
    "nodes": [{"id", "box", "classes"}]}. Membership classes as candidates.node_candidates."""
    apts = np.asarray(apts, float).reshape(-1, 3)
    for nd in nodes:
        if ":" in str(nd["id"]) or "+" in str(nd["id"]):
            raise ValueError(f"V id {nd['id']!r} contains ':' or '+' (cpss edit keys split on them)")
    memb = np.zeros((len(apts), len(nodes)), bool)
    for k, nd in enumerate(nodes):
        memb[:, k] = in_box(apts, nd["box"])
    if len(nodes) and len(apts):
        _, cls = np.unique(memb, axis=0, return_inverse=True)
        cls = np.asarray(cls).ravel().astype(np.int64)
        cls[~memb.any(axis=1)] = -1
    else:
        cls = np.full(len(apts), -1, np.int64)
    out = []
    for k, nd in enumerate(nodes):
        c = np.unique(cls[memb[:, k]])
        out.append({"id": str(nd["id"]), "box": {"category": nd["box"].get("category"), **{q: nd["box"][q] for q in ("center", "size", "yaw")}},
                    "classes": c[c >= 0]})
    return {"label": cls, "nodes": out}
