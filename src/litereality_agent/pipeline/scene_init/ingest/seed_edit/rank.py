"""seed_edit label-cost ranking. Ordering only, no decision.

score = n_points_explained - λ·1 - overlap_penalty
  n_points_explained = region voxel count (2 cm voxels of pcd_A)
  λ (cost of one added object) default = median n_points of the size-filtered regions (arbitrary)
  overlap_penalty = n_points · overlap_frac (share of the region OBB inside existing seed boxes)
Label cost in the spirit of Delong et al. IJCV 2012; this use and formula are ours.
Top-K (arbitrary 8) per round go to the VLM; the rest are kept for the next round (round cap 2, arbitrary).
Nothing is dropped: rows past the cap stay in the table with within_round_cap = False.
"""
from __future__ import annotations

from typing import Any

import numpy as np

RANK_PARAMS: dict[str, Any] = {"lambda": None, "top_k": 8, "max_rounds": 2}  # None = median (arbitrary)


def rank(regions: list[dict], params: dict | None = None) -> dict:
    p = {**RANK_PARAMS, **(params or {})}
    lam = p["lambda"]
    if lam is None:
        lam = float(np.median([r["n_points"] for r in regions])) if regions else 0.0
    rows = []
    for r in regions:
        penalty = r["n_points"] * r["overlap_frac"]
        rows.append({"id": r["id"], "score": round(r["n_points"] - lam - penalty, 2),
                     "n_points": r["n_points"], "lambda": lam, "overlap_penalty": round(penalty, 2)})
    rows.sort(key=lambda x: (-x["score"], x["id"]))
    for i, x in enumerate(rows):
        x["rank"] = i + 1
        x["round"] = i // p["top_k"] + 1
        x["within_round_cap"] = x["round"] <= p["max_rounds"]
    return {"params": {**p, "lambda_used": lam,
                       "lambda_rule": "median region n_points" if p["lambda"] is None else "given"},
            "rows": rows}
