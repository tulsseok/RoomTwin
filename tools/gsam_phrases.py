"""Detector phrase list of reconcile_detect.py. The VOCABS lists of reconcile_detect are fixed; a scene's own words (the label
set of THAT scene, or any phrase file from the settings) can be added here so a thing the fixed list never names can be
detected. Default (no extra file) = the fixed prompt. Pure stdlib; reader: reconcile_detect.main (--extra-phrases)."""
from __future__ import annotations

import json
import re
from pathlib import Path


def _norm(p: str) -> str:
    p = re.sub(r"[_\s]+", " ", str(p)).strip().lower()
    return re.sub(r"\s*\d+$", "", p).strip()            # "Chair3" -> "chair", "table_lamp" -> "table lamp"


def read_extra(path) -> list[str]:
    """Phrases from a file: JSON list, {"phrases": [...]}, {"labels": [...]} or {"objects": [{"label": ...}]}, else one
    phrase per line (# comments)."""
    t = Path(path).read_text(encoding="utf-8")
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        return [ln.strip() for ln in t.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if isinstance(d, dict):
        if "phrases" in d:
            d = d["phrases"]
        elif "labels" in d:
            d = d["labels"]
        elif "objects" in d:
            d = [o.get("label", "") for o in (d["objects"].values() if isinstance(d["objects"], dict) else d["objects"])]
    return [str(x) for x in d]


def build(base: list[str], props: list[str] | None = None, extra: list[str] | None = None) -> list[str]:
    """base (+ props) in their old order, then the extra phrases normalised, without duplicates (case-insensitive)."""
    out, seen = [], set()
    for p in list(base) + list(props or []):
        out.append(p)
        seen.add(p.strip().lower())
    for p in extra or []:
        q = _norm(p)
        if q and q not in seen:
            out.append(q)
            seen.add(q)
    return out
