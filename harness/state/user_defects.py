"""harness/state/user_defects.py - reader of the user's open defect rows into state.user_defects[].

user_defects[] {id, words (verbatim), object_ids[], frames[], end_state} = the open rows of the optional ledger
(tools/user_defects.py: a tab-separated file you may keep about your own room) for this room, loaded by code at P0.
The ledger has ONE owner, tools/user_defects.py (its load() / open_rows()); this module imports it and adds
no second parser. No ledger file = no rows. A row starts as end_state "unmapped" with no object ids; the planner maps it
by a closed choice (role planner may write object_ids only); the checker sets the end_state. 0 model calls.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

OWNER = Path(__file__).resolve().parents[2] / "tools" / "user_defects.py"


def _owner():
    spec = importlib.util.spec_from_file_location("_user_defects_owner", OWNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def open_rows(scene, tsv=None):
    """Open ledger rows of a scene -> state rows (sorted by integer id; words verbatim)."""
    ud = _owner()
    rows = ud.open_rows(ud.load(str(tsv) if tsv else None), scene)
    return [{"id": f"#{int(r['id'])}", "words": r["user_quote"], "object_ids": [], "frames": [],
             "end_state": "unmapped"} for r in sorted(rows, key=lambda r: int(r["id"]))]


def load_into_state(room_dir, scene, tsv=None):
    """P0: write the scene's open rows into state.user_defects (role harness). Returns the row ids."""
    from . import store
    rows = open_rows(scene, tsv)
    store.apply_patch(room_dir, "harness", [{"path": ["user_defects"], "value": rows}])
    return [r["id"] for r in rows]
