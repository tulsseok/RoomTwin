#!/usr/bin/env python3
"""Defect ledger (optional): the ONE owner of "which defects you flagged in a built room are still open".

You may keep a list of what you saw to be wrong in a room. The harness loads the open rows of the scene at P0 into
state.user_defects (harness/state/user_defects.py) and lists them in its report; the role agents never see them. No file =
no rows.

Ledger = user_defects.tsv in the repository root (env USER_DEFECTS_TSV = another file). Tab-separated; '#' lines = comments;
first other line = header:
  id  scene  area  user_quote  date  status  fixed_by_run  evidence
  id      integer, unique; refer to a row as "#4"
  scene   scene name (its first token is what is compared, case ignored: "Kitchen_01" = "kitchen")
  user_quote  the defect in your own words; date = YYYY-MM-DD
  status  open | fixed - "fixed" needs fixed_by_run AND evidence (file / view that shows it fixed); never by default
CLI:
  user_defects.py open [<scene>] [--ids]     open rows (tab table) or "#3 #4 ..."
  user_defects.py validate                   exit 0 / 1
"""
import os
import re
import sys

COLS = ["id", "scene", "area", "user_quote", "date", "status", "fixed_by_run", "evidence"]
DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "user_defects.tsv")
TOK = re.compile(r"[\W_]+")


class LedgerError(Exception):
    pass


def path():
    return os.environ.get("USER_DEFECTS_TSV") or DEFAULT


def load(p=None):
    p = p or path()
    if not os.path.exists(p):
        return []                                               # the ledger is optional: no file = no rows
    try:
        lines = open(p, encoding="utf-8").read().splitlines()
    except OSError as e:
        raise LedgerError(f"ledger unreadable: {p} ({e})")
    rows, head, ids = [], None, set()
    for n, ln in enumerate(lines, 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        cells = ln.split("\t")
        if head is None:
            if cells != COLS:
                raise LedgerError(f"{p}:{n}: header must be {' '.join(COLS)} (tab-separated)")
            head = cells
            continue
        if len(cells) != len(COLS):
            raise LedgerError(f"{p}:{n}: {len(cells)} fields, need {len(COLS)}")
        r = dict(zip(COLS, (c.strip() for c in cells)))
        if not r["id"].isdigit() or r["id"] in ids:
            raise LedgerError(f"{p}:{n}: id '{r['id']}' not a unique integer")
        if r["status"] not in ("open", "fixed"):
            raise LedgerError(f"{p}:{n}: status '{r['status']}' not open|fixed")
        if r["status"] == "fixed" and not (r["fixed_by_run"] and r["evidence"]):
            raise LedgerError(f"{p}:{n}: #{r['id']} fixed without fixed_by_run + evidence")
        if not re.fullmatch(r"20\d\d-\d\d-\d\d", r["date"]) or not r["scene"] or not r["user_quote"]:
            raise LedgerError(f"{p}:{n}: #{r['id']} needs scene, user_quote and date YYYY-MM-DD")
        ids.add(r["id"])
        rows.append(r)
    if head is None:
        raise LedgerError(f"{p}: no header line")
    return rows


def scene_key(scene):
    """One key rule for a scene name everywhere = first token, lowercase ("Kitchen_01" / "kitchen" -> kitchen). A scene with
    no ledger rows gets none."""
    t = [x for x in TOK.split(str(scene or "").lower()) if x]
    return t[0] if t else ""


def open_rows(rows, scene):
    k = scene_key(scene)
    return [r for r in rows if r["status"] == "open" and scene_key(r["scene"]) == k] if k else []


def main(argv):
    if not argv:
        sys.stderr.write(__doc__)
        return 64
    cmd, a = argv[0], argv[1:]
    try:
        rows = load()
    except LedgerError as e:
        sys.stderr.write(f"[user_defects] REFUSE: {e}\n")
        return 1
    if cmd == "validate":
        print(f"[user_defects] ledger OK: {len(rows)} rows, open {sum(r['status'] == 'open' for r in rows)}")
        return 0
    if cmd == "open":
        sel = [r for r in rows if r["status"] == "open" and (not a or a[0].startswith("--") or scene_key(r["scene"]) == scene_key(a[0]))]
        if "--ids" in a:
            print(" ".join("#" + r["id"] for r in sel))
        else:
            for r in sel:
                print("\t".join((("#" + r["id"]), r["scene"], r["area"], r["user_quote"])))
        return 0
    sys.stderr.write(__doc__)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
