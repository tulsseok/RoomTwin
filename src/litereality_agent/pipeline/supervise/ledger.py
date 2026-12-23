"""Scene ledger of the pipeline supervisor.

Files under <scene>/supervise/ (<scene> = RunContext.scene_dir = $LR_SCENE in every stage subprocess):
  scene_ledger.json  issue rows + facts, written by the supervisor only (rewritten under a file lock):
      rows  = judge issues in the shared schema (object_ids, type, frames, defect) + id, boundary (B2 | B3), source
              (supervisor | acceptance | code), round, review_index, owner_stage, owner_ref, op, status, guard, history.
              Rows are appended, never removed or replaced; a status change pushes the previous status into `history`.
      facts = the three fact channels in one store, keyed by object id (chair facts by cluster id): box fact
              (generate._box_fact), host / cavity fact (generate._cavity_facts), chair fact (chair_clusters.cluster_facts),
              written by calling those same functions. Each fact keeps its `source`: box / cavity = scan_measured, chair
              signature = vlm_closed (never geometry).
  exits.jsonl        per-object EXIT rows written by the OWNER stages (write_exit; append-only, one line per row, file lock:
                     generation writes from parallel processes). status pass, or fail with an owner stage.
  requests.jsonl     request rows of other stages (append_request; author / acceptance / correction) in the shared
                     schema, routed to one owner each by code (route.route), + status event lines (mark).
  boundaries.jsonl   one row per observed boundary (observe.py): expected objects, exits pass / fail / missing, complete.
  time.jsonl         per-stage wall time (record_time); time_table() = the run's time table.
  reentry.jsonl      the orchestrator's re-entries (read only: no re-entry is made any more).
  next_run_requests.jsonl  rows an owner did not get / apply by its stage end, or rows for an owner whose stage had ended:
                     the NAMED input of the next run's owner (carry_out); the next run reads it as carried_requests.jsonl.
  stage_report.md    per stage end, the section of undelivered / unapplied rows (observe.supervise_rows; never only in a jsonl).
Five-stage interface, bottom of this file:
  <scene>/stages/{inventory,placement,appearance,object_qc,scene_qc}.json  one output file per stage: SCHEMAS, validated by
                     every writer (write_stage_file); FIELD_READERS = field -> the function that reads it, checked statically
                     (check_field_readers; `ledger check-readers`). Build steps are a SET of
                     finished steps (STEPS_DONE), a reader is a downstream consumer (READERS_OWED = keys read only by an
                     exit check), and each build line edits only its key zone (check_zones).
  <scene>/ops.jsonl  closed operations (append_op), read by the unlogged-edit diff and the APPLIED check.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import math
import os
import pickle
import time
from pathlib import Path

from litereality_agent.pipeline.supervise import route as R

SCHEMA = "supervise-ledger/1"
BOUNDARIES = ("B2", "B3")
SOURCES = ("supervisor", "acceptance", "code")
# The stage-check states of route.STATES (applied / refused / undelivered / unapplied / carried) included.
# "doubtful" stays readable (older ledgers) but is no longer written: no evidence doubt ends a row (route.guard).
STATUSES = ("open", "routed", "acted", "closed", "listed_again", "open_partly_changed", "open_other_type_change",
            "not_executable_here", "doubtful", "unmeasured") + R.STATES
EXIT_STATUSES = ("pass", "fail")
REQUEST_STATUSES = ("open", "routed", "acted", "not_executable_here", "doubtful", "closed", "carried_unmatched") + R.STATES
DELIVERABLE = ("open", "routed")   # statuses an owner's reader hands to the owner (pending_requests)


def path(scene_root) -> Path:
    return Path(scene_root) / "supervise" / "scene_ledger.json"


def scene_root(scene_dir=None) -> Path:
    """The scene dir a writer means: the argument, else $LR_SCENE (set by RunContext.environment for every stage)."""
    if scene_dir:
        return Path(scene_dir)
    env = os.environ.get("LR_SCENE", "").strip()
    if not env:
        raise RuntimeError("supervise ledger: no scene dir given and $LR_SCENE unset")
    return Path(env)


def new(scene: str = "") -> dict:
    return {"schema": SCHEMA, "scene": scene, "rows": [], "facts": {}}


def load(p) -> dict:
    data = json.loads(Path(p).read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} ledger: {p}")
    return data


def save(ledger: dict, p) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(ledger, indent=1, ensure_ascii=False))
    tmp.replace(p)
    return p


@contextlib.contextmanager
def _locked(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_name(p.name + ".lock"), "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@contextlib.contextmanager
def update(scene_dir=None, scene: str = ""):
    """Load (or start) <scene>/supervise/scene_ledger.json under the lock, yield it, save it."""
    p = path(scene_root(scene_dir))
    with _locked(p):
        led = load(p) if p.is_file() else new(scene)
        yield led
        save(led, p)


def read(scene_dir=None) -> dict:
    p = path(scene_root(scene_dir))
    return load(p) if p.is_file() else new()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _append_jsonl(p: Path, row: dict) -> dict:
    with _locked(p):
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return row


def _read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── issue rows ────────────────────────────────────────────────────────────────────────────────────────────────────────
def rows_from_review(review: dict, *, boundary: str, source: str, round_name: str, classes: dict[str, dict],
                     extra_keys: tuple = ()) -> list[dict]:
    """A schema review (issues + unverified) -> ledger rows, one per (issue, owner). The review's `unverified` list is one
    row of kind "unverified". `extra_keys` = issue keys copied through unchanged (e.g. a fixture's source index)."""
    if boundary not in BOUNDARIES or source not in SOURCES:
        raise ValueError(f"boundary {boundary!r} / source {source!r}")
    issues = list(review.get("issues") or [])
    if review.get("unverified"):
        issues.append({"kind": "unverified", "object_ids": list(review["unverified"]), "type": None, "frames": [],
                       "defect": ""})
    rows = []
    for n, issue in enumerate(issues):
        if not isinstance(issue, dict):
            issue = {"object_ids": [], "type": None, "frames": [], "defect": str(issue)}
        parts = R.route(issue, classes)
        for k, part in enumerate(parts):
            row = {"id": f"{boundary}-{round_name}-{n:02d}" + (chr(ord("a") + k) if len(parts) > 1 else ""),
                   "boundary": boundary, "source": source, "round": round_name, "review_index": n,
                   "kind": issue.get("kind", "issue"), "object_ids": part["object_ids"], "type": issue.get("type"),
                   "frames": list(issue.get("frames") or []), "defect": issue.get("defect", ""),
                   "owner_stage": part["owner_stage"], "owner_ref": part["owner_ref"], "op": part["op"],
                   "status": "open" if part["op"] else "not_executable_here", "history": []}
            for key in extra_keys:
                if key in issue:
                    row[key] = issue[key]
            rows.append(row)
    return rows


def add_rows(ledger: dict, rows: list[dict]) -> list[str]:
    have = {r["id"] for r in ledger["rows"]}
    for r in rows:
        if r["id"] in have:
            raise ValueError(f"ledger row exists, rows are never replaced: {r['id']}")
        if r["owner_stage"] not in R.OWNER_STAGES or r["status"] not in STATUSES:
            raise ValueError(f"bad row {r['id']}: owner_stage {r['owner_stage']!r} status {r['status']!r}")
        have.add(r["id"])
        ledger["rows"].append(copy.deepcopy(r))
    return [r["id"] for r in rows]


def set_status(ledger: dict, row_id: str, status: str, why: str, by: str | None = None) -> dict:
    """by: "owner" (the owner's own answer, ledger.mark default) | "supervisor" (code); None = legacy caller (route.
    owner_statement then tells code lines by their text)."""
    if status not in STATUSES:
        raise ValueError(f"status {status!r}")
    row = next(r for r in ledger["rows"] if r["id"] == row_id)
    row["history"].append({"status": row["status"], "until": _now(), "why": why, **({"by": by} if by else {})})
    row["status"] = status
    return row


def apply_guard(ledger: dict, row_id: str, layout_ids, **kw) -> dict:
    row = next(r for r in ledger["rows"] if r["id"] == row_id)
    g = R.guard(row, layout_ids, **kw)
    row["guard"] = g["checks"]
    if g.get("doubts"):
        row["doubts"] = g["doubts"]
    if g["status"] != row["status"]:
        set_status(ledger, row_id, g["status"], "guard " + json.dumps(g["checks"], sort_keys=True), by="supervisor")
    return row


# ── EXIT rows (written by the owner stages) ───────────────────────────────────────────────────────────────────────────
def exits_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "exits.jsonl"


def write_exit(stage: str, step: str, object_id: str, status: str, *, owner: str | None = None, reason: str = "",
               measured: dict | None = None, scene_dir=None, writer: str = "owner", continues: bool = False) -> dict:
    """One object's exit from one step of a stage. status "pass", or "fail" with `owner` = the stage that owns the cause
    (route.OWNER_STAGES except "none"). The observer counts a stage complete only when every expected object has, for that
    stage, a fail row with an owner or a pass row for every contracted step (observe.STAGE_STEPS).
    continues=True: a fail that lets the object go on to the
    later stages (observe.object_state); stored only when True, so every other writer's row is unchanged."""
    if status not in EXIT_STATUSES:
        raise ValueError(f"exit status {status!r}: pass | fail")
    if status == "fail" and (owner not in R.OWNER_STAGES or owner == "none"):
        raise ValueError(f"a failed exit needs an owner stage, got {owner!r}")
    if not isinstance(object_id, str) or not object_id:
        raise ValueError(f"exit object_id {object_id!r}")
    row = {"stage": stage, "step": step, "object_id": object_id, "status": status, "owner": owner, "reason": reason,
           "measured": _jsonable(measured or {}), "writer": writer, "t": _now()}
    if continues:
        if status != "fail":
            raise ValueError("continues applies to a failed exit only")
        row["continues"] = True
    return _append_jsonl(exits_path(scene_dir), row)


def exits(scene_dir=None, stage: str | None = None) -> list[dict]:
    return [r for r in _read_jsonl(exits_path(scene_dir)) if stage is None or r.get("stage") == stage]


# ── request rows (other stages -> an owner) ───────────────────────────────────────────────────────────────────────────
def requests_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "requests.jsonl"


def _check_issue(row: dict) -> None:
    ids = row.get("object_ids")
    if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
        raise ValueError(f"request object_ids must be a list of object ids: {ids!r}")
    if row.get("type") not in R.ISSUE_TYPES:
        raise ValueError(f"request type {row.get('type')!r}: one of {R.ISSUE_TYPES}")
    if not isinstance(row.get("frames", []), list):
        raise ValueError("request frames must be a list")
    if not isinstance(row.get("defect", ""), str):
        raise ValueError("request defect must be text")


def append_request(scene_dir, row: dict) -> list[dict]:
    """A request in the shared schema {object_ids, type, frames, defect} (+ optional source, owner). The owner stage is
    picked by code: an explicit `owner` (one of route.OWNER_STAGES, chosen by the caller's CODE, e.g. an ownership diff)
    is kept; otherwise route.route over the object's builder in this run's files. One stored row per owner part; ids
    R-NNN[a-z]. Returns the stored rows."""
    _check_issue(row)
    if row.get("existence") is not None:  # the fixed payload of a missing-object request (EXISTENCE_REQUEST)
        check_existence_request(row)
    root = scene_root(scene_dir)
    p = requests_path(root)
    if row.get("owner") is not None:
        if row["owner"] not in R.OWNER_STAGES:
            raise ValueError(f"request owner {row['owner']!r}: one of {R.OWNER_STAGES}")
        op = R.op_for_owner(row["owner"], row["type"])
        if row.get("op") is not None:  # a stage-4 request names its op (route.QC_OPS), checked here
            if row["op"] not in R.QC_OPS or R.QC_OPS[row["op"]]["owner_stage"] != row["owner"]:
                raise ValueError(f"request op {row['op']!r} is not an op of owner {row['owner']!r} (route.QC_OPS)")
            op = row["op"]
        parts = [{"object_ids": list(row["object_ids"]), "owner_stage": row["owner"],
                  "op": op, "owner_ref": "owner named by the requesting stage"}]
        routed_by = "caller"
    else:
        parts = R.route(row, run_classes(root))
        routed_by = "route.route"
    with _locked(p):
        n = sum(1 for r in _read_jsonl(p) if r.get("event") == "request")
        stored = []
        for k, part in enumerate(parts):
            rid = f"R-{n:03d}" + (chr(ord("a") + k) if len(parts) > 1 else "")
            stored.append({"event": "request", "id": rid, "object_ids": part["object_ids"], "type": row["type"],
                           "frames": list(row.get("frames") or []), "defect": row.get("defect", ""),
                           "source": row.get("source", ""), "owner_stage": part["owner_stage"], "op": part["op"],
                           "owner_ref": part["owner_ref"], "routed_by": routed_by,
                           **({"existence": _jsonable(row["existence"])} if row.get("existence") is not None else {}),
                           # the split payload of a back-route row (reader seed_edit/run.py
                           # backroute_requests: the count rows' kind and photo-minus-built number)
                           **({"backroute": _jsonable(row["backroute"])} if row.get("backroute") is not None else {}),
                           # the asset names the owner builds (reader generate.carried_feedback) and
                           # the QC factors of the bundle (reader orchestrate.fix_round, re-check of exactly these)
                           **({"assets": list(row["assets"])} if row.get("assets") else {}),
                           **({"factors": list(row["factors"])} if row.get("factors") else {}),
                           "status": "open" if part["op"] else "not_executable_here", "t": _now()})
        with open(p, "a", encoding="utf-8") as fh:
            for s in stored:
                fh.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")
    return stored


def mark(scene_dir, row_id: str, status: str, why: str, by: str = "owner") -> None:
    """Status change of a request row (R-… / carried C-…: event line in requests.jsonl) or a ledger issue row (B2-/B3-…).
    by = "owner" for the owner's own answer (the author's checklist command calls mark(scene, id, status, why)); code
    passes by="supervisor"."""
    if row_id.startswith(("R-", CARRIED_PREFIX)):
        if status not in REQUEST_STATUSES:
            raise ValueError(f"request status {status!r}")
        _append_jsonl(requests_path(scene_dir), {"event": "status", "id": row_id, "status": status, "why": why,
                                                 "by": by, "t": _now()})
        return
    with update(scene_dir) as led:
        set_status(led, row_id, status, why, by=by)


def requests(scene_dir=None) -> list[dict]:
    """Request rows with their latest status: this run's (append_request) and the rows carried in from the previous run
    (carried(): the named input supervise/carried_requests.jsonl, ids C-<previous id>)."""
    rows: dict[str, dict] = {r["id"]: r for r in carried(scene_dir)}
    for e in _read_jsonl(requests_path(scene_dir)):
        if e.get("event") == "request":
            rows[e["id"]] = dict(e, history=[])
        elif e.get("event") == "status" and e.get("id") in rows:
            r = rows[e["id"]]
            r["history"].append({"status": r["status"], "until": e["t"], "why": e.get("why", ""),
                                 **({"by": e["by"]} if e.get("by") else {})})
            r["status"] = e["status"]
    return list(rows.values())


def pending_requests(scene_dir, owner: str) -> list[dict]:
    """Everything still waiting for `owner`: request rows (append_request) and the supervisor's routed issue rows whose
    owner_stage is `owner` and whose status is open / routed. Shared schema + id, owner_stage, op, source, status."""
    if owner not in R.OWNER_STAGES:
        raise ValueError(f"owner {owner!r}: one of {R.OWNER_STAGES}")
    out = [r for r in requests(scene_dir) if r["owner_stage"] == owner and r["status"] in DELIVERABLE]
    led = read(scene_dir)
    out += [{"id": r["id"], "object_ids": r["object_ids"], "type": r["type"], "frames": r["frames"],
             "defect": r["defect"], "owner_stage": r["owner_stage"], "op": r["op"], "source": r["source"],
             "status": r["status"]}
            for r in led["rows"] if r["owner_stage"] == owner and r["status"] in DELIVERABLE
            and r.get("kind", "issue") == "issue"]
    return out


# ── next-run input ───────────────────────────────────────────────────────────────────────────
# A row its owner did not get or did not apply by the end of the owner's stage (after the one in-stage retry), and a row for
# an owner whose stage ended before the row was written, goes to ONE named file, <scene>/supervise/next_run_requests.jsonl
# (carry_out). The next run of the scene gets it as <its scene>/supervise/carried_requests.jsonl (the launcher copies the
# previous run's file there; the copy is the launcher's line); carried() reads it, requests() / pending_requests() hand the
# rows to their owner, and the owner's stage end checks their delivery like any other row (observe.supervise_rows), so a
# carried row nobody reads is reported again, not lost.
CARRIED_PREFIX = "C-"


def carry_out_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "next_run_requests.jsonl"


def carried_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "carried_requests.jsonl"


def carry_out(scene_dir, row: dict, state: str, reason: str, stage: str) -> dict:
    """One row into the next run's input of its owner (row id kept; the reader prefixes C-). Written once per row id."""
    p = carry_out_path(scene_dir)
    if any(r.get("id") == row["id"] for r in _read_jsonl(p)):
        return {}
    keep = ("id", "object_ids", "type", "scope", "frames", "defect", "owner_stage", "owner_ref", "source", "target",
            "existence")  # the EXISTENCE_REQUEST payload goes with its row
    # ids are minted per run, so the row stores what identifies its objects across runs
    # (build_tag, box, parent) from this run's inventory; a row carried a second time keeps the snapshot it came with.
    # an unmatched carried row keeps the old ids + the snapshot it came with; any other row is re-read from this run.
    snap = (row.get("carried_objects") if row.get("status") == UNMATCHED else None) \
        or _object_snapshots(scene_dir, row.get("object_ids") or []) or row.get("carried_objects") or []
    # how many runs in a row this row has been handed on without an end
    return _append_jsonl(p, {**{k: row[k] for k in keep if k in row}, **({"carried_objects": snap} if snap else {}),
                             "carry_count": int(row.get("carry_count") or 0) + 1, "state": state, "reason": reason,
                             "stage_end": stage, "from_scene": str(scene_root(scene_dir)), "t": _now()})


def _inventory(scene_dir) -> dict | None:
    try:
        return read_stage_file(scene_dir, "inventory")
    except (ValueError, RuntimeError):
        return None


def _object_snapshots(scene_dir, ids) -> list[dict]:
    by = {it["id"]: it for it in (_inventory(scene_dir) or {}).get("items", [])}
    return [{"id": i, "build_tag": by[i]["build_tag"], "box": by[i]["box"], "parent_id": by[i]["relation"]["parent_id"],
             "parent_kind": by[i]["relation"]["kind"]} for i in ids if i in by]


# ── reader contract of an owner (box, crop and reference owners call it) ─────────
# 1. At its stage start the owner calls carried_for(owner) and gets the rows the previous run left for it (still open).
# 2. It puts every row it reads into its OWN input with the row id written as "[<id>]" (prompt line, arg file, stamp) and
#    records that input with record_consumed(owner, source, text): `source` = the artifact path it read / wrote, `text` =
#    what it consumed (row ids included). The owner's stage-end DELIVERED check (observe.consumed) reads these records back.
# 3. It answers each row once with mark(scene_dir, id, "acted" | "not_executable_here", why) — why = what it did (name the
#    object ids / values it changed) or why not; the stage-end APPLIED check (route.application) reads the owner's output.
# A row no reader takes stays "undelivered", is listed in supervise/stage_report.md, and is carried again.
def carried_for(owner: str, scene_dir=None) -> list[dict]:
    """The previous run's rows for `owner` that are still open in this run (ids C-<previous id>; shared schema + target)."""
    if owner not in R.OWNER_STAGES:
        raise ValueError(f"owner {owner!r}: one of {R.OWNER_STAGES}")
    return [r for r in requests(scene_dir) if r["id"].startswith(CARRIED_PREFIX) and r["owner_stage"] == owner
            and r["status"] in DELIVERABLE]


def consumed_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "consumed.jsonl"


def record_consumed(owner: str, source: str, text: str, scene_dir=None) -> dict:
    """Step 2 of the reader contract: what `owner` actually consumed (append-only, file lock)."""
    if owner not in R.OWNER_STAGES or owner == "none":
        raise ValueError(f"owner {owner!r}")
    return _append_jsonl(consumed_path(scene_dir), {"owner": owner, "source": str(source), "text": str(text),
                                                    "t": _now()})


def consumed_records(owner: str, scene_dir=None) -> list[dict]:
    return [r for r in _read_jsonl(consumed_path(scene_dir)) if r.get("owner") == owner]


def carried(scene_dir=None) -> list[dict]:
    """The previous run's rows (carried_requests.jsonl) as open request rows of this run, id C-<id>, op from the owner.
    A row that stores object snapshots (carried_objects) is matched to THIS run's
    inventory when one exists (match_carried: same build_tag, 3D IoU >= CARRY_IOU): object_ids become this run's ids
    (carried_ids keeps the old ones); a row with an object that matches no item gets status UNMATCHED: it is not handed to
    its owner under a stale id, it is listed (carried_unmatched) and carried again. No inventory yet (stage 1 not ended) or
    no snapshot (an older carry file): ids as stored."""
    out = []
    inv = _inventory(scene_dir) if carried_path(scene_dir).is_file() else None
    for r in _read_jsonl(carried_path(scene_dir)):
        if not r.get("id") or r.get("owner_stage") not in R.OWNER_STAGES:
            continue
        snap = r.get("carried_objects") or []
        match = match_carried(snap, inv["items"]) if snap and inv is not None else {}
        lost = sorted(k for k, v in match.items() if v["id"] is None)
        old = list(r.get("object_ids") or [])
        ids = old if lost else [match[x]["id"] if x in match else x for x in old]   # one lost object: no id is rewritten
        out.append({"event": "request", "id": CARRIED_PREFIX + r["id"], "object_ids": ids,
                    **({"carried_objects": snap, "carried_ids": old} if snap else {}),
                    **({"carried_match": match} if match else {}), "from_scene": r.get("from_scene", ""),
                    "carry_count": int(r.get("carry_count") or 1),
                    "type": r.get("type"), "scope": r.get("scope"), "frames": list(r.get("frames") or []),
                    "defect": r.get("defect", ""), "source": "carried:" + str(r.get("from_scene", "")),
                    "owner_stage": r["owner_stage"], "op": R.op_for_owner(r["owner_stage"], r.get("type")),
                    "owner_ref": r.get("owner_ref", ""), "routed_by": "carried", "status": UNMATCHED if lost else "open",
                    "carried_reason": r.get("reason", ""), **({"target": r["target"]} if r.get("target") else {}),
                    **({"existence": r["existence"]} if r.get("existence") else {}),
                    "t": r.get("t", ""), "history": []})
    return out


def run_classes(root) -> dict[str, dict]:
    """route.object_classes from this run's own files under <scene> (seed layout, routing manifest, chair clusters,
    authored layout when present). Objects in none of them are "absent" for the router."""
    root = Path(root)
    init = root / "scene_init"
    seed_layout = init / "scene_stage" / "room_init" / "room_preview" / "room_layout.json"
    manifest = init / "obj_stage" / "object_init" / "routing" / "routing_manifest.json"
    chairs = sorted((init / "obj_stage" / "object_init" / "chair_clusters").glob("*/chair_clusters.json"))
    authored = root / "realism_authoring" / "room_preview" / "room_layout.json"

    def rd(p):
        return json.loads(p.read_text()) if p.is_file() else None

    cl = [c["cluster_id"] for p in chairs for c in (rd(p) or {}).get("clusters", [])]
    return R.object_classes(rd(seed_layout) or {"objects": []}, rd(manifest) or {}, cl, rd(authored))


# ── boundaries, time, re-entries ──────────────────────────────────────────────────────────────────────────────────────
def boundaries_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "boundaries.jsonl"


def record_boundary(scene_dir, row: dict) -> dict:
    return _append_jsonl(boundaries_path(scene_dir), dict(_jsonable(row), t=_now()))


def boundaries(scene_dir=None) -> list[dict]:
    return _read_jsonl(boundaries_path(scene_dir))


def next_attempt(scene_dir, boundary: str) -> int:
    """The next attempt number of a boundary's pass, from the records that index attempts (issue rows
    "<boundary>-attempt-NN-..." whose round is attempt-NN, boundaries.jsonl rows with attempt "attempt-NN"), so an attempt
    folder moved aside never makes a new pass reuse a number whose rows exist (else add_rows raises "ledger row exists" and the
    supervise stage is skipped)."""
    import re

    used = [-1]
    for r in read(scene_dir)["rows"]:
        m = re.fullmatch(r"attempt-(\d+)", str(r.get("round") or ""))
        if r.get("boundary") == boundary and m:
            used.append(int(m.group(1)))
    for b in boundaries(scene_dir):
        m = re.fullmatch(r"attempt-(\d+)", str(b.get("attempt") or ""))
        if b.get("boundary") == boundary and m:
            used.append(int(m.group(1)))
    return max(used) + 1


def time_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "time.jsonl"


def record_time(scene_dir, stage: str, seconds: float, status: str, **extra) -> dict:
    return _append_jsonl(time_path(scene_dir), {"stage": stage, "seconds": round(float(seconds), 1), "status": status,
                                                **_jsonable(extra), "t": _now()})


def time_table(scene_dir=None) -> dict:
    """Per stage / supervisor part: the last recorded wall time and status. total = sum of the runner stages' last rows
    that ran (reused = 0); supervisor parts (kind "part") are inside their stage's time and listed, not added again."""
    last: dict[str, dict] = {}
    for r in _read_jsonl(time_path(scene_dir)):
        last[r["stage"]] = r
    rows = [{"stage": k, "seconds": v["seconds"], "status": v["status"], "kind": v.get("kind", "stage")}
            for k, v in last.items()]
    total = sum(r["seconds"] for r in rows if r["kind"] == "stage" and r["status"] != "reused")
    return {"rows": rows, "total_seconds": round(total, 1)}


def reentry_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "supervise" / "reentry.jsonl"


def record_reentry(scene_dir, row: dict) -> dict:
    return _append_jsonl(reentry_path(scene_dir), dict(_jsonable(row), t=_now()))


def reentries(scene_dir=None) -> list[dict]:
    return _read_jsonl(reentry_path(scene_dir))


# ── facts (written at the ingest boundary, readers) ───────────────────────────────────────────────────────────────────
def _jsonable(v):
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
    except ImportError:   # pragma: no cover
        pass
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    return v


def write_generation_facts(ledger: dict, work, scan: str) -> list[str]:
    """Box + cavity facts of every object in <work>/input/scene_data/<scan>/objects.pkl, by calling generate._box_fact /
    _cavity_facts on a job of that name (the functions read only scan + name). Empty when $LR_RGBD_SCENE is off (as in
    generate). generate._HOST_SD is restored afterwards. -> names that got a fact."""
    from litereality_agent.models.object_generation import generate as G

    sd = Path(work) / "input" / "scene_data" / scan
    names = [e.get("object_type") for e in pickle.load(open(sd / "objects.pkl", "rb")) if e.get("object_type")]
    saved = dict(G._HOST_SD)
    got = []
    try:
        for name in names:
            G._host_note(scan, name, Path(work))
            job = G.Job(scan=scan, name=name, category="", image=Path(), glb=Path(), dims="")
            box = G._box_fact(job)
            own, housed = G._cavity_facts(job)
            entry = ledger["facts"].setdefault(name, {})
            if box:
                entry["box"] = {"text": box, "size": G._box_size(job), "source": "scan_measured",
                                "from": "generate._box_fact / _box_size"}
            if own or housed:
                entry["cavity"] = {"own": list(own), "housed": [list(p) for p in housed], "source": "scan_measured",
                                   "from": "generate._cavity_facts"}
            if box or own or housed:
                got.append(name)
    finally:
        G._HOST_SD.clear()
        G._HOST_SD.update(saved)
    return got


def write_chair_facts(ledger: dict, scan: str, clusters: list[dict]) -> list[str]:
    """Chair facts per cluster by calling chair_clusters.cluster_facts (scan box of the representative + the type judge's
    closed signature fields)."""
    from litereality_agent.pipeline.scene_init.ingest.references.chair_clusters import cluster_facts

    got = []
    for c in clusters:
        box, judged = cluster_facts(scan, c)
        ledger["facts"].setdefault(c["cluster_id"], {})["chair"] = {
            "box": _jsonable(box), "judged": _jsonable(judged), "members": list(c.get("members") or []),
            "source": {"box": "scan_measured", "judged": "vlm_closed"}, "from": "chair_clusters.cluster_facts"}
        got.append(c["cluster_id"])
    return got


def box_fact(ledger: dict, name: str) -> str:
    return ((ledger["facts"].get(name) or {}).get("box") or {}).get("text", "")


def box_size(ledger: dict, name: str) -> str:
    """generate._box_size text ('W (X) x D (Y) x H (Z)'); KeyError when the object has no scan box (as _box_size)."""
    return ledger["facts"][name]["box"]["size"]


def cavity_facts(ledger: dict, name: str) -> tuple[list[str], list[tuple[str, str]]]:
    c = (ledger["facts"].get(name) or {}).get("cavity") or {}
    return list(c.get("own") or []), [tuple(p) for p in c.get("housed") or []]


def chair_facts(ledger: dict, cluster_id: str) -> tuple[dict, dict]:
    c = (ledger["facts"].get(cluster_id) or {}).get("chair") or {}
    return dict(c.get("box") or {}), dict(c.get("judged") or {})


# ── five-stage interface: stage files, field -> reader table, op log ──────────────────────
# One output file per stage under <scene>/stages/. A field is in a schema ONLY when a function reads it today: FIELD_READERS
# names that function (module:function) and check_field_readers() fails when a schema key has no entry, the function does
# not exist, or its source does not contain the key as a quoted string (`ledger check-readers`: such a tree cannot
# be released). Fields whose reader is a stage not built yet are NOT in the schema (FIELDS_NOT_ADDED says which
# step adds them); a file carrying one of them, or a deleted field (FIELDS_DELETED), does not validate.
STAGE_FILES = ("inventory", "placement", "appearance", "object_qc", "scene_qc")
KEEP_STATES = ("kept", "dropped")
# the closed drop list : an item leaves the room only by one of these, with its measured value
DROP_RULES = ("no_object", "duplicate_of", "person", "outside_room", "role_agent", "role_clutter", "flat_thin", "below_min_size",
              "below_min_frames", "below_min_px", "deferred_budget")
RELATION_KINDS = ("on", "attached", "inside", "against", "leaning", "tucked_under", "belongs_to")   # closed
RELATION_SOURCES = ("geometry", "mllm")
S3_STATES = ("applied", "kept", "reverted", "estimated")   # = realism_authoring/author/materials.py S3_STATES
# closed sets of the two fields the list step adds (= seed_edit/write.SIM_ROLES / SIZE_SOURCES, the decider's
# own tuples)
SIM_ROLES = ("structure", "furniture", "appliance", "interactable_fixture", "manipuland", "desk_electronics", "soft_item",
             "surface_item", "agent", "clutter")
SIZE_SOURCES = ("measured", "lower_bound", "proposed_checked", "estimated")
EXIT_OWNERS = tuple(o for o in R.OWNER_STAGES if o != "none")
OP_NAMES = ("add_object", "remove_object", "merge", "split", "set_box", "set_yaw", "set_relation", "regenerate", "place",
            "set_material", "add_surface_item", "set_light")   # closed
_STR_OR_NONE = ("str", None)
SCHEMAS = {
    "inventory": {
        "version": "int",
        "items": [{
            "id": "str",
            "name": "str",
            "build_tag": "str",
            "sim_role": SIM_ROLES + (None,),
            "keep": {"state": KEEP_STATES, "rule": DROP_RULES + (None,), "value": "any"},
            "box": {"center": "vec3", "size": "vec3", "yaw": "num", "size_source": "list"},
            "relation": {"kind": RELATION_KINDS + (None,), "parent_id": _STR_OR_NONE, "source": RELATION_SOURCES + (None,)},
            "evidence": {"source_boxes": "list", "frames": "list"},
            "op_ids": "list",
        }],
    },
    "placement": {
        "inventory_version": "int",
        "items": [{
            "id": "str",
            "asset": {"path": _STR_OR_NONE, "sha256": _STR_OR_NONE},
            "smear": ("num", None),
            "exit": {"status": EXIT_STATUSES, "owner": EXIT_OWNERS + (None,), "reason": "str"},
        }],
    },
    # the stage-3 file. Only fields a function reads: the current-room path (current_room: 6a
    # and stage 4 rebuild / read from it), the rows applied at every build (materials.apply_appearance, copied into Room.py),
    # the held-out colour errors the 6a entry reads (materials.request / refit). surface_items: not added.
    "appearance": {
        "inventory_version": "int",
        "room": "str",
        "items": [{"id": "str", "kind": ("object", "shell"), "state": S3_STATES, "gain": "list", "glass": (True, False),
                   "rough": "num", "texture": _STR_OR_NONE, "uv": "any", "rgb": "any",
                   # the glass pane part (agent dark / light / both, code prior larger) and the glazing
                   # base colour (code, photo pixels; VLM word on a conflict) as own keys;
                   # optional (FIELDS_OPTIONAL: older files have neither)
                   "glass_part": ("dark", "light", "both", "larger", None), "glazing_rgb": "any"}],
        "lights": [{"id": "str", "type": ("spot", "panel"), "place": "vec3", "size": "list", "yaw": "num", "colour": "vec3",
                    "power": "num", "seen": ("num", None)}],
        "world": {"colour": "vec3", "strength": "num"},
        "ceiling": {"z": "num", "verts": "list", "faces": "list"},
        "colour_fit": {"check_frames": "list", "items": [{"id": "str", "before": ("num", None), "after": ("num", None)}]},
    },
    "object_qc": {"inventory_version": "int"},
    "scene_qc": {"inventory_version": "int"},
    "ops": {"id": "str", "t": "str", "stage": "str", "session": "str", "op": OP_NAMES, "object_id": "str",
            "issue_id": "str", "before": "any", "after": "any",
            # the decision record of the agent <-> code split; None = the op is not a decision. Shape checked by
            # check_decision (append_op), not by this schema (nested keys would make every old op line invalid).
            "decision": "any"},
    # the payload of a missing-object request,
    # with its reader (the seed owner, seed_edit/run.py boxless_requests). Leaf types only (the zone keys stay the two keys the
    # mainline table named for 3b); the full shape is still checked by check_existence_request against EXISTENCE_REQUEST.
    "requests.existence": {"name": "str", "seen": "list"},
    # the payload of a back-route row (route.backroute_requests -> orchestrate.fix_round); reader
    # = the seed owner's seed_edit/run.py backroute_requests (category of the count rows, need = photo count - built count)
    "requests.backroute": {"category": ("str", None), "need": "int"},
}
_OBS = "litereality_agent.pipeline.supervise.observe"
_LED = "litereality_agent.pipeline.supervise.ledger"
_ROU = "litereality_agent.pipeline.supervise.route"
_WRI = "litereality_agent.pipeline.scene_init.ingest.seed_edit.write"
_REF = "litereality_agent.pipeline.scene_init.ingest.references.object_references"
_SRN = "litereality_agent.pipeline.scene_init.ingest.seed_edit.run"
_MAT = "litereality_agent.pipeline.realism_authoring.author.materials"
_ORC = "litereality_agent.pipeline.supervise.orchestrate"
FIELD_READERS = {
    "inventory.version": (f"{_OBS}:stage_boundary",),
    "inventory.items.id": (f"{_OBS}:stage_boundary", f"{_OBS}:inventory_exit"),
    "inventory.items.build_tag": (f"{_LED}:match_carried",),
    # keep_rule = the decider at the name step (drops by role,
    # frames, and thickness only on a measured axis); inventory_exit = the stage-1 exit when stage 1 wrote the list (the role
    # answer was applied, a usable open name, the closed size_source set, every listed (frame, thing) has its item)
    # the downstream reader of name and evidence.source_boxes = the reference prompt (the name replaces
    # the category words; items made from one of the same detector boxes are named as separate objects)
    "inventory.items.name": (f"{_REF}:build_prompt", f"{_OBS}:inventory_exit"),
    "inventory.items.sim_role": (f"{_WRI}:keep_rule", f"{_OBS}:inventory_exit"),
    "inventory.items.box.size_source": (f"{_WRI}:keep_rule", f"{_OBS}:inventory_exit"),
    "inventory.items.evidence.frames": (f"{_WRI}:keep_rule", f"{_OBS}:inventory_exit"),
    "inventory.items.keep.state": (f"{_OBS}:inventory_exit", f"{_OBS}:stage_boundary"),
    # the owed downstream reader = route.absent_rule (an existence major at a dropped item
    # ends absent_by_rule(rule, value), route.qc_requests)
    "inventory.items.keep.rule": (f"{_OBS}:inventory_exit", f"{_ROU}:absent_rule"),
    "inventory.items.keep.value": (f"{_OBS}:inventory_exit", f"{_ROU}:absent_rule"),
    "inventory.items.box.center": (f"{_LED}:box_iou3d",),
    "inventory.items.box.size": (f"{_LED}:box_iou3d", f"{_OBS}:inventory_exit"),
    "inventory.items.box.yaw": (f"{_LED}:box_iou3d",),
    "inventory.items.relation.kind": (f"{_OBS}:inventory_exit",),
    "inventory.items.relation.parent_id": (f"{_OBS}:inventory_exit",),
    "inventory.items.relation.source": (f"{_OBS}:inventory_exit",),
    "inventory.items.evidence.source_boxes": (f"{_REF}:build_prompt", f"{_OBS}:inventory_exit"),
    "inventory.items.op_ids": (f"{_OBS}:unlogged_edits",),
    "placement.inventory_version": (f"{_OBS}:stage_boundary",),
    "placement.items.id": (f"{_OBS}:stage_boundary", f"{_OBS}:placement_exit"),
    "placement.items.asset.path": (f"{_OBS}:placement_exit",),
    "placement.items.asset.sha256": (f"{_OBS}:placement_exit",),
    "placement.items.smear": (f"{_OBS}:placement_exit",),
    # the owed downstream reader = route._no_asset (an existence major of a coder object with
    # a stage-2 fail row goes to the coder rebuild, route.qc_requests)
    # apply_appearance runs at every build (its source is the Room.py block); current_room is
    # the one current-room path (6a rebuilds from it); request / refit = the stage-3 entry of the 6a fix function.
    "appearance.room": (f"{_MAT}:current_room",),
    "appearance.items.id": (f"{_MAT}:apply_appearance", f"{_MAT}:refit"),
    "appearance.items.kind": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.items.state": (f"{_MAT}:apply_appearance",),
    "appearance.items.gain": (f"{_MAT}:apply_appearance", f"{_MAT}:refit"),
    "appearance.items.glass": (f"{_MAT}:apply_appearance",),
    "appearance.items.rough": (f"{_MAT}:apply_appearance",),
    "appearance.items.texture": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.items.uv": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.items.rgb": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.items.glass_part": (f"{_MAT}:apply_appearance",),
    "appearance.items.glazing_rgb": (f"{_MAT}:apply_appearance",),
    "appearance.lights.id": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.lights.type": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.lights.place": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.lights.size": (f"{_MAT}:apply_appearance",),
    "appearance.lights.yaw": (f"{_MAT}:apply_appearance",),
    "appearance.lights.colour": (f"{_MAT}:apply_appearance",),
    "appearance.lights.power": (f"{_MAT}:apply_appearance", f"{_MAT}:request"),
    "appearance.lights.seen": (f"{_MAT}:apply_appearance",),
    "appearance.world.colour": (f"{_MAT}:apply_appearance",),
    "appearance.world.strength": (f"{_MAT}:apply_appearance",),
    "appearance.ceiling.z": (f"{_MAT}:apply_appearance",),
    "appearance.ceiling.verts": (f"{_MAT}:apply_appearance",),
    "appearance.ceiling.faces": (f"{_MAT}:apply_appearance",),
    "appearance.colour_fit.check_frames": (f"{_MAT}:request",),
    "appearance.colour_fit.items.id": (f"{_MAT}:request", f"{_MAT}:refit", f"{_MAT}:appearance_exit"),
    "appearance.colour_fit.items.before": (f"{_MAT}:request", f"{_MAT}:appearance_exit"),
    "appearance.colour_fit.items.after": (f"{_MAT}:request", f"{_MAT}:refit", f"{_MAT}:appearance_exit"),
    "placement.items.exit.status": (f"{_OBS}:placement_exit", f"{_ROU}:_no_asset"),
    "placement.items.exit.owner": (f"{_OBS}:placement_exit", f"{_ROU}:_no_asset"),
    "placement.items.exit.reason": (f"{_OBS}:placement_exit", f"{_ROU}:_no_asset"),
    "appearance.inventory_version": (f"{_OBS}:stage_boundary",),
    "object_qc.inventory_version": (f"{_OBS}:stage_boundary",),
    "scene_qc.inventory_version": (f"{_OBS}:stage_boundary",),
    "ops.id": (f"{_OBS}:unlogged_edits", f"{_ROU}:application"),
    "ops.t": (f"{_OBS}:unlogged_edits",),
    "ops.stage": (f"{_OBS}:unlogged_edits",),
    "ops.session": (f"{_OBS}:unlogged_edits",),
    "ops.op": (f"{_OBS}:unlogged_edits", f"{_ROU}:application"),
    "ops.object_id": (f"{_OBS}:unlogged_edits", f"{_ROU}:application"),
    "ops.issue_id": (f"{_OBS}:op_lines",),
    "ops.before": (f"{_ROU}:application",),
    "ops.after": (f"{_ROU}:application",),
    # the stage report line per decision + the fix-round counts by final.by / ambiguous
    "ops.decision": (f"{_ORC}:fix_report", f"{_ROU}:decision_rows"),
    # the seed owner's reader of an existence request (name = the kind it asks the proposal question about;
    # seen = the frames and frame cells it shows and measures on; never a size or a position from the text)
    "requests.existence.name": (f"{_SRN}:boxless_requests",),
    "requests.existence.seen": (f"{_SRN}:boxless_requests",),
    "requests.backroute.category": (f"{_SRN}:backroute_requests",),
    "requests.backroute.need": (f"{_SRN}:backroute_requests",),
}
# ── build steps, lines and key zones ───────────────────────────────────────────────────────────────────────────────
# Development-time bookkeeping of the tables of this file (`ledger check-readers`); nothing in a room run depends on it.
#   STEPS      = the build steps of the stage-file schema; the order carries no meaning. STEPS_DONE = the finished ones.
#   An entry of FIELDS_NOT_ADDED / READERS_OWED / OWNER_READER_STEP waits for the step it names (check_field_readers).
#   ZONES      = which keys belong to the front end and which to the checking part (check_zones).
STEPS = ("1", "1b", "2", "3a", "3b", "3c", "3d", "3e", "4a", "4b", "4c", "4d", "5", "5a", "5b", "6a", "6")
# step 5 is split: 5a = stage 3 measured appearance
# (this tree), 5b = surface items; "5" stays the whole step (its pending entries wait for 5b).
STEPS_DONE = ("1", "1b", "6a", "5a")
# 3b is NOT finished. Built = the seed owner's reader of existence requests + the box-less add path (seed_edit/run.py
# boxless_entry). Owed: inventory.items.hosted_ids / cavities (FIELDS_NOT_ADDED below, step "3b").
LINE_STEPS = {"front": ("3a", "3b", "3c"), "qc": ("2", "6a", "6")}  # a step in no line is built on the mainline
ZONES = {"front": ("inventory.",), "qc": ("object_qc.", "requests.", "ops.")}
ZONE_BASE_FILE = "stage1/stage_replay/ledger_zone_base.json"   # relative to the repo root (= <src root>/..)
# A READER IS A DOWNSTREAM CONSUMER. The exit check of the
# stage that writes a file proves the field is well-formed, not that anything uses it. A schema key whose FIELD_READERS are
# all EXIT_CHECKS is UNFINISHED: it must be listed here with the step that must add the real reader and that reader. Same
# expiry as a pending reader: the step cannot be in STEPS_DONE while the
# entry is here; an entry whose key has got a downstream reader must be removed (stale entry = error).
EXIT_CHECKS = (f"{_OBS}:inventory_exit", f"{_OBS}:placement_exit", f"{_MAT}:appearance_exit")
_ABSENT = "route.qc_route: an existence row at a dropped / deferred item ends absent_by_rule(rule) instead of add_object [:27]"
_FAILROW = ("review.qc_items / route.qc_route: an id with a stage-2 fail row is listed 'no asset' and its existence row goes "
            "to stage-2 regenerate, not to stage-1 add_object [:46]")
READERS_OWED = {
    "inventory.items.relation.kind": ("3c", "object_references.build_prompt (what stays on the object), placement owner "
                                            "(order, contact), review.qc_frame_table [:32]"),
    "inventory.items.relation.parent_id": ("3c", "same readers as relation.kind [:32]"),
    "inventory.items.relation.source": ("6", "route.qc_route (contact wrong + source mllm -> set_relation first) [:33]"),
    "placement.items.asset.path": ("4a", "room_ops/compile/build_from_room.py GLB cache, observe.glb_signature [:40]"),
    "placement.items.asset.sha256": ("4a", "same readers as asset.path (rebuild when the sha differs) [:40]"),
    "placement.items.smear": ("2", "review.qc_aggregate (measured columns of size and position_contact) [:45]"),
}
# Fields (and supervisor outputs) with no reader in this tree: not in SCHEMAS until the named build step adds the reader
# (no placeholder readers). value = (the step that builds the reader, the reader). The entry EXPIRES — a tree that lists that
# step in STEPS_DONE cannot be released while the entry is still here (check_field_readers), so "added later" cannot be
# forgotten. Step None = no reader is planned (the field stays out).
FIELDS_NOT_ADDED = {
    "inventory.qc_frames": ("2", "review.objqc reads its own qc_frame_set; reading the inventory list = the QC judges step"),
    "inventory.shell": ("3c", "layout/graph.build_graph, room_ops build_room, stage-5 review read the SHELL files today"),
    "inventory.items.type_group": ("3e", "chair_clusters.generate_for_cluster for any kind, build instancing"),
    "inventory.items.front": ("4a", "placement owner yaw candidates"),
    "inventory.items.relation.conflict": ("3c", "qc_route / prompt.build_frame close crop"),
    "inventory.items.hosted_ids": ("3b", "generate cavity brief + box_exit cavity check from the inventory"),
    "inventory.items.cavities": ("3b", "same as hosted_ids"),
    "inventory.items.evidence.own_points_n": ("3d", "placement owner ICP eligibility, stage-1 effect exit"),
    "placement.items.asset.route": ("4c", "reconstruct/flow dispatch, qc_route"),
    "placement.items.asset.reference": ("6", "re-roll rule 'changed input'"),
    "placement.items.asset.instance_of": ("4c", "build instancing"),
    "placement.items.articulated": ("4b", "room_qc/validate.py reads the GLB, not this file"),
    "placement.items.pose": ("4a", "build_room._place_in_box reads the SHELL box (one placement owner)"),
    "placement.items.scale": ("4a", "canon smear exit / qc_route"),
    "placement.items.contact": ("4a", "no seed-stage contact measurement stored today"),
    "placement.items.clashes": ("4b", "same"),
    "appearance.surface_items": ("5b", "stage-3 surface items (posters, screens, rug, vents; evidence_kit/rectify.py) + "
                                       "the stage-5 table"),
    "object_qc.rows": ("2", "frames / rows / final / measured: prompt.build_frame, review.qc_check, qc_aggregate, qc_route"),
    "object_qc.fix": ("6", "issue_id / cause_stage / fix / end_state: ledger.append_request, orchestrate.run, ledger.carry_out"),
    "scene_qc.*": ("6", "stage 5: the readers of the object_qc fields of the same name"),
    "ops.frames": ("6", "re-check frame choice"), "ops.check": ("5", "op tool"),
    "ops.reason": (None, "free text"), "ops.source": (None, "a report of estimated values is not a reader"),
    # a supervisor OUTPUT with no reader yet: the row state route.CHANGED_UNCHECKED ("the asked property changed and the
    # owner answered, direction not code-readable"). Its reader = the stage-4 re-check verdict of the row's object and
    # factor, handed to route.application; until that step the row is never counted as applied and is carried.
    "requests.state.changed_unchecked": ("6", "stage-4 re-check input of route.application (supervise/review.py objqc verdict)"),
}
# Owners (route.OWNER_STAGES) and the reader of the rows addressed to them. OWNER_READERS = built: module:function whose
# source calls the ledger reader. OWNER_READER_STEP = not built: the step that builds the owner's input reader + what it is
# (the same expiry as above). An owner in neither table fails the check: no row may go to
# an owner whose reader has no named step.
OWNER_READERS = {
    "gen_coder": ("litereality_agent.models.object_generation.generate:carried_feedback", "carried_for("),
    # the stage-1 add path reads its existence requests (box-less entry)
    "seed": (f"{_SRN}:boxless_requests", "pending_requests("),
    # the reference
    # owner reads its stage-4 re-make requests (route.QC_OPS["remake_reference"]) into the reference prompt + QC-frame crops.
    "reference": ("litereality_agent.pipeline.scene_init.ingest.references.object_references:qc_remake_requests",
                  "pending_requests("),
}
OWNER_READER_STEP = {
    # There is no author session; route.rule routes no row to the author. The owner stays listed
    # only because stored runs carry owner=author rows.
    "author": ("5", "none: no author session (no row is routed to it; stored rows are read only)"),
    "box": ("6", "stage-1 set_box through seed_edit/correct.py request_check (return path: a size / position row re-measures the box)"),
    "crop": ("6", "the row's cited frames enter the crop input of the object (regenerate with the QC frames' crops)"),
    "gen_trellis": ("6", "TRELLIS takes no text: rebuilt only from a changed reference (regenerate entry, re-roll rule)"),
    "none": ("6", "unverified list / untyped remark: stage-4 rows judge every id x frame x factor, so no row is left without an owner"),
}
# The EXISTENCE REQUEST: the writer (a final-major
# photo_only thing of the QC table) and the reader (the stage-1 add path) are coded against one
# text. It is a request row of the shared schema with type "missing_extra", owner "seed", object_ids = the host / neighbour
# ids it names ([] = none), frames = every frame of `seen`, defect = the judge's phrase, and row["existence"] = this payload:
#   name  the judge's plain kind word (one noun phrase; existence and kind are the model's to decide)
#   seen  one entry per frame that shows it: the capture frame number + the frame cell (review.qc_cell: left|centre|right -
#         top|middle|bottom). No size, no coordinate: the box is measured by code in the add path.
# Writer = supervise/route.py existence_requests (orchestrate.fix_round, stage-5 table); reader = seed_edit/run.py
# boxless_requests (OWNER_READERS["seed"]); `where` = "" for a stage-1 list row whose frames carry no cell (the proposal
# question then looks at the whole photo).
EXISTENCE_REQUEST = {"name": "str", "seen": [{"frame": "int", "where": "str"}]}


def _waiting(step: str | None) -> bool:
    """True while `step` is not finished in this tree (None = no step: the entry never expires)."""
    return step is None or step not in STEPS_DONE


def reader_step(owner: str) -> dict:
    """Who reads a row addressed to `owner`: {"built": True, "reader"} or {"built": False, "step", "reader"}."""
    if owner in OWNER_READERS:
        return {"built": True, "reader": OWNER_READERS[owner][0]}
    step, what = OWNER_READER_STEP[owner]
    return {"built": False, "step": step, "reader": what}


def check_existence_request(row: dict) -> None:
    """Raise unless `row` is a writable existence request: shared schema + EXISTENCE_REQUEST payload, type missing_extra,
    owner seed named by the caller's code, every seen frame among the row's frames, and a BUILT reader on the owner side."""
    errors: list[str] = []
    _validate(row["existence"], EXISTENCE_REQUEST, "requests.existence", errors)
    if row.get("type") != "missing_extra" or row.get("owner") != "seed":
        errors.append(f"an existence request is type 'missing_extra' for owner 'seed', got {row.get('type')!r} / {row.get('owner')!r}")
    if not errors:
        seen = [s["frame"] for s in row["existence"]["seen"]]
        if not seen or not row["existence"]["name"].strip() or sorted(set(seen)) != sorted(set(row.get("frames") or [])):
            errors.append(f"name and >= 1 seen entry are needed, and frames = the frames of seen (frames {row.get('frames')!r}, "
                          f"seen {seen!r})")
    if errors:
        raise ValueError("existence request does not validate: " + "; ".join(errors))
    nxt = reader_step("seed")
    if not nxt["built"]:
        raise ValueError(f"existence request not written: owner seed has no reader until step {nxt['step']} ({nxt['reader']}); "
                         f"until then the row ends in its end state and the report")


FIELDS_DELETED = ("inventory.items.exist", "inventory.items.reason", "inventory.items.keep.reason",
                  "inventory.items.relation.contact_surface", "placement.items.asset.attempt", "placement.items.method",
                  "appearance.lights.source")   # fields that must not come back


def _flat(schema, prefix: str) -> list[str]:
    out = []
    for k, v in schema.items():
        if isinstance(v, list):
            v = v[0]
        out += _flat(v, f"{prefix}.{k}") if isinstance(v, dict) else [f"{prefix}.{k}"]
    return out


def field_paths() -> list[str]:
    """Every schema leaf as a dotted path: inventory.items.keep.rule, ops.issue_id, ..."""
    return [p for name, s in SCHEMAS.items() for p in _flat(s, name)]


def _typed(v, t) -> bool:
    if isinstance(t, tuple):   # closed values and / or type names
        return any((v is None) if x is None else (_typed(v, x) if x in ("str", "num", "int") else v == x) for x in t)
    if t == "any":
        return True
    if t == "str":
        return isinstance(v, str)
    if t == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "num":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if t == "vec3":
        return isinstance(v, list) and len(v) == 3 and all(_typed(x, "num") for x in v)
    if t == "list":
        return isinstance(v, list)
    raise ValueError(f"schema type {t!r}")


# schema leaves that may be absent (files written before the key existed); present = type-checked as any key
FIELDS_OPTIONAL = {"appearance.items.glass_part", "appearance.items.glazing_rgb"}


def _validate(v, schema, at: str, errors: list[str]) -> None:
    if not isinstance(v, dict):
        errors.append(f"{at}: not an object")
        return
    for k in sorted(set(v) - set(schema)):
        import re
        tag = ("deleted by the spec" if re.sub(r"\[\d+\]", "", f"{at}.{k}") in FIELDS_DELETED
               else "no reader (not in the schema)")
        errors.append(f"{at}.{k}: {tag}")
    for k, t in schema.items():
        if k not in v:
            import re as _re
            if _re.sub(r"\[\d+\]", "", f"{at}.{k}") in FIELDS_OPTIONAL:
                continue
            errors.append(f"{at}.{k}: missing")
        elif isinstance(t, list):
            if not isinstance(v[k], list):
                errors.append(f"{at}.{k}: not a list")
            else:
                for i, x in enumerate(v[k]):
                    _validate(x, t[0], f"{at}.{k}[{i}]", errors)
        elif isinstance(t, dict):
            _validate(v[k], t, f"{at}.{k}", errors)
        elif not _typed(v[k], t):
            errors.append(f"{at}.{k}: {v[k]!r} is not {t!r}")


def validate_stage_file(name: str, data) -> list[str]:
    """Schema errors of one stage file (or of one "ops" line): unknown keys, missing keys, wrong types / closed values,
    duplicate item ids. [] = valid."""
    if name not in SCHEMAS:
        raise ValueError(f"stage file {name!r}: one of {tuple(SCHEMAS)}")
    errors: list[str] = []
    _validate(data, SCHEMAS[name], name, errors)
    ids = [x.get("id") for x in (data.get("items") or []) if isinstance(x, dict)] if isinstance(data, dict) else []
    dup = sorted({i for i in ids if isinstance(i, str) and ids.count(i) > 1})
    if dup:
        errors.append(f"{name}.items: ids not unique: {dup}")
    return errors


def stage_file_path(scene_dir, name: str) -> Path:
    if name not in STAGE_FILES:
        raise ValueError(f"stage file {name!r}: one of {STAGE_FILES}")
    return scene_root(scene_dir) / "stages" / f"{name}.json"


def write_stage_file(scene_dir, name: str, data: dict) -> Path:
    """Validate, then write <scene>/stages/<name>.json (every writer validates before writing; an invalid file raises and
    nothing is written). An inventory with a new version keeps the previous one beside it (inventory.v<n>.json)."""
    errors = validate_stage_file(name, data)
    if errors:
        raise ValueError(f"{name}.json does not validate ({len(errors)}): " + "; ".join(errors[:8]))
    p = stage_file_path(scene_dir, name)
    if name == "inventory" and p.is_file():
        old = json.loads(p.read_text())
        if old.get("version") != data["version"]:
            p.with_name(f"inventory.v{old.get('version')}.json").write_text(json.dumps(old, indent=1, ensure_ascii=False))
    return save(_jsonable(data), p)


def read_stage_file(scene_dir, name: str) -> dict | None:
    """The stage file, or None when it is absent. A file that does not validate raises (never read half-valid)."""
    p = stage_file_path(scene_dir, name)
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    errors = validate_stage_file(name, data)
    if errors:
        raise ValueError(f"{p} does not validate ({len(errors)}): " + "; ".join(errors[:8]))
    return data


def check_field_readers(src_root, tag: str | None = None) -> list[str]:
    """The static check of the reader rule over `src_root` (a tree's src/): every schema key has a FIELD_READERS entry, every
    entry names an existing function whose source contains the key as a quoted string, no entry is left for a key that is
    not in a schema, and no schema key is a deleted / not-yet-added field. Source is parsed, nothing is imported."""
    import ast
    import re
    src_root = Path(src_root)
    errors, paths = [], field_paths()
    # expiry of the pending readers, owners without a reader, the step a tag names.
    # "frozen" = the step is in the finished SET (STEPS_DONE), not "at or before a linear position".
    done = ", ".join(STEPS_DONE)
    for s in STEPS_DONE:
        if s not in STEPS:
            errors.append(f"STEPS_DONE: {s!r} is not a build step ({STEPS})")
    for p, (step, what) in FIELDS_NOT_ADDED.items():
        if step is not None and step not in STEPS:
            errors.append(f"{p}: pending reader names no build step ({step!r})")
        elif not _waiting(step):
            errors.append(f"{p}: step {step} is frozen (finished steps: {done}) but the field has no reader yet ({what}): "
                          f"move it to SCHEMAS + FIELD_READERS or the step is not done")
    # a key read only by a stage exit check is owed a downstream reader
    for p in paths:
        only_exit = bool(FIELD_READERS.get(p)) and all(r in EXIT_CHECKS for r in FIELD_READERS[p])
        if only_exit and p not in READERS_OWED:
            errors.append(f"{p}: read only by an exit check {FIELD_READERS[p]}: add a downstream reader, or list it in "
                          f"READERS_OWED with the step that must add it")
        elif p in READERS_OWED and not only_exit:
            errors.append(f"{p}: listed in READERS_OWED but it has a reader that is not an exit check: remove the stale entry")
    for p, (step, what) in READERS_OWED.items():
        if p not in paths:
            errors.append(f"{p}: READERS_OWED entry for a key that is in no schema")
        elif step not in STEPS:
            errors.append(f"{p}: owed reader names no build step ({step!r})")
        elif not _waiting(step):
            errors.append(f"{p}: step {step} is frozen (finished steps: {done}) but the field is still read only by an exit "
                          f"check; the reader it is owed: {what}")
    for owner in R.OWNER_STAGES:
        if owner in OWNER_READERS:
            ref, call = OWNER_READERS[owner]
            mod, _, fn = ref.partition(":")
            f = src_root / (mod.replace(".", "/") + ".py")
            text = f.read_text(encoding="utf-8") if f.is_file() else ""
            node = next((n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == fn), None) \
                if text else None
            if node is None or call not in (ast.get_source_segment(text, node) or ""):
                errors.append(f"owner {owner}: reader {ref} does not exist or does not call the ledger reader {call}")
        elif owner not in OWNER_READER_STEP:
            errors.append(f"owner {owner}: rows are routed to it but it has neither a reader nor a named step that builds one")
        elif OWNER_READER_STEP[owner][0] not in STEPS or not _waiting(OWNER_READER_STEP[owner][0]):
            errors.append(f"owner {owner}: step {OWNER_READER_STEP[owner][0]} is frozen (finished steps: {done}) but the "
                          f"owner still has no reader ({OWNER_READER_STEP[owner][1]})")
    named = re.search(r"step(\d+[a-z]?)", tag or "")
    if named and named.group(1) not in STEPS_DONE:
        errors.append(f"snapshot tag {tag!r} names step {named.group(1)} but that step is not in the finished set "
                      f"STEPS_DONE = ({done}) of this tree (supervise/ledger.py)")
    for p in paths:
        if p in FIELDS_DELETED or p in FIELDS_NOT_ADDED:
            errors.append(f"{p}: in a schema although listed as deleted / not added yet")
        if not FIELD_READERS.get(p):
            errors.append(f"{p}: schema key without a reader entry in FIELD_READERS")
    for p in sorted(set(FIELD_READERS) - set(paths)):
        errors.append(f"{p}: reader entry for a key that is in no schema")
    trees: dict[str, object] = {}
    for p in paths:
        key = p.rsplit(".", 1)[1]
        for ref in FIELD_READERS.get(p) or ():
            mod, _, fn = ref.partition(":")
            f = src_root / (mod.replace(".", "/") + ".py")
            if mod not in trees:
                trees[mod] = (f.read_text(encoding="utf-8"), ast.parse(f.read_text(encoding="utf-8"))) if f.is_file() else None
            if trees[mod] is None:
                errors.append(f"{p}: reader module {mod} not found under {src_root}")
                continue
            text, tree = trees[mod]
            node = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and n.name == fn), None)
            if node is None:
                errors.append(f"{p}: reader {ref} does not exist")
                continue
            body = ast.get_source_segment(text, node) or ""
            if f'"{key}"' not in body and f"'{key}'" not in body:
                errors.append(f"{p}: reader {ref} does not reference the key {key!r}")
    return errors


# ── op log <scene>/ops.jsonl (only the fields that have a reader) ────────────────────────────────────────
def ops_path(scene_dir=None) -> Path:
    return scene_root(scene_dir) / "ops.jsonl"


def append_op(scene_dir, row: dict) -> dict:
    """One closed operation: {stage, session, op (OP_NAMES), object_id, issue_id (a row id, or "own"), before, after}.
    id OP-NNNN and t are stamped here. Raises on a field outside the schema."""
    p = ops_path(scene_dir)
    with _locked(p):
        n = len(_read_jsonl(p))
        line = {"decision": None, **_jsonable(row), "id": f"OP-{n:04d}", "t": row.get("t") or _now()}
        prior = ([o["decision"] for o in _read_jsonl(p) if isinstance(o.get("decision"), dict)]
                 if line["decision"] is not None else [])  # no lower final-say rule over a higher one
        errors = validate_stage_file("ops", line) + (check_decision(line["decision"], prior) if line["decision"] is not None
                                                     else [])
        if errors:
            raise ValueError("op line does not validate: " + "; ".join(errors))
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
    return line


def ops(scene_dir=None) -> list[dict]:
    return _read_jsonl(ops_path(scene_dir))


# ── decision record of the agent <-> code split ────────────────────────────────────────────
# Agents judge images and write code well, but are poor at numbers; a measured box can also be wrong, so both sides are
# recorded. One record per decision, stored in the op line's `decision` key (append_op).
# Agent = a CLOSED answer (direction word, candidate id, kind), never a free metre / angle; code = measurements + candidates.
DECISION_KINDS = ("size", "facing", "position", "extra", "identity", "keep", "duplicate", "merge_split", "desk_pair",
                  "wall_host", "floor_contact", "boxless_add", "boxless_size", "soft_rigid", "mass", "support", "glass",
                  "missing", "reference_image", "person", "fragment", "moving_parts")
DECISION_AMBIGUITY = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A10", "A12", "A13", "A14")
CODE_CERTAINTY = ("closed", "open", "absent")   # closed = measured end (strip seen empty / own points end there in >= 2 frames)
FINAL_BY = ("code", "agent", "crosscheck", "prior")
FINAL_RULES = ("measured_closed", "measured_confirms_agent", "agreed_agent_over_open", "single_agent_no_change",
               "agent_disagree_previous", "crosscheck_pick", "crosscheck_owed", "class_prior", "code_only", "agent_only")
AGENT_KEYS = ("value", "answers", "agreed", "frames", "source")
CODE_KEYS = ("value", "certainty", "signal")
SIGNAL_KEYS = ("ends_confirmed", "frames", "depth_points", "rule")
FINAL_KEYS = ("value", "by", "rule", "estimated")
AMBIG_KEYS = ("flag", "candidates", "why")
DECISION_KEYS = ("decision_id", "kind", "ambiguity", "object_id", "agent", "code", "final", "ambiguous", "reader")
NO_ANSWER = ("cannot_tell", "cannot_see", "unknown", "", None)   # closed answers that carry no value (= ask.py "unknown")
AGREE_MIN = 2   # = seed_edit/write.py NO_OBJECT_MIN_VIEWS 2 / ask.py AGREE_RULE (two independent answers), not a new value


def agent_vote(answers: dict, source: str = "stage4_qc") -> dict:
    """{frame or session: closed value} -> the agent part of a record. agree2 semantics (seed_edit/ask.py AGREE_RULE) over
    independent answers: values in NO_ANSWER are ignored; agreed True = >= AGREE_MIN answers and all equal; False = they
    differ (value None: no new state); None = one answer only (value = that answer, not agreed)."""
    got = {k: v for k, v in (answers or {}).items() if v not in NO_ANSWER}
    vals = sorted({json.dumps(v, sort_keys=True) for v in got.values()})
    frames = sorted(int(k) for k in got if str(k).lstrip("-").isdigit())
    if not got:
        return {"value": None, "answers": dict(answers or {}), "agreed": None, "frames": [], "source": source}
    if len(vals) > 1:
        return {"value": None, "answers": got, "agreed": False, "frames": frames, "source": source}
    v = next(iter(got.values()))
    return {"value": v, "answers": got, "agreed": True if len(got) >= AGREE_MIN else None, "frames": frames,
            "source": source}


def final_say(agent: dict, certainty: str, code_agrees: bool | None) -> tuple[str, str, bool]:
    """The design's general final-say rule -> (final.by, final.rule, estimated). certainty = CODE_CERTAINTY of the code side;
    code_agrees = the CLOSED measurement supports the agent's value (True), contradicts it (False), or None (not measured).
    measured CLOSED > agreed agent answer > single agent answer > class prior; never a threshold fitted on one scene."""
    if certainty == "closed":
        if agent.get("value") is not None and code_agrees:
            return "code", "measured_confirms_agent", False
        return "code", "measured_closed", False
    if agent.get("agreed") is False:
        return "prior", "agent_disagree_previous", True
    if agent.get("agreed") is True and agent.get("value") is not None:
        return "agent", "agreed_agent_over_open", True
    if agent.get("value") is not None:
        return "prior", "single_agent_no_change", True
    return "prior", "class_prior", True


def decision_record(*, kind: str, object_id: str, key: str = "", ambiguity: str | None = None, agent: dict | None = None,
                    code: dict | None = None, final: dict, ambiguous: dict | None = None, reader: str) -> dict:
    """One decision record; raises when it does not validate."""
    ag = {"value": None, "answers": {}, "agreed": None, "frames": [], "source": "", **(agent or {})}
    co = {"value": None, "certainty": "absent", **(code or {})}
    co["signal"] = {"ends_confirmed": [], "frames": [], "depth_points": 0, "rule": "", **(co.get("signal") or {})}
    am = {"flag": False, "candidates": [], "why": "", **(ambiguous or {})}
    rec = _jsonable({"decision_id": f"{kind}:{object_id}:{key}", "kind": kind, "ambiguity": ambiguity,
                     "object_id": object_id, "agent": {k: ag[k] for k in AGENT_KEYS},
                     "code": {k: co[k] for k in CODE_KEYS}, "final": {k: final.get(k) for k in FINAL_KEYS},
                     "ambiguous": {k: am[k] for k in AMBIG_KEYS}, "reader": reader})
    errors = check_decision(rec)
    if errors:
        raise ValueError("decision record does not validate: " + "; ".join(errors))
    return rec


# Later judges and loops must not overwrite an earlier, better founded decision: a decision
# record may not be overwritten by a later step whose final-say rule is LOWER (final_say):
# measured CLOSED > agreed agent answer / cross-check pick > single agent answer > prior. Same decision_id, different final
# value, lower rank = refused (check_decision(rec, prior=...) error; append_op raises; decide_round keeps the earlier one).
FINAL_RANK = {"measured_closed": 3, "measured_confirms_agent": 3, "agreed_agent_over_open": 2, "crosscheck_pick": 2,
              "single_agent_no_change": 1, "agent_disagree_previous": 1, "agent_only": 1, "code_only": 1,
              "crosscheck_owed": 0, "class_prior": 0}


def overwrite_errors(rec: dict, prior: list[dict]) -> list[str]:
    """Errors when `rec` would overwrite an earlier record of the same decision_id with a higher final-say rank and a
    different final value. prior = earlier decision records (any order)."""
    e = []
    r_new = FINAL_RANK.get((rec.get("final") or {}).get("rule"), 0)
    v_new = json.dumps((rec.get("final") or {}).get("value"), sort_keys=True)
    for p in prior or []:
        if not isinstance(p, dict) or p.get("decision_id") != rec.get("decision_id"):
            continue
        r_old = FINAL_RANK.get((p.get("final") or {}).get("rule"), 0)
        if r_old > r_new and json.dumps((p.get("final") or {}).get("value"), sort_keys=True) != v_new:
            e.append(f"decision {rec.get('decision_id')}: final rule {rec['final']['rule']!r} (rank {r_new}) may not "
                     f"overwrite {p['final']['rule']!r} (rank {r_old})")
    return e


def prior_decisions(scene_dir, decision_id: str) -> list[dict]:
    """Earlier decision records of this decision_id in the scene's ops.jsonl (oldest first)."""
    return [o["decision"] for o in ops(scene_dir) if isinstance(o.get("decision"), dict)
            and o["decision"].get("decision_id") == decision_id]


def check_decision(rec, prior: list[dict] | None = None) -> list[str]:
    """Shape errors of one decision record ([] = valid): exact keys, closed values, types. prior = earlier records
    of the scene: a lower final-say rule may not overwrite a higher one (overwrite_errors)."""
    if not isinstance(rec, dict):
        return ["decision: not an object"]
    e = [f"decision.{k}: missing" for k in DECISION_KEYS if k not in rec]
    e += [f"decision.{k}: not a field" for k in rec if k not in DECISION_KEYS]
    if e:
        return e
    if rec["kind"] not in DECISION_KINDS:
        e.append(f"decision.kind: {rec['kind']!r} not in DECISION_KINDS")
    if rec["ambiguity"] is not None and rec["ambiguity"] not in DECISION_AMBIGUITY:
        e.append(f"decision.ambiguity: {rec['ambiguity']!r}")
    for k in ("decision_id", "object_id", "reader"):
        if not isinstance(rec[k], str):
            e.append(f"decision.{k}: not a str")
    if ":" not in str(rec.get("reader")):
        e.append("decision.reader: not module:function")
    for k, keys in (("agent", AGENT_KEYS), ("code", CODE_KEYS), ("final", FINAL_KEYS), ("ambiguous", AMBIG_KEYS)):
        v = rec[k]
        if not isinstance(v, dict) or set(v) != set(keys):
            e.append(f"decision.{k}: keys {sorted(v) if isinstance(v, dict) else v!r} != {sorted(keys)}")
    if e:
        return e
    if rec["agent"]["agreed"] not in (True, False, None):
        e.append("decision.agent.agreed: not True / False / None")
    if not isinstance(rec["agent"]["frames"], list):
        e.append("decision.agent.frames: not a list")
    if rec["code"]["certainty"] not in CODE_CERTAINTY:
        e.append(f"decision.code.certainty: {rec['code']['certainty']!r}")
    sig = rec["code"]["signal"]
    if not isinstance(sig, dict) or set(sig) != set(SIGNAL_KEYS):
        e.append(f"decision.code.signal: keys != {sorted(SIGNAL_KEYS)}")
    if rec["final"]["by"] not in FINAL_BY:
        e.append(f"decision.final.by: {rec['final']['by']!r}")
    if rec["final"]["rule"] not in FINAL_RULES:
        e.append(f"decision.final.rule: {rec['final']['rule']!r}")
    if not isinstance(rec["final"]["estimated"], bool):
        e.append("decision.final.estimated: not a bool")
    if not isinstance(rec["ambiguous"]["flag"], bool) or not isinstance(rec["ambiguous"]["candidates"], list):
        e.append("decision.ambiguous: flag bool + candidates list")
    if prior and not e:
        e += overwrite_errors(rec, prior)
    return e


# ── cross-run id matching of carried rows ─────────────────────────────────────────────────────────────
CARRY_IOU = 0.25  # same value as the box association of the stage-1 fusion (arbitrary)
UNMATCHED = "carried_unmatched"   # status of a carried row whose object has no item in this run's inventory (reported)


def _footprint(box: dict) -> list[tuple[float, float]]:
    cx, cy = float(box["center"][0]), float(box["center"][1])
    hx, hy = float(box["size"][0]) / 2, float(box["size"][1]) / 2
    c, s = math.cos(math.radians(float(box["yaw"]))), math.sin(math.radians(float(box["yaw"])))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def _clip(subject: list, a: tuple, b: tuple) -> list:
    """Sutherland-Hodgman: the part of `subject` on the left of the edge a -> b."""
    def side(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    out = []
    for i, p in enumerate(subject):
        q = subject[(i + 1) % len(subject)]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0) and sp != sq:
            t = sp / (sp - sq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _area(poly: list) -> float:
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))) / 2


def box_iou3d(a: dict, b: dict) -> float:
    """3D IoU of two yawed boxes {center, size, yaw (deg, about up)} in the Z-up room frame: footprint polygon intersection
    x height overlap over the union volume."""
    for box in (a, b):
        if len(box["center"]) != 3 or len(box["size"]) != 3 or "yaw" not in box:
            raise ValueError(f"box {box!r}: center, size, yaw")
    pa, pb = _footprint(a), _footprint(b)
    inter = pa
    for i in range(4):
        if not inter:
            break
        inter = _clip(inter, pb[i], pb[(i + 1) % 4])
    za, zb = (a["center"][2] - a["size"][2] / 2, a["center"][2] + a["size"][2] / 2), \
             (b["center"][2] - b["size"][2] / 2, b["center"][2] + b["size"][2] / 2)
    h = min(za[1], zb[1]) - max(za[0], zb[0])
    if len(inter) < 3 or h <= 0:
        return 0.0
    vi = _area(inter) * h
    va, vb = (float(x["size"][0]) * float(x["size"][1]) * float(x["size"][2]) for x in (a, b))
    return vi / (va + vb - vi) if va + vb - vi > 0 else 0.0


def match_carried(carried_objects: list[dict], items: list[dict]) -> dict[str, dict]:
    """Old object id -> {"id": this run's item id | None, "iou"} for the object snapshots a carried row stores
    ({id, build_tag, box}): the kept item of the same build_tag with the largest 3D IoU, when >= CARRY_IOU. A snapshot
    without a box, or with no such item, maps to None (the row is reported as carried_unmatched, never dropped)."""
    kept = [it for it in items if it["keep"]["state"] == "kept"]
    out = {}
    for o in carried_objects:
        best, best_iou = None, 0.0
        if o.get("box"):
            for it in kept:
                if it["build_tag"] != o.get("build_tag"):
                    continue
                v = box_iou3d(o["box"], it["box"])
                if v > best_iou:
                    best, best_iou = it["id"], v
        ok = best is not None and best_iou >= CARRY_IOU
        out[o["id"]] = {"id": best if ok else None, "iou": round(best_iou, 3), "best": best}
    return out


def carried_unmatched(scene_dir=None) -> list[dict]:
    """Carried rows whose object has no item in this run's inventory (status UNMATCHED): for the stage report."""
    return [r for r in requests(scene_dir) if r["id"].startswith(CARRIED_PREFIX) and r["status"] == UNMATCHED]


# ── key zones of the two build lines (rule = the comment block above STEPS) ─────────────────────────
def _flat_types(schema, prefix: str) -> dict:
    out = {}
    for k, v in schema.items():
        if isinstance(v, list):
            v = v[0]
        if isinstance(v, dict):
            out.update(_flat_types(v, f"{prefix}.{k}"))
        else:
            out[f"{prefix}.{k}"] = v
    return out


def zone_table() -> dict:
    """Everything a build line can change in this file's tables, as {key: JSON value}:
    field:<path> = {type, readers, pending, owed} (SCHEMAS leaf type, FIELD_READERS, FIELDS_NOT_ADDED, READERS_OWED);
    owner:<name> = {reader, step}; done:<step> = finished or not; table:<NAME> = the mainline-only tables."""
    types = {p: t for name, s in SCHEMAS.items() for p, t in _flat_types(s, name).items()}
    t = {}
    for p in set(types) | set(FIELD_READERS) | set(FIELDS_NOT_ADDED) | set(READERS_OWED):
        t["field:" + p] = {"type": types.get(p), "readers": FIELD_READERS.get(p), "pending": FIELDS_NOT_ADDED.get(p),
                           "owed": READERS_OWED.get(p)}
    for o in set(OWNER_READERS) | set(OWNER_READER_STEP):
        t["owner:" + o] = {"reader": OWNER_READERS.get(o), "step": OWNER_READER_STEP.get(o)}
    for s in STEPS:
        t["done:" + s] = s in STEPS_DONE
    t.update({"table:STEPS": STEPS, "table:LINE_STEPS": LINE_STEPS, "table:ZONES": ZONES, "table:EXIT_CHECKS": EXIT_CHECKS,
              "table:FIELDS_DELETED": FIELDS_DELETED, "table:EXISTENCE_REQUEST": EXISTENCE_REQUEST,
              "table:SIZE_SOURCES": SIZE_SOURCES})
    return json.loads(json.dumps(t, sort_keys=True))


def zone_lines(key: str, base: dict) -> list[str]:
    """The lines that may change `key` ([] = mainline only). A field: the line whose prefix it is under + the line whose
    step the MAINLINE table (`base`) names as owing its reader. An owner: the line of the step the mainline table names
    for its reader; an owner whose reader is built = the request path = the QC line. done:<step>: the step's line."""
    kind, _, name = key.partition(":")
    by_step = {s: ln for ln, steps in LINE_STEPS.items() for s in steps}
    if kind == "field":
        lines = {ln for ln, prefixes in ZONES.items() if name.startswith(tuple(prefixes))}
        b = base.get(key) or {}
        lines |= {by_step[e[0]] for e in (b.get("pending"), b.get("owed")) if e and e[0] in by_step}
        return sorted(lines)
    if kind == "owner":
        step = ((base.get(key) or {}).get("step") or [None])[0]
        return [by_step[step]] if step in by_step else ([] if step else ["qc"])
    if kind == "done":
        return [by_step[name]] if name in by_step else []
    return []


def zone_base_path(src_root) -> Path:
    return Path(src_root).resolve().parent / ZONE_BASE_FILE


def write_zone_base(src_root, mainline: str) -> Path:
    """Store this tree's table as the mainline table of snapshot `mainline` (run once per mainline merge, before its freeze)."""
    p = zone_base_path(src_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"mainline": mainline, "written_by": "supervise/ledger.py zone-base (never by hand)",
                             "table": zone_table()}, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return p


def check_zones(src_root, tag: str | None = None, now: dict | None = None) -> list[str]:
    """This tree's zone_table() (or `now`) against the stored mainline table. A mainline merge (tag ...main_m<N>...): any key
    may differ from the previous mainline, but the stored table must have been rewritten for this snapshot (equal to the
    tree, named lra_<tag>). Any other tree: the changed keys must all lie in ONE line's zone - no mainline-only key, no keys
    of both lines - and, when the tag names a step, in the zone of that step's line. -> errors ([] = inside the zone)."""
    import re
    p = zone_base_path(src_root)
    if not p.is_file():
        return [f"zone base {p} is missing: write it at the mainline merge (ledger zone-base <src root> <snapshot name>)"]
    stored = json.loads(p.read_text())
    base, now = stored["table"], zone_table() if now is None else now
    changed = sorted(k for k in set(base) | set(now) if base.get(k) != now.get(k))
    if re.search(r"main_m\d+", tag or ""):
        errors = []
        if stored.get("mainline") != f"lra_{tag}":
            errors.append(f"mainline snapshot lra_{tag}: the stored zone base is named {stored.get('mainline')!r}; rewrite it "
                          f"(ledger zone-base <src root> lra_{tag})")
        if changed:
            errors.append(f"mainline snapshot lra_{tag}: the stored zone base differs from the tree in {len(changed)} key(s) "
                          f"{changed[:6]}; rewrite it (ledger zone-base)")
        return errors
    errors, lines = [], {k: zone_lines(k, base) for k in changed}
    for k in changed:
        if not lines[k]:
            errors.append(f"{k}: a mainline-only key was changed (only a mainline merge snapshot ...main_m<N>... may)")
    owned = {k: v for k, v in lines.items() if v}
    common = set.intersection(*(set(v) for v in owned.values())) if owned else set()
    if owned and not common:
        errors.append("the diff touches the zones of both lines: " + "; ".join(f"{k} -> {'/'.join(v)}" for k, v in owned.items()))
    named = re.search(r"step(\d+[a-z]?)", tag or "")
    if named and owned:
        line = next((ln for ln, steps in LINE_STEPS.items() if named.group(1) in steps), None)
        outside = sorted(k for k, v in owned.items() if line not in v)
        if outside:
            errors.append(f"snapshot tag {tag!r} names step {named.group(1)} (line {line or 'mainline'}) but the diff changes "
                          f"keys outside that line's zone: {outside}")
    return errors


def main(argv=None) -> int:
    """python -m litereality_agent.pipeline.supervise.ledger check-readers <src root> [<snapshot tag>] -> rc 1 + the errors
    when a schema key has no real reader or a line changed a key outside its zone (run it before a
    freeze). `zone-base <src root> <mainline snapshot name>` stores the tree's table as the mainline table."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 3 and argv[0] == "zone-base":
        p = write_zone_base(argv[1], argv[2])
        print(f"zone base: {p} = the table of {argv[2]} ({len(zone_table())} keys)")
        return 0
    if len(argv) not in (2, 3) or argv[0] != "check-readers":
        print("usage: ledger check-readers <src root> [<snapshot tag>] | ledger zone-base <src root> <mainline snapshot name>",
              file=sys.stderr)
        return 2
    tag = argv[2] if len(argv) == 3 else None
    errors = check_field_readers(argv[1], tag)
    zone = check_zones(argv[1], tag)
    for e in errors:
        print("FIELD_READERS: " + e, file=sys.stderr)
    for e in zone:
        print("ZONES: " + e, file=sys.stderr)
    print(f"field-reader check (steps done {','.join(STEPS_DONE)}): {len(field_paths())} schema keys, "
          f"{len(FIELDS_NOT_ADDED)} pending readers, {len(READERS_OWED)} owed readers, {len(OWNER_READERS)} owners with a "
          f"reader + {len(OWNER_READER_STEP)} with a named step, keys outside their zone {len(zone)}, "
          f"{len(errors) + len(zone)} error(s)")
    return 1 if errors or zone else 0


if __name__ == "__main__":
    raise SystemExit(main())
