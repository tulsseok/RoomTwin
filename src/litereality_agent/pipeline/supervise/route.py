"""Code router of the supervisor.

The judge (B2 / B3 review) names objects, the issue type, frames and the defect; THIS code picks the owner stage and the
operation from (issue type, the builder of each named object). Code never reads the defect text: the type comes from the
judge's schema (agent/tools/critic/tool.py), the builder from the run's own files (seed room_layout source_glb ->
routing_manifest route / chair clusters). An issue whose objects have different owners is split into one row per owner
("a remark of two types is two issues", the schema's own rule, applied to owners), so every row has exactly one owner.

Router lines, in order (no in-run re-entry exists: the row goes to the next run's gen_trellis / gen_coder input):
  shape_pose on a TRELLIS object          -> gen_trellis
  shape_pose on a coder object            -> gen_coder
  shape_pose on a chair-cluster member    -> gen_trellis, not_executable_here (cluster_and_generate rewrites every cluster)
  shape_pose on an opening                -> gen_trellis, not_executable_here (no one-opening re-entry)
  shape_pose on a wall / floor            -> box, not_executable_here (the shell comes from the stage-1 box step)
  shape_pose on an author-made object     -> seed, not_executable_here: the owner of a primitive prop is the add
      path from unassigned boxes (seed_edit/surfaces.py); primitives are not an acceptable end state
  material                                -> coder object: gen_coder; other: none (stage-4 / 5 QC; there is no author session)
  placement                               -> box, not_executable_here (pose is the box)
  missing_extra                           -> seed, not_executable_here (stage-1 box-less add); a part: its builder
  untyped issue / unverified list / channel failure -> none, not_executable_here
The supervisor checks, per stage, whether a remark reached its owner and was applied; a remark that is only written down is
never read again. All 0-call code:
  - A row for an owner whose stage ended before this one (box / seed / crop / reference / gen_trellis / gen_coder) has op None
    and goes to the NAMED next-run input of that owner (ledger.carry_out -> <scene>/supervise/next_run_requests.jsonl; the next
    run reads it as supervise/carried_requests.jsonl, ledger.carried).
  - guard(): a missing-object row (missing_extra) names no object id by nature; its evidence is the cited frames.
    No evidence doubt is an end state: doubts stay in `checks` and the row is delivered to its owner, who confirms
    against the photo or refuses with a reason.
  - stage checks (section at the end): DELIVERED = the row id is in the input the owner consumed (read back from the owner's
    own artifact); APPLIED = the owner's output moved the way the row's code-built target asks, or the owner refused with a
    reason. APPLIED means "the stage may end", never "fixed" (fixed = photo check). "unmeasured" is no end state.
NOT implemented: "shape_pose whose defect concerns a scan-measured overall size -> box". Telling a size remark
from a shape remark needs the defect text, which code must not read (tool.py); such an issue goes
to the generator re-entry, which keeps the scan box fixed (generate._box_fact / _cavity_guard), so a size request is not
executed there either.

Re-roll rule: a generation is repeated only when a named input changed; no identical re-roll.

Further rules:
  - no silent row: a row no owner takes is not_executable_here with the reason (_author / _NO_AUTHOR_READER).
  - material on a coder object -> gen_coder (the asset owner sets its own colours and maps from its
    reference; the issue is attempt-1 feedback). Other classes -> none (stage-4 / stage-5 QC judge colour / light).
  - missing_extra: scope "part" on a generated object -> its builder (the part is built into the asset); otherwise (a whole
    object missing / extra) -> the seed add owner, not_executable_here (the stage-1 box-less add takes
    it in the next run). The remark never sets the new object's box.
  - impact, not count (review rows only): the judge rates each remark's `scope` (supervise/prompt.py SCOPES); a rebuild
    (one coder / TRELLIS session) is given only to a remark rated object or part. detail / room / unrated
    (supervise/review.py sets "unrated" when the judge gave none) -> the same owner, op None, reason in owner_ref.
    Rows without a `scope` key (code-named requests, ledger.append_request) keep the table above.
"""

from __future__ import annotations

from pathlib import Path

ISSUE_TYPES = ("shape_pose", "material", "placement", "missing_extra")   # = the issue schema of supervise/prompt.py
OWNER_STAGES = ("box", "seed", "crop", "reference", "gen_trellis", "gen_coder", "author", "none")
CLASSES = ("coder", "trellis", "chair_cluster", "opening", "shell", "author_made", "unrouted_asset", "absent", "room")
# "room" = the remark names NO object (a room-wide remark); "absent" = it names an id no file of the run has.

_ADD = "pipeline/scene_init/ingest/seed_edit/surfaces.py add_candidates (add from unassigned boxes)"
_BOX = ("stage1/rgbd_scene/build_inputs.py (stage-1 box step, outside the runner: length b2b_fuse.py:80-82, axis "
        "build_inputs.py:772-835, host WALL_HOST_RULE, person :984) + seed_edit boxes; pose is the box")
_CHAIRS = ("pipeline/scene_init/ingest/references/chair_clusters.py:644 cluster_and_generate rewrites every cluster; no "
           "per-cluster entry")
_OPENINGS = "pipeline/scene_init/ingest/references/opening_references.py: no one-opening re-entry"
_SHELL = "stage1/rgbd_scene/build_inputs.py: walls / floor = stage-1 shell, outside the runner"
_UNTYPED = "agent/tools/critic/tool.py:28-35 ISSUE_SCHEMA: the review gave no schema type"
_FRAMES = ("the judge's unverified list: B3 = realism_authoring/acceptance.py review frames fixed at 6; B2 = frame set F "
           "(supervise/review.py frame_set: 6 evenly spaced + code-picked frames for every object visible somewhere)")
_CHANNEL = ("pipeline/realism_authoring/acceptance.py:460 review call returned no review (timeout = $LR_CRITIC_TIMEOUT "
            "setting)")
_UNROUTED = "no builder for this asset in routing_manifest.json / chair_clusters.json"

# Each op: the stage that runs it, where it enters, and what code passes. `values` = the parameters that carry geometry or
# selection (their source is never the defect text); `text` = free text handed to a builder as a hint (no number parsed).
# No op of the review runs in-run (no re-entry, no author session).
OPS: dict[str, dict] = {}
VALUE_FROM_ISSUE_TEXT = ("issue defect",)   # a `values` source that would mean "code takes a value from the VLM text"


def _ended(owner: str, entry: str) -> str:
    return (f"{owner} ran before this stage and has no in-run entry here (no re-entry): the row "
            f"goes to the next run's {owner} input supervise/next_run_requests.jsonl ({entry})")


_GEN_TRELLIS = _ended("gen_trellis", "pipeline/scene_init/reconstruct/flow.py run_for_scan")
_GEN_CODER = _ended("gen_coder", "pipeline/scene_init/reconstruct/flow.py run_procedural_for_scan -> "
                                 "models/object_generation/generate.py --feedback-file")

_SHAPE = {
    "trellis": ("gen_trellis", None, _GEN_TRELLIS),
    "coder": ("gen_coder", None, _GEN_CODER),
    "chair_cluster": ("gen_trellis", None, _CHAIRS),
    "opening": ("gen_trellis", None, _OPENINGS),
    "shell": ("box", None, _SHELL),
    "author_made": ("seed", None, _ADD),
    "unrouted_asset": ("none", None, _UNROUTED),
    "absent": ("seed", None, _ADD),
}


SCOPES = ("object", "part", "detail", "room")   # = supervise/prompt.py SCOPES (the judge's impact rating of one remark)
REBUILD_SCOPES = ("object", "part")
UNRATED = "unrated"   # supervise/review.py: the judge gave no valid scope
_NO_AUTHOR_READER = ("not_executable_here: no author session in this method: stage 1 adds objects, stage 3 sets material / light, "
                     "stage 4 / 5 judge every id x frame x factor")
_MISSING = ("seed add owner " + _ADD + "; it runs before B2 and has no one-object entry; a missing object enters through the "
            "stage-1 box-less add (seed_edit/run.py boxless_entry), never from the remark")


# a material remark
# with no object id (e.g. lighting "excessive directional highlights") does not belong to the seed ADD owner; the
# owner that sets lights and shell materials is stage 3 of the five-stage design.
_ROOM_LIGHT = ("room-wide material / lighting remark (no object id): lights and shell materials are set by stage 3 "
               "(realism_authoring/author/materials.py); never the seed add owner")


def _impact(scope: str) -> str:
    return (f"impact: the judge rated this remark {scope!r}; a rebuild (one coder / TRELLIS session) is given only to remarks "
            f"rated object or part (missing / extra objects and wrong material / colour / shape before cosmetic details)")


def _author(ref: str = "") -> tuple[str, str | None, str]:
    """The rows an author session would take (a room-wide or non-coder material remark, a
    whole missing / extra object) have no author owner any more. A material remark -> "none" = the stage-4 per-object QC and
    the stage-5 scene QC judge colour / light for every id x frame x factor (ledger.OWNER_READER_STEP "none") and route a
    major to the stage-3 entry; the caller sends a missing / extra object to the seed add owner."""
    return ("none", None, _NO_AUTHOR_READER + (f"; {ref}" if ref else ""))


def rule(typ: str, cls: str, scope: str | None = None) -> tuple[str, str | None, str]:
    """(issue type, object class, judge's scope) -> (owner_stage, op or None = not_executable_here, owner_ref).
    scope None = no `scope` key (code-named request / pre-scope fixture): the table without the impact rule."""
    rebuild = scope is None or scope in REBUILD_SCOPES
    if cls == "room":
        if typ == "material":
            return _author(_ROOM_LIGHT)
        cls = "absent"  # every other type (a missing object -> the seed add; shape / placement -> seed / box)
    if typ == "material":
        if cls in ("absent", "unrouted_asset"):
            return _SHAPE[cls]
        if cls == "coder" and rebuild:
            return _SHAPE["coder"]
        return _author(_impact(scope) if cls == "coder" else "")
    if typ == "placement":
        return ("box", None, _BOX)
    if typ == "missing_extra":
        if scope == "part" and cls in ("coder", "trellis"):
            return _SHAPE[cls]
        return ("seed", None, _MISSING + "; author: " + _NO_AUTHOR_READER)
    if typ == "shape_pose":
        owner, op, ref = _SHAPE[cls]
        if cls in ("coder", "trellis") and not rebuild:  # same owner, the impact reason kept (no op either way)
            return (owner, None, _impact(scope))
        return (owner, None, _impact(scope)) if op and not rebuild else (owner, op, ref)
    return ("none", None, _UNTYPED)


def op_for_owner(owner: str, typ: str) -> str | None:
    """The op of an owner named by a requesting stage's code (ledger.append_request with `owner`): the same table as
    rule() read from the owner side; None = that owner has no in-run op (the row goes to its next-run input)."""
    return None  # there is no owner-side op


def _objects(layout) -> list[dict]:
    objs = layout.get("objects", layout) if isinstance(layout, dict) else layout
    if isinstance(objs, dict):
        return [dict(v, id=k) for k, v in objs.items() if isinstance(v, dict)]
    return [o for o in objs if isinstance(o, dict) and "id" in o]


def object_classes(seed_layout, routing_manifest: dict, chair_cluster_ids, room_layout=None) -> dict[str, dict]:
    """id -> {"class", "asset"} from the run's own files. Seed objects: the builder of their source_glb (routing_manifest
    route procedural = coder, trellis = trellis, a chair cluster id = chair_cluster, a door / window asset outside the
    manifest = opening, no glb = shell). Objects only in `room_layout` (the authored room) = author_made."""
    recs = {r["name"]: r for recs in routing_manifest.get("scans", {}).values() for r in recs}
    chairs = set(chair_cluster_ids)
    out = {}
    for o in _objects(seed_layout):
        glb = o.get("source_glb")
        asset = Path(glb).stem if glb else None
        if asset is None:
            cls = "shell"
        elif asset in chairs:
            cls = "chair_cluster"
        elif asset in recs:
            cls = {"procedural": "coder", "trellis": "trellis"}.get(recs[asset].get("route"), "unrouted_asset")
        elif o.get("category") in ("door", "window"):
            cls = "opening"
        else:
            cls = "unrouted_asset"
        out[o["id"]] = {"class": cls, "asset": asset}
    for o in _objects(room_layout or []):
        out.setdefault(o["id"], {"class": "author_made", "asset": None})
    return out


def route(issue: dict, classes: dict[str, dict]) -> list[dict]:
    """One judge issue -> one part per owner: {object_ids, owner_stage, op, owner_ref}. kind "unverified" (the review's
    unverified list) and "channel" (the review returned nothing) -> owner none."""
    ids = [x for x in issue.get("object_ids") or [] if isinstance(x, str)]
    kind = issue.get("kind", "issue")
    if kind in ("unverified", "channel"):
        return [{"object_ids": ids, "owner_stage": "none", "op": None,
                 "owner_ref": _FRAMES if kind == "unverified" else _CHANNEL}]
    typ = issue.get("type")
    if typ not in ISSUE_TYPES:
        return [{"object_ids": ids, "owner_stage": "none", "op": None, "owner_ref": _UNTYPED}]
    scope = issue.get("scope")
    if scope is not None and scope not in SCOPES:
        scope = UNRATED
    groups: dict[tuple, list] = {}
    for x in ids or [None]:
        cls = classes.get(x, {}).get("class", "absent") if x else "room"
        groups.setdefault(rule(typ, cls, scope), []).append(x)
    return [{"object_ids": [x for x in v if x], "owner_stage": k[0], "op": k[1], "owner_ref": k[2]}
            for k, v in groups.items()]


def exec_class(parts: list[dict]) -> str:
    """Rows of one source remark -> yes (every row has an op) | partly (some) | no (none)."""
    ops = [p.get("op") is not None for p in parts]
    return "yes" if ops and all(ops) else "partly" if any(ops) else "no"


def guard(row: dict, layout_ids, frames=None, visibility=None) -> dict:
    """Routing conditions. visibility = {object id: {frame: visible fraction}} (seed_edit/ask.py
    view_scores); None = not measured. -> {"checks": {...}, "status": routed | open | not_executable_here}.
    The one refusal is "no in-run op" (not_executable_here = the owner's stage ended: next-run input). Doubts
    about the judge's evidence (named object not in the layout, cited frame not in F / object not visible there) are kept
    in `checks` (False) and never stop the row (status routed, or open when a check is unmeasured): the owner confirms the
    remark against the photo or refuses it with a reason. A missing-object row (missing_extra) needs no object id; when it
    names objects (hosts / neighbours) they must exist."""
    ids = row.get("object_ids") or []
    missing = row.get("type") == "missing_extra"
    checks = {"objects_exist": (bool(ids) or missing) and all(x in set(layout_ids) for x in ids),
              "type_has_op": row.get("op") is not None}
    refusals = ["type_has_op"]
    if frames is None or visibility is None:
        checks["frames_visible"] = "unmeasured"
    else:
        from litereality_agent.pipeline.scene_init.ingest.seed_edit.ask import VIS_FRAC
        cited = [f for f in row.get("frames") or []]
        if not (cited and all(f in set(frames) for f in cited)):
            checks["frames_visible"] = False
        elif any(x not in visibility for x in ids):   # no scan box to measure (walls, floor, openings, author items)
            checks["frames_visible"] = "unmeasured"
        else:
            checks["frames_visible"] = all(any((visibility.get(x) or {}).get(f, 0) >= VIS_FRAC for f in cited)
                                           for x in ids)
    if any(checks.get(k) is False for k in refusals):
        status = "not_executable_here"
    elif "unmeasured" in checks.values():
        status = "open"
    else:
        status = "routed"
    doubts = sorted(k for k, v in checks.items() if v is False and k not in refusals)
    return {"checks": checks, "status": status, **({"doubts": doubts} if doubts else {})}


def plan(row: dict, classes: dict[str, dict], facts: dict) -> dict | None:
    """The op a routed row asks for, with every value it would pass (names from the layout, box from the ledger facts,
    crop = projected scan box). None for a not_executable_here row. Nothing here reads row["defect"] except the free
    `text` fields handed to the builder."""
    op = row.get("op")
    if op is None:
        return None
    spec = OPS[op]
    names = [classes.get(x, {}).get("asset") or x for x in row.get("object_ids") or []]
    values = {"names": names}
    if "box" in spec["values"]:
        values["box"] = {n: (facts.get(x) or {}).get("box", {}).get("text", "")
                         for n, x in zip(names, row.get("object_ids") or [])}
    if "crop" in spec["values"]:
        values["crop"] = {"source": "projected_box", "enlarged_crop_objects": sorted(set(row.get("object_ids") or []))}
    text = {k: row.get("defect", "") for k in spec["text"]}
    calls = {k: v * len(names) for k, v in spec["calls"].items()}
    return {"op": op, "owner_stage": spec["owner_stage"], "entry": spec["entry"], "values": values, "text": text,
            "calls": calls}


# ── stage checks: DELIVERED / APPLIED  ─────────────────────────────────────────────────────────
# At the end of the stage of a row's owner, per row: DELIVERED = the row id is in an input that owner consumed
# (read back from the owner's own artifact by observe.consumed); APPLIED = the owner's output (observe.measure) moved the
# way the code-built target() asks, or the owner wrote a refusal with its reason. Code never reads the defect text (only the
# row's structured fields); an owner statement is the owner's own text, used only as "answered / refused". A hash or build
# change alone is never APPLIED, and APPLIED means "the stage may end", never "fixed" (fixed = the photo check).
IN_RUN_OWNERS: tuple = ()  # owners whose stage runs after the review and read the ledger (none)
END_STATES = ("applied", "refused", "carried")  # "unmeasured" is not an end state
# CHANGED_UNCHECKED = delivered, the
# asked property of the object itself changed and the owner answered, but nothing code-readable says the change went the
# asked way. It is NOT applied: counted on its own, the stage's supervision stays incomplete, the row is carried. Its
# reader is the stage-4 re-check input (ledger.FIELDS_NOT_ADDED "requests.state.changed_unchecked", with its build step).
CHANGED_UNCHECKED = "changed_unchecked"
STATES = ("applied", "refused", "undelivered", "unapplied", "carried", CHANGED_UNCHECKED)
# ops of the closed op list (ledger.OP_NAMES) that change each property a *_changed target names
PROPERTY_OPS = {"material": ("set_material",), "geometry": ("regenerate", "split", "merge"),
                "pose": ("set_box", "set_yaw", "place", "set_relation")}
DIRECTION_UNCHECKED = ("not_checked: a text-only remark carries no code-readable direction; this run has no stage-4 "
                       "re-check of the object (photo check)")
SUPERVISOR_WHY = ("guard ", "re-entry ", "not run:", "adopted by the box owner", "kept at the requested value",
                  "reverted, contradicted", "unverified, no own points", "supervise:")   # history lines written by code


def target(row: dict) -> dict:
    """The code-built target of a row from its structured fields (type, scope, object_ids, frames); a code-named request may
    carry its own value target (row["target"], e.g. a seed value). Never from the defect text."""
    if isinstance(row.get("target"), dict):
        return row["target"]
    typ, scope = row.get("type"), row.get("scope")
    ids = [x for x in row.get("object_ids") or [] if isinstance(x, str)]
    if typ == "missing_extra" and scope in ("part", "detail") and ids:
        return {"kind": "parts_added", "objects": ids,
                "rule": "every named object gains geometry in the owner's output: more mesh primitives under it, or a "
                        "new object tied to it (layout rests_on / attached_to = it, or its box touches it)"}
    if typ == "missing_extra":
        return {"kind": "added", "hosts": ids, "frames": list(row.get("frames") or []),
                "rule": "a new object (id not in the owner's input) whose box shows in >= 1 cited frame with scan depth "
                        "support, tied to this row: named in the owner's statement / op-log line for it, or touching a "
                        "named host; an answer that names no id ties nothing"}
    if typ in ("material", "shape_pose", "placement") and ids:
        prop = {"material": "material", "shape_pose": "geometry", "placement": "pose"}[typ]
        return {"kind": f"{prop}_changed", "objects": ids, "property": prop,
                "rule": f"the {prop} of every named object ITSELF changed in the owner's output (its own nodes, not other "
                        f"objects under it) AND the change is answered for this row: op-log lines {PROPERTY_OPS[prop]} citing "
                        f"the row when the owner's stage writes an op log, else the owner's statement; the direction of a "
                        f"text-only remark is not code-readable -> evidence 'direction: not_checked' until a re-check"}
    return {"kind": "answer", "rule": "no named object and no code-measurable property (room-wide remark): the owner's "
                                      "statement or refusal for this row"}


def owner_statement(row: dict) -> dict | None:
    """The owner's last own answer for this row {status, why} from the row history (ledger.set_status pushes the previous
    status with the `why` of the change); None = never answered. Lines written by code (guard, re-entry, this
    checker: `by` "supervisor", or a legacy line starting with SUPERVISOR_WHY) are not the owner's."""
    hist = list(row.get("history") or [])
    new = [h.get("status") for h in hist[1:]] + [row.get("status")]
    out = None
    for h, st in zip(hist, new):
        why = (h.get("why") or "").strip()
        by = h.get("by")
        if by == "supervisor" or (by is None and why.startswith(SUPERVISOR_WHY)):
            continue
        if st in ("acted", "not_executable_here") and why:
            out = {"status": st, "why": why}
    return out


def _cites(text: str, row_id: str) -> bool:
    import re
    return re.search(r"\[" + re.escape(row_id) + r"[\] ]", text or "") is not None


def delivery(row: dict, consumed: dict) -> dict:
    """consumed = {"reader": <owner file:line that puts rows into its input> | None, "why": <no-reader reason>,
    "inputs": [{"source": <path>, "text": <what the owner consumed>}]}."""
    if consumed.get("reader") is None:
        return {"delivered": False, "reason": consumed.get("why") or f"owner {row.get('owner_stage')!r} has no reader of "
                                                                      f"supervisor rows in this tree"}
    inputs = consumed.get("inputs") or []
    hits = [i["source"] for i in inputs if _cites(i.get("text", ""), row["id"])]
    if hits:
        return {"delivered": True, "where": hits}
    return {"delivered": False, "reason": f"row id in none of the {len(inputs)} inputs the owner consumed "
                                          f"({', '.join(sorted({str(i['source']) for i in inputs})) or 'none recorded'})"}


def application(row: dict, tgt: dict, measured: dict | None) -> dict:
    """measured = observe.measure(...) for this row: added {new_in_frames: {id: [frames]}, named_by_owner, touching_hosts};
    parts_added / *_changed {objects: {id: {...}}}; value {value}. -> {applied: bool, reason / evidence} or a refusal."""
    st = owner_statement(row)
    if st and st["status"] == "not_executable_here":
        return {"refused": True, "applied": False, "why": st["why"]}
    if measured is None:
        return {"applied": False, "reason": "owner output not measured at this boundary"}
    if measured.get("error"):
        return {"applied": False, "reason": f"owner output not readable: {measured['error']}"}
    kind = tgt.get("kind")
    if kind == "added":
        tied = set(measured.get("named_by_owner") or []) | set(measured.get("touching_hosts") or [])
        seen = measured.get("new_in_frames") or {}
        ok = sorted(i for i in seen if i in tied)
        if ok:
            return {"applied": True, "evidence": {i: seen[i] for i in ok}}
        # "the owner answered + some new object shows in a cited frame" never
        # applies a row (any of the author's new objects, e.g. a downlight, met it). The tie is the id: named in the owner's
        # statement or op-log line for this row, or in contact with a named host.
        return {"applied": False, "reason": (f"no new object tied to this row in the cited frames (tied by the owner's "
                                             f"statement / op line / host contact: {sorted(tied) or 'none'}, of them seen "
                                             f"in a cited frame: {sorted(seen) or 'none'}; new objects in the owner's output: "
                                             f"{measured.get('new_objects', 'not counted')}; an answer that names no object "
                                             f"id ties none of them)")}
    if kind == "parts_added":
        per = measured.get("objects") or {}
        grew = {x: v for x, v in per.items() if (v.get("parts_after") or 0) > (v.get("parts_before") or 0)
                or v.get("attached_new")}
        ok = bool(per) and all(x in grew for x in tgt["objects"])
        return ({"applied": True, "evidence": grew} if ok else
                {"applied": False, "reason": f"named objects without new geometry: "
                                             f"{sorted(x for x in tgt['objects'] if x not in grew)} ({per})"})
    if kind.endswith("_changed"):
        per = measured.get("objects") or {}
        same = sorted(x for x in tgt["objects"] if (per.get(x) or {}).get("changed") is not True)
        if same:
            return {"applied": False, "reason": f"the {tgt['property']} of {same} itself did not change in the owner's "
                                                f"output (own nodes; a change of another object under it is not counted)"}
        # closing a row needs op-log line ids, not a sentence: when the
        # owner's stage writes an op log, the change must be one of ITS lines for this row; the owner's free statement
        # only counts for a stage that has no op log, and the evidence then says that the
        # direction was not checked.
        lines = measured.get("ops")   # None = the owner's stage wrote no op line in this run
        if lines is not None:
            want = PROPERTY_OPS[tgt["property"]]
            logged = {x: [o["id"] for o in lines if o["object_id"] == x and o["op"] in want and o["before"] != o["after"]]
                      for x in tgt["objects"]}
            missing = sorted(x for x, v in logged.items() if not v)
            if missing:
                return {"applied": False, "reason": f"the {tgt['property']} of {missing} changed without an op-log line "
                                                    f"for this row (ops {want}; an unlogged change is not an answer)"}
            return {"applied": False, "changed_unchecked": True, "reason": DIRECTION_UNCHECKED,
                    "evidence": {"changed": per, "op_ids": logged, "direction": DIRECTION_UNCHECKED}}
        if st is None:
            return {"applied": False, "reason": f"the {tgt['property']} changed but the owner wrote no statement for this "
                                                f"row (a change alone is not an answer)"}
        return {"applied": False, "changed_unchecked": True, "reason": DIRECTION_UNCHECKED,
                "evidence": {"changed": per, "statement": st["why"], "direction": DIRECTION_UNCHECKED}}
    if kind == "value":
        v, op, want = measured.get("value"), tgt.get("op"), tgt.get("value")
        ok = isinstance(v, (int, float)) and {"<=": v <= want, ">=": v >= want, "==": v == want}.get(op, False)
        return ({"applied": True, "evidence": {"value": v}} if ok else
                {"applied": False, "reason": f"{tgt.get('field')} = {v}, target {op} {want}"})
    return ({"applied": True, "evidence": {"statement": st["why"]}} if st else
            {"applied": False, "reason": "no owner statement for this row"})


def stage_check(row: dict, consumed: dict, measured: dict | None) -> dict:
    """One row at its owner's stage end -> {state, target, delivery, application}. state: refused (the owner refused with a
    reason) | undelivered | applied | unapplied | changed_unchecked (changed + answered, direction not checked: never
    applied)."""
    tgt = target(row)
    d = delivery(row, consumed)
    a = application(row, tgt, measured)
    if a.get("refused"):
        state = "refused"
    elif not d["delivered"]:
        state = "undelivered"
    else:
        state = "applied" if a.get("applied") else CHANGED_UNCHECKED if a.get("changed_unchecked") else "unapplied"
    return {"state": state, "target": tgt, "delivery": d, "application": a}


# ── objqc rows (supervise/review.py objqc mode) ─────────────────────────────────────────────
# The per-frame QC judges fixed factors, so the FACTOR names what the issue schema above leaves in the defect text: the
# rule "a scan-measured overall size -> box" (not implemented above, the text is never read) is routed here from the
# factor `size`. No new router: each factor maps to one ISSUE_TYPES type + scope and goes through route() / rule(); the
# third value is the cause-owner GUESS by rule only (a label for the report: which stage most likely made the defect).
QC_CAUSE = {
    "existence": ("missing_extra", "object", "inventory"),
    "size": ("placement", "object", "box"),
    "facing": ("placement", "object", "placement"),
    "shape_parts": ("shape_pose", "part", "generation"),
    "colour_material": ("material", "object", "material stage"),
    "position_contact": ("placement", "object", "placement / relations"),
}
QC_CAUSE_BACKGROUND = {"colour_material": ("material", "object", "shell"), "structure": ("shape_pose", "object", "shell")}


# ── physics rows (the MuJoCo tool room_qc/physics.tool_rows, read by realism_authoring/acceptance._route_physics)
# Rule by row kind (POST-HOC: chosen after seeing the blocking rows of one development room;
# every row used to go to the box owner): the box is wrong when the object starts inside something, would have to move beyond the
# cap, or rests on
# another thing than its declared support -> "box" (stage-1 box owner). A PROP with a support candidate (its declared support
# is a built object, not the shell / nothing) that has no support or falls off it -> "seed" (the placement on the parent
# surface, QC_CAUSE position_contact). No_support of a floor-standing thing (declared support = floor / none) -> its
# bottom is not on the floor = the box height -> "box". A blocked joint -> the owner of the BLOCKING NEIGHBOUR's placement by
# the same rule (the neighbour is what moves; the joint's own furniture stays welded). Soft items / anything else -> "box".
PHYSICS_BOX_KINDS = ("start_penetration", "moves_beyond_cap", "wrong_support")
PHYSICS_SUPPORT_KINDS = ("no_support", "falls")


def _support_candidate(oid, objects: dict, classes: dict[str, dict]) -> bool:
    sup = (objects.get(oid) or {}).get("declared_support")
    return bool(sup) and sup != "room" and classes.get(sup, {}).get("class", "absent") != "shell"


def physics_owner(row: dict, objects: dict, classes: dict[str, dict]) -> tuple[str, list[str]]:
    """One blocking physics row -> (owner stage, object ids of the request). objects = the tool report's `objects`
    (declared_support per free object), classes = ledger.run_classes."""
    kind, oid = row.get("kind"), row.get("object_id")
    if kind == "joint_blocked" and isinstance(row.get("with"), str):
        nb = row["with"]
        return ("seed" if _support_candidate(nb, objects, classes) else "box"), [nb, oid]
    if kind in PHYSICS_SUPPORT_KINDS:
        return ("seed" if _support_candidate(oid, objects, classes) else "box"), [oid]
    return "box", [oid]


# ── physics judge (the physics agent looks at the sim before / after frames
# + the photo and picks the cause owner; layout/agent_loop.judge_decisions): the closed cause -> the owner of the fix. The
# asset owners are the ones a stage-4 shape major of the same builder class reaches (QC_EXEC_OP: coder -> gen_coder
# regenerate, TRELLIS -> reference remake_reference); a box answer -> the stage-1 box owner (no in-run op: ledger
# OWNER_READER_STEP["box"], step 6); a class without an op (chair cluster, opening, shell) -> its owner by rule(), no op.
JUDGE_OWNER_CAUSES = ("remake_support_asset", "asset_parts_overlap", "stage1_box_wrong")
# An agreed judge record IS two independent answers on the same photos = seed_edit/ask.py AGREE_RULE (two sessions), the
# rule ledger.AGREE_MIN 2 names; its box words count only when both answers gave them (layout/agent_loop.agreed_box_words).
# So its decide rows carry "agreed_by" {frame: 2} and size_decision counts both answers. Not a new value.
JUDGE_AGREE_ANSWERS = 2
PHYSICS_JUDGE_FIX = {
    "remake_support_asset": ("PHYSICS CHECK (simulation next to the scan photos): the objects that rest on this object in the "
                             "photos ({on}) do not rest on its model in the simulation - its top or the part they stand on "
                             "is not where the photos show it. Build it so that its top surface and the parts things rest "
                             "on are where the photos show them."),
    "asset_parts_overlap": ("PHYSICS CHECK (simulation next to the scan photos): parts of this object's model are inside each "
                            "other, so a door / drawer / moving part cannot move without passing through another part of "
                            "the same object. Build its moving parts as separate parts with free space to move, as the "
                            "photos show."),
}


def judge_owner(cause: str, object_id: str, target: str | None, classes: dict[str, dict]) -> dict | None:
    """One agreed physics-judge cause -> {owner, op, object_id (the object whose asset / box is fixed), asset, class,
    step, needs}; None for natural / move_this_object / check_wrong (code applies or nobody fixes)."""
    if cause not in JUDGE_OWNER_CAUSES:
        return None
    if cause == "stage1_box_wrong":
        step, needs = QC_NO_OP_STEP["object"]["size"]
        return {"owner": "box", "op": None, "object_id": object_id, "asset": None,
                "class": (classes.get(object_id) or {}).get("class", "absent"), "step": step, "needs": needs}
    tgt = target if cause == "remake_support_asset" and target else object_id
    c = classes.get(tgt) or {}
    cls = c.get("class", "absent")
    if cls in QC_EXEC_OP:
        owner, op = QC_EXEC_OP[cls]
        return {"owner": owner, "op": op, "object_id": tgt, "asset": c.get("asset") or tgt, "class": cls, "step": None,
                "needs": None}
    owner, _op, ref = rule("shape_pose", cls)
    step, needs = QC_NO_OP_STEP["object"]["shape_parts"]
    return {"owner": owner, "op": None, "object_id": tgt, "asset": c.get("asset"), "class": cls, "step": step,
            "needs": f"{needs} ({ref})"}


def judge_box_decide(r: dict, frames: list) -> list[dict]:
    """An agreed stage1_box_wrong judge record with closed
    direction words (layout/agent_loop.judge_decisions "box_words", agreed over both agree2 answers, as seen in the judge's
    photo frame) -> the QC_DECIDE rows the box owner already reads (orchestrate.BoxOwner.decide): size_change (+ size_end)
    -> factor "size" (A3, set_box), shift -> factor "position_contact" (A5; its contact word cannot_tell). The photo of the
    judge is the RAW capture image (layout/physics_frames.py crops it unrotated) -> "roll" 0 for that frame (the QC pairs
    carry their own roll in frames.json; BoxOwner.decide reads this override). No usable word / no frame -> [] (the
    no-op factor). Code checks the words against the scan as for a stage-4 row (correct.qc_face_request).
    An agreed record (both agree2 answers) -> "agreed_by" {frame: JUDGE_AGREE_ANSWERS} on each row (reader:
    size_decision, through orchestrate.BoxOwner.decide); a record not agreed -> no "agreed_by" (one answer)."""
    w = r.get("box_words") or {}
    if not frames:
        return []
    fr = str(int(frames[0]))
    src = "stage-2 physics judge (scene_init/physics_loop/physics_judge.json)"
    agb = {"agreed_by": {fr: JUDGE_AGREE_ANSWERS}} if r.get("agreed") is True else {}
    out = []
    if w.get("size_change") not in (None, "", "cannot_tell"):
        out.append({"factor": "size", "frames": [int(fr)], "fix": [f"physics judge: box {w['size_change']} "
                                                                    f"(end {w.get('size_end') or 'cannot_tell'})"],
                    "owner_stage": "seed", "cause_owner": "seed", "source": src,
                    "closed": {fr: {"size_change": w["size_change"], "size_end": w.get("size_end") or "cannot_tell"}},
                    "roll": {fr: 0}, "major_frames": [int(fr)], "owner": QC_DECIDE["size"][0], "op": QC_DECIDE["size"][1],
                    "ambiguity": QC_DECIDE["size"][2], **agb})
    if w.get("shift") not in (None, "", "cannot_tell", "none"):
        out.append({"factor": "position_contact", "frames": [int(fr)], "fix": [f"physics judge: box shift {w['shift']}"],
                    "owner_stage": "seed", "cause_owner": "seed", "source": src,
                    "closed": {fr: {"shift": w["shift"], "contact": "cannot_tell"}}, "roll": {fr: 0},
                    "major_frames": [int(fr)], "owner": QC_DECIDE["position_contact"][0],
                    "op": QC_DECIDE["position_contact"][1], "ambiguity": QC_DECIDE["position_contact"][2], **agb})
    return out


def physics_judge_issues(issues: list[dict], scene_dir, classes: dict[str, dict]) -> list[dict]:
    """The 6a reader of the stage-2 physics judge (<scene>/scene_init/physics_loop/physics_judge.json "final", written by
    layout/agent_loop.run_physics_agent): every agreed remake_support_asset / asset_parts_overlap answer whose owner has an
    op joins the fix round like a stage-4 shape_parts major of that object (same request, same budget order, same re-check;
    the pattern of smear_requests); a box answer and an owner without an op become a no-op factor with the build step that
    adds the op (fix_round.json + the stage report). Extends `issues` in place; -> the judge rows taken (for the summary)."""
    import json
    from pathlib import Path
    f = Path(scene_dir) / "scene_init" / "physics_loop" / "physics_judge.json"
    if not f.is_file():
        return []
    final = (json.loads(f.read_text()) or {}).get("final") or {}
    have = {x["object_id"]: x for x in issues}
    taken = []
    for oid, r in sorted(final.items()):
        if not r.get("agreed") or r.get("cause") not in JUDGE_OWNER_CAUSES:
            continue
        cause = r["cause"]
        o = judge_owner(cause, oid, (r.get("answer") or "").partition(":")[2] or None, classes)
        tgt = o["object_id"]
        frames = [int(r["frame"])] if r.get("frame") is not None else []
        x = have.get(tgt)
        if x is None:
            x = {"issue_id": f"Q-{tgt}", "object_id": tgt, "kind": "object", "class": o["class"], "asset": o["asset"],
                 "factors": [], "request": None, "no_op": [], "stage3": [], "absent": None, "excluded": [], "decide": []}
            issues.append(x)
            have[tgt] = x
        taken.append({"judged": oid, "cause": cause, "object_id": tgt, "owner": o["owner"], "op": o["op"],
                      "frame": r.get("frame")})
        x.setdefault("physics_judge", []).append({"judged": oid, "answer": r.get("answer"), "why": r.get("why"),
                                                  "frame": r.get("frame")})
        if x.get("absent") is not None:
            continue
        if cause == "stage1_box_wrong":
            dec = judge_box_decide(r, frames)
            if dec:  # the closed direction words reach the box owner (orchestrate.BoxOwner.decide), as QC_DECIDE rows
                have_f = {d["factor"] for d in x["decide"]}
                x["decide"] += [d for d in dec if d["factor"] not in have_f]   # a stage-4 row of the same factor keeps its words
                continue
        if o["op"] is None:
            x["no_op"].append({"factor": "physics_box" if cause == "stage1_box_wrong" else "shape_parts",
                               "owner": o["owner"], "step": o["step"], "needs": o["needs"], "physics_judge": oid})
            continue
        fix = PHYSICS_JUDGE_FIX[cause].format(on=oid)
        fct = next((g for g in x["factors"] if g["factor"] == "shape_parts"), None)
        if fct is None:
            fct = {"factor": "shape_parts", "frames": frames, "fix": [], "owner_stage": o["owner"],
                   "cause_owner": o["owner"], "source": "stage-2 physics judge (scene_init/physics_loop/physics_judge.json)"}
            x["factors"].append(fct)
        fct["frames"] = sorted(set(fct["frames"]) | set(frames))
        if fix not in fct["fix"]:
            fct["fix"].append(fix)
        x["no_op"] = [n for n in x["no_op"] if n["factor"] != "shape_parts"]
        req = x["request"]
        if req is None:
            req = x["request"] = {"owner": o["owner"], "op": o["op"], "type": "shape_pose", "factors": [], "frames": [],
                                  "defect": ""}
        if "shape_parts" not in req["factors"]:
            req["factors"].append("shape_parts")
        req["type"] = "shape_pose"
        req["frames"] = sorted(set(req["frames"]) | set(frames))
        part = f"shape_parts (stage-2 physics judge on {oid}, frame {frames[0] if frames else '-'}): {fix}"
        if part not in req["defect"]:
            req["defect"] = "; ".join(s_ for s_ in (req["defect"], part) if s_)
    return taken


def qc_route(object_id: str | None, factor: str, kind: str, classes: dict[str, dict], frames=()) -> dict:
    """One wrong (item, factor) of the QC table -> {cause_owner (rule guess), issue_type, scope, owner_stage, op, owner_ref
    (the three from route())}. kind = "object" | "background"; object_id None = a photo_only / render_only thing (no row)."""
    typ, scope, cause = (QC_CAUSE_BACKGROUND if kind == "background" else QC_CAUSE)[factor]
    part = route({"object_ids": [object_id] if object_id else [], "type": typ, "scope": scope,
                  "frames": list(frames)}, classes)[0]
    return {"cause_owner": cause, "issue_type": typ, "scope": scope, "owner_stage": part["owner_stage"],
            "op": part["op"], "owner_ref": part["owner_ref"]}


# ── return path, first scope  ────────────────────────────────────────────────────
# A stage-4 QC major row would reach no owner inside the run (qc_route gives op None to every owner
# whose stage ended). Here the final MAJOR rows of ONE object become ONE request to the cause-stage owner when that owner
# has an op in this tree, else one closed end state with the build step that adds the op. The router above (OPS, rule,
# route) is NOT changed: the stage-4 op is its own table QC_OPS.
# First op: the coder owner's own rebuild of one object (generate.py --names, through reconstruct/flow.py
# run_procedural_for_scan(names=...)); its reader of the request = generate.py carried_feedback (ledger.pending_requests).
QC_OPS = {
    "regenerate": {
        "owner_stage": "gen_coder",
        "entry": ("pipeline/scene_init/reconstruct/flow.py run_procedural_for_scan(names=[id]) -> "
                  "models/object_generation/generate.py --names <id>; reader carried_feedback (ledger.pending_requests)"),
        "values": {"names": "the object's asset name (route.object_classes)"},
        "text": {"item": "the QC fix phrases of the object's final major rows (photo vs render, relative words, no numbers)"},
        "calls": {"coder_session": 1},
    },
    # a thing the photos show and no box holds -> the stage-1 add path. The request row
    # = ledger.EXISTENCE_REQUEST (existence_requests below); reader = seed_edit/run.py boxless_requests; the model proposes
    # existence / kind / a rectangle per photo, code measures the box.
    "add_object": {
        "owner_stage": "seed",
        "entry": ("pipeline/scene_init/ingest/seed_edit/run.py boxless_entry(requests) -> write.apply_seed_edits (seed_add); "
                  "reader boxless_requests (ledger.pending_requests(scene, 'seed'))"),
        "values": {"box": "measured by code from the depth inside the proposed rectangles (measure.region_box / F1), or estimated"},
        "text": {"name": "the judge's kind word", "seen": "frames + frame cells of the finding"},
        "calls": {"proposal": 1},
    },
    # TRELLIS route. TRELLIS reads no text, so the cause stage of a generated-mesh shape defect is the
    # REFERENCE image: the reference owner puts the QC phrases + the QC-frame crops into its own input (object_references.py
    # qc_remake_requests -> build_prompt / the evidence sheet; record_consumed("reference")), the image is generated again
    # from that CHANGED input (re-roll rule: only when a named input changed), TRELLIS rebuilds only that asset.
    "remake_reference": {
        "owner_stage": "reference",
        "entry": ("supervise/orchestrate.py CoderOwner.rebuild (trellis names) -> ingest/references/object_references.py "
                  "generate_for_scan(only=, force_image_generation=True; reader qc_remake_requests) -> reconstruct.run "
                  "(skip-existing, the stashed GLB removed) -> seed room"),
        "values": {"names": "the object's asset name (route.object_classes)"},
        "text": {"item": "the QC fix phrases of the object's final major shape rows (photo vs render, no numbers)",
                 "frames": "the QC frames of those rows (their crops lead the evidence sheet)"},
        "calls": {"image": 1, "trellis": 1},
    },
    # Example: one box drawn around two washers made them one object.
    # A later stage that finds a STAGE-1 cause of ONE object sends that object back to the stage-1 owner inside the same run;
    # only that object is rebuilt (generation + placement) and re-checked on the same frames; every other object goes on.
    # One back-route per object per run (state file orchestrate.BACKROUTE_STATE). Reader: seed_edit/run.py backroute_requests.
    "split": {
        "owner_stage": "seed",
        "entry": ("seed_edit/run.py backroute_entry -> _split_choice (correct.split_candidates from the object's own mask "
                  "units / depth seams; the model picks one code candidate) -> write.apply_seed_edits seed_split (write check)"
                  " -> orchestrate.SeedOwner.build (only the pieces are built: reconstruct only=, seed room, stage-3 adopt, "
                  "stage-4 re-check)"),
        "values": {"pieces": "code candidates from the scan (mask gaps / depth seams), fitted to their own depth points"},
        "text": {"count": "photo count vs built count rows (closed numbers) that started the request"},
        "calls": {"split_choice": 1, "image": "1 per piece", "trellis_or_coder": "1 per piece"},
    },
    "rebox": {
        "owner_stage": "seed",
        "entry": "seed_edit/run.py backroute_entry -> _mask_resizes (the stage-1 size step on this one box) -> seed_resize",
        "values": {"box": "the object's own photo-mask instance extent, seen faces only (correct.seen_faces)"},
        "text": {}, "calls": {},
    },
    "reask_identity": {
        "owner_stage": "seed",
        "entry": ("seed_edit/run.py backroute_entry -> boxless_entry on the object's frames with the object's own box left "
                  "out (the stage-1 box-less question: present / separate / name / rectangles; code measures)"),
        "values": {"box": "measured from depth inside the answer's rectangles (surfaces.boxless_box)"},
        "text": {"name": "the object's inventory name"}, "calls": {"proposal": 1},
    },
    "remove_object": {
        "owner_stage": "seed",
        "entry": ("seed_edit/run.py backroute_entry (scan check: own photo-mask points not seen in >= 2 views, correct."
                  "own_points_frames) -> orchestrate.BoxOwner.remove (SHELL entry of the judged room deleted, room rebuilt, "
                  "absence checked) + SeedOwner.build drops it from objects.pkl when the seed room is rebuilt"),
        "values": {}, "text": {}, "calls": {},
    },
}
BACKROUTE_OPS = ("remove_object", "split", "rebox", "reask_identity")   # = deterministic order of one back-route pass
# (factor, builder class) pairs whose major row the coder rebuild takes: the coder writes the object's parts and colours
# (route.rule names gen_coder for both); an existence major of a coder object WITHOUT an asset (stage-2 fail row
# in placement.json) is the same rebuild.
QC_EXEC = {("shape_parts", "coder"), ("colour_material", "coder"), ("shape_parts", "trellis")}
# the op and owner of each executable (factor, class) pair. A chair-cluster member stays without an op
# (cluster_and_generate rewrites every cluster), an opening too (no one-opening entry).
QC_EXEC_OP = {"coder": ("gen_coder", "regenerate"), "trellis": ("reference", "remake_reference")}
# The build step that adds the missing op, per factor (ledger.OWNER_READER_STEP / STEPS): a major of these ends
# still_wrong with attempt 0 and this step, in fix_round.json + the stage report only (no reader -> no request file).
QC_NO_OP_STEP = {
    "object": {"existence": ("3b", "stage-1 add path (box-less entry) / stage-2 asset"),
               "size": ("6", "box owner set_box through seed_edit/correct.py request_check (a proposal from own points)"),
               "facing": ("4a", "placement: code yaw candidates, the verdict accepts one"),
               "position_contact": ("4a", "placement on the parent surface (relations 3c first)"),
               "shape_parts": ("6", "chair cluster / opening: cluster_and_generate rewrites every cluster (no one-member entry)"),
               "colour_material": ("5a", "stage-3 entry realism_authoring/author/materials.py request (stage 3 not run)"),
               # the stage-5 (scene QC) kinds that land on an object id (review.sceneqc); no op here
               "extra": ("3a", "stage-1 remove / merge op (closed drop rules; member identity gate 3d)"),
               "moved": ("4a", "placement: the box / pose owner takes a moved verdict (code-made candidates)")},
    # "overlap" is not in this table: it is decided by the physics owner (QC_DECIDE["overlap"])
    "background": {"colour_material": ("5a", "stage-3 entry realism_authoring/author/materials.py request (stage 3 not run)"),
                   "structure": ("3b", "stage-1 shell / built-in host / stage-3 surface item")},
}
QC_FACTOR_TYPE = {"shape_parts": "shape_pose", "existence": "shape_pose", "colour_material": "material"}
# the (kind, factor) majors the stage-3 entry
# takes - a colour / material major of the room shell, and of an object the coder does not build (its colours are the
# generated texture's, corrected by stage 3's measured gain). The coder object's colour stays the coder rebuild (QC_EXEC).
QC_STAGE3 = {("background", "colour_material"), ("object", "colour_material")}


# ── QC verdicts -> owners  ──────────────────────────────────────────────────────────────────
# A size / facing / position_contact / extra major needs an owner, else it ends still_wrong with no op (QC_NO_OP_STEP).
# The judge's closed words (prompt.QC_SIZE_CHANGE,
# QC_SIZE_END, QC_TURN, QC_SHIFT, QC_CONTACT) per frame = the agent side; the scan rows (seed_edit/correct.py qc_face_request /
# own_points_frames) and the room's sim rows = the code side; ledger.final_say gives the final value; one decision record per
# face / factor (ledger.decision_record) in the op line. A kept state is an owner action with its record, not a no-op.
# factor -> (owner, op, ambiguity label)
QC_DECIDE = {"size": ("seed", "set_box", "A3"), "facing": ("seed", "set_yaw", "A4"),
             "position_contact": ("seed", "place", "A5"), "extra": ("seed", "remove_object", "A14"),
             # physical validity (penetration, support, falls, joint clearance) has ONE owner = the physics loop; a stage-5
             # "overlap" finding (validate.check_overlaps) goes there (orchestrate.BoxOwner.physics), never a parallel box fix.
             # Its op line is "place" = the closed op of the stage-2 placement owner (ledger.OP_NAMES), the physics loop being
             # that owner's loop (layout/agent_loop.run_physics_agent) - as position_contact's physics hand-off
             "overlap": ("physics", "place", "A5")}
QC_TURN_DEG = {"clockwise_quarter": -90, "counterclockwise_quarter": 90, "half_turn": 180}   # seen from above, z up
QC_FACING_MIN_FRAMES = 2  # = review.QC_SEEN / ledger.AGREE_MIN (">= 2 QC frames saying facing major"), not new
DECIDE_READER = "litereality_agent.pipeline.supervise.orchestrate:BoxOwner.apply"
_FACE_AXIS = {"-x": (0, -1), "+x": (0, 1), "-y": (1, -1), "+y": (1, 1), "bottom": (2, -1), "top": (2, 1)}


def _face_votes(maps: dict) -> dict:
    """{frame: {face: sign}} -> {face: {frame: sign}}: a frame votes on a face only when its answer names that face."""
    out: dict = {}
    for fr, m in (maps or {}).items():
        for f, sg in (m or {}).items():
            out.setdefault(f, {})[str(fr)] = int(sg)
    return out


def _agreed_answers(votes: dict, agreed_by: dict | None) -> dict:
    """{frame: sign} of one face + agreed_by {frame: n} -> the independent answers: a frame with n agreeing answers gives
    keys "<frame>", "<frame>/answer2" .. "<frame>/answer<n>" with the same value (boxagree; size_decision docstring)."""
    out = {}
    for fr, v in (votes or {}).items():
        out[str(fr)] = v
        for i in range(2, int((agreed_by or {}).get(str(fr), 1)) + 1):
            out[f"{fr}/answer{i}"] = v
    return out


def size_decision(object_id: str, maps: dict, check: dict | None, box: dict, *, kind: str = "size",
                  ambiguity: str = "A3", source: str = "stage4_qc", agreed_by: dict | None = None) -> dict:
    """A3 per face. maps = {frame: {face: +1 / -1}} (correct.qc_faces / qc_shift of each frame's closed answer); check =
    correct.qc_face_request on the faces the answers name (None = no scan evidence loaded). Per face: agent =
    ledger.agent_vote over the frames naming it; code = face_certainty; ledger.final_say -> the face moves (check's new
    value) only for measured_confirms_agent / agreed_agent_over_open; a CLOSED contradiction keeps the measured face (the
    remark recorded with its frames); disagreeing frames keep the face and are listed as ambiguous with both directions.
    agreed_by (boxagree) = {frame: n} for a frame whose closed words already stand for n >= 2 independent agreeing answers
    (route.judge_box_decide: the physics judge's agree2 pair on its packet); each extra answer joins the vote as its own
    answer key "<frame>/answer<i>" (ledger.agent_vote: keys = frame or session; its frames list keeps the frame once).
    Absent (every stage-4 QC row: one answer per frame): one answer. The scan check (check) is the same in both cases.
    -> {"records": [decision records], "box": new box or None (nothing changed), "faces": {face: final}}"""
    import json

    from litereality_agent.pipeline.scene_init.ingest.seed_edit import correct as CO
    from litereality_agent.pipeline.supervise import ledger as L
    half = [float(t) / 2 for t in box["size"]]
    lo, hi = [-h for h in half], list(half)
    recs, faces, changed = [], {}, False
    votes = _face_votes(maps)
    if not votes:   # no frame gave a usable closed word (old table or cannot_tell): the box stays, recorded
        recs.append(L.decision_record(kind=kind, object_id=object_id, key="", ambiguity=ambiguity,
                                      agent={"value": None, "answers": {str(k): v for k, v in (maps or {}).items()},
                                             "agreed": None, "frames": [], "source": source},
                                      code={"value": box, "certainty": "absent"},
                                      final={"value": box, "by": "prior", "rule": "class_prior", "estimated": False},
                                      ambiguous={"flag": False, "candidates": [],
                                                 "why": "no closed direction word in any frame (box kept)"},
                                      reader=DECIDE_READER))
        return {"records": recs, "box": None, "faces": {}}
    cert = (check or {}).get("certainty") or {}
    for f in sorted(votes):
        ag = L.agent_vote(_agreed_answers(votes[f], agreed_by), source=source)
        c = cert.get(f) or {"certainty": "absent", "agrees": None, "verdict": None, "rule": "no scan check for this face"}
        nf = ((check or {}).get("faces") or {}).get(f) or {}
        by, rule, est = L.final_say(ag, c["certainty"], c["agrees"])
        a, sd = _FACE_AXIS[f]
        t3 = half[a] * sd
        take = rule in ("measured_confirms_agent", "agreed_agent_over_open") and nf.get("new") is not None
        new = float(nf["new"]) if take else t3
        if take and abs(new - t3) > 1e-9:
            (hi if sd > 0 else lo)[a] = new
            changed = True
        nomag = rule in ("measured_confirms_agent", "agreed_agent_over_open") and not take
        if nomag:   # the agent's direction has no measured magnitude (no scan rows for this face): kept, listed
            by, rule, est = "prior", "crosscheck_owed", True
        faces[f] = {"rule": rule, "by": by, "old": round(t3, 4), "new": round(new, 4)}
        contra = c["certainty"] == "closed" and c["agrees"] is False and ag["agreed"] is True
        amb = ag["agreed"] is False or contra or nomag
        recs.append(L.decision_record(
            kind=kind, object_id=object_id, key=f, ambiguity=ambiguity, agent=ag,
            # a grow face the scan refused (correct.qc_grow_evidence) carries what it would have buried
            code={"value": {"face": f, "seed": round(t3, 4), "checked": nf.get("new"), "verdict": c["verdict"],
                            **({"rejected_by_evidence": nf["rejected_by_evidence"]} if nf.get("rejected_by_evidence") else {})},
                  "certainty": c["certainty"],
                  "signal": {"ends_confirmed": [f] if c["certainty"] == "closed" else [],
                             "frames": sorted(int(x) for x in ag["frames"]),
                             "depth_points": int((check or {}).get("n_points") or 0), "rule": str(c["rule"])[:300]}},
            final={"value": round(new, 4), "by": by, "rule": rule, "estimated": bool(est and take)},
            ambiguous={"flag": bool(amb),
                       "candidates": sorted({json.dumps(v) for v in ag["answers"].values()}) if amb else [],
                       "why": ("frames disagree on the direction of this face" if ag["agreed"] is False else
                               "agreed answer contradicted by a CLOSED scan face (measured kept; cross-check owed)"
                               if contra else "agreed direction, no checked face value from the scan (kept)" if nomag
                               else "")},
            reader=DECIDE_READER))
    if not changed:
        return {"records": recs, "box": None, "faces": faces}
    return {"records": recs, "box": CO.local_box(box, lo, hi), "faces": faces}


def yaw_candidates(box: dict) -> list[dict]:
    """A4 code candidates: the four quarter turns of the box about its centre with the same world footprint (a quarter turn
    swaps the two side sizes). id = the turn in degrees (0 = current)."""
    out = []
    for d in (0, 90, 180, -90):
        sz = list(box["size"])
        if abs(d) == 90:
            sz = [sz[1], sz[0], sz[2]]
        out.append({"id": d, "box": {**box, "size": sz,
                                     "yaw": round((float(box["yaw"]) + d + 180.0) % 360.0 - 180.0, 4)}})
    return out


def facing_decision(object_id: str, turns: dict, major_frames: list, box: dict, *, back_wall: dict | None = None,
                    source: str = "stage4_qc") -> dict:
    """A4. turns = {frame: closed QC_TURN word}; the word = a candidate id of yaw_candidates; the yaw changes only when the
    pick is AGREED (>= 2 frames, all equal) AND >= QC_FACING_MIN_FRAMES frames say facing major AND the back-to-wall check
    does not contradict it (back_wall = {"closed": bool, "kept_by_turn": {turn id: bool}} from the owner; None = not
    measured: the box's front axis convention is not checked by code here, recorded). Else the current yaw (rule prior).
    -> {"records": [one], "box": new box or None}"""
    from litereality_agent.pipeline.supervise import ledger as L
    cands = yaw_candidates(box)
    ag = L.agent_vote({str(k): v for k, v in (turns or {}).items() if v in QC_TURN_DEG}, source=source)
    pick = QC_TURN_DEG.get(ag["value"]) if isinstance(ag["value"], str) else None
    wall = back_wall or {}
    contra = bool(wall.get("closed")) and pick is not None and (wall.get("kept_by_turn") or {}).get(pick) is False
    cert = "closed" if wall.get("closed") else ("open" if back_wall is not None else "absent")
    by, rule, est = L.final_say(ag, cert, None if not wall.get("closed") else (not contra))
    enough = len({int(x) for x in major_frames or []}) >= QC_FACING_MIN_FRAMES
    take = pick is not None and rule in ("agreed_agent_over_open", "measured_confirms_agent") and enough and not contra
    if pick is not None and not take and rule in ("agreed_agent_over_open", "measured_confirms_agent"):
        by, rule = "prior", ("crosscheck_owed" if contra else "single_agent_no_change")
    new = next(c["box"] for c in cands if c["id"] == (pick if take else 0))
    amb = ag["agreed"] is False or contra
    rec = L.decision_record(
        kind="facing", object_id=object_id, key="yaw", ambiguity="A4", agent=ag,
        code={"value": {"candidates": [{"id": c["id"], "yaw": c["box"]["yaw"]} for c in cands], "back_wall": back_wall},
              "certainty": cert,
              "signal": {"ends_confirmed": ["back"] if wall.get("closed") else [],
                         "frames": sorted(int(x) for x in major_frames or []), "depth_points": 0,
                         "rule": "back-to-wall contact" if back_wall is not None else
                         "back-to-wall not measured (box front axis convention unverified)"}},
        final={"value": new["yaw"], "by": "agent" if take else by, "rule": rule, "estimated": bool(take)},
        ambiguous={"flag": bool(amb), "candidates": [c["id"] for c in cands] if amb else [],
                   "why": "frames disagree on the turn" if ag["agreed"] is False else
                   ("the turn would take the back off a wall the scan closes (cross-check owed)" if contra else "")},
        reader=DECIDE_READER)
    return {"records": [rec], "box": new if take else None}


def contact_decision(object_id: str, words: dict, sim_rows: list | None, *, source: str = "stage4_qc") -> dict:
    """A5 part of position_contact: closed QC_CONTACT words (floating / sunk / overlapping / wrong_support) per frame vs the
    room's sim rows of the object (room_qc/physics tool rows; None = not simulated here). A blocking sim row for the object
    = code CLOSED evidence: the placement loop owns it (action physics). No row in a simulated room = the contact holds by
    code: measured kept (agent remark recorded, ambiguous). wrong_support agreed = the A5 'rests on X' question is
    owed: kept, listed. No simulation + agreed agent = the placement loop is asked to check it (action physics)."""
    from litereality_agent.pipeline.supervise import ledger as L
    ag = L.agent_vote({str(k): v for k, v in (words or {}).items()}, source=source)
    rows = [r for r in (sim_rows or []) if r.get("object_id") == object_id and r.get("blocking")]
    cert = "absent" if sim_rows is None else "closed"
    agrees = None if sim_rows is None else bool(rows)
    by, rule, est = L.final_say(ag, cert, agrees)
    action = "physics" if rows else "keep"
    if ag["value"] == "wrong_support" and ag["agreed"]:
        rule, by, action = "crosscheck_owed", "prior", "keep"
    elif rule == "agreed_agent_over_open":
        action = "physics"
    contra = ag["agreed"] is True and agrees is False
    rec = L.decision_record(
        kind="support" if ag["value"] == "wrong_support" else "position", object_id=object_id, key="contact",
        ambiguity="A5", agent=ag,
        code={"value": [{k: r.get(k) for k in ("kind", "with", "blocking")} for r in rows], "certainty": cert,
              "signal": {"ends_confirmed": [], "frames": sorted(int(x) for x in ag["frames"]), "depth_points": 0,
                         "rule": "room_qc/physics tool rows" if sim_rows is not None else "not simulated in this round"}},
        final={"value": action, "by": by, "rule": rule, "estimated": bool(est)},
        ambiguous={"flag": rule == "crosscheck_owed" or contra, "candidates": [],
                   "why": ("support identity: the 'rests on X' question (A5) is owed" if rule == "crosscheck_owed"
                           else "agent says the contact is wrong, the sim finds no row" if contra else "")},
        reader=DECIDE_READER)
    return {"records": [rec], "action": action}


def extra_decision(object_id: str, frames: list, own: dict | None, cls: str, *, source: str = "stage5_qc") -> dict:
    """A14: an 'extra' verdict (in the render, not in the photo) vs the object's own photo-mask points (correct.
    own_points_frames; None = not measured). Own points seen in >= 2 views = CLOSED: the object exists, the ASSET is
    wrong -> remake (coder / TRELLIS op) or keep when its class has no op. No own points and the verdict in >= 2 frames
    (agreed) -> stage-1 drop op remove_object, estimated. One frame -> kept."""
    from litereality_agent.pipeline.supervise import ledger as L
    ag = L.agent_vote({str(f): "extra" for f in frames or []}, source=source)
    cert = (own or {}).get("certainty", "absent")
    by, rule, est = L.final_say(ag, cert, False if cert == "closed" else None)
    if cert == "closed":
        action = "remake" if cls in QC_EXEC_OP else "keep"
    elif rule == "agreed_agent_over_open":
        action = "remove"
    else:
        action = "keep"
    both = cert == "closed" and ag["agreed"] is True
    rec = L.decision_record(
        kind="extra", object_id=object_id, key="exists", ambiguity="A14", agent=ag,
        code={"value": {k: (own or {}).get(k) for k in ("n_points", "n_seen", "instances")}, "certainty": cert,
              "signal": {"ends_confirmed": [], "frames": [], "depth_points": int((own or {}).get("n_seen") or 0),
                         "rule": "own photo-mask points seen in >= 2 views (correct.own_points_frames)"}},
        final={"value": action, "by": by, "rule": rule, "estimated": bool(est)},
        ambiguous={"flag": both, "candidates": ["remake", "remove"] if both else [],
                   "why": "agent: not in the photo; scan: own points in >= 2 views (asset judged wrong, object kept)"
                   if both else ""},
        reader=DECIDE_READER)
    return {"records": [rec], "action": action}


# ── per-object back-route to the stage-1 owner  ──
# A count row (supervise/review.py): one row per (frame, category) of a judged frame,
# {"frame": int, "category": str, "photo_count": int, "built_count": int, "built_ids": [ids of that category seen in that
# frame]} = closed numbers of the judge (photo) and of code (built). Reader = count_deficits below (split / add input).
COUNT_ROW_KEYS = ("frame", "category", "photo_count", "built_count", "built_ids")


def count_deficits(count_rows) -> dict:
    """{category: {"frames", "need" (largest photo - built), "ids" {built id: [deficit frames it is seen in]}}} for every
    category whose photo count exceeds the built count in >= ledger.AGREE_MIN frames (two independent frames; one frame
    is never enough). Rows without the keys or with non-whole counts are skipped (the caller counts them)."""
    from litereality_agent.pipeline.supervise import ledger as L
    by: dict = {}
    for r in count_rows or []:
        try:
            fr, pc, bc = int(r["frame"]), int(r["photo_count"]), int(r["built_count"])
            cat = str(r["category"]).strip().lower()
        except (KeyError, TypeError, ValueError):
            continue
        if not cat or pc <= bc:
            continue
        d = by.setdefault(cat, {"frames": set(), "need": 0, "ids": {}})
        d["frames"].add(fr)
        d["need"] = max(d["need"], pc - bc)
        for i in r.get("built_ids") or []:
            d["ids"].setdefault(str(i), set()).add(fr)
    return {c: {"frames": sorted(d["frames"]), "need": d["need"],
                "ids": {i: sorted(f) for i, f in sorted(d["ids"].items())}}
            for c, d in sorted(by.items()) if len(d["frames"]) >= L.AGREE_MIN}


def backroute_requests(issues: list[dict], *, count_rows=None, removes: dict | None = None, done: dict | None = None,
                       born: dict | None = None, extra_split: dict | None = None) -> dict:
    """The fix round's back-route list: ONE stage-1 action per object, cap 1 back-route per object per run, deterministic
    order (BACKROUTE_OPS, then object id). Sources (all closed answers or code numbers, never the judge's text):
      remove_object   removes = {id: frames} of this round's A14 'remove' decisions (no own points, agreed extra)
      split           count_deficits(count_rows): every built id seen in >= AGREE_MIN deficit frames of its category;
                      extra_split = {kept id: {frames, category, need}} of 3b adds refused on a kept same-kind box while
                      the count rows show more of that kind (seed_edit/run.py boxless_entry end state split_requested)
      rebox           an agreed physics-judge stage1_box_wrong answer without a usable direction word (no_op physics_box)
      reask_identity  an A14 'remake' decision (own points closed, the photos do not show this thing): its kind is asked
    One object, several sources: the earlier op of BACKROUTE_OPS is taken, the others recorded ("also").
    done = {id: record} already back-routed in this run, born = {id: parent} made by a back-route: both capped (recorded).
    -> {"requests": [...], "capped": [...], "adds": [count deficits with no built id in >= AGREE_MIN frames: the
    stage-1 add path], "deficits": count_deficits(...)}."""
    from litereality_agent.pipeline.supervise import ledger as L
    done, born, want = dict(done or {}), dict(born or {}), {}

    def put(oid, op, frames, why, source, **kw):
        if oid in want and BACKROUTE_OPS.index(op) >= BACKROUTE_OPS.index(want[oid]["op"]):
            want[oid].setdefault("also", []).append(op)
            return
        prev = want.get(oid)
        want[oid] = {"object_id": oid, "op": op, "frames": sorted({int(f) for f in frames or []}), "why": why,
                     "source": source, **kw, **({"also": [prev["op"]] + prev.get("also", [])} if prev else {})}
    for oid, frames in sorted((removes or {}).items()):
        put(oid, "remove_object", frames, "A14 extra: no own photo-mask points in >= 2 views, the extra verdict agreed",
            "fix_round:decide")
    deficits = count_deficits(count_rows)
    adds = []
    for cat, d in deficits.items():
        ids = {i: f for i, f in d["ids"].items() if len(f) >= L.AGREE_MIN}
        for oid, fr in ids.items():
            put(oid, "split", fr, f"count rows: photo shows more {cat} than built in {len(fr)} frames (need +{d['need']})",
                "count_rows", category=cat, need=d["need"])
        if not ids:
            adds.append({"category": cat, "frames": d["frames"], "need": d["need"],
                         "why": "no built id of this kind is seen in >= 2 of the deficit frames: the stage-1 add path"})
    for oid, e in sorted((extra_split or {}).items()):
        put(oid, "split", e.get("frames") or [], f"3b add of a {e.get('category')} refused on this kept box while the count "
            f"rows show more of that kind: the box may hold two", "boxless:split_requested", category=e.get("category"),
            need=e.get("need") or 1)
    for i in issues or []:
        for n in i.get("no_op") or []:
            if n.get("factor") == "physics_box":
                fr = [p.get("frame") for p in i.get("physics_judge") or [] if p.get("frame") is not None]
                put(i["object_id"], "rebox", fr, "physics judge: stage-1 box wrong, no usable direction word",
                    "physics_judge")
        for d in i.get("decisions") or []:
            if d.get("factor") == "extra" and d.get("action") == "remake":
                fr = [f for r in d.get("records") or [] for f in (r.get("agent") or {}).get("frames") or []]
                put(i["object_id"], "reask_identity", fr, "A14: own points closed but the photos do not show this thing",
                    "fix_round:decide")
    reqs, capped = [], []
    for oid in sorted(want, key=lambda o: (BACKROUTE_OPS.index(want[o]["op"]), o)):
        w = want[oid]
        if oid in done:
            capped.append({**w, "capped": "cap 1 back-route per object per run", "earlier": done[oid]})
        elif oid in born:
            capped.append({**w, "capped": f"made by a back-route of {born[oid]} in this run"})
        else:
            reqs.append(w)
    return {"requests": reqs, "capped": capped, "adds": adds, "deficits": deficits}


# ── openings ("Door1 judged stage1_box_wrong -> keep, the box owner has no op for openings") ────────────────────
def opening_frame(opening: dict, wall: dict, floor_z: float, depth: float) -> dict:
    """An opening of the SHELL ({wall, offset (= CENTRE along the wall, layout/shell.opening_span), width, height, sill}) as an
    oriented box: local x = along its wall (the wall's start -> end), size [width, depth, height]; + the wall frame."""
    import math

    import numpy as np
    s, e = np.asarray(wall["start"], float), np.asarray(wall["end"], float)
    length = float(np.linalg.norm(e - s))
    u = (e - s) / max(length, 1e-9)
    c = s + u * float(opening["offset"])
    z0 = float(floor_z) + float(opening.get("sill") or 0.0)
    return {"box": {"center": [float(c[0]), float(c[1]), z0 + float(opening["height"]) / 2],
                    "size": [float(opening["width"]), float(depth), float(opening["height"])],
                    "yaw": math.degrees(math.atan2(float(u[1]), float(u[0])))},
            "start": [float(s[0]), float(s[1])], "along": [float(u[0]), float(u[1])], "length": length}


def opening_decision(object_id: str, maps: dict, opening: dict, frame: dict, blockers: list[dict], *,
                     source: str = "stage4_qc") -> dict:
    """G12, A3 on an opening. maps = {frame: {face: +1 / -1}} (correct.qc_faces on opening_frame's box; only the two END
    faces -x (near the wall start) / +x matter); blockers = [{"id", "t0", "t1", "certainty"}] = the along-wall extents of
    kept objects standing inside the opening's built box (its door leaf box, the room's own opening_blocked test) with the
    certainty of their own photo-mask points (correct.own_points_frames). Per end face: agent = vote over the frames naming
    it; a SHRINK with a CLOSED blocker on that side -> the end moves to that blocker's edge (code magnitude, measured_
    confirms_agent: the scan holds the object there, so the doorway is not there); a grow, or no closed blocker -> the end
    is kept (crosscheck_owed: no measured end). -> {"records", "opening": new {offset, width} or None, "faces"}."""
    from litereality_agent.pipeline.supervise import ledger as L
    t0 = float(opening["offset"]) - float(opening["width"]) / 2
    t1 = float(opening["offset"]) + float(opening["width"]) / 2
    mid = (t0 + t1) / 2
    lo, hi, recs, faces = t0, t1, [], {}
    votes = {f: v for f, v in _face_votes(maps).items() if f in ("-x", "+x")}
    if not votes:
        recs.append(L.decision_record(kind="size", object_id=object_id, key="opening", ambiguity="A3",
                                      agent={"value": None, "answers": {str(k): v for k, v in (maps or {}).items()},
                                             "agreed": None, "frames": [], "source": source},
                                      code={"value": {"t0": round(t0, 4), "t1": round(t1, 4)}, "certainty": "absent"},
                                      final={"value": None, "by": "prior", "rule": "class_prior", "estimated": False},
                                      ambiguous={"flag": False, "candidates": [],
                                                 "why": "no closed word names an end of the opening (kept)"},
                                      reader=DECIDE_READER))
        return {"records": recs, "opening": None, "faces": {}}
    for f in sorted(votes):
        ag = L.agent_vote(votes[f], source=source)
        side = [b for b in blockers if (b["t0"] + b["t1"]) / 2 > mid] if f == "+x" else \
            [b for b in blockers if (b["t0"] + b["t1"]) / 2 <= mid]
        closed = [b for b in side if b.get("certainty") == "closed"]
        shrink = ag["value"] == -1
        if closed and shrink:
            new = min(b["t0"] for b in closed) if f == "+x" else max(b["t1"] for b in closed)
            new = min(max(new, t0), t1)
            cert, agrees = "closed", True
        else:
            new, cert, agrees = (t1 if f == "+x" else t0), ("closed" if closed else "absent"), (False if closed else None)
        by, rule, est = L.final_say(ag, cert, agrees)
        take = rule == "measured_confirms_agent"
        if not take and not closed:   # no measured end on that side: the agent's direction has no magnitude (kept, listed)
            by, rule, est = "prior", "crosscheck_owed", True
        if take:
            if f == "+x":
                hi = new
            else:
                lo = new
        faces[f] = {"rule": rule, "old": round(t1 if f == "+x" else t0, 4), "new": round(new if take else
                                                                                         (t1 if f == "+x" else t0), 4)}
        recs.append(L.decision_record(
            kind="size", object_id=object_id, key=f"opening{f}", ambiguity="A3", agent=ag,
            code={"value": {"end": f, "t": faces[f]["old"], "checked": round(new, 4) if take else None,
                            "blockers": [{k: b.get(k) for k in ("id", "t0", "t1", "certainty", "rule")} for b in side]},
                  "certainty": cert,
                  "signal": {"ends_confirmed": [f] if take else [], "frames": sorted(int(x) for x in ag["frames"]),
                             "depth_points": 0, "rule": "kept object with closed scan evidence (own mask points / depth-measured "
                                                        "box) inside the opening's box (door leaf box) on this side = "
                                                        "measured end"}},
            final={"value": faces[f]["new"], "by": by, "rule": rule, "estimated": bool(est and take)},
            ambiguous={"flag": not take and shrink, "candidates": [],
                       "why": "" if take else ("agreed shrink, no kept object with closed own points on that side: no "
                                               "measured end (kept)" if shrink else "grow: no measured end (kept)")},
            reader=DECIDE_READER))
    if hi - lo < 1e-6 or (abs(lo - t0) < 1e-9 and abs(hi - t1) < 1e-9):
        return {"records": recs, "opening": None, "faces": faces}
    return {"records": recs, "opening": {"offset": round((lo + hi) / 2, 4), "width": round(hi - lo, 4)}, "faces": faces}


def decision_rows(lines: list[dict]) -> dict:
    """Reader of ops.decision (ledger FIELD_READERS): op lines -> counts by kind, final.by, final.rule and ambiguous."""
    recs = [o["decision"] for o in lines or [] if isinstance(o.get("decision"), dict)]

    def cnt(key):
        return {k: sum(1 for r in recs if str(key(r)) == k) for k in sorted({str(key(r)) for r in recs})}
    return {"decisions": len(recs), "by_kind": cnt(lambda r: r["kind"]), "by_final": cnt(lambda r: r["final"]["by"]),
            "by_rule": cnt(lambda r: r["final"]["rule"]),
            "ambiguous": sorted(r["decision_id"] for r in recs if r["ambiguous"]["flag"])}


def _cell_of(cells: dict | None, frame: int, surface: str) -> str:
    """The 3 x 3 cell (upright) where `surface` takes the largest share of frame `frame` (review.sc_cell_surfaces rows of the
    stage-5 frames.json); "" when unknown (the proposal question then looks at the whole photo)."""
    row = (cells or {}).get(str(frame)) or (cells or {}).get(frame) or {}
    best = max(((v.get(surface) or 0.0, c) for c, v in (row.get("cells") or {}).items() if surface in v), default=None)
    return best[1] if best else ""


# Recessed lights made half of all add requests (one label per light, tiny rectangles, no place). So:
# a stage-5 'missing' finding of the ceiling (its surface is the ceiling, or its word names the ceiling) that is
# a LIGHT (word lamp / light) or REPEATED (one list names >= 2 of it in one frame: recessed lights, vents) is a lighting / ceiling
# detail of the room, not a separate object to add: the fix round routes all of them as ONE stage-3 finding (no-op step "5",
# stage-3 set_light / surface owner, QC_NO_OP_STEP["background"]["colour_material"]) and asks no box-less question for them.
CEILING_LIGHT_WORDS = ("lamp", "light", "downlight", "spotlight")


def ceiling_fixture_findings(table: dict) -> list[dict]:
    out = []
    for f in table.get("findings") or []:
        end = f.get("end") or {}
        if f.get("kind") != "missing" or f.get("target") or (end.get("no_op") or {}).get("step") != "3b":
            continue
        word = str(f.get("word") or "")
        ceiling = str(f.get("surface") or "").startswith("Ceiling") or "ceiling" in word.split()
        if not ceiling:
            continue
        per: dict = {}
        for s_ in f.get("seen") or []:
            k = (s_.get("frame"), s_.get("source"))
            per[k] = per.get(k, 0) + 1
        light = any(w in word.split() for w in CEILING_LIGHT_WORDS)
        if light or max(per.values() or [0]) >= 2:
            out.append({"id": f["id"], "word": word, "frames": f.get("frames"), "why": "light" if light else "repeated"})
    return out


def missing_support_requests(scene_dir) -> list[dict]:
    """The objects the stage-2 physics photo question put on a support the room model lacks (room_qc/physics.py
    MISSING_SUPPORTS, written by support_answers in <scene>/scene_init/physics_loop/work) -> stage-5 add requests of the same
    shape as existence_requests (owner seed, op add_object, existence {name, seen}); the seed owner's proposal question decides
    what the missing thing is. No file -> []."""
    import json
    from pathlib import Path
    from litereality_agent.pipeline.room_qc import physics as PH
    f = Path(scene_dir) / "scene_init" / "physics_loop" / "work" / PH.MISSING_SUPPORTS
    if not f.is_file():
        return []
    out = []
    for oid, m in sorted(json.loads(f.read_text()).items()):
        frames = sorted({int(x) for x in m.get("frames") or [] if str(x).isdigit()})
        name = f"the object {oid} stands on"
        out.append({"object_ids": [], "type": "missing_extra", "owner": "seed", "op": "add_object", "frames": frames,
                    "existence": {"name": name, "seen": [{"frame": fr, "where": f"under {oid}"} for fr in frames]},
                    "defect": f"missing ({name}): physics photo answer '{PH.MISSING_SUPPORT}' (code drop {m.get('drop_m')} m "
                              "to the floor refused, scan pose kept)",
                    "source": f"physics_loop:missing_support:{oid}", "finding": f"missing_support:{oid}"})
    return out


def existence_requests(table: dict, cells: dict | None = None) -> list[dict]:
    """The stage-5 (review.sceneqc) factors whose op is the stage-1 add path (QC_NO_OP_STEP step "3b") ->
    request rows for ledger.append_request (owner seed, op add_object, row["existence"] = ledger.EXISTENCE_REQUEST):
      (a) an id-less "missing" finding (no inventory id at its place; its end holds the existence payload {name, seen});
      (b) a background row with a final major "structure" (a wall / floor / ceiling misses something; the judge's phrase is the
          name, seen = its major frames with the surface's cell in that frame from `cells` = the sceneqc frames.json "frames").
    The proposal question of the seed owner decides whether the thing is a separate object or part of the surface. A table
    without findings (stage 4) gives []. Code reads no number from the text."""
    import re
    out = []
    lit = {x["id"] for x in ceiling_fixture_findings(table)}  # one stage-3 lighting finding instead
    for f in table.get("findings") or []:
        end = f.get("end") or {}
        nop = end.get("no_op") or {}
        if f.get("target") or nop.get("step") != "3b" or not end.get("existence_request") or f["id"] in lit:
            continue
        pay = end["existence_request"]
        notes = sorted({s.get("note") for s in f.get("seen") or [] if s.get("note")})
        out.append({"object_ids": [], "type": "missing_extra", "owner": "seed", "op": "add_object",
                    "frames": sorted({int(s["frame"]) for s in pay["seen"]}), "existence": pay,
                    "defect": f"missing ({pay['name']}): " + " / ".join(notes)[:600], "source": f"stage5_qc:{f['id']}",
                    "finding": f["id"]})
    items = table.get("items") or {}
    for i, it in items.items():
        if it.get("kind") != "background":
            continue
        for fac, v in (it.get("factors") or {}).items():
            if v.get("final") != "major" or QC_NO_OP_STEP["background"].get(fac, ("",))[0] != "3b":
                continue
            frames = sorted({int(x) for x in v.get("major_frames") or it.get("frames") or []})
            fix = [str(x) for x in v.get("fix") or []]
            phrases = [re.sub(r"^f\d+:\s*", "", x).strip() for x in fix]
            if not frames or not phrases:
                continue
            seen = [{"frame": fr, "where": _cell_of(cells, fr, i)} for fr in frames]
            out.append({"object_ids": [], "type": "missing_extra", "owner": "seed", "op": "add_object", "frames": frames,
                        "existence": {"name": f"{phrases[0][:160]} ({i})", "seen": seen},
                        "defect": f"{fac} major on {i}: " + " / ".join(fix)[:600], "source": f"stage5_qc:Q-{i}:{fac}",
                        "finding": f"Q-{i}:{fac}", "surface": i})
    return out


def absent_rule(inventory: dict | None, object_id: str) -> dict | None:
    """{rule, value} when `object_id` is an inventory item dropped by a closed rule (keep.state "dropped"), else None. The
    reader of inventory keep.rule / keep.value owed to step 6a: an existence major at such an item ends absent_by_rule."""
    for it in (inventory or {}).get("items") or []:
        if it.get("id") == object_id and (it.get("keep") or {}).get("state") == "dropped":
            return {"rule": it["keep"].get("rule"), "value": it["keep"].get("value")}
    return None


def _no_asset(placement: dict | None, object_id: str) -> dict | None:
    """The stage-2 fail row of the object (placement.json exit status fail) {owner, reason}, else None."""
    for r in (placement or {}).get("items") or []:
        if r.get("id") == object_id and (r.get("exit") or {}).get("status") == "fail":
            return {"owner": r["exit"].get("owner"), "reason": r["exit"].get("reason", "")}
    return None


def existence_side(item: dict) -> str | None:
    """Which side of an existence major the judge's presence answers name (review.
    qc_aggregate "presence" = counts of in_photo / in_render per frame): "extra" = in the render and NOT in the photo in >=
    ledger.AGREE_MIN frames each; "missing_render" = in the photo and NOT in the render in >= AGREE_MIN frames each; None =
    mixed / unclear / no presence record (the no-op row of step 3b)."""
    from litereality_agent.pipeline.supervise import ledger as L
    pr = (item or {}).get("presence") or {}
    ph, rd = pr.get("in_photo") or {}, pr.get("in_render") or {}
    if int(ph.get("no") or 0) >= L.AGREE_MIN and int(rd.get("yes") or 0) >= L.AGREE_MIN and not int(ph.get("yes") or 0):
        return "extra"
    if int(ph.get("yes") or 0) >= L.AGREE_MIN and int(rd.get("no") or 0) >= L.AGREE_MIN and not int(rd.get("yes") or 0):
        return "missing_render"
    return None


def qc_requests(table: dict, classes: dict[str, dict], inventory: dict | None = None,
                placement: dict | None = None) -> list[dict]:
    """The stage-4 QC table (review.qc_aggregate) -> one ISSUE per item with >= 1 final major row, in table order:
    {issue_id, object_id, kind, class, asset, factors [{factor, frames, fix, owner_stage, cause_owner}], request (None or
    {owner, op, type, factors, frames, defect}), no_op [{factor, owner, step, needs}], absent (None or {rule, value}),
    excluded [{factor, why}]}. A colour major that is major only through exposure-flagged pairs (low_trust final_without
    != major) is excluded, not a target. Minor / disputed rows never make an issue. Code never reads a number from the text."""
    items = table.get("items") or {}
    by: dict[str, list] = {}
    for m in table.get("major") or []:
        by.setdefault(m["id"], []).append(m)
    out = []
    for i, rows in by.items():
        it = items.get(i) or {}
        kind = it.get("kind", "object")
        cls = (classes.get(i) or {}).get("class", "absent")
        factors, excluded = [], []
        for m in rows:
            v = (it.get("factors") or {}).get(m["factor"]) or {}
            low = v.get("low_trust")
            if low and low.get("final_without") != "major":
                excluded.append({"factor": m["factor"], "why": f"major only on exposure-unreliable pairs f{low['frames']}"})
                continue
            factors.append({"factor": m["factor"], "frames": list(m.get("frames") or []), "fix": list(m.get("fix") or []),
                            "owner_stage": m.get("owner_stage"), "cause_owner": m.get("cause_owner")})
        if not factors:
            # the asset key too - smear_requests below may give this row its remake request
            out.append({"issue_id": f"Q-{i}", "object_id": i, "kind": kind, "class": cls,
                        "asset": (classes.get(i) or {}).get("asset"), "factors": [], "request": None,
                        "no_op": [], "stage3": [], "absent": None, "excluded": excluded, "decide": []})
            continue
        absent = absent_rule(inventory, i) if any(f["factor"] == "existence" for f in factors) else None
        fail = _no_asset(placement, i)
        exe, no_op, st3, decide = [], [], [], []
        for f in factors:
            ok = kind == "object" and ((f["factor"], cls) in QC_EXEC or (f["factor"] == "existence" and cls == "coder"
                                                                         and fail is not None))
            side = existence_side(it) if (kind == "object" and f["factor"] == "existence" and absent is None
                                          and not ok) else None
            if ok and absent is None:
                exe.append(f)
            elif side == "extra":
                # the judge's
                # presence answers say "in the render, not in the photo" in >= 2 frames -> the box owner's A14 extra decision
                # (own photo-mask points: closed -> asset re-make / identity re-ask; none -> stage-1 removal in this run)
                v = (it.get("factors") or {}).get("existence") or {}
                decide.append({**f, "factor": "extra", "from_factor": "existence", "closed": {},
                               "major_frames": list(v.get("major_frames") or f["frames"]),
                               "owner": QC_DECIDE["extra"][0], "op": QC_DECIDE["extra"][1],
                               "ambiguity": QC_DECIDE["extra"][2]})
            elif side == "missing_render" and fail is not None and cls in QC_EXEC_OP:
                exe.append(f)   # a TRELLIS object without an asset (stage-2 fail row) = its re-make, as a coder one
            elif side == "missing_render":
                # in the photo, not in the render, while the asset exists (or its class has no op): the
                # cause is where the built object is (placement / physics move) or its cluster / opening builder - no stage-1
                # op; recorded with the owner that has to act and why (no silent still_wrong)
                no_op.append({"factor": "existence", "owner": "seed" if fail is None else f["owner_stage"],
                              "step": QC_NO_OP_STEP["object"]["moved"][0] if fail is None else "6",
                              "needs": ("in the photo, not in the render, the asset exists: the placement owner (stage-2 "
                                        "physics / layout) moved or hid it; the stage-2 physics loop and the stage-4 "
                                        "position verdict own it" if fail is None else
                                        f"no asset ({fail}) and class {cls} has no in-run re-make op"),
                              "presence": side, **({"stage2_fail": fail} if fail else {})})
            elif kind == "object" and f["factor"] in QC_DECIDE and absent is None:
                # size / facing / position_contact / extra -> the box owner's decision (A3 /
                # A4 / A5 / A14), never still_wrong without an op; the closed answers per frame go with it
                v = (it.get("factors") or {}).get(f["factor"]) or {}
                decide.append({**f, "closed": dict(v.get("closed") or {}), "major_frames": list(v.get("major_frames") or []),
                               "owner": QC_DECIDE[f["factor"]][0], "op": QC_DECIDE[f["factor"]][1],
                               "ambiguity": QC_DECIDE[f["factor"]][2]})
            elif (kind, f["factor"]) in QC_STAGE3 and absent is None:
                st3.append({"factor": f["factor"], "frames": f["frames"], "fix": f["fix"]})   # -> materials.request
            else:
                step, needs = QC_NO_OP_STEP[kind][f["factor"]]
                if kind == "object" and f["factor"] == "existence" and absent is None and it.get("presence"):
                    # the plain no-action reason when the presence answers agree on no side
                    needs = (f"no action: the presence answers name no side in >= {2} frames (in_photo "
                             f"{(it['presence'].get('in_photo') or {})}, in_render {(it['presence'].get('in_render') or {})})"
                             f"; the other factors of this object keep their own owners")
                no_op.append({"factor": f["factor"], "owner": f["owner_stage"], "step": step, "needs": needs,
                              **({"stage2_fail": fail} if f["factor"] == "existence" and fail else {})})
        req = None
        if exe and cls == "trellis":   # a TRELLIS texture is the reference image's colour, so the colour
            # rows of the same object join the re-made reference's text and its re-check; they stay in `stage3` for the case
            # that the re-make is not taken inside the budget (orchestrate.fix_round then sends them to stage 3)
            exe += [{"factor": f["factor"], "frames": f["frames"], "fix": f["fix"]} for f in st3]
        if exe:
            typ = "shape_pose" if any(QC_FACTOR_TYPE[f["factor"]] == "shape_pose" for f in exe) else "material"
            owner, op = QC_EXEC_OP[cls]
            req = {"owner": owner, "op": op, "type": typ, "factors": [f["factor"] for f in exe],
                   "frames": sorted({x for f in exe for x in f["frames"]}),
                   "defect": "; ".join(f"{f['factor']} (major, frames {', '.join(map(str, f['frames']))}): "
                                       + " / ".join(f["fix"]) for f in exe)}
        out.append({"issue_id": f"Q-{i}", "object_id": i, "kind": kind, "class": cls,
                    "asset": (classes.get(i) or {}).get("asset"), "factors": factors, "request": req, "no_op": no_op,
                    "stage3": st3, "absent": absent, "excluded": excluded, "decide": decide})
    smear_requests(out, items, classes, placement)
    return out


# The stage-2 exit writes a fail row for a TRELLIS mesh whose
# canon smear is above canon.SMEAR_T: that exit
# row is a shape defect of the generated mesh, so it takes the same op as a QC shape_parts major of a TRELLIS object -
# remake_reference - inside the same fix-round budget. The phrase carries no number (the measured smear stays in
# `smear`, read back after the rebuild by orchestrate.fix_round).
SMEAR_FIX = ("the generated mesh came out stretched and smeared (the mesh check after generation measured it): draw the object "
             "with clean, complete, separate parts in the proportions the scan photos show")


def _smear_fail(placement: dict | None, object_id: str) -> float | None:
    for r in (placement or {}).get("items") or []:
        ex = r.get("exit") or {}
        if r.get("id") == object_id and ex.get("status") == "fail" and ex.get("owner") == "gen_trellis" \
                and str(ex.get("reason", "")).startswith("smear"):
            return r.get("smear")
    return None


def smear_requests(out: list[dict], items: dict, classes: dict[str, dict], placement: dict | None) -> None:
    """Adds the stage-2 smear exit rows to the issues of qc_requests: a TRELLIS object's issue gets (or extends) its
    shape_parts factor and its remake_reference request; an object with no QC issue gets one. Other classes: untouched
    (a coder mesh has no smear exit)."""
    have = {x["object_id"]: x for x in out}
    for r in (placement or {}).get("items") or []:
        oid = r.get("id")
        smear = _smear_fail(placement, oid)
        cls = (classes.get(oid) or {}).get("class", "absent")
        kind = (items.get(oid) or {}).get("kind", "object")
        if smear is None or cls != "trellis" or kind != "object":
            continue
        frames = list((items.get(oid) or {}).get("frames") or [])
        x = have.get(oid)
        if x is None:
            x = {"issue_id": f"Q-{oid}", "object_id": oid, "kind": kind, "class": cls,
                 "asset": (classes.get(oid) or {}).get("asset"), "factors": [], "request": None, "no_op": [],
                 "stage3": [], "absent": None, "excluded": [], "decide": []}
            out.append(x)
            have[oid] = x
        if x.get("absent") is not None:
            continue
        x["smear"] = smear
        f = next((f for f in x["factors"] if f["factor"] == "shape_parts"), None)
        if f is None:
            f = {"factor": "shape_parts", "frames": frames, "fix": [], "owner_stage": "reference",
                 "cause_owner": "gen_trellis", "source": "stage-2 exit (placement.json smear)"}
            x["factors"].append(f)
        if SMEAR_FIX not in f["fix"]:
            f["fix"].append(SMEAR_FIX)
        x["no_op"] = [n for n in x["no_op"] if n["factor"] != "shape_parts"]
        req = x["request"]
        if req is None:
            owner, op = QC_EXEC_OP["trellis"]
            req = x["request"] = {"owner": owner, "op": op, "type": "shape_pose", "factors": [], "frames": [], "defect": ""}
        if "shape_parts" not in req["factors"]:
            req["factors"].append("shape_parts")
        req["type"] = "shape_pose"
        req["frames"] = sorted(set(req["frames"]) | set(f["frames"]))
        part = f"shape_parts (stage-2 exit, frames {', '.join(map(str, f['frames'])) or '-'}): {SMEAR_FIX}"
        if SMEAR_FIX not in req["defect"]:
            req["defect"] = "; ".join(s for s in (req["defect"], part) if s)
