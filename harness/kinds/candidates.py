"""harness/kinds/candidates.py - the fixed code table label class -> candidate physics kinds.

The physics kind of an object is not decided by an agent from the scan: this table and the agent's propose_kind op only
LIST candidates; nobody picks one here. P2 builds one variant per candidate, P3 (S3) runs every variant in MuJoCo and
code scores it against the photo; only that
result sets kind_status = chosen_by_test (skills/s3_mujoco_behaviour/api.choose_kind).
Table rows = stage-1 categories (twin/measure pack "category") -> at most 2 kinds (limits: <= 2 from the
table + <= 1 proposed). The rows are a first table [arbitrary], general per label class, no scene names; a class
with one row has no variant and no kind test. Reader: S3 api.kind_candidates, the builder (variants), final report.
"""
from __future__ import annotations

import math

# no "cable": cables are not simulated (state/schema.KINDS has none either) - a cable proposal is refused by candidates().
# no "liquid": a container's contents (drink in a cup / bottle) are not simulated; they
# count only as mass of the container, marked "not physics" by the builder (roles/builder.md); state/schema.KINDS the same.
KINDS = ("fixed", "rigid", "hinged", "sprung", "cloth", "soft")
MAX_TABLE, MAX_PROPOSED = 2, 1
DEFAULT = ("rigid",)
# class -> {"kinds": candidate kinds, "rank": robot-interaction rank of the class}. The rank column is a budget rule: it
# only orders who gets parts / collider detail / kind variants first; it never removes an object or skips a check.
# Every rank below is [arbitrary]: things a robot opens or picks = high; large furniture and bedding = mid;
# things out of the way = low.
RANKS = ("low", "mid", "high")
DEFAULT_RANK = "mid"
REACH_BAND_M = (0.0, 1.8)     # [arbitrary] mobile manipulator reach band above the floor
UP_HOSTS = ("table", "desk")  # an item standing on one of these goes one step up
TABLE = {
    "storage": {"kinds": ("hinged", "fixed"), "rank": "high"}, "refrigerator": {"kinds": ("hinged", "sprung"), "rank": "high"},
    "washerdryer": {"kinds": ("hinged",), "rank": "high"}, "dishwasher": {"kinds": ("hinged",), "rank": "high"},
    "oven": {"kinds": ("hinged",), "rank": "high"}, "stove": {"kinds": ("fixed",), "rank": "mid"},
    "sink": {"kinds": ("fixed",), "rank": "mid"}, "toilet": {"kinds": ("fixed",), "rank": "low"},
    "door": {"kinds": ("hinged", "sprung"), "rank": "high"}, "window": {"kinds": ("hinged", "fixed"), "rank": "low"},
    "table": {"kinds": ("rigid",), "rank": "mid"}, "desk": {"kinds": ("rigid",), "rank": "mid"},
    "chair": {"kinds": ("rigid", "hinged"), "rank": "high"}, "sofa": {"kinds": ("rigid", "soft"), "rank": "mid"},
    "bed": {"kinds": ("rigid", "soft"), "rank": "mid"}, "television": {"kinds": ("rigid", "fixed"), "rank": "low"},
    "shelf": {"kinds": ("rigid", "fixed"), "rank": "mid"},
    "pillow": {"kinds": ("soft", "rigid"), "rank": "mid"}, "cushion": {"kinds": ("soft", "rigid"), "rank": "mid"},
    "blanket": {"kinds": ("cloth", "rigid"), "rank": "mid"}, "tablecloth": {"kinds": ("cloth", "rigid"), "rank": "mid"},
    "towel": {"kinds": ("cloth", "rigid"), "rank": "mid"}, "curtain": {"kinds": ("cloth", "fixed"), "rank": "low"},
    "rug": {"kinds": ("cloth", "fixed"), "rank": "low"},
    "cup": {"kinds": ("rigid",), "rank": "high"}, "bottle": {"kinds": ("rigid",), "rank": "high"},   # contents = mass only, not physics
}


def _class(label: str) -> str:
    """'Storage12' / 'storage' / 'Dining Table' -> the table key: lower case, trailing digits dropped, last word."""
    s = "".join(ch for ch in str(label).lower() if not ch.isdigit()).strip()
    return s if s in TABLE else (s.split()[-1] if s.split() and s.split()[-1] in TABLE else s)


def candidates(label: str, proposed=()) -> dict:
    """-> {"kinds": [...], "from_table": [...], "proposed": [...], "refused": [...]}. A proposal only ADDS (never
    removes or reorders the table's kinds); more than MAX_PROPOSED or an unknown kind is refused and listed."""
    table = list(TABLE.get(_class(label), {"kinds": DEFAULT})["kinds"])[:MAX_TABLE]
    add, refused = [], []
    for k in proposed:
        if k not in KINDS or k in table or k in add or len(add) >= MAX_PROPOSED:
            refused.append(k)
        else:
            add.append(k)
    return {"kinds": table + add, "from_table": table, "proposed": add, "refused": refused,
            "class": _class(label), "in_table": _class(label) in TABLE}


# ───────────────────────────── structure hypotheses ─────────────────────────────
# The kind is a HYPOTHESIS, never a default: the table's candidates plus the kind the agent's program actually builds; S3
# structure_verify runs every buildable one in MuJoCo and keeps the ones consistent with the scan (run.p3 reader).
LEAN_MAX_SIDE_M = 1.0   # [arbitrary] an item up to 1 m (largest side) can lean against a vertical neighbour; larger items only lie


def built_kind(free: bool, joint_types=(), joint_stiff=(), flex_dims=()) -> str:
    """The kind the built structure IS (not what the table says): any 2-D soft part -> cloth, any 3-D soft part -> soft,
    any hinge / slide with a spring -> sprung, any hinge / slide -> hinged, no free base -> fixed, else rigid. Order =
    the most specific behaviour first (a chair with a soft cushion on a rigid frame builds "soft")."""
    dims = set(int(x) for x in flex_dims)
    if 2 in dims:
        return "cloth"
    if 3 in dims:
        return "soft"
    if any(t in ("hinge", "slide") and float(k or 0) > 0 for t, k in zip(joint_types, list(joint_stiff) + [0] * len(joint_types))):
        return "sprung"
    if any(t in ("hinge", "slide") for t in joint_types):
        return "hinged"
    return "rigid" if free else "fixed"


def hypotheses(label: str, built: str, proposed=()) -> list:
    """-> [{"kind", "origin": table | built | proposed}] in order: table candidates, the proposed ones, then the built kind
    when it is none of them (the agent's own structure is always a hypothesis; builds do differ from the label's kind)."""
    c = candidates(label, proposed)
    out = [{"kind": k, "origin": "table"} for k in c["from_table"]] + [{"kind": k, "origin": "proposed"} for k in c["proposed"]]
    if built in KINDS and built not in [h["kind"] for h in out]:
        out.append({"kind": built, "origin": "built"})
    for h in out:
        if h["kind"] == built:
            h["built"] = True
    return out


# ───────────────────────────── agent structure proposals ─────────────────────────────
# The agent PROPOSES discrete structure hypotheses per object; it never decides (header). One proposal
# per object and round. Fields (all optional except at least one of kind / parts / joints / support):
#   kind     one of KINDS - added to the object's hypotheses (MAX_PROPOSED; refused when already a table / built kind)
#   parts    [{"name", "role", "soft": bool}] - parts the agent says the object has; parts the program does not draw
#            go to the builder (part route), they are never invented by code
#   joints   [{"part", "type": hinge | slide, "axis": "x" | "y" | "z" | [3 numbers], "range": [lo, hi]}] - same route
#   support  {"type": on | lean | inside, "host": object id}
#   lean     {"against": object id, "tilt_deg": 0..LEAN_TILT_MAX_DEG} - with support "lean": the start pose S3 makes
#            from the proposal (not from scan PCA) and then checks against the scan like every hypothesis
#   why      the agent's reason (photo evidence in words); frames: scan frame names it used
# Readers: read_proposals (validation) -> S3 structure_verify(proposals=) / structure_revise; schema text for the role
# file and the request = PROPOSAL_SCHEMA.
SUPPORT_TYPES = ("on", "lean", "inside")
JOINT_TYPES = ("hinge", "slide")
LEAN_TILT_MAX_DEG = 80.0      # [arbitrary] a tilt above this is lying, not leaning
PROPOSAL_SCHEMA = {
    "kind": f"one of {list(KINDS)} or null", "parts": [{"name": "str", "role": "str", "soft": "bool"}],
    "joints": [{"part": "str", "type": f"one of {list(JOINT_TYPES)}", "axis": "x | y | z | [ax, ay, az]", "range": "[lo, hi]"}],
    "support": {"type": f"one of {list(SUPPORT_TYPES)}", "host": "object id"},
    "lean": {"against": "object id", "tilt_deg": f"0..{LEAN_TILT_MAX_DEG:g}"}, "why": "str", "frames": ["str"]}


def read_proposals(answer, object_ids, revisable=None) -> dict:
    """THE reader of the agent's structure answer {"proposals": {object id: proposal}}. object_ids = ids of the room;
    revisable = ids the request asked about (None = any). -> {"ok": {id: normalised proposal}, "refused": {id: [reasons]}}.
    A field that fails is dropped with its reason (kept in "dropped"); a proposal left with nothing testable or
    fileable is refused whole."""
    ok, refused = {}, {}
    props = answer.get("proposals") if isinstance(answer, dict) else None
    if not isinstance(props, dict):
        return {"ok": {}, "refused": {"_answer": ["answer needs a 'proposals' object {object id: proposal}"]}}
    ids = set(object_ids)
    for oid, p in sorted(props.items()):
        why = []
        if oid not in ids:
            refused[oid] = ["unknown object id"]
            continue
        if revisable is not None and oid not in revisable:
            refused[oid] = ["object not in this round's request"]
            continue
        if not isinstance(p, dict):
            refused[oid] = ["proposal must be an object"]
            continue
        n = {"why": str(p.get("why") or "")[:600], "frames": [str(f) for f in (p.get("frames") or [])][:12]}
        k = p.get("kind")
        if k is not None:
            if k in KINDS:
                n["kind"] = k
            else:
                why.append(f"kind {k!r} not in {list(KINDS)}")
        parts = []
        for x in p.get("parts") or []:
            if isinstance(x, dict) and x.get("name"):
                parts.append({"name": str(x["name"]), "role": str(x.get("role") or ""), "soft": bool(x.get("soft"))})
            else:
                why.append(f"part {x!r} needs a name")
        joints = []
        for x in p.get("joints") or []:
            ax = x.get("axis") if isinstance(x, dict) else None
            ax_ok = ax in ("x", "y", "z") or (isinstance(ax, (list, tuple)) and len(ax) == 3 and all(isinstance(a, (int, float)) for a in ax))
            if isinstance(x, dict) and x.get("type") in JOINT_TYPES and x.get("part") and ax_ok:
                j = {"part": str(x["part"]), "type": x["type"], "axis": ax if isinstance(ax, str) else [float(a) for a in ax]}
                if isinstance(x.get("range"), (list, tuple)) and len(x["range"]) == 2:
                    j["range"] = [float(x["range"][0]), float(x["range"][1])]
                joints.append(j)
            else:
                why.append(f"joint {x!r} needs part, type in {list(JOINT_TYPES)}, axis")
        if parts:
            n["parts"] = parts
        if joints:
            n["joints"] = joints
        s = p.get("support")
        if s is not None:
            if isinstance(s, dict) and s.get("type") in SUPPORT_TYPES and s.get("host") in ids and s.get("host") != oid:
                n["support"] = {"type": s["type"], "host": s["host"]}
            else:
                why.append(f"support {s!r} needs type in {list(SUPPORT_TYPES)} and a host id of the room (not itself)")
        ln = p.get("lean")
        if (n.get("support") or {}).get("type") == "lean":
            ln_ = ln if isinstance(ln, dict) else {}
            ag, t = ln_.get("against", n["support"]["host"]), ln_.get("tilt_deg")
            if ag in ids and ag != oid and isinstance(t, (int, float)) and 0.0 <= float(t) <= LEAN_TILT_MAX_DEG:
                n["lean"] = {"against": ag, "tilt_deg": float(t)}
            else:
                why.append(f"support lean needs lean {{against: object id, tilt_deg: 0..{LEAN_TILT_MAX_DEG:g}}}; got {ln!r}")
                n.pop("support")
        elif ln is not None:
            why.append("lean given without support type lean: ignored")
        if not any(key in n for key in ("kind", "parts", "joints", "support")):
            refused[oid] = why + ["nothing testable or fileable left"]
            continue
        if why:
            n["dropped"] = why
        ok[oid] = n
    return {"ok": ok, "refused": refused}


def lean_eligible(has_scan_box: bool, built: str, size, is_supported_item: bool) -> bool:
    """Support hypotheses (on the host / leaning on a vertical neighbour) for an item of a 'supports' relation whose pose
    the scan box does not give (placed by the planner), that is not cloth (a sheet drapes, it does not lean) and whose
    largest side is <= LEAN_MAX_SIDE_M."""
    return bool(is_supported_item and not has_scan_box and built != "cloth" and size and max(float(x) for x in size) <= LEAN_MAX_SIDE_M)


def _step(rank: str, d: int) -> str:
    return RANKS[max(0, min(len(RANKS) - 1, RANKS.index(rank) + d))]


def rank(label: str, relations=(), host_labels=None, bottom_above_floor_m=None, user_defect: bool = False) -> dict:
    """Interaction rank of one object (code, deterministic). relations = the state relation rows where this object
    is the ITEM; host_labels = {host id: label}; bottom_above_floor_m = its box bottom above the floor (None =
    unknown, no reach step). -> {"v", "inputs": {"table", "relations", "reach"}, "provenance"}.
    Steps: class column -> on a table / desk: one up; inside a host: the host's class rank (its door is what a robot
    touches first); attached_to: low -> bottom above the reach band: one down -> an object of an open user-defect
    row: high (never cut by budget first). NOT built: 'free floor in front of it' (needs the free-space map)."""
    host_labels = host_labels or {}
    v = TABLE.get(_class(label), {}).get("rank", DEFAULT_RANK)
    inputs = {"table": v, "relations": "none", "reach": "unknown"}
    for r in sorted(relations, key=lambda r: r["id"]):
        if r.get("status") == "rejected_by_test":
            continue
        hc = _class(host_labels.get(r["host"], ""))
        if r["type"] == "attached_to":
            v, inputs["relations"] = "low", f"attached_to {r['host']}: low"
        elif r["type"] == "contains":
            v = TABLE.get(hc, {}).get("rank", DEFAULT_RANK)
            inputs["relations"] = f"inside {r['host']}: the host's rank"
        elif r["type"] == "supports" and hc in UP_HOSTS:
            v, inputs["relations"] = _step(v, 1), f"on {r['host']}: one step up"
    if bottom_above_floor_m is not None:
        out = bottom_above_floor_m > REACH_BAND_M[1] or bottom_above_floor_m < REACH_BAND_M[0] - 1e-6
        inputs["reach"] = "out of the band: one step down" if out else "in the band"
        if out:
            v = _step(v, -1)
    if user_defect:
        return {"v": "high", "inputs": inputs, "provenance": "user_defect"}
    return {"v": v, "inputs": inputs, "provenance": "code"}


def cap_order(state: dict) -> list:
    """THE reader of objects[] "interaction_rank" for the candidate caps: the order in
    which objects take the capped places (> 1 candidate kind, variants, collider detail) = objects of open
    user-defect rows, then "v" high, mid, low; ties by state "order", then id. Each row carries the rank's "inputs"
    ("table", "relations", "reach") and "provenance" so the final report can say why an object was cut. An object
    without a rank counts as mid and is listed as such."""
    order = {oid: i for i, oid in enumerate(state.get("order") or sorted(o["id"] for o in state.get("objects", [])))}
    flagged = {oid for d in state.get("user_defects", []) if d.get("end_state") not in ("ok", "fixed", "absent_by_rule")
               for oid in d.get("object_ids", [])}
    rows = []
    for o in state.get("objects", []):
        ir = o.get("interaction_rank") or {}
        v = ir.get("v", DEFAULT_RANK)
        inp = ir.get("inputs") or {}
        rows.append({"id": o["id"], "v": v, "user_defect": o["id"] in flagged, "ranked": bool(ir),
                     "table": inp.get("table"), "relations": inp.get("relations"), "reach": inp.get("reach"),
                     "provenance": ir.get("provenance")})
    rows.sort(key=lambda r: (not r["user_defect"], -RANKS.index(r["v"]), order.get(r["id"], 1e9), r["id"]))
    for i, r in enumerate(rows):
        r["place"] = i
    return rows


# ───────────────────────────── detail budget ─────────────────────────────
# What a rank may spend. Every number is [arbitrary]; the need: a whole room with 6389 flex vertices at 5-6 cm ran at
# real-time factor 0.0004 (hours for one settle), without the soft objects the same room ran at 2.7.
#   collider_parts_max  convex pieces per rigid part (None = S4's own limit); hull_dirs = vertices kept per hull
#   cloth_spacing_m / volume_spacing_m  finest grid of a cloth sheet / a soft volume (cloth 10 cm unless high)
#   flex_verts_max      vertices of one soft object (the grid is coarsened until it fits)
DETAIL = {
    "high": {"collider_parts_max": None, "hull_dirs": 256, "cloth_spacing_m": 0.05, "volume_spacing_m": 0.06, "flex_verts_max": 600},
    "mid": {"collider_parts_max": 4, "hull_dirs": 64, "cloth_spacing_m": 0.10, "volume_spacing_m": 0.12, "flex_verts_max": 300},
    "low": {"collider_parts_max": 1, "hull_dirs": 32, "cloth_spacing_m": 0.15, "volume_spacing_m": 0.20, "flex_verts_max": 120},
}
FLEX_VERTS_ROOM_MAX = 1200    # [arbitrary] all soft objects of one room together
FLEX_VERTS_MIN = 60           # [arbitrary] a soft object is never coarsened below this by the room cap


def detail_budget(state: dict) -> dict:
    """-> {object id: {"rank", "ranked", "user_defect", **DETAIL[rank]}}: what each object may spend on collider pieces
    and soft-grid vertices. Reads the rank only through cap_order (THE reader); an object of an open user-defect row
    counts as high; an object without a rank counts as mid ("ranked": False, listed by the caller). It limits detail
    only - no object is removed, no check skipped. Readers: build_mjcf (soft grids), S4 via the mesh step (collider
    pieces), final report (BUILD.json "detail_budget")."""
    out = {}
    for r in cap_order(state):
        rank_ = "high" if r["user_defect"] else r["v"]
        out[r["id"]] = dict(DETAIL[rank_], rank=rank_, ranked=r["ranked"], user_defect=r["user_defect"], place=r["place"])
    # a soft-grid spacing the S3 behaviour loop fitted (state physics "flex:<part>:cloth_spacing" / "flex:<part>:volume_spacing", provenance
    # test_fit) is used as it is for that object's soft parts of the same dimension (kit.library; the room cap
    # _program_flex_cap leaves such an object alone). Keyed by dimension: kit.library does not know the part's final
    # name; an object with several soft parts of one dimension gets the finest fitted value for all of them.
    for o in state.get("objects", []):
        fit = {}
        for name, pv in (o.get("physics") or {}).items():
            dim = "2" if name.endswith(":cloth_spacing") else "3" if name.endswith(":volume_spacing") else None
            if name.startswith("flex:") and dim and pv.get("provenance") == "test_fit":
                fit[dim] = min(fit.get(dim, 9.9), float(pv["v"]))
        if fit and o["id"] in out:
            out[o["id"]]["spacing_fit"] = fit
    return out


def _grid_counts(dims, spacing):
    return [max(2, int(round(float(v) / spacing)) + 1) for v in dims]      # = the part library's count rule


def flex_grids(asked: dict, budget: dict) -> dict:
    """Grid spacing of every soft object of one room under the budget. asked = {object id: {"dims": [w, d] (cloth) or
    [w, d, h] (soft volume), "spacing": the spacing its source asks for}}. Per object: spacing = max(asked, the
    rank's finest spacing), then coarsened in 5 % steps until its vertices fit the rank's flex_verts_max. Room cap:
    when all soft objects together exceed FLEX_VERTS_ROOM_MAX, the per-object caps are shrunk from the LAST place of
    the cap order upwards (never below FLEX_VERTS_MIN). -> {object id: {"spacing", "verts", "asked_spacing",
    "asked_verts", "cap", "changed"}}; deterministic."""
    def fit(dims, spacing, cap):
        n = lambda s: int(math.prod(_grid_counts(dims, s)))
        while n(spacing) > cap and spacing < max(dims):
            spacing *= 1.05
        return round(spacing, 5), n(spacing)

    rows = {}
    for oid in sorted(asked, key=lambda k: (budget.get(k, {}).get("place", 1e9), k)):
        a, b = asked[oid], budget.get(oid) or dict(DETAIL[DEFAULT_RANK], rank=DEFAULT_RANK)
        floor_ = b["cloth_spacing_m"] if len(a["dims"]) == 2 else b["volume_spacing_m"]
        s0 = float(a["spacing"])
        s, n = fit(a["dims"], max(s0, floor_), b["flex_verts_max"])
        rows[oid] = {"spacing": s, "verts": n, "asked_spacing": s0, "asked_verts": fit(a["dims"], s0, 10 ** 9)[1],
                     "cap": b["flex_verts_max"], "rank": b["rank"]}
    for oid in reversed(list(rows)):
        over = sum(r["verts"] for r in rows.values()) - FLEX_VERTS_ROOM_MAX
        if over <= 0:
            break
        r = rows[oid]
        cap = max(FLEX_VERTS_MIN, r["verts"] - over)
        r["spacing"], r["verts"] = fit(asked[oid]["dims"], r["spacing"], cap)
        r["cap"], r["room_cap"] = cap, True
    for r in rows.values():
        r["changed"] = abs(r["spacing"] - r["asked_spacing"]) > 1e-9
    return rows
