"""S2 part / MJCF authoring (P2): measured object + part choice -> parts, joints, a
source-program fragment; build_mjcf: state + <room>/source -> scene.xml of one room version.

WRAPS litereality_agent/twin/parts (library.PARTS = the part functions, writer.write_scene = the MJCF writer, and the
kinematic sweep of tests/twin/parts/_checks.py); nothing is copied or re-written. New here: the fragment file form
(<room>/source/objects/<id>.json = one room_params object entry + the state version it was written on), the placement
rule from the measured box, the box-vs-part size check, and build_mjcf (reader of the state fields listed in
BUILD_READS). The builder (an agent) chooses the part function and its arguments (closed: a name of PARTS + its
keyword arguments); every size it does not give is taken from the measured box by SIZE_ARGS; code checks the result.
Runs in the MuJoCo 4 python (harness/runner/base.MUJOCO_PYTHON); 0 model calls.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    from . import _base
except ImportError:                                   # loaded by file path (a test-side measure.py)
    _s = importlib.util.spec_from_file_location("_s2_base", Path(__file__).with_name("_base.py"))
    _base = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(_base)

SKILL = "s2_part_mjcf"
FRAGMENT_SCHEMA = "harness.s2.fragment/1"
ROOM_PARAMS_SCHEMA = "twin.room_params/1"
DIM_TOL_M = 0.02          # [arbitrary] part collider bounds vs measured box, per axis (the tests have their own line)
CLEAR_GAP_M = 0.003       # [arbitrary] gap a moving leaf keeps to a fixed neighbour when closed (cabinet door reveal 2-3 mm)
CLEAR_MAX_M = DIM_TOL_M   # a closed overlap up to the box tolerance is a drawing error the writer clears; deeper = P1 / P2 (fact)
RIDER_NZ = 0.7            # [arbitrary] |contact normal z| from which a free item touching a moving piece from above rests ON it
SIZE_ARGS = ("w", "d", "h")            # library arguments filled from the measured box (size x, y, z) when not given
DRAWER_ROW_MIN_M = 0.12   # [arbitrary] lowest drawer row that is stacked (library needs a 4 cm box + panels + clearances)
TURNS = (0, 90, 180, 270)              # closed choice: which box side is the part's front (library front = -y)
# state fields build_mjcf reads (schema.READERS "build_mjcf"): the literal keys are named in build_mjcf below
BUILD_READS = ("room.id", "room.version", "objects[].id", "objects[].pose", "objects[].size", "objects[].parts",
               "objects[].joints", "objects[].kind", "objects[].interaction_rank", "settled")


def _parts():
    base = _base.setup()
    from litereality_agent.twin import parts as P
    return base, P


def _checks():
    base = _base.setup()
    f = base.base_src().parent / "tests" / "twin" / "parts" / "_checks.py"
    spec = importlib.util.spec_from_file_location("_twin_parts_checks", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _registry():
    """library.PARTS + the S2 composites (composites.py)."""
    _, P = _parts()
    try:
        from . import composites
    except ImportError:
        spec = importlib.util.spec_from_file_location("_s2_composites", Path(__file__).with_name("composites.py"))
        composites = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(composites)
    global _EXTRA
    if _EXTRA is None:
        made = composites.make(P)
        # A composite with the name of a library part REPLACES that part (front_loader, builtin_surround:
        # same arguments + new ones). The writer refuses an extra part that shadows a library name and reads
        # library.PARTS itself, so the replacement goes into that dict in this process (the files stay untouched) and
        # only the new names are handed over as extra parts. Listed in REPLACED_PARTS.
        from litereality_agent.twin.parts import library as _L
        for k in sorted(made):
            if k in _L.PARTS:
                REPLACED_PARTS[k] = _L.PARTS[k]
                _L.PARTS[k] = made[k]
        _EXTRA = {k: v for k, v in made.items() if k not in REPLACED_PARTS}
        # the builder agent's own geometry program is one more part (program.py)
        from litereality_agent.twin.parts import model as _M
        _EXTRA[_program().PART_NAME] = _program().make_part_function(_M)
    return dict(P.PARTS, **_EXTRA), _EXTRA


def _program():
    try:
        from . import program
    except ImportError:
        spec = importlib.util.spec_from_file_location("_s2_program", Path(__file__).with_name("program.py"))
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)
    return program


_EXTRA = None
REPLACED_PARTS = {}      # name -> the frozen library's function that the S2 composite of that name replaced (in this process)


def part_names() -> list:
    """The closed list the builder chooses from (library.PARTS + composites)."""
    return sorted(_registry()[0])


def part_signature(part: str) -> dict:
    """{argument: default or "<required>"} of a library part function (what the builder may set)."""
    fn = _registry()[0][part]
    return {k: ("<required>" if p.default is inspect.Parameter.empty else p.default)
            for k, p in inspect.signature(fn).parameters.items()}


# keys an entry of a list / dict argument may carry (the builder's code check; reader: check_args). rows = the frozen
# library's _fronts rows, modules / sink / hob = composites.counter_run; "from" = the measured object a sink / hob is
# taken from (resolved by the runner through inset_from before the part is built)
NESTED_KEYS = {"rows": ("z0", "z1", "kind", "count", "hinges", "range"),
               "modules": ("w", "share", "kind", "count", "hinges", "rows"),
               "columns": ("w", "share", "rows"),
               "sink": ("from", "x", "y", "w", "d", "depth", "tap", "tap_h", "tap_x", "tap_swivel"),
               "hob": ("from", "x", "y", "w", "d", "zones")}
ARG_NOTES = {"rows": 'rows = [{"z0", "z1": bottom / top of the row above the part\'s floor ({"share_h": f} = f x the box height), "kind": '
                     'doors | drawers | flap_up | flap_down | open, "count": doors side by side (default 1), "hinges": "auto" | "left" | "right" | '
                     'a list with exactly "count" sides}]; rows must lie inside [0, h] and not overlap',
             "columns": 'columns = [{"w": metres | "share": fraction of the inner width (neither = the rest split equally), "rows": rows '
                        'of THIS column, z0 / z1 above the floor}] left to right seen from the front; row kinds doors | drawers | flap_up | '
                        'flap_down | panel (fixed front) | open (appliance bay or open cubby); heights no row names stay open',
             "modules": 'every module key is one of ' + ", ".join(NESTED_KEYS["modules"]) + ' ("count", not "n"; widths as "share" of the run)',
             "sink": 'sink = {"from": "<id of the measured sink object>"} lets code take x / y / w / d from that object\'s box; '
                     'the module under the sink must be wider than the bowl (see "runs" in the INPUT for the numbers)',
             "hob": 'hob = {"from": "<id of the measured stove object>", "zones": 0 | 1 | 2 | 4} lets code take x / y / w / d from that box'}


def part_doc(part: str) -> str:
    """What the builder is told about a part besides its signature: the part function's own docstring + the key
    list of its list / dict arguments (ARG_NOTES). Reader: the builder catalogue (orchestrate/loop.catalogue)."""
    fn = _registry()[0][part]
    sig = inspect.signature(fn).parameters
    doc = " ".join((inspect.getdoc(fn) or "").split())
    return " ".join([doc] + [ARG_NOTES[k] + "." for k in ARG_NOTES if k in sig]).strip()


def check_args(part: str, args: dict | None) -> list:
    """Code check of a part choice BEFORE it is built: argument names of the part, and the keys of every entry of a
    list / dict argument (NESTED_KEYS; rows inside modules too). -> [problem text] (empty = nothing found). A wrong
    key used to fall back to the library default silently ("n": 2 doors -> count 1 -> '2 hinge sides for 1 doors')."""
    sig = inspect.signature(_registry()[0][part]).parameters
    why = []
    bad = sorted(set(args or {}) - set(sig))
    if bad:
        why.append(f"{part} has no argument(s) {bad}")

    def entries(name, v, where):
        rows = [v] if isinstance(v, dict) else (list(v) if isinstance(v, (list, tuple)) else [])
        for i, e in enumerate(rows):
            if not isinstance(e, dict):
                continue
            unknown = sorted(set(e) - set(NESTED_KEYS[name]))
            if unknown:
                why.append(f"{where}{name}[{i}]: unknown key(s) {unknown}; the keys are {list(NESTED_KEYS[name])}")
            if name in ("modules", "columns") and "rows" in e:
                entries("rows", e["rows"], f"{where}{name}[{i}].")
            if name in ("rows", "modules") and isinstance(e.get("hinges"), (list, tuple)) and len(e["hinges"]) != int(e.get("count", 1)):
                why.append(f"{where}{name}[{i}]: {len(e['hinges'])} hinge sides for count {int(e.get('count', 1))}")
    for k, v in (args or {}).items():
        if k in NESTED_KEYS and k in sig and v:
            entries(k, v, "")
    return why


def yaw_of(pose) -> float:
    return math.degrees(math.atan2(pose[1][0], pose[0][0]))


def author(obj: dict, part: str, args: dict | None = None, turn_deg: int = 0, free=None, stage1_id=None) -> dict:
    """obj = a state.objects row with "pose" + "size" (from S1). -> {"fragment", "summary", "parts", "joints",
    "dims"}. Placement rule: the part's origin (bottom centre of its footprint) = the measured box's bottom centre;
    yaw = the box yaw + turn_deg (closed choice of which side is the front); w / d / h default to the box size
    (swapped w <-> d for a quarter turn). The part is BUILT here once (library call) so a wrong argument fails now."""
    reg, _ = _registry()
    if part not in reg:
        raise ValueError(f"unknown part {part!r}; choose from part_names()")
    if int(turn_deg) not in TURNS:
        raise ValueError(f"turn_deg must be one of {TURNS}")
    size, pose = [float(v) for v in obj["size"]], obj["pose"]
    sx, sy = (size[1], size[0]) if int(turn_deg) in (90, 270) else (size[0], size[1])
    sig = inspect.signature(reg[part]).parameters
    a = dict(args or {})
    filled = {}
    for k, v in zip(SIZE_ARGS, (sx, sy, size[2])):
        if k in sig and k not in a:
            a[k] = filled[k] = round(v, 4)
    built = reg[part](**a)
    summ = built.summary()
    pos = [round(float(pose[0][3]), 6), round(float(pose[1][3]), 6), round(float(pose[2][3]) - size[2] / 2, 6)]
    frag = {"id": obj["id"], "part": part, "args": a, "pos": pos,
            "yaw_deg": round((yaw_of(pose) + int(turn_deg)) % 360.0, 4), "free": free, "stage1_id": stage1_id}
    joints = []

    def walk(body, path, is_root=False):
        here = path if is_root else (f"{path}/{body.name}" if path else body.name)   # the writer names the root body <id>
        for j in body.joints:                              # name = the path under the object: <id>/<name> in the MJCF
            row = {"name": f"{here}/{j.name}" if here else j.name, "type": j.type, "axis": [float(x) for x in j.axis]}
            if j.range is not None:                             # state joints are SI: hinge rad, slide m (as S6 stores
                k = math.radians(1.0) if j.type == "hinge" else 1.0   # springref); the library gives hinge ranges in degrees
                row["range"] = [round(float(x) * k, 9) for x in j.range]
            if j.damping:
                row["damping"] = float(j.damping)
            joints.append(row)
        for c in body.children:
            walk(c, here)

    if built.root is not None:                             # a flex-only part (soft_drape, soft_cushion) has no body:
        walk(built.root, "", True)                         # no joints; it is placed by pos / yaw like any part
    if part == _program().PART_NAME:                       # S6 numbers the program set on its joints (kit.spring) -> state joints (SI)
        sp = _program().springs_of(obj["id"], a["md5"])
        for row in joints:
            s_ = sp.get(row["name"])
            if s_:
                row["stiffness"] = s_["stiffness"]
                row["springref"] = round(math.radians(s_["springref_deg"]) if row["type"] == "hinge" else s_["springref_deg"], 9)
                if s_.get("damping"):
                    row["damping"] = s_["damping"]
    parts = {"part": part, "bodies": summ["bodies"], "colliders": summ["colliders"], "flex": summ["flex"],
             "mass_kg": summ["mass_kg"], "free": bool(built.free if free is None else free),
             "args_from_box": filled, "arg_sources": built.sources.get("args", {})}
    return {"fragment": frag, "summary": summ, "parts": parts, "joints": joints, "notes": list(built.notes)}


def inset_from(host: dict, item: dict, turn_deg: int = 0) -> dict:
    """Where a measured item (sink, hob) lies in its host's PART frame: host / item = state.objects rows with pose +
    size; turn_deg = the host's front choice as given to author(). -> {"x", "y": the item centre from the host centre
    along the part's w (+x) and d (+y = back), "w", "d": the item's extent along those axes (swapped when its box is
    a quarter turn from the part frame), "h", "top_above_host_m"}. Code gives these numbers; the builder passes the
    ones it wants as the counter_run sink / hob arguments."""
    yaw = math.radians(yaw_of(host["pose"]) + int(turn_deg))
    dx = float(item["pose"][0][3]) - float(host["pose"][0][3])
    dy = float(item["pose"][1][3]) - float(host["pose"][1][3])
    c, s = math.cos(yaw), math.sin(yaw)
    rel = (yaw_of(item["pose"]) - math.degrees(yaw)) % 180.0
    iw, idp = (float(item["size"][1]), float(item["size"][0])) if 45.0 < rel < 135.0 else (float(item["size"][0]), float(item["size"][1]))
    top = lambda o: float(o["pose"][2][3]) + float(o["size"][2]) / 2          # noqa: E731
    return {"x": round(c * dx + s * dy, 4), "y": round(-s * dx + c * dy, 4), "w": round(iw, 4), "d": round(idp, 4),
            "h": round(float(item["size"][2]), 4), "top_above_host_m": round(top(item) - top(host), 4)}


def joint_box(host: dict, others: list) -> dict:
    """ONE part over several measured boxes (a counter run over neighbouring base cabinets, a row of wall cupboards):
    host / others = state.objects rows with pose + size. -> a row like the host's whose box, in the HOST's yaw frame,
    covers the footprint of all of them; z from the lowest bottom to the HOST's top (the builder names as host the
    object whose top is the part's top; a neighbour's box can be taller by what stands on it). "members" = each
    object's x range in the joint box frame (reader: the builder's "runs" table)."""
    yaw = math.radians(yaw_of(host["pose"]))
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy, hz = (float(host["pose"][i][3]) for i in range(3))
    lo, hi, members = [math.inf, math.inf], [-math.inf, -math.inf], {}
    for o in [host] + list(others):
        oy = math.radians(yaw_of(o["pose"])) - yaw
        co, so = math.cos(oy), math.sin(oy)
        dx, dy = float(o["pose"][0][3]) - hx, float(o["pose"][1][3]) - hy
        cx, cy = c * dx + s * dy, -s * dx + c * dy
        ex = abs(co) * float(o["size"][0]) / 2 + abs(so) * float(o["size"][1]) / 2
        ey = abs(so) * float(o["size"][0]) / 2 + abs(co) * float(o["size"][1]) / 2
        members[o["id"]] = [cx - ex, cx + ex]
        lo = [min(lo[0], cx - ex), min(lo[1], cy - ey)]
        hi = [max(hi[0], cx + ex), max(hi[1], cy + ey)]
    bottom = min(float(o["pose"][2][3]) - float(o["size"][2]) / 2 for o in [host] + list(others))
    top = hz + float(host["size"][2]) / 2
    mx, my = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    pose = [list(map(float, r)) for r in host["pose"]]
    pose[0][3], pose[1][3], pose[2][3] = hx + c * mx - s * my, hy + s * mx + c * my, (bottom + top) / 2
    return dict(host, pose=pose, size=[round(hi[0] - lo[0], 6), round(hi[1] - lo[1], 6), round(top - bottom, 6)],
                members={k: [round(a - mx, 4), round(b - mx, 4)] for k, (a, b) in members.items()})


def covered(room_dir) -> dict:
    """{object id: host id} of the objects a host's part builds ("covers" of the host's source fragment: the
    neighbours of a joint box, a sink / hob taken into a counter_run). They have no fragment of their own and are
    BUILT. Readers: build_mjcf (BUILD.json "built_by_host", kept out of not_built), orchestrate/loop (built table,
    end states, which not-built objects get a rework request)."""
    out = {}
    for f in sorted((Path(room_dir) / "source" / "objects").glob("*.json")):
        frag = json.loads(f.read_text())["object"]
        for i in frag.get("covers") or []:
            out[i] = frag["id"]
    return out


def write_fragment(room_dir, fragment: dict, version: int | None = None) -> dict:
    """<room>/source/objects/<id>.json (the builder's tree). Rewriting an object = a new file content; the room's
    md5_source changes with it (cache key)."""
    p = Path(room_dir) / "source" / "objects" / f"{fragment['id']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": FRAGMENT_SCHEMA, "producer": SKILL, "written_on_version": version, "object": fragment}
    data = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    p.write_text(data, encoding="utf-8")
    return {"path": str(p), "md5": hashlib.md5(data.encode()).hexdigest()}


def builder_patch(room_dir, authored: list, admission: dict | None = None) -> list:
    """Patch for store.apply_patch(room, "builder", ...): parts + joints per authored object, room.md5_source, and
    skill_used only when an admission record of THIS skill version is given ({"version_md5", "admission_id"})."""
    _base.setup()
    from harness.state import store
    patch = []
    for a in authored:
        oid = a["fragment"]["id"]
        patch += [{"path": ["objects", oid, "parts"], "value": a["parts"]},
                  {"path": ["objects", oid, "joints"], "value": a["joints"]}]
        if admission:
            patch.append({"path": ["objects", oid, "skill_used"], "value": [
                {"skill": SKILL, "version_md5": admission["version_md5"], "admission_id": admission["admission_id"]}]})
    patch.append({"path": ["room", "md5_source"], "value": store.source_md5(room_dir)})
    return patch


def _apply_detail_budget(objs: list, state: dict) -> dict:
    """The soft-grid half of the detail budget (harness/kinds/candidates.detail_budget /
    flex_grids), applied at build time so a rank change needs no re-authoring: every fragment whose library part has a
    "spacing" argument (a cloth sheet or a soft volume) gets the spacing the budget allows, never finer than the
    source asks. The source fragment file is not rewritten; what was changed is returned and listed in BUILD.json
    "detail_budget" (reader: final report). objs = the fragment list room_params made (entries replaced here)."""
    import inspect
    from harness.kinds import candidates as K
    reg = _registry()[0]
    asked = {}
    prog = _program().PART_NAME
    dball = None
    for i, frag in enumerate(objs):                # a program gets its rank's row; kit.library applies it to soft parts it draws
        if frag.get("part") == prog:
            from harness.kinds import candidates as K
            if dball is None:
                dball = K.detail_budget(state)
            row = dball.get(frag["id"]) or K.DETAIL["mid"]
            objs[i] = dict(frag, args=dict(frag.get("args") or {}, budget=dict({k: row[k] for k in ("cloth_spacing_m", "volume_spacing_m", "flex_verts_max")}, **({"spacing_fit": row["spacing_fit"]} if row.get("spacing_fit") else {}))))
    for i, frag in enumerate(objs):
        fn = reg.get(frag.get("part"))
        sig = inspect.signature(fn).parameters if fn is not None else {}
        if "spacing" not in sig:
            continue
        a = frag.get("args") or {}
        val = lambda k: float(a[k]) if a.get(k) is not None else float(sig[k].default)
        asked[frag["id"]] = {"dims": [val(k) for k in SIZE_ARGS if k in sig], "spacing": val("spacing"), "i": i}
    if not asked:
        return {}
    rows = K.flex_grids(asked, K.detail_budget(state))
    for oid, r in rows.items():
        if r["changed"]:
            i = asked[oid]["i"]
            objs[i] = dict(objs[i], args=dict(objs[i].get("args") or {}, spacing=r["spacing"]))
    return rows


def room_params(state: dict, room_dir) -> dict:
    """state + <room>/source -> the writer's room_params (schema twin.room_params/1). Objects in state "order" when the
    order rule ran, else by id; an object with no fragment is listed in "not_built" (never silently skipped)."""
    src = Path(room_dir) / "source"
    ids = state.get("order") or sorted(o["id"] for o in state.get("objects", []))
    rows = {o["id"]: o for o in state.get("objects", [])}
    objs, missing = [], []
    for oid in ids:
        f = src / "objects" / f"{oid}.json"
        if not f.is_file():
            missing.append(oid)
            continue
        frag = json.loads(f.read_text())["object"]
        if rows[oid].get("kind") == "fixed":
            frag = dict(frag, free=False)
        objs.append(frag)
    p = {"schema": ROOM_PARAMS_SCHEMA, "name": f"{state['room']['id']}_v{state['room']['version']}", "objects": objs}
    for name in ("shell", "materials", "lights", "cameras", "physics"):
        f = src / f"{name}.json"
        if f.is_file():
            p[name] = json.loads(f.read_text())
    st = state.get("settled") or {}
    f = src / "settled.json"
    if f.is_file() and st.get("on_version") is not None:
        p["settled"] = json.loads(f.read_text())
    return p, missing


def _quat_of(pose):
    """4x4 pose -> (w, x, y, z) of its rotation (proper rotation assumed)."""
    R = [[float(pose[i][j]) for j in range(3)] for i in range(3)]
    t = R[0][0] + R[1][1] + R[2][2]
    if t > 0:
        s_ = math.sqrt(t + 1.0) * 2
        return (0.25 * s_, (R[2][1] - R[1][2]) / s_, (R[0][2] - R[2][0]) / s_, (R[1][0] - R[0][1]) / s_)
    i = max(range(3), key=lambda k: R[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s_ = math.sqrt(1.0 + R[i][i] - R[j][j] - R[k][k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[0], q[i + 1], q[j + 1], q[k + 1] = (R[k][j] - R[j][k]) / s_, 0.25 * s_, (R[j][i] + R[i][j]) / s_, (R[k][i] + R[i][k]) / s_
    return tuple(q)


def _g(v):
    return " ".join(f"{float(x):.6g}" for x in v)


FLEX_ELASTIC = ("young", "poisson", "damping", "thickness")
FLEX_DOF = {0: "full", 1: "trilinear", 2: "quadratic"}     # = s3 probe.DOF_CODES (state values are numbers)


def _flex_physics(root, oid, physics: dict, rep: dict) -> None:
    """Soft material numbers of the S3 behaviour loop (agent proposes, simulation tests, agent revises): state
    physics names "flex:<part>:<young|poisson|damping|thickness|mass|friction|dof>" -> the flexcomp "<oid>/<part>":
    elasticity attributes, flexcomp mass, contact friction (first value) + priority 1, dof (code -> name; _volume_dof
    keeps a named dof). "flex:<part>:cloth_spacing|volume_spacing" is read by candidates.detail_budget -> kit.library (the grid a program draws).
    Applied values -> rep["flex_physics"][oid]; a name whose flexcomp is missing -> rep["physics_not_applied"]."""
    fcs = {fc.get("name"): fc for fc in root.iter("flexcomp")}
    for name, pv in physics.items():
        if not name.startswith("flex:"):
            continue
        _, part, attr = name.split(":", 2)
        fc = fcs.get(f"{oid}/{part}")
        if attr in ("cloth_spacing", "volume_spacing"):
            rep.setdefault("flex_physics", {}).setdefault(oid, {})[f"{part}:{attr}"] = dict(pv, applied_by="candidates.detail_budget -> kit.library")
            continue
        if fc is None or attr not in FLEX_ELASTIC + ("mass", "friction", "dof"):
            rep["physics_not_applied"].setdefault(oid, []).append(name)
            continue
        v = float(pv["v"])
        if attr in FLEX_ELASTIC:
            el = fc.find("elasticity")
            if el is None:
                el = ET.SubElement(fc, "elasticity")
            el.set(attr, f"{v:.6g}")
        elif attr == "mass":
            fc.set("mass", f"{v:.6g}")
        elif attr == "friction":
            ct = fc.find("contact")
            if ct is None:
                ct = ET.SubElement(fc, "contact")
            f = (ct.get("friction") or "1 0.005 0.0001").split()
            ct.set("friction", " ".join([f"{v:.6g}"] + f[1:]))
            ct.set("priority", "1")
        elif attr == "dof":
            if fc.get("dim") == "3":
                fc.set("dof", FLEX_DOF[int(round(v))])
        rep.setdefault("flex_physics", {}).setdefault(oid, {})[f"{part}:{attr}"] = dict(pv)


FACE_TEX_BLOCK = 4          # [arbitrary] texture pixels per palette colour (a block, so filtering keeps the colour)
FACE_TEX_SIDE = 256         # [arbitrary] palette texture side in pixels -> (256 / 4)^2 = 4096 colours


def _mesh_face_texture(mesh, out_dir, oid):
    """Colours of a generated mesh in MuJoCo: a mesh whose S14 fit wrote <mesh>.facecol.npy (one sRGB
    colour per triangle from the GLB base colour, s14 face_colours; also read by Blender) gets the same colours
    in the MJCF: a palette texture (one FACE_TEX_BLOCK block per distinct colour; colours quantised to 16 levels per
    channel only when more than fit) + a copy of the OBJ with one texture coordinate per triangle at its colour's block
    centre. -> {"obj", "png", "faces", "colours", "quantised"} or None (no colour file / count differs from the faces)."""
    import numpy as np
    mesh = Path(mesh)
    fc = mesh.with_suffix(".facecol.npy")
    if mesh.suffix.lower() != ".obj" or not fc.is_file():
        return None
    col = np.asarray(np.load(fc), np.uint8).reshape(-1, 3)
    lines = mesh.read_text().splitlines()
    faces = [ln for ln in lines if ln.startswith("f ")]
    if len(faces) != len(col):
        return None
    per = FACE_TEX_SIDE // FACE_TEX_BLOCK
    pal, inv = np.unique(col, axis=0, return_inverse=True)
    quant = False
    if len(pal) > per * per:
        q = (np.rint(col.astype(float) / 17.0) * 17.0).clip(0, 255).astype(np.uint8)
        pal, inv = np.unique(q, axis=0, return_inverse=True)
        quant = True
    inv = np.asarray(inv).reshape(-1)
    from PIL import Image
    img = np.zeros((FACE_TEX_SIDE, FACE_TEX_SIDE, 3), np.uint8)
    for k, c in enumerate(pal[:per * per]):
        r, cc = divmod(k, per)
        img[r * FACE_TEX_BLOCK:(r + 1) * FACE_TEX_BLOCK, cc * FACE_TEX_BLOCK:(cc + 1) * FACE_TEX_BLOCK] = c
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png, obj = out_dir / f"{oid}__facecol.png", out_dir / f"{oid}__facecol.obj"
    Image.fromarray(img).save(png)
    body, vt, fi = [], [], 0
    for ln in lines:
        if ln.startswith("f "):
            k = min(int(inv[fi]), per * per - 1)
            r, cc = divmod(k, per)
            u = (cc + 0.5) * FACE_TEX_BLOCK / FACE_TEX_SIDE
            v = 1.0 - (r + 0.5) * FACE_TEX_BLOCK / FACE_TEX_SIDE          # OBJ v is up, image row 0 is the top
            vt.append(f"vt {u:.6f} {v:.6f}")
            fi += 1
            idx = [x.split("/")[0] for x in ln.split()[1:]]
            body.append("f " + " ".join(f"{a}/{fi}" for a in idx))
        elif not ln.startswith("vt "):
            body.append(ln)
    obj.write_text("\n".join(body + vt) + "\n")
    return {"obj": str(obj), "png": str(png), "faces": int(len(col)), "colours": int(len(pal)), "quantised": quant}


def _finish_scene(scene_xml, view: dict, room_dir) -> dict:
    """Apply the state view of build_mjcf to the file the writer emitted (the writer knows room_params only):
    option wind / density, the room frame record (<custom>), mesh objects (source_mesh + the S4 collider set), joint
    values, friction, welds of attached_to relations, then masses (needs one compile to know the built masses).
    Returns what was applied and what was not. The file stays an OUTPUT: it is rebuilt from state + source each time."""
    import mujoco
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    rep = {"air": None, "mesh_objects": [], "not_built": [], "joint_values_applied": 0, "joint_mismatch": [], "friction": {},
           "mass": {}, "welds": [], "relations": [], "physics_not_applied": {}, "collider_sets": {}, "collider_set_not_used": [],
           "flex_objects": [], "built_by_host": {}}
    comp = root.find("compiler")
    deg_file = comp is None or comp.get("angle", "degree") != "radian"
    opt = root.find("option")
    if view["wind"] is not None:
        opt.set("wind", _g(view["wind"]))
    if view["density"] is not None:
        opt.set("density", f"{float(view['density']):.6g}")
    rep["air"] = {"wind": view["wind"], "density": view["density"]}
    cus = root.find("custom") or ET.SubElement(root, "custom")
    ET.SubElement(cus, "text", name="room_frame", data=view["frame"])
    ET.SubElement(cus, "text", name="room_units", data=view["units"])
    if view["room_axes_T"] is not None:
        ET.SubElement(cus, "numeric", name="room_axes_T", data=_g([x for r in view["room_axes_T"] for x in r]))
    world, asset = root.find("worldbody"), root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    bodies = {b.get("name"): b for b in root.iter("body")}
    joints = {j.get("name"): j for j in root.iter("joint")}
    flex = {(f.get("name") or "").split("/")[0] for f in root.iter("flexcomp")}   # a flex-only part has no body named <id>
    by_host = covered(room_dir)
    rep["flex_objects"] = sorted(flex - set(bodies))
    rep["built_by_host"] = {i: h for i, h in by_host.items() if h in bodies}
    for o in view["objects"]:
        oid, col = o["id"], o["collider"]
        if oid not in bodies and (oid in flex or oid in rep["built_by_host"]):
            continue                                       # built: as a flex, or inside its host's part
        if oid in bodies:
            if col["set_ref"]:
                rep["collider_set_not_used"].append({"object": oid, "why": "a code part carries its own colliders (library)",
                                                     "report_id": col["report_id"]})
            continue
        if not o["source_mesh"]:
            rep["not_built"].append({"object": oid, "why": "no source fragment and no source_mesh"})
            continue
        mesh = Path(o["source_mesh"])
        mesh = mesh if mesh.is_absolute() else Path(room_dir) / "source" / mesh
        if mesh.suffix.lower() not in (".obj", ".stl") or not mesh.is_file() or o["pose"] is None:
            rep["not_built"].append({"object": oid, "why": f"source_mesh {mesh.name}: need an existing .obj / .stl (object frame, metres) and a pose"})
            continue
        ET.SubElement(asset, "mesh", name=f"{oid}/visual", file=str(mesh))
        body = ET.SubElement(world, "body", name=oid, pos=_g([o["pose"][i][3] for i in range(3)]), quat=_g(_quat_of(o["pose"])))
        if o["kind"] != "fixed":
            ET.SubElement(body, "freejoint", name=f"{oid}/free")
        n_col = 0
        cset = Path(col["set_ref"]) if col["set_ref"] else None
        if cset is not None and cset.is_file():
            for part in json.loads(cset.read_text())["parts"]:
                for g in part["geoms"]:
                    if g["type"] == "box":
                        ET.SubElement(body, "geom", name=f"{oid}/{g['name']}", type="box", pos=_g(g["pos"]), size=_g(g["size"]),
                                      quat=_g(g["quat"]), group="3", rgba="0 1 0 0.3")
                    else:
                        ET.SubElement(asset, "mesh", name=f"{oid}/{g['name']}", file=str(cset.parent / g["file"]))
                        ET.SubElement(body, "geom", name=f"{oid}/{g['name']}", type="mesh", mesh=f"{oid}/{g['name']}", group="3",
                                      rgba="0 1 0 0.3")
                    n_col += 1
            rep["collider_sets"][oid] = {"set_ref": str(cset), "report_id": col["report_id"], "geoms": n_col}
        vis = ET.SubElement(body, "geom", name=f"{oid}/visual", type="mesh", mesh=f"{oid}/visual",
                            **({"contype": "0", "conaffinity": "0", "group": "2"} if n_col else {}))
        tex = _mesh_face_texture(mesh, Path(scene_xml).parent / "meshes", oid)   # the GLB colour into the MJCF
        if tex is not None:
            next(x for x in asset.iter("mesh") if x.get("name") == f"{oid}/visual").set("file", tex["obj"])
            from harness.skills.s2_part_mjcf.program import FACECOL_TEX
            ET.SubElement(asset, "texture", name=f"{oid}{FACECOL_TEX}", type="2d", file=tex["png"])
            ET.SubElement(asset, "material", name=f"{oid}{FACECOL_TEX}", texture=f"{oid}{FACECOL_TEX}", rgba="1 1 1 1", specular="0.1")
            vis.set("material", f"{oid}{FACECOL_TEX}")
            rep.setdefault("mesh_colours", {})[oid] = {"faces": tex["faces"], "colours": tex["colours"], "quantised": tex["quantised"]}
        bodies[oid] = body
        rep["mesh_objects"].append({"object": oid, "mesh": str(mesh), "colliders": n_col or "the visual mesh's convex hull (no S4 set)"})
    for o in view["objects"]:
        oid = o["id"]
        for j in o["joints"]:
            el = joints.get(f"{oid}/{j['name']}")
            if el is None:
                rep["joint_mismatch"].append({"joint": f"{oid}/{j['name']}", "why": "in the state, not in the built object"})
                continue
            if j["type"] and el.get("type") != j["type"]:
                rep["joint_mismatch"].append({"joint": el.get("name"), "why": f"type {el.get('type')} != state {j['type']}"})
            if j["axis"] and [float(x) for x in el.get("axis").split()] != [float(x) for x in j["axis"]]:
                rep["joint_mismatch"].append({"joint": el.get("name"), "why": "axis differs from the state"})
            vals = {k: j[k] for k in ("stiffness", "damping", "springref") if j[k] is not None}
            if j["range"] is not None:
                vals["range"] = j["range"]
            to_file = math.degrees(1.0) if (deg_file and el.get("type") == "hinge") else 1.0   # state rad -> the file's angle unit
            for k, v in vals.items():
                if k == "range":
                    txt = _g([float(x) * to_file for x in v])
                elif k == "springref":
                    txt = f"{float(v) * to_file:.9g}"
                else:
                    txt = f"{float(v):.6g}"
                if el.get(k) is None or not all(abs(a_ - b_) <= 1e-6 * max(1.0, abs(b_)) for a_, b_ in
                                                zip([float(x) for x in el.get(k).split()], [float(x) for x in txt.split()])):
                    el.set(k, txt)
                    rep["joint_values_applied"] += 1
        _flex_physics(root, oid, o["physics"], rep)            # soft material numbers of the behaviour loop
        body = bodies.get(oid)
        if body is None:
            continue
        for name, pv in o["physics"].items():
            if name == "friction":
                n = 0
                for g in body.iter("geom"):
                    if g.get("contype") == "0":
                        continue
                    f = (g.get("friction") or "1 0.005 0.0001").split()
                    g.set("friction", " ".join([f"{float(pv['v']):.6g}"] + f[1:]))
                    if pv.get("provenance") == "test_fit":
                        # MuJoCo uses the larger friction of two touching geoms; a value the behaviour
                        # loop fitted (e.g. a chair 0.35 on a 1.0 floor) only acts when its geoms win the pair
                        g.set("priority", "1")
                    n += 1
                rep["friction"][oid] = dict(pv, geoms=n)
            elif name != "mass" and not name.startswith("flex:"):
                rep["physics_not_applied"].setdefault(oid, []).append(name)
    eq = None
    for r in view["relations"]:
        row = dict(r, applied=None)
        if r["type"] == "attached_to" and r["status"] != "rejected_by_test" and r["host"] in bodies and r["item"] in bodies:
            if eq is None:
                eq = root.find("equality") or ET.SubElement(root, "equality")
            ET.SubElement(eq, "weld", name=r["id"], body1=r["host"], body2=r["item"])
            row["applied"] = "weld"
            rep["welds"].append(r["id"])
        rep["relations"].append(row)
    ET.indent(root, space=" ")
    Path(scene_xml).write_text(ET.tostring(root, encoding="unicode") + "\n")
    want = {o["id"]: o["physics"]["mass"] for o in view["objects"] if "mass" in o["physics"] and o["id"] in bodies}
    if want:
        m = mujoco.MjModel.from_xml_path(str(scene_xml))
        for oid, pv in want.items():
            ids = [b for b in range(1, m.nbody) if (m.body(b).name or "") == oid or (m.body(b).name or "").startswith(oid + "/")]
            total = float(sum(m.body_mass[b] for b in ids))
            if total <= 0:
                rep["mass"][oid] = dict(pv, applied=False, why="the built object has no mass")
                continue
            f = float(pv["v"]) / total
            fcs = {fc.get("name"): fc for fc in root.iter("flexcomp") if (fc.get("name") or "").split("/", 1)[0] == oid}
            scaled_fc = set()
            for b in ids:
                el = bodies.get(m.body(b).name)
                if el is None:                             # a body the compiler made: a flexcomp vertex body '<flexcomp>_<i>'
                    nm = m.body(b).name
                    fc = next((k for k in fcs if nm.startswith(k + "_") and nm[len(k) + 1:].isdigit()), None)
                    if fc is None:
                        rep.setdefault("mass_not_scaled_bodies", []).append(nm)
                    elif fc not in scaled_fc:              # the flexcomp's total mass, once (its vertex bodies share it)
                        tot = float(fcs[fc].get("mass")) if fcs[fc].get("mass") else float(sum(
                            m.body_mass[k] for k in ids if (m.body(k).name or "").startswith(fc + "_")))
                        fcs[fc].set("mass", f"{tot * f:.6g}")
                        scaled_fc.add(fc)
                    continue
                ine = el.find("inertial")
                if ine is not None:
                    ine.set("mass", f"{float(ine.get('mass')) * f:.6g}")
                    for k in ("fullinertia", "diaginertia"):
                        if ine.get(k):
                            ine.set(k, _g([float(x) * f for x in ine.get(k).split()]))
                elif m.body_mass[b] > 0:
                    ine = ET.Element("inertial", pos=_g(m.body_ipos[b]), quat=_g(m.body_iquat[b]), mass=f"{float(m.body_mass[b]) * f:.6g}",
                                     diaginertia=_g(m.body_inertia[b] * f))
                    el.insert(0, ine)
            rep["mass"][oid] = dict(pv, applied=True, built_mass_kg=round(total, 6), factor=round(f, 6))
        ET.indent(root, space=" ")
        Path(scene_xml).write_text(ET.tostring(root, encoding="unicode") + "\n")
    return rep


def _moving_clearance(scene_xml, rounds: int = 4) -> dict:
    """Clearance rule for moving parts (a door drawn 5-10 mm into its neighbour is jammed: 30 N m opened one
    by 0.009 rad). With every joint at its built (closed) value, a collider of a
    hinge / slide subtree that stands in a collider OUTSIDE that subtree (another object, a sibling leaf, the shell;
    MuJoCo's own contact filter) by at most CLEAR_MAX_M is trimmed on the side facing the other collider (box: size
    and centre; mesh: its vertices, written to a new file beside the old one) by depth + CLEAR_GAP_M, along the
    geom's axis with the shortest separating cut, never more than half the geom; a thin piece that no such cut
    clears (it lies inside the neighbour over its width) loses its collision and stays drawn. The fixed neighbour is never
    changed. Deeper overlaps are NOT trimmed (a box or placement error: listed here, S3 articulation() turns them
    into facts for P1 / P2). Other geom types are listed as not trimmed.
    A RIDER is not a neighbour to clear (else a height-adjustable worktop loses its collision under the
    monitor standing on it and everything on that desk falls through): a collider of ANOTHER object whose root body is free and that touches the moving piece from above
    (contact normal z >= RIDER_NZ towards it, or its lowest corner above the piece's centre) rests on it; the support
    keeps its collider as drawn, the pair is listed in "rider_kept" (the rider's pose is the placement owner's, S3).
    -> {"trimmed": [...], "too_deep": [...], "not_trimmable": [...], "rider_kept": [...], "rounds"}."""
    import mujoco
    import numpy as np
    scene_xml = Path(scene_xml)
    rep = {"trimmed": [], "look_only": [], "too_deep": [], "not_trimmable": [], "rider_kept": [], "rounds": 0, "gap_m": CLEAR_GAP_M,
           "max_m": CLEAR_MAX_M}
    done = {}
    for rnd in range(rounds):
        m = mujoco.MjModel.from_xml_path(str(scene_xml))
        m.flex_contype[:] = 0                         # flex contacts: a cloth gives way, never trimmed against
        m.flex_conaffinity[:] = 0
        m.geom_margin[:] = CLEAR_GAP_M                # near pairs (closer than the gap) are listed too
        d = mujoco.MjData(m)
        mujoco.mj_fwdPosition(m, d)
        xml_quat = {g.get("name"): g.get("quat", "1 0 0 0") for g in ET.parse(scene_xml).getroot().iter("geom")}
        moving = set()
        for j in range(m.njnt):
            if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)):
                moving.add(int(m.jnt_bodyid[j]))
        grow = True
        while grow:
            n0 = len(moving)
            moving |= {b for b in range(1, m.nbody) if int(m.body_parentid[b]) in moving}
            grow = len(moving) > n0
        top = lambda b: (m.body(int(m.body_rootid[b])).name or "").split("/", 1)[0] if b else "world"   # noqa: E731
        free_root = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)}
        cuts, deep, skip, off, ride = {}, {}, set(), {}, {}
        for i in range(d.ncon):
            c = d.contact[i]
            if c.flex[0] >= 0 or c.flex[1] >= 0 or c.dist >= CLEAR_GAP_M - 1e-4:
                continue
            ga, gb = int(c.geom[0]), int(c.geom[1])
            ia, ib = int(m.geom_bodyid[ga]) in moving, int(m.geom_bodyid[gb]) in moving
            if not (ia or ib):
                continue
            if c.dist >= -1e-4 and top(int(m.geom_bodyid[ga])) == top(int(m.geom_bodyid[gb])):
                continue                                  # near, not in: the gap rule is for neighbours (own guides nest tight)
            n = np.asarray(c.frame[:3], float)          # contact normal, from geom[0] towards geom[1]
            if not ia:
                ga, gb, n = gb, ga, -n                    # ga = the moving collider that is trimmed
            depth = -float(c.dist)
            key = m.geom(ga).name
            bb = int(m.geom_bodyid[gb])
            if bb and int(m.body_rootid[bb]) in free_root and top(bb) != top(int(m.geom_bodyid[ga])) \
                    and (n[2] >= RIDER_NZ or _obb_corners(m, d, gb)[:, 2].min() >= float(d.geom_xpos[ga][2])):
                ride.setdefault(key, {})[m.geom(gb).name] = round(depth, 4)    # a rider rests on the piece, never cleared
                continue
            if depth > CLEAR_MAX_M:
                if key not in deep or depth > deep[key]["depth_m"]:
                    deep[key] = {"moving_geom": key, "other_geom": m.geom(gb).name, "other_object": top(int(m.geom_bodyid[gb])), "depth_m": round(depth, 4)}
                continue
            gt = int(m.geom_type[ga])
            if gt not in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_MESH)):
                skip.add((key, m.geom(gb).name, round(depth, 4)))
                continue
            # direction to the other collider in the geom frame AS WRITTEN (body frame x the file's quat): MuJoCo turns a
            # mesh geom to its inertia axes, so geom_xmat is not the frame of the file's vertices
            Rb = d.xmat[int(m.geom_bodyid[ga])].reshape(3, 3) @ _qmat(xml_quat.get(key, "1 0 0 0").split())
            # the cut = the shortest one that separates the two colliders' bounding boxes along an axis of the moving
            # geom (a thin leaf crossing a thin panel is cleared through its edge, not its face); the contact normal
            # only when no axis separates within the limits
            pa, pb = _obb_corners(m, d, ga) @ Rb, _obb_corners(m, d, gb) @ Rb
            best, least = None, math.inf
            for kk in range(3):
                a0, a1, b0, b1 = pa[:, kk].min(), pa[:, kk].max(), pb[:, kk].min(), pb[:, kk].max()
                for sd_, need in ((1, a1 - b0 if b0 > a0 else math.inf), (-1, b1 - a0 if b1 < a1 else math.inf)):
                    least = min(least, need)
                    if need <= CLEAR_MAX_M and need + CLEAR_GAP_M <= 0.5 * (a1 - a0) and (best is None or need < best[2]):
                        best = (kk, sd_, need)
            if best is None and least > CLEAR_MAX_M:      # no axis separates them within the box tolerance: placement / program
                if key not in deep or least > deep[key]["depth_m"]:
                    deep[key] = {"moving_geom": key, "other_geom": m.geom(gb).name, "other_object": top(int(m.geom_bodyid[gb])),
                                 "depth_m": round(float(min(least, 9.99)), 4), "contact_depth_m": round(depth, 4)}
                continue
            if best is None:                              # separable within the tolerance only by more than half the piece:
                off.setdefault(key, set()).add(m.geom(gb).name)   # a thin piece lying in the neighbour -> look only, listed
                continue
            k, sd, need = best
            if need + CLEAR_GAP_M <= 1e-4:                # the boxes already keep the gap along that axis
                continue
            row = cuts.setdefault((key, k, sd), {"axis": "xyz"[k], "cut_m": 0.0, "against": set()})
            row["cut_m"] = max(row["cut_m"], need + CLEAR_GAP_M, done.get((key, k, sd), 0.0))   # a cut that did not clear: at least twice
            row["against"].add(m.geom(gb).name)
        for r in deep.values():
            if not any(x["moving_geom"] == r["moving_geom"] for x in rep["too_deep"]):
                rep["too_deep"].append(r)
        rep["not_trimmable"] += [{"moving_geom": a, "other_geom": b, "depth_m": dd} for a, b, dd in sorted(skip)]
        for key, rs in sorted(ride.items()):
            if not any(x["moving_geom"] == key for x in rep["rider_kept"]):
                rep["rider_kept"].append({"moving_geom": key, "riders": rs, "why": "free item resting on the piece from above: support kept as drawn"})
        if not cuts and not off:
            break
        rep["rounds"] = rnd + 1
        tree = ET.parse(scene_xml)
        root = tree.getroot()
        geoms = {g.get("name"): g for g in root.iter("geom")}
        for key, against in sorted(off.items()):
            geoms[key].set("contype", "0")
            geoms[key].set("conaffinity", "0")
            rep["look_only"].append({"moving_geom": key, "against": sorted(against), "round": rnd + 1,
                                     "why": "lies inside the neighbour over its whole width (no cut up to half of it clears); collision off, still drawn"})
        meshes = {x.get("name"): x for x in root.iter("mesh")}
        for (key, k, sd), row in sorted(cuts.items()):
            g = geoms[key]
            if g.get("type") == "box":
                size = [float(x) for x in g.get("size").split()]
                cut = min(row["cut_m"], size[k])                # never more than half the box
                size[k] -= cut / 2
                R = _qmat([float(x) for x in g.get("quat", "1 0 0 0").split()])
                pos = np.array([float(x) for x in g.get("pos", "0 0 0").split()]) - R[:, k] * sd * cut / 2
                g.set("size", _g(size))
                g.set("pos", _g(pos))
            else:
                import trimesh
                ma = meshes[g.get("mesh") or key]
                f = Path(ma.get("file"))
                sc = np.array([float(x) for x in (ma.get("scale") or "1 1 1").split()])
                tm = trimesh.load(f, process=False, force="mesh")
                V = np.asarray(tm.vertices, float) * sc
                lo, hi = V[:, k].min(), V[:, k].max()
                L = hi - lo
                cut = min(row["cut_m"], 0.5 * L)
                if sd > 0:
                    V[:, k] = lo + (V[:, k] - lo) * (L - cut) / L
                else:
                    V[:, k] = hi - (hi - V[:, k]) * (L - cut) / L
                nf = scene_xml.parent / "meshes" / f"{f.stem.split('__clear')[0]}__clear{rnd}.obj"
                nf.parent.mkdir(parents=True, exist_ok=True)
                trimesh.Trimesh(V / sc, np.asarray(tm.faces), process=False).export(nf)
                ma.set("file", str(nf.resolve()))
            done[(key, k, sd)] = done.get((key, k, sd), 0.0) + float(cut)
            rep["trimmed"].append({"moving_geom": key, "axis": row["axis"], "side": "+" if sd > 0 else "-", "cut_m": round(float(cut), 4),
                                   "against": sorted(row["against"]), "round": rnd + 1})
        tree.write(scene_xml)
    return rep


SETTLED_KEY = "settled"


def _flex_verts(scene_xml) -> dict:
    """{object id: flex vertices} from the written XML (before program.finish the file does not compile yet: program
    meshes are added there): flexcomp type grid = product of "count", type direct = points / 3 (other types: not
    counted, listed under "?")."""
    out = {}
    for fc in ET.parse(scene_xml).getroot().iter("flexcomp"):
        oid = (fc.get("name") or "").split("/", 1)[0]
        typ = fc.get("type", "grid")
        if typ == "grid":
            n = math.prod(int(float(x)) for x in (fc.get("count") or "1 1 1").split())
        elif typ == "direct" and fc.get("point"):
            n = len(fc.get("point").split()) // 3
        else:
            oid, n = "?", 0
        out[oid] = out.get(oid, 0) + int(n)
    return out


VOLUME_NODES = {"trilinear": 8, "quadratic": 27}   # an interpolated soft volume costs its nodes, not its vertices


def _flex_cost(scene_xml) -> dict:
    """What each soft part costs the settle.
    An interpolated volume (dim 3, dof trilinear / quadratic) moves by its 8 / 27 nodes - its vertices are cheap - so
    it counts as its nodes; a cloth (dim 2) or a full-dof volume counts its vertices (each a body with 3 dofs). Per
    sheet (dim 2) also its fold floor = vertices of its size at CLOTH_FOLD_SPACING_M (or its own count when smaller).
    -> {object id: {"cost", "vertex_cost", "sheets": [{"name", "verts", "fold_floor"}]}}."""
    out = {}
    for fc in ET.parse(scene_xml).getroot().iter("flexcomp"):
        oid = (fc.get("name") or "").split("/", 1)[0]
        typ, dim = fc.get("type", "grid"), int(fc.get("dim") or 2)
        pts = None
        if typ == "grid":
            cnt = [int(float(x)) for x in (fc.get("count") or "1 1 1").split()]
            sp = [float(x) for x in (fc.get("spacing") or "0.02 0.02 0.02").split()]
            n = math.prod(cnt)
            ext = sorted(((c - 1) * s_ for c, s_ in zip(cnt, sp + sp[-1:] * 3)), reverse=True)
        elif typ == "direct" and fc.get("point"):
            vals = [float(x) for x in fc.get("point").split()]
            n = len(vals) // 3
            pts = [vals[i::3] for i in range(3)]
            ext = sorted((max(c) - min(c) for c in pts), reverse=True)
        else:
            oid, n, ext = "?", 0, [0.0, 0.0, 0.0]
        row = out.setdefault(oid, {"cost": 0, "vertex_cost": 0, "sheets": []})
        dof = fc.get("dof") or "full"
        if dim == 3 and dof in VOLUME_NODES:
            row["cost"] += VOLUME_NODES[dof]
            continue
        row["cost"] += int(n)
        row["vertex_cost"] += int(n)
        if dim == 2:
            fold = math.prod(max(2, int(round(e / CLOTH_FOLD_SPACING_M)) + 1) for e in ext[:2])
            row["sheets"].append({"name": fc.get("name"), "verts": int(n), "fold_floor": int(min(n, fold))})
    return out


CLOTH_FOLD_SPACING_M = 0.10   # a cloth is never coarsened by the room cap past this spacing (= the default
                              # cloth spacing, candidates.DETAIL "mid"): a fold over a table / bed edge needs vertices at
                              # about this pitch


def _program_flex_cap(objs, scene_xml, state) -> dict:
    """Room soft-vertex cap for soft parts a builder PROGRAM draws
    (_apply_detail_budget caps only library fragments with a "spacing" argument, a program gets only its own rank's
    cap, so a room of many programs could pass FLEX_VERTS_ROOM_MAX). When the written room exceeds FLEX_VERTS_ROOM_MAX, the per-object cap (budget "flex_verts_max", the one
    kit.library applies to the grids a program asks for) of program objects is shrunk from the LAST place of the cap
    order upwards, never below FLEX_VERTS_MIN (= candidates.flex_grids' room rule); the caller writes the scene again.
    The caller runs _volume_dof first (else trilinear volumes count by their vertices and the cloths are cut far too
    coarse); the room total is _flex_cost (a trilinear volume = its 8 nodes); only objects with vertex cost
    (cloth, full-dof volumes) are capped, and a sheet never below its fold floor (CLOTH_FOLD_SPACING_M).
    -> {"room_max", "before": {id: verts}, "cost": {id: cost}, "total", "caps": {id: new cap}, "rewrite": bool}."""
    from harness.kinds import candidates as K
    before = _flex_verts(scene_xml)
    cost = _flex_cost(scene_xml)
    total = sum(r["cost"] for r in cost.values())
    rep = {"room_max": K.FLEX_VERTS_ROOM_MAX, "before": before, "cost": {k: r["cost"] for k, r in cost.items()}, "total": total,
           "total_vertices": sum(before.values()), "caps": {}, "rewrite": False,
           "rule": f"trilinear volume = 8 nodes; cloth never past {CLOTH_FOLD_SPACING_M} m spacing"}
    over = total - K.FLEX_VERTS_ROOM_MAX
    if over <= 0:
        return rep
    prog = _program().PART_NAME
    frags = {f["id"]: f for f in objs if f.get("part") == prog and cost.get(f["id"], {}).get("vertex_cost")}
    order = [r["id"] for r in K.cap_order(state)]
    for oid in reversed(order + sorted(set(frags) - set(order))):
        if over <= 0:
            break
        if oid not in frags:
            continue
        n = cost[oid]["vertex_cost"]
        floor = max([K.FLEX_VERTS_MIN] + [sh["fold_floor"] for sh in cost[oid]["sheets"]])
        cap = max(floor, n - over)
        if cap >= n:
            continue
        b = dict((frags[oid].get("args") or {}).get("budget") or {})
        rep.setdefault("caps_from", {})[oid] = b.get("flex_verts_max")
        b["flex_verts_max"] = min(int(b.get("flex_verts_max") or 10 ** 9), int(cap))
        frags[oid]["args"] = dict(frags[oid].get("args") or {}, budget=b)
        rep["caps"][oid] = int(cap)
        over -= n - cap
    rep["rewrite"] = bool(rep["caps"])
    return rep


PLACEMENT_FILE = "placement.json"   # = s3 api.PLACEMENT_FILE (<room>/evidence/tests/_room/), written by S3 resolve_placement


def apply_placement(scene_xml, room_dir, state: dict) -> dict:
    """The pre-settle placement resolution of P3 (S3 resolve_placement: deep rigid overlaps between objects, e.g. a
    nightstand standing 11 cm inside a bed frame, push things away in the settle) moved some objects' bodies by a few cm; THIS builder applies those moves to every build of the room so the settled
    and the delivered scene are the same: <room>/evidence/tests/_room/placement.json {"moves": {id: {"move_m": [dx, dy,
    dz], "pose_at": [x, y, z]}}}. A move is applied only while the object's state pose translation is still pose_at
    (a re-measured / reworked object starts from its new pose; its old move is listed as stale). Applied = the object's
    top body pos (fixed or free: a free body's start) + the points of its soft parts drawn at world level; shapes,
    sizes, joints unchanged. Readers: every later stage of this build (clearance, joint hold, keyframe; P3 settle).
    -> {"applied": {id: move}, "stale": [ids], "file": path or None}."""
    f = Path(room_dir) / "evidence" / "tests" / "_room" / PLACEMENT_FILE
    if not f.is_file():
        return {"applied": {}, "stale": [], "file": None}
    doc = json.loads(f.read_text())
    pose = {o["id"]: [float(o["pose"][i][3]) for i in range(3)] for o in state.get("objects", []) if o.get("pose")}
    use, stale = {}, []
    for oid, row in sorted((doc.get("moves") or {}).items()):
        at = row.get("pose_at")
        if oid not in pose or at is None or max(abs(a - b) for a, b in zip(pose[oid], at)) > 1e-6:
            stale.append(oid)
            continue
        use[oid] = [float(x) for x in row["move_m"]]
    if not use:
        return {"applied": {}, "stale": stale, "file": str(f)}
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    wb = root.find("worldbody")
    done = {}
    for el in list(wb):
        name = el.get("name") or ""
        oid = name.split("/", 1)[0]
        if oid not in use:
            continue
        dv = use[oid]
        if el.tag == "body" and name == oid:
            p0 = [float(x) for x in (el.get("pos") or "0 0 0").split()]
            el.set("pos", _g([a + b for a, b in zip(p0, dv)]))
            done[oid] = dv
        elif el.tag == "flexcomp" and el.get("point"):
            v = [float(x) for x in el.get("point").split()]
            el.set("point", " ".join(f"{x + dv[i % 3]:.6g}" for i, x in enumerate(v)))
        elif el.tag == "flexcomp" and el.get("pos"):
            p0 = [float(x) for x in el.get("pos").split()]
            el.set("pos", _g([a + b for a, b in zip(p0, dv)]))
    tree.write(scene_xml)
    return {"applied": {k: [round(x, 5) for x in v] for k, v in done.items()}, "stale": stale, "file": str(f)}


HOLD_MU = 0.05      # [arbitrary] a hinge holds a torque of HOLD_MU x its part's weight x lever (a slide: HOLD_MU_SLIDE x weight)
HOLD_MU_SLIDE = 0.1 # [arbitrary] dry runner friction of a drawer slide
HOLD_T_S = 0.5      # [arbitrary] time constant of the joint damping of a SLIDE (a drawer loses its speed in ~ this time)
HOLD_PUSH_RADPS = 2.0  # [arbitrary] a hinged leaf pushed at this speed (a settle transient, a nudge) ...
HOLD_STOP_RAD = 0.3    # ... stops within this angle: damping = (I + armature) x HOLD_PUSH_RADPS / HOLD_STOP_RAD
                       # (a damped leaf started at w0 turns w0 I_eff / b; = a soft-close / friction cabinet hinge)
HOLD_GRAV = 1.2     # [arbitrary] a hinge with a horizontal axis holds 1.2 x its part's weight torque
HOLD_ARMATURE = 0.5 # [arbitrary] rotor inertia added to a hinge = this x its own moment (a light wheel under a heavy body stays stable)
HOLD_IMP = "0.999 0.9999 0.001 0.5 2"   # solimpfriction of a held joint (dmin 0.999 instead of MuJoCo's 0.9)
HOLD_REF_STEPS = 2  # solreffriction time constant = this x the model timestep (MuJoCo's smallest stable value)


def _joint_hold(scene_xml) -> dict:
    """Doors / drawers stay where they are left and free-rolling wheels stop. (A spring-less vertical hinge has no
    holding torque: a 4-15 mm overlap in the closed pose is enough to push a door wide open in the settle; caster
    wheels / swivels with armature 0 spin for ever.) Every hinge / slide joint WITHOUT a spring (stiffness > 0 = an S6 sprung joint, kept as it is) gets at least,
    from its moving subtree (mass m; hinge: moment of inertia I about the axis, centre of mass at lever d from the
    axis, radius of gyration k = sqrt(I / m)):
      hinge: frictionloss = (HOLD_MU + HOLD_GRAV h) m g max(d, k) (h = horizontal share of the axis: a tilt / flap
             holds its own weight), damping = (1 + HOLD_ARMATURE) I x HOLD_PUSH_RADPS / HOLD_STOP_RAD,
             armature = HOLD_ARMATURE x I;
      slide: frictionloss = HOLD_MU_SLIDE m g, damping = 2 m / HOLD_T_S.
    MuJoCo's dry friction is a SOFT constraint - with the
    default solreffriction 0.02 / solimpfriction dmin 0.9 a joint under a constant load below its frictionloss creeps
    (a display tilt that holds 1.25 x its weight torque still sags at 1.5 deg/s). A held joint therefore also
    gets solimpfriction HOLD_IMP and solreffriction (HOLD_REF_STEPS x timestep, 1) (then 0.016 deg in 6 s), unless the
    builder wrote them. A value the builder wrote that is larger stays. A hand (or the S3 articulation drive) still
    moves the part.
    -> {"set": {joint: {frictionloss, damping, armature, solimpfriction, solreffriction}}, "kept": [sprung joints], "rule"}."""
    import mujoco
    import numpy as np
    scene_xml = Path(scene_xml)
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tree = ET.parse(scene_xml)
    els = {e.get("name"): e for e in tree.getroot().iter("joint") if e.get("name")}
    kids = {}
    for b in range(1, m.nbody):
        kids.setdefault(int(m.body_parentid[b]), []).append(b)
    out, kept, g = {}, [], 9.81
    for j in range(m.njnt):
        jt = int(m.jnt_type[j])
        if jt not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        name = m.joint(j).name
        el = els.get(name)
        if el is None:
            continue
        if float(m.jnt_stiffness[j]) > 0:
            kept.append(name)
            continue
        b = int(m.jnt_bodyid[j])
        sub, st = [b], [b]
        while st:
            for c in kids.get(st.pop(), []):
                sub.append(c)
                st.append(c)
        mass = float(m.body_subtreemass[b])
        dof = int(m.jnt_dofadr[j])
        if jt == int(mujoco.mjtJoint.mjJNT_HINGE):
            ax = np.asarray(d.xaxis[j], float)
            anc = np.asarray(d.xanchor[j], float)
            inertia = 0.0
            for c in sub:
                R = np.asarray(d.ximat[c], float).reshape(3, 3)
                r = np.asarray(d.xipos[c], float) - anc
                inertia += float(ax @ (R @ np.diag(m.body_inertia[c]) @ R.T) @ ax) + float(m.body_mass[c]) * float(np.linalg.norm(r - (r @ ax) * ax)) ** 2
            rc = np.asarray(d.subtree_com[b], float) - anc
            lever = max(float(np.linalg.norm(rc - (rc @ ax) * ax)), math.sqrt(inertia / mass) if mass > 0 else 0.0)
            # a hinge whose axis is not vertical carries its part's weight (a display tilt, a flap): it holds that torque
            # (HOLD_GRAV x m g d x horizontal share of the axis), as a real friction hinge does
            hshare = float(np.hypot(ax[0], ax[1]))
            # the damping comes
            # from the leaf's own inertia so that a push of HOLD_PUSH_RADPS stops within HOLD_STOP_RAD (I_eff = I + armature)
            ieff = (1.0 + HOLD_ARMATURE) * inertia
            want = {"frictionloss": (HOLD_MU + HOLD_GRAV * hshare) * mass * g * lever, "damping": ieff * HOLD_PUSH_RADPS / HOLD_STOP_RAD,
                    "armature": HOLD_ARMATURE * inertia}
        else:
            want = {"frictionloss": HOLD_MU_SLIDE * mass * g, "damping": 2.0 * mass / HOLD_T_S}
        have = {"frictionloss": float(m.dof_frictionloss[dof]), "damping": float(m.dof_damping[dof]), "armature": float(m.dof_armature[dof])}
        row = {}
        for k, v in want.items():
            if v > have[k]:
                el.set(k, f"{v:.4g}")
                row[k] = round(v, 6)
        if float(el.get("frictionloss") or 0) > 0:                  # the friction holds (no creep)
            for k, v in (("solimpfriction", HOLD_IMP), ("solreffriction", f"{HOLD_REF_STEPS * float(m.opt.timestep):.4g} 1")):
                if el.get(k) is None:
                    el.set(k, v)
                    row[k] = v
        if row:
            out[name] = row
    if out:
        tree.write(scene_xml)
    return {"set": out, "kept": sorted(kept), "rule": f"hinge frictionloss ({HOLD_MU} + {HOLD_GRAV} h) m g max(d, k), damping (1 + {HOLD_ARMATURE}) I x {HOLD_PUSH_RADPS} / {HOLD_STOP_RAD}, armature {HOLD_ARMATURE} I; "
                                                      f"slide frictionloss {HOLD_MU_SLIDE} m g, damping 2 m / {HOLD_T_S}; a larger own value stays; "
                                                      f"friction solimp {HOLD_IMP}, solref {HOLD_REF_STEPS} x timestep"}


VOLUME_DOF = "trilinear"   # measured on a pillow: dof full
                           # keeps 36 inverted tetra after an 11 cm press (pillow does not come back); trilinear 0, dent 1.4 mm


def _volume_dof(scene_xml) -> dict:
    """Soft VOLUMES (flexcomp dim 3) of the scene get dof=VOLUME_DOF. The writer
    (twin/parts/writer.py) writes no dof attribute, so the one S2 builder sets it here on the written
    file, before the clearance rule and the settled keyframe read it (the keyframe's qpos length depends on it).
    Cloth (dim 2) keeps its vertex dofs. A flexcomp that already names a dof keeps it.
    Readers: MuJoCo compile of every later stage (P3 settle, S3 _soft_start_clear moves node bodies of such a flex).
    -> {"dof", "set": [flexcomp names]}."""
    tree = ET.parse(scene_xml)
    done = []
    for fc in tree.getroot().iter("flexcomp"):
        if fc.get("dim") == "3" and not fc.get("dof"):
            fc.set("dof", VOLUME_DOF)
            done.append(fc.get("name"))
    if done:
        tree.write(scene_xml)
    return {"dof": VOLUME_DOF, "set": sorted(done)}


SOFT_ATTACH_GAP_M = 0.001   # [arbitrary] a soft volume lifted out of its own frame ends this far outside it
SOFT_OWN_BIT = 1 << 30      # contype of an object's colliders that hold its own attached soft part
SOFT_ATTACH_UP = 0.7        # [arbitrary] a contact whose out-normal points up at least this much is a collider UNDER the part


def _soft_attach(scene_xml) -> dict:
    """Soft parts of an object belong to that object. (A seat cushion written at world level is a
    loose body: it tilts and slides in the settle, and a pulled chair leaves its cushion behind.) For every interpolated soft VOLUME
    (flexcomp dim 3, dof trilinear / quadratic, written at world level) of an object that has rigid colliders touching
    or holding it (MuJoCo's own flex-geom contacts within the flex margin, at the built pose):
      - support = the object's body with colliders UNDER it (contact out-normal up >= SOFT_ATTACH_UP), else the body
        with the most contacts;
      - start outside the frame: lifted (up) by the deepest overlap with a collider under it + SOFT_ATTACH_GAP_M; the
        shape is not changed; overlaps with side rails / arms / a back (not cleared by a lift) are listed;
      - its own frame does not push it: the object's colliders touching it at the built pose do not collide with it
        (contype / conaffinity bits, SOFT_OWN_BIT; every other pair as before) - an arm or a seat shell drawn 1-4 cm
        into the cushion (convex collider hulls) would otherwise squeeze a pinned part until it explodes;
      - the flexcomp moves INTO the support body (points in its frame), and its BOTTOM node face (body-frame axis
        closest to world down) is pinned to it: those nodes move with the frame, the others are free (a press dents
        it, it springs back; a pulled chair takes its cushion; it cannot slide or tip off its frame).
    Cloth (dim 2) stays free (laid on, not attached: a tablecloth is dragged off its table). A soft part of an object
    with no rigid collider touching it (a mattress, a pillow: own objects) stays as it is.
    Readers: MuJoCo compile of every later stage (P3 settle, keyframe, delivered scene), S3 _soft_start_clear (own frame).
    -> {"attached": {flex: {"body", "pinned_nodes", "lift_m", "contacts"}}, "free": {flex: why}}."""
    import mujoco
    import numpy as np
    scene_xml = Path(scene_xml)
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    wb = root.find("worldbody")
    fcs = [e for e in list(wb) if e.tag == "flexcomp" and e.get("dim") == "3" and (e.get("dof") or "full") in VOLUME_NODES and e.get("point")]
    out = {"attached": {}, "free": {}}
    if not fcs:
        return out
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bodies = {e.get("name"): e for e in root.iter("body") if e.get("name")}

    def top(b):
        n = m.body(int(b)).name or ""
        return n.split("/", 1)[0] if b else "world"
    touch, placed = {}, {}
    for fc in fcs:
        name = fc.get("name")
        oid = name.split("/", 1)[0]
        f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
        if f < 0:
            continue
        per = {}
        for i in range(d.ncon):
            c = d.contact[i]
            fa, fb = int(c.flex[0]), int(c.flex[1])
            if f not in (fa, fb) or (fa >= 0 and fb >= 0):
                continue
            s_ = 0 if fa == f else 1
            g = int(c.geom[1 - s_])
            if g < 0 or top(m.geom_bodyid[g]) != oid:
                continue
            nout = np.asarray(c.frame[:3], float) * (-1.0 if s_ == 0 else 1.0)    # out of the rigid geom
            per.setdefault(int(m.geom_bodyid[g]), []).append((max(0.0, -float(c.dist)), nout))
            touch.setdefault(name, set()).add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g))
        if not per:
            out["free"][name] = "no collider of its own object touches it (own object / laid on)"
            continue
        below = {k: [r for r in v if r[1][2] >= SOFT_ATTACH_UP] for k, v in per.items()}
        b = max(per, key=lambda k: (len(below[k]), len(per[k])))    # the body under it, else the one holding it most
        rows = per[b]
        # start outside the frame: lifted (up only, against gravity) by the deepest overlap with a collider under it; a
        # side rail / arm / back that squeezes it is not cleared by a lift (listed: a drawing error of the program)
        lift = max([dep for k in per for dep, n in below[k]] + [0.0])
        lift = lift + SOFT_ATTACH_GAP_M if lift > 0 else 0.0
        u = np.array([0.0, 0.0, 1.0])
        side_left = {m.body(k).name: round(max(dep for dep, n in v if n[2] < SOFT_ATTACH_UP), 4) for k, v in per.items()
                     if any(n[2] < SOFT_ATTACH_UP and dep > 0 for dep, n in v)}
        P = np.array([float(x) for x in fc.get("point").split()], float).reshape(-1, 3) + u * lift
        R = np.asarray(d.xmat[b], float).reshape(3, 3)
        L = (P - np.asarray(d.xpos[b], float)) @ R            # body frame
        # the node box is the points' bounding box in the body frame (MuJoCo trilinear nodes); the pinned face = its
        # BOTTOM (the body-frame axis closest to world down): a soft part rests on its frame under gravity
        dl = R.T @ np.array([0.0, 0.0, -1.0])
        ax = int(np.argmax(np.abs(dl)))
        side = 1 if dl[ax] > 0 else 0
        nn = VOLUME_NODES[fc.get("dof")]
        per_ax = round(nn ** (1 / 3))                          # 2 (trilinear) / 3 (quadratic) nodes per axis
        pins = []
        for k in range(nn):
            idx = [(k // (per_ax * per_ax)) % per_ax, (k // per_ax) % per_ax, k % per_ax]   # node k = (i, j, l), x slowest
            if idx[ax] == (per_ax - 1 if side else 0):
                pins.append(k)
        bel = bodies.get(m.body(b).name)
        if bel is None:
            out["free"][name] = f"support body {m.body(b).name} not in the file"
            continue
        wb.remove(fc)
        fc.set("point", " ".join(f"{x:.6g}" for x in L.ravel()))
        for e in list(fc.findall("pin")):
            fc.remove(e)
        ET.SubElement(fc, "pin", id=" ".join(str(k) for k in pins))
        bel.append(fc)
        placed[name] = fc
        out["attached"][name] = {"body": m.body(b).name, "pinned_nodes": pins, "face": f"{'xyz'[ax]}{'+' if side else '-'}",
                                 "lift_m": round(lift, 4), "contacts": len(rows), "side_overlap_left_m": side_left}
    # its own frame does not push it: the object's colliders that touch the attached part at the built pose do not
    # collide with THAT part (MuJoCo bit masks: part k contype = bit k, conaffinity = 1 + the other attached parts' bits;
    # a touching geom contype = SOFT_OWN_BIT, conaffinity = its own + SOFT_OWN_BIT + the bits of the attached parts it
    # does not touch) - every other pair (other objects, the floor, other soft parts, a robot's default geoms) is as before
    names = sorted(placed)[:28]
    bit = {n: 1 << (i + 1) for i, n in enumerate(names)}
    allb = sum(bit.values())
    for n in names:
        ce = placed[n].find("contact")
        if ce is None:
            ce = ET.SubElement(placed[n], "contact")
        ce.set("contype", str(bit[n]))
        ce.set("conaffinity", str(1 | (allb & ~bit[n])))
    own = {}
    for n in names:
        for gname in touch.get(n, ()):
            own.setdefault(gname, set()).add(n)
    for ge in root.iter("geom"):
        hit = own.get(ge.get("name"))
        if not hit:
            continue
        if int(ge.get("contype", "1")) == 0 and int(ge.get("conaffinity", "1")) == 0:
            continue
        ca = int(ge.get("conaffinity", "1"))
        ge.set("contype", str(SOFT_OWN_BIT))
        ge.set("conaffinity", str((ca | 1 | SOFT_OWN_BIT | allb) & ~sum(bit[x] for x in hit)))
        for x in hit:
            out["attached"][x].setdefault("own_colliders_not_colliding", []).append(ge.get("name"))
    if out["attached"]:
        tree.write(scene_xml)
    return out


KEY_BUILT_TOL = (0.02, 0.005)   # [arbitrary] (hinge rad, slide m): a joint the settle moved less goes back to built in the key


def _settled_keyframe(scene_xml, state: dict, room_dir) -> dict:
    """The delivered scene.xml carries its settled state; without it whoever loads the file starts from the builder pose,
    with soft parts inside rigid ones and pillows falling. Writes into the file: <custom> text "mujoco_build"
    (the MuJoCo version of this build) and, when state.settled.on_version is this room version and P3's
    settled_qpos.v<version>.npy fits the model, <keyframe><key name="settled" qpos=.../> plus <custom> text
    "mujoco_settled" (the version that settled it). Reader: load_delivered() (version check + reset to the key) and
    S3 articulation() without a qpos. -> {"written", "why", "mujoco_build", "mujoco_settled"}."""
    import mujoco
    import numpy as np
    v = state["room"]["version"]
    st = state.get("settled") or {}
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    cus = root.find("custom")
    if cus is None:
        cus = ET.SubElement(root, "custom")
    ET.SubElement(cus, "text", name="mujoco_build", data=mujoco.__version__)
    out = {"written": False, "why": None, "mujoco_build": mujoco.__version__, "mujoco_settled": st.get("mujoco_version")}
    f = Path(room_dir) / "evidence" / "tests" / "_room" / f"settled_qpos.v{v}.npy"
    if st.get("on_version") != v:
        out["why"] = f"room v{v} not settled (settled.on_version {st.get('on_version')})"
    elif not f.is_file():
        out["why"] = f"no {f.name} (P3 writes it after its last pass)"
    else:
        q = np.load(f)
        tree.write(scene_xml)
        nq = mujoco.MjModel.from_xml_path(str(scene_xml)).nq
        if len(q) != nq:
            out["why"] = f"{f.name} has {len(q)} values, the model {nq}"
        else:
            # doors / drawers of the delivered start pose are at their BUILT value (the builder drew them as
            # the photos show them, closed unless the photo shows them open), not where the settle left them.
            # A joint that does not hold its built value (a tilt that sags, a door that overlaps the wall) would move again
            # right after the start, so only a joint the settle left within
            # KEY_BUILT_TOL of its built value goes back to it; a joint the settle moved further keeps its settled value
            # (the state that holds) and is listed in joints_kept_settled (the settle's joint_drift facts name the cause).
            mm = mujoco.MjModel.from_xml_path(str(scene_xml))
            reset, kept = {}, {}
            fb = {int(b) for b in mm.flex_vertbodyid if int(b) > 0} | {int(b) for b in mm.flex_nodebodyid if int(b) > 0}
            for j in range(mm.njnt):                     # flex vertex / node bodies keep their settled place
                jt = int(mm.jnt_type[j])
                if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) and int(mm.jnt_bodyid[j]) not in fb:
                    a = int(mm.jnt_qposadr[j])
                    dq = float(q[a]) - float(mm.qpos0[a])
                    if abs(dq) <= 1e-6:
                        continue
                    if abs(dq) > KEY_BUILT_TOL[jt == int(mujoco.mjtJoint.mjJNT_SLIDE)]:
                        kept[mm.joint(j).name] = round(dq, 4)
                        continue
                    reset[mm.joint(j).name] = round(dq, 4)
                    q[a] = mm.qpos0[a]
            out["joints_reset_to_built"] = reset
            out["joints_kept_settled"] = kept
            ET.SubElement(cus, "text", name="mujoco_settled", data=str(st.get("mujoco_version") or "unknown"))
            kf = root.find("keyframe")
            if kf is None:
                kf = ET.SubElement(root, "keyframe")
            ET.SubElement(kf, "key", name=SETTLED_KEY, qpos=" ".join(f"{x:.9g}" for x in q))
            out.update(written=True, why=f"settled pose of {f.name}", nq=int(nq))
    tree.write(scene_xml)
    return out


def load_delivered(scene_xml, allow_other_build: bool = False):
    """Load a delivered scene the way it was made: refuses when this MuJoCo is not the build that settled
    it (custom text mujoco_settled, else mujoco_build) unless allow_other_build (another version finds
    other contacts: a 4.0.1 room loaded in 3.15.0 had 526 of 1961 contacts and a blanket inside the mattress), then resets to the "settled" key when
    the file has one. -> (model, data, {"key": bool, "made_with", "running"})."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene_xml))

    def text(name):
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, name)
        if i < 0:
            return None
        a, n = int(m.text_adr[i]), int(m.text_size[i])
        return bytes(m.text_data[a:a + n]).split(b"\0", 1)[0].decode()
    made = text("mujoco_settled") or text("mujoco_build")
    if made and made != "unknown" and made != mujoco.__version__ and not allow_other_build:
        raise RuntimeError(f"{scene_xml}: made with MuJoCo {made}, this python runs {mujoco.__version__} (contacts differ; "
                           f"soft objects pass through) - use the build's python or allow_other_build=True")
    d = mujoco.MjData(m)
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, SETTLED_KEY)
    if k >= 0:
        mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d)
    return m, d, {"key": k >= 0, "made_with": made, "running": mujoco.__version__}


def _obb_corners(m, d, g):
    """8 world corners of geom g's compiled bounding box (geom_aabb in the geom frame)."""
    import numpy as np
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    R = d.geom_xmat[g].reshape(3, 3)
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return d.geom_xpos[g] + (c + s * h) @ R.T


def _qmat(q):
    import numpy as np
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


EXPO_W = 320              # [arbitrary] render width of the exposure fit (statistics only)
EXPO_SCALE = 0.25         # lamps-only render at this fraction of the lamps (no clipping), scaled back: the classic renderer is linear in light


def _expo_cams(level):
    """Scan cameras (K, c2w_cv: x right, y down, z forward) of the level frames -> MuJoCo free-camera pos / forward / up /
    frustum at EXPO_W (same conversion as orchestrate/views._cv_cam)."""
    import numpy as np
    doc = json.loads(Path(level["cameras_json"]).read_text())
    want = {str(int(float(f))) for f in level["frames"]}
    out = []
    for c in doc["cameras"]:
        if str(int(c["frame"])) not in want:
            continue
        K, T = np.array(c["K"], float), np.array(c["c2w_cv"], float)
        w0, h0 = float(c.get("width", 2 * K[0, 2])), float(c.get("height", 2 * K[1, 2]))
        W, H = EXPO_W, max(16, int(round(EXPO_W * h0 / w0)))
        sc = W / w0
        fx, fy, cx, cy = K[0, 0] * sc, K[1, 1] * sc, K[0, 2] * sc, K[1, 2] * sc
        near = 0.01
        l_, r_, t_, b_ = -cx / fx * near, (W - cx) / fx * near, cy / fy * near, -(H - cy) / fy * near
        out.append((W, H, T[:3, 3], T[:3, 2], -T[:3, 1], ((l_ + r_) / 2, (r_ - l_) / 2, b_, t_), near))
    return out


def mjcf_image_stats(scene_xml, level, lamp_gain: float = 1.0, ambient: float | None = None) -> dict:
    """Display-luminance statistics (same as build_blend.photo_stats) of the classic MuJoCo render of scene_xml at the level
    frames (settled key when present) - lamps x lamp_gain, headlight ambient = ambient (None: the file's). Also the
    share of pixels >= 0.98 (blown). -> {"mean", "p5", "p50", "p95", "std", "blown"} or {"error"}."""
    import mujoco
    import numpy as np
    try:
        lum = _expo_render(scene_xml, level, lamp_gain, ambient)
    except Exception as e:  # noqa: BLE001 - no GL here: said so
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    v = np.concatenate([x.ravel() for x in lum])
    return {"mean": round(float(v.mean()), 4), "p5": round(float(np.percentile(v, 5)), 4), "p50": round(float(np.median(v)), 4),
            "p95": round(float(np.percentile(v, 95)), 4), "std": round(float(v.std()), 4), "blown": round(float((v >= 0.98).mean()), 4)}


def _expo_render(scene_xml, level, lamp_gain=1.0, ambient=None, raw=False):
    import mujoco
    import numpy as np
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, SETTLED_KEY)
    if k >= 0:
        mujoco.mj_resetDataKeyframe(m, d, k)
    mujoco.mj_forward(m, d)
    m.light_diffuse[:] *= lamp_gain
    m.light_specular[:] *= lamp_gain
    if ambient is not None:
        m.vis.headlight.ambient[:] = ambient
    cams = _expo_cams(level)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), max(c[0] for c in cams))
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), max(c[1] for c in cams))
    out = []
    for W, H, pos, fw, up, fr, near in cams:
        r = mujoco.Renderer(m, H, W)
        r.update_scene(d)
        for c in r.scene.camera:
            c.pos[:] = pos
            c.forward[:] = fw
            c.up[:] = up
            c.frustum_center, c.frustum_width, c.frustum_bottom, c.frustum_top = fr
            c.frustum_near, c.frustum_far = near, 100.0
            c.orthographic = 0
        img = r.render().astype(float) / 255.0
        r.close()
        out.append(img if raw else img[..., :3] @ np.array([0.2126, 0.7152, 0.0722]))
    return out


EXPO_Q = (5, 25, 50, 75, 95)   # the luminance quantiles matched (black level p5 .. highlights p95 = contrast)


def _expo_fit(Dv, Av, ph):
    """Grid search of one lamp gain g and one ambient a: render = clip(g D + a A) (display rgb, linear in light below the
    clip); error = |mean - photo mean| + sum over EXPO_Q of |quantile - photo quantile| (the photo statistics have
    them; an older LOOK file with only p5 / p50 / p95 uses those) + the share of blown pixels (>= 0.98) above the
    photo's (2 % when the photo's is unknown). -> (g, a, error)."""
    import numpy as np
    w = np.array([0.2126, 0.7152, 0.0722])
    qs = [q for q in EXPO_Q if f"p{q}" in ph]
    blown_ok = float(ph.get("blown", 0.02))
    best = None
    for g in np.geomspace(0.05, 8.0, 60):
        for a in np.linspace(0.0, 1.2, 49):
            v = np.clip(g * Dv + a * Av, 0.0, 1.0) @ w
            qv = np.percentile(v, qs) if qs else []
            e = abs(float(v.mean()) - ph["mean"]) + sum(abs(float(x) - ph[f"p{q}"]) for x, q in zip(qv, qs))
            e += max(0.0, float((v >= 0.98).mean()) - blown_ok)
            if best is None or e < best[0]:
                best = (e, float(g), float(a))
    return best[1], best[2], best[0]


def _mjcf_exposure(scene_xml, level) -> dict:
    """MuJoCo exposure from the photos (else the floor can be blown white):
    the classic renderer has no exposure knob - the picture is (lamps + headlight ambient) x colour. ONE lamp gain g and
    ONE ambient a for the whole room (never per frame) are fitted so that the render's display-luminance statistics at
    the level frames match the photos' (build_blend.photo_stats: mean, quantiles p5 (black level) .. p95, blown share):
    two renders (lamps only at EXPO_SCALE, ambient only) - the renderer is linear in light below clipping - and a grid
    search (_expo_fit) with the clip at 1 applied. Written: every light's diffuse / specular x g,
    headlight ambient = a. No level (no photos) -> nothing changed, said so. -> record (before / after / photo stats)."""
    import numpy as np
    if not level or not level.get("photo") or not level.get("cameras_json"):
        return {"fitted": False, "why": "no level frames / photo statistics in the LOOK file"}
    try:
        D = _expo_render(scene_xml, level, EXPO_SCALE, 0.0, raw=True)
        A = _expo_render(scene_xml, level, 0.0, 1.0, raw=True)
    except Exception as e:  # noqa: BLE001
        return {"fitted": False, "why": f"render failed: {type(e).__name__}: {str(e)[:200]}"}
    w = np.array([0.2126, 0.7152, 0.0722])
    Dv = np.concatenate([x[..., :3].reshape(-1, 3) for x in D]) / EXPO_SCALE
    Av = np.concatenate([x[..., :3].reshape(-1, 3) for x in A])
    sub = np.arange(0, len(Dv), max(1, len(Dv) // 60000))
    Dv, Av = Dv[sub], Av[sub]
    g, a, err = _expo_fit(Dv, Av, level["photo"])
    before = mjcf_image_stats(scene_xml, level)
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    for li in root.iter("light"):
        for key in ("diffuse", "specular"):
            if li.get(key):
                li.set(key, _g([float(x) * g for x in li.get(key).split()]))
    vis = root.find("visual")
    hl = vis.find("headlight") if vis is not None else None
    if hl is None:
        vis = vis if vis is not None else ET.SubElement(root, "visual")
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", _g([a, a, a]))
    tree.write(scene_xml)
    after = mjcf_image_stats(scene_xml, level)
    return {"fitted": True, "lamp_gain": round(g, 4), "ambient": round(a, 4), "fit_error": round(err, 4), "photo": level["photo"],
            "render_before": before, "render_after": after,
            "rule": f"one lamp gain + one ambient for the room: display-luminance mean + quantiles {EXPO_Q} + blown share matched to the photos' at the level frames"}


def _source_fixtures(room_dir):
    """Rows of <room>/source/fixtures.json (run.write_shell, from the photos); [] without the file."""
    f = Path(room_dir) / "source" / "fixtures.json"
    return json.loads(f.read_text()) if f.is_file() else []


def apply_blend_look(room_dir, look_file, pbr_tiles=None) -> dict:
    """After the P4 Blender render of a version, its MJCF takes the SAME
    colours (P4 fit where it saw the object, material class colour; the colour of record elsewhere), a finish from the
    Blender look (program.mjcf_finish_look) and the lamp strengths of that render (program.mjcf_lights with its
    powers). Only look attributes change (materials, flexcomp rgba, lights, headlight); the physics is the build's.
    The scene must be the file the render read (scene_sha256 of the LOOK file); BUILD.json gets the new scene_sha256
    and "look_after_p4" (reader: the final report; build_blend's sha check of a later render). Caller: run.p4.
    -> the "look_after_p4" record."""
    import time
    room_dir = Path(room_dir)
    blend = json.loads(Path(look_file).read_text())
    v = int(blend["version"])
    out = room_dir / "build" / f"v{v}" / "mjcf"
    scene, bj = out / "scene.xml", out / "BUILD.json"
    doc = json.loads(bj.read_text())
    sha0 = hashlib.sha256(scene.read_bytes()).hexdigest()
    if sha0 != blend.get("scene_sha256") or sha0 != doc.get("scene_sha256"):
        raise RuntimeError(f"apply_blend_look: {scene} is not the file the render {look_file} read / BUILD.json recorded")
    prog = _program()
    old = scene.read_bytes()
    tree = ET.parse(scene)
    root = tree.getroot()
    rec = {"look_file": str(look_file), "finish": prog.mjcf_finish_look(root, blend),
           "fixtures": prog.mjcf_fixtures(root, _source_fixtures(room_dir)),   # emissive fixture objects (geometry only)
           "lights": prog.mjcf_lights(root, powers=blend.get("powers")), "encoding": prog.MJCF_ENCODING,
           "scene_sha256_before": sha0, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if pbr_tiles is not None and Path(pbr_tiles).is_file():
        # S11 pbr tiles -> the look record (program.texture_rows) -> this MJCF (program.mjcf_textures); the
        # record next to the scene is rewritten with the texture rows (reader: build_blend.surfaces for Blender)
        lr = out / prog.LOOK_RECORD
        look_old = lr.read_text()
        look = json.loads(look_old)
        rows = prog.texture_rows(look, json.loads(Path(pbr_tiles).read_text()))
        rec["textures"] = {**rows, **prog.mjcf_textures(scene, root, look), "tiles": str(pbr_tiles)}
        lr.write_text(json.dumps(look, indent=1, sort_keys=True) + "\n")
    tree.write(scene)
    rec["exposure"] = _mjcf_exposure(scene, blend.get("level"))   # lamps / ambient from the photos' statistics
    comp = compile_check(scene)
    if not comp["compiles"]:
        scene.write_bytes(old)                                     # the build's file stays the delivered one
        if "textures" in rec:
            (out / prog.LOOK_RECORD).write_text(look_old)            # and its record (no texture rows without the MJCF)
        raise RuntimeError(f"apply_blend_look: the scene does not compile after the look: {comp['error']}")
    doc["scene_sha256"] = hashlib.sha256(scene.read_bytes()).hexdigest()
    doc["look_after_p4"] = rec
    bj.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    return rec


# ───────────────────────────── structure variants ─────────────────────────────
# The agent's program is ONE structure hypothesis; this builder
# makes the other kind hypotheses from it (code, no new drawing) so S3 structure_verify can run each in MuJoCo, and applies
# the one S3 chose (state objects[].structure + kind) so the label is always what is built.
STRUCT_BOX_MIN_M = 0.005   # [arbitrary] half size floor of a soft part turned into a rigid block
_JOINT_REF_TAGS = ("equality", "tendon", "actuator", "sensor")


def _obj_top(wb, oid):
    return [e for e in list(wb) if (e.get("name") or "") == oid or (e.get("name") or "").startswith(oid + "/")]


def structure_info(xml_text: str, oid: str) -> dict:
    """What the scene builds for object `oid`: {"free": top body has a free joint, "joints": [[name, type, stiffness]]
    (hinge / slide / ball), "flex": [[name, dim]], "bodies": n top bodies, "built_kind": candidates.built_kind(...)}."""
    from harness.kinds import candidates as K
    root = ET.fromstring(xml_text)
    tops = _obj_top(root.find("worldbody"), oid)
    free, joints, flex, nb = False, [], [], 0
    for t in tops:
        if t.tag == "body":
            nb += 1
            if t.get("name") == oid and (t.find("freejoint") is not None or any(j.get("type") == "free" for j in t.findall("joint"))):
                free = True
        for e in t.iter():
            if e.tag == "joint" and e.get("type", "hinge") != "free":
                joints.append([e.get("name"), e.get("type", "hinge"), float(e.get("stiffness") or 0.0)])
            elif e.tag == "flexcomp":
                flex.append([e.get("name"), int(e.get("dim") or 2)])
    bk = K.built_kind(free or (nb == 0 and bool(flex)), [j[1] for j in joints], [j[2] for j in joints], [f[1] for f in flex])
    return {"free": free, "joints": joints, "flex": flex, "bodies": nb, "built_kind": bk}


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _qrot(q, v):
    w, x, y, z = q
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]


def _mat_quat(R):
    import numpy as np
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q.tolist()


def structure_variant(xml_text: str, oid: str, kind: str, pose_T=None) -> tuple:
    """Scene XML (string) -> (XML of the `kind` hypothesis of object `oid`, info). Made from the agent's program, nothing
    new drawn: fixed = no free joint + no joint, soft parts -> rigid blocks of their rest bounds (same mass); rigid = free
    base + no joint + blocks; hinged = the built joints without springs + blocks; sprung = the built joints + S6
    sprung_variant per joint (q_rest = the built closed pose) + blocks; soft / cloth = as built. A kind the program
    cannot give (hinged / sprung without a drawn joint, soft / cloth without a soft part of that dimension) ->
    info["buildable"] False and the XML unchanged. pose_T = 4x4 world transform applied to the object as a whole (a
    support hypothesis: the pose S3 made from the scan points). info = {"kind", "built_kind", "buildable", "why", "changes"}."""
    info0 = structure_info(xml_text, oid)
    bk = info0["built_kind"]
    info = {"kind": kind, "built_kind": bk, "buildable": True, "why": None, "changes": []}
    hj = [j for j in info0["joints"] if j[1] in ("hinge", "slide")]
    dims = {f[1] for f in info0["flex"]}
    if kind in ("hinged", "sprung") and not hj:
        info.update(buildable=False, why="the program draws no hinge / slide: needs an agent variant")
    elif kind == "soft" and 3 not in dims or kind == "cloth" and 2 not in dims:
        info.update(buildable=False, why=f"the program draws no {'3-D' if kind == 'soft' else '2-D'} soft part: needs an agent variant")
    if not info["buildable"]:
        return xml_text, info
    root = ET.fromstring(xml_text)
    wb = root.find("worldbody")
    parent = {c: e for e in root.iter() for c in e}
    tops = _obj_top(wb, oid)
    gone = set()
    if pose_T is not None:
        R = [[float(pose_T[i][k]) for k in range(3)] for i in range(3)]
        t = [float(pose_T[i][3]) for i in range(3)]
        qT = _mat_quat(R)
        ap = lambda v: [sum(R[i][k] * v[k] for k in range(3)) + t[i] for i in range(3)]
        for e in tops:
            if e.tag == "body":
                e.set("pos", _g(ap([float(x) for x in (e.get("pos") or "0 0 0").split()])))
                e.set("quat", _g(_qmul(qT, [float(x) for x in (e.get("quat") or "1 0 0 0").split()])))
            elif e.tag == "flexcomp" and e.get("point"):
                v = [float(x) for x in e.get("point").split()]
                e.set("point", " ".join(f"{x:.6g}" for p in range(0, len(v), 3) for x in ap(v[p:p + 3])))
        info["changes"].append("object re-posed by the support hypothesis")
    if kind in ("soft", "cloth") or kind == bk:
        return (ET.tostring(root, encoding="unicode") if pose_T is not None else xml_text), info
    if kind in ("fixed", "rigid", "hinged", "sprung"):     # soft parts -> rigid blocks
        topb = next((e for e in tops if e.tag == "body" and e.get("name") == oid), None)
        for f in [e for t_ in tops for e in t_.iter("flexcomp")] + [e for e in tops if e.tag == "flexcomp"]:
            if f not in parent or f.get("name") in gone:
                continue
            if f.get("type", "grid") != "direct" or not f.get("point") or f.get("quat") or f.get("euler"):
                info.update(buildable=False, why=f"soft part {f.get('name')}: only direct flexcomps without a rotation are turned into blocks")
                return xml_text, info
            v = [float(x) for x in f.get("point").split()]
            off = [float(x) for x in (f.get("pos") or "0 0 0").split()]
            P = [[v[i] + off[0], v[i + 1] + off[1], v[i + 2] + off[2]] for i in range(0, len(v), 3)]
            lo = [min(p[k] for p in P) for k in range(3)]
            hi = [max(p[k] for p in P) for k in range(3)]
            c = [(a + b) / 2 for a, b in zip(lo, hi)]
            h = [max(STRUCT_BOX_MIN_M, (b - a) / 2) for a, b in zip(lo, hi)]
            ct = f.find("contact")
            ga = {"name": f"{f.get('name')}/block", "type": "box", "size": _g(h), "mass": f.get("mass") or "0.1",
                  "rgba": f.get("rgba") or "0.6 0.6 0.6 1"}
            for k_ in ("contype", "conaffinity", "friction"):
                if ct is not None and ct.get(k_) is not None:
                    ga[k_] = ct.get(k_)
            par = parent[f]
            if par is wb and topb is not None:               # world-level soft part of an object with a body: block on that body
                bp = [float(x) for x in (topb.get("pos") or "0 0 0").split()]
                bq = [float(x) for x in (topb.get("quat") or "1 0 0 0").split()]
                cj = [bq[0], -bq[1], -bq[2], -bq[3]]
                ga.update(pos=_g(_qrot(cj, [c[i] - bp[i] for i in range(3)])), quat=_g(cj))
                ET.SubElement(topb, "geom", ga)
            elif par is wb:                                    # an object that is only soft parts: its own body
                bd = ET.Element("body", {"name": f"{f.get('name')}/rigid", "pos": _g(c)})
                if kind == "rigid" or kind in ("hinged", "sprung"):
                    ET.SubElement(bd, "freejoint", name=f"{f.get('name')}/free")
                ET.SubElement(bd, "geom", ga)
                wb.insert(list(wb).index(f), bd)
            else:
                ga["pos"] = _g(c)
                ET.SubElement(par, "geom", ga)
            par.remove(f)
            gone.add(f.get("name"))
            info["changes"].append(f"soft part {f.get('name')} -> rigid block {_g([2 * x for x in h])} m")
    jn = set()
    if kind in ("fixed", "rigid"):
        for t_ in tops:
            for b in t_.iter("body"):
                for j in list(b):
                    if j.tag == "joint" and j.get("type", "hinge") != "free":
                        jn.add(j.get("name"))
                        b.remove(j)
        if jn:
            info["changes"].append(f"{len(jn)} joint(s) removed")
        topb = next((e for e in tops if e.tag == "body" and e.get("name") == oid), None)
        if topb is not None:
            fj = [j for j in list(topb) if j.tag == "freejoint" or (j.tag == "joint" and j.get("type") == "free")]
            if kind == "fixed" and fj:
                for j in fj:
                    jn.add(j.get("name"))
                    topb.remove(j)
                info["changes"].append("free base removed")
            elif kind == "rigid" and not fj:
                topb.insert(0, ET.Element("freejoint", name=f"{oid}/free"))
                info["changes"].append("free base added")
    if kind == "hinged":
        for t_ in tops:
            for j in t_.iter("joint"):
                if float(j.get("stiffness") or 0) > 0:
                    j.set("stiffness", "0")
                    info["changes"].append(f"spring removed from {j.get('name')}")
    for tag in _JOINT_REF_TAGS + ("contact", "keyframe"):
        for blk in root.findall(tag):
            for e in list(blk):
                if tag == "keyframe" or any((a.startswith("joint") and v in jn) or (a == "flex" and v in gone)
                                            or (a.startswith("body") and any(v.startswith(g + "_") for g in gone)) for a, v in e.attrib.items()):
                    blk.remove(e)
    txt = ET.tostring(root, encoding="unicode")
    if kind == "sprung":
        from harness.skills.s6_sprung_joint import sprung as S6
        for j in hj:
            txt, fit = S6.sprung_variant(txt, j[0], q_rest=0.0)
            info["changes"].append(f"spring on {j[0]}: k {fit['stiffness']:.3g}")
    return txt, info


STRUCTURE_FILE = "structure.json"   # = s3 api.STRUCTURE_FILE (<room>/evidence/tests/_room/), written by S3 structure_verify


def apply_structure(scene_xml, room_dir, state: dict) -> dict:
    """The structure S3 chose becomes the build. Reads state objects[].structure {"built", "consistent",
    "support", "evidence_id", "defect"} + "kind": an object whose kind differs from the kind its program builds
    ("built") gets structure_variant(kind); an object whose chosen support is a re-posed hypothesis gets that pose
    (pose_T from its evidence file <room>/evidence/<evidence_id>). Applied only while the program still builds "built"
    (a reworked program starts again from its own structure; the old choice is listed stale). -> {"applied": {id:
    changes}, "stale": [ids], "rows": {id: {"kind", "built", "consistent", "support", "defect"}}} (BUILD.json)."""
    rows, applied, stale = {}, {}, []
    txt = Path(scene_xml).read_text()
    changed = False
    for o in state.get("objects", []):
        st = o.get("structure")
        if not st:
            continue
        rows[o["id"]] = {"kind": o.get("kind"), "built": st.get("built"), "consistent": st.get("consistent"),
                         "support": st.get("support"), "defect": st.get("defect"), "evidence_id": st.get("evidence_id")}
        now = structure_info(txt, o["id"])["built_kind"]
        if st.get("built") and now != st["built"] and now != o.get("kind"):   # now == kind: the builder's own kind rule
            # (kind fixed -> not free, _finish_scene / room_params) already built the chosen structure
            stale.append(o["id"])
            continue
        pose_T = None
        if st.get("support") and st.get("evidence_id"):
            ev = Path(room_dir) / "evidence" / st["evidence_id"]
            if ev.is_file():
                pose_T = ((json.loads(ev.read_text()).get("result") or {}).get("support_pose_T") or {}).get(st["support"])
        if o.get("kind") and (o["kind"] != now or pose_T is not None):
            new, info = structure_variant(txt, o["id"], o["kind"], pose_T=pose_T)
            if info["buildable"]:
                txt, changed = new, True
                applied[o["id"]] = info["changes"]
            else:
                rows[o["id"]]["not_applied"] = info["why"]
    if changed:
        Path(scene_xml).write_text(txt)
    return {"applied": applied, "stale": stale, "rows": rows}


def build_mjcf(room_dir, out_dir=None, record: bool = True, structure: bool = True) -> dict:
    """The MJCF build of one room version: <room>/build/v<version>/mjcf/scene.xml (+ objects.json, links.json,
    BUILD.json) from state.json + <room>/source, then record_build('mjcf', version). MJCF is an output of the source:
    never edited by hand. Every state field schema.READERS gives to build_mjcf is read HERE (the view below) and
    applied by _finish_scene or, where there is nothing to apply, written into BUILD.json:
      room "id" / "version" -> model name, output folder; "frame" / "units" must be scan and m/kg/s/W (refused
      otherwise); "room_axes_T" -> <custom> numeric; air "wind" / "density" -> <option>;
      objects "id" / "pose" / "size" (fragments S2 wrote from them; mesh objects placed by pose), "source_mesh" (an
      .obj / .stl object without a fragment), "parts", "joints" ("name" "type" "axis" checked; "range" "stiffness"
      "damping" "springref" written; the state is SI - hinge range / springref in rad, as S6 stores them - and is
      converted to the file's angle unit), "kind" (fixed ->
      not free), "kind_status" (BUILD.json), physics "v" with its "provenance" / "evidence_id" (mass -> inertials
      scaled, friction -> collider geoms; other names listed as not applied), collider "set_ref" (S4 set -> the mesh
      object's collision geoms) / "report_id";
      relations "id" "type" "host" "item" "status" "source" "evidence_id" (attached_to and not rejected -> weld;
      every row listed in BUILD.json), "order", "settled" ("on_version"), "interaction_rank" (through
      candidates.detail_budget -> the grid spacing of soft parts, listed in BUILD.json "detail_budget")."""
    _, P = _parts()
    from harness.state import store
    state = store.load(room_dir)
    room = state["room"]
    v = room["version"]
    if room["frame"] != "scan" or room["units"] != "m/kg/s/W":
        raise ValueError(f"build_mjcf: room frame {room['frame']!r} / units {room['units']!r} are not scan and m/kg/s/W")
    air = room.get("air") or {}
    view = {"id": room["id"], "frame": room["frame"], "units": room["units"], "room_axes_T": room.get("room_axes_T"),
            "wind": air.get("wind"), "density": air.get("density"),
            "relations": [{"id": r["id"], "type": r["type"], "host": r["host"], "item": r["item"], "status": r["status"],
                           "source": r["source"], "evidence_id": r.get("evidence_id")} for r in state.get("relations", [])],
            "objects": [{"id": o["id"], "pose": o.get("pose"), "size": o.get("size"), "source_mesh": o.get("source_mesh"),
                         "parts": o.get("parts"), "kind": o.get("kind"), "kind_status": o.get("kind_status"),
                         "joints": [{"name": j["name"], "type": j.get("type"), "axis": j.get("axis"), "range": j.get("range"),
                                     "stiffness": j.get("stiffness"), "damping": j.get("damping"), "springref": j.get("springref")}
                                    for j in o.get("joints") or []],
                         "physics": {k: {"v": p["v"], "provenance": p["provenance"], "evidence_id": p.get("evidence_id")}
                                     for k, p in (o.get("physics") or {}).items()},
                         "collider": {"set_ref": (o.get("collider") or {}).get("set_ref"),
                                      "report_id": (o.get("collider") or {}).get("report_id")}}
                        for o in state.get("objects", [])]}
    settled_on = (state.get("settled") or {}).get("on_version")
    out = Path(out_dir) if out_dir else Path(room_dir) / "build" / f"v{v}" / "mjcf"
    params, no_fragment = room_params(state, room_dir)
    budget = _apply_detail_budget(params["objects"], state)       # soft grids under the detail budget (rank via cap_order)
    if budget:                                                    # why each soft object has that rank -> BUILD.json (final report)
        from harness.kinds import candidates as K
        why = {r["id"]: {k: r.get(k) for k in ("ranked", "table", "relations", "reach", "provenance")} for r in K.cap_order(state)}
        for oid, row in budget.items():
            row["rank_from"] = why.get(oid)
    w = P.write_scene(params, out, extra_parts=_registry()[1])
    vdof = set(_volume_dof(w["scene"])["set"])                     # before the cap (it counts trilinear volumes as nodes)
    flex_cap = _program_flex_cap(params["objects"], w["scene"], state)   # the room cap reaches program soft parts
    if flex_cap.get("rewrite"):
        # a program may not run with fewer grid points: that object keeps
        # its own cap (listed), the others keep theirs; the build never fails because of the room cap
        flex_cap["refused_by_program"] = {}
        for _ in range(len(flex_cap["caps"]) + 1):
            try:
                w = P.write_scene(params, out, extra_parts=_registry()[1])
                vdof |= set(_volume_dof(w["scene"])["set"])
                break
            except Exception as e:  # noqa: BLE001 - the failing program is named in the trace; its cap is undone
                import re as _re
                import traceback as _tb
                hit = [o for o in flex_cap["caps"] if o not in flex_cap["refused_by_program"]
                       and _re.search(r"/programs/" + _re.escape(o) + r"/", _tb.format_exc())]
                if not hit:
                    raise
                oid = hit[0]
                flex_cap["refused_by_program"][oid] = f"{type(e).__name__}: {str(e)[:200]}"
                frag = next(f for f in params["objects"] if f["id"] == oid)
                b_ = dict(frag["args"]["budget"])
                b_["flex_verts_max"] = flex_cap["caps_from"][oid]
                frag["args"] = dict(frag["args"], budget=b_)
        flex_cap["after"] = _flex_verts(w["scene"])
    progs = _program().finish(w["scene"], params["objects"], out, materials=params.get("materials"))   # mesh assets / masses / colours of program objects; look record + MJCF lights
    rep = _finish_scene(w["scene"], view, room_dir)
    rep["programs"] = progs["programs"]
    rep["look"] = progs["look"]
    rep["flex_cap"] = flex_cap
    rep["volume_dof"] = _volume_dof(w["scene"])                    # soft volumes recover after a press
    rep["volume_dof"]["set"] = sorted(vdof | set(rep["volume_dof"]["set"]))   # most were set before the cap
    # the structure S3 chose (state objects[].structure "built" / "consistent" / "support" / "evidence_id" / "defect"
    # + kind) -> the build; structure=False = the agent's programs as drawn (S3 structure_verify builds its hypotheses from it)
    rep["structure"] = apply_structure(w["scene"], room_dir, state) if structure else {"applied": {}, "stale": [], "rows": {}, "off": True}
    rep["placement"] = apply_placement(w["scene"], room_dir, state)   # P3's pre-settle moves (S3 resolve_placement)
    rep["soft_attach"] = _soft_attach(w["scene"])                  # soft volumes pinned to their own frame
    rep["clearance"] = _moving_clearance(w["scene"])               # closed moving leaves clear their neighbours
    rep["joint_hold"] = _joint_hold(w["scene"])                     # doors / drawers stay where they are left
    rep["settled_keyframe"] = _settled_keyframe(w["scene"], state, room_dir)   # the delivered file starts at rest
    comp = compile_check(w["scene"])
    if not comp["compiles"]:
        raise RuntimeError(f"build_mjcf: the finished scene does not compile: {comp['error']}")
    sha = hashlib.sha256(Path(w["scene"]).read_bytes()).hexdigest()
    not_built = rep.pop("not_built")
    doc = dict(rep, producer=SKILL, version=v, room=view["id"], md5_source=store.source_md5(room_dir), scene_sha256=sha,
               order_used=bool(state.get("order")), settled_on_version=settled_on, not_built=not_built,
               detail_budget=budget,
               objects=[{"id": o["id"], "kind": o["kind"], "kind_status": o["kind_status"],
                         "built_from": "fragment" if o["id"] not in no_fragment else ("source_mesh" if o["source_mesh"] else (
                             f"host {rep['built_by_host'][o['id']]}" if o["id"] in rep["built_by_host"] else None)),
                         "has_state_parts": bool(o["parts"]), "size": o["size"]} for o in view["objects"]])
    (out / "BUILD.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    if record:
        store.record_build(room_dir, "mjcf", v)
    return {"scene": w["scene"], "version": v, "sha256": sha, "not_built": [x["object"] for x in not_built],
            "joint_values_applied": rep["joint_values_applied"], "report": str(out / "BUILD.json"), "stats": w["stats"],
            "mass": rep["mass"], "friction": rep["friction"], "welds": rep["welds"], "mesh_objects": rep["mesh_objects"]}


def scene_of(fragments: list, out_dir, name: str = "s2_check") -> dict:
    """A scene.xml of the given fragments alone (no room state): the product the compile / sweep / size checks run on."""
    _, P = _parts()
    w = P.write_scene({"schema": ROOM_PARAMS_SCHEMA, "name": name, "objects": list(fragments)}, out_dir,
                      extra_parts=_registry()[1])
    _program().finish(w["scene"], list(fragments), out_dir)
    return w


def author_cabinet(obj: dict) -> dict:
    """The closed cabinet request (skill.py op "author") -> a cabinet_custom fragment at the origin, unrotated.
    obj = {"id", "kind": "hinged" | "drawers", "size": [w, d, h], "n_doors", "n_drawers", optional "doors":
    [{"width_m"}], optional "drawers": [{"travel_m"}]}. Layout rules (general): doors = one row over the full
    height; drawers = stacked rows of one drawer each when every row is >= DRAWER_ROW_MIN_M high, else side by side
    in one row; one door with a width_m that differs from the unit width -> door + filler (composites.py)."""
    w, d, h = (float(v) for v in obj["size"])
    args = {"w": round(w, 5), "d": round(d, 5), "h": round(h, 5)}
    if obj.get("kind") == "drawers":
        n = int(obj.get("n_drawers") or 1)
        if h / n >= DRAWER_ROW_MIN_M:
            args["rows"] = [{"z0": round(k * h / n, 5), "z1": round((k + 1) * h / n, 5), "kind": "drawers", "count": 1} for k in range(n)]
        else:
            args["rows"] = [{"z0": 0.0, "z1": round(h, 5), "kind": "drawers", "count": n}]
        tr = [x.get("travel_m") for x in obj.get("drawers") or [] if x.get("travel_m") is not None]
        if tr:
            if max(tr) - min(tr) > 1e-6:
                raise ValueError("different travels per drawer are not built by cabinet_custom")
            args["drawer_travel"] = float(tr[0])
    else:
        n = int(obj.get("n_doors") or 1)
        args["rows"] = [{"z0": 0.0, "z1": round(h, 5), "kind": "doors", "count": n}]
        ws = [x.get("width_m") for x in obj.get("doors") or [] if x.get("width_m") is not None]
        if n == 1 and ws:
            args["door_w"] = float(ws[0])
    return {"id": obj["id"], "part": "cabinet_custom", "args": args, "pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0,
            "free": False, "stage1_id": None}


def compile_check(scene_xml) -> dict:
    import mujoco
    try:
        m = mujoco.MjModel.from_xml_path(str(scene_xml))
        return {"compiles": True, "nbody": int(m.nbody), "njnt": int(m.njnt), "ngeom": int(m.ngeom)}
    except Exception as e:                                           # a compile failure is the result
        return {"compiles": False, "error": f"{e.__class__.__name__}: {str(e)[:200]}"}


def joint_sweep(scene_xml) -> dict:
    """Every hinge / slide joint swept alone over its range (41 samples, the rest at 0); self-hits =
    collider pairs of the SAME object deeper than 0.1 mm (twin tests _checks.sweep / HIT_TOL, parent-child included).
    -> {"joints": n, "self_hits": total, "per_joint": [{joint, range, hits, worst_m}]}."""
    C = _checks()
    import numpy as np
    m, d = C.load(scene_xml)
    cols = C.colliders(m)
    per, total = [], 0
    for j in C.hinge_slide_joints(m):
        top = C.top_name(m, int(m.jnt_bodyid[j]))
        own = np.array([g for g in cols if C.top_name(m, int(m.geom_bodyid[g])) == top], int)
        hits = C.sweep(m, d, j, own, lambda a, b: True)
        total += len(hits)
        per.append({"joint": m.joint(j).name, "limited": bool(m.jnt_limited[j]),
                    "range": [float(x) for x in m.jnt_range[j]], "hits": len(hits),
                    "worst_m": min((h[1] for h in hits), default=0.0),
                    "pairs": [[C.gname(m, h[2]), C.gname(m, h[3])] for h in hits[:5]]})
    return {"joints": len(per), "self_hits": total, "per_joint": per}


def joint_ranges(scene_xml) -> dict:
    """{joint name: {"type", "range" in the model's compiled units (rad / m), "limited"}} of a compiled scene."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    return {m.joint(j).name: {"type": "hinge" if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else
                              ("slide" if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else "other"),
                              "range": [float(x) for x in m.jnt_range[j]], "limited": bool(m.jnt_limited[j])}
            for j in range(m.njnt)}


def dims_check(scene_xml, object_id: str, size, tol: float = DIM_TOL_M) -> dict:
    """The built part's collider bounds (joints at 0, in the object's own yaw frame) vs the measured
    box size. -> {"built": [x, y, z], "measured", "diff", "ok"}. Handles / pulls stand proud of the box by design, so a
    front (y) excess up to the library handle depth is reported, not hidden."""
    C = _checks()
    import mujoco
    import numpy as np
    m, d = C.load(scene_xml)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, object_id)
    if b < 0:
        raise ValueError(f"no body {object_id!r} in {scene_xml}")
    R = d.xmat[b].reshape(3, 3)
    pts = []
    for g in C.colliders(m):
        if C.top_name(m, int(m.geom_bodyid[g])) != object_id or int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        Rg = d.geom_xmat[g].reshape(3, 3)
        for s in ((sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)):
            pts.append((d.geom_xpos[g] + Rg @ (c + h * np.array(s)) - d.xpos[b]) @ R)
    if not pts:
        return {"built": None, "measured": list(size), "diff": None, "ok": False, "why": "no collider"}
    P = np.array(pts)
    built = (P.max(0) - P.min(0)).tolist()
    diff = [round(float(built[i] - float(size[i])), 4) for i in range(3)]
    return {"built": [round(float(v), 4) for v in built], "measured": [float(v) for v in size], "diff": diff,
            "tol": tol, "ok": bool(all(abs(x) <= tol for x in diff))}
