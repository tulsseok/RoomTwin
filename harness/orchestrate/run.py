"""harness/orchestrate/run.py - the stage runner P0 -> P1 -> P2 -> P3 -> P4 -> P5 -> back to the cause stage.

One room folder <run>/room/ (state.json, memory.md, decisions.jsonl, source/, build/, evidence/). The runner owns
the ORDER and the GATES; the work of each stage is done by the existing skills (S1 measure, S2 author / build_mjcf,
S3 whole_room, S11 fit + Cycles) and, where the design has an agent, by a scripted stand-in (standin.py) that reads
<run>/input/standin_choices.json (loop.AgentRun puts the real role agents there). Every stage: reads memory.md (decisions
row op = mem_read), does its work through the single state writer, writes its memory section, passes boundary.stage_end,
and appends one cost row (evidence/cost.jsonl: wall_s, sim_s per step; tokens 0 - there is no model call in this file).

Steps (resumable; <run>/logs/steps.json lists the finished ones):
  p0  p1  p2  gate  p3  p4  p5  [p2_r2  p3_r2  p4_r2  p5_r2]  report
  p2 files the stand-in's measure requests first (fix_request rows) and the runner takes them back to P1
  (measure_ops) before anything is built; p5 needs the checker stand-in's verdicts (choices "p5"), which a person
  writes after looking at the renders of p4 - the runner stops there and says so; a verdict that asks for a fix
  starts round 2 at its cause stage.
Usage (inside a systemd-run memory scope, MuJoCo python):
  python -m harness.orchestrate.run <run_dir> [--until <step>]
Settings: <run>/settings.env. No scene name or coordinate in this file.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.runner import admit, base  # noqa: E402
from harness.state import boundary, decisions, memory, order, relations, schema, store, user_defects  # noqa: E402

from . import build_blend as bb  # noqa: E402
from . import measure_ops, standin, track  # noqa: E402

STEPS = ("p0", "p1", "p2", "gate", "p3", "p4", "p5", "p2_r2", "p3_r2", "p4_r2", "p5_r2", "report")
SKILLS = ROOT / "harness" / "skills"
MAX_P3_PASSES = 4          # [arbitrary] whole-room passes until the rebuilt scene equals the tested one


def read_env(path):
    out = {}
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


PROGRAMS_NEXT = "programs_next"     # <room>/source/programs_next/<id>: a builder answer waiting for its re-author


def _md5_dir(d):
    from harness.skills.s2_part_mjcf import api as s2
    return s2._program().folder_md5(d)


def stage_program(room, oid, src):
    """A builder answer (folder src) for object oid -> <room>/source/programs_next/<oid>, NOT the folder its present
    fragment names (build_object overwriting <room>/source/programs/<oid> right after the session while the
    fragment keeps the old md5 until the round's re-author makes the S2 md5 guard refuse every later rework whose
    review scene holds that object). -> (folder the new fragment will name, md5 of the staged program)."""
    room = Path(room)
    nxt = room / "source" / PROGRAMS_NEXT / str(oid)
    shutil.rmtree(nxt, ignore_errors=True)
    nxt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, nxt, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return str(room / "source" / "programs" / str(oid)), _md5_dir(nxt)


def program_start(room, oid):
    """The folder a rework session starts from: the staged answer when one waits, else the room's program (or None)."""
    for d in (Path(room) / "source" / PROGRAMS_NEXT / str(oid), Path(room) / "source" / "programs" / str(oid)):
        if d.is_dir():
            return d
    return None


@contextlib.contextmanager
def commit_program(room, oid, md5):
    """Program folder and fragment change together: when a staged program of oid has this md5 it replaces
    <room>/source/programs/<oid> for the body of the with-block (author + write_fragment); if the body raises, the old
    folder comes back (the old fragment still names it) and the answer stays staged. No staged program -> no change."""
    room = Path(room)
    dst = room / "source" / "programs" / str(oid)
    nxt = room / "source" / PROGRAMS_NEXT / str(oid)
    if not (nxt.is_dir() and _md5_dir(nxt) == md5):
        yield
        return
    prev = nxt.with_name(f"{oid}.prev")
    shutil.rmtree(prev, ignore_errors=True)
    if dst.exists():
        dst.rename(prev)
    dst.parent.mkdir(parents=True, exist_ok=True)
    nxt.rename(dst)
    try:
        yield
    except BaseException:
        dst.rename(nxt)
        if prev.exists():
            prev.rename(dst)
        raise
    shutil.rmtree(prev, ignore_errors=True)


class P3OverBudget(RuntimeError):
    """A whole-room physics pass went over its wall-time budget (recorded FAIL; the room is not settled)."""


def mj_nq(scene_xml):
    import mujoco as mj
    return int(mj.MjModel.from_xml_path(str(scene_xml)).nq)


def fingerprint(scene_xml):
    """sha256 of a scene.xml with the model name removed (the writer puts the room version into the name; two
    versions whose scenes differ only by that name are the same scene) and every file="..." replaced by the md5 of the
    file's bytes (program meshes live in build/v<N>/mjcf/meshes, so the path changes with every version and P3
    would re-run the same settle MAX_P3_PASSES times with identical results; same bytes = same scene)."""
    sc = Path(scene_xml)
    txt = re.sub(r'<mujoco model="[^"]*"', "<mujoco", sc.read_text(), count=1)

    def _file(m):
        f = Path(m.group(1))
        f = f if f.is_absolute() else sc.parent / f
        return f'file="md5:{hashlib.md5(f.read_bytes()).hexdigest()}"' if f.is_file() else m.group(0)
    return hashlib.sha256(re.sub(r'file="([^"]*)"', _file, txt).encode()).hexdigest()


SHELL_T_M = 0.1            # wall / ceiling slab thickness
SHELL_CUT_TOL_M = 0.005    # [arbitrary] an object's front this far behind the wall surface = recessed / flush in the wall
SHELL_BACK_M = 0.02        # [arbitrary] wall material kept behind the deepest recessed box
SHELL_NEAR_M = 0.05        # [arbitrary] the front must lie inside the slab (+ this): a box wholly behind the slab is not at this wall
CEILING_NAME = "Ceiling"


def shell_from_pack(walls, floor_z, ceiling_z, objects=(), openings=()):
    """Pack walls + measured object boxes -> (shell dict for <room>/source/shell.json, list of openings).

    With one plain slab of SHELL_T_M behind the pack plane and no ceiling, an object whose
    front lies behind the wall surface (a wall-recessed screen, a niche, a flush built-in) is buried in
    the slab, and every view shows a dark band above the walls.
    So: (1) the ceiling is a slab on top of the walls at the measured ceiling height (entry CEILING_NAME);
    (2) for every one-sided wall, each object box whose FRONT (its point nearest the room) lies inside the slab, more
    than SHELL_CUT_TOL_M behind the wall surface, opens a pocket: the slab is removed over the box's rectangle on the
    wall, down to SHELL_BACK_M behind the box's deepest point; overlapping rectangles take the deepest. The wall is
    written as boxes "<wall>_<k>" (same keys as before: name / center / size / yaw_deg), so the frozen writer needs
    no change. General rule on boxes and planes only; no object or scene name.
    (3) every room-frame opening (room_frame.json "openings": wall, along_m, z_m; doors / passages found by
    observation rays or stage-1 holes kept by rays, twin.measure.wall_rays) removes the slab over its rectangle through
    the whole thickness (a hole: no box is written there; a door reaches the floor, so it is passable)."""
    import math
    import numpy as np
    fz, cz = float(floor_z), float(ceiling_z)
    out, cuts = [], []
    for w in walls:
        p0, p1 = np.asarray(w["start"], float), np.asarray(w["end"], float)
        n = np.asarray(w["normal_world"], float)[:2]
        n = n / np.linalg.norm(n)
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        yaw = math.degrees(math.atan2(u[1], u[0]))
        rects = []
        for o in ([] if w.get("two_sided") else objects):  # a partition seen from both sides has no "behind"
            if not o.get("pose") or not o.get("size"):
                continue
            T = np.asarray(o["pose"], float)
            h = np.asarray(o["size"], float) / 2
            cor = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) @ T[:3, :3].T + T[:3, 3]
            s = (cor[:, :2] - p0) @ n                      # signed distance to the wall surface (+ = room side)
            t = (cor[:, :2] - p0) @ u
            if s.max() > -SHELL_CUT_TOL_M or s.max() < -(SHELL_T_M + SHELL_NEAR_M):
                continue                                   # front in the room (stands before the wall) - or wholly behind the slab (not at this wall)
            t0, t1 = max(float(t.min()), 0.0), min(float(t.max()), L)
            z0, z1 = max(float(cor[:, 2].min()), fz), min(float(cor[:, 2].max()), cz)
            if t1 - t0 < 0.02 or z1 - z0 < 0.02:
                continue                                   # not along this wall's span
            rects.append((t0, t1, z0, z1, float(-s.min())))
            cuts.append({"wall": w["id"], "object": o["id"], "along_m": [round(t0, 4), round(t1, 4)], "z": [round(z0, 4), round(z1, 4)],
                         "front_behind_surface_m": round(float(-s.max()), 4), "pocket_depth_m": round(float(-s.min()), 4)})
        T_w = max([SHELL_T_M] + [r[4] + SHELL_BACK_M for r in rects])
        for op in openings:                                # through-holes (depth = whole slab -> no box)
            if op.get("wall") != w["id"]:
                continue
            t0, t1 = max(float(op["along_m"][0]), 0.0), min(float(op["along_m"][1]), L)
            z0, z1 = max(float(op["z_m"][0]), fz), min(float(op["z_m"][1]), cz)
            if t1 - t0 < 0.02 or z1 - z0 < 0.02:
                continue
            rects.append((t0, t1, z0, z1, T_w))
            cuts.append({"wall": w["id"], "opening": op.get("name") or op.get("kind"), "source": op.get("source"),
                         "along_m": [round(t0, 4), round(t1, 4)], "z": [round(z0, 4), round(z1, 4)], "through": True})

        def piece(k, t0, t1, z0, z1, depth):
            th = T_w - depth                               # material left behind a pocket of this depth
            c2 = p0 + u * (t0 + t1) / 2 - n * (depth + th / 2)
            return {"name": f"{w['id']}_{k}" if rects else w["id"], "center": [round(float(c2[0]), 6), round(float(c2[1]), 6), round((z0 + z1) / 2, 6)],
                    "size": [round(t1 - t0, 6), round(th, 6), round(z1 - z0, 6)], "yaw_deg": yaw}
        if not rects:
            out.append(piece(0, 0.0, L, fz, cz, 0.0))
            continue
        ts = sorted({0.0, L, *[r[0] for r in rects], *[r[1] for r in rects]})
        zs = sorted({fz, cz, *[r[2] for r in rects], *[r[3] for r in rects]})
        grid = [[max([r[4] for r in rects if r[0] <= (ts[i] + ts[i + 1]) / 2 <= r[1] and r[2] <= (zs[j] + zs[j + 1]) / 2 <= r[3]] or [0.0])
                 for i in range(len(ts) - 1)] for j in range(len(zs) - 1)]
        k = 0
        for j, row in enumerate(grid):                     # cells of one height band with the same depth -> one box
            i = 0
            while i < len(row):
                i2 = i
                while i2 + 1 < len(row) and abs(row[i2 + 1] - row[i]) < 1e-9:
                    i2 += 1
                if ts[i2 + 1] - ts[i] > 1e-6 and zs[j + 1] - zs[j] > 1e-6 and row[i] < T_w - 1e-9:   # depth T_w = through-hole
                    out.append(piece(k, ts[i], ts[i2 + 1], zs[j], zs[j + 1], row[i]))
                    k += 1
                i = i2 + 1
    xs = [p for w in walls for p in (w["start"][0], w["end"][0])]
    ys = [p for w in walls for p in (w["start"][1], w["end"][1])]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = [(max(xs) - min(xs)) / 2 + 1.0, (max(ys) - min(ys)) / 2 + 1.0]
    out.append({"name": CEILING_NAME, "center": [cx, cy, cz + SHELL_T_M / 2], "size": [2 * half[0], 2 * half[1], SHELL_T_M], "yaw_deg": 0.0})
    return {"floor": {"z": fz, "phys": "tile", "size": half}, "walls": out, "ceiling": {"z": cz, "name": CEILING_NAME}}, cuts


class Run:
    def __init__(self, run_dir):
        self.run = Path(run_dir)
        self.room = self.run / "room"
        self.env = read_env(self.run / "settings.env")
        # the mesh / box smear limit (POST-HOC: chosen on one development room) is a setting (default 1.85; reader measure_ops mesh_aspect)
        measure_ops.MESH_ASPECT_MAX = float(self.env.get("HARNESS_MESH_ASPECT_MAX", "1.85"))
        # the residual / large-lane width line (POST-HOC: chosen on one development room) is a setting (default 3.0 m; readers
        # s1_room_measure.api.residual_verdict / surface_items, props_worker LARGE_MAX_SIDE via loop.props_start)
        from harness.skills.s1_room_measure import api as _s1api
        _s1api.RES_MAX_SIDE_M = float(self.env.get("HARNESS_RES_MAX_SIDE_M", "3.0"))
        # who makes the role choices: the scripted stand-in here; loop.AgentRun sets the role agents
        self.model, self.why = standin.MODEL, standin.WHY
        self.choices_path = self.run / "input" / "standin_choices.json"
        self.choices = self.load_choices()
        self.scene = self.env["HARNESS_SCENE"]
        self.pack = Path(self.env["HARNESS_PACK"])
        self.cameras_json = Path(self.env["HARNESS_CAMERAS"])
        self.wh = [int(v) for v in self.env.get("HARNESS_RENDER_WH", "640x480").split("x")]
        self.steps_file = self.run / "logs" / "steps.json"
        self.done = json.loads(self.steps_file.read_text()) if self.steps_file.exists() else []
        self.sim_s = 0.0
        base.base_src()
        from harness.skills.s2_part_mjcf import _base as b2
        b2.setup()
        track.install()

    # ------------------------------------------------------------------ who chooses (overridden by loop.AgentRun)
    def load_choices(self):
        return standin.load_choices(self.choices_path)

    def scope_limits(self, methods):
        return ["scripted run scope: only the objects of the choices file's units are built; every other object ends not_attempted_budget",
                "method parts M1-M4 are switched " + "/".join(methods.values()) + " but none has code (nothing ran)"]

    def plan_choices(self):
        """P1, after S1 + the order rule: the planner fills choices units / defect_map / measure_requests. Stand-in: the file has them."""

    def part_choices(self, round_no):
        """P2, after the P1 return: the builder fills choices parts / not_built. Stand-in: the file has them."""

    def top_units(self):
        """unit name -> object ids that get their own top-down render."""
        return self.choices["units"]

    # ------------------------------------------------------------------ small helpers
    def log(self, *a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    def cost(self, stage, step, role, wall_s, sim_s=0.0, note=""):
        p = self.room / "evidence" / "cost.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "step": step, "role": role, "model": self.model,
               "tokens_in": 0, "tokens_out": 0, "tokens_cached": 0, "wall_s": round(wall_s, 2), "parallel_wall_s": round(wall_s, 2),
               "sim_s": round(sim_s, 3), "cpu_s": round(time.process_time(), 2), "note": note}
        with open(p, "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    @contextlib.contextmanager
    def timed(self, stage, step, role, note=""):
        t0, s0 = time.time(), self.sim_s
        yield
        self.cost(stage, step, role, time.time() - t0, self.sim_s - s0, note)

    def dec(self, stage, role, op, **kw):
        row = {"stage": stage, "role": role, "op": op, "model": self.model if role in ("planner", "builder", "checker") else "none (code)"}
        row.update(kw)
        return decisions.append(self.room, row)

    def mem_start(self, stage, role, ids=()):
        """Stage start: the harness hands ALL memory sections to the role; the role names the facts it used."""
        text = memory.role_input(self.room)
        (self.room / "evidence" / "role_inputs").mkdir(parents=True, exist_ok=True)
        n = len(list((self.room / "evidence" / "role_inputs").glob(f"{stage}_{role}_*.md")))
        (self.room / "evidence" / "role_inputs" / f"{stage}_{role}_{n:02d}.md").write_text(text or "(memory empty)\n")
        used = [f["id"] for fs in memory.read(self.room).values() for f in fs if not f["ids"] or set(f["ids"]) & set(ids)]
        self.dec(stage, role, "mem_read", fact_ids=used or "none apply",
                 reason="stand-in rule: facts with no object id or naming an object this stage works on")
        return used

    def stage_end(self, stage, role, facts):
        clean = lambda t: (t.replace("|", "/").replace("\n", " ")[:memory.MAX_CHARS - 4] + (" ..." if len(t) > memory.MAX_CHARS - 4 else ""))  # noqa: E731
        ids_ok = {o["id"] for o in self.state()["objects"]} | {r["id"] for r in self.state()["relations"]}
        # re-entry of a stage: facts an earlier mem_read row of this stage names must stay (boundary.stage_end checks
        # every mem_read row of the stage against the CURRENT memory); new facts are appended, oldest unnamed dropped
        old = memory.read(self.room).get(stage, [])
        named = {i for r in decisions.read(self.room) if r["op"] == "mem_read" and isinstance(r["fact_ids"], list) for i in r["fact_ids"]}
        new = [dict(text=clean(f["text"]), ids=[x for x in f.get("ids", []) if x in ids_ok], evidence_id=f.get("evidence_id", "")) for f in facts]
        lost = sorted(i for i in named if i.startswith(stage + "-") and i not in {o["id"] for o in old})
        logf = self.room / "evidence" / "memory_log.jsonl"
        if lost and logf.exists():
            # a named fact that an earlier rewrite replaced (run_02: the round-2 section dropped P2 facts the round-1
            # mem_read row names) is taken back from evidence/memory_log.jsonl, the reader of replaced facts
            back = {}
            for ln in logf.read_text().splitlines():
                r = json.loads(ln)
                if r["stage"] == stage and r["replaced"]["id"] in lost:
                    back[r["replaced"]["id"]] = r["replaced"]
            old = sorted(old + [back[i] for i in lost if i in back and back[i]["id"] not in {o["id"] for o in old}], key=lambda f: f["id"])
        if any(o["id"] in named for o in old):
            keep = [o for o in old if o["id"] in named]
            have = {o["text"] for o in keep}
            used = {o["id"] for o in keep}
            free = [f"{stage}-{k:02d}" for k in range(1, 100) if f"{stage}-{k:02d}" not in used]
            add = [f for f in new if f["text"] not in have][:max(0, memory.MAX_FACTS - len(keep))]
            merged = keep + [dict(f, id=free[i]) for i, f in enumerate(add)]
        else:
            merged = [dict(f, id=f"{stage}-{i + 1:02d}") for i, f in enumerate(new[:memory.MAX_FACTS])]
        memory.write_section(self.room, stage, merged, role)
        r = boundary.stage_end(self.room, stage)
        track.dump(self.room)
        self.log(f"stage {stage} end ok: {r}")
        return r

    def state(self):
        return store.load(self.room)

    def scene_xml(self, v=None):
        v = self.state()["room"]["mjcf_version"] if v is None else v
        return self.room / "build" / f"v{v}" / "mjcf" / "scene.xml"

    def admission(self, skill):
        """The PASS record of the CURRENT version of a skill, else None (then no skill_used row is written). The record
        is put into <room>/evidence/admissions/<skill>/ here (the state check looks there for every skill_used row):
        a run resumed with a newer admitted skill version has its record too, not only the versions P0 saw."""
        md5 = admit.skill_md5(SKILLS / skill)
        for f in sorted((ROOT / "harness" / "evidence" / "admissions" / skill).glob("*.json")):
            rec = json.loads(f.read_text())
            if rec.get("version_md5") == md5 and rec.get("pass") is True:
                d = self.room / "evidence" / "admissions" / skill
                if self.room.is_dir() and not (d / f.name).exists():
                    d.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, d / f.name)
                return {"version_md5": md5, "admission_id": rec["admission_id"], "file": f}
        return None

    def not_admitted(self):
        out = {}
        for sk in self.env["HARNESS_SKILLS_USED"].split(","):
            if self.admission(sk) is None:
                md5 = admit.skill_md5(SKILLS / sk)
                recs = [json.loads(f.read_text()) for f in sorted((ROOT / "harness" / "evidence" / "admissions" / sk).glob("*.json"))]
                cur = [r for r in recs if r.get("version_md5") == md5]
                out[sk] = {"version_md5": md5, "record": cur[-1]["admission_id"] if cur else None,
                           "pass": cur[-1]["pass"] if cur else None}
        return out

    # ------------------------------------------------------------------ P0
    def p0(self):
        with self.timed("P0", "input", "harness"):
            sw = store.switches_from_env(self.env)
            store.init(self.room, store.new_state(self.scene, sw))
            inp = self.room / "input"
            inp.mkdir(exist_ok=True)
            (inp / "stage1_pack").symlink_to(self.pack)
            doc = {"pack": str(self.pack), "pack_sha256": (self.pack / "PACK.sha256").read_text().split()[0],
                   "cameras_json": str(self.cameras_json),
                   "cameras_sha256": hashlib.sha256(self.cameras_json.read_bytes()).hexdigest(),
                   "depth": "Depth Pro 2 estimate of the stage-1 scan; cameras = capture record"}
            (inp / "INPUT.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            for sk in self.env["HARNESS_SKILLS_USED"].split(","):               # PASS records the state may point at
                self.admission(sk)                                             # (copied into the room by admission())
            na = self.not_admitted()
            (self.room / "evidence").mkdir(parents=True, exist_ok=True)   # with no skill admitted, admission() never made it
            (self.room / "evidence" / "not_admitted.json").write_text(json.dumps(na, indent=1, sort_keys=True) + "\n")
            pack_doc = json.loads((self.pack / "pack.json").read_text())
            self.mem_start("P0", "harness")
            patch, unmapped = relations.p0_patch(pack_doc)
            store.apply_patch(self.room, "p0", patch)
            rows = user_defects.load_into_state(self.room, self.scene)
            methods = standin.method_entry(self.room)
            store.apply_patch(self.room, "harness", [{"path": ["room", "limits_hit"], "value": self.scope_limits(methods)}])
            s = self.state()
        facts = [{"text": f"stage-1 pack {doc['pack_sha256'][:12]} frozen as input: {len(s['objects'])} objects, {len(s['relations'])} relation candidates from the pack", "ids": [], "evidence_id": "input/INPUT.json"},
                 {"text": "stage-1 relation words not mapped at P0: " + ", ".join(f"{k} x{v}" for k, v in unmapped.items()), "ids": [], "evidence_id": "input/INPUT.json"},
                 {"text": f"{len(rows)} open user-defect rows loaded for this room; all start unmapped", "ids": [], "evidence_id": "state.user_defects"},
                 {"text": "skills used without a PASS admission of their current version: " + ", ".join(k.split("_")[0] for k in na) + " (records in not_admitted.json) - what they produce is marked estimated", "ids": [], "evidence_id": "not_admitted.json"}]
        self.stage_end("P0", "harness", facts)

    # ------------------------------------------------------------------ P1
    def p1(self):
        from harness.skills.s1_room_measure import api as s1
        t0 = time.time()
        self.mem_start("P1", "measure")
        with track.reading("S1"):
            res = s1.run(self.room, self.pack)
        with track.reading("order_rule"):
            order.write_order(self.room)
        self.cost("P1", "S1 measure + order rule", "measure", time.time() - t0)
        self.plan_choices()
        with self.timed("P1", "planner stand-in: defect rows -> objects", "planner"):
            self.mem_start("P1", "planner", standin.unit_objects(self.choices))
            patch, log = standin.defect_patch(self.room, self.choices)
            if patch:
                store.apply_patch(self.room, "planner", patch)
            for r in log:
                self.dec("P1", "planner", "set_param", object_id=r["row"], agent={"value": r["objects"], "agreed": None, "frames": r["frames"]},
                         final_by="agent", reason=f"user-defect row -> object ids, closed choice from the object list; {self.why}")
            pv = standin.planner_view(self.room, self.choices)
            (self.room / "evidence" / "plan").mkdir(parents=True, exist_ok=True)
            (self.room / "evidence" / "plan" / "plan_p1.json").write_text(json.dumps(pv, indent=1, sort_keys=True) + "\n")
        self.stage_end("P1", "measure", self.p1_facts())
        return res

    def p1_facts(self):
        s = self.state()
        ev = self.room / "evidence" / "measure"
        res = json.loads((ev / "residual.json").read_text()) if (ev / "residual.json").exists() else {}
        est = [o["id"] for o in s["objects"] if (ev / f"{o['id']}.json").exists() and json.loads((ev / f"{o['id']}.json").read_text()).get("estimated")]
        na = json.loads((self.room / "evidence" / "not_admitted.json").read_text()).get("s1_room_measure")
        facts = [{"text": f"S1 version {na['version_md5'][:8]} is NOT admitted (record {na['record']} FAIL): every pose / size below is estimated" if na else "S1 admitted", "ids": [], "evidence_id": "not_admitted.json"},
                 {"text": f"{len(s['objects'])} objects measured; S1 marks {len(est)} as estimated (unseen ends / few points)", "ids": [], "evidence_id": "measure/INDEX.json"},
                 {"text": "S1 add proposals (box-less clusters): " + ", ".join(p["cluster"] for p in res.get("add_proposals", [])) + "; none is an object until a logged add op", "ids": [], "evidence_id": "measure/residual.json"}]
        ops = sorted((ev / "ops").glob("*.json")) if (ev / "ops").exists() else []
        for f in ops[:6]:
            d = json.loads(f.read_text())
            facts.append({"text": f"measure op {d['request']['request_id']} ({d['request']['op']} / {d['request'].get('how')}) ended {d['result']}" + ("; estimated: " + "; ".join(d["estimated"]) if d.get("estimated") else ""),
                          "ids": [i for i in [d["request"].get("object"), d["request"].get("host"), d["request"].get("new_id")] if i], "evidence_id": f"measure/ops/{f.name}"})
        if len(ops) > 6:
            facts.append({"text": f"{len(ops) - 6} more measure ops: see evidence/measure/ops/", "ids": [], "evidence_id": "measure/ops"})
        return facts

    def p1_return(self, reqs, asked_stage, asker):
        """The cause-stage return of box requests: each fix_request ends applied | refused (with evidence)."""
        if not reqs:
            return {}
        t0 = time.time()
        pack_doc = json.loads((self.pack / "pack.json").read_text())
        for q in reqs:
            self.dec(asked_stage, asker, "fix_request", request_id=q["request_id"], object_id=q.get("object") or q.get("host") or q.get("new_id"),
                     agent={"value": {k: v for k, v in q.items() if k not in ("frames", "why")}, "agreed": None, "frames": q.get("frames", [])},
                     reason=f"{q.get('why', '')} | to cause stage P1 | {self.why}" + (" | PLANTED for the check" if q.get("planted") else ""))
        self.mem_start("P1", "measure", [q.get("object") or q.get("host") or "" for q in reqs])
        evs = {}
        for q in reqs:
            ev_id = f"measure/ops/{q['request_id']}.json"
            before = self.state()["room"]["version"]
            with track.reading("measure_ops"):
                res = measure_ops.apply(self.room, pack_doc, store.load(self.room), q, ev_id)
            after = before
            if res["result"] == "applied":
                after = store.apply_patch(self.room, "measure", res["patch"])["version"]
            doc = dict(res["evidence"], result=res["result"], estimated=res["estimated"], new_ids=res["new_ids"],
                       before_version=before, after_version=after, producer="harness.orchestrate.measure_ops")
            p = self.room / "evidence" / ev_id
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "x") as f:
                f.write(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
            evs[q["request_id"]] = doc
            if res["result"] == "applied":
                self.dec("P1", "measure", q["op"], object_id=q.get("object") or q.get("new_id") or q.get("host"),
                         code={"value": q.get("how"), "certainty": "estimated" if res["estimated"] else "checked"},
                         final_by="agent" if res["estimated"] else "code", evidence_ids=[ev_id], before_version=before, after_version=after,
                         reason="; ".join(res["estimated"]) or "numbers by code from pack / S1 evidence")
            self.dec("P1", "measure", "fix_request", request_id=q["request_id"], result=res["result"], evidence_ids=[ev_id],
                     before_version=before, after_version=after, reason=doc.get("why", "applied as a trial in a saved version"))
            self.log(f"  P1 return {q['request_id']}: {res['result']} {doc.get('why', '')}")
        with track.reading("order_rule"):
            order.write_order(self.room)
        patch, log = standin.defect_patch(self.room, self.choices)          # rows can name objects that exist only now
        if patch:
            store.apply_patch(self.room, "planner", patch)
        self.cost("P1", f"return from {asked_stage}: {len(reqs)} box requests", "measure", time.time() - t0)
        self.stage_end("P1", "measure", self.p1_facts())
        return evs

    # ------------------------------------------------------------------ P2
    def author_one(self, obj, ch, ev):
        """One object -> fragment. Rigid / jointed parts go through S2 author. Soft parts (library flex
        parts, root body None) make S2 author() raise AttributeError; they are written with
        the same placement rule here and get NO skill_used row."""
        import inspect
        import shutil
        from harness.skills.s2_part_mjcf import api as s2
        turn = int(ch.get("turn_deg", 0))
        if ch.get("part") == s2._program().PART_NAME:
            # the builder agent's own program (skills/s2_part_mjcf/program.py); the objects it also draws
            # ("covers") lose their own fragment / program (a host's program drew them; s2.covered reads "covers")
            a = s2.author(obj, ch["part"], dict(ch["args"]), turn)
            if ch.get("covers"):
                a["fragment"]["covers"] = [str(i) for i in ch["covers"]]
                for j in a["fragment"]["covers"]:
                    (self.room / "source" / "objects" / f"{j}.json").unlink(missing_ok=True)
                    shutil.rmtree(self.room / "source" / "programs" / j, ignore_errors=True)
                    shutil.rmtree(self.room / "source" / PROGRAMS_NEXT / j, ignore_errors=True)
            return a, True
        # ONE part over several measured boxes ("over" = the neighbours it also builds) and a sink / hob taken from its
        # measured object ({"from": id}): code makes the joint box and the inset numbers (s2.joint_box / inset_from);
        # the objects built this way are the fragment's "covers" (reader: s2.covered)
        covers = [str(i) for i in ch.get("over") or []]
        if covers or any(isinstance((ch.get("args") or {}).get(k), dict) and "from" in ch["args"][k] for k in ("sink", "hob")):
            rows = {o["id"]: o for o in store.load(self.room)["objects"]}
            if covers:
                obj = s2.joint_box(obj, [rows[i] for i in covers])
        args = standin.resolve(ch.get("args") or {}, obj, ev)
        for k in ("sink", "hob"):
            if isinstance(args.get(k), dict) and "from" in args[k]:
                item = args[k]["from"]
                ins = s2.inset_from(obj, rows[item], turn)
                args[k] = dict({kk: ins[kk] for kk in ("x", "y", "w", "d")}, **{kk: v for kk, v in args[k].items() if kk != "from"})
                covers.append(str(item))
        try:
            a = s2.author(obj, ch["part"], args, turn)
            if covers:
                a["fragment"]["covers"] = covers
                a["fragment"]["built_over_box"] = {"size": obj["size"], "why": "joint box of this object and the neighbours in covers (s2.joint_box)"} if ch.get("over") else None
            return a, True
        except AttributeError as e:
            if "joints" not in str(e):
                raise
        reg, _ = s2._registry()
        sig = inspect.signature(reg[ch["part"]]).parameters
        a = dict(args)
        size = [float(v) for v in obj["size"]]
        sx, sy = (size[1], size[0]) if turn in (90, 270) else (size[0], size[1])
        filled = {}
        for k, v in zip(s2.SIZE_ARGS, (sx, sy, size[2])):
            if k in sig and k not in a:
                a[k] = filled[k] = round(v, 4)
        built = reg[ch["part"]](**a)
        summ = built.summary()
        pose = obj["pose"]
        frag = {"id": obj["id"], "part": ch["part"], "args": a, "pos": [round(float(pose[0][3]), 6), round(float(pose[1][3]), 6), round(float(pose[2][3]) - size[2] / 2, 6)],
                "yaw_deg": round((s2.yaw_of(pose) + turn) % 360.0, 4), "free": None, "stage1_id": None}
        parts = {"part": ch["part"], "bodies": summ["bodies"], "colliders": summ["colliders"], "flex": summ["flex"], "mass_kg": summ["mass_kg"],
                 "free": True, "args_from_box": filled, "authored_by": "harness.orchestrate.run.author_one (S2 author cannot author a flex-only part)"}
        return {"fragment": frag, "summary": summ, "parts": parts, "joints": []}, False

    def write_shell(self):
        """Room shell + light positions for the source (S2 reads <room>/source/{shell,lights}.json when present and
        does not write them). Floor / walls / ceiling from the pack's room frame (shell_from_pack: the ceiling slab at
        the measured ceiling height; a wall is cut open where a measured object's front lies behind the wall
        surface); lights = a grid under the ceiling, positions only - powers are fitted at P4. All by code from the
        pack and the measured boxes; no agent choice."""
        pack_doc = json.loads((self.pack / "pack.json").read_text())
        where = json.loads((self.pack / "WHERE.json").read_text())
        rf = json.loads(Path(where["room_frame_json"]).read_text())
        fz, cz = float(rf["floor_z"]), float(rf["ceiling_z"])
        objs = store.load(self.room).get("objects", []) if (self.room / "state.json").is_file() else []
        shell, cuts = shell_from_pack(pack_doc["walls"], fz, cz, objs, [o for o in (rf.get("openings") or []) if isinstance(o, dict)])
        xs = [p for w in pack_doc["walls"] for p in (w["start"][0], w["end"][0])]
        ys = [p for w in pack_doc["walls"] for p in (w["start"][1], w["end"][1])]
        cx = (min(xs) + max(xs)) / 2
        step = float(self.env.get("HARNESS_LIGHT_GRID_M", "3.0"))
        lights, k = [], 0
        ny = max(1, int(round((max(ys) - min(ys)) / step)))
        for j in range(ny):
            y = min(ys) + (j + 0.5) * (max(ys) - min(ys)) / ny
            lights.append({"name": f"ceil{k}", "type": "point", "pos": [round(cx, 3), round(y, 3), round(cz - 0.15, 3)], "dir": [0, 0, -1],
                           "diffuse": [0.6, 0.6, 0.6], "castshadow": "true"})   # a lamp casts shadows (without them the Blender look is flat and milky)
            k += 1
        src = self.room / "source"
        src.mkdir(exist_ok=True)
        # the photos' light fixtures (S11 photo_lamps.find_lamps: bright blobs back-projected with depth, on the ceiling / upper wall band) are
        # written as fixture OBJECTS with emissive geometry only; the lamps stay the grid above. Reader: s2 api.apply_blend_look.
        from harness.skills.s11_light_colour import photo_lamps
        found = photo_lamps.find_lamps(self.cameras_json, fz, cz, self.room / "evidence" / "look" / "photo_lamps.json")
        fixtures = []
        for x in found["lamps"]:
            c = x["centre"]
            if x["kind"] == "downlight":
                fixtures.append({"name": f"fixture{len(fixtures)}", "kind": "downlight", "pos": [round(c[0], 3), round(c[1], 3), round(cz - 0.004, 3)],
                                 "radius_m": round(min(max(0.5 * float(x["extent_sigma2"][1]), 0.04), 0.12), 3), "frames": x["frames"]})
            elif x["kind"] == "strip":
                ax = x["major_axis"]
                fixtures.append({"name": f"fixture{len(fixtures)}", "kind": "strip", "pos": [round(v, 3) for v in c],
                                 "length_m": round(float(x["extent_sigma2"][-1]), 3), "yaw_deg": round(math.degrees(math.atan2(ax[1], ax[0])), 2), "frames": x["frames"]})
        (src / "fixtures.json").write_text(json.dumps(fixtures, indent=1, sort_keys=True) + "\n")
        (src / "shell.json").write_text(json.dumps(shell, indent=1, sort_keys=True) + "\n")
        (src / "lights.json").write_text(json.dumps(lights, indent=1, sort_keys=True) + "\n")
        ev = self.room / "evidence" / "build"
        ev.mkdir(parents=True, exist_ok=True)
        (ev / "shell_openings.json").write_text(json.dumps(
            {"producer": "harness.orchestrate.run.shell_from_pack", "reader": "loop.report (LOOP_REPORT.md shell line), walk check of the wall objects",
             "rule": f"wall slab removed over the box of every object whose front lies > {SHELL_CUT_TOL_M} m behind the wall surface; back of the pocket "
                     f"{SHELL_BACK_M} m behind the deepest box; ceiling slab at the measured ceiling height", "ceiling_z": cz, "openings": cuts}, indent=1, sort_keys=True) + "\n")
        return {"walls": len(shell["walls"]), "lights": len(lights), "floor_z": fz, "ceiling_z": cz, "openings": len(cuts)}

    def p2(self, round_no=1, reauthor=None):
        from harness.skills.s2_part_mjcf import api as s2
        stage = "P2"
        t0 = time.time()
        bv = standin.builder_view(self.room, self.choices)
        self.mem_start(stage, "builder", bv["build"])
        if bv["skills"] != "on":
            raise RuntimeError("HARNESS_SKILLS=off: the builder gets no skills; this runner needs them on")
        ev = {}
        ops_index = self.room / "evidence" / "measure" / "ops_index.json"
        if round_no == 1 and ops_index.is_file():   # resume: P2 round 1 was started before (budget stop / restart); box requests were already applied - re-applying them would write the same ops files twice (FileExistsError) and patch the room twice
            reqs = []
            ev = {k: v for k, v in json.loads(ops_index.read_text()).items()}
            self.mem_start(stage, "builder", standin.builder_view(self.room, self.choices)["build"])
            sh = self.write_shell()
        elif round_no == 1:
            reqs = [q for q in self.choices.get("measure_requests", [])]
            self.cost(stage, "builder stand-in: reads boxes, files box requests", "builder", time.time() - t0)
            ev = self.p1_return(reqs, stage, getattr(self, "box_asker", "builder"))   # 5b: the planner files the box requests
            (self.room / "evidence" / "measure" / "ops_index.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float))} for k, v in ev.items()}, indent=1, sort_keys=True) + "\n")
            t0 = time.time()
            self.mem_start(stage, "builder", standin.builder_view(self.room, self.choices)["build"])
            sh = self.write_shell()
        else:
            ev = {k: v for k, v in json.loads((self.room / "evidence" / "measure" / "ops_index.json").read_text()).items()}
        self.part_choices(round_no)
        bv = standin.builder_view(self.room, self.choices)
        if bv["order_violations"]:
            raise RuntimeError(f"order rule broken: {bv['order_violations']}")
        state = self.state()
        rows = {o["id"]: o for o in state["objects"]}
        parts = dict(self.choices["parts"])
        if reauthor:
            parts.update(reauthor)
        todo = [i for i in bv["build"] if (reauthor is None or i in reauthor)]
        authored, soft, failed = [], [], []
        adm = self.admission("s2_part_mjcf")
        for oid in todo:
            ch = parts[oid]
            try:
                with commit_program(self.room, oid, (ch.get("args") or {}).get("md5")) if ch.get("part") == s2._program().PART_NAME else contextlib.nullcontext():
                    a, by_s2 = self.author_one(rows[oid], ch, ev)
                    s2.write_fragment(self.room, a["fragment"], state["room"]["version"])
            except Exception as e:  # noqa: BLE001 - a part that cannot be built is reported, never skipped silently
                failed.append({"object": oid, "part": ch["part"], "error": repr(e)[:300]})
                self.log(f"  author {oid} FAILED: {e!r}")
                continue
            (authored if by_s2 else soft).append(a)
            self.dec(stage, "builder", "set_param", object_id=oid,
                     agent={"value": {"part": ch["part"], "args": a["fragment"]["args"], "turn_deg": ch.get("turn_deg", 0)}, "agreed": None, "frames": ch.get("frames", [])},
                     code={"value": {"joints": len(a["joints"]), "mass_kg": a["parts"]["mass_kg"]}, "certainty": "built once by the library call"},
                     final_by="agent", reason=f"{ch.get('why', '')} | {self.why}" + ("" if by_s2 else " | S2 author raised on a flex-only part: written by the runner, no skill_used"),
                     before_version=state["room"]["version"])
        patch = s2.builder_patch(self.room, authored, {"version_md5": adm["version_md5"], "admission_id": adm["admission_id"]} if adm else None)
        md5_op = patch.pop()
        for a in soft:
            oid = a["fragment"]["id"]
            patch += [{"path": ["objects", oid, "parts"], "value": a["parts"]}, {"path": ["objects", oid, "joints"], "value": []}]
        patch.append(md5_op)
        r = store.apply_patch(self.room, "builder", patch)
        (self.room / "evidence" / "build").mkdir(parents=True, exist_ok=True)
        (self.room / "evidence" / "build" / f"p2_round{round_no}.json").write_text(json.dumps(
            {"authored_by_s2": [a["fragment"]["id"] for a in authored], "written_by_runner_flex": [a["fragment"]["id"] for a in soft],
             "failed": failed, "no_part_choice": bv["no_part"], "not_built_reasons": self.choices.get("not_built", {}),
             "state_after": r}, indent=1, sort_keys=True) + "\n")
        self.cost(stage, f"builder stand-in round {round_no}: {len(authored) + len(soft)} parts authored", "builder", time.time() - t0)
        with self.timed(stage, "build_mjcf", "harness"):
            with track.reading("build_mjcf"):
                b = s2.build_mjcf(self.room)
        self.log(f"  build_mjcf v{b['version']} not_built={len(b['not_built'])}")
        for q in getattr(self, "_r2_reqs", []) if round_no > 1 else []:
            # a request must END before its cause stage may close (boundary.stage_end counts open ones)
            self.dec(stage, "builder", "fix_request", request_id=q["request_id"], result="applied", evidence_ids=[f"build/p2_round{round_no}.json"],
                     before_version=state["room"]["version"], after_version=b["version"],
                     reason="re-authored as a trial in a new version; tested by the next whole-room settle and re-checked at P5 on the same frames")
        facts = [{"text": f"round {round_no}: {len(authored)} parts authored through S2, {len(soft)} flex parts written by the runner (S2 author raises on a part without a root body), {len(failed)} failed", "ids": [], "evidence_id": f"build/p2_round{round_no}.json"},
                 {"text": "unit objects without a program or part (not built): " + (", ".join(bv["no_part"]) or "none"), "ids": bv["no_part"], "evidence_id": f"build/p2_round{round_no}.json"},
                 {"text": "program frame: origin = bottom centre of the measured box, front = -y after turn_deg; hinge side counted from the viewer facing the front", "ids": [], "evidence_id": "skills/s2_part_mjcf/program.py"}]
        for oid, ch in parts.items():
            if ch.get("memory") and oid in todo:
                facts.append({"text": ch["memory"], "ids": [oid], "evidence_id": f"source/objects/{oid}.json"})
        self.stage_end(stage, "builder", facts)
        return b

    # ------------------------------------------------------------------ gate check (P4 before P3)
    def gate(self):
        """P4 starts only after P3 has settled this version. Tried on purpose BEFORE P3."""
        from harness.skills.s11_light_colour import look
        out = {"room_version": self.state()["room"]["version"], "settled": self.state().get("settled")}
        try:
            look.gate(self.room)
            out["s11_gate"] = "NOT refused"
        except look.LookRefused as e:
            out["s11_gate"] = f"refused: {e}"
        try:
            store.apply_patch(self.room, "look", [{"path": ["lights"], "value": [{"type": "point", "power_W": 1.0}]}])
            out["store_look_write"] = "NOT refused"
        except store.WriteRefused as e:
            out["store_look_write"] = f"refused: {e}"
        try:
            bb.build(self.room, self.scene_xml(), None, [])
            out["build_blend"] = "NOT refused"
        except bb.BlendRefused as e:
            out["build_blend"] = f"refused: {e}"
        out["pass"] = all(str(out[k]).startswith("refused") for k in ("s11_gate", "store_look_write", "build_blend"))
        p = self.room / "evidence" / "checks" / "p4_gate_before_settle.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
        self.log("gate check:", out["pass"])

    # ------------------------------------------------------------------ P3
    def p3(self, round_no=1):
        import numpy as np
        from harness.skills.s2_part_mjcf import api as s2
        from harness.skills.s3_mujoco_behaviour import api as s3
        stage = "P3"
        seconds = float(self.env.get("HARNESS_SETTLE_S", "5.0"))
        # time (a whole room can sit for hours in one settle): every pass has a wall budget, S3 stops at it
        # and the pass is a recorded FAIL; the run's hard wall cap also ends a pass. Islands settle in parallel
        # processes, then the whole room settles room_s and gives the verdict (S3 _settle_room). [arbitrary] defaults.
        budget = float(self.env.get("HARNESS_P3_BUDGET_S", "900"))
        workers = int(self.env.get("HARNESS_P3_WORKERS", "4"))
        room_s = float(self.env.get("HARNESS_SETTLE_ROOM_S", "1.0"))
        left = lambda: float(self.env.get("HARNESS_WALL_CAP_S", "21600")) - self.active_s() if hasattr(self, "active_s") else math.inf
        built = [o["id"] for o in self.state()["objects"] if o.get("parts")]
        self.mem_start(stage, "physics", built)
        # The kind is not the code table's
        # first kind. Every structure hypothesis (code table candidates + the kind the agent's program builds + on / leaning
        # for a box-less item) runs in MuJoCo on its contact cluster (S3 structure_verify, from the programs as drawn);
        # consistent ones are kept, several = unidentified (kind_status candidate), none = defect with its cause class,
        # routed to its owner in this run (placement -> whole_room below, value -> p3_behaviour, part -> P5 rework list,
        # structure -> the builder applies the chosen variant). No 'fixed' exemption for openings.
        if round_no == 1 and hasattr(self, "props_place"):
            with track.reading("S1"):
                self.props_place(final=False)             # props get their height from the built room before any test
        t0 = time.time()
        with track.reading("build_mjcf"):
            bp = s2.build_mjcf(self.room, out_dir=self.room / "build" / "_structure_hyp" / "mjcf", record=False, structure=False)
        with track.reading("S3"):
            sv = s3.structure_verify(self.room, bp["scene"], workers=max(workers, int(self.env.get("HARNESS_STRUCTURE_WORKERS", "8"))),
                                     budget_s=float(self.env.get("HARNESS_STRUCTURE_BUDGET_S", "180")), log=lambda msg: self.log("  P3", msg),
                                     rebuild=lambda: s2.build_mjcf(self.room, out_dir=self.room / "build" / "_structure_hyp" / "mjcf", record=False, structure=False))
        # the agent proposes structure hypotheses for the
        # objects the test could not settle (S3 revision_scope), gets the failed lines back and revises, <= N rounds;
        # only what the same lines find consistent is kept. Scripted runner: structure_agent() = None -> no loop.
        agent = self.structure_agent(round_no)
        if agent is not None:
            with track.reading("S3"):
                sv = s3.structure_revise(self.room, sv, agent, rounds=int(self.env.get("HARNESS_STRUCTURE_REVISE_ROUNDS", str(s3.REVISE_ROUNDS))),
                                         workers=max(workers, int(self.env.get("HARNESS_STRUCTURE_WORKERS", "8"))),
                                         budget_s=float(self.env.get("HARNESS_STRUCTURE_REVISE_BUDGET_S", "300")), log=lambda msg: self.log("  P3", msg))
            v0 = self.state()["room"]["version"]
            for row in sv["revision"]["decisions"]:
                self.dec(stage, "physics_tester", row["op"], model=self.model, before_version=v0, after_version=v0,
                         **{k: x for k, x in row.items() if k != "op"})
        self._structure_routes = sv["routes"]
        if sv["kinds"]:
            before = self.state()["room"]["version"]
            r = store.apply_patch(self.room, "physics", s3.physics_patch(kinds=sv["kinds"], structure=sv["structure"]))
            for oid, c in sv["kinds"].items():
                self.dec(stage, "physics", "set_kind", object_id=oid, code={"value": c["kind"], "certainty": c["kind_status"]},
                         final_by="code" if c["kind_status"] != "estimated" else "prior", reason=c["why"],
                         evidence_ids=[sv["structure"][oid]["evidence_id"]], before_version=before, after_version=r["version"])
            with track.reading("build_mjcf"):
                s2.build_mjcf(self.room)
        self.cost(stage, f"structure hypotheses in MuJoCo ({sv['jobs']} sub-scenes, {len(sv['kinds'])} objects) + rebuild", "physics", time.time() - t0)
        beh_facts = self.p3_behaviour(round_no, s2, s3)          # material behaviour probes + agent revision
        if round_no == 1 and hasattr(self, "props_place"):
            with track.reading("S1"):
                self.props_place(final=True)              # again on the placed hosts, refusals removed (built below)
        # the scene P3 tests is always built NOW from state + source (MJCF is an output; a resumed run may hold a build made
        # by older builder rules, e.g. before the detail budget). A stored scene that differs is kept beside the new one.
        t0 = time.time()
        old = self.scene_xml()
        old_fp, old_txt = (fingerprint(old), Path(old).read_text()) if Path(old).is_file() else (None, None)
        with track.reading("build_mjcf"):
            b0 = s2.build_mjcf(self.room)
        if old_fp is not None and fingerprint(b0["scene"]) != old_fp:
            keep = Path(b0["scene"]).with_name(f"scene.replaced_{time.strftime('%m%d_%H%M%S')}.xml")
            keep.write_text(old_txt)
            self.log(f"  P3: the stored scene of v{b0['version']} differs from a fresh build of the same state (builder rules changed): rebuilt; old file kept as {keep.name}")
        bud = json.loads(Path(b0["report"]).read_text()).get("detail_budget") or {}
        for oid, row in sorted(bud.items()):
            if row.get("changed"):
                self.log(f"  P3 detail budget: {oid} rank {row['rank']} soft grid {row['asked_spacing']} m ({row['asked_verts']} vertices) -> {row['spacing']} m ({row['verts']})")
        self.cost(stage, f"build_mjcf v{b0['version']} before the settle", "harness", time.time() - t0)
        passes, res, rec = [], None, None
        adm = self.admission("s3_mujoco_behaviour")
        for k in range(MAX_P3_PASSES):
            sc = self.scene_xml()
            fp = fingerprint(sc)
            t0 = time.time()
            pass_budget = min(budget, left())
            if pass_budget <= 0:
                self.log(f"  P3 pass {k + 1}: NOT RUN - the run's hard wall cap is used up")
                passes.append({"pass": k + 1, "not_run": "hard wall cap of the run used up", "over_budget": True, "at_rest": False,
                               "tested_version": self.state()["room"]["version"], "version_after": self.state()["room"]["version"],
                               "max_speed_last_1s_mps": None, "start_overlaps": None, "moving": [], "issues": [], "relations": {},
                               "physics_written": {}, "rebuilt_scene_equals_tested_scene": False, "verdict": "not run", "wall_s": 0.0,
                               "budget_s": 0.0, "plan": None, "settle": {}, "relations_not_tested": [], "relations_test_failed": {}})
                break
            self.log(f"  P3 pass {k + 1} start: settle {seconds:g} s (+ whole room {room_s:g} s), budget {pass_budget:.0f} s wall, {workers} processes")
            with track.reading("S3"):
                res = s3.whole_room(self.room, sc, seconds, budget_s=pass_budget, workers=workers, room_s=room_s,
                                    log=lambda msg: self.log("  P3", msg), every_s=0.05,
                                    relations_budget_s=max(0.0, min(budget, left() - pass_budget)),   # rows get their own budget after the settle
                                    rebuild=lambda: s2.build_mjcf(self.room))   # pre-settle placement moves -> rebuilt room settles
            if res.get("scene_tested") and res["scene_tested"] != str(sc):
                fp = fingerprint(res["scene_tested"])     # the placed rebuild is the tested scene
            rec = res.pop("record")
            n_rel = len([x for x in res["relations"].values()])
            sim = (res["settle"]["sim_done_s"] or 0.0) + 3.0 * (n_rel - len(res["relations_not_tested"]))
            self.sim_s += sim
            self.cost(stage, f"S3 whole_room pass {k + 1} on v{res['version_before']} (settle {res['plan']['mode']} + {n_rel} relation rows)", "physics", time.time() - t0, sim,
                      json.dumps({"verdict": res["verdict"], "budget_s": round(pass_budget, 1), "settle": res["settle"]}))
            t0 = time.time()
            with track.reading("build_mjcf"):
                b = s2.build_mjcf(self.room)
            self.cost(stage, f"build_mjcf v{b['version']} after the write-back", "harness", time.time() - t0)
            same = fingerprint(b["scene"]) == fp
            passes.append({"pass": k + 1, "tested_version": res["version_before"], "version_after": b["version"], "at_rest": res["at_rest"],
                           "max_speed_last_1s_mps": res["max_speed_last_1s_mps"], "start_overlaps": res["start_overlaps"], "moving": res["moving"],
                           "issues": res["issues"], "relations": res["relations"], "physics_written": res["physics_written"],
                           "rebuilt_scene_equals_tested_scene": same, "verdict": res["verdict"], "over_budget": res["over_budget"],
                           "wall_s": res["wall_s"], "budget_s": round(pass_budget, 1), "plan": res["plan"], "settle": res["settle"],
                           "relations_not_tested": res["relations_not_tested"], "relations_test_failed": res.get("relations_test_failed") or {},
                           "start_overlap_pairs": res.get("start_overlap_pairs") or [], "moving_named": res.get("moving_named"),
                           "displaced_named": res.get("displaced_named"),   # free objects whose settled pose moved > 5 cm / turned > 10 deg (reader loop.physics_reading)
                           "rest_old": res.get("rest_old"), "rest_definition": res.get("rest_definition"),
                           "placement": res.get("placement"), "soft_moved": res.get("soft_moved") or []})
            self.log(f"  P3 pass {k + 1}: {'FAIL over the time budget, ' if res['over_budget'] else ''}verdict={res['verdict']} at_rest={res['at_rest']} "
                     f"vmax={res['max_speed_last_1s_mps']} overlaps={res['start_overlaps']} same_scene={same} wall={res['wall_s']} s")
            for rid, err in sorted((res.get("relations_test_failed") or {}).items()):
                self.log(f"  P3 pass {k + 1}: relation test FAILED (row stays candidate, FAIL recorded in evidence): {rid}: {err}")
            if res["relations_not_tested"]:
                self.log(f"  P3 pass {k + 1}: relation rows NOT tested inside the budget (stay candidate): {', '.join(res['relations_not_tested'])}")
            if same or res["over_budget"]:
                break
        # poses for Blender + the MP4 = the settle S3 just ran (no second simulation). A pass that never ran or that
        # went over budget / diverged before the whole-room settle has no end pose: the start pose is written and said so.
        v = self.state()["room"]["version"]
        d = self.room / "evidence" / "tests" / "_room"
        d.mkdir(parents=True, exist_ok=True)
        info = dict((res or {}).get("settle") or {}, source="the settle of the last S3 pass")
        if rec is None or rec["qpos"] is None:
            import mujoco as mj
            m0 = mj.MjModel.from_xml_path(str(self.scene_xml()))
            rec = {"qpos": m0.qpos0.copy(), "track": None}
            info["source"] = "START POSE (no settle end state: the pass did not run or failed) - not a settled pose"
        elif len(rec["qpos"]) != mj_nq(self.scene_xml()):
            raise RuntimeError("P3: the delivered scene has another qpos size than the settled one")
        np.save(d / f"settled_qpos.v{v}.npy", rec["qpos"])
        np.savez_compressed(d / f"settle_track.v{v}.npz", qpos=np.asarray(rec["track"] if rec["track"] is not None else [rec["qpos"]], np.float32))
        # the delivered file carries the settled pose (<keyframe> "settled" + the MuJoCo build), written by the
        # one builder from the file just saved; S2 load_delivered() is the loader that checks the build and starts there
        t0 = time.time()
        with track.reading("build_mjcf"):
            bk = s2.build_mjcf(self.room)
        kf = json.loads(Path(bk["report"]).read_text()).get("settled_keyframe") or {}
        info["delivered_keyframe"] = kf
        self.cost(stage, f"build_mjcf v{bk['version']} with the settled keyframe ({'written' if kf.get('written') else 'NOT written: ' + str(kf.get('why'))})", "harness", time.time() - t0)
        info.setdefault("rtf", None); info.setdefault("nflexvert", None)
        # articulation with the neighbours present (a door or drawer can be
        # jammed by its neighbours): every limited joint swept over its range on the settled pose.
        # Reader: physics_reading (loop.py) -> physics tester -> part_wrong / box_wrong -> P2 / P1 rework; the
        # blocked rows are also facts of this stage's memory with the object id (the builder / measure role input).
        t0 = time.time()
        art_id = f"tests/_room/articulation.v{v}.json"
        if left() > 120:
            art = s3.articulation(self.scene_xml(), rec["qpos"])
        else:
            art = {"test": "articulation", "not_run": "hard wall cap of the run nearly used up", "per_joint": {}, "blocked": None, "joints": None}
        (d / f"articulation.v{v}.json").write_text(json.dumps(art, indent=1, sort_keys=True, default=str) + "\n")
        self.cost(stage, f"S3 articulation sweep on v{v} ({art.get('joints')} joints, {art.get('blocked')} blocked)", "physics", time.time() - t0)
        # doors / drawers the settle moved off their built pose, with the closed-pose overlap that pushed them
        # (reader: loop.physics_reading + review input "joints_moved_in_settle"; the delivered key resets them, S2)
        drift = s3.joint_drift(self.scene_xml(), rec["qpos"], art=art) if art.get("per_joint") else {"rows": {}, "n": 0, "not_run": art.get("not_run")}
        (d / f"joint_drift.v{v}.json").write_text(json.dumps(drift, indent=1, sort_keys=True, default=str) + "\n")
        if adm:
            patch = []
            for o in self.state()["objects"]:
                if o.get("parts"):
                    su = [x for x in o.get("skill_used", []) if x["skill"] != "s3_mujoco_behaviour"]
                    patch.append({"path": ["objects", o["id"], "skill_used"], "value": su + [{"skill": "s3_mujoco_behaviour", "version_md5": adm["version_md5"], "admission_id": adm["admission_id"]}]})
            store.apply_patch(self.room, "physics", patch)
        art_rows = {j: {k: r[k] for k in ("object", "type", "blocked_at", "pairs")} for j, r in sorted(art["per_joint"].items()) if r["blocked_at"] is not None}
        doc = {"round": round_no, "passes": passes, "settle_record": info, "kinds_set": sv["kinds"], "structure_routes": sv["routes"],
               "joint_drift": {"evidence_id": f"tests/_room/joint_drift.v{v}.json", "rows": drift["rows"]},
               "articulation": {"evidence_id": art_id, "joints": art.get("joints"), "blocked": art.get("blocked"), "not_run": art.get("not_run"), "blocked_rows": art_rows},
               "time": {"budget_s_per_pass": budget, "workers": workers, "settle_s": seconds, "room_settle_s": room_s},
               "final_scene_fingerprint": fingerprint(self.scene_xml()), "version": v,
               "finding": "S3 whole_room always writes relation / settled values through the single writer, which bumps room.version; "
                          "the runner rebuilds and accepts the settle when the rebuilt scene equals the tested one (model name aside)"}
        (self.room / "evidence" / "tests" / "_room" / f"p3_round{round_no}.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
        last = passes[-1]
        if last.get("over_budget"):
            facts0 = [{"text": f"round {round_no}: P3 FAIL - the whole-room pass went over its time budget ({last.get('budget_s', budget)} s wall; {last.get('not_run') or last.get('verdict')}): "
                               f"the room is NOT settled, relation rows not tested: {', '.join(last.get('relations_not_tested') or []) or 'none'}", "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"}]
        elif last.get("relations_not_tested"):
            facts0 = [{"text": f"round {round_no}: relation rows NOT tested inside the P3 time budget ({last.get('budget_s', budget)} s wall), they stay candidate: "
                               + ", ".join(last["relations_not_tested"]), "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"}]
        else:
            facts0 = []
        if last.get("relations_test_failed"):                 # a raising relation test = a FAIL fact for the physics tester, never a crash
            facts0.append({"text": f"round {round_no}: relation tests FAILED (code error; rows stay candidate): "
                                   + "; ".join(f"{k}: {v}" for k, v in sorted(last["relations_test_failed"].items())),
                           "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"})
        facts = facts0 + [{"text": f"round {round_no}: whole-room settle {seconds} s on v{last['tested_version']}: at_rest = {last['at_rest']}, max speed in the last second {last['max_speed_last_1s_mps']} m/s (S3 line 0.01)", "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"},
                 {"text": "still moving at the end of the settle: " + (", ".join(last["moving"]) or "none"), "ids": [i for i in last["moving"] if i in built], "evidence_id": f"tests/_room/p3_round{round_no}.json"},
                 {"text": f"start overlaps between different objects: {last['start_overlaps']} pairs (evidence per object start_overlap.*)", "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"},
                 {"text": "relation tests: " + ", ".join(f"{k} = {v}" for k, v in sorted(last["relations"].items())), "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"},
                 {"text": f"kinds from the structure test (evidence tests/_room/structure.json); real-time factor of the settle {info['rtf']} with {info['nflexvert']} flex vertices", "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"},
                 {"text": f"S3 issues on the last pass: {len(last['issues'])} (" + ", ".join(sorted({i['what'] for i in last['issues']})) + ")", "ids": [], "evidence_id": f"tests/_room/p3_round{round_no}.json"}]
        for oid in sorted({r["object"] for r in art_rows.values()}):
            rows = [(j, r) for j, r in art_rows.items() if r["object"] == oid]
            facts.append({"text": f"round {round_no}: {oid} moving parts blocked by neighbours (articulation sweep, settled pose): " + "; ".join(
                f"{j.split('/')[-1]} stops at {int(round(100 * r['blocked_at']))} % of its range, {p['moving_geom'].split('/')[-1]} in {p['other_geom']} {1000 * p['depth_m']:.0f} mm at {p['where']} (object frame, m)"
                for j, r in rows for p in r["pairs"][:1]), "ids": [oid] if oid in built else [], "evidence_id": art_id})
        deep = [x for x in (last.get("start_overlap_pairs") or []) if x["depth_m"] >= 0.01]
        if deep:                                            # deep start overlaps with both ids (free bodies too)
            facts.append({"text": f"round {round_no}: deep start overlaps (>= 1 cm, block motion and pulls): " + "; ".join(
                f"{x['a']} in {x['b']} {100 * x['depth_m']:.1f} cm" for x in deep[:10]),
                "ids": sorted({i for x in deep[:10] for i in (x["a"], x["b"]) if i in built}), "evidence_id": f"tests/_room/p3_round{round_no}.json"})
        for p_ in passes:                                   # pre-settle placement moves / deep pairs not moved, both ids
            for x in (p_.get("placement") or {}).get("facts") or []:
                ids_ = sorted({i for i in (x["a"], x["b"], x.get("moved")) if i and i in built} | {i for i in (x.get("also_moved") or {}) if i in built})
                if x.get("moved"):
                    txt = (f"round {round_no}: placement (pre-settle): {x['moved']} moved {100 * float(np.linalg.norm(x['move_m'])):.1f} cm "
                           f"out of {x['b'] if x['moved'] == x['a'] else x['a']} ({x['a']} in {x['b']} {100 * x['depth_m']:.1f} cm, " + (f"after {100 * x['depth_after_m']:.1f} cm)" if x.get("depth_after_m") is not None else f"joint envelope {x.get('envelope', '?')} at {x.get('at', '?')})")
                           + ("; also moved " + ", ".join(f"{k} {100 * float(np.linalg.norm(v)):.1f} cm" for k, v in x["also_moved"].items()) if x.get("also_moved") else "")
                           + " - the measured pose is off by this much: P1 / P2 to check")
                else:
                    txt = (f"round {round_no}: placement (pre-settle): {x['a']} in {x['b']} {100 * x['depth_m']:.1f} cm NOT moved ("
                           + "; ".join(x.get("not_moved") or [])[:300] + ") - P1 / P2 rework")
                facts.append({"text": txt, "ids": ids_, "evidence_id": "tests/_room/placement.json"})
        if last.get("soft_moved"):                          # soft parts the settle moved / turned as a whole
            facts.append({"text": f"round {round_no}: soft parts moved as a whole in the settle (drawn pose not supported): " + "; ".join(
                f"{x['flex']} {100 * x['shift_m']:.0f} cm, {x['turn_deg']:.0f} deg" for x in last["soft_moved"][:8]),
                "ids": sorted({x["object"] for x in last["soft_moved"][:8] if x["object"] in built}), "evidence_id": f"tests/_room/p3_round{round_no}.json"})
        pl = last.get("plan") or {}                         # soft overlaps the start clear did not move (S3 _soft_start_clear)
        soft_left = sorted((x for ss in [pl.get("soft_start")] + [r_.get("soft_start") for r_ in pl.get("island_results") or []]
                            for x in (ss or {}).get("left_inside_pairs") or []), key=lambda x: -x["depth_m"])
        if soft_left:
            facts.append({"text": f"round {round_no}: soft parts left inside rigid parts at the start (not moved: own frame / move cap / rounds): " + "; ".join(
                f"{x['flex']} in {x['other_geom']} {100 * x['depth_m']:.1f} cm ({x['why']})" for x in soft_left[:10]),
                "ids": sorted({i for x in soft_left[:10] for i in (x["object"], x["other_object"]) if i in built}), "evidence_id": f"tests/_room/p3_round{round_no}.json"})
        for oid in sorted({r["object"] for r in drift["rows"].values()}):
            rows = [(j, r) for j, r in drift["rows"].items() if r["object"] == oid]
            facts.append({"text": f"round {round_no}: {oid} moving parts LEFT their built pose in the settle: " + "; ".join(
                f"{j.split('/')[-1]} moved {r['moved']} {r['unit']}" + (f", closed it stands in {r['closed_pose_pairs'][0]['other_geom']} {1000 * r['closed_pose_pairs'][0]['depth_m']:.0f} mm" if r["closed_pose_pairs"] else "")
                for j, r in rows), "ids": [oid] if oid in built else [], "evidence_id": f"tests/_room/joint_drift.v{v}.json"})
        facts += beh_facts
        self.stage_end(stage, "physics", facts)
        if last.get("over_budget"):
            # recorded above (p3_round file, settle evidence, shared memory); the version is NOT marked settled, so the
            # look stage must not start: the run stops here with a clear exit instead of hanging or going on unsettled
            raise P3OverBudget(facts0[0]["text"])

    # ------------------------------------------------------------------ P3 material behaviour
    def structure_agent(self, round_no):
        """The proposer of structure hypotheses (S3 structure_revise): None here (scripted runner: structure test
        only, no proposals); the agent run (loop.AgentRun) returns the physics tester (one batched call per round)."""
        return None

    def behaviour_agent(self, round_no):
        """The reviser of the behaviour loop: None here (scripted runner: probes + flags only, no revision); the agent run
        (loop.AgentRun) returns the physics tester (one batched call per iteration)."""
        return None

    def p3_behaviour(self, round_no, s2, s3) -> list:
        """Does a mattress give when pressed, does a cushion behave like a cushion and not like rubber: material numbers are
        tested and revised in simulation before the settle: S3 behaviour_loop (probes of every soft object and
        free object with a reference range, each in its own sub-scene; flags; agent revision; re-probe; keep if
        closer; <= 2 iterations, HARNESS_BEHAVIOUR_BUDGET_S wall). Accepted numbers -> state physics (test_fit) ->
        rebuild. Not run when the run's 2 h wall target (HARNESS_WALL_TARGET_S) is passed. -> facts for P3 memory."""
        stage, ev = "P3", f"tests/_room/behaviour/loop.json"
        budget = float(self.env.get("HARNESS_BEHAVIOUR_BUDGET_S", "300"))
        target = float(self.env.get("HARNESS_WALL_TARGET_S", "7200"))
        used = self.active_s() if hasattr(self, "active_s") else 0.0
        if used + budget > target:
            txt = f"round {round_no}: material behaviour loop NOT RUN - {used:.0f} s used + its {budget:.0f} s budget passes the wall target {target:.0f} s"
            self.log("  " + txt)
            return [{"text": txt, "ids": [], "evidence_id": ev}]
        t0 = time.time()
        st = self.state()
        labels = {o["id"]: o.get("label", "") for o in st["objects"]}
        agent = self.behaviour_agent(round_no)
        res = s3.behaviour_loop(self.room, self.scene_xml(), agent or (lambda req, imgs: {"set": {}}), labels=labels,
                                budget_s=budget, max_iter=2 if agent else 1,
                                workers=int(self.env.get("HARNESS_P3_WORKERS", "4")), log=lambda m: self.log("  P3", m),
                                force_flag={o: "structure test: as built inconsistent (value class)" for o in (getattr(self, "_structure_routes", None) or {}).get("value", [])})
        if res["physics"]:
            before = st["room"]["version"]
            r = store.apply_patch(self.room, "physics", s3.physics_patch(physics=res["physics"]))
            for oid, vals in sorted(res["physics"].items()):
                self.dec(stage, "physics", "set_param", object_id=oid, code={"value": {k: v["v"] for k, v in vals.items()}, "certainty": "test_fit"},
                         final_by="code", reason="closer to the reference ranges after re-probe (evidence tests/_room/behaviour)",
                         before_version=before, after_version=r["version"])
            with track.reading("build_mjcf"):
                s2.build_mjcf(self.room)
        self.cost(stage, f"S3 behaviour loop ({len(res['iterations'])} iteration(s), {len(res['physics'])} objects changed)", "physics", time.time() - t0)
        after = res["sheet_after"]["rows"]
        still = {k: [c["quantity"] for c in r["check"] if not c["ok"]] for k, r in after.items() if r["flagged"]}
        facts = [{"text": f"round {round_no}: material behaviour probes: {len(after)} rows, {sum(r['flagged'] for r in res['sheet_before']['rows'].values())} outside the reference ranges before, "
                          f"{len(still)} after {len([i for i in res['iterations'] if 'kept' in i])} revision(s) ({res['wall_s']} s)", "ids": [], "evidence_id": ev}]
        for k, q in sorted(still.items())[:12]:
            oid = after[k]["object"]
            facts.append({"text": f"round {round_no}: {k} still outside its reference range: {', '.join(q)}", "ids": [oid], "evidence_id": ev})
        for it in res["iterations"]:
            if it.get("not_run"):
                facts.append({"text": f"round {round_no}: behaviour iteration {it['iteration']} not run: {it['not_run']}", "ids": [], "evidence_id": ev})
        return facts

    # ------------------------------------------------------------------ P4
    def p4(self, round_no=1):
        import numpy as np
        from harness.skills.s11_light_colour import look
        from harness.skills.s2_part_mjcf import api as s2
        stage = "P4"
        state = look.gate(self.room)                         # refuses unless settled.on_version == room.version
        v = state["room"]["version"]
        ids = {o["id"] for o in state["objects"]}
        self.mem_start(stage, "look", [o["id"] for o in state["objects"] if o.get("parts")])
        bb.install_flex_export()
        sc = self.scene_xml()
        q = np.load(self.room / "evidence" / "tests" / "_room" / f"settled_qpos.v{v}.npy")
        work = self.room / "evidence" / "look" / f"fit_v{v}"
        work.mkdir(parents=True, exist_ok=True)
        stale = [o["id"] for o in state["objects"] if (o.get("look") or {}).get("stale")]
        frames = self.rule_frames("fit")                         # by rule from the room state, never a judge frame
        cams_doc = json.loads(self.cameras_json.read_text())
        cams_doc["cameras"] = [c for c in cams_doc["cameras"] if str(c["frame"]) in frames]
        (work / "cameras_fit.json").write_text(json.dumps(cams_doc))
        t0 = time.time()
        # a light fit of a not admitted S11 is not applied at render (render() below), so the
        # colours are fitted under the lighting the render uses: lamps not fitted, one common level (build_blend.fit_lighting)
        # lamps not fitted -> their one common level from the whole scan (build_blend.level_input, the
        # frames of the MJCF exposure), not from the fit frames; render() below uses the same level (fit_lighting)
        fit = look.fit_scene(sc, work / "cameras_fit.json", None, self.wh, work, samples=int(self.env.get("HARNESS_FIT_SAMPLES", "32")), qpos=q,
                             fit_lights=self.admission("s11_light_colour") is not None,
                             level=None if self.admission("s11_light_colour") is not None else bb.level_input(self.cameras_json))
        lk = json.loads(Path(fit["look_json"]).read_text())
        ev_id = f"look/fit_v{v}/look.json"
        s2o = {name: bb.object_of(name, ids) for name in lk["albedo"]}
        s2o = {k: o for k, o in s2o.items() if o}
        prev = {o["id"]: o["look"] for o in state["objects"] if o.get("look") and not o["look"].get("stale")}
        if round_no == 1 or not state.get("lights"):
            patch = look.state_patch(lk, s2o, ev_id)
            refit = sorted(set(s2o.values()))
        else:
            # lights are fitted once per room: the old values are written again (re-stamped on this version), and only
            # the objects whose look went stale take the new fit; the others keep their values (re-stamped too -
            # store.delivery_ready asks every look to carry the delivered version: FINDING, see checks)
            patch = [{"path": ["lights"], "value": [{k: x for k, x in li.items() if k not in ("fitted_on_version", "stale")} for li in state["lights"]]}]
            new = look.state_patch(lk, s2o, ev_id, refit_objects=stale)[1:]
            patch += new
            for oid, lo in sorted(prev.items()):
                for key in ("albedo", "roughness", "transmission"):
                    if lo.get(key) is not None:
                        patch.append({"path": ["objects", oid, "look", key], "value": lo[key]})
            refit = stale = sorted(set(stale) | set(getattr(self, "_refit_extra", [])))   # + objects of a P4 fix_request (loop.py)
        r = store.apply_patch(self.room, "look", patch)
        for oid in refit:
            self.dec(stage, "look", "set_look", object_id=oid, code={"value": "albedo / transmission from the S11 fit", "certainty": "estimated (S11 not admitted)"},
                     final_by="code", evidence_ids=[ev_id], before_version=v, after_version=r["version"],
                     reason=f"round {round_no}: region error {fit['error_before']:.2f} -> {fit['error_after']:.2f}")
        self.cost(stage, f"S11 fit round {round_no} ({len(frames)} frames, {fit['regions']} regions) + look write", "look", time.time() - t0)
        t0 = time.time()
        bdoc = self.render(tag=f"r{round_no}")
        self.cost(stage, f"build_blend v{v}: Cycles renders of the settled version", "harness", time.time() - t0)
        # the delivered MJCF of this version takes the render's colours / finish / lamp strengths
        # (s2.apply_blend_look; the default MuJoCo viewer shows what the Blender render shows, within its renderer)
        # textures: one tileable material per
        # surface group from one clean scan crop (S11 pbr, 0 calls) -> look record rows -> this MJCF (s2.apply_blend_look)
        t0 = time.time()
        from harness.skills.s11_light_colour import pbr as s11_pbr
        pb = self.room / "evidence" / "look" / f"pbr_v{v}"
        mj_dir = self.room / "build" / f"v{v}" / "mjcf"
        # shell groups take a library set by material class from one
        # material_reader look per batch of groups (<= pbr.SHELL_CALLS_MAX calls); no agent (stand-in run) -> shell stays flat
        ag = getattr(self, "ag", None)
        ask = (lambda tag, body, imgs, chk: ag.ask("material_reader", tag, body, images=imgs, check=chk)) if ag is not None else None
        tdoc = s11_pbr.make_textures(mj_dir / "scene.xml", self.room / "evidence" / "tests" / "_room" / f"settled_qpos.v{v}.npy",
                                     self.cameras_json, pb, look_json=mj_dir / "look_linear.json", ask=ask)
        self.cost(stage, f"S11 pbr v{v}: {len(tdoc['groups'])} tileable materials from clean scan crops ({len(tdoc.get('flat', []))} groups kept flat)", "look", time.time() - t0)
        t0 = time.time()
        with track.reading("build_mjcf"):
            mlook = s2.apply_blend_look(self.room, bdoc["look_file"], pbr_tiles=pb / "tiles.json")
        self.cost(stage, f"MJCF v{v} look from the render ({mlook['finish']['geoms_coloured_from_blend']} geoms coloured, {mlook['lights']['lamps']} lamps, {mlook.get('textures', {}).get('textured_geoms', 0)} geoms textured)", "harness", time.time() - t0)
        facts = [{"text": f"round {round_no}: S11 (NOT admitted) fit on frames {','.join(frames)} (lamp level: {len((fit.get('level') or {}).get('frames') or []) or 'fit regions'} whole-scan frames): region error {fit['error_before']:.2f} -> lights {fit['error_after_lights']:.2f} -> colours {fit['error_after']:.2f}" + ("; lights reverted" if fit.get("lights_reverted") else "") + ("" if fit.get("lights_fitted", True) else "; lamps NOT fitted (S11 not admitted): colours fitted under the render's lighting"), "ids": [], "evidence_id": ev_id},
                 {"text": "light powers are relative to the unknown photo exposure (estimated); one mean albedo per object; cloth surfaces added to the export by the runner (S11 exports rigid geoms only)", "ids": [], "evidence_id": ev_id},
                 {"text": f"look written for {len(refit)} objects on v{v}" + (f"; refit because stale: {', '.join(stale)}" if round_no > 1 else ""), "ids": refit[:8], "evidence_id": ev_id}]
        self.stage_end(stage, "look", facts)

    def rule_frames(self, use):
        """Frames for the light / colour fit ("fit") and the P4 check renders ("figure") by a rule from the room state
        (no hand-picked frame numbers): the frames that see the built objects best
        (views.coverage_frames), never a frame of the final judge (HARNESS_JUDGE_FRAMES_FROM). Counts =
        HARNESS_FIT_N / HARNESS_FIGURE_N. The first choice is kept for the
        whole run in evidence/views/rule_frames.json (the same frames in every round; reader: figure.py too).
        "fit" = look.pick_fit_frames (frames spread over the scan by the colour units they see -
        walls / floor / ceiling included; HARNESS_FIT_N, default look.FIT_FRAMES_N) instead of object coverage."""
        from harness.skills.s11_light_colour import look
        from . import views
        f = self.room / "evidence" / "views" / "rule_frames.json"
        doc = json.loads(f.read_text()) if f.is_file() else {}
        if use not in doc:
            cams, rot, _ = views.load_cameras(self.cameras_json)
            jf = self.env.get("HARNESS_JUDGE_FRAMES_FROM")
            judge = views.judge_frames(jf)[0] if jf else set()
            objs = [o for o in self.state()["objects"] if o.get("parts") and o.get("pose") and o.get("size")]
            k = int(self.env.get("HARNESS_FIT_N" if use == "fit" else "HARNESS_FIGURE_N", str(look.FIT_FRAMES_N) if use == "fit" else "2"))
            if use == "fit":
                import numpy as np
                v = self.state()["room"]["version"]
                bb.install_flex_export()
                picked, info = look.pick_fit_frames(self.scene_xml(), self.cameras_json, views.build_frames(cams, judge), k,
                                                    self.room / "evidence" / "views" / "fit_pick",
                                                    qpos=np.load(self.room / "evidence" / "tests" / "_room" / f"settled_qpos.v{v}.npy"))
                doc[use] = [str(x) for x in picked]
                doc["fit_rule"] = info
            else:
                doc[use] = [str(x) for x in views.coverage_frames(objs, cams, rot, views.build_frames(cams, judge), k)]
            doc.setdefault("rule", "views.coverage_frames over the built objects, judge frames excluded")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(doc, indent=1) + "\n")
        return list(doc[use])

    def render(self, tag):
        import numpy as np
        state = self.state()
        v = state["room"]["version"]
        q = np.load(self.room / "evidence" / "tests" / "_room" / f"settled_qpos.v{v}.npy")
        frames = self.rule_frames("figure")                      # by rule from the room state
        cams = bb.scan_cameras(self.cameras_json, frames, self.wh)
        built = [o for o in state["objects"] if o.get("parts")]
        cen = np.mean([[o["pose"][i][3] for i in range(3)] for o in built], 0)
        shell = json.loads((self.room / "source" / "shell.json").read_text())
        fz = shell["floor"]["z"]
        cz = (shell.get("ceiling") or {}).get("z")           # a top view starts under the ceiling slab (camera clip), else it shows the slab

        def top(name, pos, target, fov):
            c = bb.extra_camera(name, pos, target, fov, self.wh)
            if cz is not None and pos[2] > cz:
                c["clip_start"] = round(pos[2] - cz + 0.02, 4)
            return c
        for name, ids in self.top_units().items():
            pts = np.array([[o["pose"][i][3] for i in range(3)] for o in built if o["id"] in ids])
            if len(pts):
                c = pts.mean(0)
                cams.append(top(f"top_{name}", [c[0], c[1] - 0.01, fz + 6.0], [c[0], c[1], fz], 50.0))
        cams.append(top("top_room", [cen[0], cen[1] - 0.01, fz + 14.0], [cen[0], cen[1], fz], 55.0))
        # a light fit of a skill version that is NOT admitted is not applied: the lamps of the source at one common
        # level (build_blend base lighting); the fit frames give that level
        fitted = self.admission("s11_light_colour") is not None
        level = None
        if not fitted:
            # the whole-scan level frames (build_blend.level_input), the same as the fit's level
            level = bb.level_input(self.cameras_json)   # MJCF exposure (s2 apply_blend_look)
        with track.reading("build_blend"):
            doc = bb.build(self.room, self.scene_xml(), q, cams, exposure=float(self.env.get("HARNESS_EXPOSURE", "1.0")),
                           samples=int(self.env.get("HARNESS_RENDER_SAMPLES", "64")), tag=tag, fitted_lights=fitted, level=level)
        return doc

    # ------------------------------------------------------------------ P5
    def p5(self, round_no=1):
        key = "p5" if round_no == 1 else f"p5_round{round_no}"
        self.choices = standin.load_choices(self.choices_path)
        ver = self.choices.get(key)
        if not ver:
            self.log(f"STOP: step p5 round {round_no} needs the checker stand-in's verdicts (choices['{key}']), written by a person "
                     f"after looking at <room>/build/v<N>/blend/*.png next to the photos")
            return False
        stage = "P5"
        t0 = time.time()
        state = self.state()
        ready = store.delivery_ready(state, self.room)
        v = state["room"]["version"]
        if ver.get("on_version") != v:
            raise RuntimeError(f"verdicts were written for v{ver.get('on_version')}, the room is v{v}")
        self.mem_start(stage, "checker", list(ver["objects"]))
        pv = standin.planner_view(self.room, self.choices)
        na = json.loads((self.room / "evidence" / "not_admitted.json").read_text())
        patch, n = [], {}
        for o in state["objects"]:
            vd = ver["objects"].get(o["id"])
            if vd is None:
                es, why, fr = ("not_attempted_budget", "outside the units of the choices file", []) if not o.get("parts") else ("not_checked", "built but no verdict in the file", [])
            else:
                es, why, fr = vd["end_state"], vd["why"], vd.get("frames", [])
                if es == "ok" and na:
                    es, why = "estimated", why + " | not 'ok': " + ", ".join(sorted(na)) + " not admitted"
            if es not in schema.END_STATES:
                raise ValueError(es)
            patch.append({"path": ["objects", o["id"], "end_state"], "value": es})
            n[es] = n.get(es, 0) + 1
            self.dec(stage, "checker", "end_state", object_id=o["id"], agent={"value": es, "agreed": None, "frames": fr}, final_by="agent" if vd else "code",
                     reason=f"{why} | {self.why if vd else 'rule'}", before_version=v, after_version=v)
        for d in state["user_defects"]:
            vd = ver.get("defects", {}).get(d["id"])
            if vd:
                patch += [{"path": ["user_defects", d["id"], "end_state"], "value": vd["end_state"]},
                          {"path": ["user_defects", d["id"], "frames"], "value": [str(f) for f in vd.get("frames", [])]}]
                self.dec(stage, "checker", "end_state", object_id=d["id"], agent={"value": vd["end_state"], "agreed": None, "frames": vd.get("frames", [])},
                         final_by="agent", reason=f"{vd['why']} | {self.why}", before_version=v, after_version=v)
            elif d["end_state"] == "unmapped" and d.get("object_ids"):
                patch.append({"path": ["user_defects", d["id"], "end_state"], "value": "not_checked"})
            elif d["end_state"] == "unmapped":
                patch.append({"path": ["user_defects", d["id"], "end_state"], "value": "not_attempted_budget"})
        store.apply_patch(self.room, "checker", patch)
        reqs = ver.get("fix_requests", [])
        for q in reqs:
            self.dec(stage, "checker", "fix_request", request_id=q["request_id"], object_id=q["object"],
                     agent={"value": q["change"], "agreed": None, "frames": q.get("frames", [])},
                     reason=f"{q['why']} | to cause stage {q['cause_stage']} | {self.why}")
        doc = {"round": round_no, "on_version": v, "delivery_ready_reasons_before_verdicts": ready, "end_states": n,
               "fix_requests": [q["request_id"] for q in reqs], "planner_view": pv,
               "note": "S12 is not admitted and its vision wrap is not built: verdicts = a person looking at the renders, read from the choices file"}
        (self.room / "evidence" / "photo").mkdir(parents=True, exist_ok=True)
        (self.room / "evidence" / "photo" / f"p5_round{round_no}.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        self.cost(stage, f"checker stand-in round {round_no}: {len(ver['objects'])} object verdicts, {len(reqs)} fix requests", "checker", time.time() - t0)
        # a request raised at P5 must END before the stage may close: P5 stays open across the return
        self.pending_p5 = (round_no, reqs, n, ready)
        if not reqs:
            self.p5_close(round_no, n, ready, [])
        return True

    def p5_close(self, round_no, n, ready, ended):
        facts = [{"text": f"round {round_no}: end states " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())), "ids": [], "evidence_id": f"photo/p5_round{round_no}.json"},
                 {"text": "delivery check before the verdicts: " + ("ready" if not ready else f"{len(ready)} reasons, first: {ready[0]}"), "ids": [], "evidence_id": f"photo/p5_round{round_no}.json"},
                 {"text": "verdicts come from a person's look at Cycles renders next to the photos (S12 not admitted, no vision call)", "ids": [], "evidence_id": f"photo/p5_round{round_no}.json"}]
        if ended:
            facts.append({"text": "fix requests of this round and their ends: " + ", ".join(ended), "ids": [], "evidence_id": "decisions.jsonl"})
        self.stage_end("P5", "checker", facts)

    def p2_r2(self):
        """Round 2: the P5 requests go to their cause stage (here P2: parts). A builder write-back bumps the version
        and must mark the object's fitted look stale."""
        ver = self.choices["p5"]
        reqs = [q for q in ver.get("fix_requests", []) if q["cause_stage"] == "P2"]
        other = [q for q in ver.get("fix_requests", []) if q["cause_stage"] != "P2"]
        if not ver.get("fix_requests"):
            self.log("no P5 fix request: round 2 not needed")
            return
        before = self.state()
        re = {q["object"]: dict(self.choices["parts"][q["object"]], **q["change"]) for q in reqs}
        self._r2_reqs = reqs
        ended_rows = [r for r in decisions.read(self.room) if r["op"] == "fix_request" and r.get("result") and r["request_id"] in {q["request_id"] for q in reqs}]
        if ended_rows:
            # resume: the re-author + build already happened and the request rows are ended; only the stage end was
            # refused (run_02 log). Nothing is authored twice; 'before' = the saved version the write-back started from.
            before = store.load_version(self.room, ended_rows[0]["before_version"])
            self.mem_start("P2", "builder", list(re))
            self.stage_end("P2", "builder", [{"text": "round 2: " + ", ".join(sorted(re)) + " re-authored on a P5 request (rows / shelves changed); its fitted look went stale", "ids": sorted(re), "evidence_id": "build/p2_round2.json"}])
        else:
            self.p2(round_no=2, reauthor=re)
        after = self.state()
        stale = sorted(o["id"] for o in after["objects"] if (o.get("look") or {}).get("stale"))
        chk = {"requests": [q["request_id"] for q in reqs], "version_before": before["room"]["version"], "version_after": after["room"]["version"],
               "rewritten_objects": sorted(re), "look_stale_after_write_back": stale,
               "pass_stale_exactly_rewritten": stale == sorted(o for o in re if any(x["id"] == o and x.get("look") for x in before["objects"])),
               "delivery_ready_reasons": store.delivery_ready(after, self.room),
               "md5_source_changed": before["room"].get("md5_source") != after["room"].get("md5_source"),
               "build_md5_source_equals_state": json.loads((self.room / "build" / f"v{after['room']['mjcf_version']}" / "mjcf" / "BUILD.json").read_text()).get("md5_source") == after["room"].get("md5_source"),
               "look_gate_open_after_write_back": store.look_may_start(after)}
        (self.room / "evidence" / "checks" / "stale_by_write_back.json").write_text(json.dumps(chk, indent=1, sort_keys=True) + "\n")
        ended = [f"{q['request_id']} applied" for q in reqs]
        for q in other:
            self.dec("P5", "checker", "fix_request", request_id=q["request_id"], result="refused", evidence_ids=["checks/stale_by_write_back.json"],
                     reason=f"no owner code for cause stage {q['cause_stage']}")
            ended.append(f"{q['request_id']} refused (no owner)")
        rn, _, n, ready = getattr(self, "pending_p5", (1, [], {}, []))
        self.p5_close(1, n or json.loads((self.room / "evidence" / "photo" / "p5_round1.json").read_text())["end_states"],
                      ready or json.loads((self.room / "evidence" / "photo" / "p5_round1.json").read_text())["delivery_ready_reasons_before_verdicts"], ended)

    # ------------------------------------------------------------------ driver
    def go(self, until=None):
        r2 = bool((self.choices.get("p5") or {}).get("fix_requests"))
        for step in STEPS:
            if step in self.done:
                continue
            if step.endswith("_r2") and not (self.choices.get("p5") or {}).get("fix_requests"):
                continue
            self.log(f"=== step {step}")
            if step == "p0":
                self.p0()
            elif step == "p1":
                self.p1()
            elif step == "p2":
                self.p2()
            elif step == "gate":
                self.gate()
            elif step == "p3":
                self.p3(1)
            elif step == "p4":
                self.p4(1)
            elif step == "p5":
                if not self.p5(1):
                    return False
            elif step == "p2_r2":
                self.p2_r2()
            elif step == "p3_r2":
                self.p3(2)
            elif step == "p4_r2":
                self.p4(2)
            elif step == "p5_r2":
                if not self.p5(2):
                    return False
            elif step == "report":
                from . import checks
                checks.final(self)
            track.dump(self.room)
            self.done.append(step)
            self.steps_file.parent.mkdir(parents=True, exist_ok=True)
            self.steps_file.write_text(json.dumps(self.done) + "\n")
            if until == step:
                return True
        return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness.orchestrate.run")
    ap.add_argument("run_dir")
    ap.add_argument("--until")
    ns = ap.parse_args(argv)
    ok = Run(ns.run_dir).go(ns.until)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
