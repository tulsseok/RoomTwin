# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""simulate — the finished room as a MuJoCo scene a robot can be trained in.

`publish` ends with a room that renders: one glb, every object baked into it, no notion of what is
furniture and what is wall, no mass and no joints. That is a picture of a room. Training anything
in it needs the opposite — a scene of BODIES, each with its own collision geometry, its own mass
and inertia, and a joint (or deliberately none) saying how it may move.

This stage produces that, and the point of it running LAST is that by now every piece of the answer
already exists and has been checked:

    Room.py `SHELL`              the walls, openings and heights, metric and exact
    room_layout.json             every object's pose, category, and what holds it up
    Room.glb                     the appearance, per named handle
    Objects/<name>/sim/          the object's OWN physics — mass, inertia, friction, joints and
                                 convex colliders, compiled at reconstruct time and gated by a
                                 solver before it was ever placed in a room

Nothing here re-derives what those files already say. That is the whole difference between a scene
that happens to load in MuJoCo and one that is sim-ready: a room where the mass of a chair, the
friction of a worktop and the pivot of a door came out of the asset that was built, rather than out
of a category table consulted at export time.

The shake is optional and off by default. It is a MEASUREMENT, not a build step — it steps the
scene under a rising ground acceleration and reports what moved — and it costs minutes. A room that
exports is usable; a room that also survives a shake is one whose supports are true.
"""

from __future__ import annotations

import hashlib
import json

from litereality_agent.pipeline import support
from litereality_agent.pipeline.context import RunContext
from litereality_agent.pipeline.result import StageResult, StageStatus

# RoomTwin change (the deliverable is the MuJoCo MJCF with materials + lights):
# (1) the exporter (and the shake) run under the MuJoCo interpreter ($LR_MUJOCO_PYTHON; one owner:
# room_qc/physics.mujoco_python, the interpreter the acceptance physics pass already exports with). An older
# MuJoCo in the pipeline's own python does not load the MuJoCo 4 scene this exporter writes.
# (2) a room that was NOT published (the author gate refused it, or publish did not finish) is exported too, by
# this same run() with option "unpublished" (entry: python -m litereality_agent.pipeline.simulate), into a side
# folder named for its state and labelled in room_status.json, so every full run ends with an MJCF. The runner's
# simulate stage (prerequisite publish, output <authoring>/mujoco) is unchanged.
REFUSED_LABEL = "refused room"            # author gate refused (author_acceptance.json "accepted" is false)
UNPUBLISHED_LABEL = "unpublished room"     # not refused by the gate, but publish did not complete
SIDE_DIRS = {REFUSED_LABEL: "mujoco_refused_room", UNPUBLISHED_LABEL: "mujoco_unpublished_room"}
STATUS_FILE = "room_status.json"   # reader: the launcher's MJCF say line (and the run's figure / report label)


def run_module(context: RunContext, module: str, args=(), *, log_name: str | None = None):
    """support.run_module (same log + tee) with the MuJoCo interpreter ($LR_MUJOCO_PYTHON), not the runner's python."""
    from litereality_agent.pipeline.room_qc.physics import mujoco_python

    log = context.authoring_root / "logs" / f"{log_name or module.rsplit('.', 1)[-1]}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    return support._tee([mujoco_python(), "-m", module, *(str(a) for a in args)], context, log), log


def gate_state(context: RunContext) -> str:
    """Label of a room that publish did not complete: refused by the author gate, or only not published."""
    try:
        accepted = json.loads((context.preview_dir / "author_acceptance.json").read_text()).get("accepted")
    except (OSError, ValueError, AttributeError):
        accepted = None
    return REFUSED_LABEL if accepted is False else UNPUBLISHED_LABEL


def scene_dir(context: RunContext, *, seed: bool = False, unpublished: str | None = None):
    if seed:
        return context.scene_dir / "mujoco_seed"
    return context.authoring_root / (SIDE_DIRS[unpublished] if unpublished else "mujoco")


def source_room(context: RunContext, *, seed: bool = False):
    """Which room to export.

    The AUTHORED room by default. But authoring and simulation answer different questions, and a
    room that has not been authored is still a complete physical scene: the shell with its openings
    cut out, and every reconstructed object in its measured box carrying the mass, friction,
    colliders and joints its own build compiled. What authoring adds is materials, wall fixtures and
    the small objects — appearance and clutter — none of which a policy needs to be trained against.

    So `--from-seed` exports the room straight out of `scene_init`, which is the fastest way to get
    a scan into a simulator and the cleanest test of the objects themselves: nothing in the scene
    came from anywhere but the reconstruction.
    """
    if seed:
        return context.seed_room, context.seed_room.parent / "room_preview"
    return context.authored_room, context.preview_dir


def complete(context: RunContext) -> bool:
    try:
        receipt = json.loads((scene_dir(context) / "acceptance.json").read_text())
        return (_report(context).get("loads_clean") is True
                and (scene_dir(context) / "scene.xml").is_file()
                and receipt == _inputs(context, False))
    except (OSError, ValueError, TypeError):
        return False


def _inputs(context: RunContext, seed: bool) -> dict:
    from litereality_agent.pipeline.realism_authoring.acceptance import fingerprint

    room, preview = source_room(context, seed=seed)
    out = scene_dir(context, seed=seed)
    outputs = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and (path.suffix in {".xml", ".obj", ".stl", ".msh"}
                               or path.name == "export_report.json"):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            outputs[str(path.relative_to(out))] = digest.hexdigest()
    return {"source": fingerprint(room, preview), "outputs": outputs}


def _report_path(context: RunContext, seed: bool, unpublished: str | None = None):
    return scene_dir(context, seed=seed, unpublished=unpublished) / "export_report.json"


def _report(context: RunContext, seed: bool = False, unpublished: str | None = None) -> dict:
    path = _report_path(context, seed, unpublished)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001 — no report, no summary
        return {}


def run(context: RunContext, options: dict) -> StageResult:
    seed = bool(options.get("from_seed"))
    # options["unpublished"] = export the authored room although publish did not complete (label = gate_state)
    unpublished = gate_state(context) if (options.get("unpublished") and not seed) else None
    out = scene_dir(context, seed=seed, unpublished=unpublished)
    room, preview = source_room(context, seed=seed)
    if not (room / "Room.py").is_file():
        return StageResult("simulate", StageStatus.FAILED,
                           error=f"no room at {room} — run "
                                 f"`{'seed' if seed else 'author'}` first")
    if not (preview / "Room.glb").is_file():
        return StageResult("simulate", StageStatus.FAILED,
                           error=f"no built room at {preview / 'Room.glb'} — "
                                 f"run `{'seed' if seed else 'publish'}` first")

    warnings: list[str] = []
    argv = ["--room", str(room), "--out", str(out)]
    # Decomposition is only reached for objects with NO physics sidecar, and it is the slowest
    # thing in the export by two orders of magnitude. Turning it off makes those objects collide as
    # their convex hulls — a table becomes a solid block — so it stays on and is opt-out.
    if options.get("no_decompose"):
        argv.append("--no-decompose")
    if options.get("reuse_meshes"):
        argv.append("--reuse-meshes")
    # the RoomTwin path exports what the acceptance physics pass found (room_qc/physics,
    # <preview>/physics_pass.json): scenery that stood still when free stays free, joints a neighbour blocks get the
    # free range. Only that path's acceptance writes that report, so no report (upstream path) = unchanged.
    physics_from = None
    if not seed and (preview / "physics_pass.json").is_file():
        physics_from = preview / "physics_pass.json"
        argv += ["--physics-from", str(physics_from)]
        # the exporter reads only `unwelded` and `joint_limits` of that report. A pass that died (`error`, no
        # rows) carries neither, so the scene is the plain export: joint-less scenery welded, joints at recipe ranges.
        try:
            pp = json.loads(physics_from.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pp = {}
        if isinstance(pp, dict) and pp.get("error"):
            warnings.append(f"physics pass report is an error report ({str(pp['error'])[:160]}): no unwelded scenery "
                            f"and no joint limits from it - joint-less scenery stays welded, joints keep recipe ranges")
    _report_path(context, seed, unpublished).unlink(missing_ok=True)
    (out / "acceptance.json").unlink(missing_ok=True)
    (out / STATUS_FILE).unlink(missing_ok=True)
    log_name = ("simulate_export_seed" if seed else
                f"simulate_export_{SIDE_DIRS[unpublished]}" if unpublished else "simulate_export")
    rc, log = run_module(context, "litereality_agent.room_ops.export.mujoco_scene", argv, log_name=log_name)
    if rc or not (out / "scene.xml").is_file():
        return StageResult("simulate", StageStatus.FAILED,
                           error=f"MuJoCo export failed; see {log}", warnings=warnings)
    label = unpublished or ("seed" if seed else "published")
    if unpublished:
        (out / STATUS_FILE).write_text(json.dumps(
            {"label": label, "room": str(room), "preview": str(preview), "scene": str(out / "scene.xml"),
             "physics_from": str(physics_from) if physics_from else None, "log": str(log)},
            ensure_ascii=False, indent=1), encoding="utf-8")

    report = _report(context, seed, unpublished)
    # An object that fell back to the category table is not a failure — every room built before the
    # sidecars existed did exactly that — but it IS the difference between a scene whose physics
    # came from its assets and one whose physics was invented here, so it is said out loud.
    for key, note in (("no_sidecar", "no compiled physics"),
                      ("unreadable_sidecar", "unreadable physics sidecar"),
                      ("unplaceable", "physics could not be placed"),
                      ("placement_rejected", "physics rejected as mis-placed"),
                      ("authored_no_package", "authored into Room.py, so no object package")):
        names = report.get(key) or []
        if names:
            warnings.append(f"{len(names)} object(s) with {note}: {', '.join(map(str, names[:6]))}")

    # A SCENE THAT STARTS INTERPENETRATING IS NOT SIM-READY, HOWEVER WELL IT EXPORTED. Overlap at
    # t=0 is stored energy the solver has to discharge, so the first thing an episode does is throw
    # furniture. This is the one check that speaks for the whole file rather than for one object.
    if report.get("loads_clean") is False:
        worst = report.get("initial_overlaps") or []
        detail = "; ".join(f"{o['bodies']} {o['mm']}mm" for o in worst[:3])
        if worst:
            warnings.append(f"scene starts interpenetrating in {len(worst)} place(s): {detail}")
        ill = [o["owner"] for o in report.get("ill_conditioned") or [] if o.get("owner") != "rigid body"]
        if ill:   # the export load check also steps a room with soft items (mujoco_scene ill_conditioned)
            warnings.append(f"soft item(s) with a singular / under-converged inertia: {', '.join(ill[:6])}")
    elif report.get("loads_clean") is None and report.get("load_check_error"):
        warnings.append(f"could not load the exported scene to check it: "
                        f"{report['load_check_error']}")

    # THE HEADLINE NUMBER, SAID WHETHER OR NOT ANYTHING FAILED. Every warning above fires on a
    # named object going wrong; none of them fires on the ordinary case of an authored room whose
    # fixtures never had a package to begin with, and that case is the majority of the colliders.
    # A scene where most of the physics was invented at export time is a worse scene, and a run
    # that does not say so is reporting a success it has not earned.
    coverage = report.get("sidecar_coverage")
    if coverage is not None and coverage < 1.0:
        warnings.append(
            f"{report.get('derived_colliders', 0)} of {report.get('colliders', 0)} colliders "
            f"({(1 - coverage) * 100:.0f}%) were derived at export time, not read from a compiled "
            f"sidecar — mass, friction and pivots for those came from a category table"
        )

    if report.get("loads_clean") is not True:
        reason = report.get("load_check_error") or (
            ("initial interpenetrations" if report.get("initial_overlaps") else "ill-conditioned soft item")
            if report.get("loads_clean") is False else "missing load-check verdict")
        return StageResult("simulate", StageStatus.FAILED,
                           error=f"exported scene is not validated for simulation: {reason}",
                           artifacts={"scene": str(out / "scene.xml"),
                                      "export_report": str(_report_path(context, seed, unpublished))},
                           warnings=warnings, details={"label": label})

    if options.get("shake"):
        # The report is the run's stdout, which `run_module` tees into the log. A video is asked
        # for because a number saying "Chair0 moved 0.42 m" is not reviewable and a clip is.
        shake_argv = ["--scene", str(out / "scene.xml"), "--video", str(out / "shake.mp4"), "--cutaway"]
        shake_rc, shake_log = run_module(context, "litereality_agent.room_ops.export.mujoco_shake",
                                         shake_argv, log_name="simulate_shake")
        if shake_rc:
            return StageResult("simulate", StageStatus.FAILED,
                               error=f"requested shake check failed; see {shake_log}", warnings=warnings)

    details = {"scene": str(out / "scene.xml"), "label": label,
               "source": "seed" if seed else "authored",
               "from_sidecar": len(report.get("from_sidecar") or []),
               "sidecar_coverage": report.get("sidecar_coverage"),
               "derived_colliders": report.get("derived_colliders"),
               "bodies": {k: report.get(k) for k in ("structure", "free", "attached",
                                                     "articulated", "colliders")}}
    if not unpublished:   # the receipt `complete` reads; an unpublished room's side folder is never the stage output
        (out / "acceptance.json").write_text(json.dumps(_inputs(context, seed), indent=2), encoding="utf-8")
    return StageResult("simulate", StageStatus.COMPLETED, details=details, warnings=warnings)
