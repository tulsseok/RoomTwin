# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""Run Room.py authoring and its optional polish passes."""

import json
import shutil
import tempfile
from pathlib import Path

from litereality_agent.pipeline.context import RunContext
from litereality_agent.pipeline.result import StageResult, StageStatus
from litereality_agent.pipeline.support import command_result, run_module


def complete(context: RunContext) -> bool:
    from litereality_agent.pipeline.realism_authoring.acceptance import is_accepted
    preview = context.authoring_root / "room_preview"
    return (is_accepted(context.authored_room, preview)
            or is_accepted(context.authored_room, preview, "acceptance.json"))


def free_session_removed() -> bool:
    """RoomTwin change: in the RoomTwin path ($LR_SUPERVISOR=1, supervise.on()) there is no free
    author session: the author stage runs NO coding session. Objects
    come from stage 1 (inventory, box-less add, props), material / light from stage 3, fixes from the owners
    before this stage. The stage keeps the acceptance gate (realism_authoring/acceptance.finish:
    build + support check + independent review) on the start room, unchanged bar. Off: the upstream session."""
    try:
        from litereality_agent.pipeline import supervise
    except ImportError:
        return False
    return supervise.on()


def run(context: RunContext, options: dict) -> StageResult:
    # RoomTwin change (seed_edit/author_guard): check its two switches before the (paid) author session, so a
    # bad value or $LR_AUTHOR_ADD_GUARD=1 without $LR_OVERLAP_PASS=1 raises here instead of being skipped after it.
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import author_guard

    author_guard.mesh_on(), author_guard.add_on()
    if not (context.seed_room / "Room.py").is_file():
        return StageResult("author", StageStatus.FAILED, error=f"missing seed room at {context.seed_room}")
    if free_session_removed():   # start room -> the gate, nothing else
        _start_room(context, options)
        # artifacts are str, as support.command_result writes them on the upstream path; a Path here
        # made runner._write_state's json.dumps raise "PosixPath is not JSON serializable" after the
        # gate.
        return _gate(context, options, StageResult("author", StageStatus.COMPLETED,
                                                   artifacts={"room": str(context.authored_room)}))
    evidence = context.authoring_root / "surface_ref" / "surface_ref_manifest.json"
    if not evidence.is_file() or options.get("force"):
        evidence_rc, evidence_log = run_module(
            context,
            "litereality_agent.pipeline.realism_authoring.author.evidence",
            ["--scene", context.scene_dir],
            log_name="evidence",
        )
        if evidence_rc:
            return StageResult(
                "author",
                StageStatus.FAILED,
                error=f"scene evidence failed; see {evidence_log}",
            )
    _start_room(context, options)
    args: list[object] = [
        "--scene", context.scene_dir,
        "--room", context.authored_room,
        "--surface-ref", context.authoring_root / "surface_ref",
        "--scan", context.capture_dir,
        "--profile", options.get("profile", "open"),
    ]
    if options.get("provider"):
        args += ["--provider", options["provider"]]
    # Budgets only when asked for: the entrypoint knows each profile's own defaults.
    for key, flag in (("max_turns", "--max-turns"), ("step_budget", "--step-budget")):
        if options.get(key) is not None:
            args += [flag, options[key]]
    (context.authoring_root / ".author_result.json").unlink(missing_ok=True)
    rc, log = run_module(
        context,
        "litereality_agent.pipeline.realism_authoring.author.entrypoint",
        args,
        log_name="author",
    )
    result = command_result(
        "author", rc, artifacts={"room": context.authored_room}, log=log,
    )
    if rc:
        return result

    # A ROOM THAT RAN OUT OF STEPS IS NOT A FINISHED ROOM. The step budget lands the session
    # gracefully and exits 0, which is right — hitting it means "time's up", not "this is broken",
    # and the work so far is kept. But it exits 0 through the same path as a room the model
    # considered done, so without this the two are indistinguishable from outside and a truncated
    # room is reported as a completed stage.
    try:
        summary = json.loads(
            (context.authored_room.parent / ".author_result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        summary = {}
    result.details["session"] = summary
    if summary.get("session_ok") is not True:
        result.status = StageStatus.FAILED
        result.error = "needs_repair: authoring session incomplete; saved room retained"
        return result

    # THE GATE. Whatever the brief asked for, the question at the end is the same: could a physics
    # engine take this room? Answered from the build and written down beside it. It cannot run
    # before a compile has produced room_preview/, and the polish passes below rebuild, so it runs
    # last (see the end of this function).
    passes: list[tuple[str, str, list[object]]] = []
    if options.get("refine_objects"):
        refine_args: list[object] = [
            "--scene", context.scene_dir,
            "--room", context.authored_room,
            "--refroot", context.object_root / "object_init",
            "--scan", context.capture_dir,
            "--results", context.authoring_root / "obj_refine",
            "--concurrency", options.get("refine_concurrency", 2),
            "--budget", options.get("refine_budget", 8),
        ]
        if options.get("objects"):
            refine_args.extend(("--objects", options["objects"]))
        passes.append(
            (
                "object refinement",
                "litereality_agent.pipeline.realism_authoring.author.refine_objects",
                refine_args,
            )
        )
    if options.get("materials"):
        passes.append(
            (
                "materials",
                "litereality_agent.pipeline.realism_authoring.author.materials",
                [
                    "--scene", context.scene_dir,
                    "--room", context.authored_room,
                    "--surface-ref", context.authoring_root / "surface_ref",
                    "--scan", context.capture_dir,
                    "--refroot", context.object_root / "object_init",
                ],
            )
        )
    if options.get("quality_pass"):
        passes.append(
            (
                "model quality",
                "litereality_agent.pipeline.realism_authoring.author.quality",
                [
                    "--scene", context.scene_dir,
                    "--room", context.authored_room,
                    "--surface-ref", context.authoring_root / "surface_ref",
                    "--scan", context.capture_dir,
                    "--refroot", context.object_root / "object_init",
                ],
            )
        )

    for name, module, pass_args in passes:
        pass_rc, pass_log = run_module(
            context, module, pass_args, log_name=name.replace(" ", "_")
        )
        if pass_rc:
            result.warnings.append(f"{name} exited {pass_rc}; see {pass_log}")
            result.status = StageStatus.FAILED
            result.error = f"needs_repair: {name} did not finish; saved room retained"
            return result
    refinement = context.authoring_root / "obj_refine"
    if refinement.is_dir():
        result.artifacts["object_refinement"] = str(refinement)
    return _gate(context, options, result)


def _start_room(context: RunContext, options: dict) -> None:
    """The room the stage works on: a copy of the start room (upstream: the seed room) at realism_authoring/room, once; a
    forced rerun moves the old one aside first (upstream lines, moved here unchanged so both paths share them)."""
    if context.authored_room.exists() and options.get("force"):
        backup = Path(tempfile.mkdtemp(prefix="before-author-", dir=context.authored_room.parent))
        shutil.move(str(context.authored_room), str(backup / "room"))
    context.authored_room.parent.mkdir(parents=True, exist_ok=True)
    if not context.authored_room.exists():
        # RoomTwin change: the start room is the CURRENT room (author/materials.py current_room: stage
        # 3's room, which also holds the later fixes, when stage 3 ran), else the seed room (upstream),
        # so stage 3 and the fixes reach the authored / published room.
        from litereality_agent.pipeline.realism_authoring.author import materials

        room = Path(materials.current_room(context.scene_dir))
        shutil.copytree(room if (room / "Room.py").is_file() else context.seed_room, context.authored_room)


def _gate(context: RunContext, options: dict, result: StageResult) -> StageResult:
    """The acceptance gate on the authored room (upstream tail of run, moved here unchanged)."""
    preview = context.authoring_root / "room_preview"
    # The gate reads the BUILD. A session that rendered has one; a session that stopped early
    # or only edited may not, and an unbuilt room is exactly the one whose claims nobody checked.
    # `Room.py` is valid Python here (author.run guarantees it), so build it once (~1-2 min).
    from litereality_agent.pipeline.realism_authoring.acceptance import finish
    report = finish(context, options)
    # RoomTwin change (overlap pass hook (b)): $LR_OVERLAP_PASS=1 -> realpose's last step (one overlap
    # owner) after the LAST acceptance round (the repair is not blocked): object/object mesh overlaps and
    # the acceptance repair's pushes corrected on the authored room (realpose_hook.overlap_final ->
    # seed_edit/overlap_pass.py final_pass), room_preview rebuilt, the upstream 0-call support audit re-run
    # on the moved scene, all recorded in the report. Unset / "0": upstream.
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import overlap_pass

    if overlap_pass.on():
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import realpose_hook as _rph

        report = _rph.overlap_final(context, options, report)
    result.artifacts["acceptance"] = str(preview / "author_acceptance.json")
    result.details["acceptance"] = report
    if not report.get("accepted"):
        result.status = StageStatus.FAILED
        result.error = "needs_repair: support/visual acceptance failed; source and evidence retained"
    return result
