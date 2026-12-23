# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""Assemble reconstructed assets into the editable seed scene."""

from pathlib import Path

from litereality_agent.pipeline.context import RunContext
from litereality_agent.pipeline.result import StageResult, StageStatus


def complete(context: RunContext) -> bool:
    return (context.seed_room / "Room.py").is_file() and (context.scene_dir / "scene.json").is_file()


def run(context: RunContext, options: dict) -> StageResult:
    from litereality_agent.pipeline.scene_init import paths
    from litereality_agent.pipeline.scene_init.artifacts import ensure_stage_links, finalize
    from litereality_agent.room_ops import compile_room, export_scene

    ensure_stage_links(context.scan)
    paths.set_scan(context.scan)
    room = export_scene(context.scan)
    if room is None or not (Path(room) / "Room.py").is_file():
        return StageResult("seed", StageStatus.FAILED, error="seed export did not produce Room.py")
    artifacts = {"room": str(room)}
    warnings: list[str] = []
    if options.get("preview", True):
        try:
            preview = compile_room(Path(room), bake=True)
            if preview:
                artifacts["preview"] = str(preview)
        except Exception as exc:
            warnings.append(f"seed preview unavailable: {exc}")
    # RoomTwin change: $LR_REALPOSE on -> overlaps are re-placed by photo evidence on the placed meshes
    # (seed_edit/realpose_hook.py; never a push), then the room is exported (export_room._apply_realpose)
    # and previewed once more. Unset / "0": nothing imported, upstream unchanged.
    import os
    if os.environ.get("LR_ROOM_BOARD", "").strip() not in ("", "0"):   # RoomTwin change: value check, needs $LR_REALPOSE (raises)
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import room_board_hook

        room_board_hook.on()
    if os.environ.get("LR_REALPOSE", "").strip() not in ("", "0"):
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import realpose_hook

        rp = realpose_hook.after_preview(context.scan, Path(room), artifacts.get("preview"), context.capture_dir)
        artifacts["realpose"] = rp["dir"]
        if rp["reexport"]:
            room = export_scene(context.scan)
            if room is None or not (Path(room) / "Room.py").is_file():
                return StageResult("seed", StageStatus.FAILED, error="seed re-export after realpose did not produce Room.py")
            realpose_hook.check_applied(context.scan, Path(room), rp)
            artifacts["room"] = str(room)
            artifacts.pop("preview", None)
            if options.get("preview", True):
                try:
                    preview = compile_room(Path(room), bake=True)
                    if preview:
                        artifacts["preview"] = str(preview)
                except Exception as exc:
                    warnings.append(f"seed preview after realpose unavailable: {exc}")
        # RoomTwin change ($LR_ROOM_BOARD, default off; seed_edit/room_board_hook.py): the room board on the room realpose
        # re-placed (ONE VLM call), its overlap flags -> realpose pass 2 (realpose_hook.after_board; the photo decides), then one
        # more export + preview if pass 2 moved anything. Unset / "0": nothing imported.
        if os.environ.get("LR_ROOM_BOARD", "").strip() not in ("", "0"):
            from litereality_agent.pipeline.scene_init.ingest.seed_edit import room_board_hook

            rb = room_board_hook.after_realpose(context.scan, Path(room), context.capture_dir, rp)
            artifacts["room_board"] = rb["dir"]
            rp2 = realpose_hook.after_board(context.scan, Path(room), artifacts.get("preview"), context.capture_dir, rb)
            if rp2["reexport"]:
                room = export_scene(context.scan)
                if room is None or not (Path(room) / "Room.py").is_file():
                    return StageResult("seed", StageStatus.FAILED, error="seed re-export after the room_board pass did not produce Room.py")
                realpose_hook.check_applied(context.scan, Path(room), rp2)
                artifacts["room"] = str(room)
                artifacts.pop("preview", None)
                if options.get("preview", True):
                    try:
                        preview = compile_room(Path(room), bake=True)
                        if preview:
                            artifacts["preview"] = str(preview)
                    except Exception as exc:
                        warnings.append(f"seed preview after the room_board pass unavailable: {exc}")
    # RoomTwin change (overlap pass hook (a)): $LR_OVERLAP_PASS=1 -> realpose's last step (one
    # overlap owner): the object/object mesh overlaps left after realpose (and the room board pass) are resolved here
    # (realpose_hook.overlap_seed -> seed_edit/overlap_pass.py: photo pose > undo layout push > minimal move toward the object's own
    # scan points), Room.py edited in place, preview rebuilt once. Needs $LR_REALPOSE (raises). Unset / "0": upstream.
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import overlap_pass

    if overlap_pass.on():
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import realpose_hook as _rph

        op = _rph.overlap_seed(context.scan, Path(room))
        artifacts["overlap_pass"] = op["dir"]
        if op["moved"] and not op["reused"]:
            artifacts.pop("preview", None)
            if options.get("preview", True):
                try:
                    preview = compile_room(Path(room), bake=True)
                    if preview:
                        artifacts["preview"] = str(preview)
                except Exception as exc:
                    warnings.append(f"seed preview after the overlap pass unavailable: {exc}")
    # RoomTwin change (the RoomTwin path + $LR_PHYSPASS_LOOP=1 only, physics.loop_on; otherwise unchanged): the
    # agent takes part in checking and placing. The placement loop of stage 2 = built room -> MuJoCo tool
    # (room_qc/physics) -> the look-act-recheck layout agent (layout/agent_loop.run_physics_agent) revises
    # only the reported objects -> code refuses any move beyond the scan cap -> rebuild -> re-check.
    # $LR_PHYSPASS_AGENT=scripted = the 0-call stand-in (accept every fix).
    from litereality_agent.pipeline.room_qc import physics as _physics
    from litereality_agent.pipeline.realism_authoring.author import free_session_removed as _ours

    # options["physics_loop"] False = a fix-round rebuild: no second agent session there (it would overwrite
    # this stage's session dir).
    if (_physics.loop_on(_ours()) and options.get("physics_loop", True) and options.get("preview", True)
            and artifacts.get("preview")):
        from litereality_agent.pipeline.scene_init.layout.agent_loop import run_physics_agent

        _session = context.scene_dir / "scene_init" / "physics_loop"
        _rep = run_physics_agent(
            Path(room), Path(room).parent / "room_preview", _session,
            rebuild=lambda: 0 if compile_room(Path(room), bake=True) else 1,
            scripted=os.environ.get("LR_PHYSPASS_AGENT", "").strip() == "scripted",
            rounds=int(os.environ.get("LR_PHYSPASS_ROUNDS", "2") or 2), soft_rigid=True)   # rigid proxies in rounds
        artifacts["physics_loop"] = str(_session)
        if not _rep.get("pass"):
            # + blocking rows per kind (the bare count did not say which rows are placement's and
            # which belong to generation / joints)
            from collections import Counter as _Counter
            _kinds = _Counter(r.get("kind") for r in _rep.get("rows") or [] if r.get("blocking"))
            warnings.append(f"physics placement loop: {_rep.get('placement_loop', {}).get('stop')}, "
                            f"{sum(_kinds.values())} blocking rows left"
                            + (f" ({', '.join(f'{k} {n}' for k, n in _kinds.most_common())})" if _kinds else "")
                            # the judge's answers per cause (layout/agent_loop.judge_counts)
                            + (f"; physics judge: {_jc}" if (_jc := (_rep.get('placement_loop', {}).get('judge') or {})
                                                             .get('counts')) else ""))
        # A judge that did not answer FAILS the stage (0 judgements must not pass as a warning). Before
        # finalize: no scene.json -> the runner reruns seed on resume.
        from litereality_agent.pipeline.scene_init.layout.agent_loop import judge_failure

        _fail = judge_failure(_rep, "stage 2 (seed) physics loop", "RESUME=s2 R2FROM=seed")
        if _fail:
            return StageResult("seed", StageStatus.FAILED, artifacts=artifacts, warnings=warnings, error=_fail)
    package = finalize(context.scan, capture_mode=options.get("capture_mode", "link"))
    artifacts["manifest"] = str(package.manifest)
    return StageResult("seed", StageStatus.COMPLETED, artifacts=artifacts, warnings=warnings)
