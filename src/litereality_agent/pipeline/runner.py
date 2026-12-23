# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""Dependency-aware orchestration for the complete reconstruction workflow."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from typing import Any
from unittest.mock import patch

from litereality_agent.pipeline.context import RunContext
from litereality_agent.pipeline.result import StageResult, StageStatus
from litereality_agent.pipeline.stage import Stage
from litereality_agent.pipeline.stages import STAGES

PIPELINE = tuple(STAGES)


class PipelineError(RuntimeError):
    pass


class CodeSnapshotChanged(PipelineError):
    pass


def verify_code_snapshot(where: str, tree=None) -> dict:
    """RoomTwin change: an agent that runs inside the pipeline could edit the code it runs from. When the code tree has an
    md5.txt, the list is checked before the first and after every stage, and by the step CLIs (room_qc physics, simulate)
    around their main, so it holds whatever launcher starts the code.
    tree = the code tree (default src/.. of the imported package). Also names a src/**/*.py file md5.txt does not list.
    No md5.txt (a stage copy or a checkout) -> {"checked": False}. A change raises CodeSnapshotChanged naming every changed /
    missing / added file and the step after which it was found."""
    import subprocess
    from pathlib import Path

    from litereality_agent import SRC_ROOT

    tree = Path(tree) if tree is not None else SRC_ROOT.resolve().parent
    listing = tree / "md5.txt"
    if not listing.is_file():
        return {"checked": False, "tree": str(tree)}
    r = subprocess.run(["md5sum", "-c", "--quiet", "md5.txt"], cwd=tree, capture_output=True, text=True,
                       env={**os.environ, "LC_ALL": "C"})   # English FAILED / WARNING lines whatever the host locale
    bad = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if ln.strip() and "WARNING" not in ln]
    listed = {ln.split(None, 1)[1].strip() for ln in listing.read_text().splitlines() if len(ln.split(None, 1)) == 2}
    added = sorted(str(p.relative_to(tree)) for p in (tree / "src").rglob("*.py")
                   if "__pycache__" not in p.parts and str(p.relative_to(tree)) not in listed)
    bad += [f"{a}: ADDED (not in md5.txt)" for a in added]
    if r.returncode != 0 and not bad:
        bad = [f"md5sum -c rc {r.returncode}"]
    if bad:
        raise CodeSnapshotChanged(f"code snapshot {tree} changed ({where}): " + "; ".join(bad)
                                  + " - the run must not continue on changed code (restore the snapshot or freeze a new one)")
    return {"checked": True, "tree": str(tree)}


def guarded_main(main, step: str) -> int:
    """`__main__` of a step CLI: the snapshot check before and after the step (verify_code_snapshot)."""
    verify_code_snapshot(f"before {step}")
    rc = main()
    verify_code_snapshot(f"after {step}")
    return rc


def _supervisor():
    """RoomTwin change ($LR_SUPERVISOR=1 only): the boundary observer
    (supervise/observe.py: box stage at ingest start, exit rows, time rows), else None (nothing imported)."""
    from litereality_agent.pipeline import supervise

    if not supervise.on():
        return None
    from litereality_agent.pipeline.supervise import observe

    return observe


SUPERVISION = ":supervision"   # state key suffix of a stage's supervision entry


def _drop(prior: dict, name: str) -> None:
    prior.pop(name, None)
    prior.pop(name + SUPERVISION, None)


def _supervision_entry(name: str, result: StageResult) -> dict | None:
    """RoomTwin change ($LR_SUPERVISOR=1 only): the stage's
    supervision outcome as its OWN state entry "<stage>:supervision" (status completed = every row addressed to the stage's
    owners delivered and applied or refused; failed = rows left undelivered / unapplied, listed in supervise/
    stage_report.md and carried to the next run). The stage's own status (the upstream gate) is unchanged and the run continues;
    the entry is what stage-end reports print (they list every
    pipeline.json stage), so a stage with unapplied rows is never reported only as "completed". None = not supervised."""
    if "supervision_complete" not in result.details:
        return None
    done = result.details["supervision_complete"] is True
    sup = result.details.get("supervision") or {}
    return StageResult(name + SUPERVISION, StageStatus.COMPLETED if done else StageStatus.FAILED,
                       error=None if done else ("supervision incomplete (run continues): "
                                                + str(sup.get("summary") or "rows not delivered / applied")),
                       details={"supervision_complete": done, **sup}).to_dict()


class PipelineRunner:
    def __init__(self, stages: Iterable[Stage] = PIPELINE):
        self.stages = tuple(stages)
        self.by_name = {stage.name: stage for stage in self.stages}
        if len(self.by_name) != len(self.stages):
            raise ValueError("pipeline stage names must be unique")

    def _read_state(self, context: RunContext) -> dict[str, Any]:
        try:
            return json.loads(context.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"version": 1, "scan": context.scan, "stages": {}}

    def _write_state(self, context: RunContext, state: dict[str, Any]) -> None:
        context.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = context.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(context.state_path)

    def _selection(self, start: str | None, through: str | None) -> tuple[Stage, ...]:
        names = [stage.name for stage in self.stages]
        if start and start not in self.by_name:
            raise PipelineError(f"unknown stage {start!r}; choose from {', '.join(names)}")
        if through and through not in self.by_name:
            raise PipelineError(f"unknown stage {through!r}; choose from {', '.join(names)}")
        left = names.index(start) if start else 0
        right = names.index(through) + 1 if through else len(names)
        if left >= right:
            raise PipelineError("--from must occur before --through")
        return self.stages[left:right]

    def run(
        self,
        context: RunContext,
        *,
        start: str | None = None,
        through: str | None = None,
        force: set[str] | None = None,
        strict: bool = False,
        options: dict[str, dict[str, Any]] | None = None,
    ) -> list[StageResult]:
        selected = self._selection(start, through)
        state = self._read_state(context)
        prior = state.setdefault("stages", {})
        force = force or set()
        unknown_force = force - self.by_name.keys()
        if unknown_force:
            raise PipelineError(f"unknown forced stage(s): {', '.join(sorted(unknown_force))}")
        verify_code_snapshot("before the first stage of this runner call")

        forced_indexes = [i for i, stage in enumerate(self.stages) if stage.name in force]
        invalidate_from = min(forced_indexes) if forced_indexes else len(self.stages)
        for stage in self.stages[invalidate_from:]:
            _drop(prior, stage.name)

        results: list[StageResult] = []
        sup = _supervisor()
        completed = {
            name
            for name, value in prior.items()
            if value.get("status") in {StageStatus.COMPLETED.value, StageStatus.REUSED.value}
            and name in self.by_name
            and (self.by_name[name].is_complete is None or self.by_name[name].is_complete(context))
        }
        for stage in selected:
            for prerequisite in stage.prerequisites:
                dependency = self.by_name[prerequisite]
                if (
                    prerequisite not in completed
                    and prior.get(prerequisite, {}).get("status") != StageStatus.FAILED.value
                    and dependency.is_complete is not None
                    and dependency.is_complete(context)
                ):
                    reused = StageResult(prerequisite, StageStatus.REUSED)
                    prior[prerequisite] = reused.to_dict()
                    completed.add(prerequisite)
            missing = [name for name in stage.prerequisites if name not in completed]
            if missing:
                raise PipelineError(
                    f"stage {stage.name!r} requires {', '.join(missing)}; "
                    "run the prerequisites or start earlier"
                )

            old = prior.get(stage.name)
            stage_options = dict((options or {}).get(stage.name, {}))
            # RoomTwin change: "concurrency" (reconstruct objects built at once, cli.py
            # --reconstruct-concurrency) only schedules work, so it is not part of the stage's cache key: changing it must not
            # rerun reconstruct or drop the recorded author/publish results. Upstream never set it (= unchanged there).
            cache_options = {key: value for key, value in stage_options.items() if key not in ("force", "concurrency")}
            same_options = old is not None and old.get("input_options", {}) == cache_options
            if old and not same_options:
                # Enabling DINO on an existing run must reach ingest and invalidate its consumers.
                for dependent in self.stages[self.stages.index(stage) + 1:]:
                    _drop(prior, dependent.name)
                    completed.discard(dependent.name)
            sup_error = None
            if sup is not None:   # the box stage (outside the runner) is observed when ingest starts
                try:
                    with patch.dict(os.environ, context.environment, clear=True):
                        sup.before_stage(context, stage.name)
                except Exception as exc:
                    sup_error = f"supervisor before {stage.name}: {type(exc).__name__}: {exc}"
            complete_on_disk = stage.is_complete(context) if stage.is_complete else False
            ran = False
            if sup_error:
                result = StageResult(stage.name, StageStatus.FAILED, error=sup_error)
            elif (stage.name not in force and old and same_options and complete_on_disk
                    and StageResult.from_dict(old).ok):
                result = StageResult.from_dict(old)
                result.status = StageStatus.REUSED
            else:
                ran = True
                # Any rebuilt input invalidates its downstream results, even without --force.
                for dependent in self.stages[self.stages.index(stage) + 1:]:
                    _drop(prior, dependent.name)
                    completed.discard(dependent.name)
                started = time.monotonic()
                try:
                    if stage.name in force:
                        stage_options.setdefault("force", True)
                    # Several ported stage implementations still read canonical environment
                    # names. Keep that compatibility bridge at the orchestration boundary and
                    # restore the caller's process immediately after the stage returns.
                    with patch.dict(os.environ, context.environment, clear=True):
                        result = stage.run(context, stage_options)
                except Exception as exc:  # one normalization point for stage failures
                    result = StageResult(stage.name, StageStatus.FAILED, error=str(exc))
                result.duration_seconds = time.monotonic() - started

            if sup is not None and not sup_error:   # boundary: exit rows, time row; missing exits -> FAILED
                try:
                    with patch.dict(os.environ, context.environment, clear=True):
                        result = sup.after_stage(context, stage.name, result, ran)
                except Exception as exc:
                    result = StageResult(stage.name, StageStatus.FAILED, duration_seconds=result.duration_seconds,
                                         error=f"supervisor after {stage.name}: {type(exc).__name__}: {exc}")
            changed = None   # a stage that ran while its code changed is FAILED and the run stops
            try:
                verify_code_snapshot(f"after stage {stage.name}")
            except CodeSnapshotChanged as exc:
                changed = exc
                result = StageResult(stage.name, StageStatus.FAILED, duration_seconds=result.duration_seconds,
                                     error=str(exc))
            results.append(result)
            if not result.ok:
                result.details["fatal"] = bool(stage.required or strict)
            prior[stage.name] = result.to_dict()
            prior[stage.name]["input_options"] = cache_options
            prior.pop(stage.name + SUPERVISION, None)
            entry = _supervision_entry(stage.name, result) if sup is not None else None
            if entry is not None:
                prior[stage.name + SUPERVISION] = entry
            self._write_state(context, state)
            if changed is not None:
                raise changed
            if result.ok:
                completed.add(stage.name)
                continue
            if stage.required or strict:
                break
        if sup is not None:
            sup.finish(context)
        return results

    def run_stage(
        self,
        context: RunContext,
        name: str,
        *,
        force: bool = False,
        strict: bool = False,
        options: dict[str, Any] | None = None,
    ) -> StageResult:
        if name not in self.by_name:
            raise PipelineError(f"unknown stage {name!r}")
        results = self.run(
            context,
            start=name,
            through=name,
            force={name} if force else set(),
            strict=strict,
            options={name: options or {}},
        )
        return results[0]
