# Modified from LiteReality-Agent (Apache-2.0) for RoomTwin.
"""Bounded, evidence-backed repair against a persistent scan baseline."""

import copy
import math
from pathlib import Path

from .adjust import Violation, check
from .repair import KEEP_REASON, keep_ours, live_errors


# Total change allowed from the scan baseline (upstream values, unchanged). ONE source: fidelity_errors below,
# the agent's apply gate (agent._bounded) and the agent prompt (agent.PROMPT) read these names, so the prompt
# and the code cannot carry different numbers.
FIDELITY_SHIFT = 0.6                  # m, horizontal centre move
FIDELITY_RISE = 0.08                  # m, vertical centre move
FIDELITY_SCALE_TIGHT = 0.15           # fraction per dimension for FIDELITY_TIGHT categories
FIDELITY_SCALE = 0.35                 # fraction per dimension, other objects
FIDELITY_TIGHT = frozenset({'table', 'desk', 'chair', 'sofa', 'bed'})
LIMIT_DECIMALS = 4                    # centres / sizes are stored to 0.1 mm (round(.., 4)); a move AT a limit is within it


def _over(change, limit):
    """True when |change| exceeds limit at the stored precision (an 8.00 cm move gave abs(-1.083 - -1.003) =
    0.08000000000000007 > 0.08 and was refused by float error)."""
    return round(abs(change), LIMIT_DECIMALS) > limit


def fidelity_errors(shell, baseline):
    originals = dict(baseline['objects'])
    for obj in baseline['objects'].values():
        originals.update(obj.get('merged_members', {}))
    errors = []
    for oid, obj in shell['objects'].items():
        old = originals.get(oid)
        if old is None:
            errors.append(oid)
            continue
        max_scale = FIDELITY_SCALE_TIGHT if obj.get('category') in FIDELITY_TIGHT else FIDELITY_SCALE
        if (any(not math.isfinite(v) for v in obj['center'])
                or _over(math.dist(obj['center'][:2], old['center'][:2]), FIDELITY_SHIFT)
                or _over(obj['center'][2] - old['center'][2], FIDELITY_RISE)
                or any(not math.isfinite(v) or _over(v - w, max_scale * w)
                       for v, w in zip(obj['size'], old['size']))):
            errors.append(oid)
    for oid, obj in baseline['objects'].items():
        if oid not in shell['objects'] and not (
                obj.get('merged_members') and set(obj['merged_members']) <= shell['objects'].keys()):
            errors.append(oid)
    return sorted(set(errors))


def _error_keys(shell):
    return {(v.object, v.other, v.kind) for v in check(shell) if v.severity == 'error'}


def within_limits(candidate, reference, baseline, moves):
    """Undo only what breaks the scan limits; keep every other accepted move.

    RoomTwin change: upstream replaced the
    WHOLE repaired room by `reference` when any one object broke fidelity_errors, so one capped object discarded the accepted
    moves of every other object. Now the objects that break
    the limits go back to `reference`, then (until nothing changes) the objects carried with a reverted parent (repair.groups)
    and the moved objects in an error that the revert created (not in `candidate`), so no kept move collides with a reverted
    object. A room without a fidelity error is returned unchanged (same object, same moves).
    Returns (room, moves, invalid ids, reverted ids)."""
    invalid = fidelity_errors(candidate, baseline)
    if not invalid:
        return candidate, moves, [], []
    from .repair import groups

    ref = reference.get('objects') or {}
    out = copy.deepcopy(candidate)
    objs = out['objects']
    changed = {oid for oid, obj in candidate['objects'].items() if ref.get(oid) != obj} | (ref.keys() - candidate['objects'].keys())
    family = groups(candidate)
    before = _error_keys(candidate)
    reverted, pending = set(), set(invalid)
    while pending:
        for oid in pending:
            reverted.add(oid)
            if oid in ref:
                objs[oid] = copy.deepcopy(ref[oid])
            else:
                objs.pop(oid, None)
        carried = {m for p in reverted for m in family.get(p, ())}
        created = {o for (a, b, _k) in _error_keys(out) - before for o in (a, b)}
        pending = ((carried | created) & changed) - reverted
    kept = [m for m in moves if getattr(m, 'object', None) not in reverted]
    return out, kept, invalid, sorted(reverted)


def quality(shell, keep=frozenset()):
    errors = live_errors(shell, keep)   # $LR_LAYOUT_KEEP_OURS: violations deferred to ours are not this loop's business (keep empty = all)
    return len(errors), round(sum(v.magnitude or 0 for v in errors), 4)


def solve(shell, baseline, *, use_agent, max_rounds=6):
    from .agent import apply_proposals, propose
    from .repair import repair

    keep = keep_ours(shell)   # evidence-fixed boxes under $LR_LAYOUT_KEEP_OURS (empty = flag off, loop unchanged)
    current, moves, log = repair(shell)
    current, moves, invalid, reverted = within_limits(current, shell, baseline, moves)
    if invalid:
        # A legal arrangement can still be an implausible distortion. Keep the measured scene
        # available to the agent instead of treating it as a successful repair.
        # (RoomTwin change: only for the objects that break the limits, within_limits; the others keep their moves)
        log.append({'action': 'fidelity_rejected', 'objects': invalid, 'reverted': reverted,
                    'kept_moves': sorted({getattr(m, 'object', '') for m in moves})})
    root = Path(shell.get('meta', {}).get('batch_dir', '.'))
    current.setdefault('meta', {})['scan_baseline'] = copy.deepcopy(baseline['objects'])
    feedback = current['meta'].setdefault('layout_feedback', {})
    stop = 'agent_disabled'
    calls = 0
    stalled_rounds = 0
    for round_id in range(max_rounds if use_agent else 0):
        errors = live_errors(current, keep)
        invalid = fidelity_errors(current, baseline)
        if not errors and not invalid:
            stop = 'validated'
            break
        targets = {v.object: v for v in errors}
        for v in errors:
            if v.other in current['objects']:
                targets.setdefault(v.other, Violation(v.other, v.kind, v.detail, v.magnitude, v.object))
        for oid in invalid:
            targets.setdefault(oid, Violation(oid, 'fidelity', 'excessive change from scan baseline'))
        changed = False
        for oid, violation in targets.items():
            # An accepted edit plus deterministic repair may resolve several original targets.
            # Recheck before paying for another review of a collision that no longer exists.
            live_now = live_errors(current, keep)
            invalid = fidelity_errors(current, baseline)
            if not live_now and not invalid:
                break
            relevant = [v for v in live_now if oid in (v.object, v.other)]
            if not relevant and oid not in invalid:
                continue
            if relevant:
                latest = relevant[0]
                violation = (latest if latest.object == oid else Violation(
                    oid, latest.kind, latest.detail, latest.magnitude, latest.object))
            if oid in keep:   # $LR_LAYOUT_KEEP_OURS: the agent is not asked to edit an evidence-fixed box; its partner may be
                log.append({'action': 'agent_skipped', 'object': oid, 'reason': KEEP_REASON})
                continue
            if oid not in current['objects'] or not list((root / 'references' / oid).glob('rank*.jpg')):
                log.append({'action': 'agent_skipped', 'object': oid, 'reason': 'no reference images'})
                continue
            calls += 1
            proposal = propose(current, violation, root, suspicion='remaining geometry/fidelity violation')
            if not proposal:
                continue
            trial, decisions = apply_proposals(current, [proposal])
            feedback.setdefault(oid, []).extend(decisions)
            log.append({'action': 'agent_review', 'round': round_id + 1, 'decisions': decisions})
            if trial['objects'] == current['objects']:
                continue
            candidate, more_moves, more_log = repair(trial)
            candidate, more_moves, bad, undone = within_limits(candidate, trial, baseline, more_moves)
            if bad:   # (RoomTwin change; was `candidate = trial` = the whole repair after the edit discarded)
                more_log = more_log + [{'action': 'fidelity_rejected', 'objects': bad, 'reverted': undone}]
            if not fidelity_errors(candidate, baseline) and quality(candidate, keep) < quality(current, keep):
                current = candidate
                current['meta']['layout_feedback'] = feedback
                moves += more_moves
                log += more_log
                changed = True
            else:
                rejected = {'action': 'candidate_rejected', 'object': oid,
                            'fidelity_errors': fidelity_errors(candidate, baseline),
                            'before': quality(current, keep), 'after': quality(candidate, keep)}
                log.append(rejected)
                feedback.setdefault(oid, []).append(rejected)
        if not changed:
            stalled_rounds += 1
            if stalled_rounds >= 2 or calls == 0:
                stop = 'no_progress'
                break
        else:
            stalled_rounds = 0
    else:
        if use_agent:
            stop = 'round_limit'
    if quality(current, keep)[0] == 0 and not fidelity_errors(current, baseline):
        stop = 'validated'
    return current, moves, log, {'agent_calls': calls, 'stop_reason': stop,
                                'fidelity_errors': fidelity_errors(current, baseline)}
