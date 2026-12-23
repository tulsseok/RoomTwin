"""physics.py — the MuJoCo physics pass of the support check (0 model calls).

Extends the support-check owner (room_qc/validate + realism_authoring/acceptance) — not a new stage: the
built room is exported by the room's own exporter (room_ops/export/mujoco_scene.py) and stepped in MuJoCo so that the
claims the check makes from boxes and bottom vertices are tested by contact dynamics:

  1. start penetrations   every free body's deepest contact with another object at t = 0 (scan pose).
  2. bounded projection   each free body is translated out of its deepest contact, iteratively (no free settle).
                          A body whose total translation would exceed CAP_M is NOT moved: it is held at its scan pose
                          and reported (kind physics_penetration). The scan pose is evidence; physics may only move an
                          object within CAP_M.
  3. short settle         SETTLE_S of gravity from the projected state. A body that falls (> FALL_M down) or whose
                          total move from the scan pose exceeds CAP_M is reported with its cause (no_support /
                          wrong_support / unstable_support / penetration) and keeps its scan pose.
  4. un-weld              floor-standing scenery (tables, beds, cabinets without joints ...) is exported FREE for this
                          pass (mujoco_scene --unweld all); those that stay at rest are listed in `unwelded`, which
                          the final simulate export reads (mujoco_scene --physics-from) so they stay free bodies.
  5. joint sweep          every limited hinge / slide is swept lower -> upper kinematically; a part entering another
                          object deeper than JOINT_PEN_M is a blocked joint (pair reported). A FREE blocker is moved
                          out of the swept volume when that takes <= CAP_M and puts it into nothing else; otherwise the
                          joint range is limited to the free interval around its closed pose (`joint_limits`, read by
                          mujoco_scene --physics-from) and reported.
  6. rows                 every reported object becomes ONE structured row (tool_rows): object_id, kind
                          (start_penetration / no_support / wrong_support / falls / moves_beyond_cap / settles /
                          joint_blocked [with <id>] / soft_passes_through), numbers, allowed_move_m (cap minus what it
                          already moved from its scan pose), suggested_fix (steps 2/3/5 = a SUGGESTION), blocking.
  THE TOOL NEVER EDITS; the agent takes part in checking and placing -> placement_loop (stage 2, scene_init/seed.py;
  owner of the agent = scene_init/layout/agent_loop.run_physics_agent = the physics judge (frames + photo);
  placement_loop + accept_all = its 0-call stand-in): build
  -> tool -> the agent answers the reported objects only (accept the suggested fix / own move / keep + reason) -> apply_decisions (CODE)
  refuses any move ending farther than CAP_M from the scan pose -> SHELL `center` via room_qc/fix._shift_vec3 ->
  rebuild -> re-check. The acceptance gate runs the same tool on the build it checks (acceptance_pass, no edit) and
  validate(physics=True) reads its blocking rows.

CAP_M = 0.05 m. Why: the support check itself accepts -2 / +1 cm (check_support) and a drift < 2 cm is called "at rest";
5 cm = 2.5x the
check's own tolerance, i.e. a correction of scan-box noise, not a re-placement. POST-HOC: set after seeing the start
penetrations of one development room (0.10-0.30 m for three exploding bodies, which the cap leaves as defects).
Override: $LR_PHYSPASS_CAP_M.
Furniture with doors / drawers (any object with a hinge / slide joint) STAYS WELDED in this pass and in the final export:
heavy built-ins are fixed bodies in robot simulators; only their joints are swept (step 5), and a blocked joint is fixed by
moving the free neighbour (or limiting the range), never the welded furniture (routing: supervise/route.physics_owner).

Run (the agent's tool; exporter + simulation run as subprocesses of $LR_MUJOCO_PYTHON):
     python -m litereality_agent.pipeline.room_qc.physics check  --room <room> [--work <dir>]   (prints the rows)
     python -m litereality_agent.pipeline.room_qc.physics object <id> --room <room>             (rows naming <id>)
     python -m litereality_agent.pipeline.room_qc.physics apply <decisions.json> --room <room>  (code-checked edit)
     python -m litereality_agent.pipeline.room_qc.physics loop --scripted --room <room> --work <dir> [--rounds N]
Readers: scene_init/seed.run (placement_loop, our path + $LR_PHYSPASS_LOOP=1), realism_authoring/acceptance.finish
(acceptance_pass), room_qc/validate._validate(physics=True) (blocking rows into `failing`),
room_ops/export/mujoco_scene.export(physics_from=...) via pipeline/simulate.run (unwelded + joint_limits),
realism_authoring/acceptance._route_physics -> supervise/ledger.append_request (one request row per blocking row).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPORT = "physics_pass.json"
SUPPORT_ANSWERS = "support_answers.json"   # code-stored photo answers (physics ask-support); reader = apply mode
VERTICAL_LEDGER = "vertical_moves.json"   # code-checked vertical moves beyond the cap (apply_decisions -> enforce_cap)
SCHEMA = "physics-pass/1"
CAP_M = float(os.environ.get("LR_PHYSPASS_CAP_M", "0.05") or 0.05)
PEN_TOL_M = 0.001      # deeper than 1 mm = a start penetration
SETTLE_S = 2.0         # seconds of settle
FALL_M = 0.10          # drop > 10 cm = fell
REST_M = 0.02          # settle drift < 2 cm = at rest
JOINT_PEN_M = 0.005    # a swept part > 5 mm inside another object = blocked
JOINT_POSES = 40
TOPPLE_DEG = 15.0      # [arbitrary value]: a soft item whose settle turns
                       # it more than this (rigid part) toppled = a placement defect (soft_toppled -> tool row falls)
PROJ_ITERS = 80
SUPPORT_RAYS = 7       # [arbitrary] rays per side over a prop's footprint (inset 10 %) for the support search
SUPPORT_SHARE = 0.25   # [arbitrary] share of those rays a body must catch to be a support candidate
SUPPORT_Q = 0.75       # [arbitrary] a support's top = this quantile of its ray hits (a rim around a cut-out counts)
DEFECT_KINDS = ("physics_penetration", "physics_fell", "physics_moved_beyond_cap", "physics_joint_blocked")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


# ─────────────────────────────────────────── simulation (runs under the MuJoCo python) ───────────────────────────────
def soft_toppled(tilt_deg: float, through: bool, drop: float) -> bool:
    """A soft item that turned more than TOPPLE_DEG while settling, without passing through or falling, toppled."""
    return bool(tilt_deg > TOPPLE_DEG and not through and drop <= FALL_M)


def soft_tilt_deg(v0, v1) -> float:
    """Rotation angle (deg) of the best rigid fit (Kabsch) of a flex's settled vertices to its start vertices."""
    import numpy as np
    a, b = np.asarray(v0, float), np.asarray(v1, float)
    a, b = a - a.mean(0), b - b.mean(0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    r = (u @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)) or 1.0)]) @ vt).T
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


def body_roots(mujoco, m) -> dict:
    """{body id: its object root} = the top body below the world, or below a body named "room" (our exporter's room body).
    Module level so that an outside scorer reads riders by the same rule as this check."""
    bn = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"   # noqa: E731
    room_ids = {b for b in range(m.nbody) if bn(b) == "room"}

    def root_of(b):
        while m.body_parentid[b] != 0 and m.body_parentid[b] not in room_ids:
            b = m.body_parentid[b]
        return b
    return {b: root_of(b) for b in range(m.nbody)}


def riders_on_parts(mujoco, m, d, roots: dict, is_free: set) -> dict:
    """The rider rule (a monitor standing ON a lifted table top is not a blocker of that lift): {joint id: {free root body ids
    resting on a part that joint moves}} at the state in `d` (contact gap <= RIDE_GAP_M and not deeper than
    PEN_BLOCK_M - a body deep inside the part starts IN it, that is the start-penetration defect - normal from the part up,
    z > 0.5). A rider moves with the part: the sweep does not count it as a blocker and the drive gives it a free joint.
    ONE owner of the rider rule, read by simulate and by outside scorers.
    `d` must hold the contacts of the current state (mj_forward / mj_collision done by the caller)."""
    import numpy as np

    def in_sub(b, jb):
        while b != 0:
            if b == jb:
                return True
            b = m.body_parentid[b]
        return False
    out = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) or not m.jnt_limited[j]:
            continue
        jb = int(m.jnt_bodyid[j])
        rs = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 < 0 or c.geom2 < 0 or not -PEN_BLOCK_M <= float(c.dist) <= RIDE_GAP_M:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            s1, s2 = in_sub(b1, jb), in_sub(b2, jb)
            if s1 == s2:
                continue
            r = roots[b2 if s1 else b1]
            up = np.array(c.frame[:3], float) * (1.0 if s1 else -1.0)   # normal geom1 -> geom2, oriented part -> other
            if r in is_free and r != roots[jb] and up[2] > 0.5:
                rs.add(r)
        if rs:
            out[j] = rs
    return out


def simulate(xml: str, layout: str, cap: float = CAP_M, settle_s: float = SETTLE_S) -> dict:
    import mujoco
    import numpy as np

    recs = {}
    for o in json.loads(Path(layout).read_text())["objects"]:
        for k in (o.get("handle"), o.get("id")):
            if k:
                recs[k] = o
    m = mujoco.MjModel.from_xml_path(xml)
    # The MuJoCo 4.0.1 default collision (nativeccd + multiccd) stays - no flag is set here (3.x-style
    # libccd threw a table 384 m); no speculative contacts (no effect, +63 % time); sleeping stays OFF (it
    # changed 7 / 44 final poses); a thread pool of THREADS gave bit-identical results in 19 % less time.
    d = mujoco.MjData(m)
    _threads(mujoco, d)
    bn = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
    room_ids = {b for b in range(m.nbody) if bn(b) == "room"}

    free = [b for b in range(m.nbody) if m.body_jntnum[b] == 1
            and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    qadr = {b: int(m.jnt_qposadr[m.body_jntadr[b]]) for b in free}
    vadr = {b: int(m.jnt_dofadr[m.body_jntadr[b]]) for b in free}
    is_free = set(free)
    mass = {b: float(m.body_subtreemass[b]) for b in free}
    roots = body_roots(mujoco, m)   # module level (outside scorers use the same rule)

    def contacts():
        """[(root1, root2, dist, normal 1->2, pos)] between different objects."""
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 < 0 or c.geom2 < 0:    # a flex (soft item) contact has no geom; read by the soft check below
                continue
            r1, r2 = roots[int(m.geom_bodyid[c.geom1])], roots[int(m.geom_bodyid[c.geom2])]
            if r1 == r2:
                continue
            out.append((r1, r2, float(c.dist), np.array(c.frame[:3], float), np.array(c.pos, float)))
        return out

    def penetrations():
        pen = {}
        for r1, r2, dist, _, _ in contacts():
            if dist < -PEN_TOL_M:
                for x, y in ((r1, r2), (r2, r1)):
                    if x in is_free and dist < pen.get(x, (0.0, None))[0]:
                        pen[x] = (dist, y)
        return pen

    def settle(hold: set, seconds: float):
        q_hold = {b: d.qpos[qadr[b]:qadr[b] + 7].copy() for b in hold}
        start = {b: d.xpos[b].copy() for b in free}
        vmax = {b: 0.0 for b in free}
        n = int(seconds / m.opt.timestep)
        status = "ok"
        for i in range(n):
            mujoco.mj_step(m, d)
            for b, q in q_hold.items():
                d.qpos[qadr[b]:qadr[b] + 7] = q
                d.qvel[vadr[b]:vadr[b] + 6] = 0.0
            if not np.isfinite(d.qpos).all():
                status = f"NaN at step {i}"
                break
            if i % 10 == 0:
                for b in free:
                    vmax[b] = max(vmax[b], float(np.linalg.norm(d.cvel[b][3:])))
        mujoco.mj_forward(m, d)
        return start, vmax, status

    def state_of(b, start_pos, vmax):
        dr = d.xpos[b] - start_pos[b]
        dist = float(np.linalg.norm(dr))
        if vmax[b] > 5 or dist > 0.5:
            return "explodes", dist, float(dr[2])
        if dr[2] < -FALL_M:
            return "falls", dist, float(dr[2])
        return ("moves >2cm" if dist > REST_M else "at rest"), dist, float(dr[2])

    def summary(states, pen):
        return {"free_bodies": len(free),
                "start_penetration_gt_1mm": sum(1 for b in pen),
                "start_penetration_gt_1cm": sum(1 for b, (dist, _) in pen.items() if -dist > 0.01),
                "at_rest": sum(s == "at rest" for s in states.values()),
                "moves": sum(s == "moves >2cm" for s in states.values()),
                "falls": sum(s == "falls" for s in states.values()),
                "explodes": sum(s == "explodes" for s in states.values())}

    def sweep(skip_blockers=()):
        """Kinematic sweep of every limited hinge / slide from the current state."""
        q_now = d.qpos.copy()
        res = {}
        for j in range(m.njnt):
            if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            if not m.jnt_limited[j]:
                continue
            res[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"] = sweep_one(j, q_now)
        d.qpos[:] = q_now
        mujoco.mj_forward(m, d)
        return res

    def in_sub(b, jb):
        while b != 0:
            if b == jb:
                return True
            b = m.body_parentid[b]
        return False

    def sweep_one(j, q_now):
        jb = int(m.jnt_bodyid[j])
        own = roots[jb]
        lo, hi = (float(x) for x in m.jnt_range[j])
        adr = int(m.jnt_qposadr[j])
        q0 = float(q_now[adr])
        qs = np.linspace(lo, hi, JOINT_POSES)
        blocked = []          # per pose: (depth, blocker root, push vector for the blocker)
        for q in qs:
            d.qpos[:] = q_now
            d.qpos[adr] = q
            # positions + collision only (the sweep reads geom-geom contacts, nothing dynamic).
            # mj_forward would also solve the flex M+K at every pose: 66 ms vs 1.6 ms per pose, with
            # identical geom-geom contact lists
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            worst = (0.0, None, None)
            for i in range(d.ncon):
                c = d.contact[i]
                if c.geom1 < 0 or c.geom2 < 0:    # flex contact (soft item), not a swept rigid part
                    continue
                g1, g2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                s1, s2 = in_sub(g1, jb), in_sub(g2, jb)
                if s1 == s2:
                    continue
                other = g2 if s1 else g1
                if roots[other] == own or roots[other] in riders.get(j, ()):   # a rider moves with the part
                    continue
                if c.dist < -JOINT_PEN_M and c.dist < worst[0]:
                    n = np.array(c.frame[:3], float)          # normal geom1 -> geom2
                    push = (n if s1 else -n) * (-float(c.dist) + 0.002)   # move the blocker away from the part
                    worst = (float(c.dist), roots[other], push)
            blocked.append(worst)
        hit = [(i, w) for i, w in enumerate(blocked) if w[1] is not None]
        out = {"object": bn(own), "type": "hinge" if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide",
               "range": [round(lo, 4), round(hi, 4)], "closed_q": round(q0, 4), "hits": bool(hit)}
        if hit:
            i, w = min(hit, key=lambda t: t[1][0])
            out.update({"worst_penetration_m": round(-w[0], 4), "hits_object": bn(w[1]), "at_q": round(float(qs[i]), 4),
                        "blockers": sorted({bn(x[1]) for _, x in hit})})
            # free interval around the closed pose (the pose index nearest q0)
            k0 = int(np.argmin(np.abs(qs - q0)))
            a = k0
            while a - 1 >= 0 and blocked[a - 1][1] is None:
                a -= 1
            b = k0
            while b + 1 < len(qs) and blocked[b + 1][1] is None:
                b += 1
            out["free_range"] = [round(float(qs[a]), 4), round(float(qs[b]), 4)] if blocked[k0][1] is None else None
            out["_push"] = {}
            for _, x in hit:
                p = out["_push"].setdefault(x[1], np.zeros(3))
                if np.linalg.norm(x[2]) > np.linalg.norm(p):
                    out["_push"][x[1]] = x[2]
        d.qpos[:] = q_now                                   # leave the state as it was given
        mujoco.mj_forward(m, d)
        return out

    # ── BEFORE: raw settle from the scan pose ──
    mujoco.mj_forward(m, d)
    riders = riders_on_parts(mujoco, m, d, roots, is_free)
    pen0 = penetrations()
    joints0 = sweep()
    scan_q = d.qpos.copy()
    scan_pos = {b: d.xpos[b].copy() for b in free}
    st0, vmax0, status0 = settle(set(), settle_s)
    before_states = {b: state_of(b, st0, vmax0)[0] for b in free}
    before = summary(before_states, pen0)
    before["joints_swept"] = len(joints0)
    before["joints_hitting"] = sum(v["hits"] for v in joints0.values())
    before["settle_status"] = status0

    # ── 2. bounded projection from the scan pose ──
    mujoco.mj_resetData(m, d)
    d.qpos[:] = scan_q
    mujoco.mj_forward(m, d)
    held: set = set()
    offset = {b: np.zeros(3) for b in free}
    for _ in range(PROJ_ITERS):
        deepest = {}
        for r1, r2, dist, n, _p in contacts():
            if dist >= -PEN_TOL_M:
                continue
            for body, other, sign in ((r2, r1, 1.0), (r1, r2, -1.0)):
                if body not in is_free or body in held:
                    continue
                share = 1.0
                if other in is_free and other not in held:
                    share = mass[other] / max(mass[body] + mass[other], 1e-9)   # the lighter one moves more
                push = sign * n * (-dist) * share
                if body not in deepest or -dist > deepest[body][0]:
                    deepest[body] = (-dist, push + sign * n * 0.0005)
        if not deepest:
            break
        for b, (_depth, push) in deepest.items():
            nxt = offset[b] + push
            if float(np.linalg.norm(nxt)) > cap:
                held.add(b)                       # beyond the cap: back to the scan pose, held, reported
                offset[b] = np.zeros(3)
                d.qpos[qadr[b]:qadr[b] + 3] = scan_q[qadr[b]:qadr[b] + 3]
                continue
            offset[b] = nxt
            d.qpos[qadr[b]:qadr[b] + 3] = scan_q[qadr[b]:qadr[b] + 3] + nxt
        mujoco.mj_forward(m, d)
    pen_left = penetrations()
    projected_q = d.qpos.copy()

    # support analysis at the projected state (cause of a later fall / slide)
    below = {b: set() for b in free}
    for r1, r2, dist, n, p in contacts():
        if dist > 0.003:
            continue
        for body, other, sign in ((r2, r1, 1.0), (r1, r2, -1.0)):
            if body in is_free and (sign * n)[2] > 0.5 and p[2] < d.xpos[body][2]:
                below[body].add(bn(other))

    # ── 3. short settle from the projected state ──
    def flex_verts():
        return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i) or f"flex{i}":
                d.flexvert_xpos[m.flex_vertadr[i]:m.flex_vertadr[i] + m.flex_vertnum[i]].copy() for i in range(m.nflex)}
    flex0 = flex_verts()
    st1, vmax1, status1 = settle(held, settle_s)
    flex1 = flex_verts()
    objects, moves, defects = {}, {}, []
    after_states = {}
    for b in free:
        name = bn(b)
        rec = recs.get(name, {})
        declared = rec.get("rests_on") or rec.get("attached_to")
        state, drift, dz = state_of(b, st1, vmax1)
        total = d.xpos[b] - scan_pos[b]
        tot = float(np.linalg.norm(total))
        row = {"declared_support": declared, "supported_by": sorted(below[b]),
               "start_penetration_m": round(-pen0[b][0], 4) if b in pen0 else 0.0,
               "start_penetration_with": bn(pen0[b][1]) if b in pen0 else None,
               "projection_m": round(float(np.linalg.norm(offset[b])), 4), "settle_state": state,
               "settle_drift_m": round(drift, 4), "total_move_m": round(tot, 4), "held": b in held,
               "category": rec.get("category"), "mass_kg": round(mass[b], 3)}
        cause = None
        if b in held:
            cause = "penetration"
            kind = "physics_penetration"
            row["detail"] = (f"starts {row['start_penetration_m']:.3f} m inside {row['start_penetration_with']}; "
                             f"resolving it needs > {cap:.2f} m (cap) - kept at the scan pose")
        elif state in ("falls", "explodes") or tot > cap:
            if not below[b]:
                cause = "no_support"
            elif declared and declared not in below[b]:
                cause = "wrong_support"
            elif b in pen_left:
                cause = "penetration"
            else:
                cause = "unstable_support"
            kind = "physics_fell" if state in ("falls", "explodes") else "physics_moved_beyond_cap"
            row["detail"] = (f"{state} after {settle_s:.1f} s, {tot:.3f} m from the scan pose (cap {cap:.2f} m); "
                             f"declared support {declared}, touching below {sorted(below[b]) or 'nothing'}")
        if cause:
            row["defect"] = kind
            row["cause"] = cause
            defects.append({"id": name, "kind": kind, "cause": cause, "detail": row["detail"],
                            "with": row["start_penetration_with"] if cause == "penetration" else declared})
            d.qpos[qadr[b]:qadr[b] + 7] = scan_q[qadr[b]:qadr[b] + 7]       # not silently moved
            after_states[b] = "defect"
        else:
            after_states[b] = state
            if tot > 0.002:
                moves[name] = {"dxyz": [round(float(x), 4) for x in total], "dist_m": round(tot, 4),
                               "why": "projection" if row["projection_m"] > 0.002 else "settle"}
        objects[name] = row
    # corrected state = scan pose of every joint (doors closed, defects at the scan pose) + the accepted translations of the
    # free bodies (SHELL has center + yaw; the settle rotation is reported, not written)
    settled = d.qpos.copy()
    d.qpos[:] = scan_q
    d.qvel[:] = 0.0
    for b in free:
        if after_states[b] != "defect":
            d.qpos[qadr[b]:qadr[b] + 3] = settled[qadr[b]:qadr[b] + 3]
    mujoco.mj_forward(m, d)

    # ── 4b. resolving-direction fixes for every defect body: the bounded projection only pushes along
    # contact normals within CAP_M, so a prop 25-30 cm inside a table's cloth or floating above its support
    # stays a defect. Candidates, tried in order:
    #   (1) VERTICAL: put its bottom on the highest collision surface under its footprint that lies below
    #     its top (lift out of a support it is inside, or drop onto the support it floats above); xy
    #     unchanged. The cap does NOT bound this vertical move (scan xy is the evidence; scan height inside
    #     / above a support is the error).
    #   (2) SIDE: push out of the partner it starts in along the axis of least box overlap, horizontal only,
    #     <= CAP_M.
    # CODE CHECK of a candidate: at the new pose it penetrates nothing deeper than PEN_TOL_M, then a short
    # settle with every other body held leaves it at rest (< REST_M drift, no fall) and its xy within CAP_M
    # of the scan xy. Passing -> a checked suggested fix (`resolves`); else the reason (`resolve_refused`).
    # Never applied here (the tool never edits).
    corrected_q = d.qpos.copy()
    geoms_of: dict = {}
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        geoms_of.setdefault(roots[int(m.geom_bodyid[g])], []).append(g)

    def geom_box(g):
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R = d.geom_xmat[g].reshape(3, 3)
        pts = np.array([d.geom_xpos[g] + R @ (c + np.array([sx, sy, sz]) * h)
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        return pts.min(0), pts.max(0)

    def body_box(r):
        bs = [geom_box(g) for g in geoms_of.get(r, [])]
        if not bs:
            return None
        return np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0)

    def ray_tops(b, lo, hi, own_b, box_tops):
        """Support search (see the caller): {support name: top z} from rays straight down over the object's footprint,
        or None when nothing is found (the box tops stay). own_b = body ids of its declared support / the body it
        starts inside (their surfaces may lie above the object's top, as in the box rule)."""
        z0 = float(hi[2]) + 0.002
        for k_ in own_b:
            if k_ is not None and k_ >= 0 and k_ not in room_ids and bn(k_) in box_tops:
                z0 = max(z0, float(box_tops[bn(k_)]) + 0.002)
        hits: dict = {}
        n_ray = 0
        gid = np.zeros(1, np.int32)
        down = np.array([0.0, 0.0, -1.0])
        # collision geoms only (the visual class has contype = conaffinity = 0 and its own group)
        cgr = {int(m.geom_group[g]) for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]}
        mask = np.array([1 if i in cgr else 0 for i in range(6)], np.uint8)
        for fx in np.linspace(0.1, 0.9, SUPPORT_RAYS):
            for fy in np.linspace(0.1, 0.9, SUPPORT_RAYS):
                n_ray += 1
                p = np.array([lo[0] + fx * (hi[0] - lo[0]), lo[1] + fy * (hi[1] - lo[1]), z0])
                excl, seen = b, set()
                for _layer in range(6):
                    dist = mujoco.mj_ray(m, d, p, down, mask, 1, int(excl), gid)
                    if dist < 0 or gid[0] < 0:
                        break
                    zb = float(p[2] - dist)
                    gb = int(m.geom_bodyid[gid[0]])
                    r_ = roots[gb]
                    if r_ != b and (zb <= float(hi[2]) + 0.002 or r_ in own_b) and r_ not in seen:
                        hits.setdefault(bn(r_), []).append(zb)
                        seen.add(r_)
                    if r_ in room_ids:
                        break
                    p = np.array([p[0], p[1], zb - 0.001])
                    excl = gb
        out = {k_: float(np.quantile(v, SUPPORT_Q)) for k_, v in hits.items() if len(v) >= SUPPORT_SHARE * n_ray}
        # the shell keeps its box top (its pieces are axis boxes, so the box top is exact) - and mj_ray skips a transparent
        # geom: the exporter's floor / ceiling boxes have rgba alpha 0 (no ray hits the floor)
        if FLOOR_BODY in box_tops:
            out[FLOOR_BODY] = float(box_tops[FLOOR_BODY])
        return out if (hits or out) else None

    defect_bodies = [bb_ for bb_ in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x_["id"]) for x_ in defects)
                     if bb_ >= 0 and bb_ in is_free]

    def check(b, delta, keep=None):
        d.qpos[:] = corrected_q
        d.qvel[:] = 0.0
        # every OTHER defect body is parked far below the room for this check (held there): each defect's fix is checked
        # on its own, the next round re-checks the pair (lifting a cutting board out of a table hit the
        # cleaver still held inside it and "exploded")
        for k_, ob in enumerate(defect_bodies):
            if ob != b and bn(ob) != keep:   # the target support itself stays (parking it would drop the object)
                d.qpos[qadr[ob]:qadr[ob] + 3] = [50.0 + 3.0 * k_, 50.0, -50.0]
        d.qpos[qadr[b]:qadr[b] + 3] = scan_q[qadr[b]:qadr[b] + 3] + delta
        mujoco.mj_forward(m, d)
        # "new penetration" = deeper than the tool's blocking depth PEN_BLOCK_M (a shallower contact is not a blocking row)
        pen = [(dist, o) for r1, r2, dist, _n, _p in contacts() for x, o in ((r1, r2), (r2, r1))
               if x == b and dist < -PEN_BLOCK_M]
        if pen:
            worst = min(pen, key=lambda t: t[0])
            return f"new penetration {(-worst[0]):.3f} m into {bn(worst[1])}"
        st, vm, status = settle(set(free) - {b}, settle_s / 2)
        state, drift, _dz = state_of(b, st, vm)
        xy = float(np.linalg.norm((d.xpos[b] - scan_pos[b])[:2]))
        if status != "ok" or state != "at rest":
            return f"not at rest after {settle_s / 2:.1f} s ({state}, {drift:.3f} m)"
        if xy > cap:
            return f"xy ends {xy:.3f} m from the scan xy > cap {cap:.2f} m"
        return None

    resolves, resolve_refused, support_candidates = {}, {}, {}
    for x in defects:
        if x["kind"] not in ("physics_penetration", "physics_fell", "physics_moved_beyond_cap"):
            continue
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x["id"])
        if b < 0 or b not in is_free:
            continue
        d.qpos[:] = corrected_q
        d.qpos[qadr[b]:qadr[b] + 3] = scan_q[qadr[b]:qadr[b] + 3]
        mujoco.mj_forward(m, d)
        bb = body_box(b)
        if bb is None:
            continue
        lo, hi = bb
        core_lo, core_hi = lo[:2] + 0.25 * (hi[:2] - lo[:2]), hi[:2] - 0.25 * (hi[:2] - lo[:2])
        declared = (objects.get(x["id"]) or {}).get("declared_support")
        own = {k for k in (declared, x.get("with")) if k}
        tops: dict = {}
        for r, gs in geoms_of.items():
            if r == b:
                continue
            for g in gs:
                glo, ghi = geom_box(g)
                if ghi[0] < core_lo[0] or glo[0] > core_hi[0] or ghi[1] < core_lo[1] or glo[1] > core_hi[1]:
                    continue
                # a surface below the object's top; for its OWN support / the body it starts
                # inside also a top above it (the object is fully inside: a cutting board
                # 0.25-0.30 m inside a table's cloth) never for the room shell itself (a table
                # starting in the wall would be "lifted onto the top of room" = the ceiling):
                # from the shell only a surface below the object's top (the floor) counts
                if ghi[2] > hi[2] + 0.002 and not (bn(r) in own and r not in room_ids and ghi[2] > lo[2]):
                    continue
                tops[bn(r)] = max(tops.get(bn(r), -1e9), float(ghi[2]))
        # support search: the box top above is only the bound of a support's convex pieces (a headboard,
        # a hutch, a crumpled sheet, the rim of a counter cut-out), so placing on it can "fall". The top
        # a prop can stand on = the collision surface straight under its footprint: rays down over a
        # SUPPORT_RAYS^2 grid, every hit layer per body (a body is passed through to the next one
        # below), a body counts when it catches >= SUPPORT_SHARE of the rays at a height below the start
        # (object top; for its own support also above it, as before), its top = SUPPORT_Q quantile of
        # its hits.
        rt = ray_tops(b, lo, hi, {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, k) for k in own}, tops)
        if rt is not None:
            tops = rt
        # support order (the highest surface alone picks unrelated neighbours): the DECLARED support
        # first (layout rests_on), then the body it starts inside, then the others from the highest
        order = list(dict.fromkeys(k for k in (declared, x.get("with")) if k in tops))
        # another surface only when neither its declared support nor the body it starts inside offers
        # one (else a cutting board declared on a table is "dropped onto the floor")
        if not order:
            order = [k for k, _v in sorted(tops.items(), key=lambda t: -t[1])][:2]
        cands = []
        for sup in order:
            dz = tops[sup] - float(lo[2]) + 0.002
            if abs(dz) > 0.002:
                cands.append((np.array([0.0, 0.0, dz]), ("lift onto" if dz > 0 else "drop onto") + f" the top of {sup}", True, sup))
        other = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x.get("with") or "") if x.get("with") else -1
        ob = body_box(other) if other is not None and other >= 0 else None
        if ob is not None:
            ov = np.minimum(hi, ob[1]) - np.maximum(lo, ob[0])
            if (ov > 0).all():
                ax = int(np.argmin(ov[:2]))
                sign = 1.0 if (lo[ax] + hi[ax]) > (ob[0][ax] + ob[1][ax]) else -1.0
                push = np.zeros(3)
                push[ax] = sign * (float(ov[ax]) + 0.002)
                if float(np.linalg.norm(push)) <= cap:
                    cands.append((push, f"push out of {x['with']} along {'xy'[ax]}", False, None))
        why = []
        # every surface under its footprint = a support CANDIDATE (code), with the vertical move
        # that puts its bottom on that top; the agent may answer "rests on <candidate>" (closed), never a free dz.
        # "room" = the shell (floor) body; a declared Floor* support is the shell.
        support_candidates[x["id"]] = {k: round(float(v) - float(lo[2]) + 0.002, 4) for k, v in sorted(tops.items())}
        for delta, by, vertical, sup in cands:
            bad = check(b, delta, keep=sup)
            if bad is None:
                resolves[x["id"]] = {"dxyz": [round(float(v), 4) for v in delta], "dist_m": round(float(np.linalg.norm(delta)), 4),
                                     "by": by, "vertical": vertical, "checked": True, "onto": sup,
                                     "declared_support": declared}
                break
            why.append(f"{by}: {bad}")
        if x["id"] not in resolves:
            resolve_refused[x["id"]] = "; ".join(why) or "no candidate (no surface under its footprint, no box overlap)"
    d.qpos[:] = corrected_q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    # ── 5. joint sweep on the corrected state ──
    joints = sweep()
    joint_limits, joint_moves = {}, []
    for jn, jr in joints.items():
        if not jr["hits"]:
            jr.pop("_push", None)
            continue
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        freed = False
        for blk, _push in sorted(jr.get("_push", {}).items(), key=lambda t: -float(np.linalg.norm(t[1]))):
            name = bn(blk)
            if blk not in is_free or objects.get(name, {}).get("defect"):
                continue
            cur = d.qpos[qadr[blk]:qadr[blk] + 3].copy()
            step = np.zeros(3)
            push = _push
            for _it in range(8):                      # move the blocker out of the swept volume, step by step, <= cap
                step = step + push
                if float(np.linalg.norm(cur + step - scan_pos[blk])) > cap:
                    break
                d.qpos[qadr[blk]:qadr[blk] + 3] = cur + step
                mujoco.mj_forward(m, d)
                again = sweep_one(j, d.qpos.copy())
                if blk not in again.get("_push", {}):
                    pen_now = penetrations()
                    if blk not in pen_now:
                        freed = True
                    break
                push = again["_push"][blk]
            if freed:
                new_total = cur + step - scan_pos[blk]
                joint_moves.append({"joint": jn, "object": jr["object"], "moved": name,
                                    "dxyz": [round(float(x), 4) for x in step], "dist_m": round(float(np.linalg.norm(step)), 4)})
                moves[name] = {"dxyz": [round(float(x), 4) for x in new_total], "dist_m": round(float(np.linalg.norm(new_total)), 4),
                               "why": f"frees joint {jn} of {jr['object']}"}
                break
            d.qpos[qadr[blk]:qadr[blk] + 3] = cur
            mujoco.mj_forward(m, d)
        jr.pop("_push", None)
        jr["resolved_by_move"] = freed
        if not freed:
            joint_limits[jn] = jr.get("free_range")
            defects.append({"id": jr["object"], "kind": "physics_joint_blocked", "cause": "neighbour_in_swept_volume",
                            "with": jr["hits_object"], "joint": jn,
                            "detail": f"joint {jn} of {jr['object']} enters {jr['hits_object']} {jr['worst_penetration_m']:.3f} m "
                                      f"at q={jr['at_q']}; neighbour cannot move within {cap:.2f} m - range limited to "
                                      f"{jr.get('free_range')}"})
    # ── 5b. PID joint drive: each limited joint driven to its open limit by a force-limited PID actuator
    # (MjSpec add_actuator + set_to_pid), the other free bodies welded where they are; a joint that reaches
    # < PID_REACH of its range while its moving part presses another body = blocked, the blocker named (a
    # sibling part of the same object = the asset). The kinematic sweep above stays (it finds the overlap
    # volume and the free range); this one feels force.
    # The drive runs on the ranges THIS check sets (joint_limits, what the deliverable export reads via
    # physics_from), riders free on their part; a joint the drive still finds blocked inside that range gets
    # the range it reached under force (closed pose .. reached pose, inside the sweep's range) - the drive's
    # force test, not only the 5 mm sweep, sets the limit (joint_limit_source). A drive that goes non-finite
    # sets nothing (stays blocking).
    jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
              if m.jnt_limited[j] and int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
              and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)]
    joint_limit_source = {jn: "sweep" for jn, v in joint_limits.items() if v}
    rider_names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): sorted(bn(r) for r in rs) for j, rs in riders.items()}
    try:
        pid = pid_drive(xml, jnames, ranges={k: v for k, v in joint_limits.items() if v and v[1] - v[0] > JOINT_MIN_RANGE},
                        riders=rider_names)
    except Exception as exc:   # noqa: BLE001 - the drive is an extra check; its failure is reported, the pass goes on
        pid = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    for jn, pj in (pid.items() if isinstance(pid, dict) and "error" not in pid else ()):
        if not pj.get("blocked") or pj.get("status") != "ok" or pj.get("q_reached") is None:
            continue
        if jn in joint_limits and joint_limits[jn] is None:   # the sweep found the CLOSED pose blocked: no range is free
            continue
        q0 = float(joints.get(jn, {}).get("closed_q", pj["range"][0]))
        lo_r, hi_r = pj["range"]
        a_, b_ = sorted((q0, float(pj["q_reached"])))
        a_, b_ = max(a_, lo_r), min(b_, hi_r)
        joint_limits[jn] = [round(a_, 4), round(b_, 4)] if b_ - a_ > JOINT_MIN_RANGE else [round(q0, 4), round(q0, 4)]
        joint_limit_source[jn] = "drive" if joint_limit_source.get(jn) != "sweep" else "sweep+drive"
    # soft items (flex): "passes through" = its lowest vertices end more than FALL_M below where they
    # started (the cloth went through its support instead of resting on it, as a throw without collision
    # thickness does)
    soft = {}
    # soft items come from the VLM's per-object properties; besides the drop, the
    # report carries the deepest contact of each flex at the end of the settle (what it rests on, how deep) and how far its
    # shape changed (mean vertex move, after the mean translation is removed = deformation)
    flex_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i) or f"flex{i}" for i in range(m.nflex)]
    deepest = {}
    for i in range(d.ncon):
        c = d.contact[i]
        for k in (0, 1):
            fi = int(c.flex[k])
            if fi >= 0:
                og = int(c.geom2 if k == 0 else c.geom1)
                other = bn(roots[int(m.geom_bodyid[og])]) if og >= 0 else "flex"
                if float(c.dist) < deepest.get(flex_names[fi], (0.0, None))[0]:
                    deepest[flex_names[fi]] = (float(c.dist), other)
    for fn, v0 in flex0.items():
        v1 = flex1[fn]
        drop = float(np.percentile(v0[:, 2], 5) - np.percentile(v1[:, 2], 5)) if len(v0) else 0.0
        rel = (v1 - v1.mean(0)) - (v0 - v0.mean(0)) if len(v0) else np.zeros((0, 3))
        fi = flex_names.index(fn) if fn in flex_names else -1
        rad = float(m.flex_radius[fi]) if fi >= 0 else 0.0
        finite = bool(np.isfinite(v1).all())
        through = (not finite) or deepest.get(fn, (0.0, None))[0] < -2.0 * max(rad, PEN_TOL_M)
        tilt = soft_tilt_deg(v0, v1) if finite and len(v0) > 3 else 0.0   # rigid part of the settle (toppled?)
        soft[fn] = {"vertices": int(len(v0)), "bottom_drop_m": round(drop, 4), "finite": finite,
                    "passes_through": bool(through), "fell": bool(drop > FALL_M and not through),
                    "tilt_deg": round(tilt, 2), "toppled": soft_toppled(tilt, through, drop),
                    "deform_mean_m": round(float(np.linalg.norm(rel, axis=1).mean()) if len(rel) else 0.0, 4),
                    "deform_max_m": round(float(np.linalg.norm(rel, axis=1).max()) if len(rel) else 0.0, 4),
                    "deepest_contact_m": round(deepest.get(fn, (0.0, None))[0], 4),
                    "deepest_contact_with": deepest.get(fn, (0.0, None))[1]}
        if soft[fn]["passes_through"]:
            defects.append({"id": fn, "kind": "physics_soft_passes_through", "cause": "soft_through_support",
                            "with": soft[fn]["deepest_contact_with"],
                            "detail": f"soft item {fn}: ends {-soft[fn]['deepest_contact_m']:.3f} m inside "
                                      f"{soft[fn]['deepest_contact_with']} (drop {drop:.3f} m in {settle_s:.1f} s)"})
        elif soft[fn]["toppled"]:   # tipped over on its support = a placement defect (no shape write-back)
            defects.append({"id": fn, "kind": "physics_fell", "cause": "soft_toppled", "with": soft[fn]["deepest_contact_with"],
                            "detail": f"soft item {fn}: turned {tilt:.0f} deg while settling (toppled; pose not at rest)"})
        elif soft[fn]["fell"]:
            defects.append({"id": fn, "kind": "physics_fell", "cause": "soft_fell", "with": None,
                            "detail": f"soft item {fn}: lowest vertices dropped {drop:.3f} m in {settle_s:.1f} s "
                                      f"without entering another object (fell off / no support under it)"})
    # final sweep with the accepted joint moves and the limited ranges of this check (counts only)
    for jn, lim in joint_limits.items():
        if lim:
            m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)] = lim
    mujoco.mj_forward(m, d)
    final_joints = sweep()
    for v in final_joints.values():
        v.pop("_push", None)
    pen_final = {b: v for b, v in penetrations().items() if after_states.get(b) != "defect"}
    after = {"free_bodies": len(free), "held_at_scan_pose": len(held),
             "start_penetration_gt_1mm": len(pen_final),
             "start_penetration_gt_1cm": sum(1 for _, (dist, _o) in pen_final.items() if -dist > 0.01),
             "at_rest": sum(s == "at rest" for s in after_states.values()),
             "moves": sum(s == "moves >2cm" for s in after_states.values()),
             "defects_fell_or_beyond_cap": sum(1 for x in defects if x["kind"] in ("physics_fell", "physics_moved_beyond_cap")),
             "defects_penetration": sum(1 for x in defects if x["kind"] == "physics_penetration"),
             "joints_swept": len(final_joints), "joints_hitting": sum(v["hits"] for v in final_joints.values()),
             "joints_limited": len(joint_limits), "joint_moves": len(joint_moves), "settle_status": status1}
    return {"schema": SCHEMA, "mujoco": mujoco.__version__, "cap_m": cap, "settle_s": settle_s,
            "before": before, "after": after, "objects": objects, "moves": moves, "joint_moves": joint_moves,
            "resolves": resolves, "resolve_refused": resolve_refused, "support_candidates": support_candidates,
            "joint_limits": joint_limits, "joint_limit_source": joint_limit_source, "riders": rider_names,
            "joints_before": {k: {x: y for x, y in v.items() if x != "_push"} for k, v in joints0.items()},
            "joints_after": final_joints, "defects": defects, "soft": soft, "pid_drive": pid}


THREADS = int(os.environ.get("LR_PHYSPASS_THREADS", "8") or 8)   # mju_threadpool size (bit-identical, -19 % time)
PID_HINGE_NM, PID_SLIDE_N = 20.0, 60.0   # [arbitrary] force caps = a hand push (the MuJoCo 4 trial author's choice, stated)
PID_OPEN_S, PID_HOLD_S = 3.0, 1.0        # drive ramp to the open limit, then hold (trial values)
PID_REACH = 0.95                         # a joint reaching less of its range than this is blocked (trial value)
PID_PUSH_N = 1.0                         # a contact force above this on the moving part names a blocker
PID_WORKERS = int(os.environ.get("LR_PHYSPASS_PID_WORKERS", "6") or 6)   # [arbitrary]: processes for the drive
JOINT_MIN_RANGE = 1e-4  # a kept range narrower than this = the joint cannot open (blocking; exporter holds it closed)
# a kept range is report-only when it keeps at least this share of the joint's recipe range; less (e.g. a washer
# door kept to 1.3 deg) = the part cannot be used as built -> the row stays BLOCKING. 0.5 = arbitrary (stated,
# not tuned on any room).
JOINT_KEEP_FRAC = 0.5


def joint_kept(lim, recipe, q0=None) -> bool:
    """True = the kept range `lim` [lo, hi] is wide enough to report the joint row instead of blocking on it: wider than
    JOINT_MIN_RANGE and >= JOINT_KEEP_FRAC of the recipe range [lo, hi] (no usable recipe range -> the JOINT_MIN_RANGE test alone).
    The kept range starts at the closed pose q0 (sweep free interval around q0 / drive q0 .. reached), so on a
    recipe that opens to BOTH sides of q0 (a fan's oscillation) it could never reach 50 % of the whole recipe range. So the share is measured per
    side of q0 that the recipe can reach (recipe extent > JOINT_MIN_RANGE on that side): kept extent on that side / recipe
    extent on that side; the best side counts (the part is usable as built when it opens that far one way). A recipe whose q0
    is an end (doors, drawers) has one reachable side = the old whole-range share, unchanged. q0 None (not recorded) or
    outside the recipe -> the old whole-range share."""
    if lim is None or lim[1] - lim[0] <= JOINT_MIN_RANGE:
        return False
    try:
        lo, hi = float(recipe[0]), float(recipe[1])
    except (TypeError, IndexError, ValueError):
        return True
    full = hi - lo
    if full <= JOINT_MIN_RANGE:
        return True
    if q0 is None or not (lo - 1e-9 <= float(q0) <= hi + 1e-9):
        return (lim[1] - lim[0]) >= JOINT_KEEP_FRAC * full - 1e-9
    q0 = float(q0)
    shares = [max(0.0, float(lim[1]) - q0) / (hi - q0)] if hi - q0 > JOINT_MIN_RANGE else []
    shares += [max(0.0, q0 - float(lim[0])) / (q0 - lo)] if q0 - lo > JOINT_MIN_RANGE else []
    return bool(shares) and max(shares) >= JOINT_KEEP_FRAC - 1e-9


RIDE_GAP_M = 0.003    # a free body within 3 mm above a moving part rides with it (the support analysis' 3 mm)


def _threads(mujoco, d) -> None:
    """mju_threadpool(d, THREADS) when this MuJoCo has it (4.x); never changes results (trial: bit-identical)."""
    if THREADS > 0 and hasattr(mujoco, "mju_threadpool"):
        mujoco.mju_threadpool(d, THREADS)


def _pid_xml(xml: str) -> str:
    """The drive's model as a file next to `xml` (same meshdir): free joints removed (every free body welded where it
    stands), every flexcomp rigid="true" (soft items welded the same way; see pid_drive) and no
    <keyframe>.
    The weld keeps the source's contact filter. MuJoCo filters contacts between a moving part and
    its parent body (filterparent) only while the parent's weld group is not the world; welding a free body to the world
    therefore makes each of its jointed parts collide with it (free objects pushed
    by their own parts with up to 3.2e6 N; desk lift stages start 6 cm inside their frames, which the delivered model filters).
    For every weld group whose parent weld group loses its free joint here, one <exclude> per body pair between the two
    groups is written (body names of the compiled source; an unnamed body cannot be named in an exclude and is skipped). A
    source with filterparent disabled gets none. Rooms without free bodies that carry jointed parts get none (our exporter
    keeps furniture with doors / drawers welded)."""
    import xml.etree.ElementTree as ET

    import mujoco

    sm = mujoco.MjModel.from_xml_path(xml)
    excl = []
    if not sm.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT):
        nm = lambda b: mujoco.mj_id2name(sm, mujoco.mjtObj.mjOBJ_BODY, b)   # noqa: E731
        freed = {b for b in range(1, sm.nbody) if any(int(sm.jnt_type[sm.body_jntadr[b] + k]) == int(mujoco.mjtJoint.mjJNT_FREE)
                                                       for k in range(int(sm.body_jntnum[b])))}
        group = {}
        for b in range(1, sm.nbody):
            group.setdefault(int(sm.body_weldid[b]), []).append(b)
        for c in group:
            wp = int(sm.body_weldid[sm.body_parentid[c]]) if c else 0
            if c and wp != c and wp in freed:
                excl += [(nm(x), nm(y)) for x in group[wp] for y in group[c] if nm(x) and nm(y)]
    root = ET.parse(xml).getroot()
    par = {c: p for p in root.iter() for c in p}
    for e in list(root.iter("freejoint")) + [j for j in root.iter("joint") if j.get("type") == "free"]:
        par[e].remove(e)
    for fc in root.iter("flexcomp"):
        fc.set("rigid", "true")
    # keyframes are dropped - their qpos / qvel / act sizes belong to the joints of the source model; with
    # the free joints removed (and riders' free joints added per joint in _pid_run) every compile fails with
    # "keyframe ...: invalid qpos size". The drive starts from the model's own qpos0 (= the body poses as
    # written), as for every room without keyframes (our exporter writes none).
    for kf in list(root.iter("keyframe")):
        par[kf].remove(kf)
    if excl:                                   # the source's parent filter, kept after the weld
        ce = ET.SubElement(root, "contact")
        for a, b in excl:
            ET.SubElement(ce, "exclude", {"body1": a, "body2": b})
    out = Path(xml).with_name("scene_pid_drive.xml")
    out.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return str(out)


def _pid_run(xml: str, joints: list[str], threads: bool = True, ranges: dict | None = None,
             riders: dict | None = None) -> dict:
    """The drive of each joint in `joints` on the welded model `xml` (_pid_xml): parsed once; per joint its one actuator is
    added, the spec compiled, the joint driven, the actuator deleted again - so each joint's model is the one the per-joint
    reload builds (same caps, ramp, reach rule). A worker of pid_drive (one process per chunk of joints).
    ranges = {joint: [lo, hi]} the check's own limited ranges ; riders = {joint: [free body names resting on its
    moving part]} get a free joint for that joint's run and count as moving with it."""
    ranges, riders = ranges or {}, riders or {}
    import mujoco
    import numpy as np

    spec = mujoco.MjSpec.from_file(xml)
    out = {}
    f6 = np.zeros(6)
    for jn in joints:
        js = spec.joint(jn)
        hinge = js.type == mujoco.mjtJoint.mjJNT_HINGE
        recipe = [float(js.range[0]), float(js.range[1])]
        if jn in ranges:
            js.range = [float(ranges[jn][0]), float(ranges[jn][1])]
        lo, hi = float(js.range[0]), float(js.range[1])
        ride = [spec.body(r).add_freejoint() for r in riders.get(jn, ()) if spec.body(r) is not None]
        fmax = PID_HINGE_NM if hinge else PID_SLIDE_N
        kp = fmax / (0.2 if hinge else 0.02)
        act = spec.add_actuator(name="wp3_drv", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_pid(kp=kp, dampratio=1.0, ki=kp * 0.5, imax=fmax)
        act.forcelimited = True
        act.forcerange = [-fmax, fmax]
        act.ctrllimited = True
        act.ctrlrange = [lo, hi]
        try:
            m = spec.compile()
        except Exception as exc:   # noqa: BLE001 - one joint's drive that cannot compile is reported, the others run
            m = None
            err = f"{type(exc).__name__}: {exc}"[:200]
        finally:
            spec.delete(act)
            for fj in ride:
                spec.delete(fj)
            js.range = recipe
        if m is None:   # reported, never a pass (blocked, status = the error) (e.g. ctrlrange [0, 0])
            out[jn] = {"object": jn, "type": "hinge" if hinge else "slide", "range": [lo, hi], "status": f"error: {err}",
                       "reached_frac": 0.0, "blocked": True, "blocker": None, "blocker_force_N": 0.0, "sibling": False,
                       "actuator_force": 0.0, "cap": fmax, "q_reached": None}
            continue
        d = mujoco.MjData(m)
        if threads:
            _threads(mujoco, d)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        jb = int(m.jnt_bodyid[jid])
        bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"   # noqa: E731
        room = {b for b in range(m.nbody) if bname(b) == "room"}

        def root(b):
            while m.body_parentid[b] != 0 and m.body_parentid[b] not in room:
                b = int(m.body_parentid[b])
            return b
        rid = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, r) for r in riders.get(jn, ())}
        sub = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            x = b
            while x != 0:
                if x == jb or x in rid:
                    sub[b] = True
                    break
                x = int(m.body_parentid[x])
        own = root(jb)
        adr = int(m.jnt_qposadr[jid])
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "wp3_drv")
        mujoco.mj_forward(m, d)
        n = int(round((PID_OPEN_S + PID_HOLD_S) / m.opt.timestep))
        blk: dict = {}
        status = "ok"
        for i in range(n):
            t = i * m.opt.timestep
            d.ctrl[aid] = lo + (hi - lo) * min(1.0, t / PID_OPEN_S)
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                status = f"NaN at {t:.3f}s"
                break
            if i % 10 == 0 and t > PID_OPEN_S + PID_HOLD_S - 0.5:
                for k in range(d.ncon):
                    c = d.contact[k]
                    if c.geom1 < 0 or c.geom2 < 0:
                        continue
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    if sub[b1] == sub[b2]:
                        continue
                    ob = b2 if sub[b1] else b1
                    nm = bname(ob) if root(ob) == own else bname(root(ob))   # a sibling part of the same object / another
                    mujoco.mj_contactForce(m, d, k, f6)
                    blk[nm] = max(blk.get(nm, 0.0), abs(float(f6[0])))
        q = float(d.qpos[adr])
        frac = (q - lo) / (hi - lo) if hi > lo else 0.0
        blocker = max(blk, key=blk.get) if blk else None
        blocked = status != "ok" or (frac < PID_REACH and blocker is not None and blk[blocker] > PID_PUSH_N)
        out[jn] = {"object": bname(own), "type": "hinge" if hinge else "slide", "range": [lo, hi], "status": status,
                   "reached_frac": round(frac, 3), "blocked": bool(blocked), "blocker": blocker,
                   "blocker_force_N": round(blk[blocker], 1) if blocker else 0.0,
                   "sibling": bool(blocker and (blocker == bname(own) or blocker not in {bname(root(b)) for b in range(m.nbody)})),
                   "actuator_force": round(float(d.actuator_force[aid]), 2), "cap": fmax,
                   "q_reached": round(q, 4) if np.isfinite(q) else None,
                   **({"recipe_range": recipe} if jn in ranges else {}), **({"riders": list(riders[jn])} if jn in riders else {})}
    return out


def pid_drive(xml: str, joints: list[str], workers: int | None = None, ranges: dict | None = None,
              riders: dict | None = None) -> dict:
    """Per joint, a force-limited PID drive to its open limit (others welded) -> {joint: {reached_frac, blocked,
    blocker, blocker_force_N, actuator_force, owner, sibling}} (MuJoCo python only).
    Speed (a room with flex dofs live takes 64 ms per step = ~2 min per joint): (a) soft items (flex) are welded where they stand
    like every other free body of this drive
    (flexcomp rigid="true": 1.4 ms per step). Why: the drive asks whether a moving part reaches its open limit against its
    neighbours AT THEIR PLACED POSE; a soft item settling or sagging is the settle's question (simulate -> soft rows). (b) the
    model is parsed once per worker (_pid_run: add one actuator, compile, drive, delete) instead of one file read per joint;
    (c) the joints are split over PID_WORKERS processes (each joint's run is independent: its own model and data), without
    the MuJoCo thread pool (it would oversubscribe the cores, and on a small synthetic scene the pool changed a
    blocker's contact force, not the verdict). Checked on one room: all 174 joints field-identical to the
    per-joint reload on the same welded model."""
    if not joints:
        return {}
    pxml = _pid_xml(xml)
    w = max(1, min(PID_WORKERS if workers is None else workers, len(joints)))
    if w == 1:
        return _pid_run(pxml, joints, False, ranges, riders)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    chunks = [joints[k::w] for k in range(w)]
    with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_pid_run, [pxml] * w, chunks, [False] * w, [ranges] * w, [riders] * w))
    merged = {}
    for p in parts:
        merged.update(p)
    return {jn: merged[jn] for jn in joints}


# ─────────────────────────────────────────── driver (runs in the pipeline python) ────────────────────────────────────
def mujoco_python() -> str:
    """$LR_MUJOCO_PYTHON = the interpreter with MuJoCo (4.0.1 tested); default = this one."""
    return os.environ.get("LR_MUJOCO_PYTHON", "").strip() or sys.executable


def py_env() -> dict:
    """MuJoCo subprocesses run with cwd = their
    work folder (MuJoCo writes MUJOCO_LOG.TXT into the cwd, which must not be the code tree), so a relative $PYTHONPATH entry is
    made absolute against this process's cwd first (same modules found as before)."""
    env = dict(os.environ)
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) if p else p for p in env["PYTHONPATH"].split(os.pathsep))
    return env


def _run(cmd: list[str], log: Path) -> int:
    """Run `cmd` with stdout + stderr appended to `log`; cwd = the log's folder (= the work folder, py_env)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(log.parent.resolve()),
                              env=py_env()).returncode


def run_pass(room: Path, preview: Path, work: Path, *, python: str | None = None, scene_dir: Path | None = None,
             reuse_meshes: bool = False, scan_pose: dict | None = None,
             export_dir: Path | None = None, soft_rigid: bool = False) -> dict:
    """THE TOOL (check only, never edits): export the built room (scenery unwelded), simulate, and return the report with
    `rows` = one structured row per reported object (tool_rows). Writes <preview>/physics_pass.json (read by validate)
    and <work>/physics_pass.json. Never raises: a failure is a report with pass False (no missing check is a pass)."""
    room, preview, work = Path(room).resolve(), Path(preview).resolve(), Path(work).resolve()
    py = python or mujoco_python()
    work.mkdir(parents=True, exist_ok=True)
    log = work / "physics_pass.log"
    mjdir = Path(export_dir).resolve() if export_dir else work / "mujoco"
    rep: dict = {"schema": SCHEMA, "pass": False, "room": str(room), "preview": str(preview), "python": py, "soft_rigid": soft_rigid,
                 "layout_digest": digest(preview / "room_layout.json") if (preview / "room_layout.json").is_file() else None}
    t0 = time.time()
    try:
        if preview.resolve() != (room.parent / "room_preview").resolve():
            raise RuntimeError(f"exporter reads <room>/../room_preview; got preview {preview}")
        # -B on every MuJoCo-interpreter line (no __pycache__ written into the code tree; -I ignores
        # PYTHONDONTWRITEBYTECODE); cwd = the work folder (_run)
        cmd = [py, "-B", "-m", "litereality_agent.room_ops.export.mujoco_scene", "--room", str(room), "--out",
               str(mjdir), "--unweld", "all", "--physics-only"] + (["--soft-rigid"] if soft_rigid else [])
        # soft_rigid = soft items as rigid proxies in the agent-loop rounds (much faster); flex only in
        # the gate's check / repair and the final export
        if reuse_meshes:
            cmd.append("--reuse-meshes")
        rc = _run(cmd, log)
        rep["export_s"] = round(time.time() - t0, 1)
        if rc or not (mjdir / "scene_physics.xml").is_file():
            raise RuntimeError(f"export failed rc={rc}; see {log}")
        sim_json = work / "simulate.json"
        # the simulation runs this FILE in isolated mode (-I: no PYTHONPATH, no script dir): the MuJoCo interpreter need not
        # carry the pipeline's dependencies (the package __init__ imports pydantic; the MuJoCo 4 venv has none)
        rc = _run([py, "-I", "-B", str(Path(__file__).resolve()), "--simulate", str(mjdir / "scene_physics.xml"),
                   "--layout", str(preview / "room_layout.json"), "--out", str(sim_json), "--cap", str(CAP_M)], log)
        if rc or not sim_json.is_file():
            raise RuntimeError(f"simulation failed rc={rc}; see {log}")
        sim = json.loads(sim_json.read_text())
        rep.update(sim)
        rep["unwelded"] = unwelded_stable(mjdir, sim)
        rep["mujoco_dir"] = str(mjdir)   # read by soft_writeback (the exported scene of THIS check)
        rep["rows"] = tool_rows(sim, scan_offsets(room, scan_pose))
        rep["pass"] = not [r for r in rep["rows"] if r["blocking"]]
        if isinstance(sim.get("pid_drive"), dict) and "error" in sim["pid_drive"]:
            # a drive that failed as a whole gave no joint rowsat all - not a pass
            rep["pass"] = False
            rep["pid_drive_error"] = sim["pid_drive"]["error"]
    except Exception as exc:                              # noqa: BLE001 — reported, never a pass
        rep["error"] = f"{type(exc).__name__}: {exc}"
        rep.setdefault("rows", [])
    rep["wall_s"] = round(time.time() - t0, 1)
    (preview / REPORT).write_text(json.dumps(rep, indent=1))
    (work / REPORT).write_text(json.dumps(rep, indent=1))
    return rep


# defect kinds of a tool row (the agent's vocabulary: start-penetration / no-support / falls / joint-blocked-by
# <id> / soft passes through)
ROW_KINDS = ("start_penetration", "no_support", "wrong_support", "falls", "moves_beyond_cap", "settles",
             "joint_blocked", "soft_passes_through")


def scan_offsets(room: Path, scan_pose: dict | None) -> dict:
    """How far each object's SHELL centre already is from its scan pose (loop start), so a suggested fix and the
    agent's own move are measured against the SCAN pose, not against the last round."""
    if not scan_pose:
        return {}
    src = (Path(room) / "Room.py").read_text()
    out = {}
    for oid, c0 in scan_pose.items():
        try:
            from litereality_agent.pipeline.room_qc.fix import _shift_vec3
            _s, cur, _n = _shift_vec3(src, oid, "center", [0, 0, 0])
            out[oid] = [cur[i] - c0[i] for i in range(3)]
        except ValueError:
            pass
    return out


def tool_rows(sim: dict, offsets: dict | None = None) -> list[dict]:
    """One row per reported object: object_id, kind, cause, numbers, with, allowed_move_m (= cap minus the distance it
    has already moved from its scan pose), suggested_fix ({move: dxyz} for the object itself or a neighbour, or
    {joint_range: [lo, hi]}, or None = nothing within the cap), blocking (counts in the support check)."""
    import math
    cap = float(sim.get("cap_m", CAP_M))
    offsets = offsets or {}
    rows = []

    def allowed(oid):
        o = offsets.get(oid, [0.0, 0.0, 0.0])
        return round(max(0.0, cap - math.sqrt(sum(x * x for x in o))), 4)

    defect_of = {x["id"]: x for x in sim.get("defects", []) if x["kind"] != "physics_joint_blocked"}
    for oid, o in sorted(sim.get("objects", {}).items()):
        x = defect_of.get(oid)
        nums = {k: o.get(k) for k in ("start_penetration_m", "projection_m", "settle_drift_m", "total_move_m")}
        mv = sim.get("moves", {}).get(oid)
        if x:
            kind = {"penetration": "start_penetration", "no_support": "no_support", "wrong_support": "wrong_support",
                    "unstable_support": "falls" if x["kind"] == "physics_fell" else "moves_beyond_cap"}[x["cause"]]
            if x["kind"] == "physics_fell" and x["cause"] in ("no_support", "wrong_support"):
                kind = x["cause"]
            res_ = (sim.get("resolves") or {}).get(oid)
            row = {"object_id": oid, "kind": kind, "cause": x["cause"], "with": x.get("with"),
                   "declared_support": o.get("declared_support"), "touching_below": o.get("supported_by"),
                   "numbers": nums, "allowed_move_m": allowed(oid), "blocking": True,
                   # a code-checked move along the resolving direction (simulate step 4b), else None + why
                   "suggested_fix": ({"move": res_["dxyz"], "dist_m": res_["dist_m"], "by": res_["by"],
                                      "vertical": res_["vertical"], "checked": True,
                                      **({"onto": res_["onto"]} if res_.get("onto") else {})} if res_ else None),
                   "detail": x["detail"] + (f"; fix: {res_['by']} ({res_['dist_m']} m, code-checked)" if res_ else
                                            (f"; no checked fix: {(sim.get('resolve_refused') or {}).get(oid)}"
                                             if (sim.get("resolve_refused") or {}).get(oid) else ""))}
            cands_ = (sim.get("support_candidates") or {}).get(oid)
            if cands_:
                row["support_candidates"] = cands_
            q = support_question(oid, o.get("declared_support"), res_, cands_)
            if q:   # a lift / drop onto ANOTHER support than the declared one waits for the photo answer
                row["support_question"] = q
                row["detail"] += f"; A5: needs the photo answer '{oid} rests on {q['candidate']}' before it is applied"
            rows.append(row)
        elif mv and o.get("projection_m", 0) > 0.002:
            deep = float(o.get("start_penetration_m") or 0) > PEN_BLOCK_M
            # POST-HOC: a start penetration <= PEN_BLOCK_M (chairs / sofa 3-10 mm into the floor) is
            # collider-vs-visual-mesh tolerance; the build re-grounds floor furniture, so accepting
            # its move only made the object wander ~1 cm per round. Reported, no suggested move, not
            # blocking.
            rows.append({"object_id": oid, "kind": "start_penetration", "cause": "penetration",
                         "with": o.get("start_penetration_with"), "declared_support": o.get("declared_support"),
                         "touching_below": o.get("supported_by"), "numbers": nums, "allowed_move_m": allowed(oid),
                         "suggested_fix": ({"move": mv["dxyz"], "dist_m": mv["dist_m"], "by": "bounded projection + settle"}
                                           if deep else None),
                         "blocking": deep,
                         "detail": f"starts {o.get('start_penetration_m')} m inside {o.get('start_penetration_with')}; "
                                   f"out after {mv['dist_m']} m"})
        elif mv and float(o.get("settle_drift_m") or 0) > REST_M:
            rows.append({"object_id": oid, "kind": "settles", "cause": "not_at_rest", "with": None,
                         "declared_support": o.get("declared_support"), "touching_below": o.get("supported_by"),
                         "numbers": nums, "allowed_move_m": allowed(oid),
                         "suggested_fix": {"move": mv["dxyz"], "dist_m": mv["dist_m"], "by": "settle"},
                         "blocking": False, "detail": f"settles {o.get('settle_drift_m')} m under gravity"})
    limits, lsrc = sim.get("joint_limits") or {}, sim.get("joint_limit_source") or {}
    for jn, j in sorted((sim.get("joints_before") or {}).items()):
        if not j.get("hits"):
            continue
        mvj = [x for x in sim.get("joint_moves", []) if x["joint"] == jn]
        fix = ({"move_neighbour": mvj[0]["moved"], "move": sim["moves"][mvj[0]["moved"]]["dxyz"],
                "dist_m": sim["moves"][mvj[0]["moved"]]["dist_m"], "by": "neighbour out of the swept volume"} if mvj else
               {"joint_range": (sim.get("joint_limits") or {}).get(jn), "by": "range limited to the free interval"})
        # the closed pose is free and this check keeps the joint to its free range
        # (joint_limits, read by the deliverable export) -> reported, not blocking. A closed pose inside a neighbour (no
        # free range) or a fix that needs a neighbour move stays blocking.
        lim_ = limits.get(jn)
        kept = not mvj and joint_kept(lim_, j.get("range"), j.get("closed_q"))   # [q0, q0] = cannot open
        rows.append({"object_id": j["object"], "kind": "joint_blocked", "cause": "neighbour_in_swept_volume",
                     "with": j.get("hits_object"), "joint": jn,
                     "numbers": {"worst_penetration_m": j.get("worst_penetration_m"), "at_q": j.get("at_q"),
                                 "range": j.get("range"), "free_range": j.get("free_range"),
                                 **({"limited_to": limits[jn], "limit_source": lsrc.get(jn)} if kept else {})},
                     "allowed_move_m": allowed(j.get("hits_object")), "suggested_fix": fix, "blocking": not kept,
                     "detail": f"joint {jn} of {j['object']} blocked by {j.get('hits_object')} "
                               f"({j.get('worst_penetration_m')} m at q={j.get('at_q')})"
                               + (f"; closed pose free - range kept to {limits[jn]} ({lsrc.get(jn)}), not blocking" if kept else "")})
    swept = {r.get("joint") for r in rows if r["kind"] == "joint_blocked"}
    for jn, j in sorted((sim.get("pid_drive") or {}).items()) if isinstance(sim.get("pid_drive"), dict) else ():
        if not isinstance(j, dict) or not j.get("blocked"):
            continue
        lim_ = limits.get(jn)
        kept = j.get("status") == "ok" and joint_kept(lim_, j.get("recipe_range") or j.get("range"),
                                                      ((sim.get("joints_before") or {}).get(jn) or {}).get("closed_q"))
        if jn in swept:   # the sweep row stays; the drive's numbers are added to it
            for r in rows:
                if r.get("joint") == jn:
                    r["numbers"]["pid"] = {k: j[k] for k in ("reached_frac", "blocker", "blocker_force_N", "sibling")}
            continue
        rows.append({"object_id": j["object"], "kind": "joint_blocked", "cause": "pid_drive_blocked",
                     "with": j["blocker"], "joint": jn,
                     "numbers": {"reached_frac": j["reached_frac"], "blocker_force_N": j["blocker_force_N"],
                                 "actuator_force": j["actuator_force"], "cap": j["cap"], "status": j["status"]},
                     "allowed_move_m": allowed(j["blocker"]) if not j.get("sibling") else 0.0,
                     # a sibling part of the same asset = the generated asset (route generation); another body = a
                     # neighbour (the kinematic sweep's move / range fix applies when it also sees it)
                     "suggested_fix": ({"joint_range": limits[jn], "by": f"range kept to what the drive reached ({lsrc.get(jn)})"}
                                       if kept else None),
                     "route": "generation" if j.get("sibling") else "placement",
                     "blocking": not kept,
                     "detail": f"PID drive: joint {jn} of {j['object']} reaches {j['reached_frac']:.0%} of its range, "
                               f"pressing {j['blocker']} with {j['blocker_force_N']} N"
                               + (" (a part of the same object: asset)" if j.get("sibling") else "")
                               + (f"; closed pose free - range kept to {limits[jn]} ({lsrc.get(jn)}), not blocking" if kept else "")})
    for fn, f in sorted((sim.get("soft") or {}).items()):
        if f.get("passes_through"):
            rows.append({"object_id": fn, "kind": "soft_passes_through", "cause": "soft_through_support",
                         "with": f.get("deepest_contact_with"),
                         "numbers": {"bottom_drop_m": f["bottom_drop_m"], "deepest_contact_m": f.get("deepest_contact_m")},
                         "allowed_move_m": allowed(fn), "suggested_fix": None, "blocking": True,
                         "detail": f"soft item ends {f.get('deepest_contact_m')} m inside {f.get('deepest_contact_with')}"})
        elif f.get("fell"):          # fell off / nothing under it (no vertex entered another object)
            rows.append({"object_id": fn, "kind": "falls", "cause": "soft_fell", "with": None,
                         "numbers": {"bottom_drop_m": f["bottom_drop_m"], "deform_mean_m": f.get("deform_mean_m")},
                         "allowed_move_m": allowed(fn), "suggested_fix": None, "blocking": True,
                         "detail": f"soft item drops {f['bottom_drop_m']} m without entering another object"})
        elif f.get("toppled"):       # tipped over while settling -> placement (route.physics_owner: kind falls)
            rows.append({"object_id": fn, "kind": "falls", "cause": "soft_toppled", "with": f.get("deepest_contact_with"),
                         "numbers": {"tilt_deg": f.get("tilt_deg"), "bottom_drop_m": f["bottom_drop_m"]},
                         "allowed_move_m": allowed(fn), "suggested_fix": None, "blocking": True,
                         "detail": f"soft item turns {f.get('tilt_deg')} deg while settling (toppled); no shape write-back"})
    return rows


PEN_BLOCK_M = 0.01     # a start penetration deeper than 1 cm blocks the support check

# ── support identity ──
# Physics can find a surface that holds an object, not the surface the photos show (a table declared on the
# floor got the code-checked suggestion "lift onto the top of the refrigerator"). Code knows which tops can hold
# it, only the photos know which one it is on.
# Rule: a checked vertical fix whose target support differs from the declared support (the shell body "room" =
# any Floor* support) is NOT applied by "accept" until the photo answer "<object> rests on <target>" is agreed
# (agree2, seed_edit/ask.py AGREE_RULE); the agent's other closed answer "support <candidate>" names one of the
# code's candidate tops (code computes the vertical move). No answer / disagreement = the scan pose stays and
# the row stays an open question.
A5_RULE = ("A5 support identity: a move onto a support other than the declared one needs the agreed photo "
           "answer '<object> rests on <support>' first; code computes the move to that support's top; no / split answer = "
           "scan pose kept")
FLOOR_BODY = "room"
ROUTES = ("box", "support", "generation", "joint", "placement")   # keep + route: the stage the defect goes to (closed)


ROUTES_FILE = "physics_routes.json"   # <preview>/physics_routes.json, reader acceptance._route_physics


def record_routes(preview: Path, res: dict) -> None:
    """The closed route of every kept object is merged into <preview>/ROUTES_FILE {object: {route, kinds, reason}}
    (newest answer wins); the gate's routing reads it for a blocking row of the same object and kind."""
    kr = (res or {}).get("kept_routes") or {}
    if not kr:
        return
    f = Path(preview) / ROUTES_FILE
    cur = json.loads(f.read_text()) if f.is_file() else {}
    cur.update(kr)
    f.write_text(json.dumps(cur, indent=1))


def same_support(a: str | None, b: str | None) -> bool:
    """The shell body ("room") and every declared Floor* support are the same support (the floor)."""
    def norm(x):
        if not x:
            return None
        return FLOOR_BODY if x == FLOOR_BODY or str(x).lower().startswith("floor") else x
    return norm(a) is not None and norm(a) == norm(b)


# POST-HOC (one development room: a bedside lamp was dropped 0.49 m to the floor because its table was lost in
# stage 1): a drop onto the FLOOR deeper than the scan depth tolerance is not decided by code alone. It gets the
# photo question with one more closed answer: "floor" -> the drop is applied; MISSING_SUPPORT ("it rests on an
# object that is not in the room model") -> the scan pose stays, the object is listed in <work>/MISSING_SUPPORTS
# (reader: supervise/route.missing_support_requests).
FLOOR_DROP_MAX_M = 0.10    # = supervise/review.py QC_BG_TOL (scan depth tolerance)
MISSING_SUPPORT = "missing_support"
MISSING_SUPPORTS = "missing_supports.json"


def support_question(oid: str, declared: str | None, fix: dict | None, candidates: dict | None) -> dict | None:
    """Support question for one row (None = not needed): the code-checked fix lands on `fix["onto"]` != the declared support;
    or it drops the object onto the floor by more than FLOOR_DROP_MAX_M (kind "floor_drop")."""
    if not fix or not fix.get("vertical") or not fix.get("onto"):
        return None
    dz = float((fix.get("dxyz") or fix.get("move") or [0, 0, 0])[2])
    if same_support(fix["onto"], FLOOR_BODY) and dz < -FLOOR_DROP_MAX_M:
        return {"object": oid, "declared": declared, "candidate": FLOOR_BODY, "kind": "floor_drop", "drop_m": round(dz, 4),
                "candidates": [FLOOR_BODY, MISSING_SUPPORT],
                "question": f"In the photos, does {oid} stand on the floor, or on an object that is not in the room model "
                            f"(the code would drop it {abs(dz):.2f} m to the floor)?", "answer_key": "rests_on", "rule": A5_RULE}
    if same_support(fix["onto"], declared):
        return None
    return {"object": oid, "declared": declared, "candidate": fix["onto"],
            "candidates": sorted(candidates or {fix["onto"]: None}),
            "question": f"In the photos, does {oid} rest on {fix['onto']}?", "answer_key": "rests_on", "rule": A5_RULE}


def support_answer_ok(dec: dict, target: str) -> tuple[bool, str]:
    """A5 gate on an agent answer: {"support_answer": {"rests_on": <id>, "agreed": true, "frames": [...]}} naming `target`."""
    a = (dec or {}).get("support_answer") or {}
    if not isinstance(a, dict) or not a.get("rests_on"):
        return False, f"A5 open: no photo answer '<object> rests on {target}'"
    if not same_support(a.get("rests_on"), target):
        return False, f"A5: the photo answer names {a.get('rests_on')!r}, not {target!r}"
    if a.get("agreed") is not True:
        return False, "A5: the photo answer is not agreed (agree2: both answers must name the same support)"
    return True, ""


def photo_crops(room: Path, oid: str, k: int = 2) -> list:
    """The object's own photo crops (<scene>/scene_init/obj_stage/object_init/input/parsed_images/<scan>/<oid>/
    frame_<f>_ranking_<r>.jpg, best ranking first) as [(PIL image, {"frame": f})] (none found -> [])."""
    import re
    from PIL import Image
    for anc in list(Path(room).resolve().parents)[:6]:
        base = anc / "scene_init" / "obj_stage" / "object_init" / "input" / "parsed_images"
        if base.is_dir():
            fs = sorted(base.glob(f"*/{oid}/frame_*_ranking_*.jpg"),
                        key=lambda p: int(re.search(r"ranking_(\d+)", p.name).group(1)))
            return [(Image.open(p).convert("RGB"), {"frame": int(re.search(r"frame_(\d+)", p.name).group(1))}) for p in fs[:k]]
    return []


def a5_decision(row: dict, answer: dict | None, applied: bool) -> dict:
    """The decision record of one support question; written by
    placement_loop into the loop log."""
    q = row["support_question"]
    a = answer or {}
    agreed = a.get("agreed") if a.get("rests_on") is not None or a.get("agreed") is False else None
    if applied:
        final = {"value": q["candidate"], "by": "crosscheck", "rule": "crosscheck_pick", "estimated": False}
    elif a.get("rests_on") is None and not a.get("dir"):
        final = {"value": q["declared"], "by": "code", "rule": "crosscheck_owed", "estimated": True}
    else:
        final = {"value": q["declared"], "by": "code", "rule": "agent_disagree_previous", "estimated": True}
    return {"decision_id": f"support:{row['object_id']}:", "kind": "support", "ambiguity": "A5",
            "object_id": row["object_id"],
            "agent": {"value": a.get("rests_on"), "answers": [a.get("rests_on")] if a else [], "agreed": agreed,
                      "frames": a.get("frames") or [], "source": "ask.agree2"},
            "code": {"value": {"candidate": q["candidate"], "dz_m": (row.get("support_candidates") or {}).get(q["candidate"]),
                               "declared": q["declared"]}, "certainty": "closed",
                     "signal": {"ends_confirmed": [], "frames": [], "depth_points": 0,
                                "rule": "simulate step 4b: checked lift / drop, at rest"}},
            "final": final, "ambiguous": {"flag": not applied, "candidates": q["candidates"], "why": q["question"]},
            "reader": "litereality_agent.pipeline.room_qc.physics:apply_decisions"}


def support_answers(rows: list[dict], work: Path, images_of=None, mock=None) -> dict:
    """Ask the open A5 questions (one closed question per row, agree2 via seed_edit/ask.ask(agree="rests_on")) and return
    {object_id: {"rests_on", "agreed", "frames", "dir"}}. images_of(oid, candidate) -> [(PIL image, map)] = the object's
    photo crops and the candidate's (fewer than 2 -> the question stays open, recorded). mock(question) -> parsed answer =
    the 0-call stand-in (ask.ask mock path; no provider call)."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A
    out = {}
    for r in rows:
        q = r.get("support_question")
        if not q:
            continue
        imgs = list(images_of(q["object"], q["candidate"]) if images_of else [])
        if len(imgs) < 2:
            out[q["object"]] = {"rests_on": None, "agreed": False, "open": "no photos of the object / candidate"}
            continue
        if q.get("kind") == "floor_drop":   # floor, or a support the room model does not have
            names = ["floor", MISSING_SUPPORT, "cannot_tell"]
            prompt = (f"The photos show {q['object']} of a scanned room. What does {q['object']} stand on in the photos? "
                      f"Answer JSON {{\"items\": {{\"1\": {{\"rests_on\": one of {names}, \"frames\": [photo numbers that show "
                      f"it]}}}}. floor = it stands directly on the floor; {MISSING_SUPPORT} = it stands on a piece of furniture or "
                      "another object (table, shelf, cabinet, stand). Answer cannot_tell when no photo shows what is under it.")
        else:
            names = [q["candidate"], *(c for c in q["candidates"] if c != q["candidate"]), "floor", "cannot_tell"]
            prompt = (f"The photos show {q['object']} and {q['candidate']} of a scanned room. What does {q['object']} rest on in "
                      f"the photos? Answer JSON {{\"items\": {{\"1\": {{\"rests_on\": one of {names}, \"frames\": [photo "
                      "numbers that show it]}}}}. Answer cannot_tell when no photo shows what is under it.")
        d = Path(work) / "a5" / f"{q['object']}__{q['candidate']}"
        rec = A.ask(d, imgs, prompt, mock=mock, mock_answer=(lambda _m, q=q: mock(q)) if mock else None,
                    codex_group="layout", role="physics_a5", agree="rests_on")
        it = ((rec.get("parsed") or {}).get("items") or {}).get("1") or {}
        dis = (rec.get("meta") or {}).get("agreement", {}).get("disagree") or []
        v = it.get("rests_on")
        v = FLOOR_BODY if v == "floor" else v
        ok = not dis and v not in (None, "unknown", "cannot_tell")
        out[q["object"]] = {"rests_on": v if ok else None, "agreed": ok, "frames": it.get("frames"), "dir": rec.get("dir")}
        if ok and v == MISSING_SUPPORT:   # the photos put it on a thing the room lacks
            f = Path(work) / MISSING_SUPPORTS
            ms = json.loads(f.read_text()) if f.is_file() else {}
            ms[q["object"]] = {"object": q["object"], "drop_m": q.get("drop_m"), "frames": list(it.get("frames") or []),
                               "answers": list(((rec.get("meta") or {}).get("agreement") or {}).get("answers") or []),
                               "dir": rec.get("dir")}
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(ms, indent=1))
    return out


def read_scan_pose(room: Path) -> dict:
    """SHELL centres at loop start = the scan pose every later move is measured against."""
    import re
    src = (Path(room) / "Room.py").read_text()
    from litereality_agent.pipeline.room_qc.fix import _shift_vec3
    ids = re.findall(r'^\s{4}"([^"]+)"\s*:\s*\{\s*$', src, flags=re.M)
    out = {}
    for oid in ids:
        try:
            out[oid] = _shift_vec3(src, oid, "center", [0, 0, 0])[1]
        except ValueError:
            pass
    return out


PHYSICS_DZ_KEY = "physics_dz"   # SHELL field; reader = Room.py _relation_ground (room_ops/export/export_room.RELATION_BLOCK)


def _object_span(src: str, oid: str) -> tuple[int, int]:
    """(start, end) of this object's `{...}` entry inside the SHELL "objects" block (same lookup as fix._shift_vec3)."""
    import re
    m = re.search(r'"objects"\s*:\s*\{', src)
    if not m:
        raise ValueError("no SHELL objects block")
    k = re.compile(rf'"{re.escape(oid)}"\s*:\s*\{{').search(src, m.start())
    if not k:
        raise ValueError(f"{oid} not found in SHELL objects")
    depth = 0
    for j in range(k.end() - 1, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return k.end() - 1, j + 1
    raise ValueError(f"{oid}: unterminated SHELL entry")


def read_physics_dz(room: Path) -> dict:
    """{object id: SHELL physics_dz} of every object that carries one (the vertical part of the code-checked physics
    moves applied so far). Read at session start (agent_loop.run_physics_agent -> enforce_cap restores it on a revert)."""
    import re
    src = (Path(room) / "Room.py").read_text()
    out = {}
    for oid in read_scan_pose(room):
        a, b = _object_span(src, oid)
        m = re.search(rf'"{PHYSICS_DZ_KEY}"\s*:\s*(-?[\d.eE+]+)', src[a:b])
        if m:
            out[oid] = float(m.group(1))
    return out


def set_physics_dz(src: str, oid: str, value: float) -> str:
    """Write this object's SHELL physics_dz (replace it, or add it right after its "center" array). The SHELL centre
    keeps the full move too (scan-pose cap checks, read_scan_pose, the ledger: unchanged); physics_dz tells the build's
    grounding step (Room.py _relation_ground) which part of the centre's z is a checked physics fix, so grounding grounds the
    box-fit pose without it and then adds it back (otherwise the floor snap / relation contact silently undoes it)."""
    import re
    a, b = _object_span(src, oid)
    ent = src[a:b]
    val = round(float(value), 4)
    m = re.search(rf'("{PHYSICS_DZ_KEY}"\s*:\s*)(-?[\d.eE+]+)', ent)
    if m:
        ent = ent[:m.start(2)] + repr(val) + ent[m.end(2):]
    else:
        c = re.search(r'(\n?([ \t]*))"center"\s*:\s*\[[^\]]*\]', ent)
        if not c:
            raise ValueError(f"{oid} has no center array")
        ind = c.group(2) if c.group(1).startswith("\n") else " "
        ent = ent[:c.end()] + f",\n{ind}\"{PHYSICS_DZ_KEY}\": {val!r}" + ent[c.end():]
    return src[:a] + ent + src[b:]


def apply_decisions(room: Path, rows: list[dict], decisions: dict, scan_pose: dict, cap: float = CAP_M,
                    ledger: Path | None = None) -> dict:
    """The agent's answers -> Room.py, checked by code. decisions: {object_id: {"action": "accept"} (take the row's
    suggested move) | {"action": "support", "on": <candidate id>} (code moves it onto that candidate's top) |
    {"action": "keep", "route": one of ROUTES, "reason": "..."}}. {"action": "move", "dxyz"} (a free number) is
    refused; a fix onto another support than the declared one needs "support_answer" (agreed, naming that support).
    A move is REFUSED when the object would end farther than `cap` from its scan pose (scan pose = evidence), or names an
    object no row reported. Joint range suggestions are recorded for the exporter (joint_limits), not moved."""
    import math
    from litereality_agent.pipeline.room_qc.fix import _shift_vec3

    shell = Path(room) / "Room.py"
    src = shell.read_text()
    # decisions are per object but an object can have several rows (one per blocked joint). "accept" takes
    # every suggested fix of that object's rows, not only its FIRST row (which may suggest moving a
    # NEIGHBOUR): a joint range is recorded, a neighbour move is applied to the NEIGHBOUR (cap-checked on
    # its own scan pose, once), an own move to the object (first one). "move" / "keep" unchanged.
    by_rows: dict = {}
    for r in rows:
        by_rows.setdefault(r["object_id"], []).append(r)
        fx = r.get("suggested_fix") or {}
        if fx.get("move_neighbour"):
            by_rows.setdefault(fx["move_neighbour"], []).append(dict(r, object_id=fx["move_neighbour"], suggested_fix=fx))
    out = {"applied": {}, "refused": {}, "kept": {}, "joint_ranges": {}}
    pdz = read_physics_dz(room)   # physics_dz already on the SHELL (an earlier apply in this or a previous session)

    def move(oid, tgt, dxyz, act, why, vertical_ok=False):
        nonlocal src
        if tgt in out["applied"]:
            return
        try:
            _s, cur, _n = _shift_vec3(src, tgt, "center", [0, 0, 0])
        except ValueError as exc:
            out["refused"][why] = str(exc)
            return
        c0 = scan_pose.get(tgt, cur)
        end = [cur[i] + float(dxyz[i]) - c0[i] for i in range(3)]
        dist = math.sqrt(sum(x * x for x in end))
        xy = math.sqrt(end[0] ** 2 + end[1] ** 2)
        # a CODE-CHECKED vertical fix (simulate step 4b: supported, at rest, no new penetration) may exceed the cap
        # vertically; its xy must stay within the cap of the scan xy. Every other move: 3-D distance <= cap (as before).
        if dist > cap + 1e-6 and not (vertical_ok and xy <= cap + 1e-6):
            out["refused"][why] = f"ends {dist:.3f} m from its scan pose > cap {cap:.2f} m (scan pose is evidence)"
            return
        src, old, new = _shift_vec3(src, tgt, "center", dxyz)
        if abs(new[2] - old[2]) > 1e-9:   # the vertical part also goes to the grounding owner (SHELL physics_dz)
            src = set_physics_dz(src, tgt, pdz.get(tgt, 0.0) + (new[2] - old[2]))
            pdz[tgt] = round(pdz.get(tgt, 0.0) + (new[2] - old[2]), 4)
        out["applied"][tgt] = {"old": old, "new": new, "from_scan_m": round(dist, 4), "action": act,
                               **({"for_joint_of": oid} if tgt != oid else {}),
                               **({"vertical_checked_dz_from_scan": round(end[2], 4)} if dist > cap + 1e-6 else {})}
        if dist > cap + 1e-6 and ledger is not None:   # read by agent_loop.enforce_cap (keeps this move, nothing else)
            led = json.loads(Path(ledger).read_text()) if Path(ledger).is_file() else {}
            led[tgt] = round(end[2], 4)
            Path(ledger).write_text(json.dumps(led, indent=1))

    out["support_open"] = {}
    for oid, dec in sorted(decisions.items()):
        rs = by_rows.get(oid)
        act = (dec or {}).get("action")
        if not rs:
            out["refused"][oid] = "no tool row reports this object"
            continue
        if act == "keep":
            # keep + route (closed: ROUTES) - the stage the defect goes to; a free-text reason is recorded beside it
            rt = dec.get("route")
            out["kept"][oid] = (f"route {rt}: " if rt in ROUTES else "") + str(dec.get("reason", ""))
            if rt in ROUTES:   # read by record_routes -> acceptance._route_physics (owner of the request)
                out.setdefault("kept_routes", {})[oid] = {"route": rt, "kinds": sorted({r["kind"] for r in rs}),
                                                          "reason": str(dec.get("reason", ""))[:300]}
            continue
        if act == "support":
            # the agent's closed answer "rests on <candidate>" -> code moves its bottom onto that candidate's top
            on = dec.get("on")
            cands = next((r.get("support_candidates") for r in rs if r.get("support_candidates")), None) or {}
            key = next((k for k in cands if same_support(k, on)), None)
            if key is None:
                out["refused"][oid] = f"support {on!r} is not one of the code's candidate tops {sorted(cands)}"
                continue
            declared = next((r.get("declared_support") for r in rs if r.get("declared_support")), None)
            if not same_support(key, declared):
                ok, why = support_answer_ok(dec, key)
                if not ok:
                    out["refused"][oid] = why
                    out["support_open"][oid] = key
                    continue
            move(oid, oid, [0.0, 0.0, float(cands[key])], f"support {key}", oid, vertical_ok=True)
            continue
        if act != "accept":
            # the agent gives closed answers (accept a code fix / support <candidate> / keep + route);
            # a free dx dy dz is not an agent answer any more (numbers = code). Refused, recorded.
            out["refused"][oid] = (f"action {act!r} refused: free moves are not an agent answer (closed answers: accept / "
                                   "support <candidate> / keep + route); code computes every move within the cap")
            continue
        took = False
        for r in rs:
            fx = r.get("suggested_fix") or {}
            q = r.get("support_question")
            if q and fx.get("move") and not fx.get("move_neighbour"):
                ok, why = support_answer_ok(dec, q["candidate"])
                if not ok:   # the checked lift / drop onto another support waits for the agreed photo answer
                    out["refused"][oid] = why
                    out["support_open"][oid] = q["candidate"]
                    took = True
                    continue
            if fx.get("joint_range") is not None:
                out["joint_ranges"][r.get("joint")] = fx["joint_range"]
                took = True
            elif fx.get("move") and len(fx["move"]) == 3:
                tgt = fx.get("move_neighbour") or oid
                if tgt == oid and oid in out["applied"]:
                    continue
                move(oid, tgt, fx["move"], act, oid if tgt == oid else f"{oid}->{tgt}",
                     vertical_ok=bool(fx.get("checked") and fx.get("vertical")))
                took = True
        if not took:
            out["refused"][oid] = f"no move to apply (action {act!r}, suggested_fix {rs[0].get('suggested_fix')})"
    shell.write_text(src)
    return out


def accept_all(rows: list[dict], report: dict) -> dict:
    """Scripted stand-in for the agent (0 calls): accept every suggested fix, keep the rest. A fix onto another
    support than the declared one is accepted only with the agreed photo answer in report["support_answers"] (placement_loop
    asks it); otherwise keep + route support (the open question is listed, the scan pose stays)."""
    dec = {}
    answers = (report or {}).get("support_answers") or {}
    for r in rows:
        fx = r.get("suggested_fix") or {}
        target = fx.get("move_neighbour") or r["object_id"]
        q = r.get("support_question")
        if q:
            a = answers.get(r["object_id"]) or {}
            dec[target] = ({"action": "accept", "support_answer": a}
                           if support_answer_ok({"support_answer": a}, q["candidate"])[0] else
                           {"action": "keep", "route": "support",
                            "reason": f"A5 open: {q['question']} (no agreed photo answer; scan pose kept)"})
            continue
        dec[target] = {"action": "accept"} if fx else {"action": "keep", "reason": "no fix within the cap: report"}
    return dec


def placement_loop(room: Path, preview: Path, work: Path, *, decide, rebuild, rounds: int = 3,
                   python: str | None = None, scene_dir: Path | None = None, soft_rigid: bool = False,
                   ask_support=None) -> dict:
    """Stage-2 placement loop (and the same loop after the stage-5 adds): build -> tool -> the agent decides on the
    reported objects only -> code applies what is within the cap -> rebuild -> re-check. `decide(rows, report)` = the
    agent (scripted: accept_all). `rebuild()` -> rc. Ends when nothing blocks, nothing was applied, or after `rounds`.
    The last tool report stays in <preview>/physics_pass.json for the acceptance support check."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    scan = read_scan_pose(room)
    (work / "scan_pose.json").write_text(json.dumps(scan, indent=1))
    log: dict = {"rounds": [], "stop": None}
    joint_ranges: dict = {}
    rep = {}
    for k in range(rounds + 1):
        # colliders are body-local (mujoco_scene: piece - origin) and the loop only translates, so round >= 1 reuses the
        # meshes of round 0 (scene.xml is rebuilt from the new build every round)
        rep = run_pass(room, preview, work / f"round_{k:02d}", python=python, scan_pose=scan,
                       export_dir=work / "mujoco", reuse_meshes=k > 0, soft_rigid=soft_rigid)
        entry = {"round": k, "pass": rep.get("pass"), "error": rep.get("error"), "before": rep.get("before"),
                 "after": rep.get("after"), "rows": len(rep.get("rows") or []),
                 "blocking": sum(1 for r in rep.get("rows") or [] if r["blocking"])}
        log["rounds"].append(entry)
        if rep.get("error"):
            log["stop"] = "tool_error"
            break
        if rep.get("pass") and not [r for r in rep["rows"] if r.get("suggested_fix") and r["kind"] != "joint_blocked"]:
            log["stop"] = "validated"
            break
        if k == rounds:
            log["stop"] = "rounds_exhausted"
            break
        # no effect: the previous round's applied moves left the same blocking count and the same
        # suggested-fix set (the build re-grounds floor-standing furniture, so a 2-9 mm
        # collider-vs-floor projection comes back)
        sig = (entry["blocking"], sorted(r["object_id"] for r in rep["rows"] if r.get("suggested_fix")))
        if k > 0 and sig == log.get("_last_sig"):
            log["stop"] = "no_effect"
            break
        log["_last_sig"] = sig
        # the open support questions of this round are asked BEFORE the decision (ask_support(rows, work) ->
        # {oid: answer}; None = no asker = every question stays open: the 0-call path), the answers ride on the report
        if any(r.get("support_question") for r in rep["rows"]):
            rep["support_answers"] = (ask_support(rep["rows"], work / f"round_{k:02d}") if ask_support else {})
            entry["support_questions"] = {r["object_id"]: r["support_question"]["question"]
                                          for r in rep["rows"] if r.get("support_question")}
            entry["support_answers"] = rep["support_answers"]
        decisions = decide(rep["rows"], rep)
        res = apply_decisions(room, rep["rows"], decisions, scan, ledger=work / VERTICAL_LEDGER)
        record_routes(preview, res)
        joint_ranges.update(res["joint_ranges"])
        entry["decisions"] = decisions
        if entry.get("support_questions"):   # one decision record per question
            entry["decision_records"] = [a5_decision(r, (rep.get("support_answers") or {}).get(r["object_id"]),
                                                     r["object_id"] in res["applied"])
                                         for r in rep["rows"] if r.get("support_question")]
        entry["result"] = res
        if not res["applied"]:
            log["stop"] = "no_change"
            break
        rc = rebuild()
        entry["rebuild_rc"] = rc
        if rc:
            log["stop"] = f"rebuild_failed rc={rc}"
            break
    rep["joint_limits"] = {**(rep.get("joint_limits") or {}), **{k: v for k, v in joint_ranges.items() if v}}
    log.pop("_last_sig", None)
    rep["placement_loop"] = log
    (Path(preview) / REPORT).write_text(json.dumps(rep, indent=1))
    (work / "loop.json").write_text(json.dumps(log, indent=1))
    return rep


def loop_on(our_method: bool) -> bool:
    """Stage-2 / after-stage-5 placement loop: the RoomTwin path (the caller passes the existing selector,
    realism_authoring.author.free_session_removed) AND $LR_PHYSPASS_LOOP=1 (settings file; unset / 0 = off)."""
    return bool(our_method) and os.environ.get("LR_PHYSPASS_LOOP", "").strip() not in ("", "0")


def acceptance_pass(room: Path, preview: Path, work: Path, *, python: str | None = None) -> dict:
    """The acceptance gate's use: the SAME tool on the build that is checked; no edit (fixes belong to the placement
    loop's agent). The gate routes the blocking rows (acceptance._route_physics, one request row each)."""
    return run_pass(room, preview, work, python=python)


def unwelded_stable(mjdir: Path, sim: dict) -> list[str]:
    """Scenery the exporter pinned in the upstream path (export report `unwelded`) that this pass ran free and found at rest."""
    try:
        exp = json.loads((mjdir / "export_report.json").read_text())
    except (OSError, ValueError):
        exp = {}
    probe = set(exp.get("unwelded") or [])
    return sorted(n for n, o in sim["objects"].items() if n in probe and not o.get("defect")
                  and o.get("settle_state") == "at rest")


def findings(preview: Path) -> list[dict]:
    """The tool's blocking rows as validate `failing` rows; a missing / stale / failed pass is itself a finding."""
    p = Path(preview) / REPORT
    if not p.is_file():
        return [{"kind": "physics_pass_missing", "detail": f"{p} not written"}]
    try:
        rep = json.loads(p.read_text())
    except ValueError as exc:
        return [{"kind": "physics_pass_missing", "detail": f"unreadable: {exc}"}]
    if rep.get("layout_digest") != digest(Path(preview) / "room_layout.json"):
        return [{"kind": "physics_pass_stale", "detail": "physics pass ran on another build of this room"}]
    if rep.get("error"):
        return [{"kind": "physics_pass_failed", "detail": rep["error"]}]
    return [{"id": r["object_id"], "kind": f"physics_{r['kind']}", "cause": r["cause"], "with": r.get("with"),
             "detail": r["detail"]} for r in rep.get("rows") or [] if r.get("blocking")]


# ── soft write-back ──
# The MuJoCo settled state is the reference mesh. Only a soft_volume item (pillow, cushion) that rests stably in
# the gate's flex check (not fell / passes through / toppled) gets it: the photo shows it ALREADY under gravity,
# so its MuJoCo rest shape is found by the inverse step (rule A: rest <- rest - (settled - photo shape), <=
# SOFT_INV_ITERS iterations, keep the best), and the settled shape of that rest shape is written into the
# object's OWN source GLB (positions + normals only: faces, UVs, materials untouched; original archived under
# <room>/soft_writeback/archive/, the SHELL box follows the new extent) so Blender and MuJoCo build from the
# same mesh; the rest shape goes to <room>/soft_rest/<object>.npz (reader mujoco_scene._emit_soft via export).
# Cloth (soft_cloth) keeps its draped photo shape as rest (no write-back). Toppled / fallen items are tool rows
# (falls -> route.physics_owner), never written back.
SOFT_INV_ITERS = 2
SOFT_INV_STOP_M = 0.002          # rule A stop: mean vertex error < 2 mm
SOFT_INV_MAX_M = 0.02            # [arbitrary] best mean error above this = the item does not rest as photographed
SOFT_WRITE_FIT_M = 0.003         # [arbitrary] the source GLB -> placed mesh fit must be this close (mean NN) to write back
SOFT_DIR = "soft_writeback"
SOFT_REST_DIR = "soft_rest"
SOFT_NEAR_M = 0.02               # [arbitrary] layout boxes this close = a neighbour kept in the item's settle sub-scene


def _subscene(xml: str, flex: str, support: str | None) -> str:
    """The flex check's scene reduced to this soft item, its neighbours (`support` = comma-separated body names: what it
    rests on / leans on) and the room body, every body static (the item settles on what holds it). Written next to xml
    (same meshdir). Returns the path."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml)
    root = tree.getroot()
    wb = root.find("worldbody")
    keep = {FLOOR_BODY} | {x for x in (support or "").split(",") if x}
    for c in list(wb):
        if c.tag == "flexcomp" and c.get("name") != flex:
            wb.remove(c)
        elif c.tag == "body" and c.get("name") not in keep:
            wb.remove(c)
    for b in wb.iter("body"):
        for j in [x for x in b if x.tag in ("joint", "freejoint")]:
            b.remove(j)
    for tag in ("actuator", "contact", "equality", "sensor", "tendon", "keyframe"):
        for e in root.findall(tag):
            root.remove(e)
    used = {g.get("mesh") for g in wb.iter("geom") if g.get("mesh")}
    asset = root.find("asset")
    if asset is not None:
        for a in [x for x in asset if x.tag == "mesh" and x.get("name") not in used]:
            asset.remove(a)
    out = str(Path(xml).with_name(f"_soft_{flex}.xml"))
    tree.write(out)
    return out


def inverse_rest(xml: str, flex: str, support: str | None, iters: int = SOFT_INV_ITERS, settle_s: float = SETTLE_S) -> dict:
    """MuJoCo side (internal mode --inverse-soft): forward settle + rule-A inverse rest shape of one flex in its sub-scene.
    Target T = the emitted points (the photo shape where it was placed). Returns arrays (np) + per-iteration numbers."""
    import xml.etree.ElementTree as ET
    import mujoco
    import numpy as np
    sub = _subscene(xml, flex, support)
    tree = ET.parse(sub)
    fc = next(c for c in tree.getroot().find("worldbody") if c.tag == "flexcomp" and c.get("name") == flex)
    target = np.array(fc.get("point").split(), float).reshape(-1, 3)
    elems = np.array(fc.get("element").split(), int)
    rest, its, best = target.copy(), [], None
    for k in range(iters + 1):
        fc.set("point", " ".join(f"{v:.6f}" for v in rest.reshape(-1)))
        tree.write(sub)
        m = mujoco.MjModel.from_xml_path(sub)
        d = mujoco.MjData(m)
        fi = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, flex)
        sl = slice(int(m.flex_vertadr[fi]), int(m.flex_vertadr[fi] + m.flex_vertnum[fi]))
        mujoco.mj_forward(m, d)
        start = d.flexvert_xpos[sl].copy()
        if start.shape != target.shape or float(np.abs(start - rest).max()) > 1e-4:
            raise RuntimeError(f"flex vertex order != points ({start.shape} vs {target.shape})")
        for _ in range(int(round(settle_s / m.opt.timestep))):
            mujoco.mj_step(m, d)
        settled = d.flexvert_xpos[sl].copy()
        tail = settled.copy()
        for _ in range(int(round(0.25 / m.opt.timestep))):   # still moving? (rest check: last 0.25 s)
            mujoco.mj_step(m, d)
        moving = float(np.linalg.norm(d.flexvert_xpos[sl] - tail, axis=1).max())
        settled = d.flexvert_xpos[sl].copy()
        err = float(np.linalg.norm(settled - target, axis=1).mean())
        drop = float(np.percentile(start[:, 2], 5) - np.percentile(settled[:, 2], 5))
        tilt = soft_tilt_deg(start, settled)
        ok = bool(np.isfinite(settled).all())
        its.append({"iter": k, "mean_err_m": round(err, 4), "p95_err_m": round(float(np.percentile(
            np.linalg.norm(settled - target, axis=1), 95)), 4), "drop_m": round(drop, 4), "tilt_deg": round(tilt, 2),
            "moving_last_0p25s_m": round(moving, 4), "finite": ok})
        if ok and (best is None or err < best[0]):
            best = (err, k, rest.copy(), settled.copy())
        if not ok or err < SOFT_INV_STOP_M or (k > 0 and err >= its[k - 1]["mean_err_m"]) or k == iters:
            break
        if k == 0 and (drop > FALL_M or tilt > TOPPLE_DEG):   # fell / toppled forward: no rest shape to look for
            break
        rest = rest - (settled - target)
    Path(sub).unlink(missing_ok=True)
    if best is None:
        raise RuntimeError("no finite settle")
    return {"target": target, "elements": elems, "rest": best[2], "settled": best[3], "best_iter": best[1],
            "best_err_m": round(best[0], 4), "iterations": its}


def _glb_read(path: Path) -> tuple[dict, bytearray]:
    import struct
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"{path}: not a GLB")
    n = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + n])
    off = 20 + n
    binc = bytearray()
    if off < len(raw):
        bl = struct.unpack_from("<I", raw, off)[0]
        binc = bytearray(raw[off + 8: off + 8 + bl])
    return gltf, binc


def _glb_write(path: Path, gltf: dict, binc: bytearray) -> None:
    import struct
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    binc = bytes(binc) + b"\0" * (-len(binc) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(binc), 0x004E4942) + binc
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def _node_world(gltf: dict):
    """{node index: 4x4 world matrix (glTF frame)} of the default scene."""
    import numpy as np

    def local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        t, r, s = nd.get("translation", [0, 0, 0]), nd.get("rotation", [0, 0, 0, 1]), nd.get("scale", [1, 1, 1])
        x, y, z, w = r
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m = np.eye(4)
        m[:3, :3] = rot * np.array(s, float)
        m[:3, 3] = t
        return m
    out = {}
    scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)] if gltf.get("scenes") else {"nodes": list(range(len(gltf.get("nodes", []))))}
    stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
    while stack:
        i, par = stack.pop()
        w = par @ local(gltf["nodes"][i])
        out[i] = w
        stack += [(c, w) for c in gltf["nodes"][i].get("children", [])]
    return out


def _glb_positions(gltf: dict, binc: bytearray):
    """[(accessor index, node world 4x4, (n,3) float32 positions, indices or None, normal accessor or None)] for every
    POSITION accessor of the default scene. Refuses what it cannot rewrite in place (sparse / quantized / compressed /
    one mesh under several nodes / one accessor in several primitives)."""
    import numpy as np
    if set(gltf.get("extensionsUsed") or []) & {"KHR_draco_mesh_compression", "KHR_mesh_quantization", "EXT_meshopt_compression"}:
        raise ValueError(f"compressed / quantized GLB ({gltf.get('extensionsUsed')})")
    nw = _node_world(gltf)
    by_mesh: dict = {}
    for i, w in nw.items():
        if "mesh" in gltf["nodes"][i]:
            by_mesh.setdefault(gltf["nodes"][i]["mesh"], []).append(w)
    out, seen = [], set()
    for mi, ws in by_mesh.items():
        if len(ws) != 1:
            raise ValueError(f"mesh {mi} is instanced {len(ws)} times")
        for prim in gltf["meshes"][mi]["primitives"]:
            ai = prim["attributes"]["POSITION"]
            if ai in seen:
                raise ValueError(f"accessor {ai} shared by several primitives")
            seen.add(ai)
            acc = gltf["accessors"][ai]
            if acc.get("sparse") or acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
                raise ValueError(f"accessor {ai}: not plain float VEC3")
            out.append((ai, ws[0], _acc_get(gltf, binc, ai), _acc_get(gltf, binc, prim["indices"]) if "indices" in prim else None,
                        prim["attributes"].get("NORMAL")))
    return out


def _acc_get(gltf: dict, binc: bytearray, ai: int):
    import numpy as np
    acc = gltf["accessors"][ai]
    bv = gltf["bufferViews"][acc["bufferView"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[acc["componentType"]]
    item = np.dtype(dt).itemsize * ncomp
    stride = bv.get("byteStride") or item
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    rows = [np.frombuffer(bytes(binc[base + r * stride: base + r * stride + item]), dt) for r in range(acc["count"])] \
        if stride != item else [np.frombuffer(bytes(binc[base: base + item * acc["count"]]), dt)]
    return np.concatenate(rows).reshape(acc["count"], ncomp) if ncomp > 1 else np.concatenate(rows)


def _acc_put(gltf: dict, binc: bytearray, ai: int, arr) -> None:
    import numpy as np
    acc = gltf["accessors"][ai]
    bv = gltf["bufferViews"][acc["bufferView"]]
    a = np.asarray(arr, np.float32).reshape(acc["count"], 3)
    stride = bv.get("byteStride") or 12
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    for r in range(acc["count"]) if stride != 12 else ():
        binc[base + r * stride: base + r * stride + 12] = a[r].tobytes()
    if stride == 12:
        binc[base: base + 12 * acc["count"]] = a.tobytes()
    if "min" in acc:
        acc["min"], acc["max"] = [float(x) for x in a.min(0)], [float(x) for x in a.max(0)]


def _vertex_normals(v, faces):
    import numpy as np
    n = np.zeros_like(v)
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), 0.0)


def _rz(deg: float):
    import numpy as np
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fit_source_to_placed(local_z, world, yaw_deg: float) -> dict:
    """The build's placement of a source GLB (Room.py _place_in_box: per-axis scale to the box, the box yaw, the box
    centre) recovered from geometry: world = Rz(theta) . diag(s) . (F . local - c) + t, theta in {+-yaw + k*90},
    F = identity or an x mirror; the candidate with the smallest mean nearest-neighbour distance to the placed mesh wins."""
    import numpy as np
    from scipy.spatial import cKDTree
    tree = cKDTree(world)
    rng = np.random.default_rng(0)
    samp = local_z[rng.choice(len(local_z), min(4000, len(local_z)), replace=False)]
    best = None
    for sgn in (1.0, -1.0):
        for k in range(4):
            th = sgn * yaw_deg + 90.0 * k
            R = _rz(th)
            wa = (world - world.mean(0)) @ R           # world in the candidate box axes (R^T applied)
            for fx in (1.0, -1.0):
                F = np.diag([fx, 1.0, 1.0])
                lz = local_z @ F.T
                lo, hi = lz.min(0), lz.max(0)
                c = (lo + hi) / 2
                s = (wa.max(0) - wa.min(0)) / np.maximum(hi - lo, 1e-9)
                t = world.mean(0) + R @ ((wa.max(0) + wa.min(0)) / 2)
                fwd = lambda p, R=R, s=s, c=c, t=t, F=F: ((p @ F.T) - c) * s @ R.T + t
                err = float(tree.query(fwd(samp))[0].mean())
                if best is None or err < best["err_m"]:
                    best = {"err_m": err, "theta": th, "R": R, "s": s, "c": c, "t": t, "F": F}
    return best


def _fit_fwd(fit, p):
    return ((p @ fit["F"].T) - fit["c"]) * fit["s"] @ fit["R"].T + fit["t"]


def _fit_inv(fit, w):
    return (((w - fit["t"]) @ fit["R"]) / fit["s"] + fit["c"]) @ fit["F"]   # F is its own inverse


def _source_glb(room: Path, name: str) -> Path | None:
    p = Path(room) / "Objects" / "Static" / name / f"{name}.glb"
    return p if p.is_file() else None


def mesh_hash(vertices, mm: float = 1.0) -> str:
    """Order-free SHAPE hash of a vertex set (relative to its bbox min corner, rounded to `mm`; the GLB is float32 and
    Blender may reorder / split vertices; the build's grounding may translate it)."""
    import numpy as np
    v = np.asarray(vertices, float)
    q = np.unique(np.round((v - v.min(0)) / (mm / 1000.0)).astype(np.int64), axis=0)
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def soft_writeback(room: Path, preview: Path, work: Path, rep: dict, *, python: str | None = None,
                   rebuild=None) -> dict:
    """(See the block comment above.) The gate's flex check `rep` -> write the MuJoCo settled shape of each stably
    resting soft_volume item into its source GLB (+ SHELL box, + rest-shape sidecar), then `rebuild()` once. Code only,
    0 calls. -> record {objects: {id: {...}}, written: [ids], rebuild_rc}; written to <work>/soft_writeback.json."""
    import shutil
    import numpy as np
    from scipy.spatial import cKDTree

    from litereality_agent.pipeline.room_qc.fix import _shift_vec3
    from litereality_agent.room_ops.export import mujoco_scene as ms

    room, preview, work = Path(room).resolve(), Path(preview).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    rec: dict = {"schema": "soft-writeback/1", "objects": {}, "written": [], "rebuild_rc": None}
    mjdir = Path(rep.get("mujoco_dir") or "")
    xml = mjdir / "scene_physics.xml"
    if rep.get("soft_rigid") or rep.get("error") or not xml.is_file():
        rec["skipped"] = "no flex check in this report (soft_rigid / error / no scene)"
        (work / "soft_writeback.json").write_text(json.dumps(rec, indent=1))
        return rec
    exp = json.loads((mjdir / "export_report.json").read_text()) if (mjdir / "export_report.json").is_file() else {}
    props = exp.get("physical_props") or {}
    layout = json.loads((preview / "room_layout.json").read_text())
    records = {o["handle"]: o for o in layout["objects"]}
    shell = ms._load_shell(room)
    parts = None
    py = python or mujoco_python()
    for fn, f in sorted((rep.get("soft") or {}).items()):
        p = props.get(fn) or {}
        kind = p.get("kind")
        o = rec["objects"][fn] = {"kind": kind}
        if kind == "soft_cloth":
            o["result"] = "cloth: the draped photo shape is its rest shape (no write-back)"
            continue
        if kind != "soft_volume":
            o["result"] = f"not a soft_volume flex ({kind!r}); no write-back"
            continue
        if f.get("passes_through") or f.get("fell") or f.get("toppled"):
            o["result"] = "placement defect (tool row -> route.physics_owner); no write-back"
            continue
        name = Path(records.get(fn, {}).get("source_glb") or fn).stem
        src = _source_glb(room, name)
        arch = room / SOFT_DIR / "archive" / name / f"{name}.glb"
        if src is None:
            o["result"] = f"no static source GLB Objects/Static/{name}/{name}.glb; no write-back"
            continue
        sharing = sorted(h for h, r_ in records.items() if Path(r_.get("source_glb") or h).stem == name)
        if len(sharing) > 1:   # one asset placed in several boxes (chair cluster): its shape is not this item's alone
            o["result"] = f"source GLB {name} is shared by {sharing}; no write-back"
            continue
        if arch.is_file():
            o["result"] = "already written back (original archived); not compounded"
            continue
        # 1. forward settle + inverse rest shape of this item in its sub-scene (MuJoCo python, isolated)
        out = work / f"inverse_{fn}.npz"
        # neighbours kept in the sub-scene: what it rests on in the check + every object whose layout box comes within
        # SOFT_NEAR_M of its own (a pillow leaning on a headboard / wall-side bed rests on both)
        nb = {f.get("deepest_contact_with")} - {None, "flex"}
        me = records.get(fn) or {}
        if me.get("center") and me.get("size"):
            c0, h0 = np.asarray(me["center"], float), np.asarray(me["size"], float) / 2 + SOFT_NEAR_M
            for h, r_ in records.items():
                if h != fn and r_.get("center") and r_.get("size") and np.all(
                        np.abs(np.asarray(r_["center"], float) - c0) <= h0 + np.asarray(r_["size"], float) / 2):
                    nb.add(h)
        o["sub_scene_bodies"] = sorted(nb)
        r = _run([py, "-I", "-B", str(Path(__file__).resolve()), "--inverse-soft", str(xml), "--flex", fn,
                  "--support", ",".join(sorted(nb)), "--out", str(out)], work / "soft_writeback.log")
        if r or not out.is_file():
            o["result"] = f"inverse settle failed rc={r} (see soft_writeback.log); no write-back"
            continue
        inv = np.load(out, allow_pickle=False)
        its = json.loads(str(inv["iterations"]))
        o.update(iterations=its, best_iter=int(inv["best_iter"]), best_err_m=float(inv["best_err_m"]))
        last = its[int(inv["best_iter"])]
        if last["drop_m"] > FALL_M or last["tilt_deg"] > TOPPLE_DEG or not last["finite"]:
            o["result"] = "sub-scene settle fell / toppled; no write-back"
            continue
        if float(inv["best_err_m"]) > SOFT_INV_MAX_M:   # the rest shape does not explain the photo shape: not a stable rest
            o["result"] = (f"inverse rest shape not found (best mean error {float(inv['best_err_m']):.3f} m > "
                           f"{SOFT_INV_MAX_M} m: stiffness / support suspect); no write-back")
            continue
        # 2. the source GLB's vertices -> the placed mesh (fit of the build's own placement), checked
        if parts is None:
            parts, _scene = ms._bodies_from_glb(preview / "Room.glb", set(records))
        pieces = parts.get(fn) or []
        if not pieces:
            o["result"] = "handle not in Room.glb; no write-back"
            continue
        import trimesh
        world = np.asarray(trimesh.util.concatenate([ms._glb_to_shell(m) for _n, m, _t in pieces]).vertices)
        gltf, binc = _glb_read(src)
        try:
            prims = _glb_positions(gltf, binc)
        except ValueError as exc:
            o["result"] = f"source GLB not rewritable in place: {exc}"
            continue
        loc = [((np.c_[pos, np.ones(len(pos))] @ w.T)[:, :3]) @ ms._A.T for _ai, w, pos, _ix, _na in prims]
        allz = np.concatenate(loc)
        yaw = float((shell.get("objects") or {}).get(fn, {}).get("yaw", 0.0))
        fit = fit_source_to_placed(allz, world, yaw)
        o["fit_err_m"] = round(fit["err_m"], 5)
        if fit["err_m"] > SOFT_WRITE_FIT_M:
            o["result"] = f"source -> placed fit {fit['err_m']:.4f} m > {SOFT_WRITE_FIT_M} m; no write-back"
            continue
        # 3. the coarse flex motion -> every full-resolution vertex (k-NN inverse-distance interpolation)
        tgt, settled, rest = inv["target"], inv["settled"], inv["rest"]
        disp = settled - tgt
        ktree = cKDTree(tgt)
        lift_v = np.array([0.0, 0.0, ms.SOFT_RADIUS_M + ms.SOFT_MARGIN_M])
        new_loc, w_all_old, w_all_new = [], [], []
        for lz in loc:
            wv = _fit_fwd(fit, lz)
            dist, idx = ktree.query(wv + lift_v, k=8)
            wgt = 1.0 / np.maximum(dist, 1e-6)
            wgt /= wgt.sum(1, keepdims=True)
            wn = wv + lift_v + (disp[idx] * wgt[..., None]).sum(1)
            w_all_old.append(wv)
            w_all_new.append(wn)
            new_loc.append(_fit_inv(fit, wn))
        wo, wn_ = np.concatenate(w_all_old), np.concatenate(w_all_new)
        dv = np.linalg.norm(wn_ - wo - lift_v, axis=1)
        o["vertex_move_m"] = {"mean": round(float(dv.mean()), 4), "p95": round(float(np.percentile(dv, 95)), 4),
                              "max": round(float(dv.max()), 4)}
        o["top_drop_m"] = round(float(wo[:, 2].max() - (wn_[:, 2].max() - lift_v[2])), 4)
        # 4. archive the original, rewrite positions (+ normals) in place: same faces, UVs, materials, one object
        arch.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, arch)
        for (ai, w, _pos, ix, na), nl in zip(prims, new_loc):
            g = nl @ ms._A                                      # SHELL (Z-up) -> glTF (Y-up), node frame
            g = (np.c_[g, np.ones(len(g))] @ np.linalg.inv(w).T)[:, :3]
            _acc_put(gltf, binc, ai, g)
            if na is not None and ix is not None:
                _acc_put(gltf, binc, na, _vertex_normals(g.astype(float), np.asarray(ix, int).reshape(-1, 3)))
        _glb_write(src, gltf, binc)
        # 5. the SHELL box follows the new extent (the build fits the GLB to its box: without this a sag is stretched back)
        lo_o, hi_o = ((wo - fit["t"]) @ fit["R"]).min(0), ((wo - fit["t"]) @ fit["R"]).max(0)
        wnn = wn_ - lift_v
        lo_n, hi_n = ((wnn - fit["t"]) @ fit["R"]).min(0), ((wnn - fit["t"]) @ fit["R"]).max(0)
        ratio = (hi_n - lo_n) / np.maximum(hi_o - lo_o, 1e-9)
        dc = fit["R"] @ ((lo_n + hi_n) / 2 - (lo_o + hi_o) / 2)
        txt = (room / "Room.py").read_text()
        size_old = [float(x) for x in (shell["objects"][fn]["size"])]
        # SHELL size = box-local [X width, Y depth, Z height] = the source's own axes after F (x mirror keeps the order)
        txt, _old, _new = _shift_vec3(txt, fn, "size", [size_old[i] * (ratio[i] - 1.0) for i in range(3)])
        txt, c_old, c_new = _shift_vec3(txt, fn, "center", list(dc))
        (room / "Room.py").write_text(txt)
        # 6. the MuJoCo rest shape (inverse result) for the next export of this object, relative to the written mesh
        rdir = room / SOFT_REST_DIR
        rdir.mkdir(parents=True, exist_ok=True)
        cw = (wnn.min(0) + wnn.max(0)) / 2
        np.savez(rdir / f"{name}.npz", rest_rel=rest - lift_v - cw, elements=inv["elements"],
                 glb_md5=hashlib.md5(src.read_bytes()).hexdigest())
        np.save(work / f"written_{fn}.npy", wnn)
        o.update(result="written back", source_glb=str(src), archived=str(arch), size_old=size_old, size_new=_new,
                 center_old=c_old, center_new=c_new, written_hash_1mm=mesh_hash(wnn), rest_sidecar=str(rdir / f"{name}.npz"))
        rec["written"].append(fn)
    if rec["written"] and rebuild is not None:
        rec["rebuild_rc"] = rebuild()
        if not rec["rebuild_rc"]:
            # Blender and MuJoCo use the same mesh: the exporter reads the handle from the rebuilt Room.glb
            parts2, _s = ms._bodies_from_glb(preview / "Room.glb", set(rec["written"]))
            import trimesh
            for fn in rec["written"]:
                wv = np.asarray(trimesh.util.concatenate([ms._glb_to_shell(m) for _n, m, _t in parts2.get(fn) or []]).vertices)
                o = rec["objects"][fn]
                wr = np.load(work / f"written_{fn}.npy")
                sh = (wr.min(0) + wr.max(0)) / 2 - (wv.min(0) + wv.max(0)) / 2   # the build's grounding offset
                nn = cKDTree(wv + sh).query(wr)[0]
                nn2 = cKDTree(wr).query(wv + sh)[0]
                o["rebuilt"] = {"shape_hash_1mm": mesh_hash(wv), "same_shape_hash": mesh_hash(wv) == o["written_hash_1mm"],
                                "vertices_written_rebuilt": [int(len(wr)), int(len(wv))],
                                "same_mesh": bool(max(nn.max(), nn2.max()) < 1e-4),   # both ways, 0.1 mm (float32 + build)
                                "nn_to_written_m": {"mean": round(float(nn.mean()), 5), "max": round(float(nn.max()), 5)},
                                "nn_from_written_m": {"mean": round(float(nn2.mean()), 5), "max": round(float(nn2.max()), 5)},
                                "translation_m": [round(float(x), 4) for x in -sh],
                                "bbox_m": [round(float(x), 4) for x in (wv.max(0) - wv.min(0))],
                                "source_md5_eq_rest_sidecar": hashlib.md5(Path(o["source_glb"]).read_bytes()).hexdigest()
                                == str(np.load(o["rest_sidecar"])["glb_md5"])}
            # the flex check's report stays THE report of this build: only the soft items' own settled shape changed
            if (preview / REPORT).is_file() and (preview / "room_layout.json").is_file():
                pr = json.loads((preview / REPORT).read_text())
                pr["layout_digest_before_soft_writeback"] = pr.get("layout_digest")
                pr["layout_digest"] = digest(preview / "room_layout.json")
                pr["soft_writeback"] = {"written": rec["written"], "record": str(work / "soft_writeback.json")}
                (preview / REPORT).write_text(json.dumps(pr, indent=1))
    (work / "soft_writeback.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def _rebuild_cmd(room: Path, preview: Path):
    def go() -> int:
        return subprocess.run([sys.executable, "-m", "litereality_agent.room_ops.compile.build_from_room", "--room",
                               str(room), "--out", str(preview)]).returncode
    return go


def main(argv=None) -> int:
    """Modes: --simulate (MuJoCo python, internal) | check (the tool, prints the rows) | object <id> (one object's rows)
    | apply <decisions.json> (the agent's answers, code-checked) | rebuild (rebuild the room, then check) | loop (placement
    loop; --scripted = accept_all). The physics judge (layout/agent_loop.run_physics_agent) looks at MuJoCo
    before / after frames + the photo and calls apply_decisions / record_routes itself; the verbs stay for manual checks."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="check", choices=("check", "object", "apply", "rebuild", "loop", "ask-support", "softwrite"))
    ap.add_argument("arg", nargs="?", default=None)
    ap.add_argument("--simulate", type=Path, help="scene.xml (simulation mode, MuJoCo python)")
    ap.add_argument("--layout", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cap", type=float, default=CAP_M)
    ap.add_argument("--room", type=Path)
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--python", default=None)
    ap.add_argument("--scene-dir", type=Path, default=None)
    ap.add_argument("--reuse-meshes", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--scripted", action="store_true", help="loop: scripted agent = accept every suggested fix (0 calls)")
    ap.add_argument("--soft-rigid", action="store_true", help="soft items as rigid proxies (agent-loop rounds)")
    ap.add_argument("--inverse-soft", type=Path, help="scene_physics.xml (internal, MuJoCo python): rest shape of --flex")
    ap.add_argument("--flex", default=None)
    ap.add_argument("--support", default=None)
    a = ap.parse_args(argv)
    if a.inverse_soft:
        import numpy as np
        r = inverse_rest(str(a.inverse_soft), a.flex, a.support or None)
        np.savez(a.out, target=r["target"], elements=r["elements"], rest=r["rest"], settled=r["settled"],
                 best_iter=r["best_iter"], best_err_m=r["best_err_m"], iterations=json.dumps(r["iterations"]))
        print(json.dumps({"flex": a.flex, "best_iter": r["best_iter"], "iterations": r["iterations"]}))
        return 0
    if a.simulate:
        rep = simulate(str(a.simulate), str(a.layout), cap=a.cap)
        a.out.write_text(json.dumps(rep, indent=1))
        print(json.dumps({"before": rep["before"], "after": rep["after"]}))
        return 0
    preview = a.preview or a.room.parent / "room_preview"
    work = a.work or preview.parent / "physics_work"
    scan_file = work / "scan_pose.json"
    if a.mode == "loop":
        if not a.scripted:
            ap.error("loop needs an agent; from the command line only --scripted (accept all suggested fixes)")
        rep = placement_loop(a.room, preview, work, decide=accept_all, rebuild=_rebuild_cmd(a.room, preview),
                             rounds=a.rounds, python=a.python, scene_dir=a.scene_dir, soft_rigid=a.soft_rigid)
        print(json.dumps(rep["placement_loop"], indent=1)[:6000])
        return 0 if rep.get("pass") else 2
    if a.mode == "ask-support":   # the closed photo question of one row (agree2, 2 vision calls), stored by code
        rep = json.loads((preview / REPORT).read_text())
        rows = [r for r in rep.get("rows") or [] if r["object_id"] == a.arg and r.get("support_question")]
        if not rows:
            print(json.dumps({"refused": f"{a.arg}: no open support question in the last check"}))
            return 1
        ans = support_answers(rows, work, images_of=lambda o, c: photo_crops(a.room, o) + photo_crops(a.room, c))
        f = work / SUPPORT_ANSWERS
        allans = json.loads(f.read_text()) if f.is_file() else {}
        allans.update(ans)
        f.write_text(json.dumps(allans, indent=1))
        print(json.dumps(ans, indent=1))
        return 0
    if a.mode == "apply":
        rep = json.loads((preview / REPORT).read_text())
        scan = json.loads(scan_file.read_text()) if scan_file.is_file() else read_scan_pose(a.room)
        decs = json.loads(Path(a.arg).read_text())
        # a support answer counts only as stored by `ask-support` (code), never as written by the agent itself
        f = work / SUPPORT_ANSWERS
        stored = json.loads(f.read_text()) if f.is_file() else {}
        for oid, d_ in decs.items():
            if isinstance(d_, dict):
                d_.pop("support_answer", None)
                if oid in stored:
                    d_["support_answer"] = stored[oid]
        res = apply_decisions(a.room, rep.get("rows") or [], decs, scan, ledger=work / VERTICAL_LEDGER)
        record_routes(preview, res)
        print(json.dumps(res, indent=1))
        return 0
    if a.mode == "object":
        rep = json.loads((preview / REPORT).read_text())
        print(json.dumps([r for r in rep.get("rows") or [] if a.arg in (r["object_id"], r.get("with"))], indent=1))
        return 0
    if a.mode == "softwrite":   # write back from the last flex check in <preview>/physics_pass.json, then rebuild
        rep = json.loads((preview / REPORT).read_text())
        rec = soft_writeback(a.room, preview, work / "soft_writeback", rep, python=a.python,
                             rebuild=_rebuild_cmd(a.room, preview))
        print(json.dumps(rec, indent=1, default=str)[:8000])
        return 0 if rec.get("rebuild_rc") in (None, 0) else 1
    if a.mode == "rebuild":
        rc = _rebuild_cmd(a.room, preview)()
        if rc:
            print(json.dumps({"rebuild_rc": rc}))
            return 1
    if not scan_file.is_file():
        work.mkdir(parents=True, exist_ok=True)
        scan_file.write_text(json.dumps(read_scan_pose(a.room), indent=1))
    rep = run_pass(a.room, preview, work / "check", python=a.python, scene_dir=a.scene_dir,
                   reuse_meshes=a.reuse_meshes, scan_pose=json.loads(scan_file.read_text()), soft_rigid=a.soft_rigid)
    print(json.dumps({"pass": rep.get("pass"), "error": rep.get("error"), "before": rep.get("before"),
                      "after": rep.get("after"), "rows": rep.get("rows")}, indent=1))
    return 0 if rep.get("pass") else 2


if __name__ == "__main__":
    from litereality_agent.pipeline.runner import guarded_main   # code check around the step
    raise SystemExit(guarded_main(main, "room_qc physics"))
