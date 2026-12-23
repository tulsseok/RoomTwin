"""MuJoCo playground actions 1-8 (0 model calls).

MuJoCo is the agent's active playground, not only a checking tool, and the unit is the scene: objects are tested against
each other, not only one by one. Actions and what each one must show:
  1 open_joints      open every joint of a unit together, then with neighbours            min distance >= 0 (hit = deeper
                                                                                         than the owner's JOINT_PEN_M); NO range cutting
  2 lift_with_riders drive a lift / drawer with what stands on it                         rider offset vs support <= 1 cm; no push-off
  3 shake            small joints: impulse, then drive to limits                          0 QACC warnings; |q| within range; energy decays
  4 settle           drop / settle from the photo pose (5 s)                              at rest; distance from start <= tol; no fall
  5 push             force ramp / roll casters                                            slip force, tip angle (class range if given)
  6 lift             lift an item off its host                                            lift force ~ m g; no hidden overlap
  7 drape / drape_rect  settle check of a flex in the scene / rectangle cloth drape+fit = INTERFACE ONLY
  8 press            press a pillow                                                       indentation under a set force (class range if given)
Each call writes ONE actions.jsonl row per action instance (core.ActionLog): object, action, before, change, after, frames
(+ target, verdict, rule). Nothing reads a scene name; every scene.xml works (work copy first: core.work_copy).

Owner code used read-only (pipeline/room_qc/physics.py): body_roots, riders_on_parts, pid_drive's worker
_pid_run and its model _pid_xml, inverse_rest, soft_tilt_deg, constants. physics.simulate's settle / sweep are closures
that need our own layout.json, so they cannot be imported; open_joints re-implements the SAME
kinematic sweep (rider rule from the owner) and settle the same free-body states (REST_M / FALL_M / explode rule).

Two properties of the owner code that the actions work around:
  - riders: a delivered model with geom margin 0 lists NO contact for an item resting 0-8 um above its support, so
    riders_on_parts (which reads d.contact) finds no rider. band_riders() compiles the scene through MjSpec with every geom's
    margin = gap = RIDE_GAP_M (contacts listed, none active) and calls the SAME owner rule. Setting m.geom_margin after
    compile did not reach the 4.0.1 midphase (probe: 0 contacts), so the margin goes in before compile.
  - units: physics._pid_run takes ctrlrange and reached_frac from the spec range, which is in DEGREES when the scene says
    <compiler angle="degree">; ctrlrange is not converted by the compiler (probe: [-18, 18] stays [-18, 18] rad). On such
    scenes the owner drive pushes hinges to a target in degree numbers read as radians. shake() keeps the owner drive as is
    and adds q against the COMPILED range; rows carry units="degree" for those hinges.
POST-HOC rules (made after seeing one development room, each with its unit check):
  - action 2 threw a desk's FREE base 2.8 m up (freejoint base + slide top) -> lift_with_riders is a
    prescribed motion on a model copy (driven dof + held base: armature HOLD_ARMATURE, overwritten each step).
  - stacked items (a mug on a book on the top) were no riders -> band_riders adds free items resting on a rider.
  - action 3 missed 3 thumb-stick hinges whose QACC warning sat at the paired DOF of the same controller -> a QACC warning
    at any DOF of the joint's own object during its own impulse / drive counts.
  - frames showed room walls -> core.Frames.shot hides geoms between the camera and the target (picture only).
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .core import ActionLog, Frames, Scene, owner

RIDER_TOL_M = 0.01        # rider offset relative to support <= 1 cm
SETTLE_ACTION_S = 5.0     # action 4 / 7: 5 s
SEAT_S = 0.5              # [arbitrary] riders / pushed items settle this long before the action starts
SHAKE_SWEEP_S = 1.0       # [arbitrary] impulse = the joint velocity that crosses its whole range in this time (hand speed)
SHAKE_FREE_S = 1.0        # [arbitrary] free motion after the impulse
LIMIT_TOL_FRAC = 0.10     # [arbitrary] |q| beyond the range by more than this share of the range = leaves its range
ENERGY_DECAY = 0.10       # [arbitrary] kinetic energy at the end of the free motion <= this share of the impulse = decays
ENERGY_BLOWUP = 100.0     # [arbitrary] kinetic energy above this multiple of the impulse at any time = numerical blow-up
ARMATURE_SAFETY = 10.0    # [arbitrary] change tried by shake(): armature = safety * kp * (dt / 2)^2 (explicit-spring bound)
DRAPE_TAIL_S = 0.25       # rest window = physics.inverse_rest's "moving in the last 0.25 s"
DRAPE_REST_M = 0.005      # [arbitrary] max vertex move in the last 0.25 s <= 5 mm = at rest
SLIP_M = 0.005            # [arbitrary] CoM displacement that marks the slip force of a push
LIFT_RISE_M = 0.01        # [arbitrary] rise that marks the lift force
LIFT_HIDDEN_RATIO = 1.5   # [arbitrary] lift force above this multiple of m g = held by something hidden
PRESS_N = 10.0            # [arbitrary] press force on a soft volume (a hand press)
PRESS_TOP_FRAC = 0.2      # [arbitrary] share of the top vertices the press force is spread over
HOLD_ARMATURE = 1.0e6      # [arbitrary, post-hoc] armature of a prescribed dof in action 2 (driven part, held base)


# ───────────────────────────────────────────── riders ─────────────────────────────────────────────────────────────────
def start_riders(sc: Scene, d) -> dict:
    """Owner rule (physics.riders_on_parts) on the contacts of the delivered model at state d (= the scorer's riders)."""
    return sc.P.riders_on_parts(sc.mj, sc.m, d, sc.roots, sc.free)


def band_riders(sc: Scene) -> dict:
    """Owner rule on the scene compiled with margin = gap = RIDE_GAP_M on every geom (contacts listed in the 3 mm band, none
    active), plus free items resting on a rider (stacks). {joint id: {root body ids}} - body / joint ids equal the delivered
    model's (same spec, only margins differ)."""
    if getattr(sc, "_band", None) is not None:
        return sc._band
    mj, P = sc.mj, sc.P
    spec = mj.MjSpec.from_file(sc.xml)
    for g in spec.geoms:
        g.margin = max(float(g.margin), P.RIDE_GAP_M)
        g.gap = float(g.margin)
    mb = spec.compile()
    if mb.nbody != sc.m.nbody or mb.njnt != sc.m.njnt:
        raise RuntimeError("band model differs from the delivered model")
    db = mj.MjData(mb)
    mj.mj_forward(mb, db)
    out = P.riders_on_parts(mj, mb, db, sc.roots, sc.free)
    # Stacked items (POST-HOC: a mug on a book on the lifted top was no rider): a free item resting on a
    # rider (same thresholds and "normal up" test as the owner rule, rider -> item) rides too.
    import numpy as np
    on = {}
    for i in range(db.ncon):
        c = db.contact[i]
        if c.geom1 < 0 or c.geom2 < 0 or not -P.PEN_BLOCK_M <= float(c.dist) <= P.RIDE_GAP_M:
            continue
        r1, r2 = sc.roots[int(mb.geom_bodyid[c.geom1])], sc.roots[int(mb.geom_bodyid[c.geom2])]
        if r1 == r2:
            continue
        nz = float(np.asarray(c.frame[:3], float)[2])      # normal geom1 -> geom2
        if nz > 0.5 and r2 in sc.free:
            on.setdefault(r1, set()).add(r2)                # r2 rests on r1
        elif nz < -0.5 and r1 in sc.free:
            on.setdefault(r2, set()).add(r1)
    for j, rs in out.items():
        todo = list(rs)
        while todo:
            for x in on.get(todo.pop(), ()):
                if x not in rs and x != sc.roots[int(mb.jnt_bodyid[j])]:
                    rs.add(x)
                    todo.append(x)
    sc._band = out
    return sc._band


def _names(sc, ids):
    return sorted(sc.bname(b) for b in ids)


# ───────────────────────────────────────────── action 1: open joints ──────────────────────────────────────────────────
def open_joints(sc: Scene, joints, mode="each", log: ActionLog | None = None, frames: Frames | None = None,
                riders="delivered", poses: int | None = None) -> list[dict]:
    """Kinematic sweep lower -> upper (scorer rule). mode "each": every joint alone (one row each); mode "together": all
    given joints at once (one row; also parts of DIFFERENT joints that run into each other - a pair counts when it is
    deeper than JOINT_PEN_M and deeper than at the start pose by JOINT_PEN_M, since nested parts often overlap closed).
    riders: "delivered" = owner rule on the delivered contacts (the scorer's), "band" = band_riders. Ranges are never cut."""
    import numpy as np
    mj, m, P = sc.mj, sc.m, sc.P
    js = [sc.joint(j) if isinstance(j, str) else int(j) for j in joints]
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    rid = start_riders(sc, d) if riders == "delivered" else band_riders(sc)
    q_now = d.qpos.copy()
    poses = poses or P.JOINT_POSES
    groups = [[j] for j in js] if mode == "each" else [js]
    out = []
    for grp in groups:
        row = _sweep(sc, d, grp, q_now, rid, poses, frames)
        if log is not None:
            log.write(row)
        out.append(row)
    d.qpos[:] = q_now
    mj.mj_forward(m, d)
    return out


def _sweep(sc, d, grp, q_now, rid, poses, frames):
    import numpy as np
    mj, m, P = sc.mj, sc.m, sc.P
    jb = {j: int(m.jnt_bodyid[j]) for j in grp}
    owner_of = np.full(m.nbody, -1)               # nearest joint (of grp) above each body
    for b in range(m.nbody):
        x = b
        while x != 0:
            hit = [j for j in grp if jb[j] == x]
            if hit:
                owner_of[b] = hit[0]
                break
            x = int(m.body_parentid[x])
    moving = owner_of >= 0
    adr = {j: int(m.jnt_qposadr[j]) for j in grp}
    rng = {j: (float(m.jnt_range[j][0]), float(m.jnt_range[j][1])) for j in grp}
    base = {}
    if len(grp) > 1:                               # start-pose depth of every moving-vs-moving pair
        d.qpos[:] = q_now
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 >= 0 and c.geom2 >= 0:
                base[(int(c.geom1), int(c.geom2))] = float(c.dist)
    worst = (0.0, None, None, None)                # depth, other object, t, joint
    sib = {}
    ts = np.linspace(0.0, 1.0, poses)
    for t in ts:
        d.qpos[:] = q_now
        for j in grp:
            d.qpos[adr[j]] = rng[j][0] + t * (rng[j][1] - rng[j][0])
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 < 0 or c.geom2 < 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            s1, s2 = moving[b1], moving[b2]
            dist = float(c.dist)
            if s1 and s2:
                j1, j2 = int(owner_of[b1]), int(owner_of[b2])
                if j1 == j2 or len(grp) == 1:
                    continue
                if dist < -P.JOINT_PEN_M and dist < base.get((int(c.geom1), int(c.geom2)), 0.0) - P.JOINT_PEN_M:
                    k = tuple(sorted((sc.jname(j1), sc.jname(j2))))
                    if dist < sib.get(k, (0.0,))[0]:
                        sib[k] = (dist, round(float(t), 4))
                continue
            if s1 == s2:
                continue
            part, other = (b1, b2) if s1 else (b2, b1)
            j = int(owner_of[part])
            if sc.roots[other] == sc.roots[jb[j]] or sc.roots[other] in rid.get(j, ()):
                continue
            if dist < -P.JOINT_PEN_M and dist < worst[0]:
                worst = (dist, sc.object_of(other), float(t), j)
    d.qpos[:] = q_now
    obj = sc.object_of(jb[grp[0]])
    hit = worst[1] is not None
    after = {"hits": hit, "worst_penetration_m": round(-worst[0], 4), "hits_object": worst[1],
             "hits_joint": sc.jname(worst[3]) if hit else None,
             "at_q": round(rng[worst[3]][0] + worst[2] * (rng[worst[3]][1] - rng[worst[3]][0]), 4) if hit else None,
             "part_vs_part": [{"joints": list(k), "penetration_m": round(-v[0], 4), "at_t": v[1]} for k, v in sorted(sib.items())]}
    before = {"joints": {sc.jname(j): {"type": "hinge" if sc.is_hinge(j) else "slide", "range_compiled": [round(x, 4) for x in rng[j]],
                                       "q0": round(float(q_now[adr[j]]), 4)} for j in grp},
              "riders_skipped": {sc.jname(j): _names(sc, rid.get(j, ())) for j in grp if rid.get(j)}}
    fr = []
    if frames is not None and (hit or sib):
        sub = moving.copy()
        mj.mj_forward(m, d)
        cen, size = sc.extent(d, sub)
        tag = f"a1_{sc.jname(grp[0])}" if len(grp) == 1 else f"a1_together_{obj}"
        fr.append(frames.shot(m, d, f"{tag}_closed", cen, size, keep=sub))
        tw = worst[2] if hit else list(sib.values())[0][1]
        for j in grp:
            d.qpos[adr[j]] = rng[j][0] + tw * (rng[j][1] - rng[j][0])
        mj.mj_forward(m, d)
        fr.append(frames.shot(m, d, f"{tag}_hit", cen, size, keep=sub))
        d.qpos[:] = q_now
        mj.mj_forward(m, d)
    ok = not hit and not sib
    return {"object": obj, "action": "open_each" if len(grp) == 1 else "open_together",
            "target": [sc.jname(j) for j in grp], "before": before,
            "change": {"swept": "every joint lower -> upper together" if len(grp) > 1 else "lower -> upper",
                       "poses": len(ts), "model": "unchanged (kinematic; ranges never cut)"},
            "after": after, "frames": [f for f in fr if f],
            "verdict": "clear" if ok else "hit",
            "rule": f"hit = a moving part deeper than JOINT_PEN_M={P.JOINT_PEN_M} m inside another object (owner constant); "
                    "riders move with the part"}


def neighbours(sc: Scene, obj: str, radius: float = 0.3) -> list[str]:
    """Objects with limited joints whose geoms come within `radius` (AABB gap) of obj's geoms at the start pose."""
    import numpy as np
    mj, m = sc.mj, sc.m
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    r = sc.body(obj)
    box = {}
    for g in range(m.ngeom):
        o = sc.roots[int(m.geom_bodyid[g])]
        lo, hi = d.geom_xpos[g] - m.geom_rbound[g], d.geom_xpos[g] + m.geom_rbound[g]
        if o in box:
            box[o] = (np.minimum(box[o][0], lo), np.maximum(box[o][1], hi))
        else:
            box[o] = (lo, hi)
    with_j = {sc.roots[int(m.jnt_bodyid[j])] for j in sc.limited_joints()}
    a = box.get(r)
    out = []
    for o, (lo, hi) in box.items():
        if o == r or o not in with_j or a is None or o == 0:
            continue
        gap = np.maximum(0.0, np.maximum(a[0] - hi, lo - a[1]))
        if float(np.linalg.norm(gap)) <= radius:
            out.append(sc.bname(o))
    return sorted(out)


# ───────────────────────────────────────────── action 2: lift with riders ─────────────────────────────────────────────
def lift_with_riders(sc: Scene, joint, log: ActionLog | None = None, frames: Frames | None = None,
                     riders=None, target: str = "upper") -> dict:
    """Drive a lift / drawer joint from its start q to its upper limit (kinematic, owner timing PID_OPEN_S + PID_HOLD_S)
    with every other body live; riders = band_riders (owner rule in the 3 mm band) unless given. Per rider: offset of its
    position in the moving part's frame (end vs start, after SEAT_S of seating) and whether it still touches the part."""
    import numpy as np
    import copy
    mj, P = sc.mj, sc.P
    m = sc.m
    j = sc.joint(joint) if isinstance(joint, str) else int(joint)
    rid = sorted(riders if riders is not None else band_riders(sc).get(j, set()))
    rid = [sc.body(r) if isinstance(r, str) else int(r) for r in rid]
    jb, adr, dof = int(m.jnt_bodyid[j]), int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    # Prescribed motion (POST-HOC): overwriting only the joint's qpos / qvel left (a) the operated object's
    # FREE base live - the riders' contact reactions went through the joint chain into it and a 17 kg desk
    # base was thrown 2.8 m up within 0.4 s (riders "lost" 3-4 m = artefact), and (b) the driven part's
    # velocity open to the contact solver inside each step - riders lagged 13 mm into the rising top. Now,
    # on a copy of the model only: the driven dof and the base's free dofs get armature HOLD_ARMATURE
    # (contacts cannot change their velocity inside a step) and are overwritten every step: the base stands
    # where it stands (the owner drive welds it too, physics._pid_xml), the part follows the ramp exactly;
    # riders and every other body stay live.
    root = int(sc.roots[jb])
    m = copy.deepcopy(sc.m)
    m.dof_armature[dof] = HOLD_ARMATURE
    hold = None
    if root in sc.free:
        fj = int(m.body_jntadr[root])
        hold = (int(m.jnt_qposadr[fj]), int(m.jnt_dofadr[fj]))
        m.dof_armature[hold[1]:hold[1] + 6] = HOLD_ARMATURE
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    if hold is not None:
        hold = (*hold, d.qpos[hold[0]:hold[0] + 7].copy())
    lo, hi = (float(x) for x in m.jnt_range[j])
    q0 = float(d.qpos[adr])
    qt = hi if target == "upper" else lo
    sub = sc.subtree(jb)
    rmask = {r: sc.subtree(r) for r in rid}
    dt = float(m.opt.timestep)

    def rel(r):
        return d.xmat[jb].reshape(3, 3).T @ (d.xpos[r] - d.xpos[jb])

    def touching(r):
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 < 0 or c.geom2 < 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (rmask[r][b1] and sub[b2]) or (rmask[r][b2] and sub[b1]):
                if float(c.dist) <= P.RIDE_GAP_M:
                    return True
        return False

    def step(q, qd):
        d.qpos[adr], d.qvel[dof] = q, qd
        if hold is not None:
            d.qpos[hold[0]:hold[0] + 7] = hold[2]
            d.qvel[hold[1]:hold[1] + 6] = 0.0
        mj.mj_step(m, d)

    for _ in range(int(round(SEAT_S / dt))):
        step(q0, 0.0)
    mj.mj_forward(m, d)
    cen, size = sc.extent(d, sub)
    r0 = {r: rel(r) for r in rid}
    z0 = {r: float(d.xpos[r][2]) for r in rid}
    base0 = d.xpos[root].copy()
    t0 = {r: touching(r) for r in rid}
    keep = sc.subtree(root) | np.any([rmask[r] for r in rid], axis=0) if rid else sc.subtree(root)
    fr = []
    if frames is not None:
        fr.append(frames.shot(m, d, f"a2_{sc.jname(j)}_before", cen, size * 1.2, keep=keep))
    v = (qt - q0) / P.PID_OPEN_S
    n = int(round((P.PID_OPEN_S + P.PID_HOLD_S) / dt))
    worst = (0.0, None)
    finite = True
    for i in range(n):
        t = i * dt
        step(q0 + v * min(t, P.PID_OPEN_S), v if t < P.PID_OPEN_S else 0.0)
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        if i % 10 == 0:
            for k in range(d.ncon):
                c = d.contact[k]
                if c.geom1 < 0 or c.geom2 < 0:
                    continue
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if sub[b1] == sub[b2]:
                    continue
                other = b2 if sub[b1] else b1
                if sc.roots[other] == sc.roots[jb] or sc.roots[other] in rid:
                    continue
                if float(c.dist) < -P.JOINT_PEN_M and float(c.dist) < worst[0]:
                    worst = (float(c.dist), sc.object_of(other))
    mj.mj_forward(m, d)
    res = {}
    for r in rid:
        off = float(np.linalg.norm(rel(r) - r0[r])) if finite else float("nan")
        on = touching(r) if finite else False
        res[sc.bname(r)] = {"offset_m": round(off, 4), "touching_part_before": t0[r], "touching_part_after": on,
                            "dz_world_m": round(float(d.xpos[r][2]) - z0[r], 4) if finite else None,
                            "rides": bool(finite and off <= RIDER_TOL_M and (on or not t0[r]))}
    if frames is not None and finite:
        fr.append(frames.shot(m, d, f"a2_{sc.jname(j)}_after", cen + np.array([0, 0, (qt - q0) / 2 if not sc.is_hinge(j) else 0]), size * 1.2,
                              keep=keep))
    ok = finite and all(x["rides"] for x in res.values())
    row = {"object": sc.object_of(jb), "action": "lift_with_riders", "target": sc.jname(j),
           "before": {"q0": round(q0, 4), "range_compiled": [round(lo, 4), round(hi, 4)], "riders": sorted(res),
                      "rider_rule": "physics.riders_on_parts on the scene compiled with margin = gap = RIDE_GAP_M"},
           "change": {"q": f"{q0:.4f} -> {qt:.4f} over {P.PID_OPEN_S} s, hold {P.PID_HOLD_S} s (kinematic drive, every other body live)",
                      "seat_s": SEAT_S, "base_held": sc.bname(root) if hold is not None else None,
                      "prescribed_armature": HOLD_ARMATURE},
           "after": {"finite": finite, "riders": res, "non_rider_hit": worst[1],
                     "base_moved_m": round(float(np.linalg.norm(d.xpos[root] - base0)), 5) if finite else None,
                     "non_rider_penetration_m": round(-worst[0], 4)},
           "frames": [f for f in fr if f], "verdict": "riders ride" if ok else ("no riders" if not rid else "rider pushed / lost"),
           "rule": (f"rider offset in the part frame <= {RIDER_TOL_M} m and, if it touched the part before, still touching it "
                    f"(an item resting on another rider - touching_part_before false - is judged by its "
                    f"offset only: post-hoc)")}
    if frames is not None:
        frames.drop(m)          # the renderer of this action's model copy (kept copies run out of memory)
    if log is not None:
        log.write(row)
    return row


# ───────────────────────────────────────────── action 3: shake ────────────────────────────────────────────────────────
_W = {}


def _warn_hook(msg):
    _W.setdefault("msgs", []).append(str(msg))


def _worker_init(src_dir):
    import sys
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import mujoco
    mujoco.set_mju_user_warning(_warn_hook)


def _qacc_dofs(msgs):
    import re
    out = []
    for s in msgs:
        mm = re.search(r"QACC at DOF (\d+)", s)
        if mm:
            out.append(int(mm.group(1)))
    return out


def shake_one(pxml: str, jn: str, drive: bool = True, keep_state: bool = False) -> dict:
    """Impulse + free motion (own loop) then the owner's drive (physics._pid_run, one joint) on the welded model pxml
    (physics._pid_xml). Runs in a worker process or in-process."""
    import mujoco
    import numpy as np
    P = owner()
    mujoco.set_mju_user_warning(_warn_hook)
    key = ("m", pxml)
    if key not in _W:
        _W.clear()
        _W[key] = mujoco.MjModel.from_xml_path(pxml)
    m = _W[key]
    d = mujoco.MjData(m)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    adr, dof = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    if ("roots", pxml) not in _W:
        _W[("roots", pxml)] = P.body_roots(mujoco, m)
    roots = _W[("roots", pxml)]
    obj = roots[int(m.jnt_bodyid[j])]
    obj_dofs = {k for k in range(m.nv) if roots[int(m.dof_bodyid[k])] == obj}   # the DOFs of this joint's own object
    lo, hi = (float(x) for x in m.jnt_range[j])
    span = hi - lo
    tol = LIMIT_TOL_FRAC * span
    mujoco.mj_forward(m, d)
    q0 = float(d.qpos[adr])
    sign = 1.0 if (hi - q0) >= (q0 - lo) else -1.0
    v0 = sign * span / SHAKE_SWEEP_S
    ev, mv = np.zeros(m.nv), np.zeros(m.nv)
    ev[dof] = 1.0
    mujoco.mj_mulM(m, d, mv, ev)                   # M e_dof (4.0.1 has no d.qM): diagonal entry = effective inertia
    inertia = float(mv[dof])
    e0 = 0.5 * inertia * v0 * v0
    d.qvel[dof] = v0
    n = int(round(SHAKE_FREE_S / m.opt.timestep))
    qmin = qmax = q0
    emax, finite, worst_q, worst_state = e0, True, 0.0, None
    tail = []
    for i in range(n):
        mujoco.mj_step(m, d)
        q, qd = float(d.qpos[adr]), float(d.qvel[dof])
        if not (np.isfinite(q) and np.isfinite(qd)):
            finite = False
            break
        qmin, qmax = min(qmin, q), max(qmax, q)
        e = 0.5 * inertia * qd * qd
        emax = max(emax, e)
        out_by = max(lo - q, q - hi, 0.0)
        if keep_state and out_by >= worst_q:
            worst_q, worst_state = out_by, d.qpos.copy()
        if i >= n - 25:
            tail.append(e)
    w = d.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)]
    imp_qacc = int(w.number)
    imp_qacc_dof = int(w.lastinfo) if imp_qacc else None
    e_end = max(tail) if tail else float("nan")
    imp = {"v0": round(v0, 4), "inertia": inertia, "e0": e0, "e_end_over_e0": (e_end / e0) if e0 > 0 else None,
           "e_max_over_e0": (emax / e0) if e0 > 0 else None, "q_min": qmin, "q_max": qmax, "finite": finite,
           "qacc_warnings": imp_qacc, "qacc_dof": imp_qacc_dof, "qacc_own": imp_qacc_dof == dof if imp_qacc else False,
           "qacc_in_object": imp_qacc_dof in obj_dofs if imp_qacc else False,
           "leaves_range": bool(qmin < lo - tol or qmax > hi + tol)}
    if keep_state and worst_state is not None:
        imp["worst_qpos"] = worst_state.tolist()
    out = {"joint": jn, "dof": dof, "range_compiled": [lo, hi], "q0": q0, "impulse": imp}
    if drive:
        _W["msgs"] = []
        t = time.time()
        row = P._pid_run(pxml, [jn], False)[jn]
        dofs = _qacc_dofs(_W.get("msgs", []))
        q = row.get("q_reached")
        out["drive"] = {**{k: row.get(k) for k in ("status", "reached_frac", "blocked", "blocker", "blocker_force_N", "q_reached",
                                                    "range", "cap", "actuator_force")},
                        "qacc_warnings": len(dofs), "qacc_dofs": dofs, "qacc_own": dof in dofs,
                        "qacc_in_object": any(x in obj_dofs for x in dofs),
                        "finite": q is not None and bool(np.isfinite(q)) and str(row.get("status")).startswith("ok"),
                        "leaves_range": q is None or not np.isfinite(q) or q < lo - tol or q > hi + tol,
                        "reached_frac_compiled": round((q - lo) / span, 3) if q is not None and np.isfinite(q) and span > 0 else None,
                        "seconds": round(time.time() - t, 2)}
    return out


def _classify(r: dict) -> dict:
    imp, drv = r["impulse"], r.get("drive") or {}
    # POST-HOC: on a 2-DOF stick chain each stick's own drive raised a QACC warning at the paired DOF of the
    # same controller, which "own DOF only" missed. So a QACC warning during this joint's own impulse /
    # drive at a DOF of its OWN object counts; a warning at another object's DOF still does not.
    numerical = (imp.get("qacc_in_object", imp["qacc_own"]) or not imp["finite"] or (imp["e_max_over_e0"] or 0) > ENERGY_BLOWUP
                 or bool(drv.get("qacc_in_object", drv.get("qacc_own"))) or (bool(drv) and not drv.get("finite", True)))
    leaves = imp["leaves_range"] or bool(drv.get("leaves_range"))
    decays = imp["e_end_over_e0"] is not None and imp["e_end_over_e0"] <= ENERGY_DECAY
    return {"diverges": bool(numerical), "leaves_range": bool(leaves), "energy_decays": bool(decays)}


def armature_change(m, j, P) -> float:
    """The change shake() tries on a diverging joint: armature = ARMATURE_SAFETY * kp * (dt/2)^2 with the owner drive's kp
    (explicit-spring stability bound w * dt < 2, w = sqrt(kp / I))."""
    hinge = int(m.jnt_type[j]) == 3
    kp = (P.PID_HINGE_NM / 0.2) if hinge else (P.PID_SLIDE_N / 0.02)
    return float(ARMATURE_SAFETY * kp * (float(m.opt.timestep) / 2.0) ** 2)


def shake(sc: Scene, joints, log: ActionLog | None = None, frames: Frames | None = None, drive: bool = True,
          workers: int = 4, try_change: bool = True) -> list[dict]:
    """Action 3 on every given joint: impulse (crosses the range in SHAKE_SWEEP_S) + SHAKE_FREE_S free motion, then the
    owner's drive to the upper limit (physics._pid_run, others welded = physics._pid_xml). One row per joint. A joint that
    diverges gets ONE tried change (armature_change) and its after numbers; the agent decides keep / damp / armature / fix."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import mujoco
    import numpy as np
    P = sc.P
    pxml = P._pid_xml(sc.xml)
    names = [sc.jname(j) if not isinstance(j, str) else j for j in joints]
    src = str(Path(__file__).resolve().parents[3])
    t0 = time.time()
    if workers > 1 and len(names) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                                 initargs=(src,)) as ex:
            res = list(ex.map(shake_one, [pxml] * len(names), names, [drive] * len(names), chunksize=4))
    else:
        res = [shake_one(pxml, n, drive) for n in names]
    mw = mujoco.MjModel.from_xml_path(pxml)
    dw = mujoco.MjData(mw)
    rows = []
    for r in res:
        cls = _classify(r)
        j = mujoco.mj_name2id(mw, mujoco.mjtObj.mjOBJ_JOINT, r["joint"])
        jd = sc.joint(r["joint"])
        hinge = int(mw.jnt_type[j]) == 3
        change, after_change, fr = None, None, []
        if cls["diverges"] and try_change:
            arm = armature_change(mw, j, P)
            tree = ET.parse(pxml)
            for e in tree.getroot().iter("joint"):
                if e.get("name") == r["joint"]:
                    e.set("armature", f"{max(arm, float(mw.dof_armature[r['dof']])):.6g}")
            cx = str(Path(pxml).with_name(f"_shake_change_{r['joint']}.xml"))
            tree.write(cx)
            rc = shake_one(cx, r["joint"], drive)
            change = {"armature": round(arm, 6), "from": float(mw.dof_armature[r["dof"]]),
                      "why": "explicit-spring bound of the owner drive's kp at this timestep (ARMATURE_SAFETY x kp x (dt/2)^2)"}
            after_change = {**_slim(rc), **{"class": _classify(rc)}}
            Path(cx).unlink(missing_ok=True)
        if frames is not None and (cls["diverges"] or cls["leaves_range"]):
            st = shake_one(pxml, r["joint"], False, keep_state=True)["impulse"].get("worst_qpos")
            mujoco.mj_resetData(mw, dw)
            mujoco.mj_forward(mw, dw)
            body_sub = sc.subtree(sc.roots[int(sc.m.jnt_bodyid[jd])])   # same body ids: _pid_xml only drops free joints
            cen, size = sc.extent(dw, body_sub)
            fr.append(frames.shot(mw, dw, f"a3_{r['joint']}_before", cen, size, keep=body_sub))
            if st is not None:
                dw.qpos[:] = st
                mujoco.mj_forward(mw, dw)
                fr.append(frames.shot(mw, dw, f"a3_{r['joint']}_impulse_worst", cen, size, keep=body_sub))
            q = (r.get("drive") or {}).get("q_reached")
            if q is not None and np.isfinite(q):
                mujoco.mj_resetData(mw, dw)
                dw.qpos[int(mw.jnt_qposadr[j])] = q
                mujoco.mj_forward(mw, dw)
                fr.append(frames.shot(mw, dw, f"a3_{r['joint']}_drive_q_reached", cen, size, keep=body_sub))
        row = {"object": sc.object_of(int(sc.m.jnt_bodyid[jd])), "action": "shake", "target": r["joint"],
               "before": {"range_compiled": [round(x, 6) for x in r["range_compiled"]], "q0": round(r["q0"], 6),
                          "inertia_eff": r["impulse"]["inertia"], "armature": float(mw.dof_armature[r["dof"]]),
                          "damping": float(mw.dof_damping[r["dof"]]), "stiffness": float(mw.jnt_stiffness[j]),
                          "units": "degree" if (sc.degree and hinge) else "radian"},
               "change": change, "after": {**_slim(r), "class": cls, **({"after_change": after_change} if after_change else {})},
               "frames": [f for f in fr if f],
               "verdict": "diverges" if cls["diverges"] else ("leaves range" if cls["leaves_range"] else
                                                               ("ok" if cls["energy_decays"] else "energy does not decay")),
               "rule": (f"diverges = QACC warning during its own impulse / drive at a DOF of its own object (post-hoc; was: "
                        f"its own DOF), non-finite q, or energy > {ENERGY_BLOWUP} x impulse; leaves range = "
                        f"|q| beyond the compiled range by > {LIMIT_TOL_FRAC} x range; decays = end energy <= {ENERGY_DECAY} x impulse"
                        + ("; owner drive on a degree scene: ctrl target / reached_frac in degree numbers read as radians"
                           if (sc.degree and hinge) else ""))}
        if log is not None:
            log.write(row)
        rows.append(row)
    for r in rows:
        r["_seconds_total"] = round(time.time() - t0, 1)
    return rows


def _slim(r):
    imp = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r["impulse"].items() if k != "worst_qpos"}
    out = {"impulse": imp}
    if r.get("drive"):
        out["drive"] = r["drive"]
    return out


# ───────────────────────────────────────────── action 4: settle ───────────────────────────────────────────────────────
def settle(sc: Scene, objects=None, seconds: float = SETTLE_ACTION_S, log: ActionLog | None = None,
           frames: Frames | None = None, lift_m: float = 0.0) -> list[dict]:
    """Every free body live for `seconds` from the photo pose (optionally lifted by lift_m first = a drop). Per free
    object: at rest (< REST_M), moves, falls (dz < -FALL_M), explodes (speed > 5 m/s or drift > 0.5 m) - the scorer's
    states with the owner's constants."""
    import numpy as np
    mj, m, P = sc.mj, sc.m, sc.P
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    free = sorted(sc.free)
    if objects is not None:
        want = {sc.body(o) for o in objects}
        free = [b for b in free if b in want]
    if lift_m:
        for b in free:
            a = int(m.jnt_qposadr[m.body_jntadr[b]])
            d.qpos[a + 2] += lift_m
        mj.mj_forward(m, d)
    start = {b: d.xpos[b].copy() for b in free}
    vmax = {b: 0.0 for b in free}
    n = int(round(seconds / m.opt.timestep))
    status = "ok"
    for i in range(n):
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            status = f"NaN at step {i}"
            break
        if i % 10 == 0:
            for b in free:
                vmax[b] = max(vmax[b], float(np.linalg.norm(d.cvel[b][3:])))
    rows = []
    for b in free:
        dr = d.xpos[b] - start[b]
        dist = float(np.linalg.norm(dr))
        if not np.isfinite(dist) or vmax[b] > 5 or dist > 0.5:
            st = "explodes"
        elif dr[2] < -P.FALL_M:
            st = "falls"
        else:
            st = "moves >2cm" if dist > P.REST_M else "at rest"
        fr = []
        if frames is not None and st != "at rest" and np.isfinite(dist):
            sub = sc.subtree(b)
            cen, size = sc.extent(d, sub)
            fr.append(frames.shot(m, d, f"a4_{sc.bname(b)}_end", cen, max(size, 0.5), keep=sub))
        row = {"object": sc.bname(b), "action": "settle", "target": sc.bname(b),
               "before": {"pos": [round(float(x), 4) for x in start[b]], "mass_kg": round(float(m.body_subtreemass[b]), 4)},
               "change": {"gravity_s": seconds, "lift_m": lift_m, "status": status},
               "after": {"state": st, "drift_m": round(dist, 4) if np.isfinite(dist) else None,
                         "dz_m": round(float(dr[2]), 4) if np.isfinite(dr[2]) else None, "max_speed": round(vmax[b], 3)},
               "frames": fr, "verdict": st,
               "rule": f"at rest = drift < REST_M={P.REST_M} m; falls = dz < -FALL_M={P.FALL_M} m (owner constants, scorer states)"}
        if log is not None:
            log.write(row)
        rows.append(row)
    return rows


# ───────────────────────────────────────────── action 5 / 6: push, lift ───────────────────────────────────────────────
def _free_body(sc, obj):
    b = sc.body(obj) if isinstance(obj, str) else int(obj)
    return b, b in sc.free


def push(sc: Scene, obj, direction=(1.0, 0.0, 0.0), fmax_over_mg: float = 1.0, ramp_s: float = 2.0, height: float = 0.0,
         log: ActionLog | None = None, frames: Frames | None = None, class_range=None) -> dict:
    """Horizontal force ramp 0 -> fmax_over_mg * m g over ramp_s on a free object, at its centre of mass raised by
    `height` (m; > 0 = a push above the CoM, tips). Slip force = force when the CoM has moved SLIP_M; tip = max tilt of
    the body's z axis. class_range = {"slip_over_mg": [lo, hi], "tip_deg_max": x} gives a verdict, else numbers only."""
    import numpy as np
    mj, m = sc.mj, sc.m
    b, free = _free_body(sc, obj)
    if not free:
        row = {"object": sc.bname(b), "action": "push", "target": sc.bname(b), "before": {"free": False},
               "change": None, "after": {"pushed": False, "reason": "not a free body (welded / jointed to its holder)"},
               "frames": [], "verdict": "not free", "rule": "push needs a free body"}
        if log is not None:
            log.write(row)
        return row
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    dt = float(m.opt.timestep)
    for _ in range(int(round(SEAT_S / dt))):
        mj.mj_step(m, d)
    mass = float(m.body_subtreemass[b])
    g = float(np.linalg.norm(m.opt.gravity)) or 9.81
    u = np.asarray(direction, float)
    u = u / (np.linalg.norm(u) or 1.0)
    p0 = d.xipos[b].copy()
    z0 = d.xmat[b].reshape(3, 3)[:, 2].copy()
    sub = sc.subtree(b)
    cen, size = sc.extent(d, sub)
    fr = [frames.shot(m, d, f"a5_{sc.bname(b)}_before", cen, max(size, 0.5), keep=sub)] if frames is not None else []
    fmax = fmax_over_mg * mass * g
    n = int(round((ramp_s + 0.5) / dt))
    slip_f, tip = None, 0.0
    for i in range(n):
        t = i * dt
        f = fmax * min(1.0, t / ramp_s)
        d.xfrc_applied[b][:3] = f * u
        d.xfrc_applied[b][3:] = np.cross(np.array([0, 0, height]), f * u)
        mj.mj_step(m, d)
        moved = d.xipos[b] - p0
        horiz = float(np.linalg.norm(moved[:2]))
        z1 = d.xmat[b].reshape(3, 3)[:, 2]
        tip = max(tip, float(np.degrees(np.arccos(np.clip(np.dot(z0, z1), -1, 1)))))
        if slip_f is None and horiz > SLIP_M:
            slip_f = f
    d.xfrc_applied[b][:] = 0
    mj.mj_forward(m, d)
    if frames is not None:
        fr.append(frames.shot(m, d, f"a5_{sc.bname(b)}_after", cen, max(size, 0.5), keep=sub))
    after = {"slip_force_N": round(slip_f, 3) if slip_f is not None else None,
             "slip_over_mg": round(slip_f / (mass * g), 3) if slip_f is not None else None,
             "tip_deg": round(tip, 2), "moved_m": round(float(np.linalg.norm((d.xipos[b] - p0)[:2])), 4)}
    verdict = "numbers only"
    if class_range:
        lo, hi = class_range.get("slip_over_mg", [0, 1e9])
        s = after["slip_over_mg"]
        ok = s is not None and lo <= s <= hi and tip <= class_range.get("tip_deg_max", 1e9)
        verdict = "in class range" if ok else "outside class range"
    row = {"object": sc.bname(b), "action": "push", "target": sc.bname(b),
           "before": {"mass_kg": round(mass, 4), "pos": [round(float(x), 4) for x in p0]},
           "change": {"force_ramp_N": [0.0, round(fmax, 3)], "ramp_s": ramp_s, "direction": u.round(4).tolist(), "height_m": height},
           "after": after, "frames": [x for x in fr if x], "verdict": verdict,
           "rule": f"slip = CoM moved {SLIP_M} m; class range from the caller (product ranges where known)"}
    if log is not None:
        log.write(row)
    return row


def lift(sc: Scene, obj, fmax_over_mg: float = 3.0, ramp_s: float = 2.0, log: ActionLog | None = None,
         frames: Frames | None = None) -> dict:
    """Upward force ramp through the CoM of a free object up to fmax_over_mg * m g. Lift force = force at lift-off (contact
    normal force on the item < 1 % m g; the force at a LIFT_RISE_M rise is also given); above LIFT_HIDDEN_RATIO * m g (or never) = held by something hidden. Objects that rise with it are listed."""
    import numpy as np
    mj, m = sc.mj, sc.m
    b, free = _free_body(sc, obj)
    if not free:
        row = {"object": sc.bname(b), "action": "lift", "target": sc.bname(b), "before": {"free": False},
               "change": None, "after": {"liftable": False, "reason": "not a free body: attached (welded / jointed)"},
               "frames": [], "verdict": "attached", "rule": "an attached item never free-falls"}
        if log is not None:
            log.write(row)
        return row
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    dt = float(m.opt.timestep)
    for _ in range(int(round(SEAT_S / dt))):
        mj.mj_step(m, d)
    mass = float(m.body_subtreemass[b])
    g = float(np.linalg.norm(m.opt.gravity)) or 9.81
    p0 = d.xipos[b].copy()
    others0 = {o: d.xpos[o].copy() for o in sc.free if o != b}
    sub = sc.subtree(b)
    cen, size = sc.extent(d, sub)
    fr = [frames.shot(m, d, f"a6_{sc.bname(b)}_before", cen, max(size, 0.5), keep=sub)] if frames is not None else []
    fmax = fmax_over_mg * mass * g
    n = int(round(ramp_s / dt))
    lift_f, risen_f = None, None
    f6 = np.zeros(6)

    def support_force():
        tot = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 < 0 or c.geom2 < 0:
                continue
            if sub[int(m.geom_bodyid[c.geom1])] != sub[int(m.geom_bodyid[c.geom2])]:
                mj.mj_contactForce(m, d, k, f6)
                tot += abs(float(f6[0]))
        return tot
    for i in range(n):
        f = fmax * (i * dt) / ramp_s
        d.xfrc_applied[b][:3] = [0.0, 0.0, f]
        mj.mj_step(m, d)
        # lift-off (post-hoc: the force read at a 1 cm rise was 1.24 m g on a free box = ramp lag): the
        # applied force when the item's contact normal force with everything else falls below 1 % of m g
        if lift_f is None and support_force() < 0.01 * mass * g:
            lift_f = f
        if float(d.xipos[b][2] - p0[2]) > LIFT_RISE_M:
            risen_f = f
            break
    with_it = sorted(sc.bname(o) for o, p in others0.items() if float(d.xpos[o][2] - p[2]) > LIFT_RISE_M / 2)
    d.xfrc_applied[b][:] = 0
    mj.mj_forward(m, d)
    if frames is not None:
        fr.append(frames.shot(m, d, f"a6_{sc.bname(b)}_after", cen, max(size, 0.5), keep=sub))
    ratio = lift_f / (mass * g) if lift_f is not None else None
    hidden = ratio is None or ratio > LIFT_HIDDEN_RATIO
    row = {"object": sc.bname(b), "action": "lift", "target": sc.bname(b),
           "before": {"mass_kg": round(mass, 4), "pos": [round(float(x), 4) for x in p0]},
           "change": {"force_ramp_N": [0.0, round(fmax, 3)], "ramp_s": ramp_s},
           "after": {"lift_force_N": round(lift_f, 3) if lift_f is not None else None,
                     "lift_over_mg": round(ratio, 3) if ratio is not None else None, "rose_with_it": with_it,
                     "force_at_rise_N": round(risen_f, 3) if risen_f is not None else None},
           "frames": [x for x in fr if x], "verdict": "held by something hidden" if hidden else "free",
           "rule": f"lift force ~ m g; > {LIFT_HIDDEN_RATIO} m g or no rise = hidden overlap / weld"}
    if log is not None:
        log.write(row)
    return row


# ───────────────────────────────────────────── action 7 / 8: drape, press ─────────────────────────────────────────────
def _flex(sc, name):
    mj, m = sc.mj, sc.m
    i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name)
    if i < 0:
        raise KeyError(f"no flex {name!r}")
    return i, slice(int(m.flex_vertadr[i]), int(m.flex_vertadr[i] + m.flex_vertnum[i]))


def _flex_settle(sc, xml, flex, seconds):
    """Settle the scene at xml for `seconds`; numbers of one flex (start = its as-built shape)."""
    import numpy as np
    import mujoco as mj
    P = sc.P
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, flex)
    sl = slice(int(m.flex_vertadr[i]), int(m.flex_vertadr[i] + m.flex_vertnum[i]))
    mj.mj_forward(m, d)
    v0 = d.flexvert_xpos[sl].copy()
    dt = float(m.opt.timestep)
    n = int(round(seconds / dt))
    k_tail = n - int(round(DRAPE_TAIL_S / dt))
    tail = None
    t = time.time()
    for s in range(n):
        if s == k_tail:
            tail = d.flexvert_xpos[sl].copy()
        mj.mj_step(m, d)
    v1 = d.flexvert_xpos[sl].copy()
    finite = bool(np.isfinite(v1).all())
    deepest, other = 0.0, None
    for k in range(d.ncon):
        c = d.contact[k]
        for e in (0, 1):
            if int(c.flex[e]) == i:
                og = int(c.geom2 if e == 0 else c.geom1)
                if float(c.dist) < deepest:
                    deepest = float(c.dist)
                    other = sc.bname(int(m.geom_bodyid[og])) if og >= 0 else "flex"
    rad = float(m.flex_radius[i])
    moving = float(np.linalg.norm(v1 - tail, axis=1).max()) if (finite and tail is not None) else float("nan")
    err = np.linalg.norm(v1 - v0, axis=1) if finite else None
    w = d.warning
    warns = {nm: int(w[int(getattr(mj.mjtWarning, nm))].number) for nm in ("mjWARN_BADQACC", "mjWARN_INERTIA")
             if int(w[int(getattr(mj.mjtWarning, nm))].number)}
    return m, d, {
        "seconds": seconds, "finite": finite, "moving_last_0p25s_m": round(moving, 4),
        "at_rest": bool(finite and moving <= DRAPE_REST_M),
        "mean_dist_to_start_shape_m": round(float(err.mean()), 4) if finite else None,
        "p95_dist_to_start_shape_m": round(float(np.percentile(err, 95)), 4) if finite else None,
        "bottom_drop_m": round(float(np.percentile(v0[:, 2], 5) - np.percentile(v1[:, 2], 5)), 4) if finite else None,
        "tilt_deg": round(P.soft_tilt_deg(v0, v1), 2) if finite and len(v0) > 3 else None,
        "deepest_contact_m": round(deepest, 4), "deepest_contact_with": other,
        "passes_through": bool((not finite) or deepest < -2.0 * max(rad, P.PEN_TOL_M)),
        "mujoco_warnings": warns, "wall_s": round(time.time() - t, 1)}, v0, v1


def drape(sc: Scene, flex: str, support: str | None = None, seconds: float = SETTLE_ACTION_S, inverse: bool = False,
          log: ActionLog | None = None, frames: Frames | None = None, scan_pts=None) -> dict:
    """Settle check of a flex that is ALREADY in the scene: it settles `seconds` in the whole scene from its as-built shape
    -> before (+ mean distance to scan depth points when scan_pts is given). inverse=True: change = vertex inverse rest
    shape (physics.inverse_rest, rule A) -> after; meant for soft VOLUMES (pillows) only - it brought no gain for cloth:
    a cloth is a flat rectangle whose hanging shape is fitted to the scan (drape_rect interface below), not a scan-shaped shell.
    support = comma-separated bodies kept in inverse_rest's sub-scene (default: bodies the flex touches at the end)."""
    import numpy as np
    P = sc.P
    m, d, before, v0, v1 = _flex_settle(sc, sc.xml, flex, seconds)
    if scan_pts is not None and before["finite"]:
        before.update(scan_distance(v1, scan_pts))
    fr = []
    if frames is not None:
        cen = (v0.min(0) + v0.max(0)) / 2
        size = float((v0.max(0) - v0.min(0)).max())
        d0 = sc.mj.MjData(m)
        sc.mj.mj_forward(m, d0)
        fr.append(frames.shot(m, d0, f"a7_{flex}_start", cen, size))
        fr.append(frames.shot(m, d, f"a7_{flex}_settled_{seconds:g}s", cen, size))
    if support is None:
        touched = set()
        i = sc.mj.mj_name2id(m, sc.mj.mjtObj.mjOBJ_FLEX, flex)
        for k in range(d.ncon):
            c = d.contact[k]
            for e in (0, 1):
                og = int(c.geom2 if e == 0 else c.geom1)
                if int(c.flex[e]) == i and og >= 0:
                    touched.add(sc.object_of(int(m.geom_bodyid[og])))
        support = ",".join(sorted(t for t in touched if t not in ("room", "world")))
    change, after = None, None
    if inverse:
        try:
            inv = P.inverse_rest(sc.xml, flex, support, settle_s=seconds)
            tree = ET.parse(sc.xml)
            fc = next(c for c in tree.getroot().iter("flexcomp") if c.get("name") == flex)
            fc.set("point", " ".join(f"{v:.6f}" for v in np.asarray(inv["rest"]).reshape(-1)))
            cx = Path(sc.xml).with_name(f"_drape_inverse_{flex}.xml")
            tree.write(cx)
            m2, d2, after, _, _ = _flex_settle(sc, cx, flex, seconds)
            # after is measured against the TARGET (the as-built scan shape), not the inverse start
            err = np.linalg.norm(d2.flexvert_xpos[_flex_slice(m2, flex)] - v0, axis=1)
            after["mean_dist_to_target_m"] = round(float(err.mean()), 4)
            change = {"inverse_rest": {"best_iter": inv["best_iter"], "best_err_m": inv["best_err_m"],
                                       "iterations": inv["iterations"], "support": support, "settle_s": seconds}}
            if frames is not None:
                fr.append(frames.shot(m2, d2, f"a7_{flex}_inverse_settled_{seconds:g}s", cen, size))
        except Exception as exc:   # noqa: BLE001 - reported in the row, never a pass
            change = {"inverse_rest": f"failed: {type(exc).__name__}: {str(exc)[:200]}", "support": support}
    before["mean_dist_to_target_m"] = before["mean_dist_to_start_shape_m"]
    ok = before["at_rest"] and before["finite"] and not before["passes_through"]
    row = {"object": flex, "action": "drape", "target": flex,
           "before": before, "change": change, "after": after, "frames": [x for x in fr if x],
           "verdict": "at rest" if ok else "not at rest" if before["finite"] and not before["passes_through"] else "passes through / unstable",
           "rule": f"at rest at {seconds:g} s = max vertex move in the last {DRAPE_TAIL_S} s <= {DRAPE_REST_M} m; no pass-through "
                   "(deepest flex contact >= -2 max(radius, PEN_TOL_M), scorer rule)"}
    if log is not None:
        log.write(row)
    return row


def scan_distance(verts, scan_pts, shell=None) -> dict:
    """Mean / p95 distance from settled flex vertices to the nearest scan depth point (sim -> scan). shell = optional
    scan-side cloth surface points: mean distance from them to the nearest settled vertex (scan -> sim, coverage)."""
    import numpy as np
    from scipy.spatial import cKDTree
    dd, _ = cKDTree(np.asarray(scan_pts, float)).query(np.asarray(verts, float))
    out = {"scan_mean_dist_m": round(float(dd.mean()), 4), "scan_p95_dist_m": round(float(np.percentile(dd, 95)), 4)}
    if shell is not None:
        d2, _ = cKDTree(np.asarray(verts, float)).query(np.asarray(shell, float))
        out["scan_shell_to_sim_mean_m"] = round(float(d2.mean()), 4)
    return out


# ───────────────────────────────────────────── action 7: cloth drape (INTERFACE ONLY) ───────────────────────────────
# A cloth = ONE flat rectangle (flex grid) sized from the scan (support top + hang per side by depth), laid on
# its support and dropped; the inverse problem = fit its hanging shape to the scan (size / position, friction,
# bending stiffness, collision thickness). Only the interface is defined here: action name, the actions.jsonl
# row, the input arguments. The row is written by whoever runs the drape, through write_drape_row().
DRAPE_ACTION = "drape_rect"
DRAPE_ARGS = ("cloth", "support", "size_m", "position", "friction", "bending_stiffness", "collision_thickness_m", "seconds")
DRAPE_AFTER = ("at_rest", "moving_last_0p25s_m", "passes_through", "scan_mean_dist_m", "top_slide_m")
SCAN_DIST_MAX_M = 0.03          # mean distance to scan depth <= 3 cm [threshold arbitrary]


def drape_rect(*_a, **_k):
    """Interface of action 7 (rectangular cloth drape + fit). Arguments (DRAPE_ARGS): cloth = flex name; support = body name;
    size_m = [width, depth] of the flat rectangle (support top + measured hang per side); position = {"center": [x, y],
    "yaw_deg": a, "top_z": z}; friction; bending_stiffness (flex elasticity young, elastic2d bend); collision_thickness_m
    (flex radius; MuJoCo 4.0.1: 1.5 mm passes through, 8 mm does not); seconds (5). Not implemented."""
    raise NotImplementedError("action 7 drape_rect: interface only, not implemented")


def write_drape_row(log: ActionLog, cloth: str, args: dict, before: dict, change, after: dict, frames=()) -> dict:
    """The actions.jsonl row of action 7: args = the DRAPE_ARGS used (before the change), before / after = numbers of the
    settle (DRAPE_AFTER keys at least), change = what was changed between them (e.g. {"friction": [0.7, 1.2]} or the list
    of fit tries). Verdict by the design numbers: at rest at 5 s, no pass-through, scan mean distance <= SCAN_DIST_MAX_M."""
    miss = [k for k in DRAPE_ARGS if k not in args]
    if miss:
        raise ValueError(f"drape row lacks arguments {miss}")
    miss = [k for k in DRAPE_AFTER if k not in after]
    if miss:
        raise ValueError(f"drape row lacks after numbers {miss}")
    ok_rest = bool(after["at_rest"]) and not after["passes_through"]
    ok_scan = after["scan_mean_dist_m"] is not None and after["scan_mean_dist_m"] <= SCAN_DIST_MAX_M
    row = {"object": cloth, "action": DRAPE_ACTION, "target": cloth, "before": {"args": args, **before}, "change": change,
           "after": after, "frames": list(frames),
           "verdict": ("at rest, scan <= %.2f m" % SCAN_DIST_MAX_M) if ok_rest and ok_scan else
                      ("at rest, scan > %.2f m" % SCAN_DIST_MAX_M) if ok_rest else "not at rest / passes through",
           "rule": f"at rest at 5 s = max vertex move in the last {DRAPE_TAIL_S} s <= {DRAPE_REST_M} m; no pass-through; mean "
                   f"distance to scan depth <= {SCAN_DIST_MAX_M} m (threshold arbitrary)"}
    return log.write(row)


def _flex_slice(m, flex):
    import mujoco as mj
    i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, flex)
    return slice(int(m.flex_vertadr[i]), int(m.flex_vertadr[i] + m.flex_vertnum[i]))


def press(sc: Scene, flex: str, force_n: float = PRESS_N, seat_s: float = 1.0, press_s: float = 1.0,
          log: ActionLog | None = None, frames: Frames | None = None, class_range=None) -> dict:
    """Action 8: a soft volume settles seat_s, then force_n (down) is spread over its top PRESS_TOP_FRAC vertices for
    press_s; indentation = drop of those vertices' mean height; then released for press_s (recovery)."""
    import numpy as np
    mj, m = sc.mj, sc.m
    i, sl = _flex(sc, flex)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    dt = float(m.opt.timestep)
    vb = np.array(m.flex_vertbodyid[sl], int)
    if len(set(vb.tolist())) < 2:
        row = {"object": flex, "action": "press", "target": flex, "before": {"vertex_bodies": len(set(vb.tolist()))},
               "change": None, "after": {"pressed": False, "reason": "flex vertices are not separate bodies"},
               "frames": [], "verdict": "not pressable", "rule": "press needs one body per vertex"}
        if log is not None:
            log.write(row)
        return row
    for _ in range(int(round(seat_s / dt))):
        mj.mj_step(m, d)
    v = d.flexvert_xpos[sl].copy()
    top = np.where(v[:, 2] >= np.quantile(v[:, 2], 1.0 - PRESS_TOP_FRAC))[0]
    z_seat = float(v[top, 2].mean())
    cen, size = (v.min(0) + v.max(0)) / 2, float((v.max(0) - v.min(0)).max())
    fr = [frames.shot(m, d, f"a8_{flex}_seated", cen, size * 1.5)] if frames is not None else []
    per = force_n / len(top)
    for _ in range(int(round(press_s / dt))):
        for k in top:
            d.xfrc_applied[vb[k]][2] = -per
        mj.mj_step(m, d)
    z_press = float(d.flexvert_xpos[sl][top, 2].mean())
    if frames is not None:
        fr.append(frames.shot(m, d, f"a8_{flex}_pressed", cen, size * 1.5))
    d.xfrc_applied[:] = 0
    for _ in range(int(round(press_s / dt))):
        mj.mj_step(m, d)
    z_rel = float(d.flexvert_xpos[sl][top, 2].mean())
    finite = bool(np.isfinite([z_seat, z_press, z_rel]).all())
    ind = z_seat - z_press
    verdict = "numbers only"
    if class_range and finite:
        verdict = "in class range" if class_range[0] <= ind <= class_range[1] else "outside class range"
    row = {"object": flex, "action": "press", "target": flex,
           "before": {"top_vertices": int(len(top)), "top_mean_z_m": round(z_seat, 4), "seat_s": seat_s},
           "change": {"force_N": force_n, "spread_over_top_frac": PRESS_TOP_FRAC, "press_s": press_s},
           "after": {"finite": finite, "indentation_m": round(ind, 4) if finite else None,
                     "residual_after_release_m": round(z_seat - z_rel, 4) if finite else None},
           "frames": [x for x in fr if x], "verdict": verdict,
           "rule": "indentation under a set force within the class range given by the caller [ranges are estimates]"}
    if log is not None:
        log.write(row)
    return row
