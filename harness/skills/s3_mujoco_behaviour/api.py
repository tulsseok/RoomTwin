"""S3 MuJoCo behaviour test + kind choice (P3).

WRAPS litereality_agent/twin/actions (playground actions 1-8 through check.run and the single actions settle / push /
lift / lift_with_riders / shake; core.Scene / work_copy) and the overlap helper tests/twin/parts/_checks.py. Nothing
of it is copied or edited. New here (each one small, stated):
  rest()            tail speed of every free body + flex vertex (the testlib line 'rest.speed' quantity; pg.settle
                    reports the peak speed and the drift, not the last-second speed)
  start_overlap()   collider pairs of DIFFERENT objects deeper than 0.1 mm at the start pose
  articulation()    every limited hinge / slide swept over its range with the neighbours present
  slide() / fall_time()   two closed-form products (block on an incline, free fall) on any scene + body
  remove_support()  delete the host body, run gravity, fell = drop >= 0.5 H (support_sweep.py = the same rule on
                    the whole scene)
  lift_host()       action 2 with the rider named by the caller
  relation tests, kind choice, the evidence files and the physics patch.
The scan / the agent only PROPOSE candidate kinds; choose_kind() sets chosen_by_test only from
MuJoCo outcomes scored against the photo; ties stay "candidate" and the object is marked estimated.
Runs in the MuJoCo 4 python; 0 model calls. [arbitrary] numbers are chosen by hand.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

try:
    from . import _base
except ImportError:                                   # loaded by file path
    _s = importlib.util.spec_from_file_location("_s3_base", Path(__file__).with_name("_base.py"))
    _base = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(_base)

SKILL = "s3_mujoco_behaviour"
EVIDENCE_SCHEMA = "harness.s3.test/1"
REST_SPEED_MPS = 0.01     # < 1 cm/s for 1 s
REST_TAIL_S = 1.0
REST_RAD_PS = 0.02         # [arbitrary] a hinge at rest turns < this (net, over the rest window)
POSE_MOVE_M = 0.05         # [arbitrary] a free object whose settled end pose is this far from its start
POSE_TURN_DEG = 10.0       # ... or turned this much is displaced, not "at rest"
REST_MERGE_SKIP_S = 0.2    # [arbitrary] the whole-room second starts from stitched island states: its first
                           # 0.2 s are not part of the rest window
SLIDE_M = 0.01            # [arbitrary] a block that moved more than 1 cm along the plane in the test time slid
SLIDE_S = 2.0             # [arbitrary] test time of slide()
SEAT_S = 0.2              # [arbitrary] seating time before slide() starts to measure
SLIDE_SPEED_MPS = 0.02    # [arbitrary, set after measuring 4 mm/s creep of a holding block] mean speed above which a body slid
OVERLAP_TOL_M = -1e-4     # = twin tests _checks.HIT_TOL (0.1 mm)
SHELL_REST_TOL_M = 0.002  # [arbitrary] object vs world-body (floor / wall) geoms: up to 2 mm is resting contact, not an overlap
INSIDE_TOL_M = 0.02       # [arbitrary] contains: the item's centre stays inside the host's bounds grown by 2 cm
FOLLOW_TOL_M = 0.01       # = twin RIDER_TOL_M (design action 2): attached / rider offset relative to the host
TIE_MARGIN = 0.10         # [arbitrary] two kind candidates whose scores differ by less than 10 % of the better are a tie
TESTS = ("rest", "start_overlap", "drive", "rider", "remove_support", "push")
ISLAND_MARGIN_M = 0.05    # [arbitrary] two moving objects whose collider boxes come closer than 5 cm settle together
PROGRESS_S = 30.0         # [arbitrary] one progress line per 30 s of wall time inside a settle


def _mj():
    _base.setup()
    import mujoco
    import numpy as np
    return mujoco, np


def _actions():
    _base.setup()
    from litereality_agent.twin.actions import check, core, playground
    return check, core, playground


def _checks():
    base = _base.setup()
    spec = importlib.util.spec_from_file_location("_twin_parts_checks", base.base_src().parent / "tests" / "twin" / "parts" / "_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _top(m, b):
    n = m.body(int(b)).name or ""
    return n.split("/", 1)[0] if b else "world"


def _flex_bodies(m) -> set:
    """Bodies MuJoCo made for flexes (vertex bodies of a full-dof flex, node bodies of an interpolated one): their
    slide joints are flex degrees of freedom, not a door / drawer / wheel.
    A soft part PINNED to its frame has its pinned vertices / nodes on the frame body
    itself, so flex_vertbodyid / flex_nodebodyid also list that host (a chair root with its colliders, a sofa back);
    counting it as a flex body hid its colliders from resolve_placement and _geom_pen and its joints from the rest and
    joint rows. Kept = only bodies the flex made: no geoms and every joint a slide (none = a pinned, joint-less node)."""
    mj, _ = _mj()
    slide = int(mj.mjtJoint.mjJNT_SLIDE)
    cand = {int(b) for b in m.flex_vertbodyid if int(b) > 0} | {int(b) for b in m.flex_nodebodyid if int(b) > 0}
    out = set()
    for b in cand:
        a, n = int(m.body_jntadr[b]), int(m.body_jntnum[b])
        if int(m.body_geomnum[b]) == 0 and all(int(m.jnt_type[a + k]) == slide for k in range(n)):
            out.add(b)
    return out


def _free_bodies(mj, m):
    return [b for b in range(m.nbody) if m.body_jntnum[b] >= 1
            and int(m.jnt_type[m.body_jntadr[b]]) == int(mj.mjtJoint.mjJNT_FREE)]


SOFT_CLEAR_ROUNDS = 8       # [arbitrary] projection rounds of _soft_start_clear
SOFT_CLEAR_EXTRA_M = 0.0005 # [arbitrary] a projected vertex ends this far outside the rigid collider
SOFT_CLEAR_CAP_FRAC = 0.25  # [arbitrary] a soft part's vertex / node body moves at most this x the part's smallest size
SOFT_CLEAR_ASKED_X = 2      # [arbitrary] cumulative move <= this x the deepest push a body was asked (weighted node pushes
                            # move a vertex off the node by less than the ask; toy test W3: x1 left 3 inside, x2 none)


def _trilinear_w(uvw):
    """Weights of the 8 nodes of a one-cell trilinear flex at normalized vertex coordinates (flex_vert0, 0..1); node k =
    4 i + 2 j + l with i / j / l = the x / y / z side (MuJoCo's node order, probed)."""
    u, v, w = (float(x) for x in uvw)
    return [(u if i else 1 - u) * (v if j else 1 - v) * (w if l else 1 - w) for i in (0, 1) for j in (0, 1) for l in (0, 1)]


def _soft_start_clear(m, d, rounds: int = SOFT_CLEAR_ROUNDS) -> dict:
    """Intersection-free soft start (the builder pose puts cushion / mattress vertices inside rigid
    parts, and a settle that starts there keeps 2-3 cm of it). Before the settle, every free flex vertex
    whose collision sphere is inside a RIGID collider (MuJoCo's own flex-geom contacts, same filter as the step) is
    moved out along the contact normal by its depth + SOFT_CLEAR_EXTRA_M, repeated until no such contact is left or
    `rounds` ran; velocities zeroed. Only the start state d.qpos changes (the flex rest shape in the file is kept, so
    elasticity pulls a squeezed piece back during the settle). Flex-flex contacts are not touched.
    Rules that keep the move small (without them a cushion built into its own frame moves 5-18 cm and tilts):
      - an interpolated part (dof trilinear; moved by its node bodies) is NOT pushed out of a rigid geom of its OWN object
        (same id before "/": the seat frame it is built into) - that overlap is a fact (left_inside_pairs, why
        "own_object"); vertex parts (cloth, full dof) still clear vertex by vertex (local);
      - a node takes the push of a vertex weighted by its trilinear weight on that vertex / the largest weight (the node
        nearest the contact takes the full push, far nodes little: a local dent, not a shift of the whole part);
      - cumulative move of one vertex / node body <= SOFT_CLEAR_ASKED_X x the deepest push it was asked; a NODE body
        (it carries the whole part) also <= SOFT_CLEAR_CAP_FRAC x the part's smallest size (smallest bbox side); what
        the cap stops stays inside and is a fact (why "capped"), never a further move.
    A pillow that starts a few cm inside a blanket is thrown up by the contact penalty and falls over, so a soft part that starts inside ANOTHER soft part is cleared the same way - of the two, the
    LIGHTER one (total mass of its vertex / node bodies: the part laid on the other yields; pillow 0.58 kg on blanket
    1.4 kg on mattress 14 kg) is moved out along the contact normal by the depth + SOFT_CLEAR_EXTRA_M, with the same
    node weighting and caps; parts of one object are not cleared against each other.
    -> {"rounds", "vertices_moved", "max_push_m", "max_total_m", "left_inside": vertices still inside after the last round,
        "per_flex", "left_inside_pairs": [{"flex", "object", "other_geom", "other_object", "depth_m", "why"}] (deepest per
        flex x other geom; reader: run.p3 fact "soft parts left inside rigid parts at the start")}."""
    mj, np = _mj()
    out = {"rounds": 0, "vertices_moved": 0, "max_push_m": 0.0, "max_total_m": 0.0, "left_inside": 0, "per_flex": {},
           "left_inside_pairs": []}
    if not m.nflex:
        return out
    mj.mj_fwdPosition(m, d)
    fname = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or str(f) for f in range(m.nflex)]
    cap_f, nodes_f = [], []
    for f in range(m.nflex):
        a0, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
        ext = np.sort(np.ptp(np.asarray(d.flexvert_xpos[a0:a0 + n]), axis=0)) if n else np.zeros(3)
        size = float(ext[1] if int(m.flex_dim[f]) == 2 else ext[0])
        cap_f.append(SOFT_CLEAR_CAP_FRAC * size)
        na, nn = int(m.flex_nodeadr[f]), int(m.flex_nodenum[f])
        nodes_f.append([int(x) for x in m.flex_nodebodyid[na:na + nn]] if int(m.flex_interp[f]) and nn else [])
    fmass = []                                            # the lighter of two overlapping soft parts moves
    for f in range(m.nflex):
        a0, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
        bs = set(nodes_f[f]) if nodes_f[f] else {int(b) for b in m.flex_vertbodyid[a0:a0 + n]}
        fmass.append(float(sum(m.body_mass[b] for b in bs if b > 0)))
    total, asked, moved = {}, {}, set()
    left = {}                                             # (flex, geom) -> (depth, why)

    def note(f, g, depth, why):
        k = (f, g)
        if k not in left or depth > left[k][0]:
            left[k] = (depth, why)

    for r in range(rounds + 1):
        if r:
            mj.mj_fwdPosition(m, d)
        push, last = {}, {}
        for i in range(d.ncon):
            c = d.contact[i]
            fa, fb = int(c.flex[0]), int(c.flex[1])
            if (fa < 0 and fb < 0) or c.dist >= -1e-5:
                continue
            n = np.asarray(c.frame[:3], float)          # from contact side 0 towards side 1
            ff = fa >= 0 and fb >= 0                      # soft in soft - the lighter part moves
            if ff:
                if fa == fb or fname[fa].split("/", 1)[0] == fname[fb].split("/", 1)[0]:
                    continue
                s = 1 if fmass[fb] <= fmass[fa] else 0
                f = fb if s == 1 else fa
                nout = n if s == 1 else -n
                g = -2 - (fa if s == 1 else fb)           # "other" key of a soft partner: -2 - its flex id
            else:
                s = 0 if fa >= 0 else 1
                f, sgn = (fa, -1.0) if fa >= 0 else (fb, 1.0)
                nout = sgn * n                            # the way out of the rigid collider
                g = int(c.geom[1 - s])
            v, e = int(c.vert[s]), int(c.elem[s])
            if v >= 0:                                    # vertex contact
                verts = [v]
            elif e >= 0:                                  # element contact (dim 2 / 3 flexes collide by element): the
                dim = int(m.flex_dim[f])                  # element's vertices behind the contact point are moved
                a = int(m.flex_elemdataadr[f]) + e * (dim + 1)
                verts = [int(x) for x in m.flex_elem[a:a + dim + 1]]
            else:
                continue
            nodes = nodes_f[f]
            if nodes and g >= 0 and _top(m, int(m.geom_bodyid[g])) == fname[f].split("/", 1)[0]:
                note(f, g, -float(c.dist), "own_object")  # an interpolated part stays in its own frame (fact)
                continue
            a0 = int(m.flex_vertadr[f])
            for vv in verts:
                x = np.asarray(d.flexvert_xpos[a0 + vv])
                # the rigid surface lies half the penetration out from the contact point; a vertex ends one flex radius
                # (+ SOFT_CLEAR_EXTRA_M) outside it
                depth = -float(c.dist) if (v >= 0 or ff) else float((np.asarray(c.pos) - x) @ nout) - float(c.dist) / 2 + float(m.flex_radius[f])
                if depth <= 0:
                    continue
                dp = nout * (depth + SOFT_CLEAR_EXTRA_M)
                last[(f, g)] = max(last.get((f, g), 0.0), depth)
                if nodes:                                 # node k takes dp x w_k / max w (local dent)
                    w = _trilinear_w(m.flex_vert0[a0 + vv]) if len(nodes) == 8 else [1.0] * len(nodes)
                    wm = max(w) or 1.0
                    cand = [(b, dp * (wk / wm)) for b, wk in zip(nodes, w) if wk > 1e-9]
                else:
                    cand = [(int(m.flex_vertbodyid[a0 + vv]), dp)]
                for b, q in cand:
                    if b < 0:
                        continue
                    if b not in push or np.linalg.norm(q) > np.linalg.norm(push[b][1]):
                        push[b] = (f, q, g)
        if r == rounds or not push:
            out["left_inside"] = len(push)
            for (f, g), dep in last.items():
                note(f, g, dep, "rounds")
            break
        out["rounds"] = r + 1
        any_move = False
        for b, (f, dp, g) in push.items():
            na = int(m.body_jntnum[b])
            if na == 0:
                continue                                  # pinned vertex
            asked[b] = max(asked.get(b, 0.0), float(np.linalg.norm(dp)))
            lim = SOFT_CLEAR_ASKED_X * asked[b]
            if nodes_f[f]:                                # a node moves the whole part around it: part-size cap too
                lim = min(lim, cap_f[f])
            t0 = total.get(b, np.zeros(3))
            t1 = t0 + dp
            if np.linalg.norm(t1) > lim:                  # the cumulative cap - shorten this step, never pass the cap
                room = lim - float(np.linalg.norm(t0))
                if room <= 1e-6:
                    note(f, g, float(np.linalg.norm(dp)), "capped")
                    continue
                dp = dp * (room / float(np.linalg.norm(dp)))
                note(f, g, float(np.linalg.norm(t1)) - lim, "capped")
                t1 = t0 + dp
            for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + na):
                if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE):
                    d.qpos[int(m.jnt_qposadr[j])] += float(dp @ d.xaxis[j])
            total[b] = t1
            any_move = True
            moved.add(b)
            out["max_push_m"] = max(out["max_push_m"], float(np.linalg.norm(dp)))
            out["max_total_m"] = max(out["max_total_m"], float(np.linalg.norm(t1)))
            out["per_flex"][fname[f]] = out["per_flex"].get(fname[f], 0) + 1
        if not any_move:                                  # everything left is capped / pinned: stop, report
            mj.mj_fwdPosition(m, d)
            out["left_inside"] = len(push)
            for (f, g), dep in last.items():
                note(f, g, dep, "capped")
            break
    d.qvel[:] = 0.0
    mj.mj_forward(m, d)
    out["vertices_moved"] = len(moved)
    out["max_push_m"] = round(out["max_push_m"], 4)
    out["max_total_m"] = round(out["max_total_m"], 4)
    rows = []
    for (f, g), (dep, why) in left.items():
        if g <= -2:                                       # a soft partner
            gn, oo = fname[-2 - g], fname[-2 - g].split("/", 1)[0]
        else:
            gn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) if g >= 0 else None
            oo = _top(m, int(m.geom_bodyid[g])) if g >= 0 else None
        rows.append({"flex": fname[f], "object": fname[f].split("/", 1)[0], "other_geom": gn or str(g),
                     "other_object": oo, "depth_m": round(dep, 4), "why": why})
    out["left_inside_pairs"] = sorted(rows, key=lambda x: -x["depth_m"])[:40]
    return out


# ───────────────────────────── single tests (each returns numbers + a verdict word) ─────────────────────────────
def _settle(m, d, seconds: float, tail_s: float = REST_TAIL_S, ref_pos=None, deadline=None, log=None, tag="room",
            every_s=None, skip_s: float = 0.0, ref_quat=None):
    """The one step loop of every settle (whole room, one island): run `seconds` under gravity from the state in d.
    -> (result of rest(), {"track": qpos every every_s or None}). ref_pos = {body name: start position} for the drift
    (default: the positions in d now). deadline = absolute time.time(); past it the loop STOPS and the result says
    over_budget (never at rest, speed not measured) - a settle cannot run without end. log = callable(str): one line
    per PROGRESS_S of wall time (sim time done, real-time factor, contacts)."""
    mj, np = _mj()
    free = _free_bodies(mj, m)
    name = {b: m.body(b).name for b in free}
    p0 = {b: (np.asarray(ref_pos[name[b]], float) if ref_pos is not None and name[b] in ref_pos else d.xpos[b].copy()) for b in free}
    q0 = {b: (np.asarray(ref_quat[name[b]], float) if ref_quat is not None and name[b] in ref_quat else d.xquat[b].copy()) for b in free}
    dt = m.opt.timestep
    n, tail = int(round(seconds / dt)), int(round(tail_s / dt))
    k = max(1, int(round(every_s / dt))) if every_s else 0
    track = [d.qpos.copy()] if k else None
    vmax, per, finite, over, prev, done = 0.0, {b: 0.0 for b in free}, True, False, None, 0
    vel = np.zeros(6)
    # rest by net displacement (a one-step vertex speed reads contact chatter of 0.5 mm as motion): the window = the last tail_s,
    # never before skip_s; per free body / flex vertex / hinge / slide joint the net move over the window / its length
    w0 = max(n - tail, int(round(skip_s / dt)))
    fb = _flex_bodies(m)
    jts = [j for j in range(m.njnt) if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
           and int(m.jnt_bodyid[j]) not in fb]
    snap = None
    t0 = t_log = time.time()
    for i in range(n):
        if i == w0:
            snap = {"i": done, "x": {b: d.xpos[b].copy() for b in free}, "f": np.asarray(d.flexvert_xpos).copy() if m.nflexvert else None,
                    "q": {j: float(d.qpos[int(m.jnt_qposadr[j])]) for j in jts}}
        if deadline is not None and i % 10 == 0 and time.time() > deadline:
            over = True
            break
        mj.mj_step(m, d)
        done += 1
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        if i >= n - tail:
            for b in free:
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, b, vel, 0)
                s = float(np.linalg.norm(vel[3:]))
                per[b] = max(per[b], s)
            if m.nflexvert:
                if prev is not None:
                    vmax = max(vmax, float(np.linalg.norm(np.asarray(d.flexvert_xpos) - prev, axis=1).max()) / dt)
                prev = np.asarray(d.flexvert_xpos).copy()
        if k and (i + 1) % k == 0:
            track.append(d.qpos.copy())
        if log is not None and time.time() - t_log >= PROGRESS_S:
            t_log = time.time()
            log(f"settle {tag}: sim {done * dt:.2f} / {seconds:g} s, wall {t_log - t0:.0f} s, real-time factor {done * dt / max(t_log - t0, 1e-9):.4f}, contacts {int(d.ncon)}")
    wall = time.time() - t0
    ok = finite and not over
    vmax = max([vmax] + list(per.values())) if ok else (math.inf if not finite else None)
    objs = {name[b]: {"tail_speed_mps": round(per[b], 5) if not over else None,
                      "drift_m": round(float(np.linalg.norm(d.xpos[b] - p0[b])), 5) if finite else None,
                      "dz_m": round(float(d.xpos[b][2] - p0[b][2]), 5) if finite else None,
                      "turn_deg": round(math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(d.xquat[b], q0[b])))))), 3) if finite else None}
            for b in free}
    # end pose vs start pose - a body that tipped / slid and then stopped is displaced, not at rest
    displaced = {}
    if finite:
        for b in free:
            ob = objs[name[b]]
            why = ([f"moved {ob['drift_m']:.3f} m"] if ob["drift_m"] > POSE_MOVE_M else []) + \
                  ([f"turned {ob['turn_deg']:.1f} deg"] if ob["turn_deg"] > POSE_TURN_DEG else [])
            if why:
                displaced[name[b]] = why
    old = {"definition": "max one-step speed of a free body / flex vertex in the last tail (older definition)",
           "max_speed_last_1s_mps": vmax if ok else None, "at_rest": bool(ok and vmax < REST_SPEED_MPS)}
    named, vnet, wnet = {}, 0.0, 0.0
    if ok and snap is not None and done > snap["i"]:
        win = (done - snap["i"]) * dt
        for b in free:
            s = float(np.linalg.norm(d.xpos[b] - snap["x"][b])) / win
            objs[name[b]]["net_speed_mps"] = round(s, 5)
            vnet = max(vnet, s)
            if s >= REST_SPEED_MPS:
                named.setdefault(name[b], []).append(f"body {s:.4f} m/s")
        if snap["f"] is not None:
            disp = np.linalg.norm(np.asarray(d.flexvert_xpos) - snap["f"], axis=1) / win
            for f in range(m.nflex):
                a_, k_ = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
                s = float(disp[a_:a_ + k_].max()) if k_ else 0.0
                vnet = max(vnet, s)
                if s >= REST_SPEED_MPS:
                    fn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or f"flex{f}"
                    named.setdefault(fn.split("/", 1)[0], []).append(f"soft {fn} {s:.4f} m/s")
        for j in jts:
            s = abs(float(d.qpos[int(m.jnt_qposadr[j])]) - snap["q"][j]) / win
            hinge = int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE)
            if hinge:
                wnet = max(wnet, s)
            else:
                vnet = max(vnet, s)
            if s >= (REST_RAD_PS if hinge else REST_SPEED_MPS):
                named.setdefault(_obj_of(m, int(m.jnt_bodyid[j])), []).append(f"joint {m.joint(j).name} {s:.4f} {'rad' if hinge else 'm'}/s")
        new_rest = vnet < REST_SPEED_MPS and wnet < REST_RAD_PS
    else:
        win, new_rest = None, False
    res = {"test": "rest", "seconds": seconds, "finite": finite, "max_speed_last_1s_mps": round(vnet, 5) if ok else None,
           "max_joint_turn_radps": round(wnet, 5) if ok else None, "rest_window_s": round(win, 4) if win else None,
           "at_rest": bool(ok and new_rest and not displaced), "objects": objs, "moving_named": {k: v[:4] for k, v in sorted(named.items())},
           "displaced_named": dict(sorted(displaced.items())),
           "rest_old": old,
           "rest_definition": f"net displacement over the last {tail_s:g} s (not before {skip_s:g} s): every free body / flex vertex / slide < {REST_SPEED_MPS} m/s, every hinge < {REST_RAD_PS} rad/s",
           "rest_pose_definition": f"end vs start pose of every free body: moved > {POSE_MOVE_M} m or turned > {POSE_TURN_DEG} deg = displaced (not at rest)",
           "verdict": "over budget" if over else (("displaced" if displaced else "at rest") if ok and new_rest else ("moving" if finite else "diverged")),
           "over_budget": over, "sim_done_s": round(done * dt, 4), "wall_s": round(wall, 2),
           "rtf": round(done * dt / wall, 5) if wall > 0 else None, "nv": int(m.nv), "nflexvert": int(m.nflexvert), "ncon_end": int(d.ncon)}
    return res, {"track": track}


def rest(scene_xml, seconds: float = 5.0, tail_s: float = REST_TAIL_S, deadline=None, log=None) -> dict:
    """Run the scene `seconds` under gravity from its start pose. -> max linear speed of any free body or flex vertex
    in the last tail_s (max_speed_last_1s_mps), per-object drift, at_rest verdict. deadline / log: see _settle (a
    settle past its deadline returns verdict 'over budget', at_rest False)."""
    mj, np = _mj()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return _settle(m, d, seconds, tail_s, deadline=deadline, log=log)[0]


# ───────────────────────────── islands: settle what does not touch in separate processes ─────────────────────────────
def _obj_of(m, b):
    """Top-level object id of body b (the body under the world it hangs from; 'A/part' and flex 'A/sheet_12' -> 'A')."""
    return (m.body(int(m.body_rootid[b])).name or "").split("/", 1)[0] if b else "world"


def _members(m, oid: str) -> set:
    """Bodies of object `oid` in a compiled model: the subtrees of the body named oid and of every body named
    'oid/...'. A flexcomp 'oid/sheet' compiles to vertex bodies 'oid/sheet_<i>' that hang from the WORLD, not from
    oid's (often empty) body, so the subtree of oid alone misses a soft object entirely."""
    out = set()
    for b in range(1, m.nbody):
        n = m.body(b).name or ""
        if n == oid or n.startswith(oid + "/"):
            out.add(b)
    kids = {}
    for b in range(1, m.nbody):
        kids.setdefault(int(m.body_parentid[b]), []).append(b)
    st = list(out)
    while st:
        for c in kids.get(st.pop(), []):
            if c not in out:
                out.add(c)
                st.append(c)
    return out


def _flexes_of(m, oid: str) -> list:
    """Flex ids of object `oid` (flex name 'oid' or 'oid/...') that collide."""
    mj, _ = _mj()
    out = []
    for f in range(m.nflex):
        n = mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or ""
        if (n == oid or n.startswith(oid + "/")) and (int(m.flex_contype[f]) | int(m.flex_conaffinity[f])):
            out.append(f)
    return out


def _flex_verts(m, d, f):
    _, np = _mj()
    a = int(m.flex_vertadr[f])
    return np.asarray(d.flexvert_xpos)[a:a + int(m.flex_vertnum[f])]


def _flex_box(m, d, f):
    V = _flex_verts(m, d, f)
    r = float(m.flex_radius[f])
    return V.min(0) - r, V.max(0) + r


def _flex_ray_down(m, d, flexes, p):
    """Highest flex surface straight below p (mj_ray does not hit flexes, checked on MuJoCo 4.0.1): the triangles of
    every element (dim 2) or every tetrahedron face (dim 3) of `flexes`, interpolated at p's x, y, + the flex radius.
    -> z or None."""
    _, np = _mj()
    best = None
    for f in flexes:
        dim = int(m.flex_dim[f])
        if dim < 2:
            continue
        V = _flex_verts(m, d, f)
        a, n = int(m.flex_elemdataadr[f]), int(m.flex_elemnum[f])
        E = np.asarray(m.flex_elem)[a:a + n * (dim + 1)].reshape(n, dim + 1)
        T = E if dim == 2 else np.concatenate([E[:, [0, 1, 2]], E[:, [0, 1, 3]], E[:, [0, 2, 3]], E[:, [1, 2, 3]]])
        A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        w1 = ((B[:, 1] - C[:, 1]) * (p[0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (p[1] - C[:, 1])) / den
        w2 = ((C[:, 1] - A[:, 1]) * (p[0] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (p[1] - C[:, 1])) / den
        w3 = 1.0 - w1 - w2
        inside = ok & (w1 >= -1e-9) & (w2 >= -1e-9) & (w3 >= -1e-9)
        z = w1 * A[:, 2] + w2 * B[:, 2] + w3 * C[:, 2] + float(m.flex_radius[f])
        z = z[inside & (z < p[2])]
        if z.size:
            best = float(z.max()) if best is None else max(best, float(z.max()))
    return best


def _support_sweep():
    try:
        from . import support_sweep as SS
    except ImportError:
        spec_ = importlib.util.spec_from_file_location("_s3_support_sweep", Path(__file__).with_name("support_sweep.py"))
        SS = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(SS)
    return SS


def _object_bounds(m, d, oid: str):
    """World box of object `oid`'s colliders: geom boxes of the bodies whose name's first segment is oid (the rule of
    the former _checks.object_bounds) + its colliding flexes' vertex boxes (a soft object has no collider geom).
    -> (lo, hi) or None when it has no collider."""
    mj, np = _mj()
    SS = _support_sweep()
    mem = {b for b in range(1, m.nbody) if (m.body(b).name or "").split("/", 1)[0] == oid}
    boxes = [SS.gbox(m, d, g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in mem and SS.iscol(m, g)
             and m.geom_type[g] != mj.mjtGeom.mjGEOM_PLANE] + [_flex_box(m, d, f) for f in _flexes_of(m, oid)]
    if not boxes:
        return None
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def islands(scene_xml, margin: float = ISLAND_MARGIN_M, model=None) -> dict:
    """Which moving objects can touch each other at the start pose. Moving = an object with a degree of freedom
    (free body, joint, flex vertex). Two moving objects are linked when any collider box of one (geom bounding box in
    the world, a flex's vertex box) comes within `margin` of one of the other, or an equality joins them. Fixed
    objects and the room shell link nothing (they stay in every sub-scene). -> {"groups": [[ids]] sorted, "soft":
    [bool per group: holds a flex], "moving": [...], "fixed": [...]}. Start pose only: an object that travels into
    another island during the settle is caught by the whole-room settle that follows (whole_room), not here."""
    mj, np = _mj()
    m = model if model is not None else mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    obj = [_obj_of(m, b) for b in range(m.nbody)]
    moving = sorted({obj[b] for b in range(1, m.nbody) if m.body_dofnum[b] > 0})
    every = sorted({o for o in obj[1:] if o})
    boxes = {o: [] for o in moving}
    sgn = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in range(m.ngeom):
        o = obj[int(m.geom_bodyid[g])]
        if o not in boxes or not (m.geom_contype[g] | m.geom_conaffinity[g]) or int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_PLANE):
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        P = d.geom_xpos[g] + (c + sgn * h) @ d.geom_xmat[g].reshape(3, 3).T
        boxes[o].append((P.min(0), P.max(0)))
    soft = set()
    for f in range(m.nflex):
        o = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or "").split("/", 1)[0]
        V = np.asarray(d.flexvert_xpos)[int(m.flex_vertadr[f]):int(m.flex_vertadr[f]) + int(m.flex_vertnum[f])]
        r = float(m.flex_radius[f])
        boxes.setdefault(o, []).append((V.min(0) - r, V.max(0) + r))
        soft.add(o)
    arr = {o: (np.array([b[0] for b in v]), np.array([b[1] for b in v])) for o, v in boxes.items() if v}
    parent = {o: o for o in moving}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ids = [o for o in moving if o in arr]
    for i, a in enumerate(ids):
        la, ha = arr[a]
        for b in ids[i + 1:]:
            lb, hb = arr[b]
            near = np.all((la[:, None, :] - margin <= hb[None, :, :]) & (lb[None, :, :] - margin <= ha[:, None, :]), axis=2)
            if near.any():
                parent[find(a)] = find(b)
    for e in range(m.neq):
        if int(m.eq_type[e]) in (int(mj.mjtEq.mjEQ_CONNECT), int(mj.mjtEq.mjEQ_WELD)):
            a, b = obj[int(m.eq_obj1id[e])], obj[int(m.eq_obj2id[e])]
            if a in parent and b in parent:
                parent[find(a)] = find(b)
    groups = {}
    for o in moving:
        groups.setdefault(find(o), []).append(o)
    groups = sorted(sorted(g) for g in groups.values())
    return {"groups": groups, "soft": [any(o in soft for o in g) for g in groups], "moving": moving,
            "fixed": [o for o in every if o not in moving], "margin_m": margin}


_EQ_REFS = ("body1", "body2", "site1", "site2", "joint1", "joint2", "tendon1", "tendon2", "flex")


def _sub_spec(scene_xml, drop):
    """MjSpec of _sub_xml (below)."""
    mj, _ = _mj()
    txt = _sub_xml(scene_xml, drop)
    return _sub_spec_by_delete(scene_xml, set(drop)) if txt is None else mj.MjSpec.from_string(txt)


def _sub_xml(scene_xml, drop):
    """The scene without the objects in `drop` (MjSpec in memory; the scene file is not written): their bodies,
    flexes, mesh assets and every equality / contact exclude that names one of them; keyframes removed.
    Cut on the XML before parsing (deleting the thousands of flexcomp vertex bodies of a room one by one
    from an MjSpec takes minutes per sub-scene; on the XML a flexcomp is one element). File paths are made absolute
    (the spec is parsed from a string). A scene with <include> takes the MjSpec path (_sub_spec_by_delete)."""
    import xml.etree.ElementTree as ET
    mj, _ = _mj()
    drop = set(drop)
    top = lambda n: (n or "").split("/", 1)[0]
    p = Path(scene_xml).resolve()
    root = ET.parse(p).getroot()
    if root.find(".//include") is not None:
        return None                                   # -> _sub_spec_by_delete
    comp = root.find("compiler")
    dirs = {}
    for k in ("assetdir", "meshdir", "texturedir"):
        v = comp.get(k) if comp is not None else None
        dirs[k] = (p.parent / v) if v else None
        if comp is not None and v is not None:
            del comp.attrib[k]
    for el in root.iter():
        for a, v in list(el.attrib.items()):
            if a.startswith("file") and v and not Path(v).is_absolute():
                d = dirs["meshdir"] if el.tag in ("mesh", "hfield", "skin") else dirs["texturedir"] if el.tag == "texture" else None
                el.set(a, str((d or dirs["assetdir"] or p.parent) / v))
    parent = {c: e for e in root.iter() for c in e}
    for e in list(root.iter("keyframe")):
        parent[e].remove(e)
    for sec, refs in (("equality", _EQ_REFS), ("contact", ("body1", "body2"))):
        for blk in root.findall(sec):
            for e in list(blk):
                if (sec == "equality" or e.tag == "exclude") and any(top(e.get(r)) in drop for r in refs if e.get(r)):
                    blk.remove(e)
    for tag in ("flexcomp", "flex"):
        for e in list(root.iter(tag)):
            if top(e.get("name")) in drop and e in parent:
                parent[e].remove(e)
    wb = root.find("worldbody")
    for e in list(wb) if wb is not None else []:
        if e.tag == "body" and top(e.get("name")) in drop:
            wb.remove(e)
    for blk in root.findall("asset"):
        for e in list(blk):
            if e.tag == "mesh" and top(e.get("name")) in drop:
                blk.remove(e)
    return ET.tostring(root, encoding="unicode")


def _sub_spec_by_delete(scene_xml, drop):
    """_sub_spec on the MjSpec (slow for many bodies; used for a scene with <include>)."""
    mj, _ = _mj()
    drop = set(drop)
    top = lambda n: (n or "").split("/", 1)[0]
    s = mj.MjSpec.from_file(str(scene_xml))
    for k in list(s.keys):
        s.delete(k)
    for e in list(s.equalities):
        if top(e.name1) in drop or top(e.name2) in drop:
            s.delete(e)
    for e in list(s.excludes):
        if top(e.bodyname1) in drop or top(e.bodyname2) in drop:
            s.delete(e)
    for f in list(s.flexes):
        if top(f.name) in drop:
            s.delete(f)
    for b in list(s.worldbody.bodies):
        if top(b.name) in drop:
            s.delete(b)
    for me in list(s.meshes):
        if top(me.name) in drop:
            s.delete(me)
    return s


def _layout(m):
    """[(body name, joint index inside the body, qpos address, qpos width, dof address, dof width)] of every joint:
    the key (body name, index) is the same in the whole scene and in a sub-scene."""
    mj, _ = _mj()
    wq = {int(mj.mjtJoint.mjJNT_FREE): (7, 6), int(mj.mjtJoint.mjJNT_BALL): (4, 3)}
    out = []
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        q, v = wq.get(int(m.jnt_type[j]), (1, 1))
        out.append((m.body(b).name, j - int(m.body_jntadr[b]), int(m.jnt_qposadr[j]), q, int(m.jnt_dofadr[j]), v))
    return out


def _island_job(job: dict) -> dict:
    """One sub-scene settle in its own process (called through the process pool of _settle_islands; plain data in,
    plain data out). job = {"scene", "drop", "seconds", "tail_s", "deadline", "every_s", "tag", "log_file"}."""
    mj, np = _mj()
    m = _sub_spec(job["scene"], job["drop"]).compile()
    d = mj.MjData(m)
    mj.mj_forward(m, d)

    def log(msg):
        if job.get("log_file"):
            with open(job["log_file"], "a") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")

    log(f"settle {job['tag']}: start, {m.nv} degrees of freedom, {int(m.nflexvert)} flex vertices")
    clr = _soft_start_clear(m, d)                        # no soft vertex starts inside a rigid collider
    log(f"settle {job['tag']}: soft start clear: {clr['vertices_moved']} vertices moved (max {clr['max_push_m']} m), {clr['left_inside']} left inside")
    res, extra = _settle(m, d, job["seconds"], job["tail_s"], deadline=job.get("deadline"), log=log, tag=job["tag"], every_s=job.get("every_s"))
    res["soft_start"] = clr
    log(f"settle {job['tag']}: end {res['verdict']}, sim {res['sim_done_s']} s in {res['wall_s']} s")
    return {"tag": job["tag"], "res": res, "layout": _layout(m), "qpos": d.qpos.copy(), "qvel": d.qvel.copy(),
            "track": None if extra["track"] is None else np.array(extra["track"], np.float32)}


def _pool(workers):
    """Process pool for sub-scene work, or None when this module was loaded by file path (its functions then cannot
    be sent to a child process) -> the caller runs the jobs one after another in this process."""
    if workers <= 1 or __name__ != "harness.skills.s3_mujoco_behaviour.api":
        return None
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def _run_jobs(fn, jobs, workers, deadline=None, log=None, grace_s: float = 60.0, beat=None, errors=None):
    """jobs through the pool -> results in job order; None for a job that did not come back by deadline + grace_s
    (its process is terminated by pid: nothing is left running). Every job also checks the deadline itself.
    beat = callable() run every PROGRESS_S while waiting (the caller's progress lines). errors = a dict the caller
    passes to learn WHY a job is None: {job index: "ExceptionType: message"} for a job that raised (in the pool or,
    without a pool, in this process - a raising job never stops the other jobs or the caller)."""
    ex = _pool(min(workers, len(jobs)))
    if ex is None:
        out = []
        for i, j in enumerate(jobs):
            try:
                out.append(fn(j))
            except Exception as e:  # noqa: BLE001 - recorded by the caller as a failed job
                out.append(None)
                if errors is not None:
                    errors[i] = f"{type(e).__name__}: {str(e)[:300]}"
                if log is not None:
                    log(f"sub-scene job {i + 1} / {len(jobs)} failed: {type(e).__name__} {str(e)[:200]}")
        return out
    from concurrent.futures import wait
    out = [None] * len(jobs)
    try:
        futs = [ex.submit(fn, j) for j in jobs]
        pending = set(futs)
        while pending:
            left = None if deadline is None else deadline + grace_s - time.time()
            if left is not None and left <= 0:
                break
            _, pending = wait(pending, timeout=PROGRESS_S if left is None else min(PROGRESS_S, left))
            if pending and beat is not None:
                beat()
        for i, f in enumerate(futs):
            if not f.done():
                if log is not None:
                    log(f"sub-scene job {i + 1} / {len(jobs)} did not return inside the time budget: stopped")
                continue
            try:
                out[i] = f.result()
            except Exception as e:  # noqa: BLE001 - a crashed child is recorded by the caller as a failed job
                if errors is not None:
                    errors[i] = f"{type(e).__name__}: {str(e)[:300]}"
                if log is not None:
                    log(f"sub-scene job {i + 1} / {len(jobs)} failed: {type(e).__name__} {str(e)[:200]}")
    finally:
        procs = list(getattr(ex, "_processes", {}).values())
        ex.shutdown(wait=False, cancel_futures=True)
        if any(o is None for o in out):
            for p in procs:
                if p.is_alive():
                    p.terminate()
    return out


def _settle_room(scene_xml, m, seconds, room_s, workers, deadline, log, every_s, work_dir):
    """The settle of whole_room. With workers > 1 and at least two sub-scenes: every island that holds a soft object
    settles alone and all rigid islands settle together, each `seconds` in its own process (fixed objects and the
    shell are in every sub-scene); their end states are put together and the WHOLE room then runs room_s more - the
    verdict (rest speed, drift from the first start pose) comes from that whole-room run only (a partial
    test never replaces the room verdict). Otherwise: one whole-room settle of `seconds`, as before.
    -> (rest() result + "plan", {"qpos", "track"})."""
    mj, np = _mj()
    say = log or (lambda s: None)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    plan = {"mode": "whole room", "seconds": seconds}
    subs = []
    if workers > 1 and room_s and room_s > 0:
        isl = islands(scene_xml, model=m)
        soft = [g for g, sft in zip(isl["groups"], isl["soft"]) if sft]
        rigid = sorted(o for g, sft in zip(isl["groups"], isl["soft"]) if not sft for o in g)
        subs = soft + ([rigid] if rigid else [])
        plan["islands"] = {"groups": isl["groups"], "soft": isl["soft"], "margin_m": isl["margin_m"], "sub_scenes": subs}
    if len(subs) < 2:
        say(f"settle: whole room {seconds:g} s in one piece ({m.nv} degrees of freedom, {int(m.nflexvert)} flex vertices)")
        clr = _soft_start_clear(m, d)                    # no soft vertex starts inside a rigid collider
        r, x = _settle(m, d, seconds, deadline=deadline, log=log, tag="whole room", every_s=every_s)
        plan["soft_start"] = clr
        r["plan"] = plan
        return r, {"qpos": d.qpos.copy(), "track": x["track"]}
    plan.update(mode="islands then whole room", island_s=seconds, room_s=room_s)
    ref = {m.body(b).name: d.xpos[b].copy() for b in _free_bodies(mj, m)}
    refq = {m.body(b).name: d.xquat[b].copy() for b in _free_bodies(mj, m)}
    moving = set(o for g in subs for o in g)
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    jobs = [{"scene": str(scene_xml), "drop": sorted(moving - set(g)), "seconds": seconds, "tail_s": REST_TAIL_S, "deadline": deadline,
             "every_s": every_s, "tag": f"island {i + 1} / {len(subs)} ({', '.join(g[:4])}{' ...' if len(g) > 4 else ''})",
             "log_file": str(Path(work_dir) / f"island_{i + 1}.log")} for i, g in enumerate(subs)]
    say(f"settle: {len(subs)} sub-scenes x {seconds:g} s in {min(workers, len(subs))} processes (progress: {work_dir}/island_*.log), then the whole room {room_s:g} s")
    t0 = time.time()
    seen = {}

    def beat():                                          # the newest progress line of every island file -> the run log
        for j in jobs:
            f = Path(j["log_file"])
            line = f.read_text().splitlines()[-1][9:] if f.is_file() and f.stat().st_size else None
            if line and seen.get(j["tag"]) != line:
                seen[j["tag"]] = line
                say("  " + line)

    outs = _run_jobs(_island_job, jobs, workers, deadline, log, beat=beat)
    plan["island_results"] = [{"objects": g, "verdict": (o or {}).get("res", {}).get("verdict", "no result"),
                               "wall_s": (o or {}).get("res", {}).get("wall_s"), "rtf": (o or {}).get("res", {}).get("rtf"),
                               "nv": (o or {}).get("res", {}).get("nv"), "nflexvert": (o or {}).get("res", {}).get("nflexvert"),
                               "max_speed_last_1s_mps": (o or {}).get("res", {}).get("max_speed_last_1s_mps"),
                               "soft_start": (o or {}).get("res", {}).get("soft_start")} for g, o in zip(subs, outs)]
    plan["islands_wall_s"] = round(time.time() - t0, 1)
    for row in plan["island_results"]:
        say(f"  island {row['objects'][:3]}: {row['verdict']}, {row['wall_s']} s wall, real-time factor {row['rtf']}")
    bad = [row for row in plan["island_results"] if row["verdict"] in ("over budget", "diverged", "no result")]
    lay = {(n, k): (qa, qw, va, vw) for n, k, qa, qw, va, vw in _layout(m)}
    T = max([len(o["track"]) for o in outs if o and o["track"] is not None] or [0])
    track = np.repeat(d.qpos[None, :].astype(np.float32), T, axis=0) if T else None
    for o in outs:
        if o is None:
            continue
        for n, k, qa, qw, va, vw in o["layout"]:
            QA, QW, VA, VW = lay[(n, k)]
            d.qpos[QA:QA + QW] = o["qpos"][qa:qa + qw]
            d.qvel[VA:VA + VW] = o["qvel"][va:va + vw]
            if track is not None and o["track"] is not None:
                t = o["track"]
                track[:len(t), QA:QA + QW] = t[:, qa:qa + qw]
                track[len(t):, QA:QA + QW] = t[-1, qa:qa + qw]
    if bad:
        over = any(row["verdict"] != "diverged" for row in bad)
        finite = not any(row["verdict"] == "diverged" for row in bad)
        r = {"test": "rest", "seconds": seconds, "finite": finite, "max_speed_last_1s_mps": None, "at_rest": False, "objects": {},
             "verdict": "diverged" if not finite else "over budget", "over_budget": over, "sim_done_s": None,
             "wall_s": plan["islands_wall_s"], "rtf": None, "nv": int(m.nv), "nflexvert": int(m.nflexvert), "ncon_end": None, "plan": plan}
        say(f"settle: FAIL ({r['verdict']}) in {len(bad)} sub-scene(s); the whole-room settle was not run")
        return r, {"qpos": d.qpos.copy() if finite else None, "track": track if finite else None}
    mj.mj_forward(m, d)
    r, x = _settle(m, d, room_s, min(REST_TAIL_S, room_s), ref_pos=ref, deadline=deadline, log=log, tag="whole room", every_s=every_s,
                   skip_s=min(REST_MERGE_SKIP_S, 0.5 * room_s), ref_quat=refq)
    plan["room_wall_s"], plan["room_rtf"] = r["wall_s"], r["rtf"]       # r["rtf"] stays the whole-room real-time factor
    r["seconds"] = seconds + room_s
    r["sim_done_s"] = round(seconds + (r["sim_done_s"] or 0.0), 4)       # every object: island settle + whole-room settle
    r["wall_s"] = round(plan["islands_wall_s"] + r["wall_s"], 2)
    r["plan"] = plan
    if track is not None and x["track"] is not None:
        track = np.concatenate([track, np.array(x["track"][1:], np.float32)]) if len(x["track"]) > 1 else track
    return r, {"qpos": d.qpos.copy(), "track": track}


# ───────────────────────────── pre-settle placement resolution ─────────────────────────────
PLACE_MIN_M = 0.02        # = S2 CLEAR_MAX_M (the clearance rule): a closed overlap up to 2 cm is the writer's (moving leaves
                          # trimmed) or a recorded fact; a rigid overlap this deep or deeper between two objects is resolved here
PLACE_TOL_M = 0.02        # = S2 DIM_TOL_M: part bounds vs measured box
PLACE_TOL_FRAC = 0.10     # [arbitrary] + this x the object's largest horizontal measured side: how far a body
                          # may be moved from its measured place (a box measured from a phone scan is not exact to the cm)
PLACE_SHELL_M = 0.10      # = S1 RES_SHELL_M: points within 10 cm of a wall plane are shell -> a wall overlap gets 10 cm more
PLACE_GAP_M = 0.002       # [arbitrary] a resolved pair ends this far apart
PLACE_NEW_M = 0.003       # [arbitrary] a move may not make the moved body's overlap with any third object deeper than before + this
PLACE_ROUNDS = 6          # [arbitrary] resolution rounds (a move can open the next pair)
PLACE_FLAT = 0.5          # [arbitrary] a pair whose separating direction is less than this horizontal is a stack (one on the
                          # other): not moved here (moves are horizontal: furniture stands on the floor), recorded
PLACEMENT_FILE = "placement.json"   # <room>/evidence/tests/_room/: cumulative moves; reader s2 api.apply_placement


def _place_tol(size, shell: bool) -> float:
    s = [float(x) for x in (size or [0, 0, 0])]
    return PLACE_TOL_M + PLACE_TOL_FRAC * max(s[0], s[1]) + (PLACE_SHELL_M if shell else 0.0)


ENV_HINGE_DEG = 30.0      # [arbitrary] a door opened 30 deg is open for a task
ENV_SLIDE_M = 0.10        # = the same line for a drawer: 10 cm (a joint whose range is smaller is swept over its range)
ENV_SAMPLES = 7           # [arbitrary] poses from closed to the use amount (0, 5, ... 30 deg / 0, 1.7, ... 10 cm)
ENV_HIT_M = PLACE_GAP_M   # a swept collider deeper than its closed-pose depth + this in another object's collider = a hit
ENV_ITER = 4              # [arbitrary] sweeps of one joint per mover (the hit point moves as the part turns)


def _envelope_resolve(m, d, G, gtop, roots, size, moves, facts, shift, overlaps, carried, soft_of, gdist) -> dict:
    """The operating envelope (a door / drawer can be clear when CLOSED and still have a wall or a neighbour in the way
    when it opens). Every
    limited hinge / slide with colliders on its moving subtree is swept from its built (closed) value towards the farther
    end of its range by the use amount (ENV_HINGE_DEG / ENV_SLIDE_M, or its range if smaller), with MuJoCo's contact
    filter; flex left out (a cloth gives way), the object's own colliders and what it carries left out. A hit = a moving
    collider deeper than at the closed pose + ENV_HIT_M in a wall piece or another object. It is resolved with the
    closed-pose rules of resolve_placement: ONE object moves horizontally (the host away from the blocker, or the
    blocker away from the host; the smaller share of its tolerance first), within its cumulative _place_tol (+ shell
    when the blocker is a wall), carried items along, refused when any closed-pose overlap of the mover gets deeper by
    > PLACE_NEW_M or a joint that was clear gets blocked. Nothing feasible = a fact {"envelope", "a", "b", "not_moved"}
    (a reported defect with its blocker, never silent). Called inside resolve_placement after the closed-pose rounds;
    moves / facts are that call's (reader: place_and_rebuild -> placement.json, S2 apply_placement). 0 model calls."""
    mj, np = _mj()
    t0 = time.time()
    HINGE, SLIDE = int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)
    fb = _flex_bodies(m)
    Ga = np.asarray(G, int)
    gi = {g: k for k, g in enumerate(G)}
    ct, ca = m.geom_contype, m.geom_conaffinity
    pinned = soft_of.get("_pinned_to_world", set())
    ft = np.zeros(6)
    kids = {}
    for b in range(1, m.nbody):
        kids.setdefault(int(m.body_parentid[b]), []).append(b)

    def subtree(b):
        out, st = {b}, [b]
        while st:
            for c in kids.get(st.pop(), []):
                out.add(c)
                st.append(c)
        return out

    def boxes():
        R = d.geom_xmat[Ga].reshape(-1, 3, 3)
        c = d.geom_xpos[Ga] + np.einsum("nij,nj->ni", R, m.geom_aabb[Ga, :3])
        e = np.einsum("nij,nj->ni", np.abs(R), m.geom_aabb[Ga, 3:])
        return c - e, c + e

    gname = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
    joints = []
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        if t not in (HINGE, SLIDE) or not m.jnt_limited[j] or int(m.jnt_bodyid[j]) in fb:
            continue
        mov = subtree(int(m.jnt_bodyid[j]))
        mg = [g for g in G if int(m.geom_bodyid[g]) in mov]
        if not mg:
            continue
        lo, hi = (float(x) for x in m.jnt_range[j])
        a = int(m.jnt_qposadr[j])
        closed = min(max(float(m.qpos0[a]), lo), hi)
        far = hi if abs(hi - closed) >= abs(lo - closed) else lo
        amt = min(math.radians(ENV_HINGE_DEG) if t == HINGE else ENV_SLIDE_M, abs(far - closed))
        if amt < 1e-6:
            continue
        joints.append({"j": j, "name": m.joint(j).name, "a": a, "closed": closed, "dir": 1.0 if far >= closed else -1.0,
                       "amt": amt, "mov": mov, "geoms": mg, "host": gtop[mg[0]], "hinge": t == HINGE})

    def pose(J, s_):
        d.qpos[J["a"]] = J["closed"] + J["dir"] * J["amt"] * s_
        mj.mj_kinematics(m, d)

    def sweep(J):
        """-> the deepest hit {"pen", "s", "gm", "go", "other"} of joint J over its use sweep, or None."""
        skip = {J["host"]} | set(carried(J["host"]))
        base, res = {}, None
        for k in range(ENV_SAMPLES):
            s_ = k / (ENV_SAMPLES - 1)
            pose(J, s_)
            lo, hi = boxes()
            for gm in J["geoms"]:
                i = gi[gm]
                for jj in np.nonzero(np.all((lo[i] - 1e-3 <= hi) & (lo - 1e-3 <= hi[i]), axis=1))[0]:
                    go = G[int(jj)]
                    if int(m.geom_bodyid[go]) in J["mov"] or gtop[go] in skip or not ((ct[gm] & ca[go]) or (ct[go] & ca[gm])):
                        continue
                    pen = -mj.mj_geomDistance(m, d, gm, go, 0.01, ft)
                    if k == 0:
                        base[(gm, go)] = max(pen, 0.0)
                    elif pen > base.get((gm, go), 0.0) + ENV_HIT_M and (res is None or pen > res["pen"]):
                        o = gtop[go]
                        res = {"pen": float(pen), "s": s_, "gm": gm, "go": go, "other": o if o != "world" else "world:" + gname(go)}
        d.qpos[J["a"]] = J["closed"]
        mj.mj_forward(m, d)
        return res

    def at_of(J, s_):
        v = J["amt"] * s_
        return f"{math.degrees(v):.1f} deg" if J["hinge"] else f"{100 * v:.1f} cm"

    def pen_at(J, h):
        pose(J, h["s"])
        p_ = -mj.mj_geomDistance(m, d, h["gm"], h["go"], 0.01, ft)
        w_ = ft.copy()
        d.qpos[J["a"]] = J["closed"]
        mj.mj_forward(m, d)
        return p_, w_

    def away(J, h, mover):
        """horizontal unit vector that moves `mover` out of the hit (witness direction, sign tested; centre line if the
        witness is near vertical, as the closed-pose rule)."""
        p0, w_ = pen_at(J, h)
        v = np.asarray(w_[3:] - w_[:3], float)
        if float(np.hypot(v[0], v[1])) < PLACE_FLAT * max(float(np.linalg.norm(v)), 1e-9):
            pose(J, h["s"])
            v = np.asarray(d.geom_xpos[h["go"]] - d.geom_xpos[h["gm"]], float)
            d.qpos[J["a"]] = J["closed"]
            mj.mj_forward(m, d)
        hv = float(np.hypot(v[0], v[1]))
        if hv < 1e-9:
            return None
        u = np.array([v[0], v[1], 0.0]) / hv
        shift(mover, u * 1e-3)
        p1, _ = pen_at(J, h)
        shift(mover, -u * 1e-3)
        return u if p1 < p0 else -u

    status0 = {J["name"]: sweep(J) for J in joints}
    resolved, refused_rows = [], []
    for J in joints:
        h = status0[J["name"]]
        if h is None:
            continue
        h = sweep(J)                                   # an earlier move may have cleared or changed it
        if h is None:
            resolved.append(J["name"])
            continue
        host, oth = J["host"], h["other"]
        first = dict(h)
        cands, why = [], []
        for mover in (host, oth):
            if mover not in roots or mover.startswith("world"):
                why.append(f"{mover}: shell / not a placed object (never moved)")
            elif mover in pinned:
                why.append(f"{mover}: has soft vertices pinned to the world")
            else:
                tol = _place_tol(size.get(mover), oth.startswith("world"))
                used = float(np.linalg.norm(np.asarray(moves.get(mover, [0.0, 0.0, 0.0]), float)))
                cands.append(((used + h["pen"]) / tol, mover, tol))
        ok = None
        for _, mover, tol in sorted(cands):
            clear_before = [K for K in joints if K is not J and sweep(K) is None]
            pre = {k: v[0] for k, v in overlaps(mover).items()}
            tot = np.zeros(3)
            fail = None
            for _it in range(ENV_ITER):
                hh = sweep(J)
                if hh is None:
                    break
                if mover != host and hh["other"] != mover:
                    fail = f"{mover}: after its move {J['name']} meets {hh['other']} ({hh['pen']:.3f} m at {at_of(J, hh['s'])})"
                    break
                u = away(J, hh, mover)
                if u is None:
                    fail = f"{mover}: no horizontal way out of {hh['other']}"
                    break
                dv = u * (hh["pen"] + PLACE_GAP_M)
                if float(np.linalg.norm(np.asarray(moves.get(mover, [0.0, 0.0, 0.0]), float) + tot + dv)) > tol + 1e-9:
                    fail = f"{mover}: move {np.linalg.norm(np.asarray(moves.get(mover, [0.0, 0.0, 0.0]), float) + tot + dv):.3f} m > its tolerance {tol:.3f} m"
                    break
                shift(mover, dv)
                tot += dv
            else:
                if sweep(J) is not None:
                    fail = f"{mover}: still blocked after {ENV_ITER} moves"
            extra = []
            if fail is None:
                worse = {k: v for k, v in overlaps(mover).items() if v[0] > pre.get(k, 0.0) + PLACE_NEW_M}
                # the closed-pose cascade rule (one level): a third object the mover now overlaps deeper moves out of it
                for k, (dep3, g1, g2, w3) in sorted(worse.items(), key=lambda kv: -kv[1][0]):
                    c3 = k[0] if k[1] == mover else k[1]
                    if c3 not in roots or c3 in (host, oth) or c3 in pinned:
                        continue
                    v3 = np.asarray(w3[3:] - w3[:3], float)
                    if float(np.hypot(v3[0], v3[1])) < 1e-9:
                        continue
                    u3 = np.array([v3[0], v3[1], 0.0]) / float(np.hypot(v3[0], v3[1]))
                    d3 = gdist(g1, g2)
                    shift(c3, u3 * 1e-3)
                    s3_ = 1.0 if gdist(g1, g2) < d3 else -1.0
                    shift(c3, -u3 * 1e-3)
                    dv3 = s3_ * u3 * (d3 - pre.get(k, 0.0) + PLACE_GAP_M)
                    if float(np.linalg.norm(np.asarray(moves.get(c3, [0.0, 0.0, 0.0]), float) + dv3)) > _place_tol(size.get(c3), False) + 1e-9:
                        continue
                    pre3 = {kk: vv[0] for kk, vv in overlaps(c3).items()}
                    shift(c3, dv3)
                    if any(vv[0] > pre3.get(kk, 0.0) + PLACE_NEW_M for kk, vv in overlaps(c3).items() if mover not in kk):
                        shift(c3, -dv3)
                        continue
                    extra.append((c3, dv3))
                worse = {k: v[0] for k, v in overlaps(mover).items() if v[0] > pre.get(k, 0.0) + PLACE_NEW_M}
                broke = [K["name"] for K in clear_before if sweep(K) is not None]
                if worse or broke or sweep(J) is not None:
                    fail = f"{mover}: refused - " + "; ".join([f"{'|'.join(k)} -> {v:.3f} m" for k, v in list(worse.items())[:3]]
                                                              + [f"blocks {n}" for n in broke[:3]] + (["still blocked"] if not (worse or broke) else []))
            if fail is not None:
                for c3, dv3 in reversed(extra):
                    shift(c3, -dv3)
                shift(mover, -tot)
                why.append(fail)
                continue
            ok = (mover, tot, extra)
            break
        row = {"envelope": J["name"], "a": host, "b": oth, "depth_m": round(first["pen"], 4), "at": at_of(J, first["s"]),
               "geoms": [gname(first["gm"]), gname(first["go"])]}
        if ok is None:
            row["not_moved"] = why
            refused_rows.append(row)
        else:
            mover, tot, extra = ok
            for o_, dv_ in [(mover, tot)] + extra:
                for o2 in [o_] + carried(o_):
                    moves[o2] = [round(float(x), 5) for x in np.asarray(moves.get(o2, [0.0, 0.0, 0.0]), float) + dv_]
            row.update(moved=mover, move_m=[round(float(x), 4) for x in tot], carried=carried(mover),
                       also_moved={o_: [round(float(x), 4) for x in dv_] for o_, dv_ in extra})
            resolved.append(J["name"])
        facts.append(row)
    final = {J["name"]: sweep(J) for J in joints}
    blocked = [{"joint": n, "object": next(J["host"] for J in joints if J["name"] == n), "blocker": h["other"],
                "depth_m": round(h["pen"], 4), "at": at_of(next(J for J in joints if J["name"] == n), h["s"]),
                "geoms": [gname(h["gm"]), gname(h["go"])]} for n, h in final.items() if h is not None]
    return {"joints": len(joints), "blocked_before": sorted(n for n, h in status0.items() if h is not None),
            "resolved": sorted(n for n in resolved if final.get(n) is None), "blocked": blocked,
            "rule": f"sweep {ENV_HINGE_DEG} deg / {ENV_SLIDE_M} m (or the range) in {ENV_SAMPLES} poses; hit > closed depth + {ENV_HIT_M} m; "
                    f"closed-pose move rules (tolerance, no third overlap deeper by > {PLACE_NEW_M} m, no clear joint blocked)",
            "wall_s": round(time.time() - t0, 2)}


def resolve_placement(scene_xml, objects: list, relations: list | None = None, flagged=None) -> dict:
    """Pre-settle placement resolution (e.g. a nightstand 11 cm inside a bed frame pushes the mattress and the
    blanket away in the settle); overlaps are measured by mj_geomDistance with witness points. Rigid colliders of
    two different objects (the shell = 'world' too) overlapping >= PLACE_MIN_M are separated by moving ONE of the two
    objects (its top body: a fixed body's position or a free body's root) along the minimum translation of the deepest
    collider pair (MuJoCo's penetration witness vector), by depth + PLACE_GAP_M. Of the two, the one whose move is the
    smaller share of its own tolerance (_place_tol: measured-box tolerance; + shell resolution when the partner is a
    wall) moves; the shell never moves; a body never moves down; a move is refused when it exceeds the object's
    tolerance (cumulative) or makes its overlap with any third object deeper (PLACE_NEW_M) - then the other one is
    tried; nothing feasible = a fact "not moved" with the reasons. Shapes are never changed (only positions; soft parts
    of a moved object move with it, and so does what it carries: relations "supports" host -> item (not rejected by a
    test), transitively - the bed frame moved takes its mattress, blanket and pillow along). objects = state rows
    {"id", "size", "pose"}; relations = state rows {"type", "host", "item", "status"}.
    -> {"moves": {id: [dx, dy, dz]}, "facts": [{"a", "b", "depth_m", "moved", "move_m", "depth_after_m", "geoms"} |
        {"a", "b", "depth_m", "not_moved": reasons}], "rounds", "pairs_before", "pairs_after"}. 0 model calls.
    flagged = object ids the structure test found placed wrong (structure.json routes "placement"): a
    pair with one of them is resolved from SV_START_OVERLAP_M deep instead of PLACE_MIN_M (the closed-pose clearance
    the writer allows elsewhere is what pushed it in the settle)."""
    mj, np = _mj()
    flagged = set(flagged or ())
    thr = lambda a, b: SV_START_OVERLAP_M if (a in flagged or b in flagged) else PLACE_MIN_M
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    size = {o["id"]: o.get("size") for o in objects}
    fb = _flex_bodies(m)
    G = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)
         and int(m.geom_bodyid[g]) not in fb]
    gtop = {g: _top(m, int(m.geom_bodyid[g])) for g in G}
    roots = {}                                           # object id -> top body id
    for b in range(1, m.nbody):
        if int(m.body_parentid[b]) == 0 and (m.body(b).name or "") in size:
            roots[m.body(b).name] = b
    # soft parts drawn at world level (flexcomp outside the object's body) move with their object: their vertex / node bodies
    soft_of = {}
    for f in range(m.nflex):
        oid = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or "").split("/", 1)[0]
        a0, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
        na, nn = int(m.flex_nodeadr[f]), int(m.flex_nodenum[f])
        bs = {int(b) for b in (m.flex_nodebodyid[na:na + nn] if int(m.flex_interp[f]) and nn else m.flex_vertbodyid[a0:a0 + n])}
        soft_of.setdefault(oid, set()).update(b for b in bs if b > 0 and int(m.body_parentid[b]) == 0)
        if 0 in bs:
            soft_of.setdefault("_pinned_to_world", set()).add(oid)
    carry = {}
    for r_ in relations or []:
        if r_.get("type") == "supports" and r_.get("status") != "rejected_by_test":
            carry.setdefault(r_["host"], set()).add(r_["item"])

    def carried(oid):
        out_, st_ = set(), [oid]
        while st_:
            for it in carry.get(st_.pop(), ()):
                if it not in out_ and it != oid:
                    out_.add(it)
                    st_.append(it)
        return sorted(out_)
    ft = np.zeros(6)

    def aabbs():
        lo, hi = np.zeros((len(G), 3)), np.zeros((len(G), 3))
        for k, g in enumerate(G):
            R = d.geom_xmat[g].reshape(3, 3)
            c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
            e = np.abs(R) @ m.geom_aabb[g, 3:]
            lo[k], hi[k] = c - e, c + e
        return lo, hi

    def overlaps(only=None):
        """{(a, b) sorted: (depth, ga, gb, v)} deepest collider pair per object pair; v = translation that moves b out of a."""
        lo, hi = aabbs()
        idx = range(len(G)) if only is None else [k for k, g in enumerate(G) if gtop[g] == only]
        out = {}
        for i in idx:
            ov = np.nonzero(np.all((lo[i] - 1e-3 <= hi) & (lo - 1e-3 <= hi[i]), axis=1))[0]
            for j in ov:
                ga, gb = G[i], G[int(j)]
                ta, tb = gtop[ga], gtop[gb]
                if ta == tb or (only is None and int(j) <= i):
                    continue
                dist = mj.mj_geomDistance(m, d, ga, gb, 0.01, ft)
                if dist >= -1e-4:
                    continue
                if (ta, tb) != tuple(sorted((ta, tb))):
                    ga, gb, ta, tb = gb, ga, tb, ta
                    mj.mj_geomDistance(m, d, ga, gb, 0.01, ft)
                k = (ta, tb)
                if "world" in k:                         # each shell collider (wall piece) is its own partner
                    k = tuple(x if x != "world" else "world:" + (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gb if tb == "world" else ga) or "?") for x in k)
                if k not in out or -dist > out[k][0]:
                    out[k] = (-dist, ga, gb, ft.copy())
        return out

    def shift(oid, dv, with_carried=True):
        for o_ in [oid] + (carried(oid) if with_carried else []):
            b = roots.get(o_)
            if b is not None:
                jt = [j for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b]))]
                if jt and int(m.jnt_type[jt[0]]) == int(mj.mjtJoint.mjJNT_FREE):
                    a = int(m.jnt_qposadr[jt[0]])
                    d.qpos[a:a + 3] += dv
                    m.qpos0[a:a + 3] += dv
                else:
                    m.body_pos[b] += dv
            for sb in soft_of.get(o_, ()):
                m.body_pos[sb] += dv
        mj.mj_forward(m, d)

    def gdist(ga, gb):
        return -mj.mj_geomDistance(m, d, ga, gb, 0.01, ft)

    moves, facts, done_pairs = {}, [], set()
    # a REFUSED pair (its move made a third overlap deeper) is tried again after any other move of this call (the
    # third object may have moved since);
    # refused = {pair: (fact, tick of the refusal)}, tick = number of accepted moves so far
    refused, tick = {}, [0]
    before = overlaps()
    pairs_before = {f"{a}|{b}": round(v[0], 4) for (a, b), v in before.items() if v[0] >= 0.005}
    rounds = 0
    for r in range(PLACE_ROUNDS):
        cur = overlaps()
        todo = sorted(((k, v) for k, v in cur.items() if v[0] >= thr(*k) and k not in done_pairs
                       and not (k in refused and refused[k][1] == tick[0])), key=lambda kv: -kv[1][0])
        if not todo:
            break
        rounds = r + 1
        changed = False
        for (a, b), (depth, ga, gb, w) in todo:
            if (a, b) in done_pairs:
                continue
            depth = gdist(ga, gb)
            if depth < thr(a, b):
                continue
            vec = np.asarray(w[3:] - w[:3], float)
            nv = float(np.linalg.norm(vec))
            if nv < 1e-9:
                facts.append({"a": a, "b": b, "depth_m": round(depth, 4), "not_moved": ["no separating direction from the witness points"]})
                done_pairs.add((a, b))
                continue
            u = vec / nv
            if float(np.hypot(u[0], u[1])) < PLACE_FLAT:
                # the thinnest way out is vertical (two worktops at one height): furniture moves horizontally - along the
                # line between the two colliders' centres, by the distance that clears them (5 mm steps, measured)
                cc = np.asarray(d.geom_xpos[gb] - d.geom_xpos[ga], float)
                h = float(np.hypot(cc[0], cc[1]))
                mover = b if b in roots else a
                if h < 1e-6 or mover not in roots:
                    facts.append({"a": a, "b": b, "depth_m": round(depth, 4), "geoms": [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, ga), mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gb)],
                                  "not_moved": ["separating direction vertical and no horizontal line between the colliders"]})
                    done_pairs.add((a, b))
                    continue
                u = np.array([cc[0], cc[1], 0.0]) / h
                sg = 1.0 if mover == b else -1.0
                need, step = None, 0.005
                for k_ in range(1, 81):
                    shift(mover, sg * u * step)
                    if gdist(ga, gb) < 1e-4:
                        need = k_ * step
                        shift(mover, -sg * u * step * k_)
                        break
                else:
                    shift(mover, -sg * u * step * 80)
                if need is None:
                    facts.append({"a": a, "b": b, "depth_m": round(depth, 4), "geoms": [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, ga), mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gb)],
                                  "not_moved": ["separating direction vertical; no horizontal move up to 0.4 m clears the pair"]})
                    done_pairs.add((a, b))
                    continue
                depth = need                              # the horizontal distance that clears the pair
            else:
                u = np.array([u[0], u[1], 0.0]) / float(np.hypot(u[0], u[1]))   # horizontal moves only
            # sign: the translation that moves b OUT of a (tested, not assumed)
            if b in roots:
                shift(b, u * 1e-3)
                s_b = 1.0 if gdist(ga, gb) < depth else -1.0
                shift(b, -u * 1e-3)
            else:
                shift(a, u * 1e-3)
                s_b = -1.0 if gdist(ga, gb) < depth else 1.0
                shift(a, -u * 1e-3)
            cands, why = [], []
            for oid, sgn, other in ((a, -s_b, b), (b, s_b, a)):
                if oid not in roots or oid.startswith("world"):
                    why.append(f"{oid}: shell / not a placed object (never moved)")
                    continue
                if oid in soft_of.get("_pinned_to_world", set()):
                    why.append(f"{oid}: has soft vertices pinned to the world")
                    continue
                dv = sgn * u * (depth + PLACE_GAP_M)
                tol = _place_tol(size.get(oid), other.startswith("world"))
                tot = np.asarray(moves.get(oid, [0.0, 0.0, 0.0]), float) + dv
                if float(np.linalg.norm(tot)) > tol + 1e-9:
                    why.append(f"{oid}: move {np.linalg.norm(tot):.3f} m > its tolerance {tol:.3f} m")
                    continue
                cands.append((float(np.linalg.norm(tot)) / tol, oid, dv, other))
            if a in roots and b in roots:                 # after the single moves: both move, shares by tolerance
                ta_, tb_ = _place_tol(size.get(a), False), _place_tol(size.get(b), False)
                need = depth + PLACE_GAP_M
                da, db = -s_b * u * need * ta_ / (ta_ + tb_), s_b * u * need * tb_ / (ta_ + tb_)
                if all(float(np.linalg.norm(np.asarray(moves.get(o_, [0.0, 0.0, 0.0]), float) + dd)) <= _place_tol(size.get(o_), False) + 1e-9
                       for o_, dd in ((a, da), (b, db))):
                    cands.append((10.0, "split", (da, db), None))
            def made_worse(oid, pre, other):  # noqa: E306
                post = overlaps(oid)
                return {k: v for k, v in post.items() if other not in k and v[0] > pre.get(k, 0.0) + PLACE_NEW_M}, post

            def cascade(oid, pre, other):
                """one level: every third object the moved oid now overlaps deeper moves out of oid (its own tolerance,
                horizontal, no new overlap of its own) -> list of (object, move); undone by the caller on refusal."""
                extra = []
                worse, _ = made_worse(oid, pre, other)
                for k, (dep3, g1, g2, w3) in sorted(worse.items(), key=lambda kv: -kv[1][0]):
                    c3 = k[0] if k[1] == oid else k[1]
                    if c3 not in roots or c3 in (a, b) or c3 in soft_of.get("_pinned_to_world", set()):
                        continue                          # a wall / the partner: no cascade there (the check decides)
                    v3 = np.asarray(w3[3:] - w3[:3], float)
                    if float(np.hypot(v3[0], v3[1])) < 1e-9:
                        continue
                    u3 = np.array([v3[0], v3[1], 0.0]) / float(np.hypot(v3[0], v3[1]))
                    d3 = gdist(g1, g2)
                    shift(c3, u3 * 1e-3)
                    s3_ = 1.0 if gdist(g1, g2) < d3 else -1.0
                    shift(c3, -u3 * 1e-3)
                    dv3 = s3_ * u3 * (d3 + PLACE_GAP_M)
                    tot3 = np.asarray(moves.get(c3, [0.0, 0.0, 0.0]), float) + dv3
                    if float(np.linalg.norm(tot3)) > _place_tol(size.get(c3), False) + 1e-9:
                        continue
                    pre3 = {kk: vv[0] for kk, vv in overlaps(c3).items()}
                    shift(c3, dv3)
                    w33, _ = made_worse(c3, pre3, oid)
                    if w33:
                        shift(c3, -dv3)
                        continue
                    extra.append((c3, dv3))
                return extra

            ok = None
            for cost, oid, dv, other in sorted(cands, key=lambda c: c[0]):
                if oid == "split":
                    movers = [(a, dv[0], b), (b, dv[1], a)]
                else:
                    movers = [(oid, dv, other)]
                pres = {o_: {k: v[0] for k, v in overlaps(o_).items()} for o_, _, _ in movers}
                extra = []
                for o_, dv_, oth in movers:
                    shift(o_, dv_)
                for o_, dv_, oth in movers:
                    extra += cascade(o_, pres[o_], oth)
                bad, after = {}, 0.0
                for o_, dv_, oth in movers:
                    w_, post = made_worse(o_, pres[o_], oth)
                    bad.update(w_)
                    after = max(after, post.get(tuple(sorted((a, b))), (0.0,))[0])
                if bad or after > 0.75 * depth:
                    for c3, dv3 in reversed(extra):
                        shift(c3, -dv3)
                    for o_, dv_, oth in reversed(movers):
                        shift(o_, -dv_)
                    why.append(f"{oid if oid != 'split' else 'split ' + a + ' + ' + b}: refused - " + (
                        "; ".join(f"{'|'.join(k)} -> {v[0]:.3f} m" for k, v in list(bad.items())[:3]) if bad else f"pair still {after:.3f} m deep"))
                    continue
                ok = (movers[0][0], movers[0][1], after, [(o_, dv_) for o_, dv_, _ in movers[1:]] + extra)
                break
            if ok is None:
                refused[(a, b)] = ({"a": a, "b": b, "depth_m": round(depth, 4), "geoms": [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, ga), mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gb)],
                                    "not_moved": why}, tick[0])
                continue
            refused.pop((a, b), None)
            tick[0] += 1
            oid, dv, after, extra = ok
            if after < PLACE_MIN_M:
                done_pairs.add((a, b))                    # else: the next round takes the rest of this pair
            for o_, dv_ in [(oid, dv)] + extra:
                for o2 in [o_] + carried(o_):
                    moves[o2] = [round(float(x), 5) for x in np.asarray(moves.get(o2, [0.0, 0.0, 0.0]), float) + dv_]
            facts.append({"a": a, "b": b, "depth_m": round(depth, 4), "moved": oid, "move_m": [round(float(x), 4) for x in dv],
                          "depth_after_m": round(after, 4), "geoms": [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, ga), mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gb)],
                          "also_moved": {o_: [round(float(x), 4) for x in dv_] for o_, dv_ in extra},
                          "carried": {o_: carried(o_) for o_, _ in [(oid, dv)] + extra if carried(o_)}})
            changed = True
        if not changed:
            break
    facts += [f_ for f_, _ in refused.values()]
    envelope = _envelope_resolve(m, d, G, gtop, roots, size, moves, facts, shift, overlaps, carried, soft_of, gdist)
    after = overlaps()
    return {"moves": moves, "facts": facts, "rounds": rounds, "pairs_before": pairs_before, "envelope": envelope,
            "pairs_after": {f"{a}|{b}": round(v[0], 4) for (a, b), v in after.items() if v[0] >= 0.005},
            "rule": f"pairs >= {PLACE_MIN_M} m; tolerance {PLACE_TOL_M} + {PLACE_TOL_FRAC} x largest horizontal side (+ {PLACE_SHELL_M} vs a wall); "
                    f"gap {PLACE_GAP_M}; no move down; no third overlap deeper by > {PLACE_NEW_M}"}


def start_overlap(scene_xml) -> dict:
    """Collider pairs of different objects (top-level body names) overlapping deeper than 0.1 mm at the start pose
    (mj_geomDistance; the contact list cannot see static-static or parent-child pairs)."""
    C = _checks()
    mj, np = _mj()
    m, d = C.load(scene_xml)
    cols = C.colliders(m)
    cols = np.array([g for g in cols if int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)], int)
    hits = C.pair_hits(m, d, cols, cols, lambda a, b: a < b and _top(m, m.geom_bodyid[a]) != _top(m, m.geom_bodyid[b])) if len(cols) else []
    pairs = {}
    for dist, ga, gb in hits:
        k = tuple(sorted((_top(m, m.geom_bodyid[ga]), _top(m, m.geom_bodyid[gb]))))
        if "world" in k and dist > -SHELL_REST_TOL_M:
            continue                                   # resting on the floor / touching a wall is not an overlap
        if k not in pairs or dist < pairs[k]:
            pairs[k] = dist
    return {"test": "start_overlap", "pairs": [{"a": a, "b": b, "depth_m": round(-v, 5)} for (a, b), v in sorted(pairs.items())],
            "n": len(pairs), "start_overlap": bool(pairs), "verdict": "no overlap" if not pairs else "overlap"}


ART_SAMPLES = 21          # [arbitrary] samples of one joint's range in articulation() (0, 5 %, ... 100 %)


def articulation(scene_xml, qpos=None, samples: int = ART_SAMPLES, tol: float = OVERLAP_TOL_M, model=None) -> dict:
    """Doors, drawers and lids with the neighbours present (a jammed door is a defect even when nothing moves it): every limited hinge / slide
    joint is swept kinematically over its range (samples, the rest of the room at qpos = the settled pose), with
    MuJoCo's own contact filter (parent-child and contype / conaffinity as in the simulation; flex contacts left
    out: a cloth gives way). A hit = a collider of the moving subtree deeper than tol in a collider outside it.
    Per joint: blocked_at = None (free over the whole range) | 0.0 (already overlapping when closed) | first
    fraction of the range that hits; pairs = [{moving geom, other geom, other object, depth_m, at (fraction), where =
    contact point in the moving object's root frame (x width, y depth, front -y, z up; m)}] deepest first.
    -> {"test": "articulation", "joints": n, "blocked": n, "per_joint": {joint: row}, "wall_s"}."""
    mj, np = _mj()
    t0 = time.time()
    m = model if model is not None else mj.MjModel.from_xml_path(str(scene_xml))
    m.flex_contype[:] = 0                          # flex contacts are not a block (and cost most of the collision time)
    m.flex_conaffinity[:] = 0
    d = mj.MjData(m)
    key = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "settled")       # S2 _settled_keyframe: the delivered rest pose
    q0 = np.array(qpos if qpos is not None else (m.key_qpos[key] if key >= 0 else m.qpos0), float)
    if len(q0) != m.nq:
        raise ValueError(f"articulation: qpos has {len(q0)} values, the model {m.nq}")
    kids = {}
    for b in range(1, m.nbody):
        kids.setdefault(int(m.body_parentid[b]), []).append(b)

    def subtree(b):
        out, st = {b}, [b]
        while st:
            for c in kids.get(st.pop(), []):
                out.add(c)
                st.append(c)
        return out
    per, nb = {}, 0
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE)) or not m.jnt_limited[j]:
            continue
        b = int(m.jnt_bodyid[j])
        oid = _obj_of(m, b)
        root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, oid)
        mov = subtree(b)
        lo, hi = (float(x) for x in m.jnt_range[j])
        a = int(m.jnt_qposadr[j])
        closed = min(max(float(m.qpos0[a]), lo), hi)   # the built (closed) value; sweep towards the farther end of the range
        far = hi if abs(hi - closed) >= abs(lo - closed) else lo
        worst, first = {}, None
        for s in np.linspace(0.0, 1.0, max(2, int(samples))):
            d.qpos[:] = q0
            d.qpos[a] = closed + s * (far - closed)
            mj.mj_fwdPosition(m, d)
            hit = False
            for i in range(d.ncon):
                c = d.contact[i]
                if c.flex[0] >= 0 or c.flex[1] >= 0 or c.dist >= tol:
                    continue
                ga, gb = int(c.geom[0]), int(c.geom[1])
                ia, ib = int(m.geom_bodyid[ga]) in mov, int(m.geom_bodyid[gb]) in mov
                if ia == ib:
                    continue
                if not ia:
                    ga, gb = gb, ga
                hit = True
                k = (m.geom(ga).name, m.geom(gb).name)
                if k not in worst or c.dist < worst[k]["dist"]:
                    if root >= 0:
                        R = d.xmat[root].reshape(3, 3)
                        where = (np.asarray(c.pos) - d.xpos[root]) @ R
                    else:
                        where = np.asarray(c.pos)
                    worst[k] = {"dist": float(c.dist), "at": round(float(s), 3), "where": [round(float(x), 3) for x in where],
                                "other_object": _obj_of(m, int(m.geom_bodyid[gb]))}
            if hit and first is None:
                first = round(float(s), 3)
        pairs = [{"moving_geom": k[0], "other_geom": k[1], "other_object": v["other_object"], "depth_m": round(-v["dist"], 4),
                  "at": v["at"], "where": v["where"]} for k, v in sorted(worst.items(), key=lambda kv: kv[1]["dist"])]
        nb += first is not None
        per[m.joint(j).name] = {"object": oid, "type": "hinge" if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE) else "slide",
                                "range": [lo, hi], "swept": [closed, far], "blocked_at": first, "pairs": pairs[:6], "n_pairs": len(pairs)}
    return {"test": "articulation", "joints": len(per), "blocked": nb, "samples": int(samples), "tol_m": tol,
            "per_joint": per, "wall_s": round(time.time() - t0, 2),
            "verdict": "all joints free" if not nb else f"{nb} of {len(per)} joints blocked"}


DRIFT_RAD = 0.05   # [arbitrary] a hinge that left its built pose by more than this in the settle is listed
DRIFT_M = 0.01     # [arbitrary] same for a slide


def joint_drift(scene_xml, qpos, art=None, model=None) -> dict:
    """Doors / drawers the settle moved, named so that the review does not blame another object. Every hinge / slide joint whose settled value differs from its built
    value (model qpos0 = what the builder drew) by more than DRIFT_RAD / DRIFT_M, with its object and the colliders it
    stands in when closed (the articulation sweep's pairs at fraction 0 = the closed-pose overlap that pushed it; art =
    articulation() of the same settled pose, else computed). Reader: run.p3 -> p3_round file "joint_drift" ->
    loop.physics_reading / review input. -> {"rows": {joint: {object, type, moved, closed_pose_pairs}}, "n"}."""
    mj, np = _mj()
    m = model if model is not None else mj.MjModel.from_xml_path(str(scene_xml))
    q = np.asarray(qpos, float)
    if art is None:
        art = articulation(scene_xml, q, model=m)
    per = art.get("per_joint") or {}
    rows = {}
    fb = _flex_bodies(m)
    for j in range(m.njnt):
        jt = int(m.jnt_type[j])
        if jt not in (int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE)) or int(m.jnt_bodyid[j]) in fb:
            continue
        a = int(m.jnt_qposadr[j])
        moved = float(q[a] - m.qpos0[a])
        if abs(moved) <= (DRIFT_RAD if jt == int(mj.mjtJoint.mjJNT_HINGE) else DRIFT_M):
            continue
        name = m.joint(j).name
        pr = per.get(name) or {}
        rows[name] = {"object": _obj_of(m, int(m.jnt_bodyid[j])), "type": "hinge" if jt == int(mj.mjtJoint.mjJNT_HINGE) else "slide",
                      "moved": round(moved, 4), "unit": "rad" if jt == int(mj.mjtJoint.mjJNT_HINGE) else "m",
                      "closed_pose_pairs": [p for p in (pr.get("pairs") or []) if p.get("at") == 0.0][:3]}
    return {"test": "joint_drift", "rows": rows, "n": len(rows), "lines": {"rad": DRIFT_RAD, "m": DRIFT_M}}


def slide(scene_xml, body: str, seconds: float = SLIDE_S, slide_m: float = SLIDE_M) -> dict:
    """Does `body` slide? After SEAT_S of seating, its displacement over `seconds` must exceed both slide_m and
    SLIDE_SPEED_MPS * seconds. (Block on an incline: slides iff tan(theta) > mu - the closed form
    a test can check. The speed term keeps MuJoCo's soft-contact creep of a HOLDING block - measured: about 4 mm/s on a
    30 deg incline, default solver - from counting as sliding; a sliding block covers >= 0.2 m/s^2 * t^2.)"""
    mj, np = _mj()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        raise ValueError(f"no body {body!r}")
    mj.mj_forward(m, d)
    for _ in range(int(round(SEAT_S / m.opt.timestep))):
        mj.mj_step(m, d)
    p0 = d.xpos[b].copy()
    for _ in range(int(round(seconds / m.opt.timestep))):
        mj.mj_step(m, d)
    disp = float(np.linalg.norm(d.xpos[b] - p0))
    slid = bool(np.isfinite(disp) and disp > max(slide_m, SLIDE_SPEED_MPS * seconds))
    return {"test": "slide", "body": body, "seconds": seconds, "seat_s": SEAT_S, "displacement_m": disp, "slid": slid,
            "verdict": "slides" if slid else "holds"}


def fall_time(scene_xml, body: str, max_s: float = 5.0) -> dict:
    """Time from release (start pose, zero velocity) to the first contact of `body`'s subtree with anything, found
    on the simulation steps and refined linearly on the closing distance. -> fall_time_s (None = no contact)."""
    mj, np = _mj()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        raise ValueError(f"no body {body!r}")
    sub = {b}
    for k in range(b + 1, m.nbody):
        if m.body_parentid[k] in sub:
            sub.add(k)
    mine = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub and (m.geom_contype[g] | m.geom_conaffinity[g])]
    other = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in sub and (m.geom_contype[g] | m.geom_conaffinity[g])]
    ft = np.zeros(6)

    def gap():
        return min((mj.mj_geomDistance(m, d, a, o, 10.0, ft) for a in mine for o in other), default=math.inf)

    mj.mj_forward(m, d)
    g_prev, t_prev = gap(), 0.0
    for _ in range(int(round(max_s / m.opt.timestep))):
        mj.mj_step(m, d)
        g = gap()
        if g <= 0.0:
            t = t_prev + (d.time - t_prev) * (g_prev / (g_prev - g)) if g_prev > g else d.time
            return {"test": "fall_time", "body": body, "fall_time_s": float(t), "start_gap_m": None, "verdict": "landed"}
        g_prev, t_prev = g, d.time
    return {"test": "fall_time", "body": body, "fall_time_s": None, "verdict": "no contact"}


def remove_support(scene_xml, host: str, item: str, seconds: float = 3.0, work_dir=None) -> dict:
    """Delete the host object (MjSpec, in memory - the scene file is not written) and run gravity `seconds`.
    fell = the item's centre of mass dropped >= RED_FRAC (0.5) of H (support_sweep.py): H = height of
    the host's surface under the item's centre (ray down onto the host's colliders; when the centre is not above the
    host: the host's top) above the next surface below it (ray further down onto everything that is neither host nor
    item; when nothing is below: the host's own height). Host and item = every body of the object (_members: its
    flex vertex bodies too) and its colliding flexes (rays onto flex surfaces by _flex_ray_down), so a soft host or
    item (mattress, blanket) is tested like a rigid one."""
    mj, np = _mj()
    SS = _support_sweep()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    hs, its = _members(m, host), _members(m, item)     # a flex-only object has no body named <id>, only '<id>/...' bodies
    if not hs or not its:
        raise ValueError(f"host {host!r} / item {item!r} not in the scene")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    hf, itf = _flexes_of(m, host), _flexes_of(m, item)
    of = [f for f in range(m.nflex) if f not in hf and f not in itf and (int(m.flex_contype[f]) | int(m.flex_conaffinity[f]))]
    col = np.array([SS.iscol(m, g) for g in range(m.ngeom)], bool)
    gh = np.array([int(m.geom_bodyid[g]) in hs for g in range(m.ngeom)], bool)
    gi = np.array([int(m.geom_bodyid[g]) in its for g in range(m.ngeom)], bool)
    c = SS.com(m, d, its)
    mr = mj.MjModel.from_xml_path(str(scene_xml))
    mr.geom_matid[:] = -1

    def down(p, mask, flexes):
        z, _ = SS.ray_mask(mr, d, p, mask) if mask.any() else (None, None)
        zf = _flex_ray_down(m, d, flexes, p)
        return max((x for x in (z, zf) if x is not None), default=None)

    zs = down(c, col & gh, hf)
    how = "ray"
    boxes = [SS.gbox(m, d, g) for g in range(m.ngeom) if gh[g] and col[g] and m.geom_type[g] != mj.mjtGeom.mjGEOM_PLANE]
    boxes += [_flex_box(m, d, f) for f in hf]
    if not boxes:
        raise ValueError(f"host {host!r} has no collider (no collider geom and no colliding flex)")
    top, bot = max(b[1][2] for b in boxes), min(b[0][2] for b in boxes)
    if zs is None:
        zs, how = float(top), "host top (item centre not above the host)"
    zn = down([c[0], c[1], zs - 1e-3], col & ~gh & ~gi, of)
    H = (zs - zn) if zn is not None else float(top - bot)
    if "/" in host:
        spec = mj.MjSpec.from_file(str(scene_xml))
        for k in list(spec.keys):
            spec.delete(k)
        spec.delete(spec.body(host))
    else:
        spec = _sub_spec(scene_xml, [host])            # the whole object: its bodies, flexes (vertex bodies), meshes, welds
    m2 = spec.compile()
    d2 = mj.MjData(m2)
    mj.mj_forward(m2, d2)
    i2 = _members(m2, item)
    z0 = float(SS.com(m2, d2, i2)[2])
    for _ in range(int(round(seconds / m2.opt.timestep))):
        mj.mj_step(m2, d2)
    finite = bool(np.isfinite(d2.qpos).all())
    drop = z0 - float(SS.com(m2, d2, i2)[2]) if finite else math.inf
    fell = bool(drop >= SS.RED_FRAC * H)
    return {"test": "remove_support", "host": host, "item": item, "drop_m": round(drop, 5) if finite else None,
            "H_m": round(float(H), 5), "H_how": how + ("" if zn is not None else "; nothing below: host height"),
            "host_soft": bool(hf), "item_soft": bool(itf),
            "fell": fell, "supported_by_host": fell, "finite": finite,
            "verdict": "falls without the host" if fell else "does not fall without the host"}


def lift_host(scene_xml, out_dir, host_joint: str, rider: str, lift_m: float | None = None) -> dict:
    """Is `rider` carried when the host's lift joint moves? Action 2 (playground.lift_with_riders: prescribed drive of
    the joint to its upper limit, every other body live) with the rider NAMED by the caller: carried = its offset in
    the moving part's frame stays <= 1 cm and it still touches the part. lift_m is recorded; the wrapped action
    always drives the joint to its upper limit."""
    _, core, pg = _actions()
    sc = core.Scene(core.work_copy(scene_xml, Path(out_dir) / "work"))
    row = pg.lift_with_riders(sc, host_joint, core.ActionLog(out_dir, scene_xml), None, riders=[rider])
    r = (row["after"].get("riders") or {}).get(rider) or {}
    return {"test": "lift_host", "host_joint": host_joint, "rider": rider, "lift_m_requested": lift_m,
            "carried": bool(r.get("rides", False)), "offset_m": r.get("offset_m"), "dz_world_m": r.get("dz_world_m"),
            "touching_after": r.get("touching_part_after"), "verdict": "carried" if r.get("rides") else "not carried"}


def stays_inside(scene_xml, host: str, item: str, seconds: float = 3.0) -> dict:
    """contains test: after a settle the item's centre is still inside the host's collider bounds (grown INSIDE_TOL_M).
    Host bounds and item centre over the whole object (_object_bounds / _members: flex vertex bodies too)."""
    mj, np = _mj()
    SS = _support_sweep()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    ib = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, item)
    its = _members(m, item)
    if not its:
        raise ValueError(f"no body {item!r}")
    mj.mj_forward(m, d)
    for _ in range(int(round(seconds / m.opt.timestep))):
        mj.mj_step(m, d)
    bb = _object_bounds(m, d, host)
    if bb is None:
        raise ValueError(f"host {host!r} has no collider (no collider geom and no colliding flex)")
    lo, hi = bb
    c = SS.com(m, d, its) if (ib < 0 or _flexes_of(m, item)) else d.xipos[ib]
    inside = bool(np.all(c >= lo - INSIDE_TOL_M) and np.all(c <= hi + INSIDE_TOL_M))
    return {"test": "stays_inside", "host": host, "item": item, "inside": inside,
            "verdict": "stays inside" if inside else "leaves the host"}


def follows(scene_xml, host: str, item: str, force_over_mg: float = 1.0, seconds: float = 1.0) -> dict:
    """attached_to test: push the host sideways (free hosts only) and compare the item's offset in the host frame
    before / after; a fixed host cannot move -> verdict 'host fixed' and the item must simply not move. A soft host
    (colliding flex, no free body of its own) is pushed on every vertex body (force share by mass) and its frame is
    its centre of mass (no rotation); a soft item is followed by its centre of mass."""
    mj, np = _mj()
    SS = _support_sweep()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    hb, ib = (mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in (host, item))
    hs, its = _members(m, host), _members(m, item)
    if not hs or not its:
        raise ValueError(f"host {host!r} / item {item!r} not in the scene")
    mj.mj_forward(m, d)
    free_b = set(_free_bodies(mj, m))
    soft_host = hb < 0 or (bool(_flexes_of(m, host)) and hb not in free_b)
    soft_item = ib < 0 or bool(_flexes_of(m, item))
    ipos = (lambda: SS.com(m, d, its)) if soft_item else (lambda: d.xpos[ib].copy())

    if soft_host:
        def rel():
            return ipos() - SS.com(m, d, hs)
    else:
        def rel():
            return d.xmat[hb].reshape(3, 3).T @ (ipos() - d.xpos[hb])

    r0, p0 = rel().copy(), ipos().copy()
    if soft_host:
        movers = [b for b in hs if m.body_dofnum[b] > 0]
        free = bool(movers)
        for b in movers:
            d.xfrc_applied[b][0] = force_over_mg * float(m.body_mass[b]) * 9.81
    else:
        free = hb in free_b
        if free:
            d.xfrc_applied[hb][0] = force_over_mg * float(m.body_subtreemass[hb]) * 9.81
    for _ in range(int(round(seconds / m.opt.timestep))):
        mj.mj_step(m, d)
    off = float(np.linalg.norm(rel() - r0))
    moved = float(np.linalg.norm(ipos() - p0))
    ok = off <= FOLLOW_TOL_M
    return {"test": "follows", "host": host, "item": item, "host_free": bool(free), "host_soft": soft_host,
            "offset_change_m": round(off, 5),
            "item_moved_m": round(moved, 5), "follows": bool(ok), "verdict": ("follows" if ok else "comes off") if free else
            ("host fixed, item still" if ok else "host fixed, item moved")}


# ───────────────────────────── wrapped playground actions ─────────────────────────────
def run_actions(scene_xml, out_dir, actions=("1", "1t", "2", "3", "4", "7", "8"), objects=(), workers: int = 4,
                frames: bool = False) -> dict:
    """twin/actions/check.run on a work copy: writes <out>/actions.jsonl + summary.json. -> the summary + the rows."""
    check, core, _ = _actions()
    summ = check.run(str(scene_xml), str(out_dir), tuple(actions), tuple(objects), workers, frames, log_fn=lambda *_: None)
    return {"summary": summ, "rows": core.read_rows(Path(out_dir) / "actions.jsonl")}


def drive(scene_xml, out_dir, joints=None, workers: int = 2) -> dict:
    """Action 3 (impulse + the owner's drive to the upper limit, physics._pid_run) on the named limited joints (all
    when None). Per joint: reached_rad = the joint value the drive reached in the model's compiled units (rad / m),
    reached_frac, blocked + blocker, diverges / leaves_range / energy_decays."""
    _, core, pg = _actions()
    xml = core.work_copy(scene_xml, Path(out_dir) / "work")
    sc = core.Scene(xml)
    js = sc.limited_joints() if joints is None else [sc.joint(j) for j in joints]
    rows = pg.shake(sc, js, core.ActionLog(out_dir, scene_xml), None, workers=workers, try_change=False)
    out = {}
    for r in rows:
        drv = r["after"].get("drive") or {}
        out[str(r["target"])] = {"reached_rad": drv.get("q_reached"), "reached_frac": drv.get("reached_frac_compiled"),
                                 "blocked": drv.get("blocked"), "blocker": drv.get("blocker"), "status": drv.get("status"),
                                 "class": r["after"].get("class"), "verdict": r.get("verdict"),
                                 "units": r["before"].get("units")}
    return {"test": "drive", "joints": out}


def rider(scene_xml, out_dir, joint=None) -> dict:
    """Action 2 on one joint (or every joint with band riders): riders stay within 1 cm of the moving part."""
    _, core, pg = _actions()
    xml = core.work_copy(scene_xml, Path(out_dir) / "work")
    sc = core.Scene(xml)
    log = core.ActionLog(out_dir, scene_xml)
    js = sorted(pg.band_riders(sc)) if joint is None else [sc.joint(joint)]
    rows = [pg.lift_with_riders(sc, j, log, None) for j in js]
    return {"test": "rider", "rows": rows, "verdicts": {str(r["target"]): r["verdict"] for r in rows}}


def push(scene_xml, out_dir, obj: str, **kw) -> dict:
    _, core, pg = _actions()
    sc = core.Scene(core.work_copy(scene_xml, Path(out_dir) / "work"))
    return dict(pg.push(sc, obj, log=core.ActionLog(out_dir, scene_xml), **kw), test="push")


def lift(scene_xml, out_dir, obj: str, **kw) -> dict:
    _, core, pg = _actions()
    sc = core.Scene(core.work_copy(scene_xml, Path(out_dir) / "work"))
    return dict(pg.lift(sc, obj, log=core.ActionLog(out_dir, scene_xml), **kw), test="lift")


# ───────────────────────────── pull in context ─────────────────────────────
# Physical validity depends on the context: a pull outcome is judged GIVEN the neighbours: an object that stays because a wall or another
# object blocks it in the pull direction is right; one held by its own parts, a joint jam, a start penetration, an
# anchored soft part or a friction / contact error is wrong; one that moves must not pass through a neighbour.
# pull_contacts() reads the contact forces (mj_contactForce, world frame) on the pulled bodies at one instant, pull_verdict()
# classifies a probe record, pull() is the free-body probe itself (force-limited grip spring at the COM toward the
# freest horizontal side). No object names; every number below is [arbitrary], set before the first scoring.
PULL_MOVED_FRAC = 0.7     # [arbitrary] moved < 0.7 x the commanded travel (free) / opened < 0.9 of the way (joint) = moves less
PULL_JOINT_FRAC = 0.9     # = the pull table's "partial" line
PULL_BLOCK_SHARE = 0.5    # [arbitrary] one neighbour carrying >= half of the pull against its direction blocks the object
PULL_SUPPORT_NZ = 0.7     # [arbitrary] a contact whose normal is within ~45 deg of vertical is support (floor / top), not a block
PULL_START_PEN_M = 0.005  # [arbitrary] deeper than 5 mm at the start pose = the start state is wrong (glued / jammed)
PULL_THROUGH_M = 0.02     # = CPEN of the pull table (allcheck): deeper than 2 cm during the pull = forced through
PULL_FRICTION_X = 1.5     # the probe's force cap: 1.5 x sliding friction
PULL_TILT_DEG = 30.0      # = the pull table's tipped line
PULL_MU_REF = 0.5         # = the pull table's sliding-friction reference (cap = 1.5 x 0.5 m g)


def _contact_side_body(m, c, i):
    """Body of side i of contact c (geom, or flex vertex) -> (body id, label, flex id or -1)."""
    mj, _ = _mj()
    g = int(c.geom[i])
    if g >= 0:
        b = int(m.geom_bodyid[g])
        return b, (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or m.body(b).name or "world") if b == 0 else (m.body(b).name or "?"), -1
    f = int(c.flex[i])
    v = int(c.vert[i]) if hasattr(c, "vert") else -1
    b = int(m.flex_vertbodyid[m.flex_vertadr[f] + v]) if v >= 0 else -1
    if b <= 0 and int(m.flex_interp[f]):             # interpolated flex: the node body nearest the contact point
        _, np = _mj()
        nb = [int(x) for x in m.flex_nodebodyid[m.flex_nodeadr[f]:m.flex_nodeadr[f] + m.flex_nodenum[f]]]
        b = nb[int(np.argmin([np.linalg.norm(_D[0].xpos[x] - np.asarray(c.pos)) for x in nb]))] if _D else nb[0]
    return b, mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or f"flex{f}", f


_D = []                    # the MjData being read (for the node-body lookup of interpolated flex contacts)


def _anchored(m, b) -> bool:
    """Body welded to the world (no dof between it and the world) - a pinned flex vertex, a fixed part."""
    return b <= 0 or int(m.body_weldid[b]) == 0


def pull_contacts(m, d, members, direction, oid: str | None = None, dof: int | None = None, sign: float = 1.0) -> dict:
    """Contact forces on the pulled bodies `members` at this instant. direction = unit pull direction (world); dof = the
    pulled joint's dof (joint probes: every force is measured as its generalised force on that dof, so a hinge compares
    torques; sign = +1 when the pull drives the joint up, -1 down). Each contact with exactly one side in `members` -> the other side's label and class:
      own       a body / flex of the same object (`oid`) outside `members` that can move;
      anchored  ... of the same object but welded to the world (pinned flex vertex, fixed part);
      world     a world geom (wall, floor, shell); object  another object's body or flex.
    Per other side: against = component of its force on `members` opposing the pull (N, or N m / N on `dof`); support =
    True when its normal is near vertical (|n_z| >= PULL_SUPPORT_NZ) - such a contact holds by friction, it is not a
    block; depth_m = deepest penetration. Totals: normal force of the supports and their friction-weighted mean mu."""
    mj, np = _mj()
    _D[:] = [d]
    u = np.asarray(direction, float)
    u = u / (np.linalg.norm(u) + 1e-12)
    jacp = np.zeros((3, m.nv))
    f6 = np.zeros(6)
    others, sup_n, sup_mu, pts = {}, 0.0, 0.0, []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, l1, f1 = _contact_side_body(m, c, 0)
        b2, l2, f2 = _contact_side_body(m, c, 1)
        in1, in2 = b1 in members, b2 in members
        if in1 == in2:
            continue
        mj.mj_contactForce(m, d, i, f6)
        R = np.asarray(c.frame).reshape(3, 3)
        Fw = R.T @ f6[:3]                       # force on side 2 (normal points from side 1 to side 2)
        nrm = R[0].copy()
        if in1:
            Fw, nrm, ob, ol, of, mb = -Fw, -nrm, b2, l2, f2, b1
        else:
            ob, ol, of, mb = b1, l1, f1, b2
        if dof is not None and mb >= 0:
            mj.mj_jac(m, d, jacp, None, np.asarray(c.pos, float), mb)
            along = sign * float(jacp[:, dof] @ Fw)
        else:
            along = float(Fw @ u)
        top = _obj_of(m, ob) if ob > 0 else "world"
        if top == "world" and ob <= 0 and of >= 0:
            top = (ol or "").split("/", 1)[0]
        cls = "world" if top == "world" else ("anchored" if oid and top == oid and _anchored(m, ob) else
                                              "own" if oid and top == oid else "object")
        sup = abs(float(nrm[2])) >= PULL_SUPPORT_NZ and float(nrm[2]) > 0     # normal pushing the member UP = it rests on it
        load = float(nrm[2]) <= -PULL_SUPPORT_NZ                               # normal pushing the member DOWN = it carries X
        key = ol if cls in ("own", "anchored") or top == "world" else top
        r = others.setdefault(key, {"class": cls, "against": 0.0, "support": True, "load": True, "depth_m": 0.0, "n": 0})
        r["against"] += -along
        r["support"] = r["support"] and sup
        r["load"] = r["load"] and load
        r["depth_m"] = max(r["depth_m"], float(-c.dist))
        r["n"] += 1
        if sup:
            sup_n += max(0.0, float(f6[0]))
            sup_mu += max(0.0, float(f6[0])) * float(c.friction[0])
            pts.append(np.asarray(c.pos, float).copy())
    return {"others": others, "support_normal_N": sup_n, "support_mu": (sup_mu / sup_n) if sup_n > 0 else None,
            "support_pts": [p.tolist() for p in pts], "direction": u.tolist()}


def joint_hold(m, d, joint: int, sign: float = 1.0) -> float:
    """Generalised force of the joint's own limit + friction loss + passive (damping / spring) force on its dof that opposes
    a pull with `sign` (+1 = toward a larger value) - the 'joint jam' share of pull_verdict()."""
    mj, np = _mj()
    dof = int(m.jnt_dofadr[joint])
    f = float(d.qfrc_passive[dof])
    for i in range(d.nefc):
        t = int(d.efc_type[i])
        if (t == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT) and int(d.efc_id[i]) == joint) or \
           (t == int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF) and int(d.efc_id[i]) == dof):
            jsgn = 1.0                                  # friction loss and the lower limit act on +q, the upper limit on -q
            if t == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT):
                q = float(d.qpos[m.jnt_qposadr[joint]])
                lo, hi = (float(x) for x in m.jnt_range[joint])
                jsgn = -1.0 if abs(hi - q) < abs(q - lo) else 1.0
            f += jsgn * float(d.efc_force[i])
    return max(0.0, -sign * f)


def weight_hold(m, d, joint: int, sign: float = 1.0) -> float:
    """Gravity (+ velocity bias) generalised force on the joint's dof that opposes a pull with `sign` - a lift that the
    part's own weight resists (qfrc_bias; the probe is slow, so it is the weight)."""
    return max(0.0, sign * float(d.qfrc_bias[int(m.jnt_dofadr[joint])]))


def contact_depth(m, d, members) -> tuple:
    """Deepest contact between `members` and anything else now -> (depth_m, other label)."""
    best, who = 0.0, ""
    for i in range(d.ncon):
        c = d.contact[i]
        b1, l1, _ = _contact_side_body(m, c, 0)
        b2, l2, _ = _contact_side_body(m, c, 1)
        if (b1 in members) == (b2 in members):
            continue
        if -float(c.dist) > best:
            best, who = -float(c.dist), (l2 if b1 in members else l1)
    return best, who


def pull_verdict(rec: dict) -> dict:
    """Outcome + cause + verdict of one pull probe GIVEN its neighbours. rec keys:
      kind 'free' | 'joint'; moved (m, free) or opened_frac (joint); expected_m (free); exploded (bool);
      pull_N = pull at its peak along the pull (dof units for a joint); cap_N = the probe's force cap; mass_kg;
      tilt_deg (free); start = pull_contacts() at the start pose; peak = pull_contacts() at peak pull;
      through_m / through_with = deepest contact during the pull with something outside the pulled bodies;
      joint_hold = |joint limit + friction loss + passive force| on the dof at peak (joint probes);
      com_h_m = COM height above the support plane (free, for the tip rule).
    -> {"outcome", "cause", "verdict": "valid" | "invalid" | "unjudged", "blocker"}."""
    import math as _m
    kind = rec.get("kind", "free")
    if kind == "joint":
        less = float(rec.get("opened_frac", 0.0)) < PULL_JOINT_FRAC
        outcome = "opened %.0f%% of its range" % (100 * float(rec.get("opened_frac", 0.0)))
    else:
        less = float(rec.get("moved", 0.0)) < PULL_MOVED_FRAC * float(rec.get("expected_m", 0.35))
        outcome = "moved %.2f m" % float(rec.get("moved", 0.0))
        if float(rec.get("tilt_deg") or 0.0) >= PULL_TILT_DEG:
            outcome = "tipped %.0f deg (moved %.2f m)" % (float(rec["tilt_deg"]), float(rec.get("moved", 0.0)))
    tipped = kind == "free" and float(rec.get("tilt_deg") or 0.0) >= PULL_TILT_DEG
    less = less and not tipped                           # a tipped object is judged by the tip rule, not as "does not move"
    if less:
        outcome = ("does not open (" if kind == "joint" else "does not move (") + outcome + ")"

    def out(cause, verdict, blocker=None):
        return {"outcome": outcome, "cause": cause, "verdict": verdict, "blocker": blocker}

    if rec.get("exploded"):
        return out("simulation diverged (speed > 10 m/s or non-finite)", "invalid")
    st = rec.get("start") or {"others": {}}
    deep = sorted(((v["depth_m"], k) for k, v in st["others"].items() if v["depth_m"] > PULL_START_PEN_M), reverse=True)
    if deep:
        return out("start penetration with %s (%.1f cm)" % (deep[0][1], 100 * deep[0][0]), "invalid", deep[0][1])
    if float(rec.get("through_m") or 0.0) > PULL_THROUGH_M:
        return out("passed through %s (%.1f cm)" % (rec.get("through_with"), 100 * float(rec["through_m"])), "invalid",
                   rec.get("through_with"))
    pk = rec.get("peak") or {"others": {}}
    pull = max(float(rec.get("pull_N") or 0.0), 1e-9)
    blocks = sorted(((v["against"], k, v["class"]) for k, v in pk["others"].items() if not v["support"]), reverse=True)
    top = blocks[0] if blocks and blocks[0][0] >= PULL_BLOCK_SHARE * pull else None
    if not less and not tipped:
        return out("moves; nothing passed through", "valid")
    if kind == "joint" and less:
        loads = sum(v["against"] for v in pk["others"].values() if v.get("load") and v["class"] in ("world", "object") and v["against"] > 0)
        weight = float(rec.get("weight_hold") or 0.0)
        if loads + weight >= PULL_BLOCK_SHARE * pull:
            who = [k for k, v in pk["others"].items() if v.get("load") and v["class"] in ("world", "object") and v["against"] > 0]
            return out("held by its own weight%s (%.0f%% of the pull)" % ((" + the load of " + ", ".join(sorted(who))) if who else "",
                                                                       100 * (loads + weight) / pull), "valid", ", ".join(sorted(who)) or None)
    if top is not None:
        share = top[0] / pull
        if top[2] in ("world", "object"):
            what = "caught on %s" if tipped else "blocked by %s"
            return out((what + " (carries %.0f%% of the pull)") % (top[1], 100 * share), "valid", top[1])
        if top[2] == "anchored":
            return out("held by its own part anchored to the world: %s (%.0f%% of the pull)" % (top[1], 100 * share), "invalid", top[1])
        return out("held by its own part %s (%.0f%% of the pull)" % (top[1], 100 * share), "invalid", top[1])
    if kind == "joint":
        hold = float(rec.get("joint_hold") or 0.0)
        if hold >= PULL_BLOCK_SHARE * pull:
            return out("joint jam (limit / friction loss / damping carries %.0f%% of the pull)" % (100 * hold / pull), "invalid")
        return out("joint does not follow and nothing blocks it (contact / constraint error)", "invalid")
    mu = pk.get("support_mu")
    N = float(pk.get("support_normal_N") or 0.0)
    if tipped:
        pts = st.get("support_pts") or pk.get("support_pts") or []          # the support polygon BEFORE the pull
        h = rec.get("com_h_m")
        mu = st.get("support_mu") if st.get("support_mu") is not None else mu
        if pts and h and rec.get("com_xy") is not None and mu is not None:
            import numpy as _np
            u = _np.asarray(pk.get("direction") or st.get("direction"), float)[:2]
            u = u / (_np.linalg.norm(u) + 1e-12)
            lead = max(float((_np.asarray(p)[:2] - _np.asarray(rec["com_xy"])) @ u) for p in pts)   # COM -> front edge of support
            mu_ref = float(rec.get("mu_ref") or PULL_MU_REF)
            if mu * float(h) > lead and (mu <= mu_ref or mu_ref * float(h) > lead):
                return out("tips by friction (mu %.2f x COM height %.2f m > %.2f m to the front support edge)" % (mu, h, lead), "valid")
            if mu * float(h) > lead:
                return out("tips only because friction is too high (mu %.2f > reference %.2f; %.2f x %.2f m < %.2f m would slide)" % (mu, mu_ref, mu_ref, h, lead), "invalid")
            return out("tipped with nothing blocking and mu x COM height %.2f < %.2f m to the front edge" % (mu * h, lead), "invalid")
        return out("tipped; no blocker and no support data", "unjudged")
    # moves less, nothing blocks: friction / contact
    if N <= 0:
        return out("does not move with no block and no support (constraint or weld holds it)", "invalid")
    slide = (mu or 0.0) * N
    if pull >= PULL_FRICTION_X * slide:
        return out("contact error: holds at %.1f x its own sliding friction (mu %.2f, N %.0f)" % (pull / max(slide, 1e-9), mu or 0, N), "invalid")
    mu_ref = float(rec.get("mu_ref") or PULL_MU_REF)
    if pull >= 0.95 * PULL_FRICTION_X * mu_ref * N and (mu or 0.0) > mu_ref:   # pulled 1.5 x the reference sliding friction
        return out("friction too high: model mu %.2f > reference %.2f (held at %.0f N = 1.5 x reference sliding friction, N %.0f)" % (mu, mu_ref, pull, N), "invalid")
    return out("not judged: pull %.0f N < 1.5 x reference sliding friction %.0f N (probe cap; N %.0f incl. items on it)" % (pull, PULL_FRICTION_X * mu_ref * N, N), "unjudged")


def pull(scene_xml, body: str, qpos=None, length_m: float = 0.35, seconds: float = 1.5, ramp_s: float = 1.2,
         mu_ref: float = 0.5, cap_min_N: float = 60.0, cap_max_N: float = 600.0, direction=None, model=None) -> dict:
    """Free-body pull probe in the room: a force-limited spring (k 4000 N/m, critical damping, cap = 1.5 x mu_ref m g in
    [cap_min_N, cap_max_N]) from a target moving `length_m` horizontally (toward the freest side by 16 rays, or
    `direction`) to the body's COM; contacts recorded at the start and at peak pull; verdict by pull_verdict()."""
    mj, np = _mj()
    m = model if model is not None else mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    if qpos is not None:
        d.qpos[:] = np.asarray(qpos, float)
    mj.mj_forward(m, d)
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        raise ValueError(f"no body {body!r}")
    oid = (m.body(b).name or "").split("/", 1)[0]
    mem = {x for x in range(m.nbody) if x == b or any(a == b for a in _ancestors(m, x))}
    mass = float(m.body_subtreemass[b])
    p0 = d.subtree_com[b].copy()
    if direction is None:
        best, v = -1.0, None
        gid = np.zeros(1, np.int32)
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            dv = np.array([np.cos(ang), np.sin(ang), 0.0])
            dist = mj.mj_ray(m, d, p0, dv, None, 1, b, gid)
            dist = 5.0 if dist < 0 else dist
            if dist > best:
                best, v = dist, dv
    else:
        v = np.r_[np.asarray(direction, float)[:2], 0.0]
        v /= np.linalg.norm(v)
    cap = float(np.clip(PULL_FRICTION_X * mu_ref * mass * 9.81, cap_min_N, cap_max_N))
    from . import probe as _probe
    k, c = _probe.grip_gains(mass, m.opt.timestep, 4000.0, 2.0 * math.sqrt(4000.0 * mass))
    x0, z0 = d.xpos[b].copy(), d.xmat[b].reshape(3, 3)[:, 2].copy()
    loc = d.xmat[b].reshape(3, 3).T @ (p0 - d.xpos[b])
    start = pull_contacts(m, d, mem, v, oid)
    floor_z = min((p[2] for p in start["support_pts"]), default=None)
    peak, fpk, thr, thr_w, ok, vmax = start, 0.0, 0.0, "", True, 0.0
    vel = np.zeros(6)
    n = int(round(seconds / m.opt.timestep))
    for s in range(n):
        t = s * m.opt.timestep
        a = min(max(t / ramp_s, 0.0), 1.0)
        tgt = p0 + v * length_m * a * a * (3 - 2 * a)
        R = d.xmat[b].reshape(3, 3)
        p = d.xpos[b] + R @ loc
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, b, vel, 0)
        F = k * (tgt - p) - c * (vel[3:] + np.cross(vel[:3], p - d.xpos[b]))
        nF = float(np.linalg.norm(F))
        if nF > cap:
            F *= cap / nF
        d.xfrc_applied[:] = 0
        d.xfrc_applied[b, :3] = F
        d.xfrc_applied[b, 3:] = np.cross(p - d.xipos[b], F)
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            ok = False
            break
        along = float(F @ v)
        if s % 5 == 0:
            dep, who = contact_depth(m, d, mem)
            if dep > thr:
                thr, thr_w = dep, who
            vmax = max(vmax, float(np.linalg.norm(d.cvel[b, 3:])))
            if along >= fpk * 0.999:
                fpk, peak = max(fpk, along), pull_contacts(m, d, mem, v, oid)
    moved = float(np.linalg.norm((d.xpos[b] - x0)[:2])) if ok else 0.0
    tilt = float(np.degrees(np.arccos(np.clip(d.xmat[b].reshape(3, 3)[:, 2] @ z0, -1, 1)))) if ok else 0.0
    rec = {"kind": "free", "body": body, "moved": moved, "expected_m": length_m, "exploded": (not ok) or vmax > 10.0, "mu_ref": mu_ref,
           "pull_N": fpk, "cap_N": cap, "mass_kg": mass, "tilt_deg": tilt, "start": start, "peak": peak,
           "through_m": thr, "through_with": thr_w, "com_h_m": (float(p0[2]) - floor_z) if floor_z is not None else None,
           "com_xy": p0[:2].tolist()}
    rec.update(pull_verdict(rec))
    rec["test"] = "pull"
    return rec


def _ancestors(m, b):
    out = []
    while b > 0:
        b = int(m.body_parentid[b])
        out.append(b)
    return out


# ───────────────────────────── relations, kind choice ─────────────────────────────
def _relation_one(job: dict) -> dict:
    """One relation row on one scene file (own process when the pool is used). job = {"scene", "r"}."""
    r, scene_xml = job["r"], job["scene"]
    if r["type"] == "supports":
        res = remove_support(scene_xml, r["host"], r["item"]); ok = res["supported_by_host"]
    elif r["type"] == "contains":
        res = stays_inside(scene_xml, r["host"], r["item"]); ok = res["inside"]
    else:
        res = follows(scene_xml, r["host"], r["item"]); ok = res["follows"]
    return {"id": r["id"], "status": "confirmed_by_test" if ok else "rejected_by_test", "result": res}


def relation_tests(scene_xml, relations: list, scenes: dict | None = None, workers: int = 1, deadline=None, log=None) -> list:
    """One test per relation row whose both ends are bodies of the scene: supports -> remove_support, contains ->
    stays_inside, attached_to -> follows. -> [{"id", "status", "result"}] with status confirmed_by_test /
    rejected_by_test, or 'candidate' + why when an end is not in the scene (never silently dropped).
    scenes = {relation id: scene file to run that row on} (whole_room: the sub-scene of the row's island, so a row
    does not pay for soft objects elsewhere in the room); workers > 1 = rows in parallel processes; a row that is not
    back by the deadline stays 'candidate' with that reason (recorded, never waited for without end)."""
    mj, _ = _mj()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    have = lambda n: bool(_members(m, n))              # a body <id> or '<id>/...' bodies (a flex-only object has only these)
    out, jobs = [], []
    for r in sorted(relations, key=lambda r: r["id"]):
        if r.get("status") == "rejected_by_test":
            continue
        if not (have(r["host"]) and have(r["item"])):
            out.append({"id": r["id"], "status": "candidate", "result": None, "why": "host or item is not a body of this scene"})
            continue
        if deadline is not None and time.time() > deadline:
            out.append({"id": r["id"], "status": "candidate", "result": None, "why": "not tested: the time budget of this pass was used up"})
            continue
        jobs.append({"scene": str((scenes or {}).get(r["id"], scene_xml)), "r": {k: r[k] for k in ("id", "type", "host", "item")}})
    if jobs and log is not None:
        log(f"relation tests: {len(jobs)} rows in {max(1, min(workers, len(jobs)))} process(es)")
    errs = {}
    for i, (j, res) in enumerate(zip(jobs, _run_jobs(_relation_one, jobs, workers, deadline, log, errors=errs) if jobs else [])):
        if res is not None:
            out.append(res)
        elif i in errs:                                   # the test itself raised: a recorded FAIL row (evidence), status stays candidate
            r = j["r"]
            out.append({"id": r["id"], "status": "candidate", "why": f"test FAILED: {errs[i]}", "failed": True,
                        "result": {"test": "failed", "relation_type": r["type"], "host": r["host"], "item": r["item"],
                                   "error": errs[i], "scene": j["scene"], "verdict": "test failed"}})
        else:
            out.append({"id": j["r"]["id"], "status": "candidate", "result": None,
                        "why": "not tested: the test did not return inside the time budget"})
    return sorted(out, key=lambda x: x["id"])


def _relation_scenes(scene_xml, rels, plan, work_dir, log=None) -> dict:
    """{relation id: sub-scene file} for whole_room's island plan: the row's scene = the room without the moving
    objects of every island that holds neither its host nor its item (fixed objects and the shell stay). A sub-scene
    that cannot be written and compiled again is not used (the row then runs on the whole room)."""
    mj, _ = _mj()
    groups = (plan.get("islands") or {}).get("groups") or []
    if len(groups) < 2:
        return {}
    where = {o: i for i, g in enumerate(groups) for o in g}
    out, made = {}, {}
    for r in rels:
        keep = frozenset(i for i in (where.get(r["host"]), where.get(r["item"])) if i is not None)
        drop = sorted(o for i, g in enumerate(groups) if i not in keep for o in g)
        if not drop:
            continue
        if keep not in made:
            f = Path(work_dir) / ("sub_" + ("_".join(str(i + 1) for i in sorted(keep)) or "fixed") + ".xml")
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                # the cut XML itself (MjSpec.to_xml writes a flexcomp as <flex body="..."> with its vertex
                # body names space-separated, so a flexcomp named with a space - "Chair3/rounded seat padding" - did not
                # load again)
                txt = _sub_xml(scene_xml, drop)
                f.write_text(txt if txt is not None else _sub_spec_by_delete(scene_xml, set(drop)).to_xml())
                mj.MjModel.from_xml_path(str(f))
                made[keep] = str(f)
            except Exception as e:  # noqa: BLE001 - reported, the row falls back to the whole room
                made[keep] = None
                if log is not None:
                    log(f"relation sub-scene {f.name} not usable ({type(e).__name__}: {str(e)[:160]}): whole room used")
        if made[keep]:
            out[r["id"]] = made[keep]
    return out


def kind_candidates(label: str, proposed=()) -> dict:
    """The candidate kinds of an object: harness/kinds/candidates table + propose_kind additions (adds only)."""
    _base.setup()
    from harness.kinds import candidates as K
    return K.candidates(label, proposed)


def score_candidate(rest_obj: dict, action_verdicts: dict | None = None, shape_m: float | None = None) -> dict:
    """One candidate variant's score from MuJoCo outcomes vs the photo (lower = better):
    place = drift of the settled object from its photo pose (rest()["objects"][id]["drift_m"]); shape_m = settled
    shape distance to the scan (cloth / soft: playground.scan_distance), when the caller has it; failed = number of
    action outcomes that are not ok. A diverged run scores inf."""
    drift = rest_obj.get("drift_m")
    if drift is None:
        return {"score": math.inf, "place_m": None, "shape_m": shape_m, "failed_actions": None}
    failed = sum(1 for v in (action_verdicts or {}).values() if not v)
    return {"score": float(drift) + (float(shape_m) if shape_m is not None else 0.0) + 1.0 * failed,
            "place_m": float(drift), "shape_m": shape_m, "failed_actions": failed}


def choose_kind(scores: dict, margin: float = TIE_MARGIN) -> dict:
    """scores = {kind: score_candidate()} for every candidate variant that was RUN. -> {"kind", "kind_status",
    "why"}: the best score wins (chosen_by_test) unless the runner-up is within `margin` of it or the best is inf ->
    kind = the first candidate in table order, kind_status = "estimated" (design: 'candidates that tie stay candidate
    and the object is marked estimated'). One candidate only -> chosen_by_test needs its run to be finite."""
    if not scores:
        raise ValueError("choose_kind needs at least one run candidate")
    order = list(scores)
    rank = sorted(order, key=lambda k: (scores[k]["score"], order.index(k)))
    best = scores[rank[0]]["score"]
    if not math.isfinite(best):
        return {"kind": order[0], "kind_status": "estimated", "why": "every candidate diverged", "ranking": rank}
    if len(rank) > 1:
        second = scores[rank[1]]["score"]
        if second - best <= margin * max(best, 1e-3):
            return {"kind": order[0], "kind_status": "estimated", "ranking": rank,
                    "why": f"tie: {rank[0]} {best:.4f} vs {rank[1]} {second:.4f} within {margin:.0%}"}
    return {"kind": rank[0], "kind_status": "chosen_by_test", "ranking": rank,
            "why": f"best MuJoCo-vs-photo score {best:.4f}" + (f"; next {rank[1]} {scores[rank[1]]['score']:.4f}" if len(rank) > 1 else "")}


# ───────────────────────────── evidence + state write-back ─────────────────────────────
def write_evidence(room_dir, object_id: str, test: str, result: dict, version: int, scene_sha256: str | None = None) -> str:
    """<room>/evidence/tests/<object>/<test>.v<version>[.rN].json (append-only). -> the evidence id (relative path)."""
    d = Path(room_dir) / "evidence" / "tests" / object_id
    d.mkdir(parents=True, exist_ok=True)
    p, n = d / f"{test}.v{version}.json", 1
    while p.exists():
        n += 1
        p = d / f"{test}.v{version}.r{n}.json"
    doc = {"schema": EVIDENCE_SCHEMA, "producer": SKILL, "object": object_id, "test": test, "on_version": version,
           "inputs": {"scene_sha256": scene_sha256}, "result": result}
    data = json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n"
    with open(p, "x", encoding="utf-8") as f:
        f.write(data)
    return p.relative_to(Path(room_dir) / "evidence").as_posix()


def physics_patch(kinds: dict | None = None, relations: list | None = None, settled: dict | None = None,
                  physics: dict | None = None, structure: dict | None = None) -> list:
    """Patch for store.apply_patch(room, "physics", ...): kinds = {object id: choose_kind()}, relations =
    relation_tests() rows + "evidence_id", settled = {"mujoco_version", "trajectory_ref"}, physics = {object id:
    {name: {"v", "provenance", "evidence_id"}}} (one value per name; the caller decides it may replace the old one)."""
    patch = []
    for oid, c in sorted((kinds or {}).items()):
        patch += [{"path": ["objects", oid, "kind"], "value": c["kind"]},
                  {"path": ["objects", oid, "kind_status"], "value": c["kind_status"]}]
    for oid, st in sorted((structure or {}).items()):     # structure_verify()["structure"]
        patch.append({"path": ["objects", oid, "structure"], "value": {k: st[k] for k in ("built", "consistent", "support", "evidence_id", "defect", "proposals") if st.get(k) is not None}})
    for oid, vals in sorted((physics or {}).items()):
        for name, pv in sorted(vals.items()):
            patch.append({"path": ["objects", oid, "physics", name], "value": pv})
    for r in relations or []:
        if r["status"] == "candidate":
            continue
        patch += [{"path": ["relations", r["id"], "status"], "value": r["status"]},
                  {"path": ["relations", r["id"], "source"], "value": "test"}]
        if r.get("evidence_id"):
            patch.append({"path": ["relations", r["id"], "evidence_id"], "value": r["evidence_id"]})
    for k in ("mujoco_version", "trajectory_ref"):
        if settled and k in settled:
            patch.append({"path": ["settled", k], "value": settled[k]})
    return patch


def behaviour_loop(room_dir, scene_xml, agent, labels=None, qpos=None, budget_s: float = 300.0, max_iter: int = 2,
                   workers: int = 4, log=None, force_flag=None) -> dict:
    """Material behaviour probes of every soft object (press / drop for
    volumes, bend / drape / slide for sheets) and tip-or-slide of free objects, each in its own tiny sub-scene; code
    flags rows outside harness/skills/s3_mujoco_behaviour/behaviour_ranges.tsv; agent(request, images) -> numbers (ONE
    batched call per iteration); code checks and re-probes; a row keeps new numbers only when its distance to the ranges
    went down (probe.behaviour_loop). Evidence: <room>/evidence/tests/_room/behaviour/ (sheet.json per iteration, strip
    images, loop.json). -> loop result + "physics": {object: {name: value}} for physics_patch (provenance test_fit).
    Readers of the values: S2 build_mjcf _finish_scene (flex:* names, friction with priority) and candidates.detail_budget
    (flex:*:spacing)."""
    from . import probe
    out = Path(room_dir) / "evidence" / "tests" / "_room" / "behaviour"
    res = probe.behaviour_loop(scene_xml, out, agent, labels=labels, max_iter=max_iter, budget_s=budget_s, workers=workers,
                               qpos=qpos, log=log, force_flag=force_flag)
    dims = {k: r.get("dim") for k, r in res["sheet_before"]["rows"].items()}
    res["physics"] = probe.physics_values(res["accepted"], "tests/_room/behaviour/loop.json", dims)
    return res


PROVENANCE_RANK = ("prior_estimated", "measured", "rest_inverse", "test_fit")   # weakest first
START_TOL_M = 0.01        # [arbitrary] built start position vs the photo pose of the state
MASS_TOL = 0.01           # [arbitrary] relative difference state mass vs built mass that counts as 'not applied'


SOFT_MOVED_M = 0.05       # [arbitrary] a soft part whose rigid fit moved more in the settle is a fact
SOFT_TURNED_DEG = 15.0    # [arbitrary] ... or turned more


def _soft_moved(m, d0, qpos) -> list:
    """Soft parts the settle moved as a whole: rigid fit (Kabsch) of every flex's vertices, start (d0) -> end (qpos).
    -> [{"flex", "object", "shift_m", "turn_deg"}] over SOFT_MOVED_M / SOFT_TURNED_DEG, largest first."""
    mj, np = _mj()
    if qpos is None or not m.nflex:
        return []
    d = mj.MjData(m)
    d.qpos[:] = qpos
    mj.mj_forward(m, d)
    out = []
    for f in range(m.nflex):
        a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
        A, B = np.asarray(d0.flexvert_xpos[a:a + n], float), np.asarray(d.flexvert_xpos[a:a + n], float)
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        sh, tu = float(np.linalg.norm(cb - ca)), math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2))))
        if sh > SOFT_MOVED_M or tu > SOFT_TURNED_DEG:
            fn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or str(f)
            out.append({"flex": fn, "object": fn.split("/", 1)[0], "shift_m": round(sh, 4), "turn_deg": round(tu, 1)})
    return sorted(out, key=lambda x: -x["shift_m"])


def place_and_rebuild(room_dir, scene_xml, state: dict, rebuild, log=None):
    """THE pre-settle placement step (its own function so that the structure test runs on the
    placed room too; called before structure_verify and again in whole_room): resolve_placement on the
    built scene, moves accumulated in placement.json (reader S2 apply_placement), room rebuilt. Objects the structure
    test of this version routed to "placement" are resolved from SV_START_OVERLAP_M. -> (scene_xml, placement)."""
    mj, np = _mj()
    v = state["room"]["version"]
    t_pl = time.time()
    # objects the structure test of this version found placed wrong (state structure "defect" with the
    # placement class; "built" / "consistent" / "support" are the structure test's own record) -> resolved from 2 mm
    sv = Path(room_dir) / "evidence" / "tests" / "_room" / STRUCTURE_FILE
    sdoc = json.loads(sv.read_text()) if sv.is_file() else {}
    # the state record decides (the patch that wrote it made a new version; structure.json keeps the tested version)
    flag = [oid for oid in (sdoc.get("routes") or {}).get("placement", [])
            if ((next((o for o in state.get("objects", []) if o["id"] == oid), {}).get("structure") or {}).get("defect") or "").find("-> placement") >= 0]
    pr = resolve_placement(scene_xml, [{"id": o["id"], "size": o.get("size"), "pose": o.get("pose")} for o in state.get("objects", [])],
                           state.get("relations", []), flagged=flag)
    pr["flagged_by_structure"] = flag
    f_pl = Path(room_dir) / "evidence" / "tests" / "_room" / PLACEMENT_FILE
    old_pl = json.loads(f_pl.read_text()) if f_pl.is_file() else {"moves": {}, "history": []}
    pose_at = {o["id"]: [float(o["pose"][i][3]) for i in range(3)] for o in state.get("objects", []) if o.get("pose")}
    mv = dict(old_pl.get("moves") or {})
    for oid, dv in pr["moves"].items():
        prev = mv.get(oid) if (mv.get(oid) or {}).get("pose_at") == pose_at.get(oid) else None
        base = (prev or {}).get("move_m") or [0.0, 0.0, 0.0]
        mv[oid] = {"move_m": [round(a + b, 5) for a, b in zip(base, dv)], "pose_at": pose_at.get(oid)}
    placement = {k: pr[k] for k in ("moves", "facts", "pairs_before", "pairs_after", "rounds", "rule", "flagged_by_structure", "envelope")}
    if pr["moves"]:
        f_pl.parent.mkdir(parents=True, exist_ok=True)
        f_pl.write_text(json.dumps({"moves": mv, "history": (old_pl.get("history") or []) + [dict(placement, on_version=v, at=time.strftime("%Y-%m-%d %H:%M:%S"))]},
                                   indent=1, sort_keys=True) + "\n")
        scene_xml = rebuild()["scene"]
    placement["wall_s"] = round(time.time() - t_pl, 1)
    if log is not None:
        log(f"placement: {len(pr['moves'])} objects moved ({', '.join(f'{k} {100 * float(np.linalg.norm(x)):.1f} cm' for k, x in sorted(pr['moves'].items()))}), "
            f"{sum(1 for x in pr['facts'] if 'not_moved' in x and 'envelope' not in x)} deep pairs not moved, "
            f"envelope: {len(pr['envelope']['resolved'])} joints cleared, {len(pr['envelope']['blocked'])} blocked "
            f"({', '.join(sorted({r['joint'].split('/', 1)[0] + ' by ' + r['blocker'] for r in pr['envelope']['blocked']}))}), {placement['wall_s']} s")
    return scene_xml, placement


def drop_moves(room_dir, ids, why: str) -> dict:
    """The placement record forgets the moves of `ids` (placement.json "moves"; reader S2 apply_placement), so the
    next build puts them at their state pose. Caller: the prop placement of the final pass (loop.props_place): a prop is
    placed again at its detection pose on its host's FINAL top, after the S3 placement carried it with that host - its
    state pose may not change (same host height), and apply_placement would apply the old carry move again
    (the props would keep their hosts' moves). One history row {"dropped": {id: move}, "why", "at"}. -> dropped moves."""
    f = Path(room_dir) / "evidence" / "tests" / "_room" / PLACEMENT_FILE
    if not f.is_file():
        return {}
    doc = json.loads(f.read_text())
    mv = dict(doc.get("moves") or {})
    gone = {i: mv.pop(i) for i in sorted(ids) if i in mv}
    if gone:
        doc["moves"] = mv
        doc["history"] = (doc.get("history") or []) + [{"dropped": gone, "why": why, "at": time.strftime("%Y-%m-%d %H:%M:%S")}]
        f.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return gone


def whole_room(room_dir, scene_xml, seconds: float = 5.0, budget_s: float | None = None, workers: int = 1,
               room_s: float | None = None, log=None, every_s: float | None = None, relations_budget_s: float | None = None,
               rebuild=None) -> dict:
    """P3 on the delivered scene of the current version (whole-room settle + whole-room S3
    pass; a local test never sets a verdict). Reads from the state every field schema.READERS gives to S3 and uses it:
      room air "wind" / "density" -> must equal the built model's (else listed: the scene is not this version's build);
      relations "id" "type" "host" "item" "status" "source" "evidence_id" -> one whole-scene test per row that is not
        rejected (supports: remove-support, contains: stays inside, attached_to: follows); the old evidence id is
        kept in the new evidence as "replaces";
      objects "id" "label" (candidate kinds of the code table), "kind" / "kind_status" (a kind outside the candidates
        or a 'fixed' object that is a free body is listed), "pose" / "size" / "parts" (start position of the built
        body vs the photo pose; settled drift from it), "joints" "name" "type" "axis" "range" "stiffness" "damping"
        "springref" (each must be in the model with those values), physics "v" "provenance" "evidence_id" (state
        mass / friction vs the built model), "frames" (carried into the evidence of every object that moved, = the
        frames S12 must look at).
    Writes: evidence per object, relations status, settled, and state.physics mass / friction for objects that have
    no value yet = the built model's value with provenance prior_estimated (it comes from the part library's material
    class, not from a measurement); a value already in the state is never replaced here. Kinds are NOT set here -
    they need one run per candidate variant (choose_kind).
    Time (a settle can run for hours): budget_s = wall seconds this pass may use; past it the settle stops
    and the pass is a recorded FAIL (settle evidence verdict 'over budget', at_rest False, "over_budget" True; rows
    not tested stay candidate with the reason) - it never waits without end. log = callable(str) for progress lines.
    workers > 1 and room_s: islands settle `seconds` in parallel processes, then the whole room settles room_s and
    gives the verdict (_settle_room); relation rows run on their island's sub-scene. every_s: the qpos track of the
    settle is returned under "record" (reader: the runner -> settled_qpos / settle_track files; not JSON).
    relations_budget_s: the relation rows (their sub-scenes included) get this many wall seconds counted from
    the end of the settle, instead of what the settle left of budget_s (a long settle would
    leave rows untested in every pass). None = what the settle leaves.
    rebuild = callable() -> the builder's result {"scene"} (the runner passes s2.build_mjcf of this room):
    BEFORE the settle, resolve_placement() separates deep rigid overlaps between objects by moving bodies within their
    tolerance; the moves go to <room>/evidence/tests/_room/placement.json (cumulative, with the pose they apply to;
    reader s2 api.apply_placement) and the room is rebuilt, so the settle runs on - and the delivered scene is - the
    placed room ("scene_tested" in the result). Every move and every pair not moved is a fact ("placement"; reader:
    run.p3 -> P3 memory facts with both object ids -> P5 review / P1-P2 rework). Without rebuild: nothing is moved.
    "soft_moved": soft parts whose rigid fit moved > SOFT_MOVED_M or turned > SOFT_TURNED_DEG in the
    settle (a pillow drawn leaning on nothing falls over) - facts for the same readers."""
    mj, np = _mj()
    from harness.state import store
    t_start = time.time()
    deadline = None if budget_s is None else t_start + float(budget_s)
    state = store.load(room_dir)
    room = state["room"]
    v = room["version"]
    air = room.get("air") or {}
    view_air = {"wind": air.get("wind"), "density": air.get("density")}
    rels = [{"id": r["id"], "type": r["type"], "host": r["host"], "item": r["item"], "status": r["status"],
             "source": r["source"], "evidence_id": r.get("evidence_id")} for r in state.get("relations", [])]
    objs = [{"id": o["id"], "label": o.get("label", ""), "kind": o.get("kind"), "kind_status": o.get("kind_status"),
             "pose": o.get("pose"), "size": o.get("size"), "parts": o.get("parts"), "frames": o.get("frames") or [],
             "joints": [{"name": j["name"], "type": j.get("type"), "axis": j.get("axis"), "range": j.get("range"),
                         "stiffness": j.get("stiffness"), "damping": j.get("damping"), "springref": j.get("springref")}
                        for j in o.get("joints") or []],
             "physics": {k: {"v": p["v"], "provenance": p["provenance"], "evidence_id": p.get("evidence_id")}
                         for k, p in (o.get("physics") or {}).items()},
             # the structure test's record; "defect" with the placement class is read by place_and_rebuild (flagged)
             "structure": {k: (o.get("structure") or {}).get(k) for k in ("built", "consistent", "support", "evidence_id", "defect")}}
            for o in state.get("objects", [])]
    placement = None
    if rebuild is not None:                              # pre-settle placement resolution (place_and_rebuild)
        scene_xml, placement = place_and_rebuild(room_dir, scene_xml, state, rebuild, log=log)
    sha = hashlib.sha256(Path(scene_xml).read_bytes()).hexdigest()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d0 = mj.MjData(m)
    mj.mj_forward(m, d0)
    degree = bool(mj.MjSpec.from_file(str(scene_xml)).compiler.degree)
    free = set(_free_bodies(mj, m))
    issues = []
    if view_air["wind"] is not None and not np.allclose(m.opt.wind, view_air["wind"], atol=1e-9):
        issues.append({"what": "air.wind", "state": view_air["wind"], "model": m.opt.wind.tolist()})
    if view_air["density"] is not None and abs(float(m.opt.density) - float(view_air["density"])) > 1e-9:
        issues.append({"what": "air.density", "state": view_air["density"], "model": float(m.opt.density)})
    work = Path(room_dir) / "evidence" / "tests" / "_room" / f"p3_work.v{v}"
    r, rec = _settle_room(scene_xml, m, seconds, room_s, workers, deadline, log, every_s, work)
    soft_moved = _soft_moved(m, d0, rec.get("qpos"))
    if log is not None:
        log(f"settle: {r['verdict']}, max speed in the last second {r['max_speed_last_1s_mps']} m/s, {time.time() - t_start:.0f} s wall so far")
    o = start_overlap(scene_xml)
    per, new_phys = {}, {}
    for ob in objs:
        oid = ob["id"]
        b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, oid)
        cand = kind_candidates(ob["label"])
        row = {"in_scene": b >= 0, "kind": ob["kind"], "kind_status": ob["kind_status"], "candidates": cand["kinds"]}
        if ob["kind"] is not None and ob["kind"] not in cand["kinds"]:
            row["kind_note"] = "kind is not a candidate of the code table for this label (proposed kind or table gap)"
        if b < 0:
            per[oid] = row
            continue
        if ob["kind"] == "fixed" and b in free:
            issues.append({"what": "kind", "object": oid, "why": "kind fixed but the built body is free"})
        if ob["pose"] is not None and ob["size"] is not None:
            c = np.array([ob["pose"][i][3] for i in range(3)], float)
            if ob["parts"]:                                         # code part: origin = bottom centre of the measured box
                c = c - np.array([ob["pose"][i][2] for i in range(3)], float) * float(ob["size"][2]) / 2
            row["start_offset_m"] = round(float(np.linalg.norm(d0.xpos[b] - c)), 5)
            if row["start_offset_m"] > START_TOL_M and (state.get("settled") or {}).get("on_version") is None:
                issues.append({"what": "pose", "object": oid, "start_offset_m": row["start_offset_m"]})
        ids = [k for k in range(1, m.nbody) if (m.body(k).name or "") == oid or (m.body(k).name or "").startswith(oid + "/")]
        mass = float(sum(m.body_mass[k] for k in ids))
        cg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in ids and (m.geom_contype[g] | m.geom_conaffinity[g])]
        fric = float(m.geom_friction[cg[0]][0]) if cg else None
        row["model"] = {"mass_kg": round(mass, 5), "friction": fric, "free": b in free,
                        "parts_mass_kg": (ob["parts"] or {}).get("mass_kg") if isinstance(ob["parts"], dict) else None}
        for name, built in (("mass", mass), ("friction", fric)):
            pv = ob["physics"].get(name)
            if built is None or (name == "mass" and built <= 0):
                continue
            if pv is None:
                new_phys.setdefault(oid, {})[name] = {"v": round(built, 6), "provenance": "prior_estimated"}
            elif abs(float(pv["v"]) - built) > MASS_TOL * max(abs(float(pv["v"])), 1e-9):
                issues.append({"what": f"physics.{name}", "object": oid, "state": pv["v"], "model": built,
                               "provenance": pv["provenance"], "evidence_id": pv["evidence_id"]})
        for j in ob["joints"]:
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{oid}/{j['name']}")
            if jid < 0:
                issues.append({"what": "joint", "object": oid, "joint": j["name"], "why": "not in the built scene"})
                continue
            hinge = int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_HINGE)
            k = 1.0                                                 # state joints are SI (rad / m) = the compiled model's units
            if j["type"] and j["type"] != ("hinge" if hinge else "slide"):
                issues.append({"what": "joint.type", "joint": f"{oid}/{j['name']}"})
            if j["axis"] is not None and not np.allclose(m.jnt_axis[jid], j["axis"], atol=1e-6):
                issues.append({"what": "joint.axis", "joint": f"{oid}/{j['name']}"})
            if j["range"] is not None and not np.allclose(m.jnt_range[jid], np.array(j["range"], float) * k, atol=1e-6):
                issues.append({"what": "joint.range", "joint": f"{oid}/{j['name']}", "state": j["range"], "model": m.jnt_range[jid].tolist()})
            dof = int(m.jnt_dofadr[jid])
            for key, got, sc in (("stiffness", float(m.jnt_stiffness[jid]), 1.0), ("damping", float(m.dof_damping[dof]), 1.0),
                                 ("springref", float(m.qpos_spring[int(m.jnt_qposadr[jid])]), k)):
                if j[key] is not None and abs(got - float(j[key]) * sc) > 1e-6 * max(1.0, abs(got)):
                    issues.append({"what": f"joint.{key}", "joint": f"{oid}/{j['name']}", "state": j[key], "model": got})
        rr = r["objects"].get(oid)
        if rr is not None:
            row["rest"] = rr
            moved = (rr["tail_speed_mps"] or 0) >= REST_SPEED_MPS or (rr["drift_m"] or 0) > START_TOL_M
            row["frames_to_check"] = ob["frames"] if moved else []
        per[oid] = row
    for oid, row in sorted(per.items()):
        row["evidence_id"] = write_evidence(room_dir, oid, "room_pass", row, v, sha)
    for p in o["pairs"]:
        for oid in (p["a"], p["b"]):
            if oid in per:
                write_evidence(room_dir, oid, "start_overlap", p, v, sha)
    if r["over_budget"]:
        rel = [{"id": x["id"], "status": "candidate", "result": None, "why": "not tested: the settle of this pass went over its time budget"}
               for x in sorted(rels, key=lambda x: x["id"]) if x.get("status") != "rejected_by_test"]
    else:
        live = [x for x in rels if x.get("status") != "rejected_by_test"]
        rdl = deadline if relations_budget_s is None else time.time() + float(relations_budget_s)
        if log is not None and relations_budget_s is not None:
            log(f"relation tests: own budget {float(relations_budget_s):.0f} s wall from now ({len(live)} rows)")
        rel = relation_tests(scene_xml, rels, _relation_scenes(scene_xml, live, r["plan"], work, log), workers, rdl, log)
    old_ev = {x["id"]: x["evidence_id"] for x in rels}
    for x in rel:
        if x["result"] is not None:
            x["result"]["replaces"] = old_ev.get(x["id"])
            x["evidence_id"] = write_evidence(room_dir, x["result"]["item"], x["result"]["test"] + "_" + x["result"]["host"], x["result"], v, sha)
    for oid, vals in new_phys.items():
        for pv in vals.values():
            pv["evidence_id"] = per[oid]["evidence_id"]
    tr = write_evidence(room_dir, "_room", "settle", {"seconds": r["seconds"], "finite": r["finite"], "at_rest": r["at_rest"],
                                                      "max_speed_last_1s_mps": r["max_speed_last_1s_mps"], "verdict": r["verdict"],
                                                      "over_budget": r["over_budget"], "budget_s": budget_s, "plan": r["plan"],
                                                      "sim_done_s": r["sim_done_s"], "wall_s": r["wall_s"], "rtf": r["rtf"],
                                                      "relations_not_tested": [x["id"] for x in rel if x["result"] is None and "not tested" in x.get("why", "")],
                                                      "relations_test_failed": {x["id"]: x["result"]["error"] for x in rel if x.get("failed")},
                                                      "issues": issues, "start_overlap_pairs": o["pairs"],
                                                      "displaced_named": r.get("displaced_named")}, v, sha)
    # a pass over its time budget did not settle the room: "settled" is NOT written (the look stage stays closed)
    res = store.apply_patch(room_dir, "physics", physics_patch(relations=rel, physics=new_phys, settled=None if r["over_budget"] else
                                                               {"mujoco_version": mj.__version__, "trajectory_ref": tr}))
    return {"version_before": v, "state": res, "rebuild_needed": bool(res["bumped"]), "at_rest": r["at_rest"],
            "max_speed_last_1s_mps": r["max_speed_last_1s_mps"], "start_overlaps": o["n"], "issues": issues,
            "start_overlap_pairs": sorted(o["pairs"], key=lambda x: -x["depth_m"])[:20],      # P3 facts with ids
            "relations": {x["id"]: x["status"] for x in rel}, "physics_written": {k: sorted(x) for k, x in new_phys.items()},
            "moving": sorted(r.get("moving_named") or {}) if r.get("moving_named") is not None else
                      sorted(k for k, x in r["objects"].items() if (x["tail_speed_mps"] or 0) >= REST_SPEED_MPS),
            "moving_named": r.get("moving_named"), "rest_old": r.get("rest_old"), "rest_definition": r.get("rest_definition"),
            "displaced_named": r.get("displaced_named"),
            "over_budget": r["over_budget"], "verdict": r["verdict"], "plan": r["plan"], "wall_s": round(time.time() - t_start, 1),
            "settle": {k: r[k] for k in ("seconds", "sim_done_s", "wall_s", "rtf", "finite", "nv", "nflexvert", "ncon_end")},
            "relations_not_tested": [x["id"] for x in rel if x["result"] is None and "not tested" in x.get("why", "")],
            "relations_test_failed": {x["id"]: x["result"]["error"] for x in rel if x.get("failed")},
            "placement": placement, "scene_tested": str(scene_xml), "soft_moved": soft_moved,
            "record": rec}


# ───────────────────────────── structure hypotheses verified in MuJoCo ─────────────────────────────
# The agent's program is one
# structure hypothesis; harness/kinds/candidates.hypotheses lists the others (code table + the built kind), S2
# structure_variant builds each from the program, and THIS runs each in MuJoCo per contact cluster (islands(): coupling is
# shallow) and keeps the ones consistent with the scan. Lines [arbitrary, set before the first run]:
STRUCTURE_FILE = "structure.json"   # <room>/evidence/tests/_room/; readers: S2 apply_structure (through state), whole_room (placement route),
                                    # run.p3_behaviour (value route), loop.p5_round (part route -> builder rework)
SV_SETTLE_S = 2.0          # settle per hypothesis
SV_POS_M = 0.01            # (a) rest pose kept: translation
SV_ROT_DEG = 5.0           # (a) ... and rotation
SV_PEN_M = 0.01            # (b) no contact with another object / the shell deeper than this after the settle
SV_HINGE_RAD = 0.05        # (c) a hinge stays within this of its built (closed = photo) value
SV_SLIDE_M = 0.01          # (c) a slide the same
SV_SHAPE_M = 0.02          # (d) soft / cloth: non-rigid residual (RMS after Kabsch) of its vertices vs the built-from-scan rest shape
SV_TILT_DEG = 15.0         # (e) support hypotheses: thin axis of the settled item vs the thin axis of the scan points of its region
SV_START_OVERLAP_M = 0.002 # a start contact deeper than this with a neighbour is a cause even when a variant passes
LEAN_GROW_M = 0.10         # region = item footprint grown 10 cm ...
LEAN_Z = (0.02, 0.60)      # ... from 2 to 60 cm above the item's built bottom
LEAN_MIN_PTS = 50          # fewer scan points -> no lean hypothesis
SV_NEAR_M = 0.30           # [arbitrary] a FIXED object farther than this from every box of the cluster is left out of its sub-scene
                           # (the shell stays): locality of the cluster also for memory (a whole-room sub-scene = 1.4 GB per process)
CAUSE_OWNER = {"structure": "S2 apply_structure (build_mjcf, same run)", "placement": "S3 resolve_placement (whole_room, same run)",
               "part": "builder rework list (loop.p5_round -> P2)", "value": "S3 behaviour loop rows (run.p3_behaviour)"}


def _kabsch(A, B):
    """Rigid fit A -> B (n x 3): R, t, RMS residual."""
    _, np = _mj()
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(Vt.T @ U.T))) or 1.0])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    res = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1)))) if len(A) else 0.0
    return R, t, res


def _obj_points(m, d, oid):
    """Points that carry the object's pose: flex vertices of its soft parts + the corners of its rigid colliders."""
    mj, np = _mj()
    P = []
    for f in _flexes_of(m, oid):
        P.append(_flex_verts(m, d, f))
    sgn = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    mem = _members(m, oid)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in mem and (m.geom_contype[g] | m.geom_conaffinity[g]):
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            P.append(d.geom_xpos[g] + (c + sgn * h) @ d.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(P) if P else np.zeros((0, 3))


def _contacts_of(m, d, oid, deeper_than):
    """{other object: deepest penetration (m)} of contacts between `oid` and other objects / the shell."""
    mj, np = _mj()
    out = {}
    fname = lambda f: (mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or "").split("/", 1)[0]
    for i in range(d.ncon):
        c = d.contact[i]
        if -float(c.dist) <= deeper_than:
            continue
        side = []
        for k in range(2):
            fl = int(c.flex[k]) if hasattr(c, "flex") else -1
            side.append(fname(fl) if fl >= 0 else _obj_of(m, int(m.geom_bodyid[int(c.geom[k])])) if int(c.geom[k]) >= 0 else "?")
        if oid in side and side[0] != side[1]:
            other = side[1] if side[0] == oid else side[0]
            out[other] = max(out.get(other, 0.0), -float(c.dist))
    return out


def _geom_pen(m, d, oid, deeper_than):
    """{other object: deepest penetration (m)} between the rigid colliders of `oid` and every other collider (other
    objects, the shell, the floor) by mj_geomDistance - unlike contacts it also sees two STATIC bodies inside each
    other (a 'fixed' hypothesis 14 cm in a wall makes no contact). Box prefilter."""
    mj, np = _mj()
    mem = _members(m, oid) - _flex_bodies(m)
    fb = _flex_bodies(m)
    col = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and int(m.geom_bodyid[g]) not in fb]
    A = [g for g in col if int(m.geom_bodyid[g]) in mem and int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)]
    Bg = [g for g in col if int(m.geom_bodyid[g]) not in mem and _obj_of(m, int(m.geom_bodyid[g])) != oid]
    if not A or not Bg:
        return {}

    def box(g):
        if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_PLANE):
            return np.full(3, -1e9), np.full(3, 1e9)
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
        e = np.abs(R) @ m.geom_aabb[g, 3:]
        return c - e, c + e
    bb = {g: box(g) for g in A + Bg}
    ft = np.zeros(6)
    out = {}
    for ga in A:
        la, ha = bb[ga]
        for gb in Bg:
            lb, hb = bb[gb]
            if np.any(la - 1e-3 > hb) or np.any(lb - 1e-3 > ha):
                continue
            dist = mj.mj_geomDistance(m, d, ga, gb, 0.05, ft)
            if -dist > deeper_than:
                other = _obj_of(m, int(m.geom_bodyid[gb])) or "world"
                out[other] = max(out.get(other, 0.0), -float(dist))
    return out


def _joint_rows(m, oid):
    mj, _ = _mj()
    mem = _members(m, oid) - _flex_bodies(m)            # flex vertex / node bodies carry slide joints: not articulation
    return [(mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"{m.body(int(m.jnt_bodyid[j])).name}#joint{j - int(m.body_jntadr[int(m.jnt_bodyid[j])])}", int(m.jnt_type[j]), int(m.jnt_qposadr[j]))
            for j in range(m.njnt) if int(m.jnt_bodyid[j]) in mem and int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
            and bool(m.jnt_limited[j])]                 # a door / drawer / lid has a range; a free wheel / swivel has none


def _structure_job(job: dict) -> dict:
    """One hypothesis sub-scene (own process): job = {"scene", "drop", "variants": [[oid, kind, pose_T]], "measure":
    [oids], "seconds", "tag", "deadline"}. -> per measured object: start overlaps, pose change, deepest contacts after
    the settle, joint changes, soft residual, settled thin axis."""
    mj, np = _mj()
    t0 = time.time()
    _base.setup()
    from harness.skills.s2_part_mjcf import api as S2
    txt = _sub_xml(job["scene"], job["drop"])
    built = {}
    for oid, kind, T in job["variants"]:
        txt, info = S2.structure_variant(txt, oid, kind, pose_T=T)
        built[oid] = info
        if not info["buildable"]:
            return {"tag": job["tag"], "error": info["why"], "variants": built}
    m = mj.MjModel.from_xml_string(txt)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    def _pen(o, th):
        a, b = _contacts_of(m, d, o, th), _geom_pen(m, d, o, th)
        return {k: max(a.get(k, 0.0), b.get(k, 0.0)) for k in set(a) | set(b)}
    start_ov = {o: _pen(o, SV_START_OVERLAP_M) for o in job["measure"]}
    clr = _soft_start_clear(m, d)
    mj.mj_forward(m, d)
    P0 = {o: _obj_points(m, d, o) for o in job["measure"]}
    root = {o: (mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, o)) for o in job["measure"]}     # pose = the object's own body when it has one
    X0 = {o: (d.xpos[b].copy(), d.xquat[b].copy()) for o, b in root.items() if b > 0}
    J = {o: _joint_rows(m, o) for o in job["measure"]}
    q0 = d.qpos.copy()
    F0 = {o: [_flex_verts(m, d, f).copy() for f in _flexes_of(m, o)] for o in job["measure"]}
    n = int(round(job["seconds"] / m.opt.timestep))
    diverged = False
    for k in range(n):
        mj.mj_step(m, d)
        if k % 200 == 0 and (not np.all(np.isfinite(d.qpos)) or (job.get("deadline") and time.time() > job["deadline"])):
            diverged = not np.all(np.isfinite(d.qpos))
            break
    sim_s = round(d.time, 3)
    mj.mj_forward(m, d)
    out = {}
    for o in job["measure"]:
        if diverged:
            out[o] = {"diverged": True}
            continue
        P1 = _obj_points(m, d, o)
        if o in X0:
            b = root[o]
            dc = d.xpos[b] - X0[o][0]
            ang = math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(d.xquat[b], X0[o][1]))))))
        else:
            R, t, _ = _kabsch(P0[o], P1) if len(P0[o]) >= 3 else (np.eye(3), np.zeros(3), 0.0)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
            dc = P1.mean(0) - P0[o].mean(0) if len(P1) else np.zeros(3)
        jt = {}
        for name, typ, a in J[o]:
            jt[name] = {"type": "hinge" if typ == int(mj.mjtJoint.mjJNT_HINGE) else "slide", "start": float(q0[a]), "end": float(d.qpos[a]),
                        "moved": abs(float(d.qpos[a] - q0[a]))}
        soft = []
        for A, f in zip(F0[o], _flexes_of(m, o)):
            B = _flex_verts(m, d, f)
            _, _, res = _kabsch(A, B)
            soft.append({"flex": mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f), "residual_m": round(res, 4)})
        ax = None
        if len(P1) >= 4:
            w, V = np.linalg.eigh(np.cov((P1 - P1.mean(0)).T))
            ax = V[:, 0].tolist()
        out[o] = {"move_m": round(float(np.linalg.norm(dc)), 4), "move_vec": dc.round(4).tolist(), "turn_deg": round(ang, 2),
                  "contacts_after": {k: round(v, 4) for k, v in _pen(o, SV_PEN_M).items()},
                  "start_overlap": {k: round(v, 4) for k, v in start_ov[o].items()}, "joints": jt, "soft": soft, "thin_axis": ax}
    return {"tag": job["tag"], "objects": out, "sim_s": sim_s, "wall_s": round(time.time() - t0, 2), "diverged": diverged,
            "soft_start": clr.get("vertices_moved"), "variants": built}


LEAN_GAP_M = 0.003          # [arbitrary] start gap between a proposed leaning item and what it leans on
LEAN_BAND_ABOVE_M = 0.02    # [arbitrary] points of the 'against' object lower than this above the item's bottom = its support, not its backrest


def _collider_boxes(m, d, oid):
    """Per collider of the object: its 8 world box corners (rigid geoms) or its vertices (soft parts) -> [n x 3 arrays]."""
    mj, np = _mj()
    out = [_flex_verts(m, d, f) for f in _flexes_of(m, oid)]
    sgn = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    mem = _members(m, oid)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) in mem and (m.geom_contype[g] | m.geom_conaffinity[g]):
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            out.append(d.geom_xpos[g] + (c + sgn * h) @ d.geom_xmat[g].reshape(3, 3).T)
    return out


def _proposed_lean_pose(m, d, oid, against, tilt_deg):
    """Support hypothesis 'lean' as the AGENT proposes it: the item turned by tilt_deg about the horizontal axis
    across the direction to `against` (= to the closest point of its horizontal box; its top towards `against`), pivot = its bottom centre, then slid along that
    direction until its collider points are LEAN_GAP_M short of the nearest collider of `against` beside it
    (same lateral band, higher than LEAN_BAND_ABOVE_M above its bottom, ahead of its centre). A START pose only; the
    simulator then keeps or rejects it with the same lines as every hypothesis. -> (pose_T 4x4 or None, info)."""
    mj, np = _mj()
    P, Q = _obj_points(m, d, oid), _obj_points(m, d, against)
    if len(P) < 3:
        return None, {"why": f"{oid} has no collider points"}
    if len(Q) < 3:
        return None, {"why": f"{against} has no collider points"}
    cP = P.mean(0)
    near = np.clip(cP[:2], Q[:, :2].min(0), Q[:, :2].max(0))        # closest point of the against object's horizontal box
    u = np.array([*(near - cP[:2]), 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.array([*(Q[:, :2].mean(0) - cP[:2]), 0.0])
    if np.linalg.norm(u) < 1e-6:
        return None, {"why": f"no horizontal direction from {oid} to {against}"}
    u /= np.linalg.norm(u)
    a = np.cross([0.0, 0.0, 1.0], u)
    a /= np.linalg.norm(a)
    th = math.radians(float(tilt_deg))
    K_ = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(th) * K_ + (1 - math.cos(th)) * K_ @ K_      # top -> +u for th > 0
    piv = np.array([cP[0], cP[1], P[:, 2].min()])
    P1 = (P - piv) @ R.T + piv
    latP, zlo, zhi = (P1 - piv) @ a, P1[:, 2].min() + LEAN_BAND_ABOVE_M, P1[:, 2].max()
    faces = []                                     # per collider of `against` (box corners / flex vertices): overlaps the
    for B in _collider_boxes(m, d, against):       # item's height band and lateral band, lies ahead of the item's centre
        lat = (B - piv) @ a
        if B[:, 2].max() > zlo and B[:, 2].min() < zhi and lat.max() >= latP.min() - 0.05 and lat.min() <= latP.max() + 0.05 \
                and ((B - piv) @ u).max() > 0:
            faces.append(float((B @ u).min()))
    if not faces:
        return None, {"why": f"{against} has no collider beside {oid} at its height (ahead of it)", "dir": u.tolist()}
    ahead = [f for f in faces if f > float(cP @ u)] or faces
    gap = float(min(ahead) - (P1 @ u).max() - LEAN_GAP_M)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = piv - R @ piv + gap * u
    return T.tolist(), {"against": against, "tilt_deg": float(tilt_deg), "dir": [round(float(x), 4) for x in u], "slide_m": round(gap, 4),
                        "n_colliders_beside": len(faces), "from": "agent proposal"}


def _lean_pose(m, d, oid, host, room_dir):
    """Support hypothesis 'leaning' (only a START pose the simulator then accepts or rejects): scan
    points of the host (stage-1 pack own_points) inside the item's footprint grown LEAN_GROW_M and LEAN_Z above its built
    bottom -> PCA; the item's built points are turned so its thin axis is the region's thin axis and put on the far side of
    the points from the cameras that saw the host. -> (pose_T 4x4 or None, {"n", "scan_thin_axis", "tilt_from_vertical_deg"})."""
    mj, np = _mj()
    inp = Path(room_dir) / "input"
    pk = inp / "stage1_pack" / "own_points.npz"
    if not pk.is_file():
        return None, {"why": "no stage-1 own_points"}
    z = np.load(pk)
    S = [z[k][:, :3] for k in z.files if k.split("__")[0] == host]
    if not S:
        return None, {"why": f"no scan points of the host {host}"}
    S = np.concatenate(S).astype(float)
    P = _obj_points(m, d, oid)
    lo, hi = P[:, :2].min(0) - LEAN_GROW_M, P[:, :2].max(0) + LEAN_GROW_M
    bot = float(P[:, 2].min())
    sel = np.all((S[:, :2] > lo) & (S[:, :2] < hi), axis=1) & (S[:, 2] > bot + LEAN_Z[0]) & (S[:, 2] < bot + LEAN_Z[1])
    Q = S[sel]
    if len(Q) < LEAN_MIN_PTS:
        return None, {"n": int(len(Q)), "why": "too few scan points in the item's region"}

    def pca(X):
        mu = X.mean(0)
        w, V = np.linalg.eigh(np.cov((X - mu).T))
        o = np.argsort(w)[::-1]
        return mu, V[:, o]
    mp, Vp = pca(P)
    mq, Vq = pca(Q)
    for k in range(3):
        if Vq[:, k] @ Vp[:, k] < 0:
            Vq[:, k] = -Vq[:, k]
    if np.linalg.det(Vq @ Vp.T) < 0:
        Vq[:, 2] = -Vq[:, 2]
    R = Vq @ Vp.T
    thick = float(np.ptp((P - mp) @ Vp[:, 2]))
    nrm = Vq[:, 2].copy()
    cam = None
    try:
        doc = json.loads((inp / "INPUT.json").read_text())
        cams = json.loads(Path(doc["cameras_json"]).read_text())["cameras"]
        frames = json.loads((inp / "stage1_pack" / "pack.json").read_text())["frames"]
        C = [np.array(cams[int(f)]["c2w_cv"])[:3, 3] for f, v in frames.items() if host in (v.get("objects") or []) and int(f) < len(cams)]
        cam = np.mean(C, 0) if C else None
    except Exception:  # noqa: BLE001 - no cameras: the side is taken away from the room centre of the points
        cam = None
    ref = cam if cam is not None else S.mean(0)
    if nrm @ (mq - ref) < 0:
        nrm = -nrm
    centre = mq + nrm * thick / 2
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = centre - R @ mp
    tilt = math.degrees(math.acos(min(1.0, abs(float(Vq[:, 2] @ np.array([0, 0, 1.0]))))))
    return T.tolist(), {"n": int(len(Q)), "scan_thin_axis": Vq[:, 2].tolist(), "tilt_from_vertical_deg": round(tilt, 1),
                        "cameras": cam is not None}


def _lines(row, kind, joints_photo_closed=True, scan_axis=None):
    """The consistency lines of one hypothesis result row -> {line: (pass, value)}."""
    if row is None or row.get("diverged"):
        return {"runs": (False, "diverged or not run")}
    mv = row["move_m"]
    if row.get("move_vec") is not None:              # settling down by <= SV_POS_M onto what is under it is not a pose change
        vx, vy, vz = (float(x) for x in row["move_vec"])
        vz = vz if vz > 0 else min(0.0, vz + SV_POS_M)
        mv = math.sqrt(vx * vx + vy * vy + vz * vz)
    L = {"pose": (mv <= SV_POS_M and row["turn_deg"] <= SV_ROT_DEG, f"{100 * row['move_m']:.1f} cm / {row['turn_deg']:.1f} deg"),
         "no_penetration": (not row["contacts_after"], ", ".join(f"{k} {100 * v:.1f} cm" for k, v in sorted(row["contacts_after"].items())) or "none")}
    if joints_photo_closed and row["joints"]:
        worst = max(row["joints"].items(), key=lambda kv: kv[1]["moved"] / (SV_HINGE_RAD if kv[1]["type"] == "hinge" else SV_SLIDE_M))
        lim = SV_HINGE_RAD if worst[1]["type"] == "hinge" else SV_SLIDE_M
        L["joints_closed"] = (worst[1]["moved"] <= lim, f"{worst[0]} {worst[1]['moved']:.3f} {'rad' if worst[1]['type'] == 'hinge' else 'm'}")
    if kind in ("soft", "cloth") and row["soft"]:
        r = max(x["residual_m"] for x in row["soft"])
        L["soft_shape"] = (r <= SV_SHAPE_M, f"{100 * r:.1f} cm")
    if scan_axis is not None and row.get("thin_axis") is not None:
        import numpy as np
        a = math.degrees(math.acos(min(1.0, abs(float(np.dot(scan_axis, row["thin_axis"]))))))
        L["scan_tilt"] = (a <= SV_TILT_DEG, f"{a:.0f} deg")
    return L


def cause_class(lines: dict, row: dict | None, other_consistent: bool) -> str:
    """Cause class of an inconsistent as-built hypothesis (rule [arbitrary], from the evidence only):
    another kind consistent -> structure; a joint opened / was pushed while the object's own pose held -> part (geometry
    of the moving part, e.g. a door drawn into its neighbour); the object moved or penetrates with a start overlap, or
    dropped (fell: nothing under it) -> placement; it slid with nothing in it, or only its soft shape failed -> value.
    A start overlap >= PLACE_MIN_M with a neighbour / wall is placement first (POST-HOC rule, added after seeing one development room)."""
    if other_consistent:
        return "structure"
    bad = {k for k, (ok, _) in lines.items() if not ok}
    row = row or {}
    if any(float(x) >= PLACE_MIN_M for x in (row.get("start_overlap") or {}).values()):
        return "placement"                          # [POST-HOC] a body drawn >= 2 cm into a neighbour / wall is
                                                    # placed wrong even when what moved was one of its doors
    if "joints_closed" in bad and "pose" not in bad:
        return "part"
    if bad <= {"soft_shape"}:
        return "value"
    if row.get("start_overlap") or "no_penetration" in bad:
        return "placement"
    mv = row.get("move_vec") or [0, 0, 0]
    if "pose" in bad and mv[2] < -SV_POS_M:
        return "placement"
    return "value"


def structure_verify(room_dir, scene_xml, workers: int = 4, seconds: float = SV_SETTLE_S, budget_s: float = 180.0, log=None, rebuild=None,
                     proposals=None, only=None, prior_rows=None) -> dict:
    """Every structure hypothesis of every built object, run in MuJoCo on its contact cluster, kept when consistent
    with the scan. scene_xml = the agent's programs as drawn (S2 build_mjcf(structure=False)). Reads state objects "id"
    "label" "parts" "size" "structure" (the kind built before, for the stale check), relations "supports" (items that
    may lean), evidence/measure/<id>.json (has a scan box). Jobs: one baseline per cluster (serves every as-built
    hypothesis) + one per other buildable hypothesis; parallel processes. -> {"objects": {id: {"hypotheses": {h: {"lines",
    "consistent", "buildable", "why"}}, "built", "consistent", "chosen", "status", "support", "defect", "cause", "owner"}},
    "kinds": {id: choose row for physics_patch}, "structure": {id: state structure}, "routes": {class: [ids]},
    "wall_s", "jobs"}; evidence tests/<id>/structure.v<v>.json + tests/_room/structure.json.
    proposals = {id: candidates.read_proposals()["ok"][id]} (the agent's structure proposals): a proposed
    kind joins the hypotheses (K.hypotheses(proposed=)); a proposed support "lean" is a start pose made from the
    proposal (_proposed_lean_pose), "on" / "inside" are judged on the as-built row; parts / joints the program does not
    draw (or a proposed kind that needs them) -> the part route (builder). only = ids to test (a revision round);
    prior_rows = the "rows" of an earlier call: hypotheses already run are reused, not re-run. With only set the room
    file tests/_room/structure.json is NOT written (structure_revise writes the merged one). Without proposals / only /
    prior_rows only the code table's hypotheses are tested."""
    mj, np = _mj()
    _base.setup()
    from harness.state import store
    from harness.kinds import candidates as K
    from harness.skills.s2_part_mjcf import api as S2
    t0 = time.time()
    deadline = t0 + float(budget_s)
    state = store.load(room_dir)
    v = state["room"]["version"]
    placement = None
    if rebuild is not None:                              # deep overlaps first (same owner as whole_room): a nightstand 10 cm in the
        scene_xml, placement = place_and_rebuild(room_dir, scene_xml, state, rebuild, log=log)   # bed would fail every bed hypothesis
    txt = Path(scene_xml).read_text()
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    isl = islands(scene_xml, model=m)
    top_names = {(m.body(b).name or "").split("/", 1)[0] for b in range(1, m.nbody)} | {
        (mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or "").split("/", 1)[0] for f in range(m.nflex)}
    objs = [o for o in state["objects"] if o.get("parts") and o["id"] in top_names]
    proposals, prior_rows = proposals or {}, prior_rows or {}
    if only is not None:
        objs = [o for o in objs if o["id"] in set(only)]
    moving = set(isl["moving"])
    group_of = {o: tuple(g) for g in isl["groups"] for o in g}
    host_of = {r["item"]: r["host"] for r in state.get("relations", []) if r["type"] == "supports" and r.get("status") != "rejected_by_test"}
    every = sorted(set(isl["moving"]) | set(isl["fixed"]))
    bnd = {o: _object_bounds(m, d, o) for o in every if o and o != "world"}
    far_cache = {}

    def far_fixed(g):
        """Fixed objects not within SV_NEAR_M of any member of cluster g (dropped from its sub-scenes)."""
        if g not in far_cache:
            B = [bnd[x] for x in g if bnd.get(x) is not None]
            out_ = []
            for o_ in isl["fixed"]:
                b = bnd.get(o_)
                if o_ in g or b is None or not o_ or o_ == "world":
                    continue
                if not any(np.all(b[0] - SV_NEAR_M <= hi) and np.all(lo - SV_NEAR_M <= b[1]) for lo, hi in B):
                    out_.append(o_)
            far_cache[g] = out_
        return far_cache[g]
    pk_ = Path(room_dir) / "input" / "stage1_pack" / "own_points.npz"
    pack_keys = list(np.load(pk_).files) if pk_.is_file() else []
    plan, jobs = {}, []
    for o in objs:
        oid = o["id"]
        info = S2.structure_info(txt, oid)
        prop = proposals.get(oid) or {}
        hy = K.hypotheses(o.get("label", ""), info["built_kind"], proposed=[prop["kind"]] if prop.get("kind") else ())
        prop_refused = K.candidates(o.get("label", ""), [prop["kind"]])["refused"] if prop.get("kind") else []
        g = group_of.get(oid, (oid,))
        drop = sorted((moving - set(g)) | set(far_fixed(tuple(g))))
        boxed = (Path(room_dir) / "evidence" / "measure" / f"{oid}.json").is_file()
        sup = {}
        if K.lean_eligible(boxed, info["built_kind"], o.get("size"), oid in host_of):
            hs, seen = host_of[oid], set()                 # a host without scan points of its own (a split part, e.g. a mattress
            while hs in host_of and hs not in seen and not any(k.split("__")[0] == hs for k in pack_keys):   # drawn from the bed's
                seen.add(hs)                               # box) -> the first host up the support chain that has points
                hs = host_of[hs]
            T, li = _lean_pose(m, d, oid, hs, room_dir)
            li["scan_host"] = hs
            sup = {"on": {"pose_T": None, "host": host_of[oid]}, "lean": {"pose_T": T, "scan": li}}
            if T is None:
                sup["lean"]["why"] = li.get("why")
        scan_axis = (sup.get("lean") or {}).get("scan", {}).get("scan_thin_axis")
        ps = prop.get("support")
        if ps:                                             # the agent's support proposal (any object; the sim decides)
            sup.setdefault("on", {"pose_T": None, "host": host_of.get(oid, ps["host"])})
            if ps["type"] == "inside":
                sup["inside"] = {"pose_T": None, "host": ps["host"], "proposed": True}
            elif ps["type"] == "lean":
                T, li = _proposed_lean_pose(m, d, oid, prop["lean"]["against"], prop["lean"]["tilt_deg"])
                sup["lean_proposed"] = {"pose_T": T, "scan": li, "host": prop["lean"]["against"], "proposed": True}
                if T is None:
                    sup["lean_proposed"]["why"] = li.get("why")
                if scan_axis is None:                      # the scan line for the proposed pose: same PCA region as the code lean
                    _, li2 = _lean_pose(m, d, oid, prop["lean"]["against"], room_dir)
                    scan_axis = li2.get("scan_thin_axis")
                    sup["lean_proposed"]["scan"]["scan_region"] = li2
            else:
                sup["on"]["proposed"] = True
        plan[oid] = {"info": info, "hyps": hy, "group": list(g), "drop": drop, "support": sup, "scan_axis": scan_axis,
                     "proposal": prop, "proposal_refused": prop_refused}
        have = prior_rows.get(oid) or {}
        for h in hy:
            if h["kind"] == info["built_kind"] or f"kind|{h['kind']}" in have:
                continue
            jobs.append({"scene": str(scene_xml), "drop": drop, "variants": [[oid, h["kind"], None]], "measure": [oid], "seconds": seconds,
                         "tag": f"{oid}|kind|{h['kind']}", "deadline": deadline})
        for sname in ("lean", "lean_proposed"):     # a proposal-made pose is new each round (other tilt / host): never reused
            if (sup.get(sname) or {}).get("pose_T") is not None and (sname == "lean_proposed" or f"support|{sname}" not in have):
                jobs.append({"scene": str(scene_xml), "drop": drop, "variants": [[oid, info["built_kind"], sup[sname]["pose_T"]]], "measure": [oid],
                             "seconds": seconds, "tag": f"{oid}|support|{sname}", "deadline": deadline})
    base = {}
    for oid, p in plan.items():
        if "base" in (prior_rows.get(oid) or {}):         # revision round: the as-built row is reused
            continue
        base.setdefault(tuple(p["group"]), (p["drop"], []))[1].append(oid)
    for g, (drop, meas) in sorted(base.items()):
        jobs.append({"scene": str(scene_xml), "drop": drop, "variants": [], "measure": sorted(meas), "seconds": seconds,
                     "tag": "base|" + ",".join(g), "deadline": deadline})
    jobs.sort(key=lambda j: -len(j["measure"]))           # big clusters first
    errs = {}
    if log is not None:
        log(f"structure verify: {len(plan)} objects, {len(jobs)} hypothesis sub-scenes, {workers} processes")
    res = _run_jobs(_structure_job, jobs, workers, deadline=deadline, log=log, errors=errs)
    by = {}
    for j, r in zip(jobs, res):
        by[j["tag"]] = r if r is not None else {"error": errs.get(jobs.index(j), "no result (deadline)")}
    out, kinds, struct, routes, rows_out = {}, {}, {}, {}, {}
    for oid, p in plan.items():
        bk = p["info"]["built_kind"]
        have = prior_rows.get(oid) or {}
        mine = rows_out[oid] = {}
        brow = next(((r.get("objects") or {}).get(oid) for t, r in by.items() if t.startswith("base|") and oid in t.split("|", 1)[1].split(",")), None)
        if brow is None and "base" in have:
            brow = have["base"].get("row")
        mine["base"] = {"row": brow}
        H = {}
        for h in p["hyps"]:
            k = h["kind"]
            if k == bk:
                row, err = brow, None if brow is not None else "baseline not run"
            else:
                r = by.get(f"{oid}|kind|{k}")
                if r is None and f"kind|{k}" in have:
                    r = {"objects": {oid: have[f"kind|{k}"].get("row")}, "error": have[f"kind|{k}"].get("error")}
                r = r or {}
                row, err = (r.get("objects") or {}).get(oid), r.get("error")
                mine[f"kind|{k}"] = {"row": row, "error": err}
            if err and row is None:
                buildable = not str(err).startswith("the program draws") and "only direct flexcomps" not in str(err)
                H[k] = {"origin": h["origin"], "buildable": buildable, "why": err, "consistent": None, "lines": {}}
                continue
            L = _lines(row, k)
            H[k] = {"origin": h["origin"], "buildable": True, "consistent": all(ok for ok, _ in L.values()),
                    "lines": {n: {"pass": ok, "value": val} for n, (ok, val) in L.items()}, "row": row}
        C = [k for k, x in H.items() if x["consistent"]]
        tested = [k for k, x in H.items() if x["consistent"] is not None]
        support, sup_rows = None, {}
        if p["support"]:
            for sname, sp in p["support"].items():
                if sname in ("on", "inside"):
                    row = brow
                elif sp.get("pose_T") is None:
                    row = None
                else:
                    row = ((by.get(f"{oid}|support|{sname}") or {}).get("objects") or {}).get(oid)
                    if row is None and f"support|{sname}" in have and sname != "lean_proposed":
                        row = have[f"support|{sname}"].get("row")
                if sname not in ("on", "inside"):
                    mine[f"support|{sname}"] = {"row": row}
                if row is None:
                    sup_rows[sname] = {"consistent": None, "why": sp.get("why") or "not run", "lines": {}}
                    continue
                L = _lines(row, bk, scan_axis=p["scan_axis"])
                sup_rows[sname] = {"consistent": all(ok for ok, _ in L.values()), "lines": {n: {"pass": ok, "value": val} for n, (ok, val) in L.items()},
                                   "scan": sp.get("scan"), "host": sp.get("host")}
            okS = [s for s, x in sup_rows.items() if x["consistent"]]
            support = okS[0] if len(okS) == 1 and okS[0] not in ("on", "inside") else None   # "lean" | "lean_proposed"
        if bk in C:
            chosen, status = bk, ("chosen_by_test" if len(C) == 1 else "unidentified")
        elif C:
            chosen, status = C[0], ("chosen_by_test" if len(C) == 1 else "unidentified")
        else:
            chosen, status = bk, ("none_consistent" if tested else "not_tested")
        defect = cause = owner = None
        bl = H.get(bk, {})
        if bl.get("consistent") is False:
            cause = cause_class({n: (x["pass"], x["value"]) for n, x in bl["lines"].items()}, bl.get("row"), bool(C))
            owner = CAUSE_OWNER[cause]
            bad = [f"{n} {x['value']}" for n, x in bl["lines"].items() if not x["pass"]]
            so = (bl.get("row") or {}).get("start_overlap") or {}
            defect = f"as built ({bk}) inconsistent: " + "; ".join(bad) + (f"; start overlap " + ", ".join(f"{k} {100 * v:.1f} cm" for k, v in sorted(so.items())) if so else "")
            routes.setdefault(cause, []).append(oid)
        if p["support"] and not any(x.get("consistent") for x in sup_rows.values()):
            defect = (defect + " | " if defect else "") + "no support hypothesis consistent with the scan points (" + \
                "; ".join(f"{s}: " + ", ".join(f"{n} {x['value']}" for n, x in r.get("lines", {}).items() if not x["pass"]) for s, r in sup_rows.items()) + ")"
        part_req = None
        prop = p["proposal"]
        if prop:                                           # what the agent proposes that the program does not draw -> builder
            needs = []
            pk = prop.get("kind")
            if pk and H.get(pk, {}).get("buildable") is False:
                needs.append(f"kind {pk}: {H[pk].get('why')}")
            if prop.get("joints") and not any(j[1] in ("hinge", "slide") for j in p["info"]["joints"]):
                needs.append("joints " + ", ".join(f"{j['part']} {j['type']} axis {j['axis']}" + (f" range {j['range']}" if j.get("range") else "") for j in prop["joints"]))
            if any(x["soft"] for x in prop.get("parts") or []) and not p["info"]["flex"]:
                needs.append("soft parts " + ", ".join(x["name"] for x in prop["parts"] if x["soft"]))
            if needs:
                part_req = ("agent structure proposal needs parts the program does not draw: " + "; ".join(needs)
                            + (f"; parts {[x['name'] + ('(soft)' if x['soft'] else '') for x in prop.get('parts') or []]}" if prop.get("parts") else "")
                            + (f"; agent's reason: {prop['why'][:200]}" if prop.get("why") else ""))
                defect = (defect + " | " if defect else "") + part_req
                if oid not in routes.get("part", []):
                    routes.setdefault("part", []).append(oid)
        ks = {"chosen_by_test": "chosen_by_test", "unidentified": "candidate"}.get(status, "estimated")
        why = f"structure test: {status}; consistent {C or 'none'} of tested {tested}" + (f"; support {support}" if p["support"] else "")
        kinds[oid] = {"kind": chosen, "kind_status": ks, "why": why}
        ev = write_evidence(room_dir, oid, "structure", {"built_kind": bk, "hypotheses": {k: {x: y for x, y in r.items() if x != "row"} for k, r in H.items()},
                                                          "rows": {k: r.get("row") for k, r in H.items()}, "support": sup_rows,
                                                          "support_pose_T": {s: (sp or {}).get("pose_T") for s, sp in p["support"].items() if s not in ("on", "inside")} if p["support"] else {},
                                                          "chosen": chosen, "status": status, "consistent": C, "defect": defect, "cause": cause, "owner": owner,
                                                          "variants": p["info"], **({"proposal": prop, "proposal_refused": p["proposal_refused"], "part_request": part_req} if prop else {})}, v)
        struct[oid] = {"built": bk, "consistent": C, "evidence_id": ev}
        if support:
            struct[oid]["support"] = support
        if defect:
            struct[oid]["defect"] = defect + (f" -> {cause}: {owner}" if cause else "") + (f" -> part: {CAUSE_OWNER['part']}" if part_req and cause != "part" else "")
        out[oid] = {"hypotheses": {k: {x: y for x, y in r.items() if x != "row"} for k, r in H.items()}, "built": bk, "consistent": C, "chosen": chosen,
                    "status": status, "support": support, "support_rows": sup_rows, "defect": defect, "cause": cause, "owner": owner,
                    "group": p["group"], "evidence_id": ev}
        if prop:
            out[oid].update(proposal=prop, proposal_refused=p["proposal_refused"], part_request=part_req)
    wall = round(time.time() - t0, 1)
    doc = {"on_version": v, "objects": out, "routes": routes, "wall_s": wall, "jobs": len(jobs), "placement_first": placement,
           "job_wall_s": {t: r.get("wall_s") for t, r in by.items()}, "workers": workers,
           "jobs_failed": {t: r.get("error") for t, r in by.items() if r.get("error")},
           "lines": {"pose_m": SV_POS_M, "rot_deg": SV_ROT_DEG, "pen_m": SV_PEN_M, "hinge_rad": SV_HINGE_RAD, "slide_m": SV_SLIDE_M,
                     "shape_m": SV_SHAPE_M, "tilt_deg": SV_TILT_DEG, "settle_s": seconds}}
    if only is None:                                     # a revision round's partial doc is merged by structure_revise
        f = Path(room_dir) / "evidence" / "tests" / "_room" / STRUCTURE_FILE
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    if log is not None:
        log(f"structure verify: {wall} s, {len(jobs)} sub-scenes; routes " + json.dumps(routes))
    return dict(doc, kinds=kinds, structure=struct, rows=rows_out, scene=str(scene_xml))


# ───────────────────────────── agent proposals + revision loop ─────────────────────────────
# The agent proposes
# structure hypotheses (kind / parts / joints / support / leaning pose), the simulator keeps those consistent with the
# scan. structure_revise = the loop: scope by rule -> structured failure record per object -> agent proposals
# (candidates.read_proposals) -> structure_verify(proposals=, only=, prior_rows=) -> outcome back to the agent, <= rounds.
STRUCTURE_REVISION_FILE = "structure_revision.json"   # <room>/evidence/tests/_room/; reader: final report
REVISE_ROUNDS = 1          # [arbitrary] one round per P3 round (a round costs the slowest cluster sub-scene,
                           # ~27 s); the revised proposal is checked in the NEXT P3 round from the state history. run.p3 reads HARNESS_STRUCTURE_REVISE_ROUNDS


def revision_scope(doc: dict) -> dict:
    """Objects the agent is asked about (rule, no hand pick): no hypothesis consistent / not
    tested, a hypothesis the program cannot build ("needs an agent variant"), or no support hypothesis consistent.
    'unidentified' objects are NOT in scope (a static scan does not separate them; an action probe would). -> {id: why}."""
    out = {}
    for oid, r in (doc.get("objects") or {}).items():
        why = []
        if r.get("status") in ("none_consistent", "not_tested"):
            why.append(f"no hypothesis consistent with the scan ({r['status']})")
        nb = sorted(k for k, h in (r.get("hypotheses") or {}).items() if h.get("buildable") is False)
        if nb:
            why.append("hypotheses the program cannot build (needs an agent variant): " + ", ".join(nb))
        if r.get("support_rows") and not any(x.get("consistent") for x in r["support_rows"].values()):
            why.append("no support hypothesis consistent with the scan")
        if why:
            out[oid] = "; ".join(why)
    return out


def _failed(x):
    return {n: l.get("value") for n, l in ((x or {}).get("lines") or {}).items() if not l.get("pass")}


def structure_feedback(oid: str, r: dict, rows: dict | None, label: str = "", history=()) -> dict:
    """The structured failure record of one object handed to the agent: every hypothesis with its origin, buildable /
    why, consistent and the FAILED lines with their values; support rows the same; the deepest contacts after the
    as-built settle and the start overlaps (names + cm); the cause class and owner; the history of earlier proposals."""
    base = ((rows or {}).get("base") or {}).get("row") or {}
    cm = lambda dd: {k: round(100 * float(v), 1) for k, v in sorted((dd or {}).items())}
    return {"label": label, "built_kind": r.get("built"), "status": r.get("status"), "chosen": r.get("chosen"),
            "consistent": r.get("consistent"), "cause": r.get("cause"), "owner": r.get("owner"), "defect": r.get("defect"),
            "hypotheses": {k: {"origin": h.get("origin"), "buildable": h.get("buildable"), "consistent": h.get("consistent"),
                               **({"why": h.get("why")} if h.get("buildable") is False or h.get("why") else {}), "failed": _failed(h)}
                           for k, h in (r.get("hypotheses") or {}).items()},
            "support": {s: {"consistent": x.get("consistent"), "host": x.get("host"), "failed": _failed(x), **({"why": x["why"]} if x.get("why") else {}),
                            **({"scan_tilt_from_vertical_deg": (x.get("scan") or {}).get("tilt_from_vertical_deg")} if (x.get("scan") or {}).get("tilt_from_vertical_deg") is not None else {})}
                        for s, x in (r.get("support_rows") or {}).items()},
            "contacts_after_cm": cm(base.get("contacts_after")), "start_overlap_cm": cm(base.get("start_overlap")),
            "move_cm_as_built": round(100 * float(base["move_m"]), 1) if base.get("move_m") is not None else None,
            "history": list(history)}


def _routes_of(objects: dict) -> dict:
    routes = {}
    for oid, r in objects.items():
        if r.get("cause"):
            routes.setdefault(r["cause"], []).append(oid)
        if r.get("part_request") and oid not in routes.get("part", []):
            routes.setdefault("part", []).append(oid)
    return routes


def structure_revise(room_dir, first: dict, agent, rounds: int = REVISE_ROUNDS, workers: int = 4, budget_s: float = 180.0,
                     seconds: float = SV_SETTLE_S, log=None) -> dict:
    """Revision loop. first = structure_verify() of the room (programs as drawn); agent(request) -> {"proposals":
    {id: proposal}} (candidates.PROPOSAL_SCHEMA). Per round: revision_scope -> request {"round", "rounds_max", "schema",
    "lines", "objects": {id: structure_feedback + "in_scope_because"}} -> read_proposals -> structure_verify on the
    proposed objects only (earlier rows reused) -> outcome per proposal (passed = its hypothesis consistent; filed = parts
    sent to the builder) merged into the room doc. An object whose proposal passed or was only filed leaves the scope.
    Stops at: nothing in scope, no proposal, rounds, budget_s. Reads state objects[].structure.proposals (history of
    earlier P3 rounds); writes it (via the returned "structure"), tests/_room/structure.json (merged, only when a round
    ran) and tests/_room/structure_revision.json. -> dict like structure_verify + "revision" {"rounds", "decisions",
    "wall_s", "stop"}; "decisions" = rows for decisions.jsonl (the caller appends them: op propose_kind / set_relation)."""
    from harness.state import store
    from harness.kinds import candidates as K
    t0 = time.time()
    state = store.load(room_dir)
    ids = [o["id"] for o in state["objects"]]
    labels = {o["id"]: o.get("label", "") for o in state["objects"]}
    earlier = {o["id"]: list((o.get("structure") or {}).get("proposals") or []) for o in state["objects"]}   # lines of earlier P3 rounds
    hist = {}
    keep = ("on_version", "objects", "routes", "wall_s", "jobs", "placement_first", "job_wall_s", "workers", "jobs_failed", "lines")
    doc = json.loads(json.dumps({k: first.get(k) for k in keep}, default=str))
    kinds, struct, rows = dict(first.get("kinds") or {}), {k: dict(v) for k, v in (first.get("structure") or {}).items()}, dict(first.get("rows") or {})
    rec = {"rounds_max": int(rounds), "rounds": [], "decisions": [], "stop": None,
           "scope_rule": "none consistent / not tested, a hypothesis that needs an agent variant, or no support hypothesis consistent"}
    done, touched = set(), set()
    for rnd in range(1, int(rounds) + 1):
        scope = {o: w for o, w in revision_scope(doc).items() if o not in done}
        if not scope:
            rec["stop"] = "nothing in scope"
            break
        if time.time() - t0 > budget_s:
            rec["stop"] = f"budget {budget_s:.0f} s used"
            break
        req = {"round": rnd, "rounds_max": int(rounds), "schema": K.PROPOSAL_SCHEMA, "kinds": list(K.KINDS), "lines": doc.get("lines"),
               "objects": {o: dict(structure_feedback(o, doc["objects"][o], rows.get(o), labels.get(o, ""), hist.get(o, ())), in_scope_because=w,
                                   **({"history_earlier_rounds": earlier[o]} if earlier.get(o) else {}))
                           for o, w in sorted(scope.items())}}
        rd = {"round": rnd, "scope": scope, "request_objects": len(req["objects"]), "feedback": req["objects"]}   # what the agent was told
        try:
            ans = agent(req)
        except Exception as e:  # noqa: BLE001 - an agent failure ends the loop, recorded
            rd["agent_error"] = f"{type(e).__name__}: {e}"
            rec["rounds"].append(rd)
            rec["stop"] = "agent error"
            break
        rp = K.read_proposals(ans or {"proposals": {}}, ids, revisable=set(scope))
        rd.update(answer=ans, proposed=rp["ok"], refused=rp["refused"])
        if not rp["ok"]:
            rd["stop"] = "no proposal"
            rec["rounds"].append(rd)
            rec["stop"] = "no proposal"
            break
        left = max(10.0, budget_s - (time.time() - t0))
        res = structure_verify(room_dir, first["scene"], workers=workers, seconds=seconds, budget_s=left, log=log,
                               proposals=rp["ok"], only=set(rp["ok"]), prior_rows=rows)
        oc_all = {}
        for oid, prop in sorted(rp["ok"].items()):
            o_new = res["objects"].get(oid)
            if o_new is None:
                oc_all[oid] = {"tested": False, "why": "not in the built scene (no parts)"}
                done.add(oid)
                continue
            pk = prop.get("kind")
            ps = (prop.get("support") or {}).get("type")
            sname = {"lean": "lean_proposed"}.get(ps, ps)
            hk = (o_new["hypotheses"] or {}).get(pk) if pk else None
            sr = (o_new["support_rows"] or {}).get(sname) if ps else None
            oc = {"tested": True,
                  "kind": None if not pk else {"hypothesis": pk, "refused_as_already_listed": pk in (o_new.get("proposal_refused") or []),
                                               "buildable": (hk or {}).get("buildable"), "consistent": (hk or {}).get("consistent"), "failed": _failed(hk)},
                  "support": None if not ps else {"hypothesis": sname, "consistent": (sr or {}).get("consistent"), "failed": _failed(sr),
                                                  **({"why": sr["why"]} if (sr or {}).get("why") else {})},
                  "filed_to_builder": o_new.get("part_request"), "status_after": o_new["status"], "chosen_after": o_new["chosen"],
                  "support_after": o_new["support"]}
            oc["passed"] = bool((oc["kind"] and oc["kind"]["consistent"] and not oc["kind"]["refused_as_already_listed"])   # a repeat adds nothing
                                or (oc["support"] and oc["support"]["consistent"]))
            oc["filed"] = bool(oc["filed_to_builder"])
            if oc["passed"] or (oc["filed"] and not pk and not ps):
                done.add(oid)
            oc_all[oid] = oc
            doc["objects"][oid], kinds[oid], rows[oid] = o_new, res["kinds"][oid], res["rows"][oid]
            struct[oid] = dict(res["structure"][oid])
            touched.add(oid)
            hist.setdefault(oid, []).append({"round": rnd, "proposal": {k: v for k, v in prop.items() if k not in ("frames",)},
                                             "outcome": {k: oc[k] for k in ("passed", "filed", "status_after", "chosen_after", "support_after")}})
            certainty = {"chosen_by_test": "chosen_by_test", "unidentified": "candidate"}.get(o_new["status"], "estimated")
            for op, val in (("propose_kind", pk), ("set_relation", prop.get("support"))):
                if val:
                    rec["decisions"].append({"object_id": oid, "op": op, "agent": {"value": val if op == "propose_kind" else dict(val, lean=prop.get("lean"))},
                                             "code": {"value": {"passed": oc["passed"], "status": o_new["status"], "chosen": o_new["chosen"], "support": o_new["support"]},
                                                      "certainty": certainty},
                                             "final_by": "code", "reason": f"structure revision round {rnd}: proposal " + ("consistent with the scan" if oc["passed"] else "rejected by the simulator lines " + json.dumps(_failed(hk) if op == "propose_kind" else _failed(sr), ensure_ascii=False)),
                                             "evidence_ids": [o_new["evidence_id"]]})
            if oc["filed"] and not pk and not ps:
                rec["decisions"].append({"object_id": oid, "op": "propose_kind", "agent": {"value": {k: prop.get(k) for k in ("parts", "joints")}},
                                         "code": {"value": "filed to the builder (part route)", "certainty": "estimated"}, "final_by": "code",
                                         "reason": oc["filed_to_builder"][:300], "evidence_ids": [o_new["evidence_id"]]})
        doc["routes"] = _routes_of(doc["objects"])
        rd.update(outcome=oc_all, wall_s=res["wall_s"], jobs=res["jobs"], jobs_failed=res.get("jobs_failed"))
        rec["rounds"].append(rd)
    else:
        rec["stop"] = f"{rounds} round(s) done"
    for oid in touched:
        if oid in struct:
            struct[oid]["proposals"] = earlier.get(oid, []) + [       # round numbers continue over P3 rounds
                f"round {len(earlier.get(oid, [])) + h['round']}: " + json.dumps(h["proposal"], sort_keys=True, ensure_ascii=False)[:400] + " -> "
                + ("passed" if h["outcome"]["passed"] else "not consistent") + (", filed to the builder" if h["outcome"]["filed"] else "")
                + f" (status {h['outcome']['status_after']}, chosen {h['outcome']['chosen_after']})" for h in hist[oid]]
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["proposals_passed"] = sorted({o for rd in rec["rounds"] for o, oc in (rd.get("outcome") or {}).items() if oc.get("passed")})
    rec["proposals_filed"] = sorted({o for rd in rec["rounds"] for o, oc in (rd.get("outcome") or {}).items() if oc.get("filed")})
    base_dir = Path(room_dir) / "evidence" / "tests" / "_room"
    base_dir.mkdir(parents=True, exist_ok=True)
    if rec["rounds"] and touched:
        doc["revision"] = {k: rec[k] for k in ("rounds_max", "stop", "wall_s", "proposals_passed")}
        (base_dir / STRUCTURE_FILE).write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    (base_dir / STRUCTURE_REVISION_FILE).write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    if log is not None:
        log(f"structure revision: {len(rec['rounds'])} round(s), stop: {rec['stop']}, passed {rec['proposals_passed']}, {rec['wall_s']} s")
    return dict(doc, kinds=kinds, structure=struct, rows=rows, scene=first["scene"], revision=rec)
