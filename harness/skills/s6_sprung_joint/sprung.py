"""harness/skills/s6_sprung_joint/sprung.py - S6 sprung articulation.

joint from S2 / S5 + the photographed rest state -> stiffness, springref, damping of that joint, in SI units
(N m / rad, rad, N m s / rad for a hinge; N / m, m, N s / m for a slide). The part library has
no joint stiffness, so the numbers come from closed-form rigid-body relations only:
  inertia about the joint  I   = M[dof, dof] of the MuJoCo mass matrix at the rest pose (joint_inertia)
  gravity load at rest     tau = qfrc_bias[dof] at the rest pose with zero velocity (gravity_load)
  stiffness                k   = I w^2, w = SETTLE_WT / t_close  (2 % settling of a critically damped return)
  damping                  c   = 2 zeta sqrt(k I)
  springref                q0  = q_rest + tau / k   (the spring holds the photographed rest pose against gravity)
The kind "sprung" is NOT chosen here: this skill builds the sprung variant; S3 runs the behaviour
test against the photo and sets kind_status. Values fitted here have provenance "prior_estimated" unless t_close came
from a measurement the caller names (then "test_fit").
0 model calls; needs mujoco + numpy (MuJoCo python: harness/runner/base.py MUJOCO_PYTHON).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

SETTLE_WT = 5.83          # w t at which (1 + w t) e^{-w t} = 0.02 (critically damped, 2 % of the start angle)
T_CLOSE_DEFAULT = 1.5     # s [arbitrary] self-closing time when the caller gives none -> provenance prior_estimated
ZETA_DEFAULT = 1.0        # critically damped: closes without swinging through the frame
K_RANGE = (1e-4, 1e5)     # refuse values outside (a typo guard, not a physical claim)


def _mj():
    import mujoco
    return mujoco


def _joint(m, name):
    mj = _mj()
    j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
    if j < 0:
        raise KeyError(f"joint '{name}' not in the model")
    if int(m.jnt_type[j]) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
        raise ValueError(f"joint '{name}' is not a hinge / slide")
    return j, int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j])


def joint_inertia(model, joint, q_rest=None):
    """Effective inertia seen by the joint (diagonal of the mass matrix; includes armature) at q_rest."""
    mj = _mj()
    j, dof, qadr = _joint(model, joint)
    d = mj.MjData(model)
    if q_rest is not None:
        d.qpos[qadr] = q_rest
    mj.mj_forward(model, d)
    e, out = np.zeros(model.nv), np.zeros(model.nv)
    e[dof] = 1.0
    mj.mj_mulM(model, d, out, e)                       # M e_dof (works on MuJoCo 3 and 4; 4 has no dense qM)
    return float(out[dof])


def gravity_load(model, joint, q_rest=0.0):
    """Generalised gravity force the spring must cancel at q_rest (sign: + pushes q up). Spring force of the joint
    itself is removed so a model that already carries a stiffness gives the same number."""
    mj = _mj()
    j, dof, qadr = _joint(model, joint)
    d = mj.MjData(model)
    d.qpos[qadr] = q_rest
    d.qvel[:] = 0
    mj.mj_forward(model, d)
    return float(-d.qfrc_bias[dof])


def fit_spring(inertia, q_rest=0.0, gravity=0.0, t_close=None, zeta=ZETA_DEFAULT, measured=False):
    """Closed form (module docstring). inertia > 0. gravity = gravity_load(...) at q_rest.
    -> {"stiffness", "damping", "springref", "provenance", "inputs"}"""
    if not (inertia > 0 and math.isfinite(inertia)):
        raise ValueError("inertia must be > 0")
    est = t_close is None
    t = T_CLOSE_DEFAULT if est else float(t_close)
    if t <= 0 or zeta < 0:
        raise ValueError("t_close > 0 and zeta >= 0")
    w = SETTLE_WT / t
    k = inertia * w * w
    if not K_RANGE[0] <= k <= K_RANGE[1]:
        raise ValueError(f"stiffness {k:g} outside {K_RANGE}")
    c = 2.0 * zeta * math.sqrt(k * inertia)
    return {"stiffness": k, "damping": c, "springref": q_rest - gravity / k,
            "provenance": "test_fit" if (measured and not est) else "prior_estimated",
            "inputs": {"inertia": inertia, "q_rest": q_rest, "gravity": gravity, "t_close": t, "zeta": zeta,
                       "t_close_is_default": est}}


def fit_from_ringdown(inertia, period_s, envelope_tau_s=None, q_rest=0.0, gravity=0.0):
    """Inverse of the test formulas, for a joint whose free swing was measured (a video or an S3 trial):
    damped period T_d and amplitude envelope tau -> c = 2 I / tau, k = I (w_d^2 + 1 / tau^2). provenance test_fit."""
    wd = 2 * math.pi / period_s
    a = 0.0 if envelope_tau_s is None else 1.0 / envelope_tau_s
    k = inertia * (wd * wd + a * a)
    return {"stiffness": k, "damping": 2 * inertia * a, "springref": q_rest - gravity / k, "provenance": "test_fit",
            "inputs": {"inertia": inertia, "period_s": period_s, "envelope_tau_s": envelope_tau_s}}


def apply_to_mjcf(xml_text, joint, stiffness, damping, springref):
    """Write the three values on <joint name=joint> of an MJCF string (the one place they are written; the same
    values go to state objects[].joints[] through state_patch). Returns the new MJCF string."""
    root = ET.fromstring(xml_text)
    hit = [e for e in root.iter("joint") if e.get("name") == joint]
    if len(hit) != 1:
        raise KeyError(f"joint '{joint}': {len(hit)} matches in the MJCF")
    hit[0].set("stiffness", f"{stiffness:.9g}")
    hit[0].set("damping", f"{damping:.9g}")
    hit[0].set("springref", f"{springref:.9g}")
    return ET.tostring(root, encoding="unicode")


def sprung_variant(xml_text, joint, q_rest=0.0, t_close=None, zeta=ZETA_DEFAULT, measured=False):
    """The whole skill in one call: MJCF with the joint -> (MJCF of the sprung variant, fit dict). The fit dict also
    carries "angle_unit" = the unit the MJCF compiler reads springref in (degrees unless <compiler angle="radian">);
    state values stay in rad / m."""
    mj = _mj()
    m = mj.MjModel.from_xml_string(xml_text)
    I = joint_inertia(m, joint, q_rest)
    g = gravity_load(m, joint, q_rest)
    fit = fit_spring(I, q_rest, g, t_close, zeta, measured)
    j, _, _ = _joint(m, joint)
    hinge = int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE)
    comp = ET.fromstring(xml_text).find("compiler")
    radian = comp is not None and comp.get("angle") == "radian"
    ref = fit["springref"] if (radian or not hinge) else math.degrees(fit["springref"])
    fit["angle_unit"] = "rad" if (radian or not hinge) else "deg"
    return apply_to_mjcf(xml_text, joint, fit["stiffness"], fit["damping"], ref), fit


def ringdown(xml_text, joint, q_start, t_end=None, dt=None):
    """Tool for S3 and the tests: release the joint from q_start (rad / m, relative to qpos 0) at zero
    speed and read the free response. -> {"period_s", "envelope_tau_s", "overshoot", "t_settle_2pct_s", "q_end",
    "n_peaks"}; period / tau are None when the swing has fewer than 3 same-side peaks (over-damped)."""
    mj = _mj()
    m = mj.MjModel.from_xml_string(xml_text)
    if dt:
        m.opt.timestep = dt
    j, dof, qadr = _joint(m, joint)
    d = mj.MjData(m)
    d.qpos[qadr] = q_start
    mj.mj_forward(m, d)
    k, I = float(m.jnt_stiffness[j]), joint_inertia(m, joint, q_start)
    if t_end is None:
        t_end = 12 * 2 * math.pi * math.sqrt(I / k) if k > 0 else 10.0
        c = float(m.dof_damping[dof])
        if c > 0:                                          # long enough to read the equilibrium from the tail
            t_end = min(max(t_end, 8 * 2 * I / c), 120.0)
    n = int(t_end / m.opt.timestep)
    q = np.empty(n)
    for i in range(n):
        mj.mj_step(m, d)
        q[i] = d.qpos[qadr]
    t = (np.arange(n) + 1) * m.opt.timestep
    tail = max(1, n // 20)
    q_eq = float(q[-tail:].mean()) if (damped := float(m.dof_damping[dof]) > 0) else float((q.max() + q.min()) / 2)
    x = q - q_eq
    a0 = q_start - q_eq
    idx = [i for i in range(1, n - 1) if x[i] > x[i - 1] and x[i] >= x[i + 1] and x[i] * a0 > 0
           and abs(x[i]) > 1e-4 * abs(a0)]
    tp = [float(np.interp(0, [x[i] - x[i - 1], x[i + 1] - x[i]], [t[i] - m.opt.timestep / 2, t[i] + m.opt.timestep / 2]))
          if (x[i] - x[i - 1]) != (x[i + 1] - x[i]) else float(t[i]) for i in idx] if a0 > 0 else None
    if a0 < 0:                                              # same-side peaks are minima when released below
        idx = [i for i in range(1, n - 1) if x[i] < x[i - 1] and x[i] <= x[i + 1] and abs(x[i]) > 1e-4 * abs(a0)]
        tp = [float(t[i]) for i in idx]
    period = tau = None
    if tp and len(tp) >= 3:
        period = float((tp[-1] - tp[0]) / (len(tp) - 1))
        amp = np.abs(x[idx])
        if damped and amp[0] > amp[-1] > 0:
            tau = float(-1.0 / np.polyfit(np.asarray(tp), np.log(amp), 1)[0])
    over = float(max(0.0, (-x * np.sign(a0)).max()) / abs(a0)) if a0 else 0.0
    out_band = np.nonzero(np.abs(x) > 0.02 * abs(a0))[0]
    t_settle = float(t[out_band[-1]]) if len(out_band) and out_band[-1] < n - 1 else (0.0 if not len(out_band) else None)
    return {"period_s": period, "envelope_tau_s": tau, "overshoot": over, "t_settle_2pct_s": t_settle,
            "q_end": float(q[-1]), "q_eq": q_eq, "n_peaks": len(idx)}


def test_door_xml(inertia, stiffness=0.0, damping=0.0, springref=0.0, gravity=False, dt=0.001):
    """A door-shaped test body with a vertical hinge whose inertia about the hinge is exactly `inertia` (explicit
    <inertial>), for the closed-form lines period.torsion_spring / time_constant.damped_rotation /
    static_deflection.spring_angle. Radians. A test fixture, not a room part."""
    g = "0 0 -9.81" if gravity else "0 0 0"
    return f"""<mujoco model="s6_test_door"><compiler angle="radian"/>
<option timestep="{dt}" gravity="{g}" integrator="implicitfast"/>
<worldbody><body name="door" pos="0 0 1">
 <joint name="hinge" type="hinge" axis="0 0 1" stiffness="{stiffness:.9g}" damping="{damping:.9g}" springref="{springref:.9g}"/>
 <inertial pos="0.3 0 0" mass="1" diaginertia="{inertia:.9g} {inertia:.9g} {max(inertia - 0.09, 1e-6):.9g}"/>
</body></worldbody></mujoco>"""


def state_patch(object_id, joints_now, joint, fit):
    """Patch for harness.state.store.apply_patch(room, "physics", patch): the joint row gets stiffness / damping /
    springref (schema objects[].joints[]; readers build_mjcf, S3). joints_now = the object's current joints list."""
    rows = [dict(r) for r in joints_now]
    hit = [r for r in rows if r.get("name") == joint]
    if len(hit) != 1:
        raise KeyError(f"object {object_id}: joint '{joint}' has {len(hit)} rows in state")
    hit[0].update(stiffness=float(fit["stiffness"]), damping=float(fit["damping"]), springref=float(fit["springref"]))
    return [{"path": ["objects", object_id, "joints"], "value": rows}]
