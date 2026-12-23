"""Check helpers of the part library, also read by the harness at run time (0 model calls; MuJoCo 4 python).

Overlap / hit = a pair of collision geoms (contype | conaffinity != 0) on different bodies with signed distance
< HIT_TOL, measured by mujoco.mj_geomDistance (NOT by the contact list: MuJoCo makes no contacts between a body and its
parent or between two static bodies, so a contact-list check cannot see those overlaps). HIT_TOL = -1e-4 m (the overlap
rule: dist < -0.1 mm). Sweep = kinematic: one joint at a time over
N_SWEEP samples of its range (unlimited hinge 0..360 deg), every other joint at 0.
"""

from __future__ import annotations

import numpy as np

import mujoco

HIT_TOL = -1e-4
N_SWEEP = 41
DISTMAX = 0.01


def load(xml_path):
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def top_name(m, body_id: int) -> str:
    n = m.body(body_id).name or ""
    return n.split("/", 1)[0] if body_id else "world"


def colliders(m) -> np.ndarray:
    return np.array([g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g])], int)


def world_aabb(m, d, geoms):
    """(lo, hi) per geom; planes get +-inf."""
    lo = np.empty((len(geoms), 3))
    hi = np.empty((len(geoms), 3))
    for k, g in enumerate(geoms):
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            lo[k], hi[k] = -np.inf, np.inf
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        ctr = d.geom_xpos[g] + R @ c
        ext = np.abs(R) @ h
        lo[k], hi[k] = ctr - ext, ctr + ext
    return lo, hi


def pair_hits(m, d, A, B, allow, pad=1e-3):
    """Hits between geom sets A and B (allow(ga, gb) -> bool filters pairs). -> list (dist, ga, gb)."""
    loA, hiA = world_aabb(m, d, A)
    loB, hiB = world_aabb(m, d, B)
    ov = np.all((loA[:, None, :] - pad <= hiB[None, :, :]) & (loB[None, :, :] - pad <= hiA[:, None, :]), axis=2)
    out = []
    ft = np.zeros(6)
    for i, j in zip(*np.nonzero(ov)):
        ga, gb = int(A[i]), int(B[j])
        if ga == gb or not allow(ga, gb):
            continue
        dist = mujoco.mj_geomDistance(m, d, ga, gb, DISTMAX, ft)
        if dist < HIT_TOL:
            out.append((float(dist), ga, gb))
    return out


def subtree(m, body_id: int) -> set:
    s = {body_id}
    for b in range(body_id + 1, m.nbody):
        if m.body_parentid[b] in s:
            s.add(b)
    return s


def sweep_values(m, j):
    if m.jnt_limited[j]:
        lo, hi = m.jnt_range[j]
    else:
        lo, hi = 0.0, 2 * np.pi
    return np.linspace(lo, hi, N_SWEEP)


def hinge_slide_joints(m):
    return [j for j in range(m.njnt) if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]


def sweep(m, d, j, others, allow):
    """Sweep joint j alone; hits between its moving subtree's colliders and `others` (geom ids). -> list of
    (q, dist, ga, gb) per hit (dedup by pair, worst dist kept)."""
    qa = m.jnt_qposadr[j]
    mov = subtree(m, int(m.jnt_bodyid[j]))
    cols = colliders(m)
    A = np.array([g for g in cols if m.geom_bodyid[g] in mov], int)
    B = np.array([g for g in others if m.geom_bodyid[g] not in mov], int)
    worst = {}
    q0 = d.qpos.copy()
    for q in sweep_values(m, j):
        d.qpos[:] = q0
        d.qpos[qa] = q
        mujoco.mj_kinematics(m, d)
        for dist, ga, gb in pair_hits(m, d, A, B, allow) if len(A) and len(B) else []:
            k = (ga, gb)
            if k not in worst or dist < worst[k][1]:
                worst[k] = (float(q), dist, ga, gb)
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    return list(worst.values())


def gname(m, g) -> str:
    return m.geom(g).name or f"geom{g}"


def set_open(m, d, frac=0.7):
    for j in hinge_slide_joints(m):
        qa = m.jnt_qposadr[j]
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            d.qpos[qa] = lo + frac * (hi - lo)
        else:
            d.qpos[qa] = np.radians(45)
    mujoco.mj_forward(m, d)


def render_pair(m, d, png, lookat, dist, az=65.0, el=-20.0, size=(640, 480)):
    """Closed | joints at 70 % of range, side by side, one PNG."""
    from PIL import Image

    r = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    q0 = d.qpos.copy()
    mujoco.mj_forward(m, d)
    r.update_scene(d, cam)
    a = r.render().copy()
    set_open(m, d)
    r.update_scene(d, cam)
    b = r.render().copy()
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    im = Image.new("RGB", (2 * size[0] + 8, size[1]), (255, 255, 255))
    im.paste(Image.fromarray(a), (0, 0))
    im.paste(Image.fromarray(b), (size[0] + 8, 0))
    im.save(png)
    r.close()


def object_bounds(m, d, prefix=None):
    cols = [g for g in colliders(m) if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)
            and (prefix is None or top_name(m, m.geom_bodyid[g]) == prefix)]
    lo, hi = world_aabb(m, d, np.array(cols, int))
    return lo.min(0), hi.max(0)
