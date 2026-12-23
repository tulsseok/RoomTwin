"""harness/skills/s8_soft_cushion/cushion.py - S8 soft cushion.

cushion mesh + photo -> a soft volume (MuJoCo flexcomp grid, dim 3) with Young modulus E and mass, plus a binding of
the VISIBLE mesh to that volume so the drawn cushion is the generated mesh, not a box (no primitives as
props). Starts from: twin/parts/library.py soft_cushion (regular grid; the closed-proxy path gave no
well-conditioned flex), a press-tested soft block recipe (E 5 kPa, nu 0.3, damping 0.005),
and the rule that the visible and collision skins must not pierce each other.
What sets E: a load with a known force and a seen indent (young_from_indent, provenance rest_inverse) - a cushion at
rest under its own weight does not identify E (self-compression rho g h^2 / 2E is under 1 mm for foam), so without
such a load E is the class prior (provenance prior_estimated). Mass = mesh volume x class density (prior) unless given.
The kind "soft" is NOT chosen here: this builds the soft variant; S3 tests it against the photo.
0 model calls; mujoco 4.x + numpy (+ trimesh for mesh files).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

G = 9.81
YOUNG, POISSON = 5000.0, 0.3                     # press-tested soft block recipe
DAMP = 0.02                                      # with 0.005 a pillow at rest then jitters at 1-2 cm/s for good
#                                                  (measured); 0.02 -> 0.4-0.75 cm/s; 0.1 -> solver
#                                                  warning "flex stiffness ill-conditioned". [chosen from this measurement]
STIFF_CONTACT = ' solref="0.004 1" solimp="0.99 0.999 0.0001"'   # stiff contact: with the
#                                                  default soft contact a 10 N plate sinks 2.2x the elastic answer
#                                                  into the vertex contacts themselves (measured); stiff: 1.3x
RADIUS, MARGIN = 0.008, 0.005                    # same contact distance as S7 (pillows lie on bedding)
SPACING = 0.06                                   # library.soft_cushion default
MIN_COUNT = 3                                    # at least 3 vertices per axis (a 2-layer block cannot bulge)
DENSITY = {"pillow": 15.0, "cushion": 35.0}      # kg / m^3 [prior; a bed pillow of 0.65 kg / 0.047 m^3 = 13.7]
E_RANGE = (5e2, 5e5)
PEN = 0.005


def mesh_box(vertices):
    """Axis-aligned box of the cushion mesh in its own frame -> (lo, size)."""
    V = np.asarray(vertices, float)
    lo, hi = V.min(0), V.max(0)
    return lo, hi - lo


def mesh_volume(vertices, faces):
    V, F = np.asarray(vertices, float), np.asarray(faces, int)
    return float(abs(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()) / 6.0)


def young_from_indent(force_N, height_m, area_m2, indent_m):
    """Flat press, free sides: delta = F h / (E A)  ->  E. For a seen load on the cushion (provenance rest_inverse)."""
    E = force_N * height_m / (area_m2 * indent_m)
    if not E_RANGE[0] <= E <= E_RANGE[1]:
        raise ValueError(f"E = {E:g} Pa outside {E_RANGE}: check the load / indent")
    return E


def counts(size, spacing=SPACING):
    return [max(MIN_COUNT, int(round(s / spacing)) + 1) for s in size]


def volume_fragment(name, size, pos, mass, young=YOUNG, poisson=POISSON, damping=DAMP, spacing=SPACING,
                    radius=RADIUS, margin=MARGIN, friction=0.6, rgba="0.9 0.88 0.8 1", condim=3, quat=None, stiff_contact=True):
    """-> (flexcomp XML string, meta). size = (w, d, h) of the grid, pos = its CENTRE. The grid is shrunk by the
    collision radius on every side so the collision skin (vertex spheres of `radius`) coincides with the box of the
    visible mesh, not `radius` outside it (otherwise the visible and collision skins pierce)."""
    if not E_RANGE[0] <= young <= E_RANGE[1]:
        raise ValueError(f"young {young:g} outside {E_RANGE}")
    n = counts(size, spacing)
    sp0 = min(size[i] / (n[i] - 1) for i in range(3))
    if 2 * (radius + margin) >= 0.8 * sp0:                  # MuJoCo: spacing must exceed the contact size (small cushions)
        radius, margin = min(radius, 0.2 * sp0), min(margin, 0.15 * sp0)
    inner = [s - 2 * radius for s in size]
    sp = [inner[i] / (n[i] - 1) for i in range(3)]
    q = f' quat="{" ".join(f"{v:.6f}" for v in quat)}"' if quat is not None else ""
    xml = (f'<flexcomp name="{name}" type="grid" dim="3" count="{n[0]} {n[1]} {n[2]}" '
           f'spacing="{sp[0]:.10f} {sp[1]:.10f} {sp[2]:.10f}" radius="{radius}" mass="{mass:.6g}" '
           f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}"{q} rgba="{rgba}">'
           f'<elasticity young="{young:g}" poisson="{poisson}" damping="{damping}"/>'
           f'<contact condim="{condim}" margin="{margin}" selfcollide="none" friction="{friction} 0.005 0.0001"{STIFF_CONTACT if stiff_contact else ""}/></flexcomp>')
    meta = {"name": name, "size": [float(s) for s in size], "inner": inner, "count": n, "spacing": sp,
            "n_vert": n[0] * n[1] * n[2], "mass_kg": float(mass), "young_Pa": float(young), "poisson": poisson,
            "radius": radius, "margin": margin, "friction": friction}
    return xml, meta


def variant_from_mesh(name, vertices, faces, pos, cls="cushion", mass=None, young=None, spacing=SPACING, **kw):
    """Cushion mesh (own frame, metres) placed with its box CENTRE at pos -> (fragment, meta, bind). mass None ->
    mesh volume x DENSITY[cls] (prior_estimated); young None -> YOUNG (prior_estimated)."""
    lo, size = mesh_box(vertices)
    prov = {"mass": "measured" if mass is not None else "prior_estimated",
            "E": "rest_inverse" if young is not None else "prior_estimated"}
    vol = mesh_volume(vertices, faces)
    if mass is None:
        mass = max(vol, 0.3 * float(np.prod(size))) * DENSITY[cls]     # an open / thin scan mesh -> at least 30 % of its box
    frag, meta = volume_fragment(name, size, pos, mass, YOUNG if young is None else young, spacing=spacing, **kw)
    meta.update(provenance=prov, mesh_volume_m3=vol, cls=cls)
    return frag, meta, bind_visual(vertices, meta, lo)


# ---------------------------------------------------------------- visible mesh bound to the volume
def grid_points(meta, pos=(0, 0, 0)):
    """Vertex positions of the flexcomp grid at build time, in flexcomp order (x outer, y, z inner)."""
    n, sp = meta["count"], meta["spacing"]
    ax = [(np.arange(n[i]) - (n[i] - 1) / 2) * sp[i] for i in range(3)]
    X, Y, Z = np.meshgrid(ax[0], ax[1], ax[2], indexing="ij")
    return np.c_[X.ravel(), Y.ravel(), Z.ravel()] + np.asarray(pos, float)


def bind_visual(vertices, meta, lo=None):
    """Trilinear weights of every visible-mesh vertex on the grid cells (extrapolating in the outer `radius` shell).
    -> {"idx": (n, 8) grid vertex indices, "w": (n, 8) weights}. Reader: deform_visual (build_blend / S12 renders and
    the pierce check draw the generated mesh in the settled shape)."""
    V = np.asarray(vertices, float)
    lo = V.min(0) if lo is None else np.asarray(lo, float)
    n, sp = np.asarray(meta["count"]), np.asarray(meta["spacing"])
    centre = lo + np.asarray(meta["size"]) / 2
    g = (V - centre) / sp + (n - 1) / 2.0                  # continuous grid coordinate
    i0 = np.clip(np.floor(g).astype(int), 0, n - 2)
    t = g - i0                                             # may be < 0 or > 1 in the shell: linear extrapolation
    idx, w = np.empty((len(V), 8), int), np.empty((len(V), 8))
    k = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx[:, k] = ((i0[:, 0] + dx) * n[1] + (i0[:, 1] + dy)) * n[2] + (i0[:, 2] + dz)
                w[:, k] = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                k += 1
    return {"idx": idx, "w": w}


def deform_visual(bind, flex_verts):
    return np.einsum("nk,nkd->nd", bind["w"], np.asarray(flex_verts, float)[bind["idx"]])


def flex_verts(m, d, name):
    import mujoco
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name)
    if f < 0:
        raise KeyError(name)
    a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
    return d.flexvert_xpos[a:a + n].copy()


def pierce_count(points, boxes, radius=0.0, pen=PEN):
    """Points (visible-mesh vertices, or flex vertices with their collision radius) deeper than `pen` inside static
    axis-aligned boxes [(centre, half sizes)]."""
    P = np.asarray(points, float)
    out = np.full(len(P), np.inf)
    for c, h in boxes:
        q = np.abs(P - np.asarray(c, float)) - np.asarray(h, float)
        out = np.minimum(out, np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0))
    return int((out - radius < -pen).sum())


# ---------------------------------------------------------------- closed-form press fixture (static_deflection.press)
def press_xml(size, young, mass=None, poisson=0.0, spacing=None, radius=0.002, dt=0.002):
    """A soft block on a floor under a rigid plate that covers its whole top; plate and floor contacts are
    frictionless (condim 1) so the sides are free and delta = F h / (E A) holds. poisson 0 by default for the same
    reason. Not a room part."""
    w, d, h = size
    mass = 30.0 * w * d * h if mass is None else mass
    frag, meta = volume_fragment("block", size, (0, 0, h / 2 + 0.0005), mass, young, poisson, DAMP,
                                 spacing or max(min(size) / 3, 0.02), radius, 0.0, condim=1)
    xml = f"""<mujoco model="s8_press"><option timestep="{dt}" integrator="discrete" solver="Newton" iterations="80"/>
<worldbody><geom name="floor" type="plane" size="3 3 0.1" condim="1"/>{frag}
<body name="plate" pos="0 0 {h + 0.0005 + 0.01 + 0.001:.5f}" gravcomp="1">
 <joint name="plate_z" type="slide" axis="0 0 1" damping="{2 * math.sqrt(young * w * d / h * 0.2):.4g}"/>
 <geom name="plate_geom" type="box" size="{w / 2 + 0.05:.4f} {d / 2 + 0.05:.4f} 0.01" mass="0.2" condim="1"/>
</body></worldbody></mujoco>"""
    return xml, meta


def press_measure(xml, force_N, settle_s=1.0, hold_s=3.0, touch_N=None):
    """-> {"deflection_m", "height_m", "plate_travel_m", "max_speed", "nan"}. deflection = change of the block's own
    height (mean z of the top vertex layer minus the bottom layer) between a light touch load and force_N, scaled to
    the full force - the difference of two static states, so self-weight and the compliance of the two soft contacts
    (plate travel includes them) cancel. height_m = the elastic height the formula's h refers to (grid height)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "plate")
    qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "plate_z")])
    touch = 0.02 * force_N if touch_N is None else touch_N
    dt = m.opt.timestep
    mujoco.mj_forward(m, d)
    z_build = flex_verts(m, d, "block")[:, 2]
    top, bot = z_build >= z_build.max() - 1e-6, z_build <= z_build.min() + 1e-6
    h_el = float(z_build.max() - z_build.min())

    def hold(F, T):
        tail = []
        for k in range(int(T / dt)):
            d.xfrc_applied[pb, 2] = -F
            mujoco.mj_step(m, d)
            if (int(T / dt) - k) * dt <= 0.2:
                z = flex_verts(m, d, "block")[:, 2]
                tail.append((float(z[top].mean() - z[bot].mean()), float(d.qpos[qa])))
        return np.mean(tail, 0)
    hold(touch, settle_s)
    h0, z0 = hold(touch, 1.0)
    h1, z1 = hold(force_N, hold_s)
    return {"deflection_m": float((h0 - h1) * force_N / (force_N - touch)), "height_m": h_el,
            "plate_travel_m": float(z0 - z1), "max_speed": float(np.abs(d.qvel).max()),
            "nan": bool(not np.isfinite(d.qpos).all())}


def add_to_scene(scene_xml, fragment):
    root = ET.fromstring(scene_xml)
    root.find("worldbody").append(ET.fromstring(fragment))
    return ET.tostring(root, encoding="unicode")


def state_patch(object_id, meta, evidence_id=None):
    """Patch for store.apply_patch(room, "physics", ...): the soft VARIANT (kind soft, kind_status candidate)."""
    def val(v, p):
        r = {"v": float(v), "provenance": p}
        if evidence_id:
            r["evidence_id"] = evidence_id
        return r
    pv = meta.get("provenance", {})
    return [{"path": ["objects", object_id, "kind"], "value": "soft"},
            {"path": ["objects", object_id, "kind_status"], "value": "candidate"},
            {"path": ["objects", object_id, "physics"],
             "value": {"mass": val(meta["mass_kg"], pv.get("mass", "prior_estimated")),
                       "E": val(meta["young_Pa"], pv.get("E", "prior_estimated")),
                       "friction": val(meta["friction"], "prior_estimated")}}]
