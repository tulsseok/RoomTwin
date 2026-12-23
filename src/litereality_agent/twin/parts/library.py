"""Part library.

Every public function returns a `model.Part` = bodies + joints + colliders + explicit mass / inertia + the source of every
number (caller argument / library default / code). No scene names, coordinates or per-scene constants: a room is made by
listing these functions with measured arguments in room_params.json (writer.py).

Local frame of every part: origin at the bottom centre of the footprint box (w along x, d along y, h along z); the FRONT
is the -y face. `d` is the overall depth INCLUDING doors / fronts (the depth a box measured on the scan holds).

Geometry rules (general):
- A door / flap / sash pivots on its FRONT outer edge. Rotating about that edge, no point of the leaf enters the space
  behind its own front plane outside its own column, so a leaf cannot hit its carcass or a neighbour front in the same
  plane (it can hit what stands in front of or beside the unit: that is a room question for the playground).
- Drawer boxes keep a stated clearance to every carcass panel; travel is a stated fraction of the box depth.
- Caster wheels collide as a SPHERE (measured: a wide
  cylinder scrapes the floor when the caster turns, the chair did not roll); the visual wheel is a cylinder.
Default numbers below are library values (stated estimates, [arbitrary] unless a source is written).
"""

from __future__ import annotations

import math

import numpy as np

from litereality_agent.room_ops.export.mujoco_scene import (MATERIALS, SOFT_DAMPING, SOFT_MARGIN_M, SOFT_RADIUS_M, TIMESTEP,
                                                             _checked_props,
                                                             mesh_mass, mesh_volume)

from .model import Body, Flex, Joint, Part, box, capsule, cyl, part_function, qmul, qx, qy, qz, sphere

# ── library defaults (stated estimates) ─────────────────────────────────────────────────────────────────────────────
PANEL_T = 0.018           # carcass board (18 mm chipboard, common kitchen carcass)
FRONT_T = 0.019           # door / drawer front
FRONT_GAP = 0.002         # front back face -> carcass front edge
REVEAL = 0.003            # gap between neighbouring fronts
DRAWER_SIDE_CLR = 0.012   # drawer box side -> carcass side (runner space)
DRAWER_V_CLR = 0.006      # drawer box -> panel above / below
DRAWER_BACK_CLR = 0.010
DRAWER_TRAVEL = 0.8       # fraction of the box depth
DRAWER_BOX_T = 0.012
J_DOOR = dict(damping=0.5, frictionloss=0.1, armature=0.01)
J_DRAWER = dict(damping=5.0, frictionloss=0.5, armature=0.05)
J_SMALL = dict(damping=0.01, frictionloss=0.002, armature=0.001)   # knobs: armature against small-joint blow-up (playground action 3)
J_SOURCE = "library default joint values (stated estimates, arbitrary)"
HANDLE_R = 0.006
# Contact time constant of soft items = 2 x the room timestep (MuJoCo's documented lower bound for a stable solref).
# POST-HOC: with MuJoCo's default 0.02 s a sheet / cushion dropped 0.30 m onto the floor went 5-6 mm
# BELOW the floor plane at impact (t = 0.264 s) before resting at the contact distance; 0.004 s -> lowest vertex +1-2 mm.
SOFT_SOLREF = (2 * TIMESTEP, 1.0)


def _j(name, type_, axis, rng, vals, pos=(0.0, 0.0, 0.0)) -> Joint:
    return Joint(name, type_, tuple(float(a) for a in axis), tuple(pos), None if rng is None else tuple(float(r) for r in rng),
                 source=J_SOURCE, **vals)


def _pull(body: Body, name: str, x: float, z: float, length: float, vertical: bool, y_face: float,
          proud: float = 0.03) -> None:
    """Bar handle in front of a front whose outer face is the plane y = y_face (the bar stands `proud` in front)."""
    yb = y_face - proud
    if vertical:
        a, b = (x, yb, z - length / 2), (x, yb, z + length / 2)
    else:
        a, b = (x - length / 2, yb, z), (x + length / 2, yb, z)
    body.add(capsule(f"{name}_bar", a, b, HANDLE_R))
    for p in (a, b):
        body.add(capsule(f"{name}_post{len(body.geoms)}", (p[0], y_face - 0.001, p[2]), (p[0], yb, p[2]), HANDLE_R * 0.8))


# ── sub-builders (bodies, not parts) ────────────────────────────────────────────────────────────────────────────────


def _carcass(b: Body, w, d, h, *, y_front, t=PANEL_T, back=True, bottom=True, top=True, plinth=0.0, shelves=(),
             dividers_x=(), shelf_setback=0.0, mat="carcass", phys="engineered_wood"):
    """Panels of an open-front box spanning y in [y_front, d/2] into body `b`."""
    yb = d / 2.0
    cd = yb - y_front
    if cd <= 2 * t:
        raise ValueError(f"carcass depth {cd:.3f} m too small")
    inner_w = w - 2 * t
    yc = (y_front + yb) / 2
    b.add(box("side_l", (-w / 2 + t / 2, yc, h / 2), (t, cd, h), mat, phys))
    b.add(box("side_r", (w / 2 - t / 2, yc, h / 2), (t, cd, h), mat, phys))
    back_t = t if back else 0.0
    if back:
        b.add(box("back", (0, yb - t / 2, (plinth + h) / 2), (inner_w, t, h - plinth), mat, phys))
    zb = plinth + (t if bottom else 0.0)
    zt = h - (t if top else 0.0)
    if bottom:
        b.add(box("bottom", (0, (y_front + yb - back_t) / 2, plinth + t / 2), (inner_w, cd - back_t, t), mat, phys))
    if top:
        b.add(box("top", (0, (y_front + yb - back_t) / 2, h - t / 2), (inner_w, cd - back_t, t), mat, phys))
    if plinth > 0:
        b.add(box("plinth", (0, y_front + 0.05 + t / 2, plinth / 2), (inner_w, t, plinth), mat, phys))
    for i, z in enumerate(shelves):
        if not (zb + t / 2 <= z <= zt - t / 2):
            raise ValueError(f"shelf at z={z} outside the carcass interior [{zb}, {zt}]")
        y0 = y_front + shelf_setback
        b.add(box(f"shelf{i}", (0, (y0 + yb - back_t) / 2, z), (inner_w - 0.002, yb - back_t - y0, t), mat, phys))
    for i, x in enumerate(dividers_x):
        if not (-inner_w / 2 + t / 2 <= x <= inner_w / 2 - t / 2):
            raise ValueError(f"divider at x={x} outside the carcass interior")
        b.add(box(f"divider{i}", (x, (y_front + yb - back_t) / 2, (zb + zt) / 2), (t, cd - back_t, zt - zb), mat, phys))
    return zb, zt


def _leaf(name, w, h, t, hinge, rng, *, mat="front", phys="engineered_wood", handle=True, joint_vals=J_DOOR,
          mass_rule=("solid",)) -> Body:
    """A door / flap leaf as a body whose origin is the pivot on the FRONT outer edge (leaf behind it: local y in [0, t]).
    hinge left / right: vertical axis, leaf in x [0, w] / [-w, 0], z [0, h]; top: horizontal axis, leaf z [-h, 0],
    x [-w/2, w/2]; bottom: leaf z [0, h]. Opening turns the free edge toward -y (out of the unit)."""
    b = Body(name, mass_rule=mass_rule)
    if hinge == "left":
        b.add(box("panel", (w / 2, t / 2, h / 2), (w, t, h), mat, phys))
        axis = (0, 0, -1)
        hx, hz, vert = w - 0.05, h * 0.5, True
    elif hinge == "right":
        b.add(box("panel", (-w / 2, t / 2, h / 2), (w, t, h), mat, phys))
        axis = (0, 0, 1)
        hx, hz, vert = -(w - 0.05), h * 0.5, True
    elif hinge == "top":
        b.add(box("panel", (0, t / 2, -h / 2), (w, t, h), mat, phys))
        axis = (-1, 0, 0)
        hx, hz, vert = 0.0, -(h - 0.04), False
    elif hinge == "bottom":
        b.add(box("panel", (0, t / 2, h / 2), (w, t, h), mat, phys))
        axis = (1, 0, 0)
        hx, hz, vert = 0.0, h - 0.04, False
    else:
        raise ValueError(f"hinge {hinge!r} not in left/right/top/bottom")
    b.joints.append(_j("hinge", "hinge", axis, rng, joint_vals))
    if handle:
        L = min(0.14, 0.6 * (h if vert else w))
        if vert and h < 0.2:
            hz = h / 2
        _pull(b, "pull", hx, hz, L, vert, 0.0)
    return b


def _drawer(name, front_w, front_h, box_w, box_h, box_d, box_x, box_z, *, t=FRONT_T, travel_frac=DRAWER_TRAVEL,
            handle=True, mat="front", phys="engineered_wood") -> Body:
    """Drawer body, origin at the bottom centre of its front's outer face; front in y [0, t]; box behind it from
    y = t + FRONT_GAP (box_x / box_z: box centre-x and bottom-z relative to the origin). Slide out along -y."""
    b = Body(name)
    bt = DRAWER_BOX_T
    b.add(box("front", (0, t / 2, front_h / 2), (front_w, t, front_h), mat, phys))
    y0 = t + FRONT_GAP
    yc = y0 + box_d / 2
    b.add(box("box_bottom", (box_x, yc, box_z + bt / 2), (box_w, box_d, bt), mat, phys))
    for s, nm in ((-1, "box_side_l"), (1, "box_side_r")):
        b.add(box(nm, (box_x + s * (box_w / 2 - bt / 2), yc, box_z + box_h / 2), (bt, box_d, box_h), mat, phys))
    b.add(box("box_back", (box_x, y0 + box_d - bt / 2, box_z + box_h / 2), (box_w - 2 * bt, bt, box_h), mat, phys))
    b.add(box("box_front", (box_x, y0 + bt / 2, box_z + box_h / 2), (box_w - 2 * bt, bt, box_h), mat, phys))
    b.joints.append(_j("slide", "slide", (0, -1, 0), (0.0, travel_frac * box_d), J_DRAWER))
    if handle:
        _pull(b, "pull", 0.0, front_h - min(0.06, front_h / 2), min(0.14, 0.6 * front_w), False, 0.0)
    return b


def _hinges_for(count: int, hinges) -> list:
    if hinges in (None, "auto", "pair"):
        return ["left" if k % 2 == 0 else "right" for k in range(count)]
    if isinstance(hinges, str):
        return [hinges] * count
    hinges = list(hinges)
    if len(hinges) != count:
        raise ValueError(f"{len(hinges)} hinge sides for {count} doors")
    return hinges


def _fronts(root: Body, w, d, h, rows, *, t, plinth, back, bottom, top, shelves, handles, mat, phys, door_range):
    """Fronts of a carcass whose front plane is y = -d/2 + t + FRONT_GAP. rows: dicts z0, z1, kind (doors | drawers |
    flap_up | flap_down | open), count, hinges."""
    y_face = -d / 2
    y_front = y_face + t + FRONT_GAP
    zb = plinth + (PANEL_T if bottom else 0.0)
    zt = h - (PANEL_T if top else 0.0)
    cd = d / 2 - y_front - (PANEL_T if back else 0.0)
    inner_w = w - 2 * PANEL_T
    for ri, row in enumerate(rows):
        z0, z1 = float(row["z0"]), float(row["z1"])
        kind = row.get("kind", "doors")
        n = int(row.get("count", 1))
        if not (0 <= z0 < z1 <= h + 1e-9):
            raise ValueError(f"row {ri}: z0/z1 {z0}/{z1} outside [0, h]")
        if kind == "open":
            continue
        fh = z1 - z0 - REVEAL
        fz = z0 + REVEAL / 2
        fw = (w - n * REVEAL) / n
        if kind == "doors":
            for k, side in enumerate(_hinges_for(n, row.get("hinges"))):
                x_l = -w / 2 + REVEAL / 2 + k * (fw + REVEAL)
                leaf = _leaf(f"door{ri}_{k}", fw, fh, t, side, door_range, mat=mat, phys=phys, handle=handles)
                leaf.pos = (x_l if side == "left" else x_l + fw, y_face, fz)
                root.children.append(leaf)
        elif kind in ("flap_up", "flap_down"):
            if n != 1:
                raise ValueError(f"row {ri}: a flap row has one front")
            side = "top" if kind == "flap_up" else "bottom"
            leaf = _leaf(f"flap{ri}", w - REVEAL, fh, t, side, row.get("range", (0, 100)), mat=mat, phys=phys,
                         handle=handles)
            leaf.pos = (0.0, y_face, fz + (fh if side == "top" else 0.0))
            root.children.append(leaf)
        elif kind == "drawers":
            lo = max(z0, zb) + DRAWER_V_CLR
            hi = min(z1, zt) - DRAWER_V_CLR
            for s in shelves:
                if lo - PANEL_T / 2 - DRAWER_V_CLR < s < hi + PANEL_T / 2 + DRAWER_V_CLR:
                    raise ValueError(f"row {ri}: shelf at z={s} crosses the drawer boxes [{lo:.3f}, {hi:.3f}]")
            if hi - lo < 0.04:
                raise ValueError(f"row {ri}: drawer box height {hi - lo:.3f} m < 0.04 m")
            bw = (inner_w - (n + 1) * DRAWER_SIDE_CLR) / n
            bd = cd - DRAWER_BACK_CLR - FRONT_GAP
            for k in range(n):
                xc_front = -w / 2 + REVEAL / 2 + k * (fw + REVEAL) + fw / 2
                xc_box = -inner_w / 2 + DRAWER_SIDE_CLR + k * (bw + DRAWER_SIDE_CLR) + bw / 2
                dr = _drawer(f"drawer{ri}_{k}", fw, fh, bw, hi - lo, bd, xc_box - xc_front, lo - fz, t=t,
                             handle=handles, mat=mat, phys=phys)
                dr.pos = (xc_front, y_face, fz)
                root.children.append(dr)
        else:
            raise ValueError(f"row {ri}: kind {kind!r} not in doors / drawers / flap_up / flap_down / open")


# ── public part functions ───────────────────────────────────────────────────────────────────────────────────────────


@part_function
def cabinet_carcass(w: float, d: float, h: float, shelves=(), back: bool = True, bottom: bool = True, top: bool = True,
                    plinth: float = 0.0, dividers_x=(), t: float = PANEL_T, free: bool = False,
                    mat: str = "carcass", phys: str = "engineered_wood") -> Part:
    """Open-front carcass (no fronts): sides, back, bottom, top, shelves, vertical dividers, recessed plinth."""
    root = Body("carcass")
    _carcass(root, w, d, h, y_front=-d / 2, t=t, back=back, bottom=bottom, top=top, plinth=plinth, shelves=shelves,
             dividers_x=dividers_x, mat=mat, phys=phys)
    return Part("cabinet_carcass", root, free)


@part_function
def cabinet(w: float, d: float, h: float, rows=(), shelves=(), back: bool = True, bottom: bool = True,
            top: bool = True, plinth: float = 0.0, front_t: float = FRONT_T, handles: bool = True,
            door_range=(0.0, 110.0), free: bool = False, mat: str = "carcass", front_mat: str = "front",
            phys: str = "engineered_wood") -> Part:
    """Carcass + fronts. rows = [{"z0", "z1", "kind": doors|drawers|flap_up|flap_down|open, "count", "hinges"}]
    (z0/z1 = the row's front extent; hinges: "auto" alternates left/right, or a side, or a list)."""
    root = Body("carcass")
    y_front = -d / 2 + front_t + FRONT_GAP
    _carcass(root, w, d, h, y_front=y_front, back=back, bottom=bottom, top=top, plinth=plinth, shelves=shelves,
             mat=mat, phys=phys)
    _fronts(root, w, d, h, rows, t=front_t, plinth=plinth, back=back, bottom=bottom, top=top, shelves=shelves,
            handles=handles, mat=front_mat, phys=phys, door_range=door_range)
    return Part("cabinet", root, free)


@part_function
def hinged_door(w: float = 0.86, h: float = 2.05, d: float = 0.12, leaf_t: float = 0.04, frame_t: float = 0.04,
                hinge: str = "left", door_range=(0.0, 100.0), handle: bool = True, free: bool = False,
                mat: str = "front", frame_mat: str = "carcass", phys: str = "solid_wood") -> Part:
    """A door leaf hung in its own frame (jambs + head): room doors, closet doors. w / h = outer frame size; the leaf
    sits in the front of the frame depth, pivot on its front outer edge."""
    root = Body("frame")
    lw, lh = w - 2 * frame_t - 2 * REVEAL, h - frame_t - REVEAL
    if lw <= 0.1 or lh <= 0.1:
        raise ValueError("door too small for its frame")
    for s, nm in ((-1, "jamb_l"), (1, "jamb_r")):
        root.add(box(nm, (s * (w / 2 - frame_t / 2), 0, h / 2), (frame_t, d, h), frame_mat, phys))
    root.add(box("head", (0, 0, h - frame_t / 2), (w - 2 * frame_t, d, frame_t), frame_mat, phys))
    if hinge not in ("left", "right"):
        raise ValueError("a room door hinges left or right")
    leaf = _leaf("leaf", lw, lh, leaf_t, hinge, door_range, mat=mat, phys=phys, handle=handle)
    x_l = -w / 2 + frame_t + REVEAL
    leaf.pos = (x_l if hinge == "left" else x_l + lw, -d / 2, REVEAL / 2)
    root.children.append(leaf)
    return Part("hinged_door", root, free)


@part_function
def slide_drawer(w: float = 0.5, d: float = 0.5, h: float = 0.2, front_t: float = FRONT_T, handle: bool = True,
                 free: bool = False, phys: str = "engineered_wood") -> Part:
    """One drawer in its own housing (a one-row drawer cabinet)."""
    p = cabinet.__wrapped__(w, d, h, rows=[{"z0": 0.0, "z1": h, "kind": "drawers", "count": 1}], front_t=front_t,
                            handles=handle, free=free, phys=phys)
    p.kind = "slide_drawer"
    return p


@part_function
def lid(w: float = 0.6, d: float = 0.4, h: float = 0.45, lid_t: float = 0.02, lid_range=(0.0, 90.0),
        handle: bool = True, free: bool = True, phys: str = "engineered_wood") -> Part:
    """Open-top box (chest, bin, toy box) with a lid hinged on its back-top edge; h includes the lid."""
    root = Body("box")
    hb = h - lid_t - 0.001
    _carcass(root, w, d, hb, y_front=-d / 2, top=False, mat="carcass", phys=phys)
    root.add(box("front_panel", (0, -d / 2 + PANEL_T / 2, hb / 2), (w - 2 * PANEL_T, PANEL_T, hb), "carcass", phys))
    lb = Body("lid")
    lb.add(box("panel", (0, -d / 2, -lid_t / 2), (w, d, lid_t), "front", phys))
    lb.joints.append(_j("hinge", "hinge", (-1, 0, 0), lid_range, J_DOOR))
    if handle:
        lb.add(capsule("pull_bar", (-0.06, -d - 0.025, -lid_t / 2), (0.06, -d - 0.025, -lid_t / 2), HANDLE_R))
        for x in (-0.06, 0.06):
            lb.add(capsule(f"pull_post{x:+.2f}", (x, -d + 0.001, -lid_t / 2), (x, -d - 0.025, -lid_t / 2), HANDLE_R * 0.8))
    lb.pos = (0.0, d / 2, h)
    root.children.append(lb)
    return Part("lid", root, free)


@part_function
def fridge_column(w: float = 0.6, d: float = 0.68, h: float = 1.85, splits=(0.75,), hinge: str = "left",
                  door_t: float = 0.055, door_gap: float = 0.004, wall_t: float = 0.045, bin_d: float = 0.09,
                  bins_per_door: int = 2, handle: bool = True, door_range=(0.0, 110.0), free: bool = True) -> Part:
    """Fridge / freezer column: insulated shell (mass by the machine rule), compartment dividers at `splits` (z),
    glass shelves set back behind the door bins, one full-width door per compartment with bins."""
    root = Body("cabinet", mass_rule=("machine",))
    y_face = -d / 2
    y_front = y_face + door_t + door_gap
    yb = d / 2
    cd = yb - y_front
    yc = (y_front + yb) / 2
    root.add(box("wall_l", (-w / 2 + wall_t / 2, yc, h / 2), (wall_t, cd, h), "appliance", "steel"))
    root.add(box("wall_r", (w / 2 - wall_t / 2, yc, h / 2), (wall_t, cd, h), "appliance", "steel"))
    iw = w - 2 * wall_t
    root.add(box("back", (0, yb - wall_t / 2, h / 2), (iw, wall_t, h), "appliance", "steel"))
    root.add(box("bottom", (0, (y_front + yb - wall_t) / 2, wall_t / 2), (iw, cd - wall_t, wall_t), "appliance", "steel"))
    root.add(box("top", (0, (y_front + yb - wall_t) / 2, h - wall_t / 2), (iw, cd - wall_t, wall_t), "appliance", "steel"))
    bounds = [0.0, *sorted(float(s) for s in splits), h]
    for i, s in enumerate(bounds[1:-1]):
        root.add(box(f"divider{i}", (0, (y_front + yb - wall_t) / 2, s), (iw, cd - wall_t, wall_t), "appliance", "steel"))
    sy0 = y_front + bin_d + 0.02
    for ci, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        zlo = lo + (wall_t if ci == 0 else wall_t / 2)
        zhi = hi - (wall_t if ci == len(bounds) - 2 else wall_t / 2)
        n = max(1, int(round((zhi - zlo) / 0.33)) - 1)
        for k in range(n):
            z = zlo + (k + 1) * (zhi - zlo) / (n + 1)
            root.add(box(f"shelf{ci}_{k}", (0, (sy0 + yb - wall_t) / 2, z), (iw - 0.004, yb - wall_t - sy0, 0.006),
                         "glass", "glass"))
        dz0, dz1 = lo + REVEAL / 2, hi - REVEAL / 2
        dh = dz1 - dz0
        lw = w - 0.002
        leaf = _leaf(f"door{ci}", lw, dh, door_t, hinge, door_range, mat="appliance", phys="steel", handle=False,
                     joint_vals=J_DOOR, mass_rule=("hollow_shell", "steel"))
        s = 1.0 if hinge == "left" else -1.0
        # bins on the back of the door: inset past the hinge-side wall, and so that their swing radius clears the
        # free-side wall (r = hypot(x, door_t + bin_d) < inner face of that wall, measured from the pivot)
        x_in = lw - wall_t - 0.001
        x_max = math.sqrt(max(x_in ** 2 - (door_t + bin_d) ** 2, 0.0)) - 0.005
        x_min = wall_t + 0.012
        if x_max - x_min > 0.1 and dh > 0.3:
            for k in range(bins_per_door):
                zc = 0.08 + 0.03 + k * (dh - 0.22) / max(bins_per_door - 1, 1)
                leaf.add(box(f"bin{k}", (s * (x_min + x_max) / 2, door_t + bin_d / 2, zc), (x_max - x_min, bin_d, 0.06),
                             "appliance", "plastic"))
        if handle:
            _pull(leaf, "pull", s * (lw - 0.04), dh / 2 if dh < 0.9 else (dh * 0.25 if ci > 0 else dh * 0.75),
                  min(0.3, 0.5 * dh), True, 0.0)
        leaf.pos = ((-w / 2 + 0.001) if hinge == "left" else (w / 2 - 0.001), y_face, dz0)
        root.children.append(leaf)
    return Part("fridge_column", root, free)


def _front_loader_body(name, w, d, h, *, hinge, door_range, detergent, knob, feet_h, door_t=0.05, door_gap=0.008,
                       shell_t=0.02, n_drum=20) -> Body:
    root = Body(name, mass_rule=("machine",))
    st = shell_t
    y_face = -d / 2 + door_t + door_gap          # outer face of the front plate
    yb = d / 2
    if feet_h > 0:
        for x, nm in ((-1, "foot_l"), (1, "foot_r")):
            for y, ny in ((y_face + 0.06, "f"), (yb - 0.06, "b")):
                root.add(cyl(f"{nm}{ny}", (x * (w / 2 - 0.05), y, feet_h / 2), 0.02, feet_h, "rubber", "rubber"))
    z0 = feet_h
    zc_body = (z0 + h) / 2
    root.add(box("side_l", (-w / 2 + st / 2, (y_face + yb) / 2, zc_body), (st, yb - y_face, h - z0), "appliance", "steel"))
    root.add(box("side_r", (w / 2 - st / 2, (y_face + yb) / 2, zc_body), (st, yb - y_face, h - z0), "appliance", "steel"))
    iw = w - 2 * st
    root.add(box("back", (0, yb - st / 2, zc_body), (iw, st, h - z0), "appliance", "steel"))
    root.add(box("top", (0, (y_face + yb - st) / 2, h - st / 2), (iw, yb - st - y_face, st), "appliance", "steel"))
    root.add(box("bottom", (0, (y_face + yb - st) / 2, z0 + st / 2), (iw, yb - st - y_face, st), "appliance", "steel"))
    tray = 0.12 if detergent or knob else 0.04
    r_d = min(w / 2 - st - 0.02, (h - z0 - 2 * st - tray - 0.04) / 2)
    if r_d < 0.12:
        raise ValueError("front loader too small for a drum")
    zc = z0 + st + 0.02 + r_d
    a = 0.62 * r_d                                 # aperture radius (stated ratio)
    ft = st
    yf = y_face + ft / 2                            # centre of the front plate thickness
    # front plate with a round aperture: 4 bands around a square hole of half side a + corner strips down to the circle
    zlo, zhi = z0 + st, h - st
    root.add(box("plate_bottom", (0, yf, (zlo + zc - a) / 2), (iw, ft, zc - a - zlo), "appliance", "steel"))
    band_top_lo = zc + a
    root.add(box("plate_l", ((-iw / 2 - a) / 2, yf, zc), (iw / 2 - a, ft, 2 * a), "appliance", "steel"))
    root.add(box("plate_r", ((iw / 2 + a) / 2, yf, zc), (iw / 2 - a, ft, 2 * a), "appliance", "steel"))
    K = 12
    for sx in (-1, 1):
        for sz in (-1, 1):
            for k in range(K):
                xa, xb = a * k / K, a * (k + 1) / K
                c = math.sqrt(max(a * a - xa * xa, 0.0))
                if a - c < 1e-3:
                    continue
                root.add(box(f"plate_c{sx:+d}{sz:+d}_{k}", (sx * (xa + xb) / 2, yf, zc + sz * (c + a) / 2),
                             (xb - xa, ft, a - c), "appliance", "steel"))
    # top band: with a slot for the detergent drawer on the left
    slot_w, slot_h = (0.18, 0.07) if detergent else (0.0, 0.0)
    band_h = zhi - band_top_lo
    if detergent:
        sx0 = -iw / 2 + 0.02
        sz0 = zhi - 0.025 - slot_h
        if sz0 < band_top_lo + 0.005:
            raise ValueError("no room for the detergent drawer")
        root.add(box("band_l", (-iw / 2 + 0.01, yf, (band_top_lo + zhi) / 2), (0.02, ft, band_h), "appliance", "steel"))
        root.add(box("band_slot_top", (sx0 + slot_w / 2, yf, (sz0 + slot_h + zhi) / 2), (slot_w, ft, zhi - sz0 - slot_h),
                     "appliance", "steel"))
        root.add(box("band_slot_bottom", (sx0 + slot_w / 2, yf, (band_top_lo + sz0) / 2), (slot_w, ft, sz0 - band_top_lo),
                     "appliance", "steel"))
        rx0 = sx0 + slot_w
        root.add(box("band_r", ((rx0 + iw / 2) / 2, yf, (band_top_lo + zhi) / 2), (iw / 2 - rx0, ft, band_h),
                     "appliance", "steel"))
    else:
        root.add(box("band", (0, yf, (band_top_lo + zhi) / 2), (iw, ft, band_h), "appliance", "steel"))
    # drum: N panels on a cylinder behind the plate + a back disc (fixed; drum spin is not a joint here)
    dd = min(yb - st - (y_face + ft) - 0.02, 0.5)
    ydc = y_face + ft + 0.005 + dd / 2
    tw = 2 * math.pi * (r_d - 0.006) / n_drum * 1.02
    for k in range(n_drum):
        ang = 2 * math.pi * k / n_drum
        root.add(box(f"drum{k}", ((r_d - 0.006) * math.cos(ang), ydc, zc + (r_d - 0.006) * math.sin(ang)), (tw, dd, 0.01),
                     "steel", "steel", quat=qy(90 - math.degrees(ang))))
    root.add(cyl("drum_back", (0, ydc + dd / 2 + 0.006, zc), r_d - 0.012, 0.01, "steel", "steel", quat=qx(90)))
    # door: round, pivot on its front edge beside the disc
    door_r = min(a + 0.07, w / 2 - 0.03)
    off = 0.015
    db = Body("door", mass_rule=("hollow_shell", "plastic"))
    s = 1.0 if hinge == "left" else -1.0
    dcx = s * (off + door_r)
    db.add(cyl("disc", (dcx, door_t / 2, 0), door_r, door_t, "glass", "plastic", quat=qx(90)))
    nb = 24                                           # look-only bezel ring in front of the glass disc
    bw = 0.16 * door_r
    for k in range(nb):
        ang = 2 * math.pi * k / nb
        rr = door_r - bw / 2
        db.add(box(f"bezel{k}", (dcx + rr * math.cos(ang), -0.002, rr * math.sin(ang)),
                   (2 * math.pi * rr / nb * 1.1, 0.004, bw), "chrome", None, collide=False,
                   quat=qy(90 - math.degrees(ang))))
    db.add(box("grip", (dcx + s * (door_r * 0.75), -0.012, 0.0), (0.03, 0.024, 0.12), "dark", "plastic"))
    db.joints.append(_j("hinge", "hinge", (0, 0, -s), door_range, J_DOOR))
    db.pos = (-dcx, -d / 2, zc)
    if not (abs(db.pos[0]) < w / 2):
        raise ValueError("door pivot outside the cabinet width")
    root.children.append(db)
    if detergent:
        dr = Body("detergent")
        dr.add(box("front", (0, 0.006, slot_h / 2), (slot_w - 0.006, 0.012, slot_h - 0.006), "appliance", "plastic"))
        tray_d = min(0.3, yb - st - y_face - 0.05)
        dr.add(box("tray", (0, 0.012 + ft + tray_d / 2, 0.022), (slot_w - 0.02, tray_d, 0.04), "appliance", "plastic"))
        dr.joints.append(_j("slide", "slide", (0, -1, 0), (0.0, 0.8 * tray_d), J_DRAWER))
        dr.pos = (sx0 + slot_w / 2, y_face - 0.012, sz0 + 0.003)
        root.children.append(dr)
    if knob:
        kb = Body("knob")
        kb.add(cyl("dial", (0, -0.011, 0), 0.028, 0.02, "dark", "plastic", quat=qx(90)))
        kb.add(box("mark", (0, -0.0215, 0.018), (0.004, 0.002, 0.012), "chrome", None, collide=False))
        kb.joints.append(_j("turn", "hinge", (0, 1, 0), (-165.0, 165.0), J_SMALL))
        kb.pos = (iw / 2 - 0.12, y_face - 0.0005, zhi - 0.025 - 0.035)
        root.children.append(kb)
    return root


@part_function
def front_loader(w: float = 0.6, d: float = 0.62, h: float = 0.85, hinge: str = "left", door_range=(0.0, 150.0),
                 detergent: bool = True, knob: bool = True, feet_h: float = 0.02, free: bool = True) -> Part:
    """Front-loading washer / dryer: shell, front plate with an OPEN round aperture (strip colliders), drum of panels,
    round door (pivot on its front edge), detergent drawer (slide), selector knob (small hinge). d includes the door."""
    return Part("front_loader", _front_loader_body("machine", w, d, h, hinge=hinge, door_range=door_range,
                                                   detergent=detergent, knob=knob, feet_h=feet_h), free)


@part_function
def washer_dryer_tower(w: float = 0.6, d: float = 0.62, h_washer: float = 0.85, h_dryer: float = 0.85,
                       gap: float = 0.002, hinge: str = "left", door_range=(0.0, 150.0), feet_h: float = 0.02,
                       free: bool = True) -> Part:
    """Washer with a dryer stacked on it (stacking kit = the dryer is a fixed child of the washer)."""
    root = _front_loader_body("washer", w, d, h_washer, hinge=hinge, door_range=door_range, detergent=True, knob=True,
                              feet_h=feet_h)
    top = _front_loader_body("dryer", w, d, h_dryer, hinge=hinge, door_range=door_range, detergent=False, knob=True,
                             feet_h=0.0)
    top.pos = (0.0, 0.0, h_washer + gap)
    root.children.append(top)
    return Part("washer_dryer_tower", root, free)


@part_function
def builtin_surround(w: float, d: float, h: float, divider_x=(), end_panels: bool = False, top: bool = True,
                     back: bool = False, divider_t: float = 0.022, top_t: float = 0.024, free: bool = False,
                     phys: str = "engineered_wood") -> Part:
    """Fixed built-in surround with cavities for appliances: vertical dividers at x positions `divider_x` (plus end
    panels at +-w/2 when end_panels), a top over the full width, optional back; no bottom (appliances stand on the floor)."""
    root = Body("surround")
    xs = list(divider_x)
    if end_panels:
        xs = [-w / 2 + divider_t / 2, *xs, w / 2 - divider_t / 2]
    zt = h - (top_t if top else 0.0)
    for i, x in enumerate(xs):
        if abs(x) > w / 2 - divider_t / 2 + 1e-9:
            raise ValueError(f"divider at x={x} outside the surround width")
        root.add(box(f"divider{i}", (x, 0, zt / 2), (divider_t, d, zt), "carcass", phys))
    if top:
        root.add(box("top", (0, 0, h - top_t / 2), (w, d, top_t), "carcass", phys))
    if back:
        root.add(box("back", (0, d / 2 - 0.004, zt / 2), (w, 0.008, zt), "carcass", phys))
    return Part("builtin_surround", root, free)


@part_function
def sit_stand_desk(w: float = 1.4, d: float = 0.7, h: float = 0.72, lift: float = 0.48, top_t: float = 0.025,
                   foot_h: float = 0.04, free: bool = True, top_phys: str = "engineered_wood") -> Part:
    """Two-column sit-stand desk: base (feet + hollow outer tubes) and a lift body (inner columns, cross bar, top) on
    one vertical slide (0..lift). The inner columns run inside the tubes with clearance."""
    root = Body("base", mass_rule=("hollow_shell", "steel"))
    xc = w / 2 - 0.12
    ci = (0.05, 0.07)                     # inner column section
    clr, pt = 0.003, 0.004                # tube clearance, tube wall
    bar_h = 0.05
    z_tube_top = h - top_t - bar_h - 0.03
    for s in (-1, 1):
        x = s * xc
        root.add(box(f"foot{s:+d}", (x, 0, foot_h / 2), (0.07, d * 0.9, foot_h), "steel", "steel"))
        th = z_tube_top - foot_h
        zc = foot_h + th / 2
        ox, oy = ci[0] / 2 + clr + pt / 2, ci[1] / 2 + clr + pt / 2
        root.add(box(f"tube{s:+d}_xl", (x - ox, 0, zc), (pt, ci[1] + 2 * clr + 2 * pt, th), "steel", "steel"))
        root.add(box(f"tube{s:+d}_xr", (x + ox, 0, zc), (pt, ci[1] + 2 * clr + 2 * pt, th), "steel", "steel"))
        root.add(box(f"tube{s:+d}_yf", (x, -oy, zc), (ci[0] + 2 * clr, pt, th), "steel", "steel"))
        root.add(box(f"tube{s:+d}_yb", (x, oy, zc), (ci[0] + 2 * clr, pt, th), "steel", "steel"))
    lb = Body("lift")
    zi0 = foot_h + 0.01
    zi1 = h - top_t
    if zi1 - lift - 0.05 < zi0 or z_tube_top - (zi0 + lift) < 0.03:
        raise ValueError("lift range too long for the columns")
    for s in (-1, 1):
        lb.add(box(f"inner{s:+d}", (s * xc, 0, (zi0 + zi1) / 2), (ci[0], ci[1], zi1 - zi0), "steel", "aluminium"))
    lb.add(box("bar", (0, 0, zi1 - bar_h / 2), (2 * xc - ci[0], 0.04, bar_h), "steel", "aluminium"))
    lb.add(box("top", (0, 0, h - top_t / 2), (w, d, top_t), "front", top_phys))
    lb.joints.append(_j("lift", "slide", (0, 0, 1), (0.0, lift), dict(damping=200.0, frictionloss=20.0, armature=0.5)))
    root.children.append(lb)
    return Part("sit_stand_desk", root, free)


@part_function
def office_chair(seat_h: float = 0.47, base_r: float = 0.32, wheel_r: float = 0.025, n_casters: int = 5,
                 seat_w: float = 0.5, seat_d: float = 0.48, back_h: float = 0.5, arms: bool = True,
                 trail: float = 0.02, free: bool = True) -> Part:
    """Office chair: star base on n casters (each: vertical swivel joint + rolling wheel joint, SPHERE contact), seat
    swivel about the column (unlimited). The seat (with back and arms) faces -y."""
    root = Body("base", mass_rule=("hollow_shell", "plastic"))
    clr = 0.008
    sp_t, sp_w = 0.03, 0.045
    z_sp = 2 * wheel_r + clr + sp_t / 2 + 0.01        # spoke centre height: spoke bottom clears the wheel top
    seat_t, mech_t, gap = 0.06, 0.03, 0.003
    z_ct = seat_h - seat_t - mech_t - gap              # column top
    if z_ct <= z_sp + 0.05:
        raise ValueError("seat too low for the base")
    root.add(cyl("hub", (0, 0, z_sp), 0.05, sp_t + 0.02, "dark", "plastic"))
    root.add(cyl("column", (0, 0, (z_sp + z_ct) / 2), 0.026, z_ct - z_sp, "steel", "steel"))
    R = base_r - 0.02
    for k in range(n_casters):
        ang = 360.0 * k / n_casters
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        L = base_r - 0.03
        root.add(box(f"spoke{k}", (c * (0.03 + L / 2), s_ * (0.03 + L / 2), z_sp), (L, sp_w, sp_t), "dark", "plastic",
                     quat=qz(ang)))
        cb = Body(f"caster{k}")
        cb.pos = (R * c, R * s_, 0.0)
        cb.quat = qz(ang)
        cb.add(box("fork", (trail / 2, 0, wheel_r + 0.01), (trail + 0.02, 0.03, 0.02), "dark", "plastic",
                   collide=False))
        cb.joints.append(_j("swivel", "hinge", (0, 0, 1), None, dict(damping=0.002, frictionloss=0.0, armature=1e-4)))
        wb = Body("wheel")
        wb.pos = (trail, 0.0, wheel_r)
        wb.add(sphere("contact", (0, 0, 0), wheel_r, "rubber", "rubber"))
        wb.add(cyl("tyre", (0, 0, 0), wheel_r, 0.022, "dark", None, collide=False, quat=qx(90)))
        wb.joints.append(_j("roll", "hinge", (0, 1, 0), None, dict(damping=0.0005, frictionloss=0.0, armature=1e-4)))
        cb.children.append(wb)
        root.children.append(cb)
    sb = Body("seat", mass_rule=("hollow_shell", "plastic"))
    sb.pos = (0.0, 0.0, z_ct + gap)
    sb.add(box("mech", (0, 0, mech_t / 2), (0.2, 0.2, mech_t), "dark", "steel"))
    sb.add(box("pan", (0, 0, mech_t + seat_t / 2), (seat_w, seat_d, seat_t), "fabric", "upholstered"))
    zb0 = mech_t + seat_t
    sb.add(box("back_post", (0, seat_d / 2 - 0.02, zb0 + 0.06), (0.06, 0.03, 0.14), "dark", "plastic"))
    sb.add(box("back", (0, seat_d / 2 + 0.005, zb0 + 0.12 + back_h / 2), (seat_w * 0.92, 0.05, back_h), "fabric",
               "upholstered", quat=qx(-8)))
    if arms:
        for s_ in (-1, 1):
            x = s_ * (seat_w / 2 + 0.03)
            sb.add(box(f"arm_post{s_:+d}", (x, 0.05, zb0 + 0.09), (0.03, 0.04, 0.2), "dark", "plastic"))
            sb.add(box(f"arm_pad{s_:+d}", (x, 0.0, zb0 + 0.2), (0.06, 0.26, 0.03), "dark", "plastic"))
    sb.joints.append(_j("swivel", "hinge", (0, 0, 1), None, dict(damping=0.2, frictionloss=0.05, armature=0.01)))
    root.children.append(sb)
    return Part("office_chair", root, free)


@part_function
def shelves(w: float = 0.8, d: float = 0.3, h: float = 1.8, levels=(0.4, 0.8, 1.2), back: bool = True,
            t: float = PANEL_T, free: bool = True, phys: str = "engineered_wood") -> Part:
    """Open shelving unit (no fronts)."""
    root = Body("unit")
    _carcass(root, w, d, h, y_front=-d / 2, t=t, back=back, shelves=levels, mat="carcass", phys=phys)
    return Part("shelves", root, free)


@part_function
def niche(w: float = 0.6, h: float = 0.4, d: float = 0.15, levels=(), lining_t: float = 0.012,
          phys: str = "engineered_wood") -> Part:
    """Wall niche: a lined recess (back, sides, top, bottom; open front), fixed. Place its front flush with the wall
    face; the wall itself is the room shell's."""
    root = Body("lining")
    _carcass(root, w, d, h, y_front=-d / 2, t=lining_t, back=True, shelves=levels, mat="wall", phys=phys)
    return Part("niche", root, False)


@part_function
def switch_socket(kind: str = "switch", gangs: int = 1, plate_w: float = 0.086, plate_h: float = 0.086,
                  plate_t: float = 0.009) -> Part:
    """Wall switch or socket plate (fixed; rockers / outlets are part of the plate body, no joints). Local footprint
    w = gangs x plate_w, d = plate_t (+ rocker), front -y."""
    root = Body("plate")
    W = gangs * plate_w
    root.add(box("plate", (0, 0, plate_h / 2), (W, plate_t, plate_h), "plate", "plastic"))
    for g in range(gangs):
        x = -W / 2 + plate_w * (g + 0.5)
        if kind == "switch":
            root.add(box(f"rocker{g}", (x, -plate_t / 2 - 0.003, plate_h / 2), (plate_w * 0.55, 0.006, plate_h * 0.55),
                         "plate", "plastic"))
        elif kind == "socket":
            root.add(cyl(f"face{g}", (x, -plate_t / 2 - 0.002, plate_h / 2), plate_w * 0.3, 0.004, "plate", "plastic",
                         quat=qx(90)))
            for dx in (-0.0095, 0.0095):
                root.add(cyl(f"hole{g}{dx:+.3f}", (x + dx, -plate_t / 2 - 0.0041, plate_h / 2), 0.0024, 0.0005, "dark",
                             None, collide=False, quat=qx(90)))
        else:
            raise ValueError(f"kind {kind!r} not in switch / socket")
    return Part("switch_socket", root, False)


@part_function
def lamp(kind: str = "floor", h: float = 1.6, base_r: float = 0.15, shade_r_bottom: float = 0.2,
         shade_r_top: float = 0.14, shade_h: float = 0.25, n_panels: int = 16, free: bool | None = None) -> Part:
    """Floor / table lamp (free) or pendant (fixed; h = ceiling height above the shade bottom). Hollow shade = ring of
    panel colliders on a frustum; bulb = look-only sphere + site 'bulb' (light anchor for the writer's lights section)."""
    root = Body("lamp")
    if kind in ("floor", "table"):
        bt = 0.03
        root.add(cyl("base", (0, 0, bt / 2), base_r, bt, "dark", "steel"))
        zs0 = h - shade_h
        z_stem_top = zs0 + 0.6 * shade_h
        root.add(cyl("stem", (0, 0, (bt + z_stem_top) / 2), 0.012, z_stem_top - bt, "steel", "steel"))
        free = True if free is None else free
    elif kind == "pendant":
        zs0 = 0.0
        root.add(cyl("canopy", (0, 0, h - 0.01), 0.06, 0.02, "plate", "plastic"))
        root.add(cyl("cord", (0, 0, (shade_h * 0.6 + h - 0.02) / 2), 0.003, h - 0.02 - shade_h * 0.6, "dark",
                     "plastic"))
        free = False if free is None else free
    else:
        raise ValueError(f"kind {kind!r} not in floor / table / pendant")
    gamma = math.degrees(math.atan2(shade_r_bottom - shade_r_top, shade_h))
    L = math.hypot(shade_h, shade_r_bottom - shade_r_top)
    rm = (shade_r_bottom + shade_r_top) / 2
    tw = 2 * math.pi * rm / n_panels * 1.05
    for k in range(n_panels):
        ang = 360.0 * k / n_panels
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        root.add(box(f"shade{k}", (rm * c, rm * s_, zs0 + shade_h / 2), (tw, 0.004, L), "shade", "fabric",
                     quat=qmul(qz(ang - 90), qx(gamma))))
    zb = zs0 + 0.6 * shade_h
    root.add(sphere("bulb", (0, 0, zb - 0.04), 0.03, "bulb", "glass", collide=False))
    root.sites.append(("bulb", (0.0, 0.0, zb - 0.04)))
    return Part("lamp", root, free)


@part_function
def window(w: float = 1.2, h: float = 1.4, frame_t: float = 0.05, frame_d: float = 0.07, cols: int = 2, rows: int = 1,
           opening: str = "fixed", hinge: str = "left", sash_range=(0.0, 90.0), glass_t: float = 0.008,
           kind: str = "window") -> Part:
    """Window or glass partition (kind partition: same frame, full height by the caller's h): frame + mullions, glass
    panes in each cell; opening casement = the first cell is a sash hinged on its front outer edge."""
    root = Body("frame")
    fm = "carcass"
    for s, nm in ((-1, "jamb_l"), (1, "jamb_r")):
        root.add(box(nm, (s * (w / 2 - frame_t / 2), 0, h / 2), (frame_t, frame_d, h), fm, "aluminium"))
    root.add(box("head", (0, 0, h - frame_t / 2), (w - 2 * frame_t, frame_d, frame_t), fm, "aluminium"))
    root.add(box("sill", (0, 0, frame_t / 2), (w - 2 * frame_t, frame_d, frame_t), fm, "aluminium"))
    mt = frame_t * 0.8
    iw, ih = w - 2 * frame_t, h - 2 * frame_t
    cw, ch = (iw - (cols - 1) * mt) / cols, (ih - (rows - 1) * mt) / rows
    for c in range(1, cols):
        x = -iw / 2 + c * cw + (c - 0.5) * mt
        root.add(box(f"mullion_v{c}", (x, 0, h / 2), (mt, frame_d, ih), fm, "aluminium"))
    for r in range(1, rows):
        z = frame_t + r * ch + (r - 0.5) * mt
        root.add(box(f"mullion_h{r}", (0, 0, z), (iw, frame_d, mt), fm, "aluminium"))
    for r in range(rows):
        for c in range(cols):
            x0 = -iw / 2 + c * (cw + mt)
            z0 = frame_t + r * (ch + mt)
            if opening == "casement" and r == 0 and c == 0:
                clr, sf, st = 0.002, 0.03, 0.04
                sw, sh = cw - 2 * clr, ch - 2 * clr
                sb = Body("sash")
                sx = 1.0 if hinge == "left" else -1.0
                xc = sx * sw / 2
                for s, nm in ((-1, "sl"), (1, "sr")):
                    sb.add(box(nm, (xc + s * (sw / 2 - sf / 2), st / 2, sh / 2), (sf, st, sh), fm, "aluminium"))
                sb.add(box("st", (xc, st / 2, sh - sf / 2), (sw - 2 * sf, st, sf), fm, "aluminium"))
                sb.add(box("sb", (xc, st / 2, sf / 2), (sw - 2 * sf, st, sf), fm, "aluminium"))
                sb.add(box("glass", (xc, st / 2, sh / 2), (sw - 2 * sf + 0.002, glass_t, sh - 2 * sf + 0.002), "glass",
                           "glass"))
                if hinge not in ("left", "right"):
                    raise ValueError("a casement hinges left or right")
                sb.joints.append(_j("hinge", "hinge", (0, 0, -sx), sash_range, J_DOOR))
                sb.pos = ((x0 + clr) if hinge == "left" else (x0 + cw - clr), -frame_d / 2, z0 + clr)
                root.children.append(sb)
            elif opening in ("fixed", "casement"):
                root.add(box(f"pane{r}_{c}", (x0 + cw / 2, 0, z0 + ch / 2), (cw + 0.004, glass_t, ch + 0.004), "glass",
                             "glass"))
            else:
                raise ValueError(f"opening {opening!r} not in fixed / casement")
    return Part("window" if kind == "window" else "glass_partition", root, False)


@part_function
def glass_partition(w: float = 2.0, h: float = 2.5, frame_t: float = 0.04, frame_d: float = 0.05, cols: int = 2,
                    rows: int = 1, glass_t: float = 0.01) -> Part:
    """Floor-to-ceiling glass partition (fixed panes in a slim frame)."""
    return window.__wrapped__(w, h, frame_t, frame_d, cols, rows, "fixed", "left", (0.0, 90.0), glass_t, "partition")


def _soft_props(kind, size, mass, mass_why, args_given: dict, answer: dict, category: str) -> dict:
    """Range check of the soft values through mujoco_scene._checked_props (KEEP), then the flag of each value says where
    it came from (code / caller / library default) instead of the VLM wording of that function."""
    ans = dict(answer, kind=kind, mass_kg=mass)
    cls = answer.get("material_class")
    if cls in MATERIALS:
        ans["friction"] = MATERIALS[cls][2]
        args_given = dict(args_given, friction=f"material class table mujoco_scene.MATERIALS[{cls!r}]")
    props = _checked_props({"answer": ans, "category": category}, size)
    flags = props.get("flags", {})
    out = {}
    for k, v in flags.items():
        if v.startswith("clamped"):
            out[k] = v
        elif k == "mass_kg":
            out[k] = f"code: {mass_why}"
        else:
            src = args_given.get(k)
            out[k] = src or "default (mujoco_scene soft defaults)"
    props["flags"] = out
    return props


@part_function
def soft_drape(w: float = 1.6, d: float = 1.2, spacing: float = 0.05, thickness: float = 0.0015,
               mass_kg: float | None = None, friction: float | None = None, bend_young: float | None = None,
               stretch: str = "inextensible", collision_radius: float = SOFT_RADIUS_M, collision_margin: float = SOFT_MARGIN_M,
               visual_radius: float | None = None, support: str | None = None, material_class: str = "fabric",
               category: str = "blanket") -> Part:
    """Cloth = ONE FLAT RECTANGULAR SHEET (MuJoCo 4 flexcomp type grid, dim 2), w x d, laid flat at the part origin
    (a real cloth is a rectangle). No shell from scan
    depth points. Dropping it on its support and fitting size / friction = the playground, not here.
    - thickness: the fabric thickness (bending stiffness through MuJoCo elasticity, and the drawn thickness).
    - mass_kg None -> code: mujoco_scene.mesh_mass cloth rule (CLOTH_AREAL x area). friction None -> MATERIALS[class].
    - bend_young (Pa) None -> mujoco_scene SOFT_YOUNG_DEFAULT['soft_cloth'], range-checked by _checked_props; elasticity is
      bending only (elastic2d="bend"); stretch "inextensible" = MuJoCo edge equality (cloth does not stretch), "elastic" =
      the same Young modulus also for in-plane stretch (elastic2d="both").
    - COLLISION thickness kept apart from the DRAWN thickness: collision_radius default SOFT_RADIUS_M (8 mm) +
      collision_margin SOFT_MARGIN_M (5 mm) = the setting with 0 pass-through on a bed (1.5 mm passed through,
      see mujoco_scene.py). MuJoCo 4.0.1 draws a dim-2 flex 2 x radius thick, so a thin drawing uses
      radius = visual_radius (default thickness / 2) and margin = collision_radius + collision_margin - visual_radius:
      the contact distance stays the same; the drawn sheet then rests that distance above its support (stated).
    - support: id of the object it lies on (relation 'on'; recorded for the playground, not used to move it)."""
    if stretch not in ("inextensible", "elastic"):
        raise ValueError("stretch must be inextensible or elastic")
    nx, ny = max(2, int(round(w / spacing)) + 1), max(2, int(round(d / spacing)) + 1)
    sx, sy = w / (nx - 1), d / (ny - 1)
    if mass_kg is None:
        mass, why = mesh_mass("soft_cloth", None, None, {"area_m2": 2.0 * w * d})
        msrc = f"code: {why}"
    else:
        mass, msrc = float(mass_kg), "caller"
    ans = {"kind": "soft_cloth", "material_class": material_class, "mass_kg": mass, "stiffness_pa": bend_young,
           "thickness_m": thickness, "friction": friction if friction is not None else MATERIALS[material_class][2]}
    props = _checked_props({"answer": ans, "category": category}, (w, d, thickness))
    fl = props.get("flags", {})
    props["flags"] = {
        "mass_kg": fl.get("mass_kg") if str(fl.get("mass_kg", "")).startswith("clamped") else msrc,
        "stiffness_pa": (fl["stiffness_pa"] if str(fl.get("stiffness_pa", "")).startswith("clamped") else
                         "caller" if bend_young is not None else "default mujoco_scene SOFT_YOUNG_DEFAULT['soft_cloth']"),
        "thickness_m": fl.get("thickness_m") if str(fl.get("thickness_m", "")).startswith("clamped") else "argument",
        "friction": (fl["friction"] if str(fl.get("friction", "")).startswith("clamped") else
                     "caller" if friction is not None else f"material class table mujoco_scene.MATERIALS[{material_class!r}]"),
    }
    vr = float(visual_radius) if visual_radius is not None else max(float(props["thickness_m"]) / 2.0, 0.0005)
    vr = min(vr, collision_radius)
    props.update(grid={"dim": 2, "count": [nx, ny, 1], "spacing": [sx, sy, max(sx, sy)], "center_z": 0.0}, radius=vr,
                 margin=collision_radius + collision_margin - vr, collision_radius=collision_radius,
                 collision_margin=collision_margin, elastic2d="bend" if stretch == "inextensible" else "both",
                 edge_equality=stretch == "inextensible", support=support, solref=SOFT_SOLREF)
    xs, ys = np.linspace(-w / 2, w / 2, nx), np.linspace(-d / 2, d / 2, ny)
    pts = np.array([[x, y, 0.0] for y in ys for x in xs], float)
    f = Flex("sheet", "soft_cloth", None, None, pts, np.zeros((0, 3), int), props)
    return Part("soft_drape", None, True, flexes=[f])


@part_function
def soft_cushion(w: float = 0.45, d: float = 0.45, h: float = 0.12, spacing: float = 0.06, mass_kg: float | None = None,
                 young: float | None = None, friction: float | None = None, collision_radius: float = SOFT_RADIUS_M,
                 collision_margin: float = SOFT_MARGIN_M, visual_radius: float = 0.002, support: str | None = None,
                 material_class: str = "foam_fill", category: str = "cushion") -> Part:
    """Pillow / cushion = a box-shaped soft volume (MuJoCo 4 flexcomp type grid, dim 3), w x d x h, bottom at the part
    origin. Mass None -> code: mesh volume x material density (mujoco_scene.mesh_mass); Young None -> mujoco_scene
    SOFT_YOUNG_DEFAULT['soft_volume'], damping SOFT_DAMPING; values range-checked by _checked_props. Collision distance
    = collision_radius + collision_margin as soft_drape (drawn radius visual_radius, the margin carries the rest).
    (mujoco_scene._emit_soft's closed-proxy path gives no well-conditioned flex for this box at any
    decimation -> a regular grid instead.)"""
    import trimesh  # noqa: PLC0415 — MuJoCo venv

    nx, ny, nz = (max(2, int(round(v / spacing)) + 1) for v in (w, d, h))
    m = trimesh.creation.box(extents=(w, d, h))
    vol = mesh_volume(m)
    if mass_kg is None:
        mass, why = mesh_mass("soft_volume", material_class, "solid", vol)
        msrc = f"code: {why}"
    else:
        mass, msrc = float(mass_kg), "caller"
    ans = {"kind": "soft_volume", "material_class": material_class, "mass_kg": mass, "stiffness_pa": young,
           "friction": friction if friction is not None else MATERIALS[material_class][2]}
    props = _checked_props({"answer": ans, "category": category}, (w, d, h))
    fl = props.get("flags", {})
    keep = lambda k, alt: fl[k] if str(fl.get(k, "")).startswith("clamped") else alt   # noqa: E731
    props["flags"] = {"mass_kg": keep("mass_kg", msrc),
                      "stiffness_pa": keep("stiffness_pa", "caller" if young is not None else
                                           "default mujoco_scene SOFT_YOUNG_DEFAULT['soft_volume']"),
                      "friction": keep("friction", "caller" if friction is not None else
                                       f"material class table mujoco_scene.MATERIALS[{material_class!r}]")}
    vr = min(float(visual_radius), collision_radius)
    props.update(grid={"dim": 3, "count": [nx, ny, nz], "spacing": [w / (nx - 1), d / (ny - 1), h / (nz - 1)],
                       "center_z": h / 2}, radius=vr, margin=collision_radius + collision_margin - vr,
                 collision_radius=collision_radius, collision_margin=collision_margin,
                 damping=SOFT_DAMPING["soft_volume"], support=support, solref=SOFT_SOLREF)
    f = Flex("volume", "soft_volume", None, None, np.asarray(m.vertices, float) + [0, 0, h / 2], np.asarray(m.faces, int),
             props)
    return Part("soft_cushion", None, True, flexes=[f])


PARTS = {fn.__name__: fn for fn in (
    cabinet_carcass, cabinet, hinged_door, slide_drawer, lid, fridge_column, front_loader, washer_dryer_tower,
    builtin_surround, sit_stand_desk, office_chair, shelves, niche, switch_socket, lamp, window, glass_partition,
    soft_drape, soft_cushion)}
