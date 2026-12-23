"""Backend-neutral part model of the part library.

A part function returns a `Part`: a tree of `Body` (geoms, joints, children), flex items, and the source of every number
(caller argument / library default / code). Nothing here knows MuJoCo or Blender: `writer.emit_mjcf` turns a placed
`Part` into MJCF; a later Blender emitter can read the same tree.

Units: metres, kilograms, degrees. Local frame of every part: origin at the bottom centre of its footprint box, width
along +x, depth along y with the FRONT face at y = -d/2, z up.

Mass and inertia are explicit and computed by code from the colliders' volumes and a material class of
room_ops/export/mujoco_scene.py MATERIALS through its `mesh_mass`: per geom "solid", or
per body "hollow_shell" / "machine" on the body's collider hull (the same rules the exporter uses for generated meshes).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable

import numpy as np

from litereality_agent.room_ops.export.mujoco_scene import MATERIALS, mesh_mass

# ── rotations (quaternions w, x, y, z) ──────────────────────────────────────────────────────────────────────────────


def quat_axis(axis, deg: float) -> tuple:
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    h = math.radians(deg) / 2.0
    return (math.cos(h), *(a * math.sin(h)))


def qz(deg: float) -> tuple:
    return quat_axis((0, 0, 1), deg)


def qx(deg: float) -> tuple:
    return quat_axis((1, 0, 0), deg)


def qy(deg: float) -> tuple:
    return quat_axis((0, 1, 0), deg)


def qmul(a, b) -> tuple:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


IDQ = (1.0, 0.0, 0.0, 0.0)

# ── tree ────────────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class Geom:
    """One primitive. `size` uses MJCF semantics (box: half sizes; cylinder / capsule: radius, half length; sphere:
    radius). `phys` = MATERIALS class whose density gives the geom's mass (None = massless, look only); `collide`
    False = look only (contype 0)."""
    name: str
    type: str
    size: tuple
    pos: tuple = (0.0, 0.0, 0.0)
    quat: tuple = IDQ
    mat: str = "carcass"
    phys: str | None = "engineered_wood"
    collide: bool = True


@dataclass
class Joint:
    """`range` None = unlimited (hinge in degrees, slide in metres)."""
    name: str
    type: str                      # hinge | slide
    axis: tuple
    pos: tuple = (0.0, 0.0, 0.0)
    range: tuple | None = None
    damping: float = 0.0
    frictionloss: float = 0.0
    armature: float = 0.0
    source: str = ""


@dataclass
class Body:
    name: str
    pos: tuple = (0.0, 0.0, 0.0)
    quat: tuple = IDQ
    geoms: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    children: list = field(default_factory=list)
    sites: list = field(default_factory=list)       # (name, pos)
    mass_rule: tuple = ("solid",)                   # ("solid",) | ("hollow_shell", cls) | ("machine",)
    mass_source: str = ""                           # filled by compute_inertial

    def add(self, g: Geom) -> Geom:
        self.geoms.append(g)
        return g

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class Flex:
    """A soft item (MuJoCo flexcomp at emission). points / elements in the part frame; kind soft_cloth (dim 2 shell,
    open sheet) or soft_volume (closed surface -> tets at emission through mujoco_scene._emit_soft)."""
    name: str
    kind: str
    points: np.ndarray | None
    elements: np.ndarray | None
    surface_vertices: np.ndarray
    surface_faces: np.ndarray
    props: dict
    mat: str = "fabric"


@dataclass
class Part:
    kind: str
    root: Body
    free: bool = False
    flexes: list = field(default_factory=list)
    args: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def bodies(self):
        return list(self.root.walk()) if self.root is not None else []

    def joints(self):
        return [j for b in self.bodies() for j in b.joints]

    def colliders(self):
        return [g for b in self.bodies() for g in b.geoms if g.collide]

    def summary(self) -> dict:
        bodies = self.bodies()
        mass = 0.0
        for b in bodies:
            m, _c, _i, _s = compute_inertial(b)
            mass += m
        mass += sum(float(f.props.get("mass_kg", 0.0)) for f in self.flexes)
        return {"part": self.kind, "free": self.free, "bodies": len(bodies),
                "joints": [{"name": j.name, "type": j.type, "range": list(j.range) if j.range else None}
                           for j in self.joints()],
                "colliders": len(self.colliders()), "flex": [f.name for f in self.flexes],
                "mass_kg": round(mass, 4)}


# ── source tags: which argument came from the caller, which is a library default ───────────────────────────────────


def part_function(fn: Callable) -> Callable:
    """Decorator of every public part function: records each argument as "caller" or "default (library, stated
    estimate)" in Part.sources["args"], and the call itself in Part.args (writer: objects.json)."""
    sig = inspect.signature(fn)

    @wraps(fn)
    def wrapper(*a, **kw):
        bound = sig.bind(*a, **kw)
        given = set(bound.arguments)
        bound.apply_defaults()
        part = fn(*bound.args, **bound.kwargs)
        part.args = {k: _jsonable(v) for k, v in bound.arguments.items()}
        part.sources.setdefault("args", {})
        for k in bound.arguments:
            part.sources["args"][k] = "caller" if k in given else "default (library value, stated estimate)"
        return part
    wrapper.is_part_function = True
    return wrapper


def _jsonable(v: Any):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v

# ── mass / inertia (code; mujoco_scene.mesh_mass rules) ─────────────────────────────────────────────────────────────


def geom_volume(g: Geom) -> float:
    s = g.size
    if g.type == "box":
        return 8.0 * s[0] * s[1] * s[2]
    if g.type == "cylinder":
        return math.pi * s[0] ** 2 * 2.0 * s[1]
    if g.type == "sphere":
        return 4.0 / 3.0 * math.pi * s[0] ** 3
    if g.type == "capsule":
        return math.pi * s[0] ** 2 * 2.0 * s[1] + 4.0 / 3.0 * math.pi * s[0] ** 3
    raise ValueError(f"geom type {g.type!r} not in the library")


def _local_inertia(g: Geom, m: float) -> np.ndarray:
    s = g.size
    if g.type == "box":
        a, b, c = (2 * s[0]) ** 2, (2 * s[1]) ** 2, (2 * s[2]) ** 2
        return np.diag([m * (b + c) / 12, m * (a + c) / 12, m * (a + b) / 12])
    if g.type in ("cylinder", "capsule"):
        r, L = s[0], 2 * s[1] + (2 * s[0] if g.type == "capsule" else 0.0)   # capsule ~ cylinder over its full length
        ixx = m * (3 * r * r + L * L) / 12
        return np.diag([ixx, ixx, m * r * r / 2])
    if g.type == "sphere":
        return np.eye(3) * (0.4 * m * s[0] ** 2)
    raise ValueError(g.type)


def geom_corners(g: Geom) -> np.ndarray:
    """8 corners of the geom's own bounding box, in the body frame."""
    s = g.size
    if g.type == "box":
        h = np.array(s[:3])
    elif g.type == "cylinder":
        h = np.array([s[0], s[0], s[1]])
    elif g.type == "capsule":
        h = np.array([s[0], s[0], s[1] + s[0]])
    else:
        h = np.array([s[0]] * 3)
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
    return c @ qmat(g.quat).T + np.asarray(g.pos, float)


def body_hull(b: Body) -> tuple[np.ndarray, np.ndarray]:
    pts = np.vstack([geom_corners(g) for g in b.geoms if g.collide] or [np.zeros((1, 3))])
    return pts.min(0), pts.max(0)


def compute_inertial(b: Body) -> tuple[float, np.ndarray, np.ndarray, str]:
    """(mass kg, com, 3x3 inertia about com in the body frame, source text). Rules = mujoco_scene.mesh_mass:
    ("solid",): every geom with a phys class = its volume x the class density (geoms are solid primitives);
    ("hollow_shell", cls): collider hull box area x the class wall thickness x density, inertia of the uniform hull box;
    ("machine",): steel skin of the hull + MACHINE_FILL x hull volume, inertia of the uniform hull box."""
    rule = b.mass_rule[0]
    if rule in ("hollow_shell", "machine"):
        lo, hi = body_hull(b)
        dims = np.maximum(hi - lo, 1e-3)
        area = 2 * (dims[0] * dims[1] + dims[0] * dims[2] + dims[1] * dims[2])
        vol = {"volume_m3": float(np.prod(dims)), "hull_volume_m3": float(np.prod(dims)), "hull_area_m2": float(area),
               "area_m2": float(area), "method": "collider hull box"}
        cls = b.mass_rule[1] if rule == "hollow_shell" else "steel"
        m, why = mesh_mass("rigid", cls, rule, vol)
        com = (lo + hi) / 2
        a, bb, c = dims ** 2
        inert = np.diag([m * (bb + c) / 12, m * (a + c) / 12, m * (a + bb) / 12])
        return float(m), com, inert, f"code: mujoco_scene.mesh_mass {why}; inertia = uniform hull box (approximation)"
    ms, coms, inerts = [], [], []
    classes = set()
    for g in b.geoms:
        if not g.phys:
            continue
        v = geom_volume(g)
        m, _why = mesh_mass("rigid", g.phys, "solid", {"volume_m3": v, "method": f"primitive {g.type}",
                                                       "hull_volume_m3": v, "hull_area_m2": 0.0, "area_m2": 0.0})
        R = qmat(g.quat)
        ms.append(m)
        coms.append(np.asarray(g.pos, float))
        inerts.append(R @ _local_inertia(g, m) @ R.T)
        classes.add(g.phys)
    if not ms:
        return 0.0, np.zeros(3), np.zeros((3, 3)), "no massive geom"
    M = float(sum(ms))
    com = sum(m * c for m, c in zip(ms, coms)) / M
    inert = np.zeros((3, 3))
    for m, c, I in zip(ms, coms, inerts):
        d = c - com
        inert += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    dens = ", ".join(f"{k} {MATERIALS[k][0]:g}" for k in sorted(classes))
    return M, com, inert, (f"code: sum of primitive volumes x density via mujoco_scene.mesh_mass solid rule ({dens} kg/m^3); "
                           "inertia = sum of primitive inertias, parallel axis")


# ── small builders used by the library ──────────────────────────────────────────────────────────────────────────────


def box(name, center, full_size, mat="carcass", phys="engineered_wood", collide=True, quat=IDQ) -> Geom:
    fs = [float(x) for x in full_size]
    if min(fs) <= 0:
        raise ValueError(f"{name}: non-positive box size {fs}")
    return Geom(name, "box", tuple(x / 2.0 for x in fs), tuple(float(x) for x in center), tuple(quat), mat, phys, collide)


def cyl(name, center, r, length, mat="steel", phys="steel", collide=True, quat=IDQ) -> Geom:
    return Geom(name, "cylinder", (float(r), float(length) / 2.0), tuple(float(x) for x in center), tuple(quat), mat,
                phys, collide)


def sphere(name, center, r, mat="rubber", phys="rubber", collide=True) -> Geom:
    return Geom(name, "sphere", (float(r),), tuple(float(x) for x in center), IDQ, mat, phys, collide)


def capsule(name, a, b, r, mat="handle", phys="aluminium", collide=True) -> Geom:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d / L)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        q = IDQ if d[2] > 0 else qx(180)
    else:
        q = quat_axis(axis / s, math.degrees(math.atan2(s, float(np.dot(z, d / L)))))
    return Geom(name, "capsule", (float(r), L / 2.0), tuple((a + b) / 2.0), q, mat, phys, collide)
