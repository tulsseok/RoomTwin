"""S2 program part: the builder agent WRITES each object's geometry program itself.

The builder writes each object's geometry code from the photos; the skills are tools it may call, not a closed choice
list.

ONE source: the program is a folder <room>/source/programs/<id>/ (program.py + optional asset files). The object's
fragment (<room>/source/objects/<id>.json) is an ordinary S2 fragment whose part is "program" and whose args name the
folder and its md5 - so build_mjcf (MJCF) and build_blend (Blender, which draws the MJCF build) read it like any part.
Placement = the S2 rule (origin = bottom centre of the measured box, yaw = box yaw + turn_deg); the program draws in
that part frame (width x, depth y with the FRONT at -y, z up, metres) and may draw outside the box (code reports the
difference, never refuses it: "VLM proposes, code checks").

Program contract (program.py):   def build(kit, obj) -> kit.Part
  obj  = {"id", "label", "size": [w, d, h] of the box in the part frame, "turn_deg", "floor_z": floor height in the part
          frame, "neighbours": [{"id", "label", "center", "size", "yaw_deg"} in the part frame], "box_scan": {"pose", "size"}}
  kit  = Kit below: the frozen library's tree classes (Body, Geom, Joint, Flex, Part, box, cyl, sphere, capsule, qx, qy,
          qz, qmul, quat_axis), library(name, **args) = any S2 part (library + composites, soft_drape / soft_cushion =
          the S7 / S8 recipes), attach(parent_body, part, pos, quat) = put a library part inside the program's tree,
          mesh(name, V, F, ...) = a free-form mesh geom (rounded_box / lathe / extrude / torus / pillow make V, F),
          material(name, rgb, alpha=1, emission=0) = a colour of this object (also for a soft part: flex.mat = the name;
          emission > 0 only for a surface that gives off light itself), spring(joint, stiffness, springref_deg, damping) = S6 numbers on
          a joint, asset(name) = a file of the program folder, skill(name) = a harness skill module (s4_collider,
          s6_sprung_joint, s7_cloth, s8_soft_cushion ...) for its numbers, np, trimesh, math.
Mass: primitives by the library rule (volume x MATERIALS density); a mesh geom with a phys class adds its trimesh volume
x density (watertight, else its convex hull) to the body's inertial in finish(). Mesh colliders = MuJoCo's convex hull of
the mesh (an agent that needs a hollow shape adds primitive colliders or several meshes).
Soft parts drawn through kit.library get the detail budget of the object's rank (args "budget", set by build_mjcf).
0 model calls. Runs in the MuJoCo 4 python.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    from . import _base
except ImportError:                                   # loaded by file path / run as a script
    import importlib.util as _ilu
    _s = _ilu.spec_from_file_location("_s2_base", Path(__file__).with_name("_base.py"))
    _base = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_base)

PART_NAME = "program"
ENTRY = "program.py"
# A build that
# stands OUT of its measured box (built side - measured side, joints at 0 = rest pose, so a moving part's sweep is not
# counted) by more than max(SIZE_OVER_ABS_M, SIZE_OVER_REL x measured side) is returned to the builder with the numbers
# (the existing one-repair path of loop.AgentRun). A build SMALLER than its box passes (box holds clutter / the photos
# show a smaller thing). POST-HOC thresholds, chosen after seeing two development rooms (footprint only).
SIZE_OVER_ABS_M = 0.25   # [arbitrary, post-hoc] absolute m
SIZE_OVER_REL = 0.25     # [arbitrary, post-hoc] relative to the measured side (a tall box tolerates more)
_BUILT = {}            # (object id, md5) -> {"meshes": [...], "springs": {...}, "materials": {...}, "notes": [...]} (finish / author read it)


def folder_md5(d) -> str:
    """md5 over the program folder (sorted relative paths + bytes; no __pycache__ / .pyc)."""
    d = Path(d)
    h = hashlib.md5()
    for f in sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"):
        h.update(f.relative_to(d).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- mesh makers (pure numpy)
def _np():
    import numpy as np
    return np


def rounded_box(size, r, seg=4):
    """Box of full size (x, y, z) with every edge rounded by radius r (seg steps per quarter). -> (V, F), centred."""
    np = _np()
    sx, sy, sz = (float(v) / 2 for v in size)
    r = max(0.0, min(float(r), sx, sy, sz) - 1e-6)
    n = max(1, int(seg))
    ang = [k * (math.pi / 2) / n for k in range(n + 1)]
    pts = []
    for zs in (-1, 1):
        for a in ang:                                   # latitude rings of the rounded edge
            zc, rr = (sz - r) * zs + r * zs * math.sin(a), r * math.cos(a)
            ring = []
            for q, (cx, cy) in enumerate(((sx - r, sy - r), (-(sx - r), sy - r), (-(sx - r), -(sy - r)), (sx - r, -(sy - r)))):
                for b in ang:
                    t = q * math.pi / 2 + b
                    ring.append((cx + (r * 0 + rr) * math.cos(t), cy + rr * math.sin(t), zc))
            pts.append(ring)
    pts = pts[:n + 1][::-1] + pts[n + 1:]              # bottom pole ring first ... top pole ring last
    return _loft(np.array(pts, float))


def _loft(rings):
    """rings (k, m, 3), closed around m, open along k; caps at both ends. -> (V, F)."""
    np = _np()
    k, m, _ = rings.shape
    V = rings.reshape(-1, 3)
    F = []
    for i in range(k - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
            F += [(a, b, c), (a, c, d)]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, rings[0].mean(0), rings[-1].mean(0)])
    for j in range(m):
        F.append((c0, (j + 1) % m, j))
        F.append((c1, (k - 1) * m + j, (k - 1) * m + (j + 1) % m))
    return V, np.array(F, int)


def lathe(profile, seg=32):
    """Surface of revolution about z: profile = [(radius, z), ...] bottom to top. -> (V, F) (vase, lamp shade, bowl, leg)."""
    np = _np()
    rings = [[(r * math.cos(2 * math.pi * j / seg), r * math.sin(2 * math.pi * j / seg), z) for j in range(seg)] for r, z in profile]
    return _loft(np.array(rings, float))


def extrude(polygon, h, z0=0.0):
    """Prism of a closed 2D polygon [(x, y), ...] (counter-clockwise) from z0 to z0 + h. -> (V, F) (a convex or star-shaped outline)."""
    np = _np()
    ring = lambda z: [(float(x), float(y), z) for x, y in polygon]   # noqa: E731
    return _loft(np.array([ring(z0), ring(z0 + float(h))], float))


def torus(R, r, seg=32, seg_r=12):
    np = _np()
    V, F = [], []
    for i in range(seg):
        u = 2 * math.pi * i / seg
        for j in range(seg_r):
            v = 2 * math.pi * j / seg_r
            V.append(((R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)))
    for i in range(seg):
        for j in range(seg_r):
            a, b = i * seg_r + j, ((i + 1) % seg) * seg_r + j
            c, d = ((i + 1) % seg) * seg_r + (j + 1) % seg_r, i * seg_r + (j + 1) % seg_r
            F += [(a, b, c), (a, c, d)]
    return np.array(V, float), np.array(F, int)


def pillow(size, puff=0.5, seg=12):
    """Cushion / pillow: a box of full size whose faces bulge (puff = share of the half height kept at the rim). -> (V, F)."""
    np = _np()
    V, F = rounded_box(size, min(size) * 0.25, max(2, seg // 3))
    sx, sy, sz = (float(v) / 2 for v in size)
    w = np.clip(1 - (V[:, 0] / sx) ** 2, 0, 1) * np.clip(1 - (V[:, 1] / sy) ** 2, 0, 1)
    V = V.copy()
    V[:, 2] = V[:, 2] * (float(puff) + (1 - float(puff)) * w)
    return V, F


# ----------------------------------------------------------------------------------------------- the kit
class Kit:
    """What a program may use (module docstring). One Kit per program run."""

    def __init__(self, folder, oid, budget=None):
        base = _base.setup()
        from litereality_agent.twin.parts import model as M
        import numpy as np
        self._M, self.np, self.math = M, np, math
        self.folder, self.oid, self.budget = Path(folder), str(oid), dict(budget or {})
        for k in ("Body", "Geom", "Joint", "Flex", "Part", "box", "cyl", "sphere", "capsule", "qx", "qy", "qz", "qmul", "quat_axis", "IDQ"):
            setattr(self, k, getattr(M, k))
        self.rounded_box, self.lathe, self.extrude, self.torus, self.pillow = rounded_box, lathe, extrude, torus, pillow
        self.meshes, self.springs, self.materials, self.flexes, self.notes = [], [], {}, [], []
        self._fit_flex = []                            # (flex, fitted spacing, dim, vertex cap) of library soft parts
        self._base = base

    @property
    def trimesh(self):
        import trimesh
        return trimesh

    def library(self, name, **args):
        """Any S2 part (library.PARTS + composites). A part with a "spacing" argument (soft sheet / volume) gets at
        least the finest grid of the object's rank (detail budget, kinds/candidates.DETAIL) and is coarsened until its
        vertices fit the rank's flex_verts_max (candidates.flex_grids rule)."""
        from . import api as s2
        reg = s2._registry()[0]
        if name not in reg:
            raise ValueError(f"unknown library part {name!r}; kit.library_names() lists them")
        import inspect
        sig = inspect.signature(reg[name]).parameters
        if "spacing" in sig and self.budget:
            from harness.kinds import candidates as K
            dims = [float(args[k]) if args.get(k) is not None else float(sig[k].default) for k in ("w", "d", "h") if k in sig]
            sp = float(args.get("spacing") or sig["spacing"].default)
            fine = self.budget.get("volume_spacing_m" if len(dims) == 3 else "cloth_spacing_m") or sp
            cap = self.budget.get("flex_verts_max") or 10 ** 9
            sp = max(sp, float(fine))
            n = lambda s: int(math.prod(K._grid_counts(dims, s)))   # noqa: E731
            fit = (self.budget.get("spacing_fit") or {}).get(str(len(dims)))
            if fit:                                    # spacing fitted by the S3 behaviour loop, used as it is
                sp, cap = float(fit), max(cap, n(float(fit)))
                self.notes.append(f"library {name}: soft grid spacing {sp:.4f} m fitted by the behaviour loop (test_fit)")
                part = reg[name](**dict(args, spacing=round(sp, 5)))
                for f in part.flexes:                  # a program that writes its OWN lattice keeps this spacing
                    self._fit_flex.append((f, float(fit), len(dims), cap))   # (run_program -> refine_to_spacing)
                return part
            while n(sp) > cap and sp < max(dims):
                sp *= 1.05
            if abs(sp - float(args.get("spacing") or sig["spacing"].default)) > 1e-9:
                self.notes.append(f"library {name}: soft grid spacing {sp:.4f} m (detail budget of the object's rank)")
            args = dict(args, spacing=round(sp, 5))
        return reg[name](**args)

    @staticmethod
    def library_names():
        from . import api as s2
        return s2.part_names()

    def attach(self, parent, part, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
        """Put a (library) part into this program's tree at pos / quat of parent's frame (parent = a Body of the
        program, normally the root). Its flex items are moved by the same transform. -> the attached root Body."""
        np, M = self.np, self._M
        R, t = M.qmat(quat), np.asarray(pos, float)
        for f in part.flexes:
            g = M.Flex(f.name, f.kind, None if f.points is None else np.asarray(f.points, float) @ R.T + t, f.elements,
                       np.asarray(f.surface_vertices, float) @ R.T + t, f.surface_faces, dict(f.props), f.mat)
            self.flexes.append(g)
            for ff, sp_, dim_, cap_ in list(self._fit_flex):   # the attached copy carries the fitted spacing
                if ff is f:
                    self._fit_flex.append((g, sp_, dim_, cap_))
        if part.root is None:
            return None
        part.root.pos, part.root.quat = tuple(float(x) for x in pos), tuple(float(x) for x in quat)
        if parent is None:
            raise ValueError("attach: give the parent body")
        parent.children.append(part.root)
        return part.root

    def material(self, name, rgb, alpha=1.0, emission=0.0):
        """rgb = sRGB 0..1 as seen in the photo. -> the material name to give a geom (mat=...) or a soft part (flex.mat).
        emission (optional, default 0) = the surface gives off light itself (a lit strip, a screen that is on): 0 = none,
        1 = it shows its own colour at full brightness with no lamp on it. Stored once as LINEAR colour (the record
        Blender reads); the MJCF encoding is made only when the scene file is written (finish)."""
        full = f"{self.oid}.{name}"
        lin = [((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in (float(x) for x in rgb)]
        emission = float(emission)
        if not (0.0 <= emission <= 10.0):
            raise ValueError(f"material {name}: emission {emission} outside 0..10")
        self.materials[full] = {"rgb_linear": [round(v, 5) for v in lin], "alpha": float(alpha), "emission": emission}
        return full

    def mesh(self, name, V, F, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), mat="carcass", phys="engineered_wood", collide=True):
        """A free-form mesh geom (vertices V (n, 3) in metres around pos, faces F (m, 3)). Add it with body.add(...).
        phys = MATERIALS class for its mass (None = look only, massless); collide False = look only."""
        np = self.np
        V, F = np.asarray(V, float), np.asarray(F, int)
        if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or F.ndim != 2 or F.shape[1] != 3 or F.min() < 0 or F.max() >= len(V):
            raise ValueError(f"mesh {name}: need V (n>=4, 3) and F (m, 3) indexing V")
        g = self._M.Geom(name, "mesh", (0.0,), tuple(float(x) for x in pos), tuple(float(x) for x in quat), mat, None, bool(collide))
        self.meshes.append({"geom": g, "V": V, "F": F, "phys": phys})
        return g

    def spring(self, joint, stiffness, springref_deg=0.0, damping=0.0):
        """S6 numbers on a joint of this program (joint = the Joint object). Hinge stiffness N m/rad, slide N/m."""
        self.springs.append({"joint": joint, "stiffness": float(stiffness), "springref_deg": float(springref_deg), "damping": float(damping)})
        return joint

    def asset(self, name):
        p = (self.folder / name).resolve()
        if self.folder.resolve() not in p.parents or not p.is_file():
            raise FileNotFoundError(f"asset {name!r} is not a file of the program folder")
        return p

    def skill(self, name):
        import importlib
        for mod in ("api", name.split("_", 1)[-1], "skill"):
            try:
                return importlib.import_module(f"harness.skills.{name}.{mod}")
            except ImportError:
                continue
        raise ImportError(f"no module of skill {name}")


def _paths(part):
    """{id(geom or joint): (body path under the object, name)} with the writer's naming (root body = '')."""
    out = {}

    def walk(b, here):
        for g in b.geoms:
            out[id(g)] = (here, g.name)
        for j in b.joints:
            out[id(j)] = (here, j.name)
        for c in b.children:
            walk(c, f"{here}/{c.name}" if here else c.name)
    if part.root is not None:
        walk(part.root, "")
    return out


def _red_refine(P, E):
    """One uniform refinement: a tet -> 8 (edge midpoints, octahedron split on its shortest diagonal), a triangle -> 4.
    Shared edges share their midpoint, so the refined mesh stays conforming. Orientation of every child = its parent's."""
    np = _np()
    P, E = np.asarray(P, float), np.asarray(E, int)
    dim = E.shape[1] - 1
    mid, pts = {}, [p for p in P]

    def m(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in mid:
            mid[k] = len(pts)
            pts.append((P[a] + P[b]) / 2)
        return mid[k]
    out = []
    for e in E:
        if dim == 2:
            a, b, c = (int(x) for x in e)
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            continue
        a, b, c, d = (int(x) for x in e)
        ab, ac, ad, bc, bd, cd = m(a, b), m(a, c), m(a, d), m(b, c), m(b, d), m(c, d)
        X = np.array(pts)
        diag = min(((ab, cd), (ac, bd), (ad, bc)), key=lambda q: float(np.linalg.norm(X[q[0]] - X[q[1]])))
        kids = [(a, ab, ac, ad), (ab, b, bc, bd), (ac, bc, c, cd), (ad, bd, cd, d)]
        ring = {(ab, cd): (ac, bc, bd, ad), (ac, bd): (ab, bc, cd, ad), (ad, bc): (ab, bd, cd, ac)}[diag]
        for i in range(4):
            kids.append((diag[0], diag[1], ring[i], ring[(i + 1) % 4]))
        s0 = np.sign(np.linalg.det(np.array([P[b] - P[a], P[c] - P[a], P[d] - P[a]])))
        for k in kids:
            v = np.linalg.det(np.array([X[k[1]] - X[k[0]], X[k[2]] - X[k[0]], X[k[3]] - X[k[0]]]))
            out.append(k if np.sign(v) == s0 else (k[0], k[2], k[1], k[3]))
    return np.array(pts), np.array(out, int)


def _median_edge(P, E):
    np = _np()
    E = np.asarray(E, int)
    k = E.shape[1]
    ed = np.concatenate([E[:, [i, j]] for i in range(k) for j in range(i + 1, k)])
    return float(np.median(np.linalg.norm(np.asarray(P)[ed[:, 0]] - np.asarray(P)[ed[:, 1]], axis=1)))


def refine_to_spacing(f, sp: float, cap: int) -> dict:
    """(A program that writes its own lattice instead of the library grid would never get the spacing the S3 behaviour
    loop fitted.) A soft part whose program wrote its own points /
    elements is refined uniformly (_red_refine: each refinement halves its edges, the drawn shape is kept exactly)
    while its median edge is more than sqrt(2) x the fitted spacing (= the level whose edge is nearest to it) and its
    points stay <= cap (what the library grid at that spacing would have). The surface is the refined mesh's boundary
    (tets) / the refined triangles (cloth). -> {"levels", "edge_before", "edge_after", "points"}."""
    np = _np()
    P, E = np.asarray(f.points, float), np.asarray(f.elements, int)
    e0 = _median_edge(P, E)
    lv = 0
    while _median_edge(P, E) > math.sqrt(2) * sp and lv < 3:
        P2, E2 = _red_refine(P, E)
        if len(P2) > max(int(cap), len(P)):
            break
        P, E, lv = P2, E2, lv + 1
    if lv:
        f.points, f.elements = P, E
        if E.shape[1] == 4:
            faces = E[:, [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]].reshape(-1, 3)
            _, first, uses = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
            sid, remap = np.unique(faces[first[uses == 1]], return_inverse=True)
            f.surface_vertices, f.surface_faces = P[sid], remap.reshape(-1, 3)
        else:
            f.surface_vertices, f.surface_faces = P, E
    return {"levels": lv, "edge_before": e0, "edge_after": _median_edge(P, E), "points": int(len(P))}


def run_program(folder, oid, obj=None, budget=None):
    """Execute <folder>/program.py build(kit, obj). -> (Part, record {meshes, springs, materials, notes})."""
    folder = Path(folder)
    src = (folder / ENTRY).read_text()
    kit = Kit(folder, oid, budget)
    ns = {"__name__": f"harness_program_{oid}", "__file__": str(folder / ENTRY)}
    sys.path.insert(0, str(folder))
    try:
        exec(compile(src, str(folder / ENTRY), "exec"), ns)               # noqa: S102 - the builder agent's program
        if "build" not in ns:
            raise ValueError("program.py defines no build(kit, obj)")
        part = ns["build"](kit, obj or {})
    finally:
        sys.path.remove(str(folder))
    if not isinstance(part, kit._M.Part):
        raise TypeError(f"build() returned {type(part).__name__}, not kit.Part")
    part.flexes = list(part.flexes) + [f for f in kit.flexes if f not in part.flexes]
    for f, sp, dim, cap in kit._fit_flex:              # program-written lattice -> the loop's spacing
        if "grid" in (f.props or {}) or f.points is None or f.elements is None:
            continue                                   # the library grid (already at sp) or a surface-only part
        r = refine_to_spacing(f, sp, cap)
        if r["levels"]:
            kit.notes.append(f"soft part {f.name}: program lattice refined {r['levels']}x (edge {r['edge_before']:.4f} -> {r['edge_after']:.4f} m) to the behaviour loop's spacing {sp:.4f} m")
    paths = _paths(part)
    meshes = []
    for m in kit.meshes:
        if id(m["geom"]) not in paths:
            raise ValueError(f"mesh {m['geom'].name} was made but never added to a body of the returned part")
        here, gname = paths[id(m["geom"])]
        meshes.append({"body": here, "geom": gname, "V": m["V"], "F": m["F"], "phys": m["phys"], "collide": m["geom"].collide})
    springs = {}
    for s in kit.springs:
        if id(s["joint"]) not in paths:
            raise ValueError("spring(): the joint is not in the returned part")
        here, jn = paths[id(s["joint"])]
        springs[f"{here}/{jn}" if here else jn] = {k: v for k, v in s.items() if k != "joint"}
    if part.root is None and not part.flexes:
        raise ValueError("the program built nothing (no body, no flex)")
    flex_mats = {f.name: f.mat for f in part.flexes}           # finish: a soft part coloured by a program material
    return part, {"meshes": meshes, "springs": springs, "materials": dict(kit.materials), "notes": list(kit.notes), "flex_mats": flex_mats}


def make_part_function(M):
    @M.part_function
    def program(dir: str, md5: str, oid: str, w: float = 1.0, d: float = 1.0, h: float = 1.0, budget=None, obj=None):
        """The builder agent's own program (folder dir, md5 checked: a changed folder is never built under an old name)."""
        got = folder_md5(dir)
        if got != md5:
            raise ValueError(f"program folder {dir}: md5 {got[:8]} != fragment md5 {str(md5)[:8]} (edited after it was written)")
        o = dict(obj or {}, size=[float(w), float(d), float(h)], id=oid)
        part, rec = run_program(dir, oid, o, budget)
        _BUILT[(str(oid), str(md5))] = rec
        part.notes = list(part.notes) + rec["notes"]
        return part
    return program


# ----------------------------------------------------------------------------------------------- after the writer
def finish(scene_xml, fragments, out_dir=None, materials=None) -> dict:
    """Make the writer's file whole for program objects: every mesh geom gets its .obj asset (out_dir/meshes), mesh
    masses join the body inertial (trimesh volume x MATERIALS density, parallel axis), friction from the phys class,
    program materials get their colour (and emission), a soft part coloured by a program material gets that colour
    (the writer alone draws it in its 0.7 grey default). Then the look record (look_record below).
    materials = the room's material overrides (source/materials.json, the writer's own input).
    -> {"programs": {id: {...}}, "look": {...}}. Called by build_mjcf, scene_of and views."""
    _base.setup()
    import numpy as np
    import trimesh
    from litereality_agent.room_ops.export.mujoco_scene import MATERIALS, mj_rgb
    from litereality_agent.twin.parts import model as M
    scene_xml = Path(scene_xml)
    out = Path(out_dir) if out_dir else scene_xml.parent
    tree = ET.parse(scene_xml)
    root = tree.getroot()
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    bodies = {b.get("name"): b for b in root.iter("body")}
    mats = {m.get("name"): m for m in asset.iter("material")}
    rep = {}
    for frag in fragments:
        if frag.get("part") != PART_NAME:
            continue
        oid, md5 = str(frag["id"]), str(frag["args"]["md5"])
        rec = _BUILT.get((oid, md5))
        if rec is None:
            raise RuntimeError(f"program {oid}: not built in this process (writer did not run it)")
        row = {"meshes": 0, "mesh_vertices": 0, "mesh_mass_kg": 0.0, "materials": sorted(rec["materials"]), "springs": sorted(rec["springs"])}
        (out / "meshes").mkdir(parents=True, exist_ok=True)
        add = {}
        for k, m in enumerate(rec["meshes"]):
            bpath = oid if not m["body"] else f"{oid}/{m['body']}"
            gname = f"{bpath}/{m['geom']}"
            body = bodies.get(bpath)
            g = next((x for x in body.findall("geom") if x.get("name") == gname), None) if body is not None else None
            if g is None:
                raise RuntimeError(f"program {oid}: mesh geom {gname} not in the written file")
            f = out / "meshes" / f"{oid}__{k:03d}.obj"
            tm = trimesh.Trimesh(m["V"], m["F"], process=False)
            tm.export(f)
            tm = trimesh.Trimesh(m["V"], m["F"], process=True)      # merged copy for the mass only (outward normals)
            tm.fix_normals()
            ET.SubElement(asset, "mesh", name=gname, file=str(f.resolve()))
            g.set("mesh", gname)
            g.attrib.pop("size", None)
            row["meshes"] += 1
            row["mesh_vertices"] += int(len(m["V"]))
            if m["phys"] and m["phys"] in MATERIALS:
                if m["collide"]:
                    g.set("friction", f"{float(MATERIALS[m['phys']][2]):.6g} 0.005 0.0001")
                solid = tm if tm.is_watertight and tm.volume > 0 else tm.convex_hull
                mass = float(solid.volume) * float(MATERIALS[m["phys"]][0])
                if mass > 0:
                    R = M.qmat([float(x) for x in g.get("quat", "1 0 0 0").split()])
                    p = np.array([float(x) for x in g.get("pos", "0 0 0").split()])
                    com = R @ solid.center_mass + p
                    I = R @ (np.asarray(solid.moment_inertia) * float(MATERIALS[m["phys"]][0])) @ R.T   # trimesh: inertia at density 1, about the centre of mass
                    add.setdefault(bpath, []).append((mass, com, I))
                    row["mesh_mass_kg"] += mass
        for bpath, items in add.items():
            body = bodies[bpath]
            inr = body.find("inertial")
            parts = list(items)
            if inr is not None:
                fi = [float(x) for x in inr.get("fullinertia").split()]
                I0 = np.array([[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]])
                parts.append((float(inr.get("mass")), np.array([float(x) for x in inr.get("pos").split()]), I0))
                body.remove(inr)
            Mt = sum(x[0] for x in parts)
            c = sum(x[0] * x[1] for x in parts) / Mt
            It = np.zeros((3, 3))
            for m_, c_, I_ in parts:
                dd = c_ - c
                It += I_ + m_ * (dd @ dd * np.eye(3) - np.outer(dd, dd))
            It = 0.5 * (It + It.T) + np.eye(3) * 1e-9
            el = ET.Element("inertial", pos=" ".join(f"{v:.6g}" for v in c), mass=f"{Mt:.6g}",
                            fullinertia=" ".join(f"{v:.6g}" for v in (It[0, 0], It[1, 1], It[2, 2], It[0, 1], It[0, 2], It[1, 2])))
            body.insert(0, el)
        for name, mt in rec["materials"].items():
            el = mats.get(name)
            if el is not None:
                el.set("rgba", " ".join(f"{v:.6g}" for v in list(mj_rgb(mt["rgb_linear"])) + [mt["alpha"]]))
                if float(mt.get("emission", 0.0)) > 0:
                    el.set("emission", f"{float(mt['emission']):.6g}")
        for fname, mname in (rec.get("flex_mats") or {}).items():
            mt = rec["materials"].get(mname)
            fc = next((x for x in root.iter("flexcomp") if x.get("name") == f"{oid}/{fname}"), None)
            if mt is not None and fc is not None:
                fc.set("rgba", " ".join(f"{v:.6g}" for v in list(mj_rgb(mt["rgb_linear"])) + [mt["alpha"]]))
                row.setdefault("flex_coloured", []).append(fc.get("name"))
        row["mesh_mass_kg"] = round(row["mesh_mass_kg"], 4)
        rep[oid] = row
    look = look_record(root, fragments, materials)
    look["mjcf_rgba"] = mjcf_rgba(root, look)
    look["mjcf_lights"] = mjcf_lights(root)
    tree.write(scene_xml)
    (out / LOOK_RECORD).write_text(json.dumps(look, indent=1, sort_keys=True) + "\n")
    return {"programs": rep, "look": {"not_recorded": look["not_recorded"], "mjcf_rgba": look["mjcf_rgba"], "mjcf_lights": look["mjcf_lights"],
                                      "encoding": MJCF_ENCODING}}


# ----------------------------------------------------------------------------------------------- look record
# MJCF material rgba = mj_rgb(linear) = the linear colour sRGB-encoded LOOK_RGBA_ENCODE (2) times,
# the encoding MuJoCo's renderer needs; S11 / Blender read that rgba as if it were linear, so every dark colour came out
# light (a dark-brown chair leg linear 0.03 drawn as 0.51). The ONE colour of record is the linear value the builder /
# the writer's table gave; it is written next to the scene (LOOK_RECORD) when the scene is written, and the Blender side
# (build_blend.surfaces) reads it by material name. The MJCF material colours are not changed by it.
LOOK_RECORD = "look_linear.json"


def look_record(root, fragments, overrides=None) -> dict:
    """{"materials": {MJCF material name: {"rgb_linear", "alpha", "emission"}}, "flexes": {flexcomp name: material
    name}, "not_recorded": [material / flex names with no linear value]}. Sources: program materials (_BUILT, the
    builder's sRGB -> linear), the writer's own table (writer.MATERIAL_DEFAULTS + the room's overrides, the same lookup as
    writer._material_rgba). A flex of a library part names no material in the file: its writer material is the palette
    entry whose encoded rgba string the writer wrote (the writer's lookup run forward, never a decode)."""
    from litereality_agent.room_ops.export.mujoco_scene import mj_rgb
    from litereality_agent.twin.parts import writer as Wr
    overrides = overrides or {}
    table = {}
    for name in set(Wr.MATERIAL_DEFAULTS) | set(overrides):
        lin, alpha = Wr.MATERIAL_DEFAULTS.get(name, ([0.7, 0.7, 0.7], 1.0))
        o = overrides.get(name) or {}
        table[name] = {"rgb_linear": [float(v) for v in o.get("rgb_linear", lin)], "alpha": float(o.get("alpha", alpha)),
                       "emission": float(o.get("emission", 0.0))}
    flexes = {}
    for frag in fragments:
        rec = _BUILT.get((str(frag.get("id")), str((frag.get("args") or {}).get("md5")))) if frag.get("part") == PART_NAME else None
        if rec is None:
            continue
        for name, mt in rec["materials"].items():
            table[name] = {"rgb_linear": [float(v) for v in mt["rgb_linear"]], "alpha": float(mt["alpha"]),
                           "emission": float(mt.get("emission", 0.0))}
        for fname, mname in (rec.get("flex_mats") or {}).items():
            flexes[f"{frag['id']}/{fname}"] = mname
    asset = root.find("asset")
    used = [m.get("name") for m in (asset.iter("material") if asset is not None else [])]
    by_rgba = {}
    for name, mt in sorted(table.items()):
        by_rgba.setdefault(Wr.f6(list(mj_rgb(mt["rgb_linear"])) + [mt["alpha"]]), name)
    missing = [n for n in used if n not in table]
    for fc in root.iter("flexcomp"):
        n = fc.get("name")
        if n in flexes and flexes[n] in table:
            continue
        hit = by_rgba.get(fc.get("rgba"))
        if hit is not None:
            flexes[n] = hit
        else:
            missing.append(n)
    recorded = {n: table[n] for n in used if n in table}
    recorded.update({flexes[f]: table[flexes[f]] for f in flexes if flexes[f] in table})
    return {"schema": "look_linear/1", "producer": "s2_part_mjcf.program.finish",
            "reader": "harness.orchestrate.build_blend.surfaces (Blender / S11 colour of every surface)",
            "encoding": "MJCF material rgba = mj_rgb(rgb_linear) (base mujoco_scene.LOOK_RGBA_ENCODE sRGB encodes); emission = MJCF material emission",
            "materials": recorded, "flexes": flexes, "not_recorded": sorted(missing)}


# The deliverable is looked at in the default MuJoCo 4.0.1 viewer (mujoco.viewer = the classic OpenGL renderer, the same one as
# mujoco.Renderer). That renderer shows a material rgba AS IT IS (shading
# multiplies it, no sRGB conversion; measured). The writer encodes LOOK_RGBA_ENCODE = 2 times (made for the Filament renderer),
# so a dark colour showed light (TV linear 0.02 -> displayed 0.43). The MJCF rgba of every recorded colour is written
# sRGB-encoded MJCF_RGBA_ENCODE times from the linear colour of record (the record itself is unchanged).
MJCF_RGBA_ENCODE = 1
FACECOL_TEX = "/facecol"           # name suffix of the texture S2 api._mesh_face_texture writes (GLB base colour per face)
MJCF_ENCODING = "srgb1_classic"   # BUILD.json name of this encoding


def _srgb(x):
    import numpy as np
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def mjcf_rgba(root, look) -> dict:
    """Write the MJCF rgba of every material / flexcomp of the look record = the linear colour of record sRGB-encoded
    MJCF_RGBA_ENCODE times (+ its alpha). Readers: the MuJoCo viewer / mujoco.Renderer (what a robot-learning user
    opens), views.review_sheet. Blender / S11 colours come from the record (build_blend._linear_colours), not from
    this rgba. -> {"encode_times", "viewer", "materials": n, "flexes": n, "not_reencoded": [names kept as written]}."""
    import numpy as np
    mats, flexes = look.get("materials") or {}, look.get("flexes") or {}

    def enc(mt):
        v = np.asarray(mt["rgb_linear"], float)
        for _ in range(MJCF_RGBA_ENCODE):
            v = _srgb(v)
        return " ".join(f"{float(x):.6g}" for x in list(v) + [float(mt.get("alpha", 1.0))])
    n_m, n_f, kept = 0, 0, []
    asset = root.find("asset")
    for el in (asset.iter("material") if asset is not None else []):
        mt = mats.get(el.get("name"))
        if mt is None:
            kept.append(el.get("name"))
            continue
        el.set("rgba", enc(mt))
        n_m += 1
    for fc in root.iter("flexcomp"):
        mt = mats.get(flexes.get(fc.get("name")))
        if mt is None:
            kept.append(fc.get("name"))
            continue
        fc.set("rgba", enc(mt))
        n_f += 1
    return {"encode_times": MJCF_RGBA_ENCODE, "viewer": "MuJoCo classic renderer (mujoco.viewer / mujoco.Renderer): rgba shown as written",
            "materials": n_m, "flexes": n_f, "not_reencoded": sorted(str(k) for k in kept)}


# ----------------------------------------------------------------------------------------------- textures
# MuJoCo and Blender must show the same textures, so nothing is edited twice.
# The look record (LOOK_RECORD) is the ONE source: S11 pbr writes tiles.json; texture_rows puts one "texture" per row into the
# record; mjcf_textures writes the MJCF from the record; build_blend.surfaces reads albedo + UV from the compiled MJCF and the
# normal / roughness from the same row (named by the MJCF texture "pbr/<row>").
TEX_PREFIX = "pbr/"
TEX_CREASE_DEG = 30.0      # [arbitrary] smooth visual normals across edges under this angle


def texture_rows(look, tiles) -> dict:
    """Add materials[<row>]["texture"] = {albedo, normal, roughness, tile_m, uv, source[, geoms]} from S11 pbr tiles.json.
    A group whose geoms share their material with other groups (shell walls / ceiling) gets its own row "<material>@<group>"
    (same rgb_linear / alpha / emission) with its geom list; an object material row is the material itself (all its geoms).
    -> {"rows": n, "split_rows": [...]}"""
    mats = look.setdefault("materials", {})
    by_mat = {}
    for k, g in tiles["groups"].items():
        by_mat.setdefault(g["material"], []).append(k)
    n, split = 0, []
    for k, g in tiles["groups"].items():
        base = g["material"]
        if base not in mats:
            continue
        tex = {"albedo": g["albedo"], "normal": g["normal"], "roughness": g["roughness"], "tile_m": g["tile_m"],
               "uv": "metric: dominant body-frame axis per triangle, (u, v) = the other body-frame coordinates / tile_m",
               "source": {**g["source"], "retrieval": (g.get("retrieval_top3") or [{}])[0].get("set")}, "seam_ratio": g.get("seam_ratio")}
        if g.get("level_ratio") is not None:                    # per shell group brightness vs its shared material
            tex["level_ratio"] = float(g["level_ratio"])
        if g["kind"] == "shell" or len(by_mat[base]) > 1:
            row = f"{base}@{k}"
            mats[row] = {**{a: b for a, b in mats[base].items() if a != "texture"}, "texture": {**tex, "geoms": list(g["geoms"])}}
            split.append(row)
        else:
            mats[base] = {**mats[base], "texture": tex}
        n += 1
    look["texture_schema"] = ("materials[row].texture = {albedo sRGB png (linear mean = rgb_linear), normal png (OpenGL), roughness, "
                              "tile_m, uv, source[, geoms]}; MJCF texture / material 'pbr/<row>' (program.mjcf_textures)")
    return {"rows": n, "split_rows": split}


def _corner_normals(V, F):
    import numpy as np
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1, keepdims=True)
    fn = n / np.maximum(a, 1e-12)
    vk = np.unique(np.round(V / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    cos_c = math.cos(math.radians(TEX_CREASE_DEG))
    by_v = {}
    for f in range(len(F)):
        for j in range(3):
            by_v.setdefault(vk[F[f, j]], []).append(f)
    out = np.zeros((len(F), 3, 3))
    for f in range(len(F)):
        for j in range(3):
            fs = by_v[vk[F[f, j]]]
            nb = fn[fs]
            k = nb @ fn[f] >= cos_c
            s_ = (nb[k] * a[fs][k]).sum(0)
            out[f, j] = s_ / max(np.linalg.norm(s_), 1e-12)
    return out


def metric_uv(V, F, R_g, p_g, tile_m):
    """per triangle corner UV: the body-frame coordinates of the triangle's dominant-axis plane / tile_m (one tile = tile_m
    on the surface; continuous across the geoms of one body)"""
    import numpy as np
    T = (V @ R_g.T + p_g)[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    other = np.array([[1, 2], [0, 2], [0, 1]])[np.abs(n).argmax(1)]
    u = np.take_along_axis(T, other[:, None, 0:1].repeat(3, 1), 2)[..., 0]
    v = np.take_along_axis(T, other[:, None, 1:2].repeat(3, 1), 2)[..., 0]
    return np.stack([u, v], -1) / tile_m


def _write_uv_obj(path, V, F, uvF, nF):
    L = ["# program.mjcf_textures metric-UV visual mesh"]
    L += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in V]
    L += [f"vt {u:.6f} {1.0 - v:.6f}" for u, v in uvF.reshape(-1, 2)]          # OBJ v from the bottom
    L += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in nF.reshape(-1, 3)]
    for i, f in enumerate(F):
        L.append("f " + " ".join(f"{f[j] + 1}/{3 * i + j + 1}/{3 * i + j + 1}" for j in range(3)))
    Path(path).write_text("\n".join(L) + "\n")


def mjcf_textures(scene_xml, root, look) -> dict:
    """Write every textured record row into the MJCF tree `root` of `scene_xml` (compiled once here for the geometry):
    <texture type=2d> albedo + normal, material 'pbr/<row>' with <layer role=rgb/normal> (the MuJoCo classic renderer draws the
    rgb layer), rgba = the base material's displayed rgba / the texture's mean sRGB (MuJoCo multiplies texel x
    rgba, so its mean colour stays what the file showed; Blender reads the texture at the record level), specular / shininess of
    the base; each target geom gets a visual-only mesh geom (contype 0, conaffinity 0, mass 0, same body / pos / quat / group)
    with metric UVs (metric_uv); the original geom stays for collision, drawn rgba 0. Physics unchanged.
    -> {"rows", "textured_geoms", "skipped"}"""
    import numpy as np
    import mujoco as mj
    from PIL import Image
    from harness.skills.s11_light_colour import texel_grid as TG
    scene_xml = Path(scene_xml)
    objd = scene_xml.parent / "pbr_obj"
    objd.mkdir(exist_ok=True)
    m = mj.MjModel.from_xml_path(str(scene_xml))
    asset = root.find("asset")
    mat_el = {e.get("name"): e for e in asset.iter("material")}
    geoms = {g.get("name"): (g, p) for p in root.iter() for g in p.findall("geom") if g.get("name")}
    rows = {k: v for k, v in (look.get("materials") or {}).items() if v.get("texture")}
    claimed = {gn for v in rows.values() for gn in v["texture"].get("geoms", [])}
    done, skipped = [], []
    for row, v in sorted(rows.items()):
        t = v["texture"]
        base = row.split("@")[0]
        tn = TEX_PREFIX + row
        be = mat_el.get(base)
        # POST-HOC (Blender novel views of one development room came out brighter): the delivered room shows the base
        # material's MJCF rgba (P4 finish), not the record's rgb_linear -> the tile pattern is levelled HERE to that displayed
        # colour (sRGB once, decoded), written next to the scene and named in the row; MuJoCo and Blender read that file.
        b_rgba = np.array([float(x) for x in be.get("rgba", "1 1 1 1").split()]) if be is not None else np.ones(4)
        dec = lambda u: np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)
        enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 0, 1) ** (1 / 2.4) - 0.055)
        lin = dec(np.asarray(Image.open(t["albedo"]).convert("RGB"), np.float32) / 255)
        disp = dec(b_rgba[:3])
        if t.get("level_ratio") is not None:
            # a shell group row keeps the hue of its own (photo-recoloured) set and takes the displayed luminance of
            # the shared base material x the group's photo luminance ratio (walls / ceiling no longer one colour)
            lw = np.array([0.2126, 0.7152, 0.0722])
            tm = lin.reshape(-1, 3).mean(0)
            disp = tm * (float(disp @ lw) * float(t["level_ratio"]) / max(float(tm @ lw), 1e-4))
        lvl = np.clip(lin * (disp / np.maximum(lin.reshape(-1, 3).mean(0), 1e-4)), 0, 1)
        lvl_png = objd / f"albedo_{row.replace('/', '__').replace('@', '__')}.png"
        Image.fromarray((enc(lvl) * 255 + 0.5).astype(np.uint8)).save(lvl_png)
        t["albedo_level"], t["level_rgb_linear"] = str(lvl_png), [round(float(x), 6) for x in disp]
        t["level_from"] = ("base material MJCF rgba luminance x level_ratio, hue of the recoloured set" if t.get("level_ratio") is not None
                           else "base material MJCF rgba (displayed colour after the P4 finish), sRGB-decoded once")
        tmean = enc(lvl).reshape(-1, 3).mean(0)
        fac = np.clip((enc(disp) if t.get("level_ratio") is not None else b_rgba[:3]) / np.maximum(tmean, 1e-3), 0, 1)
        asset.append(ET.Element("texture", {"name": tn, "type": "2d", "file": str(lvl_png)}))
        asset.append(ET.Element("texture", {"name": tn + "/normal", "type": "2d", "file": str(t["normal"])}))
        att = {"name": tn, "rgba": " ".join(f"{x:.6g}" for x in fac) + f" {float(v.get('alpha', 1.0)):.6g}"}
        for a in ("specular", "shininess", "reflectance", "emission"):
            if be is not None and be.get(a) is not None:
                att[a] = be.get(a)
        me = ET.Element("material", att)
        me.append(ET.Element("layer", {"texture": tn, "role": "rgb"}))
        me.append(ET.Element("layer", {"texture": tn + "/normal", "role": "normal"}))
        asset.append(me)
        targets = list(t["geoms"]) if "geoms" in t else [n for n, (el, _) in geoms.items() if el.get("material") == base and n not in claimed]
        for name in targets:
            g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name)
            tv = TG.geom_tris(m, g) if g >= 0 else None
            if tv is None or name not in geoms:
                skipped.append(name)
                continue
            V, F = tv
            Rg = np.zeros(9); mj.mju_quat2Mat(Rg, m.geom_quat[g].astype(float))
            uv = metric_uv(V, F, Rg.reshape(3, 3), m.geom_pos[g].astype(float), float(t["tile_m"]))
            op = objd / f"{name.replace('/', '__')}.obj"
            _write_uv_obj(op, V, F, uv, _corner_normals(V, F))
            asset.append(ET.Element("mesh", {"name": TEX_PREFIX + name, "file": str(op), "inertia": "shell"}))
            el, parent = geoms[name]
            parent.insert(list(parent).index(el) + 1, ET.Element("geom", {
                "name": f"{name}__pbr", "type": "mesh", "mesh": TEX_PREFIX + name, "material": tn, "contype": "0", "conaffinity": "0",
                "mass": "0", "group": str(int(m.geom_group[g])), "pos": " ".join(f"{x:.6g}" for x in m.geom_pos[g]),
                "quat": " ".join(f"{x:.6g}" for x in m.geom_quat[g])}))
            el.attrib.pop("material", None)
            el.set("rgba", "0 0 0 0")
            done.append(name)
    return {"rows": len(rows), "textured_geoms": len(done), "skipped": skipped}


# Measured limits of the classic MuJoCo renderer: it
# lights ONLY spot / directional lights (a point light gives 0 light), at most 7 model lights next to the
# headlight, `intensity` ignored; the headlight ambient lights every surface evenly = the one fill term (no bounce light).
LAMP_CUTOFF_DEG = 75.0   # [arbitrary] < 90 so the spot's shadow frustum stays finite
LAMP_FILL = 0.45         # [arbitrary] headlight ambient = stand-in for bounced light (share of a white surface's light)
MAX_MJ_LIGHTS = 7        # measured classic limit
SHADOWSIZE = 4096        # measured: 81.6 fps (4 lamps, 4096) vs 183.6 without shadows, one room


def _f6(v):
    return " ".join(f"{float(x):.6g}" for x in v)


FIXTURE_MAT = "fixture_emit"
FIXTURE_DISC_R = 0.06       # [arbitrary] downlight disc radius (m) when the record gives none


def mjcf_fixtures(root, fixtures) -> dict:
    """Lamps are objects attached to the ceiling / a wall: every row of
    source/fixtures.json (run.write_shell, from the photos) becomes one fixture OBJECT = <body name="Fixture/<name>"> with an
    emissive face (downlight disc / strip bar; no contact, no mass). Geometry only: the lamps are the source's grid lamps
    (fitting real lamp strengths from the photos failed). Blender reads the face as an emission surface. Caller: api.apply_blend_look."""
    wb = root.find("worldbody")
    asset = root.find("asset")
    if asset is not None and not any(m_.get("name") == FIXTURE_MAT for m_ in asset.iter("material")):
        asset.append(ET.Element("material", {"name": FIXTURE_MAT, "rgba": "1 1 1 1", "emission": "1"}))
    have = {b.get("name") for b in root.iter("body")}
    made = []
    for r in fixtures or []:
        nm = f"Fixture/{r['name']}"
        if nm in have:
            continue
        body = ET.SubElement(wb, "body", {"name": nm, "pos": _f6(r["pos"])})
        if r.get("kind") == "strip":
            g = {"type": "box", "size": f"{float(r['length_m']) / 2:.4g} 0.012 0.004", "euler": f"0 0 {float(r.get('yaw_deg', 0.0)):.2f}"}
        else:
            g = {"type": "cylinder", "size": f"{float(r.get('radius_m', FIXTURE_DISC_R)):.4g} 0.004"}
        body.append(ET.Element("geom", {"name": f"{nm}/emitter", **g, "material": FIXTURE_MAT, "contype": "0", "conaffinity": "0", "mass": "0"}))
        made.append(r["name"])
    return {"fixtures": len(made), "kinds": sorted({r.get("kind", "") for r in fixtures or []})}


def mjcf_lights(root, powers=None) -> dict:
    """The scene's lamps (the <light>s the writer made from <room>/source/lights.json = run.write_shell) for the classic
    MuJoCo renderer: each = a spot straight down (cutoff LAMP_CUTOFF_DEG, exponent 0, castshadow true) at its place; more
    than MAX_MJ_LIGHTS lamps -> the strongest MAX_MJ_LIGHTS stay and each other lamp's power is added to the nearest kept
    one; lamp diffuse = k x relative power, k such that the brightest floor point (sum over lamps of cos x power on a
    grid over the floor geom) gets 1 - LAMP_FILL (a white floor under the lamps shows its own colour, no overexposure);
    headlight = ambient LAMP_FILL, no diffuse / specular; shadow map SHADOWSIZE. powers = {light name: power} (the
    Blender render's powers, build_blend) or None = the lamps' own diffuse luminance. -> report dict."""
    import math
    import numpy as np
    wb = root.find("worldbody")
    parent = {c: p for p in root.iter() for c in p}
    src = []
    for li in list(root.iter("light")):
        if li.get("type", "point") not in ("point", "spot"):
            continue
        pos = np.array([float(x) for x in (li.get("pos") or "0 0 0").split()], float)
        dif = [float(x) for x in (li.get("diffuse") or "0.7 0.7 0.7").split()]
        P = float(powers[li.get("name")]) if powers and li.get("name") in powers else float(np.mean(dif))
        src.append({"el": li, "name": li.get("name"), "pos": pos, "P": max(P, 0.0)})
    if not src:
        return {"lamps": 0}
    src.sort(key=lambda s: -s["P"])
    keep, merged = src[:MAX_MJ_LIGHTS], []
    for s in src[MAX_MJ_LIGHTS:]:
        near = min(keep, key=lambda k: float(np.linalg.norm(k["pos"] - s["pos"])))
        near["P"] += s["P"]
        merged.append([s["name"], near["name"]])
        parent[s["el"]].remove(s["el"])
    Pm = max(max(s["P"] for s in keep), 1e-9)
    floor = next((g for g in root.iter("geom") if g.get("name") == "shell/floor"), None)
    if floor is not None:
        fp = [float(x) for x in (floor.get("pos") or "0 0 0").split()]
        hs = [float(x) for x in (floor.get("size") or "1 1 0").split()][:2]
        fz = fp[2] + (float((floor.get("size") or "0 0 0").split()[2]) if floor.get("type", "sphere") == "box" else 0.0)
        X, Y = np.meshgrid(np.linspace(fp[0] - hs[0], fp[0] + hs[0], 60), np.linspace(fp[1] - hs[1], fp[1] + hs[1], 80))
    else:                                                  # no floor geom: the lamps' own feet 2.5 m below them
        P0 = np.array([s["pos"] for s in keep])
        fz = float(P0[:, 2].min()) - 2.5
        X, Y = P0[:, 0][None, :], P0[:, 1][None, :]
    cosc = math.cos(math.radians(LAMP_CUTOFF_DEG))
    tot = np.zeros_like(X, dtype=float)
    for s in keep:
        dx, dy, dz = X - s["pos"][0], Y - s["pos"][1], fz - s["pos"][2]
        cs = -dz / np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        tot += (s["P"] / Pm) * np.where(cs >= cosc, cs, 0.0)
    k = (1.0 - LAMP_FILL) / max(float(tot.max()), 1e-9)
    for s in keep:
        li = s["el"]
        col = np.array([float(x) for x in (li.get("diffuse") or "1 1 1").split()], float)
        col = col / max(float(col.max()), 1e-9)              # the lamp's colour; its strength is k x relative power
        for a in ("attenuation", "intensity", "range", "bulbradius"):
            li.attrib.pop(a, None)
        li.set("type", "spot")
        li.set("dir", "0 0 -1")
        li.set("cutoff", f"{LAMP_CUTOFF_DEG:g}")
        li.set("exponent", "0")
        li.set("castshadow", "true")
        li.set("ambient", "0 0 0")
        li.set("specular", "0.1 0.1 0.1")
        li.set("diffuse", _f6(col * k * s["P"] / Pm))
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.Element("headlight")
        vis.insert(0, hl)
    hl.attrib.clear()
    hl.set("ambient", _f6([LAMP_FILL] * 3))
    hl.set("diffuse", "0 0 0")
    hl.set("specular", "0 0 0")
    q = vis.find("quality")
    if q is None:
        q = ET.SubElement(vis, "quality")
    q.set("shadowsize", str(SHADOWSIZE))
    return {"lamps": len(keep), "merged": merged, "k": round(k, 4), "fill": LAMP_FILL, "cutoff_deg": LAMP_CUTOFF_DEG,
            "floor_peak_sum": round(float(tot.max()), 3), "powers_from": "build_blend" if powers else "lamp diffuse",
            "rel_power": {s["name"]: round(s["P"] / Pm, 4) for s in keep}}


def mjcf_finish_look(root, blend) -> dict:
    """After P4: every geom / flexcomp drawn by the Blender look gets the SAME colour in the
    MJCF (blend["albedo"][surface] where the Blender render set one: the P4 fit where it saw the object, the material
    class colour; else the colour of record, already written by mjcf_rgba) and a finish from the Blender look:
    specular = max(specular, 0.5 (1 - roughness)^2, metallic), shininess = 1 - roughness, alpha = min(alpha,
    max(0.15, 1 - transmission)). Geoms of one material with different values get their own copy of it
    ("<name>~<n>"). blend = build_blend LOOK file {"albedo", "roughness", "specular", "metallic", "transmission"} by
    surface name (geom / flex name). -> report dict."""
    import copy
    import numpy as np
    asset = root.find("asset")
    mats = {m.get("name"): m for m in asset.iter("material")} if asset is not None else {}
    alb, rou = blend.get("albedo") or {}, blend.get("roughness") or {}
    spe, met, tra = blend.get("specular") or {}, blend.get("metallic") or {}, blend.get("transmission") or {}

    # The colours stay as the look record has them (one encoding, no common factor: the fit's white-anchor factor would clip a
    # white floor to 1); the level of the picture is the
    # exposure's job (api._mjcf_exposure: lamps / ambient fitted to the photos' statistics)
    ksc = 1.0

    def enc(lin):
        v = np.asarray(lin, float) * ksc
        for _ in range(MJCF_RGBA_ENCODE):
            v = _srgb(v)                            # _srgb clips to 0..1
        return list(v)
    clones, n_col, n_fin, n_flex = {}, 0, 0, 0
    for g in root.iter("geom"):
        n, mn = g.get("name"), g.get("material")
        if n is None or mn not in mats or not (n in alb or n in rou or n in tra):
            continue
        base = mats[mn]
        rgba = [float(x) for x in (base.get("rgba") or "1 1 1 1").split()]
        if n in alb and not str(base.get("texture") or "").endswith(FACECOL_TEX):
            rgba[:3] = enc(alb[n])                  # a GLB face-colour texture IS the albedo (S2 _mesh_face_texture); not tinted
            n_col += 1
        r = float(rou.get(n, 0.6))
        spec = max(float(spe.get(n, 0.0)), 0.5 * (1.0 - r) ** 2, float(met.get(n, 0.0)))
        shin = 1.0 - r
        if float(tra.get(n, 0.0)) > 0:
            rgba[3] = min(rgba[3], max(0.15, 1.0 - float(tra[n])))
        key = (mn, tuple(round(x, 4) for x in rgba), round(spec, 3), round(shin, 3))
        if key not in clones:
            same = [k for k in clones if k[0] == mn]
            if same:
                e = copy.deepcopy(base)
                e.set("name", f"{mn}~{len(same)}")
                asset.append(e)
            else:
                e = base
            e.set("rgba", _f6(rgba))
            e.set("specular", f"{spec:.3g}")
            e.set("shininess", f"{shin:.3g}")
            clones[key] = e.get("name")
        g.set("material", clones[key])
        n_fin += 1
    for fc in root.iter("flexcomp"):
        n = fc.get("name")
        if n in alb:
            a = [float(x) for x in (fc.get("rgba") or "1 1 1 1").split()]
            fc.set("rgba", _f6(enc(alb[n]) + [a[3] if len(a) > 3 else 1.0]))
            n_flex += 1
    return {"geoms_coloured_from_blend": n_col, "geoms_finished": n_fin, "flexes_coloured_from_blend": n_flex, "albedo_scale": ksc,
            "albedo_scale_in_look_file": float(blend.get("albedo_scale") or 1.0),
            "materials_after": len(list(asset.iter("material"))) if asset is not None else 0}


def springs_of(oid, md5) -> dict:
    """{joint name under the object: {stiffness, springref_deg, damping}} of a program built in this process (author reads it)."""
    return dict((_BUILT.get((str(oid), str(md5))) or {}).get("springs") or {})


# ----------------------------------------------------------------------------------------------- trial (subprocess entry)
def size_over(svb: dict) -> list:
    """Sides where the built part exceeds the measured box by more than max(SIZE_OVER_ABS_M, SIZE_OVER_REL x side)
    -> ["h: built 3.00 vs measured 2.04 (+0.96)", ...]; [] when within or when no built size (no collider)."""
    b, m = svb.get("built"), svb.get("measured")
    if not b or not m:
        return []
    # footprint (w, d) only: an excess in height is often a partial measured box (thin mirror frame / screen top the depth
    # misses), so height is reported, not refused
    return [f"{n}: built {b[i]:.2f} vs measured {float(m[i]):.2f} (+{b[i] - float(m[i]):.2f})" for i, n in enumerate("wd")
            if b[i] - float(m[i]) > max(SIZE_OVER_ABS_M, SIZE_OVER_REL * float(m[i]))]


def trial(req: dict) -> dict:
    """The code check of one program, alone in a scene: author (S2 placement), write + finish, compile, joint sweep,
    built size vs the measured box. req = {"obj": state row, "folder", "turn_deg", "out", "ctx"}. -> report dict.
    Refused when it raises, does not compile, or stands out of its measured box beyond size_over; other size
    differences and sweep hits are reported (the builder reads them)."""
    from . import api as s2
    out = Path(req["out"])
    out.mkdir(parents=True, exist_ok=True)
    obj = req["obj"]
    md5 = folder_md5(req["folder"])
    args = {"dir": str(Path(req["folder"]).resolve()), "md5": md5, "oid": obj["id"], "obj": req.get("ctx") or {}}
    if req.get("budget"):
        args["budget"] = req["budget"]
    rep = {"md5": md5, "ok": False}
    a = s2.author(obj, PART_NAME, args, int(req.get("turn_deg", 0)))
    frag = dict(a["fragment"], pos=[0.0, 0.0, 0.0], yaw_deg=0.0, free=False)
    w = s2.scene_of([frag], out, name=f"trial_{obj['id']}")
    comp = s2.compile_check(w["scene"])
    rep.update(compile=comp, summary=a["summary"], notes=a.get("notes", []), scene=str(w["scene"]))
    if not comp["compiles"]:
        rep["refused"] = "the program's part does not compile in MuJoCo: " + comp.get("error", "")
        return rep
    rep["joint_sweep"] = {k: v for k, v in s2.joint_sweep(w["scene"]).items() if k != "per_joint"}
    if a["summary"]["bodies"]:
        try:
            dc = s2.dims_check(w["scene"], obj["id"], (a["fragment"]["args"]["w"], a["fragment"]["args"]["d"], a["fragment"]["args"]["h"]))
            rep["size_vs_box"] = {k: dc[k] for k in ("built", "measured", "diff")}
        except ValueError as e:
            rep["size_vs_box"] = {"why": str(e)}
        over = size_over(rep.get("size_vs_box") or {})
        if over:
            rep["refused"] = ("the built part stands out of its measured footprint (w, d in m, joints at rest): " + "; ".join(over)
                              + f". Allowed excess = max({SIZE_OVER_ABS_M} m, {SIZE_OVER_REL} x the measured side). Build to the measured "
                              "box (check the size unit and which side is the front); if the photos show the thing really is larger, "
                              "say so in the summary and keep the build inside max(...) of the box.")
            return rep
    rep["springs"] = s2._program().springs_of(obj["id"], md5)      # the module api loaded (not __main__)
    rep["ok"] = True
    return rep


def main(argv=None):
    """python -m harness.skills.s2_part_mjcf.program trial <req.json>  -> <out>/trial.json (exit 0 = report written)."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "trial":
        print(main.__doc__)
        return 2
    req = json.loads(Path(argv[1]).read_text())
    out = Path(req["out"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        rep = trial(req)
    except Exception as e:  # noqa: BLE001 - the error IS the report the builder reads
        import traceback
        rep = {"ok": False, "refused": f"{e.__class__.__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    (out / "trial.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep.get(k) for k in ("ok", "refused", "size_vs_box", "joint_sweep")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
