"""twin/actions core (0 model calls).

MuJoCo is both a checking tool and the agent's active playground; what the agent's actions show is the evidence. So every
action writes one actions.jsonl row (object, action, before numbers, change made, after numbers, replay frames).

What lives here (shared by the eight actions in playground.py):
  owner()      the physics owner pipeline/room_qc/physics.py, imported READ-ONLY as module `physics` (this way
               pid_drive's spawn workers can re-import it). Used: body_roots, riders_on_parts, pid_drive,
               _pid_xml, _pid_run, inverse_rest, soft_tilt_deg and the constants PEN_TOL_M, FALL_M, REST_M, JOINT_PEN_M,
               JOINT_POSES, RIDE_GAP_M, PID_HINGE_NM, PID_SLIDE_N, PID_OPEN_S, PID_HOLD_S, PID_REACH. NOT used: CAP_M,
               JOINT_KEEP_FRAC.
  work_copy()  the scene file is copied into the action's work dir and every other entry of its folder is symlinked, so
               files the owner writes next to the xml (scene_pid_drive.xml, _soft_<flex>.xml) never land next to the
               source (the source folder stays read-only).
  Scene        one compiled scene: names, object of a body (= physics.body_roots), limited joints, moving subtrees.
  ActionLog    appends actions.jsonl rows (the six fields + target, verdict, rule, scene sha256).
  Frames       replay frames (PNG) of the model state with a free camera aimed at an object; MUJOCO_GL from the caller.
Nothing here reads a scene name; any scene.xml path works.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ACTIONS_FILE = "actions.jsonl"
ROW_FIELDS = ("object", "action", "before", "change", "after", "frames")   # order kept
SCHEMA = "twin-actions/1"


def owner():
    """pipeline/room_qc/physics.py of THIS source tree as module `physics` (read-only import, never edited)."""
    here = Path(__file__).resolve().parents[2] / "pipeline" / "room_qc"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import physics  # noqa: PLC0415
    if Path(physics.__file__).resolve().parent != here:
        raise RuntimeError(f"imported {physics.__file__}, wanted {here}/physics.py")
    return physics


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def work_copy(scene, work) -> Path:
    """Copy `scene` (an MJCF file) into `work` and symlink every other entry of its folder (assets, includes)."""
    scene, work = Path(scene).resolve(), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    dst = work / scene.name
    if dst.resolve() != scene:
        shutil.copyfile(scene, dst)
    for e in scene.parent.iterdir():
        if e.name == scene.name:
            continue
        link = work / e.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(e)
    return dst


class Scene:
    """A compiled scene (MuJoCo 4.0.1) + the names the actions need. `xml` should be a work copy (work_copy)."""

    def __init__(self, xml):
        import mujoco
        self.mj = mujoco
        self.xml = str(xml)
        self.P = owner()
        self.m = mujoco.MjModel.from_xml_path(self.xml)
        self.degree = bool(mujoco.MjSpec.from_file(self.xml).compiler.degree)
        self.roots = self.P.body_roots(mujoco, self.m)
        m = self.m
        self.free = {b for b in range(m.nbody) if m.body_jntnum[b] >= 1
                     and int(m.jnt_type[m.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE)}

    # names
    def bname(self, b) -> str:
        return self.mj.mj_id2name(self.m, self.mj.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"

    def jname(self, j) -> str:
        return self.mj.mj_id2name(self.m, self.mj.mjtObj.mjOBJ_JOINT, int(j)) or f"joint{int(j)}"

    def body(self, name) -> int:
        b = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            raise KeyError(f"no body {name!r}")
        return int(b)

    def joint(self, name) -> int:
        j = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise KeyError(f"no joint {name!r}")
        return int(j)

    def object_of(self, b) -> str:
        """The object a body belongs to = its top body below the world / the room body (physics.body_roots)."""
        return self.bname(self.roots[int(b)])

    # joints
    def limited_joints(self) -> list[int]:
        mj, m = self.mj, self.m
        return [j for j in range(m.njnt) if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
                and m.jnt_limited[j]]

    def is_hinge(self, j) -> bool:
        return int(self.m.jnt_type[j]) == int(self.mj.mjtJoint.mjJNT_HINGE)

    def subtree(self, b):
        """bool[nbody]: bodies at or below body b."""
        import numpy as np
        m = self.m
        out = np.zeros(m.nbody, bool)
        for x in range(m.nbody):
            y = x
            while y != 0:
                if y == b:
                    out[x] = True
                    break
                y = int(m.body_parentid[y])
        return out

    def joints_of_object(self, obj: str) -> list[int]:
        r = self.body(obj)
        return [j for j in self.limited_joints() if self.roots[int(self.m.jnt_bodyid[j])] == r]

    def extent(self, d, bodies_mask):
        """(centre, size) of the geoms of the masked bodies (geom centres +- bounding radius) in state d."""
        import numpy as np
        m = self.m
        gs = [g for g in range(m.ngeom) if bodies_mask[int(m.geom_bodyid[g])]]
        if not gs:
            return np.zeros(3), 0.3
        lo = np.min([d.geom_xpos[g] - m.geom_rbound[g] for g in gs], axis=0)
        hi = np.max([d.geom_xpos[g] + m.geom_rbound[g] for g in gs], axis=0)
        return (lo + hi) / 2.0, float(np.max(hi - lo))


class ActionLog:
    """actions.jsonl writer: one row per action instance."""

    def __init__(self, out_dir, scene_xml):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / ACTIONS_FILE
        self.scene = str(scene_xml)
        self.scene_sha = sha256(scene_xml)
        self.n = 0

    def write(self, row: dict) -> dict:
        miss = [k for k in ROW_FIELDS if k not in row]
        if miss:
            raise ValueError(f"actions.jsonl row lacks {miss}")
        full = {"schema": SCHEMA, **{k: row[k] for k in ROW_FIELDS},
                **{k: v for k, v in row.items() if k not in ROW_FIELDS},
                "scene": self.scene, "scene_sha256": self.scene_sha, "t": time.strftime("%Y-%m-%d %H:%M:%S")}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(full, default=_jsonable) + "\n")
        self.n += 1
        return full


def _jsonable(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:   # pragma: no cover
        pass
    return str(x)


def read_rows(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


class Frames:
    """Replay frames: PNG of a state, free camera aimed at a centre. One renderer per model (cached)."""

    def __init__(self, out_dir, width=640, height=480, enabled=True):
        self.dir = Path(out_dir)
        self.w, self.h = width, height
        self.enabled = enabled
        self._r = {}

    @staticmethod
    def occluders(m, d, campos, centre, size, keep=None, max_layers=40) -> set:
        """Geoms between the camera and the target box (centre +- size/2): rays from the camera to the box centre, its 8
        corners and 6 face centres; a geom is an occluder when a ray hits it before reaching its point and the hit lies
        outside the box (expanded 5 %) and not below its bottom (floor). Geoms of bodies in `keep` (bool[nbody]) are never
        occluders.
        Without this a frame can show a room wall instead of the joint."""
        import itertools

        import mujoco
        import numpy as np
        c = np.asarray(centre, float)
        h = 0.5 * float(size)
        pts = [c] + [c + h * np.array(s, float) for s in itertools.product((-1, 1), repeat=3)]
        pts += [c + h * s * e for e in np.eye(3) for s in (-1, 1)]
        lo, hi = c - 1.05 * h, c + 1.05 * h
        gid = np.zeros(1, np.int32)
        hidden = set()
        for p in pts:
            v = p - campos
            dist = float(np.linalg.norm(v))
            if dist < 1e-6:
                continue
            v = v / dist
            start = np.asarray(campos, float).copy()
            travelled = 0.0
            for _ in range(max_layers):
                x = mujoco.mj_ray(m, d, start, v, None, 1, -1, gid)
                if x < 0 or travelled + x >= dist:
                    break
                g = int(gid[0])
                hit = start + x * v
                inside = bool(np.all(hit >= lo) and np.all(hit <= hi))
                below = bool(hit[2] < lo[2])      # floor under the target: never an occluder
                if g >= 0 and not inside and not below and not (keep is not None and keep[int(m.geom_bodyid[g])]):
                    hidden.add(g)
                step = x + 1e-4
                start = start + step * v
                travelled += step
        return hidden

    def shot(self, m, d, name, centre, size, azimuth=135.0, elevation=-25.0, flex_rgba=None, keep=None):
        """PNG of state d from a free camera aimed at centre. Geoms between the camera and the target box (occluders():
        walls, ceiling, furniture in front) are left out of this picture only (scene geoms moved away; model unchanged)."""
        if not self.enabled:
            return None
        import math

        import mujoco
        import numpy as np
        from PIL import Image
        key = id(m)
        if key not in self._r:
            w = min(self.w, int(m.vis.global_.offwidth))
            h = min(self.h, int(m.vis.global_.offheight))
            self._r[key] = mujoco.Renderer(m, h, w, max_geom=max(20000, 2 * m.ngeom))
        r = self._r[key]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = centre
        cam.distance = max(0.25, 1.8 * float(size))
        cam.azimuth, cam.elevation = azimuth, elevation
        a, e = math.radians(azimuth), math.radians(elevation)
        fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        campos = np.asarray(centre, float) - float(cam.distance) * fwd
        hide = self.occluders(m, d, campos, centre, size, keep)
        r.update_scene(d, camera=cam)
        if hide:
            scn = r.scene
            for i in range(scn.ngeom):
                g = scn.geoms[i]
                if int(g.objtype) == int(mujoco.mjtObj.mjOBJ_GEOM) and int(g.objid) in hide:
                    g.rgba[3] = 0.0
                    g.pos[:] = (1e6, 1e6, 1e6)
        img = r.render()
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / f"{name}.png"
        Image.fromarray(img).save(p)
        return str(p)

    def drop(self, m):
        """Close and forget the renderer of model m (a per-action model copy; keeps memory flat over many actions)."""
        r = self._r.pop(id(m), None)
        if r is not None:
            try:
                r.close()
            except Exception:   # noqa: BLE001 - closing a GL context
                pass

    def close(self):
        for r in self._r.values():
            try:
                r.close()
            except Exception:   # noqa: BLE001 - closing a GL context at exit
                pass
        self._r.clear()
