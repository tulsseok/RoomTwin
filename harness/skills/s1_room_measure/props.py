"""S1 props (P1, role measure) - items the stage-1 per-frame lists name but no box became (pack.json frames[*].things with
build_tag "object" and ids []): localised by a local open-vocabulary detector + SAM mask + the pack's depth in >= 2 frames,
measured as an upright box, and handed to S14 as a mesh object whose reference is the item's own masked photo.
0 model calls here. No scene name / coordinate here.
Measured box tops are not built tops, and a support top can have no collider, so the measured box only gives x, y, yaw
and the size; the height comes from the BUILT room (place_on_built: rays down onto the
built colliders / flexes at P3 start), a prop whose support is drawn without a collider (or that lies inside a built
object, or over nothing within PLACE_TOL_M) is refused and removed, never put elsewhere.
Worker: props_worker.py (GroundingDINO-tiny from the HF cache + SAM ViT-H checkpoint; python = HARNESS_PROPS_PY, which must have
torch + transformers + cv2 + segment_anything on its path). Readers: loop.AgentRun.props_add (P2) -> state objects (measure),
choices meshes + prop_crops -> make_meshes (S14) -> build_mjcf, P3 settle."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np

# closed table [arbitrary]: list kind words that name the same thing as a built object's label (already built -> not added)
SAME_CLASS = {"television": ["monitor", "display", "screen", "tv", "television"], "lamp": ["lamp"], "chair": ["chair", "stool"],
              "table": ["table", "desk"], "storage": ["cabinet", "shelf", "drawer"], "sink": ["sink", "rack"]}
BUILT_PAD = 0.05     # [arbitrary] m
DROP_M = 0.01        # [arbitrary] bottom of a prop this far above its BUILT support's top; the settle drops it
PLACE_TOL_M = 0.15   # [arbitrary] largest |detected bottom - built support top| accepted (measured box tops are 5-10 cm off the
                     # built tops); more = the support the photo shows is not the one under it in the build -> refused
VIS_GAP_M = 0.02     # [arbitrary] a drawn (visual-only) surface this far above the first collider under it = a support
                     # drawn without a collider -> refused
OVERLAP_REFUSE_M = 0.01  # [arbitrary, POST-HOC: set after a duplicate prop pushed a built object 14.5 cm in one room] a placed
                         # prop whose collider stands deeper than this in another object's collider is already built there
OVERLAP_STEP_M = 0.01   # [arbitrary] ring step of the free-spot search of a prop that starts inside another prop
OVERLAP_MAX_M = 0.30    # [arbitrary] farthest free spot searched on the same support; none -> the prop is removed
FOOT_FRAC = 0.35     # [arbitrary] extra rays at +-FOOT_FRAC of the footprint (yaw frame): the highest support under the base
# Things clamped or hung on a built object (a camera on a rack rail) have nothing below them: a prop with no support within PLACE_TOL_M below and no
# measured support is MOUNTED when, at its detected pose, its collider is within MOUNT_TOUCH_M of a built object's collider
MOUNT_TOUCH_M = 0.03     # [arbitrary] touch / overlap distance of the detected pose to a built collider (signed; < 0 = overlap)
MOUNT_FLUSH_M = 0.002    # [arbitrary] gap a mounted prop keeps to its host after the flush move (no start contact with the weld)
MOUNT_PUSH_MAX_M = 0.05  # [arbitrary] largest flush move from the detected pose; more -> not mounted (refused)
# mass by class: kg, prior_estimated (no measurement, no VLM); the longest
# word that appears in the item's kind / name wins; an item of no class gets DEFAULT_MASS_KG. [arbitrary priors:
# typical retail product weights recalled, not re-read]. Reader: s2_part_mjcf.api.build_mjcf (physics.mass -> body masses).
MASS_KG = {"keyboard": 0.7, "mouse": 0.1, "laptop": 1.5, "cup": 0.3, "bottle": 0.4, "book": 0.4, "box": 0.3, "carton": 0.2,
           "container": 0.3, "dish": 0.4, "plate": 0.4, "rack": 0.8, "basket": 0.3, "remote": 0.15, "robot": 1.5,
           "lamp": 1.0, "tape measure": 0.3, "controller": 0.3, "headset": 0.5, "block": 0.3, "bag": 0.6, "mouse pad": 0.2,
           "vegetable": 0.6}
DEFAULT_MASS_KG = 0.3


def start(pack_dir, cameras_json, state_json, out_dir, python, scope="16G", gpu=None, sam_ckpt=None, sam_src=None, large="off",
          res_max_side=None):
    """Start the worker in its own memory scope; -> Popen (caller joins with .wait()). Writes <out>/instances.json
    (+ <out>/large.json when large == "on": large lane of the detector, settings key HARNESS_LARGE_DETECTOR).
    Unset arguments: gpu -> ROOMTWIN_GPU (0), sam_ckpt -> GROUNDED_SAM_CKPT, sam_src -> $GROUNDED_SAM_ROOT/segment_anything
    (the segment_anything source of a Grounded-Segment-Anything clone)."""
    gpu = os.environ.get("ROOMTWIN_GPU") or "0" if gpu is None else gpu
    sam_ckpt = sam_ckpt or os.environ.get("GROUNDED_SAM_CKPT")
    if not sam_src and os.environ.get("GROUNDED_SAM_ROOT"):
        sam_src = Path(os.environ["GROUNDED_SAM_ROOT"]) / "segment_anything"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "HARNESS_LARGE_DETECTOR": str(large)}
    env.update({k: os.environ[k] for k in ("HF_HOME", "HF_HUB_CACHE") if os.environ.get(k)})   # a model cache at another place
    if res_max_side is not None:                                # settings key HARNESS_RES_MAX_SIDE_M (worker LARGE_MAX_SIDE)
        env["HARNESS_RES_MAX_SIDE_M"] = str(float(res_max_side))
    if sam_ckpt:
        env["HARNESS_SAM_CKPT"] = str(sam_ckpt)
    if sam_src:
        env["PYTHONPATH"] = str(sam_src)
    from harness.runner.base import scope_cmd
    cmd = [*scope_cmd(scope), "env", "-i",
           *[f"{k}={v}" for k, v in env.items()], python, str(Path(__file__).parent / "props_worker.py"),
           str(Path(pack_dir) / "pack.json"), str(cameras_json), str(state_json), str(out)]
    log = open(out / "props_worker.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def box_holding(X, objects, pad):
    """-> id of the first object whose measured box (pose + size, + pad) holds point X, else None.
    The worker starts after P0, when the state
    rows are the stage-1 list (id + label only; P1 measures beside the worker). A row without a measured box holds nothing
    and is skipped. Readers: already_built (P2, measured state) and props_worker.built_box_hit (host_box record)."""
    X = np.asarray(X, float)
    for o in objects:
        if o.get("pose") is None or o.get("size") is None:
            continue                                            # not measured yet (stage-1 list row) -> no box
        T = np.asarray(o["pose"], float)
        p = T[:3, :3].T @ (X - T[:3, 3])
        if np.all(np.abs(p) <= np.asarray(o["size"], float) / 2 + pad):
            return o["id"]
    return None


def label_head(label):
    """Normalised label of a built object = lowercase, trailing digits / '_' / '-' stripped ("Chair3" ->
    "chair", "mouse pad" -> "mouse pad")."""
    return re.sub(r"[\s_\-]*\d+$", "", str(label or "").strip().lower()).strip()


def same_class_words(label):
    """-> words that name the same thing as a built object of this label. SAME_CLASS is an optional prior (synonyms);
    A label outside the table is not 'no class': its own normalised label is the class word (else such an object would
    block nothing)."""
    h = label_head(label)
    if not h:
        return []
    return sorted(set(SAME_CLASS.get(h, [])) | {h})


def already_built(item, state):
    """-> object id of a built object of the same class whose box (+pad) holds the item's centre, else None.
    Same class = a same_class_words word appears as a whole word in the item's kind (table words match as
    substrings)."""
    words_in = item["kind"].lower()

    def hit(o):
        h = label_head(o.get("label", ""))
        if any(w in words_in for w in SAME_CLASS.get(h, SAME_CLASS.get(str(o.get("label", "")).lower(), []))):
            return True
        return bool(h) and re.search(rf"\b{re.escape(h)}\b", words_in) is not None
    same = [o for o in state["objects"] if hit(o)]
    return box_holding(item["box_centre"], same, BUILT_PAD)


# kind classes that are not props (words matched as whole words in the list's kind / name) [arbitrary lists].
# One owner: props_worker.py imports it. This is a DENY list of general indoor classes, not an allow
# list: a kind outside it (any word the stage-1 list writes) stays a prop candidate and the worker's geometric checks decide.
# The "floor cables" row was added after one development room, but names a general class (cables are not rigid props).
NOT_PROP = {
    "people": ["person", "people", "man", "woman"],
    "building fixture": ["light", "vent", "grille", "hatch", "door", "window", "shutter", "partition", "socket", "sign",
                         "poster", "lettering", "tap", "faucet", "downlight", "detector", "sprinkler", "speaker grille"],
    "floor cables": ["cable", "cables", "power strip", "wire", "cord", "extension"],
    "textile (cloth lane)": ["rug", "tablecloth", "blanket", "sheet", "bedding", "mat", "curtain", "pillow", "cushion", "towel", "papers", "paper"],
    "furniture-like stand": ["stand", "tripod", "frame", "air conditioner", "floor lamp"],
}

ATTACH = ["socket", "switch", "outlet"]   # wall / furniture-face attachments: fixed, flush, no freejoint
# The attach decision of a MESHED prop is geometric, not by words: place_on_built marks a prop "mounted" when nothing
# supports it from below and its detected pose touches a built object (_mount_host); place_patch writes attached_to host > prop
# (s2 build_mjcf welds it). The word list above stays only for the flat plates the mesh lane does not build (sockets).


def is_attach(kind, name):
    w = f" {kind} {name} ".lower()
    return any(re.search(rf"\b{a}\b", w) for a in ATTACH)


def not_prop(kind, name):
    if is_attach(kind, name):
        return None
    words = f" {kind} {name} ".lower()
    for cls, ws in NOT_PROP.items():
        for w in ws:
            if re.search(rf"\b{re.escape(w)}\b", words):
                return cls
    return None


LARGE_FILE = "unclaimed_large.json"   # evidence/measure/<this>: readers loop.AgentRun.proposals (planner) + measure_ops add / proposal


def unclaimed_large(large_doc, state, pad=BUILT_PAD):
    """Large rows of the props worker (<out>/large.json: open-vocabulary detections larger than a prop with
    depth support in >= LARGE_MIN_FRAMES frames) whose box centre lies in NO measured object box (box_holding, + pad) ->
    (add proposals in the S1 residual format, skipped {id: why}). They go to the planner like the residual add proposals
    (add / refuse with a reason) and, when added, through the normal object path (P1 add / proposal -> builder, physics,
    look), never the prop path. The detector phrase is a hint only. Pure (numpy + stdlib)."""
    props, skipped = [], {}
    for r in large_doc.get("rows", []):
        hold = box_holding(r["box_centre"], state["objects"], pad)
        if hold:
            skipped[r["id"]] = f"centre inside the measured box of {hold}"
            continue
        props.append({"op": "add", "status": "proposed", "cluster": r["id"], "frames": [int(f) for f in r["frames"]],
                      "proposed_box": {"center": [float(v) for v in r["box_centre"]], "size": [float(v) for v in r["box_size_wdh"]],
                                       "yaw_deg": float(r["yaw_deg"])},
                      "detector_hint": r["detector_hint"], "source": "S1 props worker large lane (open-vocabulary detector + SAM + scan depth)"})
    return props, skipped


# Stage 1 boxes and NAMES large non-furniture things too, but only the pipeline's category words reach objects.pkl; the rest is
# written to the stage-1 unprocessed.json and the pack carries none of them. These stage-1 named
# boxes become measured add candidates for the planner (same format as the residual add proposals); code checks only.
# POST-HOC: CEIL_GAP_M / FLOOR_GAP_M (contact rule) and WALL_THIN_M = 0.25 were set after ceiling lights / ceiling
# cameras / doors passed a first rule (bottom band, thin 0.15) in one development room, and checked on that same room only.
LARGE_LINE_M = 0.40      # = props_worker.MAX_SIDE (the prop line): a box whose largest side is <= this is the prop lane's matter
SUPPORT_MIN_FRAMES = 2   # = api.RES_MIN_FRAMES: depth support in >= 2 frames
SUPPORT_MIN_PTS = 30     # [arbitrary] own depth points (inside the box, outside every measured box) for a frame to count
SUPPORT_PAD_M = 0.03     # [arbitrary] box pad of that point test
CEIL_GAP_M = 0.30        # [arbitrary] top within this of the ceiling (or above it) ...
FLOOR_GAP_M = 0.30       # [arbitrary] ... and bottom more than this above the floor -> hangs from the ceiling (light, beam,
                         # duct, ceiling camera): ceiling fixture. A tall thing standing on the floor up to the ceiling stays.
FLAT_H_M = 0.10          # [arbitrary] a box this low (z) is a floor layer (rug / floor patch / mis-fit slab), not a thing
WALL_THIN_M, WALL_NEAR_M, WALL_TALL_M = 0.25, 0.15, 1.8   # [arbitrary] thin box on a wall plane, taller than WALL_TALL_M =
                         # door / wall panel / opening (the wall owner's matter); a thin box on a wall that is lower stays (board, screen)


def _box_pts_inside(P, c, s, yaw_deg, pad):
    a = math.radians(yaw_deg)
    d = P - np.asarray(c, float)
    x = d[:, 0] * math.cos(a) + d[:, 1] * math.sin(a)
    y = -d[:, 0] * math.sin(a) + d[:, 1] * math.cos(a)
    h = np.asarray(s, float) / 2 + pad
    return (np.abs(x) <= h[0]) & (np.abs(y) <= h[1]) & (np.abs(d[:, 2]) <= h[2])


def fixture_why(box, ceil_z, floor_z, walls):
    """-> reason text when a stage-1 box is a ceiling / floor / wall fixture by height and contact, else None (pure)."""
    c, s = box["center"], box["size"]
    top, bot = c[2] + s[2] / 2, c[2] - s[2] / 2
    if ceil_z is not None and floor_z is not None and top > float(ceil_z) - CEIL_GAP_M and bot > float(floor_z) + FLOOR_GAP_M:
        return f"top {top:.2f} within {CEIL_GAP_M} m of the ceiling and bottom {bot - float(floor_z):.2f} m above the floor: hangs from the ceiling (fixture)"
    if s[2] < FLAT_H_M:
        return f"height {s[2]:.2f} m < {FLAT_H_M} m: floor layer"
    if min(s[0], s[1]) < WALL_THIN_M and s[2] > WALL_TALL_M:
        for w in walls or []:
            n, dd = w.get("normal_world"), w.get("plane_d_world")        # pack walls: n . x = d
            if n is not None and dd is not None and abs(float(np.dot(n, c)) - float(dd)) < WALL_NEAR_M + min(s[0], s[1]) / 2:
                return f"thin ({min(s[0], s[1]):.2f} m), taller than {WALL_TALL_M} m and on {w.get('id')}: door / wall panel (wall owner)"
    return None


def stage1_named(items, state, cams, ceil_z, floor_z, walls):
    """Stage-1 boxes not in objects.pkl (unprocessed.json items: stage-1 name + box_zup in the pack world) -> (add
    proposals for the planner, skipped {name: why}). Code checks: largest side > LARGE_LINE_M; not a fixture (fixture_why);
    not held by a measured box at least as large (box_holding on the centre); own depth support (points inside the box and
    outside every measured box) in >= SUPPORT_MIN_FRAMES frames of the pack cameras; boxes whose centre lies in a larger
    candidate are merged into it (one thing boxed twice). The stage-1 name is a label hint only; the planner adds / refuses.
    cams = [{"frame", "K", "c2w_cv", "depth", "width", "height"}] (pack cameras.json rows)."""
    from PIL import Image
    meas = [o for o in state["objects"] if o.get("pose") is not None and o.get("size") is not None]
    cand, skipped = [], {}
    for it in items:
        bz = it.get("box_zup")
        name = it.get("v1_name") or it.get("cutr")
        if not bz:
            skipped[name] = "no box"
            continue
        box = {"center": [float(v) for v in bz["c"]], "size": [float(v) for v in bz["size"]], "yaw_deg": float(bz["yaw"])}
        if max(box["size"]) <= LARGE_LINE_M:
            skipped[name] = f"largest side {max(box['size']):.2f} <= {LARGE_LINE_M} m: prop lane"
            continue
        why = fixture_why(box, ceil_z, floor_z, walls)
        if why:
            skipped[name] = why
            continue
        big = [o for o in meas if max(o["size"]) >= max(box["size"])]
        hold = box_holding(box["center"], big, BUILT_PAD)
        if hold:
            skipped[name] = f"centre inside the measured box of {hold} (at least as large)"
            continue
        cand.append({"name": name, "hint": str((it.get("vlm") or {}).get("what") or ""), "box": box, "views": it.get("views") or []})
    # merge: a candidate whose centre lies in a larger candidate's box is the same thing boxed twice
    cand.sort(key=lambda r: -float(np.prod(r["box"]["size"])))
    keep = []
    for r in cand:
        host = next((k for k in keep if _box_pts_inside(np.asarray([r["box"]["center"]]), k["box"]["center"], k["box"]["size"], k["box"]["yaw_deg"], 0.0)[0]), None)
        if host:
            host.setdefault("also", []).append(r["name"])
            skipped[r["name"]] = f"centre inside the larger stage-1 box {host['name']}: merged"
        else:
            keep.append(r)
    sup = {r["name"]: {} for r in keep}
    for c in cams:
        if not keep:
            break
        dep = np.asarray(Image.open(c["depth"])).astype(np.float32) / 1000.0
        dh, dw = dep.shape
        vd, ud = np.nonzero(dep > 0)
        z = dep[vd, ud]
        K = np.asarray(c["K"], float)
        u, v = (ud + 0.5) * c["width"] / dw, (vd + 0.5) * c["height"] / dh
        P = np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)] @ np.asarray(c["c2w_cv"], float).T
        P = P[:, :3]
        own = np.ones(len(P), bool)
        for o in meas:
            T = np.asarray(o["pose"], float)
            q = (P - T[:3, 3]) @ T[:3, :3]
            own &= ~np.all(np.abs(q) <= np.asarray(o["size"], float) / 2 + SUPPORT_PAD_M, 1)
        for r in keep:
            n = int((_box_pts_inside(P, r["box"]["center"], r["box"]["size"], r["box"]["yaw_deg"], SUPPORT_PAD_M) & own).sum())
            if n >= SUPPORT_MIN_PTS:
                sup[r["name"]][int(c["frame"])] = n
    props = []
    for r in keep:
        fr = sup[r["name"]]
        if len(fr) < SUPPORT_MIN_FRAMES:
            skipped[r["name"]] = f"own depth support in {len(fr)} frames (< {SUPPORT_MIN_FRAMES})"
            continue
        best = sorted(fr, key=lambda f: -fr[f])
        props.append({"op": "add", "status": "proposed", "cluster": f"s1named_{r['name']}", "frames": sorted(best[:12]),
                      "proposed_box": r["box"], "label_hint": r["hint"], "stage1_boxes": [r["name"]] + r.get("also", []),
                      "support_frames": len(fr), "source": "stage-1 named box not in objects.pkl (unprocessed.json)"})
    props.sort(key=lambda p_: -max(p_["proposed_box"]["size"]))       # largest first (the planner's order when many)
    return props, skipped


def mass_kg(item):
    """-> (kg, class word or None). MASS_KG is an optional prior: the longest class word found in '<kind> <name>' wins;
    no class word -> DEFAULT_MASS_KG."""
    w = f" {item.get('kind', '')} {item.get('name', '')} ".lower()
    hits = [k for k in MASS_KG if k in w]
    k = max(hits, key=len) if hits else None
    return (MASS_KG[k] if k else DEFAULT_MASS_KG), k


def mass_patch(instances, ids, evidence_id="measure/props/instances.json"):
    """physics-role patch: objects[id].physics.mass = class prior (prior_estimated) for the given ids."""
    by = {it["id"]: it for it in instances["props"]}
    out = []
    for i in ids:
        kg, cls = mass_kg(by[i])
        out.append({"path": ["objects", i, "physics"], "value": {"mass": {"v": float(kg), "provenance": "prior_estimated", "evidence_id": evidence_id}}})
    return out


def measure_patch(instances, state, cap, only=None):
    """instances.json -> (measure-role patch adding objects, {id: crop png}, {id: frames}, skipped {id: why}).
    Attachments (sockets / switches) are added as fixed meshes (label keeps the kind).
    only = ids allowed (e.g. the by-eye accepted meshes). The row's pose = the detection (x, y, yaw, centre height) and is
    PROVISIONAL: place_on_built sets the height (and the supports row) from the built room at P3 start."""
    known = {o["id"] for o in state["objects"]}
    patch, crops, frames, skipped = [], {}, {}, {}
    for it in instances["props"]:
        if it["id"] in known:
            continue
        b = already_built(it, state)
        if b:
            skipped[it["id"]] = f"already built as {b} (same class, centre inside its box)"
            continue
        if only is not None and it["id"] not in only:
            skipped[it["id"]] = "not in the accepted list (by-eye mesh verdict)"
            continue
        if len(crops) >= cap:
            skipped[it["id"]] = f"prop cap {cap} reached"
            continue
        a = math.radians(it["yaw_deg"])
        T = [[math.cos(a), -math.sin(a), 0.0, it["box_centre"][0]], [math.sin(a), math.cos(a), 0.0, it["box_centre"][1]],
             [0.0, 0.0, 1.0, float(it["box_centre"][2])], [0.0, 0.0, 0.0, 1.0]]
        row = {"id": it["id"], "label": it["kind"], "pose": T, "size": [float(v) for v in it["box_size_wdh"]],
               "frames": [str(f) for f in it["frames"]]}
        patch.append({"path": ["objects", it["id"]], "value": row})     # whole-row write = add (store._apply_one)
        crops[it["id"]] = it["crop"]
        frames[it["id"]] = [int(f) for f in it["frames"]]
    return patch, crops, frames, skipped


def _ray_visible(m):
    """-> set of geoms drawn with alpha 0 (geom rgba, or its material's), e.g. the hidden colliders a builder adds under a
    drawn top (e.g. a separate worktop collider): a hit on one that does not collide is passed through. MuJoCo's mj_ray skips
    alpha-0 geoms; _ray_hits does not use it, the alphas of THIS model are still set to 1 for any later mj_ray on it."""
    hidden = set()
    for g in range(m.ngeom):
        k = int(m.geom_matid[g])
        if (m.mat_rgba[k][3] if k >= 0 else m.geom_rgba[g][3]) == 0:
            hidden.add(g)
    m.geom_rgba[:, 3] = np.where(m.geom_rgba[:, 3] == 0, 1.0, m.geom_rgba[:, 3])
    if m.nmat:
        m.mat_rgba[:, 3] = np.where(m.mat_rgba[:, 3] == 0, 1.0, m.mat_rgba[:, 3])
    return hidden


def _ray_hits(m, d, pnt, skip_bodies, depth=40, hidden=frozenset()):
    """All surfaces under pnt (straight down), nearest first: [(z, kind, id, object, collides, 0.0)] - every geom whose
    bounding sphere (geom_rbound; planes always) covers the ray, intersected one by one (mju_rayGeom / mj_rayMesh: no
    alpha filter and no missed surface where two geoms share a face, which a ray restarted past each hit misses), and
    flexes (mj_rayFlex, faces); bodies in skip_bodies (root ids) and invisible non-colliding geoms (hidden) are passed."""
    import mujoco as mj
    down = np.array([0.0, 0.0, -1.0])
    top = lambda b: (m.body(int(m.body_rootid[b])).name or "").split("/", 1)[0] if b else "world"   # noqa: E731
    p0 = np.asarray(pnt, float)
    out, nrm = [], np.zeros(3)
    xy = d.geom_xpos[:, :2] - p0[:2]
    near = np.nonzero((np.hypot(xy[:, 0], xy[:, 1]) <= m.geom_rbound) | (m.geom_rbound == 0))[0]
    for g in near:
        g = int(g)
        b = int(m.geom_bodyid[g])
        coll = bool(m.geom_contype[g] | m.geom_conaffinity[g])
        if int(m.body_rootid[b]) in skip_bodies or (not coll and g in hidden) or d.geom_xpos[g][2] - m.geom_rbound[g] > p0[2]:
            continue
        if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
            dist = mj.mj_rayMesh(m, d, g, p0, down)
        else:
            dist = mj.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], p0, down, int(m.geom_type[g]))
        if dist >= 0:
            out.append((float(p0[2] - dist), "geom", g, top(b), coll, 0.0))
    vid = np.zeros(1, np.int32)
    for f in range(m.nflex):
        if not (int(m.flex_contype[f]) | int(m.flex_conaffinity[f])):
            continue
        dist = mj.mj_rayFlex(m, d, 0, 0, 0, 1, 0, f, p0, down, vid, nrm)
        if dist >= 0:
            out.append((float(p0[2] - dist), "flex", f, (mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f) or "").split("/", 1)[0], True, float(nrm[2])))
    return sorted(out, key=lambda h: -h[0])


def _inside_collider(m, d, p, skip_bodies):
    """-> object name of a colliding geom (not of skip_bodies, not a plane) that holds point p, else None: p inside the
    geom's compiled box (geom_aabb in the geom frame); a mesh also needs its own triangles both above and below p
    (mj_rayMesh; a ray from inside a box primitive reports no hit, so the box test alone decides for primitives)."""
    import mujoco as mj
    p = np.asarray(p, float)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if int(m.body_rootid[b]) in skip_bodies or not (m.geom_contype[g] | m.geom_conaffinity[g]) \
                or int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_PLANE):
            continue
        a = m.geom_aabb[g]
        q = d.geom_xmat[g].reshape(3, 3).T @ (p - d.geom_xpos[g]) - a[:3]
        if np.any(np.abs(q) > a[3:]):
            continue
        if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
            up = mj.mj_rayMesh(m, d, g, p, np.array([0.0, 0.0, 1.0]))
            dn = mj.mj_rayMesh(m, d, g, p, np.array([0.0, 0.0, -1.0]))
            if up < 0 or dn < 0:
                continue
        return (m.body(int(m.body_rootid[b])).name or "").split("/", 1)[0] if b else "world"
    return None


def _hull_points(m, b):
    """Points of the colliding geoms of body b in the BODY frame (meshes: their vertices; other geoms: the 8 corners of
    their compiled box geom_aabb) -> (n, 3) array (empty when the body has no collider)."""
    import mujoco as mj
    pts = []
    for g in np.nonzero(m.geom_bodyid == b)[0]:
        g = int(g)
        if not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        R = np.zeros(9)
        mj.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
            k = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            v = np.array([c + h * np.array(s) for s in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))])
        pts.append(np.asarray(v, float) @ R.T + m.geom_pos[g])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def _rest_face(m, b):
    """(A convex hull standing on one vertex rolls and sinks in the settle.) The rotation (body frame)
    that puts the prop on the stable face of its collider hull nearest to upright - a face whose outward normal is turned to -z
    and over which the centre of mass (body_ipos) projects (quasi-static rest), the one with the smallest turn from the body's
    own -z; a body whose own bottom is such a face gets the identity. -> (rest_rot 3x3, bottom offset = -lowest point z of the
    turned hull, m) or (None, None) without a collider hull."""
    from scipy.spatial import ConvexHull, Delaunay
    V = _hull_points(m, b)
    if len(V) < 4:
        return None, None
    try:
        H = ConvexHull(V)
    except Exception:  # noqa: BLE001 - flat / degenerate collider: no hull, the caller keeps the box height
        return None, None
    com = np.asarray(m.body_ipos[b], float)
    groups = []                                              # coplanar facets merged (same plane within 1e-6)
    for f, eq in enumerate(H.equations):
        for gq in groups:
            if abs(float(np.dot(gq[0][:3], eq[:3])) - 1.0) < 1e-6 and abs(gq[0][3] - eq[3]) < 1e-6:
                gq[1].append(f)
                break
        else:
            groups.append((eq, [f]))
    best = None
    for eq, fs in groups:
        n = np.asarray(eq[:3], float)
        ang = math.acos(max(-1.0, min(1.0, -float(n[2]))))
        if best is not None and ang >= best[0]:
            continue
        P = V[np.unique(H.simplices[fs])]
        u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        P2 = np.stack([P @ u, P @ w], 1)
        try:
            inside = Delaunay(P2).find_simplex([[com @ u, com @ w]])[0] >= 0
        except Exception:  # noqa: BLE001 - a facet group with < 3 non-colinear points is no face to stand on
            inside = False
        if inside:
            best = (ang, n)
    if best is None:
        return None, None
    n, t = best[1], np.array([0.0, 0.0, -1.0])
    v, c = np.cross(n, t), float(np.dot(n, t))
    if np.linalg.norm(v) < 1e-12:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        R = np.eye(3) + K + K @ K / (1.0 + c)
    if best[0] < 1e-9:
        R = np.eye(3)
    return R, float(-(V @ R.T)[:, 2].min())


def _pose_quat(yaw_deg, rest_rot):
    import mujoco as mj
    a = math.radians(float(yaw_deg))
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    q = np.zeros(4)
    mj.mju_mat2Quat(q, (Rz @ (np.asarray(rest_rot, float) if rest_rot is not None else np.eye(3))).flatten())
    return q


def _free_adr(m, name):
    """-> qpos address of body name's free joint, or None."""
    import mujoco as mj
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)
    if b < 0 or int(m.body_jntnum[b]) < 1 or int(m.jnt_type[m.body_jntadr[b]]) != int(mj.mjtJoint.mjJNT_FREE):
        return None
    return int(m.jnt_qposadr[m.body_jntadr[b]])


def _nearest_collider_top(m, d, c, bottom, half, R, start, skip, keep, hidden, skip_bodies):
    """For a support that is drawn without a collider: the nearest xy (rings of OVERLAP_STEP_M up to OVERLAP_MAX_M
    around the detected centre) where the first colliding surface under the centre is within PLACE_TOL_M of the detected bottom, no
    drawn-only surface lies VIS_GAP_M above it, the footprint rays (FOOT_FRAC) hit the same object within DROP_M of it and the centre is
    not inside a built collider. -> (x, y) or None."""
    for k in range(1, int(round(OVERLAP_MAX_M / OVERLAP_STEP_M)) + 1):
        rad = k * OVERLAP_STEP_M
        n = max(8, int(math.ceil(2 * math.pi * rad / OVERLAP_STEP_M)))
        for t in range(n):
            x, y = c[0] + rad * math.cos(2 * math.pi * t / n), c[1] + rad * math.sin(2 * math.pi * t / n)
            hits = _ray_hits(m, d, [x, y, start], skip, hidden=hidden)
            col = [h for h in hits if keep(h)]
            if not col or abs(bottom - col[0][0]) > PLACE_TOL_M or col[0][0] > c[2]:
                continue
            s0 = col[0]
            if any(not h[4] and h[0] > s0[0] + VIS_GAP_M and h[0] <= start for h in hits):
                continue
            ok = True
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                q = np.array([x, y]) + R @ (np.array([sx, sy]) * half)
                hh = [h for h in _ray_hits(m, d, [q[0], q[1], start], skip, hidden=hidden) if keep(h)]
                if not hh or hh[0][3] != s0[3] or abs(hh[0][0] - s0[0]) > DROP_M:
                    ok = False
                    break
            if ok and not _inside_collider(m, d, [x, y, c[2]], skip_bodies):
                return (x, y)
    return None


def _measured_support(it, rows, items):
    """(A built top can stand away from its measured box, and a measured support may not be built at all.) -> (id, measured top z) of the measured box (state row pose + size, not a prop) that holds the
    item's detected centre in x / y and whose top lies within PLACE_TOL_M of the detected bottom (nearest first) = the
    support the photo shows, or None. rows without pose / size (tests) are skipped."""
    c = np.asarray(it["box_centre"], float)
    bottom = c[2] - float(it["box_size_wdh"][2]) / 2
    best = None
    for oid, o in rows.items():
        if oid in items or not o.get("pose") or not o.get("size"):
            continue
        T = np.asarray(o["pose"], float)
        q = T[:3, :3].T @ (c - T[:3, 3])
        if np.any(np.abs(q[:2]) > np.asarray(o["size"][:2], float) / 2):
            continue
        top = float(T[2, 3] + float(o["size"][2]) / 2)        # upright boxes (measure writes yaw-only poses)
        if abs(top - bottom) <= PLACE_TOL_M and (best is None or abs(top - bottom) < abs(best[1] - bottom)):
            best = (oid, top)
    return best


def _geoms_of_root(m, r):
    return [g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == r and (m.geom_contype[g] | m.geom_conaffinity[g])]


def _mount_host(m, d, i, c, yaw_deg, skip_bodies):
    """For things clamped or hung on a built object (a camera on a rack rail): the prop body i standing at its DETECTED pose (centre c, yaw, upright) -> nearest built object whose collider it
    touches or overlaps (signed distance <= MOUNT_TOUCH_M, mj_geomDistance between the prop's colliders and every colliding
    geom of a built object; the room shell (world) is not a host). The pose is then made flush with that host: moved along
    the nearest-points line until the gap is MOUNT_FLUSH_M (at most MOUNT_PUSH_MAX_M in all); still deeper than
    OVERLAP_REFUSE_M in any built collider -> not mounted. At the detected pose deeper than OVERLAP_REFUSE_M in a built collider
    = already built there (the same rule as overlap_refuse; e.g. a rack program that builds its cameras as parts).
    -> (host, [x, y, z], moved_m, why, duplicate) or (None, None, 0, why, duplicate)."""
    import mujoco as mj
    b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, i)
    qa = _free_adr(m, i)
    if b < 0 or qa is None:
        return None, None, 0.0, "no built body of its own", False
    me = int(m.body_rootid[b])
    mine = _geoms_of_root(m, me)
    if not mine:
        return None, None, 0.0, "no collider of its own", False
    others = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and int(m.geom_bodyid[g]) > 0
              and int(m.body_rootid[int(m.geom_bodyid[g])]) not in skip_bodies | {me}
              and int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)]
    p = np.asarray(c, float).copy()
    q = _pose_quat(yaw_deg, None)
    q0 = d.qpos[qa:qa + 7].copy()

    def fail(why, dup=False):
        d.qpos[qa:qa + 7] = q0
        mj.mj_kinematics(m, d)
        return None, None, 0.0, why, dup
    top = lambda g: (m.body(int(m.body_rootid[int(m.geom_bodyid[g])])).name or "").split("/", 1)[0]   # noqa: E731
    fromto = np.zeros(6)

    def nearest(p, reach):
        d.qpos[qa:qa + 7] = [*p, *q]
        mj.mj_kinematics(m, d)
        best = (math.inf, None, None)
        for g in others:
            if np.linalg.norm(d.geom_xpos[g] - p) > m.geom_rbound[g] + 0.5 + reach:     # far: skip (0.5 m = prop reach bound)
                continue
            for h in mine:
                dist = mj.mj_geomDistance(m, d, h, g, reach, fromto)
                if dist < best[0]:
                    best = (float(dist), g, fromto[:3] - fromto[3:])        # vector from the other geom to the prop
        return best

    dist, g, v = nearest(p, MOUNT_TOUCH_M)
    if g is None or dist > MOUNT_TOUCH_M:
        return fail(f"touches no built object within {MOUNT_TOUCH_M} m at the detected pose")
    host, moved = top(g), 0.0
    if dist < -OVERLAP_REFUSE_M:
        return fail(f"stands {-dist:.3f} m inside {m.geom(g).name} at the detected pose: already built there", True)
    for _ in range(4):                                       # flush: gap MOUNT_FLUSH_M along the nearest-points line
        if abs(dist - MOUNT_FLUSH_M) < 1e-3:
            break
        n = np.asarray(v, float) * (1.0 if dist >= 0 else -1.0)   # overlapping: the witness points swap sides
        nn = np.linalg.norm(n)
        if nn < 1e-9:                                        # deep overlap: GJK gives no direction -> push straight out of the host's centre
            n = p - d.geom_xpos[g]
            nn = np.linalg.norm(n)
        step = (MOUNT_FLUSH_M - dist) * n / max(nn, 1e-9)
        if moved + np.linalg.norm(step) > MOUNT_PUSH_MAX_M:
            return fail(f"mounted on {host} would need a move > {MOUNT_PUSH_MAX_M} m to stand flush")
        p, moved = p + step, moved + float(np.linalg.norm(step))
        dist, g2, v = nearest(p, MOUNT_TOUCH_M)
        if g2 is None:
            break
        g = g2
    worst = min((mj.mj_geomDistance(m, d, h, o, 0.0, fromto) for h in mine for o in others
                 if np.linalg.norm(d.geom_xpos[o] - p) <= m.geom_rbound[o] + 0.5), default=0.0)
    if worst < -OVERLAP_REFUSE_M:
        return fail(f"at the flush mounted pose still {-worst:.3f} m inside a built collider")
    return host, [float(x) for x in p], round(moved, 4), "touches " + host, False


def place_on_built(m, d, items, rows, skip_bodies):
    """The height of each prop from the BUILT room (m, d = the built scene at its current pose, d forwarded).
    items = {id: instances row (box_centre, box_size_wdh, yaw_deg)}, rows = {id: state row} (props: size after S14's
    re-measure; the other objects' measured boxes, pose + size, give the support the photo shows), skip_bodies = root
    body ids of the props.
    Props are placed lowest detected bottom first (ties by id); a prop already placed stands at its rest pose (z - DROP_M)
    in d and is a support of the props placed after it (a tape measure on a laptop); a placed prop whose hit lies above the
    detected centre of the next one is not its support (an overlap, resolve_prop_overlaps) and never makes it a duplicate.
    Per prop, rays straight down from above the detected top at the centre and at +-FOOT_FRAC of the footprint:
    - duplicate = most of the prop's own extent lies inside ONE built collider: its detected centre AND centre + half
      height are inside the same built object (_inside_collider), and that object is not the measured support
      (_measured_support: a support whose built top stands above its measured top holds the prop, it is not the prop);
    - support = the first COLLIDING surface (geom or flex) under the centre ray at or below the detected TOP (not simply the
      first one: a surface above the centre would make the prop a duplicate; thin items whose top is above the built surface
      are snapped onto it; a built surface over the whole item is passed); refused when
      * a drawn-only surface (no collider) lies more than VIS_GAP_M above it (support drawn without a collider; _nearest_collider_top moves it),
      * |detected bottom - its top| > PLACE_TOL_M (the photo's support is not under it in the build), unless
        - support moved: the measured support is a built object -> nearest x / y (OVERLAP_MAX_M rings) where its own
          collider top lies within PLACE_TOL_M of the detected bottom (moved); the measured support is not built -> refused
          with that reason;
        - mounted: no measured support and no colliding surface within PLACE_TOL_M below, and the prop at its detected
          pose touches / overlaps a built object (_mount_host) -> placed at the detected pose made flush with that object,
          mounted = host (place_patch writes attached_to host > prop: s2 build_mjcf welds it; no drop, no settle onto a top);
    - base height = the highest colliding surface under the footprint rays within PLACE_TOL_M of that support;
    - start orientation = the stable face of the collider hull nearest to upright (_rest_face, "rest_rot", body frame;
      identity for a flat bottom), pose z = base + DROP_M + the turned hull's depth below the body origin (no hull: size_z / 2,
      S14 puts the mesh bottom on the box bottom); x, y, yaw of the detection.
    m is changed: alpha-0 geoms made ray-visible (_ray_visible; pass a model used for nothing else); d.qpos of placed props set.
    -> {id: {"ok", "why", "z", "x", "y", "yaw_deg" (placed: the detection's), "rest_rot", "support_z", "host", "host_kind"
    (geom | flex | shell), "gap_m" (detected bottom - support), "duplicate" (refused because a built object stands there),
    "mounted" (host it is attached to), "measured_support"}}."""
    import mujoco as mj
    out = {}
    hidden = _ray_visible(m)
    root = {i: int(m.body_rootid[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, i)]) for i in items if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, i) >= 0}
    built = {(m.body(k).name or "").split("/", 1)[0] for k in range(1, m.nbody)}
    targets = set()                                          # root ids of props placed and standing at their rest pose in d
    bottom_of = lambda i: float(items[i]["box_centre"][2]) - float(items[i]["box_size_wdh"][2]) / 2   # noqa: E731
    for i in sorted(items, key=lambda k: (bottom_of(k), k)):
        it = items[i]
        c = np.asarray(it["box_centre"], float)
        hd = float(it["box_size_wdh"][2]) / 2
        bottom, h = c[2] - hd, float(rows[i]["size"][2])
        a = math.radians(float(it.get("yaw_deg", 0.0)))
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        start = c[2] + hd + 0.05
        skip = set(skip_bodies) - targets
        tnames = {(m.body(t).name or "").split("/", 1)[0] for t in targets}
        keep = lambda x: x[4] and not (x[3] in tnames and x[0] > c[2])   # noqa: E731 - a placed prop above the centre is an overlap
        ms = _measured_support(it, rows, items)
        hits = _ray_hits(m, d, [c[0], c[1], start], skip, hidden=hidden)
        ins_c = _inside_collider(m, d, c, skip_bodies)
        ins_t = _inside_collider(m, d, c + np.array([0.0, 0.0, hd]), skip_bodies) if ins_c else None
        if ins_c and ins_c == ins_t and not (ms and ms[0] == ins_c):
            out[i] = {"ok": False, "duplicate": True, "host": ins_c, "measured_support": ms and ms[0],
                      "why": f"the detected centre and top lie inside a built object ({ins_c}): already built there"}
            continue
        col = [x for x in hits if keep(x) and x[0] <= c[2] + hd]   # surfaces over the whole item are passed
        s = col[0] if col else None
        rec = {"measured_support": ms and ms[0]}
        if s is not None:
            host = s[3] if s[3] not in ("world",) else "shell"
            rec.update({"support_z": round(s[0], 5), "host": host, "host_kind": s[1], "gap_m": round(float(bottom - s[0]), 4)})
        moved = None

        def repick(xy, k_use):                               # the support under a new x / y (after a move)
            hh = _ray_hits(m, d, [xy[0], xy[1], start], skip, hidden=hidden)
            s1 = [x for x in hh if k_use(x) and x[0] <= c[2] + hd][0]
            h1 = s1[3] if s1[3] not in ("world",) else "shell"
            return s1, {"measured_support": ms and ms[0], "support_z": round(s1[0], 5), "host": h1, "host_kind": s1[1],
                        "gap_m": round(float(bottom - s1[0]), 4)}
        vis = [x for x in hits if not x[4] and x[0] > s[0] + VIS_GAP_M and x[0] <= start] if s is not None else []
        if vis:
            why0 = f"{vis[0][3]} is drawn {vis[0][0] - s[0]:.3f} m above the first collider under it ({s[3]}): support without a collider"
            half_f = np.asarray(rows[i]["size"][:2], float) / 2 * FOOT_FRAC * 2
            spot = _nearest_collider_top(m, d, c, bottom, half_f, R, start, skip, keep, hidden, skip_bodies)
            if spot is None:
                out[i] = dict(rec, ok=False, why=why0 + f"; no built colliding top within {OVERLAP_MAX_M} m at the detected bottom height")
                continue
            moved = {"moved_from": [float(c[0]), float(c[1])], "moved_m": round(float(math.hypot(spot[0] - c[0], spot[1] - c[1])), 4), "support_drawn_only": why0}
            c = np.array([spot[0], spot[1], c[2]])          # on the nearest built colliding top instead
            s, rec = repick(c, keep)
            rec.update(moved)
        if s is None or abs(bottom - s[0]) > PLACE_TOL_M:
            why0 = (f"detected bottom {bottom - s[0]:+.3f} m from the built support top ({s[3]}) > PLACE_TOL_M" if s is not None
                    else "no colliding surface under the item")
            if ms and ms[0] not in built:                    # the photo's support is measured but was never built
                out[i] = dict(rec, ok=False, why=why0 + f"; its measured support {ms[0]} (top {ms[1] - bottom:+.3f} m) is not built")
                continue
            if ms:                                           # the support is built but its top is not under the item
                half_f = np.asarray(rows[i]["size"][:2], float) / 2 * FOOT_FRAC * 2
                keep_ms = lambda x, k0=keep, o=ms[0]: k0(x) and x[3] == o   # noqa: E731
                spot = _nearest_collider_top(m, d, c, bottom, half_f, R, start, skip, keep_ms, hidden, skip_bodies)
                if spot is None:
                    out[i] = dict(rec, ok=False, why=why0 + f"; no colliding top of its measured support {ms[0]} within {OVERLAP_MAX_M} m "
                                                            f"and PLACE_TOL_M of the detected bottom")
                    continue
                moved = {"moved_from": [float(c[0]), float(c[1])], "moved_m": round(float(math.hypot(spot[0] - c[0], spot[1] - c[1])), 4),
                         "support_moved": f"{why0}; moved onto the nearest built top of its measured support {ms[0]}"}
                c = np.array([spot[0], spot[1], c[2]])
                s, rec = repick(c, keep_ms)
                rec.update(moved)
            else:                                            # mounted (clamped / hung on a built object)
                mh, mp, mm, mwhy, mdup = (_mount_host(m, d, i, c, it.get("yaw_deg", 0.0), set(skip_bodies))
                                          if i in root else (None, None, 0.0, "no built body", False))
                if mh is None:
                    out[i] = dict(rec, ok=False, why=why0 + f"; not mounted: {mwhy}", **({"duplicate": True} if mdup else {}))
                    continue
                out[i] = dict(rec, ok=True, mounted=mh, host=mh, host_kind="mounted",
                              why=f"mounted on {mh} at the detected pose ({why0}; {mwhy}; flush move {mm:.3f} m)",
                              z=round(mp[2], 5), x=mp[0], y=mp[1], yaw_deg=float(it.get("yaw_deg", 0.0)),
                              rest_rot=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], flush_move_m=mm, bottom_off_m=round(hd, 5))
                targets.add(root[i])                         # stands at its mounted pose in d (set by _mount_host)
                continue
        half = np.asarray(rows[i]["size"][:2], float) / 2 * FOOT_FRAC * 2
        base = s[0]
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = c[:2] + R @ (np.array([sx, sy]) * half)
            hh = [x for x in _ray_hits(m, d, [q[0], q[1], start], skip, hidden=hidden) if keep(x)]
            if hh and abs(hh[0][0] - s[0]) <= PLACE_TOL_M:
                base = max(base, hh[0][0])
        rr, off = _rest_face(m, mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, i)) if i in root else (None, None)
        if rr is None:
            rr, off = np.eye(3), h / 2
        z = base + DROP_M + off
        mv_why = ""
        if moved and "support_moved" in moved:
            mv_why = f"; moved {moved['moved_m']:.3f} m onto the nearest built top of its measured support {ms[0]}"
        elif moved:
            mv_why = f"; moved {moved['moved_m']:.3f} m to the nearest built colliding top (detected support drawn without a collider)"
        out[i] = dict(rec, ok=True, why="placed on the built support" + mv_why,
                      base_z=round(base, 5), z=round(z, 5),
                      x=float(c[0]), y=float(c[1]), yaw_deg=float(it.get("yaw_deg", 0.0)), rest_rot=[[float(v) for v in r] for r in rr],
                      bottom_off_m=round(float(off), 5))
        qa = _free_adr(m, i)
        if qa is not None:                                   # stands at its rest pose, a support for the props after it
            d.qpos[qa:qa + 7] = [c[0], c[1], z - DROP_M, *_pose_quat(it.get("yaw_deg", 0.0), rr)]
            mj.mj_kinematics(m, d)
            targets.add(root[i])
    return out


def overlap_refuse(m, d, items, placed, skip_bodies):
    """Every placed prop (placed[id]["ok"]) is put at its placed pose (detection x, y, yaw; z) in the built
    model (m, d: the props are bodies of it with a free joint), collisions computed once; a prop with a contact deeper than
    OVERLAP_REFUSE_M against a collider of another object (not a prop, not its own) -> flagged overlap_built = <obj>;
    resolve_prop_overlaps then moves it to the nearest free spot on its support or refuses it as a
    duplicate. Changes d.qpos. -> placed."""
    import mujoco as mj
    bid = {}
    for i, r in placed.items():
        b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, i)
        if not r.get("ok") or b < 0 or int(m.body_jntnum[b]) < 1 or int(m.jnt_type[m.body_jntadr[b]]) != int(mj.mjtJoint.mjJNT_FREE):
            continue
        q = int(m.jnt_qposadr[m.body_jntadr[b]])
        c = items[i]["box_centre"]                       # the placed x / y and start orientation (yaw + rest_rot) when given
        d.qpos[q:q + 7] = [r.get("x", c[0]), r.get("y", c[1]), r["z"], *_pose_quat(items[i].get("yaw_deg", 0.0), r.get("rest_rot"))]
        bid[b] = i
    mj.mj_forward(m, d)
    top = lambda b: (m.body(int(m.body_rootid[b])).name or "").split("/", 1)[0] if b else "world"   # noqa: E731
    worst = {}
    for k in range(d.ncon):
        c = d.contact[k]
        if c.geom[0] < 0 or c.geom[1] < 0:
            continue
        r1, r2 = int(m.body_rootid[m.geom_bodyid[c.geom[0]]]), int(m.body_rootid[m.geom_bodyid[c.geom[1]]])
        for mine, other in ((r1, r2), (r2, r1)):
            if mine in bid and other not in skip_bodies and -c.dist > worst.get(bid[mine], (0.0, ""))[0]:
                worst[bid[mine]] = (-float(c.dist), top(int(m.geom_bodyid[c.geom[1] if mine == r1 else c.geom[0]])))
    for i, (dep, o) in worst.items():
        if dep > OVERLAP_REFUSE_M:                       # resolve_prop_overlaps moves it to the nearest free spot on its support,
            placed[i] = dict(placed[i], overlap_built=o, overlap_m=round(dep, 4), overlap_with=o)   # or refuses it as a duplicate when none
    return placed


def _touching(m, d, b):
    """-> {other object: deepest penetration m} of the contacts of body b with dist < 0 (geoms and flexes; d collided)."""
    out = {}
    for k in range(d.ncon):
        c = d.contact[k]
        if c.dist >= 0:
            continue
        g = [int(c.geom[0]), int(c.geom[1])]
        bb = [int(m.geom_bodyid[x]) if x >= 0 else -1 for x in g]
        if b not in bb:
            continue
        j = 1 if bb[0] == b else 0
        o = ((m.body(int(m.body_rootid[bb[j]])).name or "world").split("/", 1)[0] if bb[j] > 0 else "world") if bb[j] >= 0 else f"flex{int(c.flex[j])}"
        out[o] = max(out.get(o, 0.0), -float(c.dist))
    return out


def resolve_prop_overlaps(m, d, items, placed, skip_bodies):
    """(Props that start inside each other are pushed apart by the settle and slide away.) Every
    placed prop stands at its placed pose (x, y, z, yaw + rest_rot) in m / d; while two props penetrate (contact dist < 0), the
    smaller one (footprint area of its box, ties: later id; with the props standing on it) moves to the nearest free spot on the
    SAME support: rings of OVERLAP_STEP_M up to OVERLAP_MAX_M around its pose, a spot = centre and footprint rays (FOOT_FRAC) hit
    its host within DROP_M of the host top it was placed on, and at that pose it touches nothing (no contact dist < 0). None ->
    refused (ok False, "overlaps <other>; no free spot ..."): the final pass removes it. Records moved_m, moved_from, overlap_with.
    Changes d.qpos. -> placed (same dict)."""
    import mujoco as mj
    hidden = _ray_visible(m)
    adr = {i: _free_adr(m, i) for i, r in placed.items() if r.get("ok")}
    adr = {i: a for i, a in adr.items() if a is not None}
    body = {i: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, i) for i in adr}
    name_of = {int(m.body_rootid[b]): i for i, b in body.items()}

    def put(i, x, y, z):
        r = placed[i]
        d.qpos[adr[i]:adr[i] + 7] = [x, y, z, *_pose_quat(r.get("yaw_deg", items[i].get("yaw_deg", 0.0)), r.get("rest_rot"))]

    def collide():
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)

    for i in adr:
        put(i, placed[i]["x"], placed[i]["y"], placed[i]["z"])
    mj.mj_forward(m, d)
    area = lambda i: float(np.prod(np.asarray(items[i]["box_size_wdh"][:2], float)))   # noqa: E731
    done = set()
    for _ in range(4 * len(adr) + 1):
        pairs = []
        for i in adr:
            if not placed[i].get("ok"):
                continue
            for o, dep in _touching(m, d, body[i]).items():
                if o in adr and placed[o].get("ok") and o != i and placed[o].get("host") != i and placed[i].get("host") != o:
                    pairs.append((dep, *sorted((i, o)), ""))
                elif o not in adr and placed[i].get("overlap_built") and i not in done and o != placed[i].get("host"):
                    pairs.append((dep, i, o, i))          # a prop standing in a BUILT object moves (the built one never does)
        if not pairs:
            break
        dep, p1, p2, fixed = max(pairs)
        if fixed:
            mv, other = p1, p2
        else:
            mv, other = (p1, p2) if (area(p1), p1) < (area(p2), p2) else (p2, p1)
            if mv in done:
                mv, other = other, mv
        if placed[mv].get("mounted") and not fixed and not placed[other].get("mounted"):
            mv, other = other, mv                            # a mounted prop stays at its mounted pose; the other one moves
        riders = [k for k in adr if placed[k].get("ok") and placed[k].get("host") == mv]
        r = placed[mv]
        a = math.radians(float(r.get("yaw_deg", 0.0)))
        Rm = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        half = np.asarray(items[mv]["box_size_wdh"][:2], float) / 2 * FOOT_FRAC * 2
        skip = set(skip_bodies) - {int(m.body_rootid[body[k]]) for k in adr if placed[k].get("ok") and k != mv and k not in riders}
        start = float(r["z"]) + float(items[mv]["box_size_wdh"][2]) + 0.05
        x0, y0, found = float(r["x"]), float(r["y"]), None
        for k in range(1, int(round(OVERLAP_MAX_M / OVERLAP_STEP_M)) + 1):
            rad = k * OVERLAP_STEP_M
            n = max(8, int(math.ceil(2 * math.pi * rad / OVERLAP_STEP_M)))
            for t in range(n):
                x, y = x0 + rad * math.cos(2 * math.pi * t / n), y0 + rad * math.sin(2 * math.pi * t / n)
                ok = True
                for q in [np.array([x, y])] + [np.array([x, y]) + Rm @ (np.array([sx, sy]) * half) for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]:
                    hh = [h for h in _ray_hits(m, d, [q[0], q[1], start], skip, hidden=hidden) if h[4]]
                    hn = (hh[0][3] if hh[0][3] != "world" else "shell") if hh else None
                    if not hh or hn != r["host"] or abs(hh[0][0] - float(r.get("base_z", r["support_z"]))) > DROP_M:
                        ok = False
                        break
                if not ok:
                    continue
                put(mv, x, y, r["z"])
                collide()
                if not _touching(m, d, body[mv]):
                    found = (x, y)
                    break
            if found:
                break
        if found:
            dx, dy = found[0] - x0, found[1] - y0
            placed[mv] = dict(r, x=found[0], y=found[1], moved_m=round(math.hypot(dx, dy), 4), moved_from=[x0, y0], overlap_with=other,
                              overlap_m=round(dep, 4), why=f"placed on the built support; moved {math.hypot(dx, dy):.3f} m off {other} (start overlap {dep:.3f} m)")
            for k in riders:
                placed[k] = dict(placed[k], x=placed[k]["x"] + dx, y=placed[k]["y"] + dy, moved_m=round(math.hypot(dx, dy), 4), moved_with=mv)
                put(k, placed[k]["x"], placed[k]["y"], placed[k]["z"])
            put(mv, found[0], found[1], r["z"])
            done.add(mv)
        else:
            put(mv, x0, y0, r["z"])
            placed[mv] = dict(r, ok=False, overlap_with=other, overlap_m=round(dep, 4), **({"duplicate": True} if fixed else {}),
                              why=f"overlaps {other} {dep:.3f} m at the start and no free spot within {OVERLAP_MAX_M} m on {r['host']}: removed")
            for k in riders:
                placed[k] = dict(placed[k], ok=False, why=f"stood on {mv}, which was removed (overlap with {other})")
            d.qpos[adr[mv] + 2] = -50.0                      # out of the room for the rest of the search
            for k in riders:
                d.qpos[adr[k] + 2] = -50.0
        collide()
    mj.mj_forward(m, d)
    return placed


def place_patch(state, placed, evidence_id="measure/props/place.json", remove=True):
    """-> measure-role patch: placed props get their WHOLE pose = detection x / y / yaw (placed[id] "x" "y" "yaw_deg") at the
    built-support height z (with z alone, a pose that did not change would keep the S3 carry move of the structure
    stage; the caller drops those moves, S3 drop_moves) + a "supports" row when the support is another object (source built
    = the built collider under it). Refused props: remove=True (final pass) -> every refused prop is removed (delete), never
    placed elsewhere; remove="duplicate" (first pass, before the structure stage) -> only the props refused as a
    duplicate of a built object (placed[id]["duplicate"]) are removed, the other refused ones keep their row and pose;
    remove=False -> nothing removed."""
    rows = {o["id"]: o for o in state["objects"]}
    patch = []
    for i, r in sorted(placed.items()):
        if i not in rows:
            continue
        if not r["ok"]:
            if not (remove is True or (remove == "duplicate" and r.get("duplicate"))):
                continue
            patch.append({"path": ["objects", i], "delete": True})
            for rel in state.get("relations") or []:
                if i in (rel.get("host"), rel.get("item")):
                    patch.append({"path": ["relations", rel["id"]], "delete": True})
            continue
        T = [list(map(float, x)) for x in rows[i]["pose"]]
        if "x" in r:                                    # the detection's x / y / yaw; x / y after an overlap move, rotation Rz(yaw) @ rest_rot
            a = math.radians(float(r["yaw_deg"]))
            Rw = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            if r.get("rest_rot") is not None:
                Rw = Rw @ np.asarray(r["rest_rot"], float)
            T[0][:3], T[1][:3], T[2][:3] = [[float(v) for v in row] for row in Rw]
            T[0][3], T[1][3] = float(r["x"]), float(r["y"])
        T[2][3] = float(r["z"])
        patch.append({"path": ["objects", i, "pose"], "value": T})
        typ = "attached_to" if r.get("mounted") else "supports"   # a mounted prop is attached to its host (s2 weld)
        stale = [rel for rel in state.get("relations") or [] if rel.get("type") in ("supports", "attached_to") and rel.get("item") == i
                 and (rel.get("host") != r["host"] or rel.get("type") != typ)]
        patch += [{"path": ["relations", rel["id"]], "delete": True} for rel in stale]
        if r["host"] not in ("shell", "floor") and r["host"] in rows:
            rid = f"{typ}:{r['host']}>{i}"
            patch.append({"path": ["relations", rid], "value": {"id": rid, "type": typ, "host": r["host"], "item": i,
                                                               "source": "measure", "status": "candidate", "evidence_id": evidence_id}})
    return patch
