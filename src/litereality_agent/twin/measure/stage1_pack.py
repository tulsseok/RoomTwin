"""twin/measure/stage1_pack.py - the stage-1 evidence reader: a frozen, hashed pack = the agent's input contract.

Per object: frames <-> mask <-> own depth points <-> box, relations, built-in wall units. Depth, mask and photo frame of
each object stay linked per frame, and the pack stores each object's own depth points per frame.

Reads (read-only, old code imported, never copied): a stage-1 output folder (objects.pkl, inventory_list.json with
frame_refs, category_map.json, wall_niches.json, walls.pkl / floor.pkl, SHA256SUMS.txt) through
  - layout/stage1_list.stage1_evidence  (the ONE reader of frame_refs: frames, mask pngs + ids, pts, bbox, frame lists)
  - layout/adapter.shell_from_scene_data (objects.pkl / walls / floor -> Z-up boxes; the one ARKit -> Z-up conversion)
  - layout/graph.build_graph             (stage-1 relations: supported_by / belongs_to / against / tucked_under / clashes)
and the scan cameras (cameras.json, cameras.py) for the own depth points. Importing those modules needs the pipeline
python (pydantic); everything else in twin/measure runs without it.

Links: objects.pkl id -> its v1 list boxes = category_map.json provenance_v1; a wall host also carries the boxes of the insets
folded into it (wall_niches.json members). No scene constant.
Pack hash: pack.json is written with sorted keys and no time stamp; its sha256 is the pack id. The points file (npz) is
hashed by CONTENT (keys + array bytes; the zip bytes carry time stamps) and that hash is inside pack.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np

from .cameras import load_cameras
from .pixels import depth_points, load_bool_png, load_conf, load_depth

PACK_SCHEMA = "twin.measure.stage1_pack/5"   # /2: own points kinds, walls, WHERE.json; /3: link check, recess rule;
                                             # /4: default = mask points only, IoU = flag only;
                                             # /5: a wall is never dropped, recess excess recorded as numbers
BOX_MARGIN = 0.05        # [arbitrary] own depth points = points inside the object's stage-1 box grown by 5 cm per side
RELATIONS = ("supported_by", "belongs_to", "against", "tucked_under", "clashes")
WALL_ALONG_SLACK = 0.30  # [arbitrary] an object faces a fitted wall when its centre lies within the wall's extent +- 30 cm
RECESS_TOL = 0.10        # [arbitrary] a box reaching behind the MEASURED visible face (smallest visible-face offset of the
                         # wall cells it spans) by more than RECESS_TOL is flagged beyond_recess_tol (numbers only: the wall is
                         # never dropped; skipping it made boxes fall through to the opposite wall)
FACE_BIN_M = 0.01        # = room_frame.visible_face histogram bin (1 cm): a face in the window's lowest bin = unmeasured depth
LINK_MIN_DEPTH_M = 0.05  # [arbitrary] link_iou is not computed when a box corner lies at camera depth <= 5 cm
LINK_IOU_MIN = 0.30      # [threshold arbitrary] stage-1 mask vs projected stage-1 box IoU below
                         # this = flag "low_iou" ONLY (not a cut: correct links also fall below it); the mask points stay
                         # the default; an agent judges the link from the figure
LINK_SCALE = 4           # [arbitrary] the link IoU is computed at 1/4 photo resolution
STAGE1_FILES = ("objects.pkl", "inventory_list.json", "category_map.json")


def _r(x, nd=6):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, np.generic):
        return _r(x.item(), nd)
    return x


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_sums(stage1_dir) -> dict:
    """Recompute every file of the stage-1 folder's SHA256SUMS.txt; a mismatch or a missing file raises. -> {name: sha256}.
    A folder without SHA256SUMS.txt: the STAGE1_FILES are hashed and returned (nothing to compare)."""
    d = Path(stage1_dir)
    sums = d / "SHA256SUMS.txt"
    if not sums.is_file():
        return {n: sha256_file(d / n) for n in STAGE1_FILES}
    out = {}
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        got = sha256_file(d / name)
        if got != h:
            raise ValueError(f"{d / name}: sha256 {got} != SHA256SUMS.txt {h} (stage-1 folder changed)")
        out[name] = h
    for n in STAGE1_FILES:
        if n not in out:
            raise ValueError(f"{d}: {n} not covered by SHA256SUMS.txt")
    return out


def box_corners(box) -> np.ndarray:
    """Z-up box {center, size, yaw (deg, size[0] along the yawed x)} -> 8 corners (layout/shell.object_footprint convention)."""
    c, s, a = np.asarray(box["center"], float), np.asarray(box["size"], float) / 2, np.radians(float(box.get("yaw", 0.0)))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    loc = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * s
    return loc @ R.T + c


def in_box(P: np.ndarray, box, margin: float = 0.0) -> np.ndarray:
    c, s, a = np.asarray(box["center"], float), np.asarray(box["size"], float) / 2, np.radians(float(box.get("yaw", 0.0)))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    loc = (P - c) @ R            # = R^T (P - c)
    return (np.abs(loc) <= s + margin).all(axis=1)


def _points_hash(arrays: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def wall_side_gap(w: dict, corners: np.ndarray, c: np.ndarray):
    """For a wall and a box (corners, centre): (normal, d, side, gap = min corner distance to the line on the box's side,
    offset_min = smallest measured visible-face offset of the wall cells the box spans on that side, 0 when none)."""
    nrm, d0 = np.asarray(w["normal_world"], float), float(w["plane_d_world"])
    side = "front"
    if w.get("two_sided") and float(c @ nrm) - d0 < 0:   # an object on the other face of a two-sided wall
        nrm, d0, side = -nrm, -d0, "back"
    gap = float(np.min(corners @ nrm - d0))
    s0, u = np.r_[w["start"], 0.0], np.asarray(w["dir_world"], float)
    tt = (corners - s0) @ u
    cells = ((w.get("visible_face") or {}).get(side) or [])
    offs = [r["offset_m"] for r in cells if r.get("offset_m") is not None and r["t"][1] > tt.min() and r["t"][0] < tt.max()]
    return nrm, d0, side, gap, (min(offs) if offs else 0.0)


def _hull(pts: np.ndarray) -> np.ndarray:
    """2-D convex hull (monotone chain), counter-clockwise."""
    p = sorted(map(tuple, np.asarray(pts, float)))
    if len(p) < 3:
        return np.asarray(p)

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, hi = half(p), half(p[::-1])
    return np.asarray(lo[:-1] + hi[:-1])


def link_iou(cam, box, mask_small: np.ndarray, scale: int = LINK_SCALE):
    """IoU between a stage-1 mask (bool, photo size / scale) and the stage-1 box projected into the camera (convex hull of
    the 8 corners, clipped to the photo). None when a corner lies at camera depth <= LINK_MIN_DEPTH_M (cannot project)."""
    from PIL import Image, ImageDraw
    from .cameras import project
    uv, z = project(cam, box_corners(box))
    if (z <= LINK_MIN_DEPTH_M).any():
        return None
    h, w = mask_small.shape
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([tuple(q) for q in _hull(uv / scale)], fill=1)
    poly = np.asarray(im, bool)
    inter = int((poly & mask_small).sum())
    uni = int((poly | mask_small).sum())
    return inter / uni if uni else None


def _face_window_low(room) -> float:
    """Lower edge of the visible-face search window the room frame was measured with (room_frame.json params, else the
    room_frame module value)."""
    from .room_frame import FACE_RANGE_M
    return float(((room or {}).get("params_arbitrary") or {}).get("FACE_RANGE_M", FACE_RANGE_M)[0])


def _nearest_wall(box, room, oid: str = "?") -> dict | None:
    """The stage-1 room wall (room_frame.json walls = stage-1 RoomPlan wall segments, side from the scan) the box's back
    faces: smallest |gap| between the wall plane and the box corners (gap < 0 = recessed into the wall), among walls whose
    segment covers the box centre (+- WALL_ALONG_SLACK). A two-sided wall is measured from the face the object's centre is
    on. No covering wall is ever dropped, so the result never falls through to another wall; how far
    the box reaches behind the measured visible face is recorded (box_behind_face_m = visible_face_min_m - gap,
    beyond_recess_tol, face_depth_unmeasured = the box or the face reaches the face window's lower edge, so the real recess
    there is not measured). ValueError when the box lies wholly behind that wall deeper than the window (front corner below
    it): stage-1 box or wall wrong; no other wall is picked in its place."""
    if not room:
        return None
    c = np.asarray(box["center"], float)
    corners = box_corners(box)
    lo = _face_window_low(room)
    best = None
    for w in room.get("walls") or []:
        s0, u = np.r_[w["start"], 0.0], np.asarray(w["dir_world"], float)
        t = float((c - s0) @ u)
        if not (-WALL_ALONG_SLACK <= t <= w["length_m"] + WALL_ALONG_SLACK):
            continue
        nrm, d0, side, gap, off = wall_side_gap(w, corners, c)
        front = float(np.max(corners @ nrm - d0))
        if best is None or abs(gap) < abs(best["gap_m"]):
            behind = off - gap
            best = {"wall": w["id"], "gap_m": gap, "front_m": front, "side": side, "visible_face_min_m": off,
                    "box_behind_face_m": behind, "beyond_recess_tol": bool(behind > RECESS_TOL),
                    "face_depth_unmeasured": bool(gap < lo or off < lo + FACE_BIN_M)}
    if best is not None and best["front_m"] < lo:
        raise ValueError(f"{oid}: box lies wholly behind its nearest covering wall {best['wall']} (front corner "
                         f"{best['front_m']:.3f} m < face window {lo} m): stage-1 box or wall wrong; no other wall is used")
    return best


WALL_TEST_NOTE = ("built-in wall structure test (Codex closed counting on crops, 2 passes): DATA ONLY, not wired into "
                  "the pipeline; copied here by the reader, never re-judged. Its layout rule (SEAM_BAND_RULE height-band vote) was "
                  "made AFTER seeing the first results = POST-HOC. Its stage-1 input = an earlier stage-1 of the same run, "
                  "so its member boxes can differ from this pack's; both are kept, differences in `compare`.")
LINK_MIN_OVERLAP = 0.5   # [arbitrary] a voted cell is compared with the member whose u range covers >= half of the cell


def _along_extent(box, room, wall_id) -> float:
    """Horizontal extent of a Z-up box along the stage-1 wall it faces (that wall's direction), else size[0]."""
    w = next((x for x in (room or {}).get("walls") or [] if x["id"] == wall_id), None)
    if w is None:
        return float(box["size"][0])
    pr = box_corners(box) @ np.asarray(w["dir_world"], float)
    return float(pr.max() - pr.min())


def read_wall_structure(test_dir, objs: dict, rows: dict, room, floor_z, check_of_wall: dict | None = None) -> dict:
    """result_v2/{layout.json, checks.json, stage1_rows_fridge.json} of a built-in wall structure test -> the pack's wall
    structure block (verbatim copies + sha256 + a comparison table against this pack's stage-1 boxes). check_of_wall = the
    test's own wall label -> its checks.json key (given by the caller; None = not linked)."""
    d = Path(test_dir)
    files = {n: d / n for n in ("layout.json", "checks.json", "stage1_rows_fridge.json") if (d / n).is_file()}
    lay = json.loads(files["layout.json"].read_text())
    chk = json.loads(files["checks.json"].read_text()) if "checks.json" in files else {}
    s1rows = json.loads(files["stage1_rows_fridge.json"].read_text()) if "stage1_rows_fridge.json" in files else {}
    old_boxes = {b["name"]: b for b in s1rows.get("current_stage1_boxes") or []}
    walls = []
    for name, L in sorted((lay.get("both") or {}).items()):
        members = L.get("members") or {}
        key = (check_of_wall or {}).get(name)
        compare = []
        for mid, mm in sorted(members.items()):
            if mid not in objs:
                compare.append({"row": mid, "what": "member", "in_pack": False})
                continue
            box = {"center": objs[mid]["center"], "size": objs[mid]["size"], "yaw": objs[mid].get("yaw", 0.0)}
            wid = (rows[mid].get("wall") or {}).get("wall")
            pw = _along_extent(box, room, wid)
            ptop = float(box["center"][2] + box["size"][2] / 2 - floor_z)
            tw = float(mm["u"][1] - mm["u"][0])
            ttop = float(mm["y"][1] - (L.get("y0") if L.get("y0") is not None else floor_z))
            ob = old_boxes.get(mid)
            compare.append({"row": mid, "what": "member box: test input vs this pack", "in_pack": True,
                            "width_along_wall_m": {"wall_test_input": tw, "pack": pw, "diff_pack_minus_test": pw - tw},
                            "top_above_floor_m": {"wall_test_input": ttop, "pack": ptop, "diff_pack_minus_test": ptop - ttop},
                            "test_input_bbox_whd": ob.get("bbox") if ob else None, "pack_size_xyz": box["size"]})
        u0 = float(L.get("u0") or 0.0)
        for ci, col in enumerate(L.get("columns") or []):
            for cell in col.get("cells") or []:
                if (cell.get("kind") or {}).get("value") != "appliance door":
                    continue
                cu = [col["u"][0] + u0, col["u"][1] + u0]
                best, bov = None, 0.0
                for mid, mm in members.items():
                    ov = max(0.0, min(cu[1], mm["u"][1]) - max(cu[0], mm["u"][0])) / max(1e-9, cu[1] - cu[0])
                    if ov > bov and mid in objs and mid in rows and not str(objs[mid].get("category", "")).startswith("storage"):
                        best, bov = mid, ov
                row = {"row": f"voted appliance cell (column {ci}, h {cell['h']})", "what": "voted cell vs the pack member it covers",
                       "voted_width_m": float(col["u"][1] - col["u"][0]), "voted_top_m": float(cell["h"][1]),
                       "kind_share": (cell.get("kind") or {}).get("share"), "linked_member": best if bov >= LINK_MIN_OVERLAP else None,
                       "overlap": bov}
                if row["linked_member"]:
                    o = objs[best]
                    box = {"center": o["center"], "size": o["size"], "yaw": o.get("yaw", 0.0)}
                    pw = _along_extent(box, room, (rows[best].get("wall") or {}).get("wall"))
                    ptop = float(o["center"][2] + o["size"][2] / 2 - floor_z)
                    row.update(pack_width_m=pw, pack_top_m=ptop, diff_width_pack_minus_voted=pw - row["voted_width_m"],
                               diff_top_pack_minus_voted=ptop - row["voted_top_m"])
                compare.append(row)
        prop = [r for r in s1rows.get("proposed_rows") or [] if str(r.get("name", "")).split(".")[0] in members] \
            if s1rows and any(str(r.get("name", "")).split(".")[0] in members for r in s1rows.get("proposed_rows") or []) else []
        walls.append({"wall": name, "rule": L.get("rule"), "post_hoc": "post-hoc" in str(L.get("rule", "")).lower(),
                      "members": members, "ends": L.get("ends"), "full_height_whole": L.get("full_height_whole"),
                      "bands": L.get("bands"), "columns": L.get("columns"), "frames": L.get("frames"),
                      "whole_frames": L.get("whole_frames"), "check_key": key,
                      "check": chk.get(key) if key else None,
                      "check_per_pass": {p: (v or {}).get(key) for p, v in (chk.get("per_pass") or {}).items()} if key else None,
                      "proposed_rows": prop, "proposed_rows_rule": s1rows.get("rule") if prop else None,
                      "compare": compare})
    return {"note": WALL_TEST_NOTE, "dir": str(d.resolve()), "sha256": {n: sha256_file(p) for n, p in files.items()},
            "checks_verbatim": chk, "approach_valid": chk.get("valid"), "walls": walls}


def build_pack(stage1_dir, cameras_path, out_dir, room_frame_path=None, box_margin: float = BOX_MARGIN,
               wall_test_dir=None, wall_test_checks: dict | None = None) -> dict:
    """stage-1 folder + cameras.json (+ room_frame.json) -> out_dir/{pack.json, own_points.npz, PACK.sha256} (read-only)."""
    from litereality_agent.pipeline.scene_init.layout import adapter
    from litereality_agent.pipeline.scene_init.layout import graph as G
    from litereality_agent.pipeline.scene_init.layout import stage1_list as SL

    s1 = Path(stage1_dir).resolve()
    out = Path(out_dir)
    if (out / "pack.json").exists() or (out / "own_points.npz").exists() or (out / "WHERE.json").exists():
        raise FileExistsError(f"{out}: a pack is already there; packs are write-once (use a new folder)")
    out.mkdir(parents=True, exist_ok=True)
    sums = verify_sums(s1)
    cams_doc = load_cameras(cameras_path)
    cams = cams_doc["by_frame"]
    room = json.loads(Path(room_frame_path).read_text()) if room_frame_path else None

    shell = adapter.shell_from_scene_data(s1)
    order = [str(o["object_type"]) for o in adapter.load_objects(s1)]
    objs = {k: shell["objects"][k] for k in order}
    cmap = json.loads((s1 / "category_map.json").read_text())
    prov = {k: list(v) for k, v in (cmap.get("provenance_v1") or {}).items()}
    niches_doc = json.loads((s1 / "wall_niches.json").read_text()) if (s1 / "wall_niches.json").is_file() else {}
    members = niches_doc.get("members") or {}
    v1_of = {oid: list(prov.get(oid, [])) for oid in order}
    for host, ins in members.items():              # a wall host carries its folded insets' boxes
        if host in v1_of:
            for m in ins:
                v1_of[host] += [v for v in prov.get(m.get("inset"), []) if v not in v1_of[host]]
    lst = json.loads((s1 / "inventory_list.json").read_text())
    lboxes = lst.get("boxes") or {}
    items = [{"id": oid, "keep": {"state": "kept"}, "build_tag": objs[oid].get("category", ""),
              "evidence": {"source_boxes": v1_of[oid]}} for oid in order]
    ev = SL.stage1_evidence(out / "_no_scene_dir", path=s1 / "inventory_list.json", inventory={"items": items})
    if ev is None:
        raise ValueError(f"{s1}/inventory_list.json has no frame_refs (stage-1 list made by an older version)")

    graph = G.build_graph(shell)
    rel: dict[str, list] = {oid: [] for oid in order}
    for e in graph.edges:
        if e.relation not in RELATIONS:
            continue
        for oid, other, role in ((e.source, e.target, "source"), (e.target, e.source, "target")):
            if oid in rel:
                rel[oid].append({"relation": e.relation, "role": role, "other": other, "attrs": _r(dict(e.attrs))})
    for oid in rel:
        rel[oid].sort(key=lambda r: (r["relation"], r["role"], r["other"]))

    # own depth points per (object, frame): one pass per frame
    need: dict[int, list] = {}
    for oid in order:
        for f in (ev["ids"].get(oid) or {}).get("frames", {}):
            need.setdefault(int(f), []).append(oid)
    from litereality_agent.pipeline.scene_init.layout import graph as _G
    band_tol = float(_G.AGAINST_TOL)
    segs = [(np.asarray(w["start"], float), np.asarray(w["end"], float)) for w in (room or {}).get("walls") or []]
    if not segs:
        segs = [(np.asarray(w["start"], float), np.asarray(w["end"], float)) for w in (shell.get("walls") or {}).values()]
    ceil_z = (room or {}).get("ceiling_z", shell.get("ceiling_z"))

    def shell_band(X):   # = stage1/rgbd_scene/prep_inputs.shell_band: within AGAINST_TOL of a wall line or of the ceiling
        near = X[:, 2] > float(ceil_z) - band_tol if ceil_z is not None else np.zeros(len(X), bool)
        for a, b in segs:
            dd = b - a
            t = np.clip(((X[:, :2] - a) @ dd) / max(float(dd @ dd), 1e-12), 0.0, 1.0)
            near |= np.linalg.norm(X[:, :2] - (a + t[:, None] * dd), axis=1) < band_tol
        return near
    arrays, counts, missing_cam = {}, {}, []
    for f in sorted(need):
        cam = cams.get(f)
        if cam is None or not cam.get("depth"):
            missing_cam.append(f)
            continue
        d, c = load_depth(cam), load_conf(cam)
        X, _, uv = depth_points(cam, depth=d, conf=c, stride=1)
        ui = np.clip(np.floor(uv[:, 0]).astype(int), 0, cam["width"] - 1)
        vi = np.clip(np.floor(uv[:, 1]).astype(int), 0, cam["height"] - 1)
        person = load_bool_png(cam["person_mask"])[vi, ui] if cam.get("person_mask") else np.zeros(len(X), bool)
        mask_cache: dict[str, np.ndarray] = {}
        for oid in need[f]:
            fe = ev["ids"][oid]["frames"][f]
            inb = in_box(X, objs[oid], box_margin) & ~person
            inm = np.zeros(len(X), bool)
            small = None
            for png, ids in fe.get("masks") or []:
                if png not in mask_cache:
                    from PIL import Image
                    with Image.open(png) as im:
                        mask_cache[png] = np.asarray(im)
                lab = mask_cache[png]
                if lab.shape != (cam["height"], cam["width"]):
                    raise ValueError(f"{png}: mask {lab.shape} != jpg {(cam['height'], cam['width'])}")
                inm |= np.isin(lab[vi, ui], ids)
                sm = np.isin(lab[::LINK_SCALE, ::LINK_SCALE], ids)
                small = sm if small is None else (small | sm)
            iou = link_iou(cam, objs[oid], small) if small is not None else None
            core = in_box(X, objs[oid], 0.0) & ~person
            core &= ~shell_band(X) if core.any() else core
            sel = inb | core
            key = f"{oid}/{f}"
            has_mask = bool(fe.get("masks"))
            arrays[key] = np.c_[X[sel], (inb & inm)[sel], core[sel]].astype(np.float32)
            link = None if not has_mask else ("unchecked" if iou is None else ("low_iou" if iou < LINK_IOU_MIN else "ok"))
            kind = "mask" if has_mask else "no_mask_no_points"
            counts[key] = {"kind": kind, "n_box": int(inb.sum()), "n_in_mask": int((inb & inm).sum()),
                           "n_core": int(core.sum()), "mask_px_depth": int((inm & ~person).sum()),
                           "link": link, "link_iou": None if iou is None else round(float(iou), 4)}
    pts_hash = _points_hash(arrays)
    np.savez_compressed(out / "own_points.npz", **{k.replace("/", "__"): v for k, v in arrays.items()})

    obj_rows = {}
    for oid in order:
        o = objs[oid]
        e = ev["ids"].get(oid) or {"frames": {}, "best": [], "instances": [], "v1": []}
        names = [lboxes[v] for v in v1_of[oid] if v in lboxes]
        frames = {}
        for f, fe in sorted(e["frames"].items()):
            key = f"{oid}/{f}"
            frames[str(f)] = {"stage1_pts": fe["pts"], "mask_px": fe["mask_px"],
                              "masks": [{"png": p, "ids": ids} for p, ids in fe["masks"]], "bbox_norm": fe["bbox"],
                              "inst": fe["inst"], "own_points": dict(counts.get(key, {"kind": "missing", "n_box": 0, "n_in_mask": 0, "n_core": 0}), key=key)}
        box = {"center": o["center"], "size": o["size"], "yaw_deg": o.get("yaw", 0.0)}
        obj_rows[oid] = {"id": oid, "category": o.get("category"), "v1": v1_of[oid],
                         "names": [n.get("name") for n in names], "kinds": [n.get("kind") for n in names],
                         "sim_roles": [n.get("sim_role") for n in names], "box": box,
                         "corners": box_corners({"center": o["center"], "size": o["size"], "yaw": o.get("yaw", 0.0)}).tolist(),
                         "frames": frames, "best": e["best"], "instances": e["instances"], "relations": rel[oid],
                         "wall": _nearest_wall({"center": o["center"], "size": o["size"], "yaw": o.get("yaw", 0.0)}, room, oid)}
    units = []
    for host in sorted(set(members) | set(niches_doc.get("niches") or {})):
        units.append({"host": host, "in_objects": host in objs,
                      "members": [m.get("inset") for m in members.get(host, [])],
                      "niches": [m.get("inset") for m in (niches_doc.get("niches") or {}).get(host, [])],
                      "wall": obj_rows[host]["wall"] if host in obj_rows else None})
    wall_test = None
    if wall_test_dir:
        wall_test = read_wall_structure(wall_test_dir, objs, obj_rows, room, shell.get("floor_z") or 0.0, wall_test_checks)
        hosts = {u["host"]: u for u in units}
        for w in wall_test["walls"]:
            host = next((m for m in w["members"] if str(objs.get(m, {}).get("category", "")).startswith("storage")), None) \
                or next(iter(w["members"]), None)
            u = hosts.get(host)
            if u is None and host is not None:
                u = {"host": host, "in_objects": host in objs, "members": [], "niches": [],
                     "wall": obj_rows[host]["wall"] if host in obj_rows else None}
                units.append(u)
                hosts[host] = u
            if u is not None:
                u["wall_structure_test"] = {"wall": w["wall"], "check_key": w["check_key"],
                                            "check_pass": (w["check"] or {}).get("pass"), "post_hoc_rule": w["post_hoc"],
                                            "members": sorted(w["members"]), "see": "pack wall_structure_test.walls"}
        units.sort(key=lambda u: u["host"])
    frames_view = {}
    for f, fv in sorted(ev["frames"].items()):
        frames_view[str(f)] = {"things": fv["things"],
                               "objects": sorted(oid for oid in order if f in (ev["ids"].get(oid) or {}).get("frames", {})),
                               "instances": {str(k): v for k, v in sorted(fv["instances"].items())}}
    doc = {"schema": PACK_SCHEMA,
           "source": {"stage1_dir_name": s1.name, "sha256": sums,
                      "objects_pkl_md5": hashlib.md5((s1 / "objects.pkl").read_bytes()).hexdigest(),
                      "cameras_sha256": sha256_file(cameras_path),
                      "room_frame_sha256": sha256_file(room_frame_path) if room_frame_path else None,
                      "paths": "WHERE.json (not hashed: the pack id depends on file contents only)",
                      "stage1_reader": "pipeline/scene_init/layout/stage1_list.stage1_evidence",
                      "relations_reader": "pipeline/scene_init/layout/graph.build_graph on adapter.shell_from_scene_data",
                      "rule_stage1_list": ev["rule"]},
           "params_arbitrary": {"BOX_MARGIN": box_margin, "WALL_ALONG_SLACK": WALL_ALONG_SLACK, "RECESS_TOL": RECESS_TOL, "LINK_IOU_MIN": LINK_IOU_MIN, "LINK_SCALE": LINK_SCALE,
                                "LINK_MIN_DEPTH_M": LINK_MIN_DEPTH_M, "FACE_BIN_M (= room_frame visible_face bin)": FACE_BIN_M,
                                "FACE_WINDOW_LOW_M (room_frame FACE_RANGE_M[0])": _face_window_low(room),
                                "LINK_MIN_OVERLAP": LINK_MIN_OVERLAP, "SHELL_BAND_M (= layout/graph.AGAINST_TOL)": band_tol},
           "convention": cams_doc["doc"]["convention"],
           "own_points": {"file": "own_points.npz", "key": "<object id>__<frame>",
                          "columns": ["x", "y", "z", "in_mask", "core"], "content_sha256": pts_hash,
                          "rule": "rows = depth pixels of that frame (not under the scan person mask) inside the object's stage-1 "
                          "box grown by BOX_MARGIN or in the core; in_mask = in the grown box AND under the object's own stage-1 "
                          "mask ids; core = inside the exact stage-1 box and not in the stage-1 shell band (within AGAINST_TOL of "
                          "a wall line or of the ceiling, = prep_inputs.shell_band). Default own points (own_points()) = in_mask "
                          "rows ONLY (kind 'mask'); a frame without the object's stage-1 mask gives 0 default rows (kind "
                          "'no_mask_no_points'; core / box rows only on an explicit which=). link_iou = IoU(mask, projected box), "
                          "a number; link 'low_iou' (< LINK_IOU_MIN) is a flag, not a cut."},
           "link_low_iou": sorted([[k.split("/")[0], int(k.split("/")[1]), v["link_iou"]] for k, v in counts.items()
                                   if v.get("link") == "low_iou"], key=lambda r: (r[0], r[1])),
           "walls": [{k: w.get(k) for k in ("id", "start", "end", "length_m", "normal_world", "plane_d_world", "two_sided",
                                             "side_source", "side_evidence", "visible_face", "visible_face_note")}
                     for w in (room or {}).get("walls") or []],
           "order": order, "objects": obj_rows, "frames": frames_view, "qc_frames": ev["qc_frames"],
           "wall_units": units, "wall_structure_test": wall_test, "floor_z_stage1": shell.get("floor_z"), "ceiling_z_stage1": shell.get("ceiling_z"),
           "unlinked": sorted(oid for oid in order if not v1_of[oid]), "frames_without_camera": missing_cam}
    where = {"stage1_dir": str(s1), "cameras_json": str(Path(cameras_path).resolve()),
             "room_frame_json": str(Path(room_frame_path).resolve()) if room_frame_path else None,
             "wall_test_dir": (wall_test or {}).pop("dir", None) if wall_test else None}
    data = json.dumps(_r(doc), indent=1, sort_keys=True).encode()
    (out / "WHERE.json").write_text(json.dumps(where, indent=1, sort_keys=True))
    (out / "pack.json").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    (out / "PACK.sha256").write_text(f"{sha}  pack.json\n{pts_hash}  own_points.npz (content hash, keys + array bytes)\n")
    for name in ("pack.json", "own_points.npz", "PACK.sha256", "WHERE.json"):
        os.chmod(out / name, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return {"pack": str(out / "pack.json"), "sha256": sha, "points_sha256": pts_hash, "objects": len(order),
            "pairs": len(arrays), "unlinked": doc["unlinked"], "frames_without_camera": missing_cam}


def load_pack(pack_dir, expect_sha256: str | None = None, check_points: bool = True, check_source: bool = False) -> dict:
    """Read a pack; refuses when pack.json's sha256 differs from PACK.sha256 (or from expect_sha256), when the points file's
    content hash differs, or (check_source) when the stage-1 folder changed since the pack was made."""
    d = Path(pack_dir)
    data = (d / "pack.json").read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    recorded = (d / "PACK.sha256").read_text().split()[0]
    if sha != recorded:
        raise ValueError(f"{d}/pack.json sha256 {sha} != PACK.sha256 {recorded}")
    if expect_sha256 and sha != expect_sha256:
        raise ValueError(f"{d}/pack.json sha256 {sha} != expected {expect_sha256}")
    doc = json.loads(data)
    pts = None
    if check_points:
        with np.load(d / doc["own_points"]["file"]) as z:
            pts = {k.replace("__", "/"): z[k] for k in z.files}
        got = _points_hash(pts)
        if got != doc["own_points"]["content_sha256"]:
            raise ValueError(f"{d}/own_points.npz content {got} != pack {doc['own_points']['content_sha256']}")
    if check_source:
        now = verify_sums(json.loads((d / "WHERE.json").read_text())["stage1_dir"])
        if now != doc["source"]["sha256"]:
            raise ValueError("stage-1 folder sums differ from the pack's")
    return {"doc": doc, "sha256": sha, "points": pts}


def object_frames(pack: dict, oid: str) -> list[int]:
    return sorted(int(f) for f in pack["doc"]["objects"][oid]["frames"])


def frame_objects(pack: dict, frame: int) -> list[str]:
    return list((pack["doc"]["frames"].get(str(int(frame))) or {}).get("objects") or [])


def object_mask(pack: dict, oid: str, frame: int) -> np.ndarray | None:
    """jpg-sized boolean mask of the object in that frame (capture orientation), None = no stage-1 mask there."""
    fe = pack["doc"]["objects"][oid]["frames"].get(str(int(frame)))
    if not fe or not fe["masks"]:
        return None
    m = None
    for r in fe["masks"]:
        a = load_bool_png(r["png"], r["ids"])
        m = a if m is None else (m | a)
    return m


def own_points_kind(pack: dict, oid: str, frame: int) -> str:
    """'mask' (the frame has the object's stage-1 mask: default = its mask points), 'no_mask_no_points' (no mask in that
    frame: 0 default points) or 'missing'. The link flag (pack frames[f].own_points.link: ok / low_iou / unchecked) never
    changes the default."""
    fe = pack["doc"]["objects"][oid]["frames"].get(str(int(frame)))
    return ((fe or {}).get("own_points") or {}).get("kind", "missing")


def own_link(pack: dict, oid: str, frame: int) -> dict:
    """The link record that goes with every own_points() result: kind, mask (the frame has the object's stage-1 mask), iou
    (mask vs projected box, None when not computed), low_iou (iou < LINK_IOU_MIN: a flag, not a cut), link (ok / low_iou /
    unchecked / None)."""
    fe = pack["doc"]["objects"][oid]["frames"].get(str(int(frame)))
    op = (fe or {}).get("own_points") or {}
    iou = op.get("link_iou")
    return {"kind": op.get("kind", "missing"), "mask": bool((fe or {}).get("masks")), "iou": iou,
            "low_iou": op.get("link") == "low_iou", "link": op.get("link")}


def own_points(pack: dict, oid: str, frame: int, which: str = "default") -> tuple[np.ndarray, dict]:
    """(points (N,3), link) of an object in a frame; ALWAYS a pair (a reader cannot take the points without the
    link flag; link = own_link()). which: 'default' = the points under the object's own stage-1 mask, none when the frame
    has no mask (see own_points_kind); 'mask' / 'core' / 'box' (= every stored row: grown box or core) only when the
    caller asks for them explicitly."""
    if which not in ("default", "mask", "core", "box"):
        raise ValueError(f"which={which!r}")
    link = own_link(pack, oid, frame)
    empty = np.zeros((0, 3), np.float32)
    a = (pack.get("points") or {}).get(f"{oid}/{int(frame)}")
    if a is None:
        return empty, link
    if which == "default":
        if link["kind"] != "mask":
            return empty, link
        which = "mask"
    if which == "mask":
        return a[a[:, 3] > 0.5, :3], link
    if which == "core":
        return a[a[:, 4] > 0.5, :3], link
    return a[:, :3], link
