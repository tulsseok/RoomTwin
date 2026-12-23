"""The runner stage "supervise" (between seed and author; required=False), under $LR_SUPERVISOR=1 only (below "B2").

One VLM observer call on the seed room:
  1. frame set F = the review's 6 evenly spaced capture frames (acceptance.py --frames 6, same selection rule) + code-picked
     frames (greedy, at most EXTRA_MAX) until every object visible in some frame is visible in F; visibility =
     seed_edit/ask.py view_scores >= VIS_FRAC of the object's scan box on the frame's depth (0 calls). Objects no frame
     shows are listed (kind "unverified", owner none) and not judged.
  2. the review renderer: room_ops/rendering/room_render/render_vs_capture (EEVEE, res-div 2) of the seed room at F;
  3. ONE vision call (agent/tools/_vlm.vision, the review's own channel and $LR_CRITIC_TIMEOUT) with supervise/prompt.py;
  4. issues -> ledger rows (source supervisor) -> route.route owner + op -> orchestrate.run (guard with F and the
     visibility; rows go to the next run's owner input, 0 calls).
It replaces (switch on, in the owners' files) the generation completeness judge and the author self critic. It adds 1 call;
it never sets geometry.

Second mode, standalone only (section "objqc mode" at the end of this file): one call PER FRAME
on a photo | render pair with a code-made table of the items in view, a code check of the rows and a per-item table.
It is not a runner stage and has no switch: `python -m litereality_agent.pipeline.supervise.review objqc ...`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

from litereality_agent.pipeline.result import StageResult, StageStatus
from litereality_agent.pipeline.supervise import ledger as L

BASE_FRAMES = 6   # = realism_authoring/acceptance.py "--frames", "6" (the review's own frame count)
EXTRA_MAX = 6     # code-picked frames on top of the 6, so every layout object unseen in those 6 is covered
RENDER_MODULE = "litereality_agent.room_ops.rendering.room_render.render_vs_capture"


def select_frames(all_idx: list[int], n: int) -> list[int]:
    """N evenly spaced frames. # copied from room_ops/rendering/room_render/render_room_cameras.py (int branch;
    that module runs inside Blender)."""
    if n >= len(all_idx) or n <= 0:
        return list(all_idx)
    if n == 1:
        return [all_idx[0]]
    step = (len(all_idx) - 1) / (n - 1)
    return [all_idx[int(round(k * step))] for k in range(n)]


def load_views(capture_dir):
    """(frame ids, {"K", "E", "depth"}) of the capture copy. # copied from seed_edit/author_guard.py
    (frames_in_view: surfaces.cam_depth / masked_depth), loaded once for every object."""
    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S

    scan = Scan(str(capture_dir))
    ids = scan.indices()
    if not ids:
        return [], {"K": [], "E": [], "depth": []}
    h, w = S.masked_depth(scan, ids[0]).shape
    K, E, D = [], [], []
    for f in ids:
        Kd, Ex = S.cam_depth(scan, f, h, w)
        K.append(Kd)
        E.append(Ex)
        D.append(S.masked_depth(scan, f))
    return [int(i) for i in ids], {"K": K, "E": E, "depth": D}


def object_boxes(scene_data_dir) -> dict[str, dict]:
    """Z-up {center, size, yaw} of every objects.pkl entry (seed_edit/write.zup_box = the layout adapter's frame)."""
    import pickle

    from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W

    out = {}
    for e in pickle.load(open(Path(scene_data_dir) / "objects.pkl", "rb")):
        if isinstance(e, dict) and e.get("object_type"):
            b = W.zup_box(e)
            out[e["object_type"]] = {k: b[k] for k in ("center", "size", "yaw")}
    return out


def visibility(boxes: dict[str, dict], ids: list[int], views: dict) -> dict[str, dict[int, float]]:
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask

    return {name: {int(f): v for f, v in ask.view_scores(box, ids, views).items()} for name, box in boxes.items()}


def frame_set(vis: dict[str, dict[int, float]], ids: list[int]) -> dict:
    base = select_frames(ids, BASE_FRAMES)
    F = list(base)
    seen = lambda o: any(f in vis[o] for f in F)   # noqa: E731 (view_scores keeps frames >= VIS_FRAC only)
    never = sorted(o for o, v in vis.items() if not v)
    extra = []
    while len(extra) < EXTRA_MAX:
        uncovered = [o for o in vis if vis[o] and not seen(o)]
        if not uncovered:
            break
        gain = {f: sum(f in vis[o] for o in uncovered) for f in ids if f not in F}
        best = max(gain.items(), key=lambda kv: (kv[1], -kv[0]))
        if best[1] == 0:
            break
        F.append(best[0])
        extra.append(best[0])
    return {"F": sorted(F), "base": base, "extra": extra, "never_visible": never,
            "uncovered_after_cap": sorted(o for o in vis if vis[o] and not seen(o))}




def _seed_sha(context) -> str | None:
    p = Path(context.seed_room) / "Room.py"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def complete(context) -> bool:
    """A B2 pass FINISHED for the current seed room (judged, or recorded as not judged: render / channel failure). A
    finished pass is never redone on resume: rerunning it would invalidate a finished author session (runner.py
    invalidates every later stage of a stage that runs again)."""
    rows = [b for b in L.boundaries(context.scene_dir) if b.get("boundary") == "B2"]
    return bool(rows) and rows[-1].get("finished") is True and rows[-1].get("seed_room_sha256") == _seed_sha(context)


def _seed_options(context) -> dict:
    try:
        state = json.loads(context.state_path.read_text())
        return dict(state["stages"]["seed"].get("input_options") or {})
    except (OSError, ValueError, KeyError):
        return {}


def judge_issues(review: dict) -> list:
    """The judge's issues with `scope` kept when it is one of route.SCOPES, else "unrated" (the router gives a
    rebuild only to object / part remarks, route.py "impact, not count"). Channel rows (kind set) pass unchanged."""
    from litereality_agent.pipeline.supervise import route as R

    out = []
    for i in review.get("issues") or []:
        if isinstance(i, dict) and "kind" not in i:
            i = dict(i, scope=i.get("scope") if i.get("scope") in R.SCOPES else R.UNRATED)
        out.append(i)
    return out


def _part(root, name: str, t0: float) -> float:
    L.record_time(root, name, time.monotonic() - t0, "completed", kind="part")
    return time.monotonic()


def run(context, options: dict, *, vision=None, render=None, call=None) -> StageResult:
    """vision / render / call = test stubs (0 calls); None = the pipeline's own."""
    from litereality_agent.pipeline.supervise import orchestrate, prompt
    from litereality_agent.pipeline.supervise.observe import scene_data, seed_layout

    root, scan = Path(context.scene_dir), context.scan
    out = root / "supervise" / "B2"
    # numbered from the ledger's own records (ledger.next_attempt), never below an existing folder
    folders = [int(p.name[8:]) + 1 for p in out.glob("attempt-*") if p.name[8:].isdigit()] if out.is_dir() else []
    n = max([L.next_attempt(root, "B2")] + folders)
    att = out / f"attempt-{n:02d}"
    att.mkdir(parents=True, exist_ok=True)
    row = {"boundary": "B2", "stage": "supervise", "attempt": att.name, "calls": 0}
    t0 = time.monotonic()
    try:
        ids, views = load_views(context.capture_dir)
        vis = visibility(object_boxes(scene_data(root, scan)), ids, views)
        fs = frame_set(vis, ids)
        row["frames"] = fs
        (att / "visibility.json").write_text(json.dumps(vis))
        t0 = _part(root, "supervise:B2 frames+visibility", t0)

        cmp = att / "compare"
        if render is None:
            from litereality_agent.pipeline.support import run_module
            rc, log = run_module(context, RENDER_MODULE,
                                 ["--scan", context.capture_dir, "--room", context.seed_room, "--out", cmp,
                                  "--frames", ",".join(str(f) for f in fs["F"])], log_name="supervise_render")
        else:
            rc, log = render(context, cmp, fs["F"])
        pairs = sorted((cmp / "pairs").glob("pair_*.png"))
        if rc or len(pairs) < 3:   # = acceptance.py's own minimum
            raise RuntimeError(f"B2 needs at least three capture pairs (rc {rc}, {len(pairs)} pairs): {log}")
        t0 = _part(root, "supervise:B2 render", t0)

        layout = json.loads(seed_layout(root).read_text())
        text = prompt.build(layout["objects"], L.read(root).get("facts", {}))
        (att / "prompt.txt").write_text(text)
        labels = [f"capture frame {int(p.stem.rsplit('_', 1)[-1])}" if p.stem.rsplit("_", 1)[-1].isdigit() else ""
                  for p in pairs]
        if vision is None:
            from litereality_agent.agent.tools._vlm import vision as vision_call

            def vision(images, txt, labels):
                return asyncio.run(vision_call(images, txt, json_mode=True, labels=labels))
        row["calls"] = 1
        try:
            review = vision([str(p) for p in pairs], text, labels)
        except Exception as exc:   # channel failure: one ledger row, author still runs (stage not required)
            review = {"issues": [{"kind": "channel", "object_ids": [], "type": None, "frames": [],
                                  "defect": f"{type(exc).__name__}: {exc}"}]}
            row["channel_error"] = review["issues"][0]["defect"]
        (att / "visual_review.json").write_text(json.dumps(review, indent=2))
        t0 = _part(root, "supervise:B2 call", t0)

        classes = L.run_classes(root)
        never = [{"kind": "unverified", "object_ids": fs["never_visible"], "type": None, "frames": [],
                  "defect": "no capture frame shows this object's scan box (code visibility)"}] if fs["never_visible"] else []
        rows = L.rows_from_review(dict(review, issues=judge_issues(review) + never), boundary="B2",
                                  source="supervisor", round_name=att.name, classes=classes, extra_keys=("scope",))
        with L.update(root, scan) as led:
            L.add_rows(led, rows)
        row["issue_rows"] = len(rows)
        # no re-entry and no seed re-export: the routing pass carries the rows to the next run's owner input (0 calls).
        summary = orchestrate.run(context, fs["F"], vis)
        (att / "orchestrate.json").write_text(json.dumps(L._jsonable(summary), indent=1))
        from litereality_agent.pipeline.supervise.observe import carried_report
        carried_report(root, "supervise (B2)", summary)
        row["left_for_author"] = [a["id"] for a in summary["left_for_owner"]]
        row["carried"] = [a["id"] for a in summary["carried"]]
        row["missing_entries"] = {k: v["missing"] for k, v in summary["entries"].items() if v["missing"]}
        t0 = _part(root, "supervise:B2 routing", t0)
        row["seed_room_sha256"] = _seed_sha(context)
        row["complete"] = "channel_error" not in row
        row["finished"] = True
        L.record_boundary(root, row)
        # judged -> COMPLETED; channel failure -> SKIPPED (ok for the runner, error kept): the pass finished, nothing to
        # redo on resume; the ledger holds the channel row (owner none).
        status = StageStatus.COMPLETED if row["complete"] else StageStatus.SKIPPED
        return StageResult("supervise", status, artifacts={"b2": str(att)}, error=row.get("channel_error"),
                           warnings=[row["channel_error"]] if "channel_error" in row else [],
                           details={"rows": row.get("issue_rows", 0)})
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        row.update(complete=False, finished=True, error=err, seed_room_sha256=_seed_sha(context))
        L.record_boundary(root, row)
        # render / frame / routing failure = the pass finished without a judgement (SKIPPED, not redone on resume).
        return StageResult("supervise", StageStatus.SKIPPED, artifacts={"b2": str(att)}, error=err, warnings=[err])


# ══ objqc mode ══════════════════════════════════════════════════════════════════════════════
# The per-object QC (stage 4) / scene QC (stage 5). NOT wired into the runner
# and behind no switch: it runs only through `python -m litereality_agent.pipeline.supervise.review objqc ...` (or
# objqc() below) on a FINISHED run + a chosen room, and writes only under --out.
#   1. frame set (qc_frame_set): main poses + spread frames, QC_FRAMES[0]..QC_FRAMES[1] frames, every listed item in
#      >= QC_SEEN of them where the capture allows.
#   2. per frame qc_calls vision calls (the B2 channel, agent/tools/_vlm.vision), each on the pair image PHOTO | RENDER at
#      the same pose (render_vs_capture --photo-left, res-div QC_RES_DIV) + supervise/prompt.py build_frame with the
#      code-made tables of exactly the items in view (qc_frame_table); QC_CONCURRENCY calls at a time.
#   3. code check (qc_check): every listed id has a complete row, else ONE re-ask for the missing rows only; ids that were
#      not listed are dropped and counted. No "all reviewed" flag is read.
#   4. qc_aggregate: per item and factor the counts over frames and the final verdict by QC_RULE; every final major gets
#      a cause-owner guess + the existing router's owner (route.qc_route). Items no QC frame shows = a code row.
# The model never sets geometry: its rows are verdict words; boxes, visibility and image cells come from code.
# Further rules (same owner functions, no second path):
#   severity   verdict words ok / minor / major / cannot_see (prompt.VERDICTS); only a final major is a fix-request
#              candidate (table `major`), a final minor is listed (table `minor`). Still report only: nothing is routed.
#   attribution every listed item with a box (objects, openings) gets a number and its projected box outline, drawn by
#              code on BOTH halves of a COPY of the pair (qc_box_outline -> qc_outline_pair; thin line, no fill, the pair
#              in compare/pairs stays as rendered); the tables name the number, the 3x3 `where` word stays as a second hint.
#   people     people are not part of the room, so the person pixels of the frame
#              (<capture>/QC_PERSON_DIR/frame_NNNNN.png, written with the scan copy by the person-mask step) are painted
#              QC_PERSON_GREY on the PHOTO half of that copy only (qc_outline_pair); no file -> nothing painted. The prompt
#              says what the grey means (prompt.py rules). compare/pairs and every figure keep the photo as taken.
#   reasons    `fix` = one phrase per factor marked minor / major; a row that uses one phrase for two factors goes to
#              the one re-ask (qc_check reason_reused) and is kept and listed if it still does.
#   row cap    <= QC_ROWS_PER_CALL object rows per call: a frame with more is split into several calls on the same pair
#              (qc_calls; background rows and the two lists with the first call).
QC_FRAMES = (15, 20)
QC_SEEN = 2  # every listed item in >= 2 QC frames where possible
QC_COVER_WIDE = 0.5         # (arbitrary, < 1) qc_cover tie-break weight: among minimum covers prefer frames seeing more floor
QC_OBJ_PER_MAIN, QC_MAIN_MAX = 6, 8  # key cameras: K = min(8, ceil(n_objects / 6))
QC_CELL, QC_Z_LO, QC_Z_HI, QC_DILATE = 0.10, 0.10, 0.10, 1  # floor cell grid
QC_BG_FRAC = 0.03  # (arbitrary) a floor / ceiling / wall is "in view" when >= 3 % of the frame's pixels lie on it
QC_BG_TOL = 0.10            # m, = seed_edit/ask.py VIS_TOL_M
QC_RES_DIV = 1              # render at the capture's own resolution
QC_CONCURRENCY = 5
QC_ROWS_PER_CALL = 10       # (arbitrary) object rows per call; measured: seconds = 42 + 12.4 x rows, longest call
#                             495 s at 17 rows. Its effect on accuracy is not measured.
QC_MARK_LINE = 1 / 480      # (arbitrary) outline width as a share of a half's height (4 px on a 1920 px high half)
QC_MARK_TEXT = 1 / 36       # (arbitrary) height of the outline numbers as a share of a half's height
QC_MARK_COLOURS = ((255, 64, 64), (60, 220, 60), (80, 150, 255), (255, 210, 0), (255, 0, 255), (0, 225, 225),
                   (255, 130, 0), (170, 110, 255), (150, 255, 0), (255, 150, 190))   # per number, same on both halves
QC_PERSON_DIR = "person_mask"          # <capture>/person_mask/frame_NNNNN.png (bool, photo resolution, capture orientation)
QC_PERSON_GREY = (128, 128, 128)       # (arbitrary) flat fill of person pixels on the photo half of the model-input copy
QC_RULE = ("per item and factor over the QC frames that list the item (rule (a) of v1, applied to the severity words): a "
           "frame names a difference when it says minor or major. final = major when >= 2 frames say major, or when the "
           "one frame that judged it says major (1 of 1; cannot_see frames do not count); else minor when >= 2 frames name "
           "a difference, or the one frame that judged it does; disputed = exactly 1 frame names a difference and >= 1 "
           "says ok; ok = no difference and >= 1 ok; cannot_see = no frame judged it. Only a final major is a fix-request "
           "candidate; a final minor is listed. Every (item, factor) with a difference frame and an ok frame, or with a "
           "major frame that did not become a final major, is also listed under `disputed`. First choice, arbitrary, "
           "not tuned on any result.")
SHELL_CATEGORIES = ("wall", "floor", "ceiling")
OPENING_CATEGORIES = ("door", "window", "opening")
NOT_VISIBLE = "not visible in any QC frame"
QC_EXPOSURE_FACTORS = ("colour_material",)   # verdicts that a blown-out or far too dark render cannot carry (qc_exposure)


def qc_room(room) -> tuple[Path, Path]:
    """(room dir holding Room.py, its materialised assets dir) from a room dir or a .../room_preview/Room.glb path. The pair
    renderer builds the scene from Room.py + the sibling room_preview/ (render_vs_capture._resolve_assets), as B2 does."""
    p = Path(room)
    if p.is_file():
        p = p.parent.parent / "room"
    prev = p.parent / "room_preview"
    for need in (p / "Room.py", prev / "room_layout.json", prev / "manifest.json"):
        if not need.is_file():
            raise FileNotFoundError(f"objqc room: missing {need}")
    return p, prev


def qc_items(shell: dict, layout_objects: list[dict]) -> dict:
    """The rows the QC can list, from the chosen room's own files: {"objects", "openings", "walls", "floor", "ceiling",
    "skipped"}. Object rows = every room_layout.json object that is not shell (wall / floor / ceiling) and not an opening;
    box = its SHELL row (center, size, yaw) when it has one, else the layout's axis-aligned bbox (author-made objects);
    `on` = the layout's own rests_on / attached_to when set, else the support parent of layout/graph.py build_graph (SHELL
    boxes; the seed layout carries no relation). Background rows = floor, ceiling, each SHELL wall, each opening."""
    import math

    from litereality_agent.pipeline.scene_init.layout.graph import build_graph
    from litereality_agent.pipeline.scene_init.layout.shell import opening_span, wall_frame

    sobj, walls, sopen = shell.get("objects") or {}, shell.get("walls") or {}, shell.get("openings") or {}
    fz = float(shell["floor_z"])
    graph = build_graph(shell)
    out = {"objects": {}, "openings": {}, "walls": {w: {"category": "wall"} for w in walls},
           "floor": {"id": "Floor0", "in_layout": False}, "ceiling": {"id": "Ceiling0", "in_layout": False}, "skipped": []}
    for name, op in sopen.items():
        if op.get("wall") not in walls:
            out["skipped"].append({"id": name, "why": f"opening on unknown wall {op.get('wall')!r}"})
            continue
        start, along, _normal, _length = wall_frame(walls[op["wall"]])
        t0, t1 = opening_span(op)
        c = start + along * (t0 + t1) / 2.0
        h, sill = float(op.get("height", 0.0)), float(op.get("sill", 0.0))
        out["openings"][name] = {"category": str(op.get("type") or "opening"), "wall": op["wall"], "box_source": "shell",
                                 "box": {"center": [float(c[0]), float(c[1]), fz + sill + h / 2.0],
                                         "size": [float(t1 - t0), QC_BG_TOL, h],
                                         "yaw": math.degrees(math.atan2(float(along[1]), float(along[0])))}}
    for o in layout_objects:
        i, cat = o["id"], str(o.get("category") or "")
        aabb = {"center": [float(v) for v in o["center"]], "size": [float(v) for v in o["size"]], "yaw": 0.0}
        if cat in ("floor", "ceiling"):
            if out[cat]["in_layout"]:
                out["skipped"].append({"id": i, "why": f"second {cat} object (the first is the {cat} row)"})
            else:
                out[cat] = {"id": i, "in_layout": True}
        elif cat == "wall":
            if i not in walls:
                out["skipped"].append({"id": i, "why": "layout wall without a SHELL wall row"})
        elif cat in OPENING_CATEGORIES or i in sopen:
            out["openings"].setdefault(i, {"category": cat, "wall": o.get("attached_to"), "box": aabb,
                                           "box_source": "layout"})
        else:
            on = o.get("rests_on") or o.get("attached_to")
            src = "layout" if on else None
            if not on and i in sobj:
                on = graph.support_parent(i)
                src = "graph" if on else None
            box = ({k: sobj[i][k] for k in ("center", "size", "yaw")} if i in sobj else aabb)
            out["objects"][i] = {"category": cat, "box": box, "box_source": "shell" if i in sobj else "layout",
                                 "on": on, "on_source": src}
    return out


def qc_depth_pass(shell: dict, floor_id: str, ceiling_id: str, ids: list[int], views: dict,
                  cells9: bool = False, cell_xyz: dict | None = None) -> tuple[dict, dict]:
    """Per frame, from its depth points in world space: (cells) the room floor cells they fall in = the coverage unit,
    and (bg) {surface id: {"frac", "u", "v"}} = the share of the frame's pixels lying on the floor / the ceiling / each
    SHELL wall (within QC_BG_TOL) and their mean image position (0..1), kept when frac >= QC_BG_FRAC.
    # (floor_grid: CELL grid over the floor polygon + 0.5 m, room dilated by DILATE, points
    # between floor - Z_LO and ceiling - Z_HI); the per-surface share is added here (same unprojection).
    cells9 (stage 5) = each kept surface row also gets "cells9" {"<col><row>": share of that 3 x 3 cell's
    pixels on the surface} in the CAPTURE orientation (col, row 0..2); False = the output is unchanged.
    cell_xyz (stage 5 instance split) = a dict filled with {frame: {"<col><row>": [x, y, z]}} = the median
    world point of that 3 x 3 cell's pixels that lie on NO shell surface (not within QC_BG_TOL of the floor, the ceiling or a
    wall) when >= SC_CELL_MIN_PTS such pixels; None = nothing extra is computed (stage 4 unchanged)."""
    import numpy as np
    from matplotlib.path import Path as MP
    from scipy import ndimage

    from litereality_agent.pipeline.scene_init.layout.shell import wall_frame

    fz, cz = float(shell["floor_z"]), float(shell["ceiling_z"])
    fv = np.array(shell["floor"]["verts"], float)
    lo, hi = fv[:, :2].min(0) - 0.5, fv[:, :2].max(0) + 0.5
    nx, ny = (np.ceil((hi - lo) / QC_CELL)).astype(int)
    gx, gy = lo[0] + (np.arange(nx) + 0.5) * QC_CELL, lo[1] + (np.arange(ny) + 0.5) * QC_CELL
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    C = np.stack([X.ravel(), Y.ravel()], 1)
    room = np.zeros(C.shape[0], bool)
    for face in shell["floor"]["faces"]:
        room |= MP(fv[list(face)][:, :2]).contains_points(C)
    room_d = ndimage.binary_dilation(room.reshape(nx, ny), iterations=QC_DILATE).ravel()
    frames = {w: wall_frame(v) for w, v in (shell.get("walls") or {}).items()}
    cells, bg = {}, {}
    for j, f in enumerate(ids):
        d = np.asarray(views["depth"][j], np.float64) / 1000.0
        h, w = d.shape
        v, u = np.nonzero(d > 0)
        z = d[v, u]
        K = np.asarray(views["K"][j], float)
        Pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)], 1)
        Pw = (np.linalg.inv(np.asarray(views["E"][j], float)) @ Pc.T).T
        k = (Pw[:, 2] >= fz - QC_Z_LO) & (Pw[:, 2] <= cz - QC_Z_HI)
        ij = np.floor((Pw[k, :2] - lo) / QC_CELL).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
        lin = np.unique(ij[ok, 0] * ny + ij[ok, 1])
        cells[int(f)] = set(int(x) for x in lin[room_d[lin]])
        row = {}

        def put(name, m):
            frac = float(m.sum()) / float(h * w)
            if frac >= QC_BG_FRAC:
                row[name] = {"frac": round(frac, 3), "u": float((u[m].mean() + 0.5) / w), "v": float((v[m].mean() + 0.5) / h),
                             "rect": [float(u[m].min() / w), float(v[m].min() / h),
                                      float((u[m].max() + 1) / w), float((v[m].max() + 1) / h)]}
                if cells9:
                    ci, rj = np.minimum(2, u[m] * 3 // w).astype(int), np.minimum(2, v[m] * 3 // h).astype(int)
                    row[name]["cells9"] = {f"{c}{r}": round(float(((ci == c) & (rj == r)).sum()) / (h * w / 9.0), 3)
                                           for c in range(3) for r in range(3) if ((ci == c) & (rj == r)).any()}

        put(floor_id, np.abs(Pw[:, 2] - fz) <= QC_BG_TOL)
        put(ceiling_id, np.abs(Pw[:, 2] - cz) <= QC_BG_TOL)
        mid = (Pw[:, 2] > fz + QC_BG_TOL) & (Pw[:, 2] < cz - QC_BG_TOL)
        for name, (start, along, normal, length) in frames.items():
            r = Pw[:, :2] - start
            t = r @ along
            put(name, mid & (np.abs(r @ normal) <= QC_BG_TOL) & (t >= -QC_BG_TOL) & (t <= length + QC_BG_TOL))
        bg[int(f)] = row
        if cell_xyz is not None:   # where the non-shell things of each cell are (median point)
            thing = mid.copy()
            for name, (start, along, normal, length) in frames.items():
                r = Pw[:, :2] - start
                t = r @ along
                thing &= ~((np.abs(r @ normal) <= QC_BG_TOL) & (t >= -QC_BG_TOL) & (t <= length + QC_BG_TOL))
            ci, rj = np.minimum(2, u * 3 // w).astype(int), np.minimum(2, v * 3 // h).astype(int)
            cell_xyz[int(f)] = {}
            for c in range(3):
                for r_ in range(3):
                    m_ = thing & (ci == c) & (rj == r_)
                    if int(m_.sum()) >= SC_CELL_MIN_PTS:   # median point + the p10..p90 xy box of the cell's things
                        q = Pw[m_, :3]
                        cell_xyz[int(f)][f"{c}{r_}"] = [round(float(x), 3) for x in np.median(q, 0)] + \
                            [round(float(x), 3) for x in (*np.percentile(q[:, :2], 10, 0), *np.percentile(q[:, :2], 90, 0))]
    return cells, bg


def qc_look(views: dict, ids: list[int]) -> dict:
    """frame -> unit view direction in world space (cam_pose)."""
    import numpy as np

    return {int(f): np.asarray(views["E"][j], float)[:3, :3].T @ np.array([0.0, 0.0, 1.0]) for j, f in enumerate(ids)}


def qc_cover(vis: dict[str, dict[int, float]], ids: list[int], cells: dict[int, set], hi: int) -> list[int]:
    """The fewest frames that show every item some capture frame shows (each live item in >= 1 of them): exact minimum set
    cover (0/1 program, scipy milp / HiGHS); among the minimum covers the one whose frames see the most floor cells (cost
    of a frame = 1 - QC_COVER_WIDE x its share of the widest frame's cells / number of frames: the bonus summed over all
    frames stays < 1, so it never buys a larger cover). A cover larger than `hi` (or a solver failure) -> the greedy cover
    (most items not yet shown, ties -> more floor cells, lower id) cut at `hi`; qc_frame_set lists what is left short.
    Measured on stored rooms: the minimum cover is 18 / 17 frames, the greedy one 22 / 18, and with the 8 main poses fixed
    first 22 / 21 (above the cap of 20)."""
    import numpy as np

    live = [o for o in sorted(vis) if vis[o]]
    if not live:
        return []
    order = sorted(int(f) for f in ids)
    wide = max((len(cells.get(f, ())) for f in order), default=0) or 1
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp

        A = np.array([[1.0 if f in vis[o] else 0.0 for f in order] for o in live])
        cost = np.array([1.0 - QC_COVER_WIDE * len(cells.get(f, ())) / wide / len(order) for f in order])
        r = milp(cost, constraints=LinearConstraint(A, 1, np.inf), bounds=Bounds(0, 1), integrality=np.ones(len(order)))
        pick = [f for f, x in zip(order, r.x) if x > 0.5] if r.success else []
        if pick and len(pick) <= hi and all(any(f in vis[o] for f in pick) for o in live):
            return pick
    except Exception:   # no solver / solver error -> the greedy cover below (recorded by qc_frame_set as kind "cover")
        pass
    F: list[int] = []
    while len(F) < hi:
        un = [o for o in live if not any(f in vis[o] for f in F)]
        gain = {f: sum(f in vis[o] for o in un) for f in order if f not in F}
        best = max(gain, key=lambda f: (gain[f], len(cells.get(f, ())), -f), default=None)
        if best is None or gain[best] == 0:
            break
        F.append(best)
    return F


def qc_frame_set(vis: dict[str, dict[int, float]], ids: list[int], cells: dict[int, set], look: dict,
                 n_objects: int, lo: int = QC_FRAMES[0], hi: int = QC_FRAMES[1], seen: int = QC_SEEN,
                 cover: bool = False, first: list[int] | None = None) -> dict:
    """The QC frames. vis = {item id: {frame: score}} over ALL capture frames (objects, openings and background surfaces).
      main   = K = min(QC_MAIN_MAX, ceil(n_objects / QC_OBJ_PER_MAIN)) main poses, each the frame adding the most
               not-yet-seen floor cells (ties -> lower frame id). (key_cameras)
      spread = frames added until every item is in min(seen, frames that show it) picked frames, each the frame showing the
               most items no picked frame shows yet, then the most still-needed items (ties -> more new floor cells, then
               the larger smallest angle to the picked view directions = spread viewpoints, not pose-near duplicates, then
               lower id). (spread_frames), with "item sightings" in place of "region cells"
      fill   = frames added up to `lo`, each adding the most new floor cells (same ties).
    At most `hi` frames; what the cap leaves short is listed (never dropped silently).
      cover  (True only for the author acceptance review, via room_frame_set) = FIRST
               the qc_cover frames (every item some capture frame shows is in >= 1 picked frame within `hi`), THEN the
               main / spread / fill steps above on what is left of the cap. False (stage 4 objqc) = unchanged.
      first  (stage 4 objqc with a stage-1 list, stage1_evidence) = the stage-1 list's own QC frames
               (the frames whose photo the stage-1 list question listed, chosen by this same rule on the detector boxes) are
               taken FIRST (kind "stage1_list", no main step); then frames are added only for items no picked frame shows yet
               (kind "cover_unseen", at most EXTRA_MAX beyond the cap), then the spread / fill steps on what is left of the cap."""
    import math

    import numpy as np

    live = [o for o in sorted(vis) if vis[o]]
    never = sorted(o for o in vis if not vis[o])
    covered: set = set()
    F: list[int] = []

    def angle(f):
        return min((float(np.degrees(np.arccos(np.clip(float(look[f] @ look[g]), -1.0, 1.0)))) for g in F), default=180.0)

    def take(f, kind, gain):
        F.append(f)
        picked.append({"frame": int(f), "kind": kind, "gain": int(gain), "new_cells": len(cells[f] - covered)})
        covered.update(cells[f])

    picked: list[dict] = []
    if cover:  # every visible item first
        for f in qc_cover(vis, ids, cells, hi):
            take(f, "cover", sum(f in vis[o] for o in live))
    s1 = [int(f) for f in (first or []) if int(f) in set(ids)]
    for f in sorted(set(s1)):  # the stage-1 list's frames (the photo lists the later stages read)
        take(f, "stage1_list", sum(f in vis[o] for o in live))
    while s1 and len(F) < max(hi, len(s1)) + EXTRA_MAX:   # every visible item in >= 1 picked frame (at most EXTRA_MAX more)
        unseen = {o for o in live if not any(f in vis[o] for f in F)}
        gain = {f: sum(f in vis[o] for o in unseen) for f in ids if f not in F}
        best = max(gain, key=lambda f: (gain[f], len(cells[f] - covered), -f), default=None)
        if best is None or gain[best] == 0:
            break
        take(best, "cover_unseen", gain[best])
    for _ in range(max(1, min(QC_MAIN_MAX, math.ceil(n_objects / QC_OBJ_PER_MAIN))) if n_objects and not s1 else 0):
        rest = [f for f in ids if f not in F]
        best = max(rest, key=lambda f: (len(cells[f] - covered), -f), default=None)
        if best is None or not cells[best] - covered or len(F) >= hi:
            break
        take(best, "main", len(cells[best] - covered))
    short = lambda: {o: min(seen, len(vis[o])) - sum(f in vis[o] for f in F) for o in live}   # noqa: E731
    while len(F) < hi:
        need = {o for o, n in short().items() if n > 0}
        unseen = {o for o in need if not any(f in vis[o] for f in F)}  # first sighting before second
        gain = {f: sum(f in vis[o] for o in need) for f in ids if f not in F}
        best = max(gain, key=lambda f: (sum(f in vis[o] for o in unseen), gain[f], len(cells[f] - covered), angle(f), -f),
                   default=None)
        if best is None or gain[best] == 0:
            break
        take(best, "spread", gain[best])
    while len(F) < min(lo, hi):
        rest = [f for f in ids if f not in F]
        best = max(rest, key=lambda f: (len(cells[f] - covered), angle(f), -f), default=None)
        if best is None:
            break
        take(best, "fill", len(cells[best] - covered))
    left = short()
    every = set().union(*cells.values()) if cells else set()
    return {"F": sorted(F), "picked": picked, "main": [p["frame"] for p in picked if p["kind"] == "main"],
            "never_visible": never,
            "short_after_cap": {o: n for o, n in left.items() if n > 0},
            "seen_in": {o: sum(f in vis[o] for f in F) for o in live},
            "floor_cells": {"seen_by_F": len(covered), "seen_by_all_frames": len(every)}}


def room_frame_set(room_dir, assets, capture, cover: bool = False, first: list[int] | None = None,
                   seen: dict | None = None) -> dict:
    """The QC frame set of a room (step 1 of objqc; objqc and the author acceptance review choose
    their frames by ONE rule): the room's own Room.py SHELL + room_layout.json rows (qc_items: seed boxes AND every object
    the author added, by its layout bbox), their visibility in every capture frame (visibility + the background shares of
    qc_depth_pass) and qc_frame_set over them. Returns {"shell", "layout", "items", "ids", "views", "cells", "bg", "boxes",
    "vis", "fs"}. cover = qc_frame_set's cover step (True = the acceptance review; objqc keeps False).
    realism_authoring/acceptance.review_frames reads it, so the
    acceptance review sees every object of the room under review (not frames chosen on the SEED objects only)."""
    from litereality_agent.pipeline.scene_init.layout.shell import read_room_py_shell

    room_dir, assets = Path(room_dir), Path(assets)
    shell = read_room_py_shell(room_dir / "Room.py")
    layout = json.loads((assets / "room_layout.json").read_text())
    items = qc_items(shell, layout["objects"])
    ids, views = load_views(capture)
    cells, bg = qc_depth_pass(shell, items["floor"]["id"], items["ceiling"]["id"], ids, views)
    boxes = {i: o["box"] for i, o in {**items["objects"], **items["openings"]}.items()}
    vis = visibility(boxes, ids, views)
    for f, row in bg.items():
        for i, r in row.items():
            vis.setdefault(i, {})[f] = r["frac"]
    for i in [items["floor"]["id"], items["ceiling"]["id"], *items["walls"]]:
        vis.setdefault(i, {})
    by_mask: dict[int, list] = {}
    for i, fl in sorted((seen or {}).items()):  # in view where its own stage-1 photo mask is (glass, thin)
        if i in boxes:
            for f in fl:
                if int(f) in set(ids) and int(f) not in vis.setdefault(i, {}):
                    vis[i][int(f)] = S1_MASK_SEEN
                    by_mask.setdefault(int(f), []).append(i)
    fs = qc_frame_set(vis, ids, cells, qc_look(views, ids), len(items["objects"]), cover=cover, first=first)
    return {"shell": shell, "layout": layout, "items": items, "ids": ids, "views": views, "cells": cells, "bg": bg,
            "boxes": boxes, "vis": vis, "fs": fs, "seen_by_stage1_mask": by_mask}


# ══ stage-1 evidence list ══════════════════════════════════════════════════════════════════════
# Stage 1 links every object with its frames, depth and masks; later stages compare each object with exactly those frames
# (find what is wrong -> fix -> check). The stage-1 list file (inventory_list.json, its "frame_refs" written by
# stage1/rgbd_scene/prep_inputs.py frame_refs) is read here ONCE and given to stage 4 (frames, the item's own photo mask
# beside its box outline, the frame's expected list, count rows) and stage 5 (mask contours + expected list per pose).
from litereality_agent.pipeline.scene_init.layout.stage1_list import (  # noqa: E402,F401  the reader
    S1_KIND_WORDS, S1_RULE, _s1_tag_of_phrase, s1_masks, stage1_evidence, stage1_list_path)

S1_MASK_SEEN = 1.0   # visibility score written for a frame where a built item is in view ONLY by its own stage-1 mask (not
#                      measured: the depth test fails on glass / thin items; marked in frames.json "seen_by_stage1_mask")
S1_COUNT_RULE = ("per QC frame that the stage-1 list asked and per LR-A build tag: photo = the larger of "
                 "(list = things the stage-1 list names in that photo with that tag) and (masks = distinct G-SAM instances "
                 "with a mask in that frame whose phrase names the tag (S1_KIND_WORDS) and whose detector box has that tag); "
                 "built = built ids counting for that tag (own build tag or a tag of one of its detector boxes) whose box is in view (stage-4 visibility). A count row = the same direction "
                 "(photo_more / built_more) in >= QC_SEEN frames. Owner: photo_more and one built id in view holds >= 2 of "
                 "the frame's photo things of the tag (2 instances or 2 listed things on its boxes), or holds one while it "
                 "does not count for the tag (taken into another kind) -> box / split of that id; other photo_more -> seed / add_object (existence request: tag word + frames, cell ''); built_more -> "
                 "box / remove_object, candidates = the tag's ids in view that no listed thing and no own mask of that frame "
                 "names. Reader: the back-route. Code reads no number from a model answer here.")


def s1_expected(ev: dict | None, f: int, numbers: dict | None = None, in_view: list | None = None) -> dict | None:
    """The expected list of frame f for a prompt: {"things": [{name, kind, n: [outline numbers]}], "counts": {tag: {"list",
    "masks"}}} from the stage-1 list (things: stage-1 QC frames only; counts: every frame with masks). None = no evidence."""
    if not ev:
        return None
    fr = (ev.get("frames") or {}).get(int(f)) or {}
    numbers = numbers or {}
    things = [{"name": t["name"], "kind": t["build_tag"] if t["build_tag"] in S1_KIND_WORDS else (t["kind"] or ""),
               "n": sorted(numbers[i] for i in t["ids"] if numbers.get(i)),
               "ids": [i if in_view is None or i in in_view else f"{i} (not in this view of the room)"
                       for i in t["ids"] if not numbers.get(i)]} for t in fr.get("things") or []]
    counts: dict = {}
    for t in fr.get("things") or []:
        if t["build_tag"] in S1_KIND_WORDS:
            counts.setdefault(t["build_tag"], {"list": 0, "masks": 0})["list"] += 1
    for k, r in (fr.get("instances") or {}).items():
        if r.get("tag") and r.get("tag") == r.get("box_tag"):
            counts.setdefault(r["tag"], {"list": 0, "masks": 0})["masks"] += 1
    if not things and not counts:
        return None
    return {"things": things, "counts": counts, "listed_by_stage1": bool(fr.get("things"))}


def s1_counts(ev: dict | None, in_view: dict[int, list], seen: int = QC_SEEN) -> list[dict]:
    """S1_COUNT_RULE. in_view = {frame: built ids whose box is in view}. -> count rows (the per-frame numbers inside)."""
    if not ev:
        return []
    tags = ev.get("tags") or {}
    asked = set(ev.get("qc_frames") or [])
    per: dict[tuple, list] = {}
    for f in sorted(in_view):
        if f not in asked:
            continue
        exp = s1_expected(ev, f) or {"counts": {}}
        fr = (ev.get("frames") or {}).get(int(f)) or {}
        for t in sorted(set(exp["counts"]) | {x for i in in_view[f] for x in tags.get(i) or [] if x in S1_KIND_WORDS}):
            if t not in S1_KIND_WORDS:
                continue
            c = exp["counts"].get(t) or {"list": 0, "masks": 0}
            photo = max(c["list"], c["masks"])
            b = [i for i in in_view[f] if t in (tags.get(i) or [])]
            if photo == len(b):
                continue
            d = "photo_more" if photo > len(b) else "built_more"
            row = {"frame": int(f), "photo": photo, "list": c["list"], "masks": c["masks"], "built": len(b), "built_ids": b,
                   "photo_things": [x["name"] for x in fr.get("things") or [] if x["build_tag"] == t]}
            if d == "photo_more":   # one built id holding >= 2 of the frame's photo things of the tag = a split candidate
                held = {}
                for k, r in (fr.get("instances") or {}).items():
                    if r.get("tag") == t and r.get("box_tag") == t:
                        for i in r["ids"]:
                            held.setdefault(i, set()).add(("mask", k))
                for x in fr.get("things") or []:
                    if x["build_tag"] == t and len(x["ids"]) == 1:
                        held.setdefault(x["ids"][0], set()).add(("list", x["name"]))
                # ... or a built id of ANOTHER tag that took a photo thing of this tag in (a fridge box merged into a cabinet)
                row["split"] = sorted(i for i, h in held.items() if i in in_view[f] and (
                    max(sum(1 for z in h if z[0] == "mask"), sum(1 for z in h if z[0] == "list")) >= 2
                    or t not in (tags.get(i) or [])))
            else:   # ids of the tag in view that no listed thing and no own mask of this frame names
                named = {i for x in fr.get("things") or [] for i in x["ids"]} | {
                    i for i in b if (((ev.get("ids") or {}).get(i) or {}).get("frames", {}).get(int(f)) or {}).get("masks")}
                row["unnamed"] = [i for i in b if i not in named]
            per.setdefault((t, d), []).append(row)
    out = []
    for (t, d), rows in sorted(per.items()):
        if len(rows) < seen:
            continue
        fs = [r["frame"] for r in rows]
        r0 = {"id": f"C-{t}-{d}", "rule": S1_COUNT_RULE, "tag": t, "direction": d, "frames": fs, "per_frame": rows,
              "text": "; ".join(f"f{r['frame']}: photo {r['photo']} {t} (list {r['list']}, masks {r['masks']}), built "
                                f"{r['built']}" for r in rows)}
        if d == "photo_more":
            split = sorted({i for r in rows for i in r.get("split") or []})
            if split:
                r0.update(owner="box", op="split", object_ids=split)
            else:
                r0.update(owner="seed", op="add_object", object_ids=[],
                          existence={"name": S1_KIND_WORDS[t][0], "seen": [{"frame": f, "where": ""} for f in fs]})
        else:
            r0.update(owner="box", op="remove_object", object_ids=sorted({i for r in rows for i in r.get("unnamed") or []}))
        out.append(r0)
    return out


def s1_count_rows(counts: list[dict]) -> list[dict]:
    """The per-frame rows of the count rows (s1_counts; only rows that passed its >= QC_SEEN rule) in the key set the
    back-route reads: {"frame", "category", "photo_count", "built_count", "built_ids"}."""
    return [{"frame": int(r["frame"]), "category": c["tag"], "photo_count": int(r["photo"]), "built_count": int(r["built"]),
             "built_ids": list(r["built_ids"])} for c in counts for r in c["per_frame"]]


def qc_upright(u: float, v: float, roll: int = 0) -> tuple[float, float]:
    """A normalised image position after the pair maker's upright rotation (`roll` degrees counter-clockwise,
    render_vs_capture._upright_roll + PIL rotate(expand=True))."""
    r = int(roll) % 360
    if r == 90:
        return v, 1.0 - u
    if r == 180:
        return 1.0 - u, 1.0 - v
    if r == 270:
        return 1.0 - v, u
    return u, v


def qc_rect_upright(rect, roll: int = 0) -> list[float] | None:
    """[u0, v0, u1, v1] (normalised, capture orientation) -> the same rectangle in the upright pair half."""
    if not rect:
        return None
    (a, b), (c, d) = qc_upright(rect[0], rect[1], roll), qc_upright(rect[2], rect[3], roll)
    return [round(min(a, c), 4), round(min(b, d), 4), round(max(a, c), 4), round(max(b, d), 4)]


def qc_box_rect(box: dict, K, E, D) -> list[float] | None:
    """Image rectangle [u0, v0, u1, v1] (normalised, clipped to the frame) of a box's 8 projected corners; None when no
    corner is in front of the camera or the rectangle misses the frame. Used for the result figure's crops only."""
    import numpy as np

    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask

    P = np.c_[ask.corners(box), np.ones(8)] @ np.asarray(E, float).T
    P = P[P[:, 2] > 0.05]
    if not len(P):
        return None
    h, w = D.shape
    u = (K[0][0] * P[:, 0] / P[:, 2] + K[0][2] + 0.5) / w
    v = (K[1][1] * P[:, 1] / P[:, 2] + K[1][2] + 0.5) / h
    r = [max(0.0, float(u.min())), max(0.0, float(v.min())), min(1.0, float(u.max())), min(1.0, float(v.max()))]
    return r if r[2] > r[0] and r[3] > r[1] else None


def qc_cell(u: float, v: float, roll: int = 0) -> str:
    """Coarse 3 x 3 cell name of a normalised image position, after the pair maker's upright rotation (`roll` degrees
    counter-clockwise, render_vs_capture._upright_roll + PIL rotate(expand=True))."""
    u, v = qc_upright(u, v, roll)
    col = ("left", "centre", "right")[min(2, max(0, int(u * 3)))]
    row = ("top", "middle", "bottom")[min(2, max(0, int(v * 3)))]
    return f"{col}-{row}"


def qc_box_uv(box: dict, K, E, D) -> tuple[float, float] | None:
    """Mean normalised image position of the box samples this frame really shows (seed_edit/ask.py samples + visible, the
    samples view_scores counts); None when it shows none."""
    import numpy as np

    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask

    X = ask.samples(box)
    E = np.asarray(E, float)
    zn = float((np.c_[ask.corners(box), np.ones(8)] @ E.T)[:, 2].min())
    m = ask.visible(X, K, E, D, z_near=zn)
    if not m.any():
        return None
    P = np.c_[X[m], np.ones(int(m.sum()))] @ E.T
    h, w = D.shape
    return (float(((K[0][0] * P[:, 0] / P[:, 2] + K[0][2]).mean() + 0.5) / w),
            float(((K[1][1] * P[:, 1] / P[:, 2] + K[1][2]).mean() + 0.5) / h))


def qc_frame_table(frame: int, items: dict, vis: dict, bg: dict, where: dict) -> dict:
    """The two code-made tables of one frame: {"objects": [{n, id, category, where, on}], "background": [{n, id, category,
    where}]} = exactly the items in view (vis has the frame). where = {item id: cell name} for this frame. n (objqc v2) =
    the item's number on the pair outlines: objects 1..N in table order, then the openings in view; floor, ceiling and
    walls have no box, so no outline and no number (None)."""
    objects = [{"n": k, "id": i, "category": items["objects"][i]["category"], "where": where[i], "on": items["objects"][i].get("on")}
               for k, i in enumerate((i for i in sorted(items["objects"]) if frame in vis.get(i, {})), 1)]
    back = []
    for key in ("floor", "ceiling"):
        i = items[key]["id"]
        if i in bg:
            back.append({"n": None, "id": i, "category": key, "where": where[i]})
    back += [{"n": None, "id": i, "category": "wall", "where": where[i]} for i in sorted(items["walls"]) if i in bg]
    n = len(objects)
    for i, o in sorted(items["openings"].items()):
        if frame in vis.get(i, {}):
            n += 1
            back.append({"n": n, "id": i, "category": f"{o['category']} in {o['wall']}" if o.get("wall") else o["category"],
                         "where": where[i]})
    return {"objects": objects, "background": back}


def qc_calls(objects: list[dict], background: list[dict], cap: int = QC_ROWS_PER_CALL) -> list[dict]:
    """The calls of ONE frame (objqc v2): at most `cap` object rows per call, the frame's object rows split evenly in table
    order over the fewest calls that hold them; the background rows and the two lists go with the first call, which is
    also told which objects the other calls judge (`others`). A frame without object rows keeps its one call."""
    k = max(1, -(-len(objects) // max(1, int(cap))))
    size = -(-len(objects) // k)
    parts = [objects[j * size:(j + 1) * size] for j in range(k)] if objects else [[]]
    return [{"call": j + 1, "objects": part, "background": list(background) if j == 0 else [],
             "others": [o for o in objects if o not in part] if j == 0 else [], "lists": j == 0}
            for j, part in enumerate(parts)]


def _qc_hull(points) -> list[tuple[float, float]]:
    """Convex hull of 2-D points (monotone chain), in order around the hull."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) < 3:
        return pts

    def half(seq):
        h: list[tuple[float, float]] = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h

    lo, up = half(pts), half(reversed(pts))
    return lo[:-1] + up[:-1]


def _qc_clip_unit(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """A convex polygon cut to the unit square (Sutherland-Hodgman); a cut vertex lies exactly on the bound."""
    for axis, bound, below in ((0, 0.0, False), (0, 1.0, True), (1, 0.0, False), (1, 1.0, True)):
        out = []
        for k, a in enumerate(poly):
            b = poly[(k + 1) % len(poly)]
            ina = a[axis] <= bound if below else a[axis] >= bound
            inb = b[axis] <= bound if below else b[axis] >= bound
            if ina:
                out.append(a)
            if ina != inb:
                t = (bound - a[axis]) / (b[axis] - a[axis])
                p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
                p[axis] = bound
                out.append((p[0], p[1]))
        poly = out
        if len(poly) < 3:
            return []
    return poly


def _qc_in_poly(poly: list[tuple[float, float]], p: tuple[float, float]) -> bool:
    """Point strictly inside a polygon (ray casting)."""
    x, y, hit = p[0], p[1], False
    for k, a in enumerate(poly):
        b = poly[(k + 1) % len(poly)]
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            hit = not hit
    return hit


def qc_box_outline(box: dict, K, E, D, near: float = 0.05) -> list[list[float]] | None:
    """The outline of a box in one frame (objqc v2 attribution): the convex hull of its projected corners = its silhouette,
    as a normalised image polygon in capture orientation, cut to the frame. The part of the box behind the camera is cut
    at `near` metres first (the same plane as qc_box_rect). None when nothing of the box is in front of the camera and
    inside the frame. Geometry only: K, E as in qc_box_rect, D gives the image size."""
    import numpy as np

    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask

    C = (np.c_[ask.corners(box), np.ones(8)] @ np.asarray(E, float).T)[:, :3]
    front = C[:, 2] > near
    pts = [C[a] for a in np.where(front)[0]]
    for a in np.where(front)[0]:            # a chord from a corner in front to one behind meets the near plane inside the box
        for b in np.where(~front)[0]:
            pts.append(C[a] + (near - C[a, 2]) / (C[b, 2] - C[a, 2]) * (C[b] - C[a]))
    if len(pts) < 3:
        return None
    P = np.asarray(pts, float)
    h, w = D.shape
    u = (K[0][0] * P[:, 0] / P[:, 2] + K[0][2] + 0.5) / w
    v = (K[1][1] * P[:, 1] / P[:, 2] + K[1][2] + 0.5) / h
    poly = _qc_clip_unit(_qc_hull(zip(u, v)))
    return [[round(x, 5), round(y, 5)] for x, y in poly] if len(poly) >= 3 else None


def qc_pair_halves(cmp, frame: int) -> dict | None:
    """Reader of the pair maker's layout record (render_vs_capture._make_pairs: `halves` in <cmp>/pairs/pair_NNNNN.json) =
    where the photo half and the render half lie in the pair image, {"photo": [x, y, w, h], "render": [x, y, w, h]} in
    pixels. None = no record beside the pair (a pair rendered before objqc v2): the outlines cannot be placed."""
    p = Path(cmp) / "pairs" / f"pair_{frame:05d}.json"
    h = json.loads(p.read_text()).get("halves") if p.is_file() else None
    return h if isinstance(h, dict) and {"photo", "render"} <= set(h) else None


def qc_outline_pair(src, dst, halves: dict, marks: list[dict], person=None, roll: int = 0, masks: list | None = None) -> int:
    """dst = a copy of the pair image `src` with one numbered outline per mark {"n", "poly"} (poly = qc_box_outline after
    the upright rotation, normalised to a half), drawn at the same place, in the same colour and with the same number on
    the photo half and on the render half (`halves` = qc_pair_halves). A thin unfilled line (QC_MARK_LINE of the half's
    height, dark edge for contrast) and the number OUTSIDE the outline, above its top corner (below its bottom corner when
    that place is taken or off the picture), so that the number never lies on the item itself - a mouse or a socket is
    smaller than the digits; an edge that is only the frame cut is not drawn. person = the frame's person mask
    (<capture>/QC_PERSON_DIR/frame_NNNNN.png, capture orientation; None or no file -> nothing painted): its pixels are
    filled QC_PERSON_GREY on the PHOTO half only, after the same un-roll as the pair maker (render_vs_capture._make_pairs
    `rotate(roll, expand=True)`) and resized to the half, before the outlines (outlines and numbers stay on top). Every
    other pixel stays the source's: nothing else is blurred, cropped, filled or hidden; the source pair is not touched.
    masks = [{"n", "files": [[mask png, [mask ids]]]}]: the item's own photo mask from the stage-1 list
    (capture orientation, un-rolled and resized as the person mask) drawn as a thin CONTOUR in the item's colour on the PHOTO
    half only (the pixels stay the photo's; only the contour line is drawn), under the box outlines. -> marks drawn."""
    from PIL import Image, ImageDraw

    from litereality_agent.room_ops.rendering.room_render.render_vs_capture import _font

    im = Image.open(src).convert("RGB")
    marks = [m for m in marks if m.get("poly") and m.get("n")]
    for side in ("photo", "render"):                 # each half is drawn on its own crop: nothing can spill over its border
        x0, y0, w, h = halves[side]
        half = im.crop((x0, y0, x0 + w, y0 + h))
        if side == "photo" and person is not None and Path(person).is_file():
            pm = Image.open(person).convert("L")
            pm = pm.rotate(roll, expand=True) if roll % 360 else pm
            pm = pm.resize((w, h), Image.NEAREST).point(lambda x: 255 if x else 0)
            half.paste(Image.new("RGB", (w, h), QC_PERSON_GREY), (0, 0), pm)
        if side == "photo":
            for mk in masks or []:  # the item's own stage-1 mask, as a contour
                qc_mask_contour(half, mk.get("files") or [], QC_MARK_COLOURS[(int(mk["n"]) - 1) % len(QC_MARK_COLOURS)],
                                roll, max(2, round(h * QC_MARK_LINE)))
        d = ImageDraw.Draw(half)
        lw, font = max(2, round(h * QC_MARK_LINE)), _font(max(12, round(h * QC_MARK_TEXT)))
        for under in (True, False):                  # every dark edge first, so that no edge covers another outline's colour
            for m in marks:
                colour = QC_MARK_COLOURS[(int(m["n"]) - 1) % len(QC_MARK_COLOURS)]
                poly = m["poly"]
                for k, a in enumerate(poly):
                    b = poly[(k + 1) % len(poly)]
                    if any(a[j] == b[j] and a[j] in (0.0, 1.0) for j in (0, 1)):
                        continue                     # this edge is the frame cut, not a side of the box
                    seg = [(a[0] * (w - 1), a[1] * (h - 1)), (b[0] * (w - 1), b[1] * (h - 1))]
                    d.line(seg, fill=(0, 0, 0) if under else colour, width=lw + 2 if under else lw)
        taken: list[tuple[float, float, float, float]] = []
        for m in marks:                              # the numbers: same place in both halves, no two on top of each other
            text = str(int(m["n"]))
            l, t, r, b = d.textbbox((0, 0), text, font=font, stroke_width=2)
            tw, th = r - l, b - t
            top = sorted(m["poly"], key=lambda p: (p[1], p[0]))            # above the corners, the highest first ...
            low = sorted(m["poly"], key=lambda p: (-p[1], p[0]))           # ... then below them, the lowest first
            cand = ([(u * (w - 1) - tw / 2, v * (h - 1) - th - lw - 3) for u, v in top]
                    + [(u * (w - 1) - tw / 2, v * (h - 1) + lw + 3) for u, v in low])
            px = [(u * (w - 1), v * (h - 1)) for u, v in m["poly"]]

            def off_box(c):                          # wholly on the half and no corner or centre of the number inside the box
                pts = [(c[0], c[1]), (c[0] + tw, c[1]), (c[0], c[1] + th), (c[0] + tw, c[1] + th), (c[0] + tw / 2, c[1] + th / 2)]
                return 0 <= c[0] <= w - tw and 0 <= c[1] <= h - th and not any(_qc_in_poly(px, q) for q in pts)

            inside = [c for c in cand if off_box(c)]
            free = [c for c in inside if not any(c[0] < q[2] and q[0] < c[0] + tw and c[1] < q[3] and q[1] < c[1] + th for q in taken)]
            # a box that fills the picture leaves no place outside it: the number then goes to its top corner, on the picture
            x, y = (free or inside or [(min(max(cand[0][0], 0), max(0, w - tw)), min(max(cand[0][1], 0), max(0, h - th)))])[0]
            taken.append((x, y, x + tw, y + th))
            d.text((x - l, y - t), text, fill=QC_MARK_COLOURS[(int(m["n"]) - 1) % len(QC_MARK_COLOURS)], font=font,
                   stroke_width=2, stroke_fill=(0, 0, 0))
        im.paste(half, (x0, y0))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, compress_level=3)                  # lossless; a lighter deflate than the default (16-29 pairs per pass)
    return len(marks)


def qc_mask_contour(half, files: list, colour, roll: int, width: int) -> int:
    """Draw on `half` (a PIL RGB image = one half of a pair) the contour of the union of the given mask ids of each mask png
    (capture orientation; rotate(roll, expand) + NEAREST resize to the half, as the person mask): a dark edge, then the
    colour. -> contour pixels drawn."""
    import numpy as np
    from PIL import Image, ImageFilter
    w, h = half.size
    m = np.zeros((h, w), bool)
    for png, mids in files:
        if not Path(png).is_file():
            continue
        a = np.isin(np.array(Image.open(png)), [int(x) for x in mids])
        im = Image.fromarray((a * 255).astype(np.uint8))
        im = im.rotate(roll, expand=True) if roll % 360 else im
        m |= np.array(im.resize((w, h), Image.NEAREST)) > 0
    if not m.any():
        return 0
    mi = Image.fromarray((m * 255).astype(np.uint8))
    k = max(3, 2 * (width // 2) + 1)
    edge = np.array(mi.filter(ImageFilter.MaxFilter(k))) > 0
    edge &= ~(np.array(mi.filter(ImageFilter.MinFilter(k))) > 0)
    halo = np.array(Image.fromarray((edge * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
    arr = np.array(half)
    arr[halo & ~edge] = (0, 0, 0)
    arr[edge] = colour
    half.paste(Image.fromarray(arr))
    return int(edge.sum())


def _qc_word(x):
    return x.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(x, str) else x


def _qc_phrase(t: str) -> str:
    """A `fix` phrase reduced to its words (lower case, no punctuation): two factors with the same words reuse one sentence."""
    import re

    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def qc_check(objects: list[str], background: list[str], answer, numbers: dict | None = None) -> dict:
    """Code check of one answer against the ids that were listed. A row counts when its id was listed and it has in_photo /
    in_render (yes / no / unclear), EVERY factor of its kind (ok / minor / major / cannot_see) and, in `fix`, a phrase for
    every factor marked minor or major. -> {"rows" (complete rows by id; `fix` = {factor: phrase} of the factors marked
    minor / major only), "missing" (listed ids without a complete row), "incomplete" ({id: bad keys}; "fix.<factor>" = a
    difference without its phrase), "reason_reused" ({id: [[factors that share one phrase], ...]}; with `missing` = the
    re-ask list), "unknown_ids" (rows for ids that were not listed: dropped, counted), "duplicates", "presence_conflicts"
    (object rows whose existence verdict contradicts their own in_photo / in_render; kept as answered, listed),
    "number_mismatch" (rows whose `n` is not the number code drew for that id; numbers = {id: n}; kept, listed),
    "photo_only", "render_only", "lists_dropped"}."""
    from litereality_agent.pipeline.supervise import prompt as P

    want = {i: P.QC_OBJECT_FACTORS for i in objects} | {i: P.QC_BACKGROUND_FACTORS for i in background}
    rows, incomplete, unknown, dup, conflicts, reused, mism, closed = {}, {}, [], [], [], {}, [], {}
    src = answer if isinstance(answer, dict) else {}
    for key in ("objects", "background"):
        for r in src.get(key) if isinstance(src.get(key), list) else []:
            i = r.get("id") if isinstance(r, dict) else None
            if not isinstance(i, str) or i not in want:
                unknown.append(i if isinstance(i, str) else None)
                continue
            if i in rows:
                dup.append(i)
                continue
            said = r.get("fix") if isinstance(r.get("fix"), dict) else {}
            row = {"in_photo": _qc_word(r.get("in_photo")), "in_render": _qc_word(r.get("in_render")),
                   **{f: _qc_word(r.get(f)) for f in want[i]}}
            row["fix"] = {f: " ".join(said[f].split()) for f in want[i]
                          if row[f] in P.DIFFERS and isinstance(said.get(f), str) and said[f].strip()}
            # the closed direction words of a size / facing / position_contact difference
            # (prompt.QC_CLOSED_KEYS), kept BESIDE the rows (`closed` {id: {factor: words}}; the row keys are unchanged); a
            # missing or unknown word = cannot_tell (never a re-ask: the row stays complete)
            words = {f: {k: (_qc_word(r.get(k)) if _qc_word(r.get(k)) in P.QC_CLOSED_SETS[k] else "cannot_tell")
                         for k in P.QC_CLOSED_KEYS[f]}
                     for f in P.QC_CLOSED_KEYS if f in want[i] and row.get(f) in P.DIFFERS}
            bad = ([k for k in ("in_photo", "in_render") if row[k] not in P.PRESENCE]
                   + [f for f in want[i] if row[f] not in P.VERDICTS]
                   + [f"fix.{f}" for f in want[i] if row[f] in P.DIFFERS and f not in row["fix"]])
            if bad:
                incomplete[i] = bad
                continue
            rows[i] = row
            if words:
                closed[i] = words
            incomplete.pop(i, None)
            same: dict[str, list[str]] = {}
            for f, t in row["fix"].items():
                same.setdefault(_qc_phrase(t), []).append(f)
            if any(len(v) > 1 for v in same.values()):
                reused[i] = [v for v in same.values() if len(v) > 1]
            n = r.get("n")
            if numbers and numbers.get(i) is not None and n is not None and str(n).strip() != str(numbers[i]):
                mism.append(i)
    for i in objects:
        r = rows.get(i)
        if r is None:
            continue
        pair, differs = (r["in_photo"], r["in_render"]), r["existence"] in P.DIFFERS
        if (pair in (("yes", "no"), ("no", "yes")) and not differs) or (pair == ("yes", "yes") and differs):
            conflicts.append(i)
    lists, dropped = {}, 0
    for key in ("photo_only", "render_only"):
        lists[key] = []
        for e in src.get(key) if isinstance(src.get(key), list) else []:
            if isinstance(e, dict) and isinstance(e.get("kind"), str) and e["kind"].strip():
                lists[key].append({"kind": e["kind"].strip(), "where": e.get("where") if isinstance(e.get("where"), str) else "",
                                   "note": e.get("note") if isinstance(e.get("note"), str) else ""})
            else:
                dropped += 1
    return {"rows": rows, "missing": [i for i in want if i not in rows], "incomplete": incomplete, "reason_reused": reused,
            "unknown_ids": unknown, "duplicates": dup, "presence_conflicts": conflicts, "number_mismatch": mism,
            **lists, "lists_dropped": dropped, "closed": closed}


def qc_merge(parts: list[dict]) -> dict:
    """One frame's check = the checks of its calls put together (review.qc_calls: the calls list disjoint ids)."""
    out = {"rows": {}, "closed": {}, "missing": [], "incomplete": {}, "reason_reused": {}, "unknown_ids": [], "duplicates": [],
           "presence_conflicts": [], "number_mismatch": [], "photo_only": [], "render_only": [], "lists_dropped": 0}
    for c in parts:
        for k, v in out.items():
            if isinstance(v, dict):
                v.update(c[k])
            elif isinstance(v, list):
                v.extend(c[k])
            else:
                out[k] = v + c[k]
    return out


def qc_final(ok: int, minor: int, major: int) -> str:
    """QC_RULE for one (item, factor): rule (a) of v1 on the frames that name a difference, then on the major ones."""
    differs = minor + major
    if major >= 2 or (major == 1 and ok + minor == 0):
        return "major"
    if differs >= 2 or (differs == 1 and ok == 0):
        return "minor"
    if differs == 1:
        return "disputed"
    return "ok" if ok else "cannot_see"


def qc_aggregate(frames: dict[int, dict], items: dict, fs: dict, classes: dict[str, dict] | None = None) -> dict:
    """frames = {frame: {"listed": {"objects": [ids], "background": [ids]}, "rows": {id: row}, "photo_only", "render_only"}}
    -> the table: per listed item and factor the counts over frames and the final verdict (QC_RULE). Only a final MAJOR is a
    fix-request candidate: it gets route.qc_route and a row in `major` (report only; nothing is sent to an owner here); a
    final minor is listed in `minor` without a route. `disputed` = every (item, factor) with a frame naming a difference and
    an ok frame (kind "difference"), or with a major frame that did not become a final major (kind "severity"). Items no QC
    frame lists = the code row NOT_VISIBLE; photo_only / render_only grouped by kind."""
    from litereality_agent.pipeline.supervise import prompt as P
    from litereality_agent.pipeline.supervise import route as R

    classes = classes or {}
    kinds = {i: ("object", o["category"]) for i, o in items["objects"].items()}
    kinds.update({i: ("background", o["category"]) for i, o in items["openings"].items()})
    kinds.update({i: ("background", "wall") for i in items["walls"]})
    kinds.update({items[k]["id"]: ("background", k) for k in ("floor", "ceiling")})
    table, disputed, major, minor = {}, [], [], []
    for i, (kind, cat) in sorted(kinds.items()):
        listed = sorted(f for f, fr in frames.items() if i in fr["listed"]["objects"] + fr["listed"]["background"])
        if not listed:
            why = ("no capture frame shows it (code visibility)" if i in fs.get("never_visible", []) or i not in fs.get("seen_in", {})
                   else "capture frames show it, none of them is a QC frame (frame cap)")
            table[i] = {"kind": kind, "category": cat, "frames": [], "final": NOT_VISIBLE, "why": why}
            continue
        answered = [f for f in listed if i in frames[f]["rows"]]
        factors = {}
        for fac in (P.QC_OBJECT_FACTORS if kind == "object" else P.QC_BACKGROUND_FACTORS):
            votes = {f: frames[f]["rows"][i][fac] for f in answered}
            cnt = {v: sum(1 for x in votes.values() if x == v) for v in P.VERDICTS}
            final = qc_final(cnt["ok"], cnt["minor"], cnt["major"])
            at = {v: sorted(f for f, x in votes.items() if x == v) for v in ("major", "minor", "ok")}
            fix = [{"frame": f, "verdict": votes[f], "fix": frames[f]["rows"][i]["fix"][fac]}
                   for f in answered if fac in frames[f]["rows"][i]["fix"]]
            factors[fac] = {**cnt, "final": final, "major_frames": at["major"], "minor_frames": at["minor"],
                            "ok_frames": at["ok"], "fix": fix}
            if fac in P.QC_CLOSED_KEYS:  # {frame: closed words} of the frames naming a difference
                factors[fac]["closed"] = {str(f): frames[f]["closed"][i][fac] for f in answered
                                          if fac in ((frames[f].get("closed") or {}).get(i) or {})}
            low = sorted(f for f, x in votes.items() if x != "cannot_see" and frames[f].get("exposure_unreliable")) \
                if fac in QC_EXPOSURE_FACTORS else []
            if low:   # judged on a render of unreliable exposure (qc_exposure): the verdict stays, marked, beside the one without them
                rest = [x for f, x in votes.items() if f not in low]
                factors[fac]["low_trust"] = {"why": "exposure_unreliable", "frames": low,
                                             "final_without": qc_final(rest.count("ok"), rest.count("minor"), rest.count("major"))}
            why = (["difference"] if cnt["minor"] + cnt["major"] and cnt["ok"] else []) + (
                ["severity"] if cnt["major"] and final != "major" else [])
            if why:
                disputed.append({"id": i, "factor": fac, "final": final, "kinds": why, "major_frames": at["major"],
                                 "minor_frames": at["minor"], "ok_frames": at["ok"]})
            if final == "major":
                factors[fac]["route"] = R.qc_route(i, fac, kind, classes, at["major"])
                major.append({"id": i, "factor": fac, **{k: factors[fac]["route"][k] for k in ("cause_owner", "owner_stage")},
                              "frames": at["major"], "fix": [x["fix"] for x in fix if x["verdict"] == "major"]})
            elif final == "minor":
                minor.append({"id": i, "factor": fac, "frames": sorted(at["major"] + at["minor"]), "fix": [x["fix"] for x in fix]})
        table[i] = {"kind": kind, "category": cat, "frames": listed, "no_answer_frames": [f for f in listed if f not in answered],
                    "presence": {k: {v: sum(1 for f in answered if frames[f]["rows"][i][k] == v) for v in P.PRESENCE}
                                 for k in ("in_photo", "in_render")},
                    "factors": factors,
                    "fixes": [{"frame": x["frame"], "factor": fac, "verdict": x["verdict"], "fix": x["fix"]}
                              for fac, v in factors.items() for x in v["fix"]]}
    lists = {}
    for key in ("photo_only", "render_only"):
        groups: dict[str, dict] = {}
        for f, fr in sorted(frames.items()):
            for e in fr.get(key) or []:
                g = groups.setdefault(e["kind"].lower(), {"kind": e["kind"].lower(), "frames": [], "seen": []})
                g["frames"].append(f)
                g["seen"].append({"frame": f, "where": e.get("where", ""), "note": e.get("note", "")})
        lists[key] = sorted(groups.values(), key=lambda g: (-len(set(g["frames"])), g["kind"]))
        for g in lists[key]:
            g["route"] = R.qc_route(None, "existence", "object", classes, sorted(set(g["frames"])))
    return {"rule": QC_RULE, "items": table, "disputed": disputed, "major": major, "minor": minor, **lists,
            "not_visible": sorted(i for i, t in table.items() if t.get("final") == NOT_VISIBLE),
            "counts": {"items": len(table), "listed": sum(1 for t in table.values() if t["frames"]),
                       "major_rows": len(major), "minor_rows": len(minor), "disputed_rows": len(disputed),
                       "photo_only_kinds": len(lists["photo_only"]), "render_only_kinds": len(lists["render_only"])}}


def qc_table_md(table: dict, head: str = "") -> str:
    """table.md: item x factor, final verdict + (major / minor / ok / cannot_see frame counts), then the two row lists."""
    from litereality_agent.pipeline.supervise import prompt as P

    def cell(v):
        low = v.get("low_trust")
        return (f"{v['final']} ({v['major']}M/{v['minor']}m/{v['ok']}ok/{v['cannot_see']}cs)"
                + (f" LOW-TRUST (render exposure unreliable f{low['frames']}; without: {low['final_without']})" if low else ""))

    def fix(t):
        return " / ".join(f"f{x['frame']} {x['factor']} [{x['verdict']}]: {x['fix']}" for x in t.get("fixes", [])
                          ).replace("|", "/").replace("\n", " ")

    def owners(t):
        return ", ".join(sorted({f"{fac}->{v['route']['cause_owner']} [{v['route']['owner_stage']}]"
                                 for fac, v in t["factors"].items() if v["final"] == "major"}))

    out = [head, "", f"Rule: {table['rule']}", "", "Cell = final (frames saying major / minor / ok / cannot_see).", "",
           "## Objects", "| id | category | frames | " + " | ".join(P.QC_OBJECT_FACTORS) + " | cause owner [router owner] of the major rows | fix phrases |",
           "|---|---|---|" + "---|" * (len(P.QC_OBJECT_FACTORS) + 2)]
    for i, t in table["items"].items():
        if t["kind"] == "object" and t["frames"]:
            out.append(f"| {i} | {t['category']} | {' '.join(map(str, t['frames']))} | "
                       + " | ".join(cell(t["factors"][f]) for f in P.QC_OBJECT_FACTORS) + f" | {owners(t)} | {fix(t)} |")
    out += ["", "## Background", "| id | kind | frames | " + " | ".join(P.QC_BACKGROUND_FACTORS) + " | cause owner [router owner] of the major rows | fix phrases |",
            "|---|---|---|" + "---|" * (len(P.QC_BACKGROUND_FACTORS) + 2)]
    for i, t in table["items"].items():
        if t["kind"] == "background" and t["frames"]:
            out.append(f"| {i} | {t['category']} | {' '.join(map(str, t['frames']))} | "
                       + " | ".join(cell(t["factors"][f]) for f in P.QC_BACKGROUND_FACTORS) + f" | {owners(t)} | {fix(t)} |")
    out += ["", "## major rows = fix-request candidates (report only: nothing is sent to an owner)"]
    out += [f"- {m['id']} {m['factor']} -> {m['cause_owner']} [{m['owner_stage']}], frames {m['frames']}: " + " / ".join(m["fix"])
            for m in table["major"]]
    out += ["", "## minor rows (listed, never a fix request)"]
    out += [f"- {m['id']} {m['factor']}, frames {m['frames']}: " + " / ".join(m["fix"]) for m in table["minor"]]
    out += ["", f"## {NOT_VISIBLE} (code rows)"] + [f"- {i}: {table['items'][i]['why']}" for i in table["not_visible"]]
    out += ["", "## disputed (difference = a frame names a difference and a frame says ok; severity = a major frame that did not become a final major)"]
    out += [f"- {d['id']} {d['factor']}: final {d['final']} ({', '.join(d['kinds'])}); major f{d['major_frames']}, minor "
            f"f{d['minor_frames']}, ok f{d['ok_frames']}" for d in table["disputed"]]
    for key in ("photo_only", "render_only"):
        out += ["", f"## {key} (things without a row; grouped by the model's own noun)"]
        out += [f"- {g['kind']}: frames {sorted(set(g['frames']))}; "
                + "; ".join(f"f{s['frame']} {s['where']} {s['note']}".strip() for s in g["seen"]) for g in table[key]]
    out += ["", "## counts", "```", json.dumps(table["counts"]), "```"]
    return "\n".join(out) + "\n"


def _qc_render(capture, room_dir, assets, cmp, frames, log) -> int:
    """The pair renderer of B2 (RENDER_MODULE) as a child process: PHOTO | RENDER pairs at the render's own size."""
    import subprocess
    import sys

    cmd = [sys.executable, "-m", RENDER_MODULE, "--scan", str(capture), "--room", str(room_dir), "--assets", str(assets),
           "--out", str(cmp), "--frames", ",".join(str(f) for f in frames), "--res-div", str(QC_RES_DIV),
           "--pair-height", "0", "--photo-left"]
    with open(log, "w") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode


def qc_exposure(cmp, frame: int) -> bool | None:
    """Reader of the pair renderer's measured exit: <cmp>/pairs/pair_NNNNN.json, written by
    render_vs_capture._make_pairs. True = `exposure_unreliable` (the render is clipped white on a larger share of its pixels
    than its photo, by more than render_vs_capture.EXPOSURE_MARGIN, or more than UNDER_STOPS darker than its photo) ->
    qc_aggregate marks the QC_EXPOSURE_FACTORS verdicts made on that pair low-trust. None = no measurement beside the pair
    (a stub render, pairs of an older snapshot)."""
    p = Path(cmp) / "pairs" / f"pair_{frame:05d}.json"
    return bool(json.loads(p.read_text()).get("exposure_unreliable")) if p.is_file() else None


def _qc_stub_rows(text: str) -> dict:
    """The ids of the prompt's two tables, in order: {"objects": [(n, id)], "background": [(n, id)]}."""
    out, key = {"objects": [], "background": []}, None
    for line in text.splitlines():
        if line.startswith("OBJECTS in view"):
            key = "objects"
        elif line.startswith("BACKGROUND in view"):
            key = "background"
        elif line.startswith("| ") and key and not line.startswith(("| n |", "|---")):
            cols = [c.strip() for c in line.split("|")]
            out[key].append((cols[1], cols[2]))
        elif not line.startswith("|"):
            key = None
    return out


def qc_stub_ok(images, text, labels):
    """0-call stand-in answer (dry run): every id listed in the prompt tables is present in both halves and ok."""
    from litereality_agent.pipeline.supervise import prompt as P

    rows = _qc_stub_rows(text)
    out = {key: [{"n": n, "id": i, "in_photo": "yes", "in_render": "yes", **{f: "ok" for f in fac}, "fix": {}}
                 for n, i in rows[key]]
           for key, fac in (("objects", P.QC_OBJECT_FACTORS), ("background", P.QC_BACKGROUND_FACTORS))}
    return {**out, "photo_only": [], "render_only": []}


def objqc(scene_dir, room, out, *, capture=None, vision=None, render=None, concurrency: int = QC_CONCURRENCY,
          label: str = "", calls: bool = True, resume: bool = False, repeats: int = 1, recheck: dict | None = None,
          stage1_list=None) -> dict:
    """The objqc mode on a finished run's <scene> dir and a chosen room (room dir or .../room_preview/Room.glb). Writes only
    under <out>/objqc/. vision = sync stub (images, text, labels) -> answer (0 calls); None = the B2 channel
    (agent/tools/_vlm.vision). render = stub (cmp dir, frames) -> rc. calls False = frames, renders, outlined pairs and
    prompts only. resume True = a call whose stored first answer exists is not asked again (after an outage: wait and
    rerun). repeats N = the room is judged N times on the identical input (same frames, outlined pair files and prompt
    texts, to count verdict flips); timing total_wall_s
    stays ONE pass. objqc v2: a frame = qc_calls calls (<= QC_ROWS_PER_CALL object rows each) on outlined copies of its
    pair; files frames/frame_NNNNN/c<call>/ (prompt.txt, image/pair.png, answer_raw.json, checked.json; pass k >= 2 in
    c<call>/rep<k>/), the frame's merged check frames/frame_NNNNN/checked.json (pass k: rep<k>/checked.json).
    recheck (the re-check of the stage-4 fix round) = {"frames_json": the first pass's frames.json,
    "ids": the changed ids}: the SAME frame set as that pass (its frame_set), and only the calls whose rows list a changed id
    are rendered, outlined and asked (same tables and prompt texts as long as the boxes did not move); None = unchanged.
    stage1_list = the stage-1 list file (inventory_list.json with frame_refs); None = stage1_list_path's
    default (the $LR_RGBD_SCENE input's list); no list / no frame_refs = frames, pairs and prompts without that evidence."""
    from litereality_agent.pipeline.supervise import prompt as P
    from litereality_agent.room_ops.rendering.room_render.render_vs_capture import _upright_roll

    scene_dir, t_all = Path(scene_dir), time.monotonic()
    room_dir, assets = qc_room(room)
    capture = Path(capture) if capture else scene_dir / "capture" / scene_dir.name
    q = Path(out) / "objqc"
    q.mkdir(parents=True, exist_ok=True)
    timing = {"concurrency": int(concurrency), "res_div": QC_RES_DIV, "resumed": bool(resume)}

    # 1 frames + what each shows + the outline of every listed box + the split into calls (0 calls)
    t0 = time.monotonic()
    ev = stage1_evidence(scene_dir, stage1_list)  # the stage-1 frame <-> object <-> depth <-> mask list (None = none)
    s1_seen = {i: [f for f, x in v["frames"].items() if x.get("masks")] for i, v in ((ev or {}).get("ids") or {}).items()}
    r_ = room_frame_set(room_dir, assets, capture, first=(ev or {}).get("qc_frames") or None, seen=s1_seen)
    items, ids, views, bg, boxes, vis, fs = (r_[k] for k in ("items", "ids", "views", "bg", "boxes", "vis", "fs"))
    if recheck is not None:  # the first pass's frames, never a new choice
        fs = json.loads(Path(recheck["frames_json"]).read_text())["frame_set"]
    at = {int(f): j for j, f in enumerate(ids)}
    per = {}
    for f in fs["F"]:
        j = at[f]
        roll = _upright_roll(capture, f"frame_{f:05d}")
        where = {i: qc_cell(r["u"], r["v"], roll) for i, r in bg[f].items()}
        rect = {i: qc_rect_upright(r["rect"], roll) for i, r in bg[f].items()}
        outline = {}
        for i, box in boxes.items():
            if f in vis.get(i, {}):
                uv = qc_box_uv(box, views["K"][j], views["E"][j], views["depth"][j])
                where[i] = qc_cell(*uv, roll) if uv else "centre-middle"
                rect[i] = qc_rect_upright(qc_box_rect(box, views["K"][j], views["E"][j], views["depth"][j]), roll)
                poly = qc_box_outline(box, views["K"][j], views["E"][j], views["depth"][j])
                outline[i] = [[round(c, 5) for c in qc_upright(u, v, roll)] for u, v in poly] if poly else None
        tab = qc_frame_table(f, items, vis, bg[f], where)
        for r in tab["objects"]:  # the photo half carries the item's own stage-1 mask contour
            r["mask"] = "yes" if s1_masks(ev, r["id"], f) else ("-" if ev else None)
        listed = [r["id"] for r in tab["objects"] + tab["background"]]
        split = qc_calls(tab["objects"], tab["background"])
        per[f] = {"frame": f, "roll": roll, **tab, "score": {i: vis[i][f] for i in listed},
                  "rect": {i: rect.get(i) for i in listed},   # rect = upright image rectangle (figure crops; not in the prompt)
                  "outline": {i: outline.get(i) for i in listed if i in boxes},   # upright polygon drawn on both halves (qc_outline_pair)
                  "calls": [{"call": c["call"], "objects": [r["id"] for r in c["objects"]],
                             "background": [r["id"] for r in c["background"]]} for c in split],
                  "_split": split}
    if recheck is not None:  # keep only the calls that list a changed id (and their frames)
        want = set(recheck["ids"])
        for f in fs["F"]:
            per[f]["_split"] = [c for c in per[f]["_split"] if want & {r["id"] for r in c["objects"] + c["background"]}]
    asked = [f for f in fs["F"] if per[f]["_split"]]
    counts = s1_counts(ev, {f: [r["id"] for r in per[f]["objects"]] for f in fs["F"]}) if recheck is None else []   
    if recheck is None and ev is not None:  # read by the back-route (<qc>/count_rows.json)
        (q / "count_rows.json").write_text(json.dumps(s1_count_rows(counts), indent=1, ensure_ascii=False))
    newer = (room_dir / "Room.py").stat().st_mtime > (assets / "Room.glb").stat().st_mtime if (assets / "Room.glb").is_file() else None
    (q / "frames.json").write_text(json.dumps(L._jsonable({
        "label": label, "scene": str(scene_dir), "room": str(room_dir), "assets": str(assets), "capture": str(capture),
        "room_py_newer_than_room_glb": newer, "capture_frames": len(ids), "frame_set": fs,
        "items": {"objects": len(items["objects"]), "openings": len(items["openings"]), "walls": len(items["walls"]),
                  "floor": items["floor"], "ceiling": items["ceiling"], "skipped": items["skipped"],
                  "on": {i: {"on": o["on"], "source": o["on_source"], "box": o["box_source"]} for i, o in items["objects"].items()}},
        "params": {"QC_FRAMES": QC_FRAMES, "QC_SEEN": QC_SEEN, "QC_BG_FRAC": QC_BG_FRAC, "QC_BG_TOL": QC_BG_TOL,
                   "QC_CELL": QC_CELL, "QC_RES_DIV": QC_RES_DIV, "QC_ROWS_PER_CALL": QC_ROWS_PER_CALL,
                   "VIS_FRAC": "seed_edit/ask.py VIS_FRAC (1/3 of 27 box samples)"},
        "frames": [{k: v for k, v in per[f].items() if k != "_split"} for f in fs["F"]],
        "stage1": ({"list": ev["list"], "rule": ev["rule"], "qc_frames": ev["qc_frames"], "ids": sorted(ev["ids"]),
                    "count": counts,
                    "seen_by_stage1_mask": {str(f): r_["seen_by_stage1_mask"].get(f, []) for f in fs["F"]}} if ev else None),  # readers: sceneqc, back-route via table["count"]
        **({"recheck": {"ids": sorted(recheck["ids"]), "from": str(recheck["frames_json"]), "frames_asked": asked}}
           if recheck is not None else {})}), indent=1, ensure_ascii=False))
    timing["frames_s"] = round(time.monotonic() - t0, 1)

    # 2 pairs (the review renderer), then per call an outlined copy: the call's ids numbered on both halves
    t0 = time.monotonic()
    cmp = q / "compare"
    have = {int(p.stem.rsplit("_", 1)[-1]) for p in (cmp / "pairs").glob("pair_*.png")} if resume else set()
    if not set(asked) <= have:
        rc = (render(cmp, asked) if render else _qc_render(capture, room_dir, assets, cmp, asked, q / "render.log"))
        if rc:
            raise RuntimeError(f"objqc render failed (rc {rc}); log {q / 'render.log'}")
    timing["render_s"] = round(time.monotonic() - t0, 1)
    t0 = time.monotonic()
    jobs, exposure = [], {}
    for f in asked:
        src = cmp / "pairs" / f"pair_{f:05d}.png"
        halves = qc_pair_halves(cmp, f) if src.is_file() else None
        if src.is_file() and halves is None:
            raise RuntimeError(f"objqc: {src} has no `halves` record beside it (a pair rendered before objqc v2); the "
                               "numbered outlines cannot be placed - render the pairs again with this code")
        exposure[f] = qc_exposure(cmp, f)
        for c in per[f]["_split"]:
            d = q / "frames" / f"frame_{f:05d}" / f"c{c['call']}"
            (d / "image").mkdir(parents=True, exist_ok=True)
            nums = {r["id"]: r["n"] for r in c["objects"] if r.get("n")}   # this call's outlines only
            text = P.build_frame(f, c["objects"], c["background"], c["others"], c["lists"],
                                 expected=s1_expected(ev, f, nums, [r["id"] for r in per[f]["objects"]]) if c["lists"] else None,
                                 masks=ev is not None)
            (d / "prompt.txt").write_text(text)
            pair = d / "image" / "pair.png"
            marks = [{"n": r["n"], "poly": per[f]["outline"].get(r["id"])} for r in c["objects"] + c["background"] if r.get("n")]
            mk = [{"n": r["n"], "files": s1_masks(ev, r["id"], f)} for r in c["objects"] if r.get("n") and s1_masks(ev, r["id"], f)]
            if src.is_file() and not pair.exists():
                qc_outline_pair(src, pair, halves, marks, person=capture / QC_PERSON_DIR / f"frame_{f:05d}.png",
                                roll=per[f]["roll"], masks=mk)
            jobs.append({"frame": f, "call": c["call"], "dir": d, "pair": pair, "text": text, "ok": pair.is_file(),
                         "objects": c["objects"], "background": c["background"],
                         "numbers": {r["id"]: r["n"] for r in c["objects"] + c["background"]},
                         "marks_missing": [m["n"] for m in marks if not m["poly"]]})
    timing["outline_s"] = round(time.monotonic() - t0, 1)
    timing["pairs"] = sum(1 for f in asked if (cmp / "pairs" / f"pair_{f:05d}.png").is_file())
    timing["calls_per_pass"] = len(jobs)
    timing["marks_missing"] = {f"{j['frame']}/c{j['call']}": j["marks_missing"] for j in jobs if j["marks_missing"]}
    if not calls:
        timing["total_wall_s"] = round(time.monotonic() - t_all, 1)
        (q / "timing.json").write_text(json.dumps(timing, indent=1))
        return {"out": str(q), "frames": fs, "timing": timing, "calls": 0}

    # 3 the calls + the code check + at most one re-ask per call; `repeats` passes over the SAME outlined pairs and prompts,
    #   one after the other, all in one event loop, `concurrency` calls at a time. Pass 1 writes c<call>/ + the frame's
    #   checked.json + table.json; pass k >= 2 writes c<call>/rep<k>/ + rep<k>/checked.json + table.rep<k>.json (flips between
    #   passes: supervise/replay.py objqc_flips).
    if vision is None:
        from litereality_agent.agent.tools._vlm import vision as vision_call

        async def call(images, text, labels):
            return await vision_call(images, text, json_mode=True, labels=labels)
    else:
        async def call(images, text, labels):
            return vision(images, text, labels)
    classes = L.run_classes(scene_dir)

    async def one_call(job, sem, k):
        f = job["frame"]
        d = job["dir"] if k == 1 else job["dir"] / f"rep{k}"
        d.mkdir(parents=True, exist_ok=True)
        obj, back = [r["id"] for r in job["objects"]], [r["id"] for r in job["background"]]
        st = {"frame": f, "call": job["call"], "rows": len(obj) + len(back), "first_s": None, "reask_s": None, "calls": 0,
              "reused": False, "error": None}
        lab = [f"capture frame {f}: LEFT half = photo, RIGHT half = render"]
        raw = d / "answer_raw.json"
        ans = None
        if not job["ok"]:
            st["error"] = "no pair image (render missing for this frame)"
        elif resume and raw.is_file():
            ans, st["reused"] = json.loads(raw.read_text()), True
        else:
            async with sem:
                t = time.monotonic()
                try:
                    ans = await call([str(job["pair"])], job["text"], lab)
                except Exception as exc:   # channel failure: recorded as it is, the call's rows stay unanswered
                    st["error"] = f"{type(exc).__name__}: {exc}"
                st["first_s"], st["calls"] = round(time.monotonic() - t, 1), 1
            if ans is not None:
                raw.write_text(json.dumps(ans, indent=1, ensure_ascii=False))
        chk = qc_check(obj, back, ans, job["numbers"])
        again = set(chk["missing"]) | set(chk["reason_reused"])
        st["missing_first"], st["reason_reused_first"] = list(chk["missing"]), sorted(chk["reason_reused"])
        st["unknown_first"] = len(chk["unknown_ids"])
        if ans is not None and again:
            text = P.build_reask(f, [r for r in job["objects"] if r["id"] in again],
                                 [r for r in job["background"] if r["id"] in again])
            (d / "reask_prompt.txt").write_text(text)
            rr, ans2 = d / "reask_raw.json", None
            if resume and rr.is_file():
                ans2 = json.loads(rr.read_text())
            else:
                async with sem:
                    t = time.monotonic()
                    try:
                        ans2 = await call([str(job["pair"])], text, lab)
                    except Exception as exc:
                        st["reask_error"] = f"{type(exc).__name__}: {exc}"
                    st["reask_s"], st["calls"] = round(time.monotonic() - t, 1), st["calls"] + 1
                if ans2 is not None:
                    rr.write_text(json.dumps(ans2, indent=1, ensure_ascii=False))
            chk2 = qc_check([i for i in obj if i in again], [i for i in back if i in again], ans2, job["numbers"])
            new = set(chk2["rows"])                       # a complete re-asked row replaces the first answer's row
            chk["rows"].update(chk2["rows"])
            chk["closed"] = {**{k: v for k, v in (chk.get("closed") or {}).items() if k not in new},
                             **{k: v for k, v in (chk2.get("closed") or {}).items() if k in new}}   # wp2: with its row
            chk["missing"] = [i for i in chk["missing"] if i not in new]
            chk["incomplete"] = {i: v for i, v in {**chk["incomplete"], **chk2["incomplete"]}.items() if i not in chk["rows"]}
            chk["reason_reused"] = {**{i: v for i, v in chk["reason_reused"].items() if i not in new}, **chk2["reason_reused"]}
            chk["unknown_ids"] += chk2["unknown_ids"]
            chk["duplicates"] += chk2["duplicates"]
            for key in ("presence_conflicts", "number_mismatch"):
                chk[key] = [i for i in chk[key] if i not in new] + chk2[key]
        st["missing_final"], st["unknown"] = list(chk["missing"]), len(chk["unknown_ids"])
        (d / "checked.json").write_text(json.dumps({"listed": {"objects": obj, "background": back}, **chk, "stat": st},
                                                   indent=1, ensure_ascii=False))
        return chk, st

    async def one_frame(f, sem, k, checked, stat):
        res = await asyncio.gather(*(one_call(j, sem, k) for j in jobs if j["frame"] == f))
        chk = qc_merge([c for c, _ in res])
        chk["exposure_unreliable"] = exposure[f]
        listed = {"objects": [r["id"] for r in per[f]["objects"]], "background": [r["id"] for r in per[f]["background"]]}
        d = q / "frames" / f"frame_{f:05d}"
        d = d if k == 1 else d / f"rep{k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "checked.json").write_text(json.dumps({"listed": listed, **chk, "stat": [s for _, s in res]},
                                                   indent=1, ensure_ascii=False))
        checked[f] = {"listed": listed, **chk}
        stat[f] = [s for _, s in res]

    def finish(k, checked, stat, wall) -> tuple[dict, dict]:
        """Pass k: the table (qc_aggregate) + its timing row; files table[.rep<k>].json / .md."""
        table = qc_aggregate(checked, items, fs, classes)
        table["label"], table["frames"], table["repeat"] = label, fs["F"], k
        table["count"] = counts  # photo vs built count rows (S1_COUNT_RULE; reader: back-route)
        table["exposure"] = {"unreliable_frames": sorted(f for f, c in checked.items() if c["exposure_unreliable"]),
                             "unmeasured_frames": sorted(f for f, c in checked.items() if c["exposure_unreliable"] is None)}
        every = [x for f in sorted(stat) for x in stat[f]]
        table["answers"] = {"frames": len(asked), "calls": len(every),
                            "channel_errors": sorted(f for f, xs in stat.items() if any(x["error"] for x in xs)),
                            "rows_listed": sum(len(c["listed"]["objects"]) + len(c["listed"]["background"]) for c in checked.values()),
                            "rows_answered": sum(len(c["rows"]) for c in checked.values()),
                            "rows_missing_after_reask": {str(f): c["missing"] for f, c in sorted(checked.items()) if c["missing"]},
                            "reason_reused_after_reask": {str(f): c["reason_reused"] for f, c in sorted(checked.items()) if c["reason_reused"]},
                            "number_mismatch": {str(f): c["number_mismatch"] for f, c in sorted(checked.items()) if c["number_mismatch"]},
                            "unknown_ids_dropped": sum(len(c["unknown_ids"]) for c in checked.values()),
                            "duplicate_rows_dropped": sum(len(c["duplicates"]) for c in checked.values()),
                            "presence_conflicts": {str(f): c["presence_conflicts"] for f, c in sorted(checked.items()) if c["presence_conflicts"]},
                            "list_entries_dropped": sum(c["lists_dropped"] for c in checked.values())}
        sfx = "" if k == 1 else f".rep{k}"
        (q / f"table{sfx}.json").write_text(json.dumps(L._jsonable(table), indent=1, ensure_ascii=False))
        (q / f"table{sfx}.md").write_text(qc_table_md(table, f"# objqc table - {label or room_dir}" + ("" if k == 1 else f" (repeat {k}, same pairs and prompts)")))
        first = [x["first_s"] for x in every if x["first_s"] is not None]
        again = [x["reask_s"] for x in every if x["reask_s"] is not None]
        return table, {"repeat": k, "calls_wall_s": round(wall, 1), "calls": sum(x["calls"] for x in every),
                       "first_calls": len(first), "reask_calls": len(again),
                       "reused_answers": sum(1 for x in every if x["reused"]),
                       "call_s": {f"{x['frame']}/c{x['call']}": {"rows": x["rows"], "first_s": x["first_s"], "reask_s": x["reask_s"]}
                                  for x in every},
                       "call_s_mean": round(sum(first + again) / len(first + again), 1) if first + again else None,
                       "call_s_max": max(first + again) if first + again else None}

    tables, passes = [], []

    async def all_passes():
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        for k in range(1, max(1, int(repeats)) + 1):
            checked, stat = {}, {}
            t0 = time.monotonic()
            await asyncio.gather(*(one_frame(f, sem, k, checked, stat) for f in asked))
            table, row = finish(k, checked, stat, time.monotonic() - t0)
            tables.append(table)
            passes.append(row)
            if k == 1:   # the wall time of ONE QC pass = frame choice + pair renders + outlines + pass-1 calls + its table
                timing["total_wall_s"] = round(time.monotonic() - t_all, 1)

    asyncio.run(all_passes())
    timing.update({k: v for k, v in passes[0].items() if k != "repeat"})   # pass 1 keys as before (calls = pass 1 only)
    timing["repeats"] = len(passes)
    if len(passes) > 1:
        timing["passes"] = passes
        timing["calls_all_repeats"] = sum(r["calls"] for r in passes)
        timing["total_wall_s_all_repeats"] = round(time.monotonic() - t_all, 1)
    (q / "timing.json").write_text(json.dumps(timing, indent=1))
    return {"out": str(q), "frames": fs, "timing": timing, "calls": sum(r["calls"] for r in passes), "table": tables[0],
            "tables": tables}


def _qc_noise(*parts) -> int:
    return hashlib.md5("|".join(str(x) for x in parts).encode()).digest()[0]


_QC_STUB_SEEN: dict[str, int] = {}


def qc_stub_noisy(images, text, labels):
    """0-call stand-in for a launcher dry run (NOT a judgement of anything): verdicts drawn from hashes, so that final
    major and minor rows (the same (id, factor) in every frame), disputed rows, a re-ask (rows left out of a first answer,
    and a row that uses one phrase for two factors), an unknown id, photo_only entries and flips between repeats all occur.
    Deterministic: the salt is how often this exact prompt was seen before in this process (0 in pass 1, 1 in pass 2)."""
    from litereality_agent.pipeline.supervise import prompt as P

    salt = _QC_STUB_SEEN.get(text, 0)
    _QC_STUB_SEEN[text] = salt + 1
    img = "/".join(Path(images[0]).parts[-4:-2]) if images else ""   # frame_NNNNN/c<call>
    first = not text.startswith("Your answer for this pose left out")
    out = qc_stub_ok(images, text, labels)
    for key, factors in (("objects", P.QC_OBJECT_FACTORS), ("background", P.QC_BACKGROUND_FACTORS)):
        keep = []
        for r in out[key]:
            if first and _qc_noise(img, r["id"], "drop") % 15 == 0:
                continue                                       # left out -> the code check asks again
            for f in factors:
                differs = _qc_noise(r["id"], f) % 12 == 0      # the same in every frame and repeat
                if _qc_noise(img, r["id"], f, salt) % 16 == 0:   # frame / repeat noise
                    differs = not differs
                r[f] = (("major" if _qc_noise(r["id"], f, "sev") % 2 else "minor") if differs
                        else ("cannot_see" if _qc_noise(img, r["id"], f, "cs") % 9 == 0 else "ok"))
            said = [f for f in factors if r[f] in P.DIFFERS]
            same = first and len(said) > 1 and _qc_noise(img, r["id"], "same") % 3 == 0   # one phrase for two factors -> asked again
            r["fix"] = {f: "stand-in phrase (dry run)" if same else f"stand-in {f} phrase (dry run): no real judgement" for f in said}
            keep.append(r)
        out[key] = keep
    if first:
        out["objects"].append({"id": "StubUnknown0", "in_photo": "yes", "in_render": "yes"})
        if "photo_only" in text and _qc_noise(img, "photo_only", salt) % 3 == 0:
            out["photo_only"] = [{"kind": "stand-in thing", "where": "centre-middle", "note": "dry run"}]
    return out


# ══ sceneqc mode = stage 5, scene QC ════════════════════════════════════════════════════════════
# Judges the room as a whole: floor, walls, ceiling, missing / extra things (every surface in >= 2 frames or listed short). Standalone
# like objqc (no runner stage, no LR_ key), on the stage-4 output of the SAME room:
#   1. views = the stage-4 frame set F and its pairs; per frame ONE call: the photo half (people grey) and the render half
#      side by side, prompt.build_scene_pair. Code check (sc_check_pair) + one re-ask.
#   2. the model names what one half shows and the other does not (sc_pair_compare: missing / extra, nothing matched by word
#      in code); each entry's shell surface from its rests word + the per-cell surface shares.
#   3. the stored stage-4 photo_only / render_only entries are the second evidence column; the inventory is the third column
#      only (ids whose projected rect covers the cell, their category and their stage-4 in_photo / in_render rows).
#   4. findings = the same (kind, word, surface) in >= SC_SEEN frames; overlap = room_qc/validate.py check_overlaps of the
#      room's layout; floor / walls / ceiling = stage-4 background votes + pattern / repeat / attached-fixture words.
#   5. id-attached findings become rows of a stage-4-format table (items + major) = the input of the 6a fix path
#      (route.qc_requests -> orchestrate.fix_round); id-less findings end still_wrong attempt 0 with their step (no reader).
SC_SEEN = QC_SEEN          # a finding needs the same thing in >= 2 frames
SC_NEAR = 1                # (arbitrary first choice) photo / render entries match when their 3 x 3 cells are <= 1 apart
SC_FINDING_KINDS = ("missing", "extra", "moved")
SC_REASONS = ("joined", "matched_id_in_view", "absent_by_rule", "finding", "single_frame")   # stage-4 list entry closure


def sc_word(cls, noun="") -> str:
    """The class word code compares: the closed class, or for `other` the noun, lower case through category_specs.ALIASES
    (the pipeline's own alias table: cabinet -> storage, fridge -> refrigerator, ...)."""
    from litereality_agent.models.object_generation.category_specs import ALIASES

    w = (cls if isinstance(cls, str) and cls.strip().lower() not in ("", "other") else noun) or ""
    w = " ".join(str(w).strip().lower().replace("_", " ").split())
    return ALIASES.get(w, w)


def _rc(cell: str) -> tuple[int, int]:
    h, v = cell.split("-")
    return ("left", "centre", "right").index(h), ("top", "middle", "bottom").index(v)


def _cell_rect(cell: str) -> list[float]:
    c, r = _rc(cell)
    return [c / 3, r / 3, (c + 1) / 3, (r + 1) / 3]


def sc_check(answer) -> dict:
    """Code check of one list answer: {"things": [{word, class, noun, where, rests, count}], "surfaces": [{surface, colour,
    pattern, repeat, attached [{word, noun, where}]}], "bad": [why]}. A malformed entry is dropped and named in `bad` (the one
    re-ask is asked when `bad` is not empty or the answer is no object)."""
    from litereality_agent.pipeline.supervise import prompt as P

    src = answer if isinstance(answer, dict) else {}
    bad = [] if isinstance(answer, dict) else ["answer is not a JSON object"]
    things, surfaces = [], []
    for k, e in enumerate(src.get("things") if isinstance(src.get("things"), list) else []):
        if not isinstance(e, dict):
            bad.append(f"things[{k}] not an object")
            continue
        cls, where, rests = _qc_word(e.get("class")), _qc_word(e.get("where")), _qc_word(e.get("rests"))
        where = where.replace("_", "-") if isinstance(where, str) else where
        cnt = e.get("count", 1)
        why = [x for x, ok in (("class", cls in P.SC_CLASSES), ("where", where in P.QC_CELLS), ("rests", rests in P.SC_RESTS),
                               ("count", isinstance(cnt, int) and not isinstance(cnt, bool) and cnt >= 1),
                               ("noun", isinstance(e.get("noun"), str) and e["noun"].strip())) if not ok]
        if why:
            bad.append(f"things[{k}]: {', '.join(why)}")
            continue
        things.append({"word": sc_word(cls, e["noun"]), "class": cls, "noun": e["noun"].strip(), "where": where,
                       "rests": rests, "count": cnt})
    for k, e in enumerate(src.get("surfaces") if isinstance(src.get("surfaces"), list) else []):
        if not isinstance(e, dict):
            bad.append(f"surfaces[{k}] not an object")
            continue
        sf, pat, rep = _qc_word(e.get("surface")), _qc_word(e.get("pattern")), _qc_word(e.get("repeat"))
        why = [x for x, ok in (("surface", sf in P.SC_SURFACES), ("pattern", pat in P.SC_PATTERNS),
                               ("repeat", rep in P.SC_REPEAT)) if not ok]
        if why:
            bad.append(f"surfaces[{k}]: {', '.join(why)}")
            continue
        att = []
        for a in e.get("attached") if isinstance(e.get("attached"), list) else []:
            w = _qc_word(a.get("where")) if isinstance(a, dict) else None
            w = w.replace("_", "-") if isinstance(w, str) else w
            if isinstance(a, dict) and isinstance(a.get("noun"), str) and a["noun"].strip() and w in P.QC_CELLS:
                att.append({"word": sc_word("other", a["noun"]), "noun": a["noun"].strip(), "where": w})
            else:
                bad.append(f"surfaces[{k}].attached: entry without noun / where")
        surfaces.append({"surface": sf, "colour": str(e.get("colour") or ""), "pattern": pat, "repeat": rep, "attached": att})
    return {"things": things, "surfaces": surfaces, "bad": bad}


def sc_check_pair(answer) -> dict:
    """Code check of one pair answer -> {"things" (= missing + extra, for the re-ask size test), "missing",
    "extra", "surfaces", "photo_surfaces", "render_surfaces", "bad"}; entries checked by sc_check's own rules; a key that is
    absent = an empty list (no re-ask for 'nothing differs')."""
    src = answer if isinstance(answer, dict) else {}
    bad = [] if isinstance(answer, dict) else ["answer is not a JSON object"]
    m = sc_check({"things": src.get("missing") if isinstance(src.get("missing"), list) else [], "surfaces": []})
    x = sc_check({"things": src.get("extra") if isinstance(src.get("extra"), list) else [], "surfaces": []})
    sf = src.get("surfaces") if isinstance(src.get("surfaces"), list) else []
    side = {"photo": [], "render": []}
    for k, e in enumerate(sf):
        sd = _qc_word(e.get("side")) if isinstance(e, dict) else None
        if sd not in side:
            bad.append(f"surfaces[{k}]: side")
            continue
        side[sd].append(e)
    ps, rs = sc_check({"things": [], "surfaces": side["photo"]}), sc_check({"things": [], "surfaces": side["render"]})
    bad += [f"missing: {b}" for b in m["bad"]] + [f"extra: {b}" for b in x["bad"]] + ps["bad"] + rs["bad"]
    return {"things": m["things"] + x["things"], "missing": m["things"], "extra": x["things"],
            "surfaces": ps["surfaces"] + rs["surfaces"], "photo_surfaces": ps["surfaces"], "render_surfaces": rs["surfaces"],
            "bad": bad}


def sc_pair_compare(pair: dict) -> dict:
    """The model's own photo-vs-render difference per frame -> {matched, missing, extra, moved} (a count of n =
    n units); nothing is matched by word in code."""
    return {"matched": 0, "missing": [e for e in pair.get("missing") or [] for _ in range(int(e.get("count") or 1))],
            "extra": [e for e in pair.get("extra") or [] for _ in range(int(e.get("count") or 1))], "moved": []}


def sc_cell_surfaces(bg: dict, roll: int) -> dict[str, dict[str, float]]:
    """{upright cell name: {surface id: share}} of one frame from the qc_depth_pass(cells9=True) rows."""
    out: dict[str, dict[str, float]] = {}
    for sid, r in bg.items():
        for key, share in (r.get("cells9") or {}).items():
            c, rr = int(key[0]), int(key[1])
            out.setdefault(qc_cell((c + 0.5) / 3, (rr + 0.5) / 3, roll), {})[sid] = share
    return out


def sc_surface(cells: dict, cell: str, rests: str, floor_id: str, ceiling_id: str, walls) -> str | None:
    """The shell surface an entry belongs to: floor / ceiling by its rests word; a wall-fixed thing = the wall with the largest
    share of its cell; a thing on furniture (or a stage-4 entry, rests "") = the surface with the largest share of its cell."""
    if rests == "floor":
        return floor_id
    if rests == "ceiling":
        return ceiling_id
    share = cells.get(cell) or {}
    pool = {k: v for k, v in share.items() if k in walls} if rests == "wall" else share
    return max(pool, key=lambda k: (pool[k], k)) if pool else None


def sc_wall_of(word: str, bg: dict, roll: int, walls, floor_id: str, ceiling_id: str) -> str | None:
    """surface word of a list answer -> surface id: floor / ceiling, or the wall whose upright mean position falls in that
    third of the picture (largest share first)."""
    if word == "floor":
        return floor_id
    if word == "ceiling":
        return ceiling_id
    third = {"wall_left": 0, "wall_centre": 1, "wall_right": 2}[word]
    cand = [(r["frac"], w) for w, r in bg.items() if w in walls and min(2, int(qc_upright(r["u"], r["v"], roll)[0] * 3)) == third]
    return max(cand)[1] if cand else None


def sc_cover(rects: dict, cell: str) -> list[tuple[str, float]]:
    """Ids whose upright projected rect (stage-4 frames.json `rect`) overlaps the cell, with the overlap area, largest first."""
    c = _cell_rect(cell)
    out = []
    for i, r in (rects or {}).items():
        if r:
            a = max(0.0, min(r[2], c[2]) - max(r[0], c[0])) * max(0.0, min(r[3], c[3]) - max(r[1], c[1]))
            if a > 0:
                out.append((i, a))
    return sorted(out, key=lambda x: (-x[1], x[0]))


def sc_stub_empty(images, text, labels):
    """0-call stand-in list answer (dry run): nothing listed (NOT a judgement)."""
    return {"things": [], "surfaces": []}


SC_CELL_MIN_PTS = 20  # [arbitrary] non-shell depth pixels a 3 x 3 cell needs to give a place
SC_HEAD_M = 0.3  # units of one head noun this close = one unit
SC_SPLIT_M = 1.5          # [arbitrary] sightings of one word whose cell places are farther apart (xy, single link) = different things


def _boxes_meet(a, b) -> bool:
    """Two cell places [x, y, z, x10, y10, x90, y90] whose p10..p90 xy boxes overlap (a place without a box never meets)."""
    if len(a) < 7 or len(b) < 7:
        return False
    return a[3] <= b[5] and b[3] <= a[5] and a[4] <= b[6] and b[4] <= a[6]


def sc_split_units(units: dict, frames: dict) -> tuple[dict, list]:
    """Units are keyed by (kind, word) only, so two different monitors or cabinets were ONE unit. Each sighting's
    place = the median non-shell point of its 3 x 3 cell in its frame (qc_depth_pass cell_xyz, frames[f]["cellxyz"]); the
    sightings are joined when their places are <= SC_SPLIT_M apart in xy OR the p10..p90 xy boxes of their cells' things meet
    (POST-HOC: added after one development room split an air conditioner and a mirror, each one thing whose
    cell also holds other things) (single link: a chain of near places stays one thing,
    so one thing seen on different surfaces from different poses stays one unit). A unit with > 1 group becomes
    one unit per group (key (kind, word, k)); a sighting without a place joins the group with the most sightings. No place at
    all (frames without cellxyz) -> the unit is unchanged. -> (units, [{kind, word, groups: [{frames, place_xy}]}])."""
    import numpy as np
    out, log = {}, []
    for key, u in units.items():
        pl = [(frames.get(s["frame"]) or {}).get("cellxyz", {}).get(s["where"]) for s in u["seen"]]
        idx = [i for i, x in enumerate(pl) if x is not None]
        if len(idx) < 2:
            out[key] = u
            continue
        par = {i: i for i in idx}

        def root(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for a in idx:
            for b in idx:
                if a < b and (float(np.hypot(pl[a][0] - pl[b][0], pl[a][1] - pl[b][1])) <= SC_SPLIT_M or _boxes_meet(pl[a], pl[b])):
                    par[root(a)] = root(b)
        groups: dict = {}
        for i in idx:
            groups.setdefault(root(i), []).append(i)
        if len(groups) == 1:
            out[key] = u
            continue
        gl = sorted(groups.values(), key=lambda g: (-len(g), min(g)))
        for i, _ in enumerate(pl):
            if pl[i] is None:
                gl[0].append(i)
        entry = {"kind": u["kind"], "word": u["word"], "groups": []}
        for k, g in enumerate(gl):
            nu = {**u, "seen": [u["seen"][i] for i in sorted(g)], "instance": k + 1, "of_instances": len(gl)}
            xy = [pl[i][:2] for i in g if pl[i] is not None]
            nu["place_xy"] = [round(float(np.mean([p[0] for p in xy])), 2), round(float(np.mean([p[1] for p in xy])), 2)]
            out[(key[0], key[1], k + 1)] = nu
            entry["groups"].append({"frames": sorted({u["seen"][i]["frame"] for i in g}), "place_xy": nu["place_xy"]})
        log.append(entry)
    # "detector" and "ceiling detector" must not be two boxes for one detector: two
    # units of one kind whose words share the head noun (last word) and whose places are <= SC_HEAD_M apart are one unit
    # (the place = the mean of their sightings' cell places, the same evidence as above); the longer word is kept.
    def place(u):
        xy = [(frames.get(s_["frame"]) or {}).get("cellxyz", {}).get(s_["where"]) for s_ in u["seen"]]
        xy = [p[:2] for p in xy if p is not None]
        return (float(np.mean([p[0] for p in xy])), float(np.mean([p[1] for p in xy]))) if xy else None
    keys = sorted(out)
    gone = set()
    for i_, ka in enumerate(keys):
        for kb in keys[i_ + 1:]:
            if ka in gone or kb in gone or ka[0] != kb[0] or ka[1] == kb[1]:
                continue
            ua, ub = out[ka], out[kb]
            if ua["word"].split()[-1:] != ub["word"].split()[-1:]:
                continue
            pa, pb = place(ua), place(ub)
            if pa is None or pb is None or float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) > SC_HEAD_M:
                continue
            # POST-HOC (one development room merged 'table lamp' into 'floor lamp', both named by ONE stage-4 list):
            # one list that names both words in the same frame names two things -> never merged
            if {(s_["frame"], s_.get("source")) for s_ in ua["seen"]} & {(s_["frame"], s_.get("source")) for s_ in ub["seen"]}:
                continue
            keep_k, drop_k = (ka, kb) if len(ua["word"]) >= len(ub["word"]) else (kb, ka)
            out[keep_k] = {**out[keep_k], "seen": out[keep_k]["seen"] + out[drop_k]["seen"],
                           "merged_words": sorted({out[keep_k]["word"], out[drop_k]["word"]})}
            gone.add(drop_k)
            log.append({"kind": ka[0], "merged": [ua["word"], ub["word"]], "into": out[keep_k]["word"]})
    for k_ in gone:
        out.pop(k_, None)
    return out, log


SC_CONFIRM_FRAMES = 2     # [arbitrary] a stage-1 list row confirms a one-frame thing seen within +-2 capture frames
SC_CONFIRM_RULE = ("a 'missing' unit seen in ONE frame becomes a finding when a box-less row of the stage-1 list (another call, "
                   "another time) names the same word in a capture frame within +-SC_CONFIRM_FRAMES of it, and no other unit of "
                   "that word is already a finding (same word = the place split or a second sighting of a requested thing); the "
                   "row's nearby frames are added to the REQUEST's sightings only (where unknown; not to the stage-5 unit, whose frames are "
                   "QC frames) so the add step has >= 2 photos")


def sc_stage1_rows(path) -> list[dict]:
    """The box-less rows of a stage-1 list file (inventory_list.json "boxless"); path None -> the $LR_RGBD_SCENE input's
    list when it exists (seed_edit/rgbd_scene.folder, as seed_edit/run.boxless_list_requests reads it), else []."""
    from pathlib import Path as _P
    if path is None:
        try:
            from litereality_agent.pipeline.scene_init.ingest.seed_edit import rgbd_scene as RS
            from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
            path = (_P(RS.folder()) / W.PROPS_LIST_FILE) if RS.enabled() and RS.folder() else None
        except Exception:  # noqa: BLE001 - no input folder = no stage-1 list
            path = None
    if path is None or not _P(path).is_file():
        return []
    return [b for b in json.loads(_P(path).read_text()).get("boxless") or [] if isinstance(b, dict)]


def sc_confirm_single(units: dict, rows: list[dict]) -> list[dict]:
    """(A thing seen in one frame only is dropped by the
    >= SC_SEEN rule.) Marks a one-frame missing unit u["confirmed_by"] by the stage-1 list (SC_CONFIRM_RULE) and adds the
    confirming row's nearby frames to its sightings. -> log rows."""
    words_with_finding = {(k[0], k[1]) for k, u in units.items() if len({s["frame"] for s in u["seen"]}) >= SC_SEEN}
    log = []
    for key, u in units.items():
        fs = sorted({s["frame"] for s in u["seen"]})
        if u["kind"] != "missing" or len(fs) != 1 or (key[0], key[1]) in words_with_finding:
            continue
        f = fs[0]
        for b in rows:
            ws = {sc_word("other", b.get("kind") or "")} | {sc_word("other", n) for n in b.get("names") or []}
            bf = [int(x) for x in b.get("frames") or []]
            near = sorted(x for x in bf if abs(x - f) <= SC_CONFIRM_FRAMES and x != f)
            if u["word"] in ws and (near or f in bf):
                u["confirmed_by"] = {"source": "stage-1 list (box-less row)", "kind": b.get("kind"),
                                     "names": (b.get("names") or [])[:3], "frames": bf}
                u["extra_seen"] = [{"frame": x, "where": "", "source": "stage1_list"} for x in near[:2]]   # request only
                log.append({"word": u["word"], "frame": f, "added_frames": near[:2], "row": u["confirmed_by"]})
                break
    return log


SC_SECOND_MAX = 10  # second pair questions per stage-5 pass
SC_SECOND_RULE = ("a one-frame 'missing' unit that BOTH the pair answer and the stage-4 list of that frame name gets one more pair "
                  "question on the nearest capture frame outside the QC set (|g - f| from 3 to 30) where the unit's cell place "
                  "projects inside the photo and the depth there is that place (not hidden); one frame per unit, shared when "
                  "the same frame serves several units; at most SC_SECOND_MAX frames")


def sc_second_frames(t: dict, frames: dict, ids, views, F) -> dict:
    """{extra frame: [unit words]} for the second pair questions (SC_SECOND_RULE). 0 calls."""
    import numpy as np
    at = {int(f): j for j, f in enumerate(ids)}
    out: dict = {}
    for u in t.get("single_frame") or []:
        if u.get("kind") != "missing" or not {"lists", "stage4_photo_only"} <= {s_.get("source") for s_ in u["seen"]}:
            continue
        f = int(u["frames"][0])
        cell = next((s_["where"] for s_ in u["seen"] if s_.get("source") == "lists"), None)
        X = ((frames.get(f) or {}).get("cellxyz") or {}).get(cell)
        if X is None:
            continue
        X = np.asarray(X[:3], float)
        pick = None
        for dg in range(3, 31):
            for g in (f - dg, f + dg):
                if g in F or g not in at:
                    continue
                K = np.asarray(views["K"][at[g]], float)
                E = np.asarray(views["E"][at[g]], float)
                d = np.asarray(views["depth"][at[g]], float) / 1000.0
                pc = E @ np.r_[X, 1.0]
                if pc[2] <= 0.2:
                    continue
                h, w = d.shape
                uu, vv = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
                if not (0.1 * w <= uu <= 0.9 * w and 0.1 * h <= vv <= 0.9 * h):
                    continue
                dz = d[int(vv), int(uu)]
                if dz > 0 and abs(dz - pc[2]) > max(0.3, 0.15 * pc[2]):
                    continue
                pick = g
                break
            if pick is not None:
                break
        if pick is None:
            continue
        if pick not in out and len(out) >= SC_SECOND_MAX:
            continue
        out.setdefault(pick, []).append(u["word"])
    return out


def sc_aggregate(frames: dict[int, dict], items: dict, overlaps: list[dict], inventory: dict | None = None,
                 attempted: dict | None = None, stage1_rows: list | None = None) -> dict:
    """frames = {f: {"photo": sc_check, "render": sc_check, "cells": sc_cell_surfaces, "bg": qc_depth_pass row, "roll",
    "rects": {id: rect}, "category": {id: category}, "rows": stage-4 rows {id: row}, "s4": {"photo_only", "render_only"},
    "listed_bg": [ids]}} -> the scene table (module comment 1-5). attempted = {id: request id} already requested in this run."""
    import math

    from litereality_agent.pipeline.supervise import route as R
    from litereality_agent.pipeline.supervise import ledger as L

    fl, ce, walls = items["floor"]["id"], items["ceiling"]["id"], set(items["walls"])
    surf_ids = [fl, ce, *sorted(walls)]
    attempted = attempted or {}
    cat = {}
    for fr in frames.values():
        cat.update(fr["category"])
    dropped = {sc_word("other", it.get("name") or it.get("id")): it for it in (inventory or {}).get("items") or []
               if (it.get("keep") or {}).get("state") == "dropped"}
    # 1 units: per (kind, word, surface) the frames and the cells, from the stage-5 lists and from the stage-4 lists
    units: dict[tuple, dict] = {}

    def put(kind, word, surface, f, cell, src, entry):
        # one unit per (kind, word); the surface is kept per sighting (the same thing seen from two poses
        # can fall on different surfaces of its cells)
        u = units.setdefault((kind, word), {"kind": kind, "word": word, "seen": []})
        u["seen"].append({"frame": f, "where": cell, "source": src, "surface": surface,
                          "noun": entry.get("noun") or entry.get("kind") or word,
                          **({"note": entry["note"]} if entry.get("note") else {})})

    for f, fr in sorted(frames.items()):
        cmp = sc_pair_compare(fr.get("pair") or {})
        fr["compare"] = {"matched": cmp["matched"], "missing": len(cmp["missing"]), "extra": len(cmp["extra"]),
                         "moved": len(cmp["moved"])}
        for e in cmp["missing"]:
            put("missing", e["word"], sc_surface(fr["cells"], e["where"], e["rests"], fl, ce, walls), f, e["where"], "lists", e)
        for e in cmp["extra"]:
            put("extra", e["word"], sc_surface(fr["cells"], e["where"], e["rests"], fl, ce, walls), f, e["where"], "lists", e)
        for m in cmp["moved"]:
            e = m["photo"]
            put("moved", e["word"], sc_surface(fr["cells"], e["where"], e["rests"], fl, ce, walls), f, e["where"], "lists",
                {**e, "note": f"render at {m['render']['where']}"})
    # 2 stage-4 list entries (second evidence column): each gets exactly one closed reason (Z3)
    s4 = []
    for f, fr in sorted(frames.items()):
        for key, kind in (("photo_only", "missing"), ("render_only", "extra")):
            for e in fr["s4"].get(key) or []:
                where = e.get("where") if e.get("where") in _QC_CELLS_SET else "centre-middle"
                w = sc_word("other", e.get("kind", ""))
                same = [i for i, _ in sc_cover(fr["rects"], where) if sc_word(cat.get(i, "")) == w]
                row = {"frame": f, "list": key, "kind": e.get("kind", ""), "word": w, "where": where}
                if same:
                    row["reason"], row["ids"] = "matched_id_in_view", same
                elif w in dropped:
                    row["reason"], row["rule"] = "absent_by_rule", {"id": dropped[w].get("id"), **(dropped[w].get("keep") or {})}
                else:
                    sf = sc_surface(fr["cells"], where, "", fl, ce, walls)
                    row["surface"] = sf
                    joined = (kind, w) in units and any(s["source"] == "lists" for s in units[(kind, w)]["seen"])
                    row["reason"] = "joined" if joined else "pending"
                    put(kind, w, sf, f, where, "stage4_" + key, e)
                s4.append(row)
    # a unit whose sightings lie at different places is several things (sc_split_units)
    units, split_log = sc_split_units(units, frames)
    confirm_log = sc_confirm_single(units, stage1_rows or [])
    # 3 findings: >= SC_SEEN frames; the inventory column decides the id and the factor
    findings, single = [], []
    for key, u in sorted(units.items()):
        kind, w = key[0], key[1]
        fs = sorted({s["frame"] for s in u["seen"]})
        sfs = [s["surface"] for s in u["seen"] if s["surface"]]
        sf = max(sorted(set(sfs)), key=sfs.count) if sfs else None
        if len(fs) < SC_SEEN and not u.get("confirmed_by"):
            single.append({**u, "surface": sf, "frames": fs})
            continue
        fid = f"S-{len(findings):03d}"
        fnd = {"id": fid, **u, "surface": sf, "surfaces": sorted(set(sfs)), "frames": fs,
               "sources": sorted({s["source"] for s in u["seen"]})}
        same = {}
        for s in u["seen"]:
            for i, _ in sc_cover(frames[s["frame"]]["rects"], s["where"]):
                if sc_word(cat.get(i, "")) == w:
                    same.setdefault(i, []).append(s["frame"])
        rows = lambda i, key: [frames[f]["rows"].get(i, {}).get(key) for f in same.get(i, [])]   # noqa: E731
        target = None
        if kind == "missing":
            gone = [i for i in same if rows(i, "in_render").count("no") > rows(i, "in_render").count("yes")]
            seen = [i for i in same if i not in gone]
            if gone:
                target = (gone[0], "existence", f"in the photo, missing from the render ({u['word']})")
            elif seen:
                fnd["end"] = {"state": "disputed", "why": f"stage 4 sees {seen} in the render at these places"}
            elif w in dropped:
                fnd["end"] = {"state": "absent_by_rule", "rule": {"id": dropped[w].get("id"), **(dropped[w].get("keep") or {})}}
            else:
                payload = {"name": u["word"], "seen": [{"frame": s["frame"], "where": s["where"]} for s in u["seen"]]
                           + [{"frame": s["frame"], "where": s["where"]} for s in u.get("extra_seen") or []]}
                try:
                    L.check_existence_request({"object_ids": [], "type": "missing_extra", "owner": "seed",
                                               "frames": sorted({s["frame"] for s in payload["seen"]}), "existence": payload})
                    refusal = None
                except ValueError as exc:
                    refusal = str(exc)
                fnd["end"] = {"state": "still_wrong", "attempt": 0, "no_op": {"factor": "existence", "owner": "seed",
                              "step": "3b", "needs": R.QC_NO_OP_STEP["object"]["existence"][1]},
                              "existence_request": payload, "refused_by_ledger": refusal}
        elif kind == "extra":
            unseen = [i for i in same if rows(i, "in_photo").count("no") > rows(i, "in_photo").count("yes")]
            if unseen:
                target = (unseen[0], "extra", f"in the render, not in the photo ({u['word']})")
            elif same:
                fnd["end"] = {"state": "disputed", "why": f"stage 4 sees {sorted(same)} in the photo at these places"}
            else:
                cov: dict[str, float] = {}
                for s in u["seen"]:
                    for i, a in sc_cover(frames[s["frame"]]["rects"], s["where"]):
                        if i in items["objects"]:
                            cov[i] = cov.get(i, 0.0) + a
                if cov:
                    host = max(cov, key=lambda i: (cov[i], i))
                    target = (host, "shape_parts", f"the render shows a {u['word']} the photo does not have, inside the "
                                                   f"outline of this object (a piece of its mesh?)")
                else:
                    fnd["end"] = {"state": "still_wrong", "attempt": 0, "no_op": {"factor": "extra", "owner": "none",
                                  "step": "6", "needs": "a render-only thing with no object box at its place"}}
        else:
            if same:
                target = (sorted(same)[0], "moved", f"stands elsewhere in the render ({u['word']})")
            else:
                fnd["end"] = {"state": "still_wrong", "attempt": 0, "no_op": {"factor": "moved", "owner": "box", "step": "4a",
                              "needs": R.QC_NO_OP_STEP["object"]["moved"][1]}}
        if target:
            fnd["target"] = {"id": target[0], "factor": target[1], "phrase": target[2]}
        findings.append(fnd)
    from litereality_agent.pipeline.supervise import prompt as P
    box_only = []
    for o in overlaps:
        a, b = o["id"], o["with"]
        va, vb = (math.prod(items["objects"].get(x, {}).get("box", {}).get("size") or [0.0]) for x in (a, b))
        mover, other = (a, b) if (va, a) <= (vb, b) else (b, a)
        both = sorted(f for f, fr in frames.items() if mover in fr["rows"] and other in fr["rows"])
        ev = {x: {f: frames[f]["rows"][x].get("position_contact") for f in both} for x in (mover, other)}
        # The box check is the measurement, the photo says whether it shows (vision first): most AABB overlaps
        # are chairs tucked under desks and machines inside their host cabinet. No stage-4 frame naming a contact
        # difference of either id -> listed in overlap_box_only (never dropped), not a finding.
        if not any(v in P.DIFFERS for x in ev for v in ev[x].values()):
            box_only.append({"overlap": o, "photo_evidence": ev, "why": "no QC frame listing both names a contact difference"
                             if both else "no QC frame lists both"})
            continue
        findings.append({"id": f"S-{len(findings):03d}", "kind": "overlap", "word": "", "surface": None, "frames": both,
                         "sources": ["room_qc/validate.py check_overlaps"], "seen": [], "overlap": o, "photo_evidence": ev,
                         "target": {"id": mover, "factor": "overlap", "phrase": f"interpenetrates {other} ({o['detail']})"}})
    # 4 floor / walls / ceiling
    surfaces = {}
    for sid in surf_ids:
        listed = sorted(f for f, fr in frames.items() if sid in fr["listed_bg"])
        votes = {fac: {"ok": 0, "minor": 0, "major": 0, "cannot_see": 0, "fix": []} for fac in ("colour_material", "structure")}
        for f in listed:
            r = frames[f]["rows"].get(sid)
            if r:
                for fac in votes:
                    if r.get(fac) in votes[fac]:
                        votes[fac][r[fac]] += 1
                    if fac in (r.get("fix") or {}):
                        votes[fac]["fix"].append(f"f{f}: {r['fix'][fac]}")
        tex = {"texture_missing": [], "texture_overcopied": [], "attached_missing": {}, "attached_extra": {}}
        for f in listed:
            fr = frames[f]
            ph = {sc_wall_of(s["surface"], fr["bg"], fr["roll"], walls, fl, ce): s for s in fr["photo"]["surfaces"]}
            rn = {sc_wall_of(s["surface"], fr["bg"], fr["roll"], walls, fl, ce): s for s in fr["render"]["surfaces"]}
            p, r = ph.get(sid), rn.get(sid)
            if not (p and r):
                continue
            if p["pattern"] != "plain" and r["pattern"] == "plain":
                tex["texture_missing"].append(f)
            if r["repeat"] == "yes" and p["repeat"] == "no":
                tex["texture_overcopied"].append(f)
            for kind, A, B in (("attached_missing", p, r), ("attached_extra", r, p)):
                cnt = {}
                for x in A["attached"]:
                    cnt[x["word"]] = cnt.get(x["word"], 0) + 1
                for x in B["attached"]:
                    cnt[x["word"]] = cnt.get(x["word"], 0) - 1
                for w, n in cnt.items():
                    if n > 0:
                        tex[kind].setdefault(w, []).append(f)
        final = {fac: qc_final(v["ok"], v["minor"], v["major"]) for fac, v in votes.items()}
        majors = {}
        if final["colour_material"] == "major":
            majors["colour_material"] = votes["colour_material"]["fix"] or ["stage-4 colour / material major"]
        for key, phrase in (("texture_missing", "the photo shows a texture / pattern the render surface lacks"),
                            ("texture_overcopied", "the render repeats one texture patch over and over, the photo does not")):
            if len(tex[key]) >= SC_SEEN:
                majors.setdefault("colour_material", []).append(f"{phrase} (f{tex[key]})")
        if final["structure"] == "major":
            majors["structure"] = votes["structure"]["fix"] or ["stage-4 structure major"]
        for key, word in (("attached_missing", "missing"), ("attached_extra", "extra")):
            for w, fsx in sorted(tex[key].items()):
                if len(set(fsx)) >= SC_SEEN:
                    majors.setdefault("structure", []).append(f"{word} fixture on this surface: {w} (f{sorted(set(fsx))})")
        surfaces[sid] = {"frames": listed, "short": len(listed) < SC_SEEN, "votes": votes, "final": final,
                         "texture": tex, "major": majors}
    # 5 the stage-4-format table of the id-attached findings (input of route.qc_requests / orchestrate.fix_round)
    t_items, t_major, not_again = {}, [], []
    for fnd in findings:
        tg = fnd.get("target")
        if not tg:
            continue
        if tg["id"] in attempted:
            fnd["end"] = {"state": "still_wrong", "why": f"attempt used in this run ({attempted[tg['id']]}): one re-make per object"}
            not_again.append(fnd["id"])
            continue
        kind = "object" if tg["id"] in items["objects"] else "background"
        it = t_items.setdefault(tg["id"], {"kind": kind, "category": cat.get(tg["id"], ""), "frames": [], "factors": {}})
        it["frames"] = sorted(set(it["frames"]) | set(fnd["frames"]))
        it["factors"].setdefault(tg["factor"], {"final": "major", "major_frames": [], "findings": []})
        it["factors"][tg["factor"]]["major_frames"] = sorted(set(it["factors"][tg["factor"]]["major_frames"]) | set(fnd["frames"]))
        it["factors"][tg["factor"]]["findings"].append(fnd["id"])
    for sid, s in surfaces.items():
        for fac, fix in s["major"].items():
            it = t_items.setdefault(sid, {"kind": "background", "category": "surface", "frames": s["frames"], "factors": {}})
            it["factors"][fac] = {"final": "major", "major_frames": s["frames"], "findings": [f"surface:{sid}"], "fix": fix}
    for i, it in sorted(t_items.items()):
        for fac, v in sorted(it["factors"].items()):
            phrases = v.get("fix") or [next(f["target"]["phrase"] for f in findings if f["id"] == x) for x in v["findings"]]
            owner = (R.qc_route(i, fac, it["kind"], {}, v["major_frames"])["owner_stage"] if fac in R.QC_CAUSE
                     or (it["kind"] == "background" and fac in R.QC_CAUSE_BACKGROUND)
                     else {"extra": "seed", "moved": "box", "overlap": "box"}[fac])
            t_major.append({"id": i, "factor": fac, "frames": v["major_frames"], "fix": phrases, "owner_stage": owner,
                            "cause_owner": "scene qc", "findings": v["findings"]})
    for s in s4:
        if s["reason"] == "pending":
            hit = next((f["id"] for f in findings if f["kind"] in ("missing", "extra") and f["word"] == s["word"]
                        and s["frame"] in f["frames"]), None)
            s["reason"], s["finding"] = ("finding", hit) if hit else ("single_frame", None)
    return {"rule": f"finding = the same (kind, class word, surface) in >= {SC_SEEN} QC frames; photo / render entries match "
                    f"within {SC_NEAR} cell (arbitrary first choice)",
            "surfaces": surfaces, "findings": findings, "single_frame": single, "stage4_lists": s4,
            "items": t_items, "major": t_major, "not_again": not_again, "overlap_box_only": box_only,
            "short_surfaces": sorted(sid for sid, s in surfaces.items() if s["short"]),
            **({"single_frame_confirmed": {"rule": SC_CONFIRM_RULE, "confirmed": confirm_log}} if confirm_log else {}),
            **({"instance_split": {"rule": f"sightings of one word whose 3 x 3 cell places (median non-shell point) are > "
                                           f"{SC_SPLIT_M} m apart in xy (single link) = different things (sc_split_units)",
                                   "split": split_log}} if split_log else {})}


_QC_CELLS_SET = set(f"{h}-{v}" for v in ("top", "middle", "bottom") for h in ("left", "centre", "right"))


def sc_table_md(t: dict, head: str = "") -> str:
    """table.md of stage 5: surfaces (short ones marked), findings with owner / op status, stage-4 list closure, counts."""
    out = [head, "", f"Rule: {t['rule']}", "", "## Surfaces (floor / ceiling / walls)",
           "| surface | frames | short | colour_material | structure | texture missing f | over-copied f | major phrases |",
           "|---|---|---|---|---|---|---|---|"]
    for sid, s in t["surfaces"].items():
        out.append(f"| {sid} | {' '.join(map(str, s['frames']))} | {'SHORT' if s['short'] else ''} | {s['final']['colour_material']} | "
                   f"{s['final']['structure']} | {s['texture']['texture_missing']} | {s['texture']['texture_overcopied']} | "
                   + " / ".join(x for v in s["major"].values() for x in v).replace("|", "/") + " |")
    out += ["", "## Findings", "| id | kind | word | surface | frames | sources | target id / factor | end (id-less) |",
            "|---|---|---|---|---|---|---|---|"]
    for f in t["findings"]:
        tg = f.get("target") or {}
        out.append(f"| {f['id']} | {f['kind']} | {f['word']} | {f['surface']} | {' '.join(map(str, f['frames']))} | "
                   f"{', '.join(f['sources'])} | {tg.get('id', '-')} {tg.get('factor', '')} | "
                   f"{json.dumps(f.get('end'), ensure_ascii=False) if f.get('end') else '-'} |".replace("\n", " "))
    out += ["", "## Routing (route.qc_requests on the id-attached rows = the 6a fix path)"]
    for i in t.get("issues") or []:
        req = i["request"]
        out.append(f"- {i['object_id']}: " + (f"REQUEST {req['owner']} {req['op']} {req['factors']}" if req else "no request")
                   + ("; no-op " + "; ".join(f"{n['factor']} -> {n['owner']} step {n['step']}" for n in i["no_op"]) if i["no_op"] else ""))
    out += ["", "## Stage-4 list entries (second evidence column; one closed reason each)"]
    cnt = {}
    for s in t["stage4_lists"]:
        cnt[s["reason"]] = cnt.get(s["reason"], 0) + 1
    out.append("- " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    out += ["", "## counts", "```", json.dumps(t.get("counts"), ensure_ascii=False), "```"]
    return "\n".join(out) + "\n"


def sc_room_kind(room_dir) -> str:
    """Which room stage 5 judged, for its output: "built" = an authored room (realism_authoring/room: seed
    boxes + the author's props), "current" = stage 3's room (<scene>/appearance/room), "seed" = the seed
    room (scene_init/.../room_init/room), else "other"."""
    parts = Path(room_dir).parts
    return ("built" if "realism_authoring" in parts else "current" if "appearance" in parts else "seed" if "scene_init" in parts
            else "other")


def sceneqc(scene_dir, room, qc, out, *, capture=None, vision=None, concurrency: int = QC_CONCURRENCY, label: str = "",
            calls: bool = True, inventory: dict | None = None, placement: dict | None = None,
            recheck: dict | None = None, stage1_list=None) -> dict:
    """stage1_list = the stage-1 list file (inventory_list.json) whose box-less rows may confirm a
    one-frame finding (sc_confirm_single); None = <$LR_RGBD_SCENE input>/inventory_list.json when it exists, else none.
    Stage 5 on a room and the stage-4 output `qc` (its objqc dir: frames.json, compare/pairs, frames/*/checked.json) of the
    SAME room. Writes only under <out>/sceneqc/. vision = sync stub (images, text, labels) -> answer; None = the B2 channel.
    recheck (the 6a re-check of a stage-5 request) = {"from": the first sceneqc dir, "ids": changed ids, "pairs": a compare
    dir with the new pairs}: photo answers reused from the first pass, only render calls asked again on the frames of the
    findings of those ids; the returned table's items hold every asked (id, factor): major when the finding is still there,
    else ok."""
    from litereality_agent.pipeline.scene_init.layout.shell import read_room_py_shell
    from litereality_agent.pipeline.room_qc.validate import check_overlaps
    from litereality_agent.pipeline.supervise import prompt as P
    from litereality_agent.pipeline.supervise import route as R

    scene_dir, qc, t_all = Path(scene_dir), Path(qc), time.monotonic()
    room_dir, assets = qc_room(room)
    capture = Path(capture) if capture else scene_dir / "capture" / scene_dir.name
    q = Path(out) / "sceneqc"
    q.mkdir(parents=True, exist_ok=True)
    s4 = json.loads((qc / "frames.json").read_text())
    F = [int(f) for f in s4["frame_set"]["F"]]
    shell = read_room_py_shell(room_dir / "Room.py")
    layout = json.loads((assets / "room_layout.json").read_text())
    items = qc_items(shell, layout["objects"])
    ids, views = load_views(capture)
    at = {int(f): j for j, f in enumerate(ids)}
    sub = {k: [views[k][at[f]] for f in F] for k in ("K", "E", "depth")}
    cxyz: dict = {}
    _cells, bg = qc_depth_pass(shell, items["floor"]["id"], items["ceiling"]["id"], F, sub, cells9=True, cell_xyz=cxyz)
    first = Path(recheck["from"]) if recheck else None
    ev = stage1_evidence(scene_dir, stage1_list)  # the stage-1 list per pose
    keep = F
    if recheck:
        old = json.loads((first / "table.json").read_text())
        keep = sorted({f for x in old["findings"] if (x.get("target") or {}).get("id") in set(recheck["ids"]) for f in x["frames"]})
    pairs = Path(recheck["pairs"]) if recheck else qc / "compare"
    jobs, per = [], {}
    for f in F:
        e = next(x for x in s4["frames"] if int(x["frame"]) == f)
        chk = qc / "frames" / f"frame_{f:05d}" / "checked.json"
        c4 = json.loads(chk.read_text()) if chk.is_file() else {"rows": {}, "photo_only": [], "render_only": []}
        per[f] = {"roll": e["roll"], "rects": {k: v for k, v in (e.get("rect") or {}).items()},
                  "category": {r["id"]: r["category"] for r in e.get("objects") or []},
                  "listed_bg": [r["id"] for r in e.get("background") or []], "rows": c4.get("rows") or {},
                  "s4": {k: c4.get(k) or [] for k in ("photo_only", "render_only")}, "bg": bg.get(f, {}),
                  "cells": sc_cell_surfaces(bg.get(f, {}), e["roll"]),
                  "cellxyz": {qc_cell((int(k[0]) + 0.5) / 3, (int(k[1]) + 0.5) / 3, e["roll"]): x
                              for k, x in (cxyz.get(f) or {}).items()}}
        d = q / "frames" / f"frame_{f:05d}"
        (d / "image").mkdir(parents=True, exist_ok=True)
        src = pairs / "pairs" / f"pair_{f:05d}.png"
        halves = qc_pair_halves(pairs, f) if src.is_file() else None
        if f in keep and src.is_file() and halves:
            from PIL import Image
            grey = d / "image" / "_pair_person_grey.png"
            mk = [{"n": k + 1, "files": s1_masks(ev, i, f)} for k, i in enumerate(sorted((ev or {}).get("ids") or {}))
                  if s1_masks(ev, i, f)]  # the stage-1 own masks of this pose as contours (photo half)
            qc_outline_pair(src, grey, halves, [], person=capture / QC_PERSON_DIR / f"frame_{f:05d}.png", roll=e["roll"],
                            masks=mk)
            for side, img in (("photo", grey), ("render", src)):
                x0, y0, w, h = halves[side]
                Image.open(img).convert("RGB").crop((x0, y0, x0 + w, y0 + h)).save(d / "image" / f"{side}.png", compress_level=3)
            # both halves in one picture (photo people greyed), photo / render order kept
            xs = [halves[k][0] for k in ("photo", "render")] + [halves[k][0] + halves[k][2] for k in ("photo", "render")]
            ys = [halves[k][1] for k in ("photo", "render")] + [halves[k][1] + halves[k][3] for k in ("photo", "render")]
            Image.open(grey).convert("RGB").crop((min(xs), min(ys), max(xs), max(ys))).save(d / "image" / "pair.png",
                                                                                              compress_level=3)
            grey.unlink()
        if f in keep:  # ONE pair question per frame
            text = P.build_scene_pair(bool(halves and halves["photo"][0] <= halves["render"][0]), expected=s1_expected(ev, f))
            (d / "pair_prompt.txt").write_text(text)
            jobs.append({"frame": f, "side": "pair", "dir": d, "image": d / "image" / "pair.png", "text": text})
    (q / "frames.json").write_text(json.dumps(L._jsonable({
        "label": label, "room": str(room_dir), "room_kind": sc_room_kind(room_dir), "stage4": str(qc), "F": F,
        "asked_frames": keep,
        "params": {"SC_SEEN": SC_SEEN, "SC_NEAR": SC_NEAR, "QC_BG_FRAC": QC_BG_FRAC}, "mode": "pair",
        "frames": {f: {"roll": per[f]["roll"], "cells": per[f]["cells"], "cellxyz": per[f]["cellxyz"]} for f in F}}), indent=1))
    if not calls:
        return {"out": str(q), "calls": 0, "jobs": len(jobs)}
    if vision is None:
        from litereality_agent.agent.tools._vlm import vision as vision_call

        async def call(images, text, labels):
            return await vision_call(images, text, json_mode=True, labels=labels)
    else:
        async def call(images, text, labels):
            return vision(images, text, labels)
    n_calls = {"first": 0, "reask": 0, "errors": []}

    async def one(job, sem):
        lab = [f"capture frame {job['frame']}: " + {"photo": "photograph", "render": "render",
                                                     "pair": "photograph and render side by side"}[job["side"]]]
        check = sc_check_pair
        ans = None
        if not job["image"].is_file():
            n_calls["errors"].append(f"{job['frame']}/{job['side']}: no image")
        else:
            async with sem:
                try:
                    ans = await call([str(job["image"])], job["text"], lab)
                except Exception as exc:
                    n_calls["errors"].append(f"{job['frame']}/{job['side']}: {type(exc).__name__}: {exc}")
                n_calls["first"] += 1
        (job["dir"] / f"{job['side']}_answer_raw.json").write_text(json.dumps(ans, indent=1, ensure_ascii=False))
        chk = check(ans)
        if ans is not None and chk["bad"]:
            text = (job["text"] + "\nYour previous answer did not follow the format: " + "; ".join(chk["bad"][:12])
                    + ". Answer again for the same picture, every entry with every key.")
            (job["dir"] / f"{job['side']}_reask_prompt.txt").write_text(text)
            async with sem:
                try:
                    ans2 = await call([str(job["image"])], text, lab)
                except Exception as exc:
                    ans2 = None
                    n_calls["errors"].append(f"{job['frame']}/{job['side']} reask: {type(exc).__name__}: {exc}")
                n_calls["reask"] += 1
            (job["dir"] / f"{job['side']}_reask_raw.json").write_text(json.dumps(ans2, indent=1, ensure_ascii=False))
            chk2 = check(ans2)
            chk = chk2 if len(chk2["things"]) + len(chk2["surfaces"]) >= len(chk["things"]) + len(chk["surfaces"]) else chk
        (job["dir"] / f"{job['side']}_checked.json").write_text(json.dumps(chk, indent=1, ensure_ascii=False))
        per[job["frame"]][job["side"]] = chk

    async def run_all():
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        await asyncio.gather(*(one(j, sem) for j in jobs))

    asyncio.run(run_all())
    for f in F:
        if "pair" in per[f]:  # the pair answer feeds the same per-frame slots (surfaces per half)
            per[f]["photo"] = {"things": [], "surfaces": per[f]["pair"]["photo_surfaces"], "bad": per[f]["pair"]["bad"]}
            per[f]["render"] = {"things": [], "surfaces": per[f]["pair"]["render_surfaces"], "bad": []}
        if recheck and "photo" not in per[f]:
            p1 = first / "frames" / f"frame_{f:05d}" / "photo_checked.json"
            per[f]["photo"] = json.loads(p1.read_text()) if p1.is_file() else {"things": [], "surfaces": [], "bad": []}
        for side in ("photo", "render"):
            per[f].setdefault(side, {"things": [], "surfaces": [], "bad": ["not asked"]})
    frames = {f: per[f] for f in (keep if recheck else F)}
    overlaps = check_overlaps(layout["objects"]) if not recheck else []
    attempted = {}
    if L.requests_path(scene_dir).is_file():
        for r in L.requests(scene_dir):
            if r.get("op") == "regenerate" and not r["id"].startswith(L.CARRIED_PREFIX):
                for x in r.get("object_ids") or []:
                    attempted.setdefault(x, r["id"])
    t = sc_aggregate(frames, items, overlaps, inventory, attempted if not recheck else {}, stage1_rows=sc_stage1_rows(stage1_list))
    second = {}
    if not recheck and SC_SECOND_MAX > 0:  # second pair questions (see sc_second_frames)
        second = sc_second_frames(t, frames, ids, views, F)
    if second:
        from PIL import Image

        from litereality_agent.room_ops.rendering.room_render.render_vs_capture import _upright_roll
        cmp2 = q / "second" / "compare"
        cmp2.mkdir(parents=True, exist_ok=True)
        G = sorted(second)
        if _qc_render(capture, room_dir, assets, cmp2, G, cmp2.parent / "render.log"):
            raise RuntimeError(f"stage-5 second-frame render failed: {cmp2.parent / 'render.log'}")
        sub2 = {k: [views[k][at[g]] for g in G] for k in ("K", "E", "depth")}
        cx2: dict = {}
        _c2, bg2 = qc_depth_pass(shell, items["floor"]["id"], items["ceiling"]["id"], G, sub2, cells9=True, cell_xyz=cx2)
        jobs2 = []
        for g in G:
            roll = _upright_roll(capture, f"frame_{g:05d}")
            per[g] = {"roll": roll, "rects": {}, "category": {}, "listed_bg": [], "rows": {}, "s4": {"photo_only": [], "render_only": []},
                      "bg": bg2.get(g, {}), "cells": sc_cell_surfaces(bg2.get(g, {}), roll), "second_for": second[g],
                      "cellxyz": {qc_cell((int(k[0]) + 0.5) / 3, (int(k[1]) + 0.5) / 3, roll): x for k, x in (cx2.get(g) or {}).items()}}
            d = q / "frames" / f"frame_{g:05d}"
            (d / "image").mkdir(parents=True, exist_ok=True)
            src, halves = cmp2 / "pairs" / f"pair_{g:05d}.png", qc_pair_halves(cmp2, g)
            if not (src.is_file() and halves):
                continue
            grey = d / "image" / "_pair_person_grey.png"
            qc_outline_pair(src, grey, halves, [], person=capture / QC_PERSON_DIR / f"frame_{g:05d}.png", roll=roll)
            xs = [halves[k][0] for k in ("photo", "render")] + [halves[k][0] + halves[k][2] for k in ("photo", "render")]
            ys = [halves[k][1] for k in ("photo", "render")] + [halves[k][1] + halves[k][3] for k in ("photo", "render")]
            Image.open(grey).convert("RGB").crop((min(xs), min(ys), max(xs), max(ys))).save(d / "image" / "pair.png", compress_level=3)
            grey.unlink()
            text = P.build_scene_pair(halves["photo"][0] <= halves["render"][0])
            (d / "pair_prompt.txt").write_text(text)
            jobs2.append({"frame": g, "side": "pair", "dir": d, "image": d / "image" / "pair.png", "text": text})

        async def run_second():
            sem = asyncio.Semaphore(max(1, int(concurrency)))
            await asyncio.gather(*(one(j, sem) for j in jobs2))

        asyncio.run(run_second())
        for g in G:
            pr = per[g].get("pair") or {"missing": [], "extra": [], "photo_surfaces": [], "render_surfaces": [], "bad": ["not asked"]}
            per[g]["pair"] = pr
            per[g]["photo"] = {"things": [], "surfaces": pr["photo_surfaces"], "bad": pr["bad"]}
            per[g]["render"] = {"things": [], "surfaces": pr["render_surfaces"], "bad": []}
            frames[g] = per[g]
        t = sc_aggregate(frames, items, overlaps, inventory, attempted, stage1_rows=sc_stage1_rows(stage1_list))
        t["second_frames"] = {"rule": SC_SECOND_RULE, "frames": {g: second[g] for g in G}, "calls": len(jobs2)}
        fj = json.loads((q / "frames.json").read_text())
        fj["frames"].update({str(g): {"roll": per[g]["roll"], "cells": per[g]["cells"], "cellxyz": per[g]["cellxyz"],
                                      "second_for": second[g]} for g in G})
        fj["second_frames"] = G
        (q / "frames.json").write_text(json.dumps(L._jsonable(fj), indent=1))
    if recheck:   # the 6a re-check reading: every asked (id, factor) of the first pass, major when its finding is still there
        old_items = old["items"]
        new_items = {}
        for i in recheck["ids"]:
            if i not in old_items:
                continue
            it = json.loads(json.dumps(old_items[i]))
            it["frames"] = sorted(set(it["frames"]) & set(keep)) or it["frames"]
            for fac in it["factors"]:
                still = fac in ((t["items"].get(i) or {}).get("factors") or {})
                it["factors"][fac] = {**it["factors"][fac], "final": "major" if still else "ok"}
            new_items[i] = it
        t["items"] = new_items
    classes = L.run_classes(scene_dir)
    t["issues"] = R.qc_requests(t, classes, inventory, placement)
    idless = [f for f in t["findings"] if not f.get("target") and (f.get("end") or {}).get("no_op")]
    t["counts"] = {"frames": len(F), "asked_frames": len(keep), "calls": n_calls["first"] + n_calls["reask"],
                   "first_calls": n_calls["first"], "reask_calls": n_calls["reask"], "channel_errors": n_calls["errors"],
                   "findings": len(t["findings"]), "single_frame": len(t["single_frame"]),
                   "by_kind": {k: sum(1 for f in t["findings"] if f["kind"] == k) for k in (*SC_FINDING_KINDS, "overlap")},
                   "surfaces": len(t["surfaces"]), "short_surfaces": t["short_surfaces"],
                   "routed_requests": sum(1 for i in t["issues"] if i["request"]),
                   "issues_without_op": sum(1 for i in t["issues"] if not i["request"]),
                   "no_op_by_step": {s: sum(1 for i in t["issues"] for n in i["no_op"] if n["step"] == s)
                                     + sum(1 for f in idless if f["end"]["no_op"]["step"] == s)
                                     for s in sorted({n["step"] for i in t["issues"] for n in i["no_op"]}
                                                     | {f["end"]["no_op"]["step"] for f in idless})},
                   "idless_no_op": len(idless), "disputed": sum(1 for f in t["findings"] if (f.get("end") or {}).get("state") == "disputed"),
                   "absent_by_rule": sum(1 for f in t["findings"] if (f.get("end") or {}).get("state") == "absent_by_rule"),
                   "not_again": len(t["not_again"]), "overlap_box_only": len(t["overlap_box_only"]),
                   "vision": "stub (0 calls)" if vision is not None else "B2 channel (_vlm.vision)",
                   "wall_s": round(time.monotonic() - t_all, 1)}
    t["label"], t["frames"] = label, keep
    (q / "table.json").write_text(json.dumps(L._jsonable(t), indent=1, ensure_ascii=False))
    (q / "table.md").write_text(sc_table_md(t, f"# sceneqc table - {label or room_dir}"))
    return {"out": str(q), "table": t, "calls": t["counts"]["calls"]}


def main(argv=None) -> int:
    """python -m litereality_agent.pipeline.supervise.review objqc --scene <run>/<scan> --room <room dir | Room.glb> --out DIR"""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="supervise review modes that run standalone on a finished run")
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("objqc", help="per-frame spot-the-difference QC (prototype; writes only under --out)")
    a.add_argument("--scene", required=True, help="<run dir>/<scan name> of a finished run (read only)")
    a.add_argument("--room", required=True, help="room dir holding Room.py, or its room_preview/Room.glb (seed or author)")
    a.add_argument("--out", required=True, help="output dir, outside the run dir")
    a.add_argument("--capture", default=None, help="capture dir (default <scene>/capture/<scan name>)")
    a.add_argument("--label", default="")
    a.add_argument("--concurrency", type=int, default=QC_CONCURRENCY)
    a.add_argument("--prepare-only", action="store_true", help="frames, renders, outlined pairs and prompts only: 0 calls")
    a.add_argument("--stub", choices=("ok", "noisy"), default=None,
                   help="0-call stand-in answer (dry run): ok = every row ok; noisy = hash-drawn verdicts (qc_stub_noisy)")
    a.add_argument("--repeats", type=int, default=1, help="judge the room N times on the identical input (flip measure)")
    a.add_argument("--resume", action="store_true", help="reuse the pairs and stored first answers under --out")
    c = sub.add_parser("sceneqc", help="stage 5 scene QC: blind photo / render lists per stage-4 QC frame (writes only under --out)")
    c.add_argument("--scene", required=True)
    c.add_argument("--room", required=True)
    c.add_argument("--qc", required=True, help="the stage-4 objqc dir of the SAME room (frames.json, compare/pairs, frames/)")
    c.add_argument("--out", required=True)
    c.add_argument("--capture", default=None)
    c.add_argument("--label", default="")
    c.add_argument("--concurrency", type=int, default=QC_CONCURRENCY)
    c.add_argument("--prepare-only", action="store_true", help="images and prompts only: 0 calls")
    c.add_argument("--stub", choices=("empty",), default=None, help="0-call stand-in list answer (nothing listed)")
    o = ap.parse_args(argv)
    scene, out = Path(o.scene).resolve(), Path(o.out).resolve()
    if o.mode == "sceneqc":
        if out == scene.parent or scene.parent in out.parents:
            print(f"refused: --out {out} is inside the run dir {scene.parent}", file=sys.stderr)
            return 2
        if (out / "sceneqc" / "table.json").exists():
            print(f"not overwriting: {out / 'sceneqc' / 'table.json'}", file=sys.stderr)
            return 1
        inv = pl = None
        try:
            inv, pl = L.read_stage_file(scene, "inventory"), L.read_stage_file(scene, "placement")
        except (ValueError, RuntimeError) as exc:
            print(f"sceneqc: stage files not read ({exc}); no inventory column for dropped items", file=sys.stderr)
        res = sceneqc(scene, o.room, o.qc, out, capture=o.capture, vision=sc_stub_empty if o.stub else None,
                      concurrency=o.concurrency, label=o.label, calls=not o.prepare_only, inventory=inv, placement=pl)
        print(json.dumps((res.get("table") or {}).get("counts") or res, ensure_ascii=False))
        return 0
    if out == scene.parent or scene.parent in out.parents:
        print(f"refused: --out {out} is inside the run dir {scene.parent} (a finished run is never modified)", file=sys.stderr)
        return 2
    if (out / "objqc" / "table.json").exists():
        if not o.resume:
            print(f"not overwriting: {out / 'objqc' / 'table.json'} (--resume keeps it as table.attempt-N.json)", file=sys.stderr)
            return 1
        n = len(list((out / "objqc").glob("table.attempt-*.json")))   # an earlier pass (e.g. cut by an outage) is kept
        for f in [*(out / "objqc").glob("table.json"), *(out / "objqc").glob("table.md"), *(out / "objqc").glob("timing.json"),
                  *(out / "objqc").glob("table.rep*.json"), *(out / "objqc").glob("table.rep*.md")]:
            if ".attempt-" not in f.name:
                f.rename(f.with_name(f"{f.stem}.attempt-{n:02d}{f.suffix}"))
    stub = None
    if o.stub:
        def stub(images, text, labels):
            from litereality_agent import telemetry

            # one usage row per stand-in answer through the providers' own writer ($LR_USAGE_LOG=1 + $LITEREALITY_OUTPUT /
            # $LITEREALITY_SCAN, telemetry.model_usage): shows where a real call's row lands, marked as a stub
            telemetry.model_usage("objqc_stub", stub=o.stub, images=len(images), calls=0)
            return (qc_stub_ok if o.stub == "ok" else qc_stub_noisy)(images, text, labels)
    res = objqc(scene, o.room, out, capture=o.capture, vision=stub, concurrency=o.concurrency, label=o.label,
                calls=not o.prepare_only, resume=o.resume, repeats=o.repeats)
    fs, t = res["frames"], res["timing"]
    print(f"objqc {o.label or o.room}: {len(fs['F'])} frames (main {fs['main']}) = {t.get('calls_per_pass')} calls per pass "
          f"(<= {QC_ROWS_PER_CALL} object rows each), never visible {fs['never_visible']}, short after cap "
          f"{fs['short_after_cap']}, outlines missing {t.get('marks_missing')}; render {t.get('render_s')} s, outlines "
          f"{t.get('outline_s')} s, calls "
          f"{res['calls']} over {t.get('repeats', 0)} pass(es), pass-1 calls wall {t.get('calls_wall_s')} s, one-pass total "
          f"{t.get('total_wall_s')} s -> {res['out']}")
    return 0


if __name__ == "__main__":
    from litereality_agent.pipeline.runner import guarded_main  # code check around the step
    raise SystemExit(guarded_main(main, "supervise review"))
