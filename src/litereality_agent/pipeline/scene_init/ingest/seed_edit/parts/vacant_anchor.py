"""seed_edit parts: vacant-space anchor at the TRELLIS.2 sparse-structure decode. Switch LR_PARTS_VACANT_ANCHOR (env, read only
here), default off: off = no import-time or run-time effect anywhere (repair.py skips attempt 0, rule.knee_space exports nothing,
the inference.py hook is a null context). Used only by repair attempt 0 (repair.py), never as a category-wide rule.

Evidence = rule.knee_space only (rule.py): for each seat it fired on, the seat-owned samples it counted (keep_owned=True
export, nothing re-derived). Vacancy per fired seat = convex hull, in the table box's local xy, of those samples' table_samples
grid cells x the z span of the same cells, written as fractions of the table box (the box _place_in_box stretches the asset AABB
into). No number beyond knee_space's own (its grid, band, tolerances); no dilation, no extension below the band.

Apply (TRELLIS env; models/trellis/inference.py loads this file by path, so only stdlib + numpy are imported at module level):
the decoded sparse structure's occupied cells whose centre, as a fraction of the structure's own occupied AABB, lies in a vacancy
prism are dropped. Equivalent to `decoded &= ~mask` right before `argwhere` (TRELLIS.2 trellis2_image_to_3d.py): the
coords are filtered in argwhere order. The backend is not edited; pipeline.sample_sparse_structure is wrapped for one image.
Record per object -> <glb stem>.vacancy_applied.json next to the GLB; repair.py copies it into parts_qc_report.json.

Frame: grid cells are mapped to box fractions by spec["grid_to_box"] = the axis chain below INCLUDING the quarter
turns reconstruct/canon.py ($LR_TRELLIS_CANON) applied to the table's pipeline GLB, read from its record <glb>.canon.json
(asset_frame). VERSION 1 assumed no turn (grid i = box W), which mirrors / swaps the vacancy for a canon-turned table.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ENV = "LR_PARTS_VACANT_ANCHOR"
SIDECAR = ".vacancy.json"            # next to the reference png TRELLIS reads (service.py copies it with the png)
APPLIED = ".vacancy_applied.json"    # next to the GLB TRELLIS writes (inference.py hook)
VERSION = 2  # 2: spec carries grid_to_box (canon turns of the pipeline GLB); version-1 specs are refused (no turn known)

# AXIS CHAIN (read from code; not yet pinned by a TRELLIS run: coords dump vs the GLB AABB). Every step is a signed axis
# permutation, so the occupied AABB maps onto the AABB _place_in_box stretches over the box. Structure grid index (i, j, k) =
# coords[:, 1:4] -> TRELLIS mesh (x, y, z) = -0.5 + coords / R (trellis2_image_to_3d.py) -> glTF (x, z, -y) (o_voxel
# postprocess.py) -> canon turn x n, n from the GLB's canon record (reconstruct/canon.py TURN) -> Blender (x, -z, y)
# (asset_check.gltf_to_blender) -> box-local (W, D, up) = Blender (X, Y, Z) (asset_check.place_in_box = build_room.py).
GRID_TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])     # (i, j, k) -> (i, k, -j)
CANON_TURN = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])        # = reconstruct/canon.py TURN: (x, y, z) -> (z, y, -x)
GLTF_TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])   # (x, y, z) -> (x, -z, y)
AXIS = ("grid (i,j,k) -> box-local (W,D,up) = GLTF_TO_BLENDER @ CANON_TURN^n @ GRID_TO_GLTF, n = canon turns of the pipeline "
        "GLB (spec grid_to_box); n=0: i->+W, j->+D; n=1: j->-W, i->+D; k->up; fractions of the occupied AABB "
        "(chain read from code, unverified until one TRELLIS run)")


def grid_to_box(turns: int) -> list[list[int]]:
    """Signed permutation: TRELLIS structure grid axes -> box-local (W, D, up) axes for a GLB turned `turns` canon turns."""
    M = GLTF_TO_BLENDER @ np.linalg.matrix_power(CANON_TURN, int(turns) % 4) @ GRID_TO_GLTF
    return M.astype(int).tolist()


def box_fractions(f: np.ndarray, M) -> np.ndarray:
    """Fractions of the occupied AABB along grid axes (N, 3) -> fractions along box-local (W, D, up) under M = grid_to_box(n)."""
    M = np.asarray(M)
    if (M.shape != (3, 3) or not np.isin(M, (-1, 0, 1)).all() or (np.abs(M).sum(0) != 1).any()
            or (np.abs(M).sum(1) != 1).any() or M[2].tolist() != [0, 0, 1]):
        raise ValueError(f"grid_to_box {M.tolist()} is not a signed axis permutation keeping grid k = up")
    g = np.empty_like(np.asarray(f, float))
    for a in range(3):
        c = int(np.flatnonzero(M[a])[0])
        g[:, a] = f[:, c] if M[a, c] > 0 else 1.0 - f[:, c]
    return g


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ---- LR side (pipeline env): knee_space evidence -> vacancy spec ----
def _hull(P: np.ndarray) -> np.ndarray:
    """2D convex hull, counter-clockwise, no repeated end point (Andrew's monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in P})
    if len(pts) < 3:
        return np.asarray(pts, float)

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(pts), half(pts[::-1])
    return np.asarray(lo[:-1] + up[:-1], float)


def asset_frame(glb) -> dict:
    """Canon turns between TRELLIS's output and the pipeline GLB `glb`, from reconstruct/canon.py's record <glb>.canon.json (the
    TRELLIS asset-frame owner): walk the records back from the GLB's current md5, one TURN per rotated
    record. No record: $LR_TRELLIS_CANON off -> 0 turns (TRELLIS's own frame); on -> raise (flow.py / repair.make_check run
    canon on every table GLB before this). No record describes the current GLB -> raise (frame unknown, never guessed)."""
    from litereality_agent.pipeline.scene_init.reconstruct import canon as C
    glb = Path(glb)
    cur = C.md5_bytes(glb.read_bytes())
    side = glb.with_name(glb.name + C.SIDECAR)
    out = {"glb": str(glb), "glb_md5": cur, "canon_record": str(side) if side.is_file() else None}
    if not side.is_file():
        if C.enabled():
            raise FileNotFoundError(f"{side} missing while {C.ENV}=1: the asset frame of {glb.name} is unknown")
        return {**out, "turns": 0, "source": f"no canon record, {C.ENV} off: TRELLIS output frame"}
    hist = json.loads(side.read_text())["records"]
    turns, used = 0, []
    for i in range(len(hist) - 1, -1, -1):
        r = hist[i]
        if r.get("out_md5") != cur:
            continue
        used.append(i)
        if r.get("rotate"):
            if r.get("turn") != C.TURN:
                raise ValueError(f"{side} record {i}: turn {r.get('turn')!r} != canon.TURN {C.TURN!r}")
            turns += 1
            cur = r["in_md5"]
    if not used:
        raise ValueError(f"{side}: no record describes {glb.name} (md5 {out['glb_md5']}); the asset frame is unknown")
    return {**out, "turns": turns, "records_used": used[::-1], "source": "canon record chain"}


def vacancy(knee: dict, box: dict, frame: dict) -> dict | None:
    """knee_space record (made with keep_owned=True) + the table box + asset_frame(pipeline GLB) -> vacancy spec, or None when
    knee_space did not fire. Raises when a fired seat has no exported samples (the switch was off when knee_space ran): never
    silently anchor nothing."""
    from ..evidence import _local
    fired = [s for s in (knee or {}).get("seats", []) if s.get("fired")]
    if not fired:
        return None
    W, D, H = (float(x) for x in box["size"])
    prisms = []
    for s in fired:
        if "owned_samples" not in s:
            raise KeyError(f"knee_space seat {s.get('seat')} has no owned_samples: run rule.decide_tables(keep_owned=True)")
        L = _local(np.asarray(s["owned_samples"], float), box)        # box-local x (W), y (D), z - centre z
        cell = np.asarray(s["sample_cell_m"], float)
        n = np.rint(np.array([W, D, H]) / cell).astype(int)            # table_samples' (nx, ny, nz): its cells tile the box
        idx = np.rint((L + [W / 2, D / 2, H / 2]) / cell - 0.5).astype(int)   # each sample's grid cell (exact integers)
        if (idx < 0).any() or (idx >= n).any() or not np.allclose(L, (idx + 0.5) * cell - [W / 2, D / 2, H / 2]):
            raise ValueError(f"knee_space seat {s['seat']}: owned samples are not on the table_samples grid of this box")
        corners = np.concatenate([np.c_[idx[:, 0] + dx, idx[:, 1] + dy] for dx in (0, 1) for dy in (0, 1)]) / n[:2]
        hull = _hull(corners)                                           # cell corners as box fractions, within [0, 1]
        prisms.append({"seat": s["seat"], "n_owned": int(len(L)), "hull_frac_xy": hull.tolist(),
                       "z_frac": [float(idx[:, 2].min() / n[2]), float((idx[:, 2].max() + 1) / n[2])]})
    n_turns = int(frame["turns"])
    spec = {"version": VERSION, "frame": "table box fractions: x = W (wdir), y = D (ddir), z = up from the box bottom",
            "box": {"center": [float(x) for x in box["center"]], "size": [W, D, H], "yaw": float(box["yaw"])},
            "asset_frame": frame, "asset_turns": n_turns, "grid_to_box": grid_to_box(n_turns),
            "evidence": "rule.knee_space seat-owned samples (fired seats), table_samples grid cells", "prisms": prisms}
    spec["sha256"] = _sha(spec)
    return spec


def asset_key(key: str, spec: dict) -> str:
    """The vacancy hash is part of the asset id (GLB name), so no cached / shared-dir mesh is ever reused for it."""
    return f"{key}__va_{spec['sha256'][:12]}"


def write_sidecar(png, spec: dict) -> Path:
    p = Path(png).with_suffix(SIDECAR)
    if p.exists():
        raise FileExistsError(f"{p} exists (never overwritten)")
    p.write_text(json.dumps(spec, indent=1))
    return p


def read_applied(glb) -> dict:
    """The hook's record for one GLB; missing -> the anchor was NOT applied (raise, never adopt an unanchored mesh as attempt 0)."""
    p = Path(glb).with_suffix(APPLIED)
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: the vacant anchor was not applied in the TRELLIS process "
                                f"({ENV} not inherited, or inference.py of another tree)")
    return json.loads(p.read_text())


# ---- TRELLIS side (numpy only): structure cells -> mask ----
def cell_mask(ijk: np.ndarray, prisms: list[dict], grid_to_box_m) -> tuple[np.ndarray, dict]:
    """ijk (N, 3) occupied cell indices of ONE structure -> (bool (N,) cells to drop, info). grid_to_box_m = spec["grid_to_box"]
    (AXIS above)."""
    ijk = np.asarray(ijk, np.int64)
    lo, hi = ijk.min(axis=0), ijk.max(axis=0)
    f = box_fractions((ijk + 0.5 - lo) / (hi + 1 - lo), grid_to_box_m)   # cell centre, fraction of the occupied AABB, box axes
    drop = np.zeros(len(ijk), bool)
    per = []
    for pr in prisms:
        V = np.asarray(pr["hull_frac_xy"], float)
        z0, z1 = pr["z_frac"]
        m = (f[:, 2] >= z0) & (f[:, 2] <= z1)
        if len(V) >= 3:
            E = np.roll(V, -1, axis=0) - V
            for (ex, ey), (vx, vy) in zip(E, V):            # inside a CCW convex polygon: left of (or on) every edge
                m &= ex * (f[:, 1] - vy) - ey * (f[:, 0] - vx) >= 0
        else:                                               # degenerate hull (cannot happen for cells with area)
            m &= False
        per.append({"seat": pr.get("seat"), "n_cells": int(m.sum())})
        drop |= m
    return drop, {"aabb_lo": lo.tolist(), "aabb_hi": hi.tolist(), "grid_to_box": np.asarray(grid_to_box_m).tolist(),
                  "per_prism": per}


def filter_coords(coords, spec: dict, resolution: int):
    """coords (N, 4) [batch, i, j, k] int tensor (argwhere order) -> (kept coords, record). Raises if a structure empties."""
    import torch
    if spec.get("version") != VERSION or "grid_to_box" not in spec:
        raise ValueError(f"vacancy spec version {spec.get('version')} (need {VERSION} with grid_to_box): asset frame unknown")
    c = coords.detach().cpu().numpy()
    keep = np.ones(len(c), bool)
    per_b = []
    for b in np.unique(c[:, 0]):
        sel = np.flatnonzero(c[:, 0] == b)
        drop, info = cell_mask(c[sel, 1:4], spec["prisms"], spec["grid_to_box"])
        keep[sel[drop]] = False
        rest = c[sel[~drop], 1:4]
        if not len(rest):
            raise RuntimeError(f"vacant anchor would remove every structure cell (batch {int(b)}); spec {spec['sha256'][:12]}")
        info.update({"batch": int(b), "n_before": int(len(sel)), "n_removed": int(drop.sum()), "n_after": int(len(rest)),
                     "aabb_after_lo": rest.min(axis=0).tolist(), "aabb_after_hi": rest.max(axis=0).tolist()})
        info["aabb_changed"] = info["aabb_after_lo"] != info["aabb_lo"] or info["aabb_after_hi"] != info["aabb_hi"]
        per_b.append(info)
    kept = coords[torch.from_numpy(keep).to(coords.device)]
    return kept, {"resolution": int(resolution), "n_removed": int((~keep).sum()), "per_batch": per_b}


@contextlib.contextmanager
def _apply(pipeline, sidecar: Path, output_path):
    spec = json.loads(Path(sidecar).read_text())
    body = {k: v for k, v in spec.items() if k != "sha256"}
    if _sha(body) != spec.get("sha256"):
        raise ValueError(f"{sidecar}: sha256 does not match its content")
    rec_path = Path(output_path).with_suffix(APPLIED)
    rec = {"sidecar": str(sidecar), "vacancy_sha256": spec["sha256"], "axis": AXIS, "asset_turns": spec.get("asset_turns"),
           "grid_to_box": spec.get("grid_to_box"), "calls": []}
    had = "sample_sparse_structure" in vars(pipeline)
    orig = pipeline.sample_sparse_structure

    def wrapped(cond, resolution, *a, **k):
        kept, r = filter_coords(orig(cond, resolution, *a, **k), spec, resolution)
        rec["calls"].append(r)
        rec["n_removed"] = sum(x["n_removed"] for x in rec["calls"])
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(rec, indent=1))
        print(f"  [vacant-anchor] {Path(output_path).stem}: removed {r['n_removed']} structure cell(s) at {resolution}^3", flush=True)
        return kept

    pipeline.sample_sparse_structure = wrapped
    try:
        yield rec
    finally:
        if had:
            pipeline.sample_sparse_structure = orig
        else:
            del pipeline.sample_sparse_structure
    if not rec["calls"]:
        raise RuntimeError(f"vacant anchor for {output_path}: sample_sparse_structure was never called (hook missed)")


def applied(pipeline, image_path, output_path):
    """Hook for models/trellis/inference.py generate(): a null context unless the switch is on AND <image>.vacancy.json exists."""
    if not enabled():
        return contextlib.nullcontext()
    side = Path(image_path).with_suffix(SIDECAR)
    if not side.is_file():
        return contextlib.nullcontext()
    return _apply(pipeline, side, output_path)
