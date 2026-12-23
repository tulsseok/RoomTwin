"""seed_edit parts: scan part tests for tables + CPSS over view blocks. MEASUREMENT ONLY: CPU, no model call.

Hypotheses = the closed part list below. Scan tests exist for two parts;
doors / drawers have none and always go to the per-view VLM question as "undetermined".

Evidence = frame-A depth exactly as the audit reads it (surfaces.frames_a + surfaces.fuse frames; audit/blocks.py blocks):
per sample point and per view, query's counts (surfaces.query; copied per frame below) plus one more count,
n_see (see-through test). All counts add over frames, so a half-scan's counts are the sum of its blocks' counts (as blocks.py).

Samples: the box footprint on the audit column grid (GRID_M = surfaces.CLUSTER_VOXEL_M 5 cm; copied from
audit/blocks.py column_samples) x layers of the box z grid inside the band "under the top":
  band = [max(box bottom, floor_d + TT_Z_MIN_ABOVE_FLOOR_M), min(box top, z_top - FREE_TOL_M)]
  floor_d = audit/blocks.py floor_depth; TT_Z_MIN_ABOVE_FLOOR_M = 0.30 (the under-top band);
  z_top = audit/candidates.py measured_top (None -> box top, recorded); upper end z_top - FREE_TOL_M for the reason
  blocks.py gives for its floor end: query labels a sample occupied when the depth is within FREE_TOL_M of it, so the top
  itself never makes a band sample occupied.
Testable sample: farther than FREE_TOL_M from every other box of the same objects.pkl (evidence.in_box grown by FREE_TOL_M)
  and from the room shell (audit/candidates.py shell_distance): inside another box the evidence is that box's, and within
  FREE_TOL_M query cannot tell the neighbour's / wall's surface from a part. Non-testable samples count as unknown.

Per-sample labels on a half (summed counts):
  legs   query's rule (audit/blocks.py labels = surfaces.query): seen = n_free + n_occ > 0, occupied = seen & n_occ >= n_free.
  panel  the same rule with n_free replaced by n_see: seen = n_see + n_occ > 0, occupied = seen & n_occ >= n_see.
see-through (one view, one sample): query-free (depth - sample depth >= FREE_TOL_M) AND the depth point
  (sample ray scaled to the measured depth) lies beyond the box: outside the box grown by FREE_TOL_M, or on the floor
  (z <= floor_d + FREE_TOL_M, blocks.py floor rule) or the shell (shell_distance < FREE_TOL_M) AND, where the object has
  GroundingDINO+SAM instances, the pixel is not in the object's instance mask of that view.
  Instances of the object = MaskClustering instances with more than half of their points inside the box (majority, the
  0.5 rule below); none -> the mask term is unavailable and the test is depth-only (recorded per table).

leg_count (one half): "separate occupied supports under the top". 3-D components (26-connected) of testable occupied
  samples; a support = a component touching both the lowest and the highest band layer (connects the floor side to the top:
  a bin standing on the floor or a part hanging from the top is not one). Count = 2-D components (8-connected) of the
  supports' samples in the lowest layer (two legs joined by a panel higher up stay 2; a side panel reaching the floor = 1,
  the part-list note below). Determined only if the unknown samples cannot change the count: every unknown lowest-layer sample has
  support samples of exactly one lowest-layer component in its 8-neighbourhood, and no non-support component with
  lowest-layer samples touches (26) an unknown band sample. 0 supports -> undetermined (0 is not in the closed list).
modesty_panel (one half): "an occupied plane under the top", tested with the strip rule of surfaces.py (two-sided top extent)
  on vertical row planes: rows along the box's short axis, each plane = all samples at that row (long axis x
  band). A plane is observed iff its seen testable samples >= 0.5 of ALL its samples; it is free iff #see-through >
  #occupied, else occupied. present = some observed plane is occupied; absent = every plane is observed and free;
  else undetermined (a panel could stand in an unobserved plane).
CPSS: cpss.pairs (all 126 complementary pairs of the 10 blocks, 252 halves). Pi(v) = share of halves deciding v, Pi~(v) =
  share of pairs with both halves deciding v. commit(): v iff Pi(v) >= tau, tau in (1/2, 1] (at most one v passes); tau None
  -> nothing (cpss.commit's rule). tau comes from the structure calibration; its transfer to parts is an assumption.

Constants: none new. GRID_M, FREE_TOL_M, TT_Z_MIN_ABOVE_FLOOR_M, SEEN_FRAC = 0.5 and the
majority rule = surfaces.py; N_BLOCKS cpss/blocks (arbitrary). Connectivities 26 / 8 = full neighbourhoods (as
audit/candidates.py components).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .. import surfaces as S
from ..audit import blocks as B
from ..audit import candidates as C
from ..audit import cpss
from ..evidence import in_box, seed_boxes

# ---- closed part list ----
NOT_VISIBLE = "not_visible"
UNDECIDED = "undecided"
LEG_VALUES = ["1", "2", "3", "4", "5", "6", "7_or_more"]  # (arbitrary) closed list for the leg count
PARTS = {
    "table": [
        ("leg_count", LEG_VALUES,
         "number of separate floor supports of the table (each leg = 1; a solid side panel reaching the floor = 1; "
         "one central pedestal/column = 1). Answer not_visible if this photo does not show enough of the base to "
         "count them"),
        ("modesty_panel", ["present", "absent"],
         "a vertical panel under the tabletop spanning between the supports (front/back privacy panel)"),
        ("doors", ["present", "absent"], "hinged or sliding doors on the table (e.g. a cabinet under the top)"),
        ("drawers", ["present", "absent"], "drawers on the table"),
        # Rigid TRELLIS desks: the reference gets the knee side from scan evidence. Scan-only item (SCAN_ONLY): "open" when
        # knee_space() fires, else not_visible; never asked per view. "closed" = what a mesh shows when it fills the knee volume
        # (asset_check region "knee", mesh extra).
        ("knee_space", ["open", "closed"],
         "the leg room under the tabletop where a seat tucks in: open (no shelf, drawer unit or panel in it) or closed"),
    ],
}
SCAN_TESTED = ("leg_count", "modesty_panel")
KNEE = "knee_space"
SCAN_ONLY = (KNEE,)   # decided by the scan rule alone (knee_space below); not_visible when it does not fire; no per-view question
NO_SCAN_TEST = "no scan test (only legs, panel, see-through have one) -> per-view VLM question"

GRID_M = B.GRID_M  # = surfaces.CLUSTER_VOXEL_M
SEEN_FRAC = 0.5  # as surfaces.py: a strip is observed iff seen >= 0.5
N_BLOCKS = cpss.N_BLOCKS          # (arbitrary) 2M, M = 5
_ST3 = np.ones((3, 3, 3), bool)   # 26-neighbourhood
_ST2 = np.ones((3, 3), bool)      # 8-neighbourhood

PARAMS = {
    "grid_m": {"value": GRID_M, "source": "surfaces.CLUSTER_VOXEL_M = audit/blocks.py GRID_M"},
    "band_low": {"value": f"floor_d + {S.TT_Z_MIN_ABOVE_FLOOR_M}", "source": "TT_Z_MIN_ABOVE_FLOOR_M"},
    "band_high": {"value": f"z_top - {S.FREE_TOL_M}", "source": "FREE_TOL_M, blocks.py band-end rule"},
    "free_tol_m": {"value": S.FREE_TOL_M, "source": "query tolerance; also box growth / floor / shell / ownership"},
    "seen_frac": {"value": SEEN_FRAC, "source": "surfaces.py (two-sided top extent)"},
    "majority": {"value": "#free > #occupied -> free", "source": "surfaces.py _strip_labels"},
    "instance_share": {"value": "> 0.5 of instance points in the box", "source": "majority (same 0.5 rule)"},
    "n_blocks": {"value": N_BLOCKS, "source": "cpss.N_BLOCKS (arbitrary)"},
}


# ---- samples ----
def table_samples(box: dict, floor_d: float, z_top: float, g: float = GRID_M) -> dict:
    """Footprint columns x band layers. # copied from audit/blocks.py (column_samples grid, _n_own, _world); band
    changed to the under-top band (module doc). -> {"samples" (N, 3) world, "shape" (nx, ny, nz), "band", "long_axis"}."""
    W, D, H = (float(s) for s in box["size"])
    z0 = float(box["center"][2]) - H / 2
    z1 = z0 + H
    nx, ny, nz = B._n_own(W, g), B._n_own(D, g), B._n_own(H, g)
    cx = (np.arange(nx) + 0.5) * W / nx - W / 2; cy = (np.arange(ny) + 0.5) * D / ny - D / 2; cz = z0 + (np.arange(nz) + 0.5) * H / nz
    lo, hi = max(z0, floor_d + S.TT_Z_MIN_ABOVE_FLOOR_M), min(z1, z_top - S.FREE_TOL_M)
    cz = cz[(cz >= lo) & (cz <= hi)]
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
    pts = S._world(box, X.ravel(), Y.ravel(), Z.ravel()) if len(cz) else np.zeros((0, 3))
    return {"samples": np.asarray(pts, float), "shape": (nx, ny, len(cz)), "band": [round(lo, 4), round(hi, 4)],
            "layers_z": [round(float(z), 4) for z in cz], "long_axis": 0 if W >= D else 1}


def testable(samples: np.ndarray, name: str, boxes: dict, shell: dict | None) -> tuple[np.ndarray, dict]:
    """-> (bool [N], counts of non-testable samples by reason). Ownership: within FREE_TOL_M of another box of the prior
    (inside included) / of the room shell (module doc)."""
    other = np.zeros(len(samples), bool)
    for n in sorted(boxes):
        if n != name:
            other |= in_box(samples, boxes[n], S.FREE_TOL_M)
    near_shell = C.shell_distance(samples, shell) < S.FREE_TOL_M
    ok = ~other & ~near_shell
    return ok, {"other_box": int(other.sum()), "near_shell": int((near_shell & ~other).sum())}


# ---- per-view evidence ----
def frame_obs(pts: np.ndarray, K: np.ndarray, E: np.ndarray, D: np.ndarray, tol: float = S.FREE_TOL_M) -> dict:
    """One view. # copied from surfaces.py (query loop body); kept: continuous pixel coords, camera points
    and the measured depth for the see-through test."""
    P = np.c_[pts, np.ones(len(pts))]
    h, w = D.shape
    pc = P @ E.T
    zc = pc[:, 2]
    ok = zc > 1e-3
    uf = np.full(len(pts), np.nan); vf = np.full(len(pts), np.nan)
    uf[ok] = K[0, 0] * pc[ok, 0] / zc[ok] + K[0, 2]
    vf[ok] = K[1, 1] * pc[ok, 1] / zc[ok] + K[1, 2]
    u = np.full(len(pts), -1); v = np.full(len(pts), -1)
    u[ok] = np.round(uf[ok]).astype(int)
    v[ok] = np.round(vf[ok]).astype(int)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    m = np.zeros(len(pts)); m[ok] = D[v[ok], u[ok]] / 1000.0
    ok &= m > 0
    return {"free": ok & (m - zc >= tol), "occ": ok & (np.abs(m - zc) < tol), "m": m, "zc": zc, "pc": pc, "uf": uf, "vf": vf,
            "wh": (w, h)}


def see_through(o: dict, E: np.ndarray, box: dict, floor_d: float, shell: dict | None, mask) -> np.ndarray:
    """See-through test, one view: query-free samples whose depth point lies beyond the box (outside it grown by FREE_TOL_M, or
    on the floor / shell) and whose pixel is not in the object's instance mask. mask: None = no mask term (no instance:
    depth-only), False = the object has no mask in this view (absent everywhere), bool (Hc, Wc) array = its mask."""
    see = np.zeros(len(o["free"]), bool)
    idx = np.flatnonzero(o["free"])
    if not len(idx):
        return see
    s = (o["m"][idx] / o["zc"][idx])[:, None]
    Xc = np.c_[o["pc"][idx, :3] * s, np.ones(len(idx))]
    Xw = (Xc @ np.linalg.inv(E).T)[:, :3]
    bg = ~in_box(Xw, box, S.FREE_TOL_M) | (Xw[:, 2] <= floor_d + S.FREE_TOL_M)
    rest = np.flatnonzero(~bg)
    if len(rest) and shell is not None:
        bg[rest] = C.shell_distance(Xw[rest], shell) < S.FREE_TOL_M
    if isinstance(mask, np.ndarray):
        Hc, Wc = mask.shape
        w, h = o["wh"]
        # depth px -> colour px: inverse of surfaces.cam_depth's half-pixel-centre scaling (surfaces.py)
        uc = np.round((o["uf"][idx] + 0.5) * Wc / w - 0.5).astype(int)
        vc = np.round((o["vf"][idx] + 0.5) * Hc / h - 0.5).astype(int)
        inside = (uc >= 0) & (uc < Wc) & (vc >= 0) & (vc < Hc)
        hit = np.zeros(len(idx), bool)
        hit[inside] = mask[vc[inside], uc[inside]]
        bg &= ~hit
    see[idx] = bg
    return see


def block_evidence(tables: list[dict], frames: dict, pos_blocks: list[list[int]], floor_d: float, shell: dict | None,
                   mask_fn=None, log=print) -> list[dict]:
    """tables: [{"box", "samples"}]. mask_fn(pos) -> list (one per table) of None / False / bool array (see_through), or
    mask_fn None (no masks anywhere). -> per table {"n_free", "n_occ", "n_see": uint16 [B, N]} (additive over blocks)."""
    nb = len(pos_blocks)
    if max(len(p) for p in pos_blocks) > np.iinfo(np.uint16).max:
        raise ValueError("block larger than uint16 counts")
    out = [{k: np.zeros((nb, len(t["samples"])), np.uint16) for k in ("n_free", "n_occ", "n_see")} for t in tables]
    t0 = time.perf_counter()
    for b, pos_list in enumerate(pos_blocks):
        for pos in pos_list:
            K, E, D = frames["K"][pos], frames["E"][pos], frames["depth"][pos]
            masks = mask_fn(pos) if mask_fn is not None else [None] * len(tables)
            for ti, t in enumerate(tables):
                if not len(t["samples"]):
                    continue
                o = frame_obs(t["samples"], K, E, D)
                out[ti]["n_free"][b] += o["free"]
                out[ti]["n_occ"][b] += o["occ"]
                out[ti]["n_see"][b] += see_through(o, E, t["box"], floor_d, shell, masks[ti])
    log(f"parts.rule: evidence of {len(tables)} objects over {sum(len(p) for p in pos_blocks)} views in "
        f"{time.perf_counter() - t0:.1f} s")
    return out


def half_counts(ev: dict, sel) -> dict:
    sel = np.asarray(sorted(sel), int)
    return {k: ev[k][sel].sum(axis=0, dtype=np.int32) for k in ("n_free", "n_occ", "n_see")}


# ---- tests on one half ----
def leg_value(n: int) -> str:
    return LEG_VALUES[-1] if n >= 7 else str(n)


def legs_half(seen: np.ndarray, occ: np.ndarray, test: np.ndarray) -> tuple[str | None, str]:
    """(nx, ny, nz) bool arrays -> (value or None, reason). Module doc: leg_count."""
    from scipy import ndimage
    if seen.shape[2] == 0:
        return None, "empty band"
    o = occ & test
    known = seen & test
    lab3, _ = ndimage.label(o, structure=_ST3)
    bot, top = np.unique(lab3[:, :, 0]), np.unique(lab3[:, :, -1])
    span = np.intersect1d(bot[bot > 0], top[top > 0])
    sup_b = np.isin(lab3[:, :, 0], span)
    lab2, n2 = ndimage.label(sup_b, structure=_ST2)
    unk_b = ~known[:, :, 0]
    if unk_b.any():
        pad = np.pad(lab2, 1)
        nx, ny = lab2.shape
        win = np.stack([pad[i:i + nx, j:j + ny] for i in range(3) for j in range(3)])
        big = np.iinfo(np.int32).max
        lo = np.where(win > 0, win, big).min(axis=0); hi = win.max(axis=0)
        one = (hi > 0) & (lo == hi)
        if (unk_b & ~one).any():
            return None, f"{int((unk_b & ~one).sum())} unknown lowest-layer samples not next to exactly one support"
    nonspan = np.setdiff1d(bot[bot > 0], span)
    if len(nonspan):
        near_unk = ndimage.binary_dilation(~known, structure=_ST3)
        touched = np.unique(lab3[near_unk & (lab3 > 0)])
        if np.intersect1d(nonspan, touched).size:
            return None, "a non-support component touches unknown samples (could be a support)"
    if n2 == 0:
        return None, "no support (0 is not in the closed list)"
    return leg_value(n2), f"{n2} supports"


def panel_profile(n_occ: np.ndarray, n_see: np.ndarray, test: np.ndarray, long_axis: int) -> dict:
    """Per row plane (rows along the short axis): seen / occupied / see-through testable samples, and all samples per plane."""
    seen = (n_occ.astype(np.int64) + n_see) > 0
    occ = seen & (n_occ >= n_see) & test
    see = seen & (n_see > n_occ) & test
    seen = seen & test
    ax = 1 - long_axis

    def rows(a):
        return np.moveaxis(a, ax, 0).reshape(a.shape[ax], -1)
    n_rows, per_row = rows(seen).shape   # per_row = all samples of one row plane (testable or not)
    return {"seen": rows(seen).sum(axis=1), "occ": rows(occ).sum(axis=1), "see": rows(see).sum(axis=1), "per_row": per_row}


def panel_half(n_occ: np.ndarray, n_see: np.ndarray, test: np.ndarray, long_axis: int) -> tuple[str | None, str]:
    """(nx, ny, nz) counts -> (value or None, reason). Module doc: modesty_panel."""
    if n_occ.shape[2] == 0:
        return None, "empty band"
    pr = panel_profile(n_occ, n_see, test, long_axis)
    n_rows = len(pr["seen"])
    observed = pr["seen"] >= SEEN_FRAC * pr["per_row"]
    free = pr["see"] > pr["occ"]
    if (observed & ~free).any():
        j = np.flatnonzero(observed & ~free)
        return "present", f"occupied plane(s) at row {j.tolist()} of {n_rows}"
    if observed.all():
        return "absent", f"all {n_rows} row planes observed and free"
    return None, f"{int((~observed).sum())} of {n_rows} row planes unobserved"


def decide_half(ev: dict, sel, shape, test, long_axis) -> dict:
    hc = half_counts(ev, sel)
    seen, occ = B.labels(hc["n_free"], hc["n_occ"])
    r = lambda a: np.asarray(a).reshape(shape)
    return {"leg_count": legs_half(r(seen), r(occ), r(test)),
            "modesty_panel": panel_half(r(hc["n_occ"]), r(hc["n_see"]), r(test), long_axis)}


# ---- CPSS over view blocks ----
def run_cpss(ev: dict, shape, test, long_axis, n_blocks: int = N_BLOCKS) -> dict:
    """All complementary pairs of the blocks (cpss.pairs). -> per part: pi, pi_tilde, undetermined halves, reasons."""
    prs = cpss.pairs(n_blocks)
    n_h = 2 * len(prs)
    out = {}
    halves = [(decide_half(ev, h1, shape, test, long_axis), decide_half(ev, h2, shape, test, long_axis)) for h1, h2 in prs]
    for part in SCAN_TESTED:
        sel, both, why = Counter(), Counter(), Counter()
        for a, b in halves:
            for d in (a, b):
                v, reason = d[part]
                if v is None:
                    why[re.sub(r"\d+", "#", reason)] += 1
                else:
                    sel[v] += 1
            if a[part][0] is not None and a[part][0] == b[part][0]:
                both[a[part][0]] += 1
        out[part] = {"pi": {v: sel[v] / n_h for v in sorted(sel)}, "pi_tilde": {v: both[v] / len(prs) for v in sorted(sel)},
                     "undetermined_halves": n_h - sum(sel.values()), "undetermined_reasons": dict(why.most_common()),
                     "n_halves": n_h, "n_pairs": len(prs)}
    return out


def commit(pi: dict, tau: float | None):
    """cpss.commit's rule for one part: the value with Pi >= tau, tau in (1/2, 1]; tau None -> None."""
    if tau is not None and not 0.5 < float(tau) <= 1.0:
        raise ValueError(f"tau = {tau}: commits need tau in (1/2, 1]")
    if tau is None:
        return None
    passing = [v for v, p in pi.items() if p >= float(tau)]
    if len(passing) > 1:
        raise RuntimeError(f"two values pass tau {tau}: {passing}")
    return passing[0] if passing else None


# ---- instance masks (<evidence>/<scene>/gsam: GroundingDINO+SAM masks merged across views by MaskClustering) ----
class GsamMasks:
    """mc_state.npz (scene_points, frames_src; sha256.txt checked as candidates.load_e), mc_export object_dict.npy
    (MaskClustering instances: point_ids, mask_list (frame index, mask id, coverage)), per-frame masks <mask_dir>/<i>.png."""

    def __init__(self, e_dir, ids: list[int]):
        from litereality_agent.evidence_kit.read_scan import C_ARKIT_TO_BLENDER
        e_dir = Path(e_dir)
        want = {ln.split()[1]: ln.split()[0] for ln in (e_dir / "sha256.txt").read_text().splitlines() if ln.strip()}
        got = hashlib.sha256((e_dir / "mc_state.npz").read_bytes()).hexdigest()
        if want.get("mc_state.npz") != got:
            raise ValueError(f"{e_dir}/mc_state.npz: sha256 {got[:12]} != sha256.txt {str(want.get('mc_state.npz'))[:12]}")
        cfg = json.load(open(e_dir / "config.json"))
        self.mask_dir = Path(cfg["mask_dir"])
        st = np.load(e_dir / "mc_state.npz", allow_pickle=False)
        self.pts = np.asarray(st["scene_points"], float) @ C_ARKIT_TO_BLENDER[:3, :3].T   # as candidates.load_e
        src = [int(x) for x in st["frames_src"]]
        if sorted(src) != sorted(int(i) for i in ids):
            raise ValueError(f"{e_dir}: mask frames {len(src)} != frame-A ids {len(ids)}")
        self.idx_of_pos = [src.index(int(f)) for f in ids]
        od_path = e_dir / "mc_export/object/scannet/object_dict.npy"
        od = np.load(od_path, allow_pickle=True).item()   # our own export (export_e.py), not external data
        self.inst = {}
        for k in sorted(od):
            per = {}
            for fi, mid, _cov in od[k]["mask_list"]:
                per.setdefault(int(fi), set()).add(int(mid))
            self.inst[int(k)] = {"point_ids": np.asarray(od[k]["point_ids"], np.int64), "masks": per}
        self.source = {"dir": str(e_dir), "mask_dir": str(self.mask_dir), "mc_state_sha256": got,
                       "object_dict_sha256": hashlib.sha256(od_path.read_bytes()).hexdigest(), "n_instances": len(self.inst),
                       "mask_source": cfg.get("mask_source")}
        self._cache = (None, None)

    def assign(self, box: dict, up: bool = False) -> list[dict]:
        """Instances with more than half of their points inside the box (undilated).
        up=True (only correct.InstanceExtents.measure = the seed resize / swap measurement): points above the box
        top inside its footprint are left out of the count (numerator and denominator): that measurement grows the top face, so
        those points are the evidence it measures, not a reason to drop the instance (seen on a tall cabinet: 0.479 of an
        instance in the box, the rest a band above its top). An instance with no point in the box stays out (else a box takes
        instances lying wholly above it). Same 0.5 rule; every other caller keeps the box (up=False)."""
        from ..evidence import _local
        out = []
        for k, v in self.inst.items():
            p = self.pts[v["point_ids"]]
            if not len(p):
                share = 0.0
            elif up:
                L, half = _local(p, box), np.asarray(box["size"], dtype=np.float64) / 2.0
                fp = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1])
                inside, above = fp & (np.abs(L[:, 2]) <= half[2]), fp & (L[:, 2] > half[2])
                rest = int(len(p) - above.sum())
                share = float(inside.sum()) / rest if rest else 0.0
            else:
                share = float(in_box(p, box).mean())
            if share > 0.5:
                out.append({"id": k, "n_points": int(len(p)), "share_in_box": round(share, 4),
                            **({"window": "box; points above its top inside its footprint not counted"} if up else {})})
        return out

    def frame(self, pos: int) -> np.ndarray:
        from PIL import Image
        q = self.idx_of_pos[pos]
        if self._cache[0] != q:
            self._cache = (q, np.array(Image.open(self.mask_dir / f"{q}.png")))
        return self._cache[1]

    def object_mask(self, pos: int, inst_ids: list[int]):
        """None: no instance (no mask term); False: no mask of the object in this view; else bool (Hc, Wc)."""
        if not inst_ids:
            return None
        q = self.idx_of_pos[pos]
        mids = sorted(set().union(*[self.inst[k]["masks"].get(q, set()) for k in inst_ids]))
        if not mids:
            return False
        return np.isin(self.frame(pos), mids)


# ---- knee space (owner LR_PARTS) ----
# Seat/table pairs = LR-A's "a chair tucked under a table" (layout/graph.py EXPECTED_CONTAINMENT, its first line; copied
# here because the rest of that set (sink/oven/television) are not seats). Matched with graph.expected_pair (compound names).
KNEE_PAIRS = {("chair", "table"), ("chair", "desk"), ("stool", "table"), ("stool", "desk")}   # copied from layout/graph.py
KNEE_MIN_SAMPLES = 1   # (arbitrary, minimal) one seat-owned sample + one scan point in the knee volume record "open"


def _seat_under(seat: dict, table: dict) -> bool:
    from litereality_agent.pipeline.scene_init.layout.graph import expected_pair
    a, b = str(seat.get("category") or "").lower(), str(table.get("category") or "").lower()
    return expected_pair(a, b, KNEE_PAIRS) and not S.is_top_surface(seat)   # the seat side must not be a table itself


def _mask_hit(o: dict, mask) -> np.ndarray:
    """Depth samples whose pixel lies in `mask` (bool (Hc, Wc)). # copied from see_through above (depth px -> colour px, inverse
    of surfaces.cam_depth's half-pixel-centre scaling, surfaces.py); mask None / False -> nothing."""
    hit = np.zeros(len(o["occ"]), bool)
    if not isinstance(mask, np.ndarray):
        return hit
    Hc, Wc = mask.shape
    w, h = o["wh"]
    ok = np.isfinite(o["uf"]) & np.isfinite(o["vf"])
    idx = np.flatnonzero(ok)
    uc = np.round((o["uf"][idx] + 0.5) * Wc / w - 0.5).astype(int)
    vc = np.round((o["vf"][idx] + 0.5) * Hc / h - 0.5).astype(int)
    inside = (uc >= 0) & (uc < Wc) & (vc >= 0) & (vc < Hc)
    hit[idx[inside]] = mask[vc[inside], uc[inside]]
    return hit


def knee_space(se: dict, t: dict, name: str, boxes: dict, shell: dict | None, gsam: GsamMasks | None = None,
               keep_owned: bool = False) -> dict:
    """Scan-only part item (SCAN_ONLY). For every seat box (KNEE_PAIRS) reaching into the table's under-top band, the table's
    band samples (table_samples) inside the seat box (undilated) are the knee volume. Ownership as testable(): samples within
    FREE_TOL_M of a third box or of the shell are dropped. Per view (frame_obs = query): occupied observations; with seat
    instances (GsamMasks.assign, > 1/2 rule) only observations whose pixel is in the seat's mask count (mask + depth), else
    depth only. Per sample, summed over views: occupied = seen & n_occ >= n_free (query's rule); seat-owned
    = occupied and, with masks, more of its occupied observations in the seat mask than not (majority).
    Fires ("open") iff, for some seat, >= KNEE_MIN_SAMPLES seat-owned samples AND >= KNEE_MIN_SAMPLES fused scan points
    (surfaces.fuse, se["P"]) inside the knee volume (a per-view occupied label alone can come from a surface up to FREE_TOL_M
    along the ray outside the volume); else not_visible. 0 model calls.
    keep_owned (only vacant_anchor.py via repair.py when LR_PARTS_VACANT_ANCHOR=1; default False):
    each tested seat record also carries the seat-owned samples it counted (world) and their table_samples grid cell (m)."""
    smp, (lo, hi), tb = t["samples"], t["band"], t["box"]
    seats = [n for n in sorted(boxes) if n != name and _seat_under(boxes[n], tb)]
    P = se["P"]
    out = []
    for n in seats:
        sb = boxes[n]
        sel = np.flatnonzero(in_box(smp, sb)) if len(smp) else np.zeros(0, int)
        if not len(sel):   # the seat box does not reach under the top: nothing to record
            continue
        pin = in_box(P, tb) & in_box(P, sb) & (P[:, 2] >= lo) & (P[:, 2] <= hi)
        rec = {"seat": n, "seat_category": sb.get("category"), "box": {"center": [_r(x) for x in sb["center"]],
               "size": [_r(x) for x in sb["size"]], "yaw": _r(sb["yaw"], 3)},
               "n_knee_samples": int(len(sel)), "n_scan_points_in_knee_volume": int(pin.sum())}
        other = np.zeros(len(sel), bool)
        for m in sorted(boxes):
            if m not in (name, n):
                other |= in_box(smp[sel], boxes[m], S.FREE_TOL_M)
        near_shell = C.shell_distance(smp[sel], shell) < S.FREE_TOL_M if shell is not None else np.zeros(len(sel), bool)
        rec["not_testable"] = {"other_box": int(other.sum()), "near_shell": int((near_shell & ~other).sum())}
        sel = sel[~other & ~near_shell]
        rec["n_testable"] = int(len(sel))
        inst = gsam.assign(sb) if (gsam is not None and len(sel)) else []
        ids = [i["id"] for i in inst]
        rec["mode"] = "mask + depth" if ids else "depth only (no seat instance with > 1/2 of its points in the seat box)"
        rec["seat_instances"] = inst
        if not len(sel):
            out.append({**rec, "fired": False, "n_seat_owned": 0, "frames": {}})
            continue
        n_occ = np.zeros(len(sel), np.int32); n_free = np.zeros(len(sel), np.int32); n_in = np.zeros(len(sel), np.int32)
        per = []
        for pos in range(len(se["ids"])):
            K, E, D = se["frames"]["K"][pos], se["frames"]["E"][pos], se["frames"]["depth"][pos]
            o = frame_obs(smp[sel], K, E, D)
            n_occ += o["occ"]; n_free += o["free"]
            hit = (_mask_hit(o, gsam.object_mask(pos, ids)) & o["occ"]) if ids else o["occ"]
            n_in += hit
            if hit.any():
                per.append((int(se["ids"][pos]), hit))
        occupied = (n_occ + n_free > 0) & (n_occ >= n_free)
        owned = occupied & (n_in > n_occ - n_in) if ids else occupied
        frames = {fid: int((h & owned).sum()) for fid, h in per if (h & owned).any()}
        if keep_owned:   # evidence export (no new rule): the samples counted in n_seat_owned + table_samples' cell size
            W, D, H = (float(x) for x in tb["size"])
            rec["owned_samples"] = smp[sel][owned].tolist()
            rec["sample_cell_m"] = [W / t["shape"][0], D / t["shape"][1], H / B._n_own(H, GRID_M)]   # same grid as table_samples
        out.append({**rec, "n_occupied": int(occupied.sum()), "n_seat_owned": int(owned.sum()),
                    "fired": bool(owned.sum() >= KNEE_MIN_SAMPLES and pin.sum() >= KNEE_MIN_SAMPLES), "frames": frames})
    fired = [s for s in out if s["fired"]]
    return {"value": "open" if fired else NOT_VISIBLE, "n_seat_boxes_checked": len(seats),   # seats = only those under the top
            "source": "scan rule knee_space (rule.py), observed" if fired else
            "scan rule did not fire -> not_visible (never asked per view)", "seats": out,
            "rule": {"pairs": "layout/graph.py:89 (chair/stool under table/desk)", "occupied": "query rule surfaces.py:166-167",
                     "seat_owned": "mask majority surfaces.py:197 form (depth only without a seat instance)",
                     "min_samples": f"{KNEE_MIN_SAMPLES} seat-owned sample and {KNEE_MIN_SAMPLES} scan point (arbitrary, minimal)", "ownership": "testable(): FREE_TOL_M third box / shell"}}


# ---- scene / run drivers ----
def scene_inputs(scan_dir, ids=None, log=print) -> dict:
    """frame-A ids (surfaces.frames_a), fused points + frames (surfaces.fuse), blocks (audit/blocks.py blocks_of)."""
    from litereality_agent.evidence_kit.read_scan import Scan
    ids = S.frames_a(scan_dir) if ids is None else [int(i) for i in ids]
    P, N, frames = S.fuse(Scan(str(scan_dir)), ids, log=log)
    return {"scan_dir": str(Path(scan_dir).resolve()), "ids": ids, "P": P, "N": N, "frames": frames, "blocks": B.blocks_of(ids),
            "frames_sha": B.frames_sha(frames)}


def _r(v, n=4):
    return round(float(v), n)


def _table_recs(se: dict, entries: list[dict], shell: dict | None, gsam: GsamMasks | None, names) -> tuple:
    """The per-table records of decide_tables (shared with knee_tables): -> (boxes, floor z,
    floor depth z, [table record])."""
    boxes = seed_boxes(entries)
    fz = float(shell["floor_z"]) if shell is not None else float(min(float(b["center"][2]) - float(b["size"][2]) / 2 for b in boxes.values()))
    floor_d = B.floor_depth(se["P"], se["N"], fz)
    todo = [n for n in sorted(boxes) if S.is_top_surface(boxes[n]) and (names is None or n in names)]
    tabs = []
    for n in todo:
        box = boxes[n]
        zt = C.measured_top(se["P"], se["N"], box, fz)
        top_src = "measured_top (candidates.py:234)" if zt is not None else "box top (unmeasured)"
        if zt is None:
            zt = float(box["center"][2]) + float(box["size"][2]) / 2
        smp = table_samples(box, floor_d, zt)
        ok, why = testable(smp["samples"], n, boxes, shell)
        inst = gsam.assign(box) if gsam is not None else []
        tabs.append({"name": n, "box": box, "z_top": zt, "top_src": top_src, **smp, "test": ok, "not_testable": why,
                     "inst": inst})
    return boxes, fz, floor_d, tabs


def knee_tables(se: dict, entries: list[dict], shell: dict | None, gsam: GsamMasks | None = None, names=None) -> dict:
    """The knee_space item alone ($LR_KNEE_AT_LAYOUT: the knee before run_layout): {table name:
    knee_space record} = decide_tables(...)["tables"][name]["knee_space"] on the same inputs, without the block evidence / CPSS
    of the other part items. 0 model calls."""
    boxes, _fz, _floor_d, tabs = _table_recs(se, entries, shell, gsam, names)
    return {t["name"]: knee_space(se, t, t["name"], boxes, shell, gsam) for t in tabs}


def decide_tables(se: dict, entries: list[dict], shell: dict | None, gsam: GsamMasks | None = None, names=None,
                  taus=(1.0,), log=print, keep_owned: bool = False) -> dict:
    """Tables (surfaces.is_top_surface) of one prior (objects.pkl entries) -> per table evidence summary, full-scan values,
    CPSS statistics and commits per tau. names: restrict to these objects. keep_owned: passed to knee_space (evidence export only)."""
    boxes, fz, floor_d, tabs = _table_recs(se, entries, shell, gsam, names)
    mask_fn = None
    if gsam is not None:
        mask_fn = lambda pos: [gsam.object_mask(pos, [i["id"] for i in t["inst"]]) for t in tabs]
    ev = block_evidence(tabs, se["frames"], se["blocks"]["pos"], floor_d, shell, mask_fn, log=log)
    nb = len(se["blocks"]["pos"])
    out = {}
    for t, e in zip(tabs, ev):
        full = decide_half(e, tuple(range(nb)), t["shape"], t["test"], t["long_axis"])
        hc = half_counts(e, tuple(range(nb)))
        prof = panel_profile(hc["n_occ"].reshape(t["shape"]), hc["n_see"].reshape(t["shape"]), np.asarray(t["test"]).reshape(t["shape"]),
                             t["long_axis"]) if t["shape"][2] else None
        st = run_cpss(e, t["shape"], t["test"], t["long_axis"], nb)
        dec = {str(tau): {p: commit(st[p]["pi"], tau) for p in SCAN_TESTED} for tau in taus}
        n_mask_views = 0
        if gsam is not None and t["inst"]:
            n_mask_views = sum(1 for pos in range(len(se["ids"])) if any(gsam.inst[i["id"]]["masks"].get(gsam.idx_of_pos[pos]) for i in t["inst"]))
        b = t["box"]
        out[t["name"]] = {
            "category": b.get("category"), "box": {"center": [_r(x) for x in b["center"]], "size": [_r(x) for x in b["size"]],
                                                   "yaw": _r(b["yaw"], 3)},
            "floor_depth_z": _r(floor_d), "z_top": _r(t["z_top"]), "z_top_source": t["top_src"], "band_z": t["band"],
            "grid": list(t["shape"]), "long_axis": "x" if t["long_axis"] == 0 else "y", "n_samples": int(len(t["samples"])),
            "not_testable": t["not_testable"],
            "mask": {"available": bool(t["inst"]), "instances": t["inst"], "views_with_object_mask": n_mask_views,
                     "see_through": "mask + depth" if t["inst"] else "depth only (no instance with > 1/2 of its points in the box)"},
            "full_scan": {p: {"value": full[p][0], "reason": full[p][1]} for p in SCAN_TESTED},
            "full_scan_rows": None if prof is None else {"per_row": int(prof["per_row"]), "seen_occ_see": [
                [int(a), int(b), int(c)] for a, b, c in zip(prof["seen"], prof["occ"], prof["see"])]},
            "cpss": st, "commit": dec,
            "unscanned_parts": {p: NO_SCAN_TEST for p, _, _ in PARTS["table"] if p not in SCAN_TESTED + SCAN_ONLY},
            KNEE: knee_space(se, t, t["name"], boxes, shell, gsam, keep_owned=keep_owned),  # scan-only item
        }
    return {"floor_z_shell": _r(fz), "floor_depth_z": _r(floor_d), "tables": out}


def write(path, rec: dict) -> Path:
    """parts_decisions.json; an existing file is never overwritten."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists (never overwritten)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return path
