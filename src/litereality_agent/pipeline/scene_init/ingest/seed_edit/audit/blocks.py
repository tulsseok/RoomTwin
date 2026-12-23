"""seed_edit audit: per-block evidence cache. MEASUREMENT ONLY.

Frame-A keyframes, in surfaces.frames_a order (= capture order), are cut into N_BLOCKS contiguous blocks. For every query
point (atom points and column samples of the candidate set H, candidates.py) each block stores the free / occupied counts
of surfaces.query over that block's frames only. query counts add over frames, so the counts of any union of
blocks (a half-scan, cpss.py) are the sum of its blocks' counts, exactly (test_audit.py). Labels are taken AFTER summing,
with query's own rule: seen = n_free + n_occ > 0; occupied = seen and n_free <= n_occ (query's `label`).
Cache: <out_dir>/blocks.npz, key = evidence.source_key(objects sha256, sha256 of the query geometry, params + frame-set
hash); same key -> loaded (cache hit); a different key at the same path raises (never silently overwritten).

Parameters (none set by measurement):
  N_BLOCKS = 10   2M with M = 5, (arbitrary); frame set A has 59-198 frames per scene -> 6-20 frames per block.
  block boundaries: on the gaps of the A id sequence (B segments + buffers cut out by frame_split) where possible: each run
                  of consecutive ids gets blocks in proportion to its length (largest remainder), then equal-count blocks
                  inside a run (np.array_split). No constant; block boundaries fall on segment-B gaps.
  GRID_M = surfaces.CLUSTER_VOXEL_M (5 cm): column grid and sample step.
Column test (box / depth agreement by occupied columns): because fused points are not additive over blocks,
a column is SUPPORTED when one of its band samples is
labelled occupied by the summed query counts (not: a kept fused point in the band). Because query counts a
sample as occupied when the depth is within FREE_TOL_M of it along the ray, the band's lower end is floor + FREE_TOL_M,
so the floor itself never makes a sample occupied.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .. import surfaces as S
from ..evidence import pcd_sha256, source_key

N_BLOCKS = 10  # (arbitrary) 2M, M = 5
GRID_M = S.CLUSTER_VOXEL_M
CACHE_NAME = "blocks.npz"


# ---- blocks ----
def runs_of(ids: list[int]) -> list[list[int]]:
    """Maximal runs of consecutive frame ids (a gap = frames frame_split moved to segment B or its buffer)."""
    out: list[list[int]] = []
    for i in ids:
        if out and i == out[-1][-1] + 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def blocks_of(ids: list[int], n_blocks: int = N_BLOCKS) -> dict:
    """-> {"blocks": [[frame ids]...], "pos": [[positions into ids]...], "rule": str}. Contiguous, in id order."""
    ids = list(ids)
    if len(ids) < n_blocks:
        raise ValueError(f"{len(ids)} frames < {n_blocks} blocks")
    runs = runs_of(ids)
    if len(runs) > n_blocks:   # more gaps than boundaries: equal-count split of the whole sequence
        parts, rule = [list(a) for a in np.array_split(np.asarray(ids), n_blocks)], "equal count (more id runs than blocks)"
    else:
        tot = len(ids)
        quota = [n_blocks * len(r) / tot for r in runs]
        alloc = [min(len(r), max(1, int(np.floor(q)))) for r, q in zip(runs, quota)]
        while sum(alloc) < n_blocks:   # largest remainder; ties -> earlier run
            k = max((i for i in range(len(runs)) if alloc[i] < len(runs[i])), key=lambda i: (quota[i] - alloc[i], -i))
            alloc[k] += 1
        while sum(alloc) > n_blocks:
            k = min((i for i in range(len(runs)) if alloc[i] > 1), key=lambda i: (quota[i] - alloc[i], i))
            alloc[k] -= 1
        parts = [list(a) for r, k in zip(runs, alloc) for a in np.array_split(np.asarray(r), k)]
        rule = f"boundaries on the {len(runs) - 1} id gaps; blocks per run {alloc} (largest remainder), equal count inside a run"
    where = {f: i for i, f in enumerate(ids)}
    return {"blocks": [[int(f) for f in p] for p in parts], "pos": [[where[int(f)] for f in p] for p in parts], "rule": rule}


def frames_subset(frames: dict, pos) -> dict:
    pos = np.asarray(pos, int)
    return {k: frames[k][pos] for k in ("K", "E", "depth")}


def block_counts(points: np.ndarray, frames: dict, pos_blocks: list[list[int]]) -> dict:
    """surfaces.query per block -> {"n_free": uint16 [B, N], "n_occ": uint16 [B, N]}."""
    pts = np.asarray(points, float).reshape(-1, 3)
    B = len(pos_blocks)
    nf = np.zeros((B, len(pts)), np.uint16); no = np.zeros((B, len(pts)), np.uint16)
    if max(len(p) for p in pos_blocks) > np.iinfo(np.uint16).max:
        raise ValueError("block larger than uint16 counts")
    for b, pos in enumerate(pos_blocks):
        if len(pts):
            q = S.query(pts, frames_subset(frames, pos))
            nf[b], no[b] = q["n_free"], q["n_occ"]
    return {"n_free": nf, "n_occ": no}


def half_sum(counts: dict, sel) -> tuple[np.ndarray, np.ndarray]:
    """Counts of the union of blocks `sel` (block indices): sums, exact (integers)."""
    sel = np.asarray(sorted(sel), int)
    return counts["n_free"][sel].sum(axis=0, dtype=np.int32), counts["n_occ"][sel].sum(axis=0, dtype=np.int32)


def labels(nf: np.ndarray, no: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """query's rule (surfaces.py) on summed counts -> (seen, occupied)."""
    seen = (nf + no) > 0
    return seen, seen & ~(nf > no)


# ---- columns ----
def floor_depth(P: np.ndarray, N: np.ndarray, floor_shell: float) -> float:
    """Depth floor = histogram mode (1 cm,) of up-facing points within TT_SEARCH_M of the shell floor."""
    m = (np.abs(N[:, 2]) > S.TT_UP_NZ) & (np.abs(P[:, 2] - floor_shell) < S.TT_SEARCH_M)
    if m.sum() < S.TT_MIN_PTS:
        return floor_shell
    h, e = np.histogram(P[m, 2], bins=np.arange(floor_shell - S.TT_SEARCH_M, floor_shell + S.TT_SEARCH_M + 0.01, 0.01))
    return float(e[h.argmax()] + 0.005)


def _n_own(L, g) -> int:
    return max(1, int(round(L / g)))


def column_samples(box: dict, floor_d: float, ceil: float, g: float = GRID_M) -> dict:
    """Footprint columns of `box` and their band samples.
    (module docstring). -> {"samples" (S,3) world, "col" (S,) column index, "n_cols", "local_xy" (n_cols, 2) column centres
    in the box frame, "band_z"}. Columns with no sample in the band (box below the band) are never seen."""
    W, D, H = (float(s) for s in box["size"])
    z0 = float(box["center"][2]) - H / 2
    z1 = z0 + H
    nx, ny, nz = _n_own(W, g), _n_own(D, g), _n_own(H, g)
    cx = (np.arange(nx) + 0.5) * W / nx - W / 2; cy = (np.arange(ny) + 0.5) * D / ny - D / 2; cz = z0 + (np.arange(nz) + 0.5) * H / nz
    lo, hi = max(z0, floor_d + S.FREE_TOL_M), min(z1, ceil - S.FREE_TOL_M)
    cz = cz[(cz >= lo) & (cz <= hi)]
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    col = np.arange(nx * ny)
    lx, ly = X.ravel(), Y.ravel()
    if len(cz):
        LX, ZZ = np.meshgrid(lx, cz, indexing="ij"); LY = np.repeat(ly[:, None], len(cz), axis=1)
        samples = S._world(box, LX.ravel(), LY.ravel(), ZZ.ravel())
        cidx = np.repeat(col, len(cz))
    else:
        samples, cidx = np.zeros((0, 3)), np.zeros(0, int)
    return {"samples": np.asarray(samples, float), "col": cidx.astype(np.int64), "n_cols": int(nx * ny),
            "local_xy": np.c_[lx, ly], "grid": [nx, ny], "band_z": [round(lo, 4), round(hi, 4)]}


def column_states(col_of_sample: np.ndarray, n_cols: int, seen_s: np.ndarray, occ_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (seen [C], occupied [C]): a column is occupied if any band sample is, seen if any band sample is seen."""
    seen = np.bincount(col_of_sample, weights=seen_s.astype(float), minlength=n_cols) > 0
    occ = np.bincount(col_of_sample, weights=occ_s.astype(float), minlength=n_cols) > 0
    return seen, occ


# ---- cache ----
def frames_sha(frames: dict) -> str:
    h = hashlib.sha256()
    for k in ("K", "E", "depth"):
        a = np.ascontiguousarray(frames[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def cache_key(objects_sha: str, query_points: np.ndarray, frames: dict, blocks: dict, params: dict | None = None) -> str:
    """evidence.source_key (evidence.py): objects sha256 + sha256 of the query geometry + params (frame set, blocks)."""
    p = {"frames_sha256": frames_sha(frames), "blocks": blocks["blocks"], "n_blocks": len(blocks["blocks"]),
         "free_tol_m": S.FREE_TOL_M, **(params or {})}
    return source_key(objects_sha, pcd_sha256(np.asarray(query_points, float)), p)


def load_or_build(out_dir: str | Path, key: str, points: np.ndarray, frames: dict, blocks: dict, log=print) -> tuple[dict, bool]:
    """-> (counts, cache_hit). Writes <out_dir>/blocks.npz once; a stale file (other key) raises."""
    path = Path(out_dir) / CACHE_NAME
    if path.is_file():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) != key:
            raise FileExistsError(f"{path}: cache key {str(z['key'])[:12]} != {key[:12]} (inputs changed); use a new out_dir")
        log(f"audit.blocks: cache hit {path} ({key[:12]})")
        return {"n_free": z["n_free"], "n_occ": z["n_occ"]}, True
    c = block_counts(points, frames, blocks["pos"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, key=np.array(key), n_free=c["n_free"], n_occ=c["n_occ"],
                        blocks=np.array(json.dumps(blocks["blocks"])), rule=np.array(blocks["rule"]))
    tmp.rename(path)
    log(f"audit.blocks: wrote {path} ({key[:12]}, {c['n_free'].shape[1]} query points x {c['n_free'].shape[0]} blocks)")
    return c, False


# ---- evidence-E mask pair counts on the audit's atoms (D_mask input) ----
MASK_ADJ_VOX = 2  # (arbitrary) "points within 2 voxels", sensitivity 1-3; export_e keeps <= 3 with dmin


def mask_pairs(H: dict, E: dict, blocks: dict, adj_max_vox: int = MASK_ADJ_VOX) -> dict:
    """Pair counts per block for atoms A != B of H: n_AB = frames of the block in which
    some E atom pair (a in A, b in B, export_e dmin <= adj_max_vox) has both atoms visible; s_AB = those frames in which one 2D
    mask covers both (export_e.py records: rec_same_mask). Counts are per frame, so they add over blocks like the depth counts.
    -> {"pairs" (K,2), "n" [B,K], "s" [B,K]} (energy.mask_half adds eps_s / eps_m)."""
    ea, am = H["pt_e_atom"], H["atom_of"]
    if ea is None:
        raise ValueError("H was built without evidence E")
    ok = ea >= 0
    m = np.unique(np.c_[ea[ok], am[ok]], axis=0)                 # (E atom, audit atom), sorted by E atom
    starts = np.searchsorted(m[:, 0], np.arange(E["n_e_atoms"] + 1))
    cnt = np.diff(starts)
    pe = E["pairs"]
    keep = pe["dmin_vox"][pe["rec_pair"]] <= adj_max_vox
    rp, rf, rs = pe["rec_pair"][keep], pe["rec_frame"][keep], pe["rec_same"][keep]
    a, b = pe["pairs"][rp, 0], pe["pairs"][rp, 1]
    use = (cnt[a] > 0) & (cnt[b] > 0)
    a, b, rf, rs = a[use], b[use], rf[use], rs[use]
    i1 = np.repeat(np.arange(len(a)), cnt[a])                    # expand E atom a -> its audit atoms
    A = m[starts[a[i1]] + (np.arange(len(i1)) - np.repeat(np.cumsum(cnt[a]) - cnt[a], cnt[a])), 1]
    i2 = np.repeat(np.arange(len(i1)), cnt[b[i1]])               # then E atom b -> its audit atoms
    bb = b[i1][i2]
    Bm = m[starts[bb] + (np.arange(len(i2)) - np.repeat(np.cumsum(cnt[b[i1]]) - cnt[b[i1]], cnt[b[i1]])), 1]
    A, f, same = A[i2], rf[i1][i2], rs[i1][i2]
    d = A != Bm
    lo, hi, f, same = np.minimum(A, Bm)[d], np.maximum(A, Bm)[d], f[d], same[d]
    key = np.c_[lo, hi, f]
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    s_any = np.zeros(len(uk), bool); np.logical_or.at(s_any, inv, same)
    where = {fr: k for k, blk in enumerate(blocks["blocks"]) for fr in blk}
    src = np.asarray(E["pairs"]["frames_src"])[uk[:, 2]]
    missing = sorted({int(x) for x in src if int(x) not in where})
    if missing:
        raise ValueError(f"E frames not in any block: {missing[:5]}")
    blk = np.array([where[int(x)] for x in src], np.int64)
    pk, pinv = np.unique(uk[:, :2], axis=0, return_inverse=True)
    pinv = np.asarray(pinv).ravel()
    nB = len(blocks["blocks"])
    n = np.zeros((nB, len(pk)), np.int32); sc = np.zeros((nB, len(pk)), np.int32)
    np.add.at(n, (blk, pinv), 1); np.add.at(sc, (blk, pinv), s_any.astype(np.int32))
    return {"pairs": pk.astype(np.int64), "n": n, "s": sc, "adj_max_vox": adj_max_vox}

