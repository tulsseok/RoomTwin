"""seed_edit audit: exact selection.

Choose x_m in {0, 1} so that every atom is covered exactly once, minimising sum_m x_m c(m): weighted set partitioning
(label costs with fixed supports, Delong et al. IJCV 2012; select step of PEARL). Solved exactly with
scipy.optimize.milp (HiGHS), mip_rel_gap = 0. Pinned candidates are fixed to 1, forbidden ones to 0; candidates that
touch an atom a pinned candidate covers are fixed to 0 (exact, no approximation). Infeasible / non-optimal -> raises.
brute_force = exhaustive check for tests (<= ~16 free candidates). refit = box fitted to the selected atoms.
No model call, CPU only.
"""
from __future__ import annotations

import itertools
import time

import numpy as np


def _reduce(support, pinned, forbid):
    from scipy import sparse
    S = sparse.csr_matrix(support, dtype=np.int8)
    M, A = S.shape
    pinned = np.zeros(M, bool) if pinned is None else np.asarray(pinned, bool)
    forbid = np.zeros(M, bool) if forbid is None else np.asarray(forbid, bool)
    if (pinned & forbid).any():
        raise ValueError(f"candidates both pinned and forbidden: {np.flatnonzero(pinned & forbid)[:5]}")
    cov = np.asarray(S[pinned].sum(axis=0)).ravel() if pinned.any() else np.zeros(A)
    if (cov > 1).any():
        raise ValueError(f"pinned candidates overlap on atoms {np.flatnonzero(cov > 1)[:5]}")
    done = cov == 1
    touch = (np.asarray(S[:, done].sum(axis=1)).ravel() > 0) if done.any() else np.zeros(M, bool)
    free = ~pinned & ~forbid & ~touch
    return S, pinned, free, ~done


def solve(support, c, pinned=None, forbid=None, time_limit: float | None = None) -> dict:
    """-> {"x" bool [M], "energy", "seconds", "n_free", "n_atoms"}."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    t0 = time.perf_counter()
    c = np.asarray(c, float)
    S, pinned, free, rem = _reduce(support, pinned, forbid)
    x = pinned.copy()
    fi = np.flatnonzero(free)
    sub = S[fi][:, np.flatnonzero(rem)]
    deg = np.asarray(sub.sum(axis=0)).ravel()
    if (deg == 0).any():
        raise RuntimeError(f"infeasible: {int((deg == 0).sum())} atoms have no free candidate")
    if sub.shape[1] == 0:
        x[fi] = c[fi] < 0
    else:
        opts = {"mip_rel_gap": 0.0, "presolve": True, "disp": False}
        if time_limit:
            opts["time_limit"] = float(time_limit)
        res = milp(c=c[fi], constraints=LinearConstraint(sub.T.tocsr(), 1, 1), integrality=np.ones(len(fi)),
                   bounds=Bounds(0, 1), options=opts)
        if res.status != 0 or res.x is None:
            raise RuntimeError(f"milp status {res.status}: {res.message}")
        x[fi] = res.x > 0.5
    cover = np.asarray(S.T @ x.astype(np.int64)).ravel()
    if not np.all(cover == 1):
        raise RuntimeError(f"solution does not partition the atoms (cover counts {np.unique(cover)})")
    return {"x": x, "energy": float(c @ x), "seconds": time.perf_counter() - t0, "n_free": int(len(fi)),
            "n_atoms": int(rem.sum())}


def brute_force(support, c, pinned=None, forbid=None) -> dict:
    """Exhaustive minimum over subsets of the free candidates (tests). -> {"x", "energy", "n_optima"}."""
    c = np.asarray(c, float)
    S, pinned, free, rem = _reduce(support, pinned, forbid)
    fi = np.flatnonzero(free)
    if len(fi) > 20:
        raise ValueError(f"brute force over {len(fi)} candidates")
    D = S.toarray().astype(np.int64)
    best, best_x, n_opt = None, None, 0
    for r in range(len(fi) + 1):
        for sub in itertools.combinations(fi, r):
            x = pinned.copy(); x[list(sub)] = True
            if not np.all(D.T @ x == 1):
                continue
            e = float(c @ x)
            if best is None or e < best - 1e-9:
                best, best_x, n_opt = e, x, 1
            elif abs(e - best) <= 1e-9:
                n_opt += 1
    if best is None:
        raise RuntimeError("infeasible")
    return {"x": best_x, "energy": best, "n_optima": n_opt}


def refit(H: dict, x) -> dict:
    """Box fitted to the selected atoms, per selected object candidate: the candidate's own yaw kept, extents = min / max of
    its support points in that frame (no margin). -> {cid: {"box", "refit", "n_points"}} (candidate box kept alongside)."""
    from ..cells import _box, local
    out = {}
    order = np.argsort(H["atom_of"], kind="stable")
    st = np.searchsorted(H["atom_of"][order], np.arange(H["n_atoms"] + 1))
    for i in np.flatnonzero(np.asarray(x, bool)):
        c = H["cands"][i]
        if not c["object"]:
            continue
        rec = {"box": {k: c["box"][k] for k in ("center", "size", "yaw")}, "refit": None, "n_points": 0}
        if len(c["support"]):
            pi = np.concatenate([order[st[a]:st[a + 1]] for a in c["support"]])
            L = local(H["atom_pts"][pi], c["box"])
            rec["refit"] = _box(c["box"], L.min(axis=0), L.max(axis=0))
            rec["n_points"] = int(len(pi))
        out[c["id"]] = rec
    return out
