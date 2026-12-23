"""seed_edit audit: complementary-pairs stability selection over trajectory blocks.

All C(2M, M) / 2 complementary pairs of the 2M blocks are enumerated (block 0 always in the first half: 126 pairs, 252
halves for 2M = 10; Shah & Samworth 2013 with B = every pair). Each half: costs from its summed block counts
(energy.costs via `half_costs`), exact solve (select.solve), outcome per prior box:
  keep         its P candidate is selected (not an edit, never counted)
  refute       nothing but background covers its atoms (a committed refute is only the input of a later box replacement)
  split / trim S pieces of it are selected (>= 2 / 1 piece; the piece count is a split count: committed by evidence only)
  merge_undo   U members of it are selected
  replace      N nodes cover its atoms (one node over two boxes = both replaced by it: a merge)
  refit        its X candidate (chair refit, audit/chairs.py) alone is selected
  mixed        any other set of non-background candidates covering its atoms
  add          (pseudo-box "+<node>") an N node meeting no prior support is selected
An edit = (op, box, exact set of child candidates). Pi(k) = share of the 2 x n_pairs halves selecting k; Pi~(k) = share of
pairs whose both halves select k (independence check: Pi~ ~ Pi^2). Commit k iff Pi(k) >= tau, tau in (1/2, 1]: two edits on
one box (or sharing an atom) are never selected in the same half, so their Pi sum to <= 1 and at most one passes; this is
re-checked on every commit (raises if violated). tau = None -> nothing committed. tau is not set here: it comes
from a calibration. No model call, CPU only.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from . import select

N_BLOCKS = 10

# TEMPORARY category rule (not a threshold): a refute of a Chair box is never committed; it goes to "undetermined" with a
# reason. Without an X refit (chair refitted to its own atoms) the only alternative to keep, for a chair standing elsewhere
# than its RoomPlan box, is refute, which would drop a real but displaced chair.
# X (chairs.add_x) is built by candidates.build when E is given; the hold stays on.
HOLD_CHAIR_REFUTE = True
HOLD_REASON = "chair refute held until the X refit exists (temporary category rule)"


def pairs(n_blocks: int = N_BLOCKS) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    if n_blocks % 2:
        raise ValueError("2M blocks needed")
    out = []
    for h in itertools.combinations(range(n_blocks), n_blocks // 2):
        if 0 in h:
            out.append((h, tuple(b for b in range(n_blocks) if b not in h)))
    return out


def _families(H: dict) -> dict:
    """Per prior box: its P index, its family (S / U) indices, other object candidates whose support meets its support."""
    fam = H.get("_families")
    if fam is not None:
        return fam
    from scipy import sparse
    S = sparse.csr_matrix(H["support"], dtype=np.int64)
    obj = np.array([c["object"] for c in H["cands"]], bool)
    fam = {}
    for b in H["prior_names"]:
        i = H["index"][f"P:{b}"]
        kids = [j for j, c in enumerate(H["cands"]) if c["parent"] == b and c["family"] in ("S", "U", "X")]  # X: chair refit
        sup = H["cands"][i]["support"]
        other = []
        if len(sup):
            meet = np.asarray(S[:, sup].sum(axis=1)).ravel() > 0
            other = [j for j in np.flatnonzero(meet & obj) if j != i and j not in kids and H["cands"][j]["family"] not in ("P", "L")]
        fam[b] = {"P": i, "kids": kids, "other": other}
    # N candidates that meet no P / L support: selecting one is an add
    prior_atoms = np.zeros(H["n_atoms"], bool)
    for c in H["cands"]:
        if c["family"] in ("P", "L"):
            prior_atoms[c["support"]] = True
    H["_adds"] = [j for j, c in enumerate(H["cands"]) if c["family"] == "N" and len(c["support"]) and not prior_atoms[c["support"]].any()]
    H["_families"] = fam
    return fam


def outcomes(H: dict, x) -> dict:
    """-> {box: "keep" | edit key}. Edit key = "<op>:<box>:<child ids joined by +>" (refute: "refute:<box>:")."""
    x = np.asarray(x, bool)
    out = {}
    for b, f in _families(H).items():
        if x[f["P"]]:
            out[b] = "keep"
            continue
        ch = [H["cands"][j] for j in f["kids"] + f["other"] if x[j]]
        fams = {c["family"] for c in ch}
        if not ch:
            op = "refute"
        elif fams == {"S"}:
            op = "split" if len(ch) >= 2 else "trim"
        elif fams == {"U"}:
            op = "merge_undo"
        elif fams == {"N"}:
            op = "replace"
        elif fams == {"X"}:  # chair refit; written later as op seed_refit (write.py)
            op = "refit"
        else:
            op = "mixed"
        out[b] = f"{op}:{b}:{'+'.join(sorted(c['id'] for c in ch))}"
    for j in H["_adds"]:   # adds: key "add:+<node>:N:<node>" (pseudo-box "+<node>", one per node)
        if x[j]:
            cid = H["cands"][j]["id"]
            out[f"+{cid[2:]}"] = f"add:+{cid[2:]}:{cid}"
    return out


def edit_children(H: dict, key: str) -> list[str]:
    tail = key.split(":", 2)[2]
    return [t for t in tail.split("+") if t] if tail else []


def run(H: dict, half_costs, n_blocks: int = N_BLOCKS, log=print) -> dict:
    """half_costs(sel: tuple of block ids) -> energy.costs(...) dict. -> per-half outcomes + Pi / Pi~ statistics."""
    prs = pairs(n_blocks)
    halves, times = [], []
    t0 = time.perf_counter()
    for h1, h2 in prs:
        rec = []
        for h in (h1, h2):
            cc = half_costs(h)
            sol = select.solve(H["support"], cc["c"], cc["pinned"], cc["forbid"])
            times.append(sol["seconds"])
            rec.append({"blocks": list(h), "outcome": outcomes(H, sol["x"]), "energy": sol["energy"],
                        "unobserved": sorted(cc["unobserved"])})
        halves.append(rec)
    n_h = 2 * len(prs)
    sel, both, keep, unobs = {}, {}, {b: 0 for b in H["prior_names"]}, {b: 0 for b in H["prior_names"]}
    for rec in halves:
        for r in rec:
            for b, k in r["outcome"].items():
                if k == "keep":
                    keep[b] += 1
                else:
                    sel[k] = sel.get(k, 0) + 1
            for b in r["unobserved"]:
                unobs[b] += 1
        common = {k for k in rec[0]["outcome"].values() if k != "keep"} & {k for k in rec[1]["outcome"].values() if k != "keep"}
        for k in common:
            both[k] = both.get(k, 0) + 1
    pi = {k: v / n_h for k, v in sorted(sel.items())}
    pit = {k: both.get(k, 0) / len(prs) for k in sorted(sel)}
    log(f"audit.cpss: {n_h} halves solved in {time.perf_counter() - t0:.1f} s (solve median {np.median(times):.4f} s, "
        f"max {max(times):.4f} s); {len(pi)} distinct edits")
    return {"n_pairs": len(prs), "n_halves": n_h, "pairs": [[list(a), list(b)] for a, b in prs], "halves": halves,
            "pi": pi, "pi_tilde": pit, "pi_keep": {b: v / n_h for b, v in keep.items()},
            "unobserved_halves": unobs, "solve_seconds": times}


def held(H: dict, key: str) -> str | None:
    """Reason an edit that passes tau is still not committed (HOLD_CHAIR_REFUTE), else None."""
    op, b, _ = key.split(":", 2)
    if HOLD_CHAIR_REFUTE and op == "refute" and str((H["cands"][H["index"][f"P:{b}"]]["box"] or {}).get("category") or "").lower() == "chair":
        return HOLD_REASON
    return None


def commit(H: dict, res: dict, tau: float | None) -> dict:
    """Commit every edit with Pi >= tau (tau in (1/2, 1]) that no hold rule stops; tau None -> nothing.
    Status per prior box: committed | kept (Pi_keep >= tau; tau None: Pi_keep == 1) | unobserved (pinned in every half) |
    undetermined (a held edit gives its reason in "held")."""
    if tau is not None and not 0.5 < float(tau) <= 1.0:
        raise ValueError(f"tau = {tau}: commits need tau in (1/2, 1]")
    passing = sorted(k for k, p in res["pi"].items() if tau is not None and p >= float(tau))
    hold = {k: held(H, k) for k in passing}
    committed = [k for k in passing if hold[k] is None]
    held_by_box = {k.split(":", 2)[1]: {"edit": k, "pi": res["pi"][k], "reason": r} for k, r in hold.items() if r}
    by_box = {}
    for k in committed:
        b = k.split(":", 2)[1]
        if b in by_box:
            raise RuntimeError(f"two committed edits on {b}: {by_box[b]} / {k} (tau > 1/2 must exclude this)")
        by_box[b] = k
    owner = {}
    for k in committed:
        for cid in edit_children(H, k):
            for a in H["cands"][H["index"][cid]]["support"]:
                if owner.get(int(a), cid) != cid:
                    raise RuntimeError(f"committed edits {k} and {owner[int(a)]} share atom {a}")
                owner[int(a)] = cid
    status = {}
    thr = 1.0 if tau is None else float(tau)
    for b in H["prior_names"]:
        if b in by_box:
            status[b] = "committed"
        elif b in held_by_box:
            status[b] = "undetermined"
        elif res["unobserved_halves"][b] == res["n_halves"]:
            status[b] = "unobserved"
        elif res["pi_keep"][b] >= thr:
            status[b] = "kept"
        else:
            status[b] = "undetermined"
    return {"tau": tau, "committed": committed, "status": status, "held": held_by_box}
