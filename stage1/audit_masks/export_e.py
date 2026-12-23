"""export_e: MaskClustering state (run_masks.py cluster -> mc_state.npz) -> <out_dir>/{hierarchy.json, atoms.npz,
pairs_per_frame.npz, config.json, sha256.txt}. CPU, numpy/scipy only, 0 model calls, no src import.

Definitions (the choices marked (arbitrary) are recorded in config.json):
- tree: level 0 = MaskClustering init nodes (one 2D mask each, undersegmented masks excluded, graph/construction.py:63-75);
  level k = nodes after iteration k (graph/iterative_clustering.py:39-43), children = son_node_info (graph/node.py:36).
- atoms: the common refinement of all level>=1 node point sets (= of level 1, since a level k+1 node is the union of its children,
  node.py:30-35), further cut by prior-box membership if boxes are given. So every level>=1 node is exactly a union of atoms
  (checked). Points in no level-1 node: VOXEL_M voxel 26-connected components inside each box-membership group.
- per (atom, frame): MaskClustering's own mask rules applied to atoms (graph/construction.py:102-123): valid points = atom points
  minus boundary points; covered c = valid points inside a mask of that frame; visible iff c/valid >= mask_visible_threshold or
  c >= 500; contained iff the largest single mask holds > contained_threshold of c (mask id kept, -1 = visible but split).
- adjacent atom pairs: some voxel of a and some voxel of b within Chebyshev distance <= ADJ_MAX voxels (dmin stored, so 1..3 subsets).
- per (pair, frame) record when both visible: both_contained (MaskClustering's observer rule), same_mask (= s_ab, one 2D mask covers both).
  n_ab = #records (both visible); counts add over any frame block.
usage: python export_e.py <mc_state.npz> <out_dir> [--boxes boxes.json | --no-boxes]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

VOXEL_M = 0.05     # (arbitrary) 5 cm voxel-connected components
ADJ_MAX = 3        # (arbitrary) voxels; pairs kept up to 3, dmin stored
HASH_SEED = 0      # set-signature hashing (two independent 64-bit keys per set); exactness is checked, not assumed


def boxes_from_usdz(usdz):
    """RoomPlan object boxes of room.usdz (ARKit world) via conv_check.usd_boxes (sibling tool): row-vector transform M,
    center = M[3,:3], local axes = rows of M[:3,:3] (normalised), half = scale/2 * row norm. This is the raw RoomPlan prior,
    not LR-A's merge_for_scan output."""
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import zipfile, re
    z = zipfile.ZipFile(usdz); out = []
    for n in sorted(z.namelist()):
        if not n.endswith(".usda") or not n.startswith("assets/Parametric/") or any(w in n for w in ("/Walls/", "/Floors/")):
            continue
        t = z.read(n).decode()   # same regex as conv_check.py:26
        for m in re.finditer(r'def Cube "(\w+)".*?xformOp:scale = \(([^)]*)\).*?xformOp:transform = \(\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(([^)]*)\)\s*\)', t, re.S):
            s = np.array([float(v) for v in m.group(2).split(",")])
            M = np.array([[float(v) for v in m.group(i).split(",")] for i in (3, 4, 5, 6)])
            nr = np.linalg.norm(M[:3, :3], axis=1)
            out.append(dict(name=n.split("/")[-1][:-5], center=M[3, :3].tolist(), axes=(M[:3, :3] / nr[:, None]).tolist(), half=(s / 2 * nr).tolist()))
    return out


def csr(lists):
    ptr = np.zeros(len(lists) + 1, np.int64); ptr[1:] = np.cumsum([len(x) for x in lists])
    return ptr, (np.concatenate([np.asarray(x, np.int64) for x in lists]) if len(lists) and ptr[-1] else np.zeros(0, np.int64))


def rows(ptr, val, i):
    return val[ptr[i]:ptr[i + 1]]


def in_boxes(pts, boxes):
    """(N, B) bool; box = {center[3], half[3], axes[3][3] (rows = unit local axes in world)}."""
    out = np.zeros((len(pts), len(boxes)), bool)
    for j, b in enumerate(boxes):
        loc = (pts - np.asarray(b["center"])) @ np.asarray(b["axes"]).T
        out[:, j] = (np.abs(loc) <= np.asarray(b["half"]) + 1e-9).all(1)
    return out


def set_hash(n, member_pts, member_set, n_sets, rng):
    """per point: two uint64 sums of random keys of the sets containing it (wrap-around add)."""
    keys = rng.integers(1, 2 ** 63, size=(n_sets, 2), dtype=np.uint64)
    h = np.zeros((n, 2), np.uint64)
    if len(member_pts):
        np.add.at(h[:, 0], member_pts, keys[member_set, 0]); np.add.at(h[:, 1], member_pts, keys[member_set, 1])
    return h


def voxel_cc(pts, voxel):
    """26-connected components of occupied voxels -> label per point (0..k-1)."""
    v = np.floor(pts / voxel).astype(np.int64); v -= v.min(0)
    grid = np.zeros(v.max(0) + 1, bool); grid[tuple(v.T)] = True
    lab, _ = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    return lab[tuple(v.T)] - 1


def make_atoms(pts, l1_ptr, l1_pts, boxes, voxel=VOXEL_M, seed=HASH_SEED):
    N = len(pts); rng = np.random.default_rng(seed); n1 = len(l1_ptr) - 1
    node_of = np.repeat(np.arange(n1), np.diff(l1_ptr))
    h = set_hash(N, l1_pts, node_of, n1, rng)
    covered = np.bincount(l1_pts, minlength=N) > 0
    B = in_boxes(pts, boxes) if boxes else np.zeros((N, 0), bool)
    bp, bs = np.nonzero(B); hb = set_hash(N, bp, bs, B.shape[1], rng)
    sig = np.c_[h, hb, covered.astype(np.uint64)]
    _, grp = np.unique(sig, axis=0, return_inverse=True); grp = grp.ravel()
    atom = np.full(N, -1, np.int64); nxt = 0
    if covered.any():                                      # fragments: one atom per signature
        _, inv = np.unique(grp[covered], return_inverse=True); atom[covered] = inv.ravel(); nxt = int(inv.max()) + 1
    for g in np.unique(grp[~covered]):                     # residual: voxel CC per box-membership group
        idx = np.where(grp == g)[0]; cc = voxel_cc(pts[idx], voxel)
        atom[idx] = nxt + cc; nxt += int(cc.max()) + 1
    first = np.full(nxt, N, np.int64); np.minimum.at(first, atom, np.arange(N))   # relabel by first point id (deterministic)
    remap = np.empty(nxt, np.int64); remap[np.argsort(first, kind="stable")] = np.arange(nxt); atom = remap[atom]
    # exactness checks (hash collisions would show here)
    size = np.bincount(atom, minlength=nxt)
    for i in range(n1):
        a, c = np.unique(atom[rows(l1_ptr, l1_pts, i)], return_counts=True)
        assert np.array_equal(c, size[a]), f"level-1 node {i} is not a union of atoms"
    if B.shape[1]:
        for j in range(B.shape[1]):
            a, c = np.unique(atom[B[:, j]], return_counts=True)
            assert np.array_equal(c, size[a]), f"box {j} cuts an atom"
    kind = np.zeros(nxt, np.int8); kind[atom[~covered]] = 1                       # 0 fragment, 1 residual
    return atom, kind, B


def atom_frames(atom, A, pim, boundary, vis_thr, cont_thr):
    """-> records (a, f, mask, covered) for visible (atom, frame); mask -1 = visible but split."""
    valid = np.ones(len(atom), bool); valid[boundary] = False
    lab = atom[valid]; nvalid = np.bincount(lab, minlength=A); P = pim[valid]
    ra, rf, rm, rc = [], [], [], []
    for f in range(pim.shape[1]):
        m = P[:, f].astype(np.int64); cov = m > 0
        if not cov.any():
            continue
        la = lab[cov]; c = np.bincount(la, minlength=A)
        uk, cnt = np.unique(la * 65536 + m[cov], return_counts=True); ua, um = uk // 65536, uk % 65536
        o = np.lexsort((cnt, ua)); last = np.r_[ua[o][1:] != ua[o][:-1], True]
        ba, bm, bc = ua[o][last], um[o][last], cnt[o][last]
        vis = (c[ba] / np.maximum(nvalid[ba], 1) >= vis_thr) | (c[ba] >= 500)    # construction.py:114
        cont = bc / c[ba] > cont_thr                                              # construction.py:119-120
        ba, bm, cont, cc = ba[vis], bm[vis], cont[vis], c[ba][vis]
        ra.append(ba); rf.append(np.full(len(ba), f)); rm.append(np.where(cont, bm, -1)); rc.append(cc)
    cat = lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t)
    return cat(ra, np.int32), cat(rf, np.int32), cat(rm, np.int32), cat(rc, np.int32), nvalid


def adjacent_pairs(pts, atom, voxel=VOXEL_M, rmax=ADJ_MAX):
    v = np.floor(pts / voxel).astype(np.int64)
    U = np.unique(np.c_[v, atom], axis=0)
    ij = cKDTree(U[:, :3]).query_pairs(r=rmax + 1e-6, p=np.inf, output_type="ndarray")
    if not len(ij):
        return np.zeros((0, 2), np.int32), np.zeros(0, np.int8)
    a, b = U[ij[:, 0], 3], U[ij[:, 1], 3]; keep = a != b; ij, a, b = ij[keep], a[keep], b[keep]
    d = np.abs(U[ij[:, 0], :3] - U[ij[:, 1], :3]).max(1)
    lo, hi = np.minimum(a, b), np.maximum(a, b); key = lo * (atom.max() + 1) + hi
    o = np.lexsort((d, key)); key, d, lo, hi = key[o], d[o], lo[o], hi[o]
    first = np.r_[True, key[1:] != key[:-1]]
    return np.c_[lo[first], hi[first]].astype(np.int32), d[first].astype(np.int8)


def pair_records(pairs, A, F, ra, rf, rm):
    M = np.zeros((F, A), np.int32)                 # 0 invisible, -1 split, >0 containing mask id
    M[rf, ra] = rm
    M[rf[rm == -1], ra[rm == -1]] = -1
    vis = np.zeros((F, A), bool); vis[rf, ra] = True
    pp, pf, pc, ps = [], [], [], []
    for f in range(F):
        both = vis[f, pairs[:, 0]] & vis[f, pairs[:, 1]]; k = np.where(both)[0]
        ma, mb = M[f, pairs[k, 0]], M[f, pairs[k, 1]]
        pp.append(k); pf.append(np.full(len(k), f)); pc.append((ma > 0) & (mb > 0)); ps.append((ma > 0) & (ma == mb))
    cat = lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t)
    return cat(pp, np.int32), cat(pf, np.int32), cat(pc, bool), cat(ps, bool)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(state_path, out, boxes=None, box_source="none", extra_config=None):
    out = Path(out); S = np.load(state_path, allow_pickle=False)
    for f in ("hierarchy.json", "atoms.npz", "pairs_per_frame.npz", "config.json", "sha256.txt"):
        assert not (out / f).exists(), f"{out / f} exists (never overwritten)"
    run = json.loads(str(S["run_config"])); pts = S["scene_points"]; N, F = S["pim"].shape
    atom, kind, B = make_atoms(pts, S["l1_ptr"], S["l1_pts"], boxes or [])
    A = int(atom.max()) + 1
    ra, rf, rm, rc, nvalid = atom_frames(atom, A, S["pim"], S["boundary"], run["mc_args"]["mask_visible_threshold"], run["mc_args"]["contained_threshold"])
    pairs, dmin = adjacent_pairs(pts, atom)
    pp, pf, pc, ps = pair_records(pairs, A, F, ra, rf, rm)
    # hierarchy: atom sets of level>=1 nodes via children unions
    lvl, idx, ch_ptr, ch_val = S["node_level"], S["node_idx"], S["child_ptr"], S["child_val"]
    n_nodes = len(lvl); atoms_of = [None] * n_nodes; gid = {(int(l), int(i)): g for g, (l, i) in enumerate(zip(lvl, idx))}
    l1 = np.where(lvl == 1)[0]
    for k, g in enumerate(l1):
        atoms_of[g] = np.unique(atom[rows(S["l1_ptr"], S["l1_pts"], k)])
    nodes = []; asize = np.bincount(atom, minlength=A)
    for g in range(n_nodes):
        L, i = int(lvl[g]), int(idx[g]); ch = rows(ch_ptr, ch_val, g)
        rec = dict(id=f"{L}_{i}", level=L, n_masks=int(S["node_n_masks"][g]), n_points=int(S["node_n_points"][g]),
                   n_vis_frames=int(S["node_n_vis"][g]))
        if L == 0:
            rec["mask"] = [int(x) for x in S["l0_mask"][i]]
        else:
            rec["children"] = [f"{L - 1}_{int(c)}" for c in ch]
            if L > 1:
                atoms_of[g] = np.unique(np.concatenate([atoms_of[gid[(L - 1, int(c))]] for c in ch]))
            # atoms partition the points, so the node is exactly a union of atoms iff the atom sizes add up to its point count
            assert int(asize[atoms_of[g]].sum()) == rec["n_points"], f"node {rec['id']}: atoms do not add up to its points"
            rec["atoms"] = [int(a) for a in atoms_of[g]]
        nodes.append(rec)
    inst = [dict(id=k, node=f"{int(S['inst_node_level'][k])}_{int(S['inst_node_idx'][k])}", n_points=int(S["inst_ptr"][k + 1] - S["inst_ptr"][k]))
            for k in range(len(S["inst_ptr"]) - 1)]
    H = dict(scene=run["seq"], n_points=int(N), n_frames=int(F), frames_src=[int(x) for x in S["frames_src"]],
             observer_num_thresholds=[float(x) for x in S["thresholds"]],
             levels=[dict(level=int(L), n_nodes=int((lvl == L).sum())) for L in np.unique(lvl)],
             undersegmented_masks=S["underseg"].tolist(), nodes=nodes, instances=inst,
             note="level 0 = one 2D mask per node (frame = adapter id); level k = after MaskClustering iteration k; atoms of a node = exact union")
    json.dump(H, open(out / "hierarchy.json", "w"))
    np.savez_compressed(out / "atoms.npz", atom_of_point=atom.astype(np.int32), atom_kind=kind, atom_size=np.bincount(atom, minlength=A).astype(np.int32),
                        atom_n_valid=nvalid.astype(np.int32), box_member=B, vis_atom=ra, vis_frame=rf, vis_mask=rm, vis_covered=rc,
                        inst_ptr=S["inst_ptr"], inst_pts=S["inst_pts"], frames_src=S["frames_src"])
    np.savez_compressed(out / "pairs_per_frame.npz", pairs=pairs, pair_dmin_vox=dmin, rec_pair=pp, rec_frame=pf,
                        rec_both_contained=pc, rec_same_mask=ps, frames_src=S["frames_src"])
    cfg = dict(run, export=dict(voxel_m=VOXEL_M, adj_max_vox=ADJ_MAX, hash_seed=HASH_SEED, box_source=box_source, n_boxes=len(boxes or []),
                                arbitrary=["voxel_m", "adj_max_vox"], visible_rule="construction.py:114 on atoms", contained_rule="construction.py:119-120 on atoms",
                                n_atoms=A, n_fragment_atoms=int((kind == 0).sum()), n_residual_atoms=int((kind == 1).sum()), n_pairs=int(len(pairs)),
                                n_pair_records=int(len(pp)), n_instances=len(inst)), state_sha256=sha256(state_path))
    if extra_config:
        cfg.update(extra_config)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    files = [out / f for f in ("hierarchy.json", "atoms.npz", "pairs_per_frame.npz", "config.json")] + [Path(state_path)]
    (out / "sha256.txt").write_text("".join(f"{sha256(f)}  {f.name}\n" for f in files))
    return cfg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("out")
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--boxes"); g.add_argument("--no-boxes", action="store_true")
    a = ap.parse_args()
    boxes = json.load(open(a.boxes))["boxes"] if a.boxes else None
    cfg = export(a.state, a.out, boxes, box_source=a.boxes or "none")
    print(json.dumps(cfg["export"]))


if __name__ == "__main__":
    main()
