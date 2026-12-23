"""Video step 7 (part): join COLMAP sub-models across a break of the video by a LOCAL frame-to-frame pose bridge
(not by a global cloud registration). Called by build_scan.py (owner of the scan step); 0 model calls.
library: join_models(fdir, rdir, mdirs) -> list of 4x4 similarity A_m (COLMAP units of model m -> COLMAP units of model 0, None = not
  joined) + report. Order rule: mdirs[0] (largest model) never moves; repeatedly, every not-yet-placed model that has a time-adjacent
  registered frame pair (|video frame difference| <= GAP_MAX) with a placed model is bridged to the placed model with the most such pairs
  (largest unplaced model first). The break = consecutive registered frames (video order, union of the two models) that switch model;
  found from the registered frame lists, no frame ids in the code. A model with no adjacent pair or no bridge candidate stays out.
library: flag_pose_unreliable(frames, gs) -> free-space consistency check, detect + flag only (no pose change).
cli: bridge_models.py <frames_dir> <pro2_raw_dir> <out_dir> <ref_model_txt> <other_model_txt>   (one pair, report + S_other_to_ref.npy)
Method (all thresholds in PARAMS):
  1. each model is made metric as in build_scan.py: per frame r_i = median(z_pro2 / z_sfm) on its track points, s_m = median_i r_i;
     camera centre C = -R^T t * s_m; frame depth = z_pro2 * s_m / r_i (agrees with its own model).
  2. bridge pairs (a in model m, b in ref): |video(a) - video(b)| <= GAP_MAX, Depth Pro 2 depth on a. For each pair: dense optical flow
     a -> b (cv2 DIS, MEDIUM preset, half resolution) with forward-backward check (FB_PX); 3D points = depth of a back-projected
     (SIMPLE_RADIAL undistorted); 2D = flowed pixels in b; cv2.solvePnPRansac (reprojection REPROJ_PX) -> X_b = R X_a + t, in the
     metric of model m. Scale between the two metric worlds: sigma = median(z_ref_depth_b(p') / z_pred) over the PnP inliers.
     -> similarity  x_ref = sigma * R_b0 R_b1^T (x - C_b1) + C_b0  (R_* = cam->world rotation of b in each world).
     Also 2-step chains a -> c -> b through a frame c inside a break gap that is in neither model but has Depth Pro 2 depth.
  3. consensus: the candidate whose placement of the model-m frames near the break (NEAR_FRAMES) agrees best with all others.
  4. S (metric -> metric) is converted to COLMAP units: A = diag-scale(1/s_ref) S diag-scale(s_other).
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2

PARAMS = {"gap_max": 12, "fb_px": 1.0, "reproj_px": 2.0, "flow_scale": 0.5, "sample_px": 6, "min_inliers": 300, "min_track_pts": 30,
          "depth_max_m": 20.0, "near_frames": 30}


def read_txt(d):
    d = Path(d); cams = {}
    for l in open(d / "cameras.txt"):
        if l.startswith("#") or not l.strip():
            continue
        t = l.split(); cams[int(t[0])] = (t[1], int(t[2]), int(t[3]), np.array(list(map(float, t[4:]))))
    imgs = []
    L = [l for l in open(d / "images.txt") if not l.startswith("#")]
    for a, b in zip(L[0::2], L[1::2]):
        t = a.split()
        xy = np.array(b.split(), dtype=float).reshape(-1, 3) if b.strip() else np.zeros((0, 3))
        imgs.append(dict(q=np.array(list(map(float, t[1:5]))), t=np.array(list(map(float, t[5:8]))), name=t[9],
                         vid=int(Path(t[9]).stem.split("_")[1]), xy=xy[:, :2], pid=xy[:, 2].astype(np.int64)))
    pts = {}
    for l in open(d / "points3D.txt"):
        if l.startswith("#") or not l.strip():
            continue
        t = l.split(); pts[int(t[0])] = np.array(list(map(float, t[1:4])))
    return cams, imgs, pts


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def bilinear(a, u, v):
    h, w = a.shape
    u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001)
    u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int); du = u - u0; dv = v - v0
    return (a[v0, u0] * (1 - du) * (1 - dv) + a[v0, u0 + 1] * du * (1 - dv) + a[v0 + 1, u0] * (1 - du) * dv + a[v0 + 1, u0 + 1] * du * dv)


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


class Model:
    """one SfM model made metric by Depth Pro 2 (same rule as build_scan.py)."""

    def __init__(self, mdir, rdir, meta):
        cams, imgs, pts = read_txt(mdir)
        (mod, W, H, prm), = cams.values(); assert mod == "SIMPLE_RADIAL"
        self.f, self.cx, self.cy, self.k = prm; self.W, self.H = W, H
        self.rdir, self.meta = Path(rdir), meta
        self.fr = {}
        ratios = {}
        for r in imgs:
            R = qvec2rot(r["q"]); self.fr[r["vid"]] = dict(R=R, t=r["t"])
            p = self.rdir / f"inv_{r['vid']:05d}.npy"; ok = r["pid"] >= 0
            if not p.exists() or ok.sum() < PARAMS["min_track_pts"]:
                continue
            X = np.stack([pts[i] for i in r["pid"][ok]]); xy = r["xy"][ok]; zs = (X @ R.T + r["t"])[:, 2]
            zp = self.zpro2(r["vid"], xy[:, 0], xy[:, 1])
            g = (zs > 0) & (zp > 0) & (zp < PARAMS["depth_max_m"])
            if g.sum() >= PARAMS["min_track_pts"]:
                ratios[r["vid"]] = float(np.median(zp[g] / zs[g]))
        self.s = float(np.median(list(ratios.values()))); self.ratio = ratios
        for v, d in self.fr.items():
            d["C"] = -d["R"].T @ d["t"] * self.s          # metric centre
            d["Rc2w"] = d["R"].T

    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def zpro2(self, vid, u, v):
        """raw Depth Pro 2 metric depth at distorted pixels (u, v) of the original frame."""
        m = self.meta; inv = np.load(self.rdir / f"inv_{vid:05d}.npy")
        iv = bilinear(inv, u * m["GW"] / m["W"] - 0.5, v * m["GH"] / m["H"] - 0.5)
        return self.f / (m["W_upright"] * np.maximum(iv, 1e-6))

    def zmodel(self, vid, u, v):
        """depth agreeing with this model's metric world (pro2 * s / r_i)."""
        return self.zpro2(vid, u, v) * (self.s / self.ratio[vid])

    def undist_norm(self, u, v):
        p = cv2.undistortPoints(np.stack([u, v], 1).reshape(-1, 1, 2).astype(np.float64), self.K(), np.array([self.k, 0, 0, 0.0]))
        return p.reshape(-1, 2)


def flow_pair(fdir, va, vb):
    sc = PARAMS["flow_scale"]
    A = cv2.cvtColor(cv2.imread(str(Path(fdir) / f"f_{va:05d}.jpg")), cv2.COLOR_BGR2GRAY)
    B = cv2.cvtColor(cv2.imread(str(Path(fdir) / f"f_{vb:05d}.jpg")), cv2.COLOR_BGR2GRAY)
    A = cv2.resize(A, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); B = cv2.resize(B, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fw = dis.calc(A, B, None); bw = dis.calc(B, A, None)
    h, w = A.shape; st = max(1, int(PARAMS["sample_px"] * sc))
    ys, xs = np.mgrid[st // 2:h:st, st // 2:w:st]; xs = xs.ravel().astype(np.float32); ys = ys.ravel().astype(np.float32)
    f = fw[ys.astype(int), xs.astype(int)]; xb = xs + f[:, 0]; yb = ys + f[:, 1]
    inside = (xb >= 0) & (yb >= 0) & (xb < w - 1) & (yb < h - 1)
    xb_c = np.clip(xb, 0, w - 1.001); yb_c = np.clip(yb, 0, h - 1.001)
    bu = bilinear(bw[..., 0], xb_c, yb_c); bv = bilinear(bw[..., 1], xb_c, yb_c)
    fb = np.hypot(xb + bu - xs, yb + bv - ys)
    ok = inside & (fb < PARAMS["fb_px"] * sc)
    return xs[ok] / sc, ys[ok] / sc, xb[ok] / sc, yb[ok] / sc, float(ok.mean())


def rel_pose(fdir, ma, va, za_fn, mb_cam):
    """PnP of frame b against the 3D points of frame a (depth za_fn). Returns R, t (X_b = R X_a + t), inliers info."""
    ua, va_, ub, vb, fb_share = flow_pair(fdir, va, mb_cam["vid"])
    z = za_fn(ua, va_)
    g = (z > 0.2) & (z < PARAMS["depth_max_m"]) & np.isfinite(z)
    if int(g.sum()) < PARAMS["min_inliers"]:   # too few usable points: no bridge candidate (cv2 would raise an assertion)
        return None
    n = ma.undist_norm(ua[g], va_[g]); X = np.c_[n * z[g, None], z[g]]
    img = np.stack([ub[g], vb[g]], 1)
    ok, rv, tv, inl = cv2.solvePnPRansac(X, img, mb_cam["K"], mb_cam["dist"], iterationsCount=2000, reprojectionError=PARAMS["reproj_px"],
                                         confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < PARAMS["min_inliers"]:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl], img[inl], mb_cam["K"], mb_cam["dist"], rv, tv)
    R = cv2.Rodrigues(rv)[0]; t = tv.ravel()
    pr, _ = cv2.projectPoints(X[inl], rv, tv, mb_cam["K"], mb_cam["dist"])
    err = np.linalg.norm(pr.reshape(-1, 2) - img[inl], axis=1)
    Xb = X[inl] @ R.T + t
    return dict(R=R, t=t, n_pts=int(len(X)), n_inl=int(len(inl)), fb_share=fb_share, reproj_med_px=float(np.median(err)),
                img_b=img[inl], zpred_b=Xb[:, 2], rot_deg=rot_deg(R), trans_m=float(np.linalg.norm(t)))


def cam_of(M, vid):
    return dict(vid=vid, K=M.K(), dist=np.array([M.k, 0, 0, 0.0]))


def self_check(fdir, M, pairs):
    out = []
    for va, vb in pairs:
        if va not in M.ratio or vb not in M.fr:
            continue
        r = rel_pose(fdir, M, va, lambda u, v: M.zmodel(va, u, v), cam_of(M, vb))
        if r is None:
            out.append(dict(a=va, b=vb, ok=False)); continue
        A, B = M.fr[va], M.fr[vb]
        R_gt = B["R"] @ A["R"].T; t_gt = B["R"] @ (A["C"] - B["C"])   # metric, X_b = R X_a + t
        e_rot = rot_deg(r["R"] @ R_gt.T)
        e_t = float(np.linalg.norm(r["t"] - t_gt))
        out.append(dict(a=va, b=vb, ok=True, n_inl=r["n_inl"], rot_err_deg=e_rot, t_err_m=e_t, t_gt_m=float(np.linalg.norm(t_gt)),
                        rot_gt_deg=rot_deg(R_gt), reproj_med_px=r["reproj_med_px"]))
    return out


def sim_from_pair(Mm, Mr, va, vb, r):
    """similarity S (4x4, scale in the 3x3) with x_ref = S x_m, from relative pose X_b = R X_a + t (metric of model m)."""
    A = Mm.fr[va]; Rb1 = A["Rc2w"] @ r["R"].T                       # cam_b -> world_m rotation
    Cb1 = A["C"] - Rb1 @ r["t"]                                       # centre of b in world_m: X_a = R^T (X_b - t), X_b = 0
    zr = Mr.zmodel(vb, r["img_b"][:, 0], r["img_b"][:, 1])
    g = (zr > 0) & np.isfinite(zr) & (r["zpred_b"] > 0)
    sigma = float(np.median(zr[g] / r["zpred_b"][g]))
    B = Mr.fr[vb]; Rs = sigma * B["Rc2w"] @ Rb1.T
    S = np.eye(4); S[:3, :3] = Rs; S[:3, 3] = B["C"] - Rs @ Cb1
    return S, sigma


def apply_S(S, M, vid):
    """camera centre + cam->world rotation of model-m frame vid in the reference world."""
    sc = np.cbrt(np.linalg.det(S[:3, :3])); Rn = S[:3, :3] / sc
    return S[:3, :3] @ M.fr[vid]["C"] + S[:3, 3], Rn @ M.fr[vid]["Rc2w"]


def break_steps_of(Mm, Mr):
    """consecutive registered frames (video order, union of both models) that switch model: [(v_m, v_r)] (pair within GAP_MAX)."""
    seq = sorted([(v, "m") for v in Mm.fr] + [(v, "r") for v in Mr.fr])
    out = []
    for (v1, w1), (v2, w2) in zip(seq, seq[1:]):
        if w1 != w2 and v2 - v1 <= PARAMS["gap_max"]:
            out.append((v1, v2) if w1 == "m" else (v2, v1))
    return out


def bridge(fdir, rdir, Mr, Mm, chain_extra=True):
    rep = {"params": PARAMS, "s_ref": Mr.s, "s_other": Mm.s, "pairs": []}
    pairs = [(a, b) for a in sorted(Mm.ratio) for b in sorted(Mr.ratio) if abs(a - b) <= PARAMS["gap_max"]]
    cands = []
    for a, b in pairs:
        r = rel_pose(fdir, Mm, a, lambda u, v: Mm.zmodel(a, u, v), cam_of(Mr, b))
        if r is None:
            rep["pairs"].append(dict(a=a, b=b, ok=False)); continue
        S, sig = sim_from_pair(Mm, Mr, a, b, r)
        rep["pairs"].append(dict(a=a, b=b, ok=True, route="direct", n_inl=r["n_inl"], fb_share=r["fb_share"], reproj_med_px=r["reproj_med_px"],
                                 rot_deg=r["rot_deg"], trans_m=r["trans_m"], sigma=sig, S=S.tolist()))
        cands.append((a, b, S, "direct"))
    if chain_extra:          # 2-step chain a -> c -> b through a frame c in neither model that has Depth Pro 2 depth
        have = sorted(int(p.stem.split("_")[1]) for p in Path(rdir).glob("inv_*.npy"))
        gaps = [(min(vm, vr), max(vm, vr)) for vm, vr in break_steps_of(Mm, Mr)]
        mids = [c for c in have if c not in Mm.fr and c not in Mr.fr and any(lo < c < hi for lo, hi in gaps)]
        for c in mids:
            for a in [x for x in sorted(Mm.ratio) if abs(x - c) <= PARAMS["gap_max"]]:
                r1 = rel_pose(fdir, Mm, a, lambda u, v: Mm.zmodel(a, u, v), cam_of(Mm, c))
                if r1 is None:
                    continue
                # scale of c's raw pro2 depth relative to the chain: median(z_pred_c / z_pro2_c)
                zc = Mm.zpro2(c, r1["img_b"][:, 0], r1["img_b"][:, 1]); kc = float(np.median(r1["zpred_b"] / zc))
                for b in [x for x in sorted(Mr.ratio) if abs(x - c) <= PARAMS["gap_max"]]:
                    r2 = rel_pose(fdir, Mm, c, lambda u, v: Mm.zpro2(c, u, v) * kc, cam_of(Mr, b))
                    if r2 is None:
                        continue
                    R = r2["R"] @ r1["R"]; t = r2["R"] @ r1["t"] + r2["t"]
                    rr = dict(R=R, t=t, img_b=r2["img_b"], zpred_b=r2["zpred_b"])
                    S, sig = sim_from_pair(Mm, Mr, a, b, rr)
                    rep["pairs"].append(dict(a=a, b=b, ok=True, route=f"chain via {c}", n_inl=min(r1["n_inl"], r2["n_inl"]),
                                             reproj_med_px=max(r1["reproj_med_px"], r2["reproj_med_px"]), rot_deg=rot_deg(R),
                                             trans_m=float(np.linalg.norm(t)), sigma=sig, k_c=kc, S=S.tolist()))
                    cands.append((a, b, S, f"chain via {c}"))
    # consensus: transform whose placement of the model-m frames near the break agrees best with all others
    if not cands:
        rep["consensus"] = None; return rep, None
    ends = [vm for vm, _ in break_steps_of(Mm, Mr)] or [min(Mm.fr, key=lambda v: min(abs(v - b) for b in Mr.fr))]
    near = [v for v in Mm.fr if any(abs(v - e) <= PARAMS["near_frames"] for e in ends)]
    P = np.array([[apply_S(S, Mm, v)[0] for v in near] for _, _, S, _ in cands])           # cand x frame x 3
    D = np.array([[np.median(np.linalg.norm(P[i] - P[j], axis=1)) for j in range(len(P))] for i in range(len(P))])
    best = int(np.argmin(np.median(D, axis=1)))
    S = cands[best][2]
    rep["consensus"] = dict(a=cands[best][0], b=cands[best][1], route=cands[best][3], S=S.tolist(),
                            sigma=float(np.cbrt(np.linalg.det(S[:3, :3]))), spread_med_m=float(np.median(D[best])),
                            spread_p90_m=float(np.percentile(D[best], 90)), n_candidates=len(cands))
    # rotation spread among candidates vs the consensus
    rep["consensus"]["rot_spread_med_deg"] = float(np.median([rot_deg((c[2][:3, :3] / np.cbrt(np.linalg.det(c[2][:3, :3]))) @
                                                                      (S[:3, :3] / np.cbrt(np.linalg.det(S[:3, :3]))).T) for c in cands]))
    # continuity across the break: consecutive registered frames (video order) of both models in the reference world
    seq = sorted([(v, "m") for v in Mm.fr] + [(v, "r") for v in Mr.fr])
    steps = []
    for (v1, w1), (v2, w2) in zip(seq, seq[1:]):
        if w1 == w2:
            continue
        C1, R1 = apply_S(S, Mm, v1) if w1 == "m" else (Mr.fr[v1]["C"], Mr.fr[v1]["Rc2w"])
        C2, R2 = apply_S(S, Mm, v2) if w2 == "m" else (Mr.fr[v2]["C"], Mr.fr[v2]["Rc2w"])
        steps.append(dict(v1=v1, v2=v2, d_m=float(np.linalg.norm(C2 - C1)), rot_deg=rot_deg(R2 @ R1.T), video_frames=v2 - v1))
    rep["break_steps"] = steps
    return rep, S


def to_colmap_units(S, s_other, s_ref):
    """metric(other) -> metric(ref) similarity  ->  COLMAP(other) -> COLMAP(ref) similarity."""
    A = np.array(S, dtype=float).copy(); A[:3, :3] *= s_other / s_ref; A[:3, 3] /= s_ref
    return A


def join_models(fdir, rdir, mdirs):
    """place every model it can into model 0 (see module doc). Returns ([A_m or None], report)."""
    meta = json.load(open(Path(rdir) / "meta.json"))
    M = [Model(d, rdir, meta) for d in mdirs]
    A = [np.eye(4)] + [None] * (len(M) - 1)
    rep = {"params": PARAMS, "rule": "model 0 fixed; join by local flow+depth PnP bridge to the placed model with most adjacent pairs",
           "joins": [], "not_joined": []}
    progress = True
    while progress:
        progress = False
        for m in sorted([i for i in range(len(M)) if A[i] is None], key=lambda i: -len(M[i].fr)):
            adj = {j: len(break_steps_of(M[m], M[j])) for j in range(len(M)) if A[j] is not None}
            adj = {j: n for j, n in adj.items() if n > 0}
            if not adj:
                continue
            j = max(adj, key=lambda k: (adj[k], -k))
            r, S = bridge(fdir, rdir, M[j], M[m])
            r.pop("pairs_all", None)
            entry = {"model": m, "to_model": j, "dir": str(mdirs[m]), "n_registered": len(M[m].fr), "break_steps_in_model": break_steps_of(M[m], M[j]),
                     "s_other": r["s_other"], "s_ref": r["s_ref"], "consensus": r["consensus"],
                     "n_pairs_tried": len(r["pairs"]), "n_pairs_ok": sum(p["ok"] for p in r["pairs"]), "break_steps": r.get("break_steps", [])}
            if S is None:
                entry["joined"] = False; rep["joins"].append(entry); continue
            A[m] = A[j] @ to_colmap_units(S, r["s_other"], r["s_ref"])
            entry["joined"] = True; entry["A_colmap_to_model0"] = A[m].tolist(); rep["joins"].append(entry)
            progress = True
    rep["not_joined"] = [str(mdirs[i]) for i in range(len(M)) if A[i] is None]
    return A, rep


# ---------------- free-space consistency check: DETECT + FLAG only (no pose is changed) ----------------
# A frame whose Depth Pro 2 points lie in space that the other (well-registered) cameras saw as EMPTY has a wrong pose. Share = pooled
# share of a frame's depth points more than fs_margin_m IN FRONT of the depth a reference camera observed along the same ray. References =
# passing frames (iterated: failing / untested frames of the previous round left out). Untested = fewer than fs_min_tested tested points.
# Flag: a maximal run (scan = video order) of consecutive failing frames of length >= run_min_frames -> pose_unreliable (build_scan writes
# it into the frame json and scan_report; the stage-1 frame-set copy <scan>__A and the judge frames leave those frames out). Isolated
# failing frames (shorter runs) stay usable and are only listed. Called by build_scan AFTER the gravity frame: poses, up and yaw are
# exactly those without the check.
FS_PARAMS = {"fs_step": 6, "fs_depth_min_m": 0.2, "fs_depth_max_m": 6.0, "fs_margin_m": 0.3, "fs_front_m": 0.3, "fs_ref_stride": 2,
             "fs_nbr_excl_vid": 30, "fs_thr": 0.30, "fs_iters": 6, "fs_min_tested": 300, "run_min_frames": 5}
FS_ARBITRARY = ["fs_thr", "fs_margin_m", "fs_nbr_excl_vid", "fs_depth_max_m", "fs_min_tested", "run_min_frames"]
# fs_thr 0.30: at 0.10 one development room had 182/459 frames flagged
# (40 %). Share histogram of that room [0-.05:196, .05-.1:69, .1-.2:97, .2-.3:15, .3-.5:15, .5-.7:16, .7-1:51]: the 0.1-0.2 bulk is
# background noise of mono depth; 0.30 sits in the gap above it. Still arbitrary; threshold chosen after seeing this one development room.
FS_THR_REASON = "0.30: above the 0.1-0.2 noise bulk of the share histogram; chosen after seeing one development room"


def _frame_pts(fr, step):
    z = fr["z"][::step, ::step]
    m = (z > FS_PARAMS["fs_depth_min_m"]) & (z < FS_PARAMS["fs_depth_max_m"])
    return np.stack([fr["xn"][::step, ::step][m] * z[m], fr["yn"][::step, ::step][m] * z[m], z[m]], 1)


def _viol_counts(P, owner_vid, refs, gs):
    """tested / violating counts per point (P world points, owner_vid video frame of each point) against the reference frames."""
    tot = np.zeros(len(P)); bad = np.zeros(len(P))
    for fr in refs:
        x = (P - fr["C"]) @ fr["R"].T
        use = (x[:, 2] > FS_PARAMS["fs_front_m"]) & (np.abs(owner_vid - fr["vid"]) > FS_PARAMS["fs_nbr_excl_vid"])
        if not use.any():
            continue
        idx = np.nonzero(use)[0]; x = x[idx]
        u = fr["f"] * x[:, 0] / x[:, 2] + fr["cx"]; v = fr["f"] * x[:, 1] / x[:, 2] + fr["cy"]
        gu = np.round(u * gs[0] - 0.5).astype(int); gv = np.round(v * gs[1] - 0.5).astype(int)
        H, W = fr["z"].shape
        ins = (gu >= 0) & (gu < W) & (gv >= 0) & (gv < H)
        idx, x, gu, gv = idx[ins], x[ins], gu[ins], gv[ins]
        d = fr["z"][gv, gu]
        val = (d > FS_PARAMS["fs_depth_min_m"]) & (d < FS_PARAMS["fs_depth_max_m"])
        tot[idx[val]] += 1
        bad[idx[val & (x[:, 2] < d - FS_PARAMS["fs_margin_m"])]] += 1
    return tot, bad


def free_space_shares(frames, ref_ids, gs):
    """violation share and tested count per frame vs the reference frames ref_ids (indices into frames)."""
    Ps, own, ownv = [], [], []
    for n_, fr in enumerate(frames):
        Pc = _frame_pts(fr, FS_PARAMS["fs_step"]); Ps.append(Pc @ fr["R"] + fr["C"]); own.append(np.full(len(Pc), n_)); ownv.append(np.full(len(Pc), fr["vid"]))
    P = np.concatenate(Ps); own = np.concatenate(own); ownv = np.concatenate(ownv)
    tot, bad = _viol_counts(P, ownv, [frames[j] for j in ref_ids], gs)
    T = np.bincount(own, tot, len(frames)); B = np.bincount(own, bad, len(frames))
    return np.where(T > 0, B / np.maximum(T, 1), 0.0), T


def free_space_check(frames, gs):
    p = FS_PARAMS; n = len(frames); stride_ids = list(range(0, n, p["fs_ref_stride"]))
    fail = np.zeros(n, bool); unt = np.zeros(n, bool); hist = []
    for it in range(p["fs_iters"]):
        refs = [j for j in stride_ids if not (fail[j] or unt[j])]
        V, T = free_space_shares(frames, refs, gs)
        new = (V > p["fs_thr"]) & (T >= p["fs_min_tested"]); newu = T < p["fs_min_tested"]
        hist.append(int(new.sum()))
        if (new == fail).all() and (newu == unt).all():
            break
        fail, unt = new, newu
    refs = [j for j in stride_ids if not (fail[j] or unt[j])]
    V0, T0 = free_space_shares(frames, refs, gs)
    fail = (V0 > p["fs_thr"]) & (T0 >= p["fs_min_tested"]); unt = T0 < p["fs_min_tested"]
    print("free-space check: failing per iteration", hist, "-> fail", int(fail.sum()), "untested", int(unt.sum()), flush=True)
    return dict(V0=V0, T0=T0, fail=fail, unt=unt, refs=refs, hist=hist)


# ---------------- block growth: the whole mis-registered segment, not only its >= fs_thr core ----------------
# A drifted SfM segment fails the free-space check only in its core; its shoulders carry the same wrong pose with a lower share
# (seen in front of a large TV: core flagged, the shoulders added ghost objects). Each flagged run is grown frame by frame into its neighbours while the
# neighbour (a) has share > grow_thr (above the median background of passing frames) and (b) is NOT pose-confirmed = no wide-baseline
# image match (SIFT, ratio, mutual, F-RANSAC) to a passing frame of ANOTHER pass (> sup_excl_vid video frames away) whose F inliers agree
# with the stored relative pose (median epipolar error <= sup_epi_px). A gap of <= grow_gap_max frames with no verified image match at all
# between the grown run and a further failing frame is bridged (same unsupported segment). Growth never crosses an implausible camera step
# (> motion_max_m_s or > motion_max_deg_s; the segment ends there). Detect + flag only; no pose changes. All values arbitrary (chosen
# after seeing one development room).
GROW_PARAMS = {"grow_thr": 0.10, "grow_gap_max": 10, "grow_window": 45, "sup_excl_vid": 150, "sup_ref_stride": 3, "sift_features": 3000,
               "sift_ratio": 0.8, "sup_min_inl": 30, "sup_f_px": 3.0, "sup_epi_px": 4.0, "motion_max_m_s": 1.5, "motion_max_deg_s": 120.0, "fps": 30.0}
GROW_ARBITRARY = list(GROW_PARAMS)


def _sift_img(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE); im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    kp, d = cv2.SIFT_create(nfeatures=GROW_PARAMS["sift_features"]).detectAndCompute(im, None)
    return np.float32([q.pt for q in kp]) * 2.0, d


def _support_pair(fa, fb, ka, kb):
    """(n verified F inliers, median epipolar px under the stored poses) or None. fa/fb build_scan frames (R w2c, C, f, cx, cy)."""
    (pa, da), (pb, db) = ka, kb
    if da is None or db is None or len(pa) < 10 or len(pb) < 10:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2); ab = bf.knnMatch(da, db, k=2); ba = {m.queryIdx: m.trainIdx for m, *_ in bf.knnMatch(db, da, k=1)}
    g = [m for m, m2 in (x for x in ab if len(x) == 2) if m.distance < GROW_PARAMS["sift_ratio"] * m2.distance and ba.get(m.trainIdx) == m.queryIdx]
    if len(g) < GROW_PARAMS["sup_min_inl"]:
        return None
    A = pa[[m.queryIdx for m in g]]; B = pb[[m.trainIdx for m in g]]
    F, mk = cv2.findFundamentalMat(A, B, cv2.FM_RANSAC, GROW_PARAMS["sup_f_px"], 0.999)
    if F is None or mk is None or mk.sum() < GROW_PARAMS["sup_min_inl"]:
        return None
    mk = mk.ravel() > 0; A, B = A[mk], B[mk]
    R = fb["R"] @ fa["R"].T; t = fb["R"] @ (fa["C"] - fb["C"])
    if np.linalg.norm(t) < 1e-9:
        return int(mk.sum()), None
    Ka = np.array([[fa["f"], 0, fa["cx"]], [0, fa["f"], fa["cy"]], [0, 0, 1.0]]); Kb = np.array([[fb["f"], 0, fb["cx"]], [0, fb["f"], fb["cy"]], [0, 0, 1.0]])
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]); Fs = np.linalg.inv(Kb).T @ tx @ R @ np.linalg.inv(Ka)
    l = np.c_[A, np.ones(len(A))] @ Fs.T
    e = np.abs((np.c_[B, np.ones(len(B))] * l).sum(1)) / np.maximum(np.hypot(l[:, 0], l[:, 1]), 1e-9)
    return int(mk.sum()), float(np.median(e))


def image_support(frames, img_paths, queries, passing):
    """per query frame index: n_ver (frames of another pass with verified matches), n_cons (of those, pose-consistent)."""
    p = GROW_PARAMS; refs = [j for j in passing[::p["sup_ref_stride"]]]; K = {}
    def kp(i):
        if i not in K:
            K[i] = _sift_img(img_paths[i])
        return K[i]
    out = {}
    for q in queries:
        nv = nc = 0
        for r in refs:
            if abs(frames[r]["vid"] - frames[q]["vid"]) <= p["sup_excl_vid"]:
                continue
            m = _support_pair(frames[q], frames[r], kp(q), kp(r))
            if m is not None:
                nv += 1; nc += int(m[1] is not None and m[1] <= p["sup_epi_px"])
        out[q] = {"n_ver": nv, "n_cons": nc}
    return out


def _step_ok(frames, a, b):
    p = GROW_PARAMS; dt = max(abs(frames[b]["vid"] - frames[a]["vid"]), 1) / p["fps"]
    d = float(np.linalg.norm(frames[b]["C"] - frames[a]["C"])); ang = rot_deg(frames[b]["R"] @ frames[a]["R"].T)
    return d / dt <= p["motion_max_m_s"] and ang / dt <= p["motion_max_deg_s"]


def grow_runs(frames, runs, share, fail, sup):
    """runs (scan index ranges) -> grown runs. sup: image_support() rows for every frame within grow_window of a run."""
    p = GROW_PARAMS; n = len(frames); out = []
    unconf = lambda k: sup.get(k, {"n_cons": 0})["n_cons"] == 0
    for a, b in runs:
        for d in (-1, 1):
            e = a if d < 0 else b
            while True:
                k = e + d
                if 0 <= k < n and _step_ok(frames, e, k) and (fail[k] or (share[k] > p["grow_thr"] and unconf(k))):
                    e = k; continue
                # bridge: gap of frames with no verified image match at all, then a failing frame, no implausible step
                j, ok = k, False
                while 0 <= j < n and abs(j - e) <= p["grow_gap_max"] + 1 and _step_ok(frames, j - d, j):
                    if fail[j] and j != k:
                        ok = True; break
                    if sup.get(j, {"n_ver": 1})["n_ver"] > 0:
                        break
                    j += d
                if ok:
                    e = j; continue
                break
            if d < 0:
                a = e
            else:
                b = e
        out.append((a, b))
    out.sort(); merged = []
    for a, b in out:
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def flag_pose_unreliable(frames, gs, img_paths=None):
    """frames in scan order (build_scan dicts; NOT modified). -> report: per frame share / tested / status, runs of >= run_min_frames
    consecutive failing frames (scan index ranges, inclusive) = pose_unreliable, grown over their unsupported neighbours when img_paths
    (undistorted image per frame) is given, isolated failing frames (listed, still usable)."""
    chk = free_space_check(frames, gs)
    return flag_from_check(frames, chk, img_paths)


def flag_from_check(frames, chk, img_paths=None):
    fail = chk["fail"]; n = len(frames)
    runs, k = [], 0
    while k < n:
        if fail[k]:
            e = k
            while e + 1 < n and fail[e + 1]:
                e += 1
            runs.append((k, e)); k = e + 1
        else:
            k += 1
    long_runs = [(a, b) for a, b in runs if b - a + 1 >= FS_PARAMS["run_min_frames"]]
    core = sorted(i for a, b in long_runs for i in range(a, b + 1)); sup = {}
    if img_paths is not None and long_runs:
        w = GROW_PARAMS["grow_window"]; cs = set(core)
        queries = sorted({k for a, b in long_runs for k in range(max(0, a - w), min(n, b + w + 1))} - cs)
        passing = [j for j in range(n) if not fail[j] and not chk["unt"][j]]
        sup = image_support(frames, img_paths, queries, passing)
        long_runs = grow_runs(frames, long_runs, chk["V0"], fail, sup)
    flagged = sorted(i for a, b in long_runs for i in range(a, b + 1))
    fl = set(flagged)
    isolated = sorted(i for a, b in runs if b - a + 1 < FS_PARAMS["run_min_frames"] for i in range(a, b + 1) if i not in fl)
    status = ["pose_unreliable" if i in fl else "fail_isolated" if fail[i] else "untested" if chk["unt"][i] else "pass" for i in range(n)]
    return {"params": FS_PARAMS, "arbitrary": FS_ARBITRARY, "fs_thr_reason": FS_THR_REASON, "iterations_fail_counts": chk["hist"], "n_fail": int(fail.sum()),
            "n_untested": int(chk["unt"].sum()), "n_refs": len(chk["refs"]),
            "pose_unreliable_runs_scan": [[a, b] for a, b in long_runs],
            "pose_unreliable_runs_video": [[int(frames[a]["vid"]), int(frames[b]["vid"])] for a, b in long_runs],
            "pose_unreliable": flagged, "n_pose_unreliable": len(flagged), "pose_unreliable_core": core,
            "grown": sorted(set(flagged) - set(core)), "grow_params": GROW_PARAMS if img_paths is not None else None,
            "grow_arbitrary": GROW_ARBITRARY if img_paths is not None else None,
            "image_support": {str(k): v for k, v in sup.items()},
            "fail_isolated": isolated, "n_fail_isolated": len(isolated),
            "per_frame": [{"k": i, "vid": int(frames[i]["vid"]), "share": round(float(chk["V0"][i]), 4), "tested": int(chk["T0"][i]),
                           "status": status[i]} for i in range(n)]}


def main():
    fdir, rdir, out, ref_dir, oth_dir = sys.argv[1:6]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(Path(rdir) / "meta.json"))
    rep, S = bridge(fdir, rdir, Model(ref_dir, rdir, meta), Model(oth_dir, rdir, meta))
    json.dump(rep, open(out / "bridge_report.json", "w"), indent=1)
    if S is not None:
        np.save(out / "S_other_to_ref.npy", S)
    print(json.dumps({k: rep.get(k) for k in ("s_ref", "s_other", "consensus", "break_steps")}, indent=1))


if __name__ == "__main__":
    main()
