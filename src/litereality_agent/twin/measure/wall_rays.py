"""wall_rays (0 model calls): observation rays as evidence for / against stage-1 walls.

Input : cameras.json (twin.measure.cameras/2: per frame c2w_cv, K, depth png in mm at depth_wh, optional person_mask)
        room_frame.json (twin.measure.room_frame/3: walls start/end world xy, floor_z, ceiling_z, openings)
Output: one json: per wall evidence + decision (keep / drop / partition), openings found, ceiling from rays,
        new outline, and the count of walls each threshold decided. No scene names or coordinates in here.

Rule (per wall = vertical rectangle start..end x floor_z..ceiling_z):
  PASS ray = camera->depth segment crosses the rectangle and its measured surface lies > MARGIN behind the plane.
  END  ray = its measured surface lies within MARGIN of the plane inside the rectangle.
  Evidence is binned in CELL x CELL cells over the rectangle; a cell is 'pass' / 'end' by majority (>= MIN_RAYS seen).
  (a) drop       : pass cells >= DROP_SHARE of seen cells.
      partition  : dropped / kept wall whose end rays stop below the ceiling with pass cells above them -> not full height.
  (b) opening    : kept wall, one 4-connected component of pass cells touching the floor row, >= OPEN_MIN_W wide,
                   >= OPEN_MIN_H high, with end cells on at least one side -> opening (its along / height extent).
  (c) ceiling    : mode of end-point z of rays pointing up (dir z >= UP_SIN) above the highest camera.
"""
import json, sys, math
import numpy as np
from PIL import Image

# ---- every threshold in one place: value, kind -------------------------------------------------------------------
P = {
    "STRIDE_PX": (2, "arbitrary: every 2nd depth pixel"),
    "NOISE_Q": (0.5, "derived: depth noise sigma = 1.4826 x median |end-point offset - wall median| (robust sigma), median over well-seen walls"),
    "MARGIN_SIGMA": (2.0, "arbitrary: MARGIN = this x measured sigma"),
    "END_FLOOR_BAND_M": (0.15, "arbitrary: end points this close to the floor are floor, not wall"),
    "CAMS_BOTH_MIN": (5, "arbitrary: cameras on BOTH sides of a wall (rays pass or end on it) needed for the both-sides drop"),
    "BOTH_PASS_SHARE": (0.25, "arbitrary: both-sides wall dropped if pass cells >= this share (a real two-sided wall stops rays from both sides)"),
    "NOISE_NEAR_M": (0.5, "arbitrary: end points within this of a wall plane used to measure noise"),
    "NOISE_MIN_PTS": (2000, "arbitrary: a wall needs this many near points to enter the noise estimate"),
    "MARGIN_MIN_M": (0.10, "arbitrary: lower bound of MARGIN; MARGIN = max(this, measured noise) (derived)"),
    "CELL_M": (0.25, "arbitrary: evidence cell size along x height"),
    "MIN_RAYS": (5, "arbitrary: rays needed for a cell to count as seen"),
    "PASS_OVER_END": (2.0, "arbitrary: cell is pass if pass >= this x end"),
    "DROP_SHARE": (0.5, "arbitrary: drop wall if pass cells >= this share of seen cells"),
    "MIN_SEEN_CELLS": (4, "arbitrary: fewer seen cells -> no evidence -> keep"),
    "PART_TOP_GAP_M": (0.3, "arbitrary: end-ray top this far below ceiling + pass cells above -> partition"),
    "PART_ABOVE_SHARE": (0.6, "arbitrary: share of seen cells above the end top that must be pass for partition"),
    "OPEN_MIN_W_M": (0.6, "arbitrary: smallest door / passage width"),
    "OPEN_MIN_H_M": (1.5, "arbitrary: smallest door / passage height"),
    "OPEN_COL_SHARE": (0.5, "arbitrary: a wall column is open if pass rays >= this share of (pass + end) rays between the floor band and OPEN_MIN_H_M"),
    "HOLE_PASS_MIN": (0.25, "arbitrary: a stage-1 hole is kept if pass rays >= this share of its (pass + end) rays (a closed door leaf stops rays, so this is low)"),
    "UP_SIN": (0.5, "arbitrary: ray counts as pointing up if its unit dir z >= this (30 deg)"),
    "CEIL_BIN_M": (0.05, "arbitrary: z histogram bin for the ceiling"),
}
def p(k): return P[k][0]

def load_rays(cams_json, stride):
    cams = json.load(open(cams_json))["cameras"]
    C, X, F = rays_from_cams(cams, stride)
    return C, X, F, cams

def rays_from_cams(cams, stride):
    Cs, Xs, F = [], [], []
    for i, c in enumerate(cams):
        T = np.array(c["c2w_cv"], float); K = np.array(c["K"], float)
        D = np.array(Image.open(c["depth"])).astype(np.float64) / 1000.0
        h, w = D.shape; sx = w / float(c["width"]); sy = h / float(c["height"])
        v, u = np.mgrid[0:h:stride, 0:w:stride]
        d = D[v, u]; ok = d > 0
        if c.get("person_mask"):
            M = np.array(Image.open(c["person_mask"]).convert("L").resize((w, h), Image.NEAREST)) > 127
            ok &= ~M[v, u]
        x = ((u + 0.5) / sx - K[0, 2]) / K[0, 0]; y = ((v + 0.5) / sy - K[1, 2]) / K[1, 1]
        pc = np.stack([x * d, y * d, d], -1)[ok]
        Xs.append(pc @ T[:3, :3].T + T[:3, 3]); Cs.append(np.repeat(T[None, :3, 3], len(pc), 0)); F.append(np.full(len(pc), i))
    return np.concatenate(Cs), np.concatenate(Xs), np.concatenate(F)

def wall_geom(w):
    a = np.array(w["start"][:2], float); b = np.array(w["end"][:2], float)
    L = float(np.linalg.norm(b - a)); u = (b - a) / L; n = np.array([-u[1], u[0]])
    return a, u, n, L

def evidence(w, C, X, F, fz, cz, margin):
    a, u, n, L = wall_geom(w)
    sC = (C[:, :2] - a) @ n; sX = (X[:, :2] - a) @ n
    aX = (X[:, :2] - a) @ u
    endm = (np.abs(sX) <= margin) & (aX >= 0) & (aX <= L) & (X[:, 2] >= fz + p("END_FLOOR_BAND_M")) & (X[:, 2] <= cz)
    cross = (np.sign(sC) != np.sign(sX)) & (np.abs(sX) > margin)
    t = np.where(cross, sC / np.where(sC - sX == 0, 1, sC - sX), 0)
    Pt = C + t[:, None] * (X - C)
    aP = (Pt[:, :2] - a) @ u
    passm = cross & (aP >= 0) & (aP <= L) & (Pt[:, 2] >= fz) & (Pt[:, 2] <= cz)
    cell = p("CELL_M"); na = max(1, int(math.ceil(L / cell))); nh = max(1, int(math.ceil((cz - fz) / cell)))
    def grid(al, z):
        i = np.clip((al / cell).astype(int), 0, na - 1); j = np.clip(((z - fz) / cell).astype(int), 0, nh - 1)
        g = np.zeros((nh, na), int); np.add.at(g, (j, i), 1); return g
    gp = grid(aP[passm], Pt[passm, 2]); ge = grid(aX[endm], X[endm, 2])
    seen = (gp + ge) >= p("MIN_RAYS")
    cp = seen & (gp >= p("PASS_OVER_END") * np.maximum(ge, 1)); ce = seen & ~cp
    side = np.sign(sC[passm | endm]); fr = F[passm | endm]
    cams_plus = len(set(fr[side > 0].tolist())); cams_minus = len(set(fr[side < 0].tolist()))
    # cameras seeing the wall with pass rays from each side
    sp = np.sign(sC[passm]); fp = F[passm]
    pass_cams_plus = len(set(fp[sp > 0].tolist())); pass_cams_minus = len(set(fp[sp < 0].tolist()))
    zend = X[endm, 2]
    return dict(L=L, na=na, nh=nh, n_pass=int(passm.sum()), n_end=int(endm.sum()), seen_cells=int(seen.sum()),
                pass_cells=int(cp.sum()), end_cells=int(ce.sum()), cams_plus=cams_plus, cams_minus=cams_minus,
                pass_cams_plus=pass_cams_plus, pass_cams_minus=pass_cams_minus,
                end_top_z=None if len(zend) < 50 else float(np.quantile(zend, 0.98)),
                _cp=cp, _ce=ce, _seen=seen, _gp=gp, _ge=ge)

def components(m):
    lab = -np.ones(m.shape, int); k = 0
    for j0, i0 in zip(*np.nonzero(m)):
        if lab[j0, i0] >= 0: continue
        st = [(j0, i0)]; lab[j0, i0] = k
        while st:
            j, i = st.pop()
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                jj, ii = j + dj, i + di
                if 0 <= jj < m.shape[0] and 0 <= ii < m.shape[1] and m[jj, ii] and lab[jj, ii] < 0:
                    lab[jj, ii] = k; st.append((jj, ii))
        k += 1
    return lab, k

def decide(w, ev, fz, cz):
    cell = p("CELL_M"); out = {"decision": "keep", "rule": "no pass evidence", "openings": []}
    seen, cp, ce = ev["_seen"], ev["_cp"], ev["_ce"]
    if ev["seen_cells"] < p("MIN_SEEN_CELLS"):
        out["rule"] = "MIN_SEEN_CELLS (no evidence, keep)"; return out
    share = ev["pass_cells"] / ev["seen_cells"]; out["pass_share"] = round(share, 3)
    # partition test: end rays stop below the ceiling and the seen cells above are mostly pass
    top = ev["end_top_z"]
    if top is not None and top < cz - p("PART_TOP_GAP_M"):
        r0 = int((top - fz) / cell) + 1
        ab_seen = seen[r0:].sum(); ab_pass = cp[r0:].sum()
        if ab_seen >= p("MIN_SEEN_CELLS") and ab_pass >= p("PART_ABOVE_SHARE") * ab_seen and ce[:r0].sum() >= p("MIN_SEEN_CELLS"):
            out.update(decision="partition", rule="PART_TOP_GAP_M+PART_ABOVE_SHARE", height_m=round(top - fz, 2)); return out
    rule = "DROP_SHARE" if share >= p("DROP_SHARE") else (
        "CAMS_BOTH_MIN+BOTH_PASS_SHARE" if min(ev["cams_plus"], ev["cams_minus"]) >= p("CAMS_BOTH_MIN") and share >= p("BOTH_PASS_SHARE") else None)
    if rule:
        if top is not None and top < cz - p("PART_TOP_GAP_M") and ce.sum() >= p("MIN_SEEN_CELLS"):
            out.update(decision="partition", rule=rule + " -> PART_TOP_GAP_M (end rays stop below the ceiling)", height_m=round(top - fz, 2)); return out
        out.update(decision="drop", rule=rule); return out
    gp, ge = ev["_gp"], ev["_ge"]
    r1 = max(1, int(round(p("OPEN_MIN_H_M") / cell)))
    cp_ = gp[:r1].sum(0); ce_ = ge[:r1].sum(0); tot = cp_ + ce_
    col_open = (tot >= p("MIN_RAYS")) & (cp_ >= p("OPEN_COL_SHARE") * np.maximum(tot, 1))
    col_closed = (tot >= p("MIN_RAYS")) & ~col_open
    i = 0
    while i < len(col_open):
        if not col_open[i]:
            i += 1; continue
        i2 = i
        while i2 + 1 < len(col_open) and col_open[i2 + 1]: i2 += 1
        wid = (i2 - i + 1) * cell
        flank = (i > 0 and col_closed[i - 1]) or (i2 + 1 < len(col_open) and col_closed[i2 + 1])
        if wid >= p("OPEN_MIN_W_M") and flank:
            rp = gp[:, i:i2 + 1].sum(1); re_ = ge[:, i:i2 + 1].sum(1); top = r1
            while top < len(rp) and rp[top] >= p("OPEN_COL_SHARE") * max(rp[top] + re_[top], 1) and rp[top] + re_[top] >= p("MIN_RAYS"): top += 1
            out["openings"].append(dict(kind="door_or_passage", along_m=[round(i * cell, 2), round(min((i2 + 1) * cell, ev["L"]), 2)],
                                        height_m=round(min(top * cell, cz - fz), 2), pass_share_door_band=round(float(cp_[i:i2 + 1].sum() / max(tot[i:i2 + 1].sum(), 1)), 3),
                                        rule="OPEN_COL_SHARE+OPEN_MIN_W_M+flank"))
        i = i2 + 1
    if out["openings"]: out["rule"] = "opening(s) in kept wall"
    return out

def measure_noise(walls, C, X, fz, cz):
    offs = []
    for w in walls:
        a, u, n, L = wall_geom(w)
        sX = (X[:, :2] - a) @ n; aX = (X[:, :2] - a) @ u
        m = (np.abs(sX) <= p("NOISE_NEAR_M")) & (aX >= 0) & (aX <= L) & (X[:, 2] >= fz) & (X[:, 2] <= cz)
        if m.sum() >= p("NOISE_MIN_PTS"):
            s = sX[m]; offs.append((w["id"], int(m.sum()), 1.4826 * float(np.quantile(np.abs(s - np.median(s)), p("NOISE_Q")))))
    q = float(np.median([o[2] for o in offs])) if offs else None
    return q, offs

def ceiling_from_rays(C, X, fz):
    d = X - C; dn = d / np.linalg.norm(d, axis=1, keepdims=True)
    m = (dn[:, 2] >= p("UP_SIN")) & (X[:, 2] > C[:, 2].max())
    if m.sum() < 100: return None, int(m.sum())
    z = X[m, 2]; b = p("CEIL_BIN_M"); h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + b, b))
    return float(e[h.argmax()] + b / 2), int(m.sum())

def chain_order(walls):
    """outline = walls linked end->start into a loop; others are interior."""
    key = lambda q: (round(q[0], 3), round(q[1], 3))
    by_start = {key(w["start"]): w for w in walls}
    best = []
    for w0 in walls:
        seq = [w0]; cur = w0
        while True:
            nx = by_start.get(key(cur["end"]))
            if nx is None or nx is w0 or nx in seq: break
            seq.append(nx); cur = nx
        if by_start.get(key(cur["end"])) is w0 and len(seq) > len(best): best = seq
    return [w["id"] for w in best]

def outline_after(walls, order, removed):
    """polygon of kept chain walls (start and end of each); a run of removed walls is closed by one straight closure
    segment from the last kept end to the next kept start (an outline closure, not a built wall)."""
    W = {w["id"]: w for w in walls}; pts = []; closures = []
    kept = [wid for wid in order if wid not in removed]
    for k, wid in enumerate(kept):
        pts.append(list(W[wid]["start"][:2])); pts.append(list(W[wid]["end"][:2]))
        nxt = kept[(k + 1) % len(kept)]
        if order.index(nxt) != (order.index(wid) + 1) % len(order):
            closures.append([wid, nxt])
    return pts, closures

def inside(pt, poly):
    x, y = pt; c = False
    for i in range(len(poly)):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
    return c

def wall_in_front(cams, frames, walls, fz, cz, openings_by_wall, tol):
    rows = []
    for f in frames:
        c = cams[f]; T = np.array(c["c2w_cv"]); Cc = T[:3, 3]
        D = np.array(Image.open(c["depth"])).astype(float) / 1000; h, w = D.shape
        cen = D[int(.4 * h):int(.6 * h), int(.4 * w):int(.6 * w)]; dep = float(np.median(cen[cen > 0]))
        K = np.array(c["K"]); sx = w / float(c["width"]); sy = h / float(c["height"])
        v, u = np.mgrid[0:h:4, 0:w:4]; dd = D[v, u]
        dirs = np.stack([((u + .5) / sx - K[0, 2]) / K[0, 0], ((v + .5) / sy - K[1, 2]) / K[1, 1], np.ones_like(dd, float)], -1).reshape(-1, 3) @ T[:3, :3].T
        dd = dd.reshape(-1); hit = np.full(len(dirs), np.inf); ax = T[:3, 2]; hit_ax = (np.inf, None)
        for wl in walls:
            a, uu, n, L = wall_geom(wl)
            for dv, is_ax in ((dirs, False), (ax[None], True)):
                den = dv[:, :2] @ n; s0 = (Cc[:2] - a) @ n
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = -s0 / den
                Pt = Cc + t[:, None] * dv; al = (Pt[:, :2] - a) @ uu
                ok = (t > 0.05) & (al >= 0) & (al <= L) & (Pt[:, 2] >= fz) & (Pt[:, 2] <= cz)
                for o in openings_by_wall.get(wl["id"], []):
                    ok &= ~((al >= o["along_m"][0]) & (al <= o["along_m"][1]) & (Pt[:, 2] <= fz + o["height_m"]))
                if is_ax:
                    if ok[0] and t[0] < hit_ax[0]: hit_ax = (float(t[0]), wl["id"])
                else:
                    hit = np.where(ok & (t < hit), t, hit)
        valid = dd > 0
        frac = float(((hit < dd - tol) & valid).sum() / max(valid.sum(), 1))
        rows.append(dict(frame=f, cam=[round(x, 2) for x in Cc], scan_depth_axis_m=round(dep, 2),
                         wall_axis_m=None if not np.isfinite(hit_ax[0]) else round(hit_ax[0], 2), wall=hit_ax[1],
                         axis_violation=bool(np.isfinite(hit_ax[0]) and hit_ax[0] < dep - tol),
                         pixel_share_wall_in_front=round(frac, 4)))
    return rows

def run(cams_json, room_json, out_json, judge_frames=None):
    rf = json.load(open(room_json)); walls = rf["walls"]; fz, cz = rf["floor_z"], rf["ceiling_z"]
    C, X, F, cams = load_rays(cams_json, p("STRIDE_PX"))
    noise, noise_rows = measure_noise(walls, C, X, fz, cz)
    margin = max(p("MARGIN_MIN_M"), p("MARGIN_SIGMA") * (noise or 0))
    res = {}; counts = {}
    for w in walls:
        ev = evidence(w, C, X, F, fz, cz, margin); d = decide(w, ev, fz, cz)
        res[w["id"]] = {**{k: v for k, v in ev.items() if not k.startswith("_")}, **d,
                        "pass_grid": ev["_cp"].astype(int).tolist(), "end_grid": ev["_ce"].astype(int).tolist()}
        counts[d["rule"]] = counts.get(d["rule"], 0) + 1
    ceil, n_up = ceiling_from_rays(C, X, fz)
    order = chain_order(walls)
    removed = {k for k, v in res.items() if v["decision"] in ("drop", "partition")}
    poly_before = [list(next(w for w in walls if w["id"] == i)["start"][:2]) for i in order]
    poly_after, closures = outline_after(walls, order, removed)
    kept = [w for w in walls if w["id"] not in removed]
    openings = {k: v["openings"] for k, v in res.items() if v["openings"] and k not in removed}
    out = dict(params={k: {"value": v[0], "kind": v[1]} for k, v in P.items()}, noise_m=noise, noise_walls=noise_rows,
               margin_m=margin, n_rays=int(len(C)), floor_z=fz, ceiling_z_stage1=cz,
               ceiling_from_rays_z=ceil, ceiling_from_rays_height_m=None if ceil is None else round(ceil - fz, 2), n_up_rays=n_up,
               ceiling_plane_fit_z=rf.get("diagnostic_plane_fit", {}).get("ceiling_z"),
               rule_counts=counts, outline_order=order, removed=sorted(removed), closures_before=closures,
               poly_before=poly_before, poly_after=poly_after, openings=openings,
               existing_openings=rf.get("openings", []), walls=res)
    if judge_frames is not None:
        jin_b = [inside(np.array(cams[f]["c2w_cv"])[:2, 3], poly_before) for f in judge_frames]
        jin_a = [inside(np.array(cams[f]["c2w_cv"])[:2, 3], poly_after) for f in judge_frames]
        out["judge_inside_before"] = int(sum(jin_b)); out["judge_inside_after"] = int(sum(jin_a)); out["judge_n"] = len(judge_frames)
        out["judge_outside_after"] = [f for f, i in zip(judge_frames, jin_a) if not i]
        for tag, wl, op in (("before", walls, {}), ("after", kept, openings)):
            rows = wall_in_front(cams, judge_frames, wl, fz, cz, op, margin)
            out[f"judge_wall_front_{tag}"] = rows
            out[f"judge_axis_violations_{tag}"] = [r["frame"] for r in rows if r["axis_violation"]]
    json.dump(out, open(out_json, "w"), indent=1)
    return out

if __name__ == "__main__":
    cams_json, room_json, out_json = sys.argv[1:4]
    jf = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
    o = run(cams_json, room_json, out_json, jf)
    print(json.dumps({k: o[k] for k in ("noise_m", "margin_m", "n_rays", "ceiling_from_rays_height_m", "rule_counts", "removed", "openings")}, indent=0))
    for k, v in o["walls"].items():
        print(k, v["decision"], v.get("pass_share"), "seen", v["seen_cells"], "pass/end rays", v["n_pass"], v["n_end"],
              "cams+/-", v["cams_plus"], v["cams_minus"], "passcams+/-", v["pass_cams_plus"], v["pass_cams_minus"], "endtop", v["end_top_z"], v["openings"])
    for k in ("judge_inside_before", "judge_inside_after", "judge_outside_after", "judge_axis_violations_before", "judge_axis_violations_after"):
        if k in o: print(k, o[k])


def stage1_holes(stage1_dir, walls, fz):
    """stage-1 wall_holes.pkl (RoomPlan-style holes per wall usda) -> openings in room-frame form.
    Assumed local frame (not documented in the pickle): dimension [[u0, z0], [u1, z1]] centred on the wall
    (along = u + L/2 from start, height above floor = z + H/2)."""
    import pickle
    from pathlib import Path
    f = Path(stage1_dir) / "wall_holes.pkl"
    if not f.is_file(): return []
    d = pickle.load(open(f, "rb")); W = {w["id"]: w for w in walls}; out = []
    for k, v in d.items():
        wid = Path(k).stem
        if not v or wid not in W: continue
        L = W[wid]["length_m"]; H = W[wid].get("height_m") or 0.0
        for nm, ty, dim in zip(v["name"], v["type"], v["dimension"]):
            (u0, z0), (u1, z1) = dim
            out.append(dict(wall=wid, kind=str(ty).lower(), name=nm, along_m=[round(max(0.0, u0 + L / 2), 3), round(min(L, u1 + L / 2), 3)],
                            z_m=[round(fz + max(0.0, z0 + H / 2), 3), round(fz + min(H, z1 + H / 2), 3)], source="stage1 wall_holes.pkl"))
    return out

def hole_pass_share(w, o, C, X, fz, margin):
    a, u, n, L = wall_geom(w)
    sC = (C[:, :2] - a) @ n; sX = (X[:, :2] - a) @ n; aX = (X[:, :2] - a) @ u
    endm = (np.abs(sX) <= margin) & (aX >= o["along_m"][0]) & (aX <= o["along_m"][1]) & (X[:, 2] >= max(o["z_m"][0], fz + p("END_FLOOR_BAND_M"))) & (X[:, 2] <= o["z_m"][1])
    cross = (np.sign(sC) != np.sign(sX)) & (np.abs(sX) > margin)
    t = np.where(cross, sC / np.where(sC - sX == 0, 1, sC - sX), 0); Pt = C + t[:, None] * (X - C); aP = (Pt[:, :2] - a) @ u
    passm = cross & (aP >= o["along_m"][0]) & (aP <= o["along_m"][1]) & (Pt[:, 2] >= o["z_m"][0]) & (Pt[:, 2] <= o["z_m"][1])
    return int(passm.sum()), int(endm.sum())

def apply_to_room_frame(doc, cams, stage1_dir=None):
    """Owner hook (twin.measure.room_frame.write_room_frame, cams given): walls crossed by observation rays are removed
    (dropped / demoted to partition candidates), door / passage openings found by rays and stage-1 holes confirmed by
    rays (or unobserved) are written to doc['openings'] (list of dicts), the ceiling is raised to the ray ceiling when
    rays end above the stage-1 ceiling. Record of every decision under doc['wall_ray_check']."""
    walls = doc["walls"]; fz, cz = doc["floor_z"], doc["ceiling_z"]
    C, X, F = rays_from_cams(cams, p("STRIDE_PX"))
    noise, noise_rows = measure_noise(walls, C, X, fz, cz)
    margin = max(p("MARGIN_MIN_M"), p("MARGIN_SIGMA") * (noise or 0))
    rec = {}; counts = {}
    for w in walls:
        ev = evidence(w, C, X, F, fz, cz, margin); d = decide(w, ev, fz, cz)
        rec[w["id"]] = {**{k: v for k, v in ev.items() if not k.startswith("_")}, **d}
        counts[d["rule"]] = counts.get(d["rule"], 0) + 1
    removed = {k for k, v in rec.items() if v["decision"] in ("drop", "partition")}
    openings = []
    for k, v in rec.items():
        if k in removed: continue
        for o in v["openings"]:
            openings.append(dict(wall=k, kind=o["kind"], along_m=o["along_m"], z_m=[round(fz, 3), round(fz + o["height_m"], 3)],
                                 source="rays", pass_share_door_band=o["pass_share_door_band"], rule=o["rule"]))
    s1 = []
    for o in stage1_holes(stage1_dir, walls, fz) if stage1_dir else []:
        if o["wall"] in removed: o["verdict"] = "wall removed"; s1.append(o); continue
        w = next(x for x in walls if x["id"] == o["wall"]); npass, nend = hole_pass_share(w, o, C, X, fz, margin)
        o.update(pass_rays=npass, end_rays=nend)
        if npass + nend < p("MIN_RAYS") or npass >= p("HOLE_PASS_MIN") * (npass + nend):
            o["verdict"] = "kept (rays pass)" if npass + nend >= p("MIN_RAYS") else "kept (unobserved, neutral)"
            openings.append({k2: o[k2] for k2 in ("wall", "kind", "name", "along_m", "z_m", "source", "pass_rays", "end_rays")})
        else:
            o["verdict"] = "rejected (rays end on the wall)"
        s1.append(o)
    ceil, n_up = ceiling_from_rays(C, X, fz)
    order = chain_order(walls)
    poly_after, closures = outline_after(walls, order, removed)
    ceil_used = cz
    if ceil is not None and ceil > cz + margin:
        ceil_used = ceil
    doc["wall_ray_check"] = dict(producer="twin.measure.wall_rays.apply_to_room_frame", params={k: {"value": v[0], "kind": v[1]} for k, v in P.items()},
                                 noise_sigma_m=noise, noise_walls=noise_rows, margin_m=margin, n_rays=int(len(C)), rule_counts=counts,
                                 walls=rec, removed=sorted(removed), partitions=[dict(id=k, height_m=rec[k].get("height_m"),
                                 start=next(w["start"] for w in walls if w["id"] == k), end=next(w["end"] for w in walls if w["id"] == k)) for k in sorted(removed) if rec[k]["decision"] == "partition"],
                                 walls_before=[w["id"] for w in walls], outline_order=order, outline_after=poly_after, outline_closures=closures,
                                 stage1_holes=s1, ceiling_stage1_z=cz, ceiling_rays_z=ceil, n_up_rays=n_up, ceiling_used_z=ceil_used,
                                 ceiling_rule="ceiling raised to the ray ceiling when it lies > MARGIN above the stage-1 ceiling (rays end above it)")
    doc["walls"] = [w for w in walls if w["id"] not in removed]
    doc["openings"] = openings
    if ceil_used != cz:
        doc["ceiling_z"] = ceil_used; doc["ceiling_height_m"] = ceil_used - fz
        if doc.get("room_box"): doc["room_box"]["z"] = [0.0, ceil_used - fz]
    return doc


# ============================ axis 2: room boundary from where rays END ============================
P2 = {
    "FIT_STRIDE_PX": (4, "arbitrary: depth stride for points + normals (room_frame.fuse) and for free-space rays"),
    "VERT_SIN": (0.17, "arbitrary: near-vertical surface = |normal z| <= this (10 deg)"),
    "HORIZ_COS": (0.98, "arbitrary: near-horizontal surface = |normal z| >= this (11 deg)"),
    "TOP_Q": (0.9, "arbitrary: band low = this quantile of the heights of up-facing furniture tops (scene's own height histogram, derived)"),
    "TOP_MIN_ABOVE_FLOOR_M": (0.2, "arbitrary: up-facing points this close to the floor are floor, not furniture tops"),
    "BAND_CEIL_GAP_M": (0.3, "arbitrary: band high = ceiling - this"),
    "BAND_MIN_M": (0.5, "arbitrary: smallest band height (band low lowered to keep it)"),
    "CEIL_PEAK_SHARE": (0.5, "arbitrary: ceiling = highest down-facing height peak holding >= this share of the largest peak"),
    "MANHATTAN_SHARE": (0.5, "arbitrary: snap edges to the two room axes only if >= this share of vertical normals lie within 10 deg of them"),
    "GRID_M": (0.1, "arbitrary: 2D cell"),
    "RAY_SAMPLES": (24, "arbitrary: samples per ray for free space"),
    "FREE_MIN": (3, "arbitrary: ray samples for a cell to be free"),
    "OCC_MIN": (5, "arbitrary: band end points for a cell to count as occupied (support / refinement only; rays over furniture are free)"),
    "OPEN_K_M": (1.5, "arbitrary: morphological opening of the free-space mask with this square = widest door / passage neck (cuts the spaces seen THROUGH doors; their neck becomes a wall line where rays pass -> opening)"),
    "FRAME_MIN_VERT": (200, "arbitrary (set before results): a frame enters the per-frame Manhattan test if it has >= this many wall-normal points"),
    "REFINE_TOL_M": (0.5, "arbitrary: snapped wall line moved to the median of band end points within this of it (plane fit, x / y only)"),
    "SNAP_DEG": (20.0, "arbitrary: polygon edge within this of a room axis is snapped to it (Manhattan only)"),
    "EPS_M": (0.3, "arbitrary: polygon simplification tolerance (Douglas-Peucker)"),
    "EDGE_MIN_M": (0.3, "arbitrary: shorter simplified edges are merged into neighbours"),
    "SUPPORT_TOL_M": (0.4, "arbitrary: band end points within this of an edge support it"),
    "MEAS_SHARE": (0.5, "arbitrary: edge is a measured wall if >= this share of its length has band end points near it; else unobserved"),
    "INTERIOR_MARGIN_M": (0.5, "arbitrary: a stage-1 wall counts as interior if its midpoint lies this far inside the fitted outline"),
    "INTERIOR_MAX_PASS": (0.1, "arbitrary: an interior stage-1 wall is kept only if its pass-cell share (axis 1) <= this"),
    "INTERIOR_MIN_END": (1000, "arbitrary: ... and at least this many end rays"),
    "FALLBACK_MIN_FREE": (1, "arbitrary: stage-1 fallback adds cells inside the stage-1 outline crossed by >= this many ray samples"),
    "FALLBACK_LINE_PX": (2, "arbitrary: half-width (cells) of the rasterised edge lines used to decide which edges a fallback region touches"),
    "HOLE_MATCH_M": (0.6, "arbitrary: a stage-1 hole moves to the fitted wall within this distance"),
}
def p2(k): return P2[k][0]

def _rot(deg):
    t = np.radians(deg); return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

def fit_boundary(cams, fz, cz_stage1, P, N, yaw_deg, stage1_walls=None, stage1_rec=None, _fallback=True, pts_frame=None):
    """Points P / normals N (room_frame.fuse) + camera rays -> fitted wall polygon (world xy), each edge measured / unobserved."""
    import cv2
    rec = {}
    # ceiling: dominant down-facing level above the cameras (evidence, not a margin against stage 1)
    camz = np.array([np.asarray(c["c2w_cv"], float)[2, 3] for c in cams])
    dn = (N[:, 2] <= -p2("HORIZ_COS")) & (P[:, 2] > camz.max())
    ceil = cz_stage1
    if dn.sum() > 100:
        b = p("CEIL_BIN_M"); e = np.arange(P[dn, 2].min(), P[dn, 2].max() + b, b); h, _ = np.histogram(P[dn, 2], e)
        pk = [i for i in range(len(h)) if h[i] >= p2("CEIL_PEAK_SHARE") * h.max()]
        ceil = float(e[max(pk)] + b / 2); rec["ceiling_peaks_z"] = [round(float(e[i] + b / 2), 3) for i in pk]
    rec.update(ceiling_z=ceil, n_down=int(dn.sum()))
    # band from the scene's furniture-top heights
    up = (N[:, 2] >= p2("HORIZ_COS")) & (P[:, 2] > fz + p2("TOP_MIN_ABOVE_FLOOR_M")) & (P[:, 2] < ceil - p2("BAND_CEIL_GAP_M"))
    lo = float(np.quantile(P[up, 2], p2("TOP_Q"))) if up.sum() > 100 else fz + 1.0
    hi = ceil - p2("BAND_CEIL_GAP_M"); lo = min(lo, hi - p2("BAND_MIN_M"))
    rec.update(band_z=[round(lo, 3), round(hi, 3)], band_above_floor_m=[round(lo - fz, 2), round(hi - fz, 2)], n_up=int(up.sum()))
    # Manhattan test
    vert = np.abs(N[:, 2]) <= p2("VERT_SIN")
    ang = (np.degrees(np.arctan2(N[vert, 1], N[vert, 0])) - yaw_deg) % 90.0
    onax = (ang < 10) | (ang > 80)
    share = float(onax.mean())
    # Frame consistency. Each frame's own share of wall normals on the room axes; a frame whose share is below
    # MANHATTAN_SHARE (badly posed / smeared frame, or a frame of a truly non-Manhattan room) is weak evidence. The room test
    # = median over frames (a minority of smeared frames cannot flip it); weak frames' band points do not move an edge off the axes.
    strong_frames = None
    if pts_frame is not None:
        Fv = np.asarray(pts_frame)[vert]; uf, inv = np.unique(Fv, return_inverse=True)
        cnt = np.bincount(inv); fshare = np.bincount(inv, weights=onax.astype(float)) / np.maximum(cnt, 1)
        okf = cnt >= p2("FRAME_MIN_VERT")
        if okf.sum() >= 3:
            share = float(np.median(fshare[okf])); strong_frames = set(uf[okf & (fshare >= p2("MANHATTAN_SHARE"))].tolist())
            rec.update(frames_weak=int((okf & (fshare < p2("MANHATTAN_SHARE"))).sum()), frames_tested=int(okf.sum()),
                       manhattan_share_all_points=round(float(onax.mean()), 3))
    manhattan = share >= p2("MANHATTAN_SHARE")
    rec.update(manhattan=manhattan, manhattan_share=round(share, 3), yaw_deg=yaw_deg)
    # room-axis 2D grid
    R = _rot(-yaw_deg)
    band = vert & (P[:, 2] >= lo) & (P[:, 2] <= hi)
    Q = P[band, :2] @ R.T
    Qstrong = None if strong_frames is None else np.isin(np.asarray(pts_frame)[band], list(strong_frames))
    C, X, F = rays_from_cams(cams, p2("FIT_STRIDE_PX"))
    Cq = C[:, :2] @ R.T; Xq = X[:, :2] @ R.T
    g = p2("GRID_M"); allq = np.vstack([Q, Xq, Cq]); mn = np.quantile(allq, 0.001, axis=0) - 1.0; mx = np.quantile(allq, 0.999, axis=0) + 1.0
    nx, ny = int((mx[0] - mn[0]) / g) + 1, int((mx[1] - mn[1]) / g) + 1
    def cell(q):
        i = ((q[:, 0] - mn[0]) / g).astype(int); j = ((q[:, 1] - mn[1]) / g).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); return i[ok], j[ok]
    occ = np.zeros((ny, nx), np.int32); i, j = cell(Q); np.add.at(occ, (j, i), 1)
    free = np.zeros((ny, nx), np.int32); K = p2("RAY_SAMPLES")
    for k in range(K):                                   # stop short of the end point (the surface itself is not free)
        f = (k + 0.5) / K * 0.95
        i, j = cell(Cq + f * (Xq - Cq)); np.add.at(free, (j, i), 1)
    fr = (free >= p2("FREE_MIN")).astype(np.uint8)
    kk = max(1, int(round(p2("OPEN_K_M") / g)))
    ci0, cj0 = cell(Cq[np.unique(F, return_index=True)[1]]); camm = np.zeros_like(fr); camm[cj0, ci0] = 1
    camm = cv2.dilate(camm, np.ones((kk, kk), np.uint8))       # cameras stand inside the room: their neighbourhood survives the opening
    fr = cv2.morphologyEx(fr, cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8)) | (camm & fr)
    # the room = the free-space component(s) holding the cameras
    lab_n, lab = cv2.connectedComponents(fr, connectivity=4)
    ci, cj = cell(Cq[np.unique(F, return_index=True)[1]])
    ids = set(lab[cj, ci].tolist()) - {0}
    room = np.isin(lab, list(ids)).astype(np.uint8)
    room = cv2.morphologyEx(room, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(room); cv2.drawContours(filled, [cnt], -1, 1, -1)
    rec["fallback"] = None
    if _fallback and stage1_walls:
        # stage-1 fallback for UNOBSERVED sides only: cells inside the stage-1 outline that rays crossed at least once, outside the
        # fitted room, in components touching unobserved edges more than measured ones -> added to the room (source recorded)
        order = chain_order(stage1_walls)
        if len(order) >= 3:
            Ws = {w["id"]: w for w in stage1_walls}
            poly1 = np.array([Ws[i]["start"][:2] for i in order], float) @ R.T
            pm = np.zeros_like(room); pc = np.c_[(poly1[:, 0] - mn[0]) / g, (poly1[:, 1] - mn[1]) / g].astype(np.int32)
            cv2.fillPoly(pm, [pc], 1)
            # first pass edges of the fitted room
            ap0 = cv2.approxPolyDP(cnt, p2("EPS_M") / g, True)[:, 0, :]
            meas_l = np.zeros_like(room); unob_l = np.zeros_like(room)
            for k in range(len(ap0)):
                a, b = ap0[k], ap0[(k + 1) % len(ap0)]
                aw = np.c_[mn[0] + (a[0] + .5) * g, mn[1] + (a[1] + .5) * g][0]; bw = np.c_[mn[0] + (b[0] + .5) * g, mn[1] + (b[1] + .5) * g][0]
                L = np.linalg.norm(bw - aw)
                if L < 1e-6: continue
                u = (bw - aw) / L; n_ = np.array([-u[1], u[0]]); ss = (Q - aw) @ n_; tt = (Q - aw) @ u
                near = (np.abs(ss) <= p2("SUPPORT_TOL_M")) & (tt >= 0) & (tt <= L); nb = max(1, int(L / g)); hit = np.zeros(nb, bool)
                hit[np.clip((tt[near] / g).astype(int), 0, nb - 1)] = True
                cv2.line(meas_l if hit.mean() >= p2("MEAS_SHARE") else unob_l, tuple(int(v) for v in a), tuple(int(v) for v in b), 1, 2 * p2("FALLBACK_LINE_PX") + 1)
            cand = (pm.astype(bool) & (free >= p2("FALLBACK_MIN_FREE")) & ~filled.astype(bool)).astype(np.uint8)
            nlab, lab2 = cv2.connectedComponents(cand, connectivity=4); added = 0
            for c in range(1, nlab):
                cm = lab2 == c
                cmd = cv2.dilate(cm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                tu, tm = int((cmd & unob_l.astype(bool)).sum()), int((cmd & meas_l.astype(bool)).sum())
                if tu > tm and tu > 0:
                    filled[cm] = 1; added += int(cm.sum())
            rec["fallback"] = dict(cells_added=added, area_m2=round(added * g * g, 2), rule="stage-1 outline cells crossed by rays, touching unobserved edges more than measured ones")
            if added:
                filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cnt = max(cnts, key=cv2.contourArea)
                filled = np.zeros_like(room); cv2.drawContours(filled, [cnt], -1, 1, -1)
    ap = cv2.approxPolyDP(cnt, p2("EPS_M") / g, True)[:, 0, :].astype(float)
    poly = np.c_[mn[0] + (ap[:, 0] + 0.5) * g, mn[1] + (ap[:, 1] + 0.5) * g]          # room axes
    # Manhattan snap: each edge -> axis line through its mean point; vertices = intersections
    if manhattan and len(poly) >= 4:
        lines = []; weak_ix = []
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]; d = b - a; L = np.linalg.norm(d)
            angk = abs(np.degrees(np.arctan2(d[1], d[0]))) % 180
            if L < p2("EDGE_MIN_M"): continue
            if min(angk, 180 - angk) <= p2("SNAP_DEG"): lines.append(("h", (a[1] + b[1]) / 2, L))
            elif abs(angk - 90) <= p2("SNAP_DEG"): lines.append(("v", (a[0] + b[0]) / 2, L))
            else:
                # oblique edge: kept oblique only if its band points come mostly from strong (axis-consistent) frames;
                # otherwise it takes the nearer room axis through its mean point
                if Qstrong is not None:
                    u_ = d / L; n_ = np.array([-u_[1], u_[0]]); nr = (np.abs((Q - a) @ n_) <= p2("SUPPORT_TOL_M")) & ((Q - a) @ u_ >= 0) & ((Q - a) @ u_ <= L)
                    if nr.sum() == 0 or Qstrong[nr].mean() < 0.5:
                        weak_ix.append((len(lines), a, b))
                        lines.append(("h", (a[1] + b[1]) / 2, L) if min(angk, 180 - angk) < abs(angk - 90) else ("v", (a[0] + b[0]) / 2, L)); continue
                lines.append(("o", (a, b), L))
        # a weak edge only changes DIRECTION, never merges its neighbours: between two lines of its own axis it is
        # the step joining them (perpendicular axis through its mean point), so the strong lines on both sides keep their place
        for k, a, b in weak_ix:
            t = lines[k][0]; prv, nxt = lines[k - 1], lines[(k + 1) % len(lines)]
            if prv[0] == nxt[0] == t:
                lines[k] = ("v", (a[0] + b[0]) / 2, lines[k][2]) if t == "h" else ("h", (a[1] + b[1]) / 2, lines[k][2])
        merged = []
        for ln in lines:                                  # consecutive same-axis lines -> one (length-weighted)
            if merged and merged[-1][0] == ln[0] != "o":
                t0, v0, L0 = merged[-1]; merged[-1] = (t0, (v0 * L0 + ln[1] * ln[2]) / (L0 + ln[2]), L0 + ln[2])
            else: merged.append(ln)
        if len(merged) > 2 and merged[0][0] == merged[-1][0] != "o":
            t0, v0, L0 = merged[-1]; t1, v1, L1 = merged[0]; merged[0] = (t0, (v0 * L0 + v1 * L1) / (L0 + L1), L0 + L1); merged.pop()
        def inter(l1, l2):
            if l1[0] == "h" and l2[0] == "v": return np.array([l2[1], l1[1]])
            if l1[0] == "v" and l2[0] == "h": return np.array([l1[1], l2[1]])
            def pts(l):
                if l[0] == "h": return np.array([0.0, l[1]]), np.array([1.0, l[1]])
                if l[0] == "v": return np.array([l[1], 0.0]), np.array([l[1], 1.0])
                return l[1]
            (a1, b1), (a2, b2) = pts(l1), pts(l2); d1, d2 = b1 - a1, b2 - a2
            M = np.array([d1, -d2]).T
            if abs(np.linalg.det(M)) < 1e-9: return None
            t = np.linalg.solve(M, a2 - a1); return a1 + t[0] * d1
        # plane refinement: move each axis line to the median of the band end points near it (within the polygon span)
        ref = []
        for ln in merged:
            if ln[0] == "o": ref.append(ln); continue
            c = Q[:, 1] if ln[0] == "h" else Q[:, 0]
            m = np.abs(c - ln[1]) <= p2("REFINE_TOL_M")
            ref.append((ln[0], float(np.median(c[m])) if m.sum() >= 50 else ln[1], ln[2]))
        merged = ref
        newp = []
        for k in range(len(merged)):
            v = inter(merged[k - 1], merged[k])
            if v is not None: newp.append(v)
        if len(newp) >= 3: poly = np.array(newp)
    # orientation: counter-clockwise -> inward normal = left of the edge
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area < 0: poly = poly[::-1]
    Rw = _rot(yaw_deg); edges = []
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]; L = float(np.linalg.norm(b - a))
        if L < 1e-3: continue
        u = (b - a) / L; n_in = np.array([-u[1], u[0]])
        s = (Q - a) @ n_in; t = (Q - a) @ u
        near = (np.abs(s) <= p2("SUPPORT_TOL_M")) & (t >= 0) & (t <= L)
        nb = max(1, int(L / g)); hit = np.zeros(nb, bool)
        hit[np.clip((t[near] / g).astype(int), 0, nb - 1)] = True
        sup = float(hit.mean())
        src = "rays_fit:measured" if sup >= p2("MEAS_SHARE") else "rays_fit:unobserved (farthest ray reach)"
        if sup < p2("MEAS_SHARE") and rec.get("fallback") and rec["fallback"]["cells_added"] and stage1_walls:
            aw, bw = Rw @ a, Rw @ b; mid = (aw + bw) / 2; uw = (bw - aw) / L
            for w1 in stage1_walls:
                s1 = np.asarray(w1["start"][:2], float); e1 = np.asarray(w1["end"][:2], float); u1 = (e1 - s1) / np.linalg.norm(e1 - s1)
                if abs(float(u1 @ uw)) > np.cos(np.radians(15)) and abs(float((mid - s1) @ np.array([-u1[1], u1[0]]))) <= p2("SUPPORT_TOL_M"):
                    src = f"stage1 fallback ({w1['id']}; side unobserved by rays)"; break
        edges.append(dict(start=(Rw @ a).tolist(), end=(Rw @ b).tolist(), length_m=L, normal_in=(Rw @ n_in).tolist(),
                          support_share=round(sup, 3), n_band_points=int(near.sum()), source=src))
    poly_w = (poly @ Rw.T).tolist()
    rec.update(grid=dict(cell_m=g, nx=nx, ny=ny), n_band_points=int(band.sum()), polygon_world=poly_w, edges=edges,
               room_area_m2=round(float(filled.sum()) * g * g, 2))
    rec["_maps"] = dict(free=free, occ=occ, room=filled, mn=mn, g=g, yaw=yaw_deg)
    return rec

def _inside_dist(pt, poly):
    """signed distance: + inside."""
    P_ = np.asarray(poly); d = np.inf
    for k in range(len(P_)):
        a, b = P_[k], P_[(k + 1) % len(P_)]; ab = b - a; t = np.clip((pt - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        d = min(d, np.linalg.norm(pt - (a + t * ab)))
    return d if inside(pt, P_.tolist()) else -d

def apply_fit_to_room_frame(doc, cams, stage1_dir, P, N, yaw_deg, visible_face_fn, pts_frame=None):
    """Owner hook axis 2: replace the stage-1 walls by walls fitted from ray end points (fit_boundary); keep ray-confirmed
    interior stage-1 walls; openings by the axis-1 ray rule on the fitted walls + stage-1 holes moved onto them."""
    fz, cz1 = doc["floor_z"], doc["ceiling_z"]; s1walls = doc["walls"]
    C, X, F = rays_from_cams(cams, p("STRIDE_PX"))
    noise, noise_rows = measure_noise(s1walls, C, X, fz, cz1)
    margin = max(p("MARGIN_MIN_M"), p("MARGIN_SIGMA") * (noise or 0))
    s1rec = {}
    for w in s1walls:
        ev = evidence(w, C, X, F, fz, cz1, margin); d = decide(w, ev, fz, cz1)
        s1rec[w["id"]] = {**{k: v for k, v in ev.items() if not k.startswith("_")}, **d}
    fit = fit_boundary(cams, fz, cz1, P, N, yaw_deg, stage1_walls=s1walls, pts_frame=pts_frame); maps = fit.pop("_maps")
    cz = fit["ceiling_z"]; H = cz - fz
    walls = []
    def mk(wid, s, e, n_in, src, extra):
        s, e = np.asarray(s, float)[:2], np.asarray(e, float)[:2]; L = float(np.linalg.norm(e - s)); u = (e - s) / L; n = np.asarray(n_in, float)[:2]
        r = {"id": wid, "start": s.tolist(), "end": e.tolist(), "length_m": L, "thickness_m": 0.16, "height_m": H,
             "dir_world": [float(u[0]), float(u[1]), 0.0], "normal_world": [float(n[0]), float(n[1]), 0.0], "plane_d_world": float(n @ s),
             "two_sided": False, "side_source": src, "source": src, **extra}
        r["visible_face"] = {"front": visible_face_fn(r, P, N, n, fz, H)}
        return r
    for k, e in enumerate(fit["edges"]):
        cross = None
        for w in s1walls:   # cross-check: nearest parallel stage-1 wall
            a = np.asarray(w["start"], float); b = np.asarray(w["end"], float); uw = (b - a) / np.linalg.norm(b - a)
            ue = (np.asarray(e["end"]) - np.asarray(e["start"])); ue = ue / np.linalg.norm(ue)
            ang = np.degrees(np.arccos(min(1.0, abs(float(uw @ ue))))); mid = (np.asarray(e["start"]) + np.asarray(e["end"])) / 2
            off = abs(float((mid - a) @ np.array([-uw[1], uw[0]])))
            if ang < 15 and (cross is None or off < cross["offset_m"]): cross = dict(stage1_wall=w["id"], angle_deg=round(ang, 1), offset_m=round(off, 2))
        walls.append(mk(f"Wall{k}", e["start"], e["end"], e["normal_in"], e["source"],
                        dict(support_share=e["support_share"], stage1_crosscheck=cross)))
    poly = fit["polygon_world"]; nfit = len(walls)
    for w in s1walls:
        r = s1rec[w["id"]]; mid = (np.asarray(w["start"], float) + np.asarray(w["end"], float)) / 2
        if (r["decision"] == "keep" and r.get("pass_share", 1.0) <= p2("INTERIOR_MAX_PASS") and r["n_end"] >= p2("INTERIOR_MIN_END")
                and _inside_dist(mid, poly) >= p2("INTERIOR_MARGIN_M")):
            walls.append(mk(f"Wall{len(walls)}", w["start"], w["end"], w["normal_world"], "stage1 (ray-confirmed interior)",
                            dict(stage1_id=w["id"], two_sided_stage1=w.get("two_sided"))))
            walls[-1]["two_sided"] = bool(w.get("two_sided"))
    # openings on the final walls (axis-1 rule)
    openings = []; wrec = {}
    for w in walls:
        ev = evidence(w, C, X, F, fz, cz, margin); d = decide(w, ev, fz, cz)
        wrec[w["id"]] = {**{k: v for k, v in ev.items() if not k.startswith("_")}, **d}
        for o in d["openings"]:
            openings.append(dict(wall=w["id"], kind=o["kind"], along_m=o["along_m"], z_m=[round(fz, 3), round(fz + o["height_m"], 3)],
                                 source="rays", pass_share_door_band=o["pass_share_door_band"], rule=o["rule"]))
    s1h = []
    for o in stage1_holes(stage1_dir, s1walls, fz) if stage1_dir else []:
        w1 = next(x for x in s1walls if x["id"] == o["wall"]); a = np.asarray(w1["start"], float); u1 = np.asarray(w1["end"], float) - a; u1 /= np.linalg.norm(u1)
        p0, p1_ = a + u1 * o["along_m"][0], a + u1 * o["along_m"][1]; best = None
        for w in walls:
            s = np.asarray(w["start"]); uu = np.asarray(w["dir_world"][:2]); nn = np.array([-uu[1], uu[0]])
            dd = max(abs((p0 - s) @ nn), abs((p1_ - s) @ nn)); t0, t1 = sorted([(p0 - s) @ uu, (p1_ - s) @ uu])
            if dd <= p2("HOLE_MATCH_M") and t1 > 0 and t0 < w["length_m"] and (best is None or dd < best[0]): best = (dd, w, max(0.0, t0), min(w["length_m"], t1))
        if best is None: o["verdict"] = "no fitted wall within HOLE_MATCH_M"; s1h.append(o); continue
        o2 = dict(o, wall=best[1]["id"], stage1_wall=o["wall"], along_m=[round(best[2], 3), round(best[3], 3)])
        npass, nend = hole_pass_share(best[1], o2, C, X, fz, margin); o2.update(pass_rays=npass, end_rays=nend)
        if npass + nend < p("MIN_RAYS") or npass >= p("HOLE_PASS_MIN") * (npass + nend):
            o2["verdict"] = "kept"; openings.append({k: o2[k] for k in ("wall", "stage1_wall", "kind", "name", "along_m", "z_m", "source", "pass_rays", "end_rays")})
        else: o2["verdict"] = "rejected (rays end on the wall)"
        s1h.append(o2)
    doc["wall_ray_check"] = dict(producer="twin.measure.wall_rays.apply_fit_to_room_frame (axis 2)",
                                 params={**{k: {"value": v[0], "kind": v[1]} for k, v in globals()["P"].items()}, **{k: {"value": v[0], "kind": v[1]} for k, v in P2.items()}},
                                 noise_sigma_m=noise, margin_m=margin, fit=fit, stage1_walls_axis1=s1rec, final_walls=wrec,
                                 outline_after=poly, n_fitted=nfit, n_interior_stage1=len(walls) - nfit, stage1_holes=s1h,
                                 ceiling_stage1_z=cz1, ceiling_used_z=cz, stage1_walls_before=[w["id"] for w in s1walls],
                                 partitions=[dict(id=k, height_m=v.get("height_m"), start=next(w["start"] for w in s1walls if w["id"] == k),
                                                  end=next(w["end"] for w in s1walls if w["id"] == k)) for k, v in s1rec.items() if v["decision"] == "partition"])
    doc["walls"] = walls; doc["openings"] = openings
    doc["ceiling_z"] = cz; doc["ceiling_height_m"] = H
    if doc.get("room_box"): doc["room_box"]["z"] = [0.0, H]
    return doc, maps
