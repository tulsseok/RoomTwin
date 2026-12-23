"""Step c7: doors / windows from 'door' / 'window' photo masks (<doorwin_dir>, optional), projected
onto the s15 walls; compared with RoomPlan. 0 model calls, CPU, no LR-A import, nothing downloaded. RoomPlan is read only
for the comparison (s15_room.roomplan, imported unchanged).
Why: s15 openings come from depth rays passing THROUGH a wall -> a closed door or an opaque window looks like wall.
A photo mask says "door" whatever the depth does (vision first).

Method (one pass over the frame-A frames = the frames that carry masks):
 1 walls = the s15 default structure (<room_dir>/structure_h2.0_p0.5.json: polygon walls + interior), unchanged.
 2 every depth pixel (stride 2 = s15 value) gives a viewing ray camera -> pixel; its FIRST crossing with any wall
   (inside the wall's length and floor..ceiling) is the pixel's spot on the wall (u along the wall, z height). Depth is
   used only as support: a pixel whose depth (conf >= 1) lies more than front_tol in FRONT of that wall sees something
   standing before the wall (furniture, an open door leaf) and is not counted; low-confidence depth is not used to drop.
 3 the pixel's mask label (painted id png -> GroundingDINO phrase): door = phrase has the token 'door' (glass door
   included), window = token 'window', both tokens = 'door|window'; a phrase with a furniture token (s13 FURN_TOKENS,
   e.g. 'cabinet') = no label, as s15/s13 do.
   RULE (7th arg): 'door_first' = the rule above; 'partition_first' (default) = s15's own precedence (s15_room.py: 'partition' before 'door'): a phrase with 'partition'
   (e.g. GroundingDINO's merged 'glass partition glass door') = glass partition label 4, never door/window. POST-HOC:
   chosen after one development room, where such masks made a glass wall a 5.7 m 'door'; both kept.
 4 10 cm (u, z) cells (= s15 open_cell_m): cell is an opening cell when >= 5 counted rays (= s15 open_min_rays) and the
   door+window+both share >= 0.5 (= s15 label_share); its type = door if door rays >= window rays, else window.
   Connected cells of one type >= 0.4 x 0.4 m (= s15 open_min_size_m) -> one opening: width, height, bottom above floor
   = the component's bounding rectangle on the wall.
 5 union with the s15 openings (ray pass-through + glass): a mask opening on the same wall whose along-wall span
   overlaps an s15 one by >= merge_share of the shorter span (and heights overlap) is the same opening: extent = union,
   type = the mask's. Others are added.
 6 comparison with RoomPlan = s15 evaluate() unchanged (RoomPlan opening 'found' when >= 50 % of its width lies within
   0.3 m of one of ours with overlapping height); rows: s15 as-is (must reproduce the s15 evaluation), mask only, union.
Fixed before any result [arbitrary]: front_tol 0.30 m, merge_share 0.5. Everything else = s15 values.
usage: <py> -I s17_mask_openings.py <scene> <in_root> <room_dir (s15 out)> <doorwin_dir | ""> <rp_dir> <out_dir>
       [door_first|partition_first]"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C1027 = HERE.parent / "code_1027"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(C1027))
import s15_room as S15  # noqa: E402
import s13_glass as G13  # noqa: E402
import s12_scene as SC  # noqa: E402
import t3common as T  # noqa: E402

FIX17 = {"front_tol_m": 0.30, "merge_share": 0.5}
VD = "h2.0_p0.5"
LAB = {0: "-", 1: "door", 2: "window", 3: "door|window", 4: "partition"}
RULES = ("door_first", "partition_first")


def phrase_label(p: str, rule: str = "partition_first") -> int:
    toks = set(p.split())
    if toks & G13.FURN_TOKENS:
        return 0
    if rule == "partition_first" and "partition" in toks:
        return 4
    d, w = "door" in toks, "window" in toks
    return 3 if d and w else 1 if d else 2 if w else 0


def frame_labels(mdir: Path, rule: str = "partition_first") -> dict:
    """src frame -> (id png path, label per painted id)."""
    assert rule in RULES
    out = {}
    for s in json.loads((mdir / "mask_stats.json").read_text()):
        lt = np.zeros(256, np.int8)
        for i, ph in zip(s["ids"], s["phrases"]):
            if i > 0:
                lt[i] = phrase_label(ph, rule)
        out[s["src"]] = (mdir / "mask_gsam_doorwin" / f"{s['new']}.png", lt)
    return out


def rays(fid: int, stride: int):
    """t3common.unproject with two changes: no conf cut (conf returned per pixel) and the camera
    centre returned. -> Z-up world points (N,3), RGB pixel coords (N,2), conf (N,), camera centre (3,)."""
    fj = T.frame_json(fid)
    K = T.K_full(fj)
    D = T.load_depth_m(fid)
    cf = T.load_conf(fid)
    h, w = D.shape
    Kd = T.K_depth(K, w / float(T.PHOTO_WH[0]), h / float(T.PHOTO_WH[1]))   # scan photo size
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = D[v, u]
    c = cf[v, u]
    ok = d > 0
    u, v, d, c = u[ok].astype(np.float64), v[ok].astype(np.float64), d[ok].astype(np.float64), c[ok]
    x = (u - Kd[0, 2]) / Kd[0, 0] * d
    y = (v - Kd[1, 2]) / Kd[1, 1] * d
    Pc = np.stack([x, -y, -d], axis=1)
    Tm = T.C4 @ T.c2w_arkit(fj)
    Pw = Pc @ Tm[:3, :3].T + Tm[:3, 3]
    uu = (u + 0.5) * (float(T.PHOTO_WH[0]) / w) - 0.5
    vv = (v + 0.5) * (float(T.PHOTO_WH[1]) / h) - 0.5
    return Pw, np.stack([uu, vv], axis=1), c, Tm[:3, 3]


def accumulate(walls, fz, cz, labels):
    from PIL import Image
    cm = S15.FIX["open_cell_m"]
    nzc = int(math.ceil((cz - fz) / cm))
    W = []
    for w in walls:
        a, b = np.array(w["a"], float), np.array(w["b"], float)
        u = (b - a) / w["len"]
        n = np.array([-u[1], u[0]])
        nu = int(math.ceil(w["len"] / cm))
        W.append({"a": a, "u": u, "n": n, "o": float(n @ a), "L": w["len"], "nu": nu, "obs": np.zeros((nu, nzc)),
                  "lab": np.zeros((5, nu, nzc)), "nfr": np.zeros((5, nu, nzc), np.int32)})
    hits = {}          # frame -> first-hit points (x, y, z) of counted rays (for the photo picks)
    n_rays = {"all": 0, "on_wall": 0, "occluded": 0}
    for fid in sorted(labels):
        X, uv, conf, O = rays(fid, S15.FIX["depth_stride"])
        pth, lt = labels[fid]
        Pm = np.array(Image.open(pth))
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, Pm.shape[1] - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, Pm.shape[0] - 1)
        lab = lt[Pm[vi, ui]]
        D = X - O
        R = np.linalg.norm(D, axis=1)
        best = np.full(len(X), np.inf)
        bw = np.full(len(X), -1)
        bu = np.zeros(len(X))
        bz = np.zeros(len(X))
        for wi, w in enumerate(W):
            den = D[:, :2] @ w["n"]
            ok = np.abs(den) > 1e-6
            s = np.full(len(X), -1.0)
            s[ok] = (w["o"] - O[:2] @ w["n"]) / den[ok]
            Q = O[None] + s[:, None] * D
            uq = (Q[:, :2] - w["a"]) @ w["u"]
            zq = Q[:, 2]
            inr = ok & (s > 0) & (uq >= 0) & (uq < w["L"]) & (zq > fz) & (zq < cz) & (s < best)
            best[inr], bw[inr], bu[inr], bz[inr] = s[inr], wi, uq[inr], zq[inr]
        hit = bw >= 0
        occl = hit & (conf >= 1) & ((best - 1.0) * R > FIX17["front_tol_m"])
        use = hit & ~occl
        n_rays["all"] += int(len(X))
        n_rays["on_wall"] += int(hit.sum())
        n_rays["occluded"] += int(occl.sum())
        hits[fid] = (O[None] + best[use, None] * D[use]).astype(np.float32)
        for wi, w in enumerate(W):
            m = use & (bw == wi)
            if not m.any():
                continue
            iu = np.minimum((bu[m] / cm).astype(int), w["nu"] - 1)
            iz = np.minimum(((bz[m] - fz) / cm).astype(int), nzc - 1)
            np.add.at(w["obs"], (iu, iz), 1)
            np.add.at(w["lab"], (lab[m], iu, iz), 1)
            for k in (1, 2, 3):
                sel = lab[m] == k
                if sel.any():
                    seen = np.zeros((w["nu"], nzc), bool)
                    seen[iu[sel], iz[sel]] = True
                    w["nfr"][k] += seen
    return W, hits, n_rays


def mask_openings(walls, W, fz):
    import cv2
    cm = S15.FIX["open_cell_m"]
    res = []
    for wi, (w, g) in enumerate(zip(walls, W)):
        tot = g["obs"]
        lab = g["lab"]
        share = (lab[1] + lab[2] + lab[3]) / np.maximum(tot, 1)
        op = (tot >= S15.FIX["open_min_rays"]) & (share >= S15.FIX["label_share"])
        isdoor = lab[1] >= lab[2]
        for tname, tm in (("Door", op & isdoor), ("Window", op & ~isdoor)):
            n, cc, st, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=8)
            for k in range(1, n):
                iu0, iun = int(st[k, cv2.CC_STAT_TOP]), int(st[k, cv2.CC_STAT_HEIGHT])
                iz0, izn = int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_WIDTH])
                wid, hei = iun * cm, izn * cm
                if wid < S15.FIX["open_min_size_m"] or hei < S15.FIX["open_min_size_m"]:
                    continue
                m = cc == k
                a, u = np.array(w["a"], float), np.array(w["b"], float) - np.array(w["a"], float)
                u = u / np.linalg.norm(u)
                rec = {"wall": wi, "wall_kind": w["kind"], "u": [iu0 * cm, (iu0 + iun) * cm],
                       "z": [fz + iz0 * cm, fz + (iz0 + izn) * cm], "width": round(wid, 2), "height": round(hei, 2),
                       "bottom": round(iz0 * cm, 2), "cells": int(m.sum()), "rays": int(tot[m].sum()),
                       "share_door": round(float((lab[1][m] + lab[3][m]).sum() / tot[m].sum()), 3),
                       "share_window": round(float((lab[2][m] + lab[3][m]).sum() / tot[m].sum()), 3),
                       "max_views": int(max(g["nfr"][1][m].max(), g["nfr"][2][m].max(), g["nfr"][3][m].max())),
                       "type": tname, "src": "mask",
                       # reported only (s15 geometric door rule values door_bottom_m 0.2 / door_min_h_m 1.5), no filter
                       "door_shaped": bool(iz0 * cm <= S15.FIX["door_bottom_m"] and hei >= S15.FIX["door_min_h_m"])}
                rec["center_xy"] = (a + u * (rec["u"][0] + rec["u"][1]) / 2).tolist()
                rec["seg_xy"] = [(a + u * rec["u"][0]).tolist(), (a + u * rec["u"][1]).tolist()]
                res.append(rec)
    return res


def union(s15_ops, mk, walls):
    out = [dict(o, src="ray") for o in s15_ops]
    for m in mk:
        hit = None
        for o in out:
            if o["wall"] != m["wall"] or o["src"] == "mask":
                continue
            ov = min(o["u"][1], m["u"][1]) - max(o["u"][0], m["u"][0])
            zo = min(o["z"][1], m["z"][1]) - max(o["z"][0], m["z"][0])
            if zo > 0 and ov >= FIX17["merge_share"] * min(o["u"][1] - o["u"][0], m["u"][1] - m["u"][0]):
                hit = o
                break
        if hit is None:
            out.append(dict(m))
            continue
        w = walls[m["wall"]]
        a, u = np.array(w["a"], float), np.array(w["b"], float) - np.array(w["a"], float)
        u = u / np.linalg.norm(u)
        u0, u1 = min(hit["u"][0], m["u"][0]), max(hit["u"][1], m["u"][1])
        z0, z1 = min(hit["z"][0], m["z"][0]), max(hit["z"][1], m["z"][1])
        hit.update({"u": [u0, u1], "z": [z0, z1], "width": round(u1 - u0, 2), "height": round(z1 - z0, 2),
                    "type_ray": hit["type"], "type": m["type"], "src": "ray+mask",
                    "center_xy": (a + u * (u0 + u1) / 2).tolist(),
                    "seg_xy": [(a + u * u0).tolist(), (a + u * u1).tolist()]})
    return out


def cover(A, B):
    """share of A's width near any B span (z overlap) + B types."""
    Q = S15.samples(np.array(A["seg_xy"][0]), np.array(A["seg_xy"][1]), S15.FIX["eval_step_m"])
    Bz = [b for b in B if min(A["z"][1], b["z"][1]) > max(A["z"][0], b["z"][0])]
    if not Bz:
        return 0.0, []
    d = S15.seg_dist(Q, np.array([b["seg_xy"][0] for b in Bz]), np.array([b["seg_xy"][1] for b in Bz]))
    near = d <= S15.FIX["match_open_m"]
    return float(near.any(1).mean()), sorted({Bz[j]["type"] for j in np.where(near.any(0))[0]})


def grid_of(st):
    G = S15.Grid.__new__(S15.Grid)
    g = st["grid"]
    G.x0, G.y0, G.g, G.W, G.H = g["x0"], g["y0"], g["g"], g["W"], g["H"]
    return G


def best_frames(target, hits, k=3):
    """frames with the most counted first-hit rays within 0.3 m (top view) of the target span and inside its heights."""
    a, b = np.array(target["seg_xy"][0]), np.array(target["seg_xy"][1])
    sc = []
    for f, Q in hits.items():
        if not len(Q):
            continue
        d = S15.seg_dist(Q[:, :2].astype(float), a[None], b[None])[:, 0]
        n = int(((d <= S15.FIX["match_open_m"]) & (Q[:, 2] >= target["z"][0]) & (Q[:, 2] <= target["z"][1])).sum())
        if n:
            sc.append((n, -f))
    sc.sort(reverse=True)
    return [[-f, n] for n, f in sc[:k]]


def main():
    scene, in_root, room_dir, dw_dir, rp_dir, out = (sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]),
                                                     Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    SC.setup(scene, in_root)
    files = [HERE / n for n in ("s17_mask_openings.py", "s15_room.py")] + [C1027 / n for n in ("s13_glass.py",
                                                                                              "s12_scene.py",
                                                                                              "t3common.py")]
    (out / "code_md5.txt").write_text("".join(f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p}\n" for p in files))
    st = json.loads((room_dir / f"structure_{VD}.json").read_text())
    ev04 = json.loads((room_dir / f"eval_{VD}.json").read_text())
    walls = st["walls"] + [dict(w, kind="interior") for w in st["interior"]]
    fz, cz = st["floor_z"], st["ceiling_z"]
    rule = sys.argv[7] if len(sys.argv) > 7 else "partition_first"
    # <doorwin_dir> / <rp_dir> empty or none = the scene has no door / window masks / no RoomPlan
    absent = []
    if SC.no_input(sys.argv[4]):
        labels = {}
        absent.append("door / window masks (T3_DOORWIN empty): no mask openings, union = s15 openings")
    else:
        labels = frame_labels(dw_dir, rule)
    if SC.no_input(sys.argv[5]):
        SC.patch_no_roomplan(S15)
        absent.append("RoomPlan (T3_RP_DIR empty): RoomPlan comparison None")
    (out / "params.json").write_text(json.dumps({"scene": scene, "label_rule": rule, "fixed17": FIX17, "s15_fixed": S15.FIX,
                                                 "structure": str(room_dir / f"structure_{VD}.json"),
                                                 "doorwin_masks": str(dw_dir), "n_setA_frames": len(labels),
                                                 "argv": sys.argv}, indent=1))
    rp = S15.roomplan(rp_dir)
    W, hits, n_rays = accumulate(walls, fz, cz, labels)
    print(scene, "frames", len(labels), "rays", n_rays, f"{time.time() - t0:.0f}s", flush=True)
    mk = mask_openings(walls, W, fz)
    s15_ops = st["openings"] + st["glass"]
    rows = {"s15": s15_ops, "mask": mk, "union": union(s15_ops, mk, walls)}
    G = grid_of(st)
    res = {"scene": scene, "label_rule": rule, "n_rays": n_rays, "fz": fz, "cz": cz, "rows": {}, "rp_openings": S15.jsonable(rp["openings"]),
           "walls": S15.jsonable(walls), "rp_walls": S15.jsonable(rp["walls"])}
    if absent:
        res["absent_inputs"] = absent
    for name, ops in rows.items():
        st2 = dict(st, openings=[o for o in ops if o["type"] != "glass_wall"],
                   glass=[o for o in ops if o["type"] == "glass_wall"])
        ev = S15.evaluate(st2, rp, G)
        ours_cov = []
        for o in ops:
            c, ty = cover(o, rp["openings"])
            ours_cov.append({"in_rp": c >= 0.5, "covered": round(c, 2), "rp_types": ty})
        res["rows"][name] = {"rp_open": ev["rp_open"], "our_open": ev["our_open"], "rp_open_found": ev["rp_open_found"],
                             "our_open_not_in_rp": ev["our_open_not_in_rp"], "open_pairs": ev["open_pairs"],
                             "ours": [dict(o, **c) for o, c in zip(ops, ours_cov)]}
        print(name, "found", ev["rp_open_found"], "/", len(rp["openings"]), "ours", ev["our_open"], "not in RP",
              ev["our_open_not_in_rp"], flush=True)
    s = res["rows"]["s15"]
    res["regress_s15_equals_04"] = (s["rp_open_found"] == ev04["rp_open_found"] and s["our_open"] == ev04["our_open"]
                                    and s["our_open_not_in_rp"] == ev04["our_open_not_in_rp"])
    if not res["regress_s15_equals_04"]:
        raise SystemExit(f"s15 row != s15 evaluation: {s['rp_open_found']} {s['our_open']} vs {ev04['rp_open_found']}")
    # photo picks: frames that see each RoomPlan opening and each mask / union opening best
    for o in res["rp_openings"]:
        o["best_frames"] = best_frames(o, hits)
    for o in res["rows"]["union"]["ours"]:
        o["best_frames"] = best_frames(o, hits)
    np.savez_compressed(out / "wall_grids.npz", **{f"w{i}_{k}": g[k] for i, g in enumerate(W)
                                                   for k in ("obs", "lab", "nfr")})
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(S15.jsonable(res), indent=1, ensure_ascii=False))
    print(f"done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
