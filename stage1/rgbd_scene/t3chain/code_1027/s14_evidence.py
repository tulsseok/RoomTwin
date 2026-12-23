"""Step c5a: photo evidence so a VLM decides, instead
of a deleting rule, the leftover candidates of a run. 0 model calls, CPU.
  (a) WALL: the 1->2 extras next to a wall that 1' (s13) could not remove ('too thick' / 'no plane' of s13_cause
      cause.json). Question: real object / structure / unknown.
  (b) DROP: large boxes (largest side >= 0.5 m) deleted by filter 2 (multi-view r 0.30) whose volume lies < 0.5 inside
      every kept 1->2 box (c 0.5 = the fixed absorption value, reused): counted only, not asked.
  (c) ABSORB: the c 0.5 absorption pairs (s, L) on the 1->2 set (s12_eval.candidates). Question = s11_ask_vlm.
Evidence (every value [arbitrary], fixed before any VLM answer):
  frames = CuTR member frames of the box (records 'members'); visible area = projected rectangle x share of depth pixels
  not nearer than the box's nearest corner - 0.05 m.
  (a)/(b): view 1 = frame with the largest visible area, view 2 = best other frame >= 20 deg or >= 0.5 m away;
    crop = rect(box) padded 25 % per side (more context than the 12 % union pad of (c): one box, wall/window context),
    grown to >= 480 px. RED outline only. (c): union crop + closer crop, RED A / CYAN B.
  structure-mask share (a)/(b) = frame set A GSAM masks, depth conf >= 1, 2 cm box margin, >= 30 px, with the
    share counted only for masks whose GroundingDINO phrase is structural at the s13 'default' level (glass partition,
    glass door; s13_glass.phrase_level <= 1). Given to the VLM as a hint only; never a rule.
usage: <py> -I s14_evidence.py <out_dir> <scene> <in_root> <old_eval_dir> <glass_root>   (refuses a non-empty out_dir;
       T3_SCAN / T3_GSAM of the run's settings as for every chain step)"""
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s11_evidence as E11  # noqa: E402  (pad, union, compose, P)
import s9_proj as J  # noqa: E402  (NEAR, W, H)
import s12_eval as E12  # noqa: E402  (row, candidates)
import s13_glass as G13  # noqa: E402  (phrase_level)
import s7_filter_figs as F7  # noqa: E402  (inter_vol)
import s6_filter as F6  # noqa: E402  (box_local_test)
import s5_figs as V  # noqa: E402
import s12_scene as SC  # noqa: E402

T = SC.T
P = {"drop_top_n_per_scene": 10, "drop_inside_kept_max": 0.5, "pad_single": 0.25, "view2_min_angle_deg": 20.0,
     "view2_min_cam_dist_m": 0.5, "occl_tol_m": 0.05, "mask_conf_min": 1, "mask_box_margin_m": 0.02,
     "mask_min_pixels": 30, "struct_level_max": 1, "batch": {"A": [9, 8, 8, 8], "B": [10, 10, 10]},
     "arbitrary": True, "source": "fixed before any VLM answer"}
RED, CYAN, BLACK = (255, 40, 40), (0, 215, 255), (0, 0, 0)
SCN: dict = {}              # {scene: {"in_root", "old"}}, set by run_inputs()
GLASS: Path | None = None   # <glass_root>, set by run_inputs()


def run_inputs(argv: list) -> None:
    """The inputs of ONE run: argv [<out_dir>, <scene>, <in_root>, <old_eval_dir>, <glass_root>] -> in_root = the run's chain
    in_root (c1 cloud / c2 cutr / s0), old = the SAME run's c3 s12_eval dir, GLASS = the run's c4 root (<glass_root>/<scene> =
    s13_glass + s13_cause outputs)."""
    global SCN, GLASS
    if len(argv) != 5:
        raise SystemExit(__doc__)
    scene, in_root, old, glass = argv[1], Path(argv[2]), Path(argv[3]), Path(argv[4])
    SC.scene_cfg(scene)   # settings keys complete?
    for p in (in_root / "cutr", old / "results.json", glass / scene / "cause.json"):
        if not p.exists():
            raise SystemExit(f"missing run input {p}")
    SCN = {scene: {"in_root": in_root, "old": old}}
    GLASS = glass


def batch_plan(n: int, sizes: list) -> list:
    """Batch sizes: ceil(n / max(sizes)) batches of near-equal size, larger first
    (33 at max 9 -> [9, 8, 8, 8], 30 at max 10 -> [10, 10, 10] = P['batch']); n = 0 -> no batch."""
    if n == 0:
        return []
    k = -(-n // max(sizes))
    q, r = divmod(n, k)
    return [q + 1] * r + [q] * (k - r)


def cam(f):
    fj = T.frame_json(f)
    Tm = T.C4 @ T.c2w_arkit(fj)
    return {"pos": Tm[:3, 3], "fwd": -Tm[:3, 2], "depth": T.load_depth_m(f)}


def rect_v(b, f):
    """projected rectangle (1920x1440 px) of a Z-up box; clipped at the near plane 0.05 m."""
    Xc, K = V.cam_pts(f, T.corners(b))
    z = Xc[:, 2]
    front = z > J.NEAR
    if not front.any():
        return None, None
    Pp = [Xc[front]]
    for i, j in V.F_EDGES:
        if front[i] != front[j]:
            t = (J.NEAR - z[i]) / (z[j] - z[i])
            Pp.append((Xc[i] + t * (Xc[j] - Xc[i]))[None])
    Pp = np.vstack(Pp)
    uv = Pp @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    u0, v0 = max(float(uv[:, 0].min()), 0.0), max(float(uv[:, 1].min()), 0.0)
    u1, v1 = min(float(uv[:, 0].max()), J.W), min(float(uv[:, 1].max()), J.H)
    if u1 <= u0 or v1 <= v0:
        return None, None
    return (u0, v0, u1, v1), float(max(z.min(), J.NEAR))


def vis_area(r, zmin, D):
    """rect area x visible depth share."""
    a = (r[2] - r[0]) * (r[3] - r[1])
    h, w = D.shape
    d = D[int(r[1] * h / J.H):max(int(np.ceil(r[3] * h / J.H)), int(r[1] * h / J.H) + 1),
          int(r[0] * w / J.W):max(int(np.ceil(r[2] * w / J.W)), int(r[0] * w / J.W) + 1)]
    d = d[d > 0]
    vis = float(np.mean(d >= zmin - P["occl_tol_m"])) if d.size else 0.0
    return a * vis, vis


def pick_views(boxes, s, frames, cams):
    """view 1 / view 2 of box s (s11 rule); every box in `boxes` must project in the frame."""
    cand = []
    for f in frames:
        rr = [rect_v(b, f)[0] for b in boxes]
        if any(r is None for r in rr):
            continue
        r, zmin = rect_v(s, f)
        va, vs = vis_area(r, zmin, cams[f]["depth"])
        cand.append({"f": f, "rects": rr, "rs": r, "va": va, "vis": vs})
    if not cand:
        return None, None
    cand.sort(key=lambda c: (-round(c["va"]), c["f"]))
    v1 = cand[0]
    c1 = cams[v1["f"]]

    def far(c):
        c2 = cams[c["f"]]
        ang = math.degrees(math.acos(float(np.clip(c1["fwd"] @ c2["fwd"], -1, 1))))
        return ang >= P["view2_min_angle_deg"] or float(np.linalg.norm(c1["pos"] - c2["pos"])) >= P["view2_min_cam_dist_m"]
    return v1, next((c for c in cand[1:] if far(c)), v1)


def crop_img(f, boxes, cols, box):
    """crop of frame f with the outlines of `boxes` in `cols`, turned upright."""
    im = Image.open(T.SCAN / f"frame_{f:05d}.jpg").convert("RGB")
    V.draw_boxes(im, f, boxes, [BLACK] * len(boxes), [11] * len(boxes), 1.0)
    V.draw_boxes(im, f, boxes, cols, [5] * len(boxes), 1.0)
    c = np.rot90(np.asarray(im.crop(box)), V.upright_k(f))
    c = Image.fromarray(np.ascontiguousarray(c))
    k = E11.P["crop_long_px"] / max(c.size)
    return c.resize((max(1, round(c.size[0] * k)), max(1, round(c.size[1] * k))), Image.LANCZOS)


def compose1(pid, crops, labels):
    """s11_evidence.compose with a one-box header."""
    fb = ImageFont.truetype(V.FONT_B, 26)
    fs = ImageFont.truetype(V.FONT_B, 20)
    gap, top, sub = 12, 44, 28
    head = f"{pid}   RED = the box to judge"
    cw = [max(c.size[0], int(fs.getlength(lab)) + 4) for c, lab in zip(crops, labels)]
    W = max(sum(cw) + gap * (len(crops) + 1), int(fb.getlength(head)) + 2 * gap)
    H = top + sub + max(c.size[1] for c in crops) + gap
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((gap, 8), head, fill=(0, 0, 0), font=fb)
    x = gap
    for c, lab, w in zip(crops, labels, cw):
        d.text((x, top), lab, fill=(60, 60, 60), font=fs)
        out.paste(c, (x, top + sub))
        x += w + gap
    return out


def mask_struct(scene, boxes):
    """share of the box's visible depth pixels inside any GSAM mask (read as in s13_glass.lift_mask_points) + the share
    of masks whose phrase is structural (s13 phrase_level <= struct_level_max)."""
    Gd = G13.GSAM_ROOT / scene
    meta = json.loads((Gd / "scannet" / "mc_adapter_meta.json").read_text())
    if list(meta["jpg_wh"]) != list(T.PHOTO_WH):   # the scan's photo size
        raise SystemExit(f"{scene}: jpg_wh {meta['jpg_wh']}")
    n2s = meta["new_to_src"]
    dets = json.loads((Gd / "gsam" / "reconcile" / "detections_full.json").read_text())
    byf = defaultdict(list)
    for x in dets:
        if x["mask_px"] >= 400:
            byf[x["frame"]].append(x)
    m = P["mask_box_margin_m"]
    ev = [{"n_in": 0, "n_masked": 0, "n_struct": 0, "frames": 0} for _ in boxes]
    lo = np.array([T.corners(b).min(0) - m for b in boxes])
    hi = np.array([T.corners(b).max(0) + m for b in boxes])
    for new, src in enumerate(n2s):
        Pm = np.array(Image.open(Gd / "scannet" / "output" / "mask_gsam" / f"{new}.png"))
        phr = ["-"] + [x["phrase"] for x in sorted(byf[src], key=lambda x: x["conf"])]
        if Pm.max() >= len(phr):
            raise SystemExit(f"mask id/phrase mismatch frame {src}")
        st = np.array([False] + [(lv := G13.phrase_level(p)) is not None and lv <= P["struct_level_max"]
                                 for p in phr[1:]])
        X, uv = T.unproject(src, conf_min=P["mask_conf_min"])
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, T.PHOTO_WH[0] - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, T.PHOTO_WH[1] - 1)
        mv = Pm[vi, ui]
        for j, b in enumerate(boxes):
            pre = np.all((X >= lo[j]) & (X <= hi[j]), axis=1)
            if not pre.any():
                continue
            idx = np.nonzero(pre)[0]
            ins = idx[F6.box_local_test(b, X[idx], m)]
            if len(ins) == 0:
                continue
            e = ev[j]
            e["n_in"] += int(len(ins))
            e["frames"] += 1
            v = mv[ins]
            e["n_masked"] += int((v > 0).sum())
            e["n_struct"] += int(st[v].sum())
    out = []
    for e in ev:
        ok = e["n_in"] >= P["mask_min_pixels"]
        out.append({"n_in": e["n_in"], "frames_with_pixels": e["frames"],
                    "any_mask_share": round(e["n_masked"] / e["n_in"], 3) if ok else None,
                    "struct_share": round(e["n_struct"] / e["n_in"], 3) if ok else None})
    return out



def main():
    run_inputs(sys.argv[1:])
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    (out / "img").mkdir(parents=True)
    t0 = time.time()
    (out / "code_md5.txt").write_text("".join(
        f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p}\n" for p in
        [HERE / n for n in ("s14_evidence.py", "s11_evidence.py", "s11_ask_vlm.py", "s12_eval.py", "s12_scene.py",
                            "s13_glass.py", "s13_cause.py", "s10_absorb.py", "s9_proj.py", "s5_figs.py",
                            "s6_filter.py", "s7_filter_figs.py", "t3common.py")]))
    items, reg = [], {}
    for scene, cf in SCN.items():
        SC.setup(scene, cf["in_root"])
        J.W, J.H = T.PHOTO_WH   # rect_v / vis_area / crops clip to the scan's photo size
        gd = GLASS / scene
        orig = {b["name"]: b for b in json.loads((gd / "boxes_orig.json").read_text())}
        base = json.loads((gd / "boxes_F1F2.json").read_text())
        byb = {b["name"]: b for b in base}
        ref = SC.s0_boxes(cf["in_root"], "reference_boxes.json")   # None = no reference
        ref = ref if ref is not None else []
        old = json.loads((cf["old"] / "results.json").read_text())
        recs = {r["id"]: r for r in json.loads((cf["in_root"] / "cutr" / "cutr_fused_arkit_records.json").read_text())}
        r0 = E12.row("x", "x", base, ref)
        o0 = {r["tag"]: r for r in old["rows"]}["cutr_F1F2"]
        rg = {"row_1_2_equal": all(r0[k] == o0[k] for k in ("n_boxes_large", "pairs", "strict", "missing", "extra"))}
        # (a)
        cause = json.loads((gd / "cause.json").read_text())
        A = [x for x in cause["per_box"] if x["cause"] != "removed by 1'"]
        n_exp = sum(v for k, v in cause["cause_counts"].items() if k != "removed by 1'")
        rg["n_wall_expected"] = len(A) == n_exp
        # (b)
        f2l = [n for n in old["removed"]["F2"] if max(orig[n]["size"]) >= T.LARGE_M]
        inside = {n: max([F7.inter_vol(orig[n], k) / float(np.prod(orig[n]["size"])) for k in base] + [0.0]) for n in f2l}
        freeb = sorted([n for n in f2l if inside[n] < P["drop_inside_kept_max"]],
                       key=lambda n: (-float(np.prod(orig[n]["size"])), n))
        B = []   # (b) DROP answers have no reader (build_inputs.py reads only the (a) + (c) deletions), so (b) is not asked
        # (c)
        Cp = []
        _, crow, CM = E12.candidates(base, r0)
        rg["absorb_equal"] = sorted(c["candidate"] for c in crow) == sorted(   # the same run's c3 candidates
            c["candidate"] for c in old["absorb_candidate_rows"])
        info = E12.S10.absorb(base, CM, E12.C_ABS)[1]
        for c in crow:
            for L, r in info[c["candidate"]]["containers"]:
                Cp.append((c["candidate"], L, r, L == info[c["candidate"]]["container"]))
        reg[scene] = rg
        print(scene, "regression", rg, f"| wall {len(A)} drop {len(B)} of {len(freeb)} (large F2 {len(f2l)}) "
              f"absorb pairs {len(Cp)}", flush=True)
        if not all(rg.values()):
            raise SystemExit(f"regression failed {scene} {rg}")
        ms = mask_struct(scene, [byb[x["name"]] for x in A] + [orig[n] for n in B])
        print(scene, "mask evidence", f"{time.time() - t0:.0f}s", flush=True)
        for kind, lst in (("A", [(x["name"], byb[x["name"]], x) for x in A]), ("B", [(n, orig[n], None) for n in B])):
            for name, b, cx in lst:
                fr = sorted({m[0] for m in recs[name]["members"]})
                cams = {f: cam(f) for f in fr}
                v1, v2 = pick_views([b], b, fr, cams)
                if v1 is None:
                    raise SystemExit(f"{scene} {name}: no member frame with the box projected")
                k = len([i for i in items if i["kind"] == kind]) + 1
                pid = f"{kind}{k:02d}"
                crops = [crop_img(v["f"], [b], [RED], E11.pad(v["rs"], P["pad_single"])) for v in (v1, v2)]
                labs = [f"view 1 (frame {v1['f']})", f"view 2 (frame {v2['f']})" if v2["f"] != v1["f"] else
                        f"view 2 = view 1 (no other view)"]
                img = out / "img" / f"{pid}.jpg"
                compose1(pid, crops, labs).save(img, quality=E11.P["jpeg_q"])
                mse = ms[[x for x in [a["name"] for a in A] + B].index(name)]
                r = recs[name]
                items.append({"id": pid, "kind": kind, "scene": scene, "name": name,
                              "size": [round(x, 2) for x in b["size"]], "image": str(img),
                              "frames": [v1["f"], v2["f"]], "vis_share": [round(v1["vis"], 2), round(v2["vis"], 2)],
                              "n_member_frames": len(fr), "mask": mse,
                              "support": round(r["n_seen_and_in_view"] / r["n_frames_in_view"], 3)
                              if r["n_frames_in_view"] else None,
                              "inside_kept": round(inside[name], 3) if kind == "B" else None,
                              "wall_cause": cx["cause"] if cx else None, "wall_nearest": cx["nearest"] if cx else None,
                              "label_1027": cx["label"] if cx else None})
                print(pid, scene, name, b["size"], "frames", v1["f"], v2["f"], "mask", mse, flush=True)
        for s, L, ratio, prim in Cp:
            sb, Lb = byb[s], byb[L]
            fr = sorted({m[0] for m in recs[s]["members"]})
            cams = {f: cam(f) for f in fr}
            v1, v2 = pick_views([sb, Lb], sb, fr, cams)
            if v1 is None:
                raise SystemExit(f"{scene} {s}/{L}: no member frame with both boxes projected")
            k = len([i for i in items if i["kind"] == "C"]) + 1
            pid = f"C{k:02d}"
            box1 = E11.pad(E11.union(v1["rects"][0], v1["rects"][1]), E11.P["pad_union"])
            box2 = E11.pad(v2["rs"], E11.P["pad_zoom"], E11.P["pad_zoom_min_px"])
            crops = [crop_img(v1["f"], [Lb, sb], [CYAN, RED], box1), crop_img(v2["f"], [Lb, sb], [CYAN, RED], box2)]
            labs = [f"view 1: both boxes (frame {v1['f']})", f"view 2: closer on box A (frame {v2['f']})"]
            img = out / "img" / f"{pid}.jpg"
            E11.compose(pid, crops, labs).save(img, quality=E11.P["jpeg_q"])
            items.append({"id": pid, "kind": "C", "scene": scene, "s": s, "L": L, "ratio": ratio, "primary": prim,
                          "size_s": [round(x, 2) for x in sb["size"]], "size_L": [round(x, 2) for x in Lb["size"]],
                          "image": str(img), "frames": [v1["f"], v2["f"]],
                          "vis_share": [round(v1["vis"], 2), round(v2["vis"], 2)]})
            print(pid, scene, s, L, ratio, "frames", v1["f"], v2["f"], flush=True)
    batches = {}
    for kind, sizes in P["batch"].items():
        ids = [i["id"] for i in items if i["kind"] == kind]
        sizes = batch_plan(len(ids), sizes)
        if sum(sizes) != len(ids):
            raise SystemExit(f"{kind}: {len(ids)} items != planned batch sizes {sizes}")
        k = 0
        for j, n in enumerate(sizes, 1):
            batches[f"{kind}{j}"] = ids[k:k + n]
            k += n
    # one run = one scene; its absorb pairs in batches of at most 10 (the largest P['batch'] value), sizes by batch_plan
    ids = [i["id"] for i in items if i["kind"] == "C"]
    k = 0
    for j, n in enumerate(batch_plan(len(ids), P["batch"]["B"]), 1):
        batches[f"C{j}"] = ids[k:k + n]
        k += n
    (out / "evidence_index.json").write_text(json.dumps(
        {"params": P, "s11_params": E11.P, "regression": reg, "items": items, "batches": batches, "doc": __doc__},
        indent=1))
    for b, ids in batches.items():   # contact sheets (to look at before the VLM call)
        ims = [Image.open(out / "img" / f"{i}.jpg") for i in ids]
        cw = max(im.size[0] for im in ims)
        rows = [ims[k:k + 2] for k in range(0, len(ims), 2)]
        rh = [max(im.size[1] for im in r) for r in rows]
        sheet = Image.new("RGB", (2 * cw + 30, sum(rh) + 10 * (len(rows) + 1)), (200, 200, 200))
        y = 10
        for r, h in zip(rows, rh):
            for j, im in enumerate(r):
                sheet.paste(im, (10 + j * (cw + 10), y))
            y += h + 10
        k = 1800 / sheet.size[0]
        sheet.resize((1800, round(sheet.size[1] * k)), Image.LANCZOS).save(out / f"sheet_{b}.jpg", quality=88)
    print("batches", {b: len(v) for b, v in batches.items()}, f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
