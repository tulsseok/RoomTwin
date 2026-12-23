"""Filters of the fused CuTR boxes of one scene (values fixed):
  CuTR fusion (s1, kept >= 3 frames) -> F1 structure t 0.15 (s6.structure_planes / box_struct_hit, d 0.10)
  -> F2 multi-view r 0.30 (support = seen-and-in-view / in-view) -> absorb CANDIDATES c 0.5 (s10.containment /
  s10.absorb on the F1->F2 set; nothing is deleted, candidates are only counted and described).
Evaluation against a reference when the scene has one (t3common.summarize / MATCH; large = largest side >= 0.5 m on both sides).
Rows: RoomPlan / CuTR original / 1->2 (+ candidate counts). 0 model calls, CPU.
Extra outputs (analysis only, never used to filter):
  answer-list missing items (surface points): which large box of each row contains the point (box grown 0.10 m
    per side [arbitrary], s6.box_local_test);
  1->2 large extras named by the LR-A final room item holding the largest share of the box volume (item box grown
    0.10 m, share >= 0.10; items = SHELL objects + outside-SHELL author objects (axis-aligned
    room_layout bbox) + SHELL walls as oriented thin boxes), and flagged when they contain an answer-list point.
usage: <py> -I s12_eval.py <scene> <in_root> <out_dir>   (refuses a non-empty out_dir)"""
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s10_absorb as S10  # noqa: E402  (containment, absorb, P)
import s6_filter as F6  # noqa: E402
import s7_filter_figs as F7  # noqa: E402
import s12_scene as SC  # noqa: E402

T = SC.T
T_F1 = S10.P["filters"]["F1_structure_t"]          # 0.15 (fixed in s10, = s6 default)
R_F2 = S10.P["filters"]["F2_support_r"]            # 0.30
C_ABS = S10.P["absorb_c"]["default"]               # 0.5
GROW, SHARE_MIN, PT_MARGIN = 0.10, 0.10, 0.10      # analysis only (s7 GROW / 0.10 share; point margin arbitrary)
FURN_CATS = {"display", "whiteboard", "wall_cabinet", "cabinet", "shelf", "storage", "tv", "television"}
STRUCT_CATS = {"wall", "floor", "ceiling", "ceiling_frame", "ceiling_detail", "luminaire", "blind", "partition_frame",
               "wall_panel", "window", "door", "opening"}


def evidence(boxes, recs, S):
    fx1 = F6.P["F1_structure"]["fixed"]
    E = {}
    for b in boxes:
        r = recs[b["name"]]
        niv = r["n_frames_in_view"]
        E[b["name"]] = {"support": round(r["n_seen_and_in_view"] / niv, 4) if niv else None,
                        "n_frames_seen": r["n_frames_seen"], "n_frames_in_view": niv, "score_max": r["score_max"],
                        "struct": {str(T_F1): F6.box_struct_hit(b, S, T_F1, fx1)}, "large": max(b["size"]) >= T.LARGE_M}
    return E


def row(tag, desc, boxes, ref):
    L = T.summarize(boxes, ref, True)
    A = T.summarize(boxes, ref, False)
    return {"tag": tag, "desc": desc, "n_boxes_all": len(boxes), "n_boxes_large": L["n_pred"], "pairs": L["n_pairs"],
            "strict": L["n_pairs_iou25"], "missing": L["n_missing"], "extra": L["n_extra"],
            "pairs_per_box": round(L["n_pairs"] / L["n_pred"], 3) if L["n_pred"] else None,
            "missing_names": L["missing"], "extra_names": L["extra"], "pairs_detail": L["pairs"],
            "median_iou": L["median_iou"], "median_dist_m": L["median_dist_m"],
            "median_rel_size_err": L["median_rel_size_err"],
            "all_sizes": {"ref": A["n_ref"], "boxes": A["n_pred"], "pairs": A["n_pairs"], "strict": A["n_pairs_iou25"],
                          "missing": A["n_missing"], "extra": A["n_extra"]}, "all_pairs_detail": A["pairs"]}


def candidates(base, R0):
    """c 0.5 absorb candidates on the 1->2 set (s10.containment + s10.absorb), described, NOT applied."""
    CM = S10.containment(base)
    _, info = S10.absorb(base, CM, C_ABS)
    pl = {p["pred"]: p for p in R0["pairs_detail"]}
    pa = {p["pred"]: p for p in R0["all_pairs_detail"]}
    by = {b["name"]: b for b in base}
    rows = []
    for s, d in sorted(info.items(), key=lambda kv: (-max(by[kv[0]]["size"]), kv[0])):
        b, L = by[s], d["container"]
        large = max(b["size"]) >= T.LARGE_M
        # own vs container reference items
        refl = pl[s]["ref"] if s in pl else None
        refa = pa[s]["ref"] if s in pa else None
        cref = {pl[L]["ref"] if L in pl else None, pa[L]["ref"] if L in pa else None} - {None}
        own = {refl, refa} - {None}
        rows.append({"candidate": s, "size": [round(x, 2) for x in b["size"]], "large": large, "container": L,
                     "container_size": [round(x, 2) for x in by[L]["size"]], "ratio": d["ratio"],
                     "n_containers": len(d["containers"]),
                     "status_large": ("pair" if refl else ("extra" if large else "small")),
                     "pair_large": refl, "pair_large_iou": round(pl[s]["iou"], 3) if refl else None,
                     "pair_all": refa, "container_pairs": sorted(cref), "distinct_object": bool(own - cref)})
    n_pairs_ge = sum(v >= C_ABS for v in CM.values())
    summ = {"c": C_ABS, "n_candidate_pairs": n_pairs_ge, "n_candidates": len(rows),
            "n_candidates_large": sum(r["large"] for r in rows),
            "large_paired": sum(r["status_large"] == "pair" for r in rows),
            "large_extra": sum(r["status_large"] == "extra" for r in rows),
            "small": sum(r["status_large"] == "small" for r in rows),
            "all_size_paired": sum(r["pair_all"] is not None for r in rows),
            "distinct_object": sum(r["distinct_object"] for r in rows),
            "distinct_object_names": sorted({x for r in rows if r["distinct_object"] for x in [r["pair_large"] or r["pair_all"]]})}
    return summ, rows, CM


def point_cover(rows_boxes: dict, miss: list[dict]):
    out = []
    for m in miss:
        X = np.asarray([m["xyz"]], float)
        rec = {"id": m["id"], "category": m["category"], "xyz": [round(x, 2) for x in m["xyz"]]}
        for tag, boxes in rows_boxes.items():
            hit = [b.get("label", b["name"]) for b in boxes
                   if max(b["size"]) >= T.LARGE_M and F6.box_local_test(b, X, PT_MARGIN)[0]]
            rec[tag] = hit
        out.append(rec)
    return out


def wall_boxes(shell_meta):
    h = shell_meta["ceiling_z"] - shell_meta["floor_z"]
    out = []
    for n, w in shell_meta["walls"].items():
        a, b = np.asarray(w["start"], float), np.asarray(w["end"], float)
        c = (a + b) / 2
        out.append(T.box(n, [c[0], c[1], shell_meta["floor_z"] + h / 2], [float(np.linalg.norm(b - a)), 0.02, h],
                         math.degrees(math.atan2(*(b - a)[::-1])), "shell_wall", category="wall"))
    return out


def name_extras(base, R0, ref, outside, walls, miss):
    paired_refs = {p["ref"] for p in R0["pairs_detail"]}
    extra = set(R0["extra_names"])
    items = [dict(r, _kind="shell") for r in ref] + [dict(o, _kind="outside") for o in outside] + \
            [dict(w, _kind="wall") for w in walls]
    out = []
    for b in base:
        if b["name"] not in extra:
            continue
        vb = float(np.prod(b["size"]))
        best, bn = 0.0, None
        for r in items:   # largest share inside the grown item box
            g = dict(r, size=[s + 2 * GROW for s in r["size"]])
            s = F7.inter_vol(b, g) / vb if vb > 0 else 0.0
            if s > best:
                best, bn = s, r
        if bn is None or best < SHARE_MIN:
            kind = "not in LR-A room"
        elif bn["_kind"] == "shell":
            kind = "2nd box on a paired SHELL object" if bn["name"] in paired_refs else "on a missed SHELL object"
        elif bn["_kind"] == "wall" or (bn.get("category") or "") in STRUCT_CATS:
            kind = "structure (wall / ceiling / blind / partition frame)"
        elif (bn.get("category") or "") in FURN_CATS:
            kind = "LR-A author object outside SHELL (TV / whiteboard / cabinet)"
        else:
            kind = "small LR-A prop / floor item"
        pts = [m["id"] for m in miss if F6.box_local_test(b, np.asarray([m["xyz"]], float), PT_MARGIN)[0]]
        out.append({"name": b["name"], "kind": kind, "item": bn["name"] if bn else None, "share": round(best, 3),
                    "answer_points": pts, "size": [round(x, 2) for x in b["size"]],
                    "c": [round(x, 2) for x in b["c"]], "yaw": round(b["yaw"], 1)})
    return out


def main():
    scene, in_root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = SC.setup(scene, in_root)
    (out / "code_md5.txt").write_text("".join(
        f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p}\n" for p in
        [HERE / n for n in ("s12_eval.py", "s12_scene.py", "s10_absorb.py", "s6_filter.py", "s7_filter_figs.py",
                            "t3common.py", "s1_cutr.py", "s2_cloud.py", "s12_cutr.py", "s12_cloud.py", "s12_inputs.py")]))
    (out / "params.json").write_text(json.dumps(
        {"scene": scene, "in_root": str(in_root), "path": "CuTR fusion (kept>=3) -> F1 t -> F2 r -> absorb candidates c",
         "F1_t": T_F1, "F1_fixed": F6.P["F1_structure"]["fixed"], "F2_r": R_F2, "absorb_c": C_ABS,
         "match": T.MATCH, "large_m": T.LARGE_M, "analysis_only": {"grow_m": GROW, "share_min": SHARE_MIN,
                                                                   "point_margin_m": PT_MARGIN},
         "cfg": {k: str(v) for k, v in cfg.items()}, "argv": sys.argv}, indent=1))
    doc = json.loads((in_root / "cutr" / "cutr_fused_zup.json").read_text())
    orig = [b for b in doc["boxes"] if b["kept"]]
    recs = {r["id"]: r for r in json.loads((in_root / "cutr" / "cutr_fused_arkit_records.json").read_text())}
    # a scene without reference / RoomPlan (s12_scene.absent_inputs) -> no RoomPlan row; the CuTR rows are
    # still made (their F1 / F2 / absorb sets do not read the reference) with ref = [] and the absence written in results.json
    ref = SC.s0_boxes(in_root, "reference_boxes.json")
    rp = SC.s0_boxes(in_root, "roomplan_boxes.json")
    absent = SC.absent_inputs(cfg)
    nr = "" if ref is not None else " (no reference: pairs / missing / extra not measured)"
    ref = ref if ref is not None else []
    S = F6.structure_planes(F6.P["F1_structure"]["fixed"])
    (out / "structure_planes.json").write_text(json.dumps(S))
    print("structure: floor_z", round(S["floor_z"], 3), "ceiling cells", len(S["ceiling_z"]), "walls", len(S["walls"]),
          f"{time.time() - t0:.0f}s", flush=True)
    E = evidence(orig, recs, S)
    (out / "per_box_evidence.json").write_text(json.dumps(E, indent=1))
    f1 = F6.f_struct(orig, E, T_F1)
    base = F6.f_support(f1, E, R_F2)
    rows = ([row("roomplan", "RoomPlan raw room.usdz boxes" + nr, rp, ref)] if rp is not None else []) + [
            row("cutr_orig", f"CuTR fusion ({cfg['n_frames']} frames, kept >= 3 frames)" + nr, orig, ref),
            row("cutr_F1", f"-> F1 structure t={T_F1}" + nr, f1, ref),
            row("cutr_F1F2", f"-> F1 t={T_F1} -> F2 r={R_F2}" + nr, base, ref)]
    R0 = rows[-1]
    summ, crow, CM = candidates(base, R0)
    (out / "containment.json").write_text(json.dumps(
        [{"small": s, "large": L, "ratio": round(v, 4)} for (s, L), v in sorted(CM.items(), key=lambda kv: -kv[1])], indent=0))
    (out / "boxes_orig.json").write_text(json.dumps(orig, indent=0))
    (out / "boxes_F1F2.json").write_text(json.dumps(base, indent=0))
    res = {"scene": scene, "n_frames": cfg["n_frames"], "cutr": {k: doc[k] for k in ("n_detections_025", "n_clusters", "n_kept")},
           "rows": rows, "absorb_candidates": summ, "absorb_candidate_rows": crow,
           "removed": {"F1": sorted({b["name"] for b in orig} - {b["name"] for b in f1}),
                       "F2": sorted({b["name"] for b in f1} - {b["name"] for b in base})},
           "no_support_evidence_kept": sum(E[b["name"]]["support"] is None for b in base)}
    if absent:
        res["absent_inputs"] = absent
    if cfg["ref"] == "lra_shell":
        s0 = in_root / "s0"
        outside = json.loads((s0 / "lra_outside_shell.json").read_text())
        miss_all = json.loads((s0 / "answer_missing.json").read_text())
        miss = [m for m in miss_all if m.get("xyz") is not None]      # gt_v1 'unlocated' items have no point
        res["answer_points_unlocated"] = [m["id"] for m in miss_all if m.get("xyz") is None]
        walls = wall_boxes(json.loads((s0 / "shell_meta.json").read_text()))
        pcs = {"reference_shell": ref, "roomplan": rp, "cutr_orig": orig, "cutr_F1F2": base}
        res["answer_points"] = point_cover({k: v for k, v in pcs.items() if v is not None}, miss)
        res["extras_named_F1F2"] = name_extras(base, R0, ref, outside, walls, miss)
        res["extras_kind_count_F1F2"] = dict(Counter(x["kind"] for x in res["extras_named_F1F2"]))
        R1 = next(r for r in rows if r["tag"] == "cutr_orig")
        res["extras_named_orig"] = name_extras(orig, R1, ref, outside, walls, miss)
        res["extras_kind_count_orig"] = dict(Counter(x["kind"] for x in res["extras_named_orig"]))
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "desc", "boxes_large", "pairs", "strict_iou25", "missing", "extra", "pairs_per_box",
                    "all_boxes", "all_pairs", "all_strict", "all_missing", "all_extra", "missing_names"])
        for r in rows:
            a = r["all_sizes"]
            w.writerow([r["tag"], r["desc"], r["n_boxes_large"], r["pairs"], r["strict"], r["missing"], r["extra"],
                        r["pairs_per_box"], a["boxes"], a["pairs"], a["strict"], a["missing"], a["extra"],
                        ";".join(r["missing_names"])])
    for r in rows:
        a = r["all_sizes"]
        print(f"{r['tag']:10s} large {r['n_boxes_large']:3d} pair {r['pairs']:2d} strict {r['strict']:2d} miss {r['missing']:2d} "
              f"extra {r['extra']:3d} | all {a['boxes']} {a['pairs']} {a['strict']} {a['missing']} {a['extra']} | "
              f"miss {r['missing_names']}")
    print("absorb candidates", json.dumps(summ))
    for k in ("extras_kind_count_orig", "extras_kind_count_F1F2"):
        if k in res:
            print(k, res[k])
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
