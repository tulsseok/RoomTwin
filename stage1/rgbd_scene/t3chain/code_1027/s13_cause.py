"""ANALYSIS ONLY: why the structure-like extras survive 1' (s13_glass).
For every large extra of the 1->2 row with a structure label (T3_TALLY: glass / blind / window / door / wall panel / wall), the wall
(depth walls + default mask walls) with the smallest gap + lateral offset, and which test of s6.box_struct_hit fails:
  'no plane'  : no wall within d (gap) and inside the wall's u extent +- lateral margin (both fixed filter-1 values)
  'too thick' : such a wall exists but the box extent along its normal > t 0.15
Extra rows at t = 0.30 (= the 'strict' sensitivity value of s6_filter.py;
not tuned here, NOT adopted): 1(t 0.30)->2 and 1'(t 0.30)->2, with the boxes they remove beyond the t 0.15 rows.
0 model calls, CPU.  usage: <py> -I s13_cause.py <scene> <in_root> <s13_out_dir>  (writes cause.json there)"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s12_eval as E12  # noqa: E402
import s13_glass as G  # noqa: E402
import s6_filter as F6  # noqa: E402
import s12_scene as SC  # noqa: E402

T = SC.T
STRUCT_WORDS = ("glass", "blind", "window", "door", "wall panel", "wall")   # label words of the tally


def nearest_wall(b, walls, fx):
    C = T.corners(b)
    best = None
    for i, p in enumerate(walls):
        nh = np.asarray(p["nh"])
        s = C[:, :2] @ nh - p["off_h"]
        thick = float(s.max() - s.min())
        gap = 0.0 if s.min() <= 0 <= s.max() else float(min(abs(s.min()), abs(s.max())))
        uc = float(np.asarray(b["c"][:2]) @ np.asarray(p["u_axis"]))
        lat = max(p["u"][0] - fx["lateral_margin_m"] - uc, uc - p["u"][1] - fx["lateral_margin_m"], 0.0)
        k = (gap > fx["d_gap_m"]) + (lat > 0), gap + lat, thick
        if best is None or k < best[0]:
            best = (k, {"wall": i, "src": p.get("src", "depth"), "thick": round(thick, 3), "gap": round(gap, 3),
                        "lateral_out": round(lat, 3), "wall_n_pts": p["n_pts"]})
    return best[1] if best else None


def main():
    scene, in_root, od = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if (od / "cause.json").exists():
        raise SystemExit("cause.json exists")
    SC.setup(scene, in_root)
    fx = F6.P["F1_structure"]["fixed"]
    res = json.loads((od / "results.json").read_text())
    S = json.loads((od / "structure_planes_depth.json").read_text())
    MW = json.loads((od / "mask_walls_default.json").read_text())["walls"]
    orig = json.loads((od / "boxes_orig.json").read_text())
    base = {b["name"]: b for b in json.loads((od / "boxes_F1F2.json").read_text())}
    recs = {r["id"]: r for r in json.loads((in_root / "cutr" / "cutr_fused_arkit_records.json").read_text())}
    ref = SC.s0_boxes(in_root, "reference_boxes.json")   # None = no reference (s13 results 'absent_inputs')
    ref = ref if ref is not None else []
    walls = S["walls"] + MW
    out = {"scene": scene, "per_box": [], "rows_t030": []}
    for n, lab in res["old_extras"].items():
        if not any(w in lab for w in STRUCT_WORDS) or "missing from SHELL" in lab:
            continue
        nw = nearest_wall(base[n], walls, fx)
        cause = "no plane" if nw is None or nw["gap"] > fx["d_gap_m"] or nw["lateral_out"] > 0 else \
            ("too thick" if nw["thick"] > E12.T_F1 else "removed by 1'")
        out["per_box"].append({"name": n, "label": lab, "size": [round(x, 2) for x in base[n]["size"]],
                               "nearest": nw, "cause": cause})
    out["cause_counts"] = dict(Counter(x["cause"] for x in out["per_box"]))
    tally = G.load_tally(scene)
    sup = {b["name"]: recs[b["name"]] for b in orig}
    old_rows = {r["tag"]: r for r in res["rows"]}
    for tag, W in (("1(t0.30)->2", S["walls"]), ("1'(t0.30)->2", walls)):
        S2 = dict(S, walls=W)
        keep = []
        for b in orig:
            if F6.box_struct_hit(b, S2, 0.30, fx) is not None:
                continue
            r = sup[b["name"]]
            s = r["n_seen_and_in_view"] / r["n_frames_in_view"] if r["n_frames_in_view"] else None
            if s is None or s >= E12.R_F2:
                keep.append(b)
        rv = E12.row(tag, tag, keep, ref)
        kn = {b["name"] for b in keep}
        ref_row = old_rows["cutr_F1F2"] if tag.startswith("1(") else old_rows["cutr_F1g_default_F2"]
        prev = {p["pred"]: p["ref"] for p in ref_row["pairs_detail"]}
        prev_names = set(base) if tag.startswith("1(") else \
            {b["name"] for b in json.loads((od / "boxes_F1g_default_F2.json").read_text())}
        gone = sorted(prev_names - kn)
        out["rows_t030"].append({k: rv[k] for k in ("tag", "n_boxes_large", "pairs", "strict", "missing", "extra",
                                                    "missing_names")} |
                                {"removed_beyond_t015": [{"name": g, "large": max(base[g]["size"]) >= T.LARGE_M,
                                                          "was_pair_with": prev.get(g),
                                                          "label": tally.get(g, "-")} for g in gone]})
    (od / "cause.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(scene, out["cause_counts"])
    for x in out["per_box"]:
        print(" ", x["name"], x["cause"], x["nearest"], x["label"][:40])
    for r in out["rows_t030"]:
        lost = [g for g in r["removed_beyond_t015"] if g["was_pair_with"]]
        print(f"  {r['tag']:14s} large {r['n_boxes_large']} pair {r['pairs']} strict {r['strict']} miss {r['missing']} "
              f"extra {r['extra']} | removed beyond t0.15 {len(r['removed_beyond_t015'])} | lost pairs "
              f"{[(g['name'], g['was_pair_with']) for g in lost]}")
        print("     removed labels", dict(Counter(g["label"] for g in r["removed_beyond_t015"] if g["large"])))


if __name__ == "__main__":
    main()
