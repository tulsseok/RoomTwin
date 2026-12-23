"""Video steps 5 and 7: which COLMAP model to build the scan from, and which part of the video it does NOT cover (0 model calls).
Why: the keyframe mapper can split the video at a fast pan, and a scan built from the largest model only then leaves out part of the
video (21 s in one test) without saying so. This report makes the loss explicit.
Rule: models = COLMAP text models (images.txt); a model's coverage = how many frames of the select.json list (default "keyframes") it
registered. best = the model with the most list frames. OK when best holds >= MIN_SHARE of the list [0.9,
arbitrary]. Lost = list frames not in best, grouped into runs of consecutive list frames; each run reported as video frame range, seconds
(frame / fps), and whether another model holds it (then build_scan.py joins that model by bridge_models.py when it has a time-adjacent frame pair). The model order
written ("order") = best first, then the others by size = the argument order for build_scan.py.
usage: coverage.py --scan-report <scan_report.json> <select.json> <list name> <fps> <video_frames.json>  (adds video_seconds in/out)
       coverage.py <select.json> <list name> <fps> <out coverage.json> <model_txt_dir> [<model_txt_dir> ...] [--min-share 0.9]
   -> coverage.json; prints a loud WARNING block when best < MIN_SHARE; exit code 0 either way (the caller decides).
"""
import json, sys
from pathlib import Path


def scan_seconds(rep_path, select_path, lname, fps, vf_path):
    """--scan-report mode: write into scan_report.json which video seconds are IN the scan and which are OUT.
    A video span is IN between consecutive list frames that are both in the scan; OUT spans = the rest (with the list frames there and
    whether they were registered in no model or in an unjoined model)."""
    rep = json.load(open(rep_path)); lst = sorted(json.load(open(select_path))[lname]); n = json.load(open(select_path)).get("n_frames", lst[-1] + 1)
    inscan = set(json.load(open(vf_path))["scan_frame_to_video_frame"])
    unj, noreg = set(rep.get("dropped_unjoined_model_frames", [])), set(rep.get("not_registered_in_any_model", []))
    runs, cur = [], None
    for k in lst:
        st = k in inscan
        if cur is None or cur["in"] != st:
            cur = {"in": st, "list_frames": []}; runs.append(cur)
        cur["list_frames"].append(k)
    for i, r in enumerate(runs):
        lo = r["list_frames"][0] if i else 0
        hi = runs[i + 1]["list_frames"][0] - 1 if i + 1 < len(runs) else n - 1
        r.update(video_frames=[lo, hi], seconds=[round(lo / fps, 2), round((hi + 1) / fps, 2)], n_list=len(r["list_frames"]))
        if not r["in"]:
            r["registered_in_no_model"] = len(set(r["list_frames"]) & noreg); r["in_unjoined_model"] = len(set(r["list_frames"]) & unj)
        del r["list_frames"]
    rep["video_seconds"] = {"fps": fps, "rule": "span from a list frame to the next list frame belongs to the state (in/out) of its first frame",
                            "in": [r for r in runs if r["in"]], "out": [r for r in runs if not r["in"]],
                            "seconds_in": round(sum(r["seconds"][1] - r["seconds"][0] for r in runs if r["in"]), 2),
                            "seconds_out": round(sum(r["seconds"][1] - r["seconds"][0] for r in runs if not r["in"]), 2)}
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps({k: rep["video_seconds"][k] for k in ("seconds_in", "seconds_out")}),
          "OUT:", [f"{r['seconds'][0]:.1f}-{r['seconds'][1]:.1f}s" for r in rep["video_seconds"]["out"] if r["seconds"][1] - r["seconds"][0] >= 1.0])


if "--scan-report" in sys.argv:
    # usage: coverage.py --scan-report <scan_report.json> <select.json> <list name> <fps> <scan>/video_frames.json
    i = sys.argv.index("--scan-report"); scan_seconds(sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3], float(sys.argv[i + 4]), sys.argv[i + 5])
    sys.exit(0)

args = [x for x in sys.argv[1:] if not x.startswith("--")]
ms = 0.9
if "--min-share" in sys.argv:
    ms = float(sys.argv[sys.argv.index("--min-share") + 1]); args.remove(sys.argv[sys.argv.index("--min-share") + 1])
sel, lname, fps, out, mdirs = json.load(open(args[0])), args[1], float(args[2]), Path(args[3]), args[4:]
lst = list(sel[lname])
L = set(lst)


def reg(d):
    lines = [l for l in open(Path(d) / "images.txt") if not l.startswith("#")][0::2]
    return {int(Path(l.split()[9]).stem.split("_")[1]) for l in lines if l.strip()}


models = []
for d in mdirs:
    r = reg(d)
    models.append({"dir": str(d), "n_images": len(r), "n_list": len(r & L), "video_span": [min(r), max(r)] if r else None})
order = sorted(range(len(models)), key=lambda i: -models[i]["n_list"])
regs = [reg(m["dir"]) for m in models]
bi = order[0]; best, rb = models[bi], regs[bi]
runs, cur = [], []
for k in lst:
    if k in rb:
        if cur:
            runs.append(cur); cur = []
    else:
        cur.append(k)
if cur:
    runs.append(cur)
pos = {k: i for i, k in enumerate(lst)}
lost = []
for r in runs:
    i0, i1 = pos[r[0]], pos[r[-1]]
    lo = lst[i0 - 1] + 1 if i0 > 0 else 0                      # uncovered video span: from after the previous covered list frame
    hi = lst[i1 + 1] - 1 if i1 + 1 < len(lst) else sel.get("n_frames", r[-1] + 1) - 1
    other = [models[i]["dir"] for i in range(len(models)) if i != bi and len(set(r) & regs[i]) >= 0.5 * len(r)]
    lost.append({"list_frames": len(r), "first_last_list_frame": [r[0], r[-1]], "video_frames": [lo, hi],
                 "seconds": [round(lo / fps, 2), round((hi + 1) / fps, 2)], "duration_s": round((hi + 1 - lo) / fps, 2),
                 "held_by_other_model": other})
share = best["n_list"] / max(len(lst), 1)
res = {"list": lname, "list_size": len(lst), "fps": fps, "min_share": ms, "best": best["dir"], "best_share": round(share, 4),
       "ok": share >= ms, "order": [models[i]["dir"] for i in order], "models": models,
       "lost_runs": lost, "lost_list_frames": sum(x["list_frames"] for x in lost),
       "lost_seconds_total": round(sum(x["duration_s"] for x in lost), 2),
       "rule": "best = most list frames; lost run video span = between the covered list frames around it; seconds = frame / fps"}
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: res[k] for k in ("list_size", "best", "best_share", "ok", "lost_list_frames", "lost_seconds_total")}))
big = [x for x in lost if x["duration_s"] >= 1.0]
if not res["ok"]:
    bar = "!" * 100
    print(f"\n{bar}\nWARNING: COVERAGE BELOW {ms:.0%}: the best COLMAP model holds {best['n_list']}/{len(lst)} frames of the list '{lname}' ({share:.0%}).")
    print("The scan step joins the other models (bridge_models.py); these parts of the VIDEO are not in the best model (scan_report video_seconds says what the scan holds):")
    for x in big:
        print(f"  video frames {x['video_frames'][0]}-{x['video_frames'][1]}  = {x['seconds'][0]:.1f}-{x['seconds'][1]:.1f} s "
              f"({x['duration_s']:.1f} s, {x['list_frames']} {lname})  other model: {x['held_by_other_model'] or 'none'}")
    print(f"report: {out}\n{bar}\n")
