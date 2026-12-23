"""Step c5c: apply the s14 VLM answers to the 1->2 boxes of the scene and
evaluate when it has a reference (same pairing rule as s12/s13: s12_eval.row). 0 model calls, CPU.
  (a) WALL   'structure' -> delete;  (b) DROP 'present' -> restore the deleted box;  (c) ABSORB 'same_object' with some
  container -> delete box A.  'unknown' = no change.
Rows: 1->2, +a, +b, +c, +a,b,c (VLM); [analysis] +a,b,c with hand labels of the photos (photo_truth_coder.json, optional).
Outputs <od>/eval/{results.json, rows.csv, items.csv, 03_topview.png, 03b_cases.png}.
usage: <py> -I s14_eval.py <od> <scene> <in_root> <old_eval_dir> <glass_root>
       <od>/{evidence, vlm} of the run (s14_evidence.py, s14_ask_vlm.py); no hand labels -> coder = unclear"""
import csv
import json
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s12_eval as E12  # noqa: E402
import s12_scene as SC  # noqa: E402
import s5_figs as V  # noqa: E402
import s14_evidence as EV  # noqa: E402  (SCN, GLASS)

T = SC.T
KEY = ("n_boxes_large", "pairs", "strict", "missing", "extra")
COL = {"ref": "#000000", "keep": "#9a9a9a", "a_del": "#1f5fd6", "a_keep": "#e07b00", "b_add": "#1a9e3a",
       "b_no": "#c9a0dc", "c_del": "#b0007a"}
LABEL = {"object": "object", "structure": "structure", "unknown": "unknown", "present": "present", "absent": "absent",
         "same_object": "same object", "separate_object": "separate", "unclear": "unclear", "same": "same object",
         "separate": "separate"}


def decisions(scene, items, ans, truth):
    """-> {'a': [...], 'b': [...], 'c': [...]} delete/restore name lists for VLM and coder labels, + per-item rows."""
    vl = {"a": set(), "b": set(), "c": set(), "k": set()}
    cl = {"a": set(), "b": set(), "c": set(), "k": set()}
    rows = []
    for it in items:
        if it["scene"] != scene:
            continue
        a = ans[it["id"]]["answer"]
        if it["kind"] == "A":
            t = "structure"
            vl["a"] |= {it["name"]} if a == "structure" else set()
            cl["a"].add(it["name"])
            ok = None if a == "unknown" else (a == t)
        elif it["kind"] == "K":   # control set (s14_control_evidence), same question as (a)
            t = truth["K"][it["id"]][0]
            vl["k"] |= {it["name"]} if a == "structure" else set()
            cl["k"] |= {it["name"]} if t == "structure" else set()
            ok = None if a == "unknown" or t == "unclear" else (a == t)
        elif it["kind"] == "B":
            t = truth["B"][it["id"]][0] if truth is not None else "unclear"
            vl["b"] |= {it["name"]} if a == "present" else set()
            cl["b"] |= {it["name"]} if t == "present" else set()
            ok = None if a == "unknown" or t == "unclear" else (a == t)
        else:
            t = truth["C"][scene][it["s"]] if truth is not None else "unclear"
            t = t if t in ("same", "separate") else "unclear"
            vl["c"] |= {it["s"]} if a == "same_object" else set()
            cl["c"] |= {it["s"]} if t == "same" else set()
            ok = None if a == "unknown" or t == "unclear" else ((a == "same_object") == (t == "same"))
        rows.append({"id": it["id"], "kind": it["kind"], "scene": scene, "name": it.get("name") or f"{it['s']}⊂{it['L']}",
                     "size": it.get("size") or it.get("size_s"), "struct_share": (it.get("mask") or {}).get("struct_share"),
                     "vlm": a, "coder": t, "agree": ok, "reason": ans[it["id"]]["reason"],
                     "image": it["image"], "label_1027": it.get("label_1027")})
    return vl, cl, rows


def apply(base, orig, d):
    keep = [b for b in base if b["name"] not in d.get("a", set()) | d.get("c", set()) | d.get("k", set())]
    return keep + [orig[n] for n in sorted(d.get("b", set()))]


def topview(ax, scene, cf, base, orig, ref, vl, A_names, B_names, rows_v):
    import open3d as o3d
    from matplotlib import patheffects
    from matplotlib.patches import Polygon
    PE = [patheffects.withStroke(linewidth=3, foreground="white")]
    # background (cloud between floor+0.10 and floor+2.3 m)
    P = np.asarray(o3d.io.read_point_cloud(str(cf["in_root"] / "cloud" / "cloud_zup.ply")).points)
    fz = json.loads((EV.GLASS / scene / "structure_planes_depth.json").read_text())["floor_z"]
    P = P[(P[:, 2] > fz + 0.10) & (P[:, 2] < fz + 2.3)]
    lo, hi = np.percentile(P[:, :2], 0.5, axis=0) - 0.4, np.percentile(P[:, :2], 99.5, axis=0) + 0.4
    H, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=[int((hi[0] - lo[0]) / 0.04), int((hi[1] - lo[1]) / 0.04)],
                             range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    HL = np.log1p(H)
    ax.imshow(HL.T, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="Greys", alpha=0.45,
              vmax=float(np.percentile(HL[H > 0], 98)), aspect="equal")
    for r in ref:
        if max(r["size"]) >= T.LARGE_M:
            ax.add_patch(Polygon(T.footprint(r), closed=True, fill=False, ec=COL["ref"], lw=0.8, ls="--", alpha=0.6))
    for b in base:
        if max(b["size"]) < T.LARGE_M or b["name"] in A_names:
            continue
        cdel = b["name"] in vl["c"]
        ax.add_patch(Polygon(T.footprint(b), closed=True, fill=cdel, fc=COL["c_del"] if cdel else "none",
                             alpha=0.45 if cdel else 1, ec=COL["c_del"] if cdel else COL["keep"], lw=2 if cdel else 1))
        if cdel:
            ax.text(b["c"][0], b["c"][1], b["name"], color=COL["c_del"], fontsize=14, ha="center", fontweight="bold", path_effects=PE)
    byb = {b["name"]: b for b in base}
    for n in A_names:
        b = byb[n]
        d = n in vl["a"] | vl["k"]
        ax.add_patch(Polygon(T.footprint(b), closed=True, fill=True, fc=COL["a_del"] if d else COL["a_keep"],
                             alpha=0.45, ec=COL["a_del"] if d else COL["a_keep"], lw=2))
        if n in vl["k"]:
            ax.text(b["c"][0], b["c"][1] + 0.1, n + " (control, VLM structure)", color=COL["a_del"], fontsize=14, ha="center",
                    fontweight="bold", path_effects=PE)
        if not d:
            ax.text(b["c"][0], b["c"][1] + 0.1, n + " (VLM object)", color=COL["a_keep"], fontsize=14, ha="center", fontweight="bold", path_effects=PE)
    for n in B_names:
        b = orig[n]
        add = n in vl["b"]
        ax.add_patch(Polygon(T.footprint(b), closed=True, fill=add, fc=COL["b_add"] if add else "none", alpha=0.5,
                             ec=COL["b_add"] if add else COL["b_no"], lw=2.4 if add else 1.2, ls="-" if add else ":"))
        if add:
            ax.text(b["c"][0], b["c"][1] - 0.15, n, color=COL["b_add"], fontsize=14, ha="center", fontweight="bold", path_effects=PE)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    r0, r1 = rows_v
    ax.set_title(f"{scene}\n1->2: pairs {r0['pairs']} strict {r0['strict']} missing {r0['missing']} extra {r0['extra']}"
                 f"  ->  +VLM(a,b,c): pairs {r1['pairs']} strict {r1['strict']} missing {r1['missing']} extra {r1['extra']}",
                 fontsize=14, loc="left")


def cases_sheet(cases, png):
    fb = ImageFont.truetype(V.FONT_B, 22)
    fr = ImageFont.truetype(V.FONT_R, 19)
    TW = 880
    tiles = []
    for c in cases:
        im = Image.open(c["image"]).convert("RGB")
        k = TW / im.size[0]
        im = im.resize((TW, round(im.size[1] * k)), Image.LANCZOS)
        if im.size[1] > 560:
            im = im.resize((round(im.size[0] * 560 / im.size[1]), 560), Image.LANCZOS)
        lines = [f"{c['id']} {c['scene']} {c['name']} · VLM {LABEL.get(c['vlm'], c['vlm'])} / photo check {LABEL.get(c['coder'], c['coder'])}"
                 f" · {c['verdict']}"]
        lines += textwrap.wrap("VLM reason: " + c["reason"], 78)[:2]
        lines += textwrap.wrap("photo check: " + c["check"], 44)[:2]
        tile = Image.new("RGB", (TW + 20, im.size[1] + 30 * len(lines) + 20), "white")
        d = ImageDraw.Draw(tile)
        for i, ln in enumerate(lines):
            d.text((10, 6 + 30 * i), ln, fill=(0, 0, 0) if i == 0 else (60, 60, 60), font=fb if i == 0 else fr)
        tile.paste(im, (10, 10 + 30 * len(lines)))
        tiles.append(tile)
    cols = 2
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    W = cols * (TW + 30) + 10
    Hs = [max(t.size[1] for t in r) for r in rows]
    head = 70
    sheet = Image.new("RGB", (W, head + sum(Hs) + 10 * (len(rows) + 1)), (200, 200, 200))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), "Cases where the VLM answer differs from the photo check (red = judged box; (c): red A, cyan B)", fill=(0, 0, 0),
           font=ImageFont.truetype(V.FONT_B, 28))
    d.text((10, 42), "First line = case, scene, box, VLM answer / photo check, verdict; below = the VLM reason and what the photo shows.",
           fill=(40, 40, 40), font=fr)
    y = head
    for r, h in zip(rows, Hs):
        for j, t in enumerate(r):
            sheet.paste(t, (10 + j * (TW + 30), y))
        y += h + 10
    sheet.save(png, quality=90)
    print("wrote", png)


def main():
    od = Path(sys.argv[1])
    EV.run_inputs(sys.argv[1:])
    order = list(EV.SCN)
    ev = json.loads((od / "evidence" / "evidence_index.json").read_text())
    ans = json.loads((od / "vlm" / "answers.json").read_text())
    truth = json.loads((od / "photo_truth_coder.json").read_text()) if (od / "photo_truth_coder.json").exists() else None
    checks = json.loads((od / "case_check_coder.json").read_text()) if (od / "case_check_coder.json").exists() else {}
    ctl = od / "evidence_control" / "evidence_index.json"
    if ctl.exists():   # control batch AK1 (added after the main 9 calls, see s14_control_evidence)
        ev["items"] = ev["items"] + json.loads(ctl.read_text())["items"]
        truth["K"] = json.loads((od / "photo_truth_coder_control.json").read_text())["K"]
    missing = [i["id"] for i in ev["items"] if i["id"] not in ans]
    if missing:
        raise SystemExit(f"no answer for {missing}")
    (od / "eval").mkdir(exist_ok=True)
    res = {"scenes": {}, "regression": {}}
    all_rows, item_rows, tv = [], [], {}
    for scene in order:
        cf = EV.SCN[scene]
        SC.setup(scene, cf["in_root"])
        gd = EV.GLASS / scene
        orig = {b["name"]: b for b in json.loads((gd / "boxes_orig.json").read_text())}
        base = json.loads((gd / "boxes_F1F2.json").read_text())
        ref = SC.s0_boxes(cf["in_root"], "reference_boxes.json")   # None = no reference
        ref = ref if ref is not None else []
        vl, cl, irows = decisions(scene, ev["items"], ans, truth)
        item_rows += irows
        r0 = E12.row("1->2", "1->2", base, ref)
        rr = {"1->2": r0}
        abc = {k: vl[k] for k in "abc"}
        for tag, d in (("+a", {"a": vl["a"]}), ("+b", {"b": vl["b"]}), ("+c", {"c": vl["c"]}), ("+abc", abc),
                       ("[coder]+abc", {k: cl[k] for k in "abc"}), ("+a+k", {"a": vl["a"], "k": vl["k"]}),
                       ("+abc+k", vl), ("[coder]+abc+k", cl)):
            rr[tag] = E12.row(tag, tag, apply(base, orig, d), ref)
        # answer-list missing points covered by a large box
        # (s12_eval.point_cover) - analysis column: objects the LR-A SHELL reference lacks
        am = cf["in_root"] / "s0" / "answer_missing.json"
        miss = [m for m in json.loads(am.read_text()) if m.get("xyz") is not None] if am.exists() else []
        pc = E12.point_cover({t: (base if t == "1->2" else apply(base, orig, d)) for t, d in
                              (("1->2", {}), ("+b", {"b": vl["b"]}), ("+abc", {k: vl[k] for k in "abc"}))}, miss) \
            if miss else []
        pr0 = {p["pred"]: p["ref"] for p in r0["pairs_detail"]}
        prb = {p["pred"]: (p["ref"], round(p["iou"], 3)) for p in rr["+b"]["pairs_detail"]}
        b_status = {n: (f"pair {prb[n][0]} (IoU {prb[n][1]})" if n in prb else
                        ("small" if max(orig[n]["size"]) < T.LARGE_M else "extra")) for n in vl["b"]}
        lost_a = sorted(set(pr0) - {p["pred"] for p in rr["+a"]["pairs_detail"]})
        res["scenes"][scene] = {
            "n_items": Counter(r["kind"] for r in irows), "vlm_counts": {
                k: dict(Counter(r["vlm"] for r in irows if r["kind"] == k)) for k in "ABCK"},
            "k_deleted": sorted(vl["k"]),
            "a_deleted": sorted(vl["a"]), "b_restored": sorted(vl["b"]), "b_restored_status": b_status,
            "c_deleted": sorted(vl["c"]), "missing_change": {
                t: {"new_missing": sorted(set(rr[t]["missing_names"]) - set(r0["missing_names"])),
                    "recovered": sorted(set(r0["missing_names"]) - set(rr[t]["missing_names"]))} for t in rr},
            "pairs_lost_by_a": lost_a,
            "answer_points": {"n": len(pc), **{t: sorted(x["id"] for x in pc if x[t]) for t in ("1->2", "+b", "+abc")}},
            "rows": {t: {k: r[k] for k in KEY} | {"all_sizes": r["all_sizes"]} for t, r in rr.items()}}
        for t, r in rr.items():
            all_rows.append([scene, t] + [r[k] for k in KEY] + [";".join(res["scenes"][scene]["missing_change"][t]["new_missing"]),
                                                                ";".join(res["scenes"][scene]["missing_change"][t]["recovered"])])
        A_names = [r["name"] for r in irows if r["kind"] in "AK"]
        B_names = [r["name"] for r in irows if r["kind"] == "B"]
        tv[scene] = (cf, base, orig, ref, vl, A_names, B_names, (r0, rr["+abc"]))
        print(scene, {t: [r[k] for k in KEY] for t, r in rr.items()})
        print("  restored", b_status, "| a deleted", len(vl["a"]), "| c deleted", sorted(vl["c"]),
              "| missing change +abc", res["scenes"][scene]["missing_change"]["+abc"],
              "| answer points covered", {t: len(v) if isinstance(v, list) else v
                                          for t, v in res["scenes"][scene]["answer_points"].items()},
              {t: sorted(set(res["scenes"][scene]["answer_points"][t]) - set(res["scenes"][scene]["answer_points"]["1->2"]))
               for t in ("+b", "+abc") if pc})
    acc = {}
    for k in "ABCK":
        rs = [r for r in item_rows if r["kind"] == k]
        acc[k] = {"n": len(rs), "scored": sum(r["agree"] is not None for r in rs), "agree": sum(r["agree"] is True for r in rs),
                  "disagree": [r["id"] for r in rs if r["agree"] is False],
                  "vlm_unknown": [r["id"] for r in rs if r["vlm"] == "unknown"],
                  "coder_unclear": [r["id"] for r in rs if r["coder"] == "unclear"],
                  "cross": dict(Counter(f"{r['coder']}->{r['vlm']}" for r in rs))}
    res["agreement_with_coder"] = acc
    res["items"] = item_rows
    (od / "eval" / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=list))
    with open(od / "eval" / "rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "row"] + list(KEY) + ["new_missing", "recovered"])
        w.writerows(all_rows)
    with open(od / "eval" / "items.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "scene", "name", "size", "struct_share", "vlm", "coder", "agree", "reason"])
        for r in item_rows:
            w.writerow([r[k] for k in ("id", "kind", "scene", "name", "size", "struct_share", "vlm", "coder", "agree",
                                       "reason")])
    print("agreement", json.dumps({k: {kk: v[kk] for kk in ("n", "scored", "agree", "disagree", "vlm_unknown")}
                                   for k, v in acc.items()}))
    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(V.FONT_R)
    font_manager.fontManager.addfont(V.FONT_B)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=V.FONT_R).get_name()
    fig = plt.figure(figsize=(33, 23), dpi=75)
    gs = fig.add_gridspec(2, 3, height_ratios=[15, 6.2], hspace=0.08, wspace=0.03, left=0.01, right=0.99, top=0.91,
                          bottom=0.08)
    who = " / ".join(sorted(   # the model recorded by this run's calls
        {f"{m['model']} {m['effort']}" for m in (json.loads(p.read_text()) for p in (od / "vlm").glob("*.meta*.json"))}))
    fig.suptitle("VLM answers instead of deletion rules: (a) thick boxes near walls 'object / structure', (b) large boxes the multi-view "
                 "filter removed 'present / absent', "
                 f"(c) absorption candidates 'same object / separate'  ({who})", fontsize=20, fontweight="bold")
    for k, scene in enumerate(order):
        SC.setup(scene, EV.SCN[scene]["in_root"])
        topview(fig.add_subplot(gs[0, k]), scene, *tv[scene])
    axt = fig.add_subplot(gs[1, :])
    axt.axis("off")
    tl = {"1->2": "1->2 (input)", "+a": "+ (a) near wall", "+b": "+ (b) restored", "+c": "+ (c) absorbed", "+abc": "+ VLM (a,b,c)",
          "[coder]+abc": "[analysis] photo check (a,b,c)", "+a+k": "+ (a) + control 10", "+abc+k": "+ VLM (a,b,c) + control 10",
          "[coder]+abc+k": "[analysis] photo check (a,b,c) + control"}
    cells = [[tl[t]] + sum([[str(res["scenes"][sc]["rows"][t][k]) for k in KEY[1:]] for sc in order], [])
             for t in tl]
    hdr = ["row"] + sum([[f"{sc[:3]} pairs", "strict", "missing", "extra"] for sc in order], [])
    tb = axt.table(cellText=cells, colLabels=hdr, loc="upper left", cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0])
    tb.auto_set_font_size(False)
    tb.set_fontsize(15)
    for (i, j), c in tb.get_celld().items():
        if i == 0:
            c.set_facecolor("#e8e8e8")
            c.set_text_props(fontweight="bold")
        elif i in (5, 8):
            c.set_facecolor("#e6f0ff")
    fig.text(0.01, 0.05, "Black dashed = reference (large), grey = boxes kept by 1->2. Blue fill = (a) VLM 'structure' -> deleted, orange fill + name = "
             "(a) VLM 'object' / 'unknown' -> kept. Green fill + name = (b) VLM 'present' -> restored, light purple dotted = (b) 'absent' / 'unknown' "
             "-> stays deleted. Magenta fill + name = (c) 'same object' -> deleted.",
             fontsize=14)
    fig.text(0.01, 0.02, "Control 10 = large boxes outside (a) that a thickness limit of 0.30 would also delete, asked the same (a) question. "
             "Reference = the scene's T3_REF boxes (none = pairs / missing / extra not measured).",
             fontsize=14)
    fig.savefig(od / "eval" / "03_topview.png")
    print("wrote", od / "eval" / "03_topview.png")
    cases = []
    for r in item_rows:
        if r["agree"] is False or (r["id"] in checks):
            c = dict(r)
            ck = checks.get(r["id"], ["(not checked)", "(no photo check yet)"])
            c["verdict"], c["check"] = ck[0], ck[1]
            cases.append(c)
    if cases:
        cases_sheet(cases, od / "eval" / "03b_cases.png")


if __name__ == "__main__":
    main()
