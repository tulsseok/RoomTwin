"""The single VLM judge of the RGB-D scene input:
the ONE place where the VLM decides, for a $LR_RGBD_SCENE input folder,
  (objects)  free_standing / wall_attached / unknown   for every box whose LR-A (LiteReality-Agent) category LR-A itself lists as
             wall-hung capable or
             wall mounted (layout/graph.py WALL_MOUNTED | WALL_HUNG_CAPABLE; no names, no new threshold),
  (openings) fixed_glazing / operable_window / unknown for every Window hole of wall_holes.pkl.
Why here: stage1/rgbd_scene/build_inputs.py (the only emitter of the input folder)
runs BEFORE the LR-A run, so the answer must exist before it; seed_edit split asks only split candidates, after the input
is built, and only for a unit count.
Answers are only read by build_inputs.py `judged` (the depth measures the geometry; the VLM only names the kind).
  (host members) part_of_run / separate /
             unknown for every container box the question above answered free_standing and that touches a built-in host run
             (build_inputs.HOST_MEMBER_RULE names the candidates by geometry; this file asks; only build_inputs.wall_hosts reads
             the answer, and never overturns it). Function host_members, file host_members.json (written only when a candidate
             exists), called by prep_inputs.py step 7b between judge and build.

Photos: frame-A copy (surfaces.frames_a), views = seed_edit ask.view_scores + ask.plan_groups (<= GROUP_K items, <= N_VIEWS photos
per call, every call >= 1 photo of each of its items), drawn by ask.render (white = every object box, numbered colour = items).
Backend: seed_edit/ask.ask -> codex_call (Codex $LR_CODEX_MODEL / $LR_CODEX_EFFORT, $LR_CODEX_HOME);
a non-codex provider is refused. Calls are write-once per call dir (a finished call is reused, never re-asked).
COST: one Codex call per group.

usage (code tree's own src on sys.path; scan = the frame-A capture copy the run uses):
  <py> judge.py ask  <input_dir> <scan_a> <out_dir>            (model calls)
  <py> judge.py dry  <input_dir> <scan_a> <out_dir>            (photos + prompts only, 0 calls)
  <py> judge.py mock <input_dir> <scan_a> <out_dir> <answers>  (tests: {"objects"|"openings": {"<name>": answer}}, 0 calls)
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # this code tree's own src

OBJ_ANSWERS = ("free_standing", "wall_attached", "unknown")
OPEN_ANSWERS = ("fixed_glazing", "operable_window", "unknown")
ITEM_RGB = (255, 127, 14)   # = ask.COLORS["add"] (orange)
MEMBER_ANSWERS = ("part_of_run", "separate", "unknown")   # [0] = build_inputs.MEMBER_YES
MEMBERS_FILE = "host_members.json"                        # = build_inputs.MEMBERS_FILE (read only there)
RUN_RGB = (31, 119, 180)    # = ask.COLORS["resize"] (blue): the host run a candidate stands beside


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def to_zup(p):                     # inverse of build_inputs.to_ark (ARKit (x, y, z) -> Z-up (x, -z, y))
    p = np.asarray(p, float)
    return np.c_[p[..., 0], -p[..., 2], p[..., 1]] if p.ndim == 2 else np.array([p[0], -p[2], p[1]])


def opening_box(points_ark) -> dict:
    """wall_holes bbox_points (8 ARKit corners of the hole box, build_inputs.hole) -> Z-up box {center, size, yaw}."""
    P = to_zup(np.asarray(points_ark, float))
    xy = P[:, :2] - P[:, :2].mean(0)
    w, V = np.linalg.eigh(xy.T @ xy)
    u = V[:, int(np.argmax(w))]
    v = np.array([-u[1], u[0]])
    return {"center": P.mean(0).tolist(), "size": [float(np.ptp(xy @ u)), float(np.ptp(xy @ v)), float(np.ptp(P[:, 2]))],
            "yaw": math.degrees(math.atan2(u[1], u[0]))}


def items_of(input_dir: Path) -> tuple[dict, list, list]:
    """-> (all object boxes, object items, opening items). Candidates by LR-A's own category lists only."""
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    from litereality_agent.pipeline.scene_init.layout.graph import WALL_HUNG_CAPABLE, WALL_MOUNTED
    from litereality_agent.room_ops.compile.pack_assets import opening_target
    ents = pickle.load(open(input_dir / "objects.pkl", "rb"))
    boxes = seed_boxes(ents)
    cand = WALL_MOUNTED | WALL_HUNG_CAPABLE
    objs = [{"id": n, "kind": "object", "box": b, "category": b.get("category")} for n, b in boxes.items()
            if str(b.get("category") or "").lower() in cand]
    ops = []
    for key, rec in pickle.load(open(input_dir / "wall_holes.pkl", "rb")).items():
        if not rec:
            continue
        for name, typ, pts in zip(rec["name"], rec["type"], rec["bbox_points"]):
            if typ == "Window":
                ops.append({"id": name, "kind": "opening", "lra_name": opening_target(name), "box": opening_box(pts)})
    return boxes, objs, ops


def prompt(kind: str, members: list[dict], n_images: int) -> str:
    lines = [f"{n_images} photos of the same room from different viewpoints. White outlines (black-edged) = furniture boxes "
             "the pipeline already has. Numbered orange outlines = items to check:"]
    for it in members:
        if kind == "object":
            lines.append(f"#{it['label']}: the scanner's box for a '{it['category']}'.")
        else:
            lines.append(f"#{it['label']}: an opening the scanner found in a wall (window type).")
    if kind == "object":
        lines.append('For each number decide how the thing inside the outline is fixed in the room: "free_standing" = a '
                     "separate piece of furniture standing in the room that could be moved away from the wall; "
                     '"wall_attached" = built into the wall or mounted on it (a fitted wall unit or cabinet wall, a wall '
                     'panel, a screen hung on or set into the wall), so it is in effect part of the wall surface; "unknown" '
                     "= these photos do not show it well enough.")
        ans = "|".join(f'"{a}"' for a in OBJ_ANSWERS)
    else:
        lines.append('For each number decide what fills the opening: "fixed_glazing" = a fixed glass panel or glass '
                     "partition with no part that opens (no sash, no hinge, no handle); \"operable_window\" = a window with "
                     'a sash or casement that opens; "unknown" = these photos do not show it well enough, or it is not a '
                     "window.")
        ans = "|".join(f'"{a}"' for a in OPEN_ANSWERS)
    lines.append('Reply JSON: {"items": {"<number>": {"answer": ' + ans + ', "why": "<short reason>"}}} with one entry per '
                 "number.")
    return "\n".join(lines)


def run(mode: str, input_dir: Path, scan_a: Path, out: Path, mock_file: Path | None = None, known: dict | None = None) -> dict:
    """known (prep_inputs --answer-pool; None = unchanged): {"object"|"opening": {item id: earlier row}} for items identical to
    an item an earlier judge already answered (the caller checks identity); they are not asked again, their row is the earlier
    one (+ "reused_from")."""
    from litereality_agent.evidence_kit.read_scan import Scan
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S
    if (out / "answers.json").exists():
        raise SystemExit(f"exists, not overwriting: {out}/answers.json")
    if mode == "ask" and ask.provider() != "codex":
        raise SystemExit(f"provider {ask.provider()!r}: this judge runs on Codex only; "
                         "set LR_SEED_ASK_PROVIDER or LR_AGENT_PROVIDER=codex")
    mock = json.loads(Path(mock_file).read_text()) if mode == "mock" else None
    boxes, objs, ops = items_of(input_dir)
    scan = Scan(str(scan_a))
    ids = S.frames_a(scan_a)
    _, _, frames = S.fuse(scan, ids, log=lambda *a: None)
    seed = {n: b for n, b in boxes.items()}
    rec = {"input_dir": str(input_dir), "input_md5": {f: md5(input_dir / f) for f in ("objects.pkl", "wall_holes.pkl")},
           "scan_a": str(scan_a), "frames_a": len(ids), "mode": mode, "objects": {}, "openings": {}, "unobserved": [], "calls": []}
    known = known or {}
    for kind, items in (("object", objs), ("opening", ops)):
        for it in [i for i in items if i["id"] in known.get(kind, {})]:
            rec["objects" if kind == "object" else "openings"][it["id"]] = known[kind][it["id"]]
        items = [i for i in items if i["id"] not in known.get(kind, {})]
        scores = {it["id"]: ask.view_scores(it["box"], ids, frames) for it in items}
        groups, unobs = ask.plan_groups(items, scores)
        rec["unobserved"] += [{"kind": kind, "id": i, "why": "no frame-A view with depth support (ask.view_scores)"} for i in unobs]
        by = {it["id"]: it for it in items}
        for g, grp in enumerate(groups):
            members = [dict(by[i], label=str(k + 1)) for k, i in enumerate(grp["items"])]
            imgs = [ask.render(scan, f, seed, [(m["label"], m["box"], ITEM_RGB) for m in members]) for f in grp["views"]]
            p = prompt(kind, members, len(imgs))
            cdir = out / "calls" / f"{kind}_{g:02d}"
            if mode == "dry":
                cdir.mkdir(parents=True, exist_ok=False)
                for k, (im, m) in enumerate(imgs):
                    im.save(cdir / f"view_{k + 1}_frame{m['frame']}.jpg", quality=90)
                (cdir / "prompt.txt").write_text(p)
                rec["calls"].append({"dir": str(cdir), "items": grp["items"], "views": grp["views"], "called": False})
                continue
            fake = None
            if mock is not None:
                table = mock["objects" if kind == "object" else "openings"]
                fake = lambda maps, ms=members, t=table: {"items": {m["label"]: {"answer": t.get(m["id"], "unknown"),
                                                                              "why": "mock"} for m in ms}}
            r = ask.ask(cdir, imgs, p, mock=mock, mock_answer=fake, agree="answer")   # agree2: two answers
            allowed = OBJ_ANSWERS if kind == "object" else OPEN_ANSWERS
            got = (r["parsed"] or {}).get("items") or {}
            for m in members:
                a = got.get(m["label"]) or got.get(int(m["label"])) if isinstance(got, dict) else None
                ans = (a or {}).get("answer")
                row = {"answer": ans if ans in allowed else "unknown", "raw_answer": ans, "why": (a or {}).get("why"),
                       "call": str(cdir), "views": grp["views"], "category": m.get("category")}
                if kind == "opening":
                    row["lra_name"] = m["lra_name"]
                rec["objects" if kind == "object" else "openings"][m["id"]] = row
            meta = r.get("meta") or {}
            rec["calls"].append({"dir": str(cdir), "items": grp["items"], "views": grp["views"], "called": not meta.get("mock"),
                                 "reused": bool(meta.get("reused")), "model": meta.get("model"), "effort": meta.get("effort"),
                                 "backend": meta.get("backend")})
    out.mkdir(parents=True, exist_ok=True)
    name = "dry.json" if mode == "dry" else "answers.json"
    (out / name).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps({"mode": mode, "objects": {k: v["answer"] for k, v in rec["objects"].items()},
                      "openings": {k: v["answer"] for k, v in rec["openings"].items()},
                      "calls": len(rec["calls"]), "unobserved": rec["unobserved"]}, ensure_ascii=False))
    return rec


def member_prompt(members: list[dict], n_images: int) -> str:
    """The ONE closed question of HOST_MEMBER_RULE (no object or scene names; the category word is the scanner's own)."""
    lines = [f"{n_images} photos of the same room from different viewpoints. White outlines (black-edged) = furniture boxes "
             "the pipeline already has. The blue outline marked R = a built-in run on one wall: fitted cabinets with the "
             "appliances housed in them. Numbered orange outlines = units standing directly beside that run:"]
    for it in members:
        lines.append(f"#{it['label']}: the scanner's box for a '{it['category']}'.")
    lines.append('For each number decide whether the thing inside the orange outline belongs to the built-in run R: '
                 '"part_of_run" = it is part of the same fitted casework as R (built in together with it and continuous with '
                 'it: shared side panels, top line, plinth or fronts in one plane; it could not be moved away on its own); '
                 '"separate" = a separate piece of furniture that only stands next to R and could be moved away; "unknown" = '
                 "these photos do not show it well enough.")
    lines.append('Reply JSON: {"items": {"<number>": {"answer": ' + "|".join(f'"{a}"' for a in MEMBER_ANSWERS) +
                 ', "why": "<short reason>"}}} with one entry per number.')
    return "\n".join(lines)


def host_members(mode: str, input_dir: Path, scan_a: Path, out: Path, op_dir: Path, J: dict | None = None,
                 mock: dict | None = None, cands: dict | None = None, view: tuple | None = None) -> dict:
    """HOST_MEMBER_RULE. mode ask (model calls) / dry (photos + prompts under <out>/calls, 0 calls) / mock ({name: answer},
    missing -> "unknown", 0 calls). Candidates = build_inputs.host_member_candidates (the build's own state; cands = a dry
    pass's result, so the fusion is not repeated). One call per host run, <= ask.GROUP_K candidates and <= ask.N_VIEWS photos
    each (ask.plan_groups on the candidates' views), blue R = the run's box, numbered orange = the candidates. No candidate ->
    nothing is written and the build is exactly the one without this question. Writes <out>/host_members.json (ask / mock).
    J = the mount answers (None = <out>/answers.json); view = (scan, frame ids, frames) of a caller that already fused the
    capture (prep_inputs); None = fused here."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import build_inputs as BI
    from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask
    if mode not in ("ask", "dry", "mock"):
        raise SystemExit(f"host_members mode {mode!r}")
    if mode != "dry" and (out / MEMBERS_FILE).exists():
        raise SystemExit(f"exists, not overwriting: {out}/{MEMBERS_FILE}")
    if mode == "ask" and ask.provider() != "codex":
        raise SystemExit(f"provider {ask.provider()!r}: this judge runs on Codex only; "
                         "set LR_SEED_ASK_PROVIDER or LR_AGENT_PROVIDER=codex")
    if cands is None:
        if J is None:
            if not (out / "answers.json").is_file():
                raise SystemExit(f"{out}/answers.json missing: the mount question (judge.py run) comes first")
            J = json.loads((out / "answers.json").read_text())
        cands = BI.host_member_candidates(Path(input_dir), J, Path(scan_a), Path(op_dir))
    rec = {"input_dir": str(input_dir), "input_md5": {f: md5(Path(input_dir) / f) for f in ("objects.pkl", "wall_holes.pkl")},
           "scan_a": str(scan_a), "mode": mode, "rule": BI.HOST_MEMBER_RULE, "members": {}, "unobserved": [], "calls": [],
           "candidates": cands}
    if not cands:
        return rec
    if view is None:
        from litereality_agent.evidence_kit.read_scan import Scan
        from litereality_agent.pipeline.scene_init.ingest.seed_edit import surfaces as S
        scan = Scan(str(scan_a))
        ids = S.frames_a(scan_a)
        _, _, frames = S.fuse(scan, ids, log=lambda *a: None)
    else:
        scan, ids, frames = view
    from litereality_agent.pipeline.scene_init.ingest.seed_edit.evidence import seed_boxes
    seed = dict(seed_boxes(pickle.load(open(Path(input_dir) / "objects.pkl", "rb"))))
    by_host: dict = {}
    for c, v in sorted(cands.items()):
        by_host.setdefault(v["hosts"][0], []).append(c)
    g = 0
    for h, names in sorted(by_host.items()):
        items = [{"id": c, "box": cands[c]["box"], "category": cands[c]["category"]} for c in names]
        scores = {it["id"]: ask.view_scores(it["box"], ids, frames) for it in items}
        groups, unobs = ask.plan_groups(items, scores)
        rec["unobserved"] += [{"id": i, "host": h, "why": "no frame-A view with depth support (ask.view_scores)"} for i in unobs]
        by = {it["id"]: it for it in items}
        run_box = cands[names[0]]["run_box"]
        for grp in groups:
            members = [dict(by[i], label=str(k + 1)) for k, i in enumerate(grp["items"])]
            imgs = [ask.render(scan, f, seed, [("R", run_box, RUN_RGB)] + [(m["label"], m["box"], ITEM_RGB) for m in members])
                    for f in grp["views"]]
            p = member_prompt(members, len(imgs))
            cdir = out / "calls" / f"host_member_{g:02d}"
            g += 1
            if mode == "dry":
                cdir.mkdir(parents=True, exist_ok=False)
                for k, (im, m) in enumerate(imgs):
                    im.save(cdir / f"view_{k + 1}_frame{m['frame']}.jpg", quality=90)
                (cdir / "prompt.txt").write_text(p)
                rec["calls"].append({"dir": str(cdir), "items": grp["items"], "views": grp["views"], "host": h, "called": False})
                continue
            fake = None
            if mode == "mock":
                fake = lambda maps, ms=members, t=(mock or {}): {"items": {m["label"]: {"answer": t.get(m["id"], "unknown"),
                                                                                          "why": "mock"} for m in ms}}
            r = ask.ask(cdir, imgs, p, mock=({} if mode == "mock" else None), mock_answer=fake,
                        agree="answer")   # agree2 (seed_edit/ask.py AGREE_RULE): two independent answers
            got = (r["parsed"] or {}).get("items") or {}
            for m in members:
                a = got.get(m["label"]) or got.get(int(m["label"])) if isinstance(got, dict) else None
                ans = (a or {}).get("answer")
                rec["members"][m["id"]] = {"answer": ans if ans in MEMBER_ANSWERS else "unknown", "raw_answer": ans,
                                           "why": (a or {}).get("why"), "call": str(cdir), "views": grp["views"],
                                           "category": m.get("category"), "host": h, "run": cands[m["id"]]["run"]}
            meta = r.get("meta") or {}
            rec["calls"].append({"dir": str(cdir), "items": grp["items"], "views": grp["views"], "host": h,
                                 "called": not meta.get("mock"), "reused": bool(meta.get("reused")), "model": meta.get("model"),
                                 "effort": meta.get("effort"), "backend": meta.get("backend")})
    if mode != "dry":
        for i in [u["id"] for u in rec["unobserved"]]:   # never asked: recorded as unknown (not a member)
            rec["members"][i] = {"answer": "unknown", "raw_answer": None, "why": "no view", "call": None, "views": [],
                                 "category": cands[i]["category"], "host": cands[i]["hosts"][0], "run": cands[i]["run"]}
        out.mkdir(parents=True, exist_ok=True)
        (out / MEMBERS_FILE).write_text(json.dumps({k: v for k, v in rec.items() if k != "candidates"} |
                                                   {"candidates": {c: {k: v[k] for k in ("hosts", "run", "wall", "category")}
                                                                   for c, v in cands.items()}}, indent=1, ensure_ascii=False))
    print(json.dumps({"host_members": mode, "members": {k: v["answer"] for k, v in rec["members"].items()},
                      "candidates": sorted(cands), "calls": len(rec["calls"]), "unobserved": rec["unobserved"]}, ensure_ascii=False))
    return rec


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) < 4 or a[0] not in ("ask", "dry", "mock") or (a[0] == "mock") != (len(a) == 5):
        raise SystemExit(__doc__)
    run(a[0], Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]) if a[0] == "mock" else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
