"""stage1_list.py - the ONE reader of the stage-1 list file's frame <-> object <-> depth <-> mask links.

The writer is stage1/rgbd_scene/prep_inputs.py (inventory_list.json "frame_refs", FRAME_REFS_RULE): every object stays linked to
its depth points, masks and photo frames, so each can be compared with its frames. Readers: twin/measure/stage1_pack.py,
supervise/review.py and layout/agent_loop.stage1_best_frames (physics judge frames). Kept outside the supervise package so that
the physics judge reads it without importing that package. Data access only: no rule decides anything here.
"""
from __future__ import annotations

import json
from pathlib import Path

S1_RULE = ("built id -> its detector boxes (stages/inventory.json evidence.source_boxes -> category_map.json "
           "rows cutr -> v1 name) -> the stage-1 list's frame_refs per v1 box (own depth points, own mask ids / pixels / "
           "rectangle per capture frame); a frame's expected list = the stage-1 list's things of that frame (QC frames of "
           "stage 1) with the built ids their boxes became; None = no list or a list without frame_refs (stages unchanged). "
           "A list prop seed_edit built (seed_edit_log props:<v1>) -> its own list box v1.")
# the G-SAM vocabulary per upstream build tag, copied from stage1/rgbd_scene/build_inputs.py _P5_PREFIX_WORDS (person rule)
S1_KIND_WORDS = {"chair": ("chair",), "table": ("table", "desk"), "storage": ("cabinet", "shelf", "storage"), "sofa": ("sofa",),
                 "bed": ("bed",), "television": ("television",), "refrigerator": ("refrigerator",), "sink": ("sink",),
                 "washerdryer": ("washing machine", "clothes dryer", "dryer")}


def stage1_list_path(path=None):
    """The stage-1 list file: `path`, else the $LR_RGBD_SCENE T3 input's inventory_list.json (seed_edit/rgbd_scene.folder,
    as sc_stage1_rows and seed_edit/run.boxless_list_requests read it); None when there is none."""
    if path is None:
        try:
            from litereality_agent.pipeline.scene_init.ingest.seed_edit import rgbd_scene as RS
            from litereality_agent.pipeline.scene_init.ingest.seed_edit import write as W
            path = (Path(RS.folder()) / W.PROPS_LIST_FILE) if RS.enabled() and RS.folder() else None
        except Exception:   # noqa: BLE001 - no T3 input = no stage-1 list
            path = None
    return Path(path) if path is not None and Path(path).is_file() else None


def props_built(scene_dir) -> dict:
    """{built id: its stage-1 list box (v1)} of the list props seed_edit added: the applied / already_applied "props:<v1>"
    seed_add lines of <scene>/scene_init/obj_stage/object_init/input/scene_data/<scene name>/seed_edit_log.jsonl ({} without
    the log). Reader: stage1_evidence."""
    p = (Path(scene_dir) / "scene_init" / "obj_stage" / "object_init" / "input" / "scene_data" / Path(scene_dir).name
         / "seed_edit_log.jsonl")
    out: dict = {}
    for line in (p.read_text(encoding="utf-8").splitlines() if p.is_file() else []):
        if not line.strip():
            continue
        e = json.loads(line)
        eid = str(e.get("edit_id") or "")
        if e.get("op") != "seed_add" or not eid.startswith("props:") or e.get("decision") not in ("applied", "already_applied"):
            continue
        for n in e.get("names") or []:
            out.setdefault(str(n), eid.partition(":")[2])
    return out


def _s1_tag_of_phrase(phrase: str) -> str | None:
    ph = str(phrase or "").lower()
    return next((t for t, ws in S1_KIND_WORDS.items() if any(w in ph for w in ws)), None)


def stage1_evidence(scene_dir, path=None, inventory: dict | None = None) -> dict | None:
    """S1_RULE. -> {"list", "qc_frames", "ids": {built id: {"v1", "tag", "instances", "frames": {frame: {"pts", "mask_px",
    "masks": [[mask png, [mask ids]]], "bbox", "inst"}}, "best"}}, "frames": {frame: {"things": [{name, kind, build_tag,
    ids}], "instances": {instance: {"tag", "box_tag", "ids"}}}}} | None."""
    p = stage1_list_path(path)
    if p is None:
        return None
    doc = json.loads(p.read_text())
    fr = doc.get("frame_refs") or {}
    if not fr.get("boxes"):
        return None
    cm = p.parent / "category_map.json"
    v1_of = {r["cutr"]: r["v1_name"] for r in (json.loads(cm.read_text()).get("rows") or []) if r.get("cutr")} \
        if cm.is_file() else {}
    if inventory is None:
        ip = Path(scene_dir) / "stages" / "inventory.json"
        inventory = json.loads(ip.read_text()) if ip.is_file() else {"items": []}
    built, tag = {}, {}
    for it in inventory.get("items") or []:
        if (it.get("keep") or {}).get("state") != "kept":
            continue
        tag[it["id"]] = str(it.get("build_tag") or "").lower()
        v1s = [v for v in dict.fromkeys(v1_of.get(b, b) for b in (it.get("evidence") or {}).get("source_boxes") or [])
               if v in fr["boxes"]]
        if v1s:
            built[it["id"]] = v1s
    # Without this, list props have no stage-1 frames: a
    # stage-1 list prop that seed_edit built (seed_edit/write.py seed_add candidate_id "props:<v1>") enters the inventory with
    # evidence.source_boxes [] (supervise/observe.inventory_from_run: no box-stage member); its own list box is <v1>, named
    # in the seed_edit log (edit_id "props:<v1>" -> names). Read here, the inventory file is unchanged.
    for oid, v1 in props_built(scene_dir).items():
        if oid in tag and oid not in built and v1 in fr["boxes"]:
            built[oid] = [v1]
    of_v1 = {v: i for i, vs in built.items() for v in vs}
    btag = {v: str((r or {}).get("build_tag") or "").lower() for v, r in (doc.get("boxes") or {}).items()}
    mdir, mfile = fr.get("mask_dir"), fr.get("mask_file") or {}
    ids = {}
    per: dict[int, dict] = {}
    for v, b in fr["boxes"].items():   # every instance with a mask in a frame (count rows), whatever box it belongs to
        ph = {int(x["id"]): x.get("phrase") or "" for x in b.get("instances") or []}
        for f, e in (b.get("frames") or {}).items():
            for k in e.get("inst_ids") or []:
                r = per.setdefault(int(f), {"things": [], "instances": {}})["instances"].setdefault(
                    int(k), {"tag": _s1_tag_of_phrase(ph.get(int(k))), "phrase": ph.get(int(k)), "box_tag": btag.get(v), "ids": []})
                if v in of_v1 and of_v1[v] not in r["ids"]:
                    r["ids"].append(of_v1[v])
    for i, vs in built.items():
        frames, inst = {}, []
        for v in vs:
            b = fr["boxes"][v]
            inst += [dict(x, v1=v) for x in b.get("instances") or []]
            for f, e in (b.get("frames") or {}).items():
                o = frames.setdefault(int(f), {"pts": 0, "mask_px": 0, "masks": [], "bbox": None, "inst": []})
                o["pts"] += int(e.get("pts") or 0)
                if e.get("mask_ids") and mdir and mfile.get(str(f)):
                    o["mask_px"] += int(e.get("mask_px") or 0)
                    o["masks"].append([str(Path(mdir) / mfile[str(f)]), [int(m) for m in e["mask_ids"]]])
                    o["inst"] += [int(k) for k in e.get("inst_ids") or [] if int(k) not in o["inst"]]
                    bb = e["bbox"]
                    o["bbox"] = list(bb) if o["bbox"] is None else [min(o["bbox"][0], bb[0]), min(o["bbox"][1], bb[1]),
                                                                    max(o["bbox"][2], bb[2]), max(o["bbox"][3], bb[3])]
        edge = float(fr.get("edge") or 0.01)   # = prep_inputs FRAME_REFS_EDGE: prefer a mask wholly inside the picture
        best = sorted(frames, key=lambda f: (-int(frames[f]["mask_px"] > 0), -int(bool(frames[f]["bbox"]) and min(
            frames[f]["bbox"][0], frames[f]["bbox"][1]) > edge and max(frames[f]["bbox"][2], frames[f]["bbox"][3]) < 1 - edge),
            -frames[f]["mask_px"], -frames[f]["pts"], f))
        ids[i] = {"v1": vs, "tag": tag.get(i, ""), "instances": inst, "frames": frames,
                  "best": best[:int(fr.get("best_n") or 2)]}
    for f, d in (doc.get("frames") or {}).items():
        per.setdefault(int(f), {"things": [], "instances": {}})["things"] = [
            {"name": t.get("name"), "kind": t.get("kind"), "build_tag": str(t.get("build_tag") or "").lower(),
             "ids": sorted({of_v1[v] for v in t.get("boxes") or [] if v in of_v1})} for t in d.get("things") or []]
    return {"rule": S1_RULE, "list": str(p), "qc_frames": [int(x) for x in doc.get("qc_frames") or []], "ids": ids,
            "frames": per,
            # the build tags a built id counts for: its own + its detector boxes' list tags (a merged sink + cabinet unit
            # counts as one sink and one storage)
            "tags": {i: sorted({t for t in [tag.get(i, "")] + [btag.get(v, "") for v in built.get(i, [])] if t})
                     for i in tag}}


def s1_masks(ev: dict | None, i: str, f: int) -> list:
    """[[mask png, [mask ids]]] of built id i in frame f from the stage-1 evidence ([] = none)."""
    return list((((ev or {}).get("ids") or {}).get(i) or {}).get("frames", {}).get(int(f), {}).get("masks") or [])
