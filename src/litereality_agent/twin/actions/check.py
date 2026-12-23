"""Check runner of the playground actions (0 model calls).

    MUJOCO_GL=egl <mujoco4 python> -m litereality_agent.twin.actions.check --scene <dir>/scene.xml --out <dir>
        [--actions 1,1t,2,3,4,5,6,7,8] [--objects a,b] [--workers 4] [--no-frames] [--drape-s 5] [--inverse]

Plan (no scene names; every count comes from the model):
  1   open_joints "each" on every limited hinge / slide (rider rule = owner rule on the delivered contacts)
  1t  open_joints "together" per object with >= 2 limited joints (riders = band rule)
  2   lift_with_riders on every joint that has band riders
  3   shake on every limited joint (impulse + owner drive)
  4   settle every free body 5 s
  5/6 push / lift the objects named by --objects (none by default: they are the agent's choices)
  7   drape: settle check of every dim-2 flex already in the scene (5 s); the rectangle cloth drape + fit (drape_rect) is an
      interface only (see playground.py)
  8   press every dim-3 flex
Writes <out>/actions.jsonl (core.ActionLog), <out>/frames/*.png, <out>/summary.json; the scene is used through a work
copy <out>/work (core.work_copy), so nothing is written next to the source.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import playground as pg
from .core import ActionLog, Frames, Scene, sha256, work_copy


def run(scene, out, actions=("1", "1t", "2", "3", "4", "7", "8"), objects=(), workers=4, frames=True,
        drape_s=pg.SETTLE_ACTION_S, inverse=False, log_fn=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src_sha = sha256(scene)
    xml = work_copy(scene, out / "work")
    sc = Scene(xml)
    log = ActionLog(out, scene)
    fr = Frames(out / "frames", enabled=frames)
    summ = {"scene": str(scene), "scene_sha256": src_sha, "actions": list(actions), "degree": sc.degree,
            "counts": {"nbody": int(sc.m.nbody), "ngeom": int(sc.m.ngeom), "limited_joints": len(sc.limited_joints()),
                       "free_bodies": len(sc.free), "nflex": int(sc.m.nflex)}, "per_action": {}}
    t_all = time.time()
    lj = sc.limited_joints()

    def done(key, t, extra):
        summ["per_action"][key] = {"seconds": round(time.time() - t, 1), **extra}
        log_fn(f"[{time.strftime('%H:%M:%S')}] action {key}: {json.dumps(extra)[:400]}")

    if "1" in actions:
        t = time.time()
        rows = pg.open_joints(sc, lj, "each", log, fr if frames else None, riders="delivered")
        band = pg.band_riders(sc)
        hits = [r for r in rows if r["after"]["hits"]]
        rider_hits = [r["target"][0] for r in hits
                      if r["after"]["hits_object"] in {sc.bname(b) for b in band.get(sc.joint(r["target"][0]), ())}]
        done("1", t, {"joints_swept": len(rows), "joints_hitting": len(hits), "hits_on_band_riders": rider_hits})
    if "1t" in actions:
        t = time.time()
        objs = {}
        for j in lj:
            objs.setdefault(sc.object_of(int(sc.m.jnt_bodyid[j])), []).append(j)
        rows = []
        for o, js in sorted(objs.items()):
            if len(js) >= 2:
                rows += pg.open_joints(sc, js, "together", log, fr if frames else None, riders="band")
        done("1t", t, {"objects": len(rows), "objects_with_part_vs_part": sum(bool(r["after"]["part_vs_part"]) for r in rows),
                       "objects_hitting_others": sum(r["after"]["hits"] for r in rows)})
    if "2" in actions:
        t = time.time()
        band = pg.band_riders(sc)
        rows = [pg.lift_with_riders(sc, j, log, fr if frames else None) for j in sorted(band)]
        done("2", t, {"joints_with_riders": len(rows),
                      "riders": {r["target"]: r["before"]["riders"] for r in rows},
                      "pushed_or_lost": {r["target"]: [k for k, v in r["after"]["riders"].items() if not v["rides"]] for r in rows}})
    if "3" in actions:
        t = time.time()
        rows = pg.shake(sc, lj, log, fr if frames else None, workers=workers)
        done("3", t, {"joints": len(rows), "diverges": [r["target"] for r in rows if r["after"]["class"]["diverges"]],
                      "leaves_range": sum(r["after"]["class"]["leaves_range"] for r in rows),
                      "energy_not_decaying": sum(not r["after"]["class"]["energy_decays"] for r in rows)})
    if "4" in actions:
        t = time.time()
        rows = pg.settle(sc, None, pg.SETTLE_ACTION_S, log, fr if frames else None)
        st = {}
        for r in rows:
            st[r["verdict"]] = st.get(r["verdict"], 0) + 1
        done("4", t, {"free_objects": len(rows), "states": st})
    for o in objects:
        if "5" in actions:
            t = time.time()
            r = pg.push(sc, o, log=log, frames=fr if frames else None)
            done(f"5:{o}", t, {"after": r["after"], "verdict": r["verdict"]})
        if "6" in actions:
            t = time.time()
            r = pg.lift(sc, o, log=log, frames=fr if frames else None)
            done(f"6:{o}", t, {"after": r["after"], "verdict": r["verdict"]})
    flex = [(sc.mj.mj_id2name(sc.m, sc.mj.mjtObj.mjOBJ_FLEX, i) or f"flex{i}", int(sc.m.flex_dim[i])) for i in range(sc.m.nflex)]
    if "7" in actions:
        for f, dim in flex:
            if dim == 2:
                t = time.time()
                r = pg.drape(sc, f, None, drape_s, inverse, log, fr if frames else None)
                done(f"7:{f}", t, {"verdict": r["verdict"], "moving_last_0p25s_m": r["before"]["moving_last_0p25s_m"],
                                   "after_moving": (r["after"] or {}).get("moving_last_0p25s_m")})
    if "8" in actions:
        for f, dim in flex:
            if dim == 3:
                t = time.time()
                r = pg.press(sc, f, log=log, frames=fr if frames else None)
                done(f"8:{f}", t, {"after": r["after"]})
    fr.close()
    summ["rows"] = log.n
    summ["seconds"] = round(time.time() - t_all, 1)
    summ["source_sha256_after"] = sha256(scene)
    summ["source_unchanged"] = summ["source_sha256_after"] == src_sha
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--actions", default="1,1t,2,3,4,7,8")
    ap.add_argument("--objects", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-frames", action="store_true")
    ap.add_argument("--drape-s", type=float, default=pg.SETTLE_ACTION_S)
    ap.add_argument("--inverse", action="store_true", help="vertex inverse rest on dim-2 flexes too (default: volumes only)")
    a = ap.parse_args(argv)
    s = run(a.scene, a.out, tuple(x for x in a.actions.split(",") if x), tuple(x for x in a.objects.split(",") if x),
            a.workers, not a.no_frames, a.drape_s, a.inverse)
    print(json.dumps({k: s[k] for k in ("rows", "seconds", "source_unchanged")}))
    return 0 if s["source_unchanged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
