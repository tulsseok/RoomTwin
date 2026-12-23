"""harness/orchestrate/walk.py - the walk through the built room: the same way a person would walk through it.

sheets(...)    renders the newest built version at the IN-LOOP walk frames (views.loop_walk, disjoint from the 30
               judge frames, so the loop never sees what it is scored on) and makes photo | render pair sheets. It starts
               tools/visual_judge.py with --skip-codex: frames + Cycles renders + pair sheets only, 0 model
               calls, no judgement, no judge prompt. The role agents look at these sheets.
The whole-room judge on the 30 frames is NOT called from here: it runs once after the run ends (launcher post step).
The tool sits outside harness/; it reads the run dir and writes only --out.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "visual_judge.py"


def _run(py, args, log_path):
    t0 = time.time()
    with open(log_path, "a") as f:
        f.write("$ " + " ".join(args) + "\n")
        f.flush()
        env = dict(os.environ, HARNESS_PY=os.environ.get("HARNESS_PY") or sys.executable)     # this process runs in the MuJoCo python
        r = subprocess.run([str(py), str(TOOL)] + args, stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"visual_judge.py exit {r.returncode}: see {log_path}")
    return round(time.time() - t0, 1)


def sheets(py, run_dir, scan, loop_walk, out, name, judge_set, width=960, height=720):
    """The in-loop walk: renders + photo | render pair sheets at the loop_walk anchors
    (views.loop_walk: never a judge frame; checked again on the tool's frames.json). 0 calls.
    -> {"pairs": {g: path}, "groups": [{g, frames}], "wall_s"}; resumable (existing renders are kept by the tool)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    anchors = ",".join(str(int(g["anchor"])) for g in loop_walk["groups"])
    wall = _run(py, ["--room", str(run_dir), "--scan", str(scan), "--frames", anchors, "--offset", str(int(loop_walk["offset"])), "--out", str(out),
                     "--name", name, "--width", str(width), "--height", str(height), "--skip-codex"], out / "walk.log")
    fj = json.loads((out / "frames.json").read_text())
    bad = sorted({int(f) for f in fj["frames"]} & set(judge_set))
    if bad:
        raise RuntimeError(f"in-loop walk frames {bad} are judge frames")
    pairs = {int(g["g"]): str(out / "pairs" / f"pair_g{int(g['g']):02d}.png") for g in fj["groups"]}
    return {"pairs": pairs, "groups": [{"g": int(g["g"]), "frames": [int(f) for f in g["frames"]]} for g in fj["groups"]], "wall_s": wall,
            "room_job": fj.get("room")}
