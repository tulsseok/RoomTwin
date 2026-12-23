#!/usr/bin/env python3
"""smoke_harness.py - run the REAL harness loop (P0..P5, report) with stand-in answers for the role agents (0 model calls).

Every line of harness code runs as in a real run; only agents.Agents._call (the one place that starts Codex) is replaced
by answers computed here from the call's own input: the planner keeps the N best-seen floor objects and leaves the rest
out, the builder writes one small table-like program per object, the reviewer files no fix. What it proves: each stage starts,
reads what the stage before wrote and writes what the next one reads. It proves NOTHING about quality.
usage: PYTHONPATH=<repo> <MuJoCo python> smoke_harness.py <run_dir> [--until p2] [--objects 3]"""
import json, os, re, sys, time
from pathlib import Path

RUN = sys.argv[1]
UNTIL = sys.argv[sys.argv.index("--until") + 1] if "--until" in sys.argv else None
N = int(sys.argv[sys.argv.index("--objects") + 1]) if "--objects" in sys.argv else 3
from harness.orchestrate import agents, loop   # noqa: E402

PROGRAM = '''# smoke stand-in program: a rounded top on four legs inside the measured box (not a model of the object)
def build(kit, obj):
    w, d, h = obj["size"]
    mat = kit.material("smoke_grey", (0.55, 0.5, 0.45))
    t = min(0.05, h / 3); leg = min(0.05, w / 4, d / 4)
    V, F = kit.rounded_box((w, d, t), min(0.01, t / 3))
    g = [kit.mesh("top", V, F, pos=(0, 0, h - t / 2), mat=mat, phys="engineered_wood")]
    if h > 2 * t:
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            V, F = kit.rounded_box((leg, leg, h - t), 0.004)
            g.append(kit.mesh(f"leg{i}", V, F, pos=(sx * (w / 2 - leg / 2), sy * (d / 2 - leg / 2), (h - t) / 2), mat=mat, phys="engineered_wood"))
    return kit.Part("smoke_table", kit.Body("frame", geoms=g), free=True)      # free body: P3 has something to settle
'''


def doc_of(text):
    s = text.split("# INPUT OF THIS CALL\n", 1)[1]
    return json.JSONDecoder().raw_decode(s[s.index("{"):])[0]


def answer(role, tag, text):
    if role == "planner" and tag == "p1_plan":
        d = doc_of(text)
        cand = [o for o in d["objects"] if o["size_wdh_m"] and min(o["size_wdh_m"]) > 0.1 and max(o["size_wdh_m"]) < 2.5]
        cand.sort(key=lambda o: -o["n_frames"])
        keep = [o["id"] for o in cand[:N]] or [o["id"] for o in d["objects"][:N]]
        return {"mem_used": "none apply", "units": {"smoke unit": keep},
                "left_out": {o["id"]: "smoke test: not in the kept objects" for o in d["objects"] if o["id"] not in keep}, "measure_requests": [],
                "add_answers": {p["cluster"]: {"answer": "refuse", "why": "smoke test stand-in answer, no photo was read"} for p in d["add_proposals"]}, "memory": ["smoke stand-in plan"]}
    if role == "planner":
        return {"mem_used": "none apply", "fixes": [], "good_enough": [], "memory": []}
    if role in ("group_builder", "builder"):
        if re.search(r"_look\d+$", tag):
            return {"verdict": "keep", "what_differs": "smoke stand-in", "objects": {}, "why": "", "memory": ""}
        ids = doc_of(text)["objects_to_write"]
        return {"mem_used": "none apply", "program_source": PROGRAM, "why": "smoke stand-in",
                "objects": {i: {"result": "program", "turn_deg": 0, "frames": [], "why": "smoke stand-in"} for i in ids}}
    if role == "physics_tester":
        return {"mem_used": "none apply", "readings": [], "memory": []}
    if role == "material_reader":
        keys = re.findall(r"^- group (\S+) \(", text, re.M)
        voc = text.split('or "none"):\n', 1)[1].split("\n", 1)[0].split(", ")
        pick = next((v for v in voc if "plaster" in v), voc[0] if voc[0] else "none")
        return {"groups": {k: {"set": pick, "class": "smoke stand-in", "why": "smoke stand-in", "wall_colour": {"name": "grey", "srgb": [180, 180, 178]}, "occluders": []} for k in keys}}
    raise RuntimeError(f"no stand-in answer for {role}/{tag}")


def _call(self, role, text, images, rdir, prefix, cwd=None, sandbox="read-only", timeout=None):
    (rdir / f"{prefix}prompt.txt").write_text(text)
    miss = [p for p in images if not Path(p).is_file()]          # the pictures the agent would have got must exist
    if miss:
        raise RuntimeError(f"{role}/{rdir.name}: images missing {miss}")
    rec = {"mock": True, "seconds": 0.0, "usage": None, "model": "smoke stand-in"}
    self._count(role, rec)
    print(time.strftime("%H:%M:%S"), f"  [stand-in answer] {role}/{rdir.name} ({len(images)} images)", flush=True)
    return answer(role, rdir.name, text), rec


def main():
    agents.Agents._call = _call
    from harness.skills.s11_light_colour import pbr
    pbr.N_FR = int(os.environ.get("SMOKE_PBR_FRAMES", "4"))       # photo frames tried per wall / floor (16 in a real run): speed only
    r = loop.AgentRun(RUN)
    r.ag.mock = r.ag.mock or str(Path(RUN) / "no_mock_files")    # P3 behaviour / structure then use their own scripted stand-ins
    return 0 if r.go(UNTIL) else 3


if __name__ == "__main__":                                       # P3 starts spawn workers that import this file again
    sys.exit(main())
