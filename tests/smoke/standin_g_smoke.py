"""standin_g_smoke.py - stand-in answers for stage-1 step g on ANY scene (0 calls). Started by stage1/run/launch_stage1.sh
(STANDIN_G); no recorded answers are needed: a box gets a name from its SIZE only (chair- / table- / cabinet-sized),
every other question = "unknown" / "cannot_tell" (the chain's own fallback). Proves the hand-over, not the naming.
usage: standin_g_smoke.py <code tree> <python> <prep_inputs.py> run ... --seed-calls <any dir (not read)>"""
import json, re, sys
from pathlib import Path
code, argv = sys.argv[1], sys.argv[2:]
sys.path.insert(0, f"{code}/stage1/rgbd_scene")
import prep_inputs as PI                                                                 # noqa: E402
from litereality_agent.pipeline.scene_init.ingest.seed_edit import ask as A              # noqa: E402
assert Path(A.__file__).resolve().is_relative_to(Path(code).resolve()), A.__file__
assert Path(PI.__file__).resolve().is_relative_to(Path(code).resolve()), PI.__file__
N = {}


def tag(w, d, h, z):
    big, small = max(w, d), min(w, d)
    if 0.35 <= small and big <= 1.0 and 0.3 <= h <= 1.3 and z < 0.6: return "Chair", "chair", "furniture"
    if big >= 0.9 and small >= 0.35 and h <= 1.0 and z < 0.8: return "Table", "table", "furniture"
    if small >= 0.3 and h > 0.5 and z < 0.5: return "Storage", "cabinet", "furniture"
    return "object", "box", "clutter"


def answer(name, prompt):
    boxes = re.findall(r"^#(\d+): ([\d.]+) x ([\d.]+) x ([\d.]+) m, bottom (-?[\d.]+) m", prompt, re.M)
    rows = {k: tag(*map(float, v)) for k, *v in boxes}
    if name.startswith("list_"):
        return {"things": [{"name": f"smoke {kd} {k}", "kind": kd, "build_tag": t, "sim_role": r, "location": "in_room", "boxes": [int(k)]} for k, (t, kd, r) in rows.items()],
                "no_object": [], "cannot_tell": []}
    if name.startswith("look_"):
        return {"items": {k: {"outcome": "thing", "name": f"smoke {kd} {k}", "kind": kd, "build_tag": t, "sim_role": r, "location": "in_room"} for k, (t, kd, r) in rows.items()}}
    if name.startswith("crosscheck_"):
        return {"items": {k: {"pick": "cannot_tell", "why": "smoke stand-in"} for k in re.findall(r"^#(\d+): ", prompt, re.M)}}
    return {"items": {}}


def standin(image_paths, prompt, call_dir, role="seed_ask", group="default"):
    call_dir = Path(call_dir); first = call_dir.parent / "parsed.json"
    miss = [str(p) for p in image_paths if not Path(p).is_file()]
    if miss: raise RuntimeError(f"images of {call_dir.name} missing: {miss}")
    d = json.loads(first.read_text())["parsed"] if call_dir.name == "second" and first.is_file() else answer(call_dir.name, prompt)
    N[call_dir.name.split("_")[0]] = N.get(call_dir.name.split("_")[0], 0) + 1
    text = json.dumps(d); (call_dir / "reply.txt").write_text(text)
    return {"text": text, "model": "standin", "effort": None, "backend": "smoke_standin"}


def refuse(*a, **k): raise RuntimeError("STAND-IN REFUSED: claude_vision")


A.provider = lambda: "codex"; A.codex_vision = standin; A.claude_vision = refuse
argv = argv[argv.index("run"):]
rc = PI.main(argv)
print("stand-in answers per question:", json.dumps(N)); sys.exit(rc or 0)
