"""One closed question per absorption candidate pair, and the backend of the closed questions (ask), used by s14_ask_vlm.py.
Question per pair (s14_evidence batches C): "same_object" / "separate_object" / "unknown" + one-line reason.
The prompt names no object class and no reference label (boxes are only 'box A RED' / 'box B CYAN')."""
import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

MODEL, EFFORT = "claude-opus-5-5", "high"
# Backend of ask(): the pipeline's one Codex call owner seed_edit/codex_call.py, loaded by path (stdlib only): provider("seed_ask") =
# LR_SEED_ASK_PROVIDER > LR_AGENT_PROVIDER > claude (= claude_agent_sdk with MODEL / EFFORT above).
# codex: model / effort = LR_CODEX_MODEL / LR_CODEX_EFFORT (group "default"); the prompt text is unchanged, the images named in
# it ('image=<path>') are attached in prompt order.
# This repo's src goes first on sys.path: codex_call reads the telemetry module of the pipeline package, and the python
# environment could otherwise resolve that package to another install.
SRC = Path(__file__).resolve().parents[4] / "src"
CODEX_CALL = SRC / "litereality_agent/pipeline/scene_init/ingest/seed_edit/codex_call.py"


def _load_codex_call():
    import importlib.util
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    spec = importlib.util.spec_from_file_location("t3chain_codex_call", CODEX_CALL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CC = _load_codex_call()
BACKEND = CC.provider("seed_ask")
if BACKEND == "codex":
    MODEL, EFFORT = CC.model_effort("default")
    if not MODEL:
        raise SystemExit("LR_SEED_ASK_PROVIDER=codex needs LR_CODEX_MODEL (the model is named, never the Codex default)")
ANS = ("same_object", "separate_object", "unknown")
KEYS = ["id", "answer", "reason"]
PROMPT = """You check pairs of 3D boxes found by an automatic object detector in a scan of a real indoor room.
In every pair, box A (RED outline) is the smaller box and box B (CYAN outline) the larger one, and most of box A's
volume lies inside box B. An automatic rule would therefore delete box A as a duplicate part of box B. Decide from the
photos whether deleting box A is right.

For each pair, Read its evidence image. It has 1-2 real photo crops from the scan: view 1 shows both boxes, view 2 is a
closer look at box A (from another viewpoint when one exists). The outlines are projections of the detected 3D boxes;
detected boxes are approximate and can be offset, too large or too small by tens of cm. The pair line below gives the box
sizes (W x D x H in metres, H vertical) and the share of box A's volume inside box B.

Answer each pair with exactly one of:
- "same_object": what box A outlines is a part of the same single physical object that box B mainly outlines (for
  example one of its doors, drawers, shelves, cushions, its seat, back, top or lower part), or box A outlines no
  separate thing at all. Deleting box A loses no object.
- "separate_object": box A mainly outlines a physical object different from the main object of box B (the largest
  object box B outlines) - for example something that rests on it, is stored in it, hangs from it, is mounted above or
  below it, or stands in front of or beside it - even if box B's outline also encloses it. Deleting box A would lose
  that object.
- "unknown": the photos do not let you decide (box A's region is hidden, blurred, out of view or too small to see).
Judge only from the photos and the sizes. Do not guess when the photos are unclear: answer "unknown".
"reason": one line saying what box A and box B outline in the photo.

Pairs (keep this order):
{items}

First Read every image, then answer. Return ONLY a JSON array (no prose, no code fence) with one object per pair above,
in the same order, with exactly these keys: {keys}. "id" must be the given id.
Read-only review: do not edit files or call another model."""


def item_lines(pairs, ids):
    by = {p["id"]: p for p in pairs}
    out = []
    for i, pid in enumerate(ids, 1):
        p = by[pid]
        a, b = p["size_s"], p["size_L"]
        out.append("%d. id=%s  image=%s  box A %.2f x %.2f x %.2f m, box B %.2f x %.2f x %.2f m, %d%% of box A inside box B"
                   % (i, pid, p["image"], *a, *b, round(100 * p["ratio"])))
    return "\n".join(out)


def validate(arr, ids):
    if not isinstance(arr, list) or len(arr) != len(ids):
        return "not a list of %d" % len(ids)
    for a, pid in zip(arr, ids):
        if not isinstance(a, dict) or set(a) != set(KEYS):
            return "keys %s" % (sorted(a) if isinstance(a, dict) else type(a))
        if a["id"] != pid:
            return "id order %s != %s" % (a["id"], pid)
        if a["answer"] not in ANS or not isinstance(a["reason"], str):
            return "answer/reason for %s" % pid
    return None


def ask_codex(prompt, cwd, n_img):
    """One Codex call (codex_call.run, read-only, timeout 900 s = the hang guard of the callers) -> an object with the
    ResultMessage attributes the callers read (result, is_error, num_turns, total_cost_usd, usage, model_usage)."""
    imgs = re.findall(r"  image=(\S+)  ", prompt)
    if len(imgs) != n_img:
        raise ValueError("prompt names %d images, expected %d" % (len(imgs), n_img))
    rec = CC.run(prompt, imgs, role="t3_keep_delete", group="default", cwd=cwd, timeout=900)
    return SimpleNamespace(result=rec["text"], is_error=False, num_turns=None, total_cost_usd=None, usage=rec["usage"],
                           model_usage={rec["model"]: rec["usage"]})


async def ask(prompt, cwd, n_img):
    if BACKEND == "codex":
        return await asyncio.to_thread(ask_codex, prompt, cwd, n_img)
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
    opts = ClaudeAgentOptions(model=MODEL, effort=EFFORT, tools=["Read"], allowed_tools=["Read"], cwd=cwd,
                              setting_sources=[], permission_mode="default", max_turns=n_img + 4,
                              max_buffer_size=16 * 1024 * 1024)   # the 1 MB default overflows with several images
    res = None
    async for m in query(prompt=prompt, options=opts):
        if isinstance(m, ResultMessage):
            res = m
    return res
