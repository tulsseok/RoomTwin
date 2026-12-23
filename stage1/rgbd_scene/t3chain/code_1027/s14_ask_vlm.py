"""Step c5b: closed VLM questions on the s14_evidence items instead of deleting rules. Backend = s11_ask_vlm.ask
(Codex by the settings keys; model / effort named there).
  (a) WALL   batches A<k>: "object" / "structure" / "unknown"        -> structure = delete the box
  (b) DROP   batches B<k>: "present" / "absent" / "unknown"          -> present = restore the deleted box
  (c) ABSORB batches C<k>: s11 prompt ("same_object" / "separate_object" / "unknown") -> same = delete A
  unknown = keep the current state (neither delete nor restore).
Prompts name no object class of the box and no reference label; the structure-mask share (s14_evidence) is given as a
hint with its limits.
Failure policy: a failed call (exception, is_error, parse/validation error) is retried once; a second failure
stops the script. Hard cap = one call per batch + at most one retry each.
usage: <py> -I s14_ask_vlm.py <evidence_dir> <out_dir> [--only A1,C2]
writes <out_dir>/<batch>.prompt.txt, .raw[_retry].txt, .meta[_retry].json, answers.json (merged), calls.log"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s11_ask_vlm as A11  # noqa: E402  (ask, PROMPT, item_lines, KEYS)

MAX_CALLS = 10
ANS = {"A": ("object", "structure", "unknown"), "B": ("present", "absent", "unknown"), "C": A11.ANS}
KEYS = A11.KEYS
COMMON = """For each box, Read its evidence image. It has 1-2 real photo crops from the scan (two viewpoints when another
one exists); the RED outline is the projection of the detected 3D box. Detected boxes are approximate and can be offset,
too large or too small by tens of cm. The line below gives the box size (W x D x H in metres, H vertical) and one hint
number: the structure-mask share = the share of the box's visible depth pixels that an automatic photo segmenter
labelled "glass partition" or "glass door". That segmenter has no wall, window, solid door or wall-panel class, so a low
share does NOT mean the box is not structure; "n/a" = too few visible pixels. Use it only as a hint; the photos decide."""
TAIL = """Do not guess when the photos are unclear: answer "unknown".
"reason": one line saying what the box outlines in the photo.

Boxes (keep this order):
{items}

First Read every image, then answer. Return ONLY a JSON array (no prose, no code fence) with one object per box above,
in the same order, with exactly these keys: {keys}. "id" must be the given id.
Read-only review: do not edit files or call another model."""
PROMPT_A = """You check 3D boxes found by an automatic object detector in a scan of a real indoor room. Each box here lies
near a wall of the room. Decide from the photos whether the box mainly outlines a real object or a part of the building.

""" + COMMON + """

Answer each box with exactly one of:
- "object": the box mainly outlines a real physical object that is not part of the building: furniture, appliance,
  equipment, screen or TV, whiteboard or board, radiator, picture, shelf, cabinet, plant, etc. Objects mounted on a wall
  or standing against a wall count as objects.
- "structure": the box mainly outlines a part of the building or nothing: wall, wall panel or cladding, window or window
  frame, glass wall or glass partition, door or door frame, blind or curtain, column, floor, ceiling, or empty space /
  the view through a window.
- "unknown": the photos do not let you decide (the box region is hidden, blurred, out of view or too small to see).
""" + TAIL
PROMPT_B = """You check 3D boxes found by an automatic object detector in a scan of a real indoor room. Decide from the
photos whether a real object is at the place each box outlines.

""" + COMMON + """

Answer each box with exactly one of:
- "present": a real physical object that is not part of the building (furniture, appliance, equipment, screen or TV,
  board, radiator, shelf, cabinet, etc., including objects mounted on a wall) fills a large part of the box region, so
  the box mainly outlines that object.
- "absent": the box region shows only parts of the building (wall, wall panel, window, glass wall or partition, door,
  blind or curtain, floor, ceiling, column) or empty space, or no single object fills a large part of it.
- "unknown": the photos do not let you decide (the box region is hidden, blurred, out of view or too small to see).
""" + TAIL


def item_lines_1(items, ids):
    by = {p["id"]: p for p in items}
    out = []
    for i, pid in enumerate(ids, 1):
        p = by[pid]
        m = p["mask"]
        ms = "n/a" if m["struct_share"] is None else "%d%% of %d visible depth pixels" % (
            round(100 * m["struct_share"]), m["n_in"])
        out.append("%d. id=%s  image=%s  box %.2f x %.2f x %.2f m, structure-mask share %s"
                   % (i, pid, p["image"], *p["size"], ms))
    return "\n".join(out)


def validate(arr, ids, ans):
    """s11_ask_vlm.validate with the answer set as an argument."""
    if not isinstance(arr, list) or len(arr) != len(ids):
        return "not a list of %d" % len(ids)
    for a, pid in zip(arr, ids):
        if not isinstance(a, dict) or set(a) != set(KEYS):
            return "keys %s" % (sorted(a) if isinstance(a, dict) else type(a))
        if a["id"] != pid:
            return "id order %s != %s" % (a["id"], pid)
        if a["answer"] not in ans or not isinstance(a["reason"], str):
            return "answer/reason for %s" % pid
    return None


def main():
    ev, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    if os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ERROR ANTHROPIC_API_KEY is set; this must use the subscription only")
    idx = json.load(open(os.path.join(ev, "evidence_index.json")))
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(idx["batches"])
    os.makedirs(out, exist_ok=True)
    allp, logp = os.path.join(out, "answers.json"), os.path.join(out, "calls.log")
    answers = json.load(open(allp)) if os.path.exists(allp) else {}
    calls = sum(1 for _ in open(logp)) if os.path.exists(logp) else 0
    # cap = the declared budget (one call per batch + at most 1 retry each) over ALL batches of this evidence index,
    # counted over calls.log so a resume cannot exceed it.
    cap = max(MAX_CALLS, 2 * len(idx["batches"]))
    for b in only:
        ids, kind = idx["batches"][b], b[0]
        if kind == "C":
            prompt = A11.PROMPT.format(items=A11.item_lines(idx["items"], ids), keys=", ".join(KEYS))
        else:
            prompt = (PROMPT_A if kind == "A" else PROMPT_B).format(items=item_lines_1(idx["items"], ids),
                                                                     keys=", ".join(KEYS))
        open(os.path.join(out, b + ".prompt.txt"), "w").write(prompt)
        # call / retry loop (answer set per kind)
        for attempt in (1, 2):
            if calls >= cap:
                raise SystemExit("ERROR call cap %d reached before %s attempt %d — stopped" % (cap, b, attempt))
            t0 = time.time()
            calls += 1
            err, res, txt = None, None, ""
            try:
                res = asyncio.run(asyncio.wait_for(A11.ask(prompt, ev, len(ids)), timeout=900))
                txt = (res.result or "") if res else ""
            except asyncio.TimeoutError:
                err = "no answer within 900 s (hang)"
            except Exception as e:  # noqa: BLE001 — reported, then one retry
                err = "exception %s: %s" % (type(e).__name__, e)
            sfx = "" if attempt == 1 else "_retry"
            open(os.path.join(out, "%s.raw%s.txt" % (b, sfx)), "w").write(txt)
            meta = dict(batch=b, attempt=attempt, seconds=round(time.time() - t0, 1), model=A11.MODEL,
                        effort=A11.EFFORT, is_error=getattr(res, "is_error", None),
                        num_turns=getattr(res, "num_turns", None), cost_usd=getattr(res, "total_cost_usd", None),
                        usage=getattr(res, "usage", None),
                        model_usage_keys=list((getattr(res, "model_usage", None) or {}).keys()), error=err)
            json.dump(meta, open(os.path.join(out, "%s.meta%s.json" % (b, sfx)), "w"), indent=1, default=str)
            arr = None
            if err is None and meta["is_error"]:
                err = "is_error true"
            if err is None:
                s = txt.strip()
                if s.startswith("```"):
                    s = s.strip("`")
                    s = s[s.index("\n") + 1:] if "\n" in s else s
                try:
                    arr = json.loads(s[s.index("["): s.rindex("]") + 1])
                    err = validate(arr, ids, ANS[kind])
                except Exception as e:  # noqa: BLE001 — reported, then one retry
                    err = "parse: %s" % e
            line = "%s attempt %d %.0fs turns %s cost %s models %s -> %s" % (
                b, attempt, meta["seconds"], meta["num_turns"], meta["cost_usd"], meta["model_usage_keys"], err or "OK")
            print(line, flush=True)
            open(logp, "a").write(line + "\n")
            if err is None:
                for a in arr:
                    answers[a["id"]] = dict(a, _batch=b, _attempt=attempt)
                json.dump(answers, open(allp, "w"), indent=1)
                break
        else:
            raise SystemExit("ERROR %s: no valid answer after 2 attempts (raw files kept) — stopped" % b)
    print("CALLS", calls, "answers", len(answers))


if __name__ == "__main__":
    main()
