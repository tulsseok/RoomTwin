"""S14 worker - runs with the pipeline python and src/ (and the TRELLIS.2 clone) on PYTHONPATH. Wraps, never rewrites:
  reference  object_references.make_weighted_input_sheet + build_prompt, image_gen.generate_reference + normalize_reference
  trellis    models/trellis/service.LocalTrellisService.reconstruct_many (one process, one model load for the batch)
Usage: python worker.py <request.json>   (request = {"op": ..., ...}); writes <request>.result.json. Secrets are never printed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def reference(q):
    from litereality_agent.pipeline.scene_init.ingest.references import image_gen, object_references as R
    out = Path(q["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    scored = [{"image": p} for p in q["crops"]]
    sheet, raw, norm = out / "input_sheet.jpg", out / "reference_raw.png", out / "reference_1024.png"
    R.make_weighted_input_sheet(scored, sheet)
    prompt = R.build_prompt(q["object"], q["category"], {}, len(scored))
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    t0 = time.time()
    meta = image_gen.generate_reference(sheet, prompt, raw, model=q.get("model"), force=True, response_dir=out / "_responses")
    image_gen.normalize_reference(raw, norm)
    return {"reference": str(norm), "sheet": str(sheet), "seconds": round(time.time() - t0, 1),
            "image_meta": {k: v for k, v in (meta or {}).items() if k in ("model", "cost_usd", "usage", "quality", "attempts")}}


def trellis(q):
    from litereality_agent.models.trellis.service import LocalTrellisService
    svc = LocalTrellisService()
    res = svc.reconstruct_many(dict(q["items"]), out_dir=q["out_dir"])
    return {"glbs": {k: v for k, v in res.items() if Path(v).is_file()}, "missing": [k for k, v in res.items() if not Path(v).is_file()],
            "report": svc.last_report}


def main():
    req = Path(sys.argv[1])
    q = json.loads(req.read_text())
    try:
        res = {"ok": True, **{"reference": reference, "trellis": trellis}[q["op"]](q)}
    except Exception as e:  # noqa: BLE001 - the caller reports it per object
        res = {"ok": False, "error": repr(e)[:800]}
    req.with_suffix(".result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
