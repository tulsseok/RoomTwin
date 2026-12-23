"""Entry of S12 (JSON request in, dict out): run(request, work_dir) -> dict.
op: {"op": "compare", "objects": [{"id", "label"}], "frames": [{"frame", "photo", "render", "masks": {id: png}}],
     "factors": [...]} -> {"flags": [{"object", "factor"}]}   (code layer only: 0 model calls; see SKILL.md)"""
import importlib.util
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _api():
    spec = importlib.util.spec_from_file_location(f"_{_HERE.name}_api", _HERE / "api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(request: dict, work_dir: str) -> dict:
    api = _api()
    if request["op"] != "compare":
        raise ValueError(f"unknown op {request['op']!r}")
    res = api.compare(request["objects"], request["frames"], tuple(request.get("factors") or api.FACTORS))
    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "s12_rows.json").write_text(json.dumps(res, indent=1, default=str))
    return {"flags": res["flags"], "not_checked": res["not_checked"], "mode": res["mode"], "rows_json": str(out / "s12_rows.json")}
