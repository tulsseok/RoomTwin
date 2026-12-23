"""Entry of S3 (JSON request in, dict out): run(request, work_dir) -> dict.
ops: {"op": "test", "test": slide | drop | lift_host | drive | start_overlap | remove_support | rest, "scene_xml", "args"}
     {"op": "support_sweep", "scene_xml", "objects_json", "seconds"}
     {"op": "actions", "scene_xml", "actions": [...], "objects": [...]}      (playground actions 1-8, twin check.run)
     {"op": "kind_candidates", "label", "proposed"} / {"op": "choose_kind", "scores"}"""
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(name):
    root = str(_HERE.parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        return importlib.import_module(f"harness.skills.{_HERE.name}.{name}")
    except ImportError:
        spec = importlib.util.spec_from_file_location(f"_{_HERE.name}_{name}", _HERE / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def run(request: dict, work_dir: str) -> dict:
    api = _load("api")
    op, a = request["op"], request.get("args") or {}
    xml = request.get("scene_xml")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if op == "test":
        t = request["test"]
        if t == "slide":
            return api.slide(xml, a["body"], float(a.get("seconds", api.SLIDE_S)))
        if t == "drop":
            return api.fall_time(xml, a["body"])
        if t == "lift_host":
            return api.lift_host(xml, work / "lift_host", a["host_joint"], a["rider"], a.get("lift_m"))
        if t == "drive":
            r = api.drive(xml, work / "drive", [a["joint"]], workers=1)
            return {"test": "drive", "joint": a["joint"], "reached_rad": r["joints"][a["joint"]]["reached_rad"],
                    "detail": r["joints"][a["joint"]]}
        if t == "start_overlap":
            return api.start_overlap(xml)
        if t == "remove_support":
            return api.remove_support(xml, a["support"], a["rider"], float(a.get("seconds", 3.0)))
        if t == "rest":
            return api.rest(xml, float(a.get("seconds", 5.0)))
        raise ValueError(f"unknown test {t!r}")
    if op == "support_sweep":
        ss = _load("support_sweep")
        return ss.run(xml, request["objects_json"], work / "support_sweep", request.get("seconds"))
    if op == "actions":
        return api.run_actions(xml, work / "actions", tuple(request.get("actions") or ("1", "1t", "2", "3", "4", "7", "8")),
                               tuple(request.get("objects") or ()), int(request.get("workers", 2)))["summary"]
    if op == "kind_candidates":
        return api.kind_candidates(request["label"], request.get("proposed") or ())
    if op == "choose_kind":
        return api.choose_kind(request["scores"])
    raise ValueError(f"unknown op {op!r}")
