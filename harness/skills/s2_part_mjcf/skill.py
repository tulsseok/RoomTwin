"""Entry of S2 (JSON request in, dict out): run(request, work_dir) -> dict.
ops: {"op": "author", "object": {"id", "label": "cabinet", "kind": "hinged" | "drawers", "size", "n_doors",
         "n_drawers", "doors": [{"width_m"}], "drawers": [{"travel_m"}]}} -> {"mjcf" (text), "root_body", "joints"}
     {"op": "check", "scene_xml"} -> compile + joint sweep;  {"op": "parts"} -> the closed part list"""
import importlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _api():
    root = str(_HERE.parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module(f"harness.skills.{_HERE.name}.api")


def run(request: dict, work_dir: str) -> dict:
    api = _api()
    op = request["op"]
    if op == "author":
        obj = request["object"]
        frag = api.author_cabinet(obj)
        out = Path(work_dir) / f"author_{obj['id']}"
        w = api.scene_of([frag], out, name=f"s2_{obj['id']}")
        text = Path(w["scene"]).read_text()
        joints = [j.get("name") for j in ET.fromstring(text).iter("joint") if j.get("type") in ("hinge", "slide")]
        return {"mjcf": text, "root_body": obj["id"], "joints": joints, "scene_xml": w["scene"], "fragment": frag}
    if op == "check":
        return dict(api.compile_check(request["scene_xml"]), sweep=api.joint_sweep(request["scene_xml"]))
    if op == "parts":
        return {"parts": api.part_names()}
    raise ValueError(f"unknown op {op!r}")
