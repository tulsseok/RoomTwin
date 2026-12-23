"""Entry of S1 (JSON request in, dict out): run(request, work_dir) -> dict.
ops: {"op": "box_from_points", "points_npz" (key pts), "floor_z"} -> {"size", "yaw_deg", "center"}
     {"op": "measure_room", "pack_dir", "cameras_json", "room_frame_json"} -> {"objects": [{"id", "center", "size",
         "yaw_deg", "estimated", "links": [{"frame", "flag"}]}], "proposals": [{"id", "center", "size", "yaw_deg"}]
         (add proposals of the residual check; [] without cameras), "relations": the candidate rows}
     {"op": "relations", "pack_dir"} -> the relation mapping log"""
import importlib
import importlib.util
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _api():
    root = str(_HERE.parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module(f"harness.skills.{_HERE.name}.api")


def run(request: dict, work_dir: str) -> dict:
    api = _api()
    import numpy as np
    op = request["op"]
    if op == "box_from_points":
        with np.load(request["points_npz"]) as z:
            pts = z["pts"]
        return api.box_from_points(pts, request.get("floor_z"))
    if op == "measure_room":
        pack = api.load_pack(request["pack_dir"])
        cams = None
        if request.get("cameras_json"):
            doc = json.loads(Path(request["cameras_json"]).read_text())
            cams = {int(c["frame"]): c for c in doc["cameras"]}
        m = api.measure_room(pack, cams)
        objs = []
        for oid in pack["doc"]["order"]:
            e = m["objects"][oid]
            objs.append({"id": oid, "center": e["box"]["center"], "size": e["box"]["size"], "yaw_deg": e["box"]["yaw_deg"],
                         "estimated": e["estimated"], "links": [{"frame": x["frame"], "flag": x["flag"]}
                                                                for x in api.links_of(pack, oid, e["box"], cams)],
                         "top": e["top"]})
        out = Path(work_dir)
        out.mkdir(parents=True, exist_ok=True)
        if m["residual"] is not None:
            (out / "residual.json").write_text(json.dumps(m["residual"], indent=1, sort_keys=True, default=str))
        props = [] if m["residual"] is None else [{"id": p_["cluster"], "center": p_["proposed_box"]["center"], "size": p_["proposed_box"]["size"],
                                                   "yaw_deg": p_["proposed_box"]["yaw_deg"], "frames": p_["frames"],
                                                   "split_proposal": p_.get("split_proposal")} for p_ in m["residual"]["add_proposals"]]
        return {"objects": objs, "proposals": props, "relations": m["relations"]["relations"], "counts": m["counts"],
                "box_oversize": {o: e["box_oversize"] for o, e in m["objects"].items() if e["box_oversize"].get("flags")},
                "residual": None if m["residual"] is None else {"clusters": len(m["residual"]["clusters"]),
                                                                "add_proposals": m["residual"]["add_proposals"]}}
    if op == "relations":
        return api.relation_candidates(api.load_pack(request["pack_dir"])["doc"])
    raise ValueError(f"unknown op {op!r}")
