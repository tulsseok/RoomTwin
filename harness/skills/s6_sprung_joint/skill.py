"""S6 entry: run(request, work_dir) -> dict. Units N m / rad, N m s / rad, rad."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sprung  # noqa: E402


def run(request, work_dir):
    if request.get("op") != "spring":
        raise ValueError(f"unknown op {request.get('op')!r}")
    door, tgt = request["door"], request["target"]
    I = float(door["inertia_kgm2"])
    rest = float(tgt.get("rest_angle_rad", 0.0))
    if door.get("hinge_axis", "vertical") != "vertical":
        raise ValueError("op spring takes a vertical hinge (gravity load 0); use sprung.sprung_variant for other axes")
    if "stiffness_Nm_per_rad" in tgt:                       # the values are the task: written as given
        fit = {"stiffness": float(tgt["stiffness_Nm_per_rad"]), "damping": float(tgt.get("damping_Nms_per_rad", 0.0)),
               "springref": rest, "provenance": "measured"}
    else:                                                   # returns_to_rest / self_closing: closed form, default time
        fit = sprung.fit_spring(I, q_rest=rest, gravity=0.0, t_close=tgt.get("t_close_s"))
    return {"joint": {"stiffness": fit["stiffness"], "damping": fit["damping"], "springref": fit["springref"]},
            "provenance": fit["provenance"]}
