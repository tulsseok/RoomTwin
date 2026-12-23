"""S7 entry: run(request, work_dir) -> dict.
op "sheet": {"name", "size": [Lx, Ly], "centre": [x, y, z], "areal_density_kgm2", "bending_Nm": number | null,
  "friction", "pin": {"x_max": v} | null} -> {"worldbody_xml": one flexcomp, "top_xml": '<option integrator="discrete"/>', "flex": name, "meta"}.
op "sheet_from_scan": {"name", "support": {"centre", "half", "yaw_rad", "top_z", "floor_z"}, "scan_points_npz" (key
  pts), "measure_json" (a cloth measurement, optional)} -> the same keys; the sheet starts flat above the support.
bending_Nm = flexural rigidity per unit width D; Young = 12 (1 - nu^2) D / t^3 at the recipe thickness.
The air damping of the recipe is NOT in this XML (MuJoCo refuses joint damping on flex vertices in MJCF): it
is applied after compile by cloth.apply_air / cloth.load_model from meta["air_per_vertex"]."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloth  # noqa: E402


def _pins(w, d, centre_x, x_max, spacing):
    nx, ny = max(2, int(round(w / spacing)) + 1), max(2, int(round(d / spacing)) + 1)
    xs = centre_x + (np.arange(nx) - (nx - 1) / 2) * (w / (nx - 1))
    return [i * ny + j for i in range(nx) if xs[i] <= x_max + 1e-9 for j in range(ny)]      # x outer, y inner


# flex elasticity is integrated implicitly only under the discrete integrator (MuJoCo 4.0.1: the default Euler
# integrator blows up within 10 ms, measured); every scene that holds this flex needs it
TOP_XML = '<option integrator="discrete"/>'


def run(request, work_dir):
    op = request.get("op")
    if op == "sheet":
        w, d = (float(v) for v in request["size"])
        c = [float(v) for v in request["centre"]]
        areal = float(request["areal_density_kgm2"])
        D = request.get("bending_Nm")
        young = cloth.YOUNG if D is None else 12 * (1 - cloth.POISSON ** 2) * float(D) / cloth.THICK ** 3
        spacing = min(cloth.SPACING, max(min(w, d) / 6, 0.01))          # at least ~6 cells across the short side
        pin = request.get("pin")
        pins = _pins(w, d, c[0], float(pin["x_max"]), spacing) if pin else ()
        frag, meta = cloth.sheet_fragment(request["name"], w, d, c, mass=areal * w * d,
                                          friction=float(request.get("friction", cloth.MU_SHEET)), young=young,
                                          spacing=spacing, pins=pins)
        meta["provenance"]["bend"] = "measured" if D is not None else "prior_estimated"
        return {"worldbody_xml": frag, "top_xml": TOP_XML, "flex": request["name"], "meta": meta}
    if op == "sheet_from_scan":
        sup = request["support"]
        yaw = float(sup.get("yaw_rad", 0.0))
        rect = None
        if request.get("measure_json"):
            mj = json.loads(Path(request["measure_json"]).read_text())
            rect = mj.get("cloth_rect")
        if rect:                                                        # the measurement already holds the rectangle
            w, d = (float(v) for v in rect["size_m"])
            cl = np.asarray(rect["centre_local_m"], float)
            cy, sy = math.cos(yaw), math.sin(yaw)
            centre = np.asarray(sup["centre"][:2], float) + np.array([[cy, -sy], [sy, cy]]) @ cl
            src, est = "measure_json cloth_rect", any(str(h.get("state", "")).startswith("unseen") for h in mj.get("hang", {}).values())
        else:
            P = np.load(request["scan_points_npz"])["pts"]
            r = cloth.size_from_drape(P, sup["centre"][:2], sup["half"][:2], float(sup["top_z"]), yaw, float(sup.get("floor_z", 0.0)))
            w, d, centre, src, est = r["w"], r["d"], np.asarray(r["center"]), "size_from_drape(scan points)", r["estimated"]
        z = float(sup["top_z"]) + cloth.RADIUS + cloth.MARGIN + cloth.DROP
        frag, meta = cloth.sheet_fragment(request["name"], w, d, (float(centre[0]), float(centre[1]), z), yaw=yaw)
        meta.update(size_source=src, size_estimated=bool(est))
        return {"worldbody_xml": frag, "top_xml": TOP_XML, "flex": request["name"], "meta": meta}
    raise ValueError(f"unknown op {op!r}")
