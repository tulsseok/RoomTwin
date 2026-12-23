"""S8 entry: run(request, work_dir) -> dict.
op "cushion": {"name", "size": [w, d, h], "centre": [x, y, z], "youngs_Pa", "mass_kg", "friction"} ->
  {"worldbody_xml": one flexcomp (dim 3), "top_xml": '<option integrator="discrete"/>', "flex": name, "meta": {...}}.
op "cushion_from_mesh": {"name", "mesh": path (Z up, metres), "centre", "cls": "pillow" | "cushion"[, "youngs_Pa",
  "mass_kg"]} -> the same keys + "bind_npz" (visible-mesh binding: idx, w, faces, vertices) for build_blend / S12."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cushion  # noqa: E402


# flex elasticity is integrated implicitly only under the discrete integrator (MuJoCo 4.0.1: the default Euler
# integrator blows up within 10 ms, measured); every scene that holds this flex needs it
TOP_XML = '<option integrator="discrete"/>'


def run(request, work_dir):
    op = request.get("op")
    if op == "cushion":
        frag, meta = cushion.volume_fragment(request["name"], [float(v) for v in request["size"]],
                                             [float(v) for v in request["centre"]], float(request["mass_kg"]),
                                             float(request["youngs_Pa"]), friction=float(request.get("friction", 0.6)))
        return {"worldbody_xml": frag, "top_xml": TOP_XML, "flex": request["name"], "meta": meta}
    if op == "cushion_from_mesh":
        import trimesh
        m = trimesh.load(request["mesh"], force="mesh")
        V, F = np.asarray(m.vertices, float), np.asarray(m.faces, int)
        frag, meta, bind = cushion.variant_from_mesh(request["name"], V, F, request["centre"], request.get("cls", "cushion"),
                                                     request.get("mass_kg"), request.get("youngs_Pa"))
        out = Path(work_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{request['name']}_bind.npz", idx=bind["idx"], w=bind["w"], faces=F, vertices=V)
        return {"worldbody_xml": frag, "top_xml": TOP_XML, "flex": request["name"], "meta": meta,
                "bind_npz": str(out / f"{request['name']}_bind.npz")}
    raise ValueError(f"unknown op {op!r}")
