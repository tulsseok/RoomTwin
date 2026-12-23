"""S14 mesh asset - harness side (light; numpy + trimesh through the base's canon.scene_mesh). See SKILL.md.
No scene name or coordinate here. Numbers marked [arbitrary] are chosen by hand.
"""
from __future__ import annotations

import math
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from harness.runner import base

SKILL = "s14_mesh_asset"
CROP_MARGIN = 0.12        # [arbitrary] margin around the projected box, share of its size
MIN_VISIBLE = 0.5         # [arbitrary] share of the projected box inside the picture for an evidence crop


def _canon():
    src = base.base_src()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    p = src / "litereality_agent" / "pipeline" / "scene_init" / "reconstruct" / "canon.py"
    spec = importlib.util.spec_from_file_location("harness_base_canon", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def crops(obj, cams, rot, scan, frames, out_dir):
    """Box crops of the photo in the STORED jpg orientation (the base's sheet maker turns them upright itself,
    object_references.oriented_image), named like the base's crop files. -> [paths], best first as given."""
    from PIL import Image
    from harness.orchestrate import views
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, f in enumerate(frames):
        cam = cams.get(int(f))
        b = views.project_box(cam, 0, obj["pose"], obj["size"]) if cam is not None else None
        if not b or b["visible"] < MIN_VISIBLE:
            continue
        im = Image.open(Path(scan) / f"frame_{int(f):05d}.jpg").convert("RGB")
        x0, y0, x1, y1 = b["box"][0] * im.width, b["box"][1] * im.height, b["box"][2] * im.width, b["box"][3] * im.height
        mx, my = CROP_MARGIN * (x1 - x0), CROP_MARGIN * (y1 - y0)
        c = im.crop((int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(im.width, x1 + mx)), int(min(im.height, y1 + my))))
        p = out / f"frame_{int(f):05d}_ranking_{k}.jpg"
        c.save(p, quality=95)
        paths.append(str(p))
    return paths


def reliable_axis(measure_doc, size):
    """-> (axis index 0 | 1 | 2, weak axes, note). An axis is weak when S1 did not see one of its ends (unseen_ends,
    box_oversize flags) or the whole box is estimated / has no S1 evidence. Reliable = the longest non-weak axis; when
    every axis is weak, the longest axis (estimated)."""
    weak = set()
    if not measure_doc or measure_doc.get("estimated"):
        weak = {0, 1, 2}
    ov = (measure_doc or {}).get("box_oversize") or {}
    for e in list(ov.get("unseen_ends") or []) + [f.get("axis", "") for f in ov.get("flags") or []]:
        if e[:1] in "xyz" and e[:1]:
            weak.add("xyz".index(e[0]))
    good = [i for i in range(3) if i not in weak]
    ax = max(good or range(3), key=lambda i: size[i])
    return ax, sorted(weak), ("longest axis whose ends S1 saw" if good else "no axis with both ends seen: longest axis, estimated")


def fit(glb, size, axis, flip_deg, out_obj, object_id="object"):
    """GLB (glTF, y up) -> OBJ in the object frame with ONE uniform scale. -> info dict; ok False = smear over the
    limit (nothing written)."""
    canon = _canon()
    lo, hi, tris = canon.scene_mesh(glb)
    aw, ah, ad = (float(v) for v in (hi - lo))                # glTF x, y (up), z
    W, D, H = (float(v) for v in size)
    rec = canon.decide((aw, ah, ad), [(object_id, W, D, H)])
    info = {"object": object_id, "glb": str(glb), "box_wdh_m": [W, D, H], "mesh_gltf_xyz": [aw, ah, ad], "smear_t": canon.SMEAR_T,
            "smear_straight": rec.get("smear_straight"), "smear_turned": rec.get("smear_turned"), "canon_status": rec.get("status"),
            "reliable_axis": "xyz"[axis]}
    turned = bool(rec.get("rotate")) or (rec.get("exit") != "pass" and rec.get("smear_turned", 9e9) < rec.get("smear_straight", 9e9))
    P = tris.reshape(-1, 3).astype(float)
    if turned:
        P = np.stack([P[:, 2], P[:, 1], -P[:, 0]], 1)         # canon.TURN: (x, y, z) -> (z, y, -x)
    Z = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)             # glTF y up -> z up
    orient, scale_axes = ("turned" if turned else "straight"), "reliable"
    if rec.get("exit") != "pass":
        # a GLB generated lying on another face (keyboard on its
        # long edge, carton on its side) exits the straight / quarter-turn decision. The other axis assignments (mesh up axis laid along
        # x or y, each also quarter-turned; proper rotations, face order kept) are tried by the same 3-axis smear; none passes -> the box
        # height is taken as unreliable (inflated by what stands behind, or too thin to measure) and the scale comes from the two
        # horizontal axes (horizontal smear <= the one SMEAR_T), the height from the mesh, lying on its flattest rest (lowest scaled height);
        # in the 3-axis step the lowest smear wins; exit as before when none.
        P0 = tris.reshape(-1, 3).astype(float)
        Z0 = np.stack([P0[:, 0], -P0[:, 2], P0[:, 1]], 1)      # glTF y up -> z up, no turn
        Rx = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        Ry = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
        Rz = np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]])
        cands = [("laid_y", Rx), ("laid_y_turned", Rz @ Rx), ("laid_x", Ry), ("laid_x_turned", Rz @ Ry)]
        W, D, H = (float(v) for v in size)
        rows = []
        for name, R in cands:
            e = (Z0 @ R.T).max(0) - (Z0 @ R.T).min(0)
            rows.append((canon.smear(W, D, H, e[0], e[1], e[2]), name, R, e))
        best3 = min(rows, key=lambda r: r[0])
        info["smear_laid"] = {r[1]: round(r[0], 3) for r in rows}
        if best3[0] <= canon.SMEAR_T:
            Z, orient, scale_axes = Z0 @ best3[2].T, best3[1], "reliable"
            rec = dict(rec, exit="pass", status=f"laid: {best3[1]} smear {best3[0]:.2f}")
        else:
            allc = [("straight", np.eye(3)), ("turned", Rz)] + cands
            hr = []
            for name, R in allc:
                e = (Z0 @ R.T).max(0) - (Z0 @ R.T).min(0)
                hr.append((canon.smear(W, D, None, e[0], e[1], e[2]), name, R, e))
            info["smear_horizontal"] = {r[1]: round(r[0], 3) for r in hr}
            okh = [r for r in hr if r[0] <= canon.SMEAR_T]
            # flat-face rest: of the orientations that fit the two horizontal axes, the one lying lowest once scaled to them
            hscaled = lambda r: r[3][2] * math.sqrt(W / max(r[3][0], 1e-9) * D / max(r[3][1], 1e-9))   # noqa: E731
            bh = min(okh, key=hscaled) if okh else min(hr, key=lambda r: r[0])
            if okh:
                Z, orient, scale_axes = Z0 @ bh[2].T, bh[1], "horizontal"
                rec = dict(rec, exit="pass", status=f"box height unreliable: {bh[1]}, horizontal smear {bh[0]:.2f}")
    if int(flip_deg) % 360 == 180:
        Z[:, :2] *= -1.0
    ext = Z.max(0) - Z.min(0)
    if scale_axes == "horizontal" and axis == 2:      # the reliable axis is the unreliable height: geometric mean of the two horizontal
        u = float(math.sqrt(size[0] / max(ext[0], 1e-9) * size[1] / max(ext[1], 1e-9)))
    elif scale_axes == "horizontal":                  # the reliable (seen) horizontal axis sets the scale, the other one checked by the smear
        u = float(size[axis] / max(ext[axis], 1e-9))
    else:
        u = float(size[axis] / max(ext[axis], 1e-9))
    scaled = ext * u
    info.update(quarter_turn=turned if orient in ("straight", "turned") else orient.endswith("turned"), orientation=orient, scale_axes=scale_axes,
                fit_status=rec.get("status"), flip_deg=int(flip_deg) % 360, uniform_scale=u, mesh_scaled_wdh_m=[round(float(v), 4) for v in scaled],
                fill_of_box=[round(float(scaled[i] / size[i]), 3) for i in range(3)])
    if rec.get("exit") != "pass":
        info.update(ok=False, why=f"box and mesh disagree: smear {min(rec.get('smear_straight', 9e9), rec.get('smear_turned', 9e9)):.2f} > {canon.SMEAR_T} "
                                  "even after the quarter turn (a per-axis stretch would smear the mesh): not built")
        return info
    Z = (Z - (Z.max(0) + Z.min(0)) / 2) * u
    Z[:, 2] += -H / 2 - Z[:, 2].min()                          # bottom of the mesh on the bottom of the box
    out = Path(out_obj)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(Z) // 3
    with open(out, "w") as f:
        f.write(f"# {object_id}: generated mesh, uniform scale {u:.6f}, object frame, metres\n")
        np.savetxt(f, Z, fmt="v %.5f %.5f %.5f")
        np.savetxt(f, np.arange(1, 3 * n + 1).reshape(n, 3), fmt="f %d %d %d")
    info.update(ok=True, obj=str(out), faces=n)
    try:                                                       # the texture goes with the mesh (one colour per triangle, the same face order)
        info["face_colours"] = write_face_colours(glb, out, tris)
    except Exception as e:  # noqa: BLE001 - a mesh without a readable texture is still placed; the render says so
        info["face_colours"] = None
        info["face_colours_error"] = repr(e)[:200]
    return info


def face_colours(glb, tris=None):
    """One sRGB colour (uint8, n x 3) per triangle of canon.scene_mesh(glb) - the face order of the OBJ that fit()
    writes - sampled from the GLB's base-colour texture at the triangle's corners and centre (vertex colours or the
    material's base colour when there is no texture). The GLB is read a second time with trimesh; its triangles are
    matched to `tris` by nearest centroid, so no face order is assumed. None when the GLB carries no colour.
    Reader: harness/orchestrate/build_blend._mesh_face_colours (<mesh>.facecol.npy next to the OBJ)."""
    import trimesh
    from scipy.spatial import cKDTree
    if tris is None:
        tris = _canon().scene_mesh(glb)[2]
    T = np.asarray(tris, float).reshape(-1, 3, 3)
    scene = trimesh.load(str(glb), force="scene")
    cen, col = [], []
    for name, g in scene.geometry.items():
        if not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        nodes = [n for n in scene.graph.nodes_geometry if scene.graph[n][1] == name] or [None]
        vis = g.visual
        fc = None
        mat = getattr(vis, "material", None)
        img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if img is None and mat is not None:
            img = getattr(mat, "image", None)
        uv = getattr(vis, "uv", None)
        if img is not None and uv is not None and len(uv) == len(g.vertices):
            im = np.asarray(img.convert("RGB"), np.float32)
            h, w = im.shape[:2]
            f_uv = np.asarray(uv, float)[g.faces]                       # (n, 3, 2)
            pts = np.concatenate([f_uv, f_uv.mean(1, keepdims=True)], 1)  # 3 corners + centre
            px = np.clip((pts[..., 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
            py = np.clip((1.0 - (pts[..., 1] % 1.0)) * (h - 1), 0, h - 1).astype(int)
            fc = im[py, px].mean(1)
            bcf = getattr(mat, "baseColorFactor", None)
            if bcf is not None:
                fc = fc * (np.asarray(bcf, float)[:3] / (255.0 if np.max(bcf) > 1.0 else 1.0))
        elif getattr(vis, "kind", None) in ("vertex", "face"):
            fc = np.asarray(vis.face_colors, np.float32)[:, :3]
        elif mat is not None and getattr(mat, "baseColorFactor", None) is not None:
            b = np.asarray(mat.baseColorFactor, float)[:3]
            fc = np.tile(b * (1.0 if b.max() > 1.0 else 255.0), (len(g.faces), 1))
        if fc is None:
            continue
        for n in nodes:
            M = np.eye(4) if n is None else np.asarray(scene.graph[n][0], float)
            V = np.asarray(g.vertices, float) @ M[:3, :3].T + M[:3, 3]
            cen.append(V[g.faces].mean(1))
            col.append(fc)
    if not cen:
        return None
    cen, col = np.concatenate(cen), np.concatenate(col)
    _, idx = cKDTree(cen).query(T.mean(1))
    return np.clip(np.rint(col[idx]), 0, 255).astype(np.uint8)


def write_face_colours(glb, obj_path, tris=None):
    """-> path of <obj>.facecol.npy (or None: the GLB has no colour, or the count differs from the OBJ's faces)."""
    out = Path(obj_path).with_suffix(".facecol.npy")
    col = face_colours(glb, tris)
    n_obj = sum(1 for ln in open(obj_path) if ln.startswith("f "))
    if col is None or len(col) != n_obj:
        out.unlink(missing_ok=True)
        return None
    np.save(out, col)
    return str(out)


def colliders(obj_path, out_dir, object_id, budget=None):
    """S4 collider set of the placed mesh (one rigid part). budget = the object's row of
    harness/kinds/candidates.detail_budget (interaction rank -> convex pieces and hull vertices; None = S4's own
    limits). -> (state patch, report summary)."""
    import trimesh
    from harness.skills.s4_collider import collider
    m = trimesh.load(str(obj_path), force="mesh", process=True)
    b = budget or {}
    rep = collider.build_object([{"name": "body", "vertices": np.asarray(m.vertices, float), "faces": np.asarray(m.faces, int), "functional": True}],
                                out_dir, object_id, max_parts=b.get("collider_parts_max"), hull_dirs=b.get("hull_dirs"))
    part = (rep.get("parts") or {}).get("body") or {}
    return collider.state_patch(object_id, out_dir), {"pass": part.get("pass"), "geoms": part.get("T4_count", part.get("count")),
                                                      "rank": b.get("rank"), "rank_cap": part.get("rank_cap")}


def builder_patch(object_id, info, collider_patch, source_rel):
    parts = {"part": "mesh", "bodies": 1, "colliders": None, "flex": 0, "mass_kg": None, "free": True,
             "authored_by": "harness.skills.s14_mesh_asset (generated mesh, uniform scale; not admitted -> estimated)",
             "uniform_scale": info["uniform_scale"], "reliable_axis": info["reliable_axis"], "fill_of_box": info["fill_of_box"],
             "quarter_turn": info["quarter_turn"], "flip_deg": info["flip_deg"]}
    return [{"path": ["objects", object_id, "source_mesh"], "value": source_rel},
            {"path": ["objects", object_id, "parts"], "value": parts},
            {"path": ["objects", object_id, "joints"], "value": []}] + list(collider_patch)
