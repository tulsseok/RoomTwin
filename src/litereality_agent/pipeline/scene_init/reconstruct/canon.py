"""TRELLIS-route asset frame check ($LR_TRELLIS_CANON=1; unset / "0" = off = upstream; anything else raises).

Why: build_room fills each box by mapping the GLB's own axes straight onto the box (glTF x -> box W, glTF z -> box D; it
relies on the asset being built in its canonical frame on purpose). The procedural route enforces that frame
(models/object_generation/category_specs.py). The
TRELLIS route sends only a reference image and never checks it, so a mesh built with its long side on glTF z is smeared into a
box whose long side is W (seen: a table stretched 16.6x). Owner of the asset frame on the TRELLIS route = this module.

Rule = the TRELLIS exit: smear of a box = max / min of the per-axis stretch build_room applies when it
fills the box (W / aw, D / ad, H / ah; aw, ad, ah = glTF x, z, y extents, each at least 1e-6),
box = the SHELL object size build_room reads (box_sizes below). Smear of a GLB = its largest over every box it fills (a chair
cluster passes only when every member box does). Exit pass = smear <= SMEAR_T. A failing GLB gets the one 0-call op of this exit:
the +90 deg turn about up (then W / ad, D / aw), applied only when it brings the smear to <= SMEAR_T; else the record is a failing
exit row (exit "fail", owner "box", action "not_executable_here") and the run continues: no re-roll, no regeneration, the mesh is
left as it is. No world yaw is touched (box yaw, author, build_room CHAIR_YAW, realpose stay as they are); this only rewrites the
asset's own frame, like the 180 deg rebuild category_specs.py already allows on the procedural route.

The turn is baked into the vertex data (POSITION, NORMAL, TANGENT xyz) inside the GLB binary chunk; every other byte (indices,
UVs, materials, texture images) is left as it was, so textures cannot be lost. Node transforms must be identity (as TRELLIS writes
them). Writes next to the GLB: <name>.glb.canon_orig (the original, never overwritten;
not <name>.glb.orig, which other repair steps already own) and <name>.glb.canon.json
(sidecar, one record per distinct input = the exit row of that GLB). Idempotent: a GLB whose md5 equals the sidecar's last output
is left alone, and a turned GLB passes the exit straight, so a second pass never turns it back. Procedural GLBs
(reconstruct/<name>/<name>.glb) and openings are never touched (not this exit).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import struct
from pathlib import Path

import numpy as np

ENV = "LR_TRELLIS_CANON"
SMEAR_T = 1.85  # the ONE exit threshold for every category: best single cut on photo verdicts of development objects (POST-HOC),
#                 between one that looks right (1.77) and one that looks stretched (1.98).
# every canon record names the source of its threshold
SMEAR_T_SOURCE = f"SMEAR_T {SMEAR_T}: best single cut on photo verdicts of development objects"
TURN = "+90 deg about glTF +Y (up): (x, y, z) -> (z, y, -x)"
SIDECAR = ".canon.json"
BACKUP = ".canon_orig"
OPENING_CATS = ("door", "window", "opening")  # own thickness rule in build_room; pack_assets._PREFIX_CAT spelling


def enabled() -> bool:
    v = os.environ.get(ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{ENV}={v!r}: use 1 (on) or unset / 0 (off)")


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def smear(W: float, D: float, H: float | None, aw: float, ad: float, ah: float) -> float:
    """max / min per-axis stretch box / mesh, as build_room.py:774 (extents at least 1e-6), :776 (H / ah), :790 (W / aw, D / ad).
    H None (a caller that passes no box height, seed_edit/parts/repair.py:304) = the two horizontal stretches only."""
    s = [W / max(aw, 1e-6), D / max(ad, 1e-6)] + ([] if H is None else [H / max(ah, 1e-6)])
    return max(s) / min(s)


def decide(mesh_xyz, boxes: list[tuple]) -> dict:
    """mesh_xyz = mesh glTF (x, y, z) extents; boxes = [(prim, W, D, H)] (H optional) of every box the GLB fills. Pure."""
    aw, ah, ad = (float(t) for t in mesh_xyz)
    rec = {"smear_t": SMEAR_T, "smear_t_source": SMEAR_T_SOURCE, "rule": "exit pass = max over boxes of smear <= smear_t; else +90 deg turn if that brings it to "
           "<= smear_t; else exit fail, owner box, not_executable_here", "mesh_xyz": [aw, ah, ad], "boxes": []}
    straight, turned = [], []
    for box in boxes:
        prim, W, D = box[0], float(box[1]), float(box[2])
        H = float(box[3]) if len(box) > 3 and box[3] is not None else None
        row = {"prim": prim, "W": W, "D": D, "H": H}
        if not (W > 0 and D > 0 and (H is None or H > 0)):
            rec["boxes"].append({**row, "note": "degenerate box"})
            straight.append(math.inf)
            turned.append(math.inf)
            continue
        s0, s1 = smear(W, D, H, aw, ad, ah), smear(W, D, H, ad, aw, ah)   # turned: glTF z -> box W, glTF x -> box D
        rec["boxes"].append({**row, "smear_straight": s0, "smear_turned": s1,
                             **({"note": "no box height given: W, D stretch only"} if H is None else {})})
        straight.append(s0)
        turned.append(s1)
    fail = {"rotate": False, "exit": "fail", "owner": "box", "action": "not_executable_here"}
    if not boxes:
        rec.update(fail, status="exit fail (no box)")
        return rec
    s0, s1 = max(straight), max(turned)
    rec.update(smear_straight=s0, smear_turned=s1)
    if s0 <= SMEAR_T:
        rec.update(rotate=False, exit="pass", smear_after=s0, status="pass")
    elif s1 <= SMEAR_T:
        rec.update(rotate=True, exit="pass", smear_after=s1, status="rotated")
    else:
        rec.update(fail, smear_after=s0, status="exit fail (turn does not bring smear to smear_t)")
    return rec


# ---- GLB binary (glTF 2.0) ----
def _read_glb(raw: bytes) -> tuple[dict, list[list]]:
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or length != len(raw):
        raise ValueError(f"not a glTF 2.0 binary (magic {magic!r}, version {version}, length {length} vs {len(raw)})")
    off, chunks = 12, []
    while off < length:
        clen, ctype = struct.unpack_from("<I4s", raw, off)
        chunks.append([ctype, bytearray(raw[off + 8: off + 8 + clen])])
        off += 8 + clen
    if not chunks or chunks[0][0] != b"JSON":
        raise ValueError("GLB has no leading JSON chunk")
    return json.loads(bytes(chunks[0][1]).decode("utf-8")), chunks


def _write_glb(gltf: dict, chunks: list[list]) -> bytes:
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js
    for ctype, data in chunks[1:]:
        body += struct.pack("<I4s", len(data), ctype) + bytes(data)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _identity_nodes(gltf: dict) -> None:
    for i, n in enumerate(gltf.get("nodes", [])):
        if (("matrix" in n and not np.allclose(n["matrix"], np.eye(4).reshape(-1)))
                or ("rotation" in n and not np.allclose(n["rotation"], [0, 0, 0, 1]))
                or ("translation" in n and not np.allclose(n["translation"], [0, 0, 0]))
                or ("scale" in n and not np.allclose(n["scale"], [1, 1, 1]))):
            raise NotImplementedError(f"node {i} has a non-identity transform; the turn is baked into vertices only")


def _vec_view(gltf: dict, binchunk: bytearray, idx: int, ncomp: int) -> np.ndarray:
    """Writable (count, ncomp) float32 view of one accessor inside the BIN chunk (honours byteStride)."""
    acc = gltf["accessors"][idx]
    if acc.get("sparse") is not None or acc.get("componentType") != 5126 or acc.get("normalized"):
        raise NotImplementedError(f"accessor {idx}: only plain float32 vertex data is supported")
    bv = gltf["bufferViews"][acc["bufferView"]]
    if bv.get("buffer", 0) != 0 or "uri" in gltf["buffers"][bv.get("buffer", 0)]:
        raise NotImplementedError(f"accessor {idx}: data outside the GLB binary chunk")
    stride = bv.get("byteStride") or 4 * ncomp
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = int(acc["count"])
    end = start + (count - 1) * stride + 4 * ncomp if count else start
    if end > bv.get("byteOffset", 0) + bv["byteLength"] or end > len(binchunk):
        raise ValueError(f"accessor {idx} runs past its bufferView")
    return np.ndarray((count, ncomp), dtype="<f4", buffer=binchunk, offset=start, strides=(stride, 4))


def _vertex_accessors(gltf: dict) -> list[tuple[int, int]]:
    """[(accessor, ncomp)] of every POSITION / NORMAL / TANGENT, once each."""
    if gltf.get("extensionsRequired"):
        raise NotImplementedError(f"GLB requires extensions {gltf['extensionsRequired']}")
    if gltf.get("skins") or gltf.get("animations"):
        raise NotImplementedError("GLB has skins / animations")
    seen, out, where = set(), [], set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("targets"):
                raise NotImplementedError("GLB has morph targets")
            for key, ncomp in (("POSITION", 3), ("NORMAL", 3), ("TANGENT", 4)):
                idx = prim.get("attributes", {}).get(key)
                if idx is None or idx in seen:
                    continue
                acc = gltf["accessors"][idx]
                loc = (acc.get("bufferView"), acc.get("byteOffset", 0))
                if loc in where:
                    raise NotImplementedError(f"accessor {idx} aliases another vertex accessor")
                seen.add(idx)
                where.add(loc)
                out.append((idx, ncomp))
    return out


def glb_extent(raw: bytes) -> tuple[float, float, float]:
    """(glTF x, y, z extents) over every POSITION accessor (identity nodes required); y = up = build_room's ah."""
    gltf, chunks = _read_glb(raw)
    _identity_nodes(gltf)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            idx = prim.get("attributes", {}).get("POSITION")
            if idx is None:
                continue
            p = _vec_view(gltf, chunks[1][1], idx, 3)
            if len(p):
                lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
    if not np.isfinite(lo).all():
        raise ValueError("GLB has no vertex positions")
    return float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])


def scene_mesh(glb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lo, hi, triangles) of a GLB WITH node transforms (procedural route: articulated parts in a node tree), glTF frame, rest
    pose. lo / hi = build_room's world_bbox (every mesh object's local bound_box corners through its world
    matrix), so hi - lo = (aw, ah, ad) as build_room reads them; triangles (n, 3, 3) = every mesh triangle through its node's
    world transform (the exit's cavity probe). Read-only."""
    import trimesh   # the procedural interpreter's dependency, not this module's (TRELLIS readers never call this)

    sc = trimesh.load(str(glb), force="scene")
    lo, hi, tris = np.full(3, np.inf), np.full(3, -np.inf), []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        T = np.asarray(T, dtype=float)
        geo = sc.geometry[gname]
        if not hasattr(geo, "faces") or len(geo.vertices) == 0:
            continue
        b = np.asarray(geo.bounds, dtype=float)
        corners = np.array([[x, y, z, 1.0] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])
        w = (T @ corners.T).T[:, :3]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        if len(geo.faces):
            v = np.asarray(geo.vertices, dtype=float) @ T[:3, :3].T + T[:3, 3]
            tris.append(v[np.asarray(geo.faces)])
    if not np.isfinite(lo).all():
        raise ValueError("GLB has no mesh geometry")
    return lo, hi, (np.concatenate(tris) if tris else np.zeros((0, 3, 3)))


def turn_glb(raw: bytes) -> bytes:
    """The GLB turned +90 deg about up, baked into POSITION / NORMAL / TANGENT; exact (a swap and a sign flip). Every other
    byte of the BIN chunk and every other JSON field is unchanged (accessor min/max of the turned data are recomputed)."""
    gltf, chunks = _read_glb(raw)
    _identity_nodes(gltf)
    if len(chunks) < 2 or chunks[1][0] != b"BIN\x00":
        raise ValueError("GLB has no BIN chunk")
    binchunk = chunks[1][1]
    for idx, ncomp in _vertex_accessors(gltf):
        v = _vec_view(gltf, binchunk, idx, ncomp)
        x = v[:, 0].copy()
        v[:, 0] = v[:, 2]
        v[:, 2] = -x
        acc = gltf["accessors"][idx]
        if len(v) and ("min" in acc or "max" in acc):
            acc["min"] = [float(t) for t in v.min(0)]
            acc["max"] = [float(t) for t in v.max(0)]
    return _write_glb(gltf, chunks)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".canon_tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def canon_glb(glb, boxes: list[tuple]) -> dict:
    """Exit check of one TRELLIS GLB against the boxes it fills [(prim, W, D, H)] (H optional); turn it in place when the turn
    passes the exit, else the record is the failing exit row. Idempotent (a record of another threshold is not reused)."""
    glb = Path(glb)
    raw = glb.read_bytes()
    pre = md5_bytes(raw)
    side = glb.with_name(glb.name + SIDECAR)
    hist = json.loads(side.read_text())["records"] if side.is_file() else []
    if hist and hist[-1].get("out_md5") == pre and hist[-1].get("smear_t") == SMEAR_T:
        return {**hist[-1], "reused_record": True}
    aw, ah, ad = glb_extent(raw)
    rec = decide((aw, ah, ad), boxes)
    rec.update(glb=str(glb), in_md5=pre, turn=TURN if rec["rotate"] else None)
    if rec["rotate"]:
        out = turn_glb(raw)
        aw2, ah2, ad2 = glb_extent(out)
        if not (math.isclose(aw2, ad, rel_tol=1e-6, abs_tol=1e-9) and math.isclose(ad2, aw, rel_tol=1e-6, abs_tol=1e-9)
                and ah2 == ah):
            raise RuntimeError(f"{glb}: turned extents {aw2, ah2, ad2} are not the swapped {ad, ah, aw}")
        bak = glb.with_name(glb.name + BACKUP)
        if bak.exists() and md5_bytes(bak.read_bytes()) != pre:
            bak = glb.with_name(f"{glb.name}{BACKUP}.{pre[:8]}")   # an earlier input (the GLB was replaced since)
        if not bak.exists():
            shutil.copy2(glb, bak)
        elif md5_bytes(bak.read_bytes()) != pre:
            raise FileExistsError(f"{bak} exists with other content (never overwritten)")
        _write_atomic(glb, out)
        rec.update(backup=str(bak), out_md5=md5_bytes(out), mesh_xyz_after=[aw2, ah2, ad2])
    else:
        rec["out_md5"] = pre
    hist.append(rec)
    _write_atomic(side, json.dumps({"module": "pipeline/scene_init/reconstruct/canon.py", "smear_t_source": SMEAR_T_SOURCE,
                                    "records": hist},
                                   indent=1).encode("utf-8"))
    return rec


# ---- pipeline entry (scene_init/flow.py trellis_branch, $LR_TRELLIS_CANON=1) ----
def _scan_paths(scan: str) -> tuple[Path, Path, Path]:
    from litereality_agent.pipeline.scene_init import paths as config
    config.set_scan(scan)
    return (config.reconstruct_dir(scan), config.scene_data_dir(scan),
            config.chair_clusters_root() / scan / "chair_clusters.json")


def box_sizes(scene_data: Path) -> tuple[dict, str]:
    """{prim: (W, D, H)} of the boxes build_room fills, and the file read. build_room takes each box from the SHELL dict of the
    Room.py it runs (size [W, D, H]); the seed export
    writes that SHELL's object sizes from the layout pass's layout_shell.json (size copied as is; same path
    config.scene_data_dir(scan) / "layout_shell.json"). No layout file (layout pass off):
    objects.pkl bbox (RoomPlan [W, H, D]), the box the object stage used."""
    ls = scene_data / "layout_shell.json"
    if ls.is_file():
        objs = json.loads(ls.read_text(encoding="utf-8")).get("objects") or {}
        return ({n: tuple(float(t) for t in o["size"][:3]) for n, o in objs.items() if o.get("size") is not None}, str(ls))
    pkl, sizes = scene_data / "objects.pkl", {}
    if pkl.is_file():
        with pkl.open("rb") as f:
            for o in pickle.load(f):
                nm = o.get("mesh_id") or o.get("object_type")   # same key as generate.py:135 (load_scene_objects)
                bb = o.get("bbox")
                if nm and bb is not None:
                    bb = [float(t) for t in np.asarray(bb).reshape(-1)[:3]]
                    sizes[nm] = (bb[0], bb[2], bb[1])             # objects.pkl bbox = RoomPlan [W, H, D]
    return sizes, str(pkl)


def run_for_scan(scan: str, log=print) -> dict:
    """Every flat TRELLIS GLB of `scan` (reconstruct/<name>.glb) through the exit against the boxes it fills; procedural and
    openings skipped. Failing exit rows (owner box) are listed in "exit_fail"; the run continues."""
    from litereality_agent.room_ops.compile.pack_assets import category_of, is_opening
    recon, scene_data, cj = _scan_paths(scan)
    sizes, box_source = box_sizes(scene_data)
    # GLB -> prims it fills: same mapping as room_ops/compile/pack_assets.py:76-80 (cluster_members), :144-149
    members = ({c["cluster_id"]: c["members"] for c in json.loads(cj.read_text()).get("clusters", [])}
               if cj.is_file() else {})
    out = {"scan": scan, "env": ENV, "smear_t": SMEAR_T, "smear_t_source": SMEAR_T_SOURCE, "box_source": box_source, "assets": {}, "skipped": {}}
    for glb in sorted(recon.glob("*.glb")) if recon.is_dir() else []:
        name = glb.stem
        if (recon / name / f"{name}.glb").is_file():
            out["skipped"][name] = "procedural GLB exists (pack_assets.py:120-137 packs it, not this one)"
            continue
        if is_opening(name) or category_of(name) in OPENING_CATS:
            out["skipped"][name] = "opening (own thickness rule in build_room)"
            continue
        prims = members.get(name, [name])
        boxes = [(p, *sizes[p]) for p in prims if p in sizes]
        rec = canon_glb(glb, boxes)
        missing = [p for p in prims if p not in sizes]
        if missing:
            rec = {**rec, "prims_without_box": missing}
        out["assets"][name] = rec
        if rec["status"] != "pass":
            vals = ", ".join(f"{b['prim']} {b.get('smear_straight', float('inf')):.2f}->{b.get('smear_turned', float('inf')):.2f}"
                             for b in rec["boxes"][:4])
            log(f"[trellis-canon] {scan} {name}: {rec['status']}"
                + (f", owner {rec['owner']} {rec['action']}" if rec.get("exit") == "fail" else "")
                + f" (smear straight->turned, T {SMEAR_T}: {vals}{' ...' if len(rec['boxes']) > 4 else ''})"
                + (" [unchanged since last pass]" if rec.get("reused_record") else ""))
    out["rotated"] = sorted(n for n, r in out["assets"].items() if r["status"] == "rotated")
    out["exit_fail"] = sorted(n for n, r in out["assets"].items() if r.get("exit") == "fail")
    out["band"] = out["exit_fail"]   # key read by flow.py:590 (telemetry); the band rule is gone, it holds the failing exit rows
    log(f"[trellis-canon] {scan}: {len(out['assets'])} TRELLIS GLB(s) checked, rotated {out['rotated']}, "
        f"exit fail (owner box) {out['exit_fail']}")
    return out
