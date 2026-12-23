"""Scene parameters from the settings keys + in-process redirection of the shared helpers (t3common, cutr_1014b/common.py) to
the scan of the scene. 0 model calls. Only paths / frame counts are set here; no parameter value of s1/s2/s6/s10 is changed.
  T.SCAN, T.N_FRAMES        -> scan of the scene (frames 0..N-1, contiguity asserted)
  T.OUT                     -> the scene's input root (s6.structure_planes reads T.OUT/cloud/cloud_zup.ply)
  C.SCENES[scene]['a']      -> the full scan
Reference (optional, evaluation only; LR-A = LiteReality-Agent): the final Room.py SHELL['objects'] of an LR-A run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import os  # noqa: E402
CUTR = Path(os.environ.get("T3_CUTR_DIR") or Path(__file__).resolve().parent.parent / "cutr_1014b")   # optional override of the CuTR helper folder
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(CUTR))
import t3common as T  # noqa: E402



def n_frames(scan: Path) -> int:
    ids = sorted(int(p.stem.split("_")[1]) for p in scan.glob("depth_*.png"))
    if not ids or ids != list(range(len(ids))):
        raise ValueError(f"{scan}: depth frame ids not contiguous from 0 ({ids[:3]}..{ids[-3:]})")
    for kind, ext in (("frame", "jpg"), ("frame", "json"), ("conf", "png")):
        miss = [i for i in ids if not (scan / f"{kind}_{i:05d}.{ext}").is_file()]
        if miss:
            raise FileNotFoundError(f"{scan}: {kind}_*.{ext} missing for {miss[:5]}")
    return len(ids)


def scan_path(scene: str) -> Path:
    """The scan of `scene` = settings value T3_SCAN when set, else $T3_SCANS_DIR/<scene>. The scan dir name must start with the
    scene name ('<scene>' or '<scene>__<tag>') so a value left from another scene is refused."""
    import os
    v = os.environ.get("T3_SCAN", "")
    if not v:
        root = os.environ.get("T3_SCANS_DIR", "")
        if not root:
            raise SystemExit("T3_SCAN (scan folder of the scene) is not set")
        return Path(root) / scene
    scan = Path(v)
    if scan.name.split("__")[0] != scene:
        raise SystemExit(f"T3_SCAN={scan} does not belong to scene {scene} (dir name must start with '{scene}')")
    print(f"[s12_scene] scan of {scene} = T3_SCAN {scan}", file=sys.stderr, flush=True)
    return scan


def gsam_root(default: Path) -> Path:
    """Root of the frame-set-A G-SAM evidence (<root>/<scene>/scannet/mc_adapter_meta.json,
    scannet/output/mask_gsam/<i>.png, gsam/reconcile/detections_full.json; photo-only: GroundingDINO + SAM on the photos; the
    meta fields read by the chain = new_to_src / jpg_wh = frame ids and photo size) = $T3_GSAM (the launcher puts the run's own
    copy under its in_root) when set, else `default`."""
    import os
    v = os.environ.get("T3_GSAM", "")
    if not v:
        return default
    root = Path(v)
    if not root.is_dir():
        raise SystemExit(f"T3_GSAM={root} is not a directory")
    print(f"[s12_scene] G-SAM root = T3_GSAM {root}", file=sys.stderr, flush=True)
    return root


# Scene entry from the settings keys. A key left empty = that input does not exist for the scene: it is
# recorded as absent (s0/s0_report.json "absent", the readers' results "absent_inputs"), never replaced by another scene's file.
#   T3_REF          reference kind: lra_shell (needs T3_LRA_RUN = an LR-A realism_authoring dir) | none (no reference)
#   T3_LRA_RUN      LR-A run whose final Room.py SHELL objects are the reference (kind lra_shell)
#   T3_ROOMPLAN     RoomPlan boxes json (raw room.usdz boxes)
#   T3_ANSWER_LIST  answer list json with 'missing' items (evaluation only)
ENV_KEYS = (("ref", "T3_REF"), ("lra_run", "T3_LRA_RUN"), ("roomplan", "T3_ROOMPLAN"), ("answer_list", "T3_ANSWER_LIST"))
REF_KINDS = ("lra_shell", "none")


def scene_cfg(scene: str) -> dict:
    """Scene parameters: the settings keys ENV_KEYS (empty -> absent)."""
    cfg = {"ref": os.environ.get("T3_REF", "") or "none"}
    for k, e in ENV_KEYS[1:]:
        v = os.environ.get(e, "")
        if v:
            cfg[k] = Path(v)
    if cfg["ref"] not in REF_KINDS:
        raise SystemExit(f"T3_REF={cfg['ref']} for {scene}: one of {REF_KINDS}")
    if cfg["ref"] == "lra_shell" and "lra_run" not in cfg:
        raise SystemExit(f"T3_REF=lra_shell for {scene} needs T3_LRA_RUN")
    print(f"[s12_scene] {scene}: entry from the settings keys {cfg}", file=sys.stderr, flush=True)
    return cfg


def absent_inputs(cfg: dict) -> list:
    """Inputs the scene does not have (recorded by the readers; empty when it has all)."""
    out = []
    if cfg.get("ref") == "none":
        out.append("reference boxes (T3_REF=none)")
    if not cfg.get("roomplan"):
        out.append("RoomPlan boxes (T3_ROOMPLAN empty)")
    if cfg.get("ref") == "lra_shell" and not cfg.get("answer_list"):
        out.append("answer list (T3_ANSWER_LIST empty)")
    return out


def photo_wh(scan: Path) -> tuple:
    """Photo size (W, H) read from the scan's frames (every frame must share it)."""
    from PIL import Image
    sizes = set()
    for p in sorted(scan.glob("frame_*.jpg")):
        with Image.open(p) as im:
            sizes.add(im.size)
    if len(sizes) != 1:
        raise SystemExit(f"{scan}: photo sizes {sorted(sizes)[:4]} (one size per scan expected)")
    return tuple(int(x) for x in sizes.pop())


def s0_boxes(in_root: Path, name: str):
    """s0/<name> boxes or None when the scene has no such input (absent recorded in s0/s0_report.json)."""
    p = Path(in_root) / "s0" / name
    return json.loads(p.read_text()) if p.is_file() else None


def no_input(arg: str) -> bool:
    """A path argument of a chain step left empty / 'none' in the settings = the scene has no such input (RoomPlan dir of
    s15 / s17, door / window mask dir of s17)."""
    return str(arg) in ("", "none", ".")


def patch_no_roomplan(S15) -> None:
    """No RoomPlan (T3_RP_DIR empty): s15_room.roomplan / evaluate (RoomPlan comparison only; nothing the v1 input reads
    comes from them) are replaced in-process, as s15_walls_1030 already replaces s6.structure_planes: roomplan -> no walls /
    openings / floor polygon, evaluate -> our own counts with every RoomPlan number None and 'roomplan': 'absent'."""
    import numpy as np

    def roomplan(sd):
        return {"walls": [], "openings": [], "floor_poly": np.zeros((0, 2)), "floor_z": None, "wall_height": None}

    def evaluate(st, rp, G):
        ours = list(st["openings"]) + list(st["glass"])

        def cnt(t):
            return sum(1 for o in ours if o["type"] == t)
        return {"roomplan": "absent (no RoomPlan dir in the settings)", "rp_n_walls": None, "our_n_walls": len(st["walls"]),
                "our_n_supported": sum(1 for w in st["walls"] if w["kind"] == "supported"),
                "our_n_closing": sum(1 for w in st["walls"] if w["kind"] == "closing"),
                "our_n_interior": len(st["interior"]), "our_n_rooms": len(st["polys"]),
                "area_our_m2": None, "height_our_m": round(st["ceiling_z"] - st["floor_z"], 2), "rp_open": None,
                "our_open": {"Door": cnt("Door"), "Window": cnt("Window"), "glass_wall": cnt("glass_wall"),
                             "open_side": len(st["open_sides"])},
                "rp_open_found": None, "our_open_not_in_rp": None, "open_pairs": [], "per_rp_wall": [], "per_our_wall": []}
    S15.roomplan = roomplan
    S15.evaluate = evaluate
    print("[s12_scene] no RoomPlan: s15_room.roomplan / evaluate = absent stand-ins (comparison only)", file=sys.stderr, flush=True)


def setup(scene: str, in_root: Path) -> dict:
    """Point the shared helpers to `scene`. Call AFTER importing s1/s2/s6/s9/s10."""
    import common as C
    cfg = scene_cfg(scene)
    scan = scan_path(scene)
    T.SCAN = scan
    T.N_FRAMES = n_frames(scan)
    T.PHOTO_WH = photo_wh(scan)
    T.OUT = Path(in_root)
    T.RP_JSON = cfg.get("roomplan")
    C.SCENES.setdefault(scene, {})["a"] = scan
    cfg.update(scene=scene, scan=str(scan), n_frames=T.N_FRAMES, in_root=str(in_root))
    return cfg


def room_py_shell(room_py: Path) -> dict:
    # SHELL literal from 'SHELL = {' to first '}'
    lines = room_py.read_text().splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("SHELL = {"))
    j = next(n for n in range(i + 1, len(lines)) if lines[n] == "}")
    return json.loads("\n".join(["{"] + lines[i + 1:j + 1]))


def lra_shell_boxes(cfg: dict) -> tuple[list[dict], dict]:
    """SHELL['objects'] -> t3common boxes. SHELL frame = Blender Z-up = Rx(+90) ARKit (root_matrix asserted), centre =
    box centre, size = [x, y, z] in the object frame, yaw = degrees about +z (checked against RoomPlan in s12_inputs)."""
    sh = room_py_shell(Path(cfg["lra_run"]) / "room" / "Room.py")
    rm = [round(float(x), 6) for x in sh["root_matrix"]]
    if rm != [float(x) for x in T.C4.ravel()]:
        raise ValueError(f"SHELL root_matrix {rm} != Rx(+90) {T.C4.ravel().tolist()}")
    # structure names (doors = 'Opening*') are left out (t3common.STRUCT_PREFIX)
    out = [T.box(n, o["center"], o["size"], o["yaw"], "ref", label=n, category=o.get("category"), struct=False)
           for n, o in sorted(sh["objects"].items()) if not T.is_struct(n)]
    return out, {k: sh[k] for k in ("floor_z", "ceiling_z", "walls")}


def lra_outside_shell(cfg: dict, shell_names: set) -> list[dict]:
    """LR-A final room objects NOT in SHELL (author primitives, walls, floor, lights, ...), axis-aligned bbox of
    room_layout.json (analysis only: used to name extra boxes, never in the counts)."""
    d = json.loads((Path(cfg["lra_run"]) / "room_preview" / "room_layout.json").read_text())
    out = []
    for o in d["objects"]:
        if o["id"] in shell_names:
            continue
        mn, mx = o["bbox_min"], o["bbox_max"]
        c = [(a + b) / 2 for a, b in zip(mn, mx)]
        s = [max(b - a, 1e-3) for a, b in zip(mn, mx)]
        out.append(T.box(o["id"], c, s, 0.0, "lra_outside_shell", label=o["id"], category=o.get("category")))
    return out


def answer_missing(cfg: dict) -> list[dict]:
    """Answer list 'missing' items: one surface point each (Room.py frame)."""
    p = cfg.get("answer_list")
    if not p or not Path(p).is_file():
        return []
    d = json.loads(Path(p).read_text())
    return [{"id": m["id"], "category": m["category"], "xyz": m["xyz_blender_zup"], "largest_dim_m": m["largest_dim_m"],
             "dup_candidates": m.get("dup_candidates", [])} for m in d["missing"]]
