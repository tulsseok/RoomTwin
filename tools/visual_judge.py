#!/usr/bin/env python3
"""visual_judge.py - does the built room look like the photos? A look at the finished room, not a pipeline stage.

Cm / box numbers do not say whether a room LOOKS right. So ~30 render frames are compared with the photos of the same
cameras, area by area (each with its neighbour frames, not from one fragment), by a vision model that marks REGIONS on the
render - not only object names - so that a fix has a place to start from.

What it does
  1. frames: N anchors (default 10) spread over the scan walk + each anchor's neighbours at -2 / +2  -> ~30 photo frames,
     so each area is seen from nearby poses (frames.json).
  2. renders the room at exactly those scan camera poses (Blender Cycles).
  3. pair sheets: one per anchor (= one "area"): 3 rows photo | render, same size, frame id on every panel.
  4. one Codex call per area: `codex exec -m <model> -c model_reasoning_effort="<effort>" -i <sheet>` (HARNESS_JUDGE_MODEL,
     default gpt-6.2-sol; HARNESS_JUDGE_EFFORT, default medium); answer = JSON with
     problem REGIONS (approximate boxes on the render, place description, what is wrong, severity) + similarity 1-10.
     Raw answers + parsed JSON saved; calls and seconds counted (calls.json). Calls run on your Codex login (codex login;
     HARNESS_CODEX_HOME / ROOMTWIN_CODEX_HOME = another Codex home); API keys are removed from the child.
  5. judge sheet: the returned boxes drawn in red with numbers on the render half (judge_gNN.png + one stacked
     <name>_judge_sheet.png) + regions.md (plain list).
  6. --compare <previous judge dir>: same frames, judged again, and every earlier region is asked explicitly:
     fixed / partly_fixed / not_fixed / cannot_tell (compare.json, compare.md). This is how a fix is verified.

--room = a harness run dir (room/state.json): the room is rendered by the harness's
own Blender path (harness/orchestrate/build_blend.py -> S11 render_jobs, Cycles) from the newest
room/build/v<N>/blend/work/*.job.json (settled geometry, fitted colours and lights of that version), at the scan
cameras of the judged frames. Nothing is written into the run dir.
A .glb / .blend / MJCF scene.xml or a dir with realism_authoring/room_preview[_recon]/Room.glb is recognised too, but
rendering it needs tools/scene_compare.py, which is not part of this repository.
Same frames for a second room (baseline, same prompt): --frames-from <judge dir>. One sheet for several rooms:
  visual_judge.py combine --dirs <judge dir A> <judge dir B> --out <png> --title "..."

Units (a room where only some units are built, or a judgement centred on named units):
  --areas "fridge_wall=104,105,62;sink_row=55,48,33"  anchors per named unit (each anchor + its -offset / +offset
  neighbours = one area sheet); --frames 104,105,62 = anchors without unit names. --scope "<text>" (or @file) is added
  to the judge prompt (e.g. "only these units are built; judge only them"; "{unit}" = that sheet's unit name). frames.json keeps units + scope, so
  --frames-from gives a second room the same frames AND the same prompt. regions.md / regions.json get the mean
  similarity per unit.

Arbitrary parameters (stated, change with flags): anchors 10, neighbour offset 2, render 960x720, panel 800x600,
anchor spread = even over the frame index (--anchor-mode walk) or farthest-point over camera position + 1.5 m x view
direction (--anchor-mode pose).

Run it inside a memory scope (Blender):
  systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
    python tools/visual_judge.py \
    --room <harness run dir> --scan <scan dir with frame_NNNNN.{jpg,json}> --out <dir> --name <label> \
    [--compare <previous judge dir>] [--skip-codex] [--mock <dir with raw_gNN.txt>]
Every step is resumable: existing renders and raw answers are kept (delete a raw_gNN.txt to re-ask that area).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
BLENDER = os.environ.get("BLENDER_BIN") or "blender"
MODEL = os.environ.get("HARNESS_JUDGE_MODEL") or "gpt-6.2-sol"      # never substituted (a refusal = stop and report)
EFFORT = os.environ.get("HARNESS_JUDGE_EFFORT") or "medium"
HARNESS_PY = os.environ.get("HARNESS_PY") or os.environ.get("ROOMTWIN_MUJOCO_PY") or ""     # MuJoCo python of the harness
CODEX_HOME = os.environ.get("HARNESS_CODEX_HOME") or os.environ.get("ROOMTWIN_CODEX_HOME") or ""   # "" = ~/.codex, your own login
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
KFONT_CANDS = ["/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
               "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
PW, PH = 800, 600              # panel cell
ML, MT, GAP = 34, 30, 10       # left margin (ticks), top margin (labels), gap
KINDS = {"missing": "missing", "extra": "not in the photo", "wrong_shape": "wrong shape", "wrong_size": "wrong size",
         "floating": "floating", "wrong_material_colour": "wrong material / colour", "wrong_layout": "wrong layout", "other": "other"}
STATUS = {"fixed": "fixed", "partly_fixed": "partly fixed", "not_fixed": "not fixed", "cannot_tell": "cannot tell"}


def kfont(size):
    for c in KFONT_CANDS:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return font(size)


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


# ---------------- 1. frames ----------------
def scan_frames(scan: Path) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in scan.glob("frame_*.json")
                  if (scan / (p.stem + ".jpg")).exists())


def _pose(scan: Path, f: int):
    J = json.loads((scan / f"frame_{f:05d}.json").read_text())
    T = np.array(J["cameraPoseARFrame"], float).reshape(4, 4)
    return T[:3, 3], -T[:3, 2]


def choose_frames(scan: Path, n_anchor: int, off: int, mode: str) -> dict:
    fr = scan_frames(scan)
    if len(fr) < n_anchor * (2 * off + 1):
        raise SystemExit(f"ERR scan has {len(fr)} frames, too few for {n_anchor} anchors")
    elig = list(range(off, len(fr) - off))                     # positions in fr that have both neighbours
    if mode == "walk":
        pos = [elig[int(round((i + 0.5) * len(elig) / n_anchor - 0.5))] for i in range(n_anchor)]
    else:                                                      # pose: farthest-point over (position, 1.5 m x forward)
        feat = np.array([np.concatenate([p, 1.5 * d]) for p, d in (_pose(scan, f) for f in fr)])
        pos = [elig[0]]
        dist = np.linalg.norm(feat - feat[pos[0]], axis=1)
        while len(pos) < n_anchor:
            cand = [i for i in elig if all(abs(i - j) > 2 * off for j in pos)]
            nxt = max(cand, key=lambda i: dist[i])
            pos.append(nxt)
            dist = np.minimum(dist, np.linalg.norm(feat - feat[nxt], axis=1))
        pos.sort()
    groups = [{"g": k + 1, "anchor": fr[i], "frames": [fr[i - off], fr[i], fr[i + off]]} for k, i in enumerate(pos)]
    return {"scan": str(scan), "anchor_mode": mode, "n_anchor": n_anchor, "neighbour_offset": off,
            "n_scan_frames": len(fr), "groups": groups, "frames": sorted({f for g in groups for f in g["frames"]})}


def named_frames(scan: Path, areas: str | None, anchors: str | None, off: int) -> dict:
    """--areas "unit=a,b;unit2=c" / --frames "a,b,c": every anchor + its neighbours at -off / +off (scan frame order)."""
    fr = scan_frames(scan)
    pos = {f: i for i, f in enumerate(fr)}
    spec = []
    if areas:
        for part in (x for x in areas.split(";") if x.strip()):
            if "=" not in part:
                raise SystemExit(f"ERR --areas part '{part}' is not unit=frame,frame")
            unit, ids = part.split("=", 1)
            spec += [(unit.strip(), int(x)) for x in ids.split(",") if x.strip()]
    if anchors:
        spec += [("", int(x)) for x in anchors.split(",") if x.strip()]
    groups = []
    for unit, f in spec:
        if f not in pos or not (off <= pos[f] < len(fr) - off):
            raise SystemExit(f"ERR anchor frame {f} is not in the scan or has no neighbour at +-{off}")
        i = pos[f]
        g = {"g": len(groups) + 1, "anchor": f, "frames": [fr[i - off], f, fr[i + off]]}
        if unit:
            g["unit"] = unit
        groups.append(g)
    if not groups:
        raise SystemExit("ERR --areas / --frames named no anchor")
    return {"scan": str(scan), "anchor_mode": "named", "n_anchor": len(groups), "neighbour_offset": off,
            "n_scan_frames": len(fr), "groups": groups, "frames": sorted({f for g in groups for f in g["frames"]})}


def unit_means(areas: list[dict]) -> list[dict]:
    """Mean similarity per unit (groups that carry a 'unit'); [] when no group has one."""
    out = []
    for u in dict.fromkeys(a["unit"] for a in areas if a.get("unit")):
        mine = [a for a in areas if a.get("unit") == u]
        sims = [a["similarity"] for a in mine if isinstance(a.get("similarity"), (int, float))]
        out.append({"unit": u, "groups": [a["g"] for a in mine], "anchors": [a["anchor"] for a in mine],
                    "n_judged": len(sims), "n_failed": len(mine) - len(sims),
                    "mean_similarity": round(float(np.mean(sims)), 2) if sims else None})
    return out


# ---------------- 2. room + render ----------------
def harness_job(run: Path) -> Path | None:
    """Newest Blender job of a harness run (<run>/room/build/v<N>/blend/work/*.job.json of the highest N), else None."""
    if not (run / "room" / "state.json").is_file():
        return None
    vs = sorted((int(d.name[1:]), d) for d in (run / "room" / "build").glob("v*") if d.name[1:].isdigit())
    for _v, d in reversed(vs):
        jobs = sorted((d / "blend" / "work").glob("*.job.json"), key=lambda p: p.stat().st_mtime)
        if jobs:
            return jobs[-1]
    return None


def harness_render(argv: list[str]) -> None:
    """Sub-command run with the harness python: render the room of a harness Blender job at scan cameras.
    Same scene, settled pose, colours and light powers as the job (= what build_blend rendered for that version)."""
    ap = argparse.ArgumentParser(prog="visual_judge.py harness-render")
    ap.add_argument("--job", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--exposure", type=float, default=1.0)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO))
    from harness.runner import base
    sys.path.insert(0, str(base.base_src()))                   # src/ of this repository
    from harness.orchestrate import build_blend as bb
    lk = bb._look()
    job = json.loads(Path(a.job).read_text())
    vdir = Path(a.job).resolve().parents[2]                    # <run>/room/build/v<N>
    room, v = vdir.parents[1], int(vdir.name[1:])
    # the job's scene.npz is removed after the build: geometry = that version's scene.xml at its settled pose (what
    # build_blend.build read), colours / roughness / transmission = the values the job stored per surface name
    bb.install_flex_export()
    sc0 = bb.surfaces(vdir / "mjcf" / "scene.xml", np.load(room / "evidence" / "tests" / "_room" / f"settled_qpos.v{v}.npy"))
    look_of = {s["name"]: s for s in job["surfaces"]}
    # P4 writes the job, then s2.apply_blend_look adds to the SAME
    # version's scene.xml fixture emitters and replaces a surface by its photo-texture mesh "<name>__pbr" (the plane stays,
    # invisible). Same version = every job surface is in scene.xml or replaced by its "__pbr" mesh; added surfaces keep
    # their scene.xml look (build_blend.job_surfaces).
    names0 = {s["name"] for s in sc0["surfaces"]}
    lost = [s["name"] for s in job["surfaces"] if s["name"] not in names0 and s["name"] + "__pbr" not in names0]
    # the added fixture faces bring one "emission" light entry when no object of the room glows by itself: not another version
    added = [l for l in sc0["lights"] if l["name"] == "emission" and "emission" not in [x["name"] for x in job["lights"]]]
    if lost or [l["name"] for l in sc0["lights"] if not (added and l["name"] == "emission")] != [l["name"] for l in job["lights"]]:
        raise SystemExit(f"ERR scene.xml surfaces / lights are not the ones of the Blender job (not one version): lost {lost[:5]}")
    surf = bb.job_surfaces(sc0["surfaces"], job) if hasattr(bb, "job_surfaces") else \
        [dict(s, **{k: look_of[s["name"]][k] for k in ("albedo", "roughness", "transmission")}) for s in sc0["surfaces"]]
    powers = [j["powers"] for j in job["jobs"] if j.get("mode") == "rgb"]
    if not powers or any(p != powers[0] for p in powers):
        raise SystemExit("ERR the job's rgb renders do not share one set of light powers")
    powers = [dict(p, **{l["name"]: lk._unit(l) for l in added}) for p in powers]   # shown at its own brightness, as in a room with other glowing surfaces
    frames = [int(x) for x in a.frames.split(",")]
    cams = bb.scan_cameras(a.cameras, frames, [a.width, a.height])
    by = {int(c["frame"]): c for c in cams}
    miss = [f for f in frames if f not in by]
    if miss:
        raise SystemExit(f"ERR no scan camera for frames {miss} in {a.cameras}")
    cams = [dict(by[f], name=f"f{f}") for f in frames]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = {"surfaces": surf, "lights": sc0["lights"], "cameras": cams, "denoise": bool(job.get("denoise", False))}   # as the room's own job
    imgs = lk.render_jobs(sc, {}, [{"camera": c["name"], "mode": "rgb", "powers": powers[0]} for c in cams],
                          out / "harness_work", int(job.get("samples", 64)), tag="vj")
    for f, im in zip(frames, imgs):
        lk.write_png(out / f"render_{f:05d}.png", im, a.exposure)
    print("HARNESS RENDERS", len(frames))


def render_harness(job: Path, run: Path, frames: list[int], out: Path, w: int, h: int) -> None:
    todo = [f for f in frames if not (out / f"render_{f:05d}.png").exists()]
    if todo:
        if not HARNESS_PY:
            raise SystemExit("ERR ROOMTWIN_MUJOCO_PY is not set: fill it in config.env")
        inp = json.loads((run / "room" / "input" / "INPUT.json").read_text())
        exposure = 1.0
        for ln in (run / "settings.env").read_text().splitlines() if (run / "settings.env").is_file() else []:
            if ln.startswith("HARNESS_EXPOSURE="):
                exposure = float(ln.split("=", 1)[1])
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "MUJOCO_GL": "egl",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO),
               **{k: os.environ[k] for k in ("BLENDER_BIN", "ROOMTWIN_GPU", "LITEREALITY_TEXCACHE") if os.environ.get(k)}}
        r = subprocess.run([HARNESS_PY, str(Path(__file__).resolve()), "harness-render", "--job", str(job),
                            "--cameras", inp["cameras_json"], "--frames", ",".join(map(str, todo)), "--out", str(out),
                            "--width", str(w), "--height", str(h), "--exposure", str(exposure)],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise SystemExit("ERR harness render failed:\n" + r.stdout[-1500:] + r.stderr[-1500:])
    miss = [f for f in frames if not (out / f"render_{f:05d}.png").exists()]
    if miss:
        raise SystemExit(f"ERR renders missing for frames {miss}")



def find_room(room: Path, work: Path) -> Path:
    if room.is_file() and room.suffix.lower() == ".glb":
        return room
    if room.is_file() and room.suffix.lower() == ".blend":
        out = work / "room_from_blend.glb"
        if not out.exists():
            expr = f"import bpy; bpy.ops.export_scene.gltf(filepath={str(out)!r}, export_format='GLB')"
            r = subprocess.run([BLENDER, "-b", str(room), "--python-expr", expr], capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                raise SystemExit("ERR .blend -> GLB export failed:\n" + r.stdout[-800:] + r.stderr[-800:])
        return out
    if room.is_dir():
        for name in ("room_preview_recon", "room_preview"):
            for depth in range(5):
                hits = sorted(room.glob("/".join(["*"] * depth + ["realism_authoring", name, "Room.glb"])))
                if hits:
                    if len(hits) > 1:
                        raise SystemExit("ERR several rooms under the dir, name one:\n  " + "\n  ".join(map(str, hits)))
                    return hits[0]
    if room.is_file() and room.suffix.lower() == ".xml":
        out = work / "room_from_mjcf.glb"
        if not out.exists():
            mjcf_to_glb(room, work, out)
        return out
    raise SystemExit(f"ERR no room found at {room}")


def mjcf_to_glb(xml: Path, work: Path, out: Path) -> None:
    """MJCF -> GLB for the same Blender render path: the visual geoms (groups 0-2) at the model's initial pose, in world
    coordinates, colour = material rgba (a textured material = its texture's mean colour x rgba), alpha kept. No textures,
    no MuJoCo lights. The original is only read: a copy of the XML goes to <work>/mjcf_export/ (assets dir symlinked);
    `headlight active="false|true"` is rewritten to 0|1 in the copy when this host's MuJoCo refuses the original."""
    import mujoco
    import trimesh
    ex = work / "mjcf_export"
    ex.mkdir(parents=True, exist_ok=True)
    txt = xml.read_text()
    try:
        mujoco.MjModel.from_xml_path(str(xml))
        cp = xml
    except ValueError:
        cp = ex / "scene_copy.xml"
        cp.write_text(txt.replace('active="false"', 'active="0"').replace('active="true"', 'active="1"'))
        for d in {m for m in re.findall(r'(?:meshdir|texturedir|assetdir)="([^"]+)"', txt)}:
            if not (ex / d).exists() and (xml.parent / d).exists():
                (ex / d).symlink_to((xml.parent / d).resolve())
    m = mujoco.MjModel.from_xml_path(str(cp))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    G = mujoco.mjtGeom
    by_col: dict = {}
    for g in range(m.ngeom):
        if m.geom_group[g] > 2:
            continue
        mat = int(m.geom_matid[g])
        rgba = np.array(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g], float)
        if mat >= 0:
            tid = int(next((t for t in np.atleast_1d(m.mat_texid[mat]) if t >= 0), -1))
            if tid >= 0:
                n = int(m.tex_width[tid]) * int(m.tex_height[tid]) * int(m.tex_nchannel[tid])
                px = m.tex_data[m.tex_adr[tid]:m.tex_adr[tid] + n].reshape(-1, int(m.tex_nchannel[tid]))[:, :3]
                rgba[:3] = rgba[:3] * px.mean(0) / 255.0
        if rgba[3] <= 0.01:
            continue
        t, sz = int(m.geom_type[g]), m.geom_size[g]
        if t == G.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            tm = trimesh.Trimesh(v.copy(), f.copy(), process=False)
        elif t == G.mjGEOM_BOX:
            tm = trimesh.creation.box(extents=2 * sz)
        elif t == G.mjGEOM_SPHERE:
            tm = trimesh.creation.icosphere(subdivisions=2, radius=sz[0])
        elif t == G.mjGEOM_ELLIPSOID:
            tm = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            tm.apply_scale(sz)
        elif t == G.mjGEOM_CYLINDER:
            tm = trimesh.creation.cylinder(radius=sz[0], height=2 * sz[1], sections=24)
        elif t == G.mjGEOM_CAPSULE:
            tm = trimesh.creation.capsule(radius=sz[0], height=2 * sz[1], count=[12, 12])
        elif t == G.mjGEOM_PLANE:
            hx, hy = (sz[0] or 10.0), (sz[1] or 10.0)
            tm = trimesh.creation.box(extents=[2 * hx, 2 * hy, 1e-3])
        else:
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        tm.apply_transform(T)
        by_col.setdefault(tuple(np.round(rgba, 3)), []).append(tm)
    Z2Y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)   # MJCF z-up -> glTF y-up
    sc = trimesh.Scene()
    for k, (col, parts) in enumerate(sorted(by_col.items())):
        tm = trimesh.util.concatenate(parts)
        tm.apply_transform(Z2Y)
        tm.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=list(col), roughnessFactor=0.7, metallicFactor=0.0,
            alphaMode="BLEND" if col[3] < 0.99 else "OPAQUE", doubleSided=True))
        sc.add_geometry(tm, geom_name=f"col_{k:03d}")
    sc.export(str(out))
    (ex / "EXPORT_NOTE.txt").write_text(
        f"source {xml} (md5 {md5(xml)}), read only\nloaded copy {cp}\nvisual geoms groups 0-2 at the initial pose, "
        f"{len(by_col)} colours; colour = material rgba, textured material = texture mean x rgba; no textures, no MuJoCo lights\n")


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def render(glb: Path, scan: Path, frames: list[int], out: Path, w: int, h: int) -> None:
    sys.path.insert(0, str(TOOLS))
    try:
        import scene_compare
    except ImportError:
        raise SystemExit("ERR rendering a GLB / .blend / MJCF room needs tools/scene_compare.py, which is not part of this "
                         "repository; give a harness run dir as --room")
    scene_compare.render(glb, scan, frames, out, w, h, None, False)
    miss = [f for f in frames if not (out / f"render_{f:05d}.png").exists()]
    if miss:
        raise SystemExit(f"ERR renders missing for frames {miss}")


# ---------------- 3. pair sheets ----------------
def _upright(scan: Path, f: int) -> int:
    sys.path.insert(0, str(TOOLS))
    from render_qc import upright_rot
    return upright_rot(scan, f)


def _fit(im: Image.Image):
    s = min(PW / im.width, PH / im.height)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def build_sheet(scan: Path, rdir: Path, group: dict, title: str) -> tuple[Image.Image, dict]:
    """3 rows (frames), each photo | render. Returns the sheet and {frame: [x0, y0, x1, y1]} = pixel rect of the render."""
    n = len(group["frames"])
    ims = []
    for f in group["frames"]:
        rot = _upright(scan, f)
        ims.append((_fit(Image.open(scan / f"frame_{f:05d}.jpg").convert("RGB").rotate(-rot, expand=True)),
                    _fit(Image.open(rdir / f"render_{f:05d}.png").convert("RGB").rotate(-rot, expand=True))))
    cw = max(max(p.width, r.width) for p, r in ims)             # one cell width for the sheet (portrait scans = narrow)
    W = max(ML + cw + GAP + ML + cw + GAP, 1100)
    H = 40 + n * (MT + PH + GAP) + 26
    sh = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sh)
    d.text((ML, 8), title, fill="black", font=font(18, True))
    rects = {}
    for r, f in enumerate(group["frames"]):
        y = 40 + r * (MT + PH + GAP) + MT
        ph, rn = ims[r]
        x1, x2 = ML, ML + cw + GAP + ML
        sh.paste(ph, (x1, y))
        sh.paste(rn, (x2, y))
        d.text((x1, y - MT + 4), f"frame {f}  PHOTO (real room)", fill="black", font=font(18, True))
        d.text((x2, y - MT + 4), f"frame {f}  RENDER (built room)", fill=(170, 0, 0), font=font(18, True))
        d.rectangle([x2 - 1, y - 1, x2 + rn.width, y + rn.height], outline=(120, 120, 120))
        for t in range(0, 11, 2):                              # 0.0 .. 1.0 ticks outside the render (top + left)
            tx, ty = x2 + t / 10 * rn.width, y + t / 10 * rn.height
            d.line([tx, y - 5, tx, y - 1], fill="black")
            d.line([x2 - 5, ty, x2 - 1, ty], fill="black")
            d.text((x2 - 31, ty - 6 if 0 < t < 10 else (ty if t == 0 else ty - 12)), f"{t / 10:.1f}", fill="black", font=font(11))
        rects[str(f)] = [x2, y, x2 + rn.width, y + rn.height]
    return sh, rects


# ---------------- 4. Codex ----------------
PROMPT = """You are judging whether a BUILT 3D room looks like the REAL room it was reconstructed from.

The attached image is one sheet for one area of the room: {n} rows, one row per camera frame (frames {frames}; the frames
are neighbouring camera poses of the same area). In every row the LEFT image is the PHOTO of the real room and the RIGHT
image is the RENDER of the built room from exactly the same camera pose. The render uses flat white lighting, so ignore
overall brightness, shadows and image noise. Leave out people, robots and the lifts or stands that carry them, and loose
clutter (cables on the floor, bags, loose paper, packaging): the built room is meant to be without them, so never report
them as missing and do not judge them. Judge visual similarity of the room
itself: what is there, shape, size, where it stands, colour / material, how the area is laid out. Use the neighbouring
frames together: decide per area, not from one fragment.{scope}

Report every part of the RENDER that does not look like the PHOTO. Do NOT answer with object names only: for each
problem mark the REGION on the render where it shows. Box coordinates are normalised to the RENDER image of that frame
(x from 0.0 at its left edge to 1.0 at its right edge, y from 0.0 at its top to 1.0 at its bottom; tick marks 0.0-1.0
are printed on the top and left border of every render). For something missing in the render, box the place on the
render where it should be. Give one box for each frame in which the problem is visible.

Answer with JSON only (no prose, no code fence), exactly this shape:
{{"area": "<short description of which part of the room this is, in English>",
 "similarity": <integer 1-10, 10 = looks like the same room from this pose, 1 = unrecognisable>,
 "similarity_reason": "<one sentence, English>",
 "problems": [
   {{"frames": [<frame ids>],
     "boxes": [{{"frame": <frame id>, "box": [x0, y0, x1, y1]}}],
     "place": "<where in the room, as a place description in English, e.g. 'on the worktop left of the sink'>",
     "what_is_wrong": "<one of: missing | extra | wrong_shape | wrong_size | floating | wrong_material_colour | wrong_layout | other>",
     "detail": "<what the photo shows vs what the render shows, one or two sentences, English>",
     "severity": <1 | 2 | 3; 3 = changes how the room reads at a glance, 1 = small>}}
 ]{earlier_shape}}}
List the problems most severe first. If the area matches, return an empty "problems" list.{earlier_text}"""

EARLIER_SHAPE = """,
 "earlier": [{{"id": "<earlier region id>", "status": "<fixed | partly_fixed | not_fixed | cannot_tell>",
              "evidence": "<what the new render shows at that place now vs the photo, one sentence, English>"}}]"""

EARLIER_TEXT = """

SECOND TASK (verification of a fix). The SECOND attached image is the judge sheet of an EARLIER build of the same room
at the same frames: its render column carries red numbered boxes = the regions that were judged wrong then. For EVERY
earlier region listed below, look at the same place in the NEW render (first image) and the photo, and say whether the
problem is fixed, partly_fixed, not_fixed or cannot_tell. Judge the new render against the PHOTO, not against the
earlier render; "different from before" is not "fixed". Every listed id must appear once in "earlier".
Earlier regions:
{rows}"""


def codex_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_HOME")}
    if shutil.which("codex") is None:
        raise SystemExit("ERR no `codex` on PATH: install the Codex CLI and log in with `codex login`")
    if CODEX_HOME:
        env["CODEX_HOME"] = CODEX_HOME
    return env


def codex_call(prompt: str, images: list[Path], cwd: Path, raw: Path, timeout: int) -> dict:
    """One `codex exec` call. Writes raw (last message) + raw.jsonl (event stream). Returns the call record."""
    cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--sandbox", "read-only",
           "-c", 'approval_policy="never"', "-m", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
           "--cd", str(cwd), "-o", str(raw)]
    for im in images:
        cmd += ["-i", str(im)]
    cmd += ["--", "-"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, env=codex_env())
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -9, (e.stdout or b"").decode("utf8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    sec = round(time.time() - t0, 1)
    raw.with_suffix(".jsonl").write_text(out)
    usage = None
    for line in out.splitlines():
        if '"turn.completed"' in line:
            try:
                usage = json.loads(line).get("usage")
            except ValueError:
                pass
    return {"raw": raw.name, "rc": rc, "seconds": sec, "model": MODEL, "effort": EFFORT, "n_images": len(images),
            "usage": usage, "error": (err or out)[-600:] if rc != 0 else None}


def parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        a, b = t.find("{"), t.rfind("}")
        return json.loads(t[a:b + 1])


def _clean_box(b):
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b)
    return [round(min(x0, x1), 3), round(min(y0, y1), 3), round(max(x0, x1), 3), round(max(y0, y1), 3)]


# ---------------- 5. overlay + lists ----------------
def draw_judge(sheet: Image.Image, rects: dict, regions: list[dict], note: str) -> Image.Image:
    im = sheet.copy()
    d = ImageDraw.Draw(im)
    for rg in regions:
        for bx in rg["boxes"]:
            rc = rects.get(str(bx["frame"]))
            if not rc:
                continue
            w, h = rc[2] - rc[0], rc[3] - rc[1]
            x0, y0, x1, y1 = bx["box"]
            px = [rc[0] + x0 * w, rc[1] + y0 * h, rc[0] + x1 * w, rc[1] + y1 * h]
            d.rectangle(px, outline=(230, 0, 0), width=2 + rg["severity"])
            lab = rg["id"]
            tw = d.textlength(lab, font=font(18, True)) + 8
            d.rectangle([px[0], px[1], px[0] + tw, px[1] + 24], fill=(230, 0, 0))
            d.text((px[0] + 4, px[1] + 2), lab, fill="white", font=font(18, True))
    d.text((ML, im.height - 24), note, fill=(170, 0, 0), font=kfont(16))
    return im


def stack(images: list[Image.Image], header: str, cols: int = 5) -> Image.Image:
    """One PNG of all areas: a grid, `cols` area sheets per row (a single column of 10 areas would be ~20000 px tall)."""
    cw, ch = max(i.width for i in images), max(i.height for i in images)
    rows = -(-len(images) // cols)
    out = Image.new("RGB", (cw * min(cols, len(images)), 50 + rows * ch), "white")
    ImageDraw.Draw(out).text((ML, 10), header, fill="black", font=kfont(26))
    for k, i in enumerate(images):
        out.paste(i, ((k % cols) * cw, 50 + (k // cols) * ch))
    return out


def write_regions_md(path: Path, name: str, meta: dict, areas: list[dict], regions: list[dict], calls: dict) -> None:
    L = [f"# Visual judgement - {name}", "",
         f"- room: {meta['room']} (md5 {meta['room_md5']})",
         f"- photos: {meta['scan']}; {len(meta['frames'])} frames = {meta['n_anchor']} anchors + neighbours at +-{meta['neighbour_offset']} frames",
         f"- judge: Codex {MODEL} {EFFORT}, {calls['n_calls']} calls, {calls['seconds_sum']:.0f} s (sum), Codex login",
         "", "## Similarity per area (1-10)", "", "| area | frames | score | reason | problem regions |", "|---|---|---|---|---|"]
    for a in areas:
        ids = ", ".join(r["id"] for r in regions if r["g"] == a["g"]) or "-"
        L.append(f"| g{a['g']:02d} {('[' + a['unit'] + '] ') if a.get('unit') else ''}{a.get('area', '')} | {', '.join(map(str, a['frames']))} | {a.get('similarity', 'judge failed')} | {a.get('similarity_reason', a.get('error', ''))} | {ids} |")
    um = unit_means(areas)
    if um:
        L += ["", "## Similarity per unit (mean of the unit's areas)", "", "| unit | anchor frames | areas | mean score | problem regions (severity 3) |", "|---|---|---|---|---|"]
        for u in um:
            rs = [r for r in regions if r["g"] in u["groups"]]
            L.append(f"| {u['unit']} | {', '.join(map(str, u['anchors']))} | {u['n_judged']}" + (f" (+{u['n_failed']} failed)" if u["n_failed"] else "")
                     + f" | {u['mean_similarity'] if u['mean_similarity'] is not None else 'judge failed'} | {len(rs)} ({sum(r['severity'] == 3 for r in rs)}) |")
    if meta.get("scope"):
        L += ["", "## Scope of the judgement (text put into the prompt)", "", "> " + meta["scope"].replace("\n", "\n> ")]
    L += ["", f"## {len(regions)} problem regions (severity 3 = the room reads differently at a glance)", ""]
    for r in sorted(regions, key=lambda r: (-r["severity"], r["id"])):
        bx = "; ".join(f"f{b['frame']} [{b['box'][0]:.2f},{b['box'][1]:.2f},{b['box'][2]:.2f},{b['box'][3]:.2f}]" for b in r["boxes"])
        L.append(f"- **{r['id']}** (severity {r['severity']}, {KINDS.get(r['what_is_wrong'], r['what_is_wrong'])}) {r['place']} — {r['detail']} · region on the render: {bx}")
    path.write_text("\n".join(L) + "\n")


# ---------------- combine: photo | room A render | room B render, per area, with each room's regions ----------------
def combine(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="visual_judge.py combine")
    ap.add_argument("--dirs", nargs="+", required=True, help="judge dirs of the same frames (column order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--panel-h", type=int, default=420)
    a = ap.parse_args(argv)
    Js = [json.loads((Path(d) / "regions.json").read_text()) for d in a.dirs]
    if any(J["frames"] != Js[0]["frames"] for J in Js):
        raise SystemExit("ERR the judge dirs do not share the same frames")
    scan, groups, ph = Path(Js[0]["scan"]), Js[0]["groups"], a.panel_h
    cells = []
    for g in groups:
        rows = []
        for f in g["frames"]:
            rot = _upright(scan, f)
            ims = [Image.open(scan / f"frame_{f:05d}.jpg").convert("RGB").rotate(-rot, expand=True)]
            for d, J in zip(a.dirs, Js):
                im = Image.open(Path(d) / "renders" / f"render_{f:05d}.png").convert("RGB").rotate(-rot, expand=True)
                im = im.resize((int(im.width * ph / im.height), ph), Image.LANCZOS)
                dr = ImageDraw.Draw(im)
                for r in (r for r in J["regions"] if r["g"] == g["g"]):
                    for b in (b for b in r["boxes"] if b["frame"] == f):
                        x0, y0, x1, y1 = b["box"]
                        px = [x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height]
                        dr.rectangle(px, outline=(230, 0, 0), width=1 + r["severity"])
                        dr.rectangle([px[0], px[1], px[0] + dr.textlength(r["id"], font=font(12, True)) + 4, px[1] + 15], fill=(230, 0, 0))
                        dr.text((px[0] + 2, px[1] + 1), r["id"], fill="white", font=font(12, True))
                ims.append(im)
            ims[0] = ims[0].resize((int(ims[0].width * ph / ims[0].height), ph), Image.LANCZOS)
            rows.append((f, ims))
        cw = max(im.width for _, ims in rows for im in ims)
        cell = Image.new("RGB", (3 * 0 + (len(Js) + 1) * (cw + 6) + 6, 74 + len(rows) * (ph + 22)), "white")
        dr = ImageDraw.Draw(cell)
        ar = [next(x for x in J["areas"] if x["g"] == g["g"]) for J in Js]
        dr.text((6, 4), f"g{g['g']:02d} {('[' + g['unit'] + '] ') if g.get('unit') else ''}{ar[-1].get('area', '')}"[:60], fill="black", font=kfont(17))
        dr.text((6, 30), "photo", fill="black", font=kfont(14))
        for k, (J, x) in enumerate(zip(Js, ar)):
            dr.text((6 + (k + 1) * (cw + 6), 30), f"{J.get('label') or J['name']}"[:46], fill=(170, 0, 0), font=kfont(13))
            dr.text((6 + (k + 1) * (cw + 6), 50), f"similarity {x.get('similarity', '?')}/10 · {sum(r['g'] == g['g'] for r in J['regions'])} regions", fill=(170, 0, 0), font=kfont(14))
        for i, (f, ims) in enumerate(rows):
            y = 74 + i * (ph + 22)
            dr.text((6, y), f"frame {f}", fill="black", font=font(13, True))
            for k, im in enumerate(ims):
                cell.paste(im, (6 + k * (cw + 6), y + 18))
        cells.append(cell)
    cw, ch = max(c.width for c in cells), max(c.height for c in cells)
    nrow = -(-len(cells) // a.cols)
    out = Image.new("RGB", (cw * min(a.cols, len(cells)), 60 + nrow * ch), "white")
    ImageDraw.Draw(out).text((8, 12), a.title, fill="black", font=kfont(26))
    for k, c in enumerate(cells):
        out.paste(c, ((k % a.cols) * cw, 60 + (k // a.cols) * ch))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(a.out)
    print("WROTE", a.out, out.size)


# ---------------- main ----------------
def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "combine":
        return combine(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "harness-render":
        return harness_render(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", required=True, help="harness run dir (room/state.json); see above for other rooms")
    ap.add_argument("--areas", default=None, help='named units with anchor frames: "unit=a,b;unit2=c,d" (each anchor +- offset)')
    ap.add_argument("--frames", default=None, help="anchor frames a,b,c (each +- offset), no unit names")
    ap.add_argument("--scope", default=None, help="text (or @file) added to the judge prompt: what is built / what to judge")
    ap.add_argument("--scan", default=None, help="scan dir with frame_NNNNN.{jpg,json} (default: the --compare dir's scan)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True, help="output name prefix, e.g. judge_run1")
    ap.add_argument("--frames-from", default=None, help="judge dir whose frames.json is reused (same frames, no earlier-region questions)")
    ap.add_argument("--label", default="", help="plain label of the room for the judge sheets (not shown to the judge)")
    ap.add_argument("--compare", default=None, help="previous judge dir: same frames, each earlier region re-judged")
    ap.add_argument("--anchors", type=int, default=10)
    ap.add_argument("--offset", type=int, default=2)
    ap.add_argument("--anchor-mode", choices=("walk", "pose"), default="walk")
    ap.add_argument("--width", type=int, default=960, help="render size; harness-render: pixel count only, each scan camera takes its photo aspect (look.camera_wh)")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--parallel", type=int, default=3, help="Codex calls at the same time")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per Codex call")
    ap.add_argument("--only-groups", default=None, help="e.g. 1,4 (test use)")
    ap.add_argument("--skip-codex", action="store_true", help="frames + renders + pair sheets only (0 calls)")
    ap.add_argument("--mock", default=None, help="dir with raw_gNN.txt answers used instead of calling Codex (0 calls)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prog = out / "progress.txt"

    def log(msg):
        print(msg, flush=True)
        with open(prog, "a") as fh:
            fh.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")

    prev = Path(a.compare) if a.compare else None
    if prev:
        fj = json.loads((prev / "frames.json").read_text())
        prev_regions = json.loads((prev / "regions.json").read_text())["regions"]
        scan = Path(a.scan or fj["scan"])
        fj = dict(fj, compare_to=str(prev))
    elif a.frames_from:
        fj = json.loads((Path(a.frames_from) / "frames.json").read_text())
        scan = Path(a.scan or fj["scan"])
        fj = dict(fj, frames_from=str(a.frames_from))
        prev_regions = []
    else:
        if not a.scan:
            raise SystemExit("ERR --scan is required without --compare / --frames-from")
        scan = Path(a.scan)
        fj = named_frames(scan, a.areas, a.frames, a.offset) if (a.areas or a.frames) else choose_frames(scan, a.anchors, a.offset, a.anchor_mode)
        prev_regions = []
    if (prev or a.frames_from) and (a.areas or a.frames):
        raise SystemExit("ERR --areas / --frames cannot be combined with --compare / --frames-from (the frames come from that dir)")
    if a.scope:
        scope = Path(a.scope[1:]).read_text().strip() if a.scope.startswith("@") else a.scope.strip()
        if (prev or a.frames_from) and fj.get("scope") not in (None, scope):
            raise SystemExit("ERR --scope differs from the scope of the judge dir the frames come from (same prompt needed)")
        fj["scope"] = scope
    hjob = harness_job(Path(a.room)) if Path(a.room).is_dir() else None
    glb = hjob if hjob else find_room(Path(a.room), out)
    if hjob:
        fj.update(renderer="harness build_blend path (S11 render_jobs, Cycles; fitted lights and colours of the job)")
    else:
        fj.pop("renderer", None)
    fj.update(room=str(glb), room_md5=md5(glb), room_input=str(a.room), label=a.label, render=[a.width, a.height])
    (out / "frames.json").write_text(json.dumps(fj, indent=1))
    log(f"FRAMES {len(fj['frames'])} anchors {[g['anchor'] for g in fj['groups']]} room {glb}")

    rdir = out / "renders"
    if hjob:
        render_harness(hjob, Path(a.room), fj["frames"], rdir, a.width, a.height)
    else:
        render(glb, scan, fj["frames"], rdir, a.width, a.height)
    log(f"RENDERS done {len(fj['frames'])}")

    groups = fj["groups"]
    if a.only_groups:
        keep = {int(x) for x in a.only_groups.split(",")}
        groups = [g for g in groups if g["g"] in keep]
    (out / "pairs").mkdir(exist_ok=True)
    sheets, rects = {}, {}
    for g in groups:
        sh, rc = build_sheet(scan, rdir, g, f"area g{g['g']:02d}{' ' + g['unit'] if g.get('unit') else ''} · frames {g['frames']} · left photo, right render")
        sh.save(out / "pairs" / f"pair_g{g['g']:02d}.png")
        sheets[g["g"]], rects[g["g"]] = sh, rc
    (out / "pairs" / "rects.json").write_text(json.dumps(rects, indent=1))
    log(f"PAIRS done {len(groups)} sheets")
    if a.skip_codex:
        return

    rawdir = out / "raw"
    rawdir.mkdir(exist_ok=True)
    calls_path = out / "calls.json"
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else {"calls": []}

    def ask(g):
        raw = rawdir / f"raw_g{g['g']:02d}.txt"
        if raw.exists() and raw.stat().st_size > 20:
            return None
        earlier = [r for r in prev_regions if r["g"] == g["g"]]
        rows = "\n".join(f"- {r['id']}: frames {r['frames']}, {r['place']} — {r['what_is_wrong']}: {r['detail']}" for r in earlier)
        prompt = PROMPT.format(n=len(g["frames"]), frames=", ".join(map(str, g["frames"])),
                               scope=("\n\nSCOPE OF THIS JUDGEMENT. " + fj["scope"].replace("{unit}", g.get("unit", "")))
                               if fj.get("scope") else "",
                               earlier_shape=EARLIER_SHAPE if earlier else "",
                               earlier_text=EARLIER_TEXT.format(rows=rows) if earlier else "")
        (rawdir / f"prompt_g{g['g']:02d}.txt").write_text(prompt)
        if a.mock:
            raw.write_text((Path(a.mock) / raw.name).read_text())
            return {"raw": raw.name, "rc": 0, "seconds": 0.0, "mock": True}
        imgs = [out / "pairs" / f"pair_g{g['g']:02d}.png"]
        if earlier and (prev / "judge" / f"judge_g{g['g']:02d}.png").exists():
            imgs.append(prev / "judge" / f"judge_g{g['g']:02d}.png")
        rec = codex_call(prompt, imgs, out, raw, a.timeout)
        log(f"CODEX g{g['g']:02d} rc={rec['rc']} {rec['seconds']}s")
        return rec

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        for rec in ex.map(ask, groups):
            if rec:
                calls["calls"].append(rec)
    real = [c for c in calls["calls"] if not c.get("mock")]
    calls.update(n_calls=len(real), seconds_sum=round(sum(c["seconds"] for c in real), 1),
                 wall_seconds_last_pass=round(time.time() - t0, 1), model=MODEL, effort=EFFORT, wallet="Codex subscription")
    calls_path.write_text(json.dumps(calls, indent=1))

    areas, regions, earlier_out, n = [], [], [], 0
    for g in groups:
        raw = rawdir / f"raw_g{g['g']:02d}.txt"
        area = {"g": g["g"], "anchor": g["anchor"], "frames": g["frames"]}
        if g.get("unit"):
            area["unit"] = g["unit"]
        try:
            J = parse_json(raw.read_text())
        except Exception as e:  # noqa: BLE001 — a failed area stays a failed area in every output
            area["error"] = f"judge failed: {type(e).__name__} (raw/{raw.name})"
            areas.append(area)
            continue
        area.update(area=J.get("area", ""), similarity=J.get("similarity"), similarity_reason=J.get("similarity_reason", ""))
        areas.append(area)
        for p in J.get("problems", []):
            n += 1
            boxes = []
            for b in p.get("boxes", []):
                try:
                    if int(b["frame"]) in g["frames"]:
                        boxes.append({"frame": int(b["frame"]), "box": _clean_box(b["box"])})
                except (KeyError, TypeError, ValueError):
                    pass
            regions.append({"id": f"R{n}", "g": g["g"], "frames": [int(f) for f in p.get("frames", [])], "boxes": boxes,
                            "place": str(p.get("place", "")), "what_is_wrong": str(p.get("what_is_wrong", "other")),
                            "detail": str(p.get("detail", "")), "severity": int(p.get("severity", 2) or 2)})
        got = {str(e.get("id")): e for e in J.get("earlier", [])}
        for r in (r for r in prev_regions if r["g"] == g["g"]):
            e = got.get(r["id"])
            earlier_out.append({"id": r["id"], "g": r["g"], "frames": r["frames"], "place": r["place"],
                                "what_was_wrong": r["what_is_wrong"], "detail_before": r["detail"],
                                "status": e.get("status", "cannot_tell") if e else "no_answer",
                                "evidence": e.get("evidence", "") if e else ""})
    meta = {k: fj.get(k) for k in ("room", "room_md5", "room_input", "label", "scan", "frames", "groups", "n_anchor", "neighbour_offset", "scope", "renderer")}
    (out / "regions.json").write_text(json.dumps({"name": a.name, **meta, "model": MODEL, "effort": EFFORT,
                                                  "areas": areas, "units": unit_means(areas), "regions": regions}, indent=1, ensure_ascii=False))
    (out / "judge").mkdir(exist_ok=True)
    js = []
    for g in groups:
        ar = next(x for x in areas if x["g"] == g["g"])
        note = (f"{a.label + ' · ' if a.label else ''}similarity {ar.get('similarity', '?')}/10 · red = regions judged wrong"
                if "error" not in ar else "JUDGE FAILED for this area")
        j = draw_judge(sheets[g["g"]], rects[g["g"]], [r for r in regions if r["g"] == g["g"]], note)
        j.save(out / "judge" / f"judge_g{g['g']:02d}.png")
        js.append(j)
    sims = [x["similarity"] for x in areas if isinstance(x.get("similarity"), (int, float))]
    head = (f"{a.name} [{a.label}] — photo | render at the same scan pose, {len(fj['frames'])} frames; red = regions judged wrong by "
            f"Codex {MODEL} {EFFORT}; mean similarity {np.mean(sims):.1f}/10" if sims else f"{a.name} — no area judged")
    stack(js, head).save(out / f"{a.name}_judge_sheet.png")
    write_regions_md(out / "regions.md", a.name, meta, areas, regions, calls)
    log(f"JUDGE done areas {len(areas)} failed {sum('error' in x for x in areas)} regions {len(regions)} "
        f"calls {calls['n_calls']} seconds {calls['seconds_sum']}")

    if prev:
        cnt = {}
        for e in earlier_out:
            cnt[e["status"]] = cnt.get(e["status"], 0) + 1
        (out / "compare.json").write_text(json.dumps({"previous": str(prev), "counts": cnt, "earlier": earlier_out},
                                                     indent=1, ensure_ascii=False))
        L = [f"# Fix check - {a.name} vs earlier judgement {prev.name}", "",
             "Earlier problem regions " + str(len(earlier_out)) + ": " + ", ".join(f"{STATUS.get(k, 'no answer')} {v}" for k, v in sorted(cnt.items())),
             "", "| earlier region | frames | place | earlier problem | now | evidence (new render vs photo) |", "|---|---|---|---|---|---|"]
        for e in earlier_out:
            L.append(f"| {e['id']} | {', '.join(map(str, e['frames']))} | {e['place']} | {KINDS.get(e['what_was_wrong'], e['what_was_wrong'])}: {e['detail_before']} | {STATUS.get(e['status'], 'no answer')} | {e['evidence']} |")
        L += ["", f"Problem regions of the new judgement: {len(regions)} (regions.md)"]
        (out / "compare.md").write_text("\n".join(L) + "\n")
        log(f"COMPARE done {cnt}")


if __name__ == "__main__":
    main()
