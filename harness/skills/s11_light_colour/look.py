"""harness/skills/s11_light_colour/look.py - S11 light / colour match.

photos + cameras + the SETTLED source version -> lights (power in W), surface albedo (and transmission) in physical
units, fitted on Blender Cycles renders. Fit logic: twin/look/{fit,regions,cameras}.py;
the renderer is Cycles instead of MuJoCo (MuJoCo: no area light, no transmission, no GI).
Order rule (else later physics edits would leave the fitted look stale):
the fit runs only on a version physics has settled - gate() / state_patch go through harness.state.store
(look_may_start; a look write on an unsettled version is refused by the single writer).
One source: the same scene dict (geometry + albedo + lights) feeds every render; the fitted numbers are
written once to state objects[].look / lights (readers build_blend, build_mjcf).
Radiometry: Cycles renders are scene-linear and linear in the light powers, so image = sum_k P_k x basis_k(albedo);
powers are solved by non-negative least squares on region means, albedos by bounded gains photo / render with fresh
renders each round (interreflection is measured, not assumed). A round that does not lower the region error is
reverted (an edit that does not lower the error is not kept).
What cannot be known from photos alone: the split between light power and albedo needs an anchor (known lights, or
known albedo of some surface) and absolute W needs the capture exposure; without them values are marked estimated.
0 model calls. Runs in the MuJoCo python; Blender is a child process (same memory scope, GPU $ROOMTWIN_GPU, default 0).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

BLENDER = os.environ.get("BLENDER_BIN") or "blender"     # Blender 5.x
BLENDER = shutil.which(BLENDER) or BLENDER
HERE = Path(__file__).resolve().parent
GPU = os.environ.get("ROOMTWIN_GPU") or "0"
SAMPLES = 96
UNIT_W = 100.0                # power of a basis render (point light W, sun W/m^2 x 0.01, ambient x 0.01)
ALBEDO_RANGE = (0.02, 0.98)
GAIN_ROUND = (0.25, 4.0)      # per albedo round
ROUNDS = 6
CONVERGED = 0.01              # stop when every gain is within 1 % of 1
MIN_PIX, ERODE = 30, 2
EXPOSURE_KEY = "s11_exposure"
CLIP_LEVEL, CLIP_SHARE = 0.97, 0.04   # [arbitrary] render op: exposure lowered only when > 4 % of the pixels pass 0.97
LIGHT_SCALE = (0.02, 20.0)    # fit_scene: bounds of a light term's scale relative to its start
COLOUR_ROUNDS = 5             # fit_scene: at most (each bounded by twin/look fit.GAIN_BOUNDS 0.5-2; stops on no drop)
WHITE = 0.85                  # [arbitrary] fit_scene white anchor: albedo of the brightest fitted surfaces
LIGHT_PRIOR = 0.3             # [arbitrary] fit_scene: pull of a light scale toward 1 (twin/look default 0.02 lets a lamp no region needs fall to the bound)
PASSES = 2                    # fit_scene: lights -> colours, then once more on the fitted colours
FIT_FRAMES_N = 12             # [arbitrary] fit frames picked by pick_fit_frames
FIT_PICK_CAND = 60            # [arbitrary] candidate frames for that pick (allowed frames, evenly thinned)
FIT_PICK_WH = (160, 120)      # [arbitrary] id-render size of the pick (only unit pixel counts are read)
FIT_PICK_MIN_SHARE = 0.005    # [arbitrary] a colour unit counts as seen in a frame from this share of the picture
LEVEL_FIT_MAX = 20            # [arbitrary] level frames read by each fit level render (more only cost time)
GAIN_PX_MAX = 20000           # [arbitrary] pixels per colour unit read by robust_gains (evenly thinned)
ANCHOR_PCT = 0.95             # [arbitrary] ... read at this pixel-weighted percentile of the fitted units


class LookRefused(RuntimeError):
    pass


# ---------------------------------------------------------------- colour
def srgb_encode(x):
    x = np.clip(np.asarray(x, float), 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1 / 2.4) - 0.055)


def srgb_decode(u8):
    v = np.asarray(u8, float) / 255.0
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


# The ONE display transform of every radiance <-> picture step (render PNG, fit error, fit photos, level). A plain
# clip(sRGB(x)) has no tone curve, so the range of spot lamps clips to white and the walls are fitted far too dark.
# Reinhard global operator (Reinhard et al. 2002, L / (1 + L)) on Rec.709 luminance (hue kept), then sRGB. A
# photo is already a display picture: display_decode is the exact inverse (luminance capped at TONE_PHOTO_MAX, a clipped
# photo pixel carries no radiance), so fit (photo vs render) and render (PNG) use the same curve.
TONE = "reinhard_luminance"      # standard global operator; numpy only (Blender AgX would need the OCIO path of Blender)
LUM709 = np.array([0.2126, 0.7152, 0.0722])
TONE_PHOTO_MAX = 0.98            # [arbitrary] display luminance where a photo pixel is taken as clipped (same 0.98 as photo_stats "blown")


def luminance(x):
    return np.asarray(x, float)[..., :3] @ LUM709


def tone(x):
    """scene-linear rgb -> tone-mapped linear rgb (0..1 luminance): rgb * 1 / (1 + L)."""
    x = np.clip(np.asarray(x, float), 0, None)
    return x / (1.0 + luminance(x))[..., None]


def untone(y):
    """inverse of tone: rgb / (1 - L_display), L_display capped at TONE_PHOTO_MAX."""
    y = np.clip(np.asarray(y, float), 0, None)
    return y / (1.0 - np.minimum(luminance(y), TONE_PHOTO_MAX))[..., None]


def display_encode(x):
    """scene-linear radiance -> display value 0..1 (tone curve, then sRGB). Owner of every radiance -> picture step."""
    return np.clip(srgb_encode(tone(x)), 0, 1)


def display_decode(u8):
    """display picture (8-bit photo or render PNG) -> scene-linear radiance (exact inverse of display_encode)."""
    return untone(srgb_decode(u8))


def level_ratio(photos_lin, renders_lin):
    """The common lamp factor k that gives the renders the photos' median LUMINANCE (photos display_decode'd).
    tone and sRGB rise with luminance, so the same median holds on display luminance (up to sRGB's per-channel step).
    Readers: fit_scene (start level + level after each colour round) and build_blend.base_powers."""
    pl = np.concatenate([luminance(p).ravel() for p in photos_lin])
    rl = np.concatenate([luminance(r).ravel() for r in renders_lin])
    return float(np.median(pl) / max(float(np.median(rl)), 1e-9))


def unreliable_frames(cameras_json):
    """Frames (str) the scan flags as pose_unreliable (video/: camera "source"."pose"
    starting with "pose_unreliable", or a true "pose_unreliable" key). Empty when the scan carries no such flag.
    Readers: build_blend.level_frames, pick_fit_frames."""
    out = set()
    for c in json.loads(Path(cameras_json).read_text()).get("cameras", []):
        src = c.get("source") if isinstance(c.get("source"), dict) else {}
        if c.get("pose_unreliable") is True or str(src.get("pose", "")).startswith("pose_unreliable"):
            out.add(str(int(c["frame"])))
    return out


def write_png(path, linear, exposure):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    u8 = np.clip(np.rint(display_encode(linear * exposure) * 255), 0, 255).astype(np.uint8)
    info = PngInfo()
    info.add_text(EXPOSURE_KEY, repr(float(exposure)))
    Image.fromarray(u8).save(path, pnginfo=info)
    Path(str(path) + ".json").write_text(json.dumps({EXPOSURE_KEY: float(exposure)}) + "\n")
    return u8


def render_exposure(images):
    """One exposure for all cameras of a render op: 1 (radiance = pixel value, so a copy of the PNG that lost its
    text chunk still reads right) unless more than CLIP_SHARE of the pixels would clip - then just low enough that
    CLIP_SHARE do (lamp glints stay clipped; the fit leaves clipped pixels out)."""
    v = np.concatenate([display_encode(im).max(2).ravel() for im in images.values()])
    q = float(np.quantile(v, 1.0 - CLIP_SHARE))
    return 1.0 if q <= CLIP_LEVEL else CLIP_LEVEL / q


def read_png(path):
    """-> (linear radiance, exposure, exposure_known). The exposure the render op used is read from the PNG text
    chunk or the sidecar <png>.json; a photo without either is taken at exposure 1 (absolute W then = estimated)."""
    from PIL import Image
    im = Image.open(path)
    exp = im.text.get(EXPOSURE_KEY) if hasattr(im, "text") else None
    if exp is None and Path(str(path) + ".json").exists():
        exp = json.loads(Path(str(path) + ".json").read_text()).get(EXPOSURE_KEY)
    known = exp is not None
    e = float(exp) if known else 1.0
    return display_decode(np.asarray(im.convert("RGB"))) / e, e, known


def clipped_mask(path):
    """Photo pixels with any channel at the 8-bit top (>= 250): no radiance can be read there."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).max(2) >= 250


# ---------------------------------------------------------------- scene dict
def box_mesh(center, size):
    c, h = np.asarray(center, float), np.asarray(size, float) / 2
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h + c
    F = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    return V, np.array(F, int)


def look_at(pos, target):
    """World-from-camera rotation (camera looks -z, y up; world z up)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.999 else np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f], 1)


def scene_from_room(room):
    """Room spec "look_room/1" -> scene dict {"surfaces": [{"name", "V", "F"}], "lights", "cameras"}."""
    surfaces = []
    for s in room["surfaces"]:
        if s.get("type", "box") != "box":
            raise ValueError(f"surface type {s.get('type')!r} not supported in look_room/1")
        V, F = box_mesh(s["center"], s["size"])
        surfaces.append({"name": s["name"], "V": V, "F": F})
    lights = [{"name": l["name"], "type": l.get("type", "point"), "pos": list(l.get("pos", (0, 0, 0))),
               "dir": list(l.get("dir", (0, 0, -1)))} for l in room["lights"]]
    cams = [{"name": c["name"], "pos": list(c["pos"]), "R": look_at(c["pos"], c["lookat"]).tolist(),
             "fov_y_deg": float(c["fov_deg"]), "wh": [int(c["wh"][0]), int(c["wh"][1])]} for c in room["cameras"]]
    return {"surfaces": surfaces, "lights": lights, "cameras": cams}


def _unit(light):
    """Power of a basis render: lamp W (point / spot), sun W/m^2 x 0.01, ambient / emission strength x 0.01; times
    the light's relative start strength when the scene file gives one."""
    return (UNIT_W if light["type"] in ("point", "spot") else UNIT_W * 0.01) * float(light.get("rel", 1.0))


# ---------------------------------------------------------------- Blender
def render_jobs(scene, look, jobs, work_dir, samples=SAMPLES, tag="r"):
    """jobs = [{"camera", "mode": "rgb" | "id", "powers": {light: W}}] -> list of arrays (rgb: float32 HxWx3
    scene-linear; id: int32 HxW surface index). look = {"albedo": {name: rgb}, "roughness"?, "transmission"?,
    "specular"?, "metallic"?}; a surface with "face_albedo" (n_faces x 3, linear) is drawn with those colours; a
    camera may carry "clip_start" (m); scene "denoise" True = Cycles denoiser on (renders for looking, never for a fit).
    Blender runs as a child of this process: start this process inside a memory-limited scope when RAM is tight."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    n = len(list(work.glob(f"{tag}_*.job.json")))
    arrs, surf = {}, []
    for i, s in enumerate(scene["surfaces"]):
        arrs[f"v{i}"], arrs[f"f{i}"] = np.asarray(s["V"], np.float32), np.asarray(s["F"], np.int32)
        a = look.get("albedo", {}).get(s["name"], s.get("albedo", (0.5, 0.5, 0.5)))
        fa = s.get("face_albedo")                              # one colour per triangle (a mesh's texture): drawn as it is
        if fa is not None and len(fa) == len(arrs[f"f{i}"]):
            arrs[f"c{i}"] = np.clip(np.asarray(fa, np.float32), 0, 1)
        if s.get("uv") is not None and s.get("texture"):               # image texture (blend_render draws it)
            arrs[f"u{i}"] = np.asarray(s["uv"], np.float32)
        surf.append({"i": i, "name": s["name"], "albedo": [float(np.clip(v, 0, 1)) for v in a],
                     "face_albedo": f"c{i}" in arrs, "texture": s.get("texture") if f"u{i}" in arrs else None,
                     "normal": s.get("normal") if f"u{i}" in arrs else None,
                     "specular": float(look.get("specular", {}).get(s["name"], s.get("specular", 0.0))),
                     "metallic": float(look.get("metallic", {}).get(s["name"], s.get("metallic", 0.0))),
                     "emission": float(s.get("emission", 0.0)), "smooth": bool(s.get("smooth", False)),
                     "roughness": float(look.get("roughness", {}).get(s["name"], s.get("roughness", 1.0))),
                     "transmission": float(look.get("transmission", {}).get(s["name"], s.get("transmission", 0.0)))})
    npz = work / f"{tag}_{n:03d}.scene.npz"
    np.savez(npz, **arrs)
    outs = [str(work / f"{tag}_{n:03d}_{k:03d}.npy") for k in range(len(jobs))]
    job = {"scene_npz": str(npz), "surfaces": surf, "lights": scene["lights"], "cameras": scene["cameras"],
           "samples": samples, "device": "GPU", "denoise": bool(scene.get("denoise", False)),   # picture renders only (a fit never sets it)
           "jobs": [{**j, "out": o} for j, o in zip(jobs, outs)]}
    jp = work / f"{tag}_{n:03d}.job.json"
    jp.write_text(json.dumps(job))
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "CUDA_VISIBLE_DEVICES": GPU}
    log = work / f"{tag}_{n:03d}.blender.log"
    with open(log, "w") as lf:
        p = subprocess.run([str(BLENDER), "-b", "--factory-startup", "--python", str(HERE / "blend_render.py"), "--", str(jp)],
                           stdout=lf, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0 or not all(Path(o).exists() for o in outs):
        raise RuntimeError(f"Blender render failed (exit {p.returncode}); log {log}")
    res = [np.load(o) for o in outs]
    for o in outs:
        os.remove(o)
    os.remove(npz)
    return res


def render_room(scene, look, work_dir, samples=SAMPLES):
    """-> {camera: linear image}. look["lights"] = [{"name", "power_W"}]."""
    pw = {l["name"]: float(l["power_W"]) for l in look.get("lights", [])}
    jobs = [{"camera": c["name"], "mode": "rgb", "powers": pw} for c in scene["cameras"]]
    return dict(zip([c["name"] for c in scene["cameras"]], render_jobs(scene, look, jobs, work_dir, samples)))


# ---------------------------------------------------------------- regions + fit
def surface_regions(scene, work_dir):
    """Per camera: surface-index image and the eroded mask of every surface with >= MIN_PIX pixels."""
    from scipy.ndimage import binary_erosion
    ids = render_jobs(scene, {}, [{"camera": c["name"], "mode": "id"} for c in scene["cameras"]], work_dir, tag="id")
    regs = []
    for c, seg in zip(scene["cameras"], ids):
        for i in np.unique(seg[seg >= 0]):
            m = binary_erosion(seg == i, iterations=ERODE)
            if m.sum() >= MIN_PIX:
                regs.append({"camera": c["name"], "surface": int(i), "mask": m})
    return regs, dict(zip([c["name"] for c in scene["cameras"]], ids))


def _means(images, regs):
    return np.array([images[r["camera"]][r["mask"]].mean(0) for r in regs])


def region_error(pred_lin, photo_lin):
    """Mean absolute difference of region means in 8-bit sRGB levels at exposure 1."""
    return float(np.mean(np.abs(display_encode(pred_lin) - display_encode(photo_lin)) * 255.0)) if len(pred_lin) else float("nan")


def solve_powers(basis_means, target_means, fixed_means=None):
    """Non-negative least squares for light powers: target ~= fixed + sum_k P_k basis_k (region x channel rows).
    basis_means (K, n, 3) per unit power."""
    from scipy.optimize import nnls
    A = np.stack([b.ravel() for b in basis_means], 1)
    y = target_means.ravel() - (0 if fixed_means is None else fixed_means.ravel())
    return nnls(A, y)[0]


def fit_room(scene, photos_lin, known, start, work_dir, samples=SAMPLES, rounds=ROUNDS, invalid=None):
    """photos_lin {camera: linear image}. known = {"lights": [{"name", "power_W"}]} and / or {"albedo": {name: rgb}}.
    invalid {camera: bool HxW} = photo pixels that carry no radiance (clipped): left out of every region.
    -> {"albedo", "lights", "error_before", "error_after", "rounds", "estimated", "log"}."""
    names = [s["name"] for s in scene["surfaces"]]
    kl = {l["name"]: float(l["power_W"]) for l in (known or {}).get("lights", [])}
    ka = {k: [float(x) for x in v] for k, v in (known or {}).get("albedo", {}).items()}
    start = start or {}
    alb = {n: list(ka.get(n, start.get("albedo", {}).get(n, (0.5, 0.5, 0.5)))) for n in names}
    sp = {l["name"]: float(l["power_W"]) for l in start.get("lights", [])}
    pw = {l["name"]: kl.get(l["name"], sp.get(l["name"], _unit(l))) for l in scene["lights"]}
    free_l = [l for l in scene["lights"] if l["name"] not in kl]
    free_a = [n for n in names if n not in ka]
    regs, _ = surface_regions(scene, work_dir)
    if invalid:
        for r in regs:
            r["mask"] = r["mask"] & ~invalid[r["camera"]]
        regs = [r for r in regs if r["mask"].sum() >= MIN_PIX]
    if not regs:
        raise LookRefused("no surface region of >= MIN_PIX pixels in any camera")
    T = _means(photos_lin, regs)
    cams = [c["name"] for c in scene["cameras"]]
    log, best = [], None

    def full(alb_, pw_):
        jobs = [{"camera": c, "mode": "rgb", "powers": pw_} for c in cams]
        return _means(dict(zip(cams, render_jobs(scene, {"albedo": alb_}, jobs, work_dir, samples))), regs)

    cur = full(alb, pw)
    err0 = region_error(cur, T)
    best = (err0, dict(alb), dict(pw))
    for rnd in range(rounds):
        if free_l:                                              # powers: linear, exact for the current albedo
            jobs = [{"camera": c, "mode": "rgb", "powers": {l["name"]: _unit(l)}} for l in free_l for c in cams]
            if kl:
                jobs += [{"camera": c, "mode": "rgb", "powers": kl} for c in cams]
            imgs = render_jobs(scene, {"albedo": alb}, jobs, work_dir, samples)
            nb = len(free_l) * len(cams)
            B = [_means(dict(zip(cams, imgs[k * len(cams):(k + 1) * len(cams)])), regs) / _unit(l) for k, l in enumerate(free_l)]
            fixed = _means(dict(zip(cams, imgs[nb:])), regs) if kl else None
            P = solve_powers(B, T, fixed)
            for l, p in zip(free_l, P):
                pw[l["name"]] = float(p)
            cur = sum(p * b for p, b in zip(P, B)) + (0 if fixed is None else fixed)
        gmax = 0.0
        if free_a:                                              # albedo: pooled gain photo / render per surface
            if not free_l:
                cur = full(alb, pw)
            for i, n in enumerate(names):
                rows = [k for k, r in enumerate(regs) if r["surface"] == i]
                if n not in free_a or not rows:
                    continue
                w = np.array([regs[k]["mask"].sum() for k in rows], float)[:, None]
                g = np.clip((T[rows] * w).sum(0) / np.maximum((cur[rows] * w).sum(0), 1e-9), *GAIN_ROUND)
                alb[n] = [float(v) for v in np.clip(np.asarray(alb[n]) * g, *ALBEDO_RANGE)]
                gmax = max(gmax, float(np.abs(g - 1).max()))
        cur = full(alb, pw)
        err = region_error(cur, T)
        log.append({"round": rnd, "error": err, "max_gain_step": gmax})
        if err < best[0]:
            best = (err, dict(alb), dict(pw))
        elif rnd > 0:                                           # no drop: revert to the best state and stop
            log[-1]["reverted"] = True
            break
        if not free_a or gmax < CONVERGED:
            break
    err, alb, pw = best
    unseen = [n for i, n in enumerate(names) if n in free_a and not any(r["surface"] == i for r in regs)]
    return {"albedo": alb, "lights": [{"name": l["name"], "power_W": pw[l["name"]]} for l in scene["lights"]],
            "error_before": err0, "error_after": err, "rounds": len(log), "log": log, "unseen_surfaces": unseen,
            "estimated": bool((free_l and free_a and not kl and not ka) or unseen)}


# ---------------------------------------------------------------- MuJoCo scene -> scene dict (settled version)
def _prim(gtype, size, mj):
    T = mj.mjtGeom
    if gtype == int(T.mjGEOM_BOX):
        return box_mesh((0, 0, 0), 2 * size[:3])
    if gtype == int(T.mjGEOM_PLANE):
        sx, sy = (size[0] or 20.0), (size[1] or 20.0)
        return np.array([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]], float), np.array([[0, 1, 2], [0, 2, 3]])
    from scipy.spatial import ConvexHull
    if gtype in (int(T.mjGEOM_SPHERE), int(T.mjGEOM_ELLIPSOID)):
        r = size[:3] if gtype == int(T.mjGEOM_ELLIPSOID) else np.full(3, size[0])
        u, v = np.meshgrid(np.linspace(0, np.pi, 17), np.linspace(0, 2 * np.pi, 32, endpoint=False), indexing="ij")
        V = np.c_[(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()] * r
    elif gtype in (int(T.mjGEOM_CYLINDER), int(T.mjGEOM_CAPSULE)):
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring = np.c_[np.cos(a) * size[0], np.sin(a) * size[0]]
        V = np.r_[np.c_[ring, np.full(32, -size[1])], np.c_[ring, np.full(32, size[1])]]
    else:
        return None
    h = ConvexHull(V)
    F = h.simplices.copy()
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, V[F[:, 0]] - V.mean(0)) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


def scene_from_mujoco(scene_xml, qpos=None):
    """Visual geoms (alpha > 0, group < 3) AND flex surfaces (cloth triangles, soft-volume shell, at their posed
    vertices) of a MuJoCo scene at qpos (default qpos0) as world-space surfaces; "geom_ids"[i] = geom id of
    surface i (-1 for a flex). Base colour = material rgba (x mean texture colour) or geom / flex rgba;
    transmission = 1 - alpha; emission = the material's. Each surface carries its colour-fit unit "group" =
    (top-level body, material) - or (top-level body, own colour) without a material, the single geom when it
    hangs on the world, the flex itself - and "mat" (material id, -1 none) for the fallback gain.
    MJCF lights keep what the file says: type (spot with cutoff / point / directional), castshadow, diffuse colour
    and relative strength; a light with zero diffuse is no lamp (its ambient goes to the one "ambient" term, with
    the headlight when active); emissive materials make one "emission" term."""
    import mujoco as mj
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    if qpos is not None:
        d.qpos[:] = qpos
    mj.mj_forward(m, d)

    def tex_mean(mat):
        try:
            t = np.asarray(m.mat_texid[mat]).ravel()
            tid = int(t[1 if t.size > 1 else 0]) if mat >= 0 else -1
            if tid < 0:
                return 1.0
            n = int(m.tex_height[tid]) * int(m.tex_width[tid]) * int(m.tex_nchannel[tid])
            tex = m.tex_data[m.tex_adr[tid]:m.tex_adr[tid] + n].reshape(-1, int(m.tex_nchannel[tid]))[:, :3]
            return srgb_decode(tex).mean(0)
        except Exception:  # noqa: BLE001
            return 1.0

    surfaces, geom_ids = [], []
    for g in range(m.ngeom):
        mat = int(m.geom_matid[g])
        rgba = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).astype(float)
        if rgba[3] <= 0 or int(m.geom_group[g]) >= 3:
            continue
        if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
            i = int(m.geom_dataid[g])
            V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(float)
            F = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]].astype(int)
        else:
            pm = _prim(int(m.geom_type[g]), m.geom_size[g].astype(float), mj)
            if pm is None:
                continue
            V, F = pm
        col = rgba[:3] * tex_mean(mat)
        uvtex = _uv_texture(m, g, mat, scene_xml)                  # textured mesh -> per-corner UV + texture PNG
        root = int(m.body_rootid[m.geom_bodyid[g]])
        group = (f"b{root}|m{mat}" if mat >= 0 else
                 (f"b{root}|c" + ",".join(f"{v:.3f}" for v in rgba[:3])) if root > 0 else f"g{g}")
        Vw = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        surfaces.append({"name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f"geom{g}", "V": Vw, "F": F,
                         "albedo": [float(v) for v in np.clip(col, *ALBEDO_RANGE)], "transmission": float(1 - rgba[3]),
                         "roughness": 0.6, "emission": float(m.mat_emission[mat]) if mat >= 0 else 0.0,
                         "group": group, "mat": mat})
        if uvtex is not None:
            surfaces[-1]["uv"], surfaces[-1]["texture"] = uvtex
        geom_ids.append(g)
    for i in range(m.nflex):
        mat = int(m.flex_matid[i])
        rgba = (m.mat_rgba[mat] if mat >= 0 else m.flex_rgba[i]).astype(float)
        if rgba[3] <= 0:
            continue
        a, n = int(m.flex_vertadr[i]), int(m.flex_vertnum[i])
        if int(m.flex_dim[i]) == 2:
            e0, en = int(m.flex_elemdataadr[i]), int(m.flex_elemnum[i])
            F = np.asarray(m.flex_elem[e0:e0 + 3 * en], int).reshape(-1, 3)
        elif int(m.flex_dim[i]) == 3:
            s0, sn = int(m.flex_shelldataadr[i]), int(m.flex_shellnum[i])
            F = np.asarray(m.flex_shell[s0:s0 + 3 * sn], int).reshape(-1, 3)
        else:
            continue
        surfaces.append({"name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i) or f"flex{i}",
                         "V": np.asarray(d.flexvert_xpos[a:a + n], float), "F": F,
                         "albedo": [float(v) for v in np.clip(rgba[:3] * tex_mean(mat), *ALBEDO_RANGE)],
                         "transmission": float(1 - rgba[3]), "roughness": 0.9, "emission": 0.0, "smooth": True,
                         "two_sided": int(m.flex_dim[i]) == 2, "group": f"flex{i}", "mat": -1})
        geom_ids.append(-1)
    hl = m.vis.headlight
    amb = float(np.mean(hl.ambient) + np.mean(hl.diffuse)) if int(hl.active) else 0.0
    lamps = []
    for k in range(m.nlight):
        if hasattr(m, "light_active") and not bool(m.light_active[k]):
            continue
        amb += float(np.mean(m.light_ambient[k]))
        dif = m.light_diffuse[k].astype(float)
        if dif.max() <= 0:
            continue
        lt = int(m.light_type[k]) if hasattr(m, "light_type") else (1 if bool(getattr(m, "light_directional", np.zeros(m.nlight))[k]) else 0)
        cut = float(m.light_cutoff[k])
        kind = "sun" if lt == 1 else ("spot" if lt == 0 and cut < 180 else "point")
        lamps.append({"name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_LIGHT, k) or f"light{k}", "type": kind,
                      "pos": d.light_xpos[k].tolist(), "dir": d.light_xdir[k].tolist(), "cutoff_deg": min(cut, 90.0),
                      "colour": (dif / dif.max()).tolist(), "rel": float(dif.mean()), "shadow": bool(m.light_castshadow[k])})
    top = max([l["rel"] for l in lamps], default=1.0)
    for l in lamps:
        l["rel"] /= top
    # ambient start next to a lamp of relative strength 1: MuJoCo's ambient a and diffuse d light a surface alike;
    # a 100 W Cycles lamp at 2 m gives about 0.2 of a world strength 1 (no ambient in the file: the same 0.2)
    lights = [{"name": "ambient", "type": "ambient", "rel": 0.2 * (amb / top if amb > 0 and lamps else 1.0)}] + lamps
    if any(s["emission"] > 0 for s in surfaces):
        lights.append({"name": "emission", "type": "emission", "rel": 1.0})
    return {"surfaces": surfaces, "lights": lights, "cameras": [], "geom_ids": geom_ids, "model": m}


def _uv_texture(m, g, mat, scene_xml):
    """(per-corner UV in Blender convention (n_faces, 3, 2), texture PNG path) of a mesh geom whose material has an
    RGB texture and whose mesh has texcoords; else None. The PNG is MuJoCo's own texture data (rows top-first), written
    once per texture next to the scene (_tex_cache/); MuJoCo's texcoord v counts from the top row -> Blender v = 1 - v."""
    import mujoco as mj
    from PIL import Image
    if mat < 0 or int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_MESH):
        return None
    t = np.asarray(m.mat_texid[mat]).ravel()
    tid = int(t[1 if t.size > 1 else 0])
    mi = int(m.geom_dataid[g])
    if tid < 0 or int(m.mesh_texcoordnum[mi]) == 0:
        return None
    d = Path(scene_xml).parent / "_tex_cache"
    d.mkdir(exist_ok=True)
    p = d / f"tex{tid}.png"
    if not p.is_file():
        h, w, c = int(m.tex_height[tid]), int(m.tex_width[tid]), int(m.tex_nchannel[tid])
        Image.fromarray(np.ascontiguousarray(m.tex_data[m.tex_adr[tid]:m.tex_adr[tid] + h * w * c].reshape(h, w, c)[..., :3])).save(p)
    fa, fn = int(m.mesh_faceadr[mi]), int(m.mesh_facenum[mi])
    tc = m.mesh_texcoord[m.mesh_texcoordadr[mi]:m.mesh_texcoordadr[mi] + m.mesh_texcoordnum[mi]]
    uv = tc[m.mesh_facetexcoord[fa:fa + fn]].astype(np.float32)
    uv[..., 1] = 1.0 - uv[..., 1]
    return uv, str(p)


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def camera_wh(c, wh):
    """The render size of ONE scan camera (a fixed 4:3 size would narrow the field of view of a 16:9 photo and squash
    the photo itself) = the aspect of its own image (width / height in the camera's orientation, as cameras.json gives them =
    load_photo's orientation) at the pixel count of the configured size wh: H = round(sqrt(W0 * H0 / a)), W = round(H * a). A camera of the configured
    aspect keeps wh exactly (a 4:3 scan at 640x480 stays 640x480). -> (W, H)."""
    W0, H0 = int(wh[0]), int(wh[1])
    a = float(c.width) / float(c.height)
    if abs(a - W0 / H0) < 1e-6:
        return W0, H0
    H = max(1, int(round(np.sqrt(W0 * H0 / a))))
    return max(1, int(round(H * a))), H


def cameras_from_scan(cams, wh):
    """twin/look ScanCamera list -> scene cameras; wh = the configured render size, each camera's own size = camera_wh
    (its photo aspect at wh's pixel count), stored as camera "wh" - the ONE size every reader takes (blend_render,
    load_photo callers, pixel shares). MuJoCo camera frame = Blender's."""
    out = []
    for c in cams:
        W, H = camera_wh(c, wh)
        if c.fovy is not None:
            fov, shift = float(c.fovy), (0.0, 0.0)
        else:
            sy = H / c.height
            fov = float(np.degrees(2 * np.arctan(H / (2 * c.fy * sy))))
            cx, cy = c.cx * W / c.width, c.cy * H / c.height
            shift = (float(-(cx - W / 2) / max(W, H)), float((cy - H / 2) / max(W, H)))
        out.append({"name": c.name, "frame": c.frame, "pos": [float(v) for v in c.pos], "R": _quat_mat(c.quat).tolist(),
                    "fov_y_deg": fov, "wh": [int(W), int(H)], "shift": shift})
    return out


class _Region:
    def __init__(self, frame, label, kind, mask, source="auto"):
        self.frame, self.label, self.kind, self.mask, self.source = frame, label, kind, mask, source


def propose_regions(R, frame, sidx, groups, photo8, render8):
    """Automatic regions (no picks): one per colour-fit unit (surface "group", flex surfaces included) seen in this
    view, filtered on the photo side like a pick (twin/look regions.refine: luminance window, erosion, percentile
    trim). kind "neutral" (light fit + colour fit) = low saturation in photo AND render and an even photo
    luminance; else "colour" (colour fit only: a coloured or patterned surface says nothing sure about the lamps)."""
    out = []
    gi = np.where(sidx >= 0, np.asarray(groups)[np.clip(sidx, 0, None)], -1)
    lum = photo8.astype(np.float32).mean(2)
    for k in np.unique(gi[gi >= 0]):
        base = gi == k
        if base.sum() < R.PROPOSE_MIN_PIX:
            continue
        ph_sat = (photo8.max(2).astype(np.float32) - photo8.min(2))[base]
        rd_sat = (render8.max(2).astype(np.float32) - render8.min(2))[base]
        neutral = bool(np.median(ph_sat) < R.NEUTRAL_SAT and np.median(rd_sat) < R.NEUTRAL_SAT)
        mask, why = R.refine(base, photo8, neutral=neutral)
        if why != "ok" or mask.sum() < R.PROPOSE_MIN_PIX:
            continue
        if neutral and float(lum[mask].std()) > R.PROPOSE_MAX_STD:
            neutral = False
        out.append(_Region(frame, int(k), "neutral" if neutral else "colour", mask))
    return out


def robust_gains(samples, bounds):
    """Per colour unit (medians, because a pooled sum ratio is dominated by lamp-lit pixels and makes walls far too dark)
    gain = median(photo) / median(render) per channel over the unit's unclipped pixels (thinned to GAIN_PX_MAX),
    bounded like twin/look fit.pooled_gains. samples: key -> [(photo px Nx3, render px Nx3, n)] -> key -> gain (3,)."""
    out = {}
    for key, rows in samples.items():
        P = np.concatenate([r[0] for r in rows]); Rn = np.concatenate([r[1] for r in rows])
        if len(P) > GAIN_PX_MAX:
            idx = np.linspace(0, len(P) - 1, GAIN_PX_MAX).astype(int)
            P, Rn = P[idx], Rn[idx]
        pm, rm = np.median(P, 0), np.median(Rn, 0)
        out[key] = np.clip(np.where(rm > 1e-6, pm / np.maximum(rm, 1e-6), 1.0), *bounds)
    return out


def pick_fit_frames(scene_xml, cameras_json, allowed, k, work_dir, qpos=None):
    """Frames for the colour fit spread over the whole scan by what they SEE (frames picked by object coverage can all
    sit in one corner; the walls and the ceiling then keep the default colour) - one id render of the candidates (allowed frames evenly thinned to FIT_PICK_CAND, at
    FIT_PICK_WH), then greedy: the frame that adds the most colour units not seen yet (walls / floor / ceiling / every
    object surface group alike; seen = >= FIT_PICK_MIN_SHARE of the picture), ties by the new units' picture share,
    then by distance in the walk to the frames already picked; never two frames within 2 of each other.
    -> (sorted frames, info)."""
    from litereality_agent.twin.look.cameras import load_cameras
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    bad = unreliable_frames(cameras_json)                                  # never fit on a flagged pose
    allowed = {int(f) for f in allowed if str(int(f)) not in bad}
    scans = [c for c in load_cameras(cameras_json) if int(c.frame) in allowed]
    step = max(1, -(-len(scans) // FIT_PICK_CAND))
    scans = scans[::step]
    scene = scene_from_mujoco(scene_xml, qpos)
    scene.pop("model"), scene.pop("geom_ids")
    scene["cameras"] = cameras_from_scan(scans, FIT_PICK_WH)               # per camera "wh" (photo aspect)
    surf = scene["surfaces"]
    gk = sorted({s.get("group", s["name"]) for s in surf})
    groups = np.array([gk.index(s.get("group", s["name"])) for s in surf])
    ims = render_jobs(scene, {}, [{"camera": c["name"], "mode": "id"} for c in scene["cameras"]], work, tag="pick")
    seen_by = []
    for c, im in zip(scans, ims):
        im = np.asarray(im)
        cnt = np.bincount(groups[im[im >= 0].astype(int)], minlength=len(gk)) / float(im.shape[0] * im.shape[1])
        seen_by.append((int(c.frame), {int(u): float(cnt[u]) for u in np.flatnonzero(cnt >= FIT_PICK_MIN_SHARE)}))
    picked, covered = [], set()
    while len(picked) < int(k):
        best = None
        for f, sb in seen_by:
            if any(abs(f - g) <= 2 for g in picked):
                continue
            new = set(sb) - covered
            score = (len(new), round(sum(sb[u] for u in new), 3), min([abs(f - g) for g in picked] or [0]))
            if best is None or score > best[0]:
                best = (score, f, sb)
        if best is None:
            break
        picked.append(best[1])
        covered |= set(best[2])
    every = set().union(*[set(sb) for _, sb in seen_by]) if seen_by else set()
    return sorted(picked), {"rule": "pick_fit_frames: greedy new colour units over an id render of the candidates",
                            "candidates": len(scans), "units": len(gk), "units_seen_by_candidates": len(every),
                            "units_seen_by_pick": len(covered), "k": int(k)}


def fit_scene(scene_xml, cameras_json, picks_json, render_wh, work_dir, samples=SAMPLES, qpos=None, fit_lights=True, level=None):
    """Light and colour fit on Cycles. (1) one exposure scale so the start render has the photos' level on the regions (the
    scan record carries no exposure: ARKit frame json / metadata.json / JPEG EXIF have none);
    (2) light scales by bounded robust least squares on the neutral regions (twin/look/fit.py) - the image is
    linear in the powers, so the fitted image is the weighted sum of the basis renders; (3) colour gains per
    colour-fit unit (surface "group"; a unit no region sees takes its material's pooled gain) with a fresh render
    each round; a round that does not lower the region error is reverted. White anchor: when the fitted albedos
    press against the top (WHITE), all albedos are scaled down and all powers up by the same factor - photos
    cannot split power x albedo, a painted white wall is about 0.8.
    -> {"renders_npz", "look_json", "error_before", "error_after_lights", "error_after", ...}; powers are relative
    to the unknown exposure (marked estimated).
    fit_lights False (the caller's S11 version is not admitted, so a light fit would not be applied): step (2)
    is skipped - every lamp keeps the source's relative strength and only common factors move them (exposure, white
    anchor, level), so the colours are fitted under exactly the lighting the picture render uses (build_blend
    fit_lighting); look.json "lights_fitted" says which. level (build_blend.level_input: whole-scan frames
    {"cameras", "photos", "frames"}): the common lamp level (exposure at the start, the level after each colour round)
    is median(photo) / median(render) over THOSE frames (the rule of build_blend.base_powers) instead of the fit
    regions - the fit frames see part of the room only. An emission term is a surface's own radiance in the photos'
    linear units (emission 1 = its colour at full brightness) and is never scaled by those common factors."""
    from litereality_agent.twin.look import fit as F
    from litereality_agent.twin.look import regions as R
    from litereality_agent.twin.look.cameras import load_cameras, load_photo
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    W, H = int(render_wh[0]), int(render_wh[1])
    scans = load_cameras(cameras_json)
    scene = scene_from_mujoco(scene_xml, qpos)
    m, gids = scene.pop("model"), np.array(scene.pop("geom_ids"))
    scene["cameras"] = cameras_from_scan(scans, (W, H))
    cn = [c["name"] for c in scene["cameras"]]
    frame = {c["name"]: c["frame"] for c in scene["cameras"]}
    cwh = {c["name"]: c["wh"] for c in scene["cameras"]}                    # each camera's own render size
    photo = {c.name: load_photo(c, *cwh[c.name]) for c in scans}
    plin = {k: display_decode(v) for k, v in photo.items()}
    surf = scene["surfaces"]
    names = [s["name"] for s in surf]
    gkeys = sorted({s.get("group", s["name"]) for s in surf})
    groups = np.array([gkeys.index(s.get("group", s["name"])) for s in surf])
    gmat = {gkeys.index(s.get("group", s["name"])): int(s.get("mat", -1)) for s in surf}
    sidx = dict(zip(cn, render_jobs(scene, {}, [{"camera": c, "mode": "id"} for c in cn], work, tag="id")))
    seg = {c: np.where(sidx[c] >= 0, gids[np.clip(sidx[c], 0, None)], -1) for c in cn}       # geom id per pixel (flex -1)
    alb = {s["name"]: list(s["albedo"]) for s in surf}
    pw = {l["name"]: _unit(l) for l in scene["lights"]}
    lsamp = max(16, int(samples) // 4)                         # basis renders: only region means are read

    def render(alb_, pw_):
        return dict(zip(cn, render_jobs(scene, {"albedo": alb_}, [{"camera": c, "mode": "rgb", "powers": pw_} for c in cn], work, samples)))

    def u8(img):
        return np.clip(np.rint(display_encode(img) * 255), 0, 255).astype(np.uint8)

    has_emis = "emission" in pw

    def common(pw_, k):
        """one common factor on the lamps (and on the emission term only while lamps are fitted - the old rule)"""
        return {n: (v if (n == "emission" and not fit_lights) else v * k) for n, v in pw_.items()}

    def level_of(alb_, pw_):
        """median(photo) / median(render) over the whole-scan level frames (one render of them)"""
        lc = level_cams
        imgs = render_jobs(dict(scene, cameras=lc), {"albedo": alb_}, [{"camera": c["name"], "mode": "rgb", "powers": pw_} for c in lc],
                           work, lsamp, tag="lvl")
        return level_ratio([level["photos"][c["name"]] for c in lc], imgs)      # luminance median (display-consistent)

    # the fit rounds read at most LEVEL_FIT_MAX of the level frames (evenly thinned, to keep the fit short)
    level_cams = (level["cameras"][::max(1, -(-len(level["cameras"]) // LEVEL_FIT_MAX))] if level else [])

    lin0 = render(alb, pw)
    s_med = level_ratio([plin[c] for c in cn], [lin0[c] for c in cn])
    picks = json.loads(Path(picks_json).read_text()) if picks_json else None
    if isinstance(picks, dict):
        picks = picks.get("picks", picks.get("regions"))
    regions, skipped = [], []
    by_frame = {frame[c]: c for c in cn}
    if picks is not None:
        for p in picks:
            c = by_frame.get(str(p["frame"]))
            if c is None:
                skipped.append({"frame": str(p["frame"]), "why": "frame not in cameras.json"})
                continue
            reg, why = R.from_pick(m, p, seg[c], photo[c])
            (regions.append((c, reg)) if reg is not None else skipped.append({"frame": str(p["frame"]), "why": why}))
    else:
        for c in cn:
            regions += [(c, r) for r in propose_regions(R, frame[c], sidx[c], groups, photo[c], u8(lin0[c] * s_med))]
    if not regions:
        raise LookRefused(f"no usable region ({len(skipped)} skipped)")
    P8 = np.array([F.region_mean(photo[c], r.mask) for c, r in regions])
    photo_clip = {c: np.asarray(photo[c])[..., :3].max(-1) >= 250 for c in cn}       # same top as clipped_mask
    Plin = np.array([plin[c][r.mask].mean(0) for c, r in regions])

    def rmeans(imgs):
        return np.array([imgs[c][r.mask].mean(0) for c, r in regions])

    def err(imgs8):
        return F.region_error(np.array([F.region_mean(imgs8[c], r.mask) for c, r in regions]), P8)

    # 1. exposure: the start render gets the photos' level on the regions themselves
    s0 = level_of(alb, pw) if level else float(Plin.sum() / max(rmeans(lin0).sum(), 1e-9))
    pw = common(pw, s0)
    before = {c: u8(lin0[c] * s0) for c in cn}
    out = {"renderer": "Blender Cycles", "size": [W, H], "regions": len(regions), "skipped_regions": skipped,
           "regions_neutral": sum(1 for _, r in regions if r.kind == "neutral"),
           "error_before": err(before), "start_exposure_scale": s0,
           "level": ({"frames": [str(x) for x in level["frames"]], "rule": "median photo / median render over these frames"} if level
                     else {"rule": "fit regions"})}
    neutral = [i for i, (c, r) in enumerate(regions) if r.kind == "neutral"] or list(range(len(regions)))

    def fit_lights_(alb, pw):
        """basis per light term at its current power, bounded robust fit of the scales on the neutral regions
        (linear space x 255); the fitted image = weighted sum of the basis (linear in the powers)."""
        jobs = [{"camera": c, "mode": "rgb", "powers": {l["name"]: pw[l["name"]]}} for l in scene["lights"] for c in cn]
        imgs = render_jobs(scene, {"albedo": alb}, jobs, work, lsamp)
        basis = {l["name"]: dict(zip(cn, imgs[k * len(cn):(k + 1) * len(cn)])) for k, l in enumerate(scene["lights"])}
        Bm = np.array([[basis[l["name"]][regions[i][0]][regions[i][1].mask].mean(0) * 255.0 for l in scene["lights"]] for i in neutral])
        lf = F.fit_light_scales(np.zeros_like(Plin[neutral]), Bm, Plin[neutral] * 255.0, bounds=LIGHT_SCALE, prior=LIGHT_PRIOR)
        wl = {l["name"]: float(w) for l, w in zip(scene["lights"], lf["w"])}
        lin = {c: sum(wl[n] * basis[n][c] for n in wl) for c in cn}          # linear in the powers: no new render
        return {n: pw[n] * wl[n] for n in pw}, lin

    members = {k: [names[i] for i in np.flatnonzero(groups == k)] for k in range(len(gkeys))}
    lin = render(alb, pw) if (has_emis and not fit_lights) else {c: lin0[c] * s0 for c in cn}
    best = (out["error_before"], dict(alb), before, dict(pw))
    rounds, anchor, light_errors = [], 1.0, []
    for pass_no in range(PASSES if fit_lights else 1):
        # 2. lights (pass 2: again on the fitted colours - the first light fit ran on the file's colours)
        if fit_lights:
            pw2, lin2 = fit_lights_(alb, pw)
            e = err({c: u8(lin2[c]) for c in cn})
        else:                                                           # lamps not fitted: the start lighting stays
            pw2, lin2, e = pw, lin, err({c: u8(lin[c]) for c in cn})
        light_errors.append(e)
        if not fit_lights:
            pass
        elif e < best[0]:
            pw, lin = pw2, lin2
            best = (e, dict(alb), {c: u8(lin[c]) for c in cn}, dict(pw))
        elif pass_no == 0:
            out["lights_reverted"] = True                               # revert rule
        else:
            break
        # 3. colours: gain photo / render per colour-fit unit in linear space, fresh render each round
        dropped = False
        for _ in range(COLOUR_ROUNDS):
            samp, msamp = {}, {}
            for c, r in regions:
                gi = groups[np.clip(sidx[c], 0, None)]
                # pixels clipped in the photo or in the render carry no ratio - left out
                inside = r.mask & (sidx[c] >= 0) & ~photo_clip[c] & (display_encode(lin[c]).max(-1) < TONE_PHOTO_MAX)
                for k in np.unique(gi[inside]):
                    sub = inside & (gi == k)
                    row = (plin[c][sub], lin[c][sub], int(sub.sum()))
                    samp.setdefault(int(k), []).append(row)
                    if gmat[int(k)] >= 0:
                        msamp.setdefault(gmat[int(k)], []).append(row)
            gains, mgains = robust_gains(samp, F.GAIN_BOUNDS), robust_gains(msamp, F.GAIN_BOUNDS)
            want = {}                                                        # unclipped albedo each fitted unit asks for
            for k in range(len(gkeys)):
                g = gains.get(k, mgains.get(gmat[k]) if gmat[k] >= 0 else None)
                if g is None:
                    continue
                for n in members[k]:
                    want[n] = np.asarray(alb[n]) * g
            px = {int(k): sum(r[2] for r in rows) for k, rows in samp.items()}
            tops = np.array([[np.max(want[members[k][0]]), px[k]] for k in px])
            order = np.argsort(tops[:, 0])
            top = float(tops[order, 0][min(np.searchsorted(np.cumsum(tops[order, 1]), ANCHOR_PCT * tops[:, 1].sum()), len(order) - 1)])
            k_anchor = max(top / WHITE, 1.0)                                # > 1: the lamps are too weak for these surfaces
            anchor *= k_anchor
            pw = common(pw, k_anchor)
            alb = {n: [float(v) for v in np.clip(np.asarray(want.get(n, alb[n])) / k_anchor, *ALBEDO_RANGE)] for n in alb}
            lin = render(alb, pw)
            # changed albedos change the bounced light of the whole room: put the level back on the regions (the image
            # is linear in the powers, so one common factor on every power needs no new render)
            k_level = level_of(alb, pw) if level else float(Plin.sum() / max(rmeans(lin).sum(), 1e-9))
            pw = common(pw, k_level)
            lin = render(alb, pw) if (has_emis and not fit_lights) else {c: lin[c] * k_level for c in cn}
            cur8 = {c: u8(lin[c]) for c in cn}
            e = err(cur8)
            rounds.append(e)
            if e < best[0]:
                best, dropped = (e, dict(alb), cur8, dict(pw)), True
            else:
                break                                                        # no drop: keep the best state (revert)
        alb, pw = dict(best[1]), dict(best[3])
        if not dropped:
            break
    out["error_after_lights"] = light_errors[0]

    e, alb, cur8, pw = best
    seen = {int(k) for c, r in regions for k in np.unique(groups[np.clip(sidx[c], 0, None)][r.mask & (sidx[c] >= 0)])}
    unseen = sorted(n for k in range(len(gkeys)) if k not in seen for n in members[k])
    out.update(error_after=e, colour_round_errors=rounds, light_pass_errors=light_errors, white_anchor_scale=anchor, colour_units=len(gkeys),
               colour_units_seen=len(seen))
    npz = work / "renders.npz"
    np.savez_compressed(npz, **{f"after_{frame[c]}": cur8[c] for c in cn}, **{f"before_{frame[c]}": before[c] for c in cn})
    look = {"lights": [{"name": l["name"], "type": l["type"], "pos": l.get("pos"), "power_W": pw[l["name"]],
                        "colour": l.get("colour", [1.0, 1.0, 1.0])} for l in scene["lights"]],
            "albedo": alb, "transmission": {s["name"]: s["transmission"] for s in surf if s["transmission"] > 0},
            "unseen_surfaces": unseen,
            "surface_units": {n: {"mat": int(surf[i].get("mat", -1)), "px": int(sum((sidx[c] == i).sum() for c in cn))}
                              for i, n in enumerate(names)},
            "power_provenance": "prior_estimated (photo exposure unknown: powers are relative to it)",
            "lights_fitted": bool(fit_lights), **out}
    (work / "look.json").write_text(json.dumps(look, sort_keys=True, indent=1) + "\n")
    out.update(renders_npz=str(npz), look_json=str(work / "look.json"))
    return out


# ---------------------------------------------------------------- state
def gate(room_dir):
    """P4 may start only on a version physics has settled (store.look_may_start). Raises LookRefused."""
    from harness.state import store
    st = store.load(room_dir)
    if not store.look_may_start(st):
        raise LookRefused(f"look refused: settled.on_version {(st.get('settled') or {}).get('on_version')} != "
                          f"room.version {st['room']['version']} - run P3 (settle) on this version first")
    return st


def main_material(look, surfaces):
    """Material id that shows most of an object in the fit views (look["surface_units"]: pixels per surface over
    the fit cameras; nothing seen -> most surfaces). None when the look carries no units. Readers: state_patch,
    orchestrate/build_blend.build (which surfaces take the object's one albedo)."""
    u = look.get("surface_units") or {}
    tot = {}
    for s in surfaces:
        if s in u:
            t = tot.setdefault(u[s]["mat"], [0, 0])
            t[0] += int(u[s]["px"]); t[1] += 1
    return max(tot, key=lambda k: tuple(tot[k])) if tot else None


def state_patch(look, surface_to_object=None, evidence_id=None, refit_objects=None):
    """Patch for store.apply_patch(room, "look", ...): lights (whole list, fitted once per room) and
    objects[].look.{albedo, roughness, transmission}. The object's albedo = pixel-weighted mean over the surfaces
    of its MAIN material (main_material; parts of another material - basin, hob, handles - do not move it and keep
    their own colour in build_blend); without surface units, the mean over all its surfaces. refit_objects = only
    these objects are written: an object's look is refitted only when its settled shape / place changed."""
    patch = [{"path": ["lights"], "value": [
        {"type": l.get("type", "point"), **({"pose": [[1, 0, 0, l["pos"][0]], [0, 1, 0, l["pos"][1]], [0, 0, 1, l["pos"][2]], [0, 0, 0, 1]]} if l.get("pos") else {}),
         "power_W": float(l["power_W"]), "colour": [1.0, 1.0, 1.0], **({"evidence_id": evidence_id} if evidence_id else {})}
        for l in look["lights"]]}]
    per = {}
    for s, obj in (surface_to_object or {}).items():
        if s in look["albedo"] and (refit_objects is None or obj in refit_objects):
            per.setdefault(obj, []).append(s)
    for obj, ss in sorted(per.items()):
        mm, u = main_material(look, ss), look.get("surface_units") or {}
        sm = [s for s in ss if mm is None or u.get(s, {}).get("mat") == mm]
        w = np.array([u.get(s, {}).get("px", 0) for s in sm], float)
        w = w if w.sum() > 0 else np.ones(len(sm))
        patch.append({"path": ["objects", obj, "look", "albedo"],
                      "value": [float(v) for v in np.average([look["albedo"][s] for s in sm], axis=0, weights=w)]})
        tr = [look.get("transmission", {}).get(s, 0.0) for s in ss]
        patch.append({"path": ["objects", obj, "look", "transmission"], "value": float(np.mean(tr))})
    return patch
