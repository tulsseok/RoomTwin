"""S11 look: one tileable PBR material per surface group from ONE clean photo crop (photo pixels
are never projected onto the surfaces directly: a projection bake smears in novel views).
1. exemplars: groups = shell floor / each wall ('shell/<Wall>[_k]') / ceiling + materials of large objects (root body category in
   LARGE_CATS), of which only TILE_KINDS (shell groups) are kept. A metric texel (texel_grid) is clean in a frame iff photo depth agrees, the MuJoCo segmentation at that pixel is the
   texel's own geom (not an edge), person mask off, no highlight, cos >= COS_CROP, z <= Z_MAX; clutter blobs (luminance > CL_K MAD)
   unclean. Largest clean square in one chart over the candidate frames = the exemplar (frame + window recorded).
2. tiles: cyclic image quilting (Efros & Freeman 2001, wrap-around overlaps + min-error cut) to a TILE_M square at the exemplar's
   metric texel; level = record rgb_linear (mean of the linear tile); normal from the exemplar height [estimated]; roughness = nearest
   set of the local Poly Haven texture folder ($LITEREALITY_TEXCACHE, default ~/.litereality_texcache); no exemplar -> that set.
Output <out>/tiles.json (reader: s2_part_mjcf.program.texture_rows -> look_linear.json rows -> program.mjcf_textures (MJCF) and
orchestrate.build_blend.surfaces (Blender)). 0 model calls. Every number is a stated [arbitrary] parameter."""
import json, os, re, time
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image
from scipy import ndimage
from harness.skills.s11_light_colour import texel_grid as TG

log = lambda *a: print(time.strftime('%H:%M:%S'), "[s11.pbr]", *a, flush=True)
lumw = np.array([0.2126, 0.7152, 0.0722], np.float32)
LIB_DIR = os.environ.get("LITEREALITY_TEXCACHE") or str(Path.home() / ".litereality_texcache")

CROP_TEXEL = {"shell": 0.0025, "obj": 0.002}
COARSE_TEXEL = 0.03
N_FR = 16
HL_MAX = 0.92
COS_CROP = 0.5
Z_MAX = 3.5
CL_K, CL_BLOB = 4.0, 30
MIN_SIDE = {"shell": 0.15, "obj": 0.08}
MAX_SIDE = 0.8
TILE_M = {"shell": 0.6, "obj": 0.4}
BAD_MAX = 0.02
A_MIN_OBJ = 0.08
LARGE_CATS = ("Storage", "Sofa", "Bed", "Mattress", "Rug", "Table", "Chair", "Blanket")
SEG_WH = (480, 360)
# Every SHELL group (floor, ceiling, each wall) gets a real library set chosen by MATERIAL CLASS (shell_classes: one agent look at
# 2-3 clean photo crops of the group), recoloured to the group's own photo colour. No photo pixels are tiled: a crop can hold a
# thing the model does not have (a keyboard on a table, switch plates, a panel joint), and tiling repeats it over the surface.
# Object groups stay off for the same reason.
TILE_KINDS = ("shell",)
VIEWS_N = 3                # [arbitrary] clean photo crops per group shown to the material reader (distinct frames)
SHELL_CALLS_MAX = 12       # [arbitrary] material-reader calls per room (groups are batched to stay under it)
SHELL_TOKENS = ("wall", "brick", "plaster", "stucco", "concrete", "ceiling", "floor", "plank", "laminate", "tile", "tiles", "parquet",
                "linoleum", "carpet", "terrazzo", "slab", "panels", "wood", "oak", "rubber", "paint", "corrugated")
COURSE_M = {"brick": 0.07, "plank": 0.18, "laminate": 0.18, "panels": 0.18}   # [arbitrary priors: brick course 0.065-0.075 m,
#                                                                                floor board / panel width ~0.18 m]
PERIOD_AC_MIN = 0.5        # [arbitrary] autocorrelation peak that counts as a repeating course / board in the set image
LOOSE_MIN_PX = 2000        # [arbitrary] clean texels a chart view needs to be shown when the group has no clean square
LEVEL_RATIO_CLIP = (0.15, 2.0)   # [arbitrary] per-group photo luminance / pooled luminance of its material


def groups_of(m):
    """{key: {"kind": shell|obj, "geoms": [...], "material": name}}"""
    out = {}
    for g in range(m.ngeom):
        mat = int(m.geom_matid[g])
        rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
        if rgba[3] < 0.999 or int(m.geom_group[g]) >= 3:
            continue
        tv = TG.geom_tris(m, g)
        if tv is None:
            continue
        mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MATERIAL, mat) if mat >= 0 else None
        root = int(m.body_rootid[m.geom_bodyid[g]])
        nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ""
        if root == 0:
            if int(m.geom_type[g]) == mj.mjtGeom.mjGEOM_PLANE:
                k = "shell_floor"
            elif "eiling" in nm:
                k = "shell_ceiling"
            else:
                k = "shell_" + nm.split("/")[-1].split("_")[0]
            out.setdefault(k, {"kind": "shell", "geoms": [], "material": mname})["geoms"].append(g)
        else:
            bn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, root) or ""
            cat = re.sub(r"\d+$", "", bn)
            if cat not in LARGE_CATS or mname is None:
                continue
            out.setdefault("obj_" + mname, {"kind": "obj", "geoms": [], "material": mname, "body": bn})["geoms"].append(g)
    keep = {}
    for k, v in out.items():
        if v["kind"] not in TILE_KINDS:                         # shell groups only (see TILE_KINDS)
            continue
        if v["kind"] == "obj":
            a = sum(TG.geom_area(*TG.geom_tris(m, g)).sum() for g in v["geoms"]) / 2.0     # ~ the visible half
            if a < A_MIN_OBJ:
                continue
            v["area_half_m2"] = round(float(a), 3)
        keep[k] = v
    return keep


def grid(m, d, key, gr, texel):
    G = TG.build_group(m, d, key, gr["geoms"], texel=texel, cap=4096)
    gid = np.array([G["charts"][c]["g"] for c in G["cid"]], np.int32)
    return G, gid


def cam_xml(c, wh):
    T = np.asarray(c["c2w_gl"], float)
    R, p = T[:3, :3], T[:3, 3]
    s = wh[0] / c["width"]
    K = c["intrinsics"]
    x, y = R[:, 0], R[:, 1]
    return (f'<camera name="fr{c["frame"]}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" xyaxes="{x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {y[0]:.6f} {y[1]:.6f} {y[2]:.6f}"'
            f' resolution="{wh[0]} {wh[1]}" sensorsize="{wh[0]} {wh[1]}" focalpixel="{K["fx"] * s:.4f} {K["fy"] * s:.4f}"'
            f' principalpixel="{(c["width"] / 2 - K["cx"]) * s:.4f} {(c["height"] / 2 - K["cy"]) * s:.4f}"/>')


class Seg:
    """MuJoCo segmentation (geom id per pixel, -1 elsewhere, -2 on segment edges) at each scan camera, cached."""
    def __init__(self, scene, q, cams):
        txt = Path(scene).read_text()
        i = txt.rfind("</worldbody>")
        rx = Path(scene).parent / "_pbr_seg.xml"
        # each camera at its photo's aspect (look.camera_wh at SEG_WH's pixel count) - a fixed 4:3 size put
        # a 16:9 photo's rows on the wrong segment rows (project_clean scales u, v by one factor)
        from harness.skills.s11_light_colour.look import camera_wh
        from types import SimpleNamespace
        self.wh = {str(c["frame"]): camera_wh(SimpleNamespace(width=c["width"], height=c["height"]), SEG_WH) for c in cams}
        rx.write_text(txt[:i] + "\n".join(cam_xml(c, self.wh[str(c["frame"])]) for c in cams) + "\n" + txt[i:])
        self.m = mj.MjModel.from_xml_path(str(rx)); rx.unlink()
        self.d = mj.MjData(self.m); self.d.qpos[:] = q; mj.mj_forward(self.m, self.d)
        self.rs = {wh: mj.Renderer(self.m, wh[1], wh[0]) for wh in sorted(set(self.wh.values()))}
        self.cache = {}

    def get(self, f):
        """segment-id colours decoded here (mujoco 4 Renderer's own table is sized ngeom+1 and overflows on this scene's segids)"""
        if f not in self.cache:
            self.r = self.rs[self.wh[str(f)]]
            self.r.update_scene(self.d, f"fr{f}")
            sc = self.r.scene
            sc.flags[mj.mjtRndFlag.mjRND_SEGMENT] = 1
            sc.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = 1
            im = self.r.render().astype(np.int64)
            sid = im[..., 0] + im[..., 1] * 256 + im[..., 2] * 65536
            vis = [sc.geoms[i] for i in range(sc.ngeom) if sc.geoms[i].segid != -1]
            tab = np.full(max([int(x.segid) + 2 for x in vis] + [int(sid.max()) + 1]), -1, np.int64)
            for x in vis:
                if int(x.objtype) == int(mj.mjtObj.mjOBJ_GEOM):
                    tab[int(x.segid) + 1] = int(x.objid)
            g = tab[sid].astype(np.int32)
            e = np.zeros_like(g, bool)
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1)):
                e |= np.roll(g, (dy, dx), (0, 1)) != g
            g[e] = -2
            self.cache[f] = g
        return self.cache[f]


def load_cam(c):
    im, dep, conf, pm = TG.load_cam(c)
    return im, dep, conf, pm


def project_clean(c, im, dep, conf, pm, seg, P, N, gid):
    """-> idx (texels projecting into the image), clean (bool), srgb colour (float 0-1), cos, z"""
    T = np.asarray(c["c2w_cv"], np.float32)
    R, t = T[:3, :3], T[:3, 3]
    Kc = np.asarray(c["K"], np.float32)
    Hh, Ww = im.shape[:2]
    Xc = (P - t) @ R
    z = Xc[:, 2]
    idx = np.where(z > 0.15)[0]
    Xc, z = Xc[idx], z[idx]
    u = Kc[0, 0] * Xc[:, 0] / z + Kc[0, 2]
    v = Kc[1, 1] * Xc[:, 1] / z + Kc[1, 2]
    ok = (u >= 1) & (v >= 1) & (u < Ww - 2) & (v < Hh - 2)
    idx, u, v, z = idx[ok], u[ok], v[ok], z[ok]
    s = dep.shape[1] / Ww
    ud = np.clip((u * s).astype(int), 0, dep.shape[1] - 1)
    vd = np.clip((v * s).astype(int), 0, dep.shape[0] - 1)
    dz = dep[vd, ud]
    r_ = z - dz
    clean = (dz > 0) & (r_ <= TG.TOL_POS[0] + TG.TOL_POS[1] * z) & (-r_ <= TG.TOL_NEG[0] + TG.TOL_NEG[1] * z) & (conf[vd, ud] >= 1)
    pers = np.zeros(len(idx), bool)
    if pm is not None:
        pers = pm[np.clip(v.astype(int), 0, pm.shape[0] - 1), np.clip(u.astype(int), 0, pm.shape[1] - 1)]
        clean &= ~pers
    ss = seg.shape[1] / Ww
    sg = seg[np.clip((v * ss).astype(int), 0, seg.shape[0] - 1), np.clip((u * ss).astype(int), 0, seg.shape[1] - 1)]
    clean &= sg == gid[idx]
    vw = t - P[idx]
    vw /= np.linalg.norm(vw, axis=1, keepdims=True)
    cs = (N[idx] * vw).sum(1)
    clean &= (cs >= COS_CROP) & (z <= Z_MAX)
    x0, y0 = np.clip(np.floor(u - 0.5).astype(int), 0, Ww - 2), np.clip(np.floor(v - 0.5).astype(int), 0, Hh - 2)
    fx, fy = np.clip(u - 0.5 - x0, 0, 1)[:, None], np.clip(v - 0.5 - y0, 0, 1)[:, None]
    col = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy) + im[y0 + 1, x0] * (1 - fx) * fy
           + im[y0 + 1, x0 + 1] * fx * fy) / 255.0
    return idx, clean, col.astype(np.float32), cs.astype(np.float32), z.astype(np.float32), pers


def hl_mask(im):
    """highlight pixels of a photo (sRGB uint8): luminance > HL_MAX or any channel >= 250, dilated 2 px"""
    f = im.astype(np.float32) / 255.0
    h = ((f @ lumw) > HL_MAX) | (im.max(-1) >= 250)
    return ndimage.binary_dilation(h, iterations=2)


def search_chart(img, good, csz, zz, kind, texel):
    """img (h,w,3) srgb, good (h,w) clean, csz/zz (h,w) -> best window dict or None"""
    h, w = good.shape
    min_px = int(np.ceil(MIN_SIDE[kind] / texel))
    if min(h, w) < min_px or good.sum() < min_px * min_px:
        return None
    L = img @ lumw
    v = L[good]
    med = np.median(v)
    mad = max(np.median(np.abs(v - med)) * 1.4826, 0.01)
    out = good & (np.abs(L - med) > CL_K * mad)
    lab, n = ndimage.label(out, structure=np.ones((3, 3)))
    clut = np.zeros_like(good)
    if n:
        sz = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        bigl = np.where(sz >= CL_BLOB)[0] + 1
        clut = np.isin(lab, bigl)
    bad = ~good | ndimage.binary_dilation(clut, iterations=1)
    I = np.pad(bad.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    Cq = np.pad(np.where(good, csz / np.maximum(zz, 0.2), 0).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    side = min(h, w, int(MAX_SIDE / texel))
    while side >= min_px:
        st = max(1, side // 6)
        ys, xs = np.arange(0, h - side + 1, st), np.arange(0, w - side + 1, st)
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        sb = I[Y + side, X + side] - I[Y, X + side] - I[Y + side, X] + I[Y, X]
        okw = sb <= BAD_MAX * side * side
        if okw.any():
            q = (Cq[Y + side, X + side] - Cq[Y, X + side] - Cq[Y + side, X] + Cq[Y, X]) / (side * side)
            q = np.where(okw, q, -1)
            k = np.unravel_index(q.argmax(), q.shape)
            y, x = int(Y[k]), int(X[k])
            return {"y": y, "x": x, "side": side, "bad_share": float(sb[k] / side / side), "q": float(q[k]),
                    "clutter_px": int(clut[y:y + side, x:x + side].sum())}
        side = int(side * 0.85)
    return None


# POST-HOC (after looking at the first tiles of one development room): (a) crops carried the photo's
# shading gradient -> quilted tiles showed brightness steps (walls, cabinet fronts); (b) the single best-scored crop could be
# something absent from the model lying flat on the surface (a keyboard on a table top, a sticker / text on a wall).
# Fix (standard texture capture practice): (a) de-light = divide by a 2nd-order polynomial fit of log luminance (shading only);
# (b) among every candidate window of the group (one per frame and chart), keep the more typical half by texture statistics
# (distance to the median descriptor), then the best score.


def delight(crop):
    """divide by a 2nd-order polynomial fit of log luminance over the crop (shading gradient / vignette; texture untouched)"""
    lin = sdec_(crop)
    L = np.maximum(lin @ lumw, 1e-4)
    h, w = L.shape
    yy, xx = np.mgrid[0:h, 0:w]
    yy, xx = yy.ravel() / h - 0.5, xx.ravel() / w - 0.5
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], 1)
    coef, *_ = np.linalg.lstsq(A, np.log(L).ravel(), rcond=None)
    low = np.exp(A @ coef).reshape(h, w)
    return senc_(np.clip(lin * (np.exp(coef[0]) / low)[..., None], 0, 1)).astype(np.float32)


sdec_ = lambda u: np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)
senc_ = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 0, 1) ** (1 / 2.4) - 0.055)


def _desc(srgb):
    L = sdec_(srgb) @ lumw
    L = L / max(L.mean(), 1e-4)
    en, cur = [], L
    for _ in range(3):
        lo = ndimage.gaussian_filter(cur, 1.0)
        en.append(float(np.sqrt(((cur - lo) ** 2).mean())))
        cur = lo[::2, ::2]
    gx, gy = ndimage.sobel(L, 1), ndimage.sobel(L, 0)
    edge = float((np.hypot(gx, gy) > 0.5).mean())
    return np.array(en + [float(L.std()), edge])


def pick_typical(cands):
    if not cands:
        return None
    for c in cands:
        c["raw"] = c["crop"]
        c["crop"] = delight(c["crop"])
        c["desc"] = _desc(c["crop"])
    if len(cands) >= 3:
        D = np.array([c["desc"] for c in cands])
        med = np.median(D, 0)
        sd = np.median(np.abs(D - med), 0) * 1.4826 + 1e-3
        dist = np.linalg.norm((D - med) / sd, axis=1)
        keep = dist <= np.median(dist)
        for c, dd in zip(cands, dist):
            c["typical_dist"] = round(float(dd), 3)
        cands = [c for c, kk in zip(cands, keep) if kk]
    b = max(cands, key=lambda c: c["score"])
    b = dict(b); b.pop("desc", None)
    b["n_candidates_typical_half"] = len(cands)
    return b


def coverage_order(score, seen, n_texels, n=None):
    """Frame order of one group (the N_FR frames with the largest clean area can all look at the same part of a floor, so
    a part of another material would never be sampled). score (n_cams,) = the coarse
    clean weight per camera (as before); seen = {camera index: (coarse texel ids of the group seen clean, weight w)}.
    First = the top-score camera (unchanged); then, one by one, the camera adding the largest weight of not-yet-covered
    texels; stops at n cameras or when no camera adds anything. Same rule for every group kind (shell and object groups
    share this loop). -> [camera index]"""
    n = N_FR if n is None else n
    score = np.asarray(score)
    if not len(score) or float(np.max(score)) <= 0:
        return []
    first = int(np.argsort(-score)[0])
    order = [first]
    cov = np.zeros(max(int(n_texels), 1), bool)
    if first in seen:
        cov[seen[first][0]] = True
    rest = [ci for ci in seen if ci != first]
    while len(order) < n and rest:
        gain = np.array([float(seen[ci][1][~cov[seen[ci][0]]].sum()) for ci in rest])
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        ci = rest.pop(j)
        order.append(ci)
        cov[seen[ci][0]] = True
    return order


def by_coverage(items, fr_order, frame, size):
    """items (view candidates) sorted by their frame's place in the coverage order, then larger size first (the
    reader views take the first item of each distinct frame)"""
    return sorted(items, key=lambda x: (fr_order.index(frame(x)), -size(x)))


def exemplars(scene, qpos, cams_json, out):
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    m = mj.MjModel.from_xml_path(str(scene)); d = mj.MjData(m)
    q = np.load(qpos); d.qpos[:] = q; mj.mj_forward(m, d)
    cams = json.loads(Path(cams_json).read_text())["cameras"]
    G = groups_of(m)
    log("groups", len(G), {k: len(v["geoms"]) for k, v in G.items()})
    seg = Seg(scene, q, cams)
    # coarse pass: rank frames per group by clean texels x quality
    coarse = {k: grid(m, d, k, v, COARSE_TEXEL) for k, v in G.items()}
    keys = list(G)
    P = np.concatenate([coarse[k][0]["P"] for k in keys]); N = np.concatenate([coarse[k][0]["N"] for k in keys])
    gid = np.concatenate([coarse[k][1] for k in keys])
    off = np.cumsum([0] + [len(coarse[k][0]["P"]) for k in keys])
    score = np.zeros((len(keys), len(cams)), np.float32)
    seen = [dict() for _ in keys]                 # per group {camera index: (its coarse texels seen clean, weight w)}
    for ci, c in enumerate(cams):
        im, dep, conf, pm = load_cam(c)
        idx, cl, col, cs, z, _ = project_clean(c, im, dep, conf, pm, seg.get(int(c["frame"])), P, N, gid)
        w = np.where(cl, cs / np.maximum(z, 0.3), 0)
        gi = np.searchsorted(off, idx, side="right") - 1
        score[:, ci] = np.bincount(gi, weights=w, minlength=len(keys))[:len(keys)]
        pos = w > 0
        for g_ in np.unique(gi[pos]):
            sel_ = pos & (gi == g_)
            seen[int(g_)][ci] = ((idx[sel_] - off[g_]).astype(np.int32), w[sel_].astype(np.float32))
        if ci % 50 == 0:
            log("coarse frame", ci)
    rec = {"params": {"CROP_TEXEL": CROP_TEXEL, "N_FR": N_FR, "HL_MAX": HL_MAX, "COS_CROP": COS_CROP, "Z_MAX": Z_MAX, "CL_K": CL_K,
                      "CL_BLOB": CL_BLOB, "MIN_SIDE": MIN_SIDE, "MAX_SIDE": MAX_SIDE, "TILE_M": TILE_M, "BAD_MAX": BAD_MAX,
                      "A_MIN_OBJ": A_MIN_OBJ, "TOL_POS": TG.TOL_POS, "TOL_NEG": TG.TOL_NEG,
                      "frame_order": "coverage of the group's coarse texels (coverage_order)"}, "groups": {}}
    hl_cache = {}
    cam_by = {int(c["frame"]): c for c in cams}
    for gi_, k in enumerate(keys):
        gr = G[k]; kind = gr["kind"]
        order = coverage_order(score[gi_], seen[gi_], int(off[gi_ + 1] - off[gi_]))
        seen[gi_] = None
        fr_order = [int(cams[o]["frame"]) for o in order]
        texel = CROP_TEXEL[kind]
        Gf, gidf = grid(m, d, k, gr, texel)
        texel = Gf["texel"]
        cands, loose = [], []                       # loose: clean texels of each chart view, used when no clean square exists
        for ci in order:
            c = cams[ci]; f = int(c["frame"])
            im, dep, conf, pm = load_cam(c)
            if f not in hl_cache:
                hl_cache[f] = hl_mask(im)
            idx, cl, col, cs, z, pers = project_clean(c, im, dep, conf, pm, seg.get(f), Gf["P"], Gf["N"], gidf)
            T = np.asarray(c["K"], np.float32)
            Xc = (Gf["P"][idx] - np.asarray(c["c2w_cv"], np.float32)[:3, 3]) @ np.asarray(c["c2w_cv"], np.float32)[:3, :3]
            uu = (T[0, 0] * Xc[:, 0] / Xc[:, 2] + T[0, 2]).astype(int); vv = (T[1, 1] * Xc[:, 1] / Xc[:, 2] + T[1, 2]).astype(int)
            hlt = hl_cache[f][np.clip(vv, 0, im.shape[0] - 1), np.clip(uu, 0, im.shape[1] - 1)]
            cl &= ~hlt
            for ch in np.unique(Gf["cid"][idx[cl]]) if cl.any() else []:
                C = Gf["charts"][ch]
                sel = Gf["cid"][idx] == ch
                if (cl & sel).sum() < 100:
                    continue
                r = Gf["rows"][idx[sel]] - C["y0"]; cc = Gf["cols"][idx[sel]] - C["x0"]
                h, w = C["h"], C["w"]
                img = np.zeros((h, w, 3), np.float32); good = np.zeros((h, w), bool)
                csz = np.zeros((h, w), np.float32); zz = np.ones((h, w), np.float32)
                img[r, cc] = col[sel]; good[r, cc] = cl[sel]; csz[r, cc] = cs[sel]; zz[r, cc] = z[sel]
                pim = np.zeros((h, w), bool); him = np.zeros((h, w), bool)
                pim[r, cc] = pers[sel]; him[r, cc] = hlt[sel]
                if kind == "shell":
                    loose.append((int(good.sum()), f, img, good))
                wdw = search_chart(img, good, csz, zz, kind, texel)
                if wdw is None:
                    continue
                sc = min(wdw["side"] * texel, TILE_M[kind]) * wdw["q"]
                if True:                                  # every frame's best window of this chart is a candidate (typical-crop pick below)
                    y, x, s = wdw["y"], wdw["x"], wdw["side"]
                    crop = img[y:y + s, x:x + s].copy()
                    gm = good[y:y + s, x:x + s]
                    if (~gm).any():                       # fill the <= 2 % unclean texels from clean neighbours
                        wgt = ndimage.gaussian_filter(gm.astype(np.float32), 2)
                        fil = np.stack([ndimage.gaussian_filter(crop[..., i] * gm, 2) for i in range(3)], -1) / np.maximum(wgt, 1e-6)[..., None]
                        crop[~gm] = fil[~gm]
                    cands.append({"score": float(sc), "frame": f, "chart": int(ch), "geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, int(C["g"])),
                            "chart_axes": [int(a) for a in C["axes"]], "window_px": [y, x, s], "side_m": round(s * texel, 4), "texel_m": texel,
                            "bad_share": round(wdw["bad_share"], 4), "clutter_px": wdw["clutter_px"], "mean_cos_over_z": round(wdw["q"], 4),
                            "person_px": int(pim[y:y + s, x:x + s].sum()),
                            "highlight_share": round(float(him[y:y + s, x:x + s].mean()), 4), "crop": crop})
        best = pick_typical(cands)
        if best is None:
            rec["groups"][k] = {"kind": kind, "material": gr["material"], "geoms": [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) for g in gr["geoms"]],
                                "exemplar": None, "frames_tried": [int(cams[o]["frame"]) for o in order]}
            if loose:
                # no clean square (cluttered / partly seen wall) -> the material reader sees the clean texels of the
                # largest chart views (unclean texels grey, cropped to the clean bounding box) and the colour is their median
                # frames in coverage order (different parts of the surface), each frame's largest chart view
                views, vseen = [], set()
                for n_, f, img, good in by_coverage(loose, fr_order, lambda x: x[1], lambda x: x[0]):
                    if f in vseen or len(views) >= VIEWS_N or n_ < LOOSE_MIN_PX:
                        continue
                    vseen.add(f)
                    ys, xs = np.nonzero(good)
                    cr = np.where(good[..., None], img, 0.5)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                    vp = out / f"view_{k.replace('/', '__')}_{len(views)}.png"
                    im_ = Image.fromarray((np.clip(cr, 0, 1) * 255 + 0.5).astype(np.uint8)); im_.thumbnail((768, 768)); im_.save(vp)
                    views.append({"png": str(vp), "frame": f, "side_m": round(float(max(cr.shape[:2]) * texel), 3), "loose": True})
                pix = np.concatenate([img[good] for _, _, img, good in loose])
                if views:
                    rec["groups"][k].update({"views": views, "photo_rgb_linear": [round(float(x), 5) for x in sdec(np.median(pix, 0))],
                                             "photo_px": int(len(pix)), **colour_evidence(out, k, pix, views, gr, seg, cam_by)})
            log("group", k, "NO clean window", f"(loose views {len(rec['groups'][k].get('views', []))})")
            continue
        # up to VIEWS_N clean raw crops from distinct frames for the material reader, and the group's photo colour =
        # per-channel median of every clean candidate crop (sRGB -> linear). Frames in coverage order, each
        # frame's best-score crop, so that the views show different parts of the surface
        views, vseen = [], set()
        for c in by_coverage(cands, fr_order, lambda c: c["frame"], lambda c: c["score"]):
            if c["frame"] in vseen or len(views) >= VIEWS_N:
                continue
            vseen.add(c["frame"])
            vp = out / f"view_{k.replace('/', '__')}_{len(views)}.png"
            Image.fromarray((np.clip(c["raw"], 0, 1) * 255 + 0.5).astype(np.uint8)).save(vp)
            views.append({"png": str(vp), "frame": c["frame"], "side_m": c["side_m"]})
        pix = np.concatenate([c["raw"].reshape(-1, 3) for c in cands])
        photo_lin = sdec(np.median(pix, 0))
        crop = best.pop("crop"); raw = best.pop("raw")
        p = out / f"ex_{k.replace('/', '__')}.png"
        Image.fromarray((np.clip(crop, 0, 1) * 255 + 0.5).astype(np.uint8)).save(p)
        Image.fromarray((np.clip(raw, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / f"raw_{k.replace('/', '__')}.png")
        rec["groups"][k] = {"kind": kind, "material": gr["material"], "body": gr.get("body"), "area_half_m2": gr.get("area_half_m2"),
                            "geoms": [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) for g in gr["geoms"]], "exemplar": {**best, "png": str(p)},
                            "frames_tried": [int(cams[o]["frame"]) for o in order], "views": views,
                            "photo_rgb_linear": [round(float(x), 5) for x in photo_lin], "photo_px": int(len(pix)),
                            **colour_evidence(out, k, pix, views, gr, seg, cam_by)}
        log("group", k, "frame", best["frame"], "side_m", best["side_m"], "bad", best["bad_share"])
        (out / "exemplars.json").write_text(json.dumps(rec, indent=1))
    (out / "exemplars.json").write_text(json.dumps(rec, indent=1))



PIX_SAMPLE = 20000          # [arbitrary] clean texel colours kept per shell group for the colour check
CTX_MAX_SIDE = 768          # [arbitrary] context photo size shown to the material reader


def colour_evidence(out, k, pix, views, gr, seg, cam_by):
    """(1) a sample of the group's clean texel colours (sRGB, reader for tiles: the cluster check), (2) one context photo
    of the first view's frame with the group's own surface (MuJoCo segmentation) kept and everything else dimmed + outlined,
    so the material reader can tell the wall from what stands in front of it (doors, posters, cabinets)."""
    safe = k.replace("/", "__")
    rng = np.random.default_rng(0)
    smp = pix[rng.choice(len(pix), min(PIX_SAMPLE, len(pix)), replace=False)] if len(pix) else pix
    pp = out / f"pix_{safe}.npy"; np.save(pp, smp.astype(np.float32))
    doc = {"pix_npy": str(pp)}
    if views:
        f = int(views[0]["frame"])
        im = load_cam(cam_by[f])[0]
        im = np.asarray(im, np.float32); im = im / 255 if im.max() > 1.5 else im
        g = seg.get(f)
        msk = np.isin(g, np.asarray(gr["geoms"]))
        if msk.any():
            M = np.asarray(Image.fromarray(msk.astype(np.uint8) * 255).resize((im.shape[1], im.shape[0]), Image.NEAREST)) > 127
            edge = M ^ ndimage.binary_erosion(M, iterations=max(2, im.shape[1] // 300))
            ctx = np.where(M[..., None], im, im * 0.35)
            ctx[edge] = [1.0, 0.1, 0.1]
            cimg = Image.fromarray((np.clip(ctx, 0, 1) * 255 + 0.5).astype(np.uint8)); cimg.thumbnail((CTX_MAX_SIDE, CTX_MAX_SIDE))
            cp = out / f"context_{safe}.png"; cimg.save(cp)
            doc["context"] = {"png": str(cp), "frame": f, "surface_share": round(float(msk.mean()), 4)}
    return doc


B_MIN, B_MAX = 24, 96
N_CAND = 700
TOL_Q = 1.1            # pick randomly among candidates within 10 % of the best overlap error
NRM_S = 2.0
NRM_SIG = 8.0
LIB_SET_M = 1.0        # [arbitrary] physical width assumed for a library set (cache has no dimensions)
STOP = {"white", "ivory", "grey", "gray", "black", "warm", "cool", "satin", "dark", "pale", "light", "off", "smoked", "brushed",
        "beige", "cream", "charcoal", "graphite", "sage", "olive", "ochre", "oatmeal", "sand", "stone", "flax", "tan", "brown", "red",
        "green", "blue", "bronze", "silver", "amber", "greige", "espresso", "stained", "matte", "glossy", "coated", "recessed", "shadowed"}
sdec, senc = TG.sdec, TG.senc


def vcut(e):
    """min-error vertical path through cost e (H,W) -> column index per row"""
    H, W = e.shape
    D = e.copy()
    for r in range(1, H):
        p = D[r - 1]
        m = np.minimum(np.minimum(p, np.r_[np.inf, p[:-1]]), np.r_[p[1:], np.inf])
        D[r] += m
    path = np.zeros(H, int)
    path[-1] = int(D[-1].argmin())
    for r in range(H - 2, -1, -1):
        c = path[r + 1]
        lo, hi = max(0, c - 1), min(W, c + 2)
        path[r] = lo + int(D[r, lo:hi].argmin())
    return path


def quilt_cyclic(E, T_px, rng):
    h, w = E.shape[:2]
    B = int(np.clip(min(h, w) // 3, B_MIN, B_MAX))
    B = min(B, min(h, w) - 1)
    O = max(4, B // 6)
    step = B - O
    n = max(2, int(round(T_px / step)))
    T = n * step
    ys, xs = np.arange(0, h - B + 1), np.arange(0, w - B + 1)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    Y, X = Y.ravel(), X.ravel()
    k = rng.choice(len(Y), min(N_CAND, len(Y)), replace=False)
    Y, X = Y[k], X[k]
    P = np.stack([E[y:y + B, x:x + B] for y, x in zip(Y, X)]).astype(np.float32)
    can = np.zeros((T, T, 3), np.float32)
    fil = np.zeros((T, T), bool)
    for j in range(n):
        for i in range(n):
            rows, cols = (j * step + np.arange(B)) % T, (i * step + np.arange(B)) % T
            ix = np.ix_(rows, cols)
            ex, fm = can[ix], fil[ix]
            if fm.any():
                err = (((P - ex[None]) ** 2).sum(-1) * fm[None]).sum((1, 2))
                ok = np.where(err <= err.min() * TOL_Q + 1e-9)[0]
                p = P[rng.choice(ok)]
            else:
                p = P[rng.integers(len(P))]
            mask = np.ones((B, B), bool)
            if fm.any():
                dif = ((p - ex) ** 2).sum(-1)
                if fm[:, :O].mean() > 0.5:
                    pt = vcut(dif[:, :O]); mask &= np.arange(B)[None, :] >= pt[:, None]
                if fm[:, B - O:].mean() > 0.5:
                    pt = vcut(dif[:, B - O:]) + B - O; mask &= np.arange(B)[None, :] <= pt[:, None]
                if fm[:O, :].mean() > 0.5:
                    pt = vcut(dif[:O, :].T); mask &= np.arange(B)[:, None] >= pt[None, :]
                if fm[B - O:, :].mean() > 0.5:
                    pt = vcut(dif[B - O:, :].T) + B - O; mask &= np.arange(B)[:, None] <= pt[None, :]
                mask |= ~fm
            can[ix] = np.where(mask[..., None], p, ex)
            fil[ix] = True
    return can, {"block_px": B, "overlap_px": O, "blocks": n, "tile_px": T}


def seam_ratio(t):
    """wrap seam (left-right, top-bottom) mean |diff| / mean |diff| of neighbouring columns / rows inside"""
    inner = (np.abs(np.diff(t, axis=1)).mean() + np.abs(np.diff(t, axis=0)).mean()) / 2
    wrap = (np.abs(t[:, 0] - t[:, -1]).mean() + np.abs(t[0] - t[-1]).mean()) / 2
    return float(wrap / max(inner, 1e-6))


def normal_from(lin):
    h = lin @ lumw
    h = h / max(h.mean(), 1e-4)
    hp = h - ndimage.gaussian_filter(h, NRM_SIG, mode="wrap")
    gx = (np.roll(hp, -1, 1) - np.roll(hp, 1, 1)) / 2
    gr = (np.roll(hp, -1, 0) - np.roll(hp, 1, 0)) / 2
    n = np.stack([-NRM_S * gx, NRM_S * gr, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n + 1) / 2


def descriptor(srgb):
    """scale-free texture statistics: band energies (4 octaves, relative), orientation coherence, luminance CV, chroma spread"""
    lin = sdec(np.asarray(srgb, np.float32))
    L = lin @ lumw
    L = L / max(L.mean(), 1e-4)
    en = []
    cur = L
    for _ in range(4):
        lo = ndimage.gaussian_filter(cur, 1.0)
        en.append(float(np.sqrt(((cur - lo) ** 2).mean())))
        cur = lo[::2, ::2]
    en = np.array(en); en = en / max(en.sum(), 1e-6)
    gx, gy = ndimage.sobel(L, 1), ndimage.sobel(L, 0)
    J = np.array([(gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()])
    tr = J[0] + J[1]
    coh = float(np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2) / max(tr, 1e-9))
    chroma = lin / np.maximum(lin.sum(-1, keepdims=True), 1e-4)
    return np.r_[en, coh, float(L.std()), float(chroma[..., 0].std() + chroma[..., 2].std()) * 10]


def library(lib_dir, cache):
    if Path(cache).is_file():
        return json.loads(Path(cache).read_text())
    sets = {}
    for p in sorted(Path(lib_dir).glob("*.jpg")):
        mm = re.match(r"^[0-9a-f]{16}_(.+)_(diff|rough|nor_gl)_(\d)k\.jpg$", p.name)
        if not mm:
            continue
        nm, kind, res = mm.groups()
        s = sets.setdefault(nm, {})
        if kind not in s or int(res) < s[kind][1]:
            s[kind] = (str(p), int(res))
    out = {}
    for nm, s in sets.items():
        if "diff" not in s:
            continue
        im = Image.open(s["diff"][0]).convert("RGB")
        im.thumbnail((512, 512))
        a = np.asarray(im, np.float32) / 255
        rough = None
        if "rough" in s:
            r = np.asarray(Image.open(s["rough"][0]).convert("L"), np.float32) / 255
            rough = float(np.median(r))
        out[nm] = {"diff": s["diff"][0], "rough_map": s.get("rough", [None])[0], "nor_gl": s.get("nor_gl", [None])[0],
                   "roughness": rough, "desc": descriptor(a).tolist()}
    Path(cache).write_text(json.dumps(out, indent=1))
    return out


def tokens(name):
    t = set(re.split(r"[^a-z]+", name.lower())) - STOP - {""}
    return {x for x in t if len(x) > 2}


def retrieve(lib, desc, name, k=3):
    names = [n for n in lib if lib[n]["roughness"] is not None]
    D = np.array([lib[n]["desc"] for n in names])
    sd = D.std(0) + 1e-6
    dist = np.linalg.norm((D - desc) / sd, axis=1) if desc is not None else np.zeros(len(names))
    tk = tokens(name)
    ov = np.array([len(tk & tokens(n)) for n in names], float)
    sc = dist - 1.5 * ov
    o = np.argsort(sc)[:k]
    return [{"set": names[i], "score": round(float(sc[i]), 3), "desc_dist": round(float(dist[i]), 3), "name_overlap": int(ov[i]),
             "roughness": lib[names[i]]["roughness"]} for i in o]


# ----------------------------------------------------------------------------------------------- shell class sets
def shell_vocab(lib):
    """library sets a shell surface may take: names carrying a SHELL_TOKENS word, with diffuse + roughness (general list)"""
    return sorted(n for n in lib if lib[n].get("roughness") is not None and set(re.split(r"[^a-z]+", n.lower())) & set(SHELL_TOKENS))


def check_classes(ans, keys, vocab, need_colour=False):
    """code check of a material-reader answer: every asked group answered with a set of the vocabulary or "none" -> reasons"""
    why = []
    g = (ans or {}).get("groups") if isinstance(ans, dict) else None
    if not isinstance(g, dict):
        return ['answer must be {"groups": {<group>: {"set": <name|none>, "class": text, "why": text}}}']
    for k in keys:
        r = g.get(k)
        if not isinstance(r, dict) or "set" not in r:
            why.append(f"group {k}: missing")
        elif r["set"] != "none" and r["set"] not in vocab:
            why.append(f"group {k}: set {r['set']!r} is not in the vocabulary")
        elif need_colour:
            wc = r.get("wall_colour")
            s = wc.get("srgb") if isinstance(wc, dict) else None
            if not (isinstance(s, list) and len(s) == 3 and all(isinstance(x, (int, float)) and 0 <= x <= 255 for x in s)):
                why.append(f"group {k}: wall_colour.srgb must be [r, g, b] 0-255 (the colour of the wall itself)")
            if not isinstance(r.get("occluders", []), list):
                why.append(f"group {k}: occluders must be a list")
    return why


def shell_classes(ex_json, out, ask, lib_dir=LIB_DIR, calls_max=SHELL_CALLS_MAX):
    """One material-reader look per batch of shell groups (<= calls_max calls; groups batched evenly): images = each group's clean
    photo crops (exemplars views); answer = one library set per group (or "none" = keep the flat colour). ask(tag, body, images,
    check) -> checked answer (orchestrate Agents.ask, role material_reader). -> <out>/shell_classes.json {group: {set, class, why}}"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); f = out / "shell_classes.json"
    if f.is_file():
        return json.loads(f.read_text())
    EX = json.loads(Path(ex_json).read_text())
    lib = library(lib_dir, out / "library_index.json")
    vocab = shell_vocab(lib)
    keys = [k for k, g in EX["groups"].items() if g["kind"] == "shell" and g.get("views")]
    per = max(1, -(-len(keys) // max(1, calls_max)))
    res = {"vocabulary": vocab, "calls": 0, "groups": {}}
    for b in range(0, len(keys), per):
        ks = keys[b:b + per]
        imgs, lines = [], []
        for k in ks:
            g = EX["groups"][k]
            ids = []
            if g.get("context"):                                 # the surface in its photo (rest dimmed, red outline)
                imgs.append(g["context"]["png"]); ids.append(f"image {len(imgs)} (context photo frame {g['context']['frame']}: this surface bright inside the red outline, the rest dimmed)")
            for v in g["views"][:VIEWS_N - (1 if g.get("context") else 0)]:
                imgs.append(v["png"]); ids.append(f"image {len(imgs)} ({v['side_m']} m square crop, frame {v['frame']})")
            lines.append(f"- group {k} ({'floor' if k.endswith('floor') else 'ceiling' if k.endswith('ceiling') else 'wall'}): " + "; ".join(ids))
        body = ("Groups and their clean rectified photo crops (images in this order):\n" + "\n".join(lines)
                + "\n\nVocabulary (choose exactly one name per group, or \"none\"):\n" + ", ".join(vocab)
                + "\n\nAlso give, per group, the colour of the WALL / CEILING / FLOOR SURFACE ITSELF (paint / brick / concrete / boards),"
                  " not of things in front of it, as a colour name and a rough sRGB [r, g, b] 0-255, and list the occluders you see in"
                  " front of it inside the outline (doors, posters, cabinets, panels, screens ...)."
                + '\n\nAnswer JSON only: {"groups": {"<group>": {"set": "<name or none>", "class": "<material class in words>", "why": "<one line>",'
                  ' "wall_colour": {"name": "<colour name>", "srgb": [r, g, b]}, "occluders": ["<thing>", ...]}}}')
        ans = ask(f"shell_{b // per:02d}", body, imgs, lambda a, ks=ks: check_classes(a, ks, vocab, need_colour=True))
        res["calls"] += 1
        for k in ks:
            res["groups"][k] = ans["groups"][k]
    f.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def course_tile_m(diff_path, set_name):
    """metric width of one library image: if the set name has a COURSE_M class word and the image repeats along an axis
    (autocorrelation peak >= PERIOD_AC_MIN), n repeats x the class's course / board width; else LIB_SET_M. -> (tile_m, how)"""
    cls = [c for c in COURSE_M if c in set_name.lower()]
    if not cls:
        return LIB_SET_M, "LIB_SET_M"
    im = Image.open(diff_path).convert("L"); im = im.resize((512, 512))
    a = np.asarray(im, np.float32)
    best = None
    for ax in (1, 0):
        pr = a.mean(ax); pr = pr - pr.mean()
        ac = np.correlate(pr, pr, "full")[len(pr) - 1:]; ac = ac / max(ac[0], 1e-6)
        z = int(np.argmax(ac < 0))
        if z <= 0:
            continue
        pk = z + int(np.argmax(ac[z:256]))
        if ac[pk] >= PERIOD_AC_MIN and (best is None or ac[pk] > best[1]):
            best = (pk, float(ac[pk]))
    if best is None:
        return LIB_SET_M, "LIB_SET_M (no repeat found)"
    n = 512.0 / best[0]
    return round(n * COURSE_M[cls[0]], 4), f"{n:.1f} repeats x {COURSE_M[cls[0]]} m ({cls[0]} prior, ac {best[1]:.2f})"


def recolor_lab(srgb, target_srgb, strength=1.0):
    """LR-A room_ops/compile/recolor.recolor_to_rgb rule: LAB mean moved onto the target colour, each pixel keeps its offset
    (the pattern) x strength. srgb (H,W,3) float 0..1, target sRGB 0..1."""
    from skimage import color
    lab = color.rgb2lab(np.clip(srgb, 0, 1))
    tg = color.rgb2lab(np.clip(np.asarray(target_srgb, np.float64), 0, 1)[None, None])[0, 0]
    o = tg + strength * (lab - lab.reshape(-1, 3).mean(0))
    return np.clip(color.lab2rgb(o), 0, 1).astype(np.float32)


PATTERN_CLIP = (0.15, 1.0)   # [arbitrary] bounds of the LAB pattern strength (photo L std / set L std)


def pattern_strength(g, set_srgb, kept_lab_std=None):
    """photo-relative pattern contrast per LAB channel: std of the clean texels of the group's views (grey fill of loose views
    excluded) / std of the library set image, clipped to PATTERN_CLIP -> np.array([L, a, b]) (painted brick: L joints kept,
    the set's red / blue brick hues dropped)"""
    from skimage import color
    if kept_lab_std is not None:                                  # contrast of the texels that are the wall itself
        ss = color.rgb2lab(set_srgb).reshape(-1, 3).std(0)
        return np.clip(np.asarray(kept_lab_std) / np.maximum(ss, 1e-3), *PATTERN_CLIP)
    vals = []
    for v in g.get("views") or []:
        a = np.asarray(Image.open(v["png"]).convert("RGB"), np.float32) / 255
        msk = ~(np.abs(a - 0.5).max(-1) < 0.003) if v.get("loose") else np.ones(a.shape[:2], bool)
        if msk.sum() > 50:
            vals.append(color.rgb2lab(a)[msk])
    if not vals:
        return np.ones(3)
    ps = np.concatenate(vals).std(0)
    ss = color.rgb2lab(set_srgb).reshape(-1, 3).std(0)
    return np.clip(ps / np.maximum(ss, 1e-3), *PATTERN_CLIP)


def level_ratios(EX, checks=None):
    """per shell group: its photo luminance / the pixel-weighted luminance of every group sharing its material (clip).
    With checks, a group's colour = its kept clusters (checks[k]["rgb_linear"]); a group whose reader colour no cluster
    agrees with takes ratio 1 (the shared fit colour, estimated) and is left out of the pool."""
    def col(k, g):
        if checks is None:
            return (g.get("photo_rgb_linear"), g.get("photo_px", 0))
        c = checks.get(k) or {}
        return (c.get("rgb_linear"), c.get("kept_px", 0)) if c.get("kept") else (None, 0)
    pool = {}
    for k, g in EX["groups"].items():
        c, n = col(k, g)
        if c:
            pool.setdefault(g["material"], []).append((float(np.asarray(c) @ lumw), n))
    ref = {m_: sum(l * n for l, n in v) / max(sum(n for _, n in v), 1) for m_, v in pool.items()}
    out = {}
    for k, g in EX["groups"].items():
        c, _ = col(k, g)
        if c and g["material"] in ref:
            out[k] = float(np.clip((np.asarray(c) @ lumw) / max(ref[g["material"]], 1e-4), *LEVEL_RATIO_CLIP))
        elif checks is not None and k in checks:
            out[k] = 1.0
    return out


DE_KEEP = 25.0     # [arbitrary] CIE76 distance from the reader's wall colour within which a texel cluster counts as the wall
K_MAX = 4          # [arbitrary] LAB k-means clusters per surface
KM_ITERS = 20


def colour_check(g, pick):
    """VLM proposes, code checks: k-means (k <= K_MAX, LAB) over the group's clean texel sample; clusters whose centre
    lies within DE_KEEP of the reader's wall colour are the wall; colour = median of their texels (linear). None -> kept False
    (caller uses the shared fit colour, estimated)."""
    from skimage import color
    wc = (pick or {}).get("wall_colour") or {}
    out = {"reader_colour": wc, "occluders": (pick or {}).get("occluders"), "de_keep": DE_KEEP, "kept": False}
    if not g.get("pix_npy") or not Path(g["pix_npy"]).is_file() or not isinstance(wc.get("srgb"), list):
        out["why"] = "no texel sample or no reader colour"; return out
    px = np.load(g["pix_npy"]).astype(np.float64)
    if len(px) < 50:
        out["why"] = "too few texels"; return out
    lab = color.rgb2lab(np.clip(px, 0, 1)[None])[0]
    tgt = color.rgb2lab(np.clip(np.asarray(wc["srgb"], float) / 255, 0, 1)[None, None])[0, 0]
    k = min(K_MAX, len(lab))
    rng = np.random.default_rng(0)
    C = lab[rng.choice(len(lab), k, replace=False)]
    for _ in range(KM_ITERS):
        lbl = np.argmin(((lab[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([lab[lbl == j].mean(0) if (lbl == j).any() else C[j] for j in range(k)])
    d = np.linalg.norm(C - tgt, axis=1)
    share = np.bincount(lbl, minlength=k) / len(lbl)
    out["clusters"] = [{"lab": [round(float(x), 1) for x in C[j]], "share": round(float(share[j]), 3), "de": round(float(d[j]), 1)} for j in range(k)]
    keep = [j for j in range(k) if d[j] <= DE_KEEP and share[j] > 0]
    if not keep:
        out["why"] = f"no cluster within dE {DE_KEEP} of the reader colour (nearest {d.min():.1f})"; return out
    sel = np.isin(lbl, keep)
    out.update({"kept": True, "kept_clusters": keep, "kept_share": round(float(sel.mean()), 3), "kept_px": int(sel.sum()),
                "rgb_linear": [round(float(x), 5) for x in sdec(np.median(px[sel], 0))],
                "kept_lab_std": [round(float(x), 3) for x in lab[sel].std(0)]})
    return out


def tiles(ex_json, look_json, out, lib_dir=LIB_DIR, classes=None):
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    EX = json.loads(Path(ex_json).read_text())
    LK = json.loads(Path(look_json).read_text())
    lib = library(lib_dir, out / "library_index.json")
    log("library sets", len(lib))
    rng = np.random.default_rng(0)
    res = {"params": {"TILE_M": TILE_M, "B": [B_MIN, B_MAX], "N_CAND": N_CAND, "TOL_Q": TOL_Q, "NRM_S": NRM_S, "NRM_SIG": NRM_SIG,
                      "LIB_SET_M": LIB_SET_M, "seed": 0, "library": lib_dir}, "groups": {}}
    checks = {k: colour_check(g, ((classes or {}).get("groups") or {}).get(k) or {}) for k, g in EX["groups"].items() if g["kind"] == "shell"}
    ratios = level_ratios(EX, checks)
    for k, g in EX["groups"].items():
        mat = g["material"]
        rec = (LK.get("materials") or {}).get(mat)
        if rec is None:
            log("skip (no record row)", k, mat); continue
        if g["kind"] == "shell":
            # shell = library set by class (shell_classes) recoloured to the group's photo colour; no set -> flat
            pick = ((classes or {}).get("groups") or {}).get(k) or {}
            sname = pick.get("set")
            if not sname or sname == "none" or sname not in lib or not g.get("photo_rgb_linear"):
                res.setdefault("flat", []).append(k); continue
            ck = colour_check(g, pick)                             # reader colour checked against texel clusters
            L_ = lib[sname]
            im = Image.open(L_["diff"]).convert("RGB"); im.thumbnail((1024, 1024))
            tgt = senc(np.asarray(ck["rgb_linear"] if ck["kept"] else rec["rgb_linear"], np.float32))
            # POST-HOC (in one development room painted brick came out as raw brick at LAB strength 1.0): the
            # set's pattern contrast is scaled to the photo's own = L std of the group's clean crops / L std of the set
            src_ = np.asarray(im, np.float32) / 255
            strength = pattern_strength(g, src_, ck.get("kept_lab_std"))
            alb = recolor_lab(src_, tgt, strength)
            tile_m, how = course_tile_m(L_["diff"], sname)
            safe = k.replace("/", "__")
            pa = out / f"{safe}_albedo.png"
            Image.fromarray((np.clip(alb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(pa)
            pn = out / f"{safe}_normal.png"                       # PNG (MuJoCo reads no JPEG texture): the set's own normal map
            if L_.get("nor_gl"):
                nm_ = Image.open(L_["nor_gl"]).convert("RGB"); nm_.thumbnail((1024, 1024)); nm_.save(pn)
            else:
                Image.fromarray((normal_from(sdec(alb)) * 255 + 0.5).astype(np.uint8)).save(pn)
            res["groups"][k] = {"material": mat, "kind": "shell", "geoms": g["geoms"], "albedo": str(pa), "normal": str(pn),
                                "roughness": L_["roughness"], "tile_m": tile_m, "level_ratio": round(ratios.get(k, 1.0), 4),
                                "photo_rgb_linear": g["photo_rgb_linear"],
                                "pattern_strength_lab": [round(float(x), 3) for x in strength], "colour_check": ck,
                                "source": {"kind": "library_class", "set": sname, "class": pick.get("class"), "why": pick.get("why"),
                                           "tile_m_from": how, "views": [v["frame"] for v in g.get("views", [])]},
                                "retrieval_top3": [{"set": sname, "roughness": L_["roughness"]}], "seam_ratio": round(seam_ratio(alb), 3)}
            log(k, "class set", sname, "tile_m", tile_m, "ratio", round(ratios.get(k, 1.0), 3))
            continue
        rgb = np.asarray(rec["rgb_linear"], np.float32)
        ex = g.get("exemplar")
        kind = g["kind"]
        safe = k.replace("/", "__")
        if ex:
            E = np.asarray(Image.open(ex["png"]).convert("RGB"), np.float32) / 255
            T_px = TILE_M[kind] / ex["texel_m"]
            tile, q = quilt_cyclic(E, T_px, rng)
            tile_m = q["tile_px"] * ex["texel_m"]
            desc = descriptor(E)
            src = {"kind": "exemplar_quilt", "frame": ex["frame"], "geom": ex["geom"], "window_px": ex["window_px"], "side_m": ex["side_m"], **q}
        else:
            desc = None
            src = {"kind": "library"}
        top = retrieve(lib, desc, mat.split(".", 1)[-1])
        if not ex:
            # POST-HOC (first tiles of one development room): a library albedo chosen by name only put floor planks on white table
            # laminate and a wood set on powder-coated frames ("table" from the body name) -> no crop = stays flat (no guess);
            # the library gives the roughness of exemplar tiles only
            res.setdefault("flat", []).append(k)
            continue
        rough = top[0]["roughness"]
        if not ex:
            im = Image.open(lib[top[0]["set"]]["diff"]).convert("RGB"); im.thumbnail((512, 512))
            tile = np.asarray(im, np.float32) / 255
            tile_m = LIB_SET_M
            src.update({"set": top[0]["set"]})
        lin = sdec(tile)
        mean = lin.reshape(-1, 3).mean(0)
        lvl = np.clip(lin * (rgb / np.maximum(mean, 1e-4)), 0, 1)
        nrm = normal_from(lvl)
        pa, pn = out / f"{safe}_albedo.png", out / f"{safe}_normal.png"
        Image.fromarray((senc(lvl) * 255 + 0.5).astype(np.uint8)).save(pa)
        Image.fromarray((nrm * 255 + 0.5).astype(np.uint8)).save(pn)
        sr = seam_ratio(senc(lvl))
        res["groups"][k] = {"material": mat, "kind": kind, "geoms": g["geoms"], "albedo": str(pa), "normal": str(pn), "roughness": rough,
                            "tile_m": round(float(tile_m), 5), "source": src, "retrieval_top3": top, "seam_ratio": round(sr, 3),
                            "level_rgb_linear": rgb.tolist(), "tile_mean_linear_after": np.round(lvl.reshape(-1, 3).mean(0), 4).tolist()}
        log(k, src["kind"], "tile_m", round(tile_m, 3), "seam", round(sr, 2), "rough", rough, "lib", top[0]["set"])
    (out / "tiles.json").write_text(json.dumps(res, indent=1))




def make_textures(scene, qpos, cams_json, out, look_json=None, lib_dir=LIB_DIR, ask=None) -> dict:
    """exemplars (+ shell_classes when an agent `ask` is given; none -> every shell group stays flat) + tiles for one
    compiled scene at its settled qpos -> <out>/tiles.json (returned, with timing)"""
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not (out / "exemplars" / "exemplars.json").is_file():
        exemplars(scene, qpos, cams_json, out / "exemplars")
    t1 = time.time()
    cls = shell_classes(out / "exemplars" / "exemplars.json", out, ask, lib_dir) if ask is not None else None
    tiles(out / "exemplars" / "exemplars.json", look_json or (Path(scene).parent / "look_linear.json"), out, lib_dir, classes=cls)
    doc = json.loads((out / "tiles.json").read_text())
    doc["timing_s"] = {"exemplars": round(t1 - t0, 1), "tiles": round(time.time() - t1, 1)}
    (out / "tiles.json").write_text(json.dumps(doc, indent=1))
    return doc
