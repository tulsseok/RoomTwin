"""S11 texel grid: metric texel charts on MJCF geoms + scan frame loading. Only the geometry half of a photo-projection bake is
kept: baking the photos themselves onto the surfaces smeared in novel views. Reader:
s11_light_colour.pbr (clean exemplar search). Box-projection charts of every selected geom (triangles by dominant normal
axis / sign, connected components), shelf-packed into one atlas per group; texel world point + normal per atlas texel."""
import sys, json, time
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image
from scipy import ndimage

TEXEL_SHELL = 0.01
TEXEL_OBJ = 0.008
ATLAS_CAP = 2048
PAD = 3
TOL_POS = (0.025, 0.01)    # [arbitrary] surface BEHIND the photo depth by more = an occluder in front (tight, else the floor smears)
TOL_NEG = (0.08, 0.02)     # [arbitrary] surface IN FRONT of the photo depth (shell / object placed a bit ahead of the real one)
CC_MAX = 5000              # [arbitrary] above this many triangles per axis group: no component split
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def sdec(u):
    u = np.asarray(u, np.float32)
    return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)


def senc(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def prim_tris(t, s):
    if t == mj.mjtGeom.mjGEOM_PLANE:
        a, b = (s[0] if s[0] > 0 else 50.0), (s[1] if s[1] > 0 else 50.0)
        V = np.array([[-a, -b, 0], [a, -b, 0], [a, b, 0], [-a, b, 0]], float)
        return V, np.array([[0, 1, 2], [0, 2, 3]])
    if t == mj.mjtGeom.mjGEOM_BOX:
        V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s[:3]
        F = []
        for ax in range(3):
            for sg in (-1, 1):
                idx = [i for i in range(8) if np.sign(V[i, ax]) == sg]
                o = [j for j in range(3) if j != ax]
                c = V[idx].mean(0)
                ang = np.arctan2(V[idx, o[1]] - c[o[1]], V[idx, o[0]] - c[o[0]])
                q = [idx[i] for i in np.argsort(ang)]
                tri = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                for f in tri:
                    n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
                    if n[ax] * sg < 0:
                        f[1], f[2] = f[2], f[1]
                    F.append(f)
        return V, np.array(F)
    return None


def geom_tris(m, g):
    t = int(m.geom_type[g])
    if t == mj.mjtGeom.mjGEOM_MESH:
        i = int(m.geom_dataid[g])
        V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(float)
        F = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]].astype(int)
        return V, F
    return prim_tris(t, m.geom_size[g].astype(float))


def geom_area(V, F):
    T = V[F]
    return 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)


def make_charts(V, F, texel):
    """box-projection charts: triangles by dominant normal axis/sign, connected components (shared rounded positions)."""
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    nn = np.zeros_like(n)
    nn[ok] = n[ok] / ln[ok, None]
    ax = np.abs(nn).argmax(1)
    key = ax * 2 + (nn[np.arange(len(nn)), ax] > 0)
    vk = np.unique(np.round(V / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    charts = []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for kk in np.unique(key[ok]):
        tri = np.where(ok & (key == kk))[0]
        if len(tri) > CC_MAX:                       # dense mesh (e.g. yarn / tufts): one chart per axis, overlaps accepted
            comp = {0: list(tri)}
        else:
            vv = vk[F[tri]].ravel()
            uq, inv = np.unique(vv, return_inverse=True)
            rows = np.repeat(np.arange(len(tri)), 3)
            A = coo_matrix((np.ones(len(rows)), (rows, inv)), shape=(len(tri), len(uq))).tocsr()
            n_c, lab = connected_components(A @ A.T, directed=False)
            comp = {}
            for i, l in enumerate(lab):
                comp.setdefault(l, []).append(tri[i])
        a_ = int(kk // 2)
        o = [j for j in range(3) if j != a_]
        for cl in comp.values():
            cl = np.array(cl)
            uv = T[cl][:, :, o]
            lo = uv.reshape(-1, 2).min(0)
            hi = uv.reshape(-1, 2).max(0)
            w, h = int(np.ceil((hi[0] - lo[0]) / texel)) + 2 * PAD, int(np.ceil((hi[1] - lo[1]) / texel)) + 2 * PAD
            charts.append({"tris": cl, "axes": o, "lo": lo, "w": max(w, 2 * PAD + 1), "h": max(h, 2 * PAD + 1)})
    return charts


def pack(charts):
    """shelf packing; sets chart x0,y0; returns atlas W,H"""
    area = sum(c["w"] * c["h"] for c in charts)
    W = max(max(c["w"] for c in charts), int(np.ceil(np.sqrt(area) * 1.15)))
    x = y = rowh = 0
    for c in sorted(charts, key=lambda c: -c["h"]):
        if x + c["w"] > W:
            x, y, rowh = 0, y + rowh, 0
        c["x0"], c["y0"] = x, y
        x += c["w"]
        rowh = max(rowh, c["h"])
    return W, y + rowh


def raster(chart, T, N):
    """texels of a chart covered by its triangles -> (rows, cols, tri index, local point, normal)"""
    o, lo = chart["axes"], chart["lo"]
    out_r, out_c, out_p, out_n = [], [], [], []
    for ti in chart["tris"]:
        P = T[ti]
        q = (P[:, o] - lo) / chart["texel"] + PAD          # texel coords (x=col, y=row)
        x0, x1 = int(np.floor(q[:, 0].min())), int(np.ceil(q[:, 0].max()))
        y0, y1 = int(np.floor(q[:, 1].min())), int(np.ceil(q[:, 1].max()))
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        xs, ys = xs.ravel(), ys.ravel()
        d = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (q[0, 1] - q[2, 1])
        if abs(d) < 1e-12:
            continue
        l0 = ((q[1, 1] - q[2, 1]) * (xs - q[2, 0]) + (q[2, 0] - q[1, 0]) * (ys - q[2, 1])) / d
        l1 = ((q[2, 1] - q[0, 1]) * (xs - q[2, 0]) + (q[0, 0] - q[2, 0]) * (ys - q[2, 1])) / d
        l2 = 1 - l0 - l1
        e = -0.05
        k = (l0 >= e) & (l1 >= e) & (l2 >= e)
        if not k.any():
            # tiny triangle: its centroid texel
            xs, ys = np.array([q[:, 0].mean()]), np.array([q[:, 1].mean()])
            l0 = l1 = l2 = np.array([1 / 3])
            k = np.array([True])
        L = np.stack([l0[k], l1[k], l2[k]], 1)
        out_c.append(np.floor(xs[k]).astype(int))
        out_r.append(np.floor(ys[k]).astype(int))
        out_p.append(L @ P)
        out_n.append(np.repeat(N[ti][None], k.sum(), 0))
    if not out_r:
        return None
    return np.concatenate(out_r), np.concatenate(out_c), np.concatenate(out_p), np.concatenate(out_n)


def build_group(m, d, gk, geoms, texel=None, cap=None):
    """texel grid of one group's geoms at the qpos of d; texel grows until the atlas fits cap (default ATLAS_CAP)"""
    texel = texel or (TEXEL_SHELL if gk.startswith("shell") else TEXEL_OBJ)
    cap = cap or ATLAS_CAP
    while True:
        allc = []
        for g in geoms:
            V, F = geom_tris(m, g)
            for c in make_charts(V, F, texel):
                c["g"], c["texel"] = g, texel
                allc.append(c)
        W, H = pack(allc)
        if max(W, H) <= cap:
            break
        texel *= max(W, H) / cap * 1.03
    rows, cols, P, Nw, cid = [], [], [], [], []
    for ci, c in enumerate(allc):
        g = c["g"]
        V, F = geom_tris(m, g)
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        r = raster(c, T, n)
        if r is None:
            continue
        rr, cc, pl, nl = r
        rr = np.clip(rr, 0, c["h"] - 1) + c["y0"]
        cc = np.clip(cc, 0, c["w"] - 1) + c["x0"]
        R = d.geom_xmat[g].reshape(3, 3)
        rows.append(rr); cols.append(cc)
        P.append(pl @ R.T + d.geom_xpos[g]); Nw.append(nl @ R.T)
        cid.append(np.full(len(rr), ci))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    P, Nw, cid = np.concatenate(P), np.concatenate(Nw), np.concatenate(cid)
    flat = rows * W + cols                       # dedupe texels (last wins)
    _, last = np.unique(flat[::-1], return_index=True)
    keep = len(flat) - 1 - last
    return {"key": gk, "texel": texel, "W": W, "H": H, "charts": allc, "rows": rows[keep], "cols": cols[keep],
            "P": P[keep].astype(np.float32), "N": Nw[keep].astype(np.float32), "cid": cid[keep]}


def load_cam(c):
    im = np.asarray(Image.open(c["image"]).convert("RGB"))
    dep = np.asarray(Image.open(c["depth"])).astype(np.float32) / 1000.0
    conf = np.asarray(Image.open(c["conf"])) if c.get("conf") and Path(c["conf"]).is_file() else np.full(dep.shape, 2, np.uint8)
    pm = None
    if c.get("person_mask") and Path(c["person_mask"]).is_file():
        pm = np.asarray(Image.open(c["person_mask"]).convert("L")) > 127
    return im, dep, conf, pm


