"""Recorded MuJoCo states (mkrec.py) -> Blender render job (0 model calls, MuJoCo python).
env: NO_WALL_CUT=1 keeps every wall (camera walks inside the room); KEEP_CEIL=1 keeps the ceiling; FLIP_MESH_V=1 flips mesh texture v (MuJoCo
samples tex_data row 0 at v = 0, Blender at v = 1: face-colour palettes of props come out black otherwise).
- visible = geom group <= 2, rgba alpha > 0, name without 'ceil' (ceiling hidden so the top light reaches the subject).
- look = the scene's own MJCF material: colour = rgba (MJCF display colour, decoded sRGB -> linear, as build_blend._linear_colours
  notes for our scenes) x its own 2D texture where the geom carries UVs (mesh texcoords, or plane / box projection with the
  material texrepeat for primitives); specular / shininess -> roughness.
- flex (cloth sheet, soft-volume shell) = Loop subdivision per frame (copy of build_blend.smooth_flex, 2 cm drawn edge, <= 3 levels) + smooth shading. Physics grid unchanged.
usage: export_walk.py <rec_dir> [points.npy (world xyz, drawn as dots)] -> <rec_dir>/blend/{scene.npz, job.json, tex/*.png}"""
import os, sys, json, math
import numpy as np, mujoco
from PIL import Image

G = mujoco.mjtGeom
rec = sys.argv[1]; pts = sys.argv[2] if len(sys.argv) > 2 else None
out = os.environ.get('BLEND_OUT') or os.path.join(rec, 'blend'); os.makedirs(out + '/tex', exist_ok=True)
m = mujoco.MjModel.from_binary_path(os.path.join(rec, 'model.mjb'))
S = np.load(os.path.join(rec, 'states.npz'))
XP, XM, FL = S['xpos'], S['xmat'], S['flex']
T = len(XP)
cam = json.load(open(os.path.join(rec, 'cam.json')))
for _k, _e in (('azimuth', 'CAM_AZ'), ('elevation', 'CAM_EL'), ('distance', 'CAM_DIST')):   # view override; recorded value otherwise
    if os.environ.get(_e): cam[_k] = float(os.environ[_e]); cam['override'] = True
if os.environ.get('CAM_LOOK'): cam['lookat'] = [float(v) for v in os.environ['CAM_LOOK'].split(',')]; cam['override'] = True
_lg = json.load(open(os.path.join(rec, 'log.json'))) if os.path.exists(os.path.join(rec, 'log.json')) else {}
cam['znear_m'] = (_lg.get('camera') or {}).get('znear_m')   # near clip in front of the subject (mkrec.py: none)
srgb2lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

# ---------------- smooth_flex (verbatim logic of build_blend.loop_subdivide / smooth_flex) ----------------
FLEX_DRAW_EDGE_M, FLEX_DRAW_LEVELS_MAX, FLEX_CORNER_COS = 0.02, 3, float(np.cos(np.radians(135.0)))


def flex_levels(V, F):
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    med = float(np.median(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)))
    return 0 if med <= FLEX_DRAW_EDGE_M else int(min(FLEX_DRAW_LEVELS_MAX, np.ceil(np.log2(med / FLEX_DRAW_EDGE_M))))


def loop_subdivide(V, F):
    nv, nf = len(V), len(F)
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    E, inv, cnt = np.unique(np.sort(he, 1), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); inner = cnt == 2
    opp_sum = np.zeros((len(E), 3)); np.add.at(opp_sum, inv, V[opp])
    mid = 0.5 * (V[E[:, 0]] + V[E[:, 1]]); Ve = np.where(inner[:, None], 0.75 * mid + 0.125 * opp_sum, mid)
    nb_sum, val, bnb_sum, bval = np.zeros((nv, 3)), np.zeros(nv), np.zeros((nv, 3)), np.zeros(nv); bd = ~inner
    for a, b in ((0, 1), (1, 0)):
        np.add.at(nb_sum, E[:, a], V[E[:, b]]); np.add.at(val, E[:, a], 1)
        np.add.at(bnb_sum, E[bd, a], V[E[bd, b]]); np.add.at(bval, E[bd, a], 1)
    n = np.maximum(val, 1); beta = (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / n)) ** 2) / n
    Vo = (1 - n * beta)[:, None] * V + beta[:, None] * nb_sum
    on_bd = bval > 0
    Vo[on_bd] = np.where((bval[on_bd] == 2)[:, None], 0.75 * V[on_bd] + 0.125 * bnb_sum[on_bd], V[on_bd])
    keep = (on_bd & (np.bincount(F.ravel(), minlength=nv) == 1)) | (val == 0)
    bE = E[bd]; d1, d2 = np.zeros((nv, 3)), np.zeros((nv, 3)); first = np.zeros(nv, bool)
    for a, b in ((0, 1), (1, 0)):
        for va, vb in zip(bE[:, a], bE[:, b]):
            (d2 if first[va] else d1)[va] = V[vb] - V[va]; first[va] = True
    cosang = np.einsum('ij,ij->i', d1, d2) / np.maximum(np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-12)
    keep |= (bval == 2) & (cosang > FLEX_CORNER_COS); Vo[keep] = V[keep]
    mm = nv + inv.reshape(3, nf); a, b, c = F[:, 0], F[:, 1], F[:, 2]
    F2 = np.concatenate([np.stack([a, mm[0], mm[2]], 1), np.stack([b, mm[1], mm[0]], 1), np.stack([c, mm[2], mm[1]], 1), np.stack([mm[0], mm[1], mm[2]], 1)])
    return np.concatenate([Vo, Ve]), F2


KEEP_GRID = os.environ.get('KEEP_GRID', '0') == '1'   # default off = build_blend.smooth_flex as is


def smooth_flex(V, F, levels):
    """build_blend.smooth_flex; option KEEP_GRID=1: after each Loop step the old grid vertices are put back where the physics
    put them (Loop is approximating: on a pulled corner it drew the cloth several cm short of the gripper, reading as 'no contact');
    the new edge points keep the Loop masks, so the drawn surface passes through every physics vertex."""
    for _ in range(levels):
        n = len(V); V0 = V
        V, F = loop_subdivide(V, F)
        if KEEP_GRID:
            V = V.copy(); V[:n] = V0
    return V, F


# ---------------- primitives ----------------
def prim(t, s):
    import trimesh
    if t == G.mjGEOM_BOX: mm = trimesh.creation.box(extents=2 * s[:3])
    elif t == G.mjGEOM_CYLINDER: mm = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=48)
    elif t == G.mjGEOM_SPHERE: mm = trimesh.creation.icosphere(subdivisions=3, radius=s[0])
    elif t == G.mjGEOM_CAPSULE: mm = trimesh.creation.capsule(radius=s[0], height=2 * s[1], count=[24, 24])
    elif t == G.mjGEOM_ELLIPSOID:
        mm = trimesh.creation.icosphere(subdivisions=3, radius=1.0); mm.vertices *= s[:3]
    elif t == G.mjGEOM_PLANE:
        sx = s[0] if s[0] > 0 else 10.0; sy = s[1] if s[1] > 0 else 10.0
        V = np.array([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]], float); F = np.array([[0, 1, 2], [0, 2, 3]])
        return V, F
    else:
        return None
    return np.asarray(mm.vertices, float), np.asarray(mm.faces, int)


TEXW = {}


def texture(tid):
    if tid in TEXW:
        return TEXW[tid]
    if int(m.tex_type[tid]) != 0:            # 2D only (cube / skybox not drawn)
        TEXW[tid] = None; return None
    w, h, c = int(m.tex_width[tid]), int(m.tex_height[tid]), int(m.tex_nchannel[tid])
    a = m.tex_adr[tid]; img = np.asarray(m.tex_data[a:a + w * h * c], np.uint8).reshape(h, w, c)
    p = f'{out}/tex/t{tid}.png'; Image.fromarray(img[:, :, :3] if c >= 3 else img[:, :, 0]).save(p)
    TEXW[tid] = p; return p


def material(g):
    mid = int(m.geom_matid[g])
    rgba = np.asarray(m.geom_rgba[g], float)
    tex, rep, uni, spec, shin, refl = None, (1.0, 1.0), False, 0.5, 0.5, 0.0
    if mid >= 0:
        if np.allclose(rgba, [0.5, 0.5, 0.5, 1.0]):
            rgba = np.asarray(m.mat_rgba[mid], float)
        t = np.asarray(m.mat_texid[mid]).ravel(); tid = int(t[1] if t.size > 1 else t[0])
        if tid >= 0:
            tex = texture(tid)
        rep = tuple(float(x) for x in m.mat_texrepeat[mid]); uni = bool(m.mat_texuniform[mid])
        spec, shin, refl = float(m.mat_specular[mid]), float(m.mat_shininess[mid]), float(m.mat_reflectance[mid])
    return rgba, tex, rep, uni, spec, shin, refl


def mat_key(rgba, tex, spec, shin, refl):
    lin = np.clip(srgb2lin(rgba[:3]), 0.01, 0.95)
    rough = float(np.clip(0.95 - 0.6 * shin * spec * 2.0, 0.25, 0.95))
    return dict(albedo=[float(x) for x in lin], alpha=float(rgba[3]), tex=tex, roughness=rough, metallic=float(min(refl, 0.6)),
                specular=float(np.clip(spec, 0.1, 0.6)))


def prim_uv(V, F, rep, uni, size):
    """per-corner UV: plane = xy; box/other = dominant-normal planar projection; uniform -> repeats per metre."""
    P = V[F]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); ax = np.argmax(np.abs(n), 1)
    UV = np.zeros(F.shape + (2,))
    for k in range(3):
        sel = ax == k; o = [i for i in range(3) if i != k]
        q = P[sel][:, :, o]
        if not uni:
            ext = np.maximum(2 * np.asarray(size)[o] if len(size) >= 3 else 1.0, 1e-3); q = q / ext + 0.5
        UV[sel] = q * np.asarray(rep)
    return UV


surfs, mats, arrs = [], [], {}
MK = {}


def mat_index(d):
    key = json.dumps(d, sort_keys=True)
    if key not in MK:
        MK[key] = len(mats); mats.append(d)
    return MK[key]


# geoms
gn = [str(x) for x in S['gnames']]
static_groups = {}
HIDE_B = set(x for x in os.environ.get('HIDE_BODIES', '').split(',') if x)
_az, _el = math.radians(cam['azimuth']), math.radians(cam['elevation'])
CFWD = np.array([math.cos(_el) * math.cos(_az), math.cos(_el) * math.sin(_az), math.sin(_el)]); CPOS = np.asarray(cam['lookat']) - CFWD * cam['distance']
ZN = cam.get('znear_m'); cut = []          # mat index -> list of (Vworld, F, UV)
# near rule per TOP-LEVEL BODY (a per-geom cut leaves half objects, e.g. one desk leg) - an object whose any visible
# geom centre lies in the near region is hidden WHOLE; world-body geoms (shell) keep the per-geom rule. Robot ('rb_') never hidden.
_root = lambda g: int(m.body_rootid[m.geom_bodyid[g]])
# (a root body larger than 3 m (a 'structure' body holding floor / walls) keeps the per-geom rule;
#  only objects IN FRONT of the camera (0 < depth < ZN) are hidden - objects behind the action camera stay for the overview part of the path)
HIDE_ROOT = set()
_ext = {}
for g in range(m.ngeom):
    r_ = _root(g); lo, hi = _ext.get(r_, (np.full(3, 1e9), np.full(3, -1e9)))
    _ext[r_] = (np.minimum(lo, XP[0, g]), np.maximum(hi, XP[0, g]))
BIG = {r_ for r_, (lo, hi) in _ext.items() if max(hi[:2] - lo[:2]) > 3.0}
_lk = np.asarray(cam['lookat'], float)   # the subject (object with a geom centre within 0.6 m of the look-at) is never hidden
SUBJ = {_root(g) for g in range(m.ngeom) if np.linalg.norm(XP[0, g] - _lk) < 0.6}
if ZN:
    for g in range(m.ngeom):
        r_ = _root(g)
        if r_ == 0 or r_ in BIG or r_ in SUBJ or int(m.geom_group[g]) > 2 or m.geom_rgba[g, 3] <= 0.0 or (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, r_) or '').startswith('rb_'):
            continue
        if 0 < ((XP[0, g] - CPOS) @ CFWD) < ZN:
            HIDE_ROOT.add(r_)
ndyn = 0
for g in range(m.ngeom):
    _bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ''
    if _bn in HIDE_B:
        continue                                     # bodies named in HIDE_BODIES are not drawn
    if int(m.geom_group[g]) > 2 or m.geom_rgba[g, 3] <= 0.0 or (os.environ.get('KEEP_CEIL') != '1' and 'ceil' in gn[g].lower()):
        continue
    if _root(g) in HIDE_ROOT:
        cut.append(gn[g] or f'#{g}'); continue
    t = int(m.geom_type[g])
    if t == G.mjGEOM_MESH:
        md = int(m.geom_dataid[g]); va, vn = m.mesh_vertadr[md], m.mesh_vertnum[md]; fa, fn = m.mesh_faceadr[md], m.mesh_facenum[md]
        V = m.mesh_vert[va:va + vn].astype(float); F = m.mesh_face[fa:fa + fn].astype(int)
        UV = None
        if m.mesh_texcoordnum[md] > 0:
            ta = m.mesh_texcoordadr[md]; TC = m.mesh_texcoord[ta:ta + m.mesh_texcoordnum[md]].astype(float)
            FT = m.mesh_facetexcoord[fa:fa + fn].astype(int); UV = TC[FT]
            if os.environ.get('FLIP_MESH_V') == '1': UV = UV.copy(); UV[..., 1] = 1.0 - UV[..., 1]   # MuJoCo samples tex_data row 0 at v = 0, Blender at v = 1
    else:
        r = prim(t, m.geom_size[g])
        if r is None:
            continue
        V, F = r; UV = None
    rgba, tex, rep, uni, spec, shin, refl = material(g)
    if tex is not None and UV is None:
        UV = prim_uv(V, F, rep, uni, m.geom_size[g]) if t != G.mjGEOM_MESH else None
        if UV is None:
            tex = None
    mi = mat_index(mat_key(rgba, tex, spec, shin, refl))
    smooth = t in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER, G.mjGEOM_ELLIPSOID) or (t == G.mjGEOM_MESH and len(F) > 200)
    p = XP[:, g]; R = XM[:, g].reshape(T, 3, 3)
    moving = np.abs(p - p[0]).max() > 1e-4 or np.abs(R - R[0]).max() > 1e-4
    if moving:
        k = len(surfs)
        arrs[f'v{k}'] = V.astype(np.float32); arrs[f'f{k}'] = F.astype(np.int32)
        if UV is not None: arrs[f'uv{k}'] = UV.reshape(-1, 2).astype(np.float32)
        M = np.zeros((T, 4, 4), np.float32); M[:, :3, :3] = R; M[:, :3, 3] = p; M[:, 3, 3] = 1
        arrs[f'm{k}'] = M
        surfs.append(dict(i=k, name=gn[g] or f'#{g}', kind='dyn', mat=mi, smooth=bool(smooth), uv=UV is not None)); ndyn += 1
    else:
        Vw = V @ R[0].T + p[0]
        cxy = Vw.mean(0)[:2] - np.asarray(cam['lookat'])[:2]
        _q = R[0].T @ (CPOS - p[0]) - m.geom_aabb[g, :3]; _dc = float(np.linalg.norm(np.maximum(np.abs(_q) - m.geom_aabb[g, 3:], 0)))
        if os.environ.get('NO_WALL_CUT') != '1' and 'wall' in gn[g].lower() and int(m.body_rootid[m.geom_bodyid[g]]) == 0 and float(m.geom_aabb[g, 3:].max()) > 0.5 and (cxy @ (CPOS[:2] - np.asarray(cam['lookat'])[:2]) > 0 or _dc < 1.0 or ((Vw - CPOS) @ CFWD).min() < cam['distance']):
            cut.append(gn[g]); continue                   # dollhouse rule: a wall on the camera's side of the subject, within 1 m of the camera, or reaching nearer than the subject is not drawn
        if ZN and (_root(g) == 0 or _root(g) in BIG) and t != G.mjGEOM_PLANE and 'floor' not in gn[g].lower() and ((Vw.mean(0) - CPOS) @ CFWD) < ZN:   # centre inside the near region
            cut.append(gn[g] or f'#{g}'); continue        # near-clip rule as a whole-geom cut-away (no sliced open boxes)
        static_groups.setdefault(mi, []).append((Vw, F, UV))
for mi, L in static_groups.items():
    k = len(surfs); off = 0; Vs, Fs, UVs = [], [], []
    has_uv = any(u is not None for _, _, u in L)
    for Vw, F, UV in L:
        Vs.append(Vw); Fs.append(F + off); off += len(Vw)
        if has_uv: UVs.append(UV if UV is not None else np.zeros(F.shape + (2,)))
    arrs[f'v{k}'] = np.concatenate(Vs).astype(np.float32); arrs[f'f{k}'] = np.concatenate(Fs).astype(np.int32)
    if has_uv: arrs[f'uv{k}'] = np.concatenate(UVs).reshape(-1, 2).astype(np.float32)
    surfs.append(dict(i=k, name=f'static_m{mi}', kind='static', mat=mi, smooth=False, uv=has_uv))
# flexes
nfl = 0
for f in range(m.nflex):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f) or f'flex{f}'
    a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f]); dim = int(m.flex_dim[f])
    if dim == 2:
        e0, en = int(m.flex_elemdataadr[f]), int(m.flex_elemnum[f]); F = m.flex_elem[e0:e0 + 3 * en].reshape(-1, 3).astype(int)
    elif dim == 3:
        s0, sn = int(m.flex_shelldataadr[f]), int(m.flex_shellnum[f]); F = m.flex_shell[s0:s0 + 3 * sn].reshape(-1, 3).astype(int)
    else:
        continue
    if int(m.flex_group[f]) > 2 or len(F) == 0:
        continue
    rgba = (m.mat_rgba[m.flex_matid[f]] if m.flex_matid[f] >= 0 else m.flex_rgba[f]).astype(float)
    if rgba[3] <= 0:
        continue
    raw = FL[:, a:a + n].astype(float)
    lev = flex_levels(raw[0], F)
    Vt = []; F2 = None
    for t in range(T):
        V2, F2 = smooth_flex(raw[t], F, lev); Vt.append(V2.astype(np.float32))
    k = len(surfs)
    arrs[f'v{k}'] = Vt[0]; arrs[f'f{k}'] = F2.astype(np.int32); arrs[f'fv{k}'] = np.array(Vt)
    mi = mat_index(dict(mat_key(rgba, None, 0.2, 0.1, 0.0), roughness=0.85, cloth=True))
    if nm == 'sheet': cam['sheet_c'] = [float(x) for x in raw[0].mean(0)]
    surfs.append(dict(i=k, name=nm, kind='flex', mat=mi, smooth=True, uv=False, two_sided=dim == 2, levels=lev)); nfl += 1
if pts:
    P = np.load(pts).astype(np.float32); arrs['points'] = P
np.savez(os.path.join(out, 'scene.npz'), **arrs)
job = dict(near_cut=cut, scene_npz=os.path.join(out, 'scene.npz'), surfaces=surfs, materials=mats, cam=cam, nframes=T, points=bool(pts))
json.dump(job, open(os.path.join(out, 'job.json'), 'w'), indent=1)
print('export', rec, 'surfaces', len(surfs), 'dyn', ndyn, 'flex', nfl, 'materials', len(mats), 'textures', sum(1 for v in TEXW.values() if v), 'frames', T, flush=True)
