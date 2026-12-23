"""S3 support sweep = the remove-support test on a whole scene.

Every support is deleted in turn and the scene runs T_SIM seconds. The paths are set by configure() (work copy inside
the caller's work_dir; the source scene is never written); inventory() returns its document as well as writing it.
drop = centre-of-mass drop after T_SIM with S deleted; class grey = co-supported, red = drop < RED_FRAC * H, green =
else, 'no H' kept.
Classes mean: green = the rider falls when its support is deleted (it really rested on it); red = it does
not fall (held by something the scene does not show as a support); grey = co-supported, not judged.
0 model calls; MuJoCo 4 python.
"""
import json, shutil, re, time
from pathlib import Path
import numpy as np
import mujoco

SUPPORT_FRAC = 0.05   # a contact counts as support when it carries at least this share of the rider's weight
RED_FRAC = 0.5        # drop < 50 % of H = does not fall
FIX_REACH = 0.012     # m, reach of the search for a fixed object that touches the rider
T_SIM, FPS = 3.0, 20
THREADS = 4
G9 = 9.81
TEXTILE_KW = ["mattress", "cloth", "tablecloth", "towel", "sheet", "bedspread", "quilt", "duvet", "blanket", "throw", "pillow", "cushion", "curtain",
              "drape", "rug", "carpet", "fabric", "linen", "garment", "clothes", "shirt", "jacket", "coat", "sock", "plush"]
BAG_KW = ["fabric", "canvas", "tote"]
SRC = OUT = WORK = SWEEP = None


def configure(scene_xml, objects_json, work_dir, seconds=None):
    """Set the paths of one sweep: a work copy of the scene folder inside work_dir (symlinks + the copied xml)."""
    global SRC, OUT, WORK, SWEEP, T_SIM
    SRC, OUT = Path(scene_xml).resolve(), Path(work_dir)
    WORK, SWEEP = OUT / "work", OUT / "sweep"
    WORK.mkdir(parents=True, exist_ok=True)
    SWEEP.mkdir(parents=True, exist_ok=True)
    if seconds:
        T_SIM = float(seconds)
    oj = WORK / "objects.json"
    if Path(objects_json).resolve() != (SRC.parent / "objects.json").resolve() and not oj.exists():
        shutil.copyfile(objects_json, oj)


def work_copy():
    dst = WORK / SRC.name
    if not dst.exists():
        shutil.copyfile(SRC, dst)
    for e in SRC.parent.iterdir():
        if e.name != SRC.name and not (WORK / e.name).exists():
            (WORK / e.name).symlink_to(e)
    return dst


def subtree(m, root):
    out, kids = {root}, {}
    for b in range(1, m.nbody):
        kids.setdefault(int(m.body_parentid[b]), []).append(b)
    st = [root]
    while st:
        for c in kids.get(st.pop(), []):
            out.add(c); st.append(c)
    return out


def objects(m):
    man = json.loads((WORK / "objects.json").read_text())
    objs = {}
    for o in man["objects"]:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, o["body"])
        if b >= 0:
            objs[o["body"]] = (subtree(m, b), o["what"])
    for a in list(objs):
        for c in objs:
            if a != c and objs[c][0] < objs[a][0]:
                objs[a] = (objs[a][0] - objs[c][0], objs[a][1])
    struct = set()
    for s in man["structure"]:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, s)
        if b >= 0:
            struct |= subtree(m, b)
    return objs, struct


def owner_map(m, objs, struct):
    own = {}
    for o, (bs, _) in objs.items():
        for b in bs:
            own[b] = o
    for b in range(m.nbody):
        if b not in own:
            own[b] = "structure" if (b in struct or b == 0) else "other"
    return own


def is_free(m, b):
    return any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))


def iscol(m, g):
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def gbox(m, d, g):
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    R = d.geom_xmat[g].reshape(3, 3)
    cw = d.geom_xpos[g] + R @ c; hw = np.abs(R) @ h
    return cw - hw, cw + hw


def com(m, d, bs):
    bs = list(bs); w = m.body_mass[bs]
    if w.sum() <= 0:
        return d.xpos[bs[0]].copy()
    return (d.xipos[bs] * w[:, None]).sum(0) / w.sum()


def mass(m, bs):
    return float(m.body_mass[list(bs)].sum())


def pair_forces(m, d, own):
    """dict (A, B) -> world-z force that B applies on A (summed over contacts), plus contact points z list per pair."""
    F, Pz = {}, {}
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        fw = c.frame.reshape(3, 3).T @ f6[:3]          # force on geom2 (normal from geom1 to geom2)
        a, b = own[int(m.geom_bodyid[c.geom2])], own[int(m.geom_bodyid[c.geom1])]
        if a == b:
            continue
        F[(a, b)] = F.get((a, b), 0.0) + fw[2]          # on a (geom2's object) from b
        F[(b, a)] = F.get((b, a), 0.0) - fw[2]
        Pz.setdefault((a, b), []).append((float(c.pos[2]), float(fw[2]))); Pz.setdefault((b, a), []).append((float(c.pos[2]), -float(fw[2])))
    return F, Pz


def ray_mask(mr, d, p, mask):
    """one mj_ray straight down from p in the ray model mr, only geoms with mask True are visible (mj_ray skips alpha-0 geoms).
    returns (z, geom) or (None, None)."""
    mr.geom_rgba[:, 3] = mask.astype(float)
    gid = np.array([-1], np.int32)
    t = mujoco.mj_ray(mr, d, np.array(p, float), np.array([0, 0, -1.0]), None, 1, -1, gid)
    return (None, None) if t < 0 else (float(p[2] - t), int(gid[0]))


def textile(name, what):
    s = (name + " " + what).lower()
    if re.search(r"\bmat\b", s) and not re.search(r"\brug|carpet", s):
        return False
    if "bag" in s and any(k in s for k in BAG_KW):
        return True
    return any(k in s for k in TEXTILE_KW)


def build(delete=()):
    spec = mujoco.MjSpec.from_file(str(work_copy()))
    for k in list(spec.keys):
        spec.delete(k)
    for name in delete:
        spec.delete(spec.body(name))
    return spec.compile()


def sim(m, T=T_SIM):
    d = mujoco.MjData(m)
    mujoco.mju_threadpool(d, THREADS)
    mujoco.mj_forward(m, d)
    every = int(round(1 / (FPS * m.opt.timestep))); n = int(round(T / m.opt.timestep))
    QP = []
    for i in range(n + 1):
        if i % every == 0:
            QP.append(d.qpos.copy())
        if i < n:
            mujoco.mj_step(m, d)
    return d, np.array(QP)


def inventory():
    m = build(); d = mujoco.MjData(m)
    d.qpos[:] = np.load(OUT / "control.npz")["qpos"][-1]; mujoco.mj_forward(m, d)
    objs, struct = objects(m); own = owner_map(m, objs, struct)
    # ray models (rgba only; same kinematics as m, so they share d): mj_ray skips geoms with alpha 0, and collision geoms can have alpha 0
    m_ray = build(); m_ray.geom_matid[:] = -1          # mj_ray takes alpha from the material when a geom has one
    gown = np.array([own[int(m.geom_bodyid[g])] for g in range(m.ngeom)], dtype=object)
    colmask = np.array([iscol(m, g) for g in range(m.ngeom)])   # rule 5: collision geoms only
    free = {o: is_free(m, min(bs)) for o, (bs, _) in objs.items()}
    W = {o: mass(m, bs) * G9 for o, (bs, _) in objs.items()}
    F, Pz = pair_forces(m, d, own)
    sup = {}                                             # A -> {B: Fz}
    for (a, b), f in F.items():
        if a in objs and free[a] and W[a] > 0 and f >= SUPPORT_FRAC * W[a]:
            sup.setdefault(a, {})[b] = f
    # weight check: total upward force on free objects vs weight
    wcheck = {o: (sum(f for (a, b), f in F.items() if a == o), W[o]) for o in objs if free[o]}
    supports = sorted({b for a, bs in sup.items() for b in bs if b in objs})
    inv = {"rule": __doc__, "support_frac": SUPPORT_FRAC, "supports": {}, "weight_check": wcheck}
    carried = {}                                         # B -> direct free riders
    for a, bs in sup.items():
        for b in bs:
            carried.setdefault(b, set()).add(a)
    fixed_objs = [o for o in objs if not free[o]]
    for S in supports:
        riders, front = set(carried.get(S, ())), set(carried.get(S, ()))
        while front:
            nxt = set()
            for r in front:
                nxt |= {x for x in carried.get(r, ()) if x not in riders and x != S}
            riders |= nxt; front = nxt
        greyset = set()                                  # addendum B: grey = co-supported by anything but S and non-grey riders (fixed point)
        while True:
            g2 = {r for r in riders if any(b != S and (b not in riders or b in greyset) for b in sup[r])}
            if g2 == greyset:
                break
            greyset = g2
        rows = {}
        for r in sorted(riders):
            others = {b: f for b, f in sup[r].items() if b != S and (b not in riders or b in greyset)}
            c = com(m, d, objs[r][0])
            chain, fr = [r], [r]                         # r and, below it, the riders that carry it (transitive)
            while fr:
                fr = [b for x in fr for b in sup.get(x, {}) if b in riders and b not in chain]
                chain += fr
            zs, how = None, None
            for x in chain:                              # rule 5 (addendum B): first chain member whose centre is above S
                cx = com(m, d, objs[x][0])
                zs, _ = ray_mask(m_ray, d, cx, colmask & (gown == S))
                if zs is not None:
                    how = "ray" if x == r else "ray via " + x
                    break
            if zs is None:                               # beside / under S: force-weighted z of the upward contacts of the chain on S
                zz = [(z, f) for x in chain for z, f in Pz.get((x, S), []) if f > 0]
                zs = (sum(z * f for z, f in zz) / sum(f for z, f in zz)) if zz else None; how = "contact"
            zn, on = (None, None)
            if zs is not None:
                zn, gn = ray_mask(m_ray, d, [c[0], c[1], zs - 1e-3], colmask & ~np.isin(gown, list(riders | {S, "other"})))
                on = None if gn is None else own[int(m.geom_bodyid[gn])]
            rows[r] = {"direct": r in carried.get(S, ()), "free": True, "what": objs[r][1], "textile": textile(r, objs[r][1]),
                       "co_support": {k: round(v / W[r], 3) for k, v in others.items()}, "grey": bool(others),
                       "com_rest": c.tolist(), "z_surf": zs, "z_next": zn, "next_owner": on, "H": (zs - zn) if (zs is not None and zn is not None) else None,
                       "surf_how": how, "fz_from_S_frac": round(sup[r].get(S, 0) / W[r], 3)}
        # fixed objects whose footprint lies within 1 cm above S
        fl = []
        for o in fixed_objs:
            if o == S:
                continue
            gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in objs[o][0] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
            if not gs:
                continue
            B = [gbox(m, d, g) for g in gs]
            lo = np.min([b[0] for b in B], 0); hi = np.max([b[1] for b in B], 0)
            cx, cy = (lo[:2] + hi[:2]) / 2; ex, ey = (hi[:2] - lo[:2]) / 4
            hit = False
            for px, py in ((cx, cy), (cx - ex, cy - ey), (cx + ex, cy - ey), (cx - ex, cy + ey), (cx + ex, cy + ey)):
                zh, _ = ray_mask(m_ray, d, [px, py, lo[2] + 0.002], gown == S)     # any geom of S (visual or collision)
                if zh is not None and zh >= lo[2] + 0.002 - FIX_REACH:
                    hit = True
                if hit:
                    break
            if hit:
                fl.append({"object": o, "what": objs[o][1], "lowest_z": float(lo[2]), "check": "needs photo check"})
        nested = [o for o in objs if o != S and objs[o][0] and min(objs[o][0]) in subtree(m, min(objs[S][0]))]
        inv["supports"][S] = {"what": objs[S][1], "free": free[S], "riders": rows, "fixed_within_1cm": fl, "deleted_with_S": nested}
    inv["objects"] = {o: {"free": free[o], "what": w, "textile": textile(o, w), "mass": W[o] / G9} for o, (bs, w) in objs.items()}
    (OUT / "inventory.json").write_text(json.dumps(inv, indent=1))
    return inv


def control():
    m = build(); d, QP = sim(m, T_SIM)
    np.savez_compressed(OUT / "control.npz", qpos=QP)
    return bool(np.all(np.isfinite(QP)))


def one(S, inv):
    """Delete support S alone, T_SIM of gravity; per rider of S: centre-of-mass drop."""
    m = build([S])
    objs, struct = objects(m)
    d, QP = sim(m, T_SIM)
    ok = bool(np.all(np.isfinite(QP)))
    d0 = mujoco.MjData(m); d0.qpos[:] = QP[0]; mujoco.mj_forward(m, d0)
    rows = {}
    for r in inv["supports"][S]["riders"]:
        c0 = com(m, d0, objs[r][0]); c1 = com(m, d, objs[r][0])
        rows[r] = {"drop": float(c0[2] - c1[2])}
    res = {"S": S, "finite": ok, "riders": rows}
    (SWEEP / (S + ".json")).write_text(json.dumps(res, indent=1))
    return res


def classify(inv, sweeps):
    edges, invalid = [], []
    for S, v in inv["supports"].items():
        r3 = sweeps.get(S)
        if r3 is None:
            invalid.append([S, "missing"]); continue
        if not r3["finite"]:
            invalid.append([S, "NaN"]); continue
        for r, x in v["riders"].items():
            y = r3["riders"][r]
            if x["grey"]:
                c = "grey"
            elif x["H"] is None:
                c = "no H"
            else:
                c = "red" if y["drop"] < RED_FRAC * x["H"] else "green"
            edges.append({"support": S, "rider": r, "class": c, "drop": y["drop"], "H": x["H"], "textile": x["textile"],
                          "co_support": x["co_support"], "direct": x["direct"]})
    return edges, invalid


def run(scene_xml, objects_json, work_dir, seconds=None, log=None):
    """Whole-scene sweep: control settle -> inventory (supports, riders, H, grey) -> one deletion run per support ->
    classes. -> {"edges": [{support, rider, class, drop, H, ...}], "invalid", "supports", "counts", "wall_s"}."""
    t0 = time.time()
    configure(scene_xml, objects_json, work_dir, seconds)
    finite = control()
    inv = json.loads(json.dumps(inventory()))          # same JSON round trip as the experiment (tuples -> lists, numpy -> float)
    sweeps = {}
    for k, S in enumerate(sorted(inv["supports"])):
        sweeps[S] = one(S, inv)
        if log:
            log(f"{k + 1}/{len(inv['supports'])} {S} {time.time() - t0:.0f}s")
    edges, invalid = classify(inv, sweeps)
    cnt = {}
    for e in edges:
        cnt[e["class"]] = cnt.get(e["class"], 0) + 1
    res = {"edges": edges, "invalid": invalid, "supports": len(inv["supports"]), "control_finite": finite, "counts": cnt,
           "t_sim": T_SIM, "wall_s": round(time.time() - t0, 1)}
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    return res
