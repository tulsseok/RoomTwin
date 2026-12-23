"""harness/skills/s3_mujoco_behaviour/probe.py - behaviour probes of soft materials and moving parts.

Why: the builder writes young / damping itself, and the P3 settle at rest does not show whether a mattress dents or a
cushion bounces like rubber. This file = the standard probes on one object at a time in its own small sub-scene, the
reference check (behaviour_ranges.tsv) and the probe -> flag -> agent -> re-probe loop (behaviour_loop).

Probes (each object alone, so a probe costs seconds, not a room settle):
  press   (dim-3 flex)  the flex rotated so its thinnest principal axis is vertical, on a flat rigid support (like the
          ASTM D3574 B1 indentation test: foam on a flat plate), a 203 mm disc indentor (323 cm^2, B1) driven to 25 % and
          50 % of the rest thickness and held; force from the contact forces -> force-dent curve, F25, F50, dent at 50 /
          100 / 200 N (interpolated); release -> recovery time, overshoot above rest, oscillation count, residual dent.
          (B1 reads 65 %; 50 % here because a coarse tet grid inverts beyond it - deviation from the standard.)
  drop    (dim-3 flex)  a 1 kg 203 mm disc dropped from 0.15 m onto the supported flex -> rebound height ratio (approximates
          the ASTM D3574 H ball rebound; protocol differs: disc not ball, because a 16 mm ball falls between vertices).
  bend    (dim-2 flex)  a 25 mm x 100 mm overhanging strip of the object's material (young, poisson, thickness, damping,
          areal density = flex mass / area) clamped at one end -> chord angle -> Peirce bending length
          c = l (cos(theta/2) / (8 tan theta))^(1/3) (ASTM D1388 cantilever; one overhang instead of the 41.5 deg search).
  corner  (dim-2 flex)  the object's sheet on a floor plane, its outermost corner vertex pulled outward toward 0.3 m with
          at most 20 N for 1 s, held 1 s -> corner travel, centroid travel (slide), max edge stretch.  No reference range
          (behaviour shown to the agent only).
  pull    (limited hinge / slide joint)  the object alone (other objects dropped, own free joint removed), 22 N at the
          farthest point of the moving part (ADA 309.4: operable parts <= 22.2 N) for 1 s, released 1.5 s -> open
          fraction reached, change after release (swing-back), speed at the end.
Every probe writes numbers + a strip image (side view of the probe) the agent can see.
0 model calls; MuJoCo 4.x + numpy (+ PIL for the strip images; images skipped with a note when rendering fails).
"""
from __future__ import annotations

import csv
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

RANGES_TSV = Path(__file__).with_name("behaviour_ranges.tsv")
PAD_R = 0.1015            # ASTM D3574 B1 indentor 203 mm diameter (323 cm^2)
PAD_HALF_H = 0.01
DROP_KG, DROP_H = 1.0, 0.15   # [arbitrary] drop disc mass / drop height
PRESS_FRACS = (0.25, 0.50)    # B1 reads 25 % and 65 %; 65 % replaced by 50 % (coarse tets invert beyond)
RAMP_S, HOLD_S, REC_S, SETTLE_S = 0.25, 0.15, 1.0, 0.5  # [arbitrary] probe phases (sim seconds); short windows:
#   time budget of the loop <= 5 min per room, ~1 s sim windows
FORCES_N = (50.0, 100.0, 200.0)                        # dent read at these forces
NEAR_M = 0.06             # vertices within 6 cm (xy) of the pad centre measure the top surface (as cushion_press.py)
REC_TOL_FRAC, REC_TOL_M = 0.05, 0.003   # [arbitrary] recovered = dent <= max(5 % of thickness, 3 mm)
OSC_M = 0.002             # [arbitrary] a sign change of (surface - rest) beyond 2 mm counts as one oscillation
STRIP_W, STRIP_L, STRIP_DX = 0.025, 0.10, 0.01           # D1388 strip 25 mm wide; overhang 10 cm; grid 1 cm
BEND_S = 1.0
CORNER_PULL_M, CORNER_MAX_N = 0.3, 20.0                  # [arbitrary] 0.3 m, 20 N
PULL_S = 1.0
CLOTH_SQ_M, DRAPE_S = 0.8, 1.0                           # [arbitrary] material square 0.8 m; 1 s windows (time budget)
ELAST_KEYS = ("young", "poisson", "damping", "thickness")
FULL_VERTS_ROOM_MAX = 1200  # = candidates.FLEX_VERTS_ROOM_MAX: simulated (vertex-dof) soft vertices of the room after
#                             the loop. Measured (S3 rest 1 s, 1 process): ~110 such vertices 10 s; cloth
#                             736 + 270 with trilinear volumes 68 s; + full mattress / sofa 160 s.
VERTS_MAX = 900           # [arbitrary, time budget] a proposed grid above this many vertices is refused (mattress at
#                           0.10 m = 897 verts: probe 27 s; the room cap FLEX_VERTS_ROOM_MAX is 1200 for interpolated rooms)
LIMITS = {"young": (5e2, 5e7), "poisson": (0.0, 0.49), "damping": (0.0, 1.0), "thickness": (1e-4, 0.05),
          "mass": (0.01, 500.0), "friction": (0.05, 1.5), "spacing": (0.02, 0.2)}


def _mj():
    import mujoco
    return mujoco


# ----------------------------------------------------------------------------------------------- scene reading
def flex_table(scene_xml) -> list:
    """Every <flexcomp> of the scene: name, object, dim, points (N,3), elements, its elasticity / contact attributes."""
    root = ET.parse(str(scene_xml)).getroot()
    out = []
    for fc in root.iter("flexcomp"):
        name = fc.get("name") or ""
        if fc.get("point") is None:
            continue                                    # grid flexcomps (not written by S2 build_mjcf) are not probed
        P = np.array([float(v) for v in fc.get("point").split()]).reshape(-1, 3)
        el = fc.find("elasticity")
        ct = fc.find("contact")
        out.append({"name": name, "object": name.split("/", 1)[0], "dim": int(fc.get("dim", "2")), "points": P,
                    "element": fc.get("element"), "radius": float(fc.get("radius", "0.005")), "mass": float(fc.get("mass", "1")),
                    "dof": fc.get("dof"), "elasticity": dict(el.attrib) if el is not None else {},
                    "contact": dict(ct.attrib) if ct is not None else {},
                    "edge": dict(fc.find("edge").attrib) if fc.find("edge") is not None else {}})
    return out


def load_ranges(path=RANGES_TSV) -> list:
    rows = []
    with open(path) as f:
        for r in csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter="\t"):
            r["low"] = float(r["low"]) if r["low"] not in ("", "-") else None
            r["high"] = float(r["high"]) if r["high"] not in ("", "-") else None
            r["keywords"] = [k.strip() for k in r["keywords"].split(",") if k.strip()]
            rows.append(r)
    return rows


def category(name: str, label: str = "", probes=("press", "drop", "bend"), ranges=None) -> str | None:
    """Category of a flex / joint from the keyword column: matched on "<label>/<part name>" (lower case); a '+' joins
    words that must all appear; the longest match wins; only categories that have a row of one of `probes`.
    General words only (no scene names)."""
    ranges = ranges if ranges is not None else load_ranges()
    obj, _, part = name.partition("/")
    text = f"{(label or obj).lower()}/{part.lower()}"
    best = None
    for r in ranges:
        if r["probe"] not in probes:
            continue
        for k in r["keywords"]:
            toks = [t for t in k.lower().split("+") if t]
            if toks and all(t in text for t in toks):
                score = sum(len(t) for t in toks)
                if best is None or score > best[0]:
                    best = (score, r["category"])
    return best[1] if best else None


def _elastic(f, over=None):
    e = dict(f["elasticity"])
    for k, v in (over or {}).items():
        if k in ELAST_KEYS and v is not None:
            e[k] = f"{float(v):.6g}"
    return e


def _attrs(d):
    return " ".join(f'{k}="{v}"' for k, v in d.items())


def _pca_frame(P):
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    R = V[:, ::-1].T                                    # rows: largest, middle, smallest axis
    if np.linalg.det(R) < 0:
        R[1] *= -1
    return c, R


def _opt(scene_xml):
    t = Path(scene_xml).read_text()
    m = re.search(r"<option[^>]*/>", t)
    return m.group(0) if m else '<option timestep="0.002"/>'


def _flex_xml(f, P, over=None, extra_children=""):
    """One flexcomp element with points P (world of the sub-scene) and the (overridden) material numbers."""
    mass = float((over or {}).get("mass") or f["mass"])
    dof = (over or {}).get("dof") or f["dof"]
    a = {"name": f["name"], "type": "direct", "dim": str(f["dim"]), "radius": f"{f['radius']:g}", "mass": f"{mass:.6g}",
         "rgba": "0.85 0.82 0.75 1", "point": " ".join(f"{v:.6f}" for v in P.ravel()), "element": f["element"]}
    if dof:
        a["dof"] = dof
    ch = f'<elasticity {_attrs(_elastic(f, over))}/>'
    if f["contact"]:
        ch += f'<contact {_attrs(f["contact"])}/>'
    if f["edge"]:
        ch += f'<edge {_attrs(f["edge"])}/>'
    return f'<flexcomp {_attrs(a)}>{ch}{extra_children}</flexcomp>'


def _cam(name, pos, look):
    pos, look = np.asarray(pos, float), np.asarray(look, float)
    z = pos - look
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    return f'<camera name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}"/>'


class _Snap:
    """Side-view frames of a sub-scene (offscreen). Fails soft: no GL -> no frames, a note instead."""

    def __init__(self, m, w=240, h=180):
        self.frames, self.note = [], None
        try:
            mj = _mj()
            self.r = mj.Renderer(m, h, w)
        except Exception as e:                           # noqa: BLE001 - images are optional, numbers are not
            self.r, self.note = None, f"no strip image: {type(e).__name__}: {e}"

    def grab(self, d, label):
        if self.r is None:
            return
        try:
            self.r.update_scene(d, camera="side")
            self.frames.append((label, self.r.render().copy()))
        except Exception as e:                           # noqa: BLE001
            self.note = f"no strip image: {type(e).__name__}: {e}"
            self.r = None

    def save(self, path):
        if not self.frames:
            return None
        from PIL import Image, ImageDraw
        h, w = self.frames[0][1].shape[:2]
        im = Image.new("RGB", (w * len(self.frames), h + 16), "white")
        dr = ImageDraw.Draw(im)
        for i, (lab, fr) in enumerate(self.frames):
            im.paste(Image.fromarray(fr), (i * w, 16))
            dr.text((i * w + 3, 2), lab, fill=(0, 0, 0))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
        try:
            self.r.close()
        except Exception:                                # noqa: BLE001
            pass
        return str(path)


def _pad_force(mj, m, d, gid):
    tot, f6 = 0.0, np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if gid in (c.geom[0], c.geom[1]):
            mj.mj_contactForce(m, d, i, f6)
            tot += abs(f6[0] * c.frame[2])
    return tot


def _tet_sign(V, el):
    a, b, c, dd = (V[el[:, i]] for i in range(4))
    return np.sign(np.einsum("ij,ij->i", np.cross(b - a, c - a), dd - a))


# ----------------------------------------------------------------------------------------------- dim-3 probes
def _volume_scene(f, over, opt, drop=False):
    c, R = _pca_frame(f["points"])
    P = (f["points"] - c) @ R.T
    P[:, :2] -= P[:, :2].mean(0)
    P[:, 2] -= P[:, 2].min() - f["radius"] - 0.001
    ext = P.max(0) - P.min(0)
    if (over or {}).get("spacing"):
        # a proposed grid spacing cannot be tried on the builder's own points: a box grid of the flex's principal
        # extents at that spacing stands in (soft volumes are library soft_cushion box grids or close to them)
        sp = float(over["spacing"])
        cnt = [max(3, int(round(e / sp)) + 1) for e in ext]
        g = np.array([(x, y, z) for x in np.linspace(-ext[0] / 2, ext[0] / 2, cnt[0]) for y in np.linspace(-ext[1] / 2, ext[1] / 2, cnt[1])
                      for z in np.linspace(0, ext[2], cnt[2])])
        g[:, 2] += f["radius"] + 0.001
        idx = lambda i, j, k: (i * cnt[1] + j) * cnt[2] + k          # noqa: E731
        tets = []
        for i in range(cnt[0] - 1):
            for j in range(cnt[1] - 1):
                for k in range(cnt[2] - 1):
                    v = [idx(i + a, j + b, k + e) for a, b, e in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
                    for t in ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)):
                        tets += [v[q] for q in t]
        tt = np.array(tets).reshape(-1, 4)
        a_, b_, c_, d_ = (g[tt[:, q]] for q in range(4))
        neg = np.einsum("ij,ij->i", np.cross(b_ - a_, c_ - a_), d_ - a_) < 0
        tt[neg] = tt[neg][:, [0, 2, 1, 3]]
        f = dict(f, element=" ".join(map(str, tt.ravel())))
        P = g
    top = float(P[:, 2].max())
    side = _cam("side", (0.0, -(0.75 * ext[0] + 0.25), top + 0.10), (0.0, 0.0, top * 0.5))
    if drop:
        body = (f'<body name="pad" pos="0 0 {top + DROP_H + PAD_HALF_H + f["radius"]:.4f}"><freejoint/>'
                f'<geom name="pad" type="cylinder" size="{PAD_R} {PAD_HALF_H}" mass="{DROP_KG}" rgba="0.3 0.4 0.8 1"/></body>')
    else:
        body = (f'<body name="pad" mocap="true" pos="0 0 {top + 0.3:.4f}">'
                f'<geom name="pad" type="cylinder" size="{PAD_R} {PAD_HALF_H}" rgba="0.3 0.4 0.8 1"/></body>')
    xml = (f'<mujoco><compiler angle="radian" autolimits="true"/>{opt}<visual><global offwidth="640" offheight="480"/></visual>'
           f'<worldbody><light pos="0 -1 3" dir="0 0.3 -1"/>{side}'
           f'<geom name="support" type="plane" size="5 5 .1" rgba="0.6 0.6 0.6 1"/>{body}{_flex_xml(f, P, over)}</worldbody></mujoco>')
    return xml, P


def press(f, over=None, opt='<option timestep="0.002"/>', image=None) -> dict:
    """Indentation probe of one dim-3 flex (see module doc). over = material numbers to try (young, poisson, damping, mass, dof)."""
    mj = _mj()
    t0 = time.time()
    xml, P = _volume_scene(f, over, opt)
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "pad")
    el = m.flex_elem[:m.flex_elemnum[0] * 4].reshape(-1, 4) if f["dim"] == 3 else None
    mj.mj_forward(m, d)
    s0 = _tet_sign(d.flexvert_xpos, el) if el is not None else None
    near = np.linalg.norm(d.flexvert_xpos[:, :2], axis=1) < NEAR_M
    if near.sum() < 3:
        near = np.argsort(np.linalg.norm(d.flexvert_xpos[:, :2], axis=1))[:5]
    top = lambda: float(d.flexvert_xpos[near, 2].max())
    dt = m.opt.timestep
    snap = _Snap(m) if image else None
    finite = True

    def run(sec, z_of_t=None, rec=None):
        nonlocal finite
        n = int(round(sec / dt))
        t1 = d.time
        for i in range(n):
            if z_of_t is not None:
                d.mocap_pos[0, 2] = z_of_t(d.time - t1)
            mj.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                finite = False
                return
            if rec is not None and i % 5 == 0:
                rec.append(d)

    run(SETTLE_S)
    rest = top()
    thick = rest
    if snap:
        snap.grab(d, "rest")
    curve = []
    rec = type("R", (), {"append": lambda self, dd: curve.append((round(rest - top(), 5), round(_pad_force(mj, m, dd, gid), 3)))})()
    pad0 = rest + PAD_HALF_H + 0.002
    holds, inverted = {}, 0
    z = pad0
    for frac in PRESS_FRACS:
        z_to = rest - frac * thick + PAD_HALF_H
        za = z
        run(RAMP_S, lambda t, za=za, zb=z_to: za + (zb - za) * min(1.0, t / RAMP_S), rec)
        fs = []
        n = int(round(HOLD_S / dt))
        for i in range(n):
            d.mocap_pos[0, 2] = z_to
            mj.mj_step(m, d)
            fs.append(_pad_force(mj, m, d, gid))
        if not np.isfinite(d.qpos).all():
            finite = False
        # the hold is short (time budget) and a damped grid still relaxes: the resting force is extrapolated from three
        # equally spaced samples of F(t) = F_inf + A exp(-t / tau) (Aitken delta-squared); falls back to the last sample
        k3 = max(1, (n - 1) // 2)
        f0, f1, f2 = (float(np.mean(fs[max(0, i - 3):i + 1])) for i in (0, k3, 2 * k3))
        den = f0 + f2 - 2 * f1
        f_inf = (f0 * f2 - f1 * f1) / den if abs(den) > 1e-6 * max(1.0, abs(f2)) else f2
        f_inf = f2 if not (0.0 <= f_inf <= f2) or f1 >= f0 else f_inf
        holds[frac] = {"force_N": round(float(f_inf), 2), "force_end_of_hold_N": round(f2, 2), "dent_m": round(rest - top(), 4)}
        if el is not None:
            inverted = max(inverted, int((_tet_sign(d.flexvert_xpos, el) != s0).sum()))
        if snap:
            snap.grab(d, f"{int(frac * 100)}% {holds[frac]['force_N']:.0f}N")
        z = z_to
    d.mocap_pos[0, 2] = rest + 1.0                       # release: indentor leaves at once
    surf = []
    n = int(round(REC_S / dt))
    for i in range(n):
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        surf.append(top() - rest)
        if snap and i in (int(0.1 / dt), int(0.4 / dt), n - 1):
            snap.grab(d, f"release +{(i + 1) * dt:.1f}s")
    surf = np.array(surf) if surf else np.zeros(1)
    tol = max(REC_TOL_FRAC * thick, REC_TOL_M)
    ok = np.where(np.abs(surf) <= tol)[0]
    rec_s, rec_how = (round(float((ok[0] + 1) * dt), 3), "seen") if len(ok) else (None, "not recovered in the window")
    if rec_s is None and len(surf) > 20:
        # the window is 1 s; a slow (foam-like) refill is extrapolated from the exponential decay of the dent over the
        # second half of the window: dent(t) = dent(t1) exp(-(t - t1) / tau) -> time to reach tol. A dent that does not
        # shrink (collapsed grid) stays None.
        a, b = -surf[len(surf) // 2], -surf[-1]
        t_half = (len(surf) - len(surf) // 2) * dt
        if a > b > tol and b < 0.9 * a:
            tau = t_half / math.log(a / b)
            rec_s, rec_how = round(float(len(surf) * dt + tau * math.log(b / tol)), 3), "extrapolated (exponential)"
    sig = np.sign(np.where(np.abs(surf) > OSC_M, surf, 0))
    sig = sig[sig != 0]
    osc = int((np.diff(sig) != 0).sum()) if len(sig) > 1 else 0
    # oscillation period (for the agent / scripted agent: critical damping estimate) from zero crossings of surf
    zc = np.where(np.diff(np.sign(surf)) != 0)[0]
    period = float(2 * np.mean(np.diff(zc)) * dt) if len(zc) >= 3 else None
    cur = sorted(set(curve))
    dent_at = {}
    for F in FORCES_N:                                   # first time the loading curve reaches F
        hit = [dn for dn, fo in curve if fo >= F]
        dent_at[str(int(F))] = round(hit[0], 4) if hit else None
    res = {"probe": "press", "flex": f["name"], "thickness_m": round(thick, 4),
           "F25_N": holds[0.25]["force_N"], "F50_N": holds[0.5]["force_N"], "holds": {str(k): v for k, v in holds.items()},
           "dent_at_N": dent_at, "dent_at_N_note": "null = force not reached up to 50 % of the thickness",
           "recovery_s": rec_s, "recovery_how": rec_how, "overshoot_m": round(float(max(0.0, surf.max())), 4),
           "overshoot_frac": round(float(max(0.0, surf.max())) / max(holds[0.5]["dent_m"], 0.25 * thick, 1e-3), 3),
           "oscillations": osc, "period_s": round(period, 4) if period else None,
           "residual_m": round(max(0.0, float(-surf[-int(0.1 / dt):].mean())), 4) if rec_how != "extrapolated (exponential)" else 0.0, "inverted_tets": inverted, "finite": finite,
           "curve": curve[::4], "material": _elastic(f, over), "dof": (over or {}).get("dof") or f["dof"] or "full", "mass_kg": float((over or {}).get("mass") or f["mass"]),
           "wall_s": round(time.time() - t0, 2), "nvert": int(m.nflexvert),
           "extent_m": [round(float(e), 3) for e in (P.max(0) - P.min(0))],
           "pad_engaged": bool(holds[0.25]["dent_m"] >= 0.5 * 0.25 * thick),   # the indentor pressed the surface (not lost between vertices)
           "spacing_m": round(float((over or {}).get("spacing") or (np.prod(np.maximum(P.max(0) - P.min(0), 1e-3)) / len(P)) ** (1 / 3)), 4)}
    if snap:
        res["image"] = snap.save(image) or snap.note
    return res


def drop(f, over=None, opt='<option timestep="0.002"/>') -> dict:
    """Disc drop onto the supported flex -> rebound height ratio and bounce count."""
    mj = _mj()
    t0 = time.time()
    xml, P = _volume_scene(f, over, opt, drop=True)
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pad")
    # hold the disc while the flex settles, then let go
    q0 = d.qpos[:7].copy()
    for _ in range(int(SETTLE_S / m.opt.timestep)):
        d.qpos[:7], d.qvel[:6] = q0, 0
        mj.mj_step(m, d)
    near = np.linalg.norm(d.flexvert_xpos[:, :2], axis=1) < NEAR_M
    rest = float(d.flexvert_xpos[near, 2].max()) if near.any() else float(d.flexvert_xpos[:, 2].max())
    h0 = float(d.xpos[bid, 2] - PAD_HALF_H - rest)
    zs, finite = [], True
    for _ in range(int(1.0 / m.opt.timestep)):
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        zs.append(float(d.xpos[bid, 2] - PAD_HALF_H - rest))
    zs = np.array(zs)
    v = np.diff(zs)
    lows = [i for i in range(1, len(v)) if v[i - 1] < 0 <= v[i]]
    reb = 0.0
    if lows:
        after = zs[lows[0]:]
        up = np.where(np.diff(after) < 0)[0]
        apex = float(after[:up[0] + 1].max()) if len(up) else float(after.max())
        reb = max(0.0, apex) / h0
    bounces = sum(1 for i in lows if i + 1 < len(zs) and zs[min(len(zs) - 1, i + 50)] - zs[i] > 0.002)
    return {"probe": "drop", "flex": f["name"], "drop_h_m": round(h0, 3), "rebound_ratio": round(reb, 3),
            "bounces": int(bounces), "finite": finite, "wall_s": round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------------------------- dim-2 probes
def _area_density(f):
    P = f["points"]
    E = np.array([int(v) for v in f["element"].split()]).reshape(-1, 3)
    a = 0.5 * np.linalg.norm(np.cross(P[E[:, 1]] - P[E[:, 0]], P[E[:, 2]] - P[E[:, 0]]), axis=1).sum()
    return f["mass"] / max(a, 1e-9), float(a)


def bend(f, over=None, opt='<option timestep="0.002"/>', image=None) -> dict:
    """Cantilever strip of the sheet's material -> Peirce bending length (cm) (ASTM D1388 principle)."""
    mj = _mj()
    t0 = time.time()
    rho, area = _area_density(f)
    if over and over.get("mass"):
        rho *= float(over["mass"]) / f["mass"]
    nx, ny = int(round(STRIP_L / STRIP_DX)) + 3, 3          # 2 clamped columns behind the edge (x <= 0)
    pts, idx = [], {}
    for i in range(nx):
        for j in range(ny):
            idx[i, j] = len(pts)
            pts.append(((i - 2) * STRIP_DX, (j - 1) * STRIP_W / 2, 0.5))
    tri = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, e = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            tri += [a, b, c, a, c, e]
    pin = [idx[i, j] for i in range(3) for j in range(ny)]
    P = np.array(pts)
    mass = rho * (nx - 1) * STRIP_DX * STRIP_W
    el = _elastic(f, over)
    el.setdefault("elastic2d", "both")
    ch = f'<elasticity {_attrs(el)}/><contact contype="0" conaffinity="0"/><pin id="{" ".join(map(str, pin))}"/>'
    side = _cam("side", (0.05, -0.35, 0.47), (0.05, 0.0, 0.47))
    xml = (f'<mujoco><compiler autolimits="true"/>{opt}<visual><global offwidth="640" offheight="480"/></visual><worldbody>'
           f'<light pos="0 -1 2" dir="0 1 -1"/>{side}<geom type="box" size="0.03 0.03 0.01" pos="-0.03 0 0.489" rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>'
           f'<flexcomp name="strip" type="direct" dim="2" radius="0.001" mass="{mass:.6g}" rgba="0.85 0.6 0.3 1" '
           f'point="{" ".join(f"{v:.5f}" for v in P.ravel())}" element="{" ".join(map(str, tri))}">{ch}</flexcomp>'
           f'</worldbody></mujoco>')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    snap = _Snap(m) if image else None
    finite = True
    tips = [idx[nx - 1, j] for j in range(ny)]
    root = [idx[2, j] for j in range(ny)]
    angs = []
    n = int(BEND_S / m.opt.timestep)
    for i in range(n):
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        if i >= n - int(0.3 / m.opt.timestep):
            V = d.flexvert_xpos
            dx = V[tips, 0].mean() - V[root, 0].mean()
            dz = V[root, 2].mean() - V[tips, 2].mean()
            angs.append(math.atan2(dz, max(dx, 1e-9)))
        if snap and i in (0, n - 1):
            snap.grab(d, "start" if i == 0 else f"after {BEND_S:g} s")
    th = float(np.mean(angs)) if angs else float("nan")
    if not finite or not np.isfinite(th):
        c = None
    elif th <= 1e-3:
        c = 999.0
    elif th >= math.radians(89.0):
        c = 0.0
    else:
        c = 100.0 * STRIP_L * (math.cos(th / 2) / (8 * math.tan(th))) ** (1.0 / 3.0)
    res = {"probe": "bend", "flex": f["name"], "theta_deg": round(math.degrees(th), 2) if np.isfinite(th) else None,
           "bending_length_cm": round(c, 2) if c is not None else None, "areal_density_kg_m2": round(rho, 4),
           "sheet_area_m2": round(area, 3), "material": el, "finite": finite, "wall_s": round(time.time() - t0, 2)}
    if snap:
        res["image"] = snap.save(image) or snap.note
    return res


def _square(f, over, spacing=None, size=CLOTH_SQ_M):
    """A flat square of the sheet's MATERIAL at the sheet's own grid spacing (mean edge length of its triangles) or
    `spacing`: points (N,3) at z=0, triangles, mass, the material and contact attributes of the object."""
    P0 = f["points"]
    E = np.array([int(v) for v in f["element"].split()]).reshape(-1, 3)
    area = 0.5 * np.linalg.norm(np.cross(P0[E[:, 1]] - P0[E[:, 0]], P0[E[:, 2]] - P0[E[:, 0]]), axis=1).sum()
    sp = float(spacing or (over or {}).get("spacing") or math.sqrt(area / max(len(P0), 1)))   # effective grid spacing
    n = max(3, int(round(size / sp)) + 1)
    xs = np.linspace(-size / 2, size / 2, n)
    P = np.array([(x, y, 0.0) for x in xs for y in xs])
    tri = []
    for i in range(n - 1):
        for j in range(n - 1):
            a_, b_, c_, d_ = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            tri += [a_, b_, c_, a_, c_, d_]
    rho, _ = _area_density(f)
    if over and over.get("mass"):
        rho *= float(over["mass"]) / f["mass"]
    el = _elastic(f, over)
    el.setdefault("elastic2d", "both")
    ct = dict(f["contact"])
    if over and over.get("friction") is not None:
        ct["friction"] = " ".join([f"{float(over['friction']):.4g}"] + (ct.get("friction") or "1 0.005 0.0001").split()[1:])
    return P, tri, rho * size * size, el, ct, sp, n


def _sheet_xml(name, P, tri, mass, el, ct, radius):
    ch = f'<elasticity {_attrs(el)}/>' + (f'<contact {_attrs(ct)}/>' if ct else "")
    return (f'<flexcomp name="{name}" type="direct" dim="2" radius="{radius:g}" mass="{mass:.6g}" rgba="0.85 0.6 0.3 1" '
            f'point="{" ".join(f"{v:.5f}" for v in P.ravel())}" element="{" ".join(map(str, tri))}">{ch}</flexcomp>')


def drape(f, over=None, opt='<option timestep="0.002"/>', floor_friction="1 0.005 0.0001", image=None, spacing=None) -> dict:
    """Drape over a table edge: the material square (CLOTH_SQ_M) laid flat with half of it beyond the edge of a box
    'table' (0.5 m high); after DRAPE_S -> reach_frac = how far the hanging half still sticks out beyond the edge
    (1 = stays flat like a plate, 0 = hangs straight down), tip_drop_m, fold count along the hanging half's centre line."""
    mj = _mj()
    t0 = time.time()
    P, tri, mass, el, ct, sp, n = _square(f, over, spacing)
    half = CLOTH_SQ_M / 2
    P = P + np.array([0.0, 0.0, 0.5 + f["radius"] + 0.002])
    side = _cam("side", (0.75, -0.95, 0.75), (0.1, 0.0, 0.3))
    xml = (f'<mujoco><compiler autolimits="true"/>{opt}<visual><global offwidth="640" offheight="480"/></visual><worldbody>'
           f'<light pos="0 -1 2" dir="0 1 -1"/>{side}<geom name="floor" type="plane" size="5 5 .1" friction="{floor_friction}" rgba="0.6 0.6 0.6 1"/>'
           f'<geom name="table" type="box" size="{half} {half - 0.1} 0.25" pos="{-half} 0 0.25" friction="{floor_friction}" rgba="0.55 0.45 0.35 1"/>'
           f'{_sheet_xml("sq", P, tri, mass, el, ct, f["radius"])}</worldbody></mujoco>')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    snap = _Snap(m) if image else None
    finite, dt = True, m.opt.timestep
    nst = int(DRAPE_S / dt)
    for i in range(nst):
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        if snap and i in (0, nst // 3, nst - 1):
            snap.grab(d, f"drape {(i + 1) * dt:.1f}s sp {100 * sp:.0f}cm")
    V = d.flexvert_xpos
    hang = V[:, 0] > 0.0
    reach = float(V[hang, 0].max()) / half if hang.any() else 0.0
    tip = float(0.5 - V[hang, 2].min()) if hang.any() else 0.0
    mid = [i * n + n // 2 for i in range(n)]
    prof = V[mid][V[mid][:, 0] > 0.0]
    folds = 0
    if len(prof) >= 3:
        dz = np.diff(prof[:, 2])
        sg = np.sign(np.where(np.abs(dz) > 0.003, dz, 0))
        sg = sg[sg != 0]
        folds = int((np.diff(sg) != 0).sum()) if len(sg) > 1 else 0
    res = {"probe": "drape", "flex": f["name"], "spacing_m": round(sp, 4), "grid_n": n, "reach_frac": round(reach, 3),
           "tip_drop_m": round(tip, 3), "folds": folds, "finite": finite, "material": el, "wall_s": round(time.time() - t0, 2)}
    if snap:
        res["image"] = snap.save(image) or snap.note
    return res


GRIP_K_X = 0.1     # [arbitrary] a grip spring applied outside the solver (xfrc_applied) on a body of mass m:
GRIP_C_X = 0.5     # k <= 0.1 m / dt^2 and c <= 0.5 m / dt (explicit stability needs k dt^2 / m < ~1, c dt / m < 2). Set after the
                   # POST-HOC, from one room: k 600 / c 8 on 2.5 g cloth vertices (c dt / m = 6.3) grew the grip force x3.7 per step
                   # and the cloth ran away at 12-22 m/s.


def grip_gains(mass: float, dt: float, k: float, c: float) -> tuple:
    """(k, c) of a probe's grip spring on a body of `mass`, capped so the explicit force cannot drive the body unstable."""
    m_ = max(float(mass), 1e-9)
    return min(float(k), GRIP_K_X * m_ / dt ** 2), min(float(c), GRIP_C_X * m_ / dt)


def slide(f, over=None, opt='<option timestep="0.002"/>', floor_friction="1 0.005 0.0001", image=None, spacing=None, frames=None) -> dict:
    """Corner pull on the floor: the material square, its corner pulled outward toward CORNER_PULL_M with at most
    CORNER_MAX_N for PULL_S -> centroid travel (does it slide), max edge stretch (rubber sheet), wrinkle fraction
    (vertices > 1.5 cm above the floor = folds). frames = a list to receive (t, side-view image) for a clip."""
    mj = _mj()
    t0 = time.time()
    P, tri, mass, el, ct, sp, n = _square(f, over, spacing)
    P = P + np.array([0.0, 0.0, f["radius"] + 0.001])
    side = _cam("side", (0.45, -1.0, 0.75), (0.15, 0.1, 0.0))
    xml = (f'<mujoco><compiler autolimits="true"/>{opt}<visual><global offwidth="640" offheight="480"/></visual><worldbody>'
           f'<light pos="0 -1 2" dir="0 1 -1"/>{side}<geom name="floor" type="plane" size="5 5 .1" friction="{floor_friction}" rgba="0.6 0.6 0.6 1"/>'
           f'{_sheet_xml("sq", P, tri, mass, el, ct, f["radius"])}</worldbody></mujoco>')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    V0 = d.flexvert_xpos.copy()
    k = int(np.argmax(V0[:, 0] + V0[:, 1]))
    vb = int(m.flex_vertbodyid[m.flex_vertadr[0] + k])
    out = np.array([1.0, 1.0]) / math.sqrt(2)
    ed = m.flex_edge[m.flex_edgeadr[0]:m.flex_edgeadr[0] + m.flex_edgenum[0]]
    L0 = np.linalg.norm(V0[ed[:, 0]] - V0[ed[:, 1]], axis=1)
    finite, dt = True, m.opt.timestep
    for _ in range(int(0.2 / dt)):
        mj.mj_step(m, d)
    start, cs = d.flexvert_xpos[k].copy(), d.flexvert_xpos[:, :2].mean(0)
    snap = _Snap(m) if image else None
    clip = _Snap(m, 480, 300) if frames is not None else None   # frames = a list that receives (t, image) for a clip
    stretch = 0.0
    nst = int(PULL_S / dt)
    gk, gc = grip_gains(m.body_mass[vb], dt, 400.0, 20.0)          # stable on a light vertex
    for i in range(nst):
        goal = start[:2] + CORNER_PULL_M * out * min(1.0, (i + 1) * dt / PULL_S)
        F = gk * (goal - d.flexvert_xpos[k, :2]) - gc * d.cvel[vb, 3:5]
        nF = np.linalg.norm(F)
        if nF > CORNER_MAX_N:
            F *= CORNER_MAX_N / nF
        d.xfrc_applied[vb, :2] = F
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            finite = False
            break
        if i % 10 == 0:
            V = d.flexvert_xpos
            stretch = max(stretch, float((np.linalg.norm(V[ed[:, 0]] - V[ed[:, 1]], axis=1) / np.maximum(L0, 1e-9)).max() - 1))
            if frames is not None and clip is not None and i % 20 == 0:
                clip.grab(d, f"{(i + 1) * dt:.2f}s")
                frames.append(((i + 1) * dt, clip.frames[-1][1] if clip.frames else None))
        if snap and i in (0, nst // 2, nst - 1):
            snap.grab(d, f"pull {(i + 1) * dt:.1f}s")
    V = d.flexvert_xpos
    res = {"probe": "slide", "flex": f["name"], "spacing_m": round(sp, 4), "corner_travel_m": round(float(np.linalg.norm(V[k, :2] - start[:2])), 3),
           "centroid_travel_m": round(float(np.linalg.norm(V[:, :2].mean(0) - cs)), 3), "max_edge_stretch": round(stretch, 3),
           "wrinkle_frac": round(float((V[:, 2] > 0.015 + f["radius"]).mean()), 3), "max_force_N": CORNER_MAX_N, "grip_k": round(gk, 3), "grip_c": round(gc, 4),
           "friction_mu": float((ct.get("friction") or "1").split()[0]), "floor_friction": floor_friction, "finite": finite, "wall_s": round(time.time() - t0, 2)}
    if snap:
        res["image"] = snap.save(image) or snap.note
    return res


# ----------------------------------------------------------------------------------------------- reference check
def check(result: dict, cat: str | None, ranges=None) -> list:
    """Rows of the reference table for this probe result: [{quantity, value, low, high, ok, dist, source}]; dist = how
    far outside the range in units of the range width (0 inside). A missing value (e.g. never recovered) is out of range."""
    ranges = ranges if ranges is not None else load_ranges()
    out = []
    if cat is None:
        return out
    for r in ranges:
        if r["category"] != cat or r["probe"] != result.get("probe"):
            continue
        x = result.get(r["quantity"])
        lo, hi = r["low"], r["high"]
        width = max((hi - lo) if (hi is not None and lo is not None) else 0.0, 0.1 * max(abs(lo or 0), abs(hi or 0)), 1.0 if r["unit"] == "count" else 1e-3)
        if x is None or not np.isfinite(float(x)):
            dist = 2.0
        elif lo is not None and x < lo:
            dist = (lo - x) / width
        elif hi is not None and x > hi:
            dist = (x - hi) / width
        else:
            dist = 0.0
        out.append({"quantity": r["quantity"], "value": x, "low": lo, "high": hi, "unit": r["unit"], "ok": dist == 0.0,
                    "dist": round(float(dist), 3), "standard": r["standard"], "value_source": r["value_source"]})
    if result.get("pad_engaged") is False:
        out.append({"quantity": "pad_engaged", "value": False, "low": None, "high": None, "unit": "-", "ok": False, "dist": 3.0,
                    "standard": "-", "value_source": "code sanity: at 25 % the surface under the indentor sank less than half of it (indentor between grid vertices)"})
    if result.get("finite") is False:
        out.append({"quantity": "finite", "value": False, "low": None, "high": None, "unit": "-", "ok": False, "dist": 5.0,
                    "standard": "-", "value_source": "code sanity"})
    return out


def distance(rows) -> float:
    return float(sum(r["dist"] for r in rows))


# ----------------------------------------------------------------------------------------------- friction (0 sim)
def tip_or_slide(scene_xml, qpos=None, friction_over=None) -> dict:
    """Free rigid objects: horizontal push at COM height -> force to tip (m g b / h, b = COM to the edge of the support
    polygon of colliders within 3 cm of the bottom) vs force to slide (mu m g, mu = what MuJoCo uses: the larger of the
    two geoms' frictions unless a geom has a higher priority). No simulation. friction_over = {object: mu} to try (applied with priority, as S2 build_mjcf writes it)."""
    mj = _mj()
    from scipy.spatial import ConvexHull
    m = mj.MjModel.from_xml_path(str(scene_xml))
    d = mj.MjData(m)
    if qpos is not None and len(qpos) == m.nq:
        d.qpos[:] = qpos
    mj.mj_forward(m, d)
    floor = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_PLANE)]
    floor_mu = max([float(m.geom_friction[g][0]) for g in floor] or [1.0])
    floor_pr = max([int(m.geom_priority[g]) for g in floor] or [0])
    out = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != int(mj.mjtJoint.mjJNT_FREE):
            continue
        b = int(m.jnt_bodyid[j])
        oid = (m.body(b).name or "").split("/", 1)[0]
        if not oid or m.body_parentid[b] != 0:
            continue
        sub = [k for k in range(m.nbody) if int(m.body_rootid[k]) == b]
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if not gs:
            continue
        pts = []
        for g in gs:
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
                mid = m.geom_dataid[g]
                pts.append(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ R.T + p)
            else:
                r = m.geom_rbound[g]
                pts.append(np.array([[x, y, z] for x in (-r, r) for y in (-r, r) for z in (-r, r)]) * 0.7 + p)
        P = np.concatenate(pts)
        zmin = P[:, 2].min()
        base = P[P[:, 2] < zmin + 0.03][:, :2]
        com = d.subtree_com[b]
        mass = float(m.body_subtreemass[b])
        h = float(com[2] - zmin)
        try:
            E = ConvexHull(base).equations
            inside = float(-(E[:, :2] @ com[:2] + E[:, 2]).max())
        except Exception:                                # noqa: BLE001 - degenerate base
            inside = 0.0
        own = (friction_over or {}).get(oid)
        if own is not None:
            mu = float(own)
        else:
            gmu = max(float(m.geom_friction[g][0]) for g in gs)
            gpr = max(int(m.geom_priority[g]) for g in gs)
            mu = gmu if gpr > floor_pr else floor_mu if floor_pr > gpr else max(gmu, floor_mu)
        Fs, Ft = mu * mass * 9.81, mass * 9.81 * max(inside, 0.0) / max(h, 1e-6)
        out[oid] = {"probe": "friction", "mass_kg": round(mass, 2), "com_h_m": round(h, 3), "com_to_edge_m": round(inside, 3),
                    "friction_mu": round(mu, 3), "F_slide_N": round(Fs, 1), "F_tip_N": round(Ft, 1),
                    "tips_before_sliding": int(Ft < Fs), "finite": True}
    return out


# ----------------------------------------------------------------------------------------------- sheet (all probes)
def _job(job):
    """One probe in a worker process -> (key, result)."""
    try:
        fn = {"press": press, "drop": drop, "bend": bend, "drape": drape, "slide": slide}[job["kind"]]
        kw = {"image": job.get("image")} if job["kind"] in ("press", "bend", "drape", "slide") else {}
        if job["kind"] in ("drape", "slide"):
            kw["floor_friction"] = job["floor_friction"]
        return job["key"], fn(job["flex"], job.get("over"), job["opt"], **kw)
    except Exception as e:                               # noqa: BLE001 - a probe error is a FAIL row, never a crash
        return job["key"], {"probe": job["kind"], "error": f"{type(e).__name__}: {e}", "finite": False}


def _run(jobs, workers):
    if workers <= 1 or len(jobs) <= 1:
        return dict(_job(j) for j in jobs)
    import multiprocessing as mp
    jobs = sorted(jobs, key=lambda j: -len(j["flex"]["points"]))      # biggest first: the pool ends sooner
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        return dict(pool.map(_job, jobs, chunksize=1))


def _floor_friction(scene_xml):
    root = ET.parse(str(scene_xml)).getroot()
    wb = root.find("worldbody")
    for g in (wb.findall("geom") if wb is not None else []):
        if g.get("type") == "plane":
            return g.get("friction") or "1 0.005 0.0001"
    return "1 0.005 0.0001"


def sheet(scene_xml, out_dir, objects=None, labels=None, over=None, only=None, workers=4, qpos=None, ranges=None) -> dict:
    """Probe every soft object (each flex whose category has a reference range) and the tip-or-slide row of every free
    object whose category has a friction range. over = {"flex:<name>": numbers, "fric:<object>": {"friction": mu}};
    only = row keys to (re-)probe. Writes <out_dir>/sheet.json and <out_dir>/<object>/*.png.
    -> {"rows": {key: {object, category, results, check, dist, flagged}}, "wall_s"}."""
    t0 = time.time()
    ranges = ranges if ranges is not None else load_ranges()
    with_range = {(r["category"], r["probe"]) for r in ranges}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels, over = labels or {}, over or {}
    opt, ff = _opt(scene_xml), _floor_friction(scene_xml)
    jobs, meta = [], {}
    for f in flex_table(scene_xml):
        oid = f["object"]
        key = f"flex:{f['name']}"
        if (objects is not None and oid not in objects) or (only is not None and key not in only):
            continue
        cat = category(f["name"], labels.get(oid, ""), probes=("press", "drop", "bend", "drape", "slide"), ranges=ranges)
        kinds = tuple(k for k in (("press", "drop") if f["dim"] == 3 else ("bend", "drape", "slide")) if (cat, k) in with_range)
        if not kinds:
            continue                                     # no category / no reference range -> not probed (time budget)
        part = f["name"].split("/", 1)[-1].replace(" ", "_")
        for k in kinds:
            jobs.append({"key": f"{key}|{k}", "kind": k, "flex": f, "over": over.get(key), "opt": opt, "floor_friction": ff,
                         "image": str(out / oid / f"{part}_{k}.png")})
        meta[key] = {"object": oid, "flex": f["name"], "dim": f["dim"], "category": cat, "kinds": kinds, "nvert": len(f["points"]),
                     "dof": f["dof"] or "full", "area_m2": round(_area_density(f)[1], 4) if f["dim"] == 2 else None}
    res = _run(jobs, workers)
    fr_over = {k[5:]: v.get("friction") for k, v in over.items() if k.startswith("fric:") and v.get("friction") is not None}
    fr = tip_or_slide(scene_xml, qpos, fr_over) if any(r["probe"] == "friction" for r in ranges) else {}
    for oid, r in fr.items():
        key = f"fric:{oid}"
        if (objects is not None and oid not in objects) or (only is not None and key not in only):
            continue
        cat = category(oid, labels.get(oid, ""), probes=("friction",), ranges=ranges)
        if cat is None:
            continue
        res[f"{key}|friction"] = r
        meta[key] = {"object": oid, "category": cat, "kinds": ("friction",)}
    rows = {}
    for key, mt in meta.items():
        row = dict(mt, results={}, check=[], dist=0.0)
        for k in mt["kinds"]:
            r = res.get(f"{key}|{k}") or {"error": "not run", "finite": False}
            row["results"][k] = r
            ck = check(r, mt["category"], ranges) if not r.get("error") else [{"quantity": "error", "value": r["error"], "ok": False, "dist": 5.0}]
            row["check"] += ck
            row["dist"] += distance(ck)
        row["dist"] = round(row["dist"], 3)
        row["flagged"] = row["dist"] > 0
        rows[key] = row
    doc = {"scene": str(scene_xml), "rows": rows, "wall_s": round(time.time() - t0, 1), "workers": workers,
           "probe_wall_s": {k: v.get("wall_s") for k, v in res.items()}}
    (out / "sheet.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return doc


# ----------------------------------------------------------------------------------------------- the loop
MAY_SET = {3: ("young", "poisson", "damping", "mass", "dof", "spacing"), 2: ("young", "poisson", "damping", "thickness", "mass", "friction", "spacing")}
DOF_CODES = {"full": 0, "trilinear": 1, "quadratic": 2}   # state physics values are numbers: dof is stored as this code


def request(doc: dict, iteration: int) -> tuple:
    """The ONE batched agent request of an iteration: every flagged row with its measured numbers, its out-of-range
    reference rows and the current numbers; images = the strip images of the flagged rows. -> (request, image paths)."""
    items, imgs = {}, []
    skip = {"curve", "image", "probe", "flex", "material", "wall_s", "holds", "dent_at_N_note", "finite"}
    for key, row in sorted(doc["rows"].items()):
        if not row["flagged"]:
            continue
        it = {"object": row["object"], "category": row["category"],
              "measured": {f"{k}.{q}": v for k, r in row["results"].items() for q, v in r.items() if q not in skip},
              "out_of_range": [c for c in row["check"] if not c["ok"]]}
        if key.startswith("flex:"):
            main = next(iter(row["results"].values()))
            it["current"] = dict(main.get("material") or {}, mass=main.get("mass_kg"), dof=main.get("dof"), spacing_m=main.get("spacing_m"))
            it["may_set"] = list(MAY_SET[row["dim"]])
            for r in row["results"].values():
                if isinstance(r.get("image"), str) and r["image"].endswith(".png"):
                    imgs.append(r["image"])
        else:
            it["current"] = {"friction": row["results"]["friction"]["friction_mu"]}
            it["may_set"] = ["friction"]
        items[key] = it
    req = {"iteration": iteration, "items": items, "limits": LIMITS, "dof_choices": sorted(DOF_CODES),
           "answer_form": {"set": {"<key from items>": {"<name from may_set>": "<number, or for dof one of dof_choices>"}},
                           "why": {"<key>": "<one line>"}},
           "how_used": "code re-runs the same probes with your numbers and keeps a row's numbers only if its distance to the reference ranges went down"}
    return req, imgs


def check_answer(ans: dict, req: dict) -> tuple:
    """Code check of the agent's numbers: flagged keys only, names from may_set, finite numbers inside LIMITS (dof one
    of DOF_CODES). -> (over {key: numbers}, refused [why])."""
    over, refused = {}, []
    for key, vals in ((ans or {}).get("set") or {}).items():
        it = req["items"].get(key)
        if it is None or not isinstance(vals, dict):
            refused.append(f"{key}: not a flagged item")
            continue
        ok = {}
        for k, v in vals.items():
            if k not in it["may_set"]:
                refused.append(f"{key}.{k}: not settable here")
                continue
            if k == "dof":
                if v in DOF_CODES:
                    ok[k] = v
                else:
                    refused.append(f"{key}.dof={v}: not one of {sorted(DOF_CODES)}")
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                refused.append(f"{key}.{k}: not a number")
                continue
            lim = LIMITS.get(k)
            if lim is None or not math.isfinite(v) or not (lim[0] <= v <= lim[1]):
                refused.append(f"{key}.{k}={v}: outside {lim}")
                continue
            if k == "spacing":
                ext = it["measured"].get("press.extent_m")
                if ext:
                    nv = math.prod(max(3, int(round(e / v)) + 1) for e in ext)
                else:
                    area = it["measured"].get("bend.sheet_area_m2") or 0.0
                    nv = int(area / (v * v))
                if nv > VERTS_MAX:
                    refused.append(f"{key}.spacing={v}: {nv} vertices > {VERTS_MAX} (time budget)")
                    continue
            ok[k] = v
        if ok:
            over[key] = ok
    return over, refused


def _full_verts(row, vals):
    """Simulated (vertex-dof) soft vertices of one flex row with numbers vals: an interpolated volume (trilinear /
    quadratic) moves by 8 / 27 nodes and counts 0 here; a full volume counts its grid; a sheet counts area / spacing^2."""
    if row.get("nvert") is None:
        return 0
    if row["dim"] == 3:
        dof = vals.get("dof") or row["dof"]
        if dof != "full":
            return 0
        sp = vals.get("spacing")
        ext = (row["results"].get("press") or {}).get("extent_m")
        return math.prod(max(3, int(round(e / sp)) + 1) for e in ext) if (sp and ext) else row["nvert"]
    sp = vals.get("spacing")
    return int(row["area_m2"] / (sp * sp)) if (sp and row.get("area_m2")) else row["nvert"]


def _room_cost(best, cur, prop, cap=None):
    """Room budget of the loop's grid changes (keeps the settle short): proposals are taken in
    order of the row's distance (worst first); a dof / spacing change that would push the room's simulated soft
    vertices over FULL_VERTS_ROOM_MAX is dropped from the proposal (its other numbers stay). A cloth
    (dim 2) spacing is never refused here (it is counted) - cloth gets the fine grid. -> (prop, refused)."""
    cap = FULL_VERTS_ROOM_MAX if cap is None else cap
    rows = {k: r for k, r in best.items() if k.startswith("flex:")}
    total = sum(_full_verts(r, cur.get(k) or {}) for k, r in rows.items())
    out, refused = {}, []
    for k in sorted(prop, key=lambda k: -best[k]["dist"]):
        v = dict(prop[k])
        if k in rows and ("dof" in v or "spacing" in v):
            now = _full_verts(rows[k], cur.get(k) or {})
            new = _full_verts(rows[k], dict(cur.get(k) or {}, **v))
            if rows[k].get("dim") == 2:
                # CLOTH gets the fine grid the loop fitted - a sheet
                # needs vertices at fold pitch to drape / drag as cloth; volumes are trilinear (cost 0 here)
                total += new - now
            elif total - now + new > cap:
                refused.append(f"{k}: grid change refused - room soft vertices {total} -> {total - now + new} > {cap} (P3 time budget)")
                v.pop("dof", None)
                v.pop("spacing", None)
            else:
                total += new - now
        if v:
            out[k] = v
    return out, refused


def behaviour_loop(scene_xml, out_dir, agent, objects=None, labels=None, max_iter=2, budget_s=300.0, workers=4,
                   qpos=None, log=None, force_flag=None) -> dict:
    """probe -> code flags out-of-range rows -> ONE batched agent call per iteration (agent(request, images) -> answer)
    -> code checks the numbers -> re-probe the proposed rows -> keep a row's numbers only if its distance went down.
    At most max_iter iterations; an iteration whose estimated probe time exceeds the budget left is not run (said so).
    -> {"accepted": {key: numbers}, "iterations", "sheet_before", "sheet_after", "wall_s"} (also <out_dir>/loop.json)."""
    t0 = time.time()
    log = log or (lambda *a: None)
    out = Path(out_dir)
    ranges = load_ranges()
    before = sheet(scene_xml, out / "it0", objects, labels, workers=workers, qpos=qpos, ranges=ranges)
    # objects the structure test found with a VALUE cause (force_flag = {object: the failed line}) get their
    # rows flagged even inside the reference ranges, the failed line in the request ("out_of_range"); same accept rule
    for k, r in before["rows"].items():
        if (force_flag or {}).get(r["object"]):
            r["flagged"] = True
            r["check"].append({"quantity": "structure test (scan consistency)", "value": force_flag[r["object"]], "ok": False, "dist": 0.0})
            r["forced_by_structure"] = True
    log(f"behaviour sheet: {len(before['rows'])} rows, {sum(r['flagged'] for r in before['rows'].values())} flagged, {before['wall_s']} s")
    best, cur, iters = dict(before["rows"]), {}, []
    latest, tried = {}, {}
    last_wall = before["wall_s"]
    for it in range(1, max_iter + 1):
        flagged = [k for k, r in best.items() if r["flagged"]]
        if not flagged:
            break
        left = budget_s - (time.time() - t0)
        if last_wall * 1.2 > left:
            iters.append({"iteration": it, "not_run": f"estimated probe time {last_wall * 1.2:.0f} s > {left:.0f} s left of the {budget_s:.0f} s budget"})
            log(f"behaviour iteration {it}: NOT RUN (time budget)")
            break
        req, imgs = request({"rows": {k: (latest.get(k) or best[k]) for k in flagged}}, it)
        for k in req["items"]:
            req["items"][k]["best_distance"] = best[k]["dist"]
            if k in tried:
                req["items"][k]["last_tried"] = tried[k]
        ta = time.time()
        ans = agent(req, imgs)
        t_agent = round(time.time() - ta, 1)
        prop, refused = check_answer(ans, req)
        if not prop:
            iters.append({"iteration": it, "asked": sorted(req["items"]), "answer": ans, "refused": refused, "agent_s": t_agent, "kept": [],
                          "note": "no usable numbers in the answer"})
            break
        prop, cost_refused = _room_cost(best, cur, prop)
        refused += cost_refused
        if not prop:
            iters.append({"iteration": it, "asked": sorted(req["items"]), "answer": ans, "refused": refused, "agent_s": t_agent, "kept": [],
                          "note": "every proposal refused by the code checks"})
            break
        trial = {k: dict(tried.get(k) or cur.get(k) or {}, **v) for k, v in prop.items()}
        tried.update(trial)
        doc = sheet(scene_xml, out / f"it{it}", objects, labels, over={**cur, **trial}, only=set(trial), workers=workers, qpos=qpos, ranges=ranges)
        last_wall = doc["wall_s"]
        kept, worse = [], []
        for k, r in doc["rows"].items():
            latest[k] = r
            if r["dist"] < best[k]["dist"]:
                best[k], cur[k] = r, trial[k]
                kept.append(k)
            else:
                worse.append(k)
        iters.append({"iteration": it, "asked": sorted(req["items"]), "answer": ans, "refused": refused, "agent_s": t_agent,
                      "probe_s": doc["wall_s"], "kept": kept, "not_closer": worse,
                      "dist": {k: [before["rows"][k]["dist"], best[k]["dist"]] for k in req["items"]}})
        log(f"behaviour iteration {it}: asked {len(req['items'])}, kept {len(kept)}, not closer {len(worse)}, refused {len(refused)}, probes {doc['wall_s']} s")
    res = {"accepted": cur, "iterations": iters, "sheet_before": before, "sheet_after": {"rows": best},
           "wall_s": round(time.time() - t0, 1), "max_iter": max_iter, "budget_s": budget_s}
    (out / "loop.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def physics_values(accepted: dict, evidence_id: str, dims: dict | None = None) -> dict:
    """accepted loop numbers -> {object: {physics name: {"v", "provenance": "test_fit", "evidence_id"}}} for the state
    (S3 physics_patch). Names: "flex:<part>:<young|poisson|damping|thickness|mass|friction|dof>" (dof as DOF_CODES),
    "flex:<part>:cloth_spacing" / "flex:<part>:volume_spacing" (dims = {row key: 2 | 3}; read by candidates.detail_budget),
    "friction" (object, applied by S2 build_mjcf with geom priority)."""
    out = {}
    for key, vals in accepted.items():
        kind, _, name = key.partition(":")
        oid, _, part = name.partition("/")
        for k, v in vals.items():
            v = DOF_CODES[v] if k == "dof" else float(v)
            if k == "spacing":
                k = "cloth_spacing" if (dims or {}).get(key) == 2 else "volume_spacing"
            nm = k if kind == "fric" else f"flex:{part}:{k}"
            out.setdefault(oid, {})[nm] = {"v": v, "provenance": "test_fit", "evidence_id": evidence_id}
    return out


def midpoint_agent(req: dict, images=()) -> dict:
    """Scripted stand-in of the agent (0 calls; tests and the demo): moves every out-of-range number toward the
    reference MIDPOINT with the textbook relation of each probe - F25 ~ young (linear elastic); an interpolated volume
    (trilinear / quadratic) that cannot dent locally -> dof full; recovery time of an overdamped grid ~ 2.5 x the
    Rayleigh damping time; Peirce bending length c^3 ~ flexural rigidity ~ young t^3; a sheet that stays flat over an
    edge or does not wrinkle -> half the grid spacing (cloth only); stretch -> young x (stretch / 0.05);
    areal density ~ mass; friction -> midpoint."""
    sets, why = {}, {}
    mid = lambda c: 0.5 * (c["low"] + c["high"])          # noqa: E731
    for key, it in req["items"].items():
        oor = {c["quantity"]: c for c in it.get("out_of_range", [])}
        cur, v = it["current"], {}
        if key.startswith("fric:"):
            if "friction_mu" in oor:
                v["friction"] = mid(oor["friction_mu"])
            elif "tips_before_sliding" in oor:
                v["friction"] = 0.3
        else:
            y = float(cur.get("young", 5000))
            if "F25_N" in oor and oor["F25_N"]["value"]:
                v["young"] = y * mid(oor["F25_N"]) / max(float(oor["F25_N"]["value"]), 1e-3)
            elif "inverted_tets" in oor or "residual_m" in oor:
                v["young"] = y * 2.0
            if "bending_length_cm" in oor and oor["bending_length_cm"]["value"]:
                v["young"] = y * (mid(oor["bending_length_cm"]) / max(float(oor["bending_length_cm"]["value"]), 0.1)) ** 3
            if "max_edge_stretch" in oor and oor["max_edge_stretch"]["value"] and cur.get("thickness"):
                # stretch ~ 1 / (E t), bending ~ E t^3: f = stretch / midpoint -> E x f^1.5, t / f^0.5 keeps the bending
                f_ = float(oor["max_edge_stretch"]["value"]) / mid(oor["max_edge_stretch"])
                v["young"] = v.get("young", y) * f_ ** 1.5
                v["thickness"] = float(cur["thickness"]) / f_ ** 0.5
            if "areal_density_kg_m2" in oor and oor["areal_density_kg_m2"]["value"]:
                v["mass"] = float(cur.get("mass") or 1.0) * mid(oor["areal_density_kg_m2"]) / float(oor["areal_density_kg_m2"]["value"])
            if "friction_mu" in oor:
                v["friction"] = mid(oor["friction_mu"])
            if "pad_engaged" in oor and "spacing" in it["may_set"]:
                v["spacing"] = 0.11              # midpoint of the volume spacing rows (mattress / sofa)
                if it["measured"].get("press.dof") in ("trilinear", "quadratic"):
                    v["dof"] = "full"
            if "spacing_m" in oor and "spacing" in it["may_set"]:
                v["spacing"] = mid(oor["spacing_m"])
                if it["measured"].get("press.dof") in ("trilinear", "quadratic"):
                    v["dof"] = "full"           # an interpolated volume has 8 / 27 nodes whatever its grid
            if "recovery_s" in oor or "oscillations" in oor or "overshoot_frac" in oor:
                b = (mid(oor["recovery_s"]) if "recovery_s" in oor else 0.5) / 2.5
                per = it["measured"].get("press.period_s")
                if per:
                    b = max(b, 2.0 / (2 * math.pi / per * math.sqrt(v.get("young", y) / y)))
                v["damping"] = b
            if ("F25_N" in oor and oor["F25_N"]["value"] and oor["F25_N"]["value"] > 3 * oor["F25_N"]["high"]
                    and "dof" in it["may_set"] and it["measured"].get("press.dof") in ("trilinear", "quadratic")):
                v["dof"] = "full"
                v["young"] = y * 2.0          # the interpolated F25 says nothing about a full grid; full grids at the
                #                               builders' young collapsed (v20 sheet: inverted tets) -> 2x, iteration 2 refines
            for k in list(v):
                if k == "dof":
                    continue
                lo, hi = LIMITS[k]
                v[k] = round(min(hi, max(lo, v[k])), 6)
        if v:
            sets[key], why[key] = v, "scripted midpoint rule"
    return {"set": sets, "why": why}
