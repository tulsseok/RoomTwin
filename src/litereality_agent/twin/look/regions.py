"""Photo regions where the render and the photo show the SAME surface: a picked rectangle, narrowed to the pixels of the
expected surface by MuJoCo segmentation, robustly trimmed in the photo (no scene names here).

A pick (made by the agent) = {"frame", "rect": [x0, y0, x1, y1] normalised to the camera image,
"accept": {"geoms": [...], "bodies": [...], "materials": [...]} (names; keys are AND-ed, names inside one key OR-ed),
"kind": "neutral" (used for the light fit and the colour fit) | "colour" (colour fit only), "label": free text}.
Without picks, `propose` makes candidate regions per material / geom from the segmentation alone."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# [threshold arbitrary] [single-scene fitted: values tuned on one development room; not validated on other
# rooms] filters
LUM_LO, LUM_HI = 65.0, 250.0      # photo luminance outside = shadowed / clipped pixels
NEUTRAL_SAT = 30.0                # photo max-min channel spread for a "neutral" (light-fit) region
ERODE = 5                         # px kernel, removes edges and small occluders (at the 360x480 fit grid)
TRIM = (10.0, 90.0)               # photo-luminance percentiles kept inside a region
MIN_PIX = 30                      # fewer pixels -> region skipped (reason recorded)
PROPOSE_MIN_PIX = 600             # [threshold arbitrary] automatic proposals: minimum pixels after filtering
PROPOSE_MAX_STD = 18.0            # [threshold arbitrary] automatic proposals: photo luminance std inside the region


@dataclass
class Region:
    frame: str
    label: str
    kind: str
    mask: np.ndarray                      # bool HxW
    geoms: list = field(default_factory=list)   # geom ids inside the mask
    source: str = "pick"

    @property
    def pixels(self) -> int:
        return int(self.mask.sum())


def accepted_geoms(m, accept: dict) -> np.ndarray:
    """Geom ids whose (geom name, body name, material name) satisfy the accept lists (AND over keys, OR inside a key)."""
    import mujoco
    ok = np.ones(m.ngeom, bool)
    if accept.get("geoms"):
        want = set(accept["geoms"])
        ok &= np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") in want for g in range(m.ngeom)])
    if accept.get("bodies"):
        want = set(accept["bodies"])
        ok &= np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "") in want
                        for g in range(m.ngeom)])
    if accept.get("materials"):
        want = set(accept["materials"])
        ok &= np.array([m.geom_matid[g] >= 0 and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL,
                                                                     int(m.geom_matid[g])) or "") in want
                        for g in range(m.ngeom)])
    return np.flatnonzero(ok)


def _erode(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return mask
    from scipy.ndimage import binary_erosion
    return binary_erosion(mask, structure=np.ones((k, k), bool), border_value=0)


def refine(mask: np.ndarray, photo: np.ndarray, neutral: bool) -> tuple[np.ndarray, str]:
    """Photo-side filters: luminance window, (neutral) low saturation, erosion, percentile trim. -> (mask, reason)."""
    ph = photo.astype(np.float32)
    lum = ph.mean(2)
    m = mask & (lum > LUM_LO) & (lum < LUM_HI)
    if neutral:
        m &= (ph.max(2) - ph.min(2)) < NEUTRAL_SAT
    m = _erode(m, ERODE)
    if m.sum() < MIN_PIX:
        return m, f"skip: {int(m.sum())} px < {MIN_PIX}"
    lo, hi = np.percentile(lum[m], TRIM)
    m &= (lum >= lo) & (lum <= hi)
    return m, "ok"


def from_pick(m, pick: dict, seg: np.ndarray, photo: np.ndarray) -> tuple[Region | None, str]:
    H, W = seg.shape
    x0, y0, x1, y1 = pick["rect"]
    box = np.zeros((H, W), bool)
    box[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = True
    ids = accepted_geoms(m, pick.get("accept") or {})
    mask = box & np.isin(seg, ids)
    kind = pick.get("kind", "neutral")
    mask, why = refine(mask, photo, neutral=(kind == "neutral"))
    if why != "ok":
        return None, why
    return Region(str(pick["frame"]), str(pick.get("label", "")), kind, mask,
                  sorted(int(g) for g in np.unique(seg[mask]) if g >= 0)), "ok"


def propose(m, frame: str, seg: np.ndarray, photo: np.ndarray, render: np.ndarray) -> list[Region]:
    """Automatic candidates (no picks): one region per material (or per geom without a material) visible in this view,
    refined like a pick; kept when large and uniform in the photo. neutral = low saturation in BOTH photo and render."""
    out = []
    key = np.where(seg >= 0, np.where(m.geom_matid[np.clip(seg, 0, None)] >= 0,
                                      m.geom_matid[np.clip(seg, 0, None)], -2 - np.clip(seg, 0, None)), -1)
    lum = photo.astype(np.float32).mean(2)
    for k in np.unique(key):
        if k == -1:
            continue
        base = key == k
        if base.sum() < PROPOSE_MIN_PIX:
            continue
        ph_sat = (photo.max(2).astype(np.float32) - photo.min(2))[base]
        rd_sat = (render.max(2).astype(np.float32) - render.min(2))[base]
        neutral = bool(np.median(ph_sat) < NEUTRAL_SAT and np.median(rd_sat) < NEUTRAL_SAT)
        mask, why = refine(base, photo, neutral=neutral)
        if why != "ok" or mask.sum() < PROPOSE_MIN_PIX or float(lum[mask].std()) > PROPOSE_MAX_STD:
            continue
        label = (f"mat{int(k)}" if k >= 0 else f"geom{int(-2 - k)}")
        out.append(Region(frame, label, "neutral" if neutral else "colour", mask,
                          sorted(int(g) for g in np.unique(seg[mask]) if g >= 0), source="auto"))
    return out
