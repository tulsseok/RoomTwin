"""The two per-scene fits on scan-camera renders (instead of fixed exposure constants).

1. light fit: one scale per light term, bounded robust least
   squares (soft_l1) of region means: photo ~= clip(zero + sum_k w_k basis_k), small pull of every w toward 1.
2. colour fit: per material (or per geom without a material) one RGB gain = pooled photo / pooled render over the region
   pixels of that surface, bounded per round, a few rounds (the render is re-made each round, so clipping and the
   renderer's colour transform are measured, not assumed)."""
from __future__ import annotations

import numpy as np

# [threshold arbitrary] defaults
LIGHT_BOUNDS = (0.05, 3.0)
LIGHT_PRIOR = 0.02          # weight of (w - 1) in the residual: lights the data does not see stay near their value
SOFT_L1_SCALE = 0.06        # robust loss scale in 0-1 colour units (~15 RGB levels)
GAIN_BOUNDS = (0.5, 2.0)    # per colour-fit round
GAIN_TOTAL = (0.25, 4.0)    # over all rounds, relative to the scene's own colour
COLOUR_ROUNDS = 3


def region_mean(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return img[mask].astype(np.float64).mean(0)


def region_error(pred: np.ndarray, photo: np.ndarray) -> float:
    """Mean over regions of the mean absolute RGB difference (0-255 levels)."""
    pred, photo = np.asarray(pred, float), np.asarray(photo, float)
    return float(np.mean(np.abs(pred - photo).mean(1))) if len(pred) else float("nan")


def fit_light_scales(zero_means: np.ndarray, basis_means: np.ndarray, photo_means: np.ndarray,
                     bounds=LIGHT_BOUNDS, prior=LIGHT_PRIOR, f_scale=SOFT_L1_SCALE) -> dict:
    """zero_means (n,3), basis_means (n,K,3), photo_means (n,3) in 0-255 -> {"w": (K,), "pred_before", "pred_after"}."""
    from scipy.optimize import least_squares
    z = np.asarray(zero_means, float); B = np.asarray(basis_means, float); P = np.asarray(photo_means, float)
    K = B.shape[1]

    def pred(w):
        return np.clip(z + np.einsum("nkc,k->nc", B, w), 0, 255)

    def resid(w):
        return np.r_[((pred(w) - P) / 255.0).ravel(), prior * (w - 1.0)]

    lo = np.full(K, bounds[0]); hi = np.full(K, bounds[1])
    sol = least_squares(resid, np.clip(np.ones(K), lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=f_scale)
    return {"w": sol.x, "pred_before": pred(np.ones(K)), "pred_after": pred(sol.x), "cost": float(sol.cost),
            "status": int(sol.status)}


def colour_targets(m, seg: np.ndarray, mask: np.ndarray) -> dict:
    """{('mat', id) | ('geom', id): bool mask} for the surfaces inside a region mask."""
    out = {}
    ids = seg[mask]
    for g in np.unique(ids):
        if g < 0:
            continue
        key = ("mat", int(m.geom_matid[g])) if m.geom_matid[g] >= 0 else ("geom", int(g))
        sub = mask & (seg == g)
        out[key] = out.get(key, np.zeros_like(mask)) | sub
    return out


def pooled_gains(samples: dict) -> dict:
    """samples: key -> list of (photo_sum (3,), render_sum (3,), n) -> key -> bounded gain (3,)."""
    out = {}
    for key, rows in samples.items():
        ps = np.sum([r[0] for r in rows], 0); rs = np.sum([r[1] for r in rows], 0)
        g = np.where(rs > 1e-6, ps / np.maximum(rs, 1e-6), 1.0)
        out[key] = np.clip(g, *GAIN_BOUNDS)
    return out
