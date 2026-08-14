# src/zip_abm/freight/clustering.py
from __future__ import annotations
import numpy as np

def weighted_kmeans(points_xy: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator, iters: int = 25) -> np.ndarray:
    """
    points_xy: (n,2)
    weights: (n,)
    returns labels: (n,)
    """
    n = points_xy.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if k <= 1:
        return np.zeros(n, dtype=np.int32)

    # init centers by weighted sampling
    w = weights.astype(np.float64)
    w = w / max(w.sum(), 1e-12)
    idx = rng.choice(np.arange(n), size=k, replace=(n < k), p=w)
    centers = points_xy[idx].astype(np.float64)

    labels = np.zeros(n, dtype=np.int32)

    for _ in range(iters):
        # assign
        d2 = ((points_xy[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)  # (n,k)
        labels = d2.argmin(axis=1).astype(np.int32)

        # update (weighted centroid)
        new_centers = centers.copy()
        for j in range(k):
            mask = (labels == j)
            if not np.any(mask):
                # re-seed empty cluster
                new_centers[j] = points_xy[rng.integers(0, n)]
                continue
            ww = weights[mask].astype(np.float64)
            s = ww.sum()
            if s <= 1e-12:
                new_centers[j] = points_xy[mask].mean(axis=0)
            else:
                new_centers[j] = (points_xy[mask] * ww[:, None]).sum(axis=0) / s

        # stop if stable-ish
        if np.max(np.abs(new_centers - centers)) < 1e-6:
            centers = new_centers
            break
        centers = new_centers

    return labels

def split_into_radius_subclusters(points_xy: np.ndarray, weights: np.ndarray, radius_m: float, rng: np.random.Generator) -> np.ndarray:
    """
    Driver-level: choose k as small as possible so each cluster fits within radius.
    Uses iterative k increase with weighted kmeans.
    Returns labels (n,).
    """
    n = points_xy.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if n == 1:
        return np.zeros(1, dtype=np.int32)

    # rough conversion: meters in lon/lat depends on location; for NYC-ish this is OK for subcluster sizing.
    # We’ll compute radius with a euclidean approx in projected meters using scales.
    lon_scale = 84000.0
    lat_scale = 111000.0

    def max_rad_for_labels(lbl: np.ndarray) -> float:
        mx = 0.0
        for j in range(lbl.max() + 1):
            m = (lbl == j)
            if not np.any(m):
                continue
            pts = points_xy[m]
            ww = weights[m].astype(np.float64)
            s = ww.sum()
            c = (pts * ww[:, None]).sum(axis=0) / max(s, 1e-12)
            dx = (pts[:, 0] - c[0]) * lon_scale
            dy = (pts[:, 1] - c[1]) * lat_scale
            r = float(np.max(np.sqrt(dx * dx + dy * dy)))
            mx = max(mx, r)
        return mx

    # start with 1 cluster, increase until constraint satisfied
    k = 1
    lbl = np.zeros(n, dtype=np.int32)
    while True:
        if k == 1:
            lbl = np.zeros(n, dtype=np.int32)
        else:
            lbl = weighted_kmeans(points_xy, weights, k=k, rng=rng, iters=30)

        mx = max_rad_for_labels(lbl)
        if mx <= radius_m or k >= min(n, 50):  # hard cap to prevent runaway
            return lbl
        k += 1
