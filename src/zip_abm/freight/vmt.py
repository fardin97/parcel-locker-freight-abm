# src/zip_abm/freight/vmt.py
from __future__ import annotations
import numpy as np

MI_PER_M = 1.0 / 1609.344

def accumulate_edge_vmt_time_split(
    start_t: int,
    eidx: np.ndarray,
    em_m: np.ndarray,
    et_s: np.ndarray,
    edge_vmt_mi: np.ndarray,
    edge_vmt_by_hour: np.ndarray,
) -> int:
    """
    Splits each edge traversal across hour bins based on time share.
    Returns end time.
    """
    t = int(start_t)
    for idx, dist_m, dt in zip(eidx, em_m, et_s):
        if idx < 0:
            # unknown edge id, skip edge attribution but still advance time
            t += int(round(float(dt)))
            continue

        dt = float(dt)
        dist_m = float(dist_m)
        if dt <= 1e-9 or dist_m <= 0.0:
            t += int(round(dt))
            continue

        dist_mi = dist_m * MI_PER_M
        edge_vmt_mi[idx] += dist_mi

        remaining = dt
        while remaining > 1e-9:
            hour = (t // 3600)
            if hour < 0:
                hour = 0
            if hour > 23:
                hour = 23

            next_hour_t = (t // 3600 + 1) * 3600
            chunk = min(remaining, max(0.0, next_hour_t - t))
            if chunk <= 1e-9:
                chunk = remaining

            frac = chunk / dt
            edge_vmt_by_hour[hour, idx] += dist_mi * frac

            t += int(round(chunk))
            remaining -= chunk

    return t
