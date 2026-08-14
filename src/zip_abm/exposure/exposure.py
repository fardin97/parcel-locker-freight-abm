# src/zip_abm/exposure/exposure.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    from shapely.geometry import LineString, Point
except Exception as e:  # pragma: no cover
    gpd = None
    LineString = None
    Point = None


def _ensure_edge_geometry(router):
    """
    Ensure router.drive_edges_gdf has a usable LineString geometry for each edge.
    If missing/NA, build a straight LineString between u and v node coords.
    """
    g = router.drive_edges_gdf
    if gpd is None:
        raise ImportError("geopandas/shapely are required for exposure modeling.")

    if "geometry" not in g.columns:
        g = g.copy()
        g["geometry"] = None

    # If it's not a GeoDataFrame, convert it
    if not hasattr(g, "geometry") or not hasattr(g, "crs"):
        g = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326")

    # We need node coordinates
    nodes = router.drive_nodes  # GeoDataFrame-ish with x,y in EPSG:4326
    if "x" not in nodes.columns or "y" not in nodes.columns:
        raise RuntimeError("router.drive_nodes missing x/y columns.")

    # Fill missing geometries
    geom = g.geometry
    missing = geom.isna() | (geom.apply(lambda x: x is None))
    if missing.any():
        u = g.loc[missing, "u"].astype(int).values
        v = g.loc[missing, "v"].astype(int).values

        ux = nodes.loc[u, "x"].astype(float).values
        uy = nodes.loc[u, "y"].astype(float).values
        vx = nodes.loc[v, "x"].astype(float).values
        vy = nodes.loc[v, "y"].astype(float).values

        new_geom = [LineString([(uxi, uyi), (vxi, vyi)]) for uxi, uyi, vxi, vyi in zip(ux, uy, vx, vy)]
        g.loc[missing, "geometry"] = new_geom

    # Ensure CRS is set
    if g.crs is None:
        g = g.set_crs("EPSG:4326")
    return g


@dataclass
class ExposureResult:
    blocks_exposure: "gpd.GeoDataFrame"
    city_total: Dict[str, float]              # {"NOx":..., "PM10":...}
    city_by_group: Dict[str, Dict[str, Dict[str, float]]]
    # city_by_group[group_type][pollutant][group_name] = total exposure (same unit as blocks exposure)


def compute_block_exposure_from_edges(
    router,
    blocks_gdf,
    edge_nox_kg: np.ndarray,
    edge_pm10_kg: np.ndarray,
    beta: float = 0.1,
    max_dist_m: float | None = None,
    beta_units: str = "per_km",
    logger=None,
):
    """
    For each census block centroid, compute exposure from every edge with a distance-decay weight:

        w = exp(-beta * d)

    where d is in km if beta_units="per_km" (default), else in meters if beta_units="per_m".

    Exposure per block:
        exposure_pol = sum_e ( edge_pol_kg[e] * w(point_to_edge_distance) )

    Parameters
    ----------
    router : zip_abm.network.router.Router
    blocks_gdf : GeoDataFrame
        Must include GEOID20, POP20, and centroid columns cent_lon/cent_lat (or a point geometry).
    edge_nox_kg, edge_pm10_kg : np.ndarray (E,)
        Moving emissions per edge (kg) for the SAME edge index order as router.drive_edges_gdf.
    beta : float
        Distance-decay coefficient.
    max_dist_m : float | None
        Optional cutoff radius for candidate edges to speed up (default: 10000m).
        The weight is still applied; edges beyond the cutoff are ignored.
        (For small ZIP areas, 10km usually covers the whole network.)
    beta_units : {"per_km","per_m"}
        Units for beta and distance.
    """
    if gpd is None:
        raise ImportError("geopandas/shapely are required for exposure modeling.")

    if max_dist_m is None:
        max_dist_m = 10000.0

    # blocks points
    b = blocks_gdf.copy()
    if "cent_lon" in b.columns and "cent_lat" in b.columns:
        b = b.set_geometry(gpd.points_from_xy(b["cent_lon"], b["cent_lat"]), crs="EPSG:4326")
    elif b.geometry is None:
        raise RuntimeError("blocks_gdf must have geometry or cent_lon/cent_lat.")

    # edges geometries
    edges = _ensure_edge_geometry(router)

    # project to meters
    b_m = b.to_crs("EPSG:3857")
    e_m = edges.to_crs("EPSG:3857")

    # spatial index
    sindex = e_m.sindex

    nox_out = np.zeros(len(b_m), dtype=np.float64)
    pm_out = np.zeros(len(b_m), dtype=np.float64)

    # log helper
    if logger:
        logger.info("Exposure: blocks=%d, edges=%d, beta=%.4f (%s), max_dist_m=%.1f",
                    len(b_m), len(e_m), float(beta), str(beta_units), float(max_dist_m))

    for i, pt in enumerate(b_m.geometry.values):
        if pt is None:
            continue

        # candidate edges within buffer
        buf = pt.buffer(float(max_dist_m))
        cand_idx = list(sindex.query(buf, predicate="intersects"))
        if not cand_idx:
            continue

        # distances
        d_m = np.array([pt.distance(e_m.geometry.iloc[j]) for j in cand_idx], dtype=np.float64)

        if beta_units == "per_km":
            d = d_m / 1000.0
        else:
            d = d_m

        w = np.exp(-float(beta) * d)

        # emissions on those edges
        enox = edge_nox_kg[np.array(cand_idx, dtype=int)].astype(np.float64)
        epm = edge_pm10_kg[np.array(cand_idx, dtype=int)].astype(np.float64)

        nox_out[i] = float(np.sum(enox * w))
        pm_out[i] = float(np.sum(epm * w))

    out = b.copy()
    out["exp_NOx"] = nox_out
    out["exp_PM10"] = pm_out
    return out


def allocate_exposure_to_groups(
    blocks_exposure_gdf,
    demo_df,
    race_cols: Dict[str, str],
    hisp_cols: Dict[str, str],
    age_cols: Dict[str, str],
):
    """
    Allocate each block's exposure to population groups via within-block shares.

    Inputs:
      blocks_exposure_gdf: has GEOID20, POP20, exp_NOx, exp_PM10
      demo_df: per-block demographics with GEOID20 and population counts for groups

    Returns:
      city_total: {"NOx": ..., "PM10": ...} totals across blocks
      by_group: {"race": {...}, "hispanic": {...}, "age": {...}} where each contains:
          by_group[group_type]["NOx"][group_name] = total exposure allocated
    """
    b = blocks_exposure_gdf[["GEOID20", "POP20", "exp_NOx", "exp_PM10"]].copy()
    d = demo_df.copy()

    m = b.merge(d, on="GEOID20", how="left")

    # safeguard
    pop_col = "POP20"
    if pop_col not in m.columns:
        for cand in ["POP20_y", "POP20_x", "POP", "TOTPOP", "P0010001", "P1_001N"]:
            if cand in m.columns:
                pop_col = cand
                break
    
    m["POP20"] = pd.to_numeric(m[pop_col], errors="coerce").fillna(0.0).astype(float)
    m["exp_NOx"] = m["exp_NOx"].fillna(0.0).astype(float)
    m["exp_PM10"] = m["exp_PM10"].fillna(0.0).astype(float)

    city_total = {"NOx": float(m["exp_NOx"].sum()), "PM10": float(m["exp_PM10"].sum())}

    def _alloc(group_map: Dict[str, str]):
        out = {"NOx": {}, "PM10": {}}
        denom = m["POP20"].replace(0, np.nan)
        for gname, col in group_map.items():
            if col not in m.columns:
                # missing => treat as zero
                share = 0.0
            else:
                share = (m[col].astype(float) / denom).fillna(0.0).to_numpy()
            out["NOx"][gname] = float(np.sum(m["exp_NOx"].to_numpy() * share))
            out["PM10"][gname] = float(np.sum(m["exp_PM10"].to_numpy() * share))
        return out

    by_group = {
        "race": _alloc(race_cols),
        "hispanic": _alloc(hisp_cols),
        "age": _alloc(age_cols),
    }
    return city_total, by_group


def group_share_table(city_total: Dict[str, float], by_group_pol: Dict[str, Dict[str, float]]):
    """
    Convert allocated totals -> percent shares (0-100).
      by_group_pol is like: {"NOx": {"White":..., ...}, "PM10": {...}}
    """
    rows = []
    for pol in ("NOx", "PM10"):
        tot = float(city_total.get(pol, 0.0))
        for g, val in by_group_pol.get(pol, {}).items():
            pct = 0.0 if tot <= 0 else (float(val) / tot) * 100.0
            rows.append({"pollutant": pol, "group": g, "pct": pct, "total": float(val)})
    import pandas as pd
    return pd.DataFrame(rows)
