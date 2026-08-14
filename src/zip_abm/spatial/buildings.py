import geopandas as gpd
import pandas as pd
import numpy as np
import osmnx as ox
from shapely.geometry import Point
from pathlib import Path


def load_residential_building_points(cfg, zcta_poly, logger=None):
    """
    Returns GeoDataFrame with columns:
      building_id, lon, lat, geometry (EPSG:4326)

    Strategy:
      1) If cfg.buildings_file exists -> load it
      2) Else fallback to OSM building footprints/points and take centroids
    """
    cache_path = cfg.cache_dir / f"buildings_{cfg.zcta}.parquet"

    # 1) user-provided file wins
    if getattr(cfg, "buildings_file", None):
        p = Path(cfg.buildings_file)
        if p.exists():
            if logger:
                logger.info("Loading buildings from file: %s", str(p))
            gdf = gpd.read_file(p) if p.suffix.lower() not in (".parquet",) else gpd.read_parquet(p)
            gdf = _normalize_buildings_gdf(gdf)
            return gdf

    # 2) cached
    if cache_path.exists():
        if logger:
            logger.info("Loading buildings from cache: %s", str(cache_path))
        gdf = gpd.read_parquet(cache_path)
        gdf = _normalize_buildings_gdf(gdf)
        return gdf

    if logger:
        logger.info("Fetching OSM building geometries for ZCTA %s (fallback).", cfg.zcta)

    # OSMnx 2.x uses features_from_polygon
    tags = {"building": True}
    feats = ox.features_from_polygon(zcta_poly, tags=tags)

    if feats.empty:
        # final fallback: a single point at polygon centroid
        c = zcta_poly.centroid
        gdf = gpd.GeoDataFrame(
            {"building_id": [0], "lon": [c.x], "lat": [c.y]},
            geometry=[Point(c.x, c.y)],
            crs="EPSG:4326",
        )
        if logger:
            logger.warning("No OSM buildings returned; using polygon centroid as single building point.")
        gdf.to_parquet(cache_path, index=False)
        return gdf

    # Make point geometry: use existing points, centroid for polygons
    feats = feats.to_crs("EPSG:4326")
    geom = feats.geometry
    is_point = geom.geom_type == "Point"
    pts = geom.copy()
    pts.loc[~is_point] = geom.loc[~is_point].centroid

    gdf = gpd.GeoDataFrame(geometry=pts, crs="EPSG:4326").copy()
    gdf["lon"] = gdf.geometry.x.astype(float)
    gdf["lat"] = gdf.geometry.y.astype(float)

    # assign stable ids
    gdf = gdf.reset_index(drop=True)
    gdf["building_id"] = np.arange(len(gdf), dtype=np.int64)

    gdf = gdf[["building_id", "lon", "lat", "geometry"]]
    gdf.to_parquet(cache_path, index=False)

    if logger:
        logger.info("Saved buildings cache: %s | count=%d", str(cache_path), len(gdf))

    return gdf


def _normalize_buildings_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs("EPSG:4326")

    # Try to find lon/lat if missing
    if "lon" not in gdf.columns or "lat" not in gdf.columns:
        if gdf.geometry is None:
            raise ValueError("Building file must include geometry or lon/lat columns.")
        gdf["lon"] = gdf.geometry.x.astype(float)
        gdf["lat"] = gdf.geometry.y.astype(float)

    if "building_id" not in gdf.columns:
        gdf = gdf.reset_index(drop=True)
        gdf["building_id"] = np.arange(len(gdf), dtype=np.int64)

    return gdf[["building_id", "lon", "lat", "geometry"]].copy()
