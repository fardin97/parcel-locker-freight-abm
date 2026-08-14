# src/zip_abm/io/buildings.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Dict, Any, List

import numpy as np
import pandas as pd
import requests

try:
    import geopandas as gpd
    from shapely.geometry import Point
except Exception as e:
    gpd = None
    Point = None


# Default Socrata dataset id for NYC MapPLUTO on NYC Open Data.
# If this ever changes, set cfg.pluto_dataset_id = "<new_id>" in your notebook/config.
DEFAULT_PLUTO_DATASET_ID = "64uk-42ks"


def _log(logger, msg: str, *args):
    if logger is not None:
        logger.info(msg, *args)


def _ensure_gdf(df: pd.DataFrame, lon_col: str, lat_col: str, crs: str = "EPSG:4326"):
    if gpd is None or Point is None:
        raise ImportError(
            "geopandas/shapely not available. Install them or load a local GeoPackage and read via geopandas."
        )
    geom = [Point(xy) for xy in zip(df[lon_col].astype(float), df[lat_col].astype(float))]
    return gpd.GeoDataFrame(df.copy(), geometry=geom, crs=crs)


def _guess_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def _socrata_fetch_all(base_url: str, params: Dict[str, Any], logger=None, chunk: int = 50000) -> pd.DataFrame:
    """
    Fetch all rows from a Socrata endpoint using $limit/$offset pagination.
    """
    out: List[pd.DataFrame] = []
    offset = 0
    while True:
        p = dict(params)
        p["$limit"] = int(chunk)
        p["$offset"] = int(offset)

        r = requests.get(base_url, params=p, timeout=180)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break

        df = pd.DataFrame(rows)
        out.append(df)

        offset += len(df)
        _log(logger, "PLUTO fetch: %d rows so far...", offset)

        # If returned fewer than chunk, done.
        if len(df) < chunk:
            break

    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def _read_local_pluto(path: Path, logger=None) -> "gpd.GeoDataFrame":
    """
    Read local PLUTO-like file. Supports:
      - .parquet/.csv with lon/lat columns
      - .gpkg/.geojson/.shp (via geopandas)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    _log(logger, "Loading local buildings: %s", str(path))

    suffix = path.suffix.lower()
    if suffix in [".gpkg", ".geojson", ".shp"]:
        if gpd is None:
            raise ImportError("geopandas is required to read GeoPackage/GeoJSON/Shapefile.")
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        else:
            gdf = gdf.to_crs("EPSG:4326")
        # Ensure lon/lat columns exist
        gdf["lon"] = gdf.geometry.x
        gdf["lat"] = gdf.geometry.y
        return gdf

    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported local buildings file type: {suffix}")

    lon_col = _guess_col(df, ["lon", "longitude", "x", "pluto_lon", "blklondd"])
    lat_col = _guess_col(df, ["lat", "latitude", "y", "pluto_lat", "blklatdd"])
    if lon_col is None or lat_col is None:
        raise RuntimeError(f"Could not find lon/lat columns in local file. Columns={list(df.columns)}")

    df = df.rename(columns={lon_col: "lon", lat_col: "lat"})
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df = df.dropna(subset=["lon", "lat"])
    return _ensure_gdf(df, "lon", "lat")


def get_pluto_points_zip(cfg, zip_code: str, logger=None, force: bool = False):
    """
    Return residential building point candidates for a ZIP code as GeoDataFrame (EPSG:4326).

    Priority:
      1) cached parquet in cfg.cache_dir
      2) cfg.pluto_local_path (if provided)
      3) NYC Open Data Socrata API (MapPLUTO) (no API key required)

    Output columns guaranteed:
      - lon, lat, geometry
      - plus whatever other fields are available
    """
    cache_dir = Path(getattr(cfg, "cache_dir", Path("outputs/cache")))
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_path = cache_dir / f"pluto_points_{zip_code}.parquet"
    if cache_path.exists() and not force:
        _log(logger, "Loading buildings from cache: %s", str(cache_path))
    
        # Best case: geopandas can read it and decode geometry metadata correctly
        if gpd is not None:
            try:
                gdf = gpd.read_parquet(cache_path)
                if gdf.crs is None:
                    gdf = gdf.set_crs("EPSG:4326")
                else:
                    gdf = gdf.to_crs("EPSG:4326")
                return gdf
            except Exception as e:
                _log(logger, "gpd.read_parquet failed (%s). Falling back to pandas + WKB decode.", str(e))
    
        # Fallback: pandas reads geometry as WKB bytes -> convert to shapely Points
        df = pd.read_parquet(cache_path)
    
        # If geometry column exists, decode WKB -> shapely geometry
        if "geometry" in df.columns:
            if gpd is None:
                raise ImportError("geopandas is required to rebuild geometry from cached parquet.")
            import shapely
    
            geom_raw = df["geometry"].to_numpy()
    
            # shapely 2.x fast path
            if hasattr(shapely, "from_wkb"):
                geom = shapely.from_wkb(geom_raw)
                gdf = gpd.GeoDataFrame(df.drop(columns=["geometry"]), geometry=gpd.GeoSeries(geom, crs="EPSG:4326"))
            else:
                # shapely 1.x
                from shapely import wkb
                geom = [wkb.loads(bytes(x)) if isinstance(x, (bytes, bytearray, memoryview)) else x for x in geom_raw]
                gdf = gpd.GeoDataFrame(df.drop(columns=["geometry"]), geometry=geom, crs="EPSG:4326")
            return gdf
    
        # If no geometry stored, rebuild from lon/lat
        if "lon" in df.columns and "lat" in df.columns:
            return _ensure_gdf(df, "lon", "lat")
    
        raise RuntimeError(f"Cached file missing geometry and lon/lat. Columns: {list(df.columns)}")
    # Local override
    local_path = getattr(cfg, "pluto_local_path", None)
    if local_path:
        gdf = _read_local_pluto(Path(local_path), logger=logger)
        # Filter by ZIP if a zip column exists
        zip_col = _guess_col(gdf, ["zipcode", "zip", "zip_code", "zcta"])
        if zip_col is not None:
            gdf = gdf[gdf[zip_col].astype(str).str.zfill(5) == str(zip_code).zfill(5)].copy()
        gdf = gdf.dropna(subset=["lon", "lat"])
        gdf.to_parquet(cache_path, index=False)
        _log(logger, "Saved PLUTO buildings cache: %s", str(cache_path))
        return gdf

    # NYC Open Data Socrata
    dataset_id = getattr(cfg, "pluto_dataset_id", DEFAULT_PLUTO_DATASET_ID)
    base_url = f"https://data.cityofnewyork.us/resource/{dataset_id}.json"

    _log(logger, "Fetching PLUTO points from NYC OpenData for ZIP %s (dataset=%s)", zip_code, dataset_id)

    # Ask for reasonable columns; we'll dynamically detect lon/lat/zip fields anyway
    params = {
        # keep it light; Socrata returns strings
        "$select": "*",
        # common zip field in MapPLUTO: "zipcode"
        "$where": f"(zipcode = '{str(zip_code).zfill(5)}')"
                  f" AND (latitude IS NOT NULL AND longitude IS NOT NULL)",
    }

    df = _socrata_fetch_all(base_url, params, logger=logger, chunk=50000)
    if df.empty:
        # Try alternate column names for zip and lon/lat (some PLUTO variants differ)
        params_alt = {
            "$select": "*",
            "$where": f"(zip = '{str(zip_code).zfill(5)}')"
                      f" AND (lat IS NOT NULL AND lon IS NOT NULL)",
        }
        df = _socrata_fetch_all(base_url, params_alt, logger=logger, chunk=50000)

    if df.empty:
        raise RuntimeError(
            "PLUTO download returned 0 rows. "
            "Either the dataset_id is wrong/changed, or the column names differ.\n"
            "Fix: set cfg.pluto_dataset_id to the correct NYC Open Data dataset id, "
            "or set cfg.pluto_local_path to a local PLUTO extract."
        )

    lon_col = _guess_col(df, ["longitude", "lon", "x"])
    lat_col = _guess_col(df, ["latitude", "lat", "y"])
    if lon_col is None or lat_col is None:
        raise RuntimeError(f"Could not find lon/lat columns in PLUTO response. Columns={list(df.columns)}")

    df = df.rename(columns={lon_col: "lon", lat_col: "lat"})
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df = df.dropna(subset=["lon", "lat"])

    gdf = _ensure_gdf(df, "lon", "lat")

    # Cache
    gdf.to_parquet(cache_path, index=False)
    _log(logger, "Saved PLUTO buildings cache: %s", str(cache_path))

    return gdf
