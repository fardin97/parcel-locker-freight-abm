import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path
from zip_abm.utils import download_to_file


def lodes_urls(cfg):
    """
    LEHD LODES8 structure:
      xwalk: https://lehd.ces.census.gov/data/lodes/LODES8/ny/ny_xwalk.csv.gz
      od:    https://lehd.ces.census.gov/data/lodes/LODES8/ny/od/ny_od_main_JT00_2021.csv.gz
    """
    st = getattr(cfg, "lodes_state", "ny")
    ver = getattr(cfg, "lodes_version", 8)
    yr = getattr(cfg, "lodes_year", 2021)
    jt = getattr(cfg, "lodes_job_type", "JT00")
    odtype = getattr(cfg, "lodes_od_type", "main")

    base = f"https://lehd.ces.census.gov/data/lodes/LODES{ver}/{st}"
    xwalk = f"{base}/{st}_xwalk.csv.gz"
    od = f"{base}/od/{st}_od_{odtype}_{jt}_{yr}.csv.gz"
    return xwalk, od


def read_xwalk(cfg, logger=None):
    """
    Returns GeoDataFrame with:
      GEOID20 (tabblk2020), lon, lat, geometry (EPSG:4326)

    Note: xwalk provides blklondd / blklatdd columns (as you saw).
    """
    xwalk_url, _ = lodes_urls(cfg)
    p = cfg.cache_dir / f"{getattr(cfg,'lodes_state','ny')}_xwalk.csv.gz"
    if not p.exists():
        if logger:
            logger.info("Downloading LODES xwalk: %s", xwalk_url)
        download_to_file(xwalk_url, p)

    if logger:
        logger.info("Reading xwalk: %s", str(p))

    df = pd.read_csv(p, dtype={"tabblk2020": str})
    if logger:
        logger.info("xwalk rows: %d", len(df))

    if "blklondd" not in df.columns or "blklatdd" not in df.columns:
        raise RuntimeError(f"Expected blklondd/blklatdd in xwalk. Columns: {list(df.columns)}")

    lon = pd.to_numeric(df["blklondd"], errors="coerce")
    lat = pd.to_numeric(df["blklatdd"], errors="coerce")
    keep = lon.notna() & lat.notna()

    g = gpd.GeoDataFrame(
        {
            "GEOID20": df.loc[keep, "tabblk2020"].astype(str).values,
            "lon": lon.loc[keep].astype(float).values,
            "lat": lat.loc[keep].astype(float).values,
        },
        geometry=gpd.points_from_xy(lon.loc[keep], lat.loc[keep]),
        crs="EPSG:4326",
    )
    return g


def build_od_distributions(cfg, home_blocks, logger=None, chunksize=2_000_000):
    """
    Streams OD file and builds distribution dict:
      od_dist[home_block] = (work_blocks_array, prob_array, jobs_array)

    Only keeps rows where h_geocode in home_blocks.
    """
    _, od_url = lodes_urls(cfg)
    od_path = cfg.cache_dir / f"{getattr(cfg,'lodes_state','ny')}_od_{getattr(cfg,'lodes_od_type','main')}_{getattr(cfg,'lodes_job_type','JT00')}_{getattr(cfg,'lodes_year',2021)}.csv.gz"

    if not od_path.exists():
        if logger:
            logger.info("Downloading LODES OD: %s", od_url)
        download_to_file(od_url, od_path)

    home_set = set(str(x) for x in home_blocks)
    od_dist = {hb: None for hb in home_set}

    # aggregate jobs by (home, work)
    agg = {}

    usecols = ["h_geocode", "w_geocode", "S000"]
    dtype = {"h_geocode": str, "w_geocode": str, "S000": np.int64}

    if logger:
        logger.info("Filtering LODES OD for %d home blocks (streaming).", len(home_set))

    it = pd.read_csv(od_path, usecols=usecols, dtype=dtype, chunksize=chunksize)
    for chunk in it:
        chunk = chunk[chunk["h_geocode"].isin(home_set)]
        if chunk.empty:
            continue
        # group
        grp = chunk.groupby(["h_geocode", "w_geocode"], as_index=False)["S000"].sum()
        for h, w, s in grp.itertuples(index=False, name=None):
            key = (h, w)
            agg[key] = agg.get(key, 0) + int(s)

    # build per-home arrays
    by_home = {}
    for (h, w), s in agg.items():
        by_home.setdefault(h, []).append((w, s))

    for h in home_set:
        items = by_home.get(h, [])
        if not items:
            od_dist[h] = (np.array([h], dtype=object), np.array([1.0], dtype=np.float32), np.array([1], dtype=np.int32))
            continue
        wblk = np.array([t[0] for t in items], dtype=object)
        jobs = np.array([t[1] for t in items], dtype=np.int32)
        p = jobs.astype(np.float64)
        p = p / p.sum()
        od_dist[h] = (wblk, p.astype(np.float32), jobs)

    if logger:
        logger.info("Built OD distributions for %d home blocks.", len(home_set))
    return od_dist
