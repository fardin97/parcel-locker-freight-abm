import geopandas as gpd
from pathlib import Path
from shapely.geometry import Polygon
from zip_abm.utils import download_to_file

def load_blocks_in_zcta(state_fips: str, zcta_poly, cache_dir: Path, logger=None, year: int = 2020):
    """
    TIGER2020 tabblock20 per-state.
    Returns GeoDataFrame in EPSG:4326 with GEOID20, POP20, geometry.
    """
    url = f"https://www2.census.gov/geo/tiger/TIGER{year}/TABBLOCK20/tl_{year}_{state_fips}_tabblock20.zip"
    shp_zip = cache_dir / f"tl_{year}_{state_fips}_tabblock20.zip"
    download_to_file(url, shp_zip)

    bbox = zcta_poly.bounds
    if logger:
        logger.info("Reading blocks with bbox filter: %s", str(bbox))

    blocks = gpd.read_file(shp_zip, bbox=bbox)

    if blocks.crs is None:
        blocks = blocks.set_crs("EPSG:4269")  # TIGER often NAD83
    blocks = blocks.to_crs("EPSG:4326")

    # filter by intersection
    blocks = blocks[blocks.geometry.intersects(zcta_poly)].copy()

    # ensure required cols
    for col in ("GEOID20", "POP20"):
        if col not in blocks.columns:
            raise RuntimeError(f"Missing {col} in blocks file. Columns: {list(blocks.columns)}")

    # Clean types
    blocks["GEOID20"] = blocks["GEOID20"].astype(str)
    blocks["POP20"] = blocks["POP20"].fillna(0).astype(int)

    # Optional: centroid in projected CRS to avoid warning (store lon/lat centroid)
    b3857 = blocks.to_crs("EPSG:3857")
    cent = b3857.geometry.centroid.to_crs("EPSG:4326")
    blocks["cent_lon"] = cent.x
    blocks["cent_lat"] = cent.y

    if logger:
        logger.info("Blocks in ZCTA: %d | Total POP20: %d", len(blocks), int(blocks["POP20"].sum()))

    return blocks[["GEOID20", "POP20", "cent_lon", "cent_lat", "geometry"]].reset_index(drop=True)
