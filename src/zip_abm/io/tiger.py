import geopandas as gpd
from pathlib import Path
from zip_abm.utils import download_to_file

def get_zcta_polygon(zcta: str, year: int, cache_dir: Path):
    """
    Downloads TIGER ZCTA and returns a single polygon GeoSeries (EPSG:4326).
    Uses the correct directory: ZCTA520 (not ZCTA5).
    """
    url = f"https://www2.census.gov/geo/tiger/TIGER{year}/ZCTA520/tl_{year}_us_zcta520.zip"
    zip_path = cache_dir / f"tl_{year}_us_zcta520.zip"
    download_to_file(url, zip_path)

    gdf = gpd.read_file(zip_path)
    # column is usually ZCTA5CE20 or ZCTA5CE10 depending on vintage
    zcta_col = None
    for c in ("ZCTA5CE20", "ZCTA5CE10", "ZCTA5CE"):
        if c in gdf.columns:
            zcta_col = c
            break
    if zcta_col is None:
        raise RuntimeError(f"Could not find ZCTA code column in TIGER file. Columns: {list(gdf.columns)}")

    row = gdf[gdf[zcta_col].astype(str) == str(zcta)]
    if row.empty:
        raise ValueError(f"ZCTA {zcta} not found in TIGER{year} ZCTA file.")

    # ensure WGS84
    if row.crs is None:
        row = row.set_crs("EPSG:4326")
    row = row.to_crs("EPSG:4326")

    # dissolve in case multipart
    poly = row.geometry.unary_union
    return poly
