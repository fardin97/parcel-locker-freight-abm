import numpy as np
import pandas as pd
import geopandas as gpd

def join_buildings_to_blocks(buildings_gdf, blocks_gdf, logger=None):
    """
    Spatial join: buildings (points) -> blocks (polygons).
    Returns a buildings GeoDataFrame with a GEOID20 column.
    """
    blocks = blocks_gdf.copy()
    bpts = buildings_gdf.copy()

    if bpts.crs is None:
        bpts = bpts.set_crs("EPSG:4326")
    bpts = bpts.to_crs(blocks.crs)

    joined = gpd.sjoin(
        bpts,
        blocks[["GEOID20", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")

    # ensure type
    if "GEOID20" in joined.columns:
        joined["GEOID20"] = joined["GEOID20"].astype("string")

    if logger:
        n_blocks = joined["GEOID20"].dropna().nunique()
        logger.info("Buildings joined to %d blocks (with at least 1 building point).", int(n_blocks))

    return joined


def assign_agents_to_buildings(cfg, blocks_gdf, buildings_joined_gdf, logger=None):
    """
    Allocate cfg.n_agents to blocks ~ POP20 weights, then pick a building within block.
    Expects buildings_joined_gdf to already contain GEOID20 from join_buildings_to_blocks.
    Works even if PLUTO doesn't have 'building_id' (uses BIN/BBL or creates one).
    """
    import numpy as np
    import pandas as pd

    n = int(cfg.n_agents)
    rng = np.random.default_rng(cfg.seed)

    blocks = blocks_gdf.copy()
    blocks["w"] = blocks["POP20"].clip(lower=0).astype(float)
    tot = float(blocks["w"].sum())
    if tot <= 0:
        blocks["w"] = 1.0
        tot = float(blocks["w"].sum())

    p = (blocks["w"] / tot).to_numpy()
    counts = rng.multinomial(n, p)

    b = buildings_joined_gdf.copy()
    if "GEOID20" not in b.columns:
        raise ValueError("buildings_joined_gdf must have GEOID20. Call join_buildings_to_blocks first.")

    # --- Ensure lon/lat columns exist as 'lon'/'lat' ---
    # (your buildings.py already outputs lon/lat, but keep robust)
    if "lon" not in b.columns or "lat" not in b.columns:
        # common alternatives
        lon_col = next((c for c in b.columns if c.lower() in ("longitude", "x", "lon")), None)
        lat_col = next((c for c in b.columns if c.lower() in ("latitude", "y", "lat")), None)
        if lon_col is None or lat_col is None:
            raise RuntimeError(f"Could not find lon/lat in buildings_joined_gdf. Columns={list(b.columns)}")
        b = b.rename(columns={lon_col: "lon", lat_col: "lat"})

    b["lon"] = pd.to_numeric(b["lon"], errors="coerce")
    b["lat"] = pd.to_numeric(b["lat"], errors="coerce")
    b = b.dropna(subset=["lon", "lat"])

    # --- Determine building id column ---
    # Prefer: building_id -> bin -> bbl -> objectid -> create one
    id_col = None
    for cand in ["building_id", "bin", "bbl", "objectid", "id"]:
        if cand in b.columns:
            id_col = cand
            break
        # case-insensitive match
        for c in b.columns:
            if c.lower() == cand:
                id_col = c
                break
        if id_col is not None:
            break

    if id_col is None:
        # create a stable integer id from row index
        b = b.reset_index(drop=True)
        b["building_id"] = np.arange(len(b), dtype=np.int64)
        id_col = "building_id"
    else:
        # ensure numeric-ish, but keep as int when possible
        b[id_col] = b[id_col].astype(str)

    # Build: block -> array of (bid, lon, lat)
    by_block = {}
    bb = b.dropna(subset=["GEOID20"])
    for geoid, grp in bb.groupby(bb["GEOID20"].astype(str)):
        by_block[str(geoid)] = grp[[id_col, "lon", "lat"]].to_numpy()

    if logger:
        logger.info("Blocks with buildings available: %d", len(by_block))

    # Ensure centroids exist for fallback
    if "cent_lon" not in blocks.columns or "cent_lat" not in blocks.columns:
        # safe centroid calc (project then back)
        cent = blocks.to_crs("EPSG:3857").geometry.centroid.to_crs("EPSG:4326")
        blocks["cent_lon"] = cent.x
        blocks["cent_lat"] = cent.y

    rows = []
    pid = 0
    geoids = blocks["GEOID20"].astype(str).to_list()

    for geoid, c in zip(geoids, counts):
        if c <= 0:
            continue

        if geoid in by_block and len(by_block[geoid]) > 0:
            arr = by_block[geoid]
            pick = rng.integers(0, len(arr), size=c)
            chosen = arr[pick]
            for j in range(c):
                bid = chosen[j, 0]
                try:
                    bid_out = int(bid)
                except Exception:
                    # if BIN/BBL are strings, keep them as-is
                    bid_out = bid
                rows.append((pid, geoid, bid_out, float(chosen[j, 1]), float(chosen[j, 2])))
                pid += 1
        else:
            bl = blocks.loc[blocks["GEOID20"].astype(str) == geoid].iloc[0]
            lon, lat = float(bl["cent_lon"]), float(bl["cent_lat"])
            for _ in range(c):
                rows.append((pid, geoid, -1, lon, lat))
                pid += 1

    agents = pd.DataFrame(rows, columns=["pid", "home_block_geoid", "building_id", "home_lon", "home_lat"])

    if logger:
        logger.info("Assigned %d agents to blocks+buildings.", len(agents))

    return agents


# Backward compatible name (optional)
def assign_agents_to_blocks_and_buildings(cfg, blocks_gdf, buildings_gdf, logger=None):
    b_join = join_buildings_to_blocks(buildings_gdf, blocks_gdf, logger=logger)
    return assign_agents_to_buildings(cfg, blocks_gdf, b_join, logger=logger)
