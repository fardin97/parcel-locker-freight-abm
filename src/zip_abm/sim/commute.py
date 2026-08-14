import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Point
from zip_abm.utils import haversine_m


def attach_home_nodes(cfg, agents, G_drive, G_walk, logger=None):
    """
    Map each agent home lon/lat to nearest nodes on drive and walk graphs.
    Adds columns:
      - home_node_drive
      - home_node_walk
    """
    # ensure numpy arrays
    X = agents["home_lon"].to_numpy()
    Y = agents["home_lat"].to_numpy()

    # OSMnx expects X=lon, Y=lat
    agents = agents.copy()
    agents["home_node_drive"] = ox.distance.nearest_nodes(G_drive, X=X, Y=Y)
    agents["home_node_walk"]  = ox.distance.nearest_nodes(G_walk,  X=X, Y=Y)

    if logger:
        logger.info("Attached home nodes for %d agents.", len(agents))
    return agents

    

def assign_work_blocks(agents, od_dist, logger=None):
    """
    Samples work block for each traveling person based on their home block.
    """
    agents = agents.copy()
    rng = np.random.default_rng(int(agents.get("seed", 0)) + 123)  # fallback
    if "seed" not in agents.columns:
        # store seed once so repeated calls consistent if needed
        agents["seed"] = 0

    home = agents["home_block_geoid"].astype(str).values
    n = len(agents)
    work = np.empty(n, dtype=object)

    for i in range(n):
        hb = str(home[i])
        wblk, prob, _jobs = od_dist.get(hb, (np.array([hb], dtype=object), np.array([1.0], dtype=np.float32), None))
        work[i] = rng.choice(wblk, p=prob)

    agents["work_block_geoid"] = work.astype(str)
    return agents


def choose_boundary_nodes(G, zcta_poly, buffer_m=60.0):
    """
    Returns numpy arrays (node_ids, node_lon, node_lat) for nodes near boundary.
    Uses projected buffer to avoid CRS centroid warnings.
    """
    nodes = ox.graph_to_gdfs(G, edges=False)
    nodes = nodes[["x", "y"]].copy()
    nodes_g = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes["x"], nodes["y"]), crs="EPSG:4326").to_crs("EPSG:3857")

    boundary = gpd.GeoSeries([zcta_poly], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0].boundary
    buf = boundary.buffer(buffer_m)

    mask = nodes_g.geometry.within(buf).to_numpy()
    near = nodes_g.loc[mask].copy()
    # back to 4326
    near = near.to_crs("EPSG:4326")
    ids = near.index.to_numpy()
    lon = near["x"].to_numpy(dtype=float)
    lat = near["y"].to_numpy(dtype=float)
    return ids, lon, lat


def assign_destination_nodes(cfg, agents, blocks_gdf, xwalk_gdf, blocks_in_set, G_drive, G_walk, zcta_poly, logger=None):
    """
    Creates dest_node_drive / dest_node_walk and work_inside_zip boolean.
    - if work block inside ZCTA -> use its xwalk lon/lat and snap to nearest node
    - else -> choose boundary exit node on each graph that is closest (euclid) to the work block point
    """
    agents = agents.copy()
    # merge work block lon/lat from xwalk
    x = xwalk_gdf[["GEOID20", "lon", "lat"]].drop_duplicates("GEOID20")
    tmp = agents.merge(x, left_on="work_block_geoid", right_on="GEOID20", how="left", suffixes=("", "_w"))
    tmp.rename(columns={"lon": "work_lon", "lat": "work_lat"}, inplace=True)
    tmp.drop(columns=["GEOID20"], inplace=True)

    # if missing from xwalk, fallback to home lon/lat
    tmp["work_lon"] = tmp["work_lon"].fillna(tmp["home_lon"]).astype(float)
    tmp["work_lat"] = tmp["work_lat"].fillna(tmp["home_lat"]).astype(float)

    inside = tmp["work_block_geoid"].astype(str).isin(set(str(b) for b in blocks_in_set)).to_numpy()
    tmp["work_inside_zip"] = inside

    # boundary nodes for each graph
    bdid_d, bdlon_d, bdlat_d = choose_boundary_nodes(G_drive, zcta_poly)
    bdid_w, bdlon_w, bdlat_w = choose_boundary_nodes(G_walk,  zcta_poly)

    # snap inside work blocks to nearest nodes
    dest_drive = np.empty(len(tmp), dtype=np.int64)
    dest_walk  = np.empty(len(tmp), dtype=np.int64)

    # nearest nodes for inside
    ii = np.where(inside)[0]
    if len(ii) > 0:
        dest_drive[ii] = ox.distance.nearest_nodes(G_drive, X=tmp.loc[ii, "work_lon"].values, Y=tmp.loc[ii, "work_lat"].values)
        dest_walk[ii]  = ox.distance.nearest_nodes(G_walk,  X=tmp.loc[ii, "work_lon"].values, Y=tmp.loc[ii, "work_lat"].values)

    # outside -> pick boundary node closest to work point
    oo = np.where(~inside)[0]
    for i in oo:
        lon = float(tmp.loc[i, "work_lon"])
        lat = float(tmp.loc[i, "work_lat"])

        # drive boundary
        dx = (bdlon_d - lon) * 84000.0
        dy = (bdlat_d - lat) * 111000.0
        j = int(np.argmin(dx * dx + dy * dy))
        dest_drive[i] = int(bdid_d[j])

        # walk boundary
        dx = (bdlon_w - lon) * 84000.0
        dy = (bdlat_w - lat) * 111000.0
        j = int(np.argmin(dx * dx + dy * dy))
        dest_walk[i] = int(bdid_w[j])

    tmp["dest_node_drive"] = dest_drive
    tmp["dest_node_walk"] = dest_walk

    if logger:
        share = float(tmp["work_inside_zip"].mean())
        logger.info("Assigned work blocks + destination nodes. Work inside ZIP share: %.3f", share)

    return tmp
