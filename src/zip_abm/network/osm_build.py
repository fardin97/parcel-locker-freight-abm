import osmnx as ox
import networkx as nx
from zip_abm.utils import mph_to_mps

def _ensure_edge_speeds(G, default_mph: float):
    """
    Ensures edge attributes:
      - speed_kph (osmnx standard)
      - travel_time (seconds)
    Uses osmnx add_edge_speeds and add_edge_travel_times with fallback.
    """
    # osmnx will infer speed_kph using maxspeed when present,
    # otherwise it imputes by highway type; fallback provided here:
    G = ox.add_edge_speeds(G, fallback=float(default_mph) * 1.60934)
    G = ox.add_edge_travel_times(G)
    return G

def _add_bike_time(G_walk, bike_mph: float):
    bike_mps = mph_to_mps(bike_mph)
    for u, v, k, data in G_walk.edges(keys=True, data=True):
        L = float(data.get("length", 0.0))
        data["bike_time"] = 0.0 if L <= 0 else float(L / bike_mps)
    return G_walk

def _add_transit_time_placeholder(G_drive, transit_mph: float):
    transit_mps = mph_to_mps(transit_mph)
    for u, v, k, data in G_drive.edges(keys=True, data=True):
        L = float(data.get("length", 0.0))
        data["transit_time"] = 0.0 if L <= 0 else float(L / transit_mps)
    return G_drive

def build_graphs(cfg, zcta_poly, logger=None):
    """
    Builds or loads:
      - drive graph (directed, one-ways preserved)
      - walk graph
    Both keep lon/lat node coordinates.
    """
    ox.settings.use_cache = True
    ox.settings.log_console = False

    if cfg.osm_drive_graphml.exists() and cfg.osm_walk_graphml.exists():
        if logger:
            logger.info("Loading drive graph: %s", str(cfg.osm_drive_graphml))
            logger.info("Loading walk graph: %s", str(cfg.osm_walk_graphml))
        Gd = ox.load_graphml(cfg.osm_drive_graphml)
        Gw = ox.load_graphml(cfg.osm_walk_graphml)
        return Gd, Gw

    if logger:
        logger.info("Downloading OSM graphs for ZCTA polygon...")

    # Drive network (cars)
    G_drive = ox.graph_from_polygon(
        zcta_poly,
        network_type="drive",
        simplify=True,
        retain_all=False,
        truncate_by_edge=True
    )

    # Walk network (walk + bike use this)
    G_walk = ox.graph_from_polygon(
        zcta_poly,
        network_type="walk",
        simplify=True,
        retain_all=False,
        truncate_by_edge=True
    )

    # speeds + times
    G_drive = _ensure_edge_speeds(G_drive, cfg.default_drive_speed_mph)
    G_drive = _add_transit_time_placeholder(G_drive, cfg.default_transit_speed_mph)

    G_walk = _ensure_edge_speeds(G_walk, cfg.default_walk_speed_mph)  # sets travel_time based on walk speed
    G_walk = _add_bike_time(G_walk, cfg.default_bike_speed_mph)

    # Save
    ox.save_graphml(G_drive, cfg.osm_drive_graphml)
    ox.save_graphml(G_walk, cfg.osm_walk_graphml)

    if logger:
        logger.info("Saved drive graph: %s", str(cfg.osm_drive_graphml))
        logger.info("Saved walk graph: %s", str(cfg.osm_walk_graphml))

    return G_drive, G_walk
