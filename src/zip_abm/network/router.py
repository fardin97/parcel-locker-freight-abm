import numpy as np
import osmnx as ox
import networkx as nx

class RouteCache:
    def __init__(self, max_size: int = 20000):
        self.max_size = int(max_size)
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def put(self, key, val):
        if key in self.store:
            return
        if len(self.store) >= self.max_size:
            victim = next(iter(self.store.keys()))
            self.store.pop(victim, None)
        self.store[key] = val

class Router:
    """
    mode_bin:
      0 car     -> drive, weight travel_time
      1 transit -> drive, weight transit_time (placeholder speed)
      2 walk    -> walk,  weight travel_time
      3 bike    -> walk,  weight bike_time
      4 wfh     -> no travel
      5 taxi    -> drive, weight travel_time (treated like car)
      6 van     -> drive, weight travel_time
    """
    def __init__(self, cfg, G_drive, G_walk):
        self.cfg = cfg
        self.G_drive = G_drive
        self.G_walk = G_walk
        self.cache = RouteCache(cfg.route_cache_max)

        self.walk_nodes = ox.graph_to_gdfs(G_walk, edges=False)[["x", "y"]]
        self.drive_nodes = ox.graph_to_gdfs(G_drive, edges=False)[["x", "y"]]

        drive_edges = ox.graph_to_gdfs(G_drive, nodes=False, fill_edge_geometry=False).reset_index()
        self.drive_edges_gdf = drive_edges

        self.n_drive_edges = int(len(drive_edges))

        def nearest_drive_node(self, lon: float, lat: float) -> int:
            import osmnx as ox
            return int(ox.distance.nearest_nodes(self.G_drive, X=float(lon), Y=float(lat)))

        
        self.drive_edge_lookup = {
            (int(u), int(v), int(k)): int(i)
            for i, (u, v, k) in enumerate(
                drive_edges[["u", "v", "key"]].itertuples(index=False, name=None)
            )
        
        }
        self._ensure_drive_edge_metadata()

    
    def nearest_drive_edge_for_node(self, node_id: int) -> int:
        """
        Returns a single "nearest" drive edge index (into drive_edges_gdf) for a given drive node.
        This is used to attach point-like emissions (idling, dwell) to the network for exposure modeling.

        Strategy: choose the incident edge with the smallest 'length' (meters) when available,
        otherwise fall back to the first incident edge. Returns -1 if no incident edges found.
        """
        nid = int(node_id)
        # Build (and cache) a best-edge lookup per node
        if not hasattr(self, "_node_best_edge_idx"):
            best = {}
            best_len = {}
            g = self.drive_edges_gdf
            has_len = "length" in g.columns
            # u,v,key exist because we reset_index() from OSMnx edges
            for i, (u, v, k) in enumerate(g[["u", "v", "key"]].itertuples(index=False, name=None)):
                try:
                    L = float(g.loc[i, "length"]) if has_len else float("inf")
                except Exception:
                    L = float("inf")
                for n in (int(u), int(v)):
                    if n not in best_len or L < best_len[n]:
                        best_len[n] = L
                        best[n] = int(i)
            self._node_best_edge_idx = best

        return int(self._node_best_edge_idx.get(nid, -1))
    def graph_and_weight(self, mode_bin: int):
        if mode_bin in (0, 5, 6):   # car/taxi/van
            return self.G_drive, "travel_time"
        if mode_bin == 1:          # transit placeholder
            return self.G_drive, "transit_time"
        if mode_bin == 2:
            return self.G_walk, "travel_time"
        if mode_bin == 3:
            return self.G_walk, "bike_time"
        return self.G_walk, "travel_time"

    def node_xy(self, G, node_id: int):
        r = self.drive_nodes.loc[node_id] if (G is self.G_drive) else self.walk_nodes.loc[node_id]
        return float(r["x"]), float(r["y"])

    # -------------------------
    # FAST: edge-only route (for VMT/emissions, no XY arrays)
    # -------------------------
    def shortest_edges(self, mode_bin: int, o: int, d: int):
        """
        Returns (eidx, em, et, tt)
          eidx: int32 indices into drive_edges_gdf (empty for non-drive)
          em:   float32 meters for each edge
          et:   float32 seconds for each edge (weight-based)
          tt:   total seconds
        """
        G, w = self.graph_and_weight(mode_bin)
        if o == d:
            return (np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0)

        key = ("E", int(mode_bin), int(o), int(d))
        hit = self.cache.get(key)
        if hit is not None:
            return hit

        try:
            path = ox.shortest_path(G, o, d, weight=w)
            if path is None:
                raise RuntimeError("No path")
        except Exception:
            out = (np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0)
            self.cache.put(key, out)
            return out

        eidx_list, em_list, et_list = [], [], []
        tt = 0.0

        if G is self.G_drive:
            for u, v in zip(path[:-1], path[1:]):
                ed = G.get_edge_data(u, v)
                best_key, best_attr = min(ed.items(), key=lambda kv: float(kv[1].get(w, 1e18)))
                eidx_list.append(self.drive_edge_lookup.get((int(u), int(v), int(best_key)), -1))
                em = float(best_attr.get("length", 0.0))
                et = float(best_attr.get(w, 0.0))
                em_list.append(em)
                et_list.append(et)
                tt += et
        else:
            # non-drive: VMT not counted; still compute tt for schedule if needed
            for u, v in zip(path[:-1], path[1:]):
                ed = G.get_edge_data(u, v)
                best = min(ed.values(), key=lambda dct: float(dct.get(w, 1e18)))
                tt += float(best.get(w, 0.0))

        out = (
            np.array(eidx_list, dtype=np.int32),
            np.array(em_list, dtype=np.float32),
            np.array(et_list, dtype=np.float32),
            float(tt),
        )
        self.cache.put(key, out)
        return out

    # -------------------------
    # FULL route (XY + cum_t) for animation later
    # -------------------------
    # src/zip_abm/network/router.py  (replace shortest_route method)

    def shortest_route(self, mode_bin: int, o: int, d: int):
        import numpy as np
        import osmnx as ox
    
        G, w = self.graph_and_weight(mode_bin)
    
        if o == d:
            lon, lat = self.node_xy(G, o)
            out = {
                "xy": np.array([[lon, lat]], dtype=np.float32),
                "cum_m": np.array([0.0], dtype=np.float32),
                "cum_t": np.array([0.0], dtype=np.float32),
                "tt": 0.0
            }
            return out
    
        key = (int(mode_bin), int(o), int(d))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
    
        try:
            path = ox.shortest_path(G, int(o), int(d), weight=w)
            if path is None or len(path) < 2:
                raise RuntimeError("No path")
        except Exception:
            lon, lat = self.node_xy(G, o)
            out = {
                "xy": np.array([[lon, lat]], dtype=np.float32),
                "cum_m": np.array([0.0], dtype=np.float32),
                "cum_t": np.array([0.0], dtype=np.float32),
                "tt": 0.0
            }
            self.cache.put(key, out)
            return out
    
        # Build xy
        xy = np.array([self.node_xy(G, n) for n in path], dtype=np.float32)
    
        # Approx distance in meters (OK for within one ZIP)
        lon_scale = 84000.0
        lat_scale = 111000.0
        dx = np.diff(xy[:, 0]) * lon_scale
        dy = np.diff(xy[:, 1]) * lat_scale
        seg_m = np.sqrt(dx * dx + dy * dy).astype(np.float32)
        cum_m = np.concatenate([[0.0], np.cumsum(seg_m)]).astype(np.float32)
    
        # Segment times from edge weights
        seg_t = []
        eidx_list = []
        et_list = []
        em_list = []
    
        if G is self.G_drive:
            for u, v in zip(path[:-1], path[1:]):
                ed = G.get_edge_data(u, v)
                best_key, best_attr = min(ed.items(), key=lambda kv: float(kv[1].get(w, 1e18)))
                t = float(best_attr.get(w, 0.0))
                seg_t.append(t)
    
                eidx_list.append(self.drive_edge_lookup.get((int(u), int(v), int(best_key)), -1))
                et_list.append(t)
                em_list.append(float(best_attr.get("length", 0.0)))
        else:
            for u, v in zip(path[:-1], path[1:]):
                ed = G.get_edge_data(u, v)
                best_attr = min(ed.values(), key=lambda dct: float(dct.get(w, 1e18)))
                seg_t.append(float(best_attr.get(w, 0.0)))
    
        seg_t = np.array(seg_t, dtype=np.float32)
        cum_t = np.concatenate([[0.0], np.cumsum(seg_t)]).astype(np.float32)
        tt = float(cum_t[-1])
    
        out = {"xy": xy, "cum_m": cum_m, "cum_t": cum_t, "tt": tt}
    
        if G is self.G_drive:
            out["eidx"] = np.array(eidx_list, dtype=np.int32)
            out["et"]   = np.array(et_list, dtype=np.float32)
            out["em"]   = np.array(em_list, dtype=np.float32)
    
        self.cache.put(key, out)
        return out


    def interp_xy_time(self, route, t_sec: float):
        """
        Interpolate position along route by elapsed time (seconds).
        """
        xy = route["xy"]
        if len(xy) == 1:
            return float(xy[0, 0]), float(xy[0, 1])

        cum_t = route["cum_t"]
        T = float(cum_t[-1])
        if T <= 1e-9:
            return float(xy[-1, 0]), float(xy[-1, 1])

        t = float(np.clip(t_sec, 0.0, T))
        j = int(np.searchsorted(cum_t, t, side="right") - 1)
        j = max(0, min(j, len(cum_t) - 2))
        dt = float(cum_t[j + 1] - cum_t[j])
        if dt <= 1e-9:
            return float(xy[j, 0]), float(xy[j, 1])

        a = (t - float(cum_t[j])) / dt
        lon = float(xy[j, 0] + a * (xy[j + 1, 0] - xy[j, 0]))
        lat = float(xy[j, 1] + a * (xy[j + 1, 1] - xy[j, 1]))
        return lon, lat
    
    def nearest_drive_node(self, x, y):
        """Return nearest DRIVE graph node id to lon=x, lat=y."""
        return int(ox.distance.nearest_nodes(self.G_drive, X=float(x), Y=float(y)))

    def nearest_walk_node(self, x, y):
        """Return nearest WALK graph node id to lon=x, lat=y."""
        return int(ox.distance.nearest_nodes(self.G_walk, X=float(x), Y=float(y)))

    def k_nearest_drive_nodes(self, x, y, k=20, seed=0):
        """
        Return a list of candidate drive node ids near lon=x, lat=y.
        Simple implementation: sample nodes and take nearest k by haversine-ish.
        (Good enough for now; can be replaced with a KDTree later.)
        """
        nodes = self.drive_nodes  # dataframe indexed by node id with x,y
        # deterministic sample for speed
        rng = np.random.default_rng(seed)
        idx = nodes.index.to_numpy()
        if len(idx) > 50000:
            idx = rng.choice(idx, size=50000, replace=False)

        xs = nodes.loc[idx, "x"].to_numpy()
        ys = nodes.loc[idx, "y"].to_numpy()
        dx = (xs - float(x)) * 84000.0
        dy = (ys - float(y)) * 111000.0
        d2 = dx*dx + dy*dy
        pick = np.argsort(d2)[:k]
        return [int(i) for i in idx[pick]]


    def _parse_maxspeed_to_mph(self, val):
        if val is None:
            return None
        if isinstance(val, (list, tuple)) and len(val) > 0:
            val = val[0]
        try:
            if isinstance(val, (int, float)) and np.isfinite(val):
                v = float(val)
                return v if v <= 70 else v * 0.621371
            s = str(val).strip().lower()
            num = ""
            for ch in s:
                if ch.isdigit() or ch == ".":
                    num += ch
                elif num:
                    break
            if not num:
                return None
            v = float(num)
            if "km" in s or "kph" in s:
                return v * 0.621371
            if "mph" in s:
                return v
            return v if v <= 70 else v * 0.621371
        except Exception:
            return None


    def _edge_speedlim_mph_from_row(self, row) -> float:
        # 1) speed_mph
        if "speed_mph" in row and row["speed_mph"] is not None:
            try:
                v = float(row["speed_mph"])
                if np.isfinite(v) and v > 0:
                    return v
            except Exception:
                pass
    
        # 2) speed_kph
        if "speed_kph" in row and row["speed_kph"] is not None:
            try:
                v = float(row["speed_kph"])
                if np.isfinite(v) and v > 0:
                    return v * 0.621371
            except Exception:
                pass
    
        # 3) maxspeed
        if "maxspeed" in row:
            v = self._parse_maxspeed_to_mph(row["maxspeed"])
            if v is not None and np.isfinite(v) and v > 0:
                return float(v)
    
        # 4) infer from travel_time + length if available
        try:
            if "length" in row and "travel_time" in row:
                length_m = float(row["length"])
                tt_s = float(row["travel_time"])
                if length_m > 0 and tt_s > 0:
                    mph = (length_m / tt_s) * 2.2369362920544  # m/s -> mph
                    if np.isfinite(mph) and mph > 0:
                        return float(mph)
        except Exception:
            pass
    
        return 25.0  # fallback
    
    
    def _hourly_cap_mph(self, vehicle: str, hour_idx: int) -> float:
        vehicle = str(vehicle).lower().strip()
        if vehicle == "van":
            arr = getattr(self.cfg, "hourly_speed_van_mph", None)
            return float(arr[hour_idx]) if arr is not None else 1e9
        else:
            arr = getattr(self.cfg, "hourly_speed_car_mph", None)
            return float(arr[hour_idx]) if arr is not None else 1e9
    
    
    def _ensure_drive_edge_metadata(self):
        """
        Attach edge_index + speedlim_mph on each drive edge once (fast weights later).
        Also store arrays: drive_edge_len_m, drive_edge_speedlim_mph.
        """
        g = self.drive_edges_gdf
    
        # length array
        if "length" not in g.columns:
            raise RuntimeError("drive_edges_gdf missing 'length' column; cannot compute weights.")
        self.drive_edge_len_m = g["length"].astype(float).to_numpy()
    
        # speed limit per edge index
        sp = np.zeros(len(g), dtype=np.float32)
        for i in range(len(g)):
            sp[i] = float(self._edge_speedlim_mph_from_row(g.iloc[i]))
        self.drive_edge_speedlim_mph = sp
    
        # write minimal metadata onto the graph edges so weight function can be O(1)
        for i, row in g.iterrows():
            u = int(row["u"]); v = int(row["v"]); k = int(row["key"])
            data = self.G_drive[u][v][k]
            data["edge_index"] = int(i)
            data["speedlim_mph"] = float(self.drive_edge_speedlim_mph[i])
    
    
    def shortest_edges_congested(self, vehicle: str, o: int, d: int, start_t: int):
        """
        Congestion-aware routing on DRIVE graph.
        Route choice uses effective edge time at departure hour:
          speed_used = min(speedlim_mph(edge), hourly_cap_mph(vehicle, hour))
          time = length / speed_used
    
        Returns:
          (eidx_arr, em_arr, tt_s)
            eidx_arr: int32 edge indices
            em_arr: float32 edge lengths (meters)
            tt_s: float total seconds (using departure-hour speeds)
        """
        if not hasattr(self, "drive_edge_len_m"):
            self._ensure_drive_edge_metadata()
    
        if o == d:
            return (np.zeros(0, np.int32), np.zeros(0, np.float32), 0.0)
    
        hour = int((int(start_t) // 3600) % 24)
        veh = "van" if str(vehicle).lower().strip() == "van" else "car"
        cap_mph = float(self._hourly_cap_mph(veh, hour))
    
        key = ("EC", veh, int(hour), int(o), int(d))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
    
        # weight for each edge = length / min(speedlim, cap)
        def w(u, v, attr):
            length_m = float(attr.get("length", 0.0))
            if length_m <= 0:
                return 1e9
            spd = float(attr.get("speedlim_mph", 25.0))
            spd_used = min(spd, cap_mph)
            spd_used = max(spd_used, 0.5)
            mps = spd_used * 1609.344 / 3600.0
            return length_m / mps  # seconds
    
        try:
            path = nx.shortest_path(self.G_drive, int(o), int(d), weight=w, method="dijkstra")
            if path is None or len(path) < 2:
                raise RuntimeError("No path")
        except Exception:
            out = (np.zeros(0, np.int32), np.zeros(0, np.float32), 0.0)
            self.cache.put(key, out)
            return out
    
        eidx_list = []
        em_list = []
        tt = 0.0
    
        for u, v in zip(path[:-1], path[1:]):
            ed = self.G_drive.get_edge_data(u, v)
            # pick the best parallel edge under w(...)
            best_k, best_attr = min(ed.items(), key=lambda kv: float(w(u, v, kv[1])))
            ei = int(best_attr.get("edge_index", self.drive_edge_lookup.get((int(u), int(v), int(best_k)), -1)))
            eidx_list.append(ei)
            em = float(best_attr.get("length", 0.0))
            em_list.append(em)
            tt += float(w(u, v, best_attr))
    
        out = (np.array(eidx_list, dtype=np.int32),
               np.array(em_list, dtype=np.float32),
               float(tt))
        self.cache.put(key, out)
        return out