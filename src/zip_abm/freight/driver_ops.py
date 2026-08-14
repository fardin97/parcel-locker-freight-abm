# src/zip_abm/freight/driver_ops.py
from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np

from zip_abm.freight.entities import DeliveryDriver, RouteCluster, Order, ParcelLocker
from zip_abm.freight.clustering import split_into_radius_subclusters
from zip_abm.freight.emissions import EmissionModel
from zip_abm.freight.trips import Leg, run_drive_legs, add_node_emissions_to_nearest_edge

def _tri_time(rng: np.random.Generator, a: float, c: float, b: float) -> int:
    return int(round(float(rng.triangular(a, c, b))))

def _parking_search(rng: np.random.Generator, probs: Tuple[float, float, float]) -> bool:
    # returns double_park?
    for p in probs:
        if rng.random() < p:
            return False
    return True

def _walk_time_s(cfg, x1, y1, x2, y2) -> int:
    dxm = (x2 - x1) * cfg.lon_scale_m
    dym = (y2 - y1) * cfg.lat_scale_m
    dist_m = float(np.sqrt(dxm * dxm + dym * dym))
    return int(round(dist_m / max(cfg.walk_speed_mps, 1e-9)))

def _weighted_centroid_xy(cfg, orders: Dict[int, Order], oids: List[int]) -> Tuple[float, float]:
    pts = np.array([[orders[o].x, orders[o].y] for o in oids], dtype=np.float64)
    w = np.array([orders[o].n_pkg for o in oids], dtype=np.float64)
    s = float(w.sum())
    if s <= 1e-12:
        c = pts.mean(axis=0)
        return float(c[0]), float(c[1])
    c = (pts * w[:, None]).sum(axis=0) / s
    return float(c[0]), float(c[1])

def deliver_one_order(
    cfg,
    rng: np.random.Generator,
    orders: Dict[int, Order],
    lockers: List[ParcelLocker],
    oid: int,
    t_arrive: int,
    pid_to_idx: Dict[int, int],
    avail_t: np.ndarray,
    hh_size: np.ndarray,
) -> int:
    """
    Executes delivery logic & service times. Returns new time.
    """
    o = orders[oid]

    # locker delivery
    if o.delivery_to_locker and o.locker_id >= 0:
        lk = lockers[o.locker_id]
        start = max(t_arrive, lk.next_free_t)
        wait = start - t_arrive
        lk.queue_wait_s_total += float(wait)

        service = _tri_time(rng, cfg.locker_dd_service_a, cfg.locker_dd_service_c, cfg.locker_dd_service_b)
        end = start + service
        lk.next_free_t = end
        lk.inventory[o.oid] = end
        lk.n_served_driver += 1

        o.delivered_t = end
        o.delivered_ok = True
        return end

    # home delivery
    if not o.attended:
        service = _tri_time(rng, cfg.unattended_a, cfg.unattended_c, cfg.unattended_b)
        end = t_arrive + service
        o.delivered_t = end
        o.delivered_ok = True
        return end

    # attended
    idx = pid_to_idx.get(o.pid, None)
    if idx is None:
        o.failed_today = True
        o.attempts += 1
        return t_arrive

    ok = False
    if t_arrive >= int(avail_t[idx]):
        ok = True
    else:
        if int(hh_size[idx]) > 1 and (rng.random() < cfg.hh_member_receive_prob):
            ok = True

    if ok:
        service = _tri_time(rng, cfg.attended_a, cfg.attended_c, cfg.attended_b)
        end = t_arrive + service
        o.delivered_t = end
        o.delivered_ok = True
        return end
    else:
        o.failed_today = True
        o.attempts += 1
        return t_arrive

def run_driver_cluster(
    cfg,
    router,
    driver: DeliveryDriver,
    dc_node: int,
    cluster: RouteCluster,
    orders: Dict[int, Order],
    lockers: List[ParcelLocker],
    pid_to_idx: Dict[int, int],
    avail_t: np.ndarray,
    hh_size_arr: np.ndarray,
    rng: np.random.Generator,
    edge_vmt_mi,
    edge_vmt_by_hour,
    emodel: EmissionModel,
    edge_co2_kg=None,
    edge_nox_kg=None,
    edge_pm10_kg=None,
    edge_co2_kg_by_hour=None,
    edge_nox_kg_by_hour=None,
    edge_pm10_kg_by_hour=None,
    logger=None,
) -> List[int]:
    """
    Run ONE dispatch tour for a driver (one RouteCluster).
    Returns leftover order ids that were NOT delivered today (to be returned to DC backlog).
    """

    # --- build subclusters within radius (0.25 mile) ---
    oids = list(cluster.order_ids)
    pts = np.array([[orders[o].x, orders[o].y] for o in oids], dtype=np.float64)
    wts = np.array([orders[o].n_pkg for o in oids], dtype=np.float64)
    sub_lbl = split_into_radius_subclusters(pts, wts, radius_m=cfg.subcluster_radius_m, rng=rng)
    sub_ids = np.unique(sub_lbl)
    n_subclusters = int(len(sub_ids))
    
    if logger is not None:
        logger.info(
                    "Driver %d | DC %d: %d subclusters (radius=%.1fm)",
                    int(driver.did), int(driver.dc_id),
                    n_subclusters, float(cfg.subcluster_radius_m)
                )
    sub_ids = np.unique(sub_lbl)
    sizes = {int(sid): int((sub_lbl == sid).sum()) for sid in sub_ids}
    # accumulate per-driver total
    if not hasattr(driver, "n_subclusters_total"):
        driver.n_subclusters_total = 0
    driver.n_subclusters_total += n_subclusters

    
    # group oids by subcluster
    sub_ids = np.unique(sub_lbl)
    subclusters: List[List[int]] = []
    sub_centers: List[Tuple[float, float]] = []
    for sid in sub_ids:
        mask = (sub_lbl == sid)
        sub = [int(o) for o, m in zip(oids, mask) if m]
        subclusters.append(sub)
        sub_centers.append(_weighted_centroid_xy(cfg, orders, sub))

    # --- greedy over subcluster centers ---
    remaining_idx = list(range(len(subclusters)))
    curx, cury = cluster.cx, cluster.cy  # use cluster centroid as heuristic
    # driver starts at DC node
    driver.current_node = int(dc_node)

    started_any = False
    current_subcluster_index: Optional[int] = None

    while remaining_idx:
        # dispatch cut-off: do not START a new subcluster at/after 7PM
        if driver.t >= cfg.dd_dispatch_cutoff_sec:
            break

        # choose nearest subcluster
        d2 = []
        for j in remaining_idx:
            dx = sub_centers[j][0] - curx
            dy = sub_centers[j][1] - cury
            d2.append(dx * dx + dy * dy)
        si = int(remaining_idx[int(np.argmin(d2))])
        remaining_idx.remove(si)
        current_subcluster_index = si

        sub = subclusters[si]
        cx, cy = sub_centers[si]

        # --- drive to parking node near center ---
        park_node, double_park, t_arrive_park = drive_and_find_parking(
            cfg, router, driver, cx, cy, rng,
            edge_vmt_mi, edge_vmt_by_hour, emodel,
            edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
            edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour,
        )
        
        if double_park:
            driver.double_park_count += 1
        
        # --- idle decision (same as you had) ---
        total_pkgs = int(sum(orders[o].n_pkg for o in sub))
        expected_service_s = int(total_pkgs * cfg.sec_per_package)
        idle = True if double_park else (expected_service_s <= cfg.idle_threshold_s)

        # --- walking delivery within the subcluster (dolly trips) ---
        remaining_orders = set(sub)

        while remaining_orders:
            # take up to dolly capacity (orders) nearest to center
            cand = list(remaining_orders)
            cxy = np.array([[orders[o].x, orders[o].y] for o in cand], dtype=np.float64)
            dx = cxy[:, 0] - cx
            dy = cxy[:, 1] - cy
            idx = np.argsort(dx * dx + dy * dy)
            take = []
            driver.t += int(cfg.dolly_reload_s)
            
            for jj in idx[: cfg.dolly_order_cap]:
                take.append(int(cand[int(jj)]))

            # mark load time for those orders
            for oid in take:
                orders[oid].loaded_t = int(driver.t)

            # nearest-neighbor walk path among "take"
            cur_wx, cur_wy = cx, cy
            to_visit = set(take)

            while to_visit:
                nxt = min(to_visit, key=lambda o: (orders[o].x - cur_wx) ** 2 + (orders[o].y - cur_wy) ** 2)
                to_visit.remove(nxt)

                # walk time
                driver.t += _walk_time_s(cfg, cur_wx, cur_wy, orders[nxt].x, orders[nxt].y)

                # deliver
                before = int(driver.t)
                driver.t = deliver_one_order(cfg, rng, orders, lockers, nxt, int(driver.t),
                                             pid_to_idx, avail_t, hh_size_arr)
                # timing metrics
                o = orders[nxt]
                if o.delivered_ok and o.delivered_t is not None:
                    o.t_dispatch_to_delivered_s = float(o.delivered_t - cfg.dc_cluster_sec)
                    if o.loaded_t is not None:
                        o.t_loaded_to_delivered_s = float(o.delivered_t - o.loaded_t)

                remaining_orders.discard(nxt)
                cur_wx, cur_wy = o.x, o.y

            # return to center
            driver.t += _walk_time_s(cfg, cur_wx, cur_wy, cx, cy)

        # idle emissions for time parked (van idling)
        if idle:
            parked_s = max(0, int(driver.t) - int(t_arrive_park))
            idle_cap_s = int(getattr(cfg, "idle_threshold_s", 15 * 60))  # 15 min default
            
            # Engine on only up to the cap; beyond that, assume turned off even if still double-parked
            idle_s = min(parked_s, idle_cap_s)
            
            e_idle = emodel.van_idling_emissions(idle_s)
            driver.co2 += e_idle["CO2"]
            driver.nox += e_idle["NOx"]
            driver.pm10 += e_idle["PM10"]

            # Attach idling emissions to the nearest edge (for exposure)
            add_node_emissions_to_nearest_edge(
                router,
                int(park_node),
                int(t_arrive_park),
                int(idle_s),
                float(e_idle["CO2"]),
                float(e_idle["NOx"]),
                float(e_idle["PM10"]),
                edge_co2_kg=edge_co2_kg,
                edge_nox_kg=edge_nox_kg,
                edge_pm10_kg=edge_pm10_kg,
                edge_co2_kg_by_hour=edge_co2_kg_by_hour,
                edge_nox_kg_by_hour=edge_nox_kg_by_hour,
                edge_pm10_kg_by_hour=edge_pm10_kg_by_hour,
            )
        # update greedy anchor
        curx, cury = cx, cy

        # after finishing this subcluster, if now >= cutoff, stop starting new ones
        if driver.t >= cfg.dd_dispatch_cutoff_sec:
            break

    # any orders not delivered in this cluster => fail today (attempt++) and return
    leftover = []
    for oid in oids:
        o = orders[oid]
        if not o.delivered_ok:
            o.attempts += 1
            o.failed_today = True
            leftover.append(int(oid))

    # --- drive back to DC ---
    if int(driver.current_node) != int(dc_node):
        legs = [Leg(mode_bin=cfg.MODE_CAR, vehicle="van", o_node=int(driver.current_node), d_node=int(dc_node), start_t=int(driver.t))]
        t_end, vmt, co2, nox, pm10 = run_drive_legs(cfg, router, legs, edge_vmt_mi, edge_vmt_by_hour, emodel,
            edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
            edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour)
        driver.t = int(t_end)
        driver.current_node = int(dc_node)
        driver.vmt_mi += float(vmt)
        driver.co2 += float(co2); driver.nox += float(nox); driver.pm10 += float(pm10)

    return leftover


import numpy as np

def _parking_candidate_points(cx, cy, rng, k=12, max_r_m=250.0):
    """
    Generate candidate lon/lat points around (cx,cy) within max_r_m,
    to represent nearby streets to try parking on.
    """
    pts = [(float(cx), float(cy))]  # include center as first candidate
    for _ in range(max(1, k-1)):
        r = float(rng.uniform(30.0, max_r_m))  # 30m..max_r_m
        ang = float(rng.uniform(0.0, 2*np.pi))
        # convert meters -> degrees approx
        dlon = (r * np.cos(ang)) / 84000.0
        dlat = (r * np.sin(ang)) / 111000.0
        pts.append((float(cx + dlon), float(cy + dlat)))
    return pts


def drive_and_find_parking(cfg, router, driver, cx, cy, rng,
                           edge_vmt_mi, edge_vmt_by_hour, emodel,
                           edge_co2_kg=None, edge_nox_kg=None, edge_pm10_kg=None,
                           edge_co2_kg_by_hour=None, edge_nox_kg_by_hour=None, edge_pm10_kg_by_hour=None):
    """
    Drives to candidate parking streets sequentially; each failed attempt drives to the next.
    Returns (park_node, double_park_bool, arrive_time_at_park).
    """
    cand_pts = _parking_candidate_points(
        cx, cy, rng,
        k=int(cfg.parking_candidates),
        max_r_m=float(cfg.parking_candidate_max_r_m),
    )

    # snap candidate points to drive nodes
    cand_nodes = []
    seen = set()
    for lon, lat in cand_pts:
        n = int(router.nearest_drive_node(lon, lat))
        if n not in seen:
            cand_nodes.append(n)
            seen.add(n)

    if not cand_nodes:
        cand_nodes = [int(router.nearest_drive_node(cx, cy))]

    double_park = False
    park_node = int(driver.current_node)

    # attempt loop
    for a in range(min(int(cfg.parking_attempts), len(cand_nodes))):
        target = int(cand_nodes[a])

        # drive to this candidate node (even a==0, this is the initial approach)
        if int(driver.current_node) != target:
            legs = [Leg(
                mode_bin=cfg.MODE_CAR, vehicle="van",
                o_node=int(driver.current_node), d_node=target,
                start_t=int(driver.t)
            )]
            t_end, vmt, co2, nox, pm10 = run_drive_legs(cfg, router, legs, edge_vmt_mi, edge_vmt_by_hour, emodel,
            edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
            edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour)

            driver.t = int(t_end)
            driver.current_node = int(target)
            driver.vmt_mi += float(vmt)
            driver.co2 += float(co2); driver.nox += float(nox); driver.pm10 += float(pm10)

        # now attempt parking here
        p = float(cfg.parking_success_probs[a])
        if rng.random() < p:
            park_node = int(driver.current_node)
            return park_node, False, int(driver.t)

    # if all attempts fail: double park at last location
    double_park = True
    park_node = int(driver.current_node)
    return park_node, True, int(driver.t)