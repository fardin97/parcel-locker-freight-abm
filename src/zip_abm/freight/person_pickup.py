# src/zip_abm/freight/person_pickup.py
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

from zip_abm.freight.entities import Order, ParcelLocker
from zip_abm.freight.trips import Leg, run_drive_legs, add_node_emissions_to_nearest_edge
from zip_abm.freight.emissions import EmissionModel

def _tri_time(rng: np.random.Generator, a: float, c: float, b: float) -> int:
    return int(round(float(rng.triangular(a, c, b))))

def _dist_m(cfg, x1, y1, x2, y2) -> float:
    dxm = (x2 - x1) * cfg.lon_scale_m
    dym = (y2 - y1) * cfg.lat_scale_m
    return float(np.sqrt(dxm * dxm + dym * dym))

def _walk_time_s(cfg, dist_m: float) -> int:
    return int(round(dist_m / max(cfg.walk_speed_mps, 1e-9)))

def _is_motorized(mode_bin: int, cfg) -> bool:
    return int(mode_bin) in set(cfg.motorized_modes)

def _random_adjacent_drive_node(router, node: int, rng: np.random.Generator) -> int:
    G = router.G_drive
    # choose a random outgoing neighbor if possible
    nbrs = list(G.successors(node)) if hasattr(G, "successors") else list(G.neighbors(node))
    if not nbrs:
        nbrs = list(G.predecessors(node)) if hasattr(G, "predecessors") else []
    if not nbrs:
        return int(node)
    return int(rng.choice(nbrs))

def _parking_process_person(
    cfg,
    router,
    rng: np.random.Generator,
    emodel: EmissionModel,
    start_node: int,
    start_t: int,
    edge_vmt_mi,
    edge_vmt_by_hour,
    edge_co2_kg=None,
    edge_nox_kg=None,
    edge_pm10_kg=None,
    edge_co2_kg_by_hour=None,
    edge_nox_kg_by_hour=None,
    edge_pm10_kg_by_hour=None,
) -> Tuple[int, int, float, float, float, float]:
    """
    3 attempts. Each attempt:
      - 50% chance of idling during attempt (adds emissions)
      - if fail, do a short "search hop" (drive to random adjacent node) to create real-edge VMT
    success probs are cfg.person_parking_success_probs like (0.1, 0.2, 0.3)
    attempt duration is cfg.person_parking_attempt_s (e.g., 60s)
    """
    t = int(start_t)
    node = int(start_node)
    vmt = co2 = nox = pm10 = 0.0
    double_park = 0

    for k, p in enumerate(cfg.person_parking_success_probs, start=1):
        idle_this = (rng.random() < 0.5)
        if idle_this:
            e = emodel.car_idling_emissions(cfg.person_parking_attempt_s)
            co2 += e["CO2"]; nox += e["NOx"]; pm10 += e["PM10"]
            # Attach idling emissions to the nearest edge (for exposure)
            add_node_emissions_to_nearest_edge(
                router,
                int(node),
                int(t),
                int(cfg.person_parking_attempt_s),
                float(e["CO2"]),
                float(e["NOx"]),
                float(e["PM10"]),
                edge_co2_kg=edge_co2_kg,
                edge_nox_kg=edge_nox_kg,
                edge_pm10_kg=edge_pm10_kg,
                edge_co2_kg_by_hour=edge_co2_kg_by_hour,
                edge_nox_kg_by_hour=edge_nox_kg_by_hour,
                edge_pm10_kg_by_hour=edge_pm10_kg_by_hour,
            )
        t += int(cfg.person_parking_attempt_s)

        if rng.random() < float(p):
            return t, node, double_park, vmt, co2, nox, pm10

        # fail: do one short hop (creates VMT on real edges)
        hop = _random_adjacent_drive_node(router, node, rng)
        if hop != node:
            legs = [Leg(mode_bin=cfg.MODE_CAR, vehicle="car", o_node=node, d_node=hop, start_t=t)]
            t2, v2, c2, n2, p2 = run_drive_legs(cfg, router, legs, edge_vmt_mi, edge_vmt_by_hour, emodel,
                edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
                edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour)
            t = int(t2); node = int(hop)
            vmt += float(v2); co2 += float(c2); nox += float(n2); pm10 += float(p2)

    double_park = 1
    return t, node, double_park, vmt, co2, nox, pm10

def apply_person_locker_pickups(
    cfg,
    router,
    persons_df,
    orders: Dict[int, Order],
    lockers: List[ParcelLocker],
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
    logger=None
) -> Dict[str, float]:
    """
    Simulate person pickups for orders delivered to lockers.
    Returns totals: person_vmt, person_co2/nox/pm10, person_doublepark_count, person_pickups
    """

    if not lockers:
        return {"person_pickups": 0, "person_vmt": 0.0, "person_co2": 0.0, "person_nox": 0.0, "person_pm10": 0.0,
                "person_doublepark": 0}

    # quick lookups
    pid = persons_df["pid"].to_numpy(np.int64)
    pid_to_idx = {int(p): int(i) for i, p in enumerate(pid)}
    home_x = persons_df["home_x"].to_numpy(np.float64)
    home_y = persons_df["home_y"].to_numpy(np.float64)
    home_node = persons_df["home_node_drive"].to_numpy(np.int64)

    mode = persons_df["mode_bin"].to_numpy(np.int8)
    hh_cars = persons_df["hh_cars"].to_numpy(np.int16)
    emp = persons_df["emp_bin"].to_numpy(np.int8)

    # if you already computed a return-home time vector, put it in persons_df["return_t"]
    # else approximate from cfg rules
    if "return_t" in persons_df.columns:
        return_t = persons_df["return_t"].to_numpy(np.int32)
    else:
        # emp: 0 full-time -> 5pm; 1 part-time -> 2pm; 2 non-mover -> home all day
        return_t = np.full(len(persons_df), cfg.return_full_time, dtype=np.int32)
        mask_pt = (emp == 1)
        return_t[mask_pt] = cfg.return_part_time
        return_t[emp == 2] = cfg.start_sec

    # optional: work nodes (for reroute on way home)
    has_work = "dest_node_drive" in persons_df.columns
    work_node = persons_df["dest_node_drive"].to_numpy(np.int64) if has_work else home_node

    # totals
    tot_vmt = tot_co2 = tot_nox = tot_pm10 = 0.0
    tot_pickups = 0
    tot_double = 0

    # iterate over locker orders that are delivered
    locker_orders = [o for o in orders.values() if o.delivery_to_locker and o.delivered_ok and (o.locker_id is not None) and (o.locker_id >= 0)]
    if logger:
        logger.info("Person pickup: %d locker-delivered orders eligible.", len(locker_orders))

    for o in locker_orders:
        idx = pid_to_idx.get(int(o.pid), None)
        if idx is None:
            continue

        lid = int(o.locker_id)
        lk = lockers[lid]

        # if locker doesn't have it (should), skip
        if o.oid not in lk.inventory:
            continue

        # decide walk vs motorized for pickup from HOME distance
        d_home_m = _dist_m(cfg, home_x[idx], home_y[idx], lk.x, lk.y)
        walk_from_home = (d_home_m <= cfg.home_walk_to_locker_threshold_m)

        motorized_ok = (hh_cars[idx] > 0) and _is_motorized(int(mode[idx]), cfg)

        # schedule pickup time:
        # if commuter: try "on-way-home" if locker delivered before departure from work
        # departure ≈ return_t - tt(work->home)
        base_return = int(return_t[idx])
        t_pick_start = max(int(o.delivered_t or 0), base_return)

        origin_node = int(home_node[idx])
        if emp[idx] != 2:  # commuter-ish
            # compute commute travel time to estimate departure
            wh = router.shortest_route(cfg.MODE_CAR, int(work_node[idx]), int(home_node[idx]))
            tt_wh = int(round(float(wh.get("tt", 0.0))))
            dep_from_work = max(cfg.start_sec, base_return - tt_wh)
            if (o.delivered_t is not None) and (int(o.delivered_t) <= dep_from_work):
                origin_node = int(work_node[idx])
                t_pick_start = int(dep_from_work)
            else:
                origin_node = int(home_node[idx])
                t_pick_start = max(base_return, int(o.delivered_t or 0) + cfg.notify_delay_s)

        # -----------------------
        # TRIP (if walk => no VMT)
        # -----------------------
        if walk_from_home and origin_node == int(home_node[idx]):
            # walk to locker, queue, service, walk back (no VMT)
            t = int(t_pick_start)
            t += _walk_time_s(cfg, d_home_m)

            start = max(t, lk.next_free_t)
            wait = start - t
            lk.queue_wait_s_total += float(wait)

            service = _tri_time(rng, cfg.locker_pickup_a, cfg.locker_pickup_c, cfg.locker_pickup_b)
            t = start + service
            lk.next_free_t = t
            lk.n_served_person += 1

            # complete
            lk.inventory.pop(o.oid, None)
            o.picked_up_t = t
            tot_pickups += 1
            continue

        # If non-motorized or no car => no VMT pickup (assume transit/walk)
        if not motorized_ok:
            # still do locker queue/service at arrival time (approx walk time from home)
            t = int(t_pick_start) + _walk_time_s(cfg, d_home_m)
            start = max(t, lk.next_free_t)
            wait = start - t
            lk.queue_wait_s_total += float(wait)

            service = _tri_time(rng, cfg.locker_pickup_a, cfg.locker_pickup_c, cfg.locker_pickup_b)
            t = start + service
            lk.next_free_t = t
            lk.n_served_person += 1

            lk.inventory.pop(o.oid, None)
            o.picked_up_t = t
            tot_pickups += 1
            continue

        # motorized: drive origin -> locker -> home
        # leg 1: origin -> locker
        t0 = int(t_pick_start)
        legs = [Leg(mode_bin=cfg.MODE_CAR, vehicle="car", o_node=int(origin_node), d_node=int(lk.node_drive), start_t=t0)]
        t1, v1, c1, n1, p1 = run_drive_legs(cfg, router, legs, edge_vmt_mi, edge_vmt_by_hour, emodel,
                edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
                edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour)
        tot_vmt += v1; tot_co2 += c1; tot_nox += n1; tot_pm10 += p1

        # parking process at locker
        t2, node2, dbl, v2, c2, n2, p2 = _parking_process_person(
            cfg, router, rng, emodel, int(lk.node_drive), int(t1), edge_vmt_mi, edge_vmt_by_hour,
            edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
            edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour
        )
        tot_double += int(dbl)
        tot_vmt += v2; tot_co2 += c2; tot_nox += n2; tot_pm10 += p2

        # locker queue/service
        arrive = int(t2)
        start = max(arrive, lk.next_free_t)
        wait = start - arrive
        lk.queue_wait_s_total += float(wait)

        service = _tri_time(rng, cfg.locker_pickup_a, cfg.locker_pickup_c, cfg.locker_pickup_b)
        done = start + service
        lk.next_free_t = done
        lk.n_served_person += 1

        lk.inventory.pop(o.oid, None)
        o.picked_up_t = done
        tot_pickups += 1

        # leg 2: locker -> home
        legs2 = [Leg(mode_bin=cfg.MODE_CAR, vehicle="car", o_node=int(node2), d_node=int(home_node[idx]), start_t=int(done))]
        t3, v3, c3, n3, p3 = run_drive_legs(cfg, router, legs2, edge_vmt_mi, edge_vmt_by_hour, emodel,
                edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
                edge_co2_kg_by_hour=edge_co2_kg_by_hour, edge_nox_kg_by_hour=edge_nox_kg_by_hour, edge_pm10_kg_by_hour=edge_pm10_kg_by_hour)
        tot_vmt += v3; tot_co2 += c3; tot_nox += n3; tot_pm10 += p3

    return {
        "person_pickups": int(tot_pickups),
        "person_vmt": float(tot_vmt),
        "person_co2": float(tot_co2),
        "person_nox": float(tot_nox),
        "person_pm10": float(tot_pm10),
        "person_doublepark": int(tot_double),
    }