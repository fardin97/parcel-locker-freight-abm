# src/zip_abm/freight/sim_freight_day.py
from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from zip_abm.freight.entities import (
    Order,
    ParcelLocker,
    DistributionCenter,
    DeliveryDriver,
    FreightMetrics,
    VMTStore,
)
from zip_abm.freight.demand import (
    ordinal_probs,
    sample_categories,
    category_to_monthly_frequency,
    daily_order_probability,
    bernoulli_orders,
    estimate_availability_time_sec,
)
from zip_abm.freight.dispatch import (
    build_dc_dispatch_queue,
    build_dc_dispatch_queue_anylogic,
)
from zip_abm.freight.driver_ops import run_driver_cluster
from zip_abm.freight.emissions import EmissionModel


def _triangular_int(
    rng: np.random.Generator, low: int, mode: int, high: int, size=None
) -> np.ndarray:
    x = rng.triangular(low, mode, high, size=size)
    return np.floor(x + 1e-9).astype(np.int32)


def _nearest_facility_index(
    px: np.ndarray, py: np.ndarray, fx: np.ndarray, fy: np.ndarray
) -> np.ndarray:
    """Nearest facility by Euclidean distance in lon/lat space (fine at ZIP scale)."""
    out = np.zeros(px.shape[0], dtype=np.int32)
    for i in range(px.shape[0]):
        dx = fx - px[i]
        dy = fy - py[i]
        out[i] = int(np.argmin(dx * dx + dy * dy))
    return out


def _trunc_normal_sec(
    rng: np.random.Generator, mean_s: int, sd_s: int, lo_s: int, hi_s: int
) -> int:
    for _ in range(50):
        x = float(rng.normal(mean_s, sd_s))
        if lo_s <= x <= hi_s:
            return int(round(x))
    return int(round(np.clip(mean_s, lo_s, hi_s)))


def _hhmm(tsec: int) -> str:
    t = int(tsec) % 86400
    h = t // 3600
    m = (t % 3600) // 60
    return f"{h:02d}:{m:02d}"


def _safe_set(metrics: object, name: str, value):
    """Set a field only if it exists on FreightMetrics (keeps this file robust)."""
    if hasattr(metrics, name):
        setattr(metrics, name, value)


def _use_anylogic_dispatch(cfg) -> bool:
    """True if config requests AnyLogic-style dispatch."""
    if bool(getattr(cfg, "use_anylogic_dispatch", False)):
        return True
    mode = getattr(cfg, "dispatch_mode", None)
    if mode is None:
        return False
    return str(mode).strip().lower() == "anylogic"


def simulate_freight_day(cfg, router, persons_df, logger=None):
    """
    Freight simulation for ONE day with:
      - per-person package-order Bernoulli at 00:01
      - assign orders to nearest DC
      - dispatch at cfg.dc_cluster_sec:
          * default: capacity-driven clustering (k-means-ish) => many clusters
          * anylogic: AnyLogic-style DC dispatch => one cluster per driver (if possible)
      - drivers re-dispatch if they return early and time < cutoff
      - metrics output only (no visualization)
    Returns: (metrics, vstore, orders_dict)
    """
    t_wall0 = time.perf_counter()
    rng = np.random.default_rng(int(cfg.seed) + 777)

    # ----------------------------
    # Emissions + edge VMT storage
    # ----------------------------
    emodel = EmissionModel(cfg)

    E = int(router.n_drive_edges)
    edge_vmt_mi = np.zeros(E, dtype=np.float32)
    edge_vmt_by_hour = np.zeros((24, E), dtype=np.float32)

    # moving emissions per edge (kg) for exposure modeling
    edge_co2_kg = np.zeros(E, dtype=np.float32)
    edge_nox_kg = np.zeros(E, dtype=np.float32)
    edge_pm10_kg = np.zeros(E, dtype=np.float32)

    edge_co2_by_hour = np.zeros((24, E), dtype=np.float32)
    edge_nox_by_hour = np.zeros((24, E), dtype=np.float32)
    edge_pm10_by_hour = np.zeros((24, E), dtype=np.float32)

    vstore = VMTStore(
        edge_vmt_mi=edge_vmt_mi,
        edge_vmt_mi_by_hour=edge_vmt_by_hour,
        edge_co2_kg=edge_co2_kg,
        edge_nox_kg=edge_nox_kg,
        edge_pm10_kg=edge_pm10_kg,
        edge_co2_kg_by_hour=edge_co2_by_hour,
        edge_nox_kg_by_hour=edge_nox_by_hour,
        edge_pm10_kg_by_hour=edge_pm10_by_hour,
    )

    # ----------------------------
    # 0) Build DCs and Lockers
    # ----------------------------
    dcs: List[DistributionCenter] = []
    for dc_id, (x, y, node) in enumerate(cfg.dc_points):
        dc = DistributionCenter(dc_id=int(dc_id), x=float(x), y=float(y), node_drive=int(node))
        for j in range(int(cfg.dd_per_dc)):
            did = int(dc_id) * int(cfg.dd_per_dc) + int(j)
            dc.drivers.append(
                DeliveryDriver(
                    did=did,
                    dc_id=int(dc_id),
                    t=int(cfg.start_sec),
                    current_node=int(node),
                )
            )
        dcs.append(dc)

    lockers: List[ParcelLocker] = []
    if getattr(cfg, "locker_points", None):
        for lid, (x, y, node) in enumerate(cfg.locker_points):
            lockers.append(
                ParcelLocker(
                    lid=int(lid),
                    x=float(x),
                    y=float(y),
                    node_drive=int(node),
                    capacity=int(cfg.locker_capacity),
                )
            )

    dc_x = np.array([d.x for d in dcs], dtype=np.float64)
    dc_y = np.array([d.y for d in dcs], dtype=np.float64)
    lk_x = np.array([l.x for l in lockers], dtype=np.float64) if lockers else np.zeros(0, dtype=np.float64)
    lk_y = np.array([l.y for l in lockers], dtype=np.float64) if lockers else np.zeros(0, dtype=np.float64)

    # ----------------------------
    # 1) Demand at 00:01
    # ----------------------------
    n = int(len(persons_df))
    metrics = FreightMetrics(n_people=n)

    # required person fields (assumed already created earlier in your pipeline)
    gender_male = persons_df["gender_male"].to_numpy(np.float32)
    age = persons_df["age"].to_numpy(np.float32)
    hh_size = persons_df["hh_size"].to_numpy(np.float32)
    hh_cars = persons_df["hh_cars"].to_numpy(np.float32)
    inc = persons_df["income_bin"].to_numpy(np.int32)

    inc_25_50 = (inc == int(cfg.INC_25_50)).astype(np.float32)
    inc_50_75 = (inc == int(cfg.INC_50_75)).astype(np.float32)
    inc_75_100 = (inc == int(cfg.INC_75_100)).astype(np.float32)

    P = ordinal_probs(gender_male, age, inc_25_50, inc_50_75, inc_75_100, hh_size, hh_cars)
    cat = sample_categories(P, rng=rng)

    if bool(getattr(cfg, "exclude_few_times_year", False)):
        bad = (cat == 0)
        tries = 0
        while np.any(bad) and tries < 20:
            cat2 = sample_categories(P[bad], rng=rng)
            cat[bad] = cat2
            bad = (cat == 0)
            tries += 1

    freq_month = category_to_monthly_frequency(cat, cfg)
    p_day = daily_order_probability(freq_month)

    # Optional: scale up/down expected orders to a target
    target = getattr(cfg, "target_orders_per_day", None)
    if target is None:
        target = getattr(cfg, "CHURI_target_orders", None)
    if target is not None:
        target = float(target)
        expected = float(np.sum(p_day))
        scale = target / max(expected, 1e-9)
        p_day = np.clip(p_day * scale, 0.0, float(getattr(cfg, "pday_cap", 0.95)))
        if logger:
            logger.info(
                "Demand scaling: expected=%.1f target=%.1f scale=%.3f cap=%.2f",
                expected, target, scale, float(getattr(cfg, "pday_cap", 0.95))
            )

    has_order = bernoulli_orders(p_day, rng=rng)
    pkg_counts = _triangular_int(rng, low=1, mode=2, high=7, size=n)

    # availability time (for attended deliveries)
    emp_bin = persons_df["emp_bin"].to_numpy(np.int8)
    mode_bin = persons_df["mode_bin"].to_numpy(np.int8)
    avail_t = estimate_availability_time_sec(emp_bin, mode_bin, rng=rng, cfg=cfg)

    # ids and home locations/nodes
    pid_vals = persons_df["pid"].to_numpy(np.int64)
    pid_to_idx = {int(pid): int(i) for i, pid in enumerate(pid_vals)}

    home_x = persons_df["home_x"].to_numpy(np.float64)
    home_y = persons_df["home_y"].to_numpy(np.float64)
    home_node_drive = persons_df["home_node_drive"].to_numpy(np.int64)

    # assign persons to nearest DC by euclidean distance
    dc_assign = _nearest_facility_index(home_x, home_y, dc_x, dc_y)

    # locker choice per person (if no lockers, always home)
    pl_choice = (rng.random(n) < float(cfg.pl_preference))
    lk_assign = (
        _nearest_facility_index(home_x, home_y, lk_x, lk_y)
        if lockers else np.full(n, -1, dtype=np.int32)
    )

    orders: Dict[int, Order] = {}
    oid = 0
    for i in range(n):
        if not bool(has_order[i]):
            continue

        to_locker = bool(pl_choice[i] and lk_assign[i] >= 0)
        attended = (not to_locker) and (rng.random() < float(cfg.attended_share))

        if to_locker:
            lid = int(lk_assign[i])
            x = lockers[lid].x
            y = lockers[lid].y
            node = lockers[lid].node_drive
        else:
            x = float(home_x[i])
            y = float(home_y[i])
            node = int(home_node_drive[i])

        o = Order(
            oid=int(oid),
            pid=int(pid_vals[i]),
            n_pkg=int(pkg_counts[i]),
            delivery_to_locker=bool(to_locker),
            locker_id=int(lk_assign[i]) if to_locker else -1,
            attended=bool(attended),
            attempts=0,
            dc_id=int(dc_assign[i]),
            x=float(x),
            y=float(y),
            node_drive=int(node),
            created_t=int(cfg.order_create_sec),
        )
        orders[int(oid)] = o
        dcs[o.dc_id].orders_today.append(int(oid))
        oid += 1

    metrics.n_orders = int(len(orders))
    metrics.n_packages = int(sum(o.n_pkg for o in orders.values()))
    if logger:
        logger.info("Demand: %d orders, %d packages.", metrics.n_orders, metrics.n_packages)

    # ----------------------------
    # 2) DC dispatch at cfg.dc_cluster_sec
    # ----------------------------
    dispatch_t = int(cfg.dc_cluster_sec)
    use_anylogic = _use_anylogic_dispatch(cfg)

    dc_queues = {}
    for dc in dcs:
        if use_anylogic:
            q = build_dc_dispatch_queue_anylogic(
                cfg=cfg,
                router=router,
                dc=dc,
                all_dcs=dcs,
                orders=orders,
                van_capacity_pkgs=int(cfg.van_capacity_pkgs),
                rng=rng,
                max_orders_per_dc=int(getattr(cfg, "max_orders_per_dc", 1300)),
            )
        else:
            q = build_dc_dispatch_queue(dc, orders, int(cfg.van_capacity_pkgs), rng=rng)

        dc_queues[dc.dc_id] = q

        if logger:
            tot = int(len(q))
            pk = int(sum(c.pkg_total for c in q))
            logger.info(
                "DC %d: mode=%s clusters=%d total_pkgs=%d",
                int(dc.dc_id),
                "anylogic" if use_anylogic else "cluster",
                tot,
                pk,
            )

    # ----------------------------
    # 3) Driver re-dispatch loop (until cutoff)
    # ----------------------------
    tour_returns = []  # each entry summarizes one completed tour

    for dc in dcs:
        q = dc_queues[dc.dc_id]
        if not q:
            continue

        # initialize drivers at dispatch time
        for drv in dc.drivers:
            drv.t = int(dispatch_t)
            drv.current_node = int(dc.node_drive)

        # first wave: up to #drivers
        active = []
        for drv in dc.drivers:
            if not q:
                break
            cluster = q.popleft()

            depart = _trunc_normal_sec(
                rng,
                mean_s=int(cfg.dd_depart_mean_sec),
                sd_s=int(cfg.dd_depart_sd_sec),
                lo_s=int(cfg.dd_depart_lo_sec),
                hi_s=int(cfg.dd_depart_hi_sec),
            )
            drv.t = max(int(drv.t), int(depart))
            active.append((drv, cluster))

        # event-driven: always run the earliest-available driver next
        while active:
            active.sort(key=lambda t: int(t[0].t))
            drv, cluster = active.pop(0)

            # cannot start a new dispatch at/after cutoff
            if int(drv.t) >= int(cfg.dd_dispatch_cutoff_sec):
                q.appendleft(cluster)
                break

            # run the whole cluster tour (includes drive back to DC inside driver_ops)
            t_before = int(drv.t)
            vmt_before = float(drv.vmt_mi)

            leftover = run_driver_cluster(
                cfg, router, drv, int(dc.node_drive), cluster,
                orders, lockers, pid_to_idx, avail_t, hh_size, rng,
                edge_vmt_mi, edge_vmt_by_hour, emodel,
                edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
                edge_co2_kg_by_hour=edge_co2_by_hour, edge_nox_kg_by_hour=edge_nox_by_hour, edge_pm10_kg_by_hour=edge_pm10_by_hour,
                logger=logger,
            )

            delivered_in_cluster = sum(
                1 for oid2 in cluster.order_ids if orders[int(oid2)].delivered_ok
            )
            tour_returns.append({
                "dc": int(dc.dc_id),
                "did": int(drv.did),
                "start": int(t_before),
                "start_hhmm": _hhmm(t_before),
                "return": int(drv.t),
                "return_hhmm": _hhmm(int(drv.t)),
                "cluster_orders": int(len(cluster.order_ids)),
                "cluster_delivered": int(delivered_in_cluster),
                "leftover": int(len(leftover)),
                "tour_vmt": float(drv.vmt_mi) - vmt_before,
            })

            if logger:
                logger.info(
                    "RETURN | DC %d | Driver %d | %s -> %s | orders=%d delivered=%d leftover=%d | tour_vmt=%.2f",
                    int(dc.dc_id), int(drv.did), _hhmm(t_before), _hhmm(int(drv.t)),
                    int(len(cluster.order_ids)), int(delivered_in_cluster), int(len(leftover)),
                    float(drv.vmt_mi) - vmt_before,
                )

            # leftovers go to backlog unless max attempts => fully failed
            for oid2 in leftover:
                oid2 = int(oid2)
                if orders[oid2].attempts >= int(cfg.max_attempts):
                    dc.fully_failed.append(oid2)
                else:
                    dc.backlog.append(oid2)

            # re-dispatch same driver if time permits and clusters remain
            if q and int(drv.t) < int(cfg.dd_dispatch_cutoff_sec):
                prep_min = float(rng.triangular(
                    float(cfg.redispatch_prep_a_min),
                    float(cfg.redispatch_prep_c_min),
                    float(cfg.redispatch_prep_b_min),
                ))
                drv.t += int(round(60.0 * prep_min))

                if int(drv.t) < int(cfg.dd_dispatch_cutoff_sec) and q:
                    nxt = q.popleft()
                    active.append((drv, nxt))

    # ----------------------------
    # 4) Mark undelivered as delayed/failed; compute metrics
    # ----------------------------
    delivered = [o for o in orders.values() if o.delivered_ok]
    fully_failed = []
    delayed = []

    for o in orders.values():
        if o.delivered_ok:
            if o.delivered_t is not None and int(o.delivered_t) > int(cfg.dd_dispatch_cutoff_sec):
                delayed.append(o)
        else:
            if int(o.attempts) >= int(cfg.max_attempts):
                fully_failed.append(o)
            else:
                delayed.append(o)

    metrics.n_delivered = int(len(delivered))
    metrics.n_failed = int(len(fully_failed))
    metrics.n_delayed = int(len(delayed))

    denom = max(int(metrics.n_orders), 1)
    metrics.pct_failed = 100.0 * float(metrics.n_failed) / float(denom)
    metrics.pct_delayed = 100.0 * float(metrics.n_delayed) / float(denom)

    t1 = [o.t_dispatch_to_delivered_s for o in delivered if o.t_dispatch_to_delivered_s is not None]
    t2 = [o.t_loaded_to_delivered_s for o in delivered if o.t_loaded_to_delivered_s is not None]
    metrics.avg_dispatch_to_delivered_min = float(np.mean(t1) / 60.0) if t1 else 0.0
    metrics.avg_loaded_to_delivered_min = float(np.mean(t2) / 60.0) if t2 else 0.0

    # ----------------------------
    # 5) Sum DD VMT/emissions + person pickup add-on
    # ----------------------------
    vmt_van = 0.0
    co2_van = 0.0
    nox_van = 0.0
    pm10_van = 0.0
    double_park_van = 0

    for dc in dcs:
        for d in dc.drivers:
            vmt_van += float(d.vmt_mi)
            co2_van += float(d.co2)
            nox_van += float(d.nox)
            pm10_van += float(d.pm10)
            double_park_van += int(d.double_park_count)

    metrics.vmt_delivery_van = float(vmt_van)
    _safe_set(metrics, "co2_van", float(co2_van))
    _safe_set(metrics, "nox_van", float(nox_van))
    _safe_set(metrics, "pm10_van", float(pm10_van))
    metrics.double_park_count = int(double_park_van)

    # person pickup
    from zip_abm.freight.person_pickup import apply_person_locker_pickups

    person_tot = apply_person_locker_pickups(
        cfg, router, persons_df, orders, lockers, rng,
        edge_vmt_mi, edge_vmt_by_hour, emodel,
        edge_co2_kg=edge_co2_kg, edge_nox_kg=edge_nox_kg, edge_pm10_kg=edge_pm10_kg,
        edge_co2_kg_by_hour=edge_co2_by_hour, edge_nox_kg_by_hour=edge_nox_by_hour, edge_pm10_kg_by_hour=edge_pm10_by_hour,
        logger=logger,
    )

    _safe_set(metrics, "person_pickups", int(person_tot.get("person_pickups", 0)))
    _safe_set(metrics, "vmt_person_pickup", float(person_tot.get("person_vmt", 0.0)))
    _safe_set(metrics, "co2_person", float(person_tot.get("person_co2", 0.0)))
    _safe_set(metrics, "nox_person", float(person_tot.get("person_nox", 0.0)))
    _safe_set(metrics, "pm10_person", float(person_tot.get("person_pm10", 0.0)))
    _safe_set(metrics, "person_doublepark_count", int(person_tot.get("person_doublepark", 0)))

    # combined totals
    vmt_total = float(vmt_van) + float(person_tot.get("person_vmt", 0.0))
    co2_total = float(co2_van) + float(person_tot.get("person_co2", 0.0))
    nox_total = float(nox_van) + float(person_tot.get("person_nox", 0.0))
    pm10_total = float(pm10_van) + float(person_tot.get("person_pm10", 0.0))

    _safe_set(metrics, "vmt_total", float(vmt_total))
    metrics.co2_total = float(co2_total)
    metrics.nox_total = float(nox_total)
    metrics.pm10_total = float(pm10_total)

    # VMT sanity
    edge_sum_vmt = float(np.sum(edge_vmt_mi))
    _safe_set(metrics, "edge_sum_vmt", edge_sum_vmt)
    _safe_set(metrics, "edge_vs_system_vmt_gap", float(edge_sum_vmt - vmt_total))

    if logger and hasattr(metrics, "edge_sum_vmt") and hasattr(metrics, "edge_vs_system_vmt_gap"):
        logger.info(
            "VMT sanity: sum(edge)=%.3f | system_total=%.3f | gap=%.3f",
            float(metrics.edge_sum_vmt),
            float(metrics.vmt_total),
            float(metrics.edge_vs_system_vmt_gap),
        )

    # ----------------------------
    # 6) Debug summaries
    # ----------------------------
    all_drivers = [drv for dc in dcs for drv in dc.drivers]
    total_subclusters = int(sum(getattr(d, "n_subclusters_total", 0) for d in all_drivers))

    failed_today_all = sum(1 for o in orders.values() if (not o.delivered_ok))
    attended_total = sum(1 for o in orders.values() if (not o.delivery_to_locker) and bool(o.attended))
    attended_delivered = sum(1 for o in orders.values() if o.delivered_ok and (not o.delivery_to_locker) and bool(o.attended))
    attended_failed_today = sum(1 for o in orders.values() if (not o.delivered_ok) and (not o.delivery_to_locker) and bool(o.attended))

    undelivered_attempts = [int(o.attempts) for o in orders.values() if not o.delivered_ok]
    if logger:
        logger.info("cfg.max_attempts=%s", getattr(cfg, "max_attempts", None))
        if undelivered_attempts:
            logger.info("Undelivered attempts: min=%d max=%d", min(undelivered_attempts), max(undelivered_attempts))
        else:
            logger.info("Undelivered attempts: none")

        logger.info("TOTAL subclusters (all driver tours): %d", total_subclusters)
        logger.info("ATTENDED totals: %d | delivered: %d | failed_today: %d",
                    attended_total, attended_delivered, attended_failed_today)
        logger.info("FAILED TODAY (all types): %d", failed_today_all)

    if tour_returns:
        latest = max(tour_returns, key=lambda r: r["return"])
        earliest = min(tour_returns, key=lambda r: r["return"])
        after_cutoff = sum(1 for r in tour_returns if int(r["return"]) > int(cfg.dd_dispatch_cutoff_sec))
        if logger:
            logger.info(
                "TOUR RETURNS: n=%d | earliest=%s | latest=%s | tours_after_cutoff=%d",
                len(tour_returns),
                f"{earliest['return_hhmm']} (DC {earliest['dc']} D{earliest['did']})",
                f"{latest['return_hhmm']} (DC {latest['dc']} D{latest['did']})",
                after_cutoff,
            )
        else:
            print("TOUR RETURNS:", len(tour_returns), "earliest:", earliest, "latest:", latest, "after_cutoff:", after_cutoff)

    if logger:
        wall = time.perf_counter() - t_wall0
        logger.info(
            "Freight day done | orders=%d delivered=%d delayed=%d failed=%d | clusters left=%s | VMT(van)=%.2f | wall=%.1fs",
            int(metrics.n_orders),
            int(metrics.n_delivered),
            int(metrics.n_delayed),
            int(metrics.n_failed),
            int(sum(len(q) for q in dc_queues.values())),
            float(metrics.vmt_delivery_van),
            float(wall),
        )

    return metrics, vstore, orders