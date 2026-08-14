# src/zip_abm/freight/dispatch.py
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np

from zip_abm.freight.entities import DistributionCenter, Order, RouteCluster
from zip_abm.freight.clustering import weighted_kmeans


def _weighted_centroid(xy: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    s = float(w.sum())
    if s <= 1e-12:
        c = xy.mean(axis=0)
        return float(c[0]), float(c[1])
    c = (xy * w[:, None]).sum(axis=0) / s
    return float(c[0]), float(c[1])


# ----------------------------
# Default (cluster-based) dispatch
# ----------------------------
def _cluster_pkg_total(order_ids: List[int], orders: Dict[int, Order]) -> int:
    return int(sum(orders[oid].n_pkg for oid in order_ids))


def _split_cluster_to_capacity(
    order_ids: List[int], orders: Dict[int, Order], capacity: int
) -> List[List[int]]:
    """
    Split one (possibly overweight) cluster into bins <= capacity.
    Keep some spatial cohesion by sorting by distance to the cluster centroid.
    """
    if not order_ids:
        return []

    pts = np.array([[orders[o].x, orders[o].y] for o in order_ids], dtype=np.float64)
    wts = np.array([orders[o].n_pkg for o in order_ids], dtype=np.float64)
    cx, cy = _weighted_centroid(pts, wts)

    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    idx = np.argsort(dx * dx + dy * dy)

    bins: List[List[int]] = []
    cur: List[int] = []
    cur_load = 0

    for j in idx:
        oid = int(order_ids[int(j)])
        pk = int(orders[oid].n_pkg)

        if pk > capacity:
            # pathological: single order > capacity; still assign alone
            if cur:
                bins.append(cur)
                cur = []
                cur_load = 0
            bins.append([oid])
            continue

        if cur_load + pk <= capacity:
            cur.append(oid)
            cur_load += pk
        else:
            if cur:
                bins.append(cur)
            cur = [oid]
            cur_load = pk

    if cur:
        bins.append(cur)

    return bins


def build_dc_dispatch_queue(
    dc: DistributionCenter,
    orders: Dict[int, Order],
    van_capacity_pkgs: int,
    rng: np.random.Generator,
) -> Deque[RouteCluster]:
    """
    Default queue builder:
      - K = ceil(total_packages / capacity)
      - weighted_kmeans into K clusters (weights = n_pkg)
      - split overweight clusters to enforce hard capacity
    """
    oids = list(dc.orders_today)
    if not oids:
        return deque()

    pts = np.array([[orders[o].x, orders[o].y] for o in oids], dtype=np.float64)
    wts = np.array([orders[o].n_pkg for o in oids], dtype=np.float64)

    total_pkgs = int(wts.sum())
    K = int(np.ceil(total_pkgs / max(1, van_capacity_pkgs)))
    K = max(1, min(K, len(oids)))

    labels = weighted_kmeans(pts, wts, k=K, rng=rng, iters=35)

    raw: List[List[int]] = [[] for _ in range(K)]
    for oid, lab in zip(oids, labels):
        raw[int(lab)].append(int(oid))

    final_clusters: List[List[int]] = []
    for cl in raw:
        if not cl:
            continue
        if _cluster_pkg_total(cl, orders) <= van_capacity_pkgs:
            final_clusters.append(cl)
        else:
            final_clusters.extend(_split_cluster_to_capacity(cl, orders, van_capacity_pkgs))

    q: Deque[RouteCluster] = deque()
    cid = 0
    for cl in final_clusters:
        pts2 = np.array([[orders[o].x, orders[o].y] for o in cl], dtype=np.float64)
        w2 = np.array([orders[o].n_pkg for o in cl], dtype=np.float64)
        cx, cy = _weighted_centroid(pts2, w2)
        q.append(
            RouteCluster(
                cid=cid,
                dc_id=int(dc.dc_id),
                order_ids=list(cl),
                pkg_total=int(w2.sum()),
                cx=float(cx),
                cy=float(cy),
            )
        )
        cid += 1

    return q


# ----------------------------
# AnyLogic-style dispatch
# ----------------------------
def _route_distance_m(router, mode_bin: int, o_node: int, d_node: int) -> float:
    """Shortest-path distance in meters (drive network). Returns huge if no path."""
    try:
        _, em, _, _ = router.shortest_edges(int(mode_bin), int(o_node), int(d_node))
        if em is None or len(em) == 0:
            return 1e15
        return float(np.sum(em))
    except Exception:
        return 1e15


def build_dc_dispatch_queue_anylogic(
    cfg,
    router,
    dc: DistributionCenter,
    all_dcs: List[DistributionCenter],
    orders: Dict[int, Order],
    van_capacity_pkgs: int,
    rng: np.random.Generator,
    max_orders_per_dc: int = 1300,
) -> Deque[RouteCluster]:
    """
    AnyLogic-style dispatch (your DC snippet):
      1) Sort DC orders by route distance from DC (closest first).
      2) While orders > max_orders_per_dc: pop farthest and reassign to nearest other DC (euclidean lon/lat).
      3) For each driver i:
           - if i <= nDrivers/2: scan from front (closest-first)
           - else: scan from back (farthest-first)
         Assign any order that fits remaining capacity; skip those that don't.
         Orders with attempts >= cfg.max_attempts go to dc.fully_failed.
      4) One RouteCluster per driver that got at least one order.
         Leftover orders remain at DC backlog (delayed).
    """
    order_ids = list(dc.orders_today)
    if not order_ids:
        return deque()

    mode_bin = int(getattr(cfg, "MODE_CAR", 0))
    dc_node = int(dc.node_drive)
    dist_cache: Dict[int, float] = {}

    def dist_from_dc(oid: int) -> float:
        oid = int(oid)
        if oid in dist_cache:
            return dist_cache[oid]
        d = _route_distance_m(router, mode_bin, dc_node, int(orders[oid].node_drive))
        dist_cache[oid] = d
        return d

    # 1) sort by route distance (closest first)
    order_ids.sort(key=dist_from_dc)

    # 2) cap DC orders and push farthest to nearest other DC
    if int(max_orders_per_dc) > 0 and len(order_ids) > int(max_orders_per_dc):
        other = [d for d in all_dcs if int(d.dc_id) != int(dc.dc_id)]

        while len(order_ids) > int(max_orders_per_dc) and other:
            far_oid = int(order_ids.pop())  # farthest
            ox = float(orders[far_oid].x)
            oy = float(orders[far_oid].y)

            best = None
            best_d2 = 1e30
            for d in other:
                dx = float(d.x) - ox
                dy = float(d.y) - oy
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best = d

            if best is not None:
                orders[far_oid].dc_id = int(best.dc_id)
                best.orders_today.append(far_oid)
            else:
                order_ids.append(far_oid)
                break

    dc.orders_today = list(order_ids)

    # 3) assign orders to drivers using front/back scan rule
    n_drv = int(len(dc.drivers))
    if n_drv <= 0:
        return deque()

    cap = int(max(1, van_capacity_pkgs))
    half = n_drv // 2
    max_attempts = int(getattr(cfg, "max_attempts", 3))

    q: Deque[RouteCluster] = deque()
    cid = 0

    for i, drv in enumerate(dc.drivers):
        assigned: List[int] = []
        load = 0

        if i <= half:
            j = 0
            while j < len(order_ids):
                oid = int(order_ids[j])
                o = orders[oid]

                if int(o.attempts) >= max_attempts:
                    dc.fully_failed.append(oid)
                    order_ids.pop(j)
                    continue

                pk = int(o.n_pkg)
                if load + pk <= cap:
                    assigned.append(oid)
                    load += pk
                    order_ids.pop(j)
                    continue

                j += 1
        else:
            j = len(order_ids) - 1
            while j >= 0:
                oid = int(order_ids[j])
                o = orders[oid]

                if int(o.attempts) >= max_attempts:
                    dc.fully_failed.append(oid)
                    order_ids.pop(j)
                    j -= 1
                    continue

                pk = int(o.n_pkg)
                if load + pk <= cap:
                    assigned.append(oid)
                    load += pk
                    order_ids.pop(j)
                    j -= 1
                    continue

                j -= 1

        if assigned:
            drv.orders = list(assigned)

            pts = np.array([[orders[o].x, orders[o].y] for o in assigned], dtype=np.float64)
            wts = np.array([orders[o].n_pkg for o in assigned], dtype=np.float64)
            cx, cy = _weighted_centroid(pts, wts)

            q.append(
                RouteCluster(
                    cid=int(cid),
                    dc_id=int(dc.dc_id),
                    order_ids=list(assigned),
                    pkg_total=int(load),
                    cx=float(cx),
                    cy=float(cy),
                )
            )
            cid += 1

    # 4) leftovers stay at DC backlog
    if order_ids:
        dc.backlog.extend([int(x) for x in order_ids])

    dc.orders_today = []
    return q