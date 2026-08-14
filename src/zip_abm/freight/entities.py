# src/zip_abm/freight/entities.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np

@dataclass
class Order:
    oid: int
    pid: int
    n_pkg: int

    delivery_to_locker: bool
    locker_id: int = -1

    attended: bool = False
    attempts: int = 0

    # assigned DC
    dc_id: int = -1

    # delivery target
    x: float = 0.0
    y: float = 0.0
    node_drive: int = -1  # snapped node for driving

    # timeline metrics
    created_t: int = 0
    loaded_t: Optional[int] = None   # when loaded onto dolly (per-stop)
    delivered_t: Optional[int] = None
    delivered_ok: bool = False
    failed_today: bool = False

    # for your two time metrics
    t_dispatch_to_delivered_s: Optional[float] = None
    t_loaded_to_delivered_s: Optional[float] = None
    # inside Order dataclass
    picked_up_t: int | None = None
    
    # optional timestamps for debugging / later analysis
    t_dispatch_to_delivered_s: float | None = None
    t_loaded_to_delivered_s: float | None = None
    loaded_t: int | None = None
    failed_today: bool = False


@dataclass
class ParcelLocker:
    lid: int
    x: float
    y: float
    node_drive: int

    capacity: int = 999999
    inventory: Dict[int, int] = field(default_factory=dict)  # oid -> delivered_t

    # single-server queue: next time locker is free
    next_free_t: int = 0

    # stats
    n_served_driver: int = 0
    n_served_person: int = 0
    queue_wait_s_total: float = 0.0

@dataclass
class DeliveryDriver:
    did: int
    dc_id: int

    # assigned order ids for the day
    orders: List[int] = field(default_factory=list)

    # day state
    t: int = 0
    current_node: int = -1

    # counters
    vmt_mi: float = 0.0
    idle_s: float = 0.0
    co2: float = 0.0
    nox: float = 0.0
    pm10: float = 0.0
    double_park_count: int = 0

    # work control
    done: bool = False

@dataclass
class DistributionCenter:
    dc_id: int
    x: float
    y: float
    node_drive: int

    drivers: List[DeliveryDriver] = field(default_factory=list)

    # orders waiting to be delivered today
    orders_today: List[int] = field(default_factory=list)

    # backlog / failure pools
    backlog: List[int] = field(default_factory=list)
    fully_failed: List[int] = field(default_factory=list)

@dataclass
class FreightMetrics:
    # order totals
    n_people: int = 0
    n_orders: int = 0
    n_packages: int = 0

    # delivery performance
    n_delivered: int = 0
    n_failed: int = 0
    n_delayed: int = 0

    pct_failed: float = 0.0
    pct_delayed: float = 0.0

    # time metrics
    avg_dispatch_to_delivered_min: float = 0.0
    avg_loaded_to_delivered_min: float = 0.0

    # VMT / emissions
    vmt_delivery_van: float = 0.0
    vmt_pickup_car: float = 0.0
    co2_total: float = 0.0
    nox_total: float = 0.0
    pm10_total: float = 0.0

    # parking
    double_park_count: int = 0
    # inside FreightMetrics dataclass
    vmt_delivery_van: float = 0.0
    co2_van: float = 0.0
    nox_van: float = 0.0
    pm10_van: float = 0.0
    
    vmt_person_pickup: float = 0.0
    co2_person: float = 0.0
    nox_person: float = 0.0
    pm10_person: float = 0.0
    
    # overall totals (optional convenience)
    vmt_total: float = 0.0
    co2_total: float = 0.0
    nox_total: float = 0.0
    pm10_total: float = 0.0
    
    person_pickups: int = 0
    person_doublepark_count: int = 0


@dataclass
class VMTStore:
    """
    Edge-level storage for later visualization / exposure modeling.

    Always present:
      - edge_vmt_mi: total miles per edge
      - edge_vmt_mi_by_hour: miles per edge by departure hour (24,E)

    Optional (may be None in older runs):
      - edge_co2_kg, edge_nox_kg, edge_pm10_kg: total moving emissions per edge (kg)
      - edge_co2_kg_by_hour, edge_nox_kg_by_hour, edge_pm10_kg_by_hour: (24,E)
    """
    edge_vmt_mi: np.ndarray          # (E,)
    edge_vmt_mi_by_hour: np.ndarray  # (24,E)

    edge_co2_kg: np.ndarray | None = None     # (E,)
    edge_nox_kg: np.ndarray | None = None     # (E,)
    edge_pm10_kg: np.ndarray | None = None    # (E,)

    edge_co2_kg_by_hour: np.ndarray | None = None   # (24,E)
    edge_nox_kg_by_hour: np.ndarray | None = None   # (24,E)
    edge_pm10_kg_by_hour: np.ndarray | None = None  # (24,E)

@dataclass
class RouteCluster:
    """
    A DC-created cluster sized roughly by van capacity.
    """
    cid: int
    dc_id: int
    order_ids: List[int]
    pkg_total: int
    cx: float
    cy: float

