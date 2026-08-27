# src/zip_abm/freight/trips.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from zip_abm.freight.emissions import MI_PER_M, EmissionModel


@dataclass
class Leg:
    mode_bin: int
    vehicle: str        # "van" or "car"
    o_node: int
    d_node: int
    start_t: int        # seconds since midnight


def _hour_idx(t_sec: int) -> int:
    return int((int(t_sec) // 3600) % 24)


def _hourly_fractions(t_start: int, duration_s: int):
    """Yield ``(hour, fraction)`` slices for a simulated time interval.

    Fractions sum to one, including when the interval crosses midnight.  A
    zero-duration event is assigned to its starting hour.
    """
    duration = max(0, int(duration_s))
    if duration == 0:
        yield _hour_idx(t_start), 1.0
        return

    current = int(t_start)
    remaining = duration
    while remaining > 0:
        end_of_hour = ((current // 3600) + 1) * 3600
        seconds = min(remaining, end_of_hour - current)
        yield _hour_idx(current), float(seconds) / float(duration)
        current += seconds
        remaining -= seconds


def add_node_emissions_to_nearest_edge(
    router,
    node_id: int,
    t_start: int,
    duration_s: int,
    co2_kg: float,
    nox_kg: float,
    pm10_kg: float,
    edge_co2_kg=None,
    edge_nox_kg=None,
    edge_pm10_kg=None,
    edge_co2_kg_by_hour=None,
    edge_nox_kg_by_hour=None,
    edge_pm10_kg_by_hour=None,
) -> int:
    """
    Attach point-like emissions occurring at a node over a duration (e.g., idling)
    to the nearest *single* edge. Returns that edge index, or -1 if none.

    Hourly arrays (if provided) get the emissions split across hours in proportion to time.
    """
    try:
        if hasattr(router, "nearest_drive_edge_for_node"):
            ei = int(router.nearest_drive_edge_for_node(int(node_id)))
        else:
            # fallback: try to pick any outgoing edge
            ei = -1
    except Exception:
        ei = -1

    if ei < 0:
        return -1

    # totals
    if edge_co2_kg is not None:
        edge_co2_kg[ei] += float(co2_kg)
    if edge_nox_kg is not None:
        edge_nox_kg[ei] += float(nox_kg)
    if edge_pm10_kg is not None:
        edge_pm10_kg[ei] += float(pm10_kg)

    # hourly split
    if (edge_co2_kg_by_hour is None and edge_nox_kg_by_hour is None and edge_pm10_kg_by_hour is None):
        return ei

    for h, fraction in _hourly_fractions(t_start, duration_s):
        if edge_co2_kg_by_hour is not None:
            edge_co2_kg_by_hour[h, ei] += float(co2_kg) * fraction
        if edge_nox_kg_by_hour is not None:
            edge_nox_kg_by_hour[h, ei] += float(nox_kg) * fraction
        if edge_pm10_kg_by_hour is not None:
            edge_pm10_kg_by_hour[h, ei] += float(pm10_kg) * fraction

    return ei


def _parse_maxspeed_to_mph(val) -> float | None:
    """
    Tries to parse OSM maxspeed values (e.g., "25 mph", "40", ["25 mph","30 mph"]).
    Returns mph or None if cannot parse.
    """
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) > 0:
        val = val[0]
    try:
        if isinstance(val, (int, float)) and np.isfinite(val):
            # ambiguous units; assume mph if <= 70 else km/h
            v = float(val)
            return v if v <= 70 else v * 0.621371
        s = str(val).strip().lower()
        # extract first number
        num = ""
        for ch in s:
            if (ch.isdigit() or ch == "."):
                num += ch
            elif num:
                break
        if not num:
            return None
        v = float(num)
        # unit hint
        if "km" in s or "kph" in s:
            return v * 0.621371
        if "mph" in s:
            return v
        # no unit: assume mph if reasonable, else km/h
        return v if v <= 70 else v * 0.621371
    except Exception:
        return None


def _edge_speed_limit_mph(router, eidx: int) -> float:
    """
    Speed limit / freeflow estimate in mph for a drive edge.
    Priority:
      1) speed_mph column
      2) speed_kph column
      3) maxspeed column
      4) infer from length / travel_time
      5) fallback 25 mph
    """
    g = router.drive_edges_gdf

    # 1) explicit mph
    if "speed_mph" in g.columns:
        v = g.loc[eidx, "speed_mph"]
        try:
            v = float(v)
            if np.isfinite(v) and v > 0:
                return v
        except Exception:
            pass

    # 2) explicit kph
    if "speed_kph" in g.columns:
        v = g.loc[eidx, "speed_kph"]
        try:
            v = float(v)
            if np.isfinite(v) and v > 0:
                return v * 0.621371
        except Exception:
            pass

    # 3) maxspeed parsing
    if "maxspeed" in g.columns:
        v = _parse_maxspeed_to_mph(g.loc[eidx, "maxspeed"])
        if v is not None and np.isfinite(v) and v > 0:
            return float(v)

    # 4) infer from travel_time
    try:
        length_m = float(g.loc[eidx, "length"]) if "length" in g.columns else None
        tt_s = float(g.loc[eidx, "travel_time"]) if "travel_time" in g.columns else None
        if length_m and tt_s and tt_s > 0:
            mph = (length_m / tt_s) * 2.2369362920544  # m/s -> mph
            if np.isfinite(mph) and mph > 0:
                return float(mph)
    except Exception:
        pass

    # 5) fallback
    return 25.0


def _hourly_cap_mph(cfg, vehicle: str, hour: int) -> float:
    vehicle = str(vehicle).lower().strip()
    if vehicle == "van":
        arr = getattr(cfg, "hourly_speed_van_mph", None)
        return float(arr[hour]) if arr is not None else 9999.0
    else:
        arr = getattr(cfg, "hourly_speed_car_mph", None)
        return float(arr[hour]) if arr is not None else 9999.0


def _edge_emissions(emodel: EmissionModel, vehicle: str, speed_mph: float, miles: float):
    """
    Tries to call whatever your EmissionModel exposes.
    Must return (co2, nox, pm10) floats.
    """
    vehicle = str(vehicle).lower().strip()

    # most robust: edge_emissions(vehicle=..., speed_mph=..., miles=...)
    if hasattr(emodel, "edge_emissions"):
        e = emodel.edge_emissions(vehicle=vehicle, speed_mph=float(speed_mph), miles=float(miles))
        return float(e["CO2"]), float(e["NOx"]), float(e["PM10"])

    # fallback: move_emissions(vehicle,...)
    if hasattr(emodel, "move_emissions"):
        e = emodel.move_emissions(vehicle=vehicle, speed_mph=float(speed_mph), miles=float(miles))
        return float(e["CO2"]), float(e["NOx"]), float(e["PM10"])

    # if nothing exists, don’t crash
    return 0.0, 0.0, 0.0


def run_drive_legs(
    cfg,
    router,
    legs: List[Leg],
    edge_vmt_mi: np.ndarray,
    edge_vmt_by_hour: np.ndarray,
    emodel: EmissionModel,
    edge_co2_kg: np.ndarray | None = None,
    edge_nox_kg: np.ndarray | None = None,
    edge_pm10_kg: np.ndarray | None = None,
    edge_co2_kg_by_hour: np.ndarray | None = None,
    edge_nox_kg_by_hour: np.ndarray | None = None,
    edge_pm10_kg_by_hour: np.ndarray | None = None,
) -> Tuple[int, float, float, float, float]:
    """
    Uses your Router.shortest_edges(mode_bin, o, d) to get edge indices + meters.
    Effective speed each edge:
      min(edge_speed_limit_mph, hourly_avg_speed_mph(vehicle, hour))
    """
    if not legs:
        return 0, 0.0, 0.0, 0.0, 0.0

    t = int(legs[0].start_t)
    tot_vmt = tot_co2 = tot_nox = tot_pm10 = 0.0

    for leg in legs:
        t = max(t, int(leg.start_t))
        vehicle = str(leg.vehicle).lower().strip()
        if vehicle not in ("van", "car"):
            vehicle = "car"
        # Your router API:
        eidx, em_m, _tt = router.shortest_edges_congested(vehicle, int(leg.o_node), int(leg.d_node), int(t))
        if eidx.size == 0:
            continue

        

        for i in range(len(eidx)):
            ei = int(eidx[i])
            if ei < 0:
                continue

            length_m = float(em_m[i])
            edge_start_t = t
            hour = _hour_idx(edge_start_t)

            cap_mph = _hourly_cap_mph(cfg, vehicle, hour)
            spd_lim_mph = _edge_speed_limit_mph(router, ei)

            spd_used_mph = min(spd_lim_mph, cap_mph)
            spd_used_mph = max(spd_used_mph, 0.5)

            # seconds for this edge
            mps = spd_used_mph * 1609.344 / 3600.0
            dt = int(round(length_m / mps))
            dt = max(dt, 1)
            t = edge_start_t + dt

            miles = length_m * MI_PER_M
            tot_vmt += miles
            edge_vmt_mi[ei] += float(miles)

            co2, nox, pm10 = _edge_emissions(emodel, vehicle, spd_used_mph, miles)
            tot_co2 += co2
            tot_nox += nox
            tot_pm10 += pm10

            # Optional: store moving emissions per edge (kg)
            if edge_co2_kg is not None:
                edge_co2_kg[ei] += float(co2)
            if edge_nox_kg is not None:
                edge_nox_kg[ei] += float(nox)
            if edge_pm10_kg is not None:
                edge_pm10_kg[ei] += float(pm10)

            # Preserve clock-hour resolution when an edge spans a boundary.
            # Daily totals above remain unchanged; only their hourly placement
            # is prorated by simulated travel time.
            for activity_hour, fraction in _hourly_fractions(edge_start_t, dt):
                edge_vmt_by_hour[activity_hour, ei] += float(miles) * fraction
                if edge_co2_kg_by_hour is not None:
                    edge_co2_kg_by_hour[activity_hour, ei] += float(co2) * fraction
                if edge_nox_kg_by_hour is not None:
                    edge_nox_kg_by_hour[activity_hour, ei] += float(nox) * fraction
                if edge_pm10_kg_by_hour is not None:
                    edge_pm10_kg_by_hour[activity_hour, ei] += float(pm10) * fraction
    return int(t), float(tot_vmt), float(tot_co2), float(tot_nox), float(tot_pm10)
