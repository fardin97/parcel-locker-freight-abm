# src/zip_abm/freight/emissions.py
from __future__ import annotations

from typing import Dict, Literal
import numpy as np

MI_PER_M = 1.0 / 1609.344


def speed_bin_mph(speed_mph: float) -> int:
    """
    Map continuous mph -> representative bin {5, 20, 25, 35}.
    Kept for compatibility, though the model uses interpolation by default.
    """
    s = float(speed_mph)
    if s <= 12.5:
        return 5
    if s <= 22.5:
        return 20
    if s <= 30.0:
        return 25
    return 35


class EmissionModel:
    """
    Emissions model used by trips.run_drive_legs() and parking processes.

    Expected config attributes:
      cfg.car_factors = {
        5:  {"CO2": kg/mi, "NOx": kg/mi, "PM10": kg/mi},
        20: {...}, 25: {...}, 35: {...}
      }

      cfg.van_factors = {
        5:  {"CO2": kg/mi, "NOx": kg/mi, "PM10": kg/mi},
        20: {...}, 25: {...}, 35: {...},
        "IDL": {"CO2": kg/sec, "NOx": kg/sec, "PM10": kg/sec}   # IMPORTANT: kg/sec
      }

    This class provides BOTH:
      - move_emissions(vehicle, speed_mph, miles)  <-- what trips.py expects
      - edge_emissions(vehicle, speed_mph, miles)  <-- alias (also used by trips.py)
    plus:
      - car_idling_emissions(time_s)
      - van_idling_emissions(time_s)

    NOTE:
      Your factors are already in kg/mi (moving) and kg/sec (idling for vans).
    """

    _POLS = ("CO2", "NOx", "PM10")
    _SPEED_KEYS = (5, 20, 25, 35)

    def __init__(self, cfg):
        self.cfg = cfg
        self.car = cfg.car_factors
        self.van = cfg.van_factors

        # Van idling: prefer cfg.van_idle if present, else use cfg.van_factors["IDL"].
        # Both should be kg/sec.
        if hasattr(cfg, "van_idle"):
            self._van_idle_rate = {
                pol: float(cfg.van_idle[pol]) for pol in self._POLS
            }
        else:
            self._van_idle_rate = {
                pol: float(self.van["IDL"][pol]) for pol in self._POLS
            }

        # Car idling: you don't have explicit idle rates, so approximate from 5 mph moving factor.
        # (kg/mi * 5 mi/hr) = kg/hr => /3600 = kg/sec
        f5 = self.car[5]
        self._car_idle_rate = {
            pol: float(f5[pol]) * 5.0 / 3600.0 for pol in self._POLS
        }

    # ----------------------------
    # Internals
    # ----------------------------
    def _interp_factor(self, table: Dict, mph: float) -> Dict[str, float]:
        """
        Piecewise-linear interpolation between 5,20,25,35 mph factors.
        table speed keys map to kg/mi.
        """
        keys = self._SPEED_KEYS
        s = float(np.clip(float(mph), keys[0], keys[-1]))

        for a, b in zip(keys[:-1], keys[1:]):
            if a <= s <= b:
                t = (s - a) / float(b - a)
                return {
                    pol: float(table[a][pol]) * (1.0 - t) + float(table[b][pol]) * t
                    for pol in self._POLS
                }

        # Fallback (shouldn't hit due to clip)
        return {pol: float(table[keys[-1]][pol]) for pol in self._POLS}

    def _vehicle_table(self, vehicle: str) -> Dict:
        v = str(vehicle).lower().strip()
        # Accept a few aliases
        if v in ("car", "pv", "personal", "person", "auto"):
            return self.car
        return self.van

    # ----------------------------
    # API expected by trips.py
    # ----------------------------
    def move_emissions(self, vehicle: str, speed_mph: float, miles: float) -> Dict[str, float]:
        """
        Moving emissions for an edge.
        Inputs:
          - speed_mph: mph for that edge
          - miles: edge length in miles
        Output (kg): {"CO2":..., "NOx":..., "PM10":...}
        """
        mi = float(miles)
        if mi <= 0.0:
            return {"CO2": 0.0, "NOx": 0.0, "PM10": 0.0}

        table = self._vehicle_table(vehicle)
        f = self._interp_factor(table, float(speed_mph))

        return {pol: float(f[pol]) * mi for pol in self._POLS}

    def edge_emissions(self, vehicle: str, speed_mph: float, miles: float) -> Dict[str, float]:
        """
        Alias for move_emissions(). trips.py will use edge_emissions if present.
        """
        return self.move_emissions(vehicle=vehicle, speed_mph=speed_mph, miles=miles)

    # ----------------------------
    # Optional/legacy API (kept for compatibility with your older calls)
    # ----------------------------
    def moving_emissions(self, vehicle: str, dist_m: float, time_s: float) -> Dict[str, float]:
        """
        Legacy interface: moving emissions given distance (meters) and travel time (seconds).
        """
        d = float(dist_m)
        t = float(time_s)
        if d <= 0.0 or t <= 1e-9:
            return {"CO2": 0.0, "NOx": 0.0, "PM10": 0.0}

        mi = d * MI_PER_M
        mph = mi / (t / 3600.0)
        return self.move_emissions(vehicle=vehicle, speed_mph=mph, miles=mi)

    # ----------------------------
    # Idling
    # ----------------------------
    def van_idling_emissions(self, time_s: float) -> Dict[str, float]:
        """
        Van idling emissions for time_s seconds, using kg/sec rates.
        """
        t = float(max(0.0, time_s))
        r = self._van_idle_rate
        return {pol: float(r[pol]) * t for pol in self._POLS}

    def car_idling_emissions(self, time_s: float) -> Dict[str, float]:
        """
        Car idling emissions for time_s seconds, approximated from 5 mph moving factor.
        """
        t = float(max(0.0, time_s))
        r = self._car_idle_rate
        return {pol: float(r[pol]) * t for pol in self._POLS}