# src/zip_abm/speed_profiles.py
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def load_hourly_speed_profiles(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads avgspeedData.csv with columns:
      - hour_of_day (1..24)
      - source in {'cars','trucks'}
      - avg_speed (mph)

    Returns:
      car_hourly_mph: np.ndarray shape (24,) indexed by hour 0..23
      van_hourly_mph: np.ndarray shape (24,) indexed by hour 0..23  (uses 'trucks')
    """
    p = Path(csv_path)
    df = pd.read_csv(p)

    need = {"hour_of_day", "source", "avg_speed"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{p.name} missing columns: {sorted(missing)}")

    # Normalize
    d = df.copy()
    d["source"] = d["source"].astype(str).str.strip().str.lower()
    d["hour_of_day"] = d["hour_of_day"].astype(int)
    d["avg_speed"] = d["avg_speed"].astype(float)

    # Map hour_of_day 1..24 -> index 0..23
    # (Assumption: hour_of_day=1 means 00:00–00:59, ..., 24 means 23:00–23:59)
    d["hour_idx"] = d["hour_of_day"] - 1
    d = d[(d["hour_idx"] >= 0) & (d["hour_idx"] <= 23)]

    car = np.full(24, np.nan, dtype=float)
    van = np.full(24, np.nan, dtype=float)

    cars = d[d["source"] == "cars"].set_index("hour_idx")["avg_speed"]
    trks = d[d["source"] == "trucks"].set_index("hour_idx")["avg_speed"]

    for h in range(24):
        if h in cars.index:
            car[h] = float(cars.loc[h])
        if h in trks.index:
            van[h] = float(trks.loc[h])

    # Fallbacks if any hours missing
    # (Use median of available, else a conservative default)
    if np.isnan(car).any():
        fill = float(np.nanmedian(car)) if np.isfinite(np.nanmedian(car)) else 15.0
        car[np.isnan(car)] = fill
    if np.isnan(van).any():
        fill = float(np.nanmedian(van)) if np.isfinite(np.nanmedian(van)) else 12.0
        van[np.isnan(van)] = fill

    return car.astype(np.float32), van.astype(np.float32)
