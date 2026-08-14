# src/zip_abm/freight/sim_multi.py
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

from zip_abm.freight.sim_freight_day import simulate_freight_day

def simulate_freight_multiple_days(cfg, router, persons_df, n_days: int, logger=None):
    """
    Skeleton multi-day runner.
    NOTE: This assumes simulate_freight_day creates fresh demand each day.
    For true carry-over/backlog across days, you will extend simulate_freight_day to accept carryover orders
    and merge them into DC.orders_today before clustering.
    """
    all_metrics = []
    last_orders = None
    last_vstore = None

    for day in range(int(n_days)):
        if logger:
            logger.info("=== Freight simulation day %d/%d ===", day + 1, n_days)

        metrics, vstore, orders = simulate_freight_day(cfg, router, persons_df, logger=logger)
        metrics.day_index = day
        all_metrics.append(metrics)

        last_orders = orders
        last_vstore = vstore

    return all_metrics, last_vstore, last_orders
